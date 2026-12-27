// SPDX-License-Identifier: AGPL-3.0-only
//! The GPU expert cache: device copies of the routed experts that serve most rows, so a MoE model
//! bigger than VRAM runs its hot experts on the GPU and the rest on the CPU kernels, both at once.
//!
//! Every MoE layer counts the rows routed to each expert (`hits`). `Model::rebalance` folds the
//! counts since its last call into a decayed score per expert (score = score * decay + new rows),
//! ranks every held expert of every layer by it, and keeps the best that fit a byte budget on the
//! GPU: it drops device copies that fell out first, then makes the missing ones, at most
//! `max_swaps` a call. A routing profile (counts from a prompt set, `seed`) gives the cache its
//! first contents. Where an expert runs changes its output by GPU rounding only; layer outputs are
//! summed in the same order either way (forward.rs).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use brahma_kernels::device::DevFfn;
use brahma_kernels::expert::Act;
use brahma_kernels::Expert;

use crate::model::{Ffn, Model};
use crate::{err, Result};

/// One MoE layer's share of the cache.
pub struct Hot {
    /// device copies by expert (None: the CPU kernels run it)
    pub dev: RwLock<Vec<Option<Arc<DevFfn>>>>,
    /// rows routed to each expert since load
    pub hits: Vec<AtomicU64>,
    /// rows this node computed for the layer, and how many of them on the GPU copies
    pub rows: AtomicU64,
    pub gpu_rows: AtomicU64,
    /// the decayed score and the counts it has folded in
    score: Mutex<(Vec<f64>, Vec<u64>)>,
}

impl Hot {
    pub fn new(experts: usize) -> Hot {
        Hot {
            dev: RwLock::new(vec![None; experts]),
            hits: (0..experts).map(|_| AtomicU64::new(0)).collect(),
            rows: AtomicU64::new(0),
            gpu_rows: AtomicU64::new(0),
            score: Mutex::new((vec![0.0; experts], vec![0; experts])),
        }
    }

    /// Drops expert e's device copy (its expert was replaced or let go).
    pub fn forget(&self, e: usize) {
        if let Some(d) = self
            .dev
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .get_mut(e)
        {
            *d = None;
        }
    }
}

/// What one rebalance did, and the cache after it.
#[derive(Clone, Debug, Default)]
pub struct Rebalance {
    pub added: usize,
    pub removed: usize,
    /// experts that can't go to a GPU (INT8 has no GPU kernel), skipped
    pub refused: usize,
    pub experts: usize,
    pub bytes: usize,
}

/// One layer's counters (`Model::hot_stats`).
#[derive(Clone, Debug, Default)]
pub struct LayerStats {
    pub layer: usize,
    pub experts: usize,
    pub bytes: usize,
    pub rows: u64,
    pub gpu_rows: u64,
}

fn dev_copy(gpu: &brahma_kernels::device::Gpu, x: &Expert) -> brahma_kernels::Result<DevFfn> {
    let (glu, norm) = match &x.act {
        Act::SwiGlu => (true, None),
        Act::Relu2 { norm, eps } => (false, Some((norm.as_slice(), *eps))),
    };
    DevFfn::new(gpu, &x.gu, &x.down, glu, norm)
}

impl Model {
    /// (layer index, its routed experts, its cache) for every MoE layer.
    fn moe_layers(&self) -> impl Iterator<Item = (usize, &crate::model::Moe)> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(l, x)| match &x.ffn {
                Ffn::Moe(m) => Some((l, m)),
                Ffn::Mlp(_) => None,
            })
    }

    /// Starts layer l's scores from a routing profile (rows per expert from a prompt set).
    pub fn seed_hot(&self, l: usize, rows: &[f64]) -> Result<()> {
        let (_, m) = self
            .moe_layers()
            .find(|(i, _)| *i == l)
            .ok_or_else(|| err(format!("layer {l} has no routed experts")))?;
        let mut s = m.hot.score.lock().unwrap_or_else(|p| p.into_inner());
        if rows.len() != s.0.len() {
            return Err(err(format!(
                "{} scores for {} experts",
                rows.len(),
                s.0.len()
            )));
        }
        s.0.copy_from_slice(rows);
        Ok(())
    }

    /// Rows routed to each expert of layer l since load (a routing profile).
    pub fn hits(&self, l: usize) -> Result<Vec<u64>> {
        let (_, m) = self
            .moe_layers()
            .find(|(i, _)| *i == l)
            .ok_or_else(|| err(format!("layer {l} has no routed experts")))?;
        Ok(m.hot
            .hits
            .iter()
            .map(|h| h.load(Ordering::Relaxed))
            .collect())
    }

    /// Re-ranks the held experts by decayed rows and keeps the best that fit `budget` bytes on
    /// the model's GPU; at most `max_swaps` new copies a call (0: no limit).
    pub fn rebalance(&self, budget: usize, decay: f64, max_swaps: usize) -> Result<Rebalance> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| err("the GPU expert cache needs a GPU (BRAHMA_GPU)"))?;
        if self.cfg.swiglu_limit > 0.0 {
            return Err(err(
                "the GPU expert cache has no SwiGLU clamp (swiglu_limit): this model's experts run on the CPU",
            ));
        }
        // (score, on the GPU now, layer, expert, bytes) for every held expert
        let mut all: Vec<(f64, bool, usize, usize, usize)> = Vec::new();
        for (l, m) in self.moe_layers() {
            let held = m.experts.read().unwrap_or_else(|p| p.into_inner());
            let dev = m.hot.dev.read().unwrap_or_else(|p| p.into_inner());
            let mut s = m.hot.score.lock().unwrap_or_else(|p| p.into_inner());
            let (score, seen) = &mut *s;
            for (e, h) in m.hot.hits.iter().enumerate() {
                let now = h.load(Ordering::Relaxed);
                score[e] = score[e] * decay + (now - seen[e]) as f64;
                seen[e] = now;
                if let Some(x) = &held[e] {
                    let bytes = dev[e].as_ref().map_or(x.nbytes(), |d| d.device_bytes());
                    all.push((score[e], dev[e].is_some(), l, e, bytes));
                }
            }
        }
        // best first; on a tie the copy already there stays
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut keep = std::collections::HashSet::new();
        let mut used = 0usize;
        for &(score, _, l, e, bytes) in &all {
            if score > 0.0 && used + bytes <= budget {
                used += bytes;
                keep.insert((l, e));
            }
        }
        let mut r = Rebalance::default();
        let layer = |l: usize| match &self.layers[l].ffn {
            Ffn::Moe(m) => m,
            Ffn::Mlp(_) => unreachable!("moe_layers gave a dense layer"),
        };
        for &(_, on, l, e, _) in &all {
            if on && !keep.contains(&(l, e)) {
                layer(l).hot.forget(e);
                r.removed += 1;
            }
        }
        for &(_, on, l, e, _) in &all {
            if on || !keep.contains(&(l, e)) {
                continue;
            }
            if max_swaps > 0 && r.added >= max_swaps {
                break;
            }
            let m = layer(l);
            let x = m.experts.read().unwrap_or_else(|p| p.into_inner())[e].clone();
            let Some(x) = x else { continue };
            match dev_copy(gpu, &x) {
                Ok(d) => {
                    // experts before dev, the order set_expert and forward.rs take them
                    let experts = m.experts.read().unwrap_or_else(|p| p.into_inner());
                    let mut dev = m.hot.dev.write().unwrap_or_else(|p| p.into_inner());
                    // the expert may have been replaced while the copy was made
                    let still = experts[e].as_ref().is_some_and(|y| Arc::ptr_eq(y, &x));
                    if still {
                        dev[e] = Some(Arc::new(d));
                        r.added += 1;
                    }
                }
                Err(_) => r.refused += 1,
            }
        }
        for s in self.hot_stats() {
            r.experts += s.experts;
            r.bytes += s.bytes;
        }
        Ok(r)
    }

    /// Per MoE layer: experts and bytes in the GPU cache, rows computed here and on the GPU.
    pub fn hot_stats(&self) -> Vec<LayerStats> {
        self.moe_layers()
            .map(|(l, m)| {
                let dev = m.hot.dev.read().unwrap_or_else(|p| p.into_inner());
                let on: Vec<&Arc<DevFfn>> = dev.iter().flatten().collect();
                LayerStats {
                    layer: l,
                    experts: on.len(),
                    bytes: on.iter().map(|d| d.device_bytes()).sum(),
                    rows: m.hot.rows.load(Ordering::Relaxed),
                    gpu_rows: m.hot.gpu_rows.load(Ordering::Relaxed),
                }
            })
            .collect()
    }
}
