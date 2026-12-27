// SPDX-License-Identifier: AGPL-3.0-only
//! Routed experts streamed from a model folder: the ones the router picks are read from storage
//! and the most used stay in RAM up to a byte budget, so a model whose experts don't fit in memory
//! still runs.
//!
//! What stays is ranked by how often each expert was used lately (every use counts, an older one
//! for less), not by its last use alone: a decode step walks every layer, so with room for less
//! than a step's experts the least recently used one is the very one the next step needs first.
//! A layer's missing experts are read and converted side by side while the ones in RAM compute.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use brahma_kernels::expert::{run_layer, Expert, Job, Opts};
use brahma_kernels::matrix::Dtype;
use brahma_kernels::safetensors::read_expert;

use crate::folder::Folder;
use crate::forward::{Remote, Rows};

/// How fast a use fades: it counts for 5% less with every pass (the best of 0.95, 0.99 and 0.998
/// on recorded Granite chats).
const FADE: f64 = 0.95;

/// (layer, expert)
type Key = (u32, u32);

/// Routed experts read from the folder when the router picks them, the most used kept in RAM up
/// to `budget` bytes. While a layer loads, up to two experts per thread are held beyond it.
pub struct DiskExperts {
    folder: PathBuf,
    dtype: Dtype,
    budget: usize,
    threads: usize,
    swiglu_limit: f32,
    cache: Mutex<Cache>,
}

#[derive(Default)]
struct Cache {
    map: HashMap<Key, Arc<Expert>>,
    bytes: usize,
    /// the pass being computed
    pass: u64,
    ranks: Ranks,
    /// expert files read from storage (misses), for the app's stats
    reads: u64,
}

/// Every expert's faded count of uses, kept as a logarithm that grows with the passes instead of
/// being faded at each one: the order never changes between uses.
#[derive(Default)]
struct Ranks(HashMap<Key, f64>);

impl Ranks {
    fn used(&mut self, k: Key, pass: u64) {
        let now = -FADE.ln() * pass as f64;
        self.0
            .entry(k)
            .and_modify(|r| *r = now + (*r - now).exp().ln_1p())
            .or_insert(now);
    }

    fn get(&self, k: &Key) -> f64 {
        self.0.get(k).copied().unwrap_or(f64::NEG_INFINITY)
    }
}

impl Cache {
    fn put(&mut self, k: Key, x: Arc<Expert>, budget: usize) {
        self.reads += 1;
        let size = x.nbytes();
        if size > budget || self.map.contains_key(&k) {
            return;
        }
        while self.bytes + size > budget {
            let ranks = &self.ranks;
            let least = self
                .map
                .keys()
                .min_by(|a, b| ranks.get(a).total_cmp(&ranks.get(b)))
                .copied();
            let Some(old) = least.filter(|l| ranks.get(l) <= ranks.get(&k)) else {
                return; // everything here is used more than the newcomer
            };
            if let Some(x) = self.map.remove(&old) {
                self.bytes -= x.nbytes();
            }
        }
        self.bytes += size;
        self.map.insert(k, x);
    }
}

/// One expert's rows of a layer call.
struct Part {
    e: u32,
    rows: Vec<usize>,
}

impl DiskExperts {
    pub fn new(folder: &Folder, dtype: Dtype, budget: usize, threads: usize) -> DiskExperts {
        DiskExperts {
            folder: folder.dir.clone(),
            dtype,
            budget,
            threads: threads.max(1),
            swiglu_limit: folder.cfg.swiglu_limit,
            cache: Mutex::new(Cache::default()),
        }
    }

    /// Expert files read from storage so far.
    pub fn reads(&self) -> u64 {
        self.cache().reads
    }

    fn cache(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn path(&self, (layer, e): Key) -> PathBuf {
        self.folder
            .join("experts")
            .join(format!("L{layer}.E{e}.safetensors"))
    }

    fn load(&self, k: Key) -> Result<Arc<Expert>, String> {
        let path = self.path(k);
        let x = read_expert(&path, self.dtype).map_err(|x| format!("{}: {x}", path.display()))?;
        let x = Arc::new(x);
        self.cache().put(k, x.clone(), self.budget);
        Ok(x)
    }

    /// Loads `parts`' experts on `threads` threads while `meanwhile` runs on this one.
    fn load_all(
        &self,
        layer: u32,
        parts: &[Part],
        meanwhile: impl FnOnce() -> Result<(), String>,
    ) -> Result<Vec<Arc<Expert>>, String> {
        let next = AtomicUsize::new(0);
        let worker = || -> Result<Vec<(u32, Arc<Expert>)>, String> {
            let mut got = Vec::new();
            while let Some(p) = parts.get(next.fetch_add(1, Ordering::Relaxed)) {
                got.push((p.e, self.load((layer, p.e))?));
            }
            Ok(got)
        };
        let mut got = std::thread::scope(|s| {
            let n = self.threads.min(parts.len());
            let hands: Vec<_> = (0..n).map(|_| s.spawn(worker)).collect();
            let done = meanwhile();
            let mut got = Vec::with_capacity(parts.len());
            for h in hands {
                got.extend(h.join().map_err(|_| "expert loader panicked")??);
            }
            done.map(|()| got)
        })?;
        got.sort_by_key(|(e, _)| *e);
        Ok(got.into_iter().map(|(_, x)| x).collect())
    }

    /// Runs `parts` (their experts in the same order) as one batch.
    fn compute(
        &self,
        layer: u32,
        parts: &[Part],
        experts: &[Arc<Expert>],
        x: &[f32],
        h: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let mut bufs: Vec<(Vec<f32>, Vec<f32>)> = parts
            .iter()
            .map(|p| {
                let mut v = Vec::with_capacity(p.rows.len() * h);
                for &i in &p.rows {
                    v.extend_from_slice(&x[i * h..(i + 1) * h]);
                }
                (v, vec![0f32; p.rows.len() * h])
            })
            .collect();
        let mut jobs: Vec<Job<'_>> = parts
            .iter()
            .zip(experts)
            .zip(&mut bufs)
            .map(|((p, expert), (x, out))| Job {
                expert,
                x,
                m: p.rows.len(),
                out,
            })
            .collect();
        let opts = Opts {
            swiglu_limit: self.swiglu_limit,
            ..Opts::threads(self.threads)
        };
        run_layer(&mut jobs, &opts).map_err(|x| format!("layer {layer}: {x}"))?;
        for (p, (_, o)) in parts.iter().zip(&bufs) {
            for (j, &i) in p.rows.iter().enumerate() {
                out[i * h..(i + 1) * h].copy_from_slice(&o[j * h..(j + 1) * h]);
            }
        }
        Ok(())
    }
}

impl Remote for DiskExperts {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let pass = self.cache().pass; // the caller doesn't say: the last one known
        self.run_tagged(layer, keys, x, out, &Rows { pass, tags: &[] })
    }

    fn run_tagged(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        rows: &Rows<'_>,
    ) -> Result<(), String> {
        if keys.is_empty() {
            return Ok(());
        }
        let layer = layer as u32;
        let h = x.len() / keys.len();
        let mut by: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (i, &(e, _)) in keys.iter().enumerate() {
            by.entry(e).or_default().push(i);
        }
        let (mut hits, mut held, mut missing) = (Vec::new(), Vec::new(), Vec::new());
        {
            let mut c = self.cache();
            c.pass = rows.pass;
            for (e, at) in by {
                c.ranks.used((layer, e), rows.pass);
                match c.map.get(&(layer, e)) {
                    Some(x) => {
                        held.push(x.clone());
                        hits.push(Part { e, rows: at });
                    }
                    None => missing.push(Part { e, rows: at }),
                }
            }
        }
        let mut batches = missing.chunks(2 * self.threads);
        let first = batches.next().unwrap_or_default();
        let got = self.load_all(layer, first, || {
            self.compute(layer, &hits, &held, x, h, out)
        })?;
        self.compute(layer, first, &got, x, h, out)?;
        for b in batches {
            let got = self.load_all(layer, b, || Ok(()))?;
            self.compute(layer, b, &got, x, h, out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brahma_kernels::conv::f32_to_f16;
    use brahma_kernels::safetensors::expert_header;

    const H: usize = 64;
    const F: usize = 32;

    /// A folder of 2 layers of 6 experts, removed with the value.
    struct Files(PathBuf);

    impl Files {
        fn new(name: &str) -> Files {
            let dir =
                std::env::temp_dir().join(format!("brahma-disk-{name}-{}", std::process::id()));
            std::fs::create_dir_all(dir.join("experts")).unwrap();
            for l in 0..2u32 {
                for e in 0..6u32 {
                    let mut b = expert_header(H, F);
                    for i in 0..3 * H * F {
                        let v = ((i as f32 + 1.0) * (1.7 + (l * 6 + e) as f32)).sin() * 0.3;
                        b.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                    std::fs::write(dir.join(format!("experts/L{l}.E{e}.safetensors")), b).unwrap();
                }
            }
            Files(dir)
        }

        fn open(&self, dtype: Dtype, budget: usize, threads: usize) -> DiskExperts {
            DiskExperts {
                folder: self.0.clone(),
                dtype,
                budget,
                threads,
                swiglu_limit: 0.0,
                cache: Mutex::new(Cache::default()),
            }
        }
    }

    impl Drop for Files {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn rows(n: usize) -> Vec<f32> {
        (0..n * H).map(|i| (i as f32 * 0.37).cos()).collect()
    }

    /// Whatever stays in RAM and however many threads read, each row gets its experts' own output.
    #[test]
    fn a_layer_is_its_experts_one_by_one() {
        let f = Files::new("layer");
        let keys: Vec<(u32, u32)> = (0..4)
            .flat_map(|r| [((r * 5) % 6, r), ((r + 1) % 6, r)])
            .collect();
        let x = rows(keys.len());
        for dtype in [Dtype::F16, Dtype::Q8_0] {
            let one = f.open(dtype, 0, 1).load((1, 0)).unwrap().nbytes();
            for (budget, threads) in [(0, 1), (0, 3), (2 * one, 1), (2 * one, 4), (99 * one, 2)] {
                let d = f.open(dtype, budget, threads);
                for pass in 1..4 {
                    let mut out = vec![0f32; x.len()];
                    d.run_tagged(1, &keys, &x, &mut out, &Rows { pass, tags: &[] })
                        .unwrap();
                    for (i, &(e, _)) in keys.iter().enumerate() {
                        let ex = read_expert(&d.path((1, e)), dtype).unwrap();
                        let mut want = vec![0f32; H];
                        let at = i * H..(i + 1) * H;
                        ex.forward(&x[at.clone()], 1, &mut want, &Opts::threads(1))
                            .unwrap();
                        for (a, b) in out[at].iter().zip(&want) {
                            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} {b}");
                        }
                    }
                    assert!(d.cache().bytes <= budget);
                }
            }
        }
    }

    /// With room for less than a pass uses, the experts used pass after pass stay.
    #[test]
    fn the_most_used_stay() {
        let f = Files::new("used");
        let one = f.open(Dtype::F16, 0, 1).load((0, 0)).unwrap().nbytes();
        let d = f.open(Dtype::F16, 2 * one, 2);
        let (x, mut out) = (rows(2), vec![0f32; 2 * H]);
        for pass in 0..10 {
            // expert 0 of both layers every pass, beside one that changes
            let other = 1 + (pass % 5) as u32;
            for layer in 0..2 {
                let keys = [(0, 0), (other, 0)];
                d.run_tagged(layer, &keys, &x, &mut out, &Rows { pass, tags: &[] })
                    .unwrap();
            }
        }
        // by last use alone neither would: 40 reads
        let c = d.cache();
        assert!(c.map.contains_key(&(0, 0)) && c.map.contains_key(&(1, 0)));
        assert!(c.reads <= 26, "{} reads", c.reads);
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let f = Files::new("missing");
        let d = f.open(Dtype::F16, 1 << 20, 2);
        let mut out = vec![0f32; 2 * H];
        let e = d.run(0, &[(1, 0), (9, 0)], &rows(2), &mut out).unwrap_err();
        assert!(e.contains("L0.E9"), "{e}");
    }
}
