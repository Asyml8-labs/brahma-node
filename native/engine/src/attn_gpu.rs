// SPDX-License-Identifier: AGPL-3.0-only
//! A prompt's attention on a Mac's GPU: ggml's Metal flash attention over the session's own cache,
//! which the GPU reads where it lies (nothing is copied but the result).
//!
//! A pass of hundreds of rows over a long cache is one big matrix product per head, and its cost
//! grows with every position already read: on the CPU it is most of the time to a long prompt's
//! first word. A short prompt, and a decode step's one row short of 40,000 positions, stay on the CPU
//! (attn.rs), where they cost less than handing them over. The GPU's rounding differs, so these rows match attn.rs
//! closely, not bit for bit, like the experts and projections that already run there.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use brahma_ggml_sys as gg;
use brahma_kernels::device::{bytes_of, Attention, DevMask, Gpu};

use crate::attn::{range_of, Seq, Shape};
use crate::kv::KvType;
use crate::session::Kv;

/// The fewest rows x positions worth handing over: where an M4 Pro's GPU and its CPU take the same 1
/// to 1.2 ms for a layer with 32 heads of 128 (the gpu_layers example). The GPU takes 0.6 ms however
/// little there is to do.
const MIN_SCORES: usize = 40 << 10;
/// The fewest rows a graph takes of a longer pass: with fewer, ggml's kernels read the keys more often.
const MIN_BLOCK: usize = 32;
/// The largest mask. A longer cache takes its rows in several graphs.
const MASK_BYTES: usize = 256 << 20;

/// What a mask depends on: rows, positions, the last position its first row sees, and the window.
type Key = (usize, usize, usize, usize);

/// The GPU's side of a model's attention: the mask of the running pass, the same for every layer.
pub struct GpuAttn {
    /// where: the dense layers' GPU, or one set apart from them (the node keeps those on the CPU)
    pub gpu: Option<Gpu>,
    /// false keeps every row on the CPU, to compare the two (BRAHMA_GPU_ATTENTION=0 at the start)
    pub on: AtomicBool,
    /// the fewest rows x positions it takes (MIN_SCORES, or BRAHMA_GPU_ATTENTION)
    least: usize,
    /// layers of the running pass the GPU did, for the profile
    pub(crate) layers: AtomicUsize,
    mask: Mutex<Option<(Key, Arc<DevMask>)>>,
}

impl GpuAttn {
    pub fn new(gpu: Option<Gpu>) -> Self {
        let least = std::env::var("BRAHMA_GPU_ATTENTION").ok();
        let least = least.and_then(|v| v.parse().ok()).unwrap_or(MIN_SCORES);
        GpuAttn {
            gpu,
            on: AtomicBool::new(least > 0),
            least,
            layers: AtomicUsize::new(0),
            mask: Mutex::new(None),
        }
    }

    /// Whether seq `s` is worth running on `gpu`, and `gpu` one this is for.
    pub fn takes(&self, gpu: &Gpu, s: &Seq<'_>) -> bool {
        // others would copy the cache over for every layer; ggml-cpu is the test device
        self.on.load(Relaxed)
            && matches!(gpu.info().api.as_str(), "metal" | "ggml-cpu")
            && s.rows * (s.p0 + s.rows) >= self.least
    }

    /// `attn::attend` for one seq. Err: the GPU could not, and its rows of `out` are still to do.
    pub fn attend(
        &self,
        gpu: &Gpu,
        sh: &Shape,
        s: &Seq<'_>,
        qkv: &[f32],
        w: usize,
        out: &mut [f32],
    ) -> brahma_kernels::Result<()> {
        let qd = sh.heads * sh.head_dim;
        let block = (MASK_BYTES / 2 / (s.p0 + s.rows)).clamp(MIN_BLOCK, s.rows.max(MIN_BLOCK));
        let mut t0 = 0;
        while t0 < s.rows {
            let t1 = (t0 + block).min(s.rows);
            // the positions any of these rows sees: first..=last
            let (first, last) = (range_of(sh, s, t0).0, range_of(sh, s, t1 - 1).1);
            let keys = last + 1 - first;
            let mask = self.mask(gpu, sh, s, t0, t1 - t0, first, keys)?;
            let (ty, k) = part(s.k, sh, first, keys);
            let (_, v) = part(s.v, sh, first, keys);
            gpu.attention(Attention {
                q: qkv,
                w,
                q0: s.x0 + t0,
                ty,
                k,
                v,
                mask: &mask,
                heads: sh.heads,
                kv_heads: sh.kv_heads,
                head_dim: sh.head_dim,
                scale: sh.scale,
                out: &mut out[(s.x0 + t0) * qd..(s.x0 + t1) * qd],
            })?;
            t0 = t1;
        }
        self.layers.fetch_add(1, Relaxed);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mask(
        &self,
        gpu: &Gpu,
        sh: &Shape,
        s: &Seq<'_>,
        t0: usize,
        rows: usize,
        first: usize,
        keys: usize,
    ) -> brahma_kernels::Result<Arc<DevMask>> {
        let key = (rows, keys, s.p0 + t0, sh.window);
        let mut held = self.mask.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((k, m)) = held.as_ref() {
            if *k == key {
                return Ok(m.clone());
            }
        }
        *held = None; // the old one's memory first
        let m = Arc::new(gpu.mask(rows, keys, |r| {
            let (lo, hi) = range_of(sh, s, t0 + r);
            lo - first..hi + 1 - first
        })?);
        *held = Some((key, m.clone()));
        Ok(m)
    }

    /// The pass is over: gives back its mask.
    pub(crate) fn done(&self) {
        self.layers.store(0, Relaxed);
        *self.mask.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
}

/// `n` positions of a cache from `first` on, as ggml's type and bytes.
fn part<'a>(kv: Kv<'a>, sh: &Shape, first: usize, n: usize) -> (gg::ggml_type, &'a [u8]) {
    let (ty, all) = match kv {
        Kv::F32(x) => (KvType::F32, bytes_of(x)),
        Kv::Packed(ty, b) => (ty, b),
    };
    let row = ty.bytes(sh.kv_heads * sh.head_dim);
    let t = match ty {
        KvType::F32 => gg::GGML_TYPE_F32,
        KvType::F16 => gg::GGML_TYPE_F16,
        KvType::Q8_0 => gg::GGML_TYPE_Q8_0,
        KvType::Q4_0 => gg::GGML_TYPE_Q4_0,
    };
    (t, &all[first * row..(first + n) * row])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::attend;

    fn rand(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    }

    /// The largest error of `b` against `a`, as a share of `a`'s root mean square.
    fn worst(a: &[f32], b: &[f32]) -> f32 {
        let rms = (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
        let e = a.iter().zip(b).map(|(x, y)| (x - y).abs());
        e.fold(0f32, f32::max) / rms
    }

    /// Every cache type, grouped heads, a window, a cache already filled, and rows that start
    /// beside another session's: ggml's attention and attn.rs agree, on ggml's CPU backend and on
    /// this machine's Metal GPU if it has one.
    #[test]
    fn a_devices_attention_matches_the_cpus() {
        for spec in ["ggml-cpu", "metal"] {
            match brahma_kernels::device::open(spec) {
                Ok(gpu) => matches(&gpu.unwrap()),
                Err(e) if spec == "metal" => println!("not checked on Metal: {e}"),
                Err(e) => panic!("{e}"),
            }
        }
    }

    fn matches(gpu: &Gpu) {
        let api = gpu.info().api.as_str();
        let mut seed = 7;
        for (heads, kv_heads, head_dim) in [(4, 4, 64), (8, 2, 128), (6, 3, 32)] {
            for (p0, rows, window) in [
                (0, 300, 0),
                (1000, 77, 0),
                (700, 200, 256),
                (900, 21, 0),
                (900, 5, 0),
            ] {
                let (qd, kvd, n) = (heads * head_dim, kv_heads * head_dim, p0 + rows);
                let w = qd + 2 * kvd;
                let sh = Shape {
                    heads,
                    kv_heads,
                    head_dim,
                    window,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                };
                let (k, v) = (rand(n * kvd, &mut seed), rand(n * kvd, &mut seed));
                let x0 = 3;
                let qkv = rand((x0 + rows) * w, &mut seed);
                for ty in [KvType::F32, KvType::F16, KvType::Q8_0, KvType::Q4_0] {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    let (k, v) = if ty == KvType::F32 {
                        (Kv::F32(&k), Kv::F32(&v))
                    } else {
                        ty.encode(&k, &mut kb);
                        ty.encode(&v, &mut vb);
                        (Kv::Packed(ty, &kb), Kv::Packed(ty, &vb))
                    };
                    let s = Seq { k, v, p0, rows, x0 };
                    let mut a = vec![0f32; (x0 + rows) * qd];
                    let mut b = a.clone();
                    let g = GpuAttn::new(None);
                    match g.attend(gpu, &sh, &s, &qkv, w, &mut b) {
                        Ok(()) => {}
                        // a virtual Mac's GPU can't multiply matrices
                        Err(e) if e.to_string().contains("no attention kernel") => {
                            println!("{api}: {e}");
                            return;
                        }
                        Err(e) => panic!("{api}: {e}"),
                    }
                    attend(&sh, &[s], &qkv, w, &mut a, 4);
                    assert!(b[..x0 * qd].iter().all(|&x| x == 0.0), "another's rows");
                    let e = worst(&a[x0 * qd..], &b[x0 * qd..]);
                    println!(
                        "{heads}/{kv_heads}x{head_dim} {p0}+{rows} window {window} {ty:?}: {e:.2e}"
                    );
                    // ggml's CPU backend quantizes the queries too for a block cache; GPUs don't
                    let blocks = matches!(ty, KvType::Q8_0 | KvType::Q4_0);
                    let most = if blocks && api == "ggml-cpu" {
                        0.3
                    } else {
                        0.02
                    };
                    assert!(e < most, "{ty:?} {heads}/{kv_heads}: {e}");
                }
            }
        }
    }
}
