// SPDX-License-Identifier: AGPL-3.0-only
//! Matrices and FFN blocks on a GPU (ggml's Metal, Vulkan, CUDA or ROCm backend).
//!
//! A [`DevMatrix`] is a weight matrix in a device's memory; on a device that shares the host's
//! memory (Apple silicon, Strix Halo and other APUs) it is the host bytes themselves, read in place,
//! so weights exist once in RAM. A [`DevFfn`] is a SwiGLU or ReLU² block (a routed expert, a shared
//! expert or a dense MLP) whose whole computation, products, activation and output norm, is one
//! piece of a device graph; [`run_ffns`] runs any number of them as one graph, one device sync.
//!
//! Formats: FP32, FP16, BF16 and the ggml block formats (Q8_0, Q6_K, Q5_K, Q4_K) go to the device as
//! they are. INT8 (qkern's packed blocks) has no GPU kernel: a host loading INT8 for a GPU uses
//! Q8_0, the same bits a weight. Results agree with the CPU kernels to the device's rounding
//! (GPUs multiply batches with FP16 activations), not bit for bit.
use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use brahma_ggml_sys as gg;
pub use gg::backend::{devices, DeviceInfo, COMPILED};
use gg::backend::{Device, Weight};

use crate::matrix::{Matrix, Weights};
use crate::store::{Error, Keep, Result};

fn derr(e: String) -> Error {
    Error::Format(e)
}

/// An opened GPU, shared by everything in the process that uses it.
#[derive(Clone)]
pub struct Gpu(Arc<Device>);

impl Gpu {
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    /// Whether it reads the host's memory in place (APUs; ggml reports Metal as a discrete GPU).
    pub fn shares_memory(&self) -> bool {
        self.0.info.integrated && self.0.info.host_ptr
    }

    /// Whether `bytes` more weights may be copied here for a model over the node's RAM budget. Metal's
    /// memory is the computer's own: half of what it offers stays free, and the experts past that run
    /// from their mapped files, which the system can drop. Another GPU has its own memory to fill.
    pub fn roomy(&self, bytes: usize) -> bool {
        self.0.info.api != "metal" || leaves_half(self.0.memory(), bytes)
    }

    /// The fewest rows an item needs to run here rather than on the CPU kernels
    /// (BRAHMA_GPU_MIN_ROWS, default 1: everything).
    pub fn min_rows(&self) -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("BRAHMA_GPU_MIN_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
        })
    }
}

/// Plain values as the bytes a device reads.
pub fn bytes_of<T: Copy>(x: &[T]) -> &[u8] {
    // SAFETY: any initialised f32 or u16 is valid bytes, and the slice is as long as `x`.
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, std::mem::size_of_val(x)) }
}

/// Which cached positions each row of an attention pass sees: [rows][keys] in FP16, in the device's
/// memory. Every layer of a pass has the same one.
pub struct DevMask {
    /// reads `_values` in place where it can, so it is dropped first
    w: Weight,
    _values: Vec<u16>,
    /// row r sees the first `causal` + r positions; 0: the rows see others
    causal: usize,
}

/// One session's rows in an attention pass (`Gpu::attention`).
pub struct Attention<'a> {
    /// [_][w]: a row's queries first ([heads][head_dim]), this session's rows from row `q0` on
    pub q: &'a [f32],
    pub w: usize,
    pub q0: usize,
    /// the cache as ggml's type `ty`, a position's [kv_heads][head_dim] back to back
    pub ty: gg::ggml_type,
    pub k: &'a [u8],
    pub v: &'a [u8],
    pub mask: &'a DevMask,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// [rows][heads][head_dim]
    pub out: &'a mut [f32],
}

impl Gpu {
    /// The mask of `rows` rows over `keys` positions, row r seeing positions sees(r) only.
    pub fn mask(
        &self,
        rows: usize,
        keys: usize,
        sees: impl Fn(usize) -> std::ops::Range<usize>,
    ) -> Result<DevMask> {
        const HIDDEN: u16 = 0xfc00; // -inf
        let mut values = vec![0u16; rows * keys];
        let mut causal = sees(0).end;
        for (r, row) in values.chunks_exact_mut(keys).enumerate() {
            let s = sees(r);
            if s.start > 0 || s.end != causal + r {
                causal = 0;
            }
            row[..s.start].fill(HIDDEN);
            row[s.end..].fill(HIDDEN);
        }
        // SAFETY: the mask keeps `values` for as long as the device's view of them.
        let w = unsafe {
            self.0
                .borrow(gg::GGML_TYPE_F16, rows, keys, bytes_of(&values))
        }
        .map_err(derr)?;
        Ok(DevMask {
            w,
            _values: values,
            causal,
        })
    }

    /// Attention of one session's rows over its cache, which the device reads where it lies if it
    /// can. Err when the device has no kernel for it or no memory: compute the rows elsewhere.
    pub fn attention(&self, a: Attention<'_>) -> Result<()> {
        let dev = &self.0;
        let kvd = a.kv_heads * a.head_dim;
        let keys = a.mask.w.k;
        // SAFETY: all three are dropped before this returns, and `a` borrows what they read.
        let (q, k, v) = unsafe {
            (
                dev.borrow(gg::GGML_TYPE_F32, a.q.len() / a.w, a.w, bytes_of(a.q)),
                dev.borrow(a.ty, keys, kvd, a.k),
                dev.borrow(a.ty, keys, kvd, a.v),
            )
        };
        let (q, k, v) = (q.map_err(derr)?, k.map_err(derr)?, v.map_err(derr)?);
        let mut g = dev.graph(16).map_err(derr)?;
        let y = g
            .attention(
                &q,
                a.q0,
                &k,
                &v,
                &a.mask.w,
                a.mask.causal,
                a.heads,
                a.head_dim,
                a.scale,
            )
            .map_err(derr)?;
        g.output(y, a.out).map_err(derr)?;
        g.run().map_err(derr)
    }
}

fn leaves_half((free, total): (usize, usize), bytes: usize) -> bool {
    free.saturating_sub(bytes) >= total / 2
}

#[cfg(test)]
#[test]
fn a_model_over_the_budget_takes_at_most_half_of_a_macs_gpu_memory() {
    let gb = 1usize << 30;
    assert!(leaves_half((10 * gb, 10 * gb), 5 * gb));
    assert!(!leaves_half((5 * gb, 10 * gb), 1), "half is in use");
    assert!(!leaves_half((gb, 10 * gb), 2 * gb), "more than is free");
}

#[cfg(test)]
#[test]
fn ggml_cpu_is_a_test_device_only_when_named() {
    // open("ggml-cpu") must return a Gpu whose info().api is exactly "ggml-cpu"
    let gpu = open("ggml-cpu").unwrap().unwrap();
    assert_eq!(gpu.info().api, "ggml-cpu");

    // open("auto") must never return a device whose api is "ggml-cpu"
    let auto_gpu = open("auto").unwrap();
    if let Some(g) = &auto_gpu {
        assert_ne!(g.info().api, "ggml-cpu", "auto must never select ggml-cpu");
    }
}

static OPEN: Mutex<Vec<Gpu>> = Mutex::new(Vec::new());

/// The GPU `spec` names: "cpu" or "off" (None), "auto" (the best GPU, None if there is none),
/// "ggml-cpu" (ggml's own CPU backend, a test device only when named explicitly), "metal", "vulkan",
/// "cuda", "rocm", or "<api>:<index>" (an error if it isn't there).
/// A device is opened once per process and shared.
pub fn open(spec: &str) -> Result<Option<Gpu>> {
    let s = spec.trim().to_ascii_lowercase();
    if s == "cpu" || s == "off" || s == "none" {
        return Ok(None);
    }
    // "auto" must never select ggml-cpu; let backend::find handle it
    let info = match gg::backend::find(&s) {
        Ok(i) => i,
        Err(_) if s == "auto" => return Ok(None),
        Err(e) => return Err(derr(e)),
    };
    let mut open = OPEN.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(g) = open.iter().find(|g| g.0.info.name == info.name) {
        return Ok(Some(g.clone()));
    }
    let g = Gpu(Arc::new(Device::open(info).map_err(derr)?));
    open.push(g.clone());
    Ok(Some(g))
}

static DEFAULT: Mutex<Option<Option<Gpu>>> = Mutex::new(None);

/// The process's GPU for experts: set by `set_default`, else BRAHMA_GPU (unset: the CPU). Expert
/// loaders put experts there: brahma-expertd always, brahma._native when asked (`gpu=True`).
pub fn default_gpu() -> Option<Gpu> {
    let mut d = DEFAULT.lock().unwrap_or_else(|p| p.into_inner());
    if d.is_none() {
        // unset is the CPU: the node exports its --gpu (default auto) before brahma-expertd starts,
        // and tests and tools stay on the exact CPU kernels unless they ask
        let spec = std::env::var("BRAHMA_GPU").unwrap_or_else(|_| "cpu".into());
        *d = Some(open(&spec).unwrap_or_else(|e| {
            eprintln!("brahma: BRAHMA_GPU={spec}: {e}; experts stay on the CPU");
            None
        }));
    }
    d.clone().unwrap()
}

/// Sets the process's GPU (`open`'s spec); an error leaves the previous choice.
pub fn set_default(spec: &str) -> Result<Option<Gpu>> {
    let g = open(spec)?;
    *DEFAULT.lock().unwrap_or_else(|p| p.into_inner()) = Some(g.clone());
    Ok(g)
}

/// Puts `e` on the process's GPU if there is one. -> None (on the GPU, or no GPU) or why it
/// stays on the CPU.
pub fn place(e: &mut crate::Expert) -> Option<String> {
    let g = default_gpu()?;
    e.to_gpu(&g).err().map(|x| x.to_string())
}

/// A matrix's weights in ggml's row layout: type, bytes, and what keeps borrowed bytes alive
/// (None: the bytes are a converted copy). None for INT8 (qkern's blocks have no GPU kernel).
fn ggml_rows(m: &Matrix) -> Option<(gg::ggml_type, Cow<'_, [u8]>, Option<Keep>)> {
    fn bytes<T: Copy>(s: &crate::Store<T>) -> Cow<'_, [u8]> {
        Cow::Borrowed(unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.nbytes()) })
    }
    Some(match &m.w {
        Weights::F32Rows(s) => (gg::GGML_TYPE_F32, bytes(s), Some(s.keep())),
        // [k][n]: transposed into rows (a copy)
        Weights::F32KMajor(s) => {
            let (n, k, v) = (m.n, m.k, s.as_slice());
            let mut out = Vec::with_capacity(n * k * 4);
            for j in 0..n {
                for i in 0..k {
                    out.extend_from_slice(&v[i * n + j].to_le_bytes());
                }
            }
            (gg::GGML_TYPE_F32, Cow::Owned(out), None)
        }
        // an FP16 file read as BF16 on the CPU: the device takes the FP16 values as they are
        Weights::F16Rows(s) | Weights::F16AsBf16(s) => {
            (gg::GGML_TYPE_F16, bytes(s), Some(s.keep()))
        }
        Weights::Bf16Rows(s) | Weights::Bf16Mmla(s) => {
            (gg::GGML_TYPE_BF16, bytes(s), Some(s.keep()))
        }
        Weights::Ggml {
            dtype,
            data,
            pk: None,
            ..
        } => (dtype.ggml()?, bytes(data), Some(data.keep())),
        // interleaved for this CPU's kernels: a device reads plain rows (a copy)
        Weights::Ggml { dtype, .. } => (dtype.ggml()?, m.ggml_bytes()?, None),
        Weights::Q8 { .. } => return None,
    })
}

/// A weight matrix in a GPU's memory.
pub struct DevMatrix {
    // dropped before `_keep` and `gpu`: the device may be reading the kept bytes in place
    w: Weight,
    _keep: Option<Keep>,
    gpu: Gpu,
    pub n: usize,
    pub k: usize,
}

impl DevMatrix {
    /// `m` on `gpu`, or why not (a layout or format the device has no kernel for, or no memory).
    pub fn new(gpu: &Gpu, m: &Matrix) -> Result<DevMatrix> {
        Self::slice(gpu, m, 0, m.n)
    }

    /// Rows `r0..r0+n` of `m` (gate or up of a fused gate+up matrix).
    fn slice(gpu: &Gpu, m: &Matrix, r0: usize, n: usize) -> Result<DevMatrix> {
        let (t, b, keep) = ggml_rows(m).ok_or_else(|| {
            derr(format!(
                "{} weights have no GPU kernel (use q8_0 on a GPU host)",
                m.dtype().name()
            ))
        })?;
        let rb = gg::row_bytes(t, m.k);
        let b = &b[r0 * rb..(r0 + n) * rb];
        match keep {
            Some(keep) => Self::rows(gpu, t, n, m.k, b, keep),
            None => {
                let w = gpu.0.upload(t, n, m.k, b).map_err(derr)?;
                Ok(DevMatrix {
                    w,
                    _keep: None,
                    gpu: gpu.clone(),
                    n,
                    k: m.k,
                })
            }
        }
    }

    /// FP32 values (a norm weight) as an `n` x `k` matrix.
    fn f32s(gpu: &Gpu, v: &[f32], n: usize, k: usize) -> Result<DevMatrix> {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let w = gpu.0.upload(gg::GGML_TYPE_F32, n, k, &b).map_err(derr)?;
        Ok(DevMatrix {
            w,
            _keep: None,
            gpu: gpu.clone(),
            n,
            k,
        })
    }

    fn rows(
        gpu: &Gpu,
        t: gg::ggml_type,
        n: usize,
        k: usize,
        b: &[u8],
        keep: Keep,
    ) -> Result<DevMatrix> {
        // SAFETY: `keep` holds `b` alive and unchanged for as long as this DevMatrix (Store's
        // contract), and `w` is dropped first.
        let w = unsafe { gpu.0.upload_shared(t, n, k, b) }.map_err(derr)?;
        let keep = w.shared.then_some(keep);
        Ok(DevMatrix {
            w,
            _keep: keep,
            gpu: gpu.clone(),
            n,
            k,
        })
    }

    /// Bytes of the weights.
    pub fn nbytes(&self) -> usize {
        self.w.nbytes
    }

    /// Bytes of device memory (0 when it reads host memory in place).
    pub fn device_bytes(&self) -> usize {
        if self.w.shared {
            0
        } else {
            self.w.nbytes
        }
    }

    /// out [m][n] = x [m][k] · wᵀ on the device.
    pub fn linear(&self, x: &[f32], m: usize, out: &mut [f32]) -> Result<()> {
        self.gpu
            .0
            .mul_mats(&mut [gg::backend::Product {
                w: &self.w,
                x,
                m,
                out,
            }])
            .map_err(derr)
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }
}

/// A SwiGLU (gate, up, down) or ReLU² (up, down, output RMSNorm) block on a GPU.
pub struct DevFfn {
    gate: Option<DevMatrix>,
    up: DevMatrix,
    down: DevMatrix,
    norm: Option<(DevMatrix, f32)>,
    pub hidden: usize,
    pub ffn: usize,
}

impl DevFfn {
    /// From a fused gate+up matrix (`glu`: gate rows then up rows; else up only), the down matrix
    /// and the optional output norm.
    pub fn new(
        gpu: &Gpu,
        gu: &Matrix,
        down: &Matrix,
        glu: bool,
        norm: Option<(&[f32], f32)>,
    ) -> Result<DevFfn> {
        let ffn = if glu { gu.n / 2 } else { gu.n };
        let (gate, up) = if glu {
            (
                Some(DevMatrix::slice(gpu, gu, 0, ffn)?),
                DevMatrix::slice(gpu, gu, ffn, ffn)?,
            )
        } else {
            (None, DevMatrix::new(gpu, gu)?)
        };
        let norm = match norm {
            Some((w, eps)) => Some((DevMatrix::f32s(gpu, w, 1, w.len())?, eps)),
            None => None,
        };
        Ok(DevFfn {
            gate,
            up,
            down: DevMatrix::new(gpu, down)?,
            norm,
            hidden: gu.k,
            ffn,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        &self.up.gpu
    }

    pub fn nbytes(&self) -> usize {
        self.gate.as_ref().map_or(0, |g| g.nbytes()) + self.up.nbytes() + self.down.nbytes()
    }

    pub fn device_bytes(&self) -> usize {
        self.gate.as_ref().map_or(0, |g| g.device_bytes())
            + self.up.device_bytes()
            + self.down.device_bytes()
    }
}

/// One block's rows: out [m][hidden] = ffn(x [m][hidden]).
pub struct FfnJob<'a> {
    pub ffn: &'a DevFfn,
    pub x: &'a [f32],
    pub m: usize,
    pub out: &'a mut [f32],
}

/// Rows of blocks that run side by side: enough to fill a GPU, and a bound on the memory their
/// steps' results take.
const TOGETHER: usize = 8192;

/// Every job as one graph on their (common) GPU.
pub fn run_ffns(jobs: &mut [FfnJob<'_>]) -> Result<()> {
    let Some(first) = jobs.first() else {
        return Ok(());
    };
    let gpu = first.ffn.gpu().0.clone();
    if jobs.iter().any(|j| !Arc::ptr_eq(&j.ffn.gpu().0, &gpu)) {
        return Err(derr("run_ffns: blocks on different GPUs".into()));
    }
    for j in jobs.iter() {
        let h = j.ffn.hidden;
        if j.m == 0 || j.x.len() != j.m * h || j.out.len() != j.m * h {
            return Err(Error::Shape(format!(
                "ffn job: {} inputs, {} outputs for {} rows of {h}",
                j.x.len(),
                j.out.len(),
                j.m
            )));
        }
    }
    let mut g = gpu.graph(12 * jobs.len()).map_err(derr)?;
    // The same step of many blocks side by side, so that the GPU runs them at once: block after
    // block, it would wait for each step of each one.
    let mut rest = jobs;
    while !rest.is_empty() {
        let mut rows = 0;
        let n = rest
            .iter()
            .take_while(|j| {
                let first = rows == 0;
                rows += j.m;
                first || rows <= TOGETHER
            })
            .count();
        let (now, later) = std::mem::take(&mut rest).split_at_mut(n);
        rest = later;
        let mut acts = Vec::with_capacity(n);
        for j in now.iter() {
            let f = j.ffn;
            let x = g.input(j.x, f.hidden, j.m).map_err(derr)?;
            let wu = g.weight(&f.up.w);
            let u = g.mul_mat(wu, x);
            g.next(u);
            let gt = f.gate.as_ref().map(|gate| {
                let wg = g.weight(&gate.w);
                let gt = g.mul_mat(wg, x);
                g.next(gt);
                gt
            });
            acts.push((u, gt));
        }
        for (u, gt) in acts.iter_mut() {
            let a = match *gt {
                Some(gt) => g.silu(gt),
                None => g.relu(*u),
            };
            g.next(a);
            *gt = gt.map(|_| a);
            if gt.is_none() {
                *u = a;
            }
        }
        for (u, gt) in acts.iter_mut() {
            *u = match *gt {
                Some(s) => g.mul(s, *u),
                None => g.sqr(*u),
            };
            g.next(*u);
        }
        for (j, (a, _)) in now.iter_mut().zip(acts) {
            let f = j.ffn;
            let wd = g.weight(&f.down.w);
            let mut y = g.mul_mat(wd, a);
            if let Some((n, eps)) = &f.norm {
                y = g.rms_norm(y, *eps);
                let wn = g.weight(&n.w);
                y = g.mul(y, wn);
            }
            g.output(y, &mut *j.out).map_err(derr)?;
        }
    }
    g.run().map_err(derr)
}

/// Attention against the textbook sum over the keys, on ggml's CPU backend and on this machine's
/// Metal GPU if it has one that multiplies matrices (a virtual Mac's may not).
#[cfg(test)]
#[test]
fn attention_matches_the_textbook_on_every_device_here() {
    let (heads, kv_heads, hd, p0, rows) = (4usize, 2usize, 64usize, 200usize, 40usize);
    let (qd, kvd, keys) = (heads * hd, kv_heads * hd, p0 + rows);
    let mut seed = 7u64;
    let mut rand = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    };
    let (q, k, v) = (rand(rows * qd), rand(keys * kvd), rand(keys * kvd));
    // as a cache holds them: FP16
    let half = |x: &[f32]| -> Vec<u16> { x.iter().map(|&x| crate::conv::f32_to_f16(x)).collect() };
    let (kh, vh) = (half(&k), half(&v));
    let scale = 1.0 / (hd as f32).sqrt();
    // every row from the first key on, or only the last `window` of them
    let first = |window: usize, r: usize| (p0 + r + 1).saturating_sub(window);
    let textbook = |window: usize| {
        let mut want = vec![0f32; rows * qd];
        for r in 0..rows {
            for h in 0..heads {
                let (qh, g) = (&q[r * qd + h * hd..][..hd], h / (heads / kv_heads));
                let at = |x: &[f32], j: usize, d: usize| x[j * kvd + g * hd + d];
                let score = |j| (0..hd).map(|d| qh[d] * at(&k, j, d)).sum::<f32>() * scale;
                let from = first(window, r);
                let p: Vec<f32> = (from..=p0 + r).map(|j| score(j).exp()).collect();
                let sum: f32 = p.iter().sum();
                for d in 0..hd {
                    want[r * qd + h * hd + d] = (from..=p0 + r)
                        .map(|j| p[j - from] * at(&v, j, d))
                        .sum::<f32>()
                        / sum;
                }
            }
        }
        want
    };
    for spec in ["ggml-cpu", "metal"] {
        let gpu = match open(spec) {
            Ok(g) => g.unwrap(),
            Err(e) if spec == "metal" => return println!("not checked on Metal: {e}"),
            Err(e) => panic!("{e}"),
        };
        for (window, ty, k, v) in [
            (keys, gg::GGML_TYPE_F32, bytes_of(&k), bytes_of(&v)),
            (keys, gg::GGML_TYPE_F16, bytes_of(&kh), bytes_of(&vh)),
            (100, gg::GGML_TYPE_F16, bytes_of(&kh), bytes_of(&vh)),
        ] {
            let want = textbook(window);
            let mask = gpu
                .mask(rows, keys, |r| first(window, r)..p0 + r + 1)
                .unwrap();
            assert_eq!(mask.causal, if window == keys { p0 + 1 } else { 0 });
            let mut out = vec![0f32; rows * qd];
            match gpu.attention(Attention {
                q: &q,
                w: qd,
                q0: 0,
                ty,
                k,
                v,
                mask: &mask,
                heads,
                kv_heads,
                head_dim: hd,
                scale,
                out: &mut out,
            }) {
                Ok(()) => {}
                Err(e) if spec == "metal" && e.to_string().contains("no attention kernel") => {
                    return println!("not checked on Metal: {e}")
                }
                Err(e) => panic!("{spec}: {e}"),
            }
            let rms = (want.iter().map(|x| x * x).sum::<f32>() / want.len() as f32).sqrt();
            let gap = want.iter().zip(&out).map(|(a, b)| (a - b).abs());
            let worst = gap.fold(0f32, f32::max) / rms;
            println!("{spec}, type {ty}, window {window}: worst {worst:.1e}");
            assert!(worst < 0.02, "{spec}, type {ty}, window {window}: {worst}");
        }
    }
}
