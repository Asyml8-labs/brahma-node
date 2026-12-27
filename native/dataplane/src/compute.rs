// SPDX-License-Identifier: AGPL-3.0-only
//! Expert math behind a trait, so the server does not depend on which kernels are linked.
//!
//! `LayerCompute::swiglu` runs one expert on `rows` input rows (a version 2 ReLU² expert takes
//! `relu2` below, in every implementation). SwiGLU:
//! `out = (silu(x @ gate.T) * (x @ up.T)) @ down.T`, with `gu = [gate; up]` ([2F, H]) and
//! `down` ([H, F]). Every row is computed on its own, so a row's answer does not depend on which
//! other rows share the call (batched decode needs that; see `ExpertKernel.rows` in kernels.py).
//! An expert whose model clamps its SwiGLU (`ExpertWeights::swiglu_limit`, DeepSeek-V4) has its
//! gate clamped to <= limit and up to [-limit, limit] before SiLU(gate) * up, in every
//! implementation (`brahma_kernels::conv::clamp_glu`); brahma-kernels keeps such experts off the GPU.
//!
//! `Native` is what the server runs: brahma-kernels (native/kernels) for weights in its layout,
//! one thread per call (the server's pool runs a layer's experts side by side), and Accelerate
//! for FP32 on macOS. `Reference` is plain Rust, kept as the check the others are tested against.

use brahma_kernels::conv::clamp_glu;
use half::slice::HalfFloatSliceExt;

use crate::store::{ExpertWeights, Weights};

pub trait LayerCompute: Send + Sync {
    fn name(&self) -> &'static str;
    /// `x` is `[rows, H]`, `out` is `[rows, H]`, both row-major FP32.
    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String>;
}

/// brahma-kernels, Accelerate (FP32 on macOS) or the reference path, by the weights' layout.
#[derive(Default)]
pub struct Native;

fn kernel_opts(w: &ExpertWeights) -> brahma_kernels::Opts {
    static OPTS: std::sync::OnceLock<brahma_kernels::Opts> = std::sync::OnceLock::new();
    // one thread: runs inline on the calling pool thread, nothing is spawned
    brahma_kernels::Opts {
        swiglu_limit: w.swiglu_limit,
        ..*OPTS.get_or_init(|| brahma_kernels::Opts::threads(1))
    }
}

impl LayerCompute for Native {
    fn name(&self) -> &'static str {
        if cfg!(target_os = "macos") {
            "brahma-kernels+accelerate"
        } else {
            "brahma-kernels"
        }
    }

    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        match &w.weights {
            Weights::Kernel(e) => e
                .forward(x, rows, out, &kernel_opts(w))
                .map_err(|e| e.to_string()),
            #[cfg(target_os = "macos")]
            Weights::F32 { .. } => accelerate::Accelerate.swiglu(w, x, rows, out),
            _ => Reference.swiglu(w, x, rows, out),
        }
    }
}

#[derive(Default)]
pub struct Reference;

/// A version 2 expert, row by row: `y = relu(x @ up.T)² @ down.T`, then the output RMSNorm
/// `y * (1 / sqrt(mean(y²) + eps)) * norm`, all in FP32 (`model.expert_forward`).
#[allow(clippy::too_many_arguments)]
fn relu2(
    up_t: &[f32],
    down_t: &[f32],
    norm: &[f32],
    eps: f32,
    h: usize,
    f: usize,
    x: &[f32],
    rows: usize,
    out: &mut [f32],
) {
    let mut hid = vec![0f32; f];
    for r in 0..rows {
        let xr = &x[r * h..(r + 1) * h];
        let o = &mut out[r * h..(r + 1) * h];
        hid.iter_mut().for_each(|v| *v = 0.0);
        for (i, xi) in xr.iter().enumerate() {
            axpy(*xi, &up_t[i * f..(i + 1) * f], &mut hid);
        }
        o.iter_mut().for_each(|v| *v = 0.0);
        for (k, a) in hid.iter().enumerate() {
            let a = a.max(0.0);
            axpy(a * a, &down_t[k * h..(k + 1) * h], o);
        }
        let ms = o.iter().map(|v| v * v).sum::<f32>() / h as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for (v, n) in o.iter_mut().zip(norm) {
            *v = *v * inv * n;
        }
    }
}

/// `acc + a * b`, fused where the target has FMA in its baseline (aarch64); a plain multiply-add
/// elsewhere (x86-64 without `-C target-feature=+fma` would make `mul_add` a libm call).
#[inline(always)]
fn fma(a: f32, b: f32, acc: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, acc)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        acc + a * b
    }
}

/// `y += a * w` over a contiguous row: independent lanes, so the compiler vectorises it.
#[inline]
fn axpy(a: f32, w: &[f32], y: &mut [f32]) {
    for (yv, wv) in y.iter_mut().zip(w) {
        *yv = fma(a, *wv, *yv);
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [0f32; L];
    let (ac, ar) = a.split_at(a.len() / L * L);
    let (bc, br) = b.split_at(ac.len());
    for (x, y) in ac.chunks_exact(L).zip(bc.chunks_exact(L)) {
        for i in 0..L {
            acc[i] = fma(x[i], y[i], acc[i]);
        }
    }
    let mut s = 0f32;
    for w in (0..L).step_by(2) {
        s += acc[w] + acc[w + 1];
    }
    for (x, y) in ar.iter().zip(br) {
        s = fma(*x, *y, s);
    }
    s
}

/// SiLU as torch computes it on CPU, `x / (1 + exp(-x))`, with torch's vectorised exp (Sleef
/// `expf_u10`, `exp_sleef`), so experts give torch's bits where the matmuls do too.
#[inline]
pub(crate) fn silu(v: f32) -> f32 {
    v / (1.0 + exp_sleef(-v))
}

/// Sleef's `xexpf` (u10), the exp behind torch's `Vectorized<float>::exp` (ATen links Sleef on
/// aarch64 and x86-64): Cody-Waite reduction by ln 2 in two parts, a degree-6 polynomial with fused
/// multiply-adds, scaling by 2^q in two steps, 0 below -104 and infinity above 100.
#[inline]
#[allow(clippy::excessive_precision)] // Sleef's literals, as written there
pub fn exp_sleef(d: f32) -> f32 {
    const R_LN2: f32 = std::f32::consts::LOG2_E;
    const L2U: f32 = 0.693_145_751_953_125;
    const L2L: f32 = 1.428_606_765_330_187_045e-6;
    let q = (d * R_LN2).round_ties_even() as i32;
    let qf = q as f32;
    let mut s = fma(qf, -L2U, d);
    s = fma(qf, -L2L, s);
    let mut u = 0.000_198_527_617_612_853_646_278_381_f32;
    u = fma(u, s, 0.001_393_043_552_525_341_510_772_71);
    u = fma(u, s, 0.008_333_360_776_305_198_669_433_59);
    u = fma(u, s, 0.041_666_485_369_205_474_853_515_6);
    u = fma(u, s, 0.166_666_671_633_720_397_949_219);
    u = fma(u, s, 0.5);
    u = 1.0 + fma(s * s, u, s);
    let pow2i = |e: i32| f32::from_bits(((e + 0x7f) << 23) as u32);
    u = u * pow2i(q >> 1) * pow2i(q - (q >> 1));
    if d < -104.0 {
        0.0
    } else if d > 100.0 {
        f32::INFINITY
    } else {
        u
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

impl LayerCompute for Reference {
    fn name(&self) -> &'static str {
        "reference"
    }

    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        let (h, f, lim) = (w.hidden, w.ffn, w.swiglu_limit);
        assert_eq!(x.len(), rows * h);
        assert_eq!(out.len(), rows * h);
        if let Weights::Kernel(_) = &w.weights {
            return Err("the reference kernel takes the reference layout".into());
        }
        if let Weights::Relu2 {
            up_t,
            down_t,
            norm,
            eps,
        } = &w.weights
        {
            relu2(up_t, down_t, norm, *eps, h, f, x, rows, out);
            return Ok(());
        }
        SCRATCH.with(|s| {
            let (hid, row) = &mut *s.borrow_mut();
            hid.resize(2 * f, 0.0);
            row.resize(h.max(f), 0.0);
            for r in 0..rows {
                let xr = &x[r * h..(r + 1) * h];
                let o = &mut out[r * h..(r + 1) * h];
                match &w.weights {
                    Weights::F32 { gu_t, down_t } => {
                        hid.iter_mut().for_each(|v| *v = 0.0);
                        for (i, xi) in xr.iter().enumerate() {
                            axpy(*xi, &gu_t[i * 2 * f..(i + 1) * 2 * f], hid);
                        }
                        o.iter_mut().for_each(|v| *v = 0.0);
                        for k in 0..f {
                            let (g, u) = clamp_glu(hid[k], hid[f + k], lim);
                            axpy(silu(g) * u, &down_t[k * h..(k + 1) * h], o);
                        }
                    }
                    Weights::Kernel(_) | Weights::Relu2 { .. } => unreachable!("handled above"),
                    Weights::F16 { .. } => {
                        let gu = w.gu_f16().unwrap();
                        let down = w.down_f16().unwrap();
                        let buf = &mut row[..h];
                        for j in 0..2 * f {
                            gu[j * h..(j + 1) * h].convert_to_f32_slice(buf);
                            hid[j] = dot_f32(xr, buf);
                        }
                        for k in 0..f {
                            let (g, u) = clamp_glu(hid[k], hid[f + k], lim);
                            hid[k] = silu(g) * u;
                        }
                        let buf = &mut row[..f];
                        for (i, ov) in o.iter_mut().enumerate() {
                            down[i * f..(i + 1) * f].convert_to_f32_slice(buf);
                            *ov = dot_f32(&hid[..f], buf);
                        }
                    }
                }
            }
        });
        Ok(())
    }
}

/// macOS: FP32 experts through Accelerate's `cblas_sgemm`, the BLAS torch's FP32 ExpertKernel
/// calls on this platform (it runs on the AMX units), with torch's layout: `h = x @ gu_t`
/// ([rows, H] x [H, 2F]), then `out = act @ down_t` ([rows, F] x [F, H]), one call per item as
/// the Python node computes an item. FP16 experts use the reference path.
#[cfg(target_os = "macos")]
pub mod accelerate {
    use super::{LayerCompute, Reference};
    use crate::store::{ExpertWeights, Weights};

    const ROW_MAJOR: i32 = 101;
    const NO_TRANS: i32 = 111;

    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        fn cblas_sgemm(
            order: i32,
            ta: i32,
            tb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    fn sgemm(m: usize, n: usize, k: usize, a: &[f32], b: &[f32], c: &mut [f32]) {
        assert!(a.len() >= m * k && b.len() >= k * n && c.len() >= m * n);
        // SAFETY: the slices hold the row-major matrices of the sizes passed (checked above)
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                NO_TRANS,
                m as i32,
                n as i32,
                k as i32,
                1.0,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                n as i32,
                0.0,
                c.as_mut_ptr(),
                n as i32,
            )
        }
    }

    thread_local! {
        static HID: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    #[derive(Default)]
    pub struct Accelerate;

    impl LayerCompute for Accelerate {
        fn name(&self) -> &'static str {
            "accelerate"
        }

        fn swiglu(
            &self,
            w: &ExpertWeights,
            x: &[f32],
            rows: usize,
            out: &mut [f32],
        ) -> Result<(), String> {
            let Weights::F32 { gu_t, down_t } = &w.weights else {
                return Reference.swiglu(w, x, rows, out);
            };
            let (h, f) = (w.hidden, w.ffn);
            assert_eq!(x.len(), rows * h);
            assert_eq!(out.len(), rows * h);
            HID.with(|s| {
                let hid = &mut *s.borrow_mut();
                hid.resize(rows * 2 * f, 0.0);
                sgemm(rows, 2 * f, h, x, gu_t, hid);
                let mut act = vec![0f32; rows * f];
                for r in 0..rows {
                    let hr = &hid[r * 2 * f..(r + 1) * 2 * f];
                    for k in 0..f {
                        let (g, u) = super::clamp_glu(hr[k], hr[f + k], w.swiglu_limit);
                        act[r * f + k] = super::silu(g) * u;
                    }
                }
                sgemm(rows, h, f, &act, down_t, out);
            });
            Ok(())
        }
    }
}

/// The compute the server uses (`Native`).
pub fn default_compute() -> Box<dyn LayerCompute> {
    Box::new(Native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{open_expert_as, write_expert, Layout, Precision};
    use half::f16;

    fn naive(gu: &[f32], down: &[f32], h: usize, f: usize, x: &[f32]) -> Vec<f32> {
        naive_clamped(gu, down, h, f, x, 0.0)
    }

    /// FP64 SwiGLU, the gate clamped to <= lim and up to [-lim, lim] when lim > 0.
    fn naive_clamped(
        gu: &[f32],
        down: &[f32],
        h: usize,
        f: usize,
        x: &[f32],
        lim: f64,
    ) -> Vec<f32> {
        let mut a = vec![0f64; f];
        for k in 0..f {
            let mut g: f64 = (0..h).map(|j| x[j] as f64 * gu[k * h + j] as f64).sum();
            let mut u: f64 = (0..h)
                .map(|j| x[j] as f64 * gu[(f + k) * h + j] as f64)
                .sum();
            if lim > 0.0 {
                (g, u) = (g.min(lim), u.clamp(-lim, lim));
            }
            a[k] = g / (1.0 + (-g).exp()) * u;
        }
        (0..h)
            .map(|i| (0..f).map(|k| a[k] * down[i * f + k] as f64).sum::<f64>() as f32)
            .collect()
    }

    #[test]
    fn relu2_matches_python_expert_forward() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("e.safetensors");
        crate::store::tests::relu2_sample(&p);
        let x = [0.3f32, -0.7, 1.1, 0.2, 1.0, 2.0, -0.5, 0.0];
        // brahma.kernels.expert_forward on the same file and rows
        let want = [
            1.3405119,
            0.22341865,
            -0.8936746,
            1.3405119,
            1.3201852,
            0.22003086,
            -0.88012344,
            1.3201852,
        ];
        for layout in [Layout::Reference, Layout::Native] {
            // the reference layout runs on both; brahma-kernels' FP16 ReLU² only natively
            let w = open_expert_as("L0.E0", &p, Precision::Fp16, None, layout).unwrap();
            let mut computes = vec![default_compute()];
            if layout == Layout::Reference {
                computes.push(Box::new(Reference) as Box<dyn LayerCompute>);
            }
            for c in computes {
                let mut out = [0f32; 8];
                c.swiglu(&w, &x, 2, &mut out).unwrap();
                for (a, b) in out.iter().zip(want) {
                    assert!((a - b).abs() < 1e-5, "{}: {a} vs {b}", c.name());
                }
            }
        }
    }

    /// DeepSeek-V4's SwiGLU clamp, set per expert (`swiglu_limit`), in every layout and precision:
    /// the clamped FP64 answer, and not the unclamped one.
    #[test]
    fn swiglu_limit_clamps_every_layout() {
        let (h, f, lim) = (96, 64, 0.05f32);
        let mut s = 7u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.5
        };
        let gu: Vec<f16> = (0..2 * f * h).map(|_| f16::from_f32(rnd())).collect();
        let down: Vec<f16> = (0..h * f).map(|_| f16::from_f32(rnd())).collect();
        let x: Vec<f32> = (0..2 * h).map(|_| 4.0 * rnd()).collect();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("e.safetensors");
        write_expert(&p, h, f, &gu, &down).unwrap();
        let guf: Vec<f32> = gu.iter().map(|v| v.to_f32()).collect();
        let downf: Vec<f32> = down.iter().map(|v| v.to_f32()).collect();
        let rows = |lim: f64| -> Vec<f32> {
            (0..2)
                .flat_map(|r| naive_clamped(&guf, &downf, h, f, &x[r * h..(r + 1) * h], lim))
                .collect()
        };
        let (want, plain) = (rows(lim as f64), rows(0.0));
        let rel = |a: &[f32], b: &[f32]| {
            let n = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            n / b.iter().fold(0f32, |m, v| m.max(v.abs()))
        };
        assert!(rel(&plain, &want) > 0.1, "the clamp must bind");
        let cases: Vec<(Layout, Precision, Box<dyn LayerCompute>, f32)> = vec![
            (
                Layout::Reference,
                Precision::Fp32,
                Box::new(Reference),
                1e-5,
            ),
            (
                Layout::Reference,
                Precision::Fp16,
                Box::new(Reference),
                1e-5,
            ),
            (Layout::Native, Precision::Fp32, default_compute(), 1e-5),
            (Layout::Native, Precision::Fp16, default_compute(), 1e-5),
            (Layout::Native, Precision::Bf16, default_compute(), 3e-2),
            (Layout::Native, Precision::Int8, default_compute(), 3e-2),
        ];
        for (layout, prec, c, tol) in cases {
            let mut w = open_expert_as("L0.E0", &p, prec, None, layout).unwrap();
            w.swiglu_limit = lim;
            let mut out = vec![0f32; 2 * h];
            c.swiglu(&w, &x, 2, &mut out).unwrap();
            assert!(
                rel(&out, &want) < tol,
                "{prec:?} {layout:?}: {}",
                rel(&out, &want)
            );
        }
    }

    #[test]
    fn matches_f64_and_rows_are_independent() {
        // odd shapes for the paths that take any shape, 32-blocks for INT8
        for (h, f) in [(67, 19), (96, 64)] {
            check_shape(h, f);
        }
    }

    fn check_shape(h: usize, f: usize) {
        let mut s = 1u64;
        let mut rnd = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 0.5
        };
        let gu: Vec<f16> = (0..2 * f * h).map(|_| f16::from_f32(rnd())).collect();
        let down: Vec<f16> = (0..h * f).map(|_| f16::from_f32(rnd())).collect();
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("e.safetensors");
        write_expert(&p, h, f, &gu, &down).unwrap();
        let x: Vec<f32> = (0..3 * h).map(|_| rnd()).collect();
        let guf: Vec<f32> = gu.iter().map(|v| v.to_f32()).collect();
        let downf: Vec<f32> = down.iter().map(|v| v.to_f32()).collect();
        let scale = downf.iter().fold(0f32, |m, v| m.max(v.abs()));
        let cases: Vec<(Layout, Precision, Box<dyn LayerCompute>, f32)> = vec![
            (
                Layout::Reference,
                Precision::Fp32,
                Box::new(Reference),
                1e-4,
            ),
            (
                Layout::Reference,
                Precision::Fp16,
                Box::new(Reference),
                1e-4,
            ),
            (Layout::Native, Precision::Fp32, default_compute(), 1e-4),
            (Layout::Native, Precision::Fp16, default_compute(), 1e-4),
            (Layout::Native, Precision::Bf16, default_compute(), 3e-2),
            (Layout::Native, Precision::Int8, default_compute(), 6e-2),
        ];
        for (layout, prec, c, tol) in cases {
            if prec == Precision::Int8 && (h % 32 != 0 || f % 32 != 0) {
                assert!(open_expert_as("L0.E0", &p, prec, None, layout).is_err());
                continue;
            }
            let w = open_expert_as("L0.E0", &p, prec, None, layout).unwrap();
            let mut out = vec![0f32; 3 * h];
            c.swiglu(&w, &x, 3, &mut out).unwrap();
            for r in 0..3 {
                let want = naive(&guf, &downf, h, f, &x[r * h..(r + 1) * h]);
                for (a, b) in out[r * h..(r + 1) * h].iter().zip(&want) {
                    assert!(
                        (a - b).abs() < tol * scale.max(1.0),
                        "{prec:?} {layout:?}: {a} vs {b}"
                    );
                }
                let mut one = vec![0f32; h];
                c.swiglu(&w, &x[r * h..(r + 1) * h], 1, &mut one).unwrap();
                let accelerate = cfg!(target_os = "macos")
                    && prec == Precision::Fp32
                    && layout == Layout::Native;
                if !accelerate {
                    // a row's answer does not depend on the other rows of the call, bit for bit
                    assert_eq!(&one[..], &out[r * h..(r + 1) * h], "{prec:?} {layout:?}");
                }
            }
        }
    }
}
