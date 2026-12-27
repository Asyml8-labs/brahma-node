// SPDX-License-Identifier: AGPL-3.0-only
//! Naive reference implementations (f64 sums), for tests and self-checks.

use crate::conv::round_bf16;
use crate::kq8::{self, ABLK, QB};
use crate::matrix::{Dtype, Matrix};

/// y[m][n] = sum_k x[m][k] * w[n][k] in f64, with the kernel's activation rounding
/// (BFMMLA: inputs rounded to BF16; INT8: inputs through Q8's two-pass quantization).
pub fn linear(
    w_rows: &[f32],
    n: usize,
    k: usize,
    x: &[f32],
    m: usize,
    inputs: impl Into<Inputs>,
) -> Vec<f64> {
    let xr = round_inputs(x, m, k, inputs);
    let mut y = vec![0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for t in 0..k {
                s += w_rows[j * k + t] as f64 * xr[i * k + t] as f64;
            }
            y[i * n + j] = s;
        }
    }
    y
}

/// What a kernel does to its activation inputs before the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Inputs {
    /// used as they are (FP32, FP16 and widened BF16 weights)
    Exact,
    /// rounded to BF16 (BFMMLA)
    Bf16,
    /// Q8's two-pass quantization (INT8)
    Q8,
    /// converted to this ggml activation type (Q8_K, Q8_0) and back
    Ggml(brahma_ggml_sys::ggml_type),
}

impl From<Dtype> for Inputs {
    fn from(d: Dtype) -> Inputs {
        match d {
            Dtype::Int8 => Inputs::Q8,
            d => match d.ggml().and_then(brahma_ggml_sys::traits) {
                Some(t) => Inputs::Ggml(t.act_type),
                None => Inputs::Exact,
            },
        }
    }
}

/// The inputs as a kernel sees them.
pub fn round_inputs(x: &[f32], m: usize, k: usize, inputs: impl Into<Inputs>) -> Vec<f32> {
    match inputs.into() {
        Inputs::Exact => x.to_vec(),
        Inputs::Bf16 => x.iter().map(|&v| round_bf16(v)).collect(),
        Inputs::Ggml(t) => brahma_ggml_sys::round_trip(t, x, m, k),
        Inputs::Q8 => {
            let nb = k / QB;
            let mut out = vec![0f32; m * k];
            let mut blk = vec![0i8; ABLK];
            for i in 0..m {
                for b in 0..nb {
                    let d = kq8::quant_block(&x[i * k + b * QB..i * k + (b + 1) * QB], &mut blk);
                    for t in 0..QB {
                        let c = t / 8;
                        let q1 = blk[c * 16 + t % 8] as f32;
                        let q2 = blk[c * 16 + 8 + t % 8] as f32;
                        out[i * k + b * QB + t] = d * (q1 + q2 / 256.0);
                    }
                }
            }
            out
        }
    }
}

/// A SwiGLU expert in f64 from FP32 weight rows (gu [2F][H], down [H][F]), with the rounding of
/// each stage's inputs that `dtype` implies, and SiLU * up in f64.
pub fn expert(
    gu: &[f32],
    down: &[f32],
    hidden: usize,
    ffn: usize,
    x: &[f32],
    m: usize,
    inputs: impl Into<Inputs> + Copy,
) -> Vec<f64> {
    let h = linear(gu, 2 * ffn, hidden, x, m, inputs);
    let mut a = vec![0f32; m * ffn];
    for i in 0..m {
        for c in 0..ffn {
            let g = h[i * 2 * ffn + c];
            let u = h[i * 2 * ffn + ffn + c];
            a[i * ffn + c] = (g / (1.0 + (-g).exp()) * u) as f32;
        }
    }
    linear(down, hidden, ffn, &a, m, inputs)
}

/// Largest |got - want| / (scale), where scale is the RMS of `want` (plus a floor).
pub fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let rms = (want.iter().map(|v| v * v).sum::<f64>() / want.len().max(1) as f64).sqrt() + 1e-12;
    got.iter()
        .zip(want)
        .map(|(&g, &w)| (g as f64 - w).abs() / rms)
        .fold(0.0, f64::max)
}

/// The reference for one matrix in its own stored form (its dequantized weights).
pub fn matrix(w: &Matrix, x: &[f32], m: usize) -> Vec<f64> {
    linear(&w.to_f32_rows(), w.n, w.k, x, m, w.inputs())
}

/// RMS of (got - want) over the RMS of `want`.
pub fn rms_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let n = want.len().max(1) as f64;
    let rms = (want.iter().map(|v| v * v).sum::<f64>() / n).sqrt() + 1e-12;
    let e = (got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (g as f64 - w).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    e / rms
}
