// SPDX-License-Identifier: AGPL-3.0-only
//! Gated DeltaNet layers (Qwen3.5 / Qwen3-Next linear attention), the math of transformers'
//! Qwen3_5MoeGatedDeltaNet: a causal depthwise conv over q, k and v, then per value head the gated
//! delta rule over a [k_dim][v_dim] state, then a gated RMSNorm per head.
//!
//! Every position runs the one-position recurrence, prompt rows included, so a prompt pass gives
//! bit for bit what the same tokens give one decode step at a time, and a pass's positions can be
//! replayed from the state before it (Model::truncate) from the inputs it kept.

use brahma_kernels::pool;

use crate::config::Config;
use crate::model::{Delta, Model};
use crate::ops;
use crate::session::Session;
use crate::{err, Result};

const L2_EPS: f32 = 1e-6;

/// Per row: g = -exp(A_log) * softplus(a + dt_bias) then beta = sigmoid(b), from the b|a
/// projection row [2 * v_heads] -> gb [2 * v_heads].
pub(crate) fn gates(d: &Delta, vh: usize, ab: &[f32], gb: &mut [f32]) {
    for j in 0..vh {
        gb[j] = d.neg_a[j] * ops::softplus(ab[vh + j] + d.dt_bias[j]);
        gb[vh + j] = ops::sigmoid(ab[j]);
    }
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: each task of pool::for_each below writes only its own value head's slices of the
// buffers behind these pointers (state rows j*k_dim.., output columns j*v_dim..), and the
// buffers outlive the call (for_each joins every task before returning).
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

impl Ptr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

ops::wide! {
    /// The conv's next output `y` [channels] with a kernel of 4, and its window moved on by `x`.
    fn conv4(conv: &[f32], x: &[f32], win: &mut [f32], y: &mut [f32]) {
        for (((wc, wn), &x), y) in conv
            .chunks_exact(4)
            .zip(win.chunks_exact_mut(3))
            .zip(x)
            .zip(y)
        {
            *y = 0.0 + wc[0] * wn[0] + wc[1] * wn[1] + wc[2] * wn[2] + wc[3] * x;
            (wn[0], wn[1], wn[2]) = (wn[1], wn[2], x);
        }
    }
}

/// One session's `rows` positions through layer `d`'s conv and delta rule.
/// `x` [rows][channels]: conv inputs; `gb` [rows][2 * v_heads]: g then beta.
/// The conv window and state start from `conv_in`/`s_in` and end in `conv_out`/`s_out`
/// (different buffers). `o` [rows][v_heads * v_dim]: the delta rule's output before the norm.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    c: &Config,
    d: &Delta,
    rows: usize,
    x: &[f32],
    gb: &[f32],
    conv_in: &[f32],
    conv_out: &mut [f32],
    s_in: &[f32],
    s_out: &mut [f32],
    o: &mut [f32],
    threads: usize,
) {
    let (ch, kk) = (c.lin_conv(), c.conv_kernel);
    let (kh, vh, kd, vd) = (c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim);
    let w = kk - 1;
    // conv: the window holds the last K-1 inputs per channel, oldest first
    let mut win = conv_in.to_vec();
    let mut mixed = vec![0f32; rows * ch];
    for t in 0..rows {
        let xt = &x[t * ch..(t + 1) * ch];
        let mt = &mut mixed[t * ch..(t + 1) * ch];
        if kk == 4 {
            conv4(&d.conv, xt, &mut win, mt);
        } else {
            for ci in 0..ch {
                let wc = &d.conv[ci * kk..(ci + 1) * kk];
                let wn = &mut win[ci * w..(ci + 1) * w];
                let mut y = 0f32;
                for j in 0..w {
                    y += wc[j] * wn[j];
                }
                y += wc[w] * xt[ci];
                mt[ci] = y;
                wn.copy_within(1.., 0);
                wn[w - 1] = xt[ci];
            }
        }
    }
    // SiLU, then q and k to unit length per key head, q also scaled by 1/sqrt(k_dim)
    let qs = 1.0 / (kd as f32).sqrt();
    ops::each_row(threads, &mut mixed, ch, |_, mt| {
        mt.iter_mut().for_each(|y| *y /= 1.0 + (-*y).exp());
        for (hh, head) in mt[..2 * kh * kd].chunks_exact_mut(kd).enumerate() {
            let r = 1.0 / (head.iter().map(|v| v * v).sum::<f32>() + L2_EPS).sqrt();
            let s = if hh < kh { r * qs } else { r };
            head.iter_mut().for_each(|v| *v *= s);
        }
    });
    conv_out.copy_from_slice(&win);
    let rep = vh / kh;
    let (so, op) = (Ptr(s_out.as_mut_ptr()), Ptr(o.as_mut_ptr()));
    let mixed = &mixed;
    pool::for_each(threads, vh, |j| {
        let kh_j = j / rep;
        let sz = kd * vd;
        // SAFETY: head j's [k_dim][v_dim] block of s_out, this task's alone (see Ptr)
        let state = unsafe { std::slice::from_raw_parts_mut(so.get().add(j * sz), sz) };
        state.copy_from_slice(&s_in[j * sz..(j + 1) * sz]);
        let mut delta = vec![0f32; vd];
        for t in 0..rows {
            let mt = &mixed[t * ch..(t + 1) * ch];
            // SAFETY: row t of head j's columns of o, this task's alone (see Ptr)
            let out =
                unsafe { std::slice::from_raw_parts_mut(op.get().add(t * vh * vd + j * vd), vd) };
            step(
                state,
                &mt[kh_j * kd..(kh_j + 1) * kd],
                &mt[(kh + kh_j) * kd..(kh + kh_j + 1) * kd],
                &mt[2 * kh * kd + j * vd..2 * kh * kd + (j + 1) * vd],
                gb[t * 2 * vh + j].exp(),
                gb[t * 2 * vh + vh + j],
                &mut delta,
                out,
            );
        }
    });
}

ops::wide! {
    /// One position of one value head's gated delta rule: `state` [k_dim][v_dim] forgets by `e` and
    /// takes `k` times (v - what it read back for k) * beta; `out` [v_dim] is the new state read by `q`.
    fn step(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        e: f32,
        beta: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        let vd = v.len();
        delta.fill(0.0);
        for (s, &ki) in state.chunks_exact(vd).zip(k) {
            for (d, &s) in delta.iter_mut().zip(s) {
                *d += s * ki;
            }
        }
        for (d, &v) in delta.iter_mut().zip(v) {
            *d = (v - *d * e) * beta;
        }
        out.fill(0.0);
        for ((s, &ki), &qi) in state.chunks_exact_mut(vd).zip(k).zip(q) {
            for ((s, &d), o) in s.iter_mut().zip(delta.iter()).zip(out.iter_mut()) {
                *s = *s * e + ki * d;
                *o += *s * qi;
            }
        }
    }
}

/// The delta rule's output through the gated RMSNorm per value head, in place: o * rsqrt(mean(o^2)
/// + eps) * w * silu(z) (sigmoid(z) for qwen4_exp). `z` [rows][v_heads * v_dim].
pub(crate) fn norm(c: &Config, d: &Delta, o: &mut [f32], z: &[f32], threads: usize) {
    let row = c.lin_v_heads * c.lin_v_dim;
    ops::each_row(threads, o, row, |i, or| {
        norm_row(
            or,
            &z[i * row..(i + 1) * row],
            &d.norm,
            c.rms_eps,
            c.delta_sigmoid,
        )
    });
}

fn norm_row(o: &mut [f32], z: &[f32], w: &[f32], eps: f32, sigmoid: bool) {
    let vd = w.len();
    for (oh, zh) in o.chunks_exact_mut(vd).zip(z.chunks_exact(vd)) {
        let r = 1.0 / (oh.iter().map(|v| v * v).sum::<f32>() / vd as f32 + eps).sqrt();
        for ((v, &w), &g) in oh.iter_mut().zip(w).zip(zh) {
            let act = if sigmoid { 1.0 } else { g } / (1.0 + (-g).exp());
            *v = w * (*v * r) * act;
        }
    }
}

impl Model {
    /// Keeps the first n positions of a session. A DeltaNet state can only go back into the last
    /// pass, and only when that pass kept its inputs (a pass with every row's logits, which is how
    /// speculation checks its guesses): the kept positions are replayed from the state before it.
    pub fn truncate(&self, s: &mut Session, n: usize) -> Result<()> {
        if n >= s.len {
            return Ok(());
        }
        let c = &self.cfg;
        if s.v4.is_some() {
            return Err(err(format!(
                "a DeepSeek-V4 session keeps only its window and compressed entries: it can't go back from position {} to {n} (snapshot it instead)",
                s.len
            )));
        }
        if c.hybrid() {
            let base = match s.rec_base {
                Some(b) if b <= n => b,
                _ => {
                    return Err(err(format!(
                        "a recurrent state can't go back from position {} to {n}",
                        s.len
                    )))
                }
            };
            let (ch, vh) = (c.lin_conv(), c.lin_v_heads);
            let kept = n - base;
            for (l, layer) in self.layers.iter().enumerate() {
                let crate::model::Mixer::Delta(d) = &layer.mixer else {
                    continue;
                };
                let st = s.lin[l].as_mut().expect("a DeltaNet layer's state");
                let wide = ch + 2 * vh;
                let (x, gb): (Vec<f32>, Vec<f32>) = {
                    let mut x = Vec::with_capacity(kept * ch);
                    let mut gb = Vec::with_capacity(kept * 2 * vh);
                    for r in st.rec.chunks_exact(wide).take(kept) {
                        x.extend_from_slice(&r[..ch]);
                        gb.extend_from_slice(&r[ch..]);
                    }
                    (x, gb)
                };
                let mut o = vec![0f32; kept * vh * c.lin_v_dim];
                run(
                    c,
                    d,
                    kept,
                    &x,
                    &gb,
                    &st.next_conv,
                    &mut st.conv,
                    &st.next_state,
                    &mut st.state,
                    &mut o,
                    1,
                );
                st.rec.truncate(kept * wide);
            }
            for st in s.ple.iter_mut().flatten() {
                st.rewind(kept, c.resid());
            }
        }
        s.truncate_kv(n);
        Ok(())
    }
}

/// KDA linear attention shape.
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) struct KdaShape {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
}

impl KdaShape {
    #[allow(dead_code)]
    pub(crate) fn state_len(&self) -> usize {
        self.v_heads * self.k_dim * self.v_dim
    }
}

/// KDA linear attention state and weights.
#[allow(dead_code)]
pub(crate) struct Kda {
    pub conv_q: Vec<f32>,
    pub conv_k: Vec<f32>,
    pub conv_v: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
}

/// Compute KDA gates per channel.
/// For each row and each channel i of head h, g = -exp(a_log[h]) * softplus(f + dt_bias[h * k_dim + i]).
#[allow(dead_code)]
pub(crate) fn kda_gates(k: &Kda, s: &KdaShape, f: &[f32], g: &mut [f32]) {
    let vh = s.v_heads;
    let kd = s.k_dim;
    let rows = f.len() / (2 * vh * kd);
    for r in 0..rows {
        for h in 0..vh {
            let a = k.a_log[h].exp();
            for i in 0..kd {
                let val =
                    -a * ops::softplus(f[r * 2 * vh * kd + h * kd + i] + k.dt_bias[h * kd + i]);
                g[r * vh * kd + h * kd + i] = val;
            }
        }
    }
}

#[cfg(test)]
mod kda_tests {
    use super::*;

    #[test]
    fn kda_state_bytes() {
        let shape = KdaShape {
            k_heads: 2,
            v_heads: 2,
            k_dim: 4,
            v_dim: 4,
            conv_kernel: 3,
        };
        assert_eq!(shape.state_len() * 4, 2 * 4 * 4 * 4);
    }

    #[test]
    fn kda_gates_per_channel() {
        let shape = KdaShape {
            k_heads: 1,
            v_heads: 1,
            k_dim: 2,
            v_dim: 4,
            conv_kernel: 3,
        };
        let kda = Kda {
            conv_q: vec![0.0; 3],
            conv_k: vec![0.0; 3],
            conv_v: vec![0.0; 3],
            a_log: vec![-1.0],
            dt_bias: vec![0.0, 1.0],
            norm: vec![1.0; 4],
        };
        let f = vec![0.0, 0.0, 0.0, 0.0];
        let mut g = vec![0.0; 2];
        kda_gates(&kda, &shape, &f, &mut g);
        assert!(g[0] < 0.0);
        assert!(g[1] < 0.0);
        assert_ne!(g[0], g[1]);
    }
}
