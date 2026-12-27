// SPDX-License-Identifier: AGPL-3.0-only
//! Row-wise operations of a layer: RMSNorm, RoPE, attention over a session's cache, the router.

use crate::config::{Config, QkNorm, Router};

/// out = x * rsqrt(mean(x^2) + eps) * w (hfmoe.rmsnorm), in place.
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for (v, &g) in x.iter_mut().zip(w) {
        *v = *v * r * g;
    }
}

/// rmsnorm of x into out.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    out.copy_from_slice(x);
    rmsnorm_inplace(out, w, eps);
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A slice function compiled twice on x86-64: for the baseline, and with AVX2 for the CPUs that have
/// it. The operations are the same ones in the same order, so both forms give the same bits.
macro_rules! wide {
    ($(#[$m:meta])* $v:vis fn $name:ident($($a:ident: $t:ty),* $(,)?) $body:block) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($a: $t),*) {
            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn body($($a: $t),*) $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn avx2($($a: $t),*) {
                    body($($a),*)
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: the CPU has AVX2
                    return unsafe { avx2($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}
pub(crate) use wide;

/// `f(r, row r)` for each `w`-long row of `x`, split over the threads when there are enough rows.
pub(crate) fn each_row(
    threads: usize,
    x: &mut [f32],
    w: usize,
    f: impl Fn(usize, &mut [f32]) + Sync,
) {
    struct P(*mut f32);
    // SAFETY: each task below takes its own rows through the pointer, and for_each joins them all
    unsafe impl Sync for P {}
    impl P {
        fn row(&self, at: usize) -> *mut f32 {
            unsafe { self.0.add(at) }
        }
    }
    let n = x.len() / w.max(1);
    let p = P(x.as_mut_ptr());
    let step = n.div_ceil(threads.max(1)).max(4);
    brahma_kernels::pool::for_each(threads, n.div_ceil(step), |t| {
        for r in t * step..((t + 1) * step).min(n) {
            // SAFETY: row r belongs to this task alone and lies inside `x`
            f(r, unsafe {
                std::slice::from_raw_parts_mut(p.row(r * w), w)
            });
        }
    });
}

pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// The residual stream h after adding a branch's output y. `post` and
/// `gate` are the sandwich norm and the learned mix weight (Ergo), else h + y * resid_mult.
pub fn join(c: &Config, h: &mut [f32], y: &mut [f32], post: Option<&[f32]>, gate: Option<&[f32]>) {
    match (post, gate) {
        (Some(p), Some(w)) => {
            rmsnorm_inplace(y, p, c.rms_eps);
            for i in 0..h.len() {
                let g = sigmoid(w[i]);
                h[i] = g * y[i] + (1.0 + g).sqrt() * (-0.5 * softplus(w[i])).exp() * h[i];
            }
        }
        _ => {
            for i in 0..h.len() {
                h[i] += y[i] * c.resid_mult;
            }
        }
    }
}

/// cos and sin of position `pos` for each rotary frequency, scaled by rope_scale. Halves style
/// angles in FP32 (as torch.outer in float32 computes them), pairs style in FP64 (Ergo's reference).
pub fn rope_angles(
    c: &Config,
    inv_freq: &[f32],
    scale: f32,
    pos: usize,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    for (j, &f) in inv_freq.iter().enumerate() {
        if c.rope_pairs {
            let a = pos as f64 * f as f64;
            cos[j] = (a.cos() * scale as f64) as f32;
            sin[j] = (a.sin() * scale as f64) as f32;
        } else {
            let a = pos as f32 * f;
            cos[j] = a.cos() * scale;
            sin[j] = a.sin() * scale;
        }
    }
}

/// rope_angles at an M-RoPE position (t, h, w): frequency j turns with h when j % 3 == 1 and
/// j < 3 * mrope[1], with w when j % 3 == 2 and j < 3 * mrope[2], and with t otherwise
/// (Qwen3-VL's interleaved layout). Equal t, h and w are plain RoPE at that position.
pub fn rope_angles3(
    c: &Config,
    inv_freq: &[f32],
    scale: f32,
    p: [usize; 3],
    cos: &mut [f32],
    sin: &mut [f32],
) {
    if p[0] == p[1] && p[1] == p[2] {
        return rope_angles(c, inv_freq, scale, p[0], cos, sin);
    }
    for (j, &f) in inv_freq.iter().enumerate() {
        let axis = match j % 3 {
            1 if j < 3 * c.mrope[1] => 1,
            2 if j < 3 * c.mrope[2] => 2,
            _ => 0,
        };
        let a = p[axis] as f32 * f;
        cos[j] = a.cos() * scale;
        sin[j] = a.sin() * scale;
    }
}

/// RoPE on one head's first rotary_dim dims, in place.
pub fn rotate(c: &Config, x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let r = c.rotary_dim;
    if c.rope_pairs {
        for j in 0..r / 2 {
            let (a, b) = (x[2 * j], x[2 * j + 1]);
            x[2 * j] = a * cos[j] - b * sin[j];
            x[2 * j + 1] = b * cos[j] + a * sin[j];
        }
    } else {
        let h = r / 2;
        for j in 0..h {
            let (a, b) = (x[j], x[j + h]);
            x[j] = a * cos[j] - b * sin[j];
            x[j + h] = b * cos[j] + a * sin[j];
        }
    }
}

/// Q and K after the projection: q/k norms, clipping (hfmoe _qkv_raw order) and rotary or the
/// global layers' scale. The head-wise norm and the rotation run as one pass per head when
/// nothing sits between them. `q` [heads*hd], `k` [kv*hd], `v` [kv*hd] of one row.
#[allow(clippy::too_many_arguments)]
pub fn finish_qkv(
    c: &Config,
    l: usize,
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    q_norm: Option<&[f32]>,
    k_norm: Option<&[f32]>,
    cos: &[f32],
    sin: &[f32],
) {
    let hd = c.head_dim;
    if c.qk_norm == QkNorm::Full {
        rmsnorm_inplace(q, q_norm.unwrap(), c.rms_eps);
        rmsnorm_inplace(k, k_norm.unwrap(), c.rms_eps);
    }
    if let Some(m) = c.clip_qkv {
        for t in [&mut *q, &mut *k, &mut *v] {
            for x in t.iter_mut() {
                *x = x.clamp(-m, m);
            }
        }
    }
    // A local layer with no clipping: the head-wise norm and the rotation fuse into one pass
    // per head -- the same values in the same order, and half the loops over q and k.
    if c.qk_norm == QkNorm::Head && c.clip_qkv.is_none() && !c.is_global(l) {
        let (qn, kn) = (q_norm.unwrap(), k_norm.unwrap());
        for h in q.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, qn, c.rms_eps);
            rotate(c, h, cos, sin);
        }
        for h in k.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, kn, c.rms_eps);
            rotate(c, h, cos, sin);
        }
        return;
    }
    if c.qk_norm == QkNorm::Head {
        let (qn, kn) = (q_norm.unwrap(), k_norm.unwrap());
        for h in q.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, qn, c.rms_eps);
        }
        for h in k.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, kn, c.rms_eps);
        }
    }
    if c.is_global(l) {
        if let Some(s) = c.global_qk_scale {
            let s = s.sqrt();
            q.iter_mut().for_each(|x| *x *= s);
            k.iter_mut().for_each(|x| *x *= s);
        }
        return;
    }
    for h in q.chunks_exact_mut(hd) {
        rotate(c, h, cos, sin);
    }
    for h in k.chunks_exact_mut(hd) {
        rotate(c, h, cos, sin);
    }
}

/// A dot product in 8 independent lanes (vectorizes; a fixed order, so the same inputs always give
/// the same bits).
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = [0f32; 8];
    let (ca, cb) = (a[..n].chunks_exact(8), b[..n].chunks_exact(8));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

/// Each row's experts and gates from its router logits. `logits` [E] is
/// overwritten. Returns k pairs in torch.topk's order (largest first).
pub fn route(
    c: &Config,
    logits: &mut [f32],
    bias: Option<&[f32]>,
    idx: &mut [u32],
    gates: &mut [f32],
) {
    let k = c.top_k;
    let e = logits.len();
    match c.router {
        Router::Dense => {
            for i in 0..e {
                idx[i] = i as u32;
                gates[i] = 1.0;
            }
        }
        Router::TopkSoftmax => {
            topk(logits, k, idx);
            let mx = logits[idx[0] as usize];
            let mut sum = 0.0;
            for j in 0..k {
                gates[j] = (logits[idx[j] as usize] - mx).exp();
                sum += gates[j];
            }
            gates[..k].iter_mut().for_each(|g| *g /= sum);
        }
        Router::SoftmaxTopk => {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for x in logits.iter_mut() {
                *x = (*x - mx).exp();
                sum += *x;
            }
            logits.iter_mut().for_each(|x| *x /= sum);
            topk(logits, k, idx);
            for j in 0..k {
                gates[j] = logits[idx[j] as usize];
            }
            if c.norm_topk {
                let s: f32 = gates[..k].iter().sum();
                gates[..k].iter_mut().for_each(|g| *g /= s);
            }
        }
        Router::SigmoidBias | Router::V4 => {
            if c.router == Router::V4 {
                logits.iter_mut().for_each(|x| *x = softplus(*x).sqrt());
            } else {
                logits.iter_mut().for_each(|x| *x = sigmoid(*x));
            }
            let b = bias.expect("a bias-corrected router without its bias");
            let biased: Vec<f32> = logits.iter().zip(b).map(|(s, b)| s + b).collect();
            topk(&biased, k, idx);
            scaled_gates(c, logits, &idx[..k], &mut gates[..k]);
        }
    }
}

/// DeepSeek-V4's hash routing: the experts `chosen` (the token's row of tid2eid), weighted by their
/// sqrt(softplus) scores normalized x routed_scale. `logits` [E] is overwritten.
pub fn route_hash(
    c: &Config,
    logits: &mut [f32],
    chosen: &[u32],
    idx: &mut [u32],
    gates: &mut [f32],
) {
    logits.iter_mut().for_each(|x| *x = softplus(*x).sqrt());
    idx.copy_from_slice(chosen);
    scaled_gates(c, logits, idx, gates);
}

/// gates = the chosen scores / (their sum + 1e-20) x routed_scale.
fn scaled_gates(c: &Config, scores: &[f32], idx: &[u32], gates: &mut [f32]) {
    let mut sum = 0.0;
    for (g, &i) in gates.iter_mut().zip(idx) {
        *g = scores[i as usize];
        sum += *g;
    }
    let d = sum + 1e-20;
    gates.iter_mut().for_each(|g| *g = *g / d * c.routed_scale);
}

/// Indices of the k largest values, largest first; ties to the lower index.
fn topk(v: &[f32], k: usize, idx: &mut [u32]) {
    let mut order: Vec<u32> = (0..v.len() as u32).collect();
    order.select_nth_unstable_by(k - 1, |&a, &b| {
        v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b))
    });
    let top = &mut order[..k];
    top.sort_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]).then(a.cmp(&b)));
    idx[..k].copy_from_slice(top);
}

/// Fused gate/up output kernel for fp32 tiles: applies SiLU(gate)*up (SwiGLU) or ReLU(up)^2.
/// `gate` and `up` are the per-row gate and up projections, `out` holds the activated result.
/// SwiGLU computes gate * sigmoid(gate) * up.
/// ReLU-squared intentionally ignores `gate` and computes max(up,0)^2.
pub fn gate_up_tile_f32(gate: &[f32], up: &[f32], out: &mut [f32], activation: GateUpActivation) {
    let n = gate.len().min(up.len()).min(out.len());
    match activation {
        GateUpActivation::SwiGLU => {
            for i in 0..n {
                let g = sigmoid(gate[i]);
                let u = up[i];
                out[i] = gate[i] * g * u;
            }
        }
        GateUpActivation::ReLUSquared => {
            for i in 0..n {
                let u = up[i];
                let relu = if u > 0.0 { u } else { 0.0 };
                out[i] = relu * relu;
            }
        }
    }
}

/// Activation variant for the fused gate/up output kernel.
pub enum GateUpActivation {
    SwiGLU,
    ReLUSquared,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random floats (no dependencies, the same bits everywhere).
    fn prand(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 8) as f32 / 8388608.0) - 1.0
            })
            .collect()
    }

    /// The head-wise norm and the rotation fuse into one pass per head when nothing sits between
    /// them; the fusion is bit for bit the separated loops it replaces -- the same values, in
    /// the same order, per head. A local layer (no global_every), head-wise qk norm, no clipping.
    #[test]
    fn finish_qkv_is_bit_exact_with_the_norm_and_rotation_fused() {
        let c = Config::from_json(
            r#"{"hidden": 64, "layers": 1, "heads": 4, "kv_heads": 2, "head_dim": 16,
                "vocab": 8, "experts": 2, "top_k": 1, "rms_eps": 1e-6,
                "router": "softmax_topk", "qk_norm": "head"}"#,
        )
        .unwrap();
        let (heads, kv, hd) = (c.heads, c.kv_heads, c.head_dim);
        let r = c.rotary_dim / 2;
        let (qn, kn) = (prand(hd, 7), prand(hd, 13));
        let (cos, sin) = (prand(r, 19), prand(r, 23));
        let q0 = prand(heads * hd, 29);
        let k0 = prand(kv * hd, 31);
        // The separated loops finish_qkv ran before the fusion: the norms, then the rotations.
        let mut want_q = q0.clone();
        let mut want_k = k0.clone();
        for h in want_q.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, &qn, c.rms_eps);
        }
        for h in want_k.chunks_exact_mut(hd) {
            rmsnorm_inplace(h, &kn, c.rms_eps);
        }
        for h in want_q.chunks_exact_mut(hd) {
            rotate(&c, h, &cos, &sin);
        }
        for h in want_k.chunks_exact_mut(hd) {
            rotate(&c, h, &cos, &sin);
        }
        // The fused call must give exactly those bits.
        let mut got_q = q0;
        let mut got_k = k0;
        let mut v = prand(kv * hd, 37);
        finish_qkv(
            &c,
            0,
            &mut got_q,
            &mut got_k,
            &mut v,
            Some(&qn),
            Some(&kn),
            &cos,
            &sin,
        );
        assert_eq!(want_q, got_q);
        assert_eq!(want_k, got_k);
    }

    #[test]
    fn topk_orders_largest_first() {
        let mut idx = [0u32; 3];
        topk(&[0.1, 0.9, 0.5, 0.9, -1.0], 3, &mut idx);
        assert_eq!(idx, [1, 3, 2]);
    }

    /// Fused SwiGLU: gate * sigmoid(gate) * up must match explicit fp32 math.
    #[test]
    fn gate_up_tile_f32_silu_gate_up_matches_unfused() {
        let gate = prand(64, 101);
        let up = prand(64, 103);
        let mut out = vec![0.0; 64];
        gate_up_tile_f32(&gate, &up, &mut out, GateUpActivation::SwiGLU);
        for i in 0..64 {
            let want = gate[i] * sigmoid(gate[i]) * up[i];
            assert!(
                (out[i] - want).abs() < 1e-6,
                "index {}: got {}, want {}",
                i,
                out[i],
                want
            );
        }
    }

    /// Fused ReLU-squared: max(up,0)^2 must match explicit fp32 math and ignore gate.
    #[test]
    fn gate_up_tile_f32_relu_squared_matches_unfused() {
        let gate = prand(64, 107);
        let up = prand(64, 109);
        let mut out = vec![0.0; 64];
        gate_up_tile_f32(&gate, &up, &mut out, GateUpActivation::ReLUSquared);
        for i in 0..64 {
            let u = up[i];
            let relu = if u > 0.0 { u } else { 0.0 };
            let want = relu * relu;
            assert!(
                (out[i] - want).abs() < 1e-6,
                "index {}: got {}, want {}",
                i,
                out[i],
                want
            );
        }
    }
}
