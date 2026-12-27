// SPDX-License-Identifier: AGPL-3.0-only
//! INT8 Q8 blocks: brahma/qkern.py's format and arithmetic.
//!
//! Weights: blocks of 32 along K, one FP32 scale each (amax / 127), symmetric, round to nearest
//! even; packed in groups of 4 rows, `q[g][b][r][32]` int8 and `s[g][b][r]` FP32 (qkern.quantize).
//! Activations: quantized per row and block twice, x ~= s * (q1 + q2 / 256), q2 the int8 rounding of
//! what q1 left over (about 15 bits). Each block's two integer dot products fold into one exact int32
//! (256 * dot(w, q1) + dot(w, q2)); the FP32 sum over blocks is acc + float(t) * (ws * (s / 256)), in
//! block order. Integer sums are exact whichever instructions compute them (SMMLA, SDOT or scalar),
//! so all three forms give the same bits, and the same bits as qkern's NEON build.
//!
//! SMMLA (FEAT_I8MM) multiplies a 2x8 by an 8x2 int8 matrix. Its two "rows" here are one activation
//! row's q1 and q2 for the same 8 k, and its two "columns" two weight rows, so a one-row decode
//! call uses the whole instruction. Activations are packed per row and block as four
//! [q1 (8 bytes) | q2 (8 bytes)] chunks.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

use crate::conv::f32_to_f16;

pub const QB: usize = 32;
pub const RG: usize = 4;
const INV256: f32 = 1.0 / 256.0;

/// Bytes of packed activations per row and block.
pub(crate) const ABLK: usize = 2 * QB;

/// Quantize one activation block (32 floats) into a packed [q1|q2] x 4 chunk layout; returns the scale.
/// The arithmetic of qkern's quant_row: d = amax / 127, id = 1 / d, q1 = rint(x * id),
/// q2 = rint((x - d * q1) * id * 256) clamped to +-127 (x - d * q1 fused, as the C compiler contracts it).
#[inline]
pub(crate) fn quant_block(x: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert!(x.len() == QB && dst.len() == ABLK);
    let mut amax = 0f32;
    for &v in x {
        let a = v.abs();
        amax = if a > amax { a } else { amax };
    }
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    for (i, &v) in x.iter().enumerate() {
        let q = (v * id).round_ties_even();
        let r = (-d).mul_add(q, v);
        let t = (r * id * 256.0).round_ties_even().clamp(-127.0, 127.0);
        let c = i / 8;
        dst[c * 16 + i % 8] = q.clamp(-127.0, 127.0) as i8;
        dst[c * 16 + 8 + i % 8] = t as i8;
    }
    d
}

/// Quantize blocks [b0, b1) of `mrows` FP32 rows (k long, stride ldx) into packed activations
/// `q` ([m][nb][64]) and scales `s` ([m][nb]).
///
/// # Safety
/// `x` holds `mrows` rows of at least `b1 * 32` floats; `q` and `s` are sized for `mrows` x `nb`.
pub(crate) unsafe fn quant_rows(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    nb: usize,
    b0: usize,
    b1: usize,
    q: *mut i8,
    s: *mut f32,
) {
    if b1 <= b0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let f = crate::cpu::Features::detect();
        if f.avx2 && f.fma {
            for m in 0..mrows {
                for b in b0..b1 {
                    *s.add(m * nb + b) =
                        avx2_quant_block(x.add(m * ldx + b * QB), q.add((m * nb + b) * ABLK));
                }
            }
            return;
        }
    }
    for m in 0..mrows {
        // only this call's blocks [b0, b1) of the row: other threads may be writing the row's
        // other columns at the same time, and a shared slice over those would alias them
        let xr = std::slice::from_raw_parts(x.add(m * ldx + b0 * QB), (b1 - b0) * QB);
        for b in b0..b1 {
            let dst = std::slice::from_raw_parts_mut(q.add((m * nb + b) * ABLK), ABLK);
            let o = (b - b0) * QB;
            *s.add(m * nb + b) = quant_block(&xr[o..o + QB], dst);
        }
    }
}

/// quant_block with AVX2 and FMA, bit for bit (x86-64's baseline has neither, so there each value's
/// two roundings and its fused product are library calls).
///
/// # Safety
/// The CPU has AVX2 and FMA; `x` holds QB floats and `dst` ABLK bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_quant_block(x: *const f32, dst: *mut i8) -> f32 {
    use core::arch::x86_64::*;
    const NEAREST: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    let sign = _mm256_set1_ps(-0.0);
    let mut m = _mm256_setzero_ps();
    for i in 0..4 {
        // max(a, m) keeps m where a is NaN, as the scalar comparison does
        m = _mm256_max_ps(_mm256_andnot_ps(sign, _mm256_loadu_ps(x.add(i * 8))), m);
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), m);
    let amax = lanes.iter().fold(0f32, |m, &a| if a > m { a } else { m });
    let d = amax / 127.0;
    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
    let (vd, vid) = (_mm256_set1_ps(d), _mm256_set1_ps(id));
    let (hi, lo, k256) = (
        _mm256_set1_ps(127.0),
        _mm256_set1_ps(-127.0),
        _mm256_set1_ps(256.0),
    );
    // the scalar form's saturating cast: NaN is 0
    let int = |v: __m256| {
        let v = _mm256_and_ps(v, _mm256_cmp_ps::<_CMP_ORD_Q>(v, v));
        _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(v, hi), lo))
    };
    for i in 0..4 {
        let v = _mm256_loadu_ps(x.add(i * 8));
        let q = _mm256_round_ps::<NEAREST>(_mm256_mul_ps(v, vid));
        let r = _mm256_fnmadd_ps(vd, q, v);
        let t = _mm256_round_ps::<NEAREST>(_mm256_mul_ps(_mm256_mul_ps(r, vid), k256));
        let p = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(int(q), int(t)));
        let b = _mm_packs_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
        _mm_storeu_si128(dst.add(i * 16) as *mut __m128i, b);
    }
    d
}

/// Quantize a weight matrix w [n][k] (n % 4 == 0, k % 32 == 0) into qkern's packed layout.
pub fn quantize_weights(w: &[f32], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(n % RG == 0 && k % QB == 0 && w.len() == n * k);
    let nb = k / QB;
    let mut q = vec![0i8; n * k];
    let mut s = vec![0f32; n * nb];
    for row in 0..n {
        let (g, r) = (row / RG, row % RG);
        for b in 0..nb {
            let blk = &w[row * k + b * QB..row * k + (b + 1) * QB];
            let mut amax = 0f32;
            for &v in blk {
                amax = amax.max(v.abs());
            }
            let sc = amax / 127.0;
            let div = if sc > 0.0 { sc } else { 1.0 };
            let base = ((g * nb + b) * RG + r) * QB;
            for (i, &v) in blk.iter().enumerate() {
                q[base + i] = (v / div).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
            s[(g * nb + b) * RG + r] = sc;
        }
    }
    (q, s)
}

/// ggml's Q8_0 blocks of `w` (whole blocks), appended to `out`: the bytes of ggml's own
/// quantizer, whose call to `roundf` per value costs four times as much. An expert streamed from
/// disk is quantized each time it is read.
pub fn ggml_q8_0(w: &[f32], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2(w: &[f32], out: &mut Vec<u8>) {
            q8_0_blocks(w, out)
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // Safety: the CPU has AVX2.
            return unsafe { avx2(w, out) };
        }
    }
    q8_0_blocks(w, out)
}

#[inline(always)]
fn q8_0_blocks(w: &[f32], out: &mut Vec<u8>) {
    for blk in w.chunks_exact(QB) {
        let blk: &[f32; QB] = blk.try_into().unwrap();
        // the largest magnitude, compared as integers (a loop the compiler vectorizes)
        let amax = blk
            .iter()
            .fold(0, |m: i32, v| m.max(v.abs().to_bits() as i32));
        let amax = f32::from_bits(amax as u32);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut q = [0u8; QB];
        for (q, &v) in q.iter_mut().zip(blk) {
            // roundf: halves away from zero
            let x = v * id;
            let whole = x as i32;
            let rest = x - whole as f32;
            *q = (whole + i32::from(rest >= 0.5) - i32::from(rest <= -0.5)) as u8;
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&q);
    }
}

/// Packed weights back to FP32 rows [n][k] (w * scale, as qkern.dequantize).
pub fn dequantize_weights(q: &[i8], s: &[f32], n: usize, k: usize) -> Vec<f32> {
    let nb = k / QB;
    let mut w = vec![0f32; n * k];
    for row in 0..n {
        let (g, r) = (row / RG, row % RG);
        for b in 0..nb {
            let base = ((g * nb + b) * RG + r) * QB;
            let sc = s[(g * nb + b) * RG + r];
            for i in 0..QB {
                w[row * k + b * QB + i] = q[base + i] as f32 * sc;
            }
        }
    }
    w
}

/// out[m * ldo + 4g + r] for m in 0..mrows, groups g in g0..g1 (rows 4g..4g+4).
///
/// # Safety
/// `w`/`ws` are a packed matrix with K = 32 * nb and at least g1 groups; `qa`/`sa` packed
/// activations for `mrows` rows with `nb` blocks; `out` has room up to column 4 * g1.
pub(crate) unsafe fn groups(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    mrows: usize,
    g0: usize,
    g1: usize,
    out: *mut f32,
    ldo: usize,
    i8mm: bool,
    dotprod: bool,
    avx2: bool,
) {
    // Blocks of MB (even) activation rows against every group, so a block's rows stay in cache
    // while the weights stream past; row pairs and each output's arithmetic are unchanged.
    const MB: usize = 16;
    let mut m0 = 0;
    while m0 < mrows {
        let mb = MB.min(mrows - m0);
        let (qb, sb, ob) = (qa.add(m0 * nb * ABLK), sa.add(m0 * nb), out.add(m0 * ldo));
        m0 += mb;
        #[cfg(target_arch = "aarch64")]
        {
            if i8mm {
                smmla_groups(w, ws, nb, qb, sb, mb, g0, g1, ob, ldo);
                continue;
            }
            if dotprod {
                sdot_groups(w, ws, nb, qb, sb, mb, g0, g1, ob, ldo);
                continue;
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            if avx2 {
                avx2_groups(w, ws, nb, qb, sb, mb, g0, g1, ob, ldo);
                continue;
            }
        }
        let _ = (i8mm, dotprod, avx2);
        generic_groups(w, ws, nb, qb, sb, mb, g0, g1, ob, ldo);
    }
}

unsafe fn generic_groups(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    mrows: usize,
    g0: usize,
    g1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for g in g0..g1 {
        for m in 0..mrows {
            let mut acc = [0f32; RG];
            for b in 0..nb {
                let wb = w.add((g * nb + b) * RG * QB);
                let ab = qa.add((m * nb + b) * ABLK);
                let sc = *sa.add(m * nb + b) * INV256;
                for (r, a) in acc.iter_mut().enumerate() {
                    let (mut p, mut q) = (0i32, 0i32);
                    for i in 0..QB {
                        let wv = *wb.add(r * QB + i) as i32;
                        let c = i / 8;
                        p += wv * *ab.add(c * 16 + i % 8) as i32;
                        q += wv * *ab.add(c * 16 + 8 + i % 8) as i32;
                    }
                    let t = p * 256 + q;
                    *a = (t as f32).mul_add(*ws.add((g * nb + b) * RG + r) * sc, *a);
                }
            }
            for (r, a) in acc.iter().enumerate() {
                *out.add(m * ldo + g * RG + r) = *a;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    core::arch::asm!(
        "smmla {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags)
    );
    r
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    core::arch::asm!(
        "sdot {r:v}.4s, {a:v}.16b, {b:v}.16b",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags)
    );
    r
}

/// acc + float(t) * (ws * (s / 256)) for the 4 rows of a group, fused like qkern's vmlaq_f32.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scale_add(acc: float32x4_t, t: int32x4_t, ws: *const f32, s: f32) -> float32x4_t {
    vfmaq_f32(
        acc,
        vcvtq_f32_s32(t),
        vmulq_n_f32(vld1q_f32(ws), s * INV256),
    )
}

/// One group (4 weight rows), MR activation rows, all blocks, with SMMLA.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn smmla_tile<const MR: usize>(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    out: *mut f32,
    ldo: usize,
) {
    let mut acc = [vdupq_n_f32(0.0); MR];
    for b in 0..nb {
        let wb = w.add(b * RG * QB);
        // rows (0,1) and (2,3), 8 k at a time: zip the 64-bit halves of two rows' 16-byte loads
        let mut b01 = [vdupq_n_s8(0); 4];
        let mut b23 = [vdupq_n_s8(0); 4];
        for h in 0..2 {
            let r0 = vreinterpretq_s64_s8(vld1q_s8(wb.add(h * 16)));
            let r1 = vreinterpretq_s64_s8(vld1q_s8(wb.add(QB + h * 16)));
            let r2 = vreinterpretq_s64_s8(vld1q_s8(wb.add(2 * QB + h * 16)));
            let r3 = vreinterpretq_s64_s8(vld1q_s8(wb.add(3 * QB + h * 16)));
            b01[2 * h] = vreinterpretq_s8_s64(vzip1q_s64(r0, r1));
            b01[2 * h + 1] = vreinterpretq_s8_s64(vzip2q_s64(r0, r1));
            b23[2 * h] = vreinterpretq_s8_s64(vzip1q_s64(r2, r3));
            b23[2 * h + 1] = vreinterpretq_s8_s64(vzip2q_s64(r2, r3));
        }
        let wsb = ws.add(b * RG);
        for i in 0..MR {
            let ab = qa.add((i * nb + b) * ABLK);
            let mut c01 = vdupq_n_s32(0);
            let mut c23 = vdupq_n_s32(0);
            for c in 0..4 {
                let a = vld1q_s8(ab.add(c * 16));
                c01 = smmla(c01, a, b01[c]);
                c23 = smmla(c23, a, b23[c]);
            }
            // c01 = [q1.w0, q1.w1, q2.w0, q2.w1], c23 likewise for rows 2, 3
            let p = vreinterpretq_s32_s64(vzip1q_s64(
                vreinterpretq_s64_s32(c01),
                vreinterpretq_s64_s32(c23),
            ));
            let q = vreinterpretq_s32_s64(vzip2q_s64(
                vreinterpretq_s64_s32(c01),
                vreinterpretq_s64_s32(c23),
            ));
            let t = vmlaq_n_s32(q, p, 256);
            acc[i] = scale_add(acc[i], t, wsb, *sa.add(i * nb + b));
        }
    }
    for i in 0..MR {
        vst1q_f32(out.add(i * ldo), acc[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla_groups(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    mrows: usize,
    g0: usize,
    g1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for g in g0..g1 {
        let wg = w.add(g * nb * RG * QB);
        let wsg = ws.add(g * nb * RG);
        let mut m = 0;
        while m + 4 <= mrows {
            smmla_tile::<4>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 4;
        }
        while m < mrows {
            smmla_tile::<1>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 1;
        }
    }
}

/// The SDOT form (FEAT_DotProd without I8MM: Graviton2, Apple M1), qkern's group_dot.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sdot_tile<const MR: usize>(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    out: *mut f32,
    ldo: usize,
) {
    let mut acc = [vdupq_n_f32(0.0); MR];
    for b in 0..nb {
        let wb = w.add(b * RG * QB);
        let mut w0 = [vdupq_n_s8(0); RG];
        let mut w1 = [vdupq_n_s8(0); RG];
        for r in 0..RG {
            w0[r] = vld1q_s8(wb.add(r * QB));
            w1[r] = vld1q_s8(wb.add(r * QB + 16));
        }
        let wsb = ws.add(b * RG);
        for i in 0..MR {
            let ab = qa.add((i * nb + b) * ABLK);
            let a0 = vcombine_s8(vld1_s8(ab), vld1_s8(ab.add(16)));
            let a1 = vcombine_s8(vld1_s8(ab.add(32)), vld1_s8(ab.add(48)));
            let c0 = vcombine_s8(vld1_s8(ab.add(8)), vld1_s8(ab.add(24)));
            let c1 = vcombine_s8(vld1_s8(ab.add(40)), vld1_s8(ab.add(56)));
            let mut t = [vdupq_n_s32(0); RG];
            for r in 0..RG {
                let p = sdot(sdot(vdupq_n_s32(0), w0[r], a0), w1[r], a1);
                let q = sdot(sdot(vdupq_n_s32(0), w0[r], c0), w1[r], c1);
                t[r] = vmlaq_n_s32(q, p, 256);
            }
            let sum = vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]));
            acc[i] = scale_add(acc[i], sum, wsb, *sa.add(i * nb + b));
        }
    }
    for i in 0..MR {
        vst1q_f32(out.add(i * ldo), acc[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_groups(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    mrows: usize,
    g0: usize,
    g1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for g in g0..g1 {
        let wg = w.add(g * nb * RG * QB);
        let wsg = ws.add(g * nb * RG);
        let mut m = 0;
        while m + 4 <= mrows {
            sdot_tile::<4>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 4;
        }
        while m < mrows {
            sdot_tile::<1>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 1;
        }
    }
}

/// The AVX2 form. AVX2 has no signed int8 dot product, so each block's dot runs as VPMADDUBSW on
/// |w| and sign(w) * a (pairs stay within int16: 2 * 127 * 127 < 32768), then VPMADDWD widens to
/// int32 with the 256 / 1 weights of q1 / q2 folded in. Integer sums are exact, so the bits match
/// the other forms.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_tile<const MR: usize>(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    out: *mut f32,
    ldo: usize,
) {
    use core::arch::x86_64::*;
    let k256 = _mm256_set1_epi16(256);
    let one = _mm256_set1_epi16(1);
    let mut acc = [_mm_setzero_ps(); MR];
    for b in 0..nb {
        let wb = w.add(b * RG * QB);
        let mut wv = [_mm256_setzero_si256(); RG];
        let mut wa = [_mm256_setzero_si256(); RG];
        for r in 0..RG {
            wv[r] = _mm256_loadu_si256(wb.add(r * QB) as *const __m256i);
            wa[r] = _mm256_abs_epi8(wv[r]);
        }
        let wsb = _mm_loadu_ps(ws.add(b * RG));
        for i in 0..MR {
            // [q1 0-7 | q2 0-7 | q1 8-15 | q2 8-15], [q1 16-23 | ... ] -> q1 and q2 in k order
            let ab = qa.add((i * nb + b) * ABLK);
            let a0 = _mm256_loadu_si256(ab as *const __m256i);
            let a1 = _mm256_loadu_si256(ab.add(32) as *const __m256i);
            let q1 = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(a0, a1), 0b11_01_10_00);
            let q2 = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(a0, a1), 0b11_01_10_00);
            let mut t = [_mm256_setzero_si256(); RG];
            for r in 0..RG {
                let p = _mm256_maddubs_epi16(wa[r], _mm256_sign_epi8(q1, wv[r]));
                let q = _mm256_maddubs_epi16(wa[r], _mm256_sign_epi8(q2, wv[r]));
                t[r] = _mm256_add_epi32(_mm256_madd_epi16(p, k256), _mm256_madd_epi16(q, one));
            }
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(t[0], t[1]), _mm256_hadd_epi32(t[2], t[3]));
            let sum = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            let sc = _mm_mul_ps(wsb, _mm_set1_ps(*sa.add(i * nb + b) * INV256));
            acc[i] = _mm_fmadd_ps(_mm_cvtepi32_ps(sum), sc, acc[i]);
        }
    }
    for i in 0..MR {
        _mm_storeu_ps(out.add(i * ldo), acc[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_groups(
    w: *const i8,
    ws: *const f32,
    nb: usize,
    qa: *const i8,
    sa: *const f32,
    mrows: usize,
    g0: usize,
    g1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for g in g0..g1 {
        let wg = w.add(g * nb * RG * QB);
        let wsg = ws.add(g * nb * RG);
        let mut m = 0;
        while m + 4 <= mrows {
            avx2_tile::<4>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 4;
        }
        while m < mrows {
            avx2_tile::<1>(
                wg,
                wsg,
                nb,
                qa.add(m * nb * ABLK),
                sa.add(m * nb),
                out.add(m * ldo + g * RG),
                ldo,
            );
            m += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Our Q8_0 blocks are ggml's to the byte: random values, ties, subnormal scales, zeros.
    #[test]
    fn q8_0_blocks_are_ggmls() {
        let mut seed = 7u64;
        let mut w = Vec::new();
        for b in 0..4000 {
            let scale = 10f32.powi(b % 12 - 9);
            for i in 0..QB {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let r = (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
                w.push(match b % 4 {
                    0 if i == 0 => 127.0,
                    0 => (r * 126.0).trunc() + 0.5,
                    1 if b % 8 == 1 => 0.0,
                    _ => r * scale,
                });
            }
        }
        let mut ours = Vec::new();
        ggml_q8_0(&w, &mut ours);
        let ggmls =
            brahma_ggml_sys::quantize(brahma_ggml_sys::GGML_TYPE_Q8_0, &w, w.len() / QB, QB)
                .unwrap();
        assert!(ours == ggmls);
    }
}
