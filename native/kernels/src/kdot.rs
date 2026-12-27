// SPDX-License-Identifier: AGPL-3.0-only
//! Row-major weights (`W[n][k]`, torch's `nn.Linear` layout and the layout of the FP16 expert files)
//! as dot products, for FP32, for FP16 widened to FP32 (FCVTL on aarch64, VCVTPH2PS (F16C) on
//! x86_64, then FMA in FP32: no precision is
//! lost against an FP32 kernel built from the same FP16 file; only the summation order differs), and
//! for BF16 widened the same way (a 16-bit shift): BF16 weights, FP32 activations and arithmetic.
//!
//! Each output keeps 8 partial sums (lane j sums k = j mod 8 over the first K - K%8 weights, one
//! fused multiply-add chain each), combined as (p[0..4] + p[4..8]) lane-wise, then
//! (l0 + l1) + (l2 + l3), then the last K%8 weights chained on with fused multiply-adds. Every tile
//! shape, thread split and the generic form compute exactly that, so rows are independent of each
//! other bit for bit.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::conv::f16_to_f32;
use crate::cpu::Features;

pub(crate) trait Elem: Copy + Send + Sync + 'static {
    fn to_f32(self) -> f32;
    /// 8 consecutive elements widened to two FP32 vectors.
    #[cfg(target_arch = "aarch64")]
    unsafe fn load8(p: *const Self) -> (float32x4_t, float32x4_t);
    /// 8 consecutive elements widened to one FP32 vector (AVX2, F16C).
    #[cfg(target_arch = "x86_64")]
    unsafe fn load8x(p: *const Self) -> __m256;
}

impl Elem for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8(p: *const f32) -> (float32x4_t, float32x4_t) {
        (vld1q_f32(p), vld1q_f32(p.add(4)))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8x(p: *const f32) -> __m256 {
        _mm256_loadu_ps(p)
    }
}

/// binary16 bits.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F16(pub u16);

impl Elem for F16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        f16_to_f32(self.0)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8(p: *const F16) -> (float32x4_t, float32x4_t) {
        let v = vld1q_u16(p as *const u16);
        let lo: float32x4_t;
        let hi: float32x4_t;
        // FCVTL / FCVTL2: half -> single, exact. Base Advanced SIMD (no FEAT_FP16 needed).
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {v:v}.4h",
            "fcvtl2 {hi:v}.4s, {v:v}.8h",
            v = in(vreg) v,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack, preserves_flags)
        );
        (lo, hi)
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8x(p: *const F16) -> __m256 {
        // VCVTPH2PS: half -> single, exact
        _mm256_cvtph_ps(_mm_loadu_si128(p as *const __m128i))
    }
}

/// bfloat16 bits: widening is a 16-bit shift, exact.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Bf16(pub u16);

impl Elem for Bf16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        crate::conv::bf16_to_f32(self.0)
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8(p: *const Bf16) -> (float32x4_t, float32x4_t) {
        let v = vld1q_u16(p as *const u16);
        (
            vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(v))),
            vreinterpretq_f32_u32(vshll_high_n_u16::<16>(v)),
        )
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8x(p: *const Bf16) -> __m256 {
        let v = _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i));
        _mm256_castsi256_ps(_mm256_slli_epi32::<16>(v))
    }
}

/// binary16 bits read as bfloat16: widened exactly (FCVTL), then rounded to the nearest BF16 (ties
/// to even), so an FP16 file serves BF16 weights in place with no converted copy. For weights that
/// came from a BF16 checkpoint every normal value round-trips unchanged.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct F16AsBf16(pub u16);

impl Elem for F16AsBf16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        crate::conv::round_bf16(f16_to_f32(self.0))
    }
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn load8(p: *const F16AsBf16) -> (float32x4_t, float32x4_t) {
        let (lo, hi) = F16::load8(p as *const F16);
        (round8(lo), round8(hi))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn load8x(p: *const F16AsBf16) -> __m256 {
        // round to BF16 as round8 does
        let b = _mm256_castps_si256(F16::load8x(p as *const F16));
        let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(b), _mm256_set1_epi32(1));
        let r = _mm256_add_epi32(b, _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd));
        _mm256_castsi256_ps(_mm256_and_si256(
            r,
            _mm256_set1_epi32(0xffff_0000u32 as i32),
        ))
    }
}

/// f32 lanes rounded to BF16 (nearest, ties to even), as `conv::round_bf16` does for finite values.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn round8(v: float32x4_t) -> float32x4_t {
    let b = vreinterpretq_u32_f32(v);
    let odd = vandq_u32(vshrq_n_u32::<16>(b), vdupq_n_u32(1));
    let r = vaddq_u32(b, vaddq_u32(vdupq_n_u32(0x7fff), odd));
    vreinterpretq_f32_u32(vandq_u32(r, vdupq_n_u32(0xffff_0000)))
}

/// out[m * ldo + n] = dot(w[n * k ..], x[m * ldx ..]) for m in 0..mrows, n in n0..n1.
///
/// # Safety
/// `x`: `mrows` rows of `k` floats at stride `ldx`; `w`: at least `n1` rows of `k` elements;
/// `out`: room for `mrows` rows at stride `ldo` up to column `n1`.
pub(crate) unsafe fn rows<E: Elem>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
    f: &Features,
) {
    // Blocks of MB activation rows, each against every weight row in [n0, n1): a block's rows stay
    // in cache while the weight rows stream past (one weight panel against all of a prompt's rows
    // read the activations from memory once per panel). Each output is still its own dot product
    // over all of k, so a row's result does not depend on the batch or the blocking.
    const MB: usize = 16;
    let mut m0 = 0;
    while m0 < mrows {
        let mb = MB.min(mrows - m0);
        let (xb, ob) = (x.add(m0 * ldx), out.add(m0 * ldo));
        #[cfg(target_arch = "aarch64")]
        if f.neon {
            neon_rows::<E>(xb, ldx, mb, w, k, n0, n1, ob, ldo);
            m0 += mb;
            continue;
        }
        #[cfg(target_arch = "x86_64")]
        if f.avx2 && f.fma && f.f16c {
            avx2_rows::<E>(xb, ldx, mb, w, k, n0, n1, ob, ldo);
            m0 += mb;
            continue;
        }
        let _ = f;
        generic_body(xb, ldx, mb, w, k, n0, n1, ob, ldo);
        m0 += mb;
    }
}

/// The reference arithmetic for one output.
#[inline(always)]
pub(crate) unsafe fn dot1<E: Elem>(x: *const f32, w: *const E, k: usize) -> f32 {
    let k8 = k & !7;
    let mut p = [0f32; 8];
    let mut kk = 0;
    while kk < k8 {
        for j in 0..8 {
            p[j] = (*w.add(kk + j)).to_f32().mul_add(*x.add(kk + j), p[j]);
        }
        kk += 8;
    }
    let v = [p[0] + p[4], p[1] + p[5], p[2] + p[6], p[3] + p[7]];
    let mut r = (v[0] + v[1]) + (v[2] + v[3]);
    while kk < k {
        r = (*w.add(kk)).to_f32().mul_add(*x.add(kk), r);
        kk += 1;
    }
    r
}

#[inline(always)]
unsafe fn generic_body<E: Elem>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for n in n0..n1 {
        let wr = w.add(n * k);
        for m in 0..mrows {
            *out.add(m * ldo + n) = dot1(x.add(m * ldx), wr, k);
        }
    }
}

/// MR activation rows x NR weight rows, all of k, in 8-lane AVX2 vectors: lane j is the generic
/// form's partial sum p[j], and the lanes combine in its order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn xtile<E: Elem, const MR: usize, const NR: usize>(
    x: *const f32,
    ldx: usize,
    w: *const E,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut acc = [[_mm256_setzero_ps(); NR]; MR];
    let k8 = k & !7;
    let mut kk = 0;
    while kk < k8 {
        let mut wv = [_mm256_setzero_ps(); NR];
        for (j, v) in wv.iter_mut().enumerate() {
            *v = E::load8x(w.add(j * k + kk));
        }
        for (i, a) in acc.iter_mut().enumerate() {
            let xv = _mm256_loadu_ps(x.add(i * ldx + kk));
            for j in 0..NR {
                a[j] = _mm256_fmadd_ps(wv[j], xv, a[j]);
            }
        }
        kk += 8;
    }
    for (i, a) in acc.iter().enumerate() {
        for (j, v) in a.iter().enumerate() {
            let h = _mm_add_ps(_mm256_castps256_ps128(*v), _mm256_extractf128_ps::<1>(*v));
            let mut t = [0f32; 4];
            _mm_storeu_ps(t.as_mut_ptr(), h);
            let mut r = (t[0] + t[1]) + (t[2] + t[3]);
            let wr = w.add(j * k);
            for kt in kk..k {
                r = (*wr.add(kt)).to_f32().mul_add(*x.add(i * ldx + kt), r);
            }
            *out.add(i * ldo + j) = r;
        }
    }
}

/// Weight rows [n, n + NR) against all `mrows` activation rows, MR at a time.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn xpanel<E: Elem, const MR: usize, const NR: usize>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut m = 0;
    while m + MR <= mrows {
        xtile::<E, MR, NR>(
            x.add(m * ldx),
            ldx,
            w.add(n * k),
            k,
            out.add(m * ldo + n),
            ldo,
        );
        m += MR;
    }
    while m < mrows {
        xtile::<E, 1, NR>(
            x.add(m * ldx),
            ldx,
            w.add(n * k),
            k,
            out.add(m * ldo + n),
            ldo,
        );
        m += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn avx2_rows<E: Elem>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut n = n0;
    if mrows >= 2 {
        while n + 4 <= n1 {
            xpanel::<E, 2, 4>(x, ldx, mrows, w, k, n, out, ldo);
            n += 4;
        }
    } else {
        while n + 8 <= n1 {
            xpanel::<E, 1, 8>(x, ldx, mrows, w, k, n, out, ldo);
            n += 8;
        }
        while n + 4 <= n1 {
            xpanel::<E, 1, 4>(x, ldx, mrows, w, k, n, out, ldo);
            n += 4;
        }
    }
    while n < n1 {
        xpanel::<E, 1, 1>(x, ldx, mrows, w, k, n, out, ldo);
        n += 1;
    }
}

/// MR activation rows x NR weight rows, all of k.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile<E: Elem, const MR: usize, const NR: usize>(
    x: *const f32,
    ldx: usize,
    w: *const E,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    let z = vdupq_n_f32(0.0);
    let mut lo = [[z; NR]; MR];
    let mut hi = [[z; NR]; MR];
    let k8 = k & !7;
    let mut kk = 0;
    while kk < k8 {
        let mut wl = [z; NR];
        let mut wh = [z; NR];
        for j in 0..NR {
            let (a, b) = E::load8(w.add(j * k + kk));
            wl[j] = a;
            wh[j] = b;
        }
        for i in 0..MR {
            let xp = x.add(i * ldx + kk);
            let xl = vld1q_f32(xp);
            let xh = vld1q_f32(xp.add(4));
            for j in 0..NR {
                lo[i][j] = vfmaq_f32(lo[i][j], wl[j], xl);
                hi[i][j] = vfmaq_f32(hi[i][j], wh[j], xh);
            }
        }
        kk += 8;
    }
    for i in 0..MR {
        let mut j = 0;
        while j + 4 <= NR {
            let s0 = vaddq_f32(lo[i][j], hi[i][j]);
            let s1 = vaddq_f32(lo[i][j + 1], hi[i][j + 1]);
            let s2 = vaddq_f32(lo[i][j + 2], hi[i][j + 2]);
            let s3 = vaddq_f32(lo[i][j + 3], hi[i][j + 3]);
            let mut r = vpaddq_f32(vpaddq_f32(s0, s1), vpaddq_f32(s2, s3));
            if kk < k {
                let mut t = [0f32; 4];
                vst1q_f32(t.as_mut_ptr(), r);
                for (q, tq) in t.iter_mut().enumerate() {
                    let wr = w.add((j + q) * k);
                    for kt in kk..k {
                        *tq = (*wr.add(kt)).to_f32().mul_add(*x.add(i * ldx + kt), *tq);
                    }
                }
                r = vld1q_f32(t.as_ptr());
            }
            vst1q_f32(out.add(i * ldo + j), r);
            j += 4;
        }
        while j < NR {
            let s = vaddq_f32(lo[i][j], hi[i][j]);
            let mut r = vaddvq_f32(s);
            let wr = w.add(j * k);
            for kt in kk..k {
                r = (*wr.add(kt)).to_f32().mul_add(*x.add(i * ldx + kt), r);
            }
            *out.add(i * ldo + j) = r;
            j += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn row_panel<E: Elem, const MR: usize, const NR: usize>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut m = 0;
    while m + MR <= mrows {
        tile::<E, MR, NR>(
            x.add(m * ldx),
            ldx,
            w.add(n * k),
            k,
            out.add(m * ldo + n),
            ldo,
        );
        m += MR;
    }
    while m < mrows {
        tile::<E, 1, NR>(
            x.add(m * ldx),
            ldx,
            w.add(n * k),
            k,
            out.add(m * ldo + n),
            ldo,
        );
        m += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_rows<E: Elem>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const E,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut n = n0;
    if mrows >= 2 && std::mem::size_of::<E>() == 2 {
        // FP16/BF16 weights: each panel of 4 rows widened to FP32 once for all of this block's
        // activation rows (the tile would widen it again for every row pair). Widening is exact,
        // so every output is the same number the narrow tile computes.
        let mut wide = vec![0f32; 4 * k];
        let k8 = k & !7;
        while n + 4 <= n1 {
            for j in 0..4 {
                let src = w.add((n + j) * k);
                let dst = wide.as_mut_ptr().add(j * k);
                let mut kk = 0;
                while kk < k8 {
                    let (a, b) = E::load8(src.add(kk));
                    vst1q_f32(dst.add(kk), a);
                    vst1q_f32(dst.add(kk + 4), b);
                    kk += 8;
                }
                while kk < k {
                    *dst.add(kk) = (*src.add(kk)).to_f32();
                    kk += 1;
                }
            }
            row_panel::<f32, 2, 4>(x, ldx, mrows, wide.as_ptr(), k, 0, out.add(n), ldo);
            n += 4;
        }
    } else if mrows >= 2 {
        while n + 4 <= n1 {
            row_panel::<E, 2, 4>(x, ldx, mrows, w, k, n, out, ldo);
            n += 4;
        }
    } else {
        while n + 8 <= n1 {
            row_panel::<E, 1, 8>(x, ldx, mrows, w, k, n, out, ldo);
            n += 8;
        }
        while n + 4 <= n1 {
            row_panel::<E, 1, 4>(x, ldx, mrows, w, k, n, out, ldo);
            n += 4;
        }
    }
    while n < n1 {
        row_panel::<E, 1, 1>(x, ldx, mrows, w, k, n, out, ldo);
        n += 1;
    }
}
