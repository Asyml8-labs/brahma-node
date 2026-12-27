// SPDX-License-Identifier: AGPL-3.0-only
//! BF16 weights, row-major (`W[n][k]`), with BFMMLA (FEAT_BF16): each instruction multiplies a pair
//! of activation rows by a pair of weight rows over 4 k, into a 2x2 FP32 tile.
//!
//! Activations are rounded to BF16 (round to nearest even) before the product, the rounding point
//! of the torch BF16 path (`x.to(bfloat16)` before `F.linear`); sums accumulate in FP32 and the
//! outputs stay FP32. Activations are packed in row pairs ([pair][k/4][2 rows][4]); an odd last row
//! is paired with zeros. A row's lanes in a BFMMLA tile depend only on that row and the weights,
//! so a row's output is the same whatever rows share the call.
//!
//! Without FEAT_BF16 (or on x86) the generic form does the same products and pairwise sums in FP32
//! with round-to-nearest; BFMMLA rounds its intermediate sums to odd, so the two agree to an ulp or
//! so per step rather than bit for bit.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

use crate::conv::{bf16_to_f32, f32_to_bf16};

/// Number of u16 in the packed activations of `mrows` rows of length `k`.
pub(crate) fn packed_len(mrows: usize, k: usize) -> usize {
    mrows.div_ceil(2) * k.div_ceil(4) * 8
}

/// Pack columns [c0, c1) (multiples of 4, or c1 == k) of `mrows` FP32 rows into `dst`
/// (packed_len(mrows, k) long, zero where nothing is written).
///
/// # Safety
/// `x` holds `mrows` rows of at least `c1` floats at stride `ldx`; `dst` is packed_len long.
pub(crate) unsafe fn pack(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    k: usize,
    c0: usize,
    c1: usize,
    dst: *mut u16,
) {
    let kc = k.div_ceil(4);
    for m in 0..mrows {
        let pair = m / 2;
        let half = (m % 2) * 4;
        let xr = x.add(m * ldx);
        for c in c0..c1 {
            let d = dst.add((pair * kc + c / 4) * 8 + half + c % 4);
            *d = f32_to_bf16(*xr.add(c));
        }
    }
}

/// out[m * ldo + n] for m in 0..mrows, n in n0..n1 from packed activations `a` and BF16 weights.
///
/// # Safety
/// `a` is a packed buffer for `mrows` rows of length `k`; `w` has at least `n1` rows of `k`; `out`
/// has room for `mrows` rows at stride `ldo` up to column `n1`.
pub(crate) unsafe fn rows(
    a: *const u16,
    mrows: usize,
    w: *const u16,
    k: usize,
    n_total: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
    bf16: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if bf16 && k % 4 == 0 {
        return neon_rows(a, mrows, w, k, n_total, n0, n1, out, ldo);
    }
    let _ = n_total;
    let _ = bf16;
    generic_rows(a, mrows, w, k, n0, n1, out, ldo)
}

#[inline(always)]
unsafe fn generic_one(a: *const u16, m: usize, w: *const u16, k: usize) -> f32 {
    let kc = k.div_ceil(4);
    let base = a.add((m / 2) * kc * 8 + (m % 2) * 4);
    // two sums, even and odd 4-chunks, as the vector tile keeps them (two BFMMLA chains)
    let mut acc = [0f32; 2];
    for c in 0..kc {
        let ap = base.add(c * 8);
        let mut pr = [0f32; 4];
        for (t, p) in pr.iter_mut().enumerate() {
            let kk = c * 4 + t;
            if kk < k {
                *p = bf16_to_f32(*ap.add(t)) * bf16_to_f32(*w.add(kk));
            }
        }
        acc[c % 2] += pr[0] + pr[1];
        acc[c % 2] += pr[2] + pr[3];
    }
    acc[0] + acc[1]
}

unsafe fn generic_rows(
    a: *const u16,
    mrows: usize,
    w: *const u16,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    for n in n0..n1 {
        for m in 0..mrows {
            *out.add(m * ldo + n) = generic_one(a, m, w.add(n * k), k);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn bfmmla(acc: float32x4_t, a: uint16x8_t, b: uint16x8_t) -> float32x4_t {
    let mut r = acc;
    core::arch::asm!(
        "bfmmla {r:v}.4s, {a:v}.8h, {b:v}.8h",
        r = inout(vreg) r,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags)
    );
    r
}

/// MP activation-row pairs x NP weight-row pairs (weight rows n.. n + 2*NP), all of k (k % 4 == 0).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile<const MP: usize, const NP: usize>(
    a: *const u16,
    kc: usize,
    w: *const u16,
    k: usize,
    out: *mut f32,
    ldo: usize,
    rows_left: usize,
) {
    let z = vdupq_n_f32(0.0);
    let mut acc = [[z; NP]; MP];
    let mut acc1 = [[z; NP]; MP]; // odd 4-chunks: a second chain halves the BFMMLA latency wait
    let k8 = k & !7;
    let mut kk = 0;
    while kk < k8 {
        let mut b0 = [vdupq_n_u16(0); NP];
        let mut b1 = [vdupq_n_u16(0); NP];
        for j in 0..NP {
            let r0 = vreinterpretq_u64_u16(vld1q_u16(w.add(2 * j * k + kk)));
            let r1 = vreinterpretq_u64_u16(vld1q_u16(w.add((2 * j + 1) * k + kk)));
            b0[j] = vreinterpretq_u16_u64(vzip1q_u64(r0, r1));
            b1[j] = vreinterpretq_u16_u64(vzip2q_u64(r0, r1));
        }
        for i in 0..MP {
            let ap = a.add((i * kc + kk / 4) * 8);
            let a0 = vld1q_u16(ap);
            let a1 = vld1q_u16(ap.add(8));
            for j in 0..NP {
                acc[i][j] = bfmmla(acc[i][j], a0, b0[j]);
                acc1[i][j] = bfmmla(acc1[i][j], a1, b1[j]);
            }
        }
        kk += 8;
    }
    if kk < k {
        // k % 8 == 4: one more 4-chunk
        let mut b0 = [vdupq_n_u16(0); NP];
        for j in 0..NP {
            b0[j] = vcombine_u16(
                vld1_u16(w.add(2 * j * k + kk)),
                vld1_u16(w.add((2 * j + 1) * k + kk)),
            );
        }
        for i in 0..MP {
            let a0 = vld1q_u16(a.add((i * kc + kk / 4) * 8));
            for j in 0..NP {
                acc[i][j] = bfmmla(acc[i][j], a0, b0[j]);
            }
        }
    }
    for i in 0..MP {
        for j in 0..NP {
            let v = vaddq_f32(acc[i][j], acc1[i][j]);
            let o0 = out.add(2 * i * ldo + 2 * j);
            vst1_f32(o0, vget_low_f32(v));
            if 2 * i + 1 < rows_left {
                vst1_f32(o0.add(ldo), vget_high_f32(v));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn col_panel<const MP: usize, const NP: usize>(
    a: *const u16,
    mrows: usize,
    w: *const u16,
    k: usize,
    n: usize,
    out: *mut f32,
    ldo: usize,
) {
    let kc = k / 4;
    let pairs = mrows.div_ceil(2);
    let mut p = 0;
    while p + MP <= pairs {
        tile::<MP, NP>(
            a.add(p * kc * 8),
            kc,
            w.add(n * k),
            k,
            out.add(2 * p * ldo + n),
            ldo,
            mrows - 2 * p,
        );
        p += MP;
    }
    while p < pairs {
        tile::<1, NP>(
            a.add(p * kc * 8),
            kc,
            w.add(n * k),
            k,
            out.add(2 * p * ldo + n),
            ldo,
            mrows - 2 * p,
        );
        p += 1;
    }
}

/// Column `c` alone, computed in its weight-row pair (c & !1, c | 1) like every other column, so a
/// column's bits don't depend on where a task's range starts or ends. The last column of an odd
/// total has no pair and always takes the generic form.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn one_col(
    a: *const u16,
    mrows: usize,
    w: *const u16,
    k: usize,
    n_total: usize,
    c: usize,
    out: *mut f32,
    ldo: usize,
) {
    let base = c & !1;
    if base + 1 >= n_total {
        return generic_rows(a, mrows, w, k, c, c + 1, out, ldo);
    }
    let kc = k / 4;
    let mut tmp = [0f32; 4];
    for p in 0..mrows.div_ceil(2) {
        tile::<1, 1>(
            a.add(p * kc * 8),
            kc,
            w.add(base * k),
            k,
            tmp.as_mut_ptr(),
            2,
            2,
        );
        for r in 0..2 {
            if 2 * p + r < mrows {
                *out.add((2 * p + r) * ldo + c) = tmp[r * 2 + (c - base)];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,bf16")]
unsafe fn neon_rows(
    a: *const u16,
    mrows: usize,
    w: *const u16,
    k: usize,
    n_total: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut n = n0;
    if n % 2 == 1 && n < n1 {
        one_col(a, mrows, w, k, n_total, n, out, ldo);
        n += 1;
    }
    if mrows >= 3 {
        while n + 8 <= n1 {
            col_panel::<2, 4>(a, mrows, w, k, n, out, ldo);
            n += 8;
        }
    } else {
        while n + 16 <= n1 {
            col_panel::<1, 8>(a, mrows, w, k, n, out, ldo);
            n += 16;
        }
    }
    while n + 2 <= n1 {
        col_panel::<1, 1>(a, mrows, w, k, n, out, ldo);
        n += 2;
    }
    if n < n1 {
        one_col(a, mrows, w, k, n_total, n, out, ldo);
    }
}
