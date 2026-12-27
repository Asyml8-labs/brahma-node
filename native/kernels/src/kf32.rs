// SPDX-License-Identifier: AGPL-3.0-only
//! FP32 weights stored K-major (`W[k][n]`, the transposed layout torch's FP32 expert kernel keeps
//! for `x @ W`), as an outer-product tile: per k, a contiguous run of weights times one activation.
//!
//! Every output is one fused multiply-add chain over k = 0..K in order, starting from 0. That is
//! the same for every tile shape, so a row's result does not depend on how many rows share the call
//! (batched decode rows are bit for bit their one-row calls), on the thread split, or on whether the
//! NEON or the generic form ran.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// out[m * ldo + n] = sum_k x[m * ldx + k] * w[k * ldw + n] for m in 0..mrows, n in n0..n1.
///
/// # Safety
/// `x` holds `mrows` rows of `k` floats at stride `ldx`; `w` holds `k` rows of at least `n1`
/// floats at stride `ldw`; `out` has room for `mrows` rows at stride `ldo` up to column `n1`.
pub(crate) unsafe fn kmajor(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
    neon: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if neon {
        return neon_kmajor(x, ldx, mrows, w, ldw, k, n0, n1, out, ldo);
    }
    let _ = neon;
    generic_kmajor(x, ldx, mrows, w, ldw, k, n0, n1, out, ldo)
}

#[inline(always)]
unsafe fn generic_body(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    const NB: usize = 32;
    let mut c = n0;
    while c < n1 {
        let width = NB.min(n1 - c);
        for m in 0..mrows {
            let mut acc = [0f32; NB];
            let xr = x.add(m * ldx);
            for kk in 0..k {
                let xv = *xr.add(kk);
                let wr = w.add(kk * ldw + c);
                for j in 0..width {
                    acc[j] = (*wr.add(j)).mul_add(xv, acc[j]);
                }
            }
            let o = out.add(m * ldo + c);
            for j in 0..width {
                *o.add(j) = acc[j];
            }
        }
        c += width;
    }
}

unsafe fn generic_kmajor(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::Features::detect().fma && crate::cpu::Features::detect().avx2 {
        return avx2_kmajor(x, ldx, mrows, w, ldw, k, n0, n1, out, ldo);
    }
    generic_body(x, ldx, mrows, w, ldw, k, n0, n1, out, ldo)
}

/// AVX2+FMA: register tiles of MR rows by 8*NV columns, so a prompt's rows share each weight load
/// (the generic loop streams the weights once per row). Every output is the same vfmadd chain over
/// k = 0..K in order from 0 as the generic form, so results match it bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_kmajor(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut c = n0;
    if mrows >= 4 {
        while c + 16 <= n1 {
            avx2_panel::<6, 2>(x, ldx, mrows, w, ldw, k, c, out, ldo);
            c += 16;
        }
    } else {
        while c + 32 <= n1 {
            avx2_panel::<1, 4>(x, ldx, mrows, w, ldw, k, c, out, ldo);
            c += 32;
        }
    }
    while c + 8 <= n1 {
        avx2_panel::<1, 1>(x, ldx, mrows, w, ldw, k, c, out, ldo);
        c += 8;
    }
    if c < n1 {
        generic_body(x, ldx, mrows, w, ldw, k, c, n1, out, ldo);
    }
}

/// Columns c..c+8*NV for all rows: tiles of MR rows, then single rows for the rest.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_panel<const MR: usize, const NV: usize>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    c: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut m = 0;
    while m + MR <= mrows {
        avx2_tile::<MR, NV>(
            x.add(m * ldx),
            ldx,
            w.add(c),
            ldw,
            k,
            out.add(m * ldo + c),
            ldo,
        );
        m += MR;
    }
    while m < mrows {
        avx2_tile::<1, NV>(
            x.add(m * ldx),
            ldx,
            w.add(c),
            ldw,
            k,
            out.add(m * ldo + c),
            ldo,
        );
        m += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn avx2_tile<const MR: usize, const NV: usize>(
    x: *const f32,
    ldx: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    use core::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); NV]; MR];
    for kk in 0..k {
        let wp = w.add(kk * ldw);
        let mut wv = [_mm256_setzero_ps(); NV];
        for j in 0..NV {
            wv[j] = _mm256_loadu_ps(wp.add(8 * j));
        }
        for i in 0..MR {
            let xs = _mm256_broadcast_ss(&*x.add(i * ldx + kk));
            for j in 0..NV {
                acc[i][j] = _mm256_fmadd_ps(wv[j], xs, acc[i][j]);
            }
        }
    }
    for i in 0..MR {
        for j in 0..NV {
            _mm256_storeu_ps(out.add(i * ldo + 8 * j), acc[i][j]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn tile<const MR: usize, const NV: usize>(
    x: *const f32,
    ldx: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut acc = [[vdupq_n_f32(0.0); NV]; MR];
    let k4 = k & !3;
    let mut kk = 0;
    while kk < k4 {
        let mut xv = [vdupq_n_f32(0.0); MR];
        for i in 0..MR {
            xv[i] = vld1q_f32(x.add(i * ldx + kk));
        }
        macro_rules! step {
            ($s:literal) => {{
                let wp = w.add((kk + $s) * ldw);
                let mut wv = [vdupq_n_f32(0.0); NV];
                for j in 0..NV {
                    wv[j] = vld1q_f32(wp.add(4 * j));
                }
                for i in 0..MR {
                    for j in 0..NV {
                        acc[i][j] = vfmaq_laneq_f32::<$s>(acc[i][j], wv[j], xv[i]);
                    }
                }
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        kk += 4;
    }
    while kk < k {
        let wp = w.add(kk * ldw);
        let mut wv = [vdupq_n_f32(0.0); NV];
        for j in 0..NV {
            wv[j] = vld1q_f32(wp.add(4 * j));
        }
        for i in 0..MR {
            let xs = vdupq_n_f32(*x.add(i * ldx + kk));
            for j in 0..NV {
                acc[i][j] = vfmaq_f32(acc[i][j], wv[j], xs);
            }
        }
        kk += 1;
    }
    for i in 0..MR {
        for j in 0..NV {
            vst1q_f32(out.add(i * ldo + 4 * j), acc[i][j]);
        }
    }
}

/// Columns c..c+4*NV for all rows, in row tiles of MR (then smaller ones for the rest).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn col_panel<const MR: usize, const NV: usize>(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    c: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut m = 0;
    while m + MR <= mrows {
        tile::<MR, NV>(
            x.add(m * ldx),
            ldx,
            w.add(c),
            ldw,
            k,
            out.add(m * ldo + c),
            ldo,
        );
        m += MR;
    }
    while m < mrows {
        tile::<1, NV>(
            x.add(m * ldx),
            ldx,
            w.add(c),
            ldw,
            k,
            out.add(m * ldo + c),
            ldo,
        );
        m += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon_kmajor(
    x: *const f32,
    ldx: usize,
    mrows: usize,
    w: *const f32,
    ldw: usize,
    k: usize,
    n0: usize,
    n1: usize,
    out: *mut f32,
    ldo: usize,
) {
    let mut c = n0;
    if mrows >= 4 {
        while c + 16 <= n1 {
            col_panel::<4, 4>(x, ldx, mrows, w, ldw, k, c, out, ldo);
            c += 16;
        }
    } else if mrows >= 2 {
        while c + 32 <= n1 {
            col_panel::<2, 8>(x, ldx, mrows, w, ldw, k, c, out, ldo);
            c += 32;
        }
    } else {
        while c + 64 <= n1 {
            col_panel::<1, 16>(x, ldx, mrows, w, ldw, k, c, out, ldo);
            c += 64;
        }
    }
    while c + 16 <= n1 {
        col_panel::<1, 4>(x, ldx, mrows, w, ldw, k, c, out, ldo);
        c += 16;
    }
    while c + 4 <= n1 {
        col_panel::<1, 1>(x, ldx, mrows, w, ldw, k, c, out, ldo);
        c += 4;
    }
    if c < n1 {
        generic_body(x, ldx, mrows, w, ldw, k, c, n1, out, ldo);
    }
}
