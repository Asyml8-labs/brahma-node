// SPDX-License-Identifier: AGPL-3.0-only
//! The few ggml entry points Brahma's expert kernels use: CPU set-up, a type's block layout, the
//! weight quantizers and each type's CPU dot product (ggml-cpu.h `ggml_type_traits_cpu`).
//!
//! ggml (vendored in ggml/, MIT, upstream commit in ggml/VENDOR) owns the SIMD: NEON dotprod and
//! i8mm on Graviton and Apple silicon, AVX2/AVX-512/VNNI on x86. Brahma keeps the threads, the
//! batching and the mesh.
#![allow(non_camel_case_types)]

pub mod backend;
mod conv;
pub mod graph;
mod matrix;

use std::os::raw::{c_int, c_void};
use std::sync::Once;

/// ggml's `enum ggml_type` values used here (ggml.h).
pub type ggml_type = c_int;
pub const GGML_TYPE_F32: ggml_type = 0;
pub const GGML_TYPE_F16: ggml_type = 1;
pub const GGML_TYPE_Q4_0: ggml_type = 2;
pub const GGML_TYPE_Q5_0: ggml_type = 6;
pub const GGML_TYPE_Q8_0: ggml_type = 8;
pub const GGML_TYPE_Q4_K: ggml_type = 12;
pub const GGML_TYPE_Q5_K: ggml_type = 13;
pub const GGML_TYPE_Q6_K: ggml_type = 14;
pub const GGML_TYPE_Q8_K: ggml_type = 15;
pub const GGML_TYPE_I32: ggml_type = 26;
pub const GGML_TYPE_BF16: ggml_type = 30;

// The following are ggml.h's enum ids for new quantization formats.
pub const GGML_TYPE_IQ3_XXS: ggml_type = 18;
pub const GGML_TYPE_IQ3_S: ggml_type = 21;
pub const GGML_TYPE_IQ4_XS: ggml_type = 23;
pub const GGML_TYPE_MXFP4: ggml_type = 39;

pub type ggml_from_float_t = unsafe extern "C" fn(x: *const f32, y: *mut c_void, k: i64);
pub type ggml_vec_dot_t = unsafe extern "C" fn(
    n: c_int,
    s: *mut f32,
    bs: usize,
    x: *const c_void,
    bx: usize,
    y: *const c_void,
    by: usize,
    nrc: c_int,
);

#[repr(C)]
pub struct ggml_type_traits_cpu {
    pub from_float: Option<ggml_from_float_t>,
    pub vec_dot: Option<ggml_vec_dot_t>,
    pub vec_dot_type: ggml_type,
    pub nrows: i64,
}

pub type ggml_to_float_t = unsafe extern "C" fn(x: *const c_void, y: *mut f32, k: i64);

#[repr(C)]
struct ggml_type_traits {
    type_name: *const std::os::raw::c_char,
    blck_size: i64,
    blck_size_interleave: i64,
    type_size: usize,
    is_quantized: bool,
    to_float: Option<ggml_to_float_t>,
    from_float_ref: Option<ggml_from_float_t>,
}

extern "C" {
    fn ggml_cpu_init();
    fn ggml_cpu_fp16_to_fp32(x: *const u16, y: *mut f32, n: i64);
    fn ggml_get_type_traits(t: ggml_type) -> *const ggml_type_traits;
    fn ggml_get_type_traits_cpu(t: ggml_type) -> *const ggml_type_traits_cpu;
    fn ggml_blck_size(t: ggml_type) -> i64;
    fn ggml_row_size(t: ggml_type, ne: i64) -> usize;
    fn ggml_quantize_requires_imatrix(t: ggml_type) -> bool;
    fn ggml_validate_row_data(t: ggml_type, data: *const c_void, nbytes: usize) -> bool;
    fn ggml_quantize_chunk(
        t: ggml_type,
        src: *const f32,
        dst: *mut c_void,
        start: i64,
        nrows: i64,
        n_per_row: i64,
        imatrix: *const f32,
    ) -> usize;
}

static INIT: Once = Once::new();

/// ggml's CPU tables (FP16 conversion, feature detection). Every function below calls it.
pub fn init() {
    INIT.call_once(|| unsafe { ggml_cpu_init() });
}

/// Weights per block of `t` (32 for Q8_0, 256 for the K-quants, 1 for float types).
pub fn block(t: ggml_type) -> usize {
    init();
    unsafe { ggml_blck_size(t) as usize }
}

/// Bytes for one row of `n` values of `t` (`n` a multiple of `block(t)`).
pub fn row_bytes(t: ggml_type, n: usize) -> usize {
    init();
    unsafe { ggml_row_size(t, n as i64) }
}

/// `data` is whole rows of `t` with finite block scales (ggml's own check for weights read from a
/// file). It logs to stderr what it refuses.
pub fn validate(t: ggml_type, data: &[u8]) -> bool {
    init();
    unsafe { ggml_validate_row_data(t, data.as_ptr() as *const c_void, data.len()) }
}

/// The CPU kernels for `t`: its activation type and dot product.
#[derive(Clone, Copy)]
pub struct Traits {
    pub vec_dot: ggml_vec_dot_t,
    /// The type activations are converted to before the dot product (Q8_K for the K-quants).
    pub act_type: ggml_type,
    /// Converts FP32 activations to `act_type`.
    pub act_from_f32: ggml_from_float_t,
    /// Rows the dot product can take at once (2 where i8mm kernels exist).
    pub nrows: usize,
}

pub fn traits(t: ggml_type) -> Option<Traits> {
    init();
    unsafe {
        let w = ggml_get_type_traits_cpu(t).as_ref()?;
        let a = ggml_get_type_traits_cpu(w.vec_dot_type).as_ref()?;
        Some(Traits {
            vec_dot: w.vec_dot?,
            act_type: w.vec_dot_type,
            act_from_f32: a.from_float?,
            nrows: w.nrows.max(1) as usize,
        })
    }
}

/// FP16 -> FP32 (exact), with this CPU's vector instructions.
pub fn widen_f16(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    init();
    // Safety: both sides hold `src.len()` values.
    unsafe { ggml_cpu_fp16_to_fp32(src.as_ptr(), dst.as_mut_ptr(), src.len() as i64) }
}

/// Quantizes `rows` rows of `n` FP32 values to `t`. None when `t` needs an importance matrix.
pub fn quantize(t: ggml_type, src: &[f32], rows: usize, n: usize) -> Option<Vec<u8>> {
    init();
    assert_eq!(
        src.len(),
        rows * n,
        "quantize: {} values for {rows}x{n}",
        src.len()
    );
    if unsafe { ggml_quantize_requires_imatrix(t) } {
        return None;
    }
    let mut dst = vec![0u8; rows * row_bytes(t, n)];
    let wrote = unsafe {
        ggml_quantize_chunk(
            t,
            src.as_ptr(),
            dst.as_mut_ptr() as *mut c_void,
            0,
            rows as i64,
            n as i64,
            std::ptr::null(),
        )
    };
    debug_assert_eq!(wrote, dst.len());
    Some(dst)
}

/// One row of `t` back to FP32.
pub fn dequantize_row(t: ggml_type, data: &[u8], out: &mut [f32]) {
    init();
    assert_eq!(
        data.len(),
        row_bytes(t, out.len()),
        "dequantize: {} bytes for {} values",
        data.len(),
        out.len()
    );
    let f = unsafe { ggml_get_type_traits(t).as_ref() }
        .and_then(|tr| tr.to_float)
        .expect("ggml type without to_float");
    // Safety: `data` is the whole row ggml reads for `out.len()` values.
    unsafe {
        f(
            data.as_ptr() as *const c_void,
            out.as_mut_ptr(),
            out.len() as i64,
        )
    };
}

/// `rows` rows of `n` values of `t` back to FP32 (tests and reference checks).
pub fn dequantize(t: ggml_type, data: &[u8], rows: usize, n: usize) -> Vec<f32> {
    let rb = row_bytes(t, n);
    assert_eq!(
        data.len(),
        rows * rb,
        "dequantize: {} bytes for {rows}x{n}",
        data.len()
    );
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        dequantize_row(t, &data[r * rb..(r + 1) * rb], &mut out[r * n..(r + 1) * n]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_weight_types_quantize_and_dot() {
        let cases = [
            (GGML_TYPE_IQ3_XXS, "iq3_xxs", 256),
            (GGML_TYPE_IQ3_S, "iq3_s", 256),
            (GGML_TYPE_IQ4_XS, "iq4_xs", 256),
            (GGML_TYPE_MXFP4, "mxfp4", 32),
        ];

        for (t, name, blk) in cases {
            assert_eq!(block(t), blk, "block size mismatch for {}", name);
            let (got_name, got_blk, _) = type_info(t).expect(name);
            assert_eq!(got_name, name);
            assert_eq!(got_blk, blk);
        }

        let n = 256;
        let rows = 4;
        let mut w = vec![0.0f32; rows * n];
        for (i, w_i) in w.iter_mut().enumerate() {
            *w_i = (((i * 37) % 101) as f32 / 50.0 - 1.0) * 0.1;
        }

        for (t, name, _) in cases {
            let q = quantize(t, &w, rows, n).expect(name);
            let deq = dequantize(t, &q, rows, n);
            assert_eq!(deq.len(), rows * n);

            let mut sum_sq_w = 0.0f32;
            let mut sum_sq_err = 0.0f32;
            for (d, &w_val) in deq.iter().zip(&w) {
                let err = d - w_val;
                sum_sq_w += w_val * w_val;
                sum_sq_err += err * err;
            }
            let rms = (sum_sq_err / sum_sq_w).sqrt();
            assert!(rms < 0.25, "RMS error {} too large for {}", rms, name);

            let tr = traits(t).expect(name);
            let mut x = vec![0.0f32; n];
            for (j, x_j) in x.iter_mut().enumerate().take(n) {
                *x_j = ((j * 13) % 29) as f32 / 14.0 - 1.0;
            }

            let act_rb = row_bytes(tr.act_type, n);
            let mut act_buf = vec![0u8; act_rb];
            unsafe {
                (tr.act_from_f32)(x.as_ptr(), act_buf.as_mut_ptr() as *mut c_void, n as i64);
            }

            let mut s = 0.0f32;
            unsafe {
                (tr.vec_dot)(
                    n as c_int,
                    &mut s,
                    0,
                    q.as_ptr() as *const c_void,
                    0,
                    act_buf.as_ptr() as *const c_void,
                    0,
                    1,
                );
            }

            let deq_row0 = deq[0..n].to_vec();
            let act_rounded = round_trip(tr.act_type, &x, 1, n);
            let want: f32 = deq_row0
                .iter()
                .zip(act_rounded.iter())
                .map(|(&a, &b)| a * b)
                .sum();

            assert!(
                (s - want).abs() <= 1e-3 * (1.0 + want.abs()),
                "dot mismatch for {}: got {}, want {}",
                name,
                s,
                want
            );
        }
    }
}

/// Number of ggml types (ggml.h `GGML_TYPE_COUNT`); ids at or past it are not types.
pub const GGML_TYPE_COUNT: ggml_type = 44;

/// `t`'s name, weights per block and bytes per block, for F32 or a type whose rows convert back to
/// FP32 (None: not a ggml type, a removed one, or one without `to_float`).
pub fn type_info(t: ggml_type) -> Option<(String, usize, usize)> {
    init();
    if !(0..GGML_TYPE_COUNT).contains(&t) {
        return None;
    }
    let tr = unsafe { ggml_get_type_traits(t).as_ref() }?;
    let readable = t == GGML_TYPE_F32 || tr.to_float.is_some();
    if tr.blck_size <= 0 || tr.type_size == 0 || !readable || tr.type_name.is_null() {
        return None;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(tr.type_name) }
        .to_string_lossy()
        .into_owned();
    Some((name, tr.blck_size as usize, tr.type_size))
}

/// `dequantize` for data read from a file: None when `t` has no `to_float`, `n` is not whole
/// blocks or `data` is not `rows` rows of it.
pub fn try_dequantize(t: ggml_type, data: &[u8], rows: usize, n: usize) -> Option<Vec<f32>> {
    let (_, blk, _) = type_info(t)?;
    if n == 0 || n % blk != 0 || rows.checked_mul(row_bytes(t, n)) != Some(data.len()) {
        return None;
    }
    if t == GGML_TYPE_F32 {
        return Some(
            data.chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        );
    }
    Some(dequantize(t, data, rows, n))
}

/// FP32 values as `act` (a dot product's activation type) holds them: converted and back.
pub fn round_trip(act: ggml_type, x: &[f32], rows: usize, n: usize) -> Vec<f32> {
    init();
    let from = unsafe { ggml_get_type_traits_cpu(act).as_ref() }
        .and_then(|t| t.from_float)
        .expect("ggml type without from_float");
    let rb = row_bytes(act, n);
    let mut q = vec![0u8; rows * rb];
    for r in 0..rows {
        unsafe {
            from(
                x[r * n..].as_ptr(),
                q[r * rb..].as_mut_ptr() as *mut c_void,
                n as i64,
            )
        };
    }
    if act != GGML_TYPE_Q8_K {
        return dequantize(act, &q, rows, n);
    }
    // block_q8_K (ggml-common.h): float d, int8 qs[256], int16 bsums[16]; no to_float in ggml.
    let bb = row_bytes(GGML_TYPE_Q8_K, 256);
    let mut out = Vec::with_capacity(rows * n);
    for blk in q.chunks_exact(bb) {
        let d = f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]);
        out.extend(blk[4..4 + 256].iter().map(|&v| d * (v as i8) as f32));
    }
    out
}

/// The FP32-to-`act` converter a matrix's prepared inputs use.
pub fn traits_act(act: ggml_type) -> ggml_from_float_t {
    init();
    unsafe { ggml_get_type_traits_cpu(act).as_ref() }
        .and_then(|t| t.from_float)
        .expect("ggml activation type without from_float")
}

/// ggml's interleaved-row kernels (ggml-cpu/repack.h): a GEMV over `nc` output columns for `nr`
/// activation rows (one at a time), and a GEMM for activation rows packed four at a time.
pub type ggml_gemx_t = unsafe extern "C" fn(
    n: c_int,
    s: *mut f32,
    bs: usize,
    vx: *const c_void,
    vy: *const c_void,
    nr: c_int,
    nc: c_int,
);
pub type ggml_quantize_mat_t = unsafe extern "C" fn(x: *const f32, vy: *mut c_void, k: i64);

extern "C" {
    fn brahma_repack_q4_K_8xN(src: *const c_void, dst: *mut c_void, nrows: i64, k: i64, il: c_int);
    fn brahma_repack_q8_0_4x8(src: *const c_void, dst: *mut c_void, nrows: i64, k: i64);
    fn brahma_unpack_q4_K_8xN(src: *const c_void, dst: *mut c_void, nrows: i64, k: i64, il: c_int);
    fn brahma_unpack_q8_0_4x8(src: *const c_void, dst: *mut c_void, nrows: i64, k: i64);
    fn brahma_repack_q4_K_il() -> c_int;
    fn brahma_repack_q8_0_ok() -> c_int;
    fn ggml_gemv_q4_K_8x8_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_gemm_q4_K_8x8_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_gemv_q8_0_4x8_q8_0(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_gemm_q8_0_4x8_q8_0(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_gemv_q4_K_8x4_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_gemm_q4_K_8x4_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const c_void,
        vy: *const c_void,
        nr: c_int,
        nc: c_int,
    );
    fn ggml_quantize_mat_q8_K_4x4(x: *const f32, vy: *mut c_void, k: i64);
    fn ggml_quantize_mat_q8_K_4x8(x: *const f32, vy: *mut c_void, k: i64);
    fn ggml_quantize_mat_q8_0_4x8(x: *const f32, vy: *mut c_void, k: i64);
}

/// The kernels for one repacked weight type.
#[derive(Clone, Copy)]
pub struct Packed {
    /// Weight rows interleaved per group (8 for Q4_K, 4 for Q8_0); column ranges start on them.
    pub cols: usize,
    /// Bytes of one row's quants in each interleaved run (8 or 4).
    pub il: usize,
    pub gemv: ggml_gemx_t,
    pub gemm: ggml_gemx_t,
    /// Four FP32 rows of k values into the GEMM's interleaved activation blocks.
    pub quantize4: ggml_quantize_mat_t,
}

/// The interleaved kernels for `t` when ggml would use them on this CPU (Q4_K 8x8 with AVX2 or NEON
/// i8mm, Q4_K 8x4 with NEON dotprod; Q8_0 with NEON i8mm) and the shape fits them.
pub static Q4_K_8X8: Packed = Packed {
    cols: 8,
    il: 8,
    gemv: ggml_gemv_q4_K_8x8_q8_K,
    gemm: ggml_gemm_q4_K_8x8_q8_K,
    quantize4: ggml_quantize_mat_q8_K_4x8,
};

/// Graviton3-class ARM (dotprod, no i8mm): ggml's 8x4 GEMM runs there, its 8x8 one only as plain C.
pub static Q4_K_8X4: Packed = Packed {
    cols: 8,
    il: 4,
    gemv: ggml_gemv_q4_K_8x4_q8_K,
    gemm: ggml_gemm_q4_K_8x4_q8_K,
    quantize4: ggml_quantize_mat_q8_K_4x4,
};

static Q8_0_4X8: Packed = Packed {
    cols: 4,
    il: 8,
    gemv: ggml_gemv_q8_0_4x8_q8_0,
    gemm: ggml_gemm_q8_0_4x8_q8_0,
    quantize4: ggml_quantize_mat_q8_0_4x8,
};

pub fn packed(t: ggml_type, nrows: usize, k: usize) -> Option<&'static Packed> {
    init();
    unsafe {
        match t {
            GGML_TYPE_Q4_K if nrows % 8 == 0 && k % 256 == 0 => match brahma_repack_q4_K_il() {
                8 => Some(&Q4_K_8X8),
                4 => Some(&Q4_K_8X4),
                _ => None,
            },
            GGML_TYPE_Q8_0 if brahma_repack_q8_0_ok() != 0 && nrows % 4 == 0 && k % 32 == 0 => {
                Some(&Q8_0_4X8)
            }
            _ => None,
        }
    }
}

/// `nrows` rows of `t` interleaved for `pk`'s kernels (same size as `data`).
pub fn repack(pk: &Packed, t: ggml_type, data: &[u8], nrows: usize, k: usize) -> Vec<u8> {
    init();
    assert_eq!(
        data.len(),
        nrows * row_bytes(t, k),
        "repack: {} bytes for {nrows}x{k}",
        data.len()
    );
    let mut out = vec![0u8; data.len()];
    let (s, d) = (
        data.as_ptr() as *const c_void,
        out.as_mut_ptr() as *mut c_void,
    );
    unsafe {
        match t {
            GGML_TYPE_Q4_K => brahma_repack_q4_K_8xN(s, d, nrows as i64, k as i64, pk.il as c_int),
            GGML_TYPE_Q8_0 => brahma_repack_q8_0_4x8(s, d, nrows as i64, k as i64),
            _ => panic!("repack: no interleaved layout for type {t}"),
        }
    }
    out
}

/// The inverse of `repack`: interleaved blocks back to plain rows.
pub fn unpack(pk: &Packed, t: ggml_type, data: &[u8], nrows: usize, k: usize) -> Vec<u8> {
    init();
    assert_eq!(
        data.len(),
        nrows * row_bytes(t, k),
        "unpack: {} bytes for {nrows}x{k}",
        data.len()
    );
    let mut out = vec![0u8; data.len()];
    let (s, d) = (
        data.as_ptr() as *const c_void,
        out.as_mut_ptr() as *mut c_void,
    );
    unsafe {
        match t {
            GGML_TYPE_Q4_K => brahma_unpack_q4_K_8xN(s, d, nrows as i64, k as i64, pk.il as c_int),
            GGML_TYPE_Q8_0 => brahma_unpack_q8_0_4x8(s, d, nrows as i64, k as i64),
            _ => panic!("unpack: no interleaved layout for type {t}"),
        }
    }
    out
}
