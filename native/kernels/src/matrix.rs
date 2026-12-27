// SPDX-License-Identifier: AGPL-3.0-only
//! One weight matrix (y = x W^T, W logically [n][k]) in one of the stored forms, and the activation
//! preparation each form needs.

use crate::conv::{bf16_to_f32, f16_to_f32, f32_to_bf16, round_bf16};
use crate::cpu::Features;
use crate::kdot::{Bf16, F16AsBf16, F16};
use crate::kq8::{self, ABLK, QB, RG};
use crate::store::{shape_err, Error, Result, Store};
use crate::{kbf16, kdot, kf32};
use brahma_ggml_sys as gg;

/// Weight precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    Int8,
    /// ggml block formats (weights quantized at load; ggml's CPU dot products): 8.5, 6.6, 5.5 and
    /// 4.5 bits a weight.
    Q8_0,
    Q6K,
    Q5K,
    Q4K,
    /// OCP MX 4-bit floats, 4.25 bits a weight: what MXFP4 expert files (version 3) store.
    Mxfp4,
}

impl Dtype {
    /// Every precision, most exact first (the order a host tries them in when RAM is short).
    pub const ALL: [Dtype; 9] = [
        Dtype::F32,
        Dtype::F16,
        Dtype::Bf16,
        Dtype::Q8_0,
        Dtype::Int8,
        Dtype::Q6K,
        Dtype::Q5K,
        Dtype::Q4K,
        Dtype::Mxfp4,
    ];

    /// The ggml type for a ggml-backed precision.
    pub fn ggml(&self) -> Option<gg::ggml_type> {
        Some(match self {
            Dtype::Q8_0 => gg::GGML_TYPE_Q8_0,
            Dtype::Q6K => gg::GGML_TYPE_Q6_K,
            Dtype::Q5K => gg::GGML_TYPE_Q5_K,
            Dtype::Q4K => gg::GGML_TYPE_Q4_K,
            Dtype::Mxfp4 => gg::GGML_TYPE_MXFP4,
            _ => return None,
        })
    }

    /// Bytes per weight (block scales included).
    pub fn bytes_per_weight(&self) -> f64 {
        match self {
            Dtype::F32 => 4.0,
            Dtype::F16 | Dtype::Bf16 => 2.0,
            Dtype::Int8 => 1.125,
            d => {
                let t = d.ggml().unwrap();
                gg::row_bytes(t, gg::block(t)) as f64 / gg::block(t) as f64
            }
        }
    }

    /// Columns (k) a matrix of this precision needs a multiple of.
    pub fn k_block(&self) -> usize {
        match self {
            Dtype::Int8 => QB,
            d => d.ggml().map(gg::block).unwrap_or(1),
        }
    }

    pub fn parse(s: &str) -> Result<Dtype> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "fp32" | "f32" | "float32" => Dtype::F32,
            "fp16" | "f16" | "float16" | "half" => Dtype::F16,
            "bf16" | "bfloat16" => Dtype::Bf16,
            "int8" | "i8" | "q8" => Dtype::Int8,
            "q8_0" => Dtype::Q8_0,
            "q6_k" => Dtype::Q6K,
            "q5_k" => Dtype::Q5K,
            "q4_k" => Dtype::Q4K,
            "mxfp4" => Dtype::Mxfp4,
            _ => return Err(Error::Format(format!("unknown dtype {s:?}"))),
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Dtype::F32 => "fp32",
            Dtype::F16 => "fp16",
            Dtype::Bf16 => "bf16",
            Dtype::Int8 => "int8",
            Dtype::Q8_0 => "q8_0",
            Dtype::Q6K => "q6_k",
            Dtype::Q5K => "q5_k",
            Dtype::Q4K => "q4_k",
            Dtype::Mxfp4 => "mxfp4",
        }
    }
}

/// How a matrix's weights are laid out.
pub enum Weights {
    /// FP32 `[k][n]` (transposed; torch's FP32 expert kernel layout).
    F32KMajor(Store<f32>),
    /// FP32 `[n][k]`.
    F32Rows(Store<f32>),
    /// binary16 `[n][k]`.
    F16Rows(Store<u16>),
    /// bfloat16 `[n][k]`, widened to FP32 in the kernel (FP32 activations, exact products).
    Bf16Rows(Store<u16>),
    /// binary16 `[n][k]` (an FP16 file, in place) read as bfloat16: each weight rounded to BF16 in
    /// the kernel, then FP32 arithmetic, the same results as `Bf16Rows` built from that file.
    F16AsBf16(Store<u16>),
    /// bfloat16 `[n][k]` through BFMMLA: activations rounded to BF16 (opt-in; see kbf16).
    Bf16Mmla(Store<u16>),
    /// Q8, qkern's packed layout: q `[n/4][k/32][4][32]` int8, s `[n/4][k/32][4]` FP32.
    Q8 { q: Store<i8>, s: Store<f32> },
    /// A ggml block format: `row` bytes per output row, run against activations converted to the
    /// type's activation format (Q8_K or Q8_0). Rows are back to back and run by ggml's vec_dot,
    /// or, with `pk`, interleaved in groups of `pk.cols` rows for ggml's GEMV kernels (Q4_K on
    /// AVX2 or NEON i8mm, Q8_0 on NEON i8mm), which read several output rows' blocks per load.
    Ggml {
        dtype: Dtype,
        data: Store<u8>,
        row: usize,
        tr: gg::Traits,
        pk: Option<&'static gg::Packed>,
    },
}

/// Whether `n`x`k` Q8_0 weights would be interleaved for ggml's packed GEMV on this CPU -- the
/// shape and kernel conditions the ggml constructor checks before repacking. The engine builds
/// its router through this gate: a router that cannot interleave stays FP32, because a routing
/// decision is the model's, not a speed trade.
pub fn q8_0_repacks(n: usize, k: usize) -> bool {
    gg::packed(gg::GGML_TYPE_Q8_0, n, k).is_some()
}

pub struct Matrix {
    pub n: usize,
    pub k: usize,
    pub w: Weights,
}

/// What a matrix needs its activation rows turned into before the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrepKind {
    F32,
    Bf16,
    Q8,
    /// ggml activation blocks of this type (Q8_K, Q8_0)
    Ggml(gg::ggml_type),
}

/// Prepared activations (owned buffers, or borrowed FP32 rows).
pub(crate) struct Prep {
    pub kind: PrepKind,
    pub x: *const f32,
    pub ldx: usize,
    a16: Vec<u16>,
    q: Vec<i8>,
    s: Vec<f32>,
    g: Vec<u8>,
    /// bytes per prepared row (ggml)
    pub grow: usize,
    /// ggml GEMM input: the first `4 * groups` rows packed four at a time by `quantize4` (rows past
    /// them are in `g`).
    g4: Vec<u8>,
    pub groups: usize,
    pub(crate) quantize4: Option<gg::ggml_quantize_mat_t>,
    // Raw pointers into the buffers above, taken once while they were exclusively borrowed: tasks
    // on several threads write disjoint parts through them, and the kernels read through them.
    pub a16p: *mut u16,
    pub qp: *mut i8,
    pub sp: *mut f32,
    pub gp: *mut u8,
    pub g4p: *mut u8,
}

unsafe impl Send for Prep {}
unsafe impl Sync for Prep {}

impl Prep {
    /// Buffers sized for `mrows` rows of length `k` (filled later, by parts), for `w`; with `gemm`,
    /// rows in fours for its GEMM kernel when it has one (see Opts::gemm).
    pub fn new(w: &Matrix, mrows: usize, gemm: bool) -> Prep {
        let mut p = Prep::alloc(w.prep_kind(), mrows, w.k);
        if let (true, Weights::Ggml { pk: Some(pk), .. }, PrepKind::Ggml(t)) = (gemm, &w.w, p.kind)
        {
            if mrows >= 4 {
                p.groups = mrows / 4;
                p.quantize4 = Some(pk.quantize4);
                p.g4 = vec![0u8; p.groups * 4 * gg::row_bytes(t, w.k)];
                p.g4p = p.g4.as_mut_ptr();
            }
        }
        p
    }

    fn alloc(kind: PrepKind, mrows: usize, k: usize) -> Prep {
        let mut p = Prep {
            kind,
            x: std::ptr::null(),
            ldx: k,
            a16: Vec::new(),
            q: Vec::new(),
            s: Vec::new(),
            g: Vec::new(),
            grow: 0,
            g4: Vec::new(),
            groups: 0,
            quantize4: None,
            a16p: std::ptr::null_mut(),
            qp: std::ptr::null_mut(),
            sp: std::ptr::null_mut(),
            gp: std::ptr::null_mut(),
            g4p: std::ptr::null_mut(),
        };
        match kind {
            PrepKind::F32 => {}
            PrepKind::Bf16 => p.a16 = vec![0u16; kbf16::packed_len(mrows, k)],
            PrepKind::Q8 => {
                let nb = k / QB;
                p.q = vec![0i8; mrows * nb * ABLK];
                p.s = vec![0f32; mrows * nb];
            }
            PrepKind::Ggml(t) => {
                p.grow = gg::row_bytes(t, k);
                p.g = vec![0u8; mrows * p.grow];
            }
        }
        p.a16p = p.a16.as_mut_ptr();
        p.qp = p.q.as_mut_ptr();
        p.sp = p.s.as_mut_ptr();
        p.gp = p.g.as_mut_ptr();
        p
    }

    /// Fill columns [c0, c1) from FP32 rows x (stride ldx). Q8: c0, c1 multiples of 32;
    /// BF16: multiples of 4 (or c1 == k); ggml: multiples of the activation type's block.
    ///
    /// # Safety
    /// `x` holds `mrows` rows of at least `c1` floats; no other thread writes the same columns.
    pub unsafe fn fill(
        &self,
        x: *const f32,
        ldx: usize,
        mrows: usize,
        k: usize,
        c0: usize,
        c1: usize,
    ) {
        match self.kind {
            PrepKind::F32 => {}
            PrepKind::Bf16 => kbf16::pack(x, ldx, mrows, k, c0, c1, self.a16p),
            PrepKind::Q8 => {
                kq8::quant_rows(x, ldx, mrows, k / QB, c0 / QB, c1 / QB, self.qp, self.sp)
            }
            PrepKind::Ggml(t) => {
                let from = gg::traits_act(t);
                let off = gg::row_bytes(t, c0);
                let mut first = 0;
                if let Some(q4) = self.quantize4 {
                    // four rows' columns [c0, c1) side by side, then packed (blocks are independent
                    // per column block, so a part lands at its own offset)
                    let w = c1 - c0;
                    let mut tmp = vec![0f32; 4 * w];
                    let grp = 4 * self.grow;
                    for g in 0..self.groups {
                        for i in 0..4 {
                            std::ptr::copy_nonoverlapping(
                                x.add((4 * g + i) * ldx + c0),
                                tmp.as_mut_ptr().add(i * w),
                                w,
                            );
                        }
                        q4(
                            tmp.as_ptr(),
                            self.g4p.add(g * grp + 4 * off) as *mut std::os::raw::c_void,
                            w as i64,
                        );
                    }
                    first = 4 * self.groups;
                }
                for r in first..mrows {
                    from(
                        x.add(r * ldx + c0),
                        self.gp.add(r * self.grow + off) as *mut std::os::raw::c_void,
                        (c1 - c0) as i64,
                    );
                }
            }
        }
    }
}

impl Matrix {
    fn check(n: usize, k: usize, len: usize, what: &str) -> Result<()> {
        if n == 0 || k == 0 {
            return shape_err(format!("{what}: empty matrix {n}x{k}"));
        }
        match n.checked_mul(k) {
            Some(nk) if nk == len => Ok(()),
            _ => shape_err(format!("{what}: {len} elements for a {n}x{k} matrix")),
        }
    }

    pub fn f32_kmajor(w: Store<f32>, n: usize, k: usize) -> Result<Matrix> {
        Self::check(n, k, w.len(), "fp32 k-major")?;
        Ok(Matrix {
            n,
            k,
            w: Weights::F32KMajor(w),
        })
    }

    pub fn f32_rows(w: Store<f32>, n: usize, k: usize) -> Result<Matrix> {
        Self::check(n, k, w.len(), "fp32")?;
        Ok(Matrix {
            n,
            k,
            w: Weights::F32Rows(w),
        })
    }

    pub fn f16_rows(w: Store<u16>, n: usize, k: usize) -> Result<Matrix> {
        Self::check(n, k, w.len(), "fp16")?;
        Ok(Matrix {
            n,
            k,
            w: Weights::F16Rows(w),
        })
    }

    pub fn bf16_rows(w: Store<u16>, n: usize, k: usize) -> Result<Matrix> {
        Self::check(n, k, w.len(), "bf16")?;
        Ok(Matrix {
            n,
            k,
            w: Weights::Bf16Rows(w),
        })
    }

    /// The same BF16 weights through BFMMLA (inputs rounded to BF16) instead of widening.
    pub fn bf16_mmla(w: Store<u16>, n: usize, k: usize) -> Result<Matrix> {
        Self::check(n, k, w.len(), "bf16")?;
        Ok(Matrix {
            n,
            k,
            w: Weights::Bf16Mmla(w),
        })
    }

    /// This matrix with BF16 rows switched to BFMMLA (others unchanged).
    pub fn into_bf16_mmla(self) -> Matrix {
        match self.w {
            Weights::Bf16Rows(w) => Matrix {
                n: self.n,
                k: self.k,
                w: Weights::Bf16Mmla(w),
            },
            // BFMMLA reads BF16 bits, so an in-place FP16 source is converted here.
            Weights::F16AsBf16(w) => Matrix {
                n: self.n,
                k: self.k,
                w: Weights::Bf16Mmla(Store::from_vec(
                    w.as_slice()
                        .iter()
                        .map(|&x| f32_to_bf16(f16_to_f32(x)))
                        .collect(),
                )),
            },
            w => Matrix {
                n: self.n,
                k: self.k,
                w,
            },
        }
    }

    /// Q8 in qkern's packed layout (n % 4 == 0, k % 32 == 0).
    pub fn q8(q: Store<i8>, s: Store<f32>, n: usize, k: usize) -> Result<Matrix> {
        if n % RG != 0 || k % QB != 0 {
            return shape_err(format!(
                "int8 needs rows in multiples of {RG} and columns of {QB}, got {n}x{k}"
            ));
        }
        Self::check(n, k, q.len(), "int8")?;
        if s.len() != n * (k / QB) {
            return shape_err(format!("int8: {} scales for a {n}x{k} matrix", s.len()));
        }
        Ok(Matrix {
            n,
            k,
            w: Weights::Q8 { q, s },
        })
    }

    /// ggml block weights from FP32 rows [n][k] (k a multiple of the type's block).
    pub fn ggml_from_f32(f: &[f32], n: usize, k: usize, dtype: Dtype) -> Result<Matrix> {
        Self::ggml_quantized(f.len(), n, k, dtype, |t| gg::quantize(t, f, n, k))
    }

    /// The matrix `quantize` makes from its `len` source values as blocks of a ggml type.
    fn ggml_quantized(
        len: usize,
        n: usize,
        k: usize,
        dtype: Dtype,
        quantize: impl FnOnce(gg::ggml_type) -> Option<Vec<u8>>,
    ) -> Result<Matrix> {
        let t = dtype
            .ggml()
            .ok_or_else(|| Error::Format(format!("{} is not a ggml type", dtype.name())))?;
        let tr = gg::traits(t)
            .ok_or_else(|| Error::Format(format!("no ggml CPU kernel for {}", dtype.name())))?;
        // Rows and the down projection's input are converted in whole activation blocks.
        let blk = gg::block(t).max(gg::block(tr.act_type));
        if k % blk != 0 {
            return shape_err(format!(
                "{} needs columns in multiples of {blk}, got {n}x{k}",
                dtype.name()
            ));
        }
        Self::check(n, k, len, dtype.name())?;
        let data = quantize(t)
            .ok_or_else(|| Error::Format(format!("{} needs an importance matrix", dtype.name())))?;
        let pk = gg::packed(t, n, k);
        Ok(Self::ggml(Store::from_vec(data), n, k, dtype, t, tr, pk))
    }

    /// Plain ggml rows, interleaved into a copy when `pk` names kernels for that.
    pub(crate) fn ggml(
        data: Store<u8>,
        n: usize,
        k: usize,
        dtype: Dtype,
        t: gg::ggml_type,
        tr: gg::Traits,
        pk: Option<&'static gg::Packed>,
    ) -> Matrix {
        let data = match pk {
            Some(pk) => Store::from_vec(gg::repack(pk, t, data.as_slice(), n, k)),
            None => data,
        };
        Matrix {
            n,
            k,
            w: Weights::Ggml {
                dtype,
                data,
                row: gg::row_bytes(t, k),
                tr,
                pk,
            },
        }
    }

    /// ggml block weights as stored ([n] rows of `row_bytes(k)` back to back: a kernel file's
    /// tensor), interleaved into a copy when this CPU has the faster kernels for them. The length,
    /// whole blocks and finite block scales are checked.
    pub fn ggml_from_bytes(data: Store<u8>, n: usize, k: usize, dtype: Dtype) -> Result<Matrix> {
        let pk = dtype.ggml().and_then(|t| gg::packed(t, n, k));
        Self::ggml_checked(data, n, k, dtype, pk)
    }

    /// `ggml_from_bytes` that never copies: the kernels read `data` where it is.
    pub fn ggml_in_place(data: Store<u8>, n: usize, k: usize, dtype: Dtype) -> Result<Matrix> {
        Self::ggml_checked(data, n, k, dtype, None)
    }

    fn ggml_checked(
        data: Store<u8>,
        n: usize,
        k: usize,
        dtype: Dtype,
        pk: Option<&'static gg::Packed>,
    ) -> Result<Matrix> {
        let t = dtype
            .ggml()
            .ok_or_else(|| Error::Format(format!("{} is not a ggml type", dtype.name())))?;
        let tr = gg::traits(t)
            .ok_or_else(|| Error::Format(format!("no ggml CPU kernel for {}", dtype.name())))?;
        let blk = gg::block(t).max(gg::block(tr.act_type));
        if n == 0 || k == 0 || k % blk != 0 {
            return shape_err(format!(
                "{} needs columns in multiples of {blk}, got {n}x{k}",
                dtype.name()
            ));
        }
        let row = gg::row_bytes(t, k);
        if n.checked_mul(row) != Some(data.len()) {
            return shape_err(format!(
                "{}: {} bytes for a {n}x{k} matrix ({row} a row)",
                dtype.name(),
                data.len()
            ));
        }
        // ggml's own check skips MXFP4 scales: 255 is E8M0's NaN
        let nan = |b: &[u8]| dtype == Dtype::Mxfp4 && b.chunks_exact(17).any(|b| b[0] == 255);
        if nan(data.as_slice()) || !gg::validate(t, data.as_slice()) {
            return Err(Error::Format(format!(
                "{} weights hold a non-finite block scale",
                dtype.name()
            )));
        }
        Ok(Self::ggml(data, n, k, dtype, t, tr, pk))
    }

    /// A ggml matrix's blocks as plain rows (what ggml_from_bytes reads back); None for other
    /// layouts.
    pub fn ggml_bytes(&self) -> Option<std::borrow::Cow<'_, [u8]>> {
        match &self.w {
            Weights::Ggml { data, pk: None, .. } => {
                Some(std::borrow::Cow::Borrowed(data.as_slice()))
            }
            Weights::Ggml {
                dtype,
                data,
                pk: Some(pk),
                ..
            } => Some(std::borrow::Cow::Owned(gg::unpack(
                pk,
                dtype.ggml().unwrap(),
                data.as_slice(),
                self.n,
                self.k,
            ))),
            _ => None,
        }
    }

    /// Interleaved ggml rows back to plain ones, in place of them; other layouts are unchanged.
    pub(crate) fn uninterleave(&mut self) {
        let Some(std::borrow::Cow::Owned(rows)) = self.ggml_bytes() else {
            return;
        };
        if let Weights::Ggml { data, pk, .. } = &mut self.w {
            *data = Store::from_vec(rows);
            *pk = None;
        }
    }

    /// From row-major binary16 weights [n][k] (an expert file's tensor) at `dtype`. FP16 keeps
    /// and BF16 keep the store as it is (no copy; BF16 rounds each weight in the kernel); the others
    /// convert into owned memory.
    pub fn from_f16(src: Store<u16>, n: usize, k: usize, dtype: Dtype) -> Result<Matrix> {
        Self::check(n, k, src.len(), "fp16 source")?;
        let h = src.as_slice();
        Ok(match dtype {
            Dtype::F16 => Matrix {
                n,
                k,
                w: Weights::F16Rows(src),
            },
            Dtype::F32 => {
                let mut t = vec![0f32; n * k];
                for r in 0..n {
                    for c in 0..k {
                        t[c * n + r] = f16_to_f32(h[r * k + c]);
                    }
                }
                Matrix {
                    n,
                    k,
                    w: Weights::F32KMajor(Store::from_vec(t)),
                }
            }
            Dtype::Bf16 => Matrix {
                n,
                k,
                w: Weights::F16AsBf16(src),
            },
            Dtype::Int8 => {
                if n % RG != 0 || k % QB != 0 {
                    return shape_err(format!(
                        "int8 needs rows in multiples of {RG} and columns of {QB}, got {n}x{k}"
                    ));
                }
                let mut f = vec![0f32; h.len()];
                gg::widen_f16(h, &mut f);
                let (q, s) = kq8::quantize_weights(&f, n, k);
                Matrix {
                    n,
                    k,
                    w: Weights::Q8 {
                        q: Store::from_vec(q),
                        s: Store::from_vec(s),
                    },
                }
            }
            d => Matrix::ggml_quantized(h.len(), n, k, d, |t| {
                // some rows at a time, so the FP32 copy stays in the CPU's cache
                let mut f = vec![0f32; 16 * k];
                let mut data = Vec::with_capacity(n * gg::row_bytes(t, k));
                for rows in h.chunks(16 * k) {
                    let f = &mut f[..rows.len()];
                    gg::widen_f16(rows, f);
                    if t == gg::GGML_TYPE_Q8_0 {
                        kq8::ggml_q8_0(f, &mut data);
                    } else {
                        data.extend(gg::quantize(t, f, rows.len() / k, k)?);
                    }
                }
                Some(data)
            })?,
        })
    }

    /// From row-major FP32 weights [n][k] at `dtype` (owned; FP32 keeps the rows as given).
    pub fn from_f32(src: Store<f32>, n: usize, k: usize, dtype: Dtype) -> Result<Matrix> {
        Self::check(n, k, src.len(), "fp32 source")?;
        let f = src.as_slice();
        Ok(match dtype {
            Dtype::F32 => Matrix {
                n,
                k,
                w: Weights::F32Rows(src),
            },
            Dtype::F16 => {
                let v: Vec<u16> = f.iter().map(|&x| crate::conv::f32_to_f16(x)).collect();
                Matrix {
                    n,
                    k,
                    w: Weights::F16Rows(Store::from_vec(v)),
                }
            }
            Dtype::Bf16 => {
                let v: Vec<u16> = f.iter().map(|&x| f32_to_bf16(x)).collect();
                Matrix {
                    n,
                    k,
                    w: Weights::Bf16Rows(Store::from_vec(v)),
                }
            }
            Dtype::Int8 => {
                if n % RG != 0 || k % QB != 0 {
                    return shape_err(format!(
                        "int8 needs rows in multiples of {RG} and columns of {QB}, got {n}x{k}"
                    ));
                }
                let (q, s) = kq8::quantize_weights(f, n, k);
                Matrix {
                    n,
                    k,
                    w: Weights::Q8 {
                        q: Store::from_vec(q),
                        s: Store::from_vec(s),
                    },
                }
            }
            d => Matrix::ggml_from_f32(f, n, k, d)?,
        })
    }

    pub fn dtype(&self) -> Dtype {
        match self.w {
            Weights::F32KMajor(_) | Weights::F32Rows(_) => Dtype::F32,
            Weights::F16Rows(_) => Dtype::F16,
            Weights::Bf16Rows(_) | Weights::F16AsBf16(_) | Weights::Bf16Mmla(_) => Dtype::Bf16,
            Weights::Q8 { .. } => Dtype::Int8,
            Weights::Ggml { dtype, .. } => dtype,
        }
    }

    pub fn nbytes(&self) -> usize {
        match &self.w {
            Weights::F32KMajor(w) | Weights::F32Rows(w) => w.nbytes(),
            Weights::F16Rows(w)
            | Weights::Bf16Rows(w)
            | Weights::F16AsBf16(w)
            | Weights::Bf16Mmla(w) => w.nbytes(),
            Weights::Q8 { q, s } => q.nbytes() + s.nbytes(),
            Weights::Ggml { data, .. } => data.nbytes(),
        }
    }

    /// What this matrix's kernel does to its inputs (for references and checks).
    pub fn inputs(&self) -> crate::reference::Inputs {
        match self.prep_kind() {
            PrepKind::F32 => crate::reference::Inputs::Exact,
            PrepKind::Bf16 => crate::reference::Inputs::Bf16,
            PrepKind::Q8 => crate::reference::Inputs::Q8,
            PrepKind::Ggml(t) => crate::reference::Inputs::Ggml(t),
        }
    }

    pub(crate) fn prep_kind(&self) -> PrepKind {
        match self.w {
            Weights::Bf16Mmla(_) => PrepKind::Bf16,
            Weights::Q8 { .. } => PrepKind::Q8,
            Weights::Ggml { tr, .. } => PrepKind::Ggml(tr.act_type),
            _ => PrepKind::F32,
        }
    }

    /// Columns per block of this matrix's prepared inputs (1 when they are not blocked).
    pub(crate) fn prep_block(&self) -> usize {
        match self.prep_kind() {
            PrepKind::Q8 => QB,
            PrepKind::Ggml(t) => gg::block(t),
            _ => 1,
        }
    }

    /// Column alignment a task's output range must keep: Q8 works in groups of 4 rows of W, BF16 in
    /// pairs (and every start even, so a column always takes the same path).
    pub(crate) fn col_align(&self) -> usize {
        match self.w {
            Weights::Q8 { .. } => RG,
            Weights::Ggml { pk: Some(pk), .. } => pk.cols.max(4),
            _ => 4,
        }
    }

    /// The weights as FP32 rows [n][k] (for tests and reference checks).
    pub fn to_f32_rows(&self) -> Vec<f32> {
        let (n, k) = (self.n, self.k);
        match &self.w {
            Weights::F32Rows(w) => w.as_slice().to_vec(),
            Weights::F32KMajor(w) => {
                let w = w.as_slice();
                let mut v = vec![0f32; n * k];
                for r in 0..n {
                    for c in 0..k {
                        v[r * k + c] = w[c * n + r];
                    }
                }
                v
            }
            Weights::F16Rows(w) => w.as_slice().iter().map(|&x| f16_to_f32(x)).collect(),
            Weights::F16AsBf16(w) => w
                .as_slice()
                .iter()
                .map(|&x| round_bf16(f16_to_f32(x)))
                .collect(),
            Weights::Bf16Rows(w) | Weights::Bf16Mmla(w) => {
                w.as_slice().iter().map(|&x| bf16_to_f32(x)).collect()
            }
            Weights::Q8 { q, s } => kq8::dequantize_weights(q.as_slice(), s.as_slice(), n, k),
            Weights::Ggml { dtype, .. } => {
                gg::dequantize(dtype.ggml().unwrap(), &self.ggml_bytes().unwrap(), n, k)
            }
        }
    }

    /// out[m * ldo + c] for m in 0..mrows and c in [c0, c1), from prepared activations.
    ///
    /// # Safety
    /// `p` was prepared for this matrix's kind and k with at least `mrows` rows (and, for FP32,
    /// `p.x` points at them); `out` has room for `mrows` rows at stride `ldo` up to column `c1`.
    pub(crate) unsafe fn run(
        &self,
        p: &Prep,
        mrows: usize,
        c0: usize,
        c1: usize,
        out: *mut f32,
        ldo: usize,
        f: &Features,
    ) {
        debug_assert!(c1 <= self.n && c0 <= c1);
        if c0 >= c1 || mrows == 0 {
            return;
        }
        let k = self.k;
        match &self.w {
            Weights::F32KMajor(w) => kf32::kmajor(
                p.x,
                p.ldx,
                mrows,
                w.as_ptr(),
                self.n,
                k,
                c0,
                c1,
                out,
                ldo,
                f.neon,
            ),
            Weights::F32Rows(w) => {
                kdot::rows::<f32>(p.x, p.ldx, mrows, w.as_ptr(), k, c0, c1, out, ldo, f)
            }
            Weights::F16Rows(w) => kdot::rows::<F16>(
                p.x,
                p.ldx,
                mrows,
                w.as_ptr() as *const F16,
                k,
                c0,
                c1,
                out,
                ldo,
                f,
            ),
            Weights::F16AsBf16(w) => kdot::rows::<F16AsBf16>(
                p.x,
                p.ldx,
                mrows,
                w.as_ptr() as *const F16AsBf16,
                k,
                c0,
                c1,
                out,
                ldo,
                f,
            ),
            Weights::Bf16Rows(w) => kdot::rows::<Bf16>(
                p.x,
                p.ldx,
                mrows,
                w.as_ptr() as *const Bf16,
                k,
                c0,
                c1,
                out,
                ldo,
                f,
            ),
            Weights::Bf16Mmla(w) => kbf16::rows(
                p.a16p,
                mrows,
                w.as_ptr(),
                k,
                self.n,
                c0,
                c1,
                out,
                ldo,
                f.bf16,
            ),
            Weights::Q8 { q, s } => {
                debug_assert!(c0 % RG == 0 && c1 % RG == 0);
                kq8::groups(
                    q.as_ptr(),
                    s.as_ptr(),
                    k / QB,
                    p.qp,
                    p.sp,
                    mrows,
                    c0 / RG,
                    c1 / RG,
                    out,
                    ldo,
                    f.i8mm,
                    f.dotprod,
                    f.avx2 && f.fma,
                )
            }
            Weights::Ggml {
                data,
                row,
                pk: Some(pk),
                ..
            } => {
                // Tiles of CT output columns, so the tile's interleaved blocks stay in cache while
                // every activation row runs over them: rows packed in fours through the GEMM (when
                // the prep has them, see Opts::gemm), the rest one at a time through the GEMV. A
                // GEMV row's result does not depend on the batch.
                const CT: usize = 64;
                debug_assert!(c0 % pk.cols == 0 && (c1 % pk.cols == 0 || c1 == self.n));
                let w = data.as_ptr();
                let first = (4 * p.groups).min(mrows);
                let mut cb = c0;
                while cb < c1 {
                    let ce = (cb + CT).min(c1);
                    if first > 0 {
                        (pk.gemm)(
                            k as std::os::raw::c_int,
                            out.add(cb),
                            ldo,
                            w.add(cb * row) as *const std::os::raw::c_void,
                            p.g4p as *const std::os::raw::c_void,
                            first as std::os::raw::c_int,
                            (ce - cb) as std::os::raw::c_int,
                        );
                    }
                    for m in first..mrows {
                        (pk.gemv)(
                            k as std::os::raw::c_int,
                            out.add(m * ldo + cb),
                            ldo,
                            w.add(cb * row) as *const std::os::raw::c_void,
                            p.gp.add(m * p.grow) as *const std::os::raw::c_void,
                            1,
                            (ce - cb) as std::os::raw::c_int,
                        );
                    }
                    cb = ce;
                }
            }
            Weights::Ggml {
                data,
                row,
                tr,
                pk: None,
                ..
            } => {
                // Tiles of GT weight rows by MT activation rows, so both stay in cache when a
                // prompt's many rows share the call (one weight row against every activation row
                // streamed the activations from memory once per weight row). A decode step's few
                // rows still read each weight row from memory once. Each (row, column) is its own
                // dot product, so a row's result does not depend on the batch or the tiling.
                const GT: usize = 16;
                const MT: usize = 32;
                let w = data.as_ptr();
                let mut cb = c0;
                while cb < c1 {
                    let ce = (cb + GT).min(c1);
                    let mut mb = 0;
                    while mb < mrows {
                        let me = (mb + MT).min(mrows);
                        for c in cb..ce {
                            let wr = w.add(c * row) as *const std::os::raw::c_void;
                            for m in mb..me {
                                (tr.vec_dot)(
                                    k as std::os::raw::c_int,
                                    out.add(m * ldo + c),
                                    0,
                                    wr,
                                    0,
                                    p.gp.add(m * p.grow) as *const std::os::raw::c_void,
                                    0,
                                    1,
                                );
                            }
                        }
                        mb = me;
                    }
                    cb = ce;
                }
            }
        }
    }
}
