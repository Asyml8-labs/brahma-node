// SPDX-License-Identifier: AGPL-3.0-only
//! How a session's keys and values are stored: fp32, fp16, or ggml's q8_0 / q4_0 blocks (32 values
//! of one head's row and an fp16 scale: 34 or 18 bytes against 128 in fp32).
//!
//! The formats are ggml's (quantize_row_q8_0_ref / q4_0_ref), so a q8_0 or q4_0 cache holds what
//! llama.cpp's `--cache-type-k/-v` would. Values are quantized once, when a token's keys and values
//! are written, and dequantized a tile at a time by the attention.

use crate::{err, Result};

pub const QK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvType {
    F32,
    F16,
    Q8_0,
    Q4_0,
}

impl KvType {
    pub fn parse(s: &str) -> Result<KvType> {
        Ok(match s {
            "fp32" => KvType::F32,
            "fp16" => KvType::F16,
            "q8_0" => KvType::Q8_0,
            "q4_0" => KvType::Q4_0,
            _ => {
                return Err(err(format!(
                    "KV cache type {s:?} (one of fp32, fp16, q8_0, q4_0)"
                )))
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            KvType::F32 => "fp32",
            KvType::F16 => "fp16",
            KvType::Q8_0 => "q8_0",
            KvType::Q4_0 => "q4_0",
        }
    }

    /// The type a cache of heads of `head_dim` gets: the block formats need whole blocks per head,
    /// else fp16.
    pub fn for_head_dim(self, head_dim: usize) -> KvType {
        match self {
            KvType::Q8_0 | KvType::Q4_0 if head_dim % QK != 0 => KvType::F16,
            t => t,
        }
    }

    /// Bytes for n values (n a multiple of QK for the block formats).
    pub fn bytes(self, n: usize) -> usize {
        match self {
            KvType::F32 => n * 4,
            KvType::F16 => n * 2,
            KvType::Q8_0 => n / QK * (2 + QK),
            KvType::Q4_0 => n / QK * (2 + QK / 2),
        }
    }

    /// Appends x's encoding (not for F32, which is stored as f32).
    pub fn encode(self, x: &[f32], out: &mut Vec<u8>) {
        match self {
            KvType::F32 => unreachable!("fp32 caches are stored as f32"),
            KvType::F16 => {
                for &v in x {
                    out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                }
            }
            KvType::Q8_0 => {
                for b in x.chunks_exact(QK) {
                    let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    out.extend(b.iter().map(|&v| (v * id).round() as i8 as u8));
                }
            }
            KvType::Q4_0 => {
                for b in x.chunks_exact(QK) {
                    let (mut amax, mut max) = (0f32, 0f32);
                    for &v in b {
                        if v.abs() > amax {
                            amax = v.abs();
                            max = v;
                        }
                    }
                    let d = max / -8.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    let q = |v: f32| ((v * id + 8.5) as u8).min(15);
                    for j in 0..QK / 2 {
                        out.push(q(b[j]) | (q(b[j + QK / 2]) << 4));
                    }
                }
            }
        }
    }

    /// Decodes out.len() values from b (not for F32).
    #[inline]
    pub fn decode(self, b: &[u8], out: &mut [f32]) {
        match self {
            KvType::F32 => unreachable!("fp32 caches are stored as f32"),
            KvType::F16 => {
                widen(b, out);
            }
            KvType::Q8_0 => {
                for (o, blk) in out.chunks_exact_mut(QK).zip(b.chunks_exact(2 + QK)) {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    for (o, &q) in o.iter_mut().zip(&blk[2..]) {
                        *o = (q as i8) as f32 * d;
                    }
                }
            }
            KvType::Q4_0 => {
                for (o, blk) in out.chunks_exact_mut(QK).zip(b.chunks_exact(2 + QK / 2)) {
                    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let (lo, hi) = o.split_at_mut(QK / 2);
                    for j in 0..QK / 2 {
                        let q = blk[2 + j];
                        lo[j] = ((q & 0xf) as i32 - 8) as f32 * d;
                        hi[j] = ((q >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
        }
    }
}

/// A compressed latent KV cache storing fp32 latent and rope-key values per token.
/// Each token stores `kv_lora_rank` latent values followed by `qk_rope_head_dim` rope values.
#[derive(Clone, Debug)]
pub struct LatentKvCache {
    data: Vec<f32>,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
}

impl LatentKvCache {
    /// Create a new cache for the given latent and rope dimensions.
    pub fn new(kv_lora_rank: usize, qk_rope_head_dim: usize) -> Self {
        Self {
            data: Vec::new(),
            kv_lora_rank,
            qk_rope_head_dim,
        }
    }

    /// Append a token's latent and rope vectors.
    /// Returns Err if latent.len() != kv_lora_rank or rope.len() != qk_rope_head_dim.
    pub fn append(&mut self, latent: &[f32], rope: &[f32]) -> Result<()> {
        if latent.len() != self.kv_lora_rank {
            return Err(err(format!(
                "latent width {} does not match kv_lora_rank {}",
                latent.len(),
                self.kv_lora_rank
            )));
        }
        if rope.len() != self.qk_rope_head_dim {
            return Err(err(format!(
                "rope width {} does not match qk_rope_head_dim {}",
                rope.len(),
                self.qk_rope_head_dim
            )));
        }
        self.data.extend_from_slice(latent);
        self.data.extend_from_slice(rope);
        Ok(())
    }

    /// Total bytes used by the cache (fp32: 4 bytes per value).
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }

    /// Number of tokens stored.
    pub fn len(&self) -> usize {
        if self.kv_lora_rank == 0 || self.qk_rope_head_dim == 0 {
            return 0;
        }
        self.data.len() / (self.kv_lora_rank + self.qk_rope_head_dim)
    }

    /// True if no tokens are stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the latent vector for token `i` as a slice.
    pub fn latent(&self, i: usize) -> &[f32] {
        let token_dim = self.kv_lora_rank + self.qk_rope_head_dim;
        let start = i * token_dim;
        &self.data[start..start + self.kv_lora_rank]
    }

    /// Return the rope vector for token `i` as a slice.
    pub fn rope(&self, i: usize) -> &[f32] {
        let token_dim = self.kv_lora_rank + self.qk_rope_head_dim;
        let start = i * token_dim;
        &self.data[start + self.kv_lora_rank..start + token_dim]
    }
}

fn f32_to_f16(x: f32) -> u16 {
    brahma_kernels::conv::f32_to_f16(x)
}

/// Little-endian binary16 values to f32, exact: by the CPU's own conversion, eight at a time, where
/// it has one. Every key and value of a chat passes here at every token.
#[inline]
fn widen(b: &[u8], out: &mut [f32]) {
    let done = widen_eights(b, out);
    for (o, h) in out[done..].iter_mut().zip(b[2 * done..].chunks_exact(2)) {
        *o = f16_to_f32(u16::from_le_bytes([h[0], h[1]]));
    }
}

/// The values the CPU's own conversion did (0 where it has none): the whole eights.
#[cfg(target_arch = "x86_64")]
fn widen_eights(b: &[u8], out: &mut [f32]) -> usize {
    if !std::arch::is_x86_feature_detected!("f16c") {
        return 0;
    }
    // SAFETY: f16c (and the avx it implies) was just checked.
    unsafe { widen_f16c(b, out) }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn widen_eights(_: &[u8], _: &mut [f32]) -> usize {
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn widen_f16c(b: &[u8], out: &mut [f32]) -> usize {
    use std::arch::x86_64::*;
    let n = out.len().min(b.len() / 2) / 8;
    for i in 0..n {
        // SAFETY: 16 bytes of b and 8 floats of out from eight i on are within n eights.
        unsafe {
            let h = _mm_loadu_si128(b.as_ptr().add(16 * i).cast());
            _mm256_storeu_ps(out.as_mut_ptr().add(8 * i), _mm256_cvtph_ps(h));
        }
    }
    8 * n
}

/// fcvtl is in every ARMv8 (its intrinsic isn't stable).
#[cfg(target_arch = "aarch64")]
fn widen_eights(b: &[u8], out: &mut [f32]) -> usize {
    let n = out.len().min(b.len() / 2) / 8;
    for i in 0..n {
        // SAFETY: 16 bytes of b and 8 floats of out from eight i on are within n eights.
        unsafe {
            std::arch::asm!(
                "ldr {v:q}, [{src}]",
                "fcvtl {lo:v}.4s, {v:v}.4h",
                "fcvtl2 {hi:v}.4s, {v:v}.8h",
                "stp {lo:q}, {hi:q}, [{dst}]",
                src = in(reg) b.as_ptr().add(16 * i),
                dst = in(reg) out.as_mut_ptr().add(8 * i),
                v = out(vreg) _,
                lo = out(vreg) _,
                hi = out(vreg) _,
                options(nostack, preserves_flags),
            );
        }
    }
    8 * n
}

/// binary16 -> f32, exact, with selects instead of branches so loops over it vectorize (F. Giesen's
/// half_to_float_fast; the same value as brahma_kernels::conv::f16_to_f32 for every input).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    const SHIFTED_EXP: u32 = 0x7c00 << 13;
    let mut o = ((h as u32) & 0x7fff) << 13;
    let exp = SHIFTED_EXP & o;
    o += (127 - 15) << 23;
    let inf_nan = o + ((128 - 16) << 23);
    let denorm = (f32::from_bits(o + (1 << 23)) - f32::from_bits(113 << 23)).to_bits();
    let o = if exp == SHIFTED_EXP {
        inf_nan
    } else if exp == 0 {
        denorm
    } else {
        o
    };
    f32::from_bits(o | (((h as u32) & 0x8000) << 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_widens_to_the_same_values_whatever_its_length() {
        let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut out = vec![0f32; 1 << 16];
        widen(&bytes, &mut out);
        for (h, a) in out.iter().enumerate() {
            let b = f16_to_f32(h as u16);
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{h:#x}: {a} vs {b}"
            );
        }
        for n in 0..20 {
            let mut out = vec![9f32; n];
            widen(&bytes[2 * 0x3c00..][..2 * n], &mut out);
            let want: Vec<f32> = (0..n).map(|i| f16_to_f32(0x3c00 + i as u16)).collect();
            assert_eq!(out, want);
        }
    }

    #[test]
    fn fast_f16_widening_is_exact_for_every_half() {
        for h in 0..=u16::MAX {
            let (a, b) = (f16_to_f32(h), brahma_kernels::conv::f16_to_f32(h));
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "{h:#x}: {a} vs {b}"
            );
        }
    }

    #[test]
    fn block_formats_round_trip_within_their_step() {
        // q4_0 spans -8d..7d with d = max / -8, so the far side clips by up to amax / 8 (as ggml)
        let x: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0)
            .collect();
        for (t, step) in [
            (KvType::F16, 1e-3),
            (KvType::Q8_0, 1.0 / 127.0),
            (KvType::Q4_0, 1.0 / 4.0),
        ] {
            let mut b = Vec::new();
            t.encode(&x, &mut b);
            assert_eq!(b.len(), t.bytes(x.len()));
            let mut y = vec![0f32; x.len()];
            t.decode(&b, &mut y);
            for blk in 0..x.len() / QK {
                let s = &x[blk * QK..(blk + 1) * QK];
                let amax = s.iter().fold(0f32, |m, v| m.max(v.abs()));
                for i in blk * QK..(blk + 1) * QK {
                    assert!(
                        (x[i] - y[i]).abs() <= amax * step * 0.51 + 1e-6,
                        "{t:?} {i}: {} vs {}",
                        x[i],
                        y[i]
                    );
                }
            }
        }
    }

    #[test]
    fn q4_0_matches_ggml_layout() {
        // ggml: d = max / -8, low nibbles hold values 0..16, high nibbles 16..32
        let mut x = [0f32; QK];
        x[0] = -8.0;
        x[16] = 7.0;
        x[1] = 1.0;
        let mut b = Vec::new();
        KvType::Q4_0.encode(&x, &mut b);
        assert_eq!(f16_to_f32(u16::from_le_bytes([b[0], b[1]])), 1.0);
        assert_eq!(b[2], 15 << 4); // element 0 -> 0 (low), element 16 -> 15 (high)
        assert_eq!(b[3] & 0xf, 9);
    }

    #[test]
    fn latent_cache_fp32() {
        let kv_lora_rank = 512;
        let qk_rope_head_dim = 64;
        let cache = LatentKvCache::new(kv_lora_rank, qk_rope_head_dim);
        assert!(cache.is_empty());
        assert_eq!(cache.bytes(), 0);

        let seq_len = 10;
        let mut cache = LatentKvCache::new(kv_lora_rank, qk_rope_head_dim);
        for i in 0..seq_len {
            let latent: Vec<f32> = (0..kv_lora_rank).map(|j| (i * 100 + j) as f32).collect();
            let rope: Vec<f32> = (0..qk_rope_head_dim)
                .map(|j| (i * 1000 + j) as f32)
                .collect();
            cache.append(&latent, &rope).unwrap();
        }

        assert_eq!(cache.len(), seq_len);
        let expected_bytes = (kv_lora_rank + qk_rope_head_dim) * seq_len * 4;
        assert_eq!(cache.bytes(), expected_bytes);

        for i in 0..seq_len {
            let expected_latent: Vec<f32> =
                (0..kv_lora_rank).map(|j| (i * 100 + j) as f32).collect();
            let expected_rope: Vec<f32> = (0..qk_rope_head_dim)
                .map(|j| (i * 1000 + j) as f32)
                .collect();
            assert_eq!(cache.latent(i), expected_latent.as_slice());
            assert_eq!(cache.rope(i), expected_rope.as_slice());
        }

        // Rejection of wrong latent width
        let bad_latent = vec![0.0f32; kv_lora_rank + 1];
        let rope = vec![0.0f32; qk_rope_head_dim];
        let before_bytes = cache.bytes();
        assert!(cache.append(&bad_latent, &rope).is_err());
        assert_eq!(cache.bytes(), before_bytes);

        // Rejection of wrong rope width
        let latent = vec![0.0f32; kv_lora_rank];
        let bad_rope = vec![0.0f32; qk_rope_head_dim + 1];
        let before_bytes = cache.bytes();
        assert!(cache.append(&latent, &bad_rope).is_err());
        assert_eq!(cache.bytes(), before_bytes);
    }
}
