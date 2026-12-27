// SPDX-License-Identifier: AGPL-3.0-only
//! Wire encodings, as `brahma/quant.py` (numpy) writes and reads them.
//!
//! FP32: little-endian f32. FP16: IEEE half, round to nearest even (numpy `astype(float16)`).
//! INT8 / INT4 / INT4H: groups of 64 values (the last zero-padded), one FP16 scale per group,
//! all scales first, then the values.
//! * INT8: scale `max(absmax / 127, 1e-8)`, values `clip(rint(x / scale), -127, 127)`.
//! * INT4: the full-range scale `max(max / 7, -min / 8, 1e-8)` times each clip ratio in `CLIP`,
//!   keeping per group the one with the least squared error (first on ties); values in -8..7,
//!   two per byte, low nibble first, offset 8. The error is summed as numpy sums a 64-long row
//!   (8 interleaved lanes, then pairwise), so the choice and the bytes are numpy's.
//! * INT4H: INT4 of each group multiplied by the 64-point Hadamard matrix (entries +-1/8); the
//!   decoder multiplies back. numpy does that product through BLAS, whose summation order is
//!   not specified, so INT4H bytes can differ from Python's in a last place; any INT4H payload
//!   decodes correctly on either side.
//! * FP8: E4M3 of `x / scale`, scale `max(absmax / 448, 1e-8)` (NaN counts as 0); round to nearest,
//!   ties to the even code, saturating at 448, NaN written as 0.

use half::f16;

pub const FP32: i32 = 0;
pub const FP16: i32 = 1;
pub const INT8: i32 = 2;
pub const INT4: i32 = 3;
pub const INT4H: i32 = 4;
pub const FP8: i32 = 5;
pub const GROUP: usize = 64;
const CLIP: [f32; 7] = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7];

#[derive(Debug, PartialEq, Eq)]
pub struct QuantError(pub String);

impl std::fmt::Display for QuantError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for QuantError {}

/// numpy's `np.rint`: round half to even.
#[inline]
fn rint(x: f32) -> f32 {
    x.round_ties_even()
}

#[inline]
fn ratio(v: f32, s: f32) -> f32 {
    if s != 0.0 {
        v / s
    } else {
        0.0
    }
}

/// numpy's float32 sum of a 64-long contiguous row: 8 lanes over i % 8, then
/// ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)).
#[inline]
fn np_sum64(a: &[f32; GROUP]) -> f32 {
    let mut r = [0f32; 8];
    r.copy_from_slice(&a[..8]);
    for i in (8..GROUP).step_by(8) {
        for j in 0..8 {
            r[j] += a[i + j];
        }
    }
    ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
}

/// Entry (k, j) of the 64-point Hadamard matrix scaled to be orthonormal: +-1/8.
#[inline]
fn hadamard(k: usize, j: usize) -> f32 {
    if (k & j).count_ones() % 2 == 0 {
        0.125
    } else {
        -0.125
    }
}

/// `g @ H` for one group (H is symmetric, so it is also the inverse rotation).
fn rotate(g: &[f32; GROUP]) -> [f32; GROUP] {
    let mut out = [0f32; GROUP];
    for (j, o) in out.iter_mut().enumerate() {
        let mut s = 0f32;
        for (k, v) in g.iter().enumerate() {
            s += v * hadamard(k, j);
        }
        *o = s;
    }
    out
}

/// The magnitude of E4M3 code `c` (0..=126; 127 is NaN).
fn e4m3(c: u8) -> f32 {
    let (e, m) = ((c >> 3) as i32, (c & 7) as f32);
    if e == 0 {
        m * 2f32.powi(-9)
    } else {
        (8.0 + m) * 2f32.powi(e - 10)
    }
}

/// quant._fp8_codes: round to nearest on the f32 bits, ties to the even code; saturates at 448.
fn fp8_code(r: f32) -> u8 {
    if r.is_nan() {
        return 0;
    }
    let m = r.abs().min(448.0);
    let c = if m >= 1.0 / 64.0 {
        let u = m.to_bits();
        ((u + 0x7_FFFF + ((u >> 20) & 1)) >> 20) - 960 // keep 3 mantissa bits, rebias 127 to 7
    } else {
        rint(m * 512.0) as u32
    };
    c as u8 | ((r.is_sign_negative() as u8) << 7)
}

fn groups(x: &[f32]) -> Vec<[f32; GROUP]> {
    x.chunks(GROUP)
        .map(|c| {
            let mut g = [0f32; GROUP];
            g[..c.len()].copy_from_slice(c);
            g
        })
        .collect()
}

/// quant._int4: (FP16 scale, q in -8..7) for one group.
fn int4_group(g: &[f32; GROUP]) -> (f16, [i8; GROUP]) {
    let gmax = g.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v));
    let gmin = g.iter().fold(f32::INFINITY, |m, v| m.min(*v));
    let full = (gmax / 7.0).max(-gmin / 8.0).max(1e-8);
    let mut best: Option<(f16, [f32; GROUP], f32)> = None;
    for c in CLIP {
        let s = f16::from_f32(full * c);
        let sf = s.to_f32();
        let mut q = [0f32; GROUP];
        let mut d2 = [0f32; GROUP];
        for i in 0..GROUP {
            q[i] = rint(ratio(g[i], sf)).clamp(-8.0, 7.0);
            let d = q[i] * sf - g[i];
            d2[i] = d * d;
        }
        let e = np_sum64(&d2);
        match &best {
            // numpy keeps the earlier choice unless `e < best` (so never for a NaN)
            Some((_, _, be)) if e.partial_cmp(be) != Some(std::cmp::Ordering::Less) => {}
            _ => best = Some((s, q, e)),
        }
    }
    let (s, q, _) = best.expect("CLIP is not empty");
    let mut qi = [0i8; GROUP];
    for i in 0..GROUP {
        qi[i] = q[i] as i8;
    }
    (s, qi)
}

pub fn encode(x: &[f32], encoding: i32) -> Result<Vec<u8>, QuantError> {
    match encoding {
        FP32 => {
            let mut out = Vec::with_capacity(x.len() * 4);
            for v in x {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        FP16 => {
            let mut out = Vec::with_capacity(x.len() * 2);
            for v in x {
                out.extend_from_slice(&f16::from_f32(*v).to_le_bytes());
            }
            Ok(out)
        }
        INT8 => {
            let gs = groups(x);
            let mut out = Vec::with_capacity(2 * gs.len() + gs.len() * GROUP);
            let scales: Vec<f16> = gs
                .iter()
                .map(|g| {
                    let absmax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
                    f16::from_f32((absmax / 127.0).max(1e-8))
                })
                .collect();
            for s in &scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for (g, s) in gs.iter().zip(&scales) {
                for v in g {
                    out.push(rint(ratio(*v, s.to_f32())).clamp(-127.0, 127.0) as i8 as u8);
                }
            }
            Ok(out)
        }
        FP8 => {
            let gs = groups(x);
            let mut out = Vec::with_capacity(2 * gs.len() + gs.len() * GROUP);
            let scales: Vec<f16> = gs
                .iter()
                .map(|g| {
                    // f32::max ignores a NaN, as the Python encoder's NaN-to-0 does
                    let absmax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
                    f16::from_f32((absmax / 448.0).max(1e-8))
                })
                .collect();
            for s in &scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for (g, s) in gs.iter().zip(&scales) {
                for v in g {
                    out.push(fp8_code(ratio(*v, s.to_f32())));
                }
            }
            Ok(out)
        }
        INT4 | INT4H => {
            let gs = groups(x);
            let parts: Vec<(f16, [i8; GROUP])> = gs
                .iter()
                .map(|g| int4_group(&if encoding == INT4H { rotate(g) } else { *g }))
                .collect();
            let mut out = Vec::with_capacity(2 * gs.len() + gs.len() * GROUP / 2);
            for (s, _) in &parts {
                out.extend_from_slice(&s.to_le_bytes());
            }
            for (_, q) in &parts {
                for pair in q.chunks_exact(2) {
                    let lo = (pair[0] as i16 + 8) as u8;
                    let hi = (pair[1] as i16 + 8) as u8;
                    out.push(lo | (hi << 4));
                }
            }
            Ok(out)
        }
        e => Err(QuantError(format!("unknown encoding {e}"))),
    }
}

/// The encoded size of `numel` values, or None for an unknown encoding or a size that does not
/// fit in usize. Every length read from the wire goes through this (checked arithmetic), so a
/// crafted shape can never wrap into a small number that passes the length check.
pub fn encoded_len(encoding: i32, numel: usize) -> Option<usize> {
    match encoding {
        FP32 => numel.checked_mul(4),
        FP16 => numel.checked_mul(2),
        INT8 | INT4 | INT4H | FP8 => {
            let ngroups = numel.div_ceil(GROUP);
            let body = if matches!(encoding, INT8 | FP8) {
                ngroups.checked_mul(GROUP)?
            } else {
                ngroups.checked_mul(GROUP / 2)?
            };
            ngroups.checked_mul(2)?.checked_add(body)
        }
        _ => None,
    }
}

/// The number of values a tensor shape holds, None when the product overflows usize.
pub fn numel(shape: &[u32]) -> Option<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d as usize))
}

/// Decoded length must be `numel`; a short or long buffer is refused (Python would raise too).
pub fn decode(data: &[u8], encoding: i32, numel: usize) -> Result<Vec<f32>, QuantError> {
    if matches!(encoding, FP32 | FP16 | INT8 | INT4 | INT4H | FP8)
        && encoded_len(encoding, numel) != Some(data.len())
    {
        return Err(QuantError(format!(
            "{} bytes for {numel} values in encoding {encoding}",
            data.len()
        )));
    }
    match encoding {
        FP32 => {
            if data.len() != numel * 4 {
                return Err(QuantError(format!(
                    "FP32: {} bytes for {numel} values",
                    data.len()
                )));
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        FP16 => {
            if data.len() != numel * 2 {
                return Err(QuantError(format!(
                    "FP16: {} bytes for {numel} values",
                    data.len()
                )));
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        INT8 | INT4 | INT4H | FP8 => {
            let ngroups = numel.div_ceil(GROUP);
            let body = if matches!(encoding, INT8 | FP8) {
                ngroups * GROUP
            } else {
                ngroups * GROUP / 2
            };
            if data.len() != 2 * ngroups + body {
                return Err(QuantError(format!(
                    "{} bytes for {numel} quantized values",
                    data.len()
                )));
            }
            let scales: Vec<f32> = data[..2 * ngroups]
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let b = &data[2 * ngroups..];
            let mut out = Vec::with_capacity(ngroups * GROUP);
            for (gi, s) in scales.iter().enumerate() {
                let mut g = [0f32; GROUP];
                for (k, v) in g.iter_mut().enumerate() {
                    let i = gi * GROUP + k;
                    let q = if encoding == INT8 {
                        b[i] as i8 as f32
                    } else if encoding == FP8 {
                        let mag = match b[i] & 0x7f {
                            0x7f => f32::NAN,
                            c => e4m3(c),
                        };
                        if b[i] & 0x80 != 0 {
                            -mag
                        } else {
                            mag
                        }
                    } else {
                        let byte = b[i / 2];
                        let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                        (nib as i16 - 8) as f32
                    };
                    *v = q * s;
                }
                if encoding == INT4H {
                    g = rotate(&g);
                }
                out.extend_from_slice(&g);
            }
            out.truncate(numel);
            Ok(out)
        }
        e => Err(QuantError(format!("unknown encoding {e}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_lengths() {
        let x: Vec<f32> = (0..130).map(|i| (i as f32 - 60.0) * 0.37).collect();
        for enc in [FP32, FP16, INT8, INT4, INT4H, FP8] {
            let b = encode(&x, enc).unwrap();
            let y = decode(&b, enc, x.len()).unwrap();
            assert_eq!(y.len(), x.len());
            let tol = match enc {
                FP32 => 0.0,
                FP16 => 0.02,
                INT8 => 0.1,
                FP8 => 2.0, // 3 mantissa bits: up to 1/16 of the largest value here (about 26)
                INT4 => 2.5,
                _ => 4.0, // INT4H: the rotation spreads each group's error over all 64 values
            };
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() <= tol, "enc {enc}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn hadamard_is_its_own_inverse() {
        let mut g = [0f32; GROUP];
        for (i, v) in g.iter_mut().enumerate() {
            *v = (i as f32 * 0.7).sin();
        }
        let back = rotate(&rotate(&g));
        for (a, b) in g.iter().zip(&back) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn zero_group_is_defined() {
        let x = vec![0f32; 64];
        for enc in [INT8, INT4, INT4H, FP8] {
            let b = encode(&x, enc).unwrap();
            assert!(decode(&b, enc, 64).unwrap().iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn fp8_rounds_as_e4m3() {
        assert_eq!(e4m3(126), 448.0);
        assert_eq!(e4m3(1), 2f32.powi(-9));
        assert_eq!(fp8_code(448.0), 126);
        assert_eq!(fp8_code(1e9), 126); // saturates, never the NaN code
        assert_eq!(fp8_code(-1.0), 0x80 | 56); // 1.0 = exponent 7, mantissa 0
        assert_eq!(fp8_code(f32::NAN), 0);
        // rounding is monotonic, so every midpoint and its neighbours fix every other input
        for c in 0..126u8 {
            let mid = (e4m3(c) + e4m3(c + 1)) / 2.0;
            assert_eq!(fp8_code(e4m3(c)), c);
            assert_eq!(fp8_code(f32::from_bits(mid.to_bits() - 1)), c);
            assert_eq!(fp8_code(mid), c + c % 2); // a tie goes to the even code
            assert_eq!(fp8_code(f32::from_bits(mid.to_bits() + 1)), c + 1);
        }
    }

    #[test]
    fn wrong_length_refused() {
        // sizes that would wrap in unchecked arithmetic are refused, not wrapped
        assert!(decode(&[0u8; 0], FP32, usize::MAX / 2 + 1).is_err());
        assert!(decode(&[0u8; 0], INT8, usize::MAX).is_err());
        assert!(decode(&[0u8; 2], INT4, usize::MAX - 10).is_err());
        assert_eq!(encoded_len(FP32, usize::MAX / 3), None);
        assert_eq!(numel(&[u32::MAX, u32::MAX, u32::MAX]), None);
        assert_eq!(numel(&[3, 5]), Some(15));
        assert!(decode(&[0u8; 7], FP32, 2).is_err());
        assert!(decode(&[0u8; 5], FP16, 2).is_err());
        assert!(decode(&[0u8; 3], INT8, 64).is_err());
    }
}
