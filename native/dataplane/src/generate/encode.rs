// SPDX-License-Identifier: AGPL-3.0-only
//! The files a generation is handed out as. None holds metadata, so the prompt is never in the file.
use brahma_generate::Image;

use crate::gzip::{crc32, to_zlib};

/// A PNG, each row filtered the way that leaves the smallest numbers.
pub fn png(img: &Image) -> Vec<u8> {
    let row = img.width * 3;
    let mut raw = Vec::with_capacity((row + 1) * img.height);
    let zero = vec![0u8; row];
    let mut tried = vec![vec![0u8; row]; 5];
    for y in 0..img.height {
        let x = &img.rgb[y * row..][..row];
        let up = if y == 0 {
            &zero[..]
        } else {
            &img.rgb[(y - 1) * row..][..row]
        };
        for i in 0..row {
            let (a, c) = if i < 3 {
                (0, 0)
            } else {
                (i32::from(x[i - 3]), i32::from(up[i - 3]))
            };
            let (v, b) = (x[i], i32::from(up[i]));
            let (pa, pb, pc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
            let paeth = if pa <= pb && pa <= pc {
                a
            } else if pb <= pc {
                b
            } else {
                c
            };
            for (t, by) in tried.iter_mut().zip([0, a, b, (a + b) / 2, paeth]) {
                t[i] = v.wrapping_sub(by as u8);
            }
        }
        let cost =
            |t: &[u8]| -> u32 { t.iter().map(|&v| u32::from((v as i8).unsigned_abs())).sum() };
        let best = (0..5).min_by_key(|&f| cost(&tried[f])).unwrap_or(0);
        raw.push(best as u8);
        raw.extend_from_slice(&tried[best]);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let from = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let crc = crc32(&out[from..]);
        out.extend_from_slice(&crc.to_be_bytes());
    };
    let mut head = Vec::new();
    head.extend_from_slice(&(img.width as u32).to_be_bytes());
    head.extend_from_slice(&(img.height as u32).to_be_bytes());
    head.extend_from_slice(&[8, 2, 0, 0, 0]); // 8 bits, RGB
    chunk(b"IHDR", &head);
    chunk(b"IDAT", &to_zlib(&raw));
    chunk(b"IEND", &[]);
    out
}

/// A 16-bit WAV of one row of samples a channel.
pub fn wav(channels: &[Vec<f32>], rate: usize) -> Vec<u8> {
    let (n, len) = (channels.len(), channels.first().map_or(0, Vec::len));
    let bytes = (len * n * 2) as u32;
    let mut out = Vec::with_capacity(44 + bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt \x10\0\0\0\x01\0");
    out.extend_from_slice(&(n as u16).to_le_bytes());
    out.extend_from_slice(&(rate as u32).to_le_bytes());
    out.extend_from_slice(&((rate * n * 2) as u32).to_le_bytes());
    out.extend_from_slice(&((n * 2) as u16).to_le_bytes());
    out.extend_from_slice(b"\x10\0data");
    out.extend_from_slice(&bytes.to_le_bytes());
    for i in 0..len {
        for c in channels {
            let v = (c[i].clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_png_holds_the_picture() {
        let (width, height) = (37, 21);
        let rgb: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * i / 7 + i / 3) as u8)
            .collect();
        let img = Image { width, height, rgb };
        let f = png(&img);
        assert_eq!(&f[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(f[16..24], [0, 0, 0, 37, 0, 0, 0, 21]);
        let idat = f.windows(4).position(|w| w == b"IDAT").unwrap();
        let len = u32::from_be_bytes(f[idat - 4..idat].try_into().unwrap()) as usize;
        let raw = crate::gzip::zlib(&f[idat + 4..][..len], 1 << 20).unwrap();
        // undo the filters
        let row = width * 3;
        let mut back = vec![0u8; row * height];
        for y in 0..height {
            let line = &raw[y * (row + 1)..][..row + 1];
            for i in 0..row {
                let at = |y: usize, i: usize| i32::from(back[y * row + i]);
                let a = if i < 3 { 0 } else { at(y, i - 3) };
                let b = if y == 0 { 0 } else { at(y - 1, i) };
                let c = if i < 3 || y == 0 { 0 } else { at(y - 1, i - 3) };
                let p = a + b - c;
                let by = match line[0] {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => (a + b) / 2,
                    _ => *[a, b, c].iter().min_by_key(|&&v| (p - v).abs()).unwrap(),
                };
                back[y * row + i] = line[i + 1].wrapping_add(by as u8);
            }
        }
        assert_eq!(back, img.rgb);
        assert!(!f.windows(4).any(|w| w == b"tEXt"));
    }

    #[test]
    fn a_wav_holds_the_samples() {
        let f = wav(&[vec![0.0, 1.0, -2.0], vec![0.5, -0.5, 0.0]], 48000);
        assert_eq!(f.len(), 44 + 12);
        assert_eq!(&f[..4], b"RIFF");
        assert_eq!(f[22..28], [2, 0, 0x80, 0xbb, 0, 0]);
        let v: Vec<i16> = f[44..]
            .chunks(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(v, [0, 16383, 32767, -16383, -32767, 0]);
    }
}
