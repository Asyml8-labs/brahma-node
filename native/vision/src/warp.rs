// SPDX-License-Identifier: AGPL-3.0-only
//! Cutting a turned rectangle out of a picture, with OpenCV's fixed-point rounding, so a model
//! sees the pixels it saw when OpenCV did this.

use crate::Rgb;

/// A map from the output's pixels to the picture's: `x = m[0]*u + m[1]*v + m[2]`, `y = m[3]*u + ...`.
pub type Affine = [f64; 6];

/// What lies outside the picture.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Black,
    Repeat,
}

/// `width` x `height` pixels of the picture under `m`, bilinear, as RGB bytes.
pub fn warp(img: &Rgb, m: &Affine, width: usize, height: usize, edge: Edge) -> Vec<u8> {
    let (w, h) = (img.width as i64, img.height as i64);
    let pixel = |x: i64, y: i64, c: usize| -> i64 {
        let (x, y) = if (0..w).contains(&x) && (0..h).contains(&y) {
            (x, y)
        } else if edge == Edge::Black {
            return 0;
        } else {
            (x.clamp(0, w - 1), y.clamp(0, h - 1))
        };
        img.rgb[(y * w + x) as usize * 3 + c] as i64
    };
    let mut out = Vec::with_capacity(width * height * 3);
    for v in 0..height {
        for u in 0..width {
            let (u, v) = (u as f64, v as f64);
            // positions are rounded to 1/32 of a pixel
            let x = ((m[0] * u + m[1] * v + m[2]) * 32.0).round_ties_even() as i64;
            let y = ((m[3] * u + m[4] * v + m[5]) * 32.0).round_ties_even() as i64;
            let (x0, y0, fx, fy) = (x >> 5, y >> 5, x & 31, y & 31);
            for c in 0..3 {
                let top = pixel(x0, y0, c) * (32 - fx) + pixel(x0 + 1, y0, c) * fx;
                let low = pixel(x0, y0 + 1, c) * (32 - fx) + pixel(x0 + 1, y0 + 1, c) * fx;
                out.push(((top * (32 - fy) + low * fy + 512) >> 10) as u8);
            }
        }
    }
    out
}
