// SPDX-License-Identifier: AGPL-3.0-only
//! Resizing the way each model's own preparation does it, so the model sees the same pixels.
//! (Pillow's filters are in brahma_engine::image.)

use crate::Rgb;

/// For each output place: the two input places it lies between, and how far along it is.
fn places(from: usize, to: usize) -> Vec<(usize, usize, f64)> {
    let scale = from as f64 / to as f64;
    (0..to)
        .map(|i| {
            let x = ((i as f64 + 0.5) * scale - 0.5).max(0.0);
            let a = (x as usize).min(from - 1);
            let b = (a + 1).min(from - 1);
            (a, b, if a == b { 0.0 } else { x - a as f64 })
        })
        .collect()
}

/// OpenCV's `resize` with INTER_LINEAR on bytes: 11-bit weights.
pub fn linear_bytes(img: &Rgb, width: usize, height: usize) -> Rgb {
    let bits = |f: f64| {
        let b = (f as f32 * 2048.0).round_ties_even() as i32;
        (((1.0 - f as f32) * 2048.0).round_ties_even() as i32, b)
    };
    let (xs, ys) = (places(img.width, width), places(img.height, height));
    let row = |y: usize| -> Vec<i32> {
        let line = &img.rgb[y * img.width * 3..][..img.width * 3];
        let mut out = Vec::with_capacity(width * 3);
        for &(a, b, f) in &xs {
            let (p, q) = bits(f);
            for c in 0..3 {
                out.push(line[a * 3 + c] as i32 * p + line[b * 3 + c] as i32 * q);
            }
        }
        out
    };
    let mut rgb = Vec::with_capacity(width * height * 3);
    for &(a, b, f) in &ys {
        let (p, q) = bits(f);
        let (top, low) = (row(a), row(b));
        for (t, l) in top.iter().zip(&low) {
            let v = ((p * (t >> 4)) >> 16) + ((q * (l >> 4)) >> 16);
            rgb.push(((v + 2) >> 2).clamp(0, 255) as u8);
        }
    }
    Rgb { width, height, rgb }
}

/// Bilinear with nothing averaged away, channels first, each scaled as `(v / 255 - mean) / std`.
pub fn linear_planes(
    img: &Rgb,
    width: usize,
    height: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> Vec<f32> {
    let (xs, ys) = (places(img.width, width), places(img.height, height));
    let mut out = Vec::with_capacity(width * height * 3);
    for c in 0..3 {
        let at = |x: usize, y: usize| img.rgb[(y * img.width + x) * 3 + c] as f32;
        for &(y0, y1, fy) in &ys {
            for &(x0, x1, fx) in &xs {
                let (fx, fy) = (fx as f32, fy as f32);
                let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
                let low = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
                out.push(((top * (1.0 - fy) + low * fy) / 255.0 - mean[c]) / std[c]);
            }
        }
    }
    out
}

/// The picture's bytes, channels first, each scaled as `(v / 255 - mean) / std`.
pub fn planes(img: &Rgb, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(img.rgb.len());
    for c in 0..3 {
        let line = img.rgb.iter().skip(c).step_by(3);
        out.extend(line.map(|&v| (v as f32 / 255.0 - mean[c]) / std[c]));
    }
    out
}

/// One plane of numbers, `width` across.
#[derive(Clone, Debug)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl Plane {
    pub fn linear(&self, width: usize, height: usize) -> Plane {
        let (xs, ys) = (places(self.width, width), places(self.height, height));
        let mut values = Vec::with_capacity(width * height);
        for &(y0, y1, fy) in &ys {
            let (a, b) = (
                &self.values[y0 * self.width..],
                &self.values[y1 * self.width..],
            );
            for &(x0, x1, fx) in &xs {
                let (fx, fy) = (fx as f32, fy as f32);
                let top = a[x0] * (1.0 - fx) + a[x1] * fx;
                let low = b[x0] * (1.0 - fx) + b[x1] * fx;
                values.push(top * (1.0 - fy) + low * fy);
            }
        }
        Plane {
            width,
            height,
            values,
        }
    }

    /// PyTorch's bicubic `interpolate` (align_corners off).
    pub fn cubic(&self, width: usize, height: usize) -> Plane {
        let steps = |from: usize, to: usize| -> Vec<[(usize, f32); 4]> {
            let scale = from as f64 / to as f64;
            let place = |i: usize| {
                let x = (i as f64 + 0.5) * scale - 0.5;
                let w = cubic((x - x.floor()) as f32);
                let at = |k: usize| (x.floor() as i64 + k as i64 - 1).clamp(0, from as i64 - 1);
                [0, 1, 2, 3].map(|k| (at(k) as usize, w[k]))
            };
            (0..to).map(place).collect()
        };
        let (xs, ys) = (steps(self.width, width), steps(self.height, height));
        let mut rows = Vec::with_capacity(width * self.height);
        for line in self.values.chunks_exact(self.width) {
            rows.extend(
                xs.iter()
                    .map(|p| p.iter().map(|&(x, w)| line[x] * w).sum::<f32>()),
            );
        }
        let mut values = Vec::with_capacity(width * height);
        for p in &ys {
            let at = |x: usize| p.iter().map(|&(y, w)| rows[y * width + x] * w).sum::<f32>();
            values.extend((0..width).map(at));
        }
        Plane {
            width,
            height,
            values,
        }
    }
}

/// The weights of the four neighbours of a place `t` of the way from the second to the third.
pub fn cubic(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)]
}
