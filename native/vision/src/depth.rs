// SPDX-License-Identifier: AGPL-3.0-only
//! How near things are, relative to each other and not in metres: Depth Anything V2 Small.

use std::path::Path;

use brahma_engine::image::resize_bicubic;
use brahma_onnx::Tensor;

use crate::gpu::Net;
use crate::resize::{linear_bytes, planes, Plane};
use crate::{said, Result, Rgb, IMAGENET_MEAN, IMAGENET_STD};

/// The longest side of the picture the model is given, and the side it works at.
const LONGEST: usize = 640;
const SIDE: f64 = 518.0;
const PATCH: f64 = 14.0;

/// Whether two answers agree to about a fiftieth of the way from the farthest to the nearest.
fn same(a: &[Tensor], b: &[Tensor]) -> bool {
    let (Ok(x), Ok(y)) = (a[0].data::<f32>(), b[0].data::<f32>()) else {
        return false;
    };
    let low = x.iter().copied().fold(f32::INFINITY, f32::min);
    let high = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let off: f64 = x.iter().zip(y).map(|(x, y)| (x - y).abs() as f64).sum();
    a[0].shape() == b[0].shape() && off / x.len().max(1) as f64 <= (high - low) as f64 * 0.02
}

pub struct Depth(pub(crate) Net);

impl Depth {
    pub fn open(path: &Path) -> Result<Depth> {
        Net::open(path, &["predicted_depth"], crate::gpu::PICTURE, same).map(Depth)
    }

    /// For every pixel, 0 (farthest) to 1 (nearest).
    pub fn estimate(&self, img: &Rgb) -> Result<Plane> {
        let scale = LONGEST as f64 / img.width.max(img.height) as f64;
        let small = if scale < 1.0 {
            let to = |v: usize| ((v as f64 * scale) as usize).max(1);
            linear_bytes(img, to(img.width), to(img.height))
        } else {
            img.clone()
        };
        let (w, h) = (small.width as f64, small.height as f64);
        // the smaller change of the two brings one side to SIDE
        let k = if (1.0 - SIDE / w).abs() < (1.0 - SIDE / h).abs() {
            SIDE / w
        } else {
            SIDE / h
        };
        let fit =
            |v: f64| (((k * v / PATCH).round_ties_even() * PATCH) as usize).max(PATCH as usize);
        let ready = resize_bicubic(&small, fit(w), fit(h));
        let shape = [1, 3, ready.height as i64, ready.width as i64];
        let pixels =
            Tensor::new(&shape, planes(&ready, IMAGENET_MEAN, IMAGENET_STD)).map_err(said)?;
        let out = self.0.run(vec![("pixel_values", pixels)])?;
        let &[_, height, width] = out[0].shape() else {
            return Err("the depth model gave an answer of the wrong shape".into());
        };
        let raw = Plane {
            width: width as usize,
            height: height as usize,
            values: out[0].data::<f32>().map_err(said)?.to_vec(),
        };
        let mut depth = raw
            .cubic(small.width, small.height)
            .linear(img.width, img.height);
        let (low, high) = (
            percentile(&depth.values, 0.02),
            percentile(&depth.values, 0.98),
        );
        for v in &mut depth.values {
            *v = ((*v - low) / (high - low + 1e-6)).clamp(0.0, 1.0);
        }
        Ok(depth)
    }
}

/// The value `q` of the way up the sorted values, between two when it falls there.
fn percentile(values: &[f32], q: f64) -> f32 {
    let mut v = values.to_vec();
    let at = q * (v.len() - 1) as f64;
    let i = at as usize;
    let (_, &mut a, rest) = v.select_nth_unstable_by(i, f32::total_cmp);
    let b = rest.iter().copied().min_by(f32::total_cmp).unwrap_or(a);
    a + (b - a) * (at - i as f64) as f32
}

/// The middle value of the centre 60% of a box, which leaves out most of the background.
pub fn within(depth: &Plane, b: &[f64; 4]) -> f64 {
    let span = |low: f64, high: f64, size: usize| {
        let edge = (high - low) * 0.2;
        let a = ((low + edge) * size as f64) as usize;
        let z = (((high - edge) * size as f64) as usize).max(a + 1);
        a.min(size)..z.min(size)
    };
    let columns = span(b[0], b[2], depth.width);
    let mut v = Vec::new();
    for y in span(b[1], b[3], depth.height) {
        v.extend_from_slice(&depth.values[y * depth.width..][columns.clone()]);
    }
    if v.is_empty() {
        return 0.0;
    }
    percentile(&v, 0.5) as f64
}

pub fn nearness(v: f64) -> &'static str {
    if v > 0.66 {
        "near"
    } else if v > 0.33 {
        "middle"
    } else {
        "far"
    }
}
