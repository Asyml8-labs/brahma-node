// SPDX-License-Identifier: AGPL-3.0-only
//! Images for a model with a vision tower: RGB pixels to the tower's patches, and a prompt's
//! image placeholders to image rows.
//!
//! This is what the Qwen2-VL image processor does before the tower (and what brahma/vision.py
//! did): resize so both sides are whole patch merges (smart_resize; Pillow's BICUBIC filter,
//! reproduced here to the bit, so a chat sees the pixels the Python node fed its tower), scale to
//! [0, 1], normalize, repeat the frame over the temporal patch, and cut patches in merge-block
//! order. A prompt carries one placeholder token per image (the chat template's <|image_pad|>);
//! `expand` widens each to one token per merged cell and says where each image's rows start,
//! which is what `Model::forward` takes with the tower's embeddings (forward.rs `Image`).

use serde_json::Value;

use crate::config::Vision;
use crate::{err, Result};

/// CLIP's normalization, the Qwen2-VL processor's default.
pub const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
#[allow(clippy::excessive_precision)] // the processor's constants as transformers writes them
pub const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
/// An image sides' ratio past which smart_resize refuses it.
pub const MAX_RATIO: f64 = 200.0;

/// An image as decoded: `rgb` holds height rows of width pixels, three bytes each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Rgb> {
        if width == 0
            || height == 0
            || width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len())
        {
            return Err(err(format!(
                "an image of {width}x{height} pixels needs {} RGB bytes, not {}",
                width.saturating_mul(height).saturating_mul(3),
                rgb.len()
            )));
        }
        Ok(Rgb { width, height, rgb })
    }
}

/// Qwen2-VL's target size (height, width): both sides multiples of `factor`, the area within
/// [min_pixels, max_pixels], the aspect ratio kept as closely as that allows.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    let (hf, wf, f) = (height as f64, width as f64, factor as f64);
    let ratio = hf.max(wf) / hf.min(wf);
    if ratio > MAX_RATIO {
        return Err(err(format!(
            "image aspect ratio {} is over 200",
            ratio.round_ties_even()
        )));
    }
    // Python's round(): half to even
    let mut h = (hf / f).round_ties_even() * f;
    let mut w = (wf / f).round_ties_even() * f;
    if h * w > max_pixels as f64 {
        let beta = (hf * wf / max_pixels as f64).sqrt();
        h = f.max((hf / beta / f).floor() * f);
        w = f.max((wf / beta / f).floor() * f);
    } else if h * w < min_pixels as f64 {
        let beta = (min_pixels as f64 / (hf * wf)).sqrt();
        h = (hf * beta / f).ceil() * f;
        w = (wf * beta / f).ceil() * f;
    }
    Ok((h as usize, w as usize))
}

// -- Pillow's resampling (libImaging/Resample.c), 8 bits per channel -------------------------------

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn bilinear(x: f64) -> f64 {
    (1.0 - x.abs()).max(0.0)
}

fn lanczos(x: f64) -> f64 {
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    };
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Pillow's resampling filters used here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
    Bilinear,
    Bicubic,
    Lanczos,
}

/// Per output pixel: the first input pixel it reads, how many, and their fixed-point weights
/// (`ksize` slots each), as precompute_coeffs and normalize_coeffs_8bpc compute them.
struct Coeffs {
    bounds: Vec<(usize, usize)>,
    k: Vec<i32>,
    ksize: usize,
}

/// For the span [in0, in1) of `in_size` pixels, in single precision as Pillow keeps it.
fn coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize, filter: Filter) -> Coeffs {
    let (weight, reach): (fn(f64) -> f64, f64) = match filter {
        Filter::Bilinear => (bilinear, 1.0),
        Filter::Bicubic => (bicubic, 2.0),
        Filter::Lanczos => (lanczos, 3.0),
    };
    let scale = (in1 - in0) as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = reach * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut k = vec![0i32; out_size * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = in0 as f64 + (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // C's (int) truncates toward zero; below zero it is clamped either way
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
        let n = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for (x, p) in pre.iter_mut().enumerate().take(n) {
            let w = weight((x as f64 + xmin as f64 - center + 0.5) * ss);
            *p = w;
            ww += w;
        }
        for (x, p) in pre.iter().enumerate().take(n) {
            let w = if ww != 0.0 { p / ww } else { *p };
            let f = w * (1u32 << PRECISION_BITS) as f64;
            k[xx * ksize + x] = if w < 0.0 {
                (-0.5 + f) as i32
            } else {
                (0.5 + f) as i32
            };
        }
        bounds.push((xmin, n));
    }
    Coeffs { bounds, k, ksize }
}

fn clip8(v: i64) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `img` resized to `width` x `height` with Pillow's BICUBIC filter.
pub fn resize_bicubic(img: &Rgb, width: usize, height: usize) -> Rgb {
    resize(img, width, height, Filter::Bicubic, whole(img))
}

/// `img` resized to `width` x `height` with Pillow's BILINEAR filter.
pub fn resize_bilinear(img: &Rgb, width: usize, height: usize) -> Rgb {
    resize(img, width, height, Filter::Bilinear, whole(img))
}

fn whole(img: &Rgb) -> [f32; 4] {
    [0.0, 0.0, img.width as f32, img.height as f32]
}

/// Each row of `img` resampled to `width` pixels.
fn across(img: &Rgb, width: usize, left: f32, right: f32, filter: Filter) -> Rgb {
    let c = coeffs(img.width, left, right, width, filter);
    let mut rgb = vec![0u8; width * img.height * 3];
    for y in 0..img.height {
        let row = &img.rgb[y * img.width * 3..(y + 1) * img.width * 3];
        for (xx, &(xmin, n)) in c.bounds.iter().enumerate() {
            let k = &c.k[xx * c.ksize..xx * c.ksize + n];
            for ch in 0..3 {
                let mut ss = 1i64 << (PRECISION_BITS - 1);
                for (x, &w) in k.iter().enumerate() {
                    ss += row[(x + xmin) * 3 + ch] as i64 * w as i64;
                }
                rgb[(y * width + xx) * 3 + ch] = clip8(ss);
            }
        }
    }
    Rgb {
        width,
        height: img.height,
        rgb,
    }
}

/// Each column of `img` resampled to `height` pixels.
fn down(img: &Rgb, height: usize, top: f32, bottom: f32, filter: Filter) -> Rgb {
    let c = coeffs(img.height, top, bottom, height, filter);
    let w3 = img.width * 3;
    let mut rgb = vec![0u8; w3 * height];
    for (yy, &(ymin, n)) in c.bounds.iter().enumerate() {
        let k = &c.k[yy * c.ksize..yy * c.ksize + n];
        for i in 0..w3 {
            let mut ss = 1i64 << (PRECISION_BITS - 1);
            for (y, &w) in k.iter().enumerate() {
                ss += img.rgb[(y + ymin) * w3 + i] as i64 * w as i64;
            }
            rgb[yy * w3 + i] = clip8(ss);
        }
    }
    Rgb {
        width: img.width,
        height,
        rgb,
    }
}

/// The part [left, top, right, bottom] of `img` (within it) resized to `width` x `height`, as
/// Pillow's Image.resize does. Each pass rounds, so their order shows: the rows go first, unless
/// the height shrinks by more than twice as many pixels as the width does (Pillow 13).
pub fn resize(img: &Rgb, width: usize, height: usize, filter: Filter, part: [f32; 4]) -> Rgb {
    let [left, top, right, bottom] = part;
    let wide = width != img.width || left != 0.0 || right != width as f32;
    let high = height != img.height || top != 0.0 || bottom != height as f32;
    let shrinks = |from: usize, to: usize| from as i64 - to as i64;
    let columns_first =
        img.height > height && shrinks(img.height, height) > 2 * shrinks(img.width, width);
    match (wide, high) {
        (false, false) => img.clone(),
        (true, false) => across(img, width, left, right, filter),
        (false, true) => down(img, height, top, bottom, filter),
        (true, true) if columns_first => {
            let img = down(img, height, top, bottom, filter);
            across(&img, width, left, right, filter)
        }
        (true, true) => {
            let img = across(img, width, left, right, filter);
            down(&img, height, top, bottom, filter)
        }
    }
}

// -- the processor ----------------------------------------------------------------------------

/// Image preprocessing for one model: the tower's patch sizes and the checkpoint's
/// preprocessor_config.json (mean, std, pixel bounds), defaults where it has none.
#[derive(Debug, Clone, PartialEq)]
pub struct Processor {
    pub patch: usize,
    pub tpatch: usize,
    pub merge: usize,
    pub image_token: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub rescale: f32,
}

/// One image ready for the tower: patches [patches][3 * tpatch * patch * patch] in merge-block
/// order, and its (t, h, w) grid in patches.
#[derive(Debug, Clone, PartialEq)]
pub struct Patches {
    pub pixels: Vec<f32>,
    pub grid: [usize; 3],
}

impl Processor {
    /// `config`: preprocessor_config.json's object (None when the model has none).
    pub fn new(v: &Vision, config: Option<&Value>) -> Result<Processor> {
        if v.in_ch != 3 {
            return Err(err(format!(
                "a vision tower of {} input channels takes no RGB images",
                v.in_ch
            )));
        }
        let c = config.and_then(Value::as_object);
        let get = |k: &str| c.and_then(|o| o.get(k)).filter(|x| !x.is_null());
        let size = get("size");
        let three = |k: &str, d: [f32; 3]| -> Result<[f32; 3]> {
            match get(k) {
                None => Ok(d),
                Some(x) => {
                    let a: Vec<f32> = x
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(Value::as_f64)
                                .map(|f| f as f32)
                                .collect()
                        })
                        .unwrap_or_default();
                    <[f32; 3]>::try_from(a.as_slice())
                        .map_err(|_| err(format!("preprocessor_config.json: {k} takes 3 numbers")))
                }
            }
        };
        // Python's `int(a or b or default)`: zero or missing falls through
        let pixels = |k: &str, edge: &str, d: usize| -> usize {
            let num = |v: Option<&Value>| v.and_then(Value::as_f64).filter(|x| *x != 0.0);
            num(get(k))
                .or_else(|| num(size.and_then(|s| s.get(edge))))
                .map_or(d, |x| x as usize)
        };
        Ok(Processor {
            patch: v.patch,
            tpatch: v.tpatch,
            merge: v.merge,
            image_token: v.image_token,
            mean: three("image_mean", CLIP_MEAN)?,
            std: three("image_std", CLIP_STD)?,
            min_pixels: pixels("min_pixels", "shortest_edge", 56 * 56),
            max_pixels: pixels("max_pixels", "longest_edge", 28 * 28 * 1280),
            rescale: get("rescale_factor")
                .and_then(Value::as_f64)
                .unwrap_or(1.0 / 255.0) as f32,
        })
    }

    /// An RGB image -> its patches and (t, h, w) grid in patches.
    pub fn image(&self, img: &Rgb) -> Result<Patches> {
        let (p, m, tp) = (self.patch, self.merge, self.tpatch);
        let f = p * m;
        let (h, w) = smart_resize(img.height, img.width, f, self.min_pixels, self.max_pixels)?;
        let resized;
        let img = if (w, h) != (img.width, img.height) {
            resized = resize_bicubic(img, w, h);
            &resized
        } else {
            img
        };
        // [H][W][C] bytes -> normalized FP32, as numpy computes it in float32
        let norm: Vec<f32> = img
            .rgb
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let c = i % 3;
                (b as f32 * self.rescale - self.mean[c]) / self.std[c]
            })
            .collect();
        let (gh, gw) = (h / p, w / p);
        let dim = 3 * tp * p * p;
        let mut out = vec![0f32; gh * gw * dim];
        let mut at = 0;
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let (row, col) = (bh * m + mh, bw * m + mw);
                        for c in 0..3 {
                            for _ in 0..tp {
                                for py in 0..p {
                                    for px in 0..p {
                                        let (y, x) = (row * p + py, col * p + px);
                                        out[at] = norm[(y * w + x) * 3 + c];
                                        at += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(Patches {
            pixels: out,
            grid: [1, gh, gw],
        })
    }

    /// A patch grid's merged grid: one image token per cell.
    pub fn cells(&self, grid: [usize; 3]) -> [usize; 3] {
        [grid[0], grid[1] / self.merge, grid[2] / self.merge]
    }
}

/// Each placeholder `token` in `ids` widened to t*h*w tokens for its image's merged grid (in
/// order) -> (the new ids, the row where each image's tokens start).
pub fn expand(ids: &[u32], token: u32, cells: &[[usize; 3]]) -> Result<(Vec<u32>, Vec<usize>)> {
    let mut out = Vec::with_capacity(ids.len());
    let mut rows = Vec::with_capacity(cells.len());
    let mut it = cells.iter();
    for &t in ids {
        if t != token {
            out.push(t);
            continue;
        }
        let g = it.next().ok_or_else(|| {
            err(format!(
                "more image placeholders than the {} images given",
                cells.len()
            ))
        })?;
        rows.push(out.len());
        out.extend(std::iter::repeat(token).take(g.iter().product()));
    }
    if rows.len() != cells.len() {
        return Err(err(format!(
            "{} image placeholders for {} images",
            rows.len(),
            cells.len()
        )));
    }
    Ok((out, rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_rounds_and_bounds() {
        // kept, rounded half to even, shrunk to the bound, grown to the bound
        assert_eq!(smart_resize(24, 40, 8, 64, 2304).unwrap(), (24, 40));
        assert_eq!(smart_resize(33, 17, 8, 64, 2304).unwrap(), (32, 16));
        assert_eq!(smart_resize(12, 20, 8, 64, 2304).unwrap(), (16, 16));
        assert_eq!(smart_resize(120, 200, 8, 64, 2304).unwrap(), (32, 56));
        assert_eq!(smart_resize(3, 3, 8, 640, 2304).unwrap(), (32, 32));
        assert!(smart_resize(1, 300, 8, 64, 2304).is_err());
    }

    #[test]
    fn placeholders_widen_to_their_cells() {
        let (ids, rows) = expand(&[5, 9, 7, 9, 2], 9, &[[1, 2, 2], [1, 1, 3]]).unwrap();
        assert_eq!(ids, [5, 9, 9, 9, 9, 7, 9, 9, 9, 2]);
        assert_eq!(rows, [1, 6]);
        assert!(expand(&[9, 9], 9, &[[1, 1, 1]]).is_err());
        assert!(expand(&[1], 9, &[[1, 1, 1]]).is_err());
    }

    /// A test pattern with structure in both directions and all three channels.
    fn pattern(w: usize, h: usize) -> Rgb {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    v.push(((x * 37 + y * 101 + c * 53 + (x * y) % 7 * 11) % 256) as u8);
                }
            }
        }
        Rgb::new(w, h, v).unwrap()
    }

    #[test]
    fn bicubic_resizes_as_pillow_does() {
        // Pillow 13's Image.resize(BICUBIC) of pattern(): the bytes' sum, a position-weighted sum
        // and the first bytes
        for ((w, h, nw, nh), sum, weighted, head) in [
            (
                (13, 7, 8, 16),
                50705u64,
                642029u64,
                [2u8, 54, 107, 58, 116, 185, 132, 207, 247, 214, 170, 56],
            ),
            (
                (40, 24, 24, 16),
                148624,
                745099,
                [50, 106, 165, 126, 154, 150, 131, 149, 187, 160, 154, 123],
            ),
            (
                (17, 33, 16, 32),
                198476,
                658315,
                [3, 56, 110, 43, 96, 148, 83, 135, 182, 121, 169, 230],
            ),
        ] {
            let r = resize_bicubic(&pattern(w, h), nw, nh);
            assert_eq!((r.width, r.height), (nw, nh));
            let s: u64 = r.rgb.iter().map(|&b| b as u64).sum();
            let ws = r
                .rgb
                .iter()
                .enumerate()
                .map(|(i, &b)| i as u64 * b as u64)
                .sum::<u64>()
                % 1_000_003;
            assert_eq!((s, ws), (sum, weighted), "{w}x{h} -> {nw}x{nh}");
            assert_eq!(r.rgb[..12], head);
        }
    }

    #[test]
    fn a_picture_that_shrinks_mostly_in_height_goes_columns_first() {
        // As above, for a size where Pillow's passes swap and the last bits show it
        let r = resize_bicubic(&pattern(40, 90), 25, 31);
        let s: u64 = r.rgb.iter().map(|&b| b as u64).sum();
        let at = |(i, &b): (usize, &u8)| i as u64 * b as u64;
        let ws = r.rgb.iter().enumerate().map(at).sum::<u64>() % 1_000_003;
        assert_eq!((s, ws), (295994, 650020));
    }

    #[test]
    fn patches_match_the_python_processor() {
        // the Python node's vision.Processor, removed with this port (patch 4, temporal 2, merge 2, size 64..2304) on pattern():
        // the grid, the sum of every value and some values
        let v = Vision {
            depth: 1,
            hidden: 8,
            heads: 2,
            ffn: 8,
            in_ch: 3,
            patch: 4,
            tpatch: 2,
            merge: 2,
            out: 8,
            npos: 4,
            theta: 10000.0,
            image_token: 90,
            video_token: 91,
        };
        let cfg = serde_json::json!({"size": {"shortest_edge": 64, "longest_edge": 2304}});
        let p = Processor::new(&v, Some(&cfg)).unwrap();
        for ((w, h), grid, sum, picks) in [
            (
                (40, 24),
                [1, 6, 10],
                1207.375291811768,
                [
                    -1.792_262_6,
                    -1.252_120_7,
                    1.744_713_1,
                    -1.252_120_7,
                    -0.868_756_95,
                ],
            ),
            (
                (17, 33),
                [1, 8, 4],
                654.3271388993599,
                [
                    -1.748_467_2,
                    -1.164_530_3,
                    1.084_371_1,
                    -1.252_120_7,
                    -0.043_992_98,
                ],
            ),
            (
                (200, 120),
                [1, 8, 14],
                2002.9199226093479,
                [
                    -0.098_844_96,
                    0.324_509_38,
                    0.168_897_32,
                    0.470_493_6,
                    0.681_230_37,
                ],
            ),
        ] {
            let x = p.image(&pattern(w, h)).unwrap();
            assert_eq!(x.grid, grid);
            assert_eq!(x.pixels.len(), grid.iter().product::<usize>() * 96);
            let s: f64 = x.pixels.iter().map(|&v| v as f64).sum();
            assert!((s - sum).abs() < 1e-9, "{w}x{h}: {s} vs {sum}");
            let n = x.pixels.len();
            for (i, want) in [0, 1, 47, 100, n - 1].into_iter().zip(picks) {
                assert_eq!(x.pixels[i], want, "{w}x{h} value {i}");
            }
        }
    }
}
