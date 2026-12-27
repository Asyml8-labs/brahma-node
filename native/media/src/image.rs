// SPDX-License-Identifier: AGPL-3.0-only
//! Picture files to RGB pixels: PNG, JPEG, GIF (first frame), WebP, BMP and TIFF, and
//! HEIC and AVIF where the operating system reads them (system.rs).
//!
//! The pixels are the ones Pillow gives (the vision model was measured on those): 16-bit samples
//! keep their high byte, CMYK converts without a profile, transparency goes on white, and scaling
//! repeats Pillow's arithmetic. A JPEG's may differ by a level or two, in its inverse transform.

mod gif;
mod header;
mod tiff;

use std::io::Cursor;
use std::panic::{catch_unwind, AssertUnwindSafe};

use ::image::codecs::{bmp::BmpDecoder, jpeg::JpegDecoder, png::PngDecoder, webp::WebPDecoder};
use ::image::{ColorType, ImageDecoder, ImageResult, Limits};
use brahma_engine::image::{resize, Filter};
use serde::{Deserialize, Serialize};

use crate::{system, Error, Result, Rgb};
use header::{damaged, Header};

/// What a decoder may allocate: 60 megapixels of 16-bit RGBA, and its working memory.
const DECODER_BYTES: u64 = 1 << 30;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageMeta {
    pub width: usize,
    pub height: usize,
    pub format: String,
    /// Frames of an animated picture (only the first is read); absent for a still one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frames: Option<usize>,
}

/// The picture upright, on white where it was transparent, no larger than `side`; and what it was
/// in the file. One over `max_pixels` is refused from its header, before the pixels are decoded.
pub fn open(data: &[u8], max_pixels: usize, side: usize) -> Result<(Rgb, ImageMeta)> {
    if crate::sniff::image_kind(data) == Some("heic") {
        let (img, (width, height)) = system::image(data, max_pixels, side)?;
        let meta = ImageMeta {
            width,
            height,
            format: "heic".into(),
            frames: None,
        };
        return Ok((img, meta));
    }
    let (header, meta) = check(data, max_pixels)?;
    let mut img = pixels(data, &header)?;
    if matches!(header.format, "jpeg" | "mpo") {
        // libjpeg decodes a large photo at 1/2, 1/4 or 1/8: the mean of each square of pixels
        let room = (img.width / side.max(1)).min(img.height / side.max(1));
        if let Some(n) = [8, 4, 2].into_iter().find(|&n| room >= n) {
            img = reduce(&img, n, n);
        }
    }
    Ok((thumbnail(turn(img, header.orientation), side), meta))
}

/// The picture upright at its full size, and what it was in the file.
pub fn decode(data: &[u8], max_pixels: usize) -> Result<(Rgb, ImageMeta)> {
    let (header, meta) = check(data, max_pixels)?;
    Ok((turn(pixels(data, &header)?, header.orientation), meta))
}

/// (width, height, format) from the header alone.
pub fn size(data: &[u8]) -> Result<(usize, usize, &'static str)> {
    let h = header::read(data)?;
    Ok((h.width, h.height, h.format))
}

/// The middle of the picture in the shape of `width` x `height`, scaled to that size (Pillow's
/// ImageOps.fit with LANCZOS).
pub fn fit(img: &Rgb, width: usize, height: usize) -> Rgb {
    let (width, height) = (width.max(1), height.max(1));
    let (w, h) = (img.width as f64, img.height as f64);
    let (have, want) = (w / h, width as f64 / height as f64);
    let (cw, ch) = if have == want {
        (w, h)
    } else if have >= want {
        (want * h, h)
    } else {
        (w, w / want)
    };
    let (left, top) = ((w - cw) * 0.5, (h - ch) * 0.5);
    let part = [left, top, left + cw, top + ch].map(|v| v as f32);
    resize(img, width, height, Filter::Lanczos, part)
}

pub(crate) fn not_too_large(width: usize, height: usize, max_pixels: usize) -> Result<()> {
    if width.saturating_mul(height) > max_pixels {
        return Err(Error::TooLarge(format!(
            "the image is too large (over {:.0} megapixels)",
            max_pixels as f64 / 1e6
        )));
    }
    Ok(())
}

fn check(data: &[u8], max_pixels: usize) -> Result<(Header, ImageMeta)> {
    let h = header::read(data)?;
    not_too_large(h.width, h.height, max_pixels)?;
    // Pillow gives a TIFF's size as it is shown, and any other picture's as it is stored
    let (width, height) = if h.format == "tiff" && h.orientation >= 5 {
        (h.height, h.width)
    } else {
        (h.width, h.height)
    };
    let meta = ImageMeta {
        width,
        height,
        format: h.format.into(),
        frames: (h.frames > 1).then_some(h.frames),
    };
    Ok((h, meta))
}

/// The pixels as they lie in the file, before any turning.
fn pixels(data: &[u8], header: &Header) -> Result<Rgb> {
    let from = Cursor::new(data);
    match header.format {
        "png" => {
            // Only a palette's transparency counts: a transparent grey level or colour stays opaque
            const PALETTE: u8 = 3;
            const GREY: u8 = 0;
            const ALPHA: u8 = 4;
            let kind = *data.get(25).ok_or_else(damaged)?;
            let samples = Samples::read(|| PngDecoder::new(from), header)?;
            samples.rgb(kind == PALETTE || kind & ALPHA != 0, kind == GREY)
        }
        "jpeg" | "mpo" => {
            if !header::jpeg_is_whole(data) {
                return Err(damaged());
            }
            Samples::read(|| JpegDecoder::new(from), header)?.rgb(false, false)
        }
        "gif" => gif::read(data, header),
        "tiff" => tiff::read(data, header),
        "webp" => Samples::read(|| WebPDecoder::new(from), header)?.rgb(true, false),
        _ => Samples::read(|| BmpDecoder::new(from), header)?.rgb(true, false),
    }
}

/// What a decoder gives: `channels` samples for each pixel, of one byte or two.
struct Samples {
    width: usize,
    height: usize,
    channels: usize,
    wide: bool,
    bytes: Vec<u8>,
}

impl Samples {
    fn read<D: ImageDecoder>(
        decoder: impl FnOnce() -> ImageResult<D>,
        header: &Header,
    ) -> Result<Samples> {
        let run = || -> ImageResult<Option<Samples>> {
            let mut decoder = decoder()?;
            let (width, height) = decoder.dimensions();
            let (width, height) = (width as usize, height as usize);
            let (channels, wide) = match decoder.color_type() {
                ColorType::L8 => (1, false),
                ColorType::La8 => (2, false),
                ColorType::Rgb8 => (3, false),
                ColorType::Rgba8 => (4, false),
                ColorType::L16 => (1, true),
                ColorType::La16 => (2, true),
                ColorType::Rgb16 => (3, true),
                ColorType::Rgba16 => (4, true),
                _ => return Ok(None),
            };
            // The size that was checked against the limit is the size that is decoded
            if (width, height) != (header.width, header.height) {
                return Ok(None);
            }
            let mut limits = Limits::no_limits();
            limits.max_alloc = Some(DECODER_BYTES);
            decoder.set_limits(limits)?;
            let mut bytes = vec![0; width * height * channels * if wide { 2 } else { 1 }];
            decoder.read_image(&mut bytes)?;
            Ok(Some(Samples {
                width,
                height,
                channels,
                wide,
                bytes,
            }))
        };
        // Some damaged WebP files make their decoder index past its buffers
        catch_unwind(AssertUnwindSafe(run))
            .ok()
            .and_then(ImageResult::ok)
            .flatten()
            .ok_or_else(damaged)
    }

    /// As RGB: on white where `alpha` counts. `clip`: a 16-bit grey level over 255 is white, which
    /// is how Pillow converts its 16-bit grey pictures.
    fn rgb(self, alpha: bool, clip: bool) -> Result<Rgb> {
        let n = self.channels;
        let bytes = if self.wide {
            self.bytes
                .chunks_exact(2)
                .map(|b| {
                    let v = u16::from_ne_bytes([b[0], b[1]]);
                    if clip && n <= 2 {
                        v.min(255) as u8
                    } else {
                        (v >> 8) as u8
                    }
                })
                .collect()
        } else {
            self.bytes
        };
        let rgb = if n == 3 {
            bytes
        } else {
            let mut rgb = Vec::with_capacity(self.width * self.height * 3);
            for px in bytes.chunks_exact(n) {
                let color = if n < 3 {
                    [px[0]; 3]
                } else {
                    [px[0], px[1], px[2]]
                };
                let a = if alpha && n % 2 == 0 { px[n - 1] } else { 255 };
                rgb.extend(color.map(|c| on_white(c, a)));
            }
            rgb
        };
        Rgb::new(self.width, self.height, rgb).map_err(|_| damaged())
    }
}

/// A colour of opacity `alpha` over white, rounded as Pillow's paste does.
fn on_white(color: u8, alpha: u8) -> u8 {
    let (c, a) = (u32::from(color), u32::from(alpha));
    let v = 255 * (255 - a) + c * a + 128;
    (((v >> 8) + v) >> 8) as u8
}

/// Ink amounts (cyan, magenta, yellow, black) as Pillow converts them: no colour profile.
fn cmyk([c, m, y, k]: [u8; 4]) -> [u8; 3] {
    let light = 255 - u32::from(k);
    [c, m, y].map(|ink| {
        let v = u32::from(ink) * light + 128;
        (light - (((v >> 8) + v) >> 8)) as u8
    })
}

/// JPEG's YCbCr as RGB.
fn ycc([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (f64::from(y), f64::from(cb) - 128.0, f64::from(cr) - 128.0);
    [
        y + 1.402 * cr,
        y - 0.344_136 * cb - 0.714_136 * cr,
        y + 1.772 * cb,
    ]
    .map(|v| v.round() as u8)
}

/// The picture turned upright from its EXIF orientation.
pub(crate) fn turn(img: Rgb, orientation: u8) -> Rgb {
    if orientation <= 1 {
        return img;
    }
    let (w, h) = (img.width, img.height);
    let (width, height) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut rgb = Vec::with_capacity(img.rgb.len());
    for y in 0..height {
        for x in 0..width {
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            let at = (sy * w + sx) * 3;
            rgb.extend_from_slice(&img.rgb[at..at + 3]);
        }
    }
    Rgb { width, height, rgb }
}

/// Each `fx` x `fy` block of pixels as its mean (Pillow's Image.reduce); blocks at the right and
/// bottom edges may be smaller.
fn reduce(img: &Rgb, fx: usize, fy: usize) -> Rgb {
    let (width, height) = (img.width.div_ceil(fx), img.height.div_ceil(fy));
    let mut rgb = Vec::with_capacity(width * height * 3);
    for rows in img.rgb.chunks(img.width * 3 * fy) {
        let nrows = rows.len() / (img.width * 3);
        for x in (0..img.width).step_by(fx) {
            let cols = fx.min(img.width - x);
            let mut sum = [0u64; 3];
            for row in rows.chunks_exact(img.width * 3) {
                for px in row[x * 3..(x + cols) * 3].chunks_exact(3) {
                    for (s, &v) in sum.iter_mut().zip(px) {
                        *s += u64::from(v);
                    }
                }
            }
            // Pillow divides by a fixed-point reciprocal computed in single precision
            let n = (nrows * cols) as u64;
            let reciprocal = (((1u64 << 32) as f32) / ((n << 8) as f32)) as u64;
            rgb.extend(sum.map(|s| (((s + n / 2) * reciprocal) >> 24) as u8));
        }
    }
    Rgb { width, height, rgb }
}

/// The picture no larger than `side` each way, its shape kept (Pillow's Image.thumbnail).
pub(crate) fn thumbnail(img: Rgb, side: usize) -> Rgb {
    let side = side.max(1);
    if img.width <= side && img.height <= side {
        return img;
    }
    let aspect = img.width as f64 / img.height as f64;
    // Of the whole numbers around `n`, the one whose shape is closer
    let nearer = |n: f64, off: &dyn Fn(f64) -> f64| {
        let (lo, hi) = (n.floor(), n.ceil());
        (if off(hi) < off(lo) { hi } else { lo }).max(1.0) as usize
    };
    let s = side as f64;
    let (width, height) = if aspect <= 1.0 {
        (nearer(s * aspect, &|n| (aspect - n / s).abs()), side)
    } else {
        let off = |n: f64| {
            if n == 0.0 {
                0.0
            } else {
                (aspect - s / n).abs()
            }
        };
        (side, nearer(s / aspect, &off))
    };
    // A picture over four times the size is first averaged down to about twice it
    let factor = |from: usize, to: usize| ((from as f64 / to as f64 / 2.0) as usize).max(1);
    let (fx, fy) = (factor(img.width, width), factor(img.height, height));
    let part = [
        0.0,
        0.0,
        img.width as f64 / fx as f64,
        img.height as f64 / fy as f64,
    ]
    .map(|v| v as f32);
    let img = if fx > 1 || fy > 1 {
        reduce(&img, fx, fy)
    } else {
        img
    };
    resize(&img, width, height, Filter::Bicubic, part)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// testdata/image: a 60x44 pattern with a red block (large.jpg: 100x90) written by Pillow 13 in
    /// each format, and by ImageMagick (rle.bmp; tiled16.tif: 16-bit, big-endian, predictor). Each
    /// NAME.rgb is what media_parse.open_image(data, 10**6, 40) gives for NAME: no larger than 40.
    fn file(name: &str) -> Vec<u8> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/image/");
        std::fs::read(format!("{dir}{name}")).unwrap()
    }

    #[test]
    fn pictures_open_as_pillow_opens_them() {
        for (name, (w, h, format, frames), size) in [
            ("animated.gif", (60, 44, "gif", 2), (40, 29)),
            ("animated.png", (60, 44, "png", 2), (40, 29)),
            ("animated.webp", (60, 44, "webp", 2), (40, 29)),
            ("cmyk.jpg", (60, 44, "jpeg", 1), (40, 29)),
            ("fax.tif", (60, 44, "tiff", 1), (40, 29)),
            ("grey.jpg", (60, 44, "jpeg", 1), (40, 29)),
            ("grey16.png", (60, 44, "png", 1), (40, 29)),
            ("grey_alpha.png", (60, 44, "png", 1), (40, 29)),
            ("interlaced.gif", (60, 44, "gif", 1), (40, 29)),
            ("jpeg.tif", (60, 44, "tiff", 1), (40, 29)),
            ("large.jpg", (100, 90, "jpeg", 1), (40, 36)),
            ("lossy.webp", (60, 44, "webp", 1), (40, 29)),
            ("pages.tif", (60, 44, "tiff", 2), (40, 29)),
            ("pair.jpg", (60, 44, "mpo", 2), (40, 29)),
            ("palette.bmp", (60, 44, "bmp", 1), (40, 29)),
            ("palette.png", (60, 44, "png", 1), (40, 29)),
            ("palette.tif", (60, 44, "tiff", 1), (40, 29)),
            ("photo.jpg", (60, 44, "jpeg", 1), (40, 29)),
            ("progressive6.jpg", (60, 44, "jpeg", 1), (29, 40)),
            ("rgb.png", (60, 44, "png", 1), (40, 29)),
            ("rle.bmp", (60, 44, "bmp", 1), (40, 29)),
            ("tiled16.tif", (60, 44, "tiff", 1), (40, 29)),
            ("turned5.tif", (44, 60, "tiff", 1), (29, 40)),
            ("xmp8.png", (60, 44, "png", 1), (29, 40)),
        ] {
            let (img, meta) = open(&file(name), 1_000_000, 40).unwrap();
            assert_eq!((img.width, img.height), size, "{name}");
            let want = ImageMeta {
                width: w,
                height: h,
                format: format.into(),
                frames: (frames > 1).then_some(frames),
            };
            assert_eq!(meta, want, "{name}");
            let want = file(&format!("{name}.rgb"));
            assert_eq!(img.rgb.len(), want.len(), "{name}");
            let off = |(a, b): (&u8, &u8)| u64::from(a.abs_diff(*b));
            let total: u64 = img.rgb.iter().zip(&want).map(off).sum();
            // Pillow reads large.jpg at half size, which libjpeg does before it joins the colours
            let most = if name == "large.jpg" { 3.0 } else { 0.0 };
            let mean = total as f64 / want.len() as f64;
            assert!(mean <= most, "{name}: {mean} from Pillow's levels");
        }
    }

    #[test]
    fn a_picture_decodes_whole_and_upright() {
        let (img, meta) = decode(&file("progressive6.jpg"), 1_000_000).unwrap();
        assert_eq!((img.width, img.height), (44, 60));
        assert_eq!((meta.width, meta.height), (60, 44));
        assert_eq!(size(&file("turned5.tif")).unwrap(), (60, 44, "tiff"));
        assert_eq!(size(&file("large.jpg")).unwrap(), (100, 90, "jpeg"));
    }

    #[test]
    fn what_is_too_large_damaged_or_unknown_is_refused() {
        // The size counts before the pixels do: these bytes end after the header
        let mut png = file("rgb.png");
        png.truncate(33);
        png[16..24].copy_from_slice(&[0, 0, 0x20, 0, 0, 0, 0x20, 0]);
        assert_eq!(
            open(&png, 60_000_000, 40),
            Err(Error::TooLarge(
                "the image is too large (over 60 megapixels)".into()
            ))
        );
        for name in [
            "rgb.png",
            "photo.jpg",
            "animated.gif",
            "lossy.webp",
            "palette.bmp",
            "palette.tif",
        ] {
            let data = file(name);
            for keep in [data.len() / 2, 30, 12] {
                let r = open(&data[..keep], 1_000_000, 40);
                assert!(matches!(r, Err(Error::Unreadable(_))), "{name}: {r:?}");
            }
        }
        // libjpeg wants the end marker, and so does this
        let jpeg = file("photo.jpg");
        assert_eq!(open(&jpeg[..jpeg.len() - 2], 1_000_000, 40), Err(damaged()));
        for data in [&b""[..], b"%PDF-1.7"] {
            assert!(matches!(open(data, 1, 1), Err(Error::Unsupported(_))));
        }
        // a system that decodes HEIC may call it damaged
        let r = open(b"\0\0\0\x18ftypheic", 1, 1);
        let refused = matches!(r, Err(Error::Unsupported(_) | Error::Unreadable(_)));
        assert!(refused, "{r:?}");
    }

    #[test]
    fn fit_crops_and_scales_as_pillow_does() {
        // ImageOps.fit(rgb.png, size, LANCZOS): the sum of the bytes, their sum weighted by
        // position, and the first six
        let (img, _) = decode(&file("rgb.png"), 1_000_000).unwrap();
        for ((w, h), sum, weighted, head) in [
            ((32, 32), 391_767u64, 518_500u64, [35, 1, 59, 41, 1, 69]),
            ((70, 20), 526_175, 114_186, [0, 79, 147, 3, 79, 152]),
            ((9, 50), 168_751, 2_124, [112, 0, 182, 115, 0, 188]),
        ] {
            let r = fit(&img, w, h);
            assert_eq!((r.width, r.height), (w, h));
            let at = |(i, &b): (usize, &u8)| i as u64 * u64::from(b);
            assert_eq!(r.rgb.iter().map(|&b| u64::from(b)).sum::<u64>(), sum);
            assert_eq!(
                r.rgb.iter().enumerate().map(at).sum::<u64>() % 1_000_003,
                weighted
            );
            assert_eq!(r.rgb[..6], head);
        }
    }
}
