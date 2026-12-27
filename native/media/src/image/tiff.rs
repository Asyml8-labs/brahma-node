// SPDX-License-Identifier: AGPL-3.0-only
//! The first picture of a TIFF file.
//!
//! The image crate's reader unpacks strips and tiles but knows few pixel layouts (no palettes, no
//! 2- or 4-bit greys, no grey with alpha, no JPEG in YCbCr). So the picture is described to it, in
//! a copy of the file, as strips of plain grey bytes as wide as a stored row; what the bytes mean,
//! and where a tile goes, is worked out here. Fax and JPEG data go through with their own size, since that is part of the data.

use std::collections::HashSet;
use std::io::Cursor;

use ::image::codecs::tiff::TiffDecoder;

use super::header::{damaged, orientation, Entry, Header, Tiff};
use super::{cmyk, on_white, ycc, Samples};
use crate::{Error, Result, Rgb};

const WIDTH: usize = 256;
const HEIGHT: usize = 257;
const BITS: usize = 258;
const COMPRESSION: usize = 259;
const PHOTOMETRIC: usize = 262;
const FILL_ORDER: usize = 266;
const STRIP_OFFSETS: usize = 273;
const SAMPLES: usize = 277;
const ROWS_PER_STRIP: usize = 278;
const STRIP_BYTES: usize = 279;
const PLANAR: usize = 284;
const PREDICTOR: usize = 317;
const COLOR_MAP: usize = 320;
const TILE_WIDTH: usize = 322;
const TILE_LENGTH: usize = 323;
const TILE_OFFSETS: usize = 324;
const TILE_BYTES: usize = 325;
const EXTRA_SAMPLES: usize = 338;
const SAMPLE_FORMAT: usize = 339;
const SUBSAMPLING: usize = 530;
const XMP: usize = 700;
/// A private tag: an entry renamed to it is skipped.
const IGNORED: usize = 65_000;

/// Samples of a pixel that are read.
const MAX_SAMPLES: usize = 8;
/// Bytes of unpacked rows.
const MAX_BYTES: usize = 1 << 29;

struct Directory<'a> {
    tiff: Tiff<'a>,
    entries: Vec<Entry<'a>>,
}

impl<'a> Directory<'a> {
    fn new(tiff: Tiff<'a>, at: usize) -> Directory<'a> {
        Directory {
            tiff,
            entries: tiff.entries(at).collect(),
        }
    }

    fn entry(&self, tag: usize) -> Option<&Entry<'a>> {
        self.entries.iter().rfind(|e| e.tag == tag)
    }

    fn get(&self, tag: usize, i: usize) -> Option<usize> {
        self.tiff.value(self.entry(tag)?, i)
    }

    fn or(&self, tag: usize, default: usize) -> usize {
        self.get(tag, 0).unwrap_or(default)
    }
}

pub fn header(data: &[u8]) -> Option<Header> {
    let (tiff, first) = Tiff::new(data)?;
    let mut seen = HashSet::from([first]);
    let mut at = first;
    while let Some(next) = tiff.next(at).filter(|&n| n != 0 && n < data.len()) {
        if !seen.insert(next) {
            break;
        }
        at = next;
    }
    let dir = Directory::new(tiff, first);
    Some(Header {
        format: "tiff",
        width: dir.get(WIDTH, 0)?,
        height: dir.get(HEIGHT, 0)?,
        frames: seen.len(),
        // The file's own directory has the tag an EXIF block would
        orientation: orientation(Some(data), dir.entry(XMP).map(|e| e.values)),
    })
}

/// What the numbers of a pixel mean.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Color {
    Grey { inverted: bool },
    Palette,
    Rgb,
    Cmyk,
    Ycc,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Alpha {
    None,
    Straight,
    /// The colours are already multiplied by it.
    Multiplied,
}

/// The file's copy, whose description is rewritten for the decoder.
struct Copy {
    data: Vec<u8>,
    big_endian: bool,
    big: bool,
}

impl Copy {
    fn put16(&mut self, at: usize, v: u16) {
        let b = if self.big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        self.data[at..at + 2].copy_from_slice(&b);
    }

    fn put32(&mut self, at: usize, v: u32) {
        let b = if self.big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        self.data[at..at + 4].copy_from_slice(&b);
    }

    /// Entry `e` now holds the one number `v`.
    fn set(&mut self, e: Option<&Entry>, v: u32) {
        let Some(e) = e else { return };
        let (count_low, value) = match (self.big, self.big_endian) {
            (false, _) => (e.at + 4, e.at + 8),
            (true, true) => (e.at + 8, e.at + 12),
            (true, false) => (e.at + 4, e.at + 12),
        };
        if self.big {
            self.put32(e.at + 4, 0);
            self.put32(e.at + 8, 0);
        }
        self.put32(count_low, 1);
        match u16::try_from(v) {
            Ok(v) => {
                self.put16(e.at + 2, 3);
                self.put16(value, v);
            }
            Err(_) => {
                self.put16(e.at + 2, 4);
                self.put32(value, v);
            }
        }
    }

    fn rename(&mut self, e: Option<&Entry>, tag: usize) {
        if let Some(e) = e {
            self.put16(e.at, tag as u16);
        }
    }

    fn ignore(&mut self, e: Option<&Entry>) {
        self.rename(e, IGNORED);
    }
}

pub fn read(data: &[u8], header: &Header) -> Result<Rgb> {
    let (tiff, first) = Tiff::new(data).ok_or_else(damaged)?;
    let dir = Directory::new(tiff, first);
    let unknown = || Error::Unsupported("a kind of TIFF picture this node does not read".into());

    let n = dir.or(SAMPLES, 1);
    let bits = dir.or(BITS, 1);
    let even = dir.entry(BITS).map_or(true, |e| {
        (1..e.count.min(MAX_SAMPLES)).all(|i| tiff.value(e, i) == Some(bits))
    });
    let color = match dir.or(PHOTOMETRIC, 0) {
        0 => Color::Grey { inverted: true },
        1 => Color::Grey { inverted: false },
        2 => Color::Rgb,
        3 => Color::Palette,
        5 => Color::Cmyk,
        6 => Color::Ycc,
        _ => return Err(unknown()),
    };
    let needed = match color {
        Color::Grey { .. } | Color::Palette => 1,
        Color::Rgb | Color::Ycc => 3,
        Color::Cmyk => 4,
    };
    let alpha = match (color, dir.get(EXTRA_SAMPLES, 0)) {
        (Color::Rgb, None) if n == 4 => Alpha::Straight,
        (Color::Grey { .. } | Color::Rgb, Some(2 | 999)) if n > needed => Alpha::Straight,
        (Color::Grey { .. } | Color::Rgb, Some(1)) if n > needed => Alpha::Multiplied,
        _ => Alpha::None,
    };
    let small = needed == 1 && n == 1 && matches!(bits, 1 | 2 | 4);
    let wide = color != Color::Palette && color != Color::Ycc && bits == 16;
    let long = needed == 1 && color != Color::Palette && n == 1 && bits == 32;
    if !even || !(needed..=MAX_SAMPLES).contains(&n) || !(bits == 8 || small || wide || long) {
        return Err(unknown());
    }

    let mut copy = Copy {
        data: data.to_vec(),
        big_endian: tiff.big_endian,
        big: tiff.big,
    };
    let grey = match color {
        Color::Grey { .. } | Color::Palette => 1,
        _ => 2,
    };
    copy.ignore(dir.entry(SAMPLE_FORMAT));
    let compression = dir.or(COMPRESSION, 1);
    if compression != 7 && dir.or(FILL_ORDER, 1) == 2 {
        reverse_bits(&mut copy, &dir).ok_or_else(damaged)?;
    }
    let (rows, stored) = match compression {
        // Fax, and any other picture of single bits
        1 | 2 | 3 | 4 | 5 | 8 | 32773 | 32946 if bits == 1 => {
            copy.set(dir.entry(PHOTOMETRIC), 1);
            let mut s = Samples::read(|| TiffDecoder::new(Cursor::new(&copy.data)), header)?;
            if color == Color::Palette {
                s.bytes.iter_mut().for_each(|v| *v &= 1);
            }
            (s.bytes, 8)
        }
        // JPEG: its samples come back as they were stored
        7 if bits == 8 && (n == needed && matches!(n, 1 | 3 | 4)) => {
            copy.set(dir.entry(PHOTOMETRIC), grey);
            (
                Samples::read(|| TiffDecoder::new(Cursor::new(&copy.data)), header)?.bytes,
                8,
            )
        }
        1 | 5 | 8 | 32773 | 32946 if n > 1 && dir.or(PLANAR, 1) == 2 => {
            if color != Color::Rgb || n != 3 || bits != 8 {
                return Err(unknown());
            }
            (
                Samples::read(|| TiffDecoder::new(Cursor::new(&copy.data)), header)?.bytes,
                8,
            )
        }
        1 | 5 | 8 | 32773 | 32946 => {
            let subsampled = [0, 1]
                .iter()
                .any(|&i| dir.get(SUBSAMPLING, i).unwrap_or(2) != 1);
            if color == Color::Ycc && subsampled {
                return Err(unknown());
            }
            (stored_rows(&mut copy, &dir, header, n, bits)?, bits)
        }
        _ => return Err(unknown()),
    };

    // One byte for each sample. Greys of 16 bits and more stop at white, as Pillow converts them.
    let bytes = match stored {
        8 => rows,
        16 => rows
            .chunks_exact(2)
            .map(|b| {
                let v = if tiff.big_endian {
                    [b[0], b[1]]
                } else {
                    [b[1], b[0]]
                };
                if needed > 1 {
                    v[0]
                } else if dir.or(SAMPLE_FORMAT, 1) == 2 {
                    i16::from_be_bytes(v).clamp(0, 255) as u8
                } else {
                    u16::from_be_bytes(v).min(255) as u8
                }
            })
            .collect(),
        32 => rows
            .chunks_exact(4)
            .map(|b| {
                let mut v = [b[0], b[1], b[2], b[3]];
                if !tiff.big_endian {
                    v.reverse();
                }
                match dir.or(SAMPLE_FORMAT, 1) {
                    2 => i32::from_be_bytes(v).clamp(0, 255) as u8,
                    3 => f32::from_be_bytes(v) as u8,
                    _ => u32::from_be_bytes(v).min(255) as u8,
                }
            })
            .collect(),
        _ => split_bits(&rows, header.width, bits, color != Color::Palette),
    };

    let palette: Vec<u8> = dir.entry(COLOR_MAP).map_or(Vec::new(), |e| {
        (0..e.count.min(3 << 8))
            .map(|i| (tiff.value(e, i).unwrap_or(0) >> 8) as u8)
            .collect()
    });
    let colors = palette.len() / 3;
    if color == Color::Palette && colors == 0 {
        return Err(damaged());
    }
    let mut rgb = Vec::with_capacity(header.width * header.height * 3);
    for px in bytes.chunks_exact(n) {
        let c = match color {
            Color::Grey { inverted } => [if inverted && bits <= 8 { !px[0] } else { px[0] }; 3],
            Color::Palette => {
                let i = usize::from(px[0]);
                if i < colors {
                    [palette[i], palette[colors + i], palette[2 * colors + i]]
                } else {
                    [0; 3]
                }
            }
            Color::Rgb => [px[0], px[1], px[2]],
            Color::Cmyk => cmyk([px[0], px[1], px[2], px[3]]),
            Color::Ycc => ycc([px[0], px[1], px[2]]),
        };
        rgb.extend(match alpha {
            Alpha::None => c,
            Alpha::Straight => c.map(|v| on_white(v, px[needed])),
            Alpha::Multiplied => {
                let a = px[needed];
                c.map(|v| {
                    let v = match a {
                        0 | 255 => v,
                        _ => (u32::from(v) * 255 / u32::from(a)).min(255) as u8,
                    };
                    on_white(v, a)
                })
            }
        });
    }
    Rgb::new(header.width, header.height, rgb).map_err(|_| damaged())
}

/// The unpacked rows as stored, with the horizontal predictor undone.
fn stored_rows(
    copy: &mut Copy,
    dir: &Directory,
    header: &Header,
    n: usize,
    bits: usize,
) -> Result<Vec<u8>> {
    let bytes = |pixels: usize| {
        let b = pixels.checked_mul(n * bits)?.div_ceil(8);
        (b <= MAX_BYTES).then_some(b)
    };
    let too_large = || Error::TooLarge("the image is too large".into());
    let width = bytes(header.width).ok_or_else(too_large)?;
    let tile = match (dir.get(TILE_WIDTH, 0), dir.get(TILE_LENGTH, 0)) {
        (Some(0), _) | (_, Some(0)) => return Err(damaged()),
        (Some(w), Some(h)) => Some((bytes(w).ok_or_else(too_large)?, h)),
        _ => None,
    };
    // Tiles are read as strips one tile wide, below each other
    let (run, height) = match tile {
        Some((run, h)) => {
            let tiles = width.div_ceil(run) * header.height.div_ceil(h);
            (run, tiles.saturating_mul(h))
        }
        None => (width, header.height),
    };
    if run.saturating_mul(height).max(width * header.height) > MAX_BYTES {
        return Err(too_large());
    }
    let predictor = dir.or(PREDICTOR, 1);
    if predictor > 2 || (predictor == 2 && bits < 8) {
        return Err(Error::Unsupported(
            "a kind of TIFF picture this node does not read".into(),
        ));
    }
    copy.set(dir.entry(PHOTOMETRIC), 1);
    copy.set(dir.entry(BITS), 8);
    copy.set(dir.entry(SAMPLES), 1);
    copy.set(dir.entry(PREDICTOR), 1);
    copy.set(dir.entry(WIDTH), run as u32);
    copy.set(dir.entry(HEIGHT), height as u32);
    copy.ignore(dir.entry(EXTRA_SAMPLES));
    if tile.is_some() {
        copy.ignore(dir.entry(STRIP_OFFSETS));
        copy.ignore(dir.entry(STRIP_BYTES));
        copy.ignore(dir.entry(ROWS_PER_STRIP));
        copy.ignore(dir.entry(TILE_WIDTH));
        copy.rename(dir.entry(TILE_LENGTH), ROWS_PER_STRIP);
        copy.rename(dir.entry(TILE_OFFSETS), STRIP_OFFSETS);
        copy.rename(dir.entry(TILE_BYTES), STRIP_BYTES);
    }
    let as_bytes = Header {
        width: run,
        height,
        ..*header
    };
    let mut rows = Samples::read(|| TiffDecoder::new(Cursor::new(&copy.data)), &as_bytes)?.bytes;
    if predictor == 2 {
        for row in rows.chunks_exact_mut(run) {
            undo_differences(row, n, bits / 8, copy.big_endian);
        }
    }
    let Some((_, h)) = tile else {
        return Ok(rows);
    };
    let mut out = vec![0; width * header.height];
    for (i, tile) in rows.chunks_exact(run * h).enumerate() {
        let across = width.div_ceil(run);
        let (left, top) = (i % across * run, i / across * h);
        let used = run.min(width - left);
        for (row, to) in tile
            .chunks_exact(run)
            .zip(out.chunks_exact_mut(width).skip(top))
        {
            to[left..left + used].copy_from_slice(&row[..used]);
        }
    }
    Ok(out)
}

/// Each sample was stored as its difference from the same sample of the pixel before.
fn undo_differences(run: &mut [u8], n: usize, each: usize, big_endian: bool) {
    let step = n * each;
    for at in (step..(run.len() + 1).saturating_sub(each)).step_by(each) {
        // Add as one number of `each` bytes, from its lowest
        let mut carry = 0;
        for k in 0..each {
            let k = if big_endian { each - 1 - k } else { k };
            let v = u16::from(run[at + k]) + u16::from(run[at + k - step]) + carry;
            run[at + k] = v as u8;
            carry = v >> 8;
        }
    }
}

/// Samples of 2 or 4 bits as bytes, each row starting on a whole byte; `scaled` to 0..=255.
fn split_bits(rows: &[u8], width: usize, bits: usize, scaled: bool) -> Vec<u8> {
    let per = 8 / bits;
    let top = (1u8 << bits) - 1;
    let scale = if scaled { 255 / top } else { 1 };
    let mut out = Vec::with_capacity(rows.len() * per);
    for row in rows.chunks_exact(width.div_ceil(per)) {
        out.extend((0..width).map(|x| {
            let shift = 8 - bits * (x % per + 1);
            (row[x / per] >> shift & top) * scale
        }));
    }
    out
}

/// Fill order 2 stores each byte's bits lowest first, in the packed data itself.
fn reverse_bits(copy: &mut Copy, dir: &Directory) -> Option<()> {
    let (offsets, sizes) = if dir.entry(TILE_OFFSETS).is_some() {
        (TILE_OFFSETS, TILE_BYTES)
    } else {
        (STRIP_OFFSETS, STRIP_BYTES)
    };
    // Pieces that overlap would be turned over and over: together they fit in the file
    let mut room = copy.data.len();
    for i in 0..dir.entry(offsets)?.count {
        let (at, len) = (dir.get(offsets, i)?, dir.get(sizes, i)?);
        room = room.checked_sub(len)?;
        for b in copy.data.get_mut(at..at.checked_add(len)?)? {
            *b = b.reverse_bits();
        }
    }
    Some(())
}
