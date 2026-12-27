// SPDX-License-Identifier: AGPL-3.0-only
//! What a picture file says about itself before its pixels are decoded: format, size, number of
//! frames and which way up it is. Each walk moves forward through the file and allocates only the
//! metadata it copies, which is never longer than the file (compressed text is capped).

use super::{gif, tiff};
use crate::{inflate, Error, Result};

/// Unpacked text of one compressed PNG text chunk that is read.
const TEXT_BYTES: u64 = 1 << 20;
/// PNG text chunks looked at.
const TEXT_CHUNKS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub format: &'static str,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    /// EXIF orientation, 1 (upright) to 8.
    pub orientation: u8,
}

pub fn damaged() -> Error {
    Error::Unreadable("the picture is damaged or cut short".into())
}

/// `data[at..at + n]`, if the file is that long.
pub fn part(data: &[u8], at: usize, n: usize) -> Option<&[u8]> {
    data.get(at..at.checked_add(n)?)
}

pub fn be16(data: &[u8], at: usize) -> Option<usize> {
    let b = part(data, at, 2)?;
    Some(usize::from(u16::from_be_bytes([b[0], b[1]])))
}

pub fn le16(data: &[u8], at: usize) -> Option<usize> {
    let b = part(data, at, 2)?;
    Some(usize::from(u16::from_le_bytes([b[0], b[1]])))
}

pub fn be32(data: &[u8], at: usize) -> Option<usize> {
    let b = part(data, at, 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
}

pub fn le32(data: &[u8], at: usize) -> Option<usize> {
    let b = part(data, at, 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
}

/// The format of these first bytes, as Pillow names it.
fn format(data: &[u8]) -> Option<&'static str> {
    let starts = |magic: &[u8]| data.starts_with(magic);
    if starts(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if starts(b"\xff\xd8\xff") {
        Some("jpeg")
    } else if starts(b"GIF87a") || starts(b"GIF89a") {
        Some("gif")
    } else if starts(b"RIFF") && part(data, 8, 4) == Some(b"WEBP") {
        Some("webp")
    } else if starts(b"BM") {
        Some("bmp")
    } else if [b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"]
        .iter()
        .any(|m| starts(*m))
    {
        Some("tiff")
    } else {
        None
    }
}

/// The header of any picture this node opens.
pub fn read(data: &[u8]) -> Result<Header> {
    let header = match format(data) {
        Some("png") => png(data),
        Some("jpeg") => jpeg(data),
        Some("gif") => gif::header(data),
        Some("webp") => webp(data),
        Some("bmp") => bmp(data),
        Some("tiff") => tiff::header(data),
        _ => {
            return Err(Error::Unsupported(
                "not an image format this node opens (PNG, JPEG, GIF, WebP, BMP, TIFF)".into(),
            ))
        }
    };
    header
        .filter(|h| h.width > 0 && h.height > 0)
        .ok_or_else(damaged)
}

// -- orientation: EXIF, and XMP where the EXIF has none -------------------------------------------

/// A TIFF byte order and directory layout; an EXIF block is a small TIFF file.
#[derive(Debug, Clone, Copy)]
pub struct Tiff<'a> {
    pub data: &'a [u8],
    pub big_endian: bool,
    /// BigTIFF: 64-bit offsets and counts.
    pub big: bool,
}

/// One directory entry: `values` holds its values' bytes, `at` is where the entry itself starts.
#[derive(Debug, Clone, Copy)]
pub struct Entry<'a> {
    pub tag: usize,
    pub kind: usize,
    pub count: usize,
    pub values: &'a [u8],
    pub at: usize,
}

impl<'a> Tiff<'a> {
    /// The reader, and where the first directory is.
    pub fn new(data: &'a [u8]) -> Option<(Tiff<'a>, usize)> {
        let big_endian = match part(data, 0, 2)? {
            b"MM" => true,
            b"II" => false,
            _ => return None,
        };
        let mut t = Tiff {
            data,
            big_endian,
            big: false,
        };
        match t.u16(2)? {
            42 => {}
            43 => t.big = true,
            _ => return None,
        }
        let first = if t.big { t.word(8)? } else { t.word(4)? };
        Some((t, first))
    }

    pub fn u16(&self, at: usize) -> Option<usize> {
        if self.big_endian {
            be16(self.data, at)
        } else {
            le16(self.data, at)
        }
    }

    /// An offset or a count: 32 bits, or 64 in a BigTIFF.
    fn word(&self, at: usize) -> Option<usize> {
        if !self.big {
            return if self.big_endian {
                be32(self.data, at)
            } else {
                le32(self.data, at)
            };
        }
        let b: [u8; 8] = part(self.data, at, 8)?.try_into().ok()?;
        let v = if self.big_endian {
            u64::from_be_bytes(b)
        } else {
            u64::from_le_bytes(b)
        };
        usize::try_from(v).ok()
    }

    /// (first entry, entry size, number of entries) of the directory at `at`.
    fn table(&self, at: usize) -> Option<(usize, usize, usize)> {
        Some(if self.big {
            (at.checked_add(8)?, 20, self.word(at)?)
        } else {
            (at.checked_add(2)?, 12, self.u16(at)?)
        })
    }

    /// Where the directory after the one at `at` is; 0 after the last.
    pub fn next(&self, at: usize) -> Option<usize> {
        let (first, size, n) = self.table(at)?;
        self.word(first.checked_add(size.checked_mul(n)?)?)
    }

    /// The entries of the directory at `at` whose values lie inside the file.
    pub fn entries(&self, at: usize) -> impl Iterator<Item = Entry<'a>> {
        let t = *self;
        let (first, size, n) = t.table(at).unwrap_or((0, 12, 0));
        // An entry past the end of the file ends the walk, whatever the count says
        (0..n)
            .map_while(move |i| {
                let at = first.checked_add(i.checked_mul(size)?)?;
                part(t.data, at, size).map(|_| at)
            })
            .filter_map(move |at| {
                let kind = t.u16(at + 2)?;
                let each = match kind {
                    1 | 2 | 6 | 7 => 1,
                    3 | 8 => 2,
                    4 | 9 | 11 | 13 => 4,
                    5 | 10 | 12 | 16..=18 => 8,
                    _ => return None,
                };
                let count = t.word(at + 4)?;
                let len = count.checked_mul(each)?;
                let (inline, field) = if t.big { (8, at + 12) } else { (4, at + 8) };
                let from = if len <= inline { field } else { t.word(field)? };
                Some(Entry {
                    tag: t.u16(at)?,
                    kind,
                    count,
                    values: part(t.data, from, len)?,
                    at,
                })
            })
    }

    /// Value `i` of a whole-number entry.
    pub fn value(&self, e: &Entry, i: usize) -> Option<usize> {
        let t = Tiff {
            data: e.values,
            ..*self
        };
        match e.kind {
            1 => e.values.get(i).map(|&b| usize::from(b)),
            3 => t.u16(i.checked_mul(2)?),
            4 => Tiff { big: false, ..t }.word(i.checked_mul(4)?),
            16 => Tiff { big: true, ..t }.word(i.checked_mul(8)?),
            _ => None,
        }
    }
}

const ORIENTATION: usize = 0x0112;

/// The orientation an EXIF block gives, if it gives one.
fn exif_orientation(exif: &[u8]) -> Option<usize> {
    let exif = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
    let (t, first) = Tiff::new(exif)?;
    let entry = t
        .entries(first)
        .filter(|e| e.tag == ORIENTATION && e.count == 1)
        .last()?;
    t.value(&entry, 0)
}

/// The orientation an XMP packet gives.
fn xmp_orientation(xmp: &[u8]) -> Option<usize> {
    const NAME: &[u8] = b"tiff:Orientation";
    xmp.windows(NAME.len() + 3).find_map(|w| {
        let rest = w.strip_prefix(NAME)?;
        let digit = rest
            .strip_prefix(b"=\"")
            .or_else(|| rest.strip_prefix(b">"))?
            .first()?;
        digit.is_ascii_digit().then(|| usize::from(*digit - b'0'))
    })
}

/// Which way up the picture is, 1 where neither block says or the value means nothing.
pub fn orientation(exif: Option<&[u8]>, xmp: Option<&[u8]>) -> u8 {
    match exif
        .and_then(exif_orientation)
        .or_else(|| xmp.and_then(xmp_orientation))
    {
        Some(o @ 1..=8) => o as u8,
        _ => 1,
    }
}

// -- PNG ------------------------------------------------------------------------------------------

/// A tEXt, zTXt or iTXt chunk's text, when its keyword is `key`.
fn png_text(kind: &[u8], body: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let rest = body.strip_prefix(key)?.strip_prefix(b"\0")?;
    match kind {
        b"tEXt" => Some(rest.to_vec()),
        b"zTXt" => Some(inflate(rest.get(1..)?, TEXT_BYTES)),
        b"iTXt" => {
            // compressed or not, method, language, translated keyword, text
            let mut fields = rest.get(2..)?.splitn(3, |&b| b == 0);
            let text = fields.nth(2)?;
            Some(if rest[0] == 0 {
                text.to_vec()
            } else {
                inflate(text, TEXT_BYTES)
            })
        }
        _ => None,
    }
}

/// ImageMagick's EXIF block in a text chunk: a blank line, a name, a length, then hex digits.
fn raw_profile(text: &[u8]) -> Option<Vec<u8>> {
    let mut lines = text.splitn(4, |&b| b == b'\n');
    let hex: Vec<u8> = lines
        .nth(3)?
        .iter()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|&b| char::from(b).to_digit(16).map(|d| d as u8))
        .collect::<Option<_>>()?;
    Some(hex.chunks_exact(2).map(|p| p[0] << 4 | p[1]).collect())
}

fn png(data: &[u8]) -> Option<Header> {
    if part(data, 12, 4)? != b"IHDR" {
        return None;
    }
    let (width, height) = (be32(data, 16)?, be32(data, 20)?);
    let (mut exif, mut profile, mut xmp) = (None, None, None);
    let (mut animated, mut first_is_default, mut pixels) = (0, true, false);
    let mut texts = 0;
    let mut at = 8;
    while let (Some(n), Some(kind)) = (be32(data, at), part(data, at + 4, 4)) {
        let Some(body) = part(data, at + 8, n) else {
            break;
        };
        match kind {
            b"IEND" => break,
            b"IDAT" => pixels = true,
            b"acTL" if !pixels => animated = be32(body, 0)?,
            // A frame description before the pixels makes them the animation's first frame
            b"fcTL" if !pixels => first_is_default = false,
            b"eXIf" => exif = Some(body.to_vec()),
            b"tEXt" | b"zTXt" | b"iTXt" if texts < TEXT_CHUNKS => {
                texts += 1;
                if let Some(t) = png_text(kind, body, b"Raw profile type exif") {
                    profile = raw_profile(&t);
                } else if let Some(t) = png_text(kind, body, b"XML:com.adobe.xmp") {
                    xmp = Some(t);
                }
            }
            _ => {}
        }
        at += n + 12;
    }
    let frames = match animated {
        0 => 1,
        n if n > 1 << 31 => 1,
        n => n.saturating_add(usize::from(first_is_default)),
    };
    Some(Header {
        format: "png",
        width,
        height,
        frames,
        orientation: orientation(exif.or(profile).as_deref(), xmp.as_deref()),
    })
}

// -- JPEG -----------------------------------------------------------------------------------------

/// The pictures in an MPO, from the index its first picture carries.
fn mpo_pictures(index: &[u8]) -> Option<usize> {
    let (t, first) = Tiff::new(index)?;
    let find = |tag| t.entries(first).filter(|e| e.tag == tag).last();
    let n = t.value(&find(0xB001)?, 0)?;
    // 16 bytes for each picture
    (find(0xB002)?.values.len() / 16 >= n).then_some(n)
}

fn jpeg(data: &[u8]) -> Option<Header> {
    let (mut exif, mut xmp, mut index) = (Vec::new(), None, None);
    let mut size = None;
    let mut gain_map = false;
    let mut at = 2;
    loop {
        // Stray bytes and fill bytes may stand before a marker
        while *data.get(at)? != 0xFF {
            at += 1;
        }
        while *data.get(at)? == 0xFF {
            at += 1;
        }
        let marker = data[at];
        at += 1;
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD8) {
            continue;
        }
        if matches!(marker, 0xD9 | 0xDA) {
            break;
        }
        let n = be16(data, at)?;
        let body = part(data, at + 2, n.checked_sub(2)?)?;
        match marker {
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                if body.first() != Some(&8) || !matches!(body.get(5), Some(1 | 3 | 4)) {
                    return None;
                }
                size = Some((be16(body, 3)?, be16(body, 1)?));
            }
            0xE1 => {
                // A long EXIF block is split over several segments
                if body.starts_with(b"Exif\0\0") {
                    exif.extend_from_slice(&body[6..]);
                } else if let Some(x) = body.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    xmp = Some(x);
                }
                let key = b" hdrgm:Version=\"";
                gain_map |= body.windows(key.len()).any(|w| w == key);
            }
            0xE2 => index = body.strip_prefix(b"MPF\0").or(index),
            _ => {}
        }
        at += n;
    }
    let (width, height) = size?;
    // A photo with an HDR gain map beside it is one picture, not two
    let pictures = index
        .filter(|_| !gain_map)
        .and_then(mpo_pictures)
        .unwrap_or(1)
        .max(1);
    Some(Header {
        format: if pictures > 1 { "mpo" } else { "jpeg" },
        width,
        height,
        frames: pictures,
        orientation: orientation(Some(&exif), xmp),
    })
}

/// Whether the (first) picture in a JPEG file runs to its end marker. The decoder paints what is
/// missing grey, so a file cut short is looked for here.
pub fn jpeg_is_whole(data: &[u8]) -> bool {
    let mut at = 2;
    while let Some(skip) = data
        .get(at..)
        .and_then(|d| d.iter().position(|&b| b == 0xFF))
    {
        at += skip + 1;
        match data.get(at) {
            Some(0xD9) => return true,
            // An escaped 0xFF, a restart marker or a fill byte
            Some(0x00 | 0x01 | 0xD0..=0xD8 | 0xFF) | None => {}
            Some(_) => at += 1 + be16(data, at + 1).unwrap_or(0),
        }
    }
    false
}

// -- WebP and BMP ---------------------------------------------------------------------------------

fn webp(data: &[u8]) -> Option<Header> {
    let (width, height) = match part(data, 12, 4)? {
        b"VP8 " if part(data, 23, 3)? == b"\x9d\x01\x2a" => {
            (le16(data, 26)? & 0x3FFF, le16(data, 28)? & 0x3FFF)
        }
        b"VP8L" if data.get(20) == Some(&0x2F) => {
            let bits = le32(data, 21)?;
            ((bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1)
        }
        b"VP8X" => (
            (le32(data, 24)? & 0xFF_FFFF) + 1,
            (le32(data, 26)? >> 8) + 1,
        ),
        _ => return None,
    };
    let (mut exif, mut xmp, mut frames) = (None, None, 0usize);
    let mut at = 12;
    while let (Some(kind), Some(n)) = (part(data, at, 4), le32(data, at + 4)) {
        let Some(body) = part(data, at + 8, n) else {
            break;
        };
        match kind {
            b"EXIF" => exif = exif.or(Some(body)),
            b"XMP " => xmp = xmp.or(Some(body)),
            b"ANMF" => frames += 1,
            _ => {}
        }
        at += 8 + n + n % 2;
    }
    Some(Header {
        format: "webp",
        width,
        height,
        frames: frames.max(1),
        orientation: orientation(exif, xmp),
    })
}

fn bmp(data: &[u8]) -> Option<Header> {
    let (width, height) = match le32(data, 14)? {
        12 => (le16(data, 18)?, le16(data, 20)?),
        40 | 52 | 56 | 64 | 108 | 124 => {
            // A negative height: the rows run from the top
            let h = le32(data, 22)? as u32 as i32;
            (le32(data, 18)?, h.unsigned_abs() as usize)
        }
        _ => return None,
    };
    Some(Header {
        format: "bmp",
        width,
        height,
        frames: 1,
        orientation: 1,
    })
}
