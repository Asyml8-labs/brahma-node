// SPDX-License-Identifier: AGPL-3.0-only
//! The largest picture on a page: in a scanned document, the page itself.
//!
//! JPEGs go through the reader for picture files, fax pages (CCITT Group 4) and CMYK JPEGs through
//! the TIFF reader, and plain samples are turned into RGB here, a row at a time: a page scanned at
//! 600 dots an inch is 35 megapixels, and it is scaled down before it is ever held as RGB.

use std::borrow::Cow;
use std::collections::HashSet;

use brahma_engine::image::resize_bicubic;
use lopdf::{Dictionary, Document, Object, Stream};

use super::lexer::{Lexer, Token};
use super::{find, get, Limits, Work, MAX_FORMS};
use crate::Rgb;

/// Pictures looked at on one page.
const MAX_PICTURES: usize = 1000;
/// Pictures tried, largest first, until one can be read.
const MAX_TRIES: usize = 4;
/// Unpacked samples of one picture.
const MAX_SAMPLES: usize = 256 << 20;

struct Found<'a> {
    width: usize,
    height: usize,
    stream: Cow<'a, Stream>,
    /// Where a colour space with a name of its own is looked up.
    resources: Option<&'a Dictionary>,
}

pub fn largest(
    doc: &Document,
    resources: Option<&Dictionary>,
    content: &[u8],
    limits: &Limits,
    work: &mut Work,
) -> Option<Rgb> {
    let mut found = Vec::new();
    collect(doc, resources, &mut found);
    inline(doc, resources, content, &mut found);
    found.retain(|f| {
        let pixels = f.width.checked_mul(f.height);
        pixels.is_some_and(|n| n > 0 && n <= limits.max_pixels)
            && f.stream.content.len() <= limits.max_image_bytes
    });
    // Of two the same size, one is often the other's mask, and that is the smaller file.
    found.sort_by_key(|f| std::cmp::Reverse((f.width * f.height, f.stream.content.len())));
    let mut tried = found.iter().take(MAX_TRIES);
    tried.find_map(|f| decode(doc, f, limits, work))
}

fn size(doc: &Document, dict: &Dictionary) -> Option<(usize, usize)> {
    let side = |key: &[u8]| usize::try_from(get(doc, dict, key)?.as_i64().ok()?).ok();
    Some((side(b"Width")?, side(b"Height")?))
}

/// The pictures in the resources of a page and of the forms it draws.
fn collect<'a>(doc: &'a Document, page: Option<&'a Dictionary>, found: &mut Vec<Found<'a>>) {
    let mut seen: HashSet<*const Dictionary> = HashSet::new();
    let mut stack = Vec::from_iter(page.map(|page| (page, 0)));
    while let Some((resources, depth)) = stack.pop() {
        let Some(objects) = find(doc, resources, b"XObject").filter(|_| depth < MAX_FORMS) else {
            continue;
        };
        for (_, object) in objects.iter() {
            let Ok((_, Object::Stream(stream))) = doc.dereference(object) else {
                continue;
            };
            if found.len() >= MAX_PICTURES || !seen.insert(&stream.dict) {
                continue;
            }
            match get(doc, &stream.dict, b"Subtype").and_then(|s| s.as_name().ok()) {
                Some(b"Form") => {
                    let own = find(doc, &stream.dict, b"Resources");
                    stack.extend(own.map(|own| (own, depth + 1)));
                }
                Some(b"Image") => {
                    found.extend(size(doc, &stream.dict).map(|(width, height)| Found {
                        width,
                        height,
                        stream: Cow::Borrowed(stream),
                        resources: Some(resources),
                    }))
                }
                _ => {}
            }
        }
    }
}

/// The pictures written straight into the page's instructions.
fn inline<'a>(
    doc: &Document,
    resources: Option<&'a Dictionary>,
    content: &[u8],
    found: &mut Vec<Found<'a>>,
) {
    let mut lexer = Lexer::new(content);
    while let Some(token) = lexer.next() {
        if token != Token::Word(b"BI") {
            continue;
        }
        let Some((dict, data)) = lexer.inline_image().filter(|_| found.len() < MAX_PICTURES) else {
            return;
        };
        if let Some((width, height)) = size(doc, &dict) {
            found.push(Found {
                width,
                height,
                stream: Cow::Owned(Stream::new(dict, data.to_vec())),
                resources,
            });
        }
    }
}

enum Colour {
    /// 0 is black.
    Grey,
    /// Ink: 0 is white.
    Ink,
    Rgb,
    Cmyk,
    Lab,
    /// Colours by number.
    Palette(Vec<[u8; 3]>),
}

impl Colour {
    fn channels(&self) -> usize {
        match self {
            Colour::Grey | Colour::Ink | Colour::Palette(_) => 1,
            Colour::Rgb | Colour::Lab => 3,
            Colour::Cmyk => 4,
        }
    }

    /// The colour of one pixel, from samples scaled to 0..=255 (a palette's stay as they are).
    fn rgb(&self, s: &[u8]) -> [u8; 3] {
        match self {
            Colour::Grey => [s[0]; 3],
            Colour::Ink => [255 - s[0]; 3],
            Colour::Rgb => [s[0], s[1], s[2]],
            Colour::Cmyk => {
                let paper = 255 - u32::from(s[3]);
                [s[0], s[1], s[2]].map(|ink| ((255 - u32::from(ink)) * paper / 255) as u8)
            }
            // Lightness is all that reading needs.
            Colour::Lab => [s[0]; 3],
            Colour::Palette(colours) => {
                let last = colours.last().copied().unwrap_or_default();
                colours.get(usize::from(s[0])).copied().unwrap_or(last)
            }
        }
    }
}

fn colour(
    doc: &Document,
    space: &Object,
    resources: Option<&Dictionary>,
    work: &mut Work,
) -> Option<Colour> {
    if let Ok(name) = space.as_name() {
        return Some(match name {
            b"DeviceGray" | b"CalGray" => Colour::Grey,
            b"DeviceRGB" | b"CalRGB" => Colour::Rgb,
            b"DeviceCMYK" => Colour::Cmyk,
            _ => {
                let named = find(doc, resources?, b"ColorSpace")?;
                let space = get(doc, named, name)?;
                // `None`: a name for a name cannot lead back here.
                return colour(doc, space, None, work);
            }
        });
    }
    let list = space.as_array().ok()?;
    let item = |i: usize| Some(doc.dereference(list.get(i)?).ok()?.1);
    Some(match item(0)?.as_name().ok()? {
        b"DeviceGray" | b"CalGray" => Colour::Grey,
        b"DeviceRGB" | b"CalRGB" => Colour::Rgb,
        b"DeviceCMYK" => Colour::Cmyk,
        b"Lab" => Colour::Lab,
        b"ICCBased" => match get(doc, &item(1)?.as_stream().ok()?.dict, b"N")?
            .as_i64()
            .ok()?
        {
            1 => Colour::Grey,
            3 => Colour::Rgb,
            4 => Colour::Cmyk,
            _ => return None,
        },
        b"Separation" => Colour::Ink,
        b"DeviceN" => match item(1)?.as_array().ok()?.len() {
            1 => Colour::Ink,
            4 => Colour::Cmyk,
            _ => return None,
        },
        b"Indexed" => {
            let base = item(1)?;
            let indexed = |a: &Vec<Object>| {
                a.first().and_then(|n| n.as_name().ok()) == Some(b"Indexed".as_slice())
            };
            if base.as_array().is_ok_and(indexed) {
                return None;
            }
            let base = colour(doc, base, resources, work)?;
            let table = match item(3)? {
                Object::String(table, _) => table.clone(),
                Object::Stream(table) => work.unpack(table, 1 << 16)?,
                _ => return None,
            };
            let colours = table.chunks_exact(base.channels()).take(256);
            Colour::Palette(colours.map(|c| base.rgb(c)).collect())
        }
        _ => return None,
    })
}

fn decode(doc: &Document, found: &Found, limits: &Limits, work: &mut Work) -> Option<Rgb> {
    let dict = &found.stream.dict;
    let (width, height) = (found.width, found.height);
    let filters: Vec<Vec<u8>> = match get(doc, dict, b"Filter") {
        Some(Object::Name(name)) => vec![name.clone()],
        Some(Object::Array(names)) => names
            .iter()
            .filter_map(|n| Some(doc.dereference(n).ok()?.1.as_name().ok()?.to_vec()))
            .collect(),
        _ => Vec::new(),
    };
    let params: Vec<Object> = match get(doc, dict, b"DecodeParms") {
        Some(Object::Array(list)) => {
            let list = list.iter().filter_map(|p| doc.dereference(p).ok());
            list.map(|p| p.1.clone()).collect()
        }
        Some(one) => vec![one.clone()],
        None => Vec::new(),
    };
    // A picture format can only come last; lopdf undoes what is wrapped around it.
    let coded = filters.last().map(Vec::as_slice);
    let coded = coded.filter(|f| matches!(*f, b"DCTDecode" | b"DCT" | b"CCITTFaxDecode" | b"CCF"));
    let plain = filters.len() - usize::from(coded.is_some());
    let mut stream = Stream::new(Dictionary::new(), found.stream.content.clone());
    if plain > 0 {
        let names = filters[..plain].iter().map(|f| Object::Name(f.clone()));
        stream.dict.set("Filter", names.collect::<Vec<_>>());
        stream.dict.set(
            "DecodeParms",
            params.iter().take(plain).cloned().collect::<Vec<_>>(),
        );
    }
    // /Decode [1 0]: the samples are the other way round.
    let inverted = super::numbers::<2>(doc, dict, b"Decode").is_some_and(|[a, b]| a > b);
    if matches!(coded, Some(b"DCTDecode" | b"DCT")) {
        let data = work.unpack(&stream, limits.max_image_bytes)?;
        if let (Some((width, height)), false) = (cmyk_jpeg(&data), inverted) {
            return cmyk(&data, width, height, limits);
        }
        let (rgb, _) = crate::image::open(&data, limits.max_pixels, limits.side).ok()?;
        return Some(rgb);
    }

    let mask = matches!(get(doc, dict, b"ImageMask"), Some(Object::Boolean(true)));
    let colour = match get(doc, dict, b"ColorSpace") {
        Some(space) if !mask => colour(doc, space, found.resources, work)?,
        _ => Colour::Grey,
    };
    let bits = get(doc, dict, b"BitsPerComponent").and_then(|b| b.as_i64().ok());
    let bits = match bits {
        _ if mask || coded.is_some() => 1,
        Some(bits @ (1 | 2 | 4 | 8 | 16)) => bits as usize,
        None => 8,
        Some(_) => return None,
    };
    let row = (width * colour.channels() * bits).div_ceil(8);
    let expected = row.checked_mul(height).filter(|&n| n <= MAX_SAMPLES)?;
    let data = if coded.is_some() {
        let data = work.unpack(&stream, limits.max_image_bytes)?;
        let params = params.get(plain).and_then(|p| p.as_dict().ok());
        fax(doc, &data, params, width, height)?
    } else {
        // Some files pad the end; a few spare bytes are not a bomb.
        work.unpack(&stream, expected + 4096)?
    };
    let samples = Samples {
        data: &data,
        row,
        bits,
        inverted,
    };
    shrink(&samples, &colour, width, height, limits.side)
}

struct Samples<'a> {
    data: &'a [u8],
    /// Bytes in a row.
    row: usize,
    bits: usize,
    inverted: bool,
}

impl Samples<'_> {
    /// Sample `x` of a row, scaled to 0..=255 unless it is a colour's number.
    fn at(&self, row: &[u8], x: usize, number: bool) -> u8 {
        let max = (1u32 << self.bits.min(8)) - 1;
        let value = match self.bits {
            8 => u32::from(row[x]),
            16 => u32::from(row[2 * x]),
            bits => {
                let shift = 8 - bits - x * bits % 8;
                u32::from(row[x * bits / 8]) >> shift & max
            }
        };
        let value = if self.inverted { max - value } else { value };
        (if number { value } else { value * 255 / max }) as u8
    }
}

/// Averages whole blocks of pixels while reading, down to at most twice `side`, then scales the
/// rest of the way. Rows missing from a cut-off file are white.
fn shrink(
    samples: &Samples,
    colour: &Colour,
    width: usize,
    height: usize,
    side: usize,
) -> Option<Rgb> {
    let block = (width.max(height) / (2 * side.max(1))).max(1);
    let (columns, rows) = (width.div_ceil(block), height.div_ceil(block));
    let channels = colour.channels();
    let number = matches!(colour, Colour::Palette(_));
    let mut out = Vec::with_capacity(columns * rows * 3);
    let mut lines = samples.data.chunks_exact(samples.row);
    lines.len().checked_sub(1)?;
    let mut sums = vec![[0u32; 3]; columns];
    let mut pixel = [0u8; 4];
    for top in (0..height).step_by(block) {
        sums.fill([0; 3]);
        let tall = block.min(height - top);
        for _ in 0..tall {
            let line = lines.next();
            for x in 0..width {
                let rgb = match line {
                    Some(line) => {
                        for (c, slot) in pixel[..channels].iter_mut().enumerate() {
                            *slot = samples.at(line, x * channels + c, number);
                        }
                        colour.rgb(&pixel)
                    }
                    None => [255; 3],
                };
                for (sum, value) in sums[x / block].iter_mut().zip(rgb) {
                    *sum += u32::from(value);
                }
            }
        }
        for (i, sum) in sums.iter().enumerate() {
            let count = (tall * block.min(width - i * block)) as u32;
            out.extend(sum.map(|s| ((s + count / 2) / count) as u8));
        }
    }
    let (wide, high) = fit(width, height, side.max(1));
    let picture = Rgb::new(columns, rows, out).ok()?;
    if (wide, high) == (columns, rows) {
        return Some(picture);
    }
    Some(resize_bicubic(&picture, wide, high))
}

/// The size with the same shape that fits in `side` x `side`; never larger than it was.
fn fit(width: usize, height: usize, side: usize) -> (usize, usize) {
    let long = width.max(height);
    if long <= side {
        return (width, height);
    }
    let scale = |n: usize| ((n * side + long / 2) / long).max(1);
    (scale(width), scale(height))
}

/// `data` as the only strip of a TIFF file with these tags besides the ones every file needs.
fn tiff(data: &[u8], width: usize, height: usize, tags: [(u16, Vec<u16>); 4]) -> Vec<u8> {
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    let strip = [
        (256, width),      // ImageWidth
        (257, height),     // ImageLength
        (273, 8),          // StripOffsets: right after the header
        (278, height),     // RowsPerStrip
        (279, data.len()), // StripByteCounts
    ];
    let mut entries: Vec<(u16, u16, Vec<u8>, usize)> = Vec::new();
    for (tag, value) in strip {
        entries.push((tag, LONG, (value as u32).to_le_bytes().to_vec(), 1));
    }
    for (tag, values) in tags {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((tag, SHORT, bytes, values.len()));
    }
    entries.sort_by_key(|e| e.0);

    let directory = 8 + data.len();
    let mut out = b"II*\0".to_vec();
    out.extend((directory as u32).to_le_bytes());
    out.extend(data);
    out.extend((entries.len() as u16).to_le_bytes());
    // Values longer than four bytes follow the directory.
    let mut far = Vec::new();
    let after = directory + 2 + 12 * entries.len() + 4;
    for (tag, kind, mut value, count) in entries {
        out.extend(tag.to_le_bytes());
        out.extend(kind.to_le_bytes());
        out.extend((count as u32).to_le_bytes());
        if value.len() > 4 {
            let at = after + far.len();
            far.append(&mut value);
            value.extend((at as u32).to_le_bytes());
        }
        value.resize(4, 0);
        out.extend(value);
    }
    out.extend([0; 4]);
    out.extend(far);
    out
}

/// The size of a JPEG that holds plain CMYK marked as Adobe's; `None` for any other.
fn cmyk_jpeg(data: &[u8]) -> Option<(usize, usize)> {
    let mut adobe = false;
    let mut at = 2;
    loop {
        let &[0xff, marker, high, low, ..] = data.get(at..)? else {
            return None;
        };
        let part = data.get(at + 4..at + 2 + usize::from(u16::from_be_bytes([high, low])))?;
        match (marker, part) {
            (0xee, [b'A', b'd', b'o', b'b', b'e', _, _, _, _, _, _, transform]) => {
                adobe = *transform == 0;
            }
            // Start of frame: bits, height, width, channels.
            (0xc0..=0xc2, [8, h1, h2, w1, w2, 4, ..]) if adobe => {
                let side = |a: &u8, b: &u8| usize::from(u16::from_be_bytes([*a, *b]));
                return Some((side(w1, w2), side(h1, h2)));
            }
            (0xc0..=0xc2 | 0xda, _) => return None,
            _ => {}
        }
        at += 4 + part.len();
    }
}

/// A CMYK JPEG as a PDF means it. As a file of its own an Adobe one counts ink from full to
/// none, and the picture reader turns it round; in a PDF it does so only if `/Decode` says it.
/// Inside a TIFF file nothing is turned round either.
fn cmyk(data: &[u8], width: usize, height: usize, limits: &Limits) -> Option<Rgb> {
    width
        .checked_mul(height)
        .filter(|&n| n > 0 && n <= limits.max_pixels)?;
    let tags = [
        (258, vec![8; 4]), // BitsPerSample
        (259, vec![7]),    // Compression: JPEG
        (262, vec![5]),    // PhotometricInterpretation: CMYK
        (277, vec![4]),    // SamplesPerPixel
    ];
    let tiff = tiff(data, width, height, tags);
    let picture = image::load_from_memory_with_format(&tiff, image::ImageFormat::Tiff).ok()?;
    let samples = Samples {
        data: &picture.into_rgb8().into_raw(),
        row: 3 * width,
        bits: 8,
        inverted: false,
    };
    shrink(&samples, &Colour::Rgb, width, height, limits.side)
}

/// A CCITT Group 4 page as one bit a pixel, 0 for black, unless the file says otherwise. The
/// decoder is the one for TIFF files, so the data gets a TIFF header.
fn fax(
    doc: &Document,
    data: &[u8],
    params: Option<&Dictionary>,
    width: usize,
    height: usize,
) -> Option<Vec<u8>> {
    let param = |key: &[u8]| get(doc, params?, key);
    let number = |key: &[u8]| param(key).and_then(|o| o.as_i64().ok());
    let flag = |key: &[u8]| matches!(param(key), Some(Object::Boolean(true)));
    let columns = usize::try_from(number(b"Columns").unwrap_or(1728)).ok()?;
    if number(b"K").unwrap_or(0) >= 0 || flag(b"EncodedByteAlign") || columns != width {
        return None;
    }
    let tags = [
        (258, vec![1]), // BitsPerSample
        (259, vec![4]), // Compression: Group 4
        (262, vec![0]), // PhotometricInterpretation: 0 is white
        (277, vec![1]), // SamplesPerPixel
    ];
    let tiff = tiff(data, width, height, tags);
    let page = image::load_from_memory_with_format(&tiff, image::ImageFormat::Tiff).ok()?;
    let page = page.into_luma8();
    let black_is_1 = flag(b"BlackIs1");
    let mut out = Vec::with_capacity(width.div_ceil(8) * height);
    for row in page.as_raw().chunks_exact(width) {
        out.extend(row.chunks(8).map(|eight| {
            let bits = eight.iter().enumerate();
            bits.fold(0u8, |byte, (i, &grey)| {
                byte | u8::from((grey < 128) == black_is_1) << (7 - i)
            })
        }));
    }
    Some(out)
}
