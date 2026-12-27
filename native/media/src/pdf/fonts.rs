// SPDX-License-Identifier: AGPL-3.0-only
//! From the bytes a content stream shows to characters and how far each one moves the pen.

use std::collections::HashMap;

use encoding_rs::{BIG5, EUC_JP, EUC_KR, GBK, SHIFT_JIS};
use lopdf::{dictionary, Dictionary, Document, Encoding, Object, Stream};

use super::builtin::{builtin_width, DINGBATS, SYMBOL};
use super::cff::{self, Name};
use super::cmap::CMap;
use super::lexer::{Lexer, Token};
use super::{find, get, Work};

/// Unpacked size of one ToUnicode table or encoding.
const MAX_CMAP: usize = 4 << 20;
/// Unpacked size of one embedded font.
const MAX_FONT: usize = 16 << 20;
/// Entries read of a `/Differences` array: 256 codes, each with its number, and some repeats.
const MAX_DIFFERENCES: usize = 4096;
/// Characters listed from an embedded font's own table.
const MAX_GLYPHS: usize = 100_000;

/// How a string splits into character codes.
#[derive(Debug)]
enum Codes {
    One,
    Two,
    /// UTF-16BE, as in the encodings named UniGB-UTF16-H, UniJIS-UCS2-H and so on.
    Utf16,
    /// The older East Asian encodings, where some bytes stand alone and others start a pair.
    Legacy(&'static encoding_rs::Encoding),
    /// JIS X 0208 without the high bits that EUC-JP adds.
    Jis,
    Map(CMap),
}

#[derive(Debug)]
pub struct Font {
    codes: Codes,
    to_unicode: Option<CMap>,
    /// Characters of a one-byte font's codes, from its encoding.
    encoding: Vec<Box<str>>,
    /// Characters by glyph number, from the embedded font.
    glyphs: HashMap<u32, char>,
    /// (first code or glyph number, last, width in text space at size 1), sorted.
    widths: Vec<(u32, u32, f64)>,
    default_width: f64,
    /// Width of a space.
    pub space: f64,
    /// Written top to bottom.
    pub vertical: bool,
}

/// One character code of a string.
pub struct Glyph {
    pub width: f64,
    /// Word spacing applies: the one-byte code 32.
    pub word_space: bool,
    pub len: usize,
}

fn name<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> &'a [u8] {
    get(doc, dict, key)
        .and_then(|o| o.as_name().ok())
        .unwrap_or_default()
}

fn stream<'a>(doc: &'a Document, dict: &'a Dictionary, key: &[u8]) -> Option<&'a Stream> {
    get(doc, dict, key)?.as_stream().ok()
}

/// The 256 characters of one of the encodings the PDF standard names.
fn named_encoding(name: &[u8]) -> Vec<Box<str>> {
    let doc = Document::new();
    let font = dictionary! { "Type" => "Font", "Encoding" => Object::Name(name.to_vec()) };
    let encoding = font.get_font_encoding(&doc);
    (0..=255u8)
        .map(|code| {
            let text = encoding.as_ref().map(|e| e.bytes_to_string(&[code]));
            text.ok().and_then(|t| t.ok()).unwrap_or_default().into()
        })
        .collect()
}

/// The encoding of Symbol or ZapfDingbats from its characters.
fn own_encoding(chars: &str) -> Vec<Box<str>> {
    let blank = std::iter::repeat(' ').take(32);
    let all = blank.chain(chars.chars());
    all.map(|c| c.to_string().into()).collect()
}

/// The character of a glyph name in the Adobe Glyph List. lopdf has the list, but only reaches
/// it through a font's `/Differences`.
fn listed_glyph(name: &[u8]) -> Option<char> {
    let doc = Document::new();
    let differences = vec![Object::Integer(0), Object::Name(name.to_vec())];
    let font = dictionary! {
        "Type" => "Font",
        "Encoding" => dictionary! { "Differences" => differences },
    };
    match font.get_font_encoding(&doc) {
        Ok(Encoding::Differences(d)) => {
            let unit = d.map.get(&0)?.utf16_code_unit();
            char::from_u32(u32::from(unit))
        }
        _ => None,
    }
}

/// The text of a glyph name: listed (`eacute`), spelled out (`uni20AC`, `u1F600`), or made of
/// those (`f_i`), without the variant after a dot (`one.oldstyle`).
fn glyph_text(name: &[u8]) -> Option<String> {
    let name = std::str::from_utf8(name).ok()?;
    let stem = match name.split_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem,
        Some(_) => return None,
        None => name,
    };
    let hex = |s: &str| u32::from_str_radix(s, 16).ok().and_then(char::from_u32);
    let mut out = String::new();
    for part in stem.split('_') {
        if let Some(c) = listed_glyph(part.as_bytes()) {
            out.push(c);
        } else if let Some(digits) = part.strip_prefix("uni").filter(|d| d.len() % 4 == 0) {
            for unit in digits.as_bytes().chunks(4) {
                out.push(hex(std::str::from_utf8(unit).ok()?)?);
            }
        } else {
            let digits = part.strip_prefix('u')?;
            out.push(hex(digits).filter(|_| (4..=6).contains(&digits.len()))?);
        }
    }
    (!out.is_empty()).then_some(out)
}

/// The encoding behind a predefined CMap's name, such as 90ms-RKSJ-H or GBK-EUC-V.
fn legacy(cmap: &str) -> &'static encoding_rs::Encoding {
    if cmap.contains("RKSJ") {
        SHIFT_JIS
    } else if cmap.contains("B5") {
        BIG5
    } else if cmap.starts_with("KSC") {
        EUC_KR
    } else if cmap.starts_with("EUC") {
        EUC_JP
    } else {
        GBK
    }
}

fn push_legacy(encoding: &'static encoding_rs::Encoding, code: u32, out: &mut String) {
    let [.., high, low] = code.to_be_bytes();
    let pair = [high, low];
    let bytes = if high == 0 { &pair[1..] } else { &pair[..] };
    if let Some(text) = encoding.decode_without_bom_handling_and_without_replacement(bytes) {
        out.push_str(&text);
    }
}

impl Font {
    pub fn read(doc: &Document, dict: &Dictionary, work: &mut Work) -> Font {
        let to_unicode = stream(doc, dict, b"ToUnicode")
            .and_then(|s| work.unpack(s, MAX_CMAP))
            .map(|data| CMap::parse(&data))
            .filter(CMap::has_text);
        if name(doc, dict, b"Subtype") == b"Type0" {
            Font::composite(doc, dict, to_unicode, work)
        } else {
            Font::simple(doc, dict, to_unicode, work)
        }
    }

    fn simple(
        doc: &Document,
        dict: &Dictionary,
        to_unicode: Option<CMap>,
        work: &mut Work,
    ) -> Font {
        let base = String::from_utf8_lossy(name(doc, dict, b"BaseFont")).into_owned();
        let descriptor = find(doc, dict, b"FontDescriptor");
        let encoding = simple_encoding(doc, dict, &base, descriptor, work);

        // Type 3 fonts measure in their own units, the others in thousandths.
        let scale = get(doc, dict, b"FontMatrix")
            .filter(|_| name(doc, dict, b"Subtype") == b"Type3")
            .and_then(|m| m.as_array().ok()?.first()?.as_float_f64().ok())
            .map_or(0.001, f64::abs);
        let first = get(doc, dict, b"FirstChar").and_then(|o| o.as_i64().ok());
        let first = first.unwrap_or(0).clamp(0, 255) as u32;
        let widths: Vec<_> = match get(doc, dict, b"Widths").and_then(|o| o.as_array().ok()) {
            Some(list) => (first..=255)
                .zip(list)
                .map(|(code, w)| {
                    let w = doc
                        .dereference(w)
                        .ok()
                        .and_then(|w| w.1.as_float_f64().ok());
                    (code, code, w.unwrap_or(0.0) * scale)
                })
                .collect(),
            None => (0..=255u8)
                .map(|code| {
                    let w = f64::from(builtin_width(&base, code)) / 1000.0;
                    (u32::from(code), u32::from(code), w)
                })
                .collect(),
        };
        let missing = descriptor.and_then(|d| get(doc, d, b"MissingWidth")?.as_float_f64().ok());
        let mut font = Font {
            codes: Codes::One,
            to_unicode,
            encoding,
            glyphs: HashMap::new(),
            widths,
            default_width: missing.unwrap_or(0.0) * scale,
            space: 0.25,
            vertical: false,
        };
        font.measure_space();
        font
    }

    fn composite(
        doc: &Document,
        dict: &Dictionary,
        to_unicode: Option<CMap>,
        work: &mut Work,
    ) -> Font {
        let mut encoding = String::from_utf8_lossy(name(doc, dict, b"Encoding")).into_owned();
        let mut codes = Codes::Two;
        if let Some(own) = stream(doc, dict, b"Encoding") {
            encoding = String::from_utf8_lossy(name(doc, &own.dict, b"CMapName")).into_owned();
            if let Some(data) = work.unpack(own, MAX_CMAP) {
                codes = Codes::Map(CMap::parse(&data));
            }
        } else if encoding.contains("UTF16") || encoding.contains("UCS2") {
            codes = Codes::Utf16;
        } else if matches!(&*encoding, "H" | "V") {
            codes = Codes::Jis;
        } else if !encoding.starts_with("Identity") && !encoding.is_empty() {
            codes = Codes::Legacy(legacy(&encoding));
        }
        let empty = Dictionary::new();
        let descendant = get(doc, dict, b"DescendantFonts")
            .and_then(|list| list.as_array().ok()?.first())
            .and_then(|font| doc.dereference(font).ok()?.1.as_dict().ok())
            .unwrap_or(&empty);
        let glyphs = match &to_unicode {
            Some(_) => HashMap::new(),
            None => embedded_glyphs(doc, descendant, work).unwrap_or_default(),
        };
        let default = get(doc, descendant, b"DW").and_then(|o| o.as_float_f64().ok());
        let mut font = Font {
            codes,
            to_unicode,
            encoding: Vec::new(),
            glyphs,
            widths: composite_widths(doc, descendant),
            default_width: default.unwrap_or(1000.0) / 1000.0,
            space: 0.25,
            vertical: encoding.ends_with("-V") || encoding == "V",
        };
        font.measure_space();
        font
    }

    /// Finds the space among the codes that usually hold it.
    fn measure_space(&mut self) {
        let mut text = String::new();
        for code in [32u32, 3, 1] {
            text.clear();
            self.push_text(code, &mut text);
            let width = self.width(code);
            if text == " " && width > 0.0 {
                self.space = width.min(1.0);
                return;
            }
        }
    }

    fn width(&self, cid: u32) -> f64 {
        let end = self.widths.partition_point(|w| w.0 <= cid);
        match self.widths[..end].last() {
            Some(&(_, last, width)) if cid <= last => width,
            _ => self.default_width,
        }
    }

    fn push_text(&self, code: u32, out: &mut String) {
        if self
            .to_unicode
            .as_ref()
            .is_some_and(|m| m.push_text(code, out))
        {
            return;
        }
        match self.codes {
            Codes::One => out.push_str(self.encoding.get(code as usize).map_or("", |t| t)),
            Codes::Utf16 => out.extend(char::from_u32(code)),
            Codes::Legacy(encoding) => push_legacy(encoding, code, out),
            Codes::Jis => push_legacy(EUC_JP, code | 0x8080, out),
            _ => out.extend(self.glyphs.get(&self.cid(code))),
        }
    }

    fn cid(&self, code: u32) -> u32 {
        match &self.codes {
            Codes::Map(map) => map.cid(code).unwrap_or(code),
            _ => code,
        }
    }

    /// Reads the first character of `bytes` (not empty) and appends its text to `out`.
    pub fn next(&self, bytes: &[u8], out: &mut String) -> Glyph {
        let pair = |at: usize| {
            let low = bytes.get(at + 1).copied().unwrap_or(0);
            u32::from(bytes.get(at).copied().unwrap_or(0)) << 8 | u32::from(low)
        };
        let (code, len) = match &self.codes {
            Codes::One => (u32::from(bytes[0]), 1),
            Codes::Two | Codes::Jis => (pair(0), 2),
            Codes::Utf16 => match (pair(0), pair(2)) {
                (high @ 0xd800..=0xdbff, low @ 0xdc00..=0xdfff) => {
                    (0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00), 4)
                }
                (unit, _) => (unit, 2),
            },
            Codes::Legacy(encoding) => {
                // Shift JIS has single-byte katakana between its two ranges of first bytes
                let alone = *encoding == SHIFT_JIS && (0xa0..=0xdf).contains(&bytes[0]);
                if bytes[0] <= 0x80 || alone || bytes.len() < 2 {
                    (u32::from(bytes[0]), 1)
                } else {
                    (pair(0), 2)
                }
            }
            Codes::Map(map) => map.next_code(bytes),
        };
        let len = len.min(bytes.len());
        self.push_text(code, out);
        Glyph {
            width: self.width(self.cid(code)),
            word_space: len == 1 && code == 32,
            len,
        }
    }

    /// Bytes this font holds, for the font cache.
    pub fn size(&self) -> usize {
        let map = |m: &Option<CMap>| m.as_ref().map_or(0, CMap::size);
        let own = match &self.codes {
            Codes::Map(m) => m.size(),
            _ => 0,
        };
        4096 + own + map(&self.to_unicode) + 24 * self.widths.len() + 16 * self.glyphs.len()
    }
}

fn simple_encoding(
    doc: &Document,
    dict: &Dictionary,
    base: &str,
    descriptor: Option<&Dictionary>,
    work: &mut Work,
) -> Vec<Box<str>> {
    let entry = get(doc, dict, b"Encoding");
    let details = entry.and_then(|e| e.as_dict().ok());
    let named = match details {
        Some(d) => name(doc, d, b"BaseEncoding"),
        None => entry.and_then(|e| e.as_name().ok()).unwrap_or_default(),
    };
    let known = [
        &b"WinAnsiEncoding"[..],
        b"MacRomanEncoding",
        b"MacExpertEncoding",
    ];
    let mut encoding = if known.contains(&named) {
        named_encoding(named)
    } else if let Some(own) = descriptor.and_then(|d| embedded_encoding(doc, d, work)) {
        own
    } else if base.contains("ZapfDingbats") {
        own_encoding(DINGBATS)
    } else if base.contains("Symbol") {
        own_encoding(SYMBOL)
    } else if name(doc, dict, b"Subtype") == b"TrueType" {
        named_encoding(b"WinAnsiEncoding")
    } else {
        named_encoding(b"StandardEncoding")
    };
    let differences = details
        .and_then(|d| get(doc, d, b"Differences")?.as_array().ok())
        .map_or(&[][..], |list| &list[..list.len().min(MAX_DIFFERENCES)]);
    let mut code = 0usize;
    for item in differences {
        match item {
            Object::Integer(n) => code = usize::try_from(*n).unwrap_or(256),
            Object::Name(glyph) => {
                // A name of the font's own ("g18") says nothing: better no character than the
                // one another encoding has at that code.
                if let Some(slot) = encoding.get_mut(code) {
                    *slot = glyph_text(glyph).unwrap_or_default().into();
                }
                code = code.saturating_add(1);
            }
            _ => {}
        }
    }
    encoding
}

/// The encoding an embedded Type 1 font was made with; `None` if it says it is the standard one.
fn embedded_encoding(
    doc: &Document,
    descriptor: &Dictionary,
    work: &mut Work,
) -> Option<Vec<Box<str>>> {
    let mut encoding = vec![Box::from(""); 256];
    let mut found = 0;
    let mut put = |code: usize, text: Option<String>| {
        if let (Some(slot), Some(text)) = (encoding.get_mut(code), text) {
            *slot = text.into();
            found += 1;
        }
    };
    if let Some(program) = stream(doc, descriptor, b"FontFile3") {
        let standard = named_encoding(b"StandardEncoding");
        let standard: Vec<_> = standard.iter().filter(|text| !text.is_empty()).collect();
        let data = work.unpack(program, MAX_FONT)?;
        cff::encoding(&data, |code, name| {
            let text = match name {
                Name::Standard(n) => standard.get(n).map(|text| text.to_string()),
                Name::Char(c) => Some(c.to_string()),
                Name::Custom(name) => glyph_text(name),
            };
            put(code, text);
        });
    } else {
        // `dup 65 /A put` lines in the clear part of the program.
        let data = work.unpack(stream(doc, descriptor, b"FontFile")?, MAX_FONT)?;
        let clear = data.windows(5).position(|w| w == b"eexec")?;
        let mut last: [Option<Token>; 2] = [None, None];
        let mut left = MAX_DIFFERENCES;
        for token in Lexer::new(&data[..clear]) {
            if let (Token::Word(b"put"), [Some(Token::Num(code)), Some(Token::Name(name))]) =
                (&token, &last)
            {
                put(*code as usize, glyph_text(name));
                left -= 1;
                if left == 0 {
                    break;
                }
            }
            last = [last[1].take(), Some(token)];
        }
    }
    (found > 0).then_some(encoding)
}

/// The `/W` array: `first [w w w]` and `first last w`, in any order.
fn composite_widths(doc: &Document, font: &Dictionary) -> Vec<(u32, u32, f64)> {
    let mut widths = Vec::new();
    let list = get(doc, font, b"W").and_then(|w| w.as_array().ok());
    let mut items = list.into_iter().flatten().filter_map(|item| {
        let item = doc.dereference(item).ok()?;
        Some(item.1)
    });
    let number = |o: &Object| o.as_float_f64().ok();
    while let (Some(first), Some(next)) = (items.next(), items.next()) {
        let Some(first) = number(first) else { break };
        let first = first as u32;
        if let Ok(list) = next.as_array() {
            for (code, width) in (first..=0xffff).zip(list) {
                widths.push((code, code, number(width).unwrap_or(0.0) / 1000.0));
            }
        } else if let (Some(last), Some(width)) = (number(next), items.next().and_then(number)) {
            widths.push((first, last as u32, width / 1000.0));
        }
    }
    widths.sort_by_key(|w| w.0);
    widths
}

/// Characters by glyph number from the `cmap` table of an embedded TrueType font, for a font
/// that comes without a ToUnicode table.
fn embedded_glyphs(
    doc: &Document,
    font: &Dictionary,
    work: &mut Work,
) -> Option<HashMap<u32, char>> {
    let program = stream(doc, find(doc, font, b"FontDescriptor")?, b"FontFile2")?;
    let data = work.unpack(program, MAX_FONT)?;
    let mut glyphs = HashMap::new();
    truetype_characters(&data, |c, glyph| {
        glyphs.entry(glyph).or_insert(c);
    })?;
    // The strings hold numbers that this second table turns into glyph numbers.
    if let Some(map) = stream(doc, font, b"CIDToGIDMap") {
        let map = work.unpack(map, 2 << 16)?;
        let pairs = map.chunks_exact(2).zip(0u32..);
        return Some(
            pairs
                .filter_map(|(gid, cid)| {
                    let gid = u32::from(u16::from_be_bytes([gid[0], gid[1]]));
                    Some((cid, *glyphs.get(&gid)?))
                })
                .collect(),
        );
    }
    Some(glyphs)
}

/// Calls `found(character, glyph number)` for the Unicode table of a TrueType font.
fn truetype_characters(data: &[u8], mut found: impl FnMut(char, u32)) -> Option<()> {
    let u16_at = |at: usize| {
        let bytes = data.get(at..at.checked_add(2)?)?;
        Some(u32::from(u16::from_be_bytes([bytes[0], bytes[1]])))
    };
    let u32_at = |at: usize| Some(u16_at(at)? << 16 | u16_at(at.checked_add(2)?)?);
    let tables = u16_at(4)? as usize;
    let entry = (0..tables)
        .map(|i| 12 + 16 * i)
        .find(|&at| data.get(at..at + 4) == Some(b"cmap"))?;
    let cmap = u32_at(entry + 8)? as usize;
    let count = u16_at(cmap + 2)? as usize;
    // The table that covers the most of Unicode: Windows full, any Unicode, Windows basic.
    let rank = |platform, encoding| match (platform, encoding) {
        (3, 10) => 3,
        (0, _) => 2,
        (3, 1) => 1,
        _ => 0,
    };
    let table = (0..count)
        .filter_map(|i| {
            let at = cmap + 4 + 8 * i;
            let table = cmap + u32_at(at + 4)? as usize;
            let known = matches!(u16_at(table)?, 4 | 12);
            let rank = rank(u16_at(at)?, u16_at(at + 2)?);
            (known && rank > 0).then_some((rank, table))
        })
        .max()?
        .1;
    let mut left = MAX_GLYPHS;
    if u16_at(table)? == 12 {
        for group in 0..u32_at(table + 12)? as usize {
            let at = table + 16 + 12 * group;
            let (first, last, glyph) = (u32_at(at)?, u32_at(at + 4)?, u32_at(at + 8)?);
            for (i, code) in (first..=last).enumerate() {
                left = left.checked_sub(1)?;
                if let Some(c) = char::from_u32(code) {
                    found(c, glyph.saturating_add(i as u32));
                }
            }
        }
        return Some(());
    }
    let double = u16_at(table + 6)? as usize;
    for segment in 0..double / 2 {
        let end_at = table + 14 + 2 * segment;
        let start_at = end_at + double + 2;
        let offset_at = start_at + 2 * double;
        let (start, end) = (u16_at(start_at)?, u16_at(end_at)?);
        let (delta, offset) = (u16_at(start_at + double)?, u16_at(offset_at)?);
        for code in start..=end.min(0xfffe) {
            left = left.checked_sub(1)?;
            let glyph = if offset == 0 {
                code + delta
            } else {
                match u16_at(offset_at + offset as usize + 2 * (code - start) as usize) {
                    Some(0) | None => continue,
                    Some(glyph) => glyph + delta,
                }
            } & 0xffff;
            if let (Some(c), 1..) = (char::from_u32(code), glyph) {
                found(c, glyph);
            }
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_names() {
        for (name, want) in [
            ("eacute", Some("é")),
            ("uni20AC", Some("€")),
            ("uni00410042", Some("AB")),
            ("u1F600", Some("\u{1f600}")),
            ("f_i", Some("fi")),
            ("one.oldstyle", Some("1")),
            ("union", Some("∪")),
            (".notdef", None),
            ("g12", None),
            ("uniD800", None),
        ] {
            assert_eq!(glyph_text(name.as_bytes()).as_deref(), want, "{name}");
        }
    }

    #[test]
    fn encodings_have_256_codes() {
        for name in [
            &b"WinAnsiEncoding"[..],
            b"MacRomanEncoding",
            b"StandardEncoding",
        ] {
            let encoding = named_encoding(name);
            assert_eq!(encoding.len(), 256);
            assert_eq!(&*encoding[65], "A");
        }
        assert_eq!(&*named_encoding(b"WinAnsiEncoding")[0x80], "€");
        assert_eq!(&*named_encoding(b"MacRomanEncoding")[0x8e], "é");
        for (chars, code, want) in [(SYMBOL, 0x61, "α"), (DINGBATS, 0x34, "✔")] {
            let encoding = own_encoding(chars);
            assert_eq!(encoding.len(), 256);
            assert_eq!(&*encoding[code], want);
        }
    }

    #[test]
    fn differences_change_single_codes() {
        let doc = Document::new();
        let differences = vec![
            1.into(),
            "f_i".into(),
            "nosuchglyph".into(),
            65.into(),
            "B".into(),
        ];
        let font = dictionary! {
            "Type" => "Font", "Subtype" => "Type1", "BaseFont" => "ABCDEF+Something",
            "Encoding" => dictionary! { "BaseEncoding" => "WinAnsiEncoding", "Differences" => differences },
            "FirstChar" => 32, "Widths" => vec![300.into(), 400.into()],
        };
        let font = Font::read(&doc, &font, &mut Work::new());
        let mut out = String::new();
        let mut widths = Vec::new();
        for byte in b"\x01A !Z" {
            widths.push(font.next(&[*byte], &mut out).width);
        }
        assert_eq!(out, "fiB !Z");
        assert_eq!(widths, [0.0, 0.0, 0.3, 0.4, 0.0]);
        assert_eq!(font.space, 0.3);
    }

    #[test]
    fn older_east_asian_encodings() {
        for (cmap, bytes, want) in [
            ("90ms-RKSJ-H", &b"A\x93\xfa\x96\x7b\xb1"[..], "A日本ｱ"),
            ("EUC-H", b"\xc6\xfc\xcb\xdc", "日本"),
            ("H", b"\x46\x7c\x4b\x5c", "日本"),
            ("GBK-EUC-H", b"\xd6\xd0\xce\xc4!", "中文!"),
            ("ETen-B5-V", b"\xa4\xa4\xa4\xe5", "中文"),
            ("KSCms-UHC-H", b"\xc7\xd1\xb1\xdb ", "한글 "),
        ] {
            let dict = dictionary! { "Subtype" => "Type0", "Encoding" => cmap };
            let font = Font::read(&Document::new(), &dict, &mut Work::new());
            let (mut text, mut at) = (String::new(), 0);
            while at < bytes.len() {
                at += font.next(&bytes[at..], &mut text).len;
            }
            assert_eq!(text, want, "{cmap}");
        }
    }

    #[test]
    fn a_hostile_font_table_ends() {
        // Format 4 with segments that all cover every code: 100,000 characters are listed, not
        // 32,767 x 65,535.
        let mut data = vec![0u8; 12];
        data[5] = 1;
        data.extend(b"cmap\0\0\0\0\0\0\0\x1c\0\0\0\0");
        data.extend([
            0, 0, 0, 1, 0, 3, 0, 1, 0, 0, 0, 12, 0, 4, 0, 0, 0, 0, 0xff, 0xfe,
        ]);
        data.extend([0u8; 6]);
        data.extend([0xff; 65534]);
        data.extend([0u8; 2 + 65534 * 3]);
        let mut calls = 0usize;
        assert!(truetype_characters(&data, |_, _| calls += 1).is_none());
        assert!(calls <= MAX_GLYPHS);
    }
}
