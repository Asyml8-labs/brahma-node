// SPDX-License-Identifier: AGPL-3.0-only
//! The built-in encoding of a compact (CFF) Type 1 font: which glyph name each code draws.
//!
//! Programs that shrink PDFs embed fonts this way and often write no encoding of their own, so
//! without it the symbols of a mathematical text read as other characters.

/// The standard names 150 to 228 as characters. Names 1 to 149 are StandardEncoding's
/// characters in order; the ones after 228 are small capitals and old-style figures.
const STANDARD_150: &str =
    "¹¬µ™Ð½±Þ¼÷¦°þ¾²®−ð×³©ÁÂÄÀÅÃÇÉÊËÈÍÎÏÌÑÓÔÖÒÕŠÚÛÜÙÝŸŽáâäàåãçéêëèíîïìñóôöòõšúûüùýÿž";
const FIRST_CUSTOM: usize = 391;

pub enum Name<'a> {
    /// The n-th character (from 0) that StandardEncoding has.
    Standard(usize),
    Char(char),
    Custom(&'a [u8]),
}

struct Cff<'a>(&'a [u8]);

impl<'a> Cff<'a> {
    /// The big-endian number of `size` bytes at `at`.
    fn number(&self, at: usize, size: usize) -> Option<usize> {
        let bytes = self.0.get(at..at.checked_add(size)?)?;
        Some(bytes.iter().fold(0, |n, &b| n << 8 | usize::from(b)))
    }

    /// Where item `i` of the list at `at` is, or the end of the list for `None`.
    fn item(&self, at: usize, i: Option<usize>) -> Option<(usize, usize)> {
        let count = self.number(at, 2)?;
        if count == 0 {
            return i.is_none().then_some((at + 2, at + 2));
        }
        let size = self.number(at + 2, 1).filter(|s| (1..=4).contains(s))?;
        let base = at + 2 + (count + 1) * size;
        let offset = |n: usize| Some(base + self.number(at + 3 + n * size, size)?);
        match i {
            Some(i) if i < count => Some((offset(i)?, offset(i + 1)?)),
            Some(_) => None,
            None => offset(count).map(|end| (end, end)),
        }
    }

    /// The whole-number operand of a one-byte operator in the font's dictionary.
    fn operand(&self, dict: (usize, usize), wanted: u8) -> Option<usize> {
        let mut data = self.0.get(dict.0..dict.1)?;
        let mut last = 0i64;
        while let [first, rest @ ..] = data {
            let byte = |i: usize| i64::from(rest.get(i).copied().unwrap_or(0));
            let used = match first {
                12 => 1, // a two-byte operator
                0..=21 if *first == wanted => return usize::try_from(last).ok(),
                0..=21 => 0,
                28 => {
                    last = byte(0) << 8 | byte(1);
                    2
                }
                29 => {
                    last = byte(0) << 24 | byte(1) << 16 | byte(2) << 8 | byte(3);
                    4
                }
                30 => rest
                    .iter()
                    .position(|b| b & 15 == 15)
                    .map_or(rest.len(), |n| n + 1),
                247..=250 => {
                    last = (i64::from(*first) - 247) * 256 + byte(0) + 108;
                    1
                }
                32..=246 => {
                    last = i64::from(*first) - 139;
                    0
                }
                _ => 1,
            };
            data = rest.get(used..)?;
        }
        None
    }
}

/// Calls `found(code, name)` for each code the font itself gives a glyph.
pub fn encoding<'a>(data: &'a [u8], mut found: impl FnMut(usize, Name<'a>)) -> Option<()> {
    let font = Cff(data);
    let names = font.number(2, 1)?;
    let dicts = font.item(names, None)?.0;
    let dict = font.item(dicts, Some(0))?;
    let strings = font.item(dicts, None)?.0;
    let encoding = font.operand(dict, 16).filter(|&at| at > 1)?;
    let charset = font.operand(dict, 15).filter(|&at| at > 2);

    // Names of glyphs 1 to 256: a one-byte font cannot reach further.
    let mut glyphs: Vec<usize> = Vec::with_capacity(256);
    match charset {
        None => glyphs.extend(1..=228),
        Some(at) => match font.number(at, 1)? {
            0 => glyphs.extend((0..256).map_while(|i| font.number(at + 1 + 2 * i, 2))),
            format @ (1 | 2) => {
                let mut at = at + 1;
                while glyphs.len() < 256 {
                    let (Some(first), Some(more)) =
                        (font.number(at, 2), font.number(at + 2, format))
                    else {
                        break;
                    };
                    glyphs.extend((first..=first + more).take(256));
                    at += 2 + format;
                }
            }
            _ => return None,
        },
    }
    let name = |sid: usize| match sid {
        0 => None,
        1..=149 => Some(Name::Standard(sid - 1)),
        150..=228 => STANDARD_150.chars().nth(sid - 150).map(Name::Char),
        229..FIRST_CUSTOM => None,
        _ => {
            let (from, to) = font.item(strings, Some(sid - FIRST_CUSTOM))?;
            data.get(from..to).map(Name::Custom)
        }
    };
    let mut put = |code: usize, sid: usize| {
        if let Some(name) = name(sid) {
            found(code, name);
        }
    };

    let format = font.number(encoding, 1)?;
    let count = font.number(encoding + 1, 1)?;
    let mut end = encoding + 2;
    let mut glyph = glyphs.iter();
    if format & 0x7f == 0 {
        for (i, &sid) in (0..count).zip(&mut glyph) {
            put(font.number(end + i, 1)?, sid);
        }
        end += count;
    } else {
        for i in 0..count {
            let first = font.number(end + 2 * i, 1)?;
            let more = font.number(end + 2 * i + 1, 1)?;
            for (code, &sid) in (first..=first + more).zip(&mut glyph) {
                put(code, sid);
            }
        }
        end += 2 * count;
    }
    // Codes that draw a glyph a second time.
    if format & 0x80 != 0 {
        for i in 0..font.number(end, 1)? {
            put(
                font.number(end + 1 + 3 * i, 1)?,
                font.number(end + 2 + 3 * i, 2)?,
            );
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A font of three glyphs, `A`, `element` and `±`, at the codes 5, 6 and 7, and `A` again at 9.
    fn font() -> Vec<u8> {
        let mut data = vec![1, 0, 4, 1];
        data.extend([0, 1, 1, 1, 2, b'F']); // names
        data.extend([0, 1, 1, 1, 5]); // one dictionary of four bytes
        data.extend([139 + 32, 15, 139 + 39, 16]); // charset at 32, encoding at 39
        data.extend([0, 1, 1, 1, 8]);
        data.extend(b"element");
        assert_eq!(data.len(), 31);
        data.push(0); // global subroutines would follow
        data.extend([0, 0, 34, 1, 135, 0, 156]); // names 34, 391 and 156
        data.extend([0x81, 1, 5, 2, 1, 9, 0, 34]);
        data
    }

    #[test]
    fn codes_of_a_small_font() {
        let data = font();
        let mut got = Vec::new();
        encoding(&data, |code, name| {
            got.push((
                code,
                match name {
                    Name::Standard(n) => format!("#{n}"),
                    Name::Char(c) => c.to_string(),
                    Name::Custom(s) => String::from_utf8_lossy(s).into_owned(),
                },
            ))
        });
        let want = [(5, "#33"), (6, "element"), (7, "±"), (9, "#33")];
        assert_eq!(got, want.map(|(code, name)| (code, name.to_string())));
        assert_eq!(STANDARD_150.chars().count(), 79);
    }

    #[test]
    fn a_damaged_font_ends() {
        let data = font();
        for i in 0..data.len() {
            encoding(&data[..i], |_, _| {});
            for value in [0, 1, 127, 255] {
                let mut damaged = data.clone();
                damaged[i] = value;
                encoding(&damaged, |_, _| {});
            }
        }
    }
}
