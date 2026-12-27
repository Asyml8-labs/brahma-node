// SPDX-License-Identifier: AGPL-3.0-only
//! CMaps: the tables inside a PDF from character codes to Unicode text (`/ToUnicode`) and from
//! the bytes of a string to glyph numbers (`/Encoding` of a composite font).
//!
//! Ranges are kept as ranges. Written out, one line of a small file (`<0000> <FFFF> <0000>`)
//! would be 65,536 entries.

use super::lexer::{Lexer, Token};

#[derive(Debug, Clone, PartialEq)]
enum Target {
    /// Text of the first code; the last character counts up through the range.
    Text(Box<str>),
    /// Glyph number of the first code.
    Cid(u32),
}

#[derive(Debug, Clone)]
struct Range {
    low: u32,
    high: u32,
    target: Target,
}

#[derive(Debug, Clone, Default)]
pub struct CMap {
    ranges: Vec<Range>,
    /// (bytes in the code, lowest, highest).
    spaces: Vec<(usize, u32, u32)>,
}

/// Ranges looked back over when some overlap.
const OVERLAP: usize = 8;

fn code(bytes: &[u8]) -> u32 {
    bytes
        .iter()
        .take(4)
        .fold(0, |code, &b| code << 8 | u32::from(b))
}

/// The target of a ToUnicode entry: UTF-16BE, or one byte in files that got it wrong.
fn text(bytes: &[u8]) -> Box<str> {
    if let [one] = bytes {
        return char::from(*one).to_string().into();
    }
    let units = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]));
    char::decode_utf16(units)
        .filter_map(|c| c.ok())
        .collect::<String>()
        .into()
}

impl CMap {
    pub fn parse(data: &[u8]) -> CMap {
        let mut map = CMap::default();
        let mut args: Vec<Token> = Vec::new();
        for token in Lexer::new(data) {
            let Token::Word(word) = token else {
                args.push(token);
                continue;
            };
            match word {
                b"endcodespacerange" => {
                    for pair in args.chunks_exact(2) {
                        if let [Token::Str(low), Token::Str(high)] = pair {
                            if (1..=4).contains(&low.len()) {
                                map.spaces.push((low.len(), code(low), code(high)));
                            }
                        }
                    }
                }
                b"endbfchar" => {
                    for pair in args.chunks_exact(2) {
                        if let [Token::Str(from), Token::Str(to)] = pair {
                            map.add(code(from), code(from), Target::Text(text(to)));
                        }
                    }
                }
                b"endbfrange" => map.bfrange(&args),
                b"endcidchar" => {
                    for pair in args.chunks_exact(2) {
                        if let [Token::Str(from), Token::Num(cid)] = pair {
                            map.add(code(from), code(from), Target::Cid(*cid as u32));
                        }
                    }
                }
                b"endcidrange" => {
                    for three in args.chunks_exact(3) {
                        if let [Token::Str(low), Token::Str(high), Token::Num(cid)] = three {
                            map.add(code(low), code(high), Target::Cid(*cid as u32));
                        }
                    }
                }
                _ => {}
            }
            args.clear();
        }
        // Stable, so of two entries for one code the later one is still found first.
        map.ranges.sort_by_key(|r| r.low);
        map
    }

    fn add(&mut self, low: u32, high: u32, target: Target) {
        self.ranges.push(Range { low, high, target });
    }

    fn bfrange(&mut self, args: &[Token]) {
        let mut args = args.iter();
        while let (Some(Token::Str(low)), Some(Token::Str(high))) = (args.next(), args.next()) {
            let (low, high) = (code(low), code(high));
            match args.next() {
                Some(Token::Str(to)) => self.add(low, high, Target::Text(text(to))),
                Some(Token::Mark("[")) => {
                    for (i, to) in args.by_ref().enumerate() {
                        let Token::Str(to) = to else { break };
                        let at = low.saturating_add(i as u32);
                        if at <= high {
                            self.add(at, at, Target::Text(text(to)));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn find(&self, code: u32) -> Option<&Range> {
        let end = self.ranges.partition_point(|r| r.low <= code);
        let near = self.ranges[..end].iter().rev().take(OVERLAP);
        near.into_iter().find(|r| r.high >= code)
    }

    /// Appends the text of `code`; false when the map has none.
    pub fn push_text(&self, code: u32, out: &mut String) -> bool {
        let Some(range) = self.find(code) else {
            return false;
        };
        let Target::Text(text) = &range.target else {
            return false;
        };
        let mut chars = text.chars();
        let Some(last) = chars.next_back() else {
            return false;
        };
        out.push_str(chars.as_str());
        let last = u32::from(last).checked_add(code - range.low);
        out.extend(last.and_then(char::from_u32));
        true
    }

    pub fn cid(&self, code: u32) -> Option<u32> {
        let range = self.find(code)?;
        match range.target {
            Target::Cid(first) => first.checked_add(code - range.low),
            Target::Text(_) => None,
        }
    }

    /// Splits the next code off a string: its value and its length in bytes. A byte no code
    /// starts with is skipped with the shortest length the map has.
    pub fn next_code(&self, bytes: &[u8]) -> (u32, usize) {
        let mut shortest = bytes.len().min(4);
        for len in 1..=bytes.len().min(4) {
            let value = code(&bytes[..len]);
            for &(n, low, high) in self.spaces.iter().take(64) {
                shortest = shortest.min(n);
                // Each byte lies between the same byte of the two ends.
                let inside = (0..n).all(|i| {
                    let byte = |v: u32| v >> (8 * i) & 0xff;
                    (byte(low)..=byte(high)).contains(&byte(value))
                });
                if n == len && inside {
                    return (value, len);
                }
            }
        }
        if self.spaces.is_empty() {
            shortest = bytes.len().min(2);
        }
        (code(&bytes[..shortest]), shortest.max(1))
    }

    /// Bytes this map holds, for the font cache.
    pub fn size(&self) -> usize {
        self.ranges.len() * std::mem::size_of::<Range>()
    }

    pub fn has_text(&self) -> bool {
        self.ranges
            .iter()
            .any(|r| matches!(&r.target, Target::Text(t) if !t.is_empty()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(map: &CMap, code: u32) -> Option<String> {
        let mut out = String::new();
        map.push_text(code, &mut out).then_some(out)
    }

    #[test]
    fn to_unicode_entries() {
        let map = CMap::parse(
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange
              2 beginbfchar <0003> <0020> <0010> <00660069> endbfchar
              3 beginbfrange <0020> <0022> <0041> <0030><0031>[<4E2D> <D83DDE00>]
              <0040> <0040> <61> endbfrange",
        );
        assert_eq!(read(&map, 3).as_deref(), Some(" "));
        assert_eq!(read(&map, 0x10).as_deref(), Some("fi"));
        assert_eq!(read(&map, 0x22).as_deref(), Some("C"));
        assert_eq!(read(&map, 0x30).as_deref(), Some("\u{4e2d}"));
        assert_eq!(read(&map, 0x31).as_deref(), Some("\u{1f600}"));
        assert_eq!(read(&map, 0x40).as_deref(), Some("a"));
        assert_eq!(read(&map, 0x23), None);
        assert_eq!(map.next_code(&[0, 3, 0]), (3, 2));
    }

    #[test]
    fn a_whole_plane_is_one_entry() {
        let map = CMap::parse(b"beginbfrange <0000> <FFFF> <0000> endbfrange");
        assert_eq!(map.ranges.len(), 1);
        assert_eq!(read(&map, 0x4e2d).as_deref(), Some("\u{4e2d}"));
        // Counting into the surrogates gives nothing, not a wrong character.
        assert_eq!(read(&map, 0xd800).as_deref(), Some(""));
    }

    #[test]
    fn codes_of_one_and_two_bytes() {
        let map = CMap::parse(
            b"begincodespacerange <00> <80> <8140> <9FFC> endcodespacerange
              begincidrange <20> <7e> 1 <8140> <817e> 633 endcidrange",
        );
        assert_eq!(map.next_code(b"A\x81\x41"), (0x41, 1));
        assert_eq!(map.next_code(b"\x81\x41A"), (0x8141, 2));
        assert_eq!(map.next_code(b"\xff"), (0xff, 1));
        assert_eq!(map.cid(0x21), Some(2));
        assert_eq!(map.cid(0x8141), Some(634));
        assert!(!map.has_text());
    }
}
