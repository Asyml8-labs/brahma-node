// SPDX-License-Identifier: AGPL-3.0-only
//! Splits a content stream, a CMap or a Type 1 font program into tokens: all three share PDF's
//! syntax. Damaged input gives odd tokens, never an error, and every call moves forward, so
//! reading a stream to its end takes one pass over it.

use lopdf::{Dictionary, Object};

#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Num(f64),
    Str(Vec<u8>),
    Name(Vec<u8>),
    /// `[`, `]`, `<<`, `>>`, `{` and `}`.
    Mark(&'static str),
    Word(&'a [u8]),
}

pub struct Lexer<'a> {
    data: &'a [u8],
    pos: usize,
}

fn is_space(b: u8) -> bool {
    matches!(b, 0 | b'\t' | b'\n' | 0x0c | b'\r' | b' ')
}

fn is_delimiter(b: u8) -> bool {
    matches!(
        b,
        b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
    )
}

fn hex(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

/// A number as PDF readers take it: `-.5`, `12.` and `--3` are fine; `None` for anything else.
fn number(word: &[u8]) -> Option<f64> {
    let digits = word
        .iter()
        .position(|b| !matches!(b, b'+' | b'-'))
        .unwrap_or(word.len());
    let (mut value, mut scale, mut seen) = (0f64, 0f64, false);
    for &b in &word[digits..] {
        match b {
            b'0'..=b'9' if scale == 0.0 => value = value * 10.0 + f64::from(b - b'0'),
            b'0'..=b'9' => {
                value += f64::from(b - b'0') * scale;
                scale /= 10.0;
            }
            b'.' if scale == 0.0 => {
                scale = 0.1;
                continue;
            }
            // "12-34": what some broken writers put for 12.
            b'-' if seen => break,
            _ => return None,
        }
        seen = true;
    }
    if !(seen || scale > 0.0) {
        return None;
    }
    let value = value.min(1e12);
    Some(if word[0] == b'-' { -value } else { value })
}

impl<'a> Lexer<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Lexer { data, pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    fn skip_space(&mut self) {
        while let Some(b) = self.peek() {
            if b == b'%' {
                while self.peek().is_some_and(|b| b != b'\n' && b != b'\r') {
                    self.pos += 1;
                }
            } else if is_space(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn regular(&mut self) -> &'a [u8] {
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|b| !is_space(b) && !is_delimiter(b))
        {
            self.pos += 1;
        }
        &self.data[start..self.pos]
    }

    fn name(&mut self) -> Vec<u8> {
        let raw = self.regular();
        let mut out = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            let pair = (raw[i] == b'#')
                .then(|| Some((hex(*raw.get(i + 1)?)?, hex(*raw.get(i + 2)?)?)))
                .flatten();
            match pair {
                Some((h, l)) => {
                    out.push(h << 4 | l);
                    i += 3;
                }
                None => {
                    out.push(raw[i]);
                    i += 1;
                }
            }
        }
        out
    }

    /// The rest of a `(...)` string.
    fn literal(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut depth = 0usize;
        while let Some(b) = self.peek() {
            self.pos += 1;
            match b {
                b'(' => depth += 1,
                b')' if depth == 0 => break,
                b')' => depth -= 1,
                b'\\' => {
                    let Some(e) = self.peek() else { break };
                    self.pos += 1;
                    match e {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'\r' => {
                            if self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        b'0'..=b'7' => {
                            let mut code = u32::from(e - b'0');
                            for _ in 0..2 {
                                let Some(d @ b'0'..=b'7') = self.peek() else {
                                    break;
                                };
                                code = code * 8 + u32::from(d - b'0');
                                self.pos += 1;
                            }
                            out.push(code as u8);
                        }
                        other => out.push(other),
                    }
                    continue;
                }
                _ => {}
            }
            out.push(b);
        }
        out
    }

    /// The rest of a `<...>` string.
    fn hexadecimal(&mut self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut high = None;
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'>' {
                break;
            }
            let Some(d) = hex(b) else { continue };
            match high.take() {
                Some(h) => out.push(h << 4 | d),
                None => high = Some(d),
            }
        }
        out.extend(high.map(|h| h << 4));
        out
    }

    /// What follows the `BI` operator: the picture's dictionary, with the short names written
    /// out, and its bytes. `None` when it never ends.
    pub fn inline_image(&mut self) -> Option<(Dictionary, &'a [u8])> {
        let mut dict = Dictionary::new();
        let mut key: Option<Vec<u8>> = None;
        let mut list: Option<Vec<Object>> = None;
        loop {
            let value = match self.next()? {
                Token::Word(b"ID") => break,
                Token::Mark("[") => {
                    list = Some(Vec::new());
                    continue;
                }
                Token::Mark("]") => Object::Array(list.take().unwrap_or_default()),
                Token::Name(n) if key.is_none() => {
                    key = Some(long_name(&n).to_vec());
                    continue;
                }
                Token::Name(n) => Object::Name(long_name(&n).to_vec()),
                Token::Num(n) if n.fract() == 0.0 => Object::Integer(n as i64),
                Token::Num(n) => Object::Real(n),
                Token::Str(s) => Object::string_literal(s),
                Token::Word(b"true") => Object::Boolean(true),
                Token::Word(b"false") => Object::Boolean(false),
                _ => continue,
            };
            match (&mut list, key.take()) {
                (Some(list), k) => {
                    list.push(value);
                    key = k;
                }
                (None, Some(key)) => dict.set(key, value),
                (None, None) => {}
            }
        }
        // One white-space byte follows ID, or a whole Windows line end.
        let line_end = self
            .data
            .get(self.pos..)
            .is_some_and(|d| d.starts_with(b"\r\n"));
        self.pos += if line_end { 2 } else { 1 };
        let start = self.pos.min(self.data.len());
        // The bytes may contain "EI" by chance, so it also has to be followed by what looks like
        // more of the content stream.
        let mut at = start;
        loop {
            at += self.data[at..].windows(2).position(|w| w == b"EI")?;
            let before = at == start || is_space(self.data[at - 1]);
            let after = &self.data[at + 2..];
            let text = after.iter().take(12);
            if before
                && after.first().map_or(true, |&b| is_space(b))
                && text
                    .into_iter()
                    .all(|&b| is_space(b) || (32..127).contains(&b))
            {
                self.pos = at + 2;
                return Some((dict, &self.data[start..at]));
            }
            at += 2;
        }
    }
}

/// The full form of a name shortened in an inline picture (ISO 32000-1, tables 93 and 94).
fn long_name(name: &[u8]) -> &[u8] {
    match name {
        b"BPC" => b"BitsPerComponent",
        b"CS" => b"ColorSpace",
        b"D" => b"Decode",
        b"DP" => b"DecodeParms",
        b"F" => b"Filter",
        b"H" => b"Height",
        b"IM" => b"ImageMask",
        b"W" => b"Width",
        b"G" => b"DeviceGray",
        b"RGB" => b"DeviceRGB",
        b"CMYK" => b"DeviceCMYK",
        b"I" => b"Indexed",
        b"AHx" => b"ASCIIHexDecode",
        b"A85" => b"ASCII85Decode",
        b"LZW" => b"LZWDecode",
        b"Fl" => b"FlateDecode",
        b"RL" => b"RunLengthDecode",
        b"CCF" => b"CCITTFaxDecode",
        b"DCT" => b"DCTDecode",
        other => other,
    }
}

impl<'a> Iterator for Lexer<'a> {
    type Item = Token<'a>;

    fn next(&mut self) -> Option<Token<'a>> {
        self.skip_space();
        let b = self.peek()?;
        if !is_delimiter(b) {
            let word = self.regular();
            return Some(number(word).map_or(Token::Word(word), Token::Num));
        }
        self.pos += 1;
        let doubled = self.peek() == Some(b);
        Some(match b {
            b'(' => Token::Str(self.literal()),
            b'/' => Token::Name(self.name()),
            b'<' if doubled => {
                self.pos += 1;
                Token::Mark("<<")
            }
            b'<' => Token::Str(self.hexadecimal()),
            b'>' => {
                self.pos += usize::from(doubled);
                Token::Mark(">>")
            }
            b'[' => Token::Mark("["),
            b']' => Token::Mark("]"),
            b'{' => Token::Mark("{"),
            _ => Token::Mark("}"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(data: &[u8]) -> Vec<Token<'_>> {
        Lexer::new(data).collect()
    }

    #[test]
    fn tokens_of_a_content_stream() {
        let got = all(b"/F#31 -.5 Tf[(a\\(b\\051(c)\\101)-12.5<4 14>]TJ % note\nT*");
        assert_eq!(
            got,
            [
                Token::Name(b"F1".to_vec()),
                Token::Num(-0.5),
                Token::Word(b"Tf"),
                Token::Mark("["),
                Token::Str(b"a(b)(c)A".to_vec()),
                Token::Num(-12.5),
                Token::Str(b"AA"[..1].iter().chain(b"@").copied().collect()),
                Token::Mark("]"),
                Token::Word(b"TJ"),
                Token::Word(b"T*"),
            ]
        );
    }

    #[test]
    fn numbers_as_readers_take_them() {
        for (text, want) in [
            ("--3", -3.0),
            ("12.", 12.0),
            ("+.25", 0.25),
            ("12-34", 12.0),
        ] {
            assert_eq!(number(text.as_bytes()), Some(want), "{text}");
        }
        for text in ["-", "1e5", "1.2.3", "abc"] {
            assert_eq!(number(text.as_bytes()), None, "{text}");
        }
        assert_eq!(number(".".as_bytes()), Some(0.0));
    }

    #[test]
    fn inline_picture_ends_at_its_own_marker() {
        let mut lexer = Lexer::new(b"/W 2 /H 1 /CS /G /F [/AHx] ID \x01 EI \xff\x00 EI\nBT");
        let (dict, data) = lexer.inline_image().unwrap();
        assert_eq!(data, b"\x01 EI \xff\x00 ");
        assert_eq!(dict.get(b"Width").unwrap().as_i64().unwrap(), 2);
        assert_eq!(
            dict.get(b"ColorSpace").unwrap().as_name().unwrap(),
            b"DeviceGray"
        );
        assert_eq!(dict.get(b"Filter").unwrap().as_array().unwrap().len(), 1);
        assert_eq!(lexer.next(), Some(Token::Word(b"BT")));
        assert!(Lexer::new(b"/W 2 ID abc").inline_image().is_none());
    }

    #[test]
    fn cut_off_input_ends() {
        for text in ["(abc\\", "<41", "/", "<<", "[(a", "\\", ")", "(\\1"] {
            assert!(all(text.as_bytes()).len() <= 3, "{text}");
        }
    }
}
