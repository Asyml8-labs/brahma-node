// SPDX-License-Identifier: AGPL-3.0-only
//! Normalizers, and the piece of text the pipeline passes along.
//!
//! `tokenizers` keeps, for every byte of a normalized piece, the span of the original text it came
//! from. Ids never depend on those spans except in one place: Metaspace with prepend_scheme
//! "first" only prepends to a piece that starts at offset 0 of the input. So a `Piece` keeps just
//! enough to answer that: whether it starts at the input's start, and how many of its leading
//! bytes map back to its own first original byte (the only ones a later split may start at and
//! still be "first"). Every edit follows the same rules as `tokenizers`' `transform_range`.

use regex::Regex;
use serde_json::Value;

use super::precompiled::Precompiled;
use super::unicode::{self, Form};
use super::{bad, get_bool, get_str, Result};

#[derive(Clone, Debug)]
pub struct Piece {
    pub s: String,
    /// The piece starts at the start of the input text.
    pub first: bool,
    /// Leading bytes of `s` that map to the piece's first original byte.
    pub head: usize,
}

impl Piece {
    pub fn new(s: &str) -> Piece {
        Piece {
            s: s.to_string(),
            first: true,
            head: s.chars().next().map_or(0, char::len_utf8),
        }
    }

    /// The bytes `start..end` as a piece of their own. It is still "first" only if its first byte
    /// maps to the input's first byte: text a normalizer removed from the front moves the start.
    pub fn slice(&self, start: usize, end: usize) -> Piece {
        let first = self.first && start < self.head;
        let head = if start < self.head {
            self.head.min(end) - start
        } else {
            self.s[start..end].chars().next().map_or(0, char::len_utf8)
        };
        Piece {
            s: self.s[start..end].to_string(),
            first,
            head,
        }
    }

    /// Rewrites the piece as `tokenizers` does: each output character with a change of 0 replaces
    /// the next input character, a positive change inserts it, a negative one also swallows that
    /// many input characters. `skip` input characters are dropped first.
    pub fn transform(&mut self, dest: &[(char, isize)], skip: usize) {
        let src: Vec<(usize, char)> = self.s.char_indices().collect();
        let in_head = |j: usize| src.get(j).is_some_and(|&(b, _)| b < self.head);
        let mut cursor = skip;
        let mut out = String::with_capacity(self.s.len());
        let mut head = 0;
        let mut still_head = true;
        for &(c, change) in dest {
            let h = if change > 0 {
                cursor == 0 || in_head(cursor - 1)
            } else {
                let h = in_head(cursor);
                cursor += 1 + (-change) as usize;
                h
            };
            if still_head && h {
                head += c.len_utf8();
            } else {
                still_head = false;
            }
            out.push(c);
        }
        self.s = out;
        self.head = head;
    }

    /// Each character becomes zero or more characters.
    pub fn map_chars(&mut self, mut f: impl FnMut(char, &mut Vec<char>)) {
        let mut dest = Vec::with_capacity(self.s.len());
        let mut buf = Vec::new();
        let mut skip = 0;
        for c in self.s.chars() {
            buf.clear();
            f(c, &mut buf);
            if buf.is_empty() {
                // removed: folded into the previous output character, or skipped at the start
                match dest.last_mut() {
                    Some((_, ch)) => *ch -= 1,
                    None => skip += 1,
                }
            } else {
                for (k, &o) in buf.iter().enumerate() {
                    dest.push((o, isize::from(k > 0)));
                }
            }
        }
        self.transform(&dest, skip);
    }

    pub fn filter(&mut self, keep: impl Fn(char) -> bool) {
        if self.s.chars().all(&keep) {
            return;
        }
        self.map_chars(|c, out| {
            if keep(c) {
                out.push(c)
            }
        });
    }

    pub fn prepend(&mut self, p: &str) {
        let Some(next) = self.s.chars().next() else {
            return;
        };
        let mut dest: Vec<(char, isize)> = p
            .chars()
            .enumerate()
            .map(|(i, c)| (c, isize::from(i != 0)))
            .collect();
        dest.push((next, 1));
        let rest = self.s[next.len_utf8()..].to_string();
        let mut head_piece = Piece {
            s: next.to_string(),
            first: self.first,
            head: self.head.min(next.len_utf8()),
        };
        head_piece.transform(&dest, 0);
        let new_head = if self.head > next.len_utf8() {
            head_piece.s.len() + self.head - next.len_utf8()
        } else {
            head_piece.head
        };
        self.s = head_piece.s + &rest;
        self.head = new_head;
    }

    /// Replaces every match of `re` with `content`.
    pub fn replace(&mut self, re: &Regex, content: &str) {
        if self.s.is_empty() || re.find(&self.s).is_none() {
            return;
        }
        let mut out = String::with_capacity(self.s.len());
        let mut last = 0;
        let mut head = 0;
        let mut still_head = true;
        let old_head = self.head;
        let mut push = |out: &mut String, text: &str, h: bool, head: &mut usize| {
            if still_head && h {
                *head += text.len();
            } else if !text.is_empty() {
                still_head = false;
            }
            out.push_str(text);
        };
        for m in re.find_iter(&self.s) {
            // unchanged text keeps its own spans
            let before = &self.s[last..m.start()];
            for (b, c) in before.char_indices() {
                let mut tmp = [0u8; 4];
                push(
                    &mut out,
                    c.encode_utf8(&mut tmp),
                    last + b < old_head,
                    &mut head,
                );
            }
            // inserted text takes the span of the match's last byte
            let h = m.end() == 0 || m.end() <= old_head;
            push(&mut out, content, h, &mut head);
            last = m.end();
        }
        for (b, c) in self.s[last..].char_indices() {
            let mut tmp = [0u8; 4];
            push(
                &mut out,
                c.encode_utf8(&mut tmp),
                last + b < old_head,
                &mut head,
            );
        }
        self.s = out;
        self.head = head;
    }

    pub fn normalize_form(&mut self, form: Form) {
        let chars: Vec<(char, usize)> = self.s.char_indices().map(|(b, c)| (c, b)).collect();
        let out = unicode::normalize_tagged(&chars, form);
        let mut head = 0;
        let mut s = String::with_capacity(self.s.len());
        let mut still = true;
        for (c, b) in out {
            if still && b < self.head {
                head += c.len_utf8();
            } else {
                still = false;
            }
            s.push(c);
        }
        self.s = s;
        self.head = head;
    }

    pub fn lowercase(&mut self) {
        if !self.s.chars().any(|c| c.is_uppercase() || !c.is_ascii()) {
            return;
        }
        self.map_chars(unicode::lowercase);
    }

    pub fn strip(&mut self, left: bool, right: bool) {
        let lead = if left {
            self.s.chars().take_while(|c| c.is_whitespace()).count()
        } else {
            0
        };
        let trail = if right {
            self.s
                .chars()
                .rev()
                .take_while(|c| c.is_whitespace())
                .count()
        } else {
            0
        };
        if lead == 0 && trail == 0 {
            return;
        }
        let n = self.s.chars().count();
        let dest: Vec<(char, isize)> = self
            .s
            .chars()
            .enumerate()
            .filter(|&(i, _)| i >= lead && i + trail < n)
            .map(|(i, c)| {
                if i + trail + 1 == n {
                    (c, -(trail as isize))
                } else {
                    (c, 0)
                }
            })
            .collect();
        self.transform(&dest, lead);
    }
}

/// The byte-to-character table of byte-level BPE (GPT-2's bytes_to_unicode).
pub fn bytes_char() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

/// Each UTF-8 byte of the piece becomes its byte-level character.
pub fn byte_level(p: &mut Piece, table: &[char; 256]) {
    if p.s.is_empty() {
        return;
    }
    let mut dest = Vec::with_capacity(p.s.len());
    let mut tmp = [0u8; 4];
    for c in p.s.chars() {
        for (i, b) in c.encode_utf8(&mut tmp).bytes().enumerate() {
            dest.push((table[b as usize], isize::from(i > 0)));
        }
    }
    p.transform(&dest, 0);
}

pub enum Normalizer {
    Form(Form),
    Lowercase,
    Strip(bool, bool),
    StripAccents,
    Replace(Regex, String),
    Prepend(String),
    Precompiled(Box<Precompiled>),
    Bert {
        clean_text: bool,
        chinese: bool,
        strip_accents: bool,
        lowercase: bool,
    },
    ByteLevel(Box<[char; 256]>),
    Nmt,
    Sequence(Vec<Normalizer>),
}

fn is_chinese_char(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B920..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F)
}

/// A pattern of a Replace normalizer or decoder, or of a Split: a literal string or a regex.
pub fn pattern_regex(v: &Value, what: &str) -> Result<Regex> {
    if let Some(s) = v.get("String").and_then(Value::as_str) {
        return Regex::new(&regex::escape(s)).map_err(|e| bad(format!("{what}: {e}")));
    }
    if let Some(r) = v.get("Regex").and_then(Value::as_str) {
        let p = super::onig::translate(r, false)
            .map_err(|e| bad(format!("{what} pattern {r:?}: {e}")))?;
        return Regex::new(&p.regex).map_err(|e| bad(format!("{what} pattern {r:?}: {e}")));
    }
    Err(bad(format!("{what}: pattern must be a String or a Regex")))
}

impl Normalizer {
    pub fn from_json(v: &Value) -> Result<Normalizer> {
        let kind = get_str(v, "type").unwrap_or("");
        Ok(match kind {
            "NFD" => Normalizer::Form(Form::Nfd),
            "NFC" => Normalizer::Form(Form::Nfc),
            "NFKD" => Normalizer::Form(Form::Nfkd),
            "NFKC" => Normalizer::Form(Form::Nfkc),
            "Lowercase" => Normalizer::Lowercase,
            "Strip" => Normalizer::Strip(
                get_bool(v, "strip_left").unwrap_or(true),
                get_bool(v, "strip_right").unwrap_or(true),
            ),
            "StripAccents" => Normalizer::StripAccents,
            "Nmt" => Normalizer::Nmt,
            "Replace" => Normalizer::Replace(
                pattern_regex(
                    v.get("pattern")
                        .ok_or_else(|| bad("Replace without pattern"))?,
                    "Replace normalizer",
                )?,
                get_str(v, "content").unwrap_or("").to_string(),
            ),
            "Prepend" => Normalizer::Prepend(get_str(v, "prepend").unwrap_or("").to_string()),
            "Precompiled" => {
                let b64 = get_str(v, "precompiled_charsmap").unwrap_or("");
                if b64.is_empty() {
                    // an empty charsmap leaves text alone
                    return Ok(Normalizer::Sequence(Vec::new()));
                }
                let bytes = super::base64_decode(b64)
                    .ok_or_else(|| bad("Precompiled: bad base64 charsmap"))?;
                Normalizer::Precompiled(Box::new(Precompiled::new(&bytes)?))
            }
            "BertNormalizer" => {
                let lowercase = get_bool(v, "lowercase").unwrap_or(true);
                Normalizer::Bert {
                    clean_text: get_bool(v, "clean_text").unwrap_or(true),
                    chinese: get_bool(v, "handle_chinese_chars").unwrap_or(true),
                    strip_accents: get_bool(v, "strip_accents").unwrap_or(lowercase),
                    lowercase,
                }
            }
            "ByteLevel" => Normalizer::ByteLevel(Box::new(bytes_char())),
            "Sequence" => Normalizer::Sequence(
                v.get("normalizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("normalizer Sequence without normalizers"))?
                    .iter()
                    .map(Normalizer::from_json)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(bad(format!("normalizer {other:?} is not supported"))),
        })
    }

    pub fn apply(&self, p: &mut Piece) {
        match self {
            Normalizer::Form(f) => p.normalize_form(*f),
            Normalizer::Lowercase => p.lowercase(),
            Normalizer::Strip(l, r) => p.strip(*l, *r),
            Normalizer::StripAccents => p.filter(|c| !unicode::is_combining_mark(c)),
            Normalizer::Replace(re, content) => p.replace(re, content),
            Normalizer::Prepend(s) => {
                if !p.s.is_empty() {
                    p.prepend(s)
                }
            }
            Normalizer::Precompiled(pc) => pc.apply(p),
            Normalizer::Bert {
                clean_text,
                chinese,
                strip_accents,
                lowercase,
            } => {
                if *clean_text {
                    p.map_chars(|c, out| {
                        let control = !matches!(c, '\t' | '\n' | '\r') && unicode::is_other(c);
                        if c == '\0' || c == '\u{fffd}' || control {
                            return;
                        }
                        let ws = matches!(c, '\t' | '\n' | '\r') || c.is_whitespace();
                        out.push(if ws { ' ' } else { c });
                    });
                }
                if *chinese && p.s.chars().any(is_chinese_char) {
                    let mut dest = Vec::with_capacity(p.s.len());
                    for c in p.s.chars() {
                        if is_chinese_char(c) {
                            dest.extend([(' ', 0), (c, 1), (' ', 1)]);
                        } else {
                            dest.push((c, 0));
                        }
                    }
                    p.transform(&dest, 0);
                }
                if *strip_accents {
                    p.normalize_form(Form::Nfd);
                    p.filter(|c| !unicode::is_mark_nonspacing(c));
                }
                if *lowercase {
                    p.lowercase();
                }
            }
            Normalizer::ByteLevel(table) => byte_level(p, table),
            Normalizer::Nmt => {
                p.filter(|c| {
                    !matches!(c as u32, 0x0001..=0x0008 | 0x000B | 0x000E..=0x001F | 0x007F | 0x008F | 0x009F)
                });
                p.map_chars(|c, out| {
                    out.push(match c as u32 {
                        0x0009
                        | 0x000A
                        | 0x000C
                        | 0x000D
                        | 0x1680
                        | 0x200B..=0x200F
                        | 0x2028
                        | 0x2029
                        | 0x2581
                        | 0xFEFF
                        | 0xFFFD => ' ',
                        _ => c,
                    })
                });
            }
            Normalizer::Sequence(list) => {
                for n in list {
                    n.apply(p);
                }
            }
        }
    }

    /// `s` normalized (for added tokens marked `normalized`).
    pub fn normalize_str(&self, s: &str) -> String {
        let mut p = Piece::new(s);
        self.apply(&mut p);
        p.s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_follow_edits() {
        let mut p = Piece::new("  ab");
        p.strip(true, true);
        assert_eq!((p.s.as_str(), p.head), ("ab", 0));
        let mut p = Piece::new("ab");
        p.prepend("\u{2581}");
        assert_eq!((p.s.as_str(), p.head), ("\u{2581}ab", 4));
        let q = p.slice(3, 5);
        assert!(q.first);
        let r = p.slice(4, 5);
        assert!(!r.first);
    }
}
