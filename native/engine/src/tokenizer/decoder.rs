// SPDX-License-Identifier: AGPL-3.0-only
//! Decoders: token strings back to text, each step as in `tokenizers` (`decode_chain`).
//!
//! For streaming, `decode_bytes` must not turn a character cut between two tokens into U+FFFD.
//! In that mode the byte-level and byte-fallback steps write bytes that are not valid UTF-8 as
//! characters from a private-use block (U+10FF00 + byte); they pass through the later steps
//! untouched and become raw bytes again at the end. A real U+10FF00..U+10FFFF character in a token
//! is written as its four bytes the same way, so the round trip is exact.

use regex::Regex;
use serde_json::Value;

use super::normalizer::{bytes_char, pattern_regex};
use super::{bad, get_bool, get_str, Result};

const RAW_BASE: u32 = 0x10FF00;

pub enum Decoder {
    ByteLevel(Box<[Option<u8>; 512]>),
    Metaspace {
        replacement: char,
        prepend: bool,
    },
    ByteFallback,
    Fuse,
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
    Replace(Regex, String),
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
    Bpe(String),
    Ctc {
        pad: String,
        delimiter: String,
        cleanup: bool,
    },
    Sequence(Vec<Decoder>),
}

/// WordPiece's cleanup (also CTC's).
pub fn cleanup(s: &str) -> String {
    s.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" do not", " don't")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}

/// Bytes as text: valid UTF-8 as itself, other bytes as U+FFFD (`raw`: as private-use stand-ins).
fn bytes_to_text(b: &[u8], raw: bool) -> String {
    if !raw {
        return String::from_utf8_lossy(b).into_owned();
    }
    let mut out = String::with_capacity(b.len());
    let mut rest = b;
    loop {
        match std::str::from_utf8(rest) {
            Ok(s) => {
                push_escaped(&mut out, s);
                return out;
            }
            Err(e) => {
                let ok = e.valid_up_to();
                push_escaped(&mut out, std::str::from_utf8(&rest[..ok]).unwrap());
                let bad_len = e.error_len().unwrap_or(rest.len() - ok);
                for &x in &rest[ok..ok + bad_len] {
                    out.push(char::from_u32(RAW_BASE + x as u32).unwrap());
                }
                rest = &rest[ok + bad_len..];
            }
        }
    }
}

/// Text into `out`, with real stand-in characters escaped as their bytes.
fn push_escaped(out: &mut String, s: &str) {
    for c in s.chars() {
        if c as u32 >= RAW_BASE {
            let mut tmp = [0u8; 4];
            for b in c.encode_utf8(&mut tmp).bytes() {
                out.push(char::from_u32(RAW_BASE + b as u32).unwrap());
            }
        } else {
            out.push(c);
        }
    }
}

/// The final text of raw mode back to bytes.
pub fn unescape(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    let mut tmp = [0u8; 4];
    for c in s.chars() {
        if c as u32 >= RAW_BASE {
            out.push((c as u32 - RAW_BASE) as u8);
        } else {
            out.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

/// Escapes stand-in characters in a token before a raw-mode decode.
pub fn escape_token(t: &str) -> String {
    if t.chars().all(|c| (c as u32) < RAW_BASE) {
        return t.to_string();
    }
    let mut out = String::new();
    push_escaped(&mut out, t);
    out
}

impl Decoder {
    pub fn from_json(v: &Value) -> Result<Decoder> {
        let kind = get_str(v, "type").unwrap_or("");
        Ok(match kind {
            "ByteLevel" => {
                let mut table = Box::new([None; 512]);
                for (b, c) in bytes_char().iter().enumerate() {
                    table[*c as usize] = Some(b as u8);
                }
                Decoder::ByteLevel(table)
            }
            "Metaspace" => {
                let r = get_str(v, "replacement").unwrap_or("\u{2581}");
                let mut it = r.chars();
                let replacement = match (it.next(), it.next()) {
                    (Some(c), None) => c,
                    _ => return Err(bad("Metaspace replacement must be one character")),
                };
                let mut scheme = get_str(v, "prepend_scheme").unwrap_or("always");
                if get_bool(v, "add_prefix_space") == Some(false) {
                    scheme = "never";
                }
                Decoder::Metaspace {
                    replacement,
                    prepend: scheme != "never",
                }
            }
            "ByteFallback" => Decoder::ByteFallback,
            "Fuse" => Decoder::Fuse,
            "Strip" => {
                let c = get_str(v, "content").unwrap_or(" ");
                let mut it = c.chars();
                let content = match (it.next(), it.next()) {
                    (Some(c), None) => c,
                    _ => return Err(bad("Strip content must be one character")),
                };
                Decoder::Strip {
                    content,
                    start: v.get("start").and_then(Value::as_u64).unwrap_or(0) as usize,
                    stop: v.get("stop").and_then(Value::as_u64).unwrap_or(0) as usize,
                }
            }
            "Replace" => Decoder::Replace(
                pattern_regex(
                    v.get("pattern")
                        .ok_or_else(|| bad("Replace without pattern"))?,
                    "Replace decoder",
                )?,
                get_str(v, "content").unwrap_or("").to_string(),
            ),
            "WordPiece" => Decoder::WordPiece {
                prefix: get_str(v, "prefix").unwrap_or("##").to_string(),
                cleanup: get_bool(v, "cleanup").unwrap_or(true),
            },
            "BPEDecoder" => Decoder::Bpe(get_str(v, "suffix").unwrap_or("</w>").to_string()),
            "CTC" => Decoder::Ctc {
                pad: get_str(v, "pad_token").unwrap_or("<pad>").to_string(),
                delimiter: get_str(v, "word_delimiter_token")
                    .unwrap_or("|")
                    .to_string(),
                cleanup: get_bool(v, "cleanup").unwrap_or(true),
            },
            "Sequence" => Decoder::Sequence(
                v.get("decoders")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("decoder Sequence without decoders"))?
                    .iter()
                    .map(Decoder::from_json)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(bad(format!("decoder {other:?} is not supported"))),
        })
    }

    /// One `decode_chain` step. `raw` keeps invalid UTF-8 as stand-ins (see the module docs).
    pub fn chain(&self, tokens: Vec<String>, raw: bool) -> Vec<String> {
        match self {
            Decoder::Sequence(list) => {
                let mut t = tokens;
                for d in list {
                    t = d.chain(t, raw);
                }
                t
            }
            Decoder::ByteLevel(table) => {
                let mut bytes = Vec::new();
                for t in &tokens {
                    let mapped: Option<Vec<u8>> = t
                        .chars()
                        .map(|c| table.get(c as usize).copied().flatten())
                        .collect();
                    match mapped {
                        Some(b) => bytes.extend(b),
                        None if raw => bytes.extend(unescape(t)),
                        None => bytes.extend_from_slice(t.as_bytes()),
                    }
                }
                vec![bytes_to_text(&bytes, raw)]
            }
            Decoder::Metaspace {
                replacement,
                prepend,
            } => tokens
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    t.chars()
                        .filter_map(|c| {
                            if c == *replacement {
                                if i == 0 && *prepend {
                                    None
                                } else {
                                    Some(' ')
                                }
                            } else {
                                Some(c)
                            }
                        })
                        .collect()
                })
                .collect(),
            Decoder::ByteFallback => {
                let mut out = Vec::with_capacity(tokens.len());
                let mut pending: Vec<u8> = Vec::new();
                let flush = |pending: &mut Vec<u8>, out: &mut Vec<String>| {
                    if pending.is_empty() {
                        return;
                    }
                    match String::from_utf8(pending.clone()) {
                        Ok(s) => out.push(if raw { escape_token(&s) } else { s }),
                        Err(_) if raw => out.push(bytes_to_text(pending, true)),
                        Err(_) => {
                            for _ in 0..pending.len() {
                                out.push("\u{fffd}".into());
                            }
                        }
                    }
                    pending.clear();
                };
                for t in tokens {
                    let byte = if t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                        t.get(3..5).and_then(|h| u8::from_str_radix(h, 16).ok())
                    } else {
                        None
                    };
                    match byte {
                        Some(b) => pending.push(b),
                        None => {
                            flush(&mut pending, &mut out);
                            out.push(t);
                        }
                    }
                }
                flush(&mut pending, &mut out);
                out
            }
            Decoder::Fuse => vec![tokens.concat()],
            Decoder::Strip {
                content,
                start,
                stop,
            } => tokens
                .into_iter()
                .map(|t| {
                    let chars: Vec<char> = t.chars().collect();
                    let mut a = 0;
                    for (i, &c) in chars.iter().enumerate().take(*start) {
                        if c == *content {
                            a = i + 1;
                        } else {
                            break;
                        }
                    }
                    let mut b = chars.len();
                    for i in 0..(*stop).min(chars.len()) {
                        let idx = chars.len() - i - 1;
                        if chars[idx] == *content {
                            b = idx;
                        } else {
                            break;
                        }
                    }
                    if a >= b {
                        String::new()
                    } else {
                        chars[a..b].iter().collect()
                    }
                })
                .collect(),
            Decoder::Replace(re, content) => tokens
                .into_iter()
                .map(|t| re.replace_all(&t, regex::NoExpand(content)).into_owned())
                .collect(),
            Decoder::WordPiece { prefix, cleanup: c } => tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let mut t = if i != 0 {
                        match t.strip_prefix(prefix.as_str()) {
                            Some(rest) => rest.to_string(),
                            None => format!(" {t}"),
                        }
                    } else {
                        t
                    };
                    if *c {
                        t = cleanup(&t);
                    }
                    t
                })
                .collect(),
            Decoder::Bpe(suffix) => {
                let n = tokens.len();
                tokens
                    .into_iter()
                    .enumerate()
                    .map(|(i, t)| t.replace(suffix.as_str(), if i + 1 == n { "" } else { " " }))
                    .collect()
            }
            Decoder::Ctc {
                pad,
                delimiter,
                cleanup: c,
            } => {
                let mut out: Vec<String> = Vec::new();
                let mut last: Option<String> = None;
                for t in tokens {
                    if last.as_ref() == Some(&t) {
                        continue;
                    }
                    last = Some(t.clone());
                    let mut r = t.replace(pad.as_str(), "");
                    if *c {
                        r = cleanup(&r).replace(delimiter.as_str(), " ");
                    }
                    if !r.is_empty() {
                        out.push(r);
                    }
                }
                out
            }
        }
    }
}
