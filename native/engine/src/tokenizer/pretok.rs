// SPDX-License-Identifier: AGPL-3.0-only
//! Pre-tokenizers: how normalized text is cut into the words the model sees, as `tokenizers`
//! cuts it (`NormalizedString::split` with its five delimiter behaviors).

use regex::Regex;
use serde_json::Value;

use super::normalizer::{byte_level, bytes_char, Piece};
use super::onig::Splitter;
use super::unicode;
use super::{bad, get_bool, get_str, Result};

/// GPT-2's split, which ByteLevel uses when `use_regex`.
pub const GPT2_SPLIT: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

impl Behavior {
    fn from_json(v: Option<&Value>) -> Result<Behavior> {
        Ok(match v.and_then(Value::as_str).unwrap_or("Isolated") {
            "Removed" => Behavior::Removed,
            "Isolated" => Behavior::Isolated,
            "MergedWithPrevious" => Behavior::MergedWithPrevious,
            "MergedWithNext" => Behavior::MergedWithNext,
            "Contiguous" => Behavior::Contiguous,
            other => return Err(bad(format!("split behavior {other:?} is not supported"))),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Prepend {
    Always,
    First,
    Never,
}

pub enum PreTokenizer {
    ByteLevel {
        add_prefix_space: bool,
        split: Option<Box<Splitter>>,
        table: Box<[char; 256]>,
    },
    Split {
        splitter: Box<Splitter>,
        behavior: Behavior,
        invert: bool,
    },
    Metaspace {
        replacement: char,
        space: Regex,
        prepend: Prepend,
        split: bool,
    },
    Whitespace(Regex),
    WhitespaceSplit,
    Punctuation(Behavior),
    Digits(bool),
    Bert,
    CharDelimiter(char),
    Sequence(Vec<PreTokenizer>),
}

/// A part of the text on its way to the model: text still to tokenize, or an added token.
pub enum Split {
    Text(Piece),
    Token(u32),
}

/// Segments covering `text`, flagged when they are matches (`Pattern::find_matches`).
fn segments(text: &str, matches: &[(usize, usize)]) -> Vec<(usize, usize, bool)> {
    if text.is_empty() {
        return vec![(0, 0, false)];
    }
    let mut out = Vec::with_capacity(matches.len() * 2 + 1);
    let mut prev = 0;
    for &(s, e) in matches {
        if prev != s {
            out.push((prev, s, false));
        }
        out.push((s, e, true));
        prev = e;
    }
    if prev != text.len() {
        out.push((prev, text.len(), false));
    }
    out
}

/// Segments for a character test: each matching character alone, the runs between them.
fn char_segments(text: &str, f: impl Fn(char) -> bool) -> Vec<(usize, usize, bool)> {
    if text.is_empty() {
        return vec![(0, 0, false)];
    }
    let mut out = Vec::new();
    let mut last = 0;
    for (b, c) in text.char_indices() {
        if f(c) {
            if last < b {
                out.push((last, b, false));
            }
            out.push((b, b + c.len_utf8(), true));
            last = b + c.len_utf8();
        }
    }
    if last < text.len() {
        out.push((last, text.len(), false));
    }
    out
}

/// `NormalizedString::split`: the pieces of `p` cut at `segs` the way `behavior` says.
fn split_piece(
    p: &Piece,
    segs: Vec<(usize, usize, bool)>,
    behavior: Behavior,
    out: &mut Vec<Split>,
) {
    let spans: Vec<(usize, usize, bool)> = match behavior {
        Behavior::Isolated => segs.into_iter().map(|(s, e, _)| (s, e, false)).collect(),
        Behavior::Removed => segs,
        Behavior::Contiguous => {
            let mut acc: Vec<(usize, usize, bool)> = Vec::new();
            let mut prev = false;
            for (s, e, m) in segs {
                if m == prev {
                    match acc.last_mut() {
                        Some(last) => last.1 = e,
                        None => acc.push((s, e, false)),
                    }
                } else {
                    acc.push((s, e, false));
                }
                prev = m;
            }
            acc
        }
        Behavior::MergedWithPrevious => {
            let mut acc: Vec<(usize, usize, bool)> = Vec::new();
            let mut prev = false;
            for (s, e, m) in segs {
                if m && !prev {
                    match acc.last_mut() {
                        Some(last) => last.1 = e,
                        None => acc.push((s, e, false)),
                    }
                } else {
                    acc.push((s, e, false));
                }
                prev = m;
            }
            acc
        }
        Behavior::MergedWithNext => {
            let mut acc: Vec<(usize, usize, bool)> = Vec::new();
            let mut prev = false;
            for (s, e, m) in segs.into_iter().rev() {
                if m && !prev {
                    match acc.last_mut() {
                        Some(last) => last.0 = s,
                        None => acc.push((s, e, false)),
                    }
                } else {
                    acc.push((s, e, false));
                }
                prev = m;
            }
            acc.reverse();
            acc
        }
    };
    for (s, e, remove) in spans {
        if !remove && e > s {
            out.push(Split::Text(p.slice(s, e)));
        }
    }
}

fn is_bert_punc(c: char) -> bool {
    c.is_ascii_punctuation() || unicode::is_punctuation(c)
}

fn one_char(v: &Value, key: &str) -> Result<char> {
    let s = get_str(v, key).ok_or_else(|| bad(format!("pre-tokenizer without {key}")))?;
    let mut it = s.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(bad(format!("{key} must be one character, not {s:?}"))),
    }
}

impl PreTokenizer {
    pub fn from_json(v: &Value) -> Result<PreTokenizer> {
        let kind = get_str(v, "type").unwrap_or("");
        Ok(match kind {
            "ByteLevel" => PreTokenizer::ByteLevel {
                add_prefix_space: get_bool(v, "add_prefix_space").unwrap_or(true),
                split: if get_bool(v, "use_regex").unwrap_or(true) {
                    Some(Box::new(Splitter::new(GPT2_SPLIT).map_err(bad)?))
                } else {
                    None
                },
                table: Box::new(bytes_char()),
            },
            "Split" => {
                let pat = v
                    .get("pattern")
                    .ok_or_else(|| bad("Split without pattern"))?;
                let splitter = if let Some(s) = pat.get("String").and_then(Value::as_str) {
                    Splitter::literal(s)
                } else if let Some(r) = pat.get("Regex").and_then(Value::as_str) {
                    Splitter::new(r).map_err(|e| bad(format!("Split pattern {r:?}: {e}")))?
                } else {
                    return Err(bad("Split pattern must be a String or a Regex"));
                };
                PreTokenizer::Split {
                    splitter: Box::new(splitter),
                    behavior: Behavior::from_json(v.get("behavior"))?,
                    invert: get_bool(v, "invert").unwrap_or(false),
                }
            }
            "Metaspace" => {
                let replacement = one_char(v, "replacement")?;
                let mut prepend = match get_str(v, "prepend_scheme").unwrap_or("always") {
                    "always" => Prepend::Always,
                    "first" => Prepend::First,
                    "never" => Prepend::Never,
                    other => return Err(bad(format!("Metaspace prepend_scheme {other:?}"))),
                };
                if get_bool(v, "add_prefix_space") == Some(false) {
                    if prepend != Prepend::Never && v.get("prepend_scheme").is_some() {
                        return Err(bad(
                            "Metaspace: add_prefix_space does not match declared prepend_scheme",
                        ));
                    }
                    prepend = Prepend::Never;
                }
                PreTokenizer::Metaspace {
                    replacement,
                    space: Regex::new(" ").unwrap(),
                    prepend,
                    split: get_bool(v, "split").unwrap_or(true),
                }
            }
            "Whitespace" => PreTokenizer::Whitespace(Regex::new(r"\w+|[^\w\s]+").unwrap()),
            "WhitespaceSplit" => PreTokenizer::WhitespaceSplit,
            "Punctuation" => PreTokenizer::Punctuation(Behavior::from_json(v.get("behavior"))?),
            "Digits" => PreTokenizer::Digits(get_bool(v, "individual_digits").unwrap_or(false)),
            "BertPreTokenizer" => PreTokenizer::Bert,
            "CharDelimiterSplit" => PreTokenizer::CharDelimiter(one_char(v, "delimiter")?),
            "Sequence" => PreTokenizer::Sequence(
                v.get("pretokenizers")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("pre-tokenizer Sequence without pretokenizers"))?
                    .iter()
                    .map(PreTokenizer::from_json)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(bad(format!("pre-tokenizer {other:?} is not supported"))),
        })
    }

    /// Cuts every text split further.
    pub fn apply(&self, splits: Vec<Split>) -> Vec<Split> {
        match self {
            PreTokenizer::Sequence(list) => {
                let mut s = splits;
                for p in list {
                    s = p.apply(s);
                }
                s
            }
            PreTokenizer::ByteLevel {
                add_prefix_space,
                split,
                table,
            } => {
                let mut out = Vec::with_capacity(splits.len());
                for sp in splits {
                    let Split::Text(mut p) = sp else {
                        out.push(sp);
                        continue;
                    };
                    if *add_prefix_space && !p.s.starts_with(' ') {
                        p.prepend(" ");
                    }
                    match split {
                        Some(re) => {
                            let segs = segments(&p.s, &re.find_iter(&p.s));
                            split_piece(&p, segs, Behavior::Isolated, &mut out);
                        }
                        None => {
                            if !p.s.is_empty() {
                                out.push(Split::Text(p));
                            }
                        }
                    }
                }
                for sp in out.iter_mut() {
                    if let Split::Text(p) = sp {
                        byte_level(p, table);
                    }
                }
                out
            }
            _ => {
                let mut out = Vec::with_capacity(splits.len());
                for sp in splits {
                    match sp {
                        Split::Text(p) => self.split_one(p, &mut out),
                        t => out.push(t),
                    }
                }
                out
            }
        }
    }

    fn split_one(&self, mut p: Piece, out: &mut Vec<Split>) {
        match self {
            PreTokenizer::Split {
                splitter,
                behavior,
                invert,
            } => {
                let mut segs = segments(&p.s, &splitter.find_iter(&p.s));
                if *invert {
                    for s in segs.iter_mut() {
                        s.2 = !s.2;
                    }
                }
                split_piece(&p, segs, *behavior, out);
            }
            PreTokenizer::Metaspace {
                replacement,
                space,
                prepend,
                split,
            } => {
                let rep = replacement.to_string();
                p.replace(space, &rep);
                let add = match prepend {
                    Prepend::Always => true,
                    Prepend::First => p.first,
                    Prepend::Never => false,
                };
                if add && !p.s.starts_with(*replacement) {
                    p.prepend(&rep);
                }
                if *split {
                    let r = *replacement;
                    let segs = char_segments(&p.s, |c| c == r);
                    split_piece(&p, segs, Behavior::MergedWithNext, out);
                } else if !p.s.is_empty() {
                    out.push(Split::Text(p));
                }
            }
            PreTokenizer::Whitespace(re) => {
                let found: Vec<(usize, usize)> =
                    re.find_iter(&p.s).map(|m| (m.start(), m.end())).collect();
                let mut segs = segments(&p.s, &found);
                for s in segs.iter_mut() {
                    s.2 = !s.2;
                }
                split_piece(&p, segs, Behavior::Removed, out);
            }
            PreTokenizer::WhitespaceSplit => {
                let segs = char_segments(&p.s, char::is_whitespace);
                split_piece(&p, segs, Behavior::Removed, out);
            }
            PreTokenizer::Punctuation(b) => {
                let segs = char_segments(&p.s, is_bert_punc);
                split_piece(&p, segs, *b, out);
            }
            PreTokenizer::Digits(individual) => {
                let segs = char_segments(&p.s, unicode::is_numeric);
                let b = if *individual {
                    Behavior::Isolated
                } else {
                    Behavior::Contiguous
                };
                split_piece(&p, segs, b, out);
            }
            PreTokenizer::Bert => {
                let mut first = Vec::new();
                let segs = char_segments(&p.s, char::is_whitespace);
                split_piece(&p, segs, Behavior::Removed, &mut first);
                for sp in first {
                    if let Split::Text(q) = sp {
                        let segs = char_segments(&q.s, is_bert_punc);
                        split_piece(&q, segs, Behavior::Isolated, out);
                    }
                }
            }
            PreTokenizer::CharDelimiter(d) => {
                let d = *d;
                let segs = char_segments(&p.s, |c| c == d);
                split_piece(&p, segs, Behavior::Removed, out);
            }
            PreTokenizer::ByteLevel { .. } | PreTokenizer::Sequence(_) => {
                unreachable!("handled in apply")
            }
        }
    }
}
