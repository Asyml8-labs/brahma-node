// SPDX-License-Identifier: AGPL-3.0-only
//! A model's tokenizer in Rust: the whole `tokenizer.json` pipeline of Hugging Face `tokenizers`
//! (added tokens, normalizer, pre-tokenizer, model, post-processor, decoder), or a SentencePiece
//! `tokenizer.model` built into the same pipeline transformers would build, plus the special
//! tokens of `tokenizer_config.json`. It gives the ids and text Brahma's Python node gets from
//! `tokenizers` and transformers 5, so a phone or a node without Python can serve a chat.
//!
//! What a file asks for that this can't do exactly (a look-around it can't emulate, BPE dropout,
//! an unknown component) is refused at load, so a model fails loudly rather than drifting.
//!
//! Layout: `normalizer` (pieces of text and the normalizers), `unicode` + `unicode_tables`
//! (normalization forms, categories, graphemes), `precompiled` (SentencePiece charsmaps), `onig`
//! (Oniguruma patterns for the regex crate), `pretok`, `added`, `model`, `decoder`, `spm`.

mod added;
mod decoder;
mod model;
mod normalizer;
mod onig;
mod precompiled;
mod pretok;
mod spm;
mod unicode;
#[allow(clippy::all)]
#[rustfmt::skip]
mod unicode_tables;

use std::path::Path;

use serde_json::Value;

use crate::{err, Error, Result};
use added::{Added, AddedToken};
use decoder::Decoder;
use model::Model;
use normalizer::{Normalizer, Piece};
use pretok::{PreTokenizer, Split};

pub use unicode::Form;

fn bad(s: impl Into<String>) -> Error {
    err(format!("tokenizer: {}", s.into()))
}

fn get_str<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

fn get_bool(v: &Value, key: &str) -> Option<bool> {
    v.get(key).and_then(Value::as_bool)
}

/// Standard base64 (padding optional), as tokenizer.json stores a precompiled charsmap.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let bytes: Vec<u8> = s
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut n = 0u32;
        for (i, &c) in chunk.iter().enumerate() {
            n |= val(c)? << (18 - 6 * i);
        }
        match chunk.len() {
            4 => out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]),
            3 => out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8]),
            2 => out.push((n >> 16) as u8),
            _ => return None,
        }
    }
    Some(out)
}

fn base64_encode(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A post-processor: what `add_special_tokens` adds around one sequence.
enum Post {
    /// TemplateProcessing's single template: None is the sequence, Some the ids of a special.
    Template(Vec<Option<Vec<u32>>>),
    Around(u32, u32),
    Nothing,
    Sequence(Vec<Post>),
}

impl Post {
    fn from_json(v: &Value) -> Result<Post> {
        let kind = get_str(v, "type").unwrap_or("");
        Ok(match kind {
            "TemplateProcessing" => {
                let specials = v.get("special_tokens").and_then(Value::as_object);
                let mut pieces = Vec::new();
                for p in v
                    .get("single")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("TemplateProcessing without a single template"))?
                {
                    if let Some(s) = p.get("Sequence") {
                        if get_str(s, "id") != Some("A") {
                            return Err(bad("the single template may only use sequence A"));
                        }
                        pieces.push(None);
                    } else if let Some(t) = p.get("SpecialToken") {
                        let id = get_str(t, "id").unwrap_or("");
                        let ids = specials
                            .and_then(|m| m.get(id))
                            .and_then(|s| s.get("ids"))
                            .and_then(Value::as_array)
                            .ok_or_else(|| bad(format!("template special token {id:?} missing")))?
                            .iter()
                            .map(|x| x.as_u64().map(|x| x as u32))
                            .collect::<Option<Vec<u32>>>()
                            .ok_or_else(|| bad("bad template special token ids"))?;
                        pieces.push(Some(ids));
                    } else {
                        return Err(bad("bad template piece"));
                    }
                }
                Post::Template(pieces)
            }
            "BertProcessing" | "RobertaProcessing" => {
                let id = |k: &str| -> Result<u32> {
                    v.get(k)
                        .and_then(Value::as_array)
                        .and_then(|a| a.get(1))
                        .and_then(Value::as_u64)
                        .map(|x| x as u32)
                        .ok_or_else(|| bad(format!("{kind} without {k}")))
                };
                Post::Around(id("cls")?, id("sep")?)
            }
            "ByteLevel" => Post::Nothing,
            "Sequence" => Post::Sequence(
                v.get("processors")
                    .and_then(Value::as_array)
                    .ok_or_else(|| bad("post-processor Sequence without processors"))?
                    .iter()
                    .map(Post::from_json)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(bad(format!("post-processor {other:?} is not supported"))),
        })
    }

    fn apply(&self, ids: Vec<u32>) -> Vec<u32> {
        match self {
            Post::Template(pieces) => {
                let mut out = Vec::with_capacity(ids.len() + 4);
                for p in pieces {
                    match p {
                        None => out.extend_from_slice(&ids),
                        Some(s) => out.extend_from_slice(s),
                    }
                }
                out
            }
            Post::Around(cls, sep) => {
                let mut out = Vec::with_capacity(ids.len() + 2);
                out.push(*cls);
                out.extend_from_slice(&ids);
                out.push(*sep);
                out
            }
            Post::Nothing => ids,
            Post::Sequence(list) => list.iter().fold(ids, |ids, p| p.apply(ids)),
        }
    }
}

/// The token names tokenizer_config.json may set, in the order transformers lists them.
const NAMED: [&str; 7] = [
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
];

/// A token in tokenizer_config.json: a string or {"content": ...}.
fn content(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

pub struct Tokenizer {
    normalizer: Option<Normalizer>,
    pre: Option<PreTokenizer>,
    model: Model,
    post: Option<Post>,
    decoder: Option<Decoder>,
    added: Added,
    vocab_size: usize,
    named: Vec<(String, String)>,
    special_ids: Vec<u32>,
    clean_up: bool,
}

impl Tokenizer {
    /// `<dir>/tokenizer.json` (or a SentencePiece `<dir>/tokenizer.model`) plus
    /// `<dir>/tokenizer_config.json` for the named special tokens, extra special tokens and
    /// clean_up_tokenization_spaces.
    pub fn from_dir(dir: &Path) -> Result<Tokenizer> {
        let cfg_path = dir.join("tokenizer_config.json");
        let cfg: Value = match std::fs::read_to_string(&cfg_path) {
            Ok(s) => {
                serde_json::from_str(&s).map_err(|e| bad(format!("{}: {e}", cfg_path.display())))?
            }
            Err(_) => Value::Object(Default::default()),
        };
        let tj = dir.join("tokenizer.json");
        let sp = dir.join("tokenizer.model");
        let (mut t, spm_named) = if tj.is_file() {
            let s =
                std::fs::read_to_string(&tj).map_err(|e| bad(format!("{}: {e}", tj.display())))?;
            (Tokenizer::from_json(&s)?, Vec::new())
        } else if sp.is_file() {
            let b = std::fs::read(&sp).map_err(|e| bad(format!("{}: {e}", sp.display())))?;
            let built = spm::build(&b, &cfg)?;
            (Tokenizer::from_value(&built.json)?, built.named)
        } else {
            return Err(bad(format!(
                "{} has neither tokenizer.json nor tokenizer.model",
                dir.display()
            )));
        };
        t.configure(&cfg, &spm_named);
        Ok(t)
    }

    /// A tokenizer.json alone (no tokenizer_config.json: special ids are the added tokens
    /// marked special).
    pub fn from_json(text: &str) -> Result<Tokenizer> {
        let j: Value =
            serde_json::from_str(text).map_err(|e| bad(format!("tokenizer.json: {e}")))?;
        Tokenizer::from_value(&j)
    }

    /// A SentencePiece model file's bytes, with an optional tokenizer_config.json.
    pub fn from_spm(model: &[u8], config: Option<&str>) -> Result<Tokenizer> {
        let cfg: Value = match config {
            Some(c) => serde_json::from_str(c).map_err(|e| bad(format!("config: {e}")))?,
            None => Value::Object(Default::default()),
        };
        let built = spm::build(model, &cfg)?;
        let mut t = Tokenizer::from_value(&built.json)?;
        t.configure(&cfg, &built.named);
        Ok(t)
    }

    /// Kept for callers that pass a tokenizer.json path.
    pub fn from_file(path: &str) -> Result<Tokenizer> {
        let s = std::fs::read_to_string(path).map_err(|e| bad(format!("{path}: {e}")))?;
        Tokenizer::from_json(&s)
    }

    fn from_value(j: &Value) -> Result<Tokenizer> {
        if let Some(v) = get_str(j, "version") {
            if v != "1.0" {
                return Err(bad(format!("unknown tokenizer.json version {v:?}")));
            }
        }
        let opt = |k: &str| j.get(k).filter(|v| !v.is_null());
        let normalizer = opt("normalizer").map(Normalizer::from_json).transpose()?;
        let pre = opt("pre_tokenizer")
            .map(PreTokenizer::from_json)
            .transpose()?;
        let model =
            Model::from_json(opt("model").ok_or_else(|| bad("tokenizer.json has no model"))?)?;
        let post = opt("post_processor").map(Post::from_json).transpose()?;
        let decoder = opt("decoder").map(Decoder::from_json).transpose()?;
        let mut tokens = Vec::new();
        for t in j
            .get("added_tokens")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let b = |k: &str, d: bool| get_bool(t, k).unwrap_or(d);
            let special = b("special", false);
            tokens.push(AddedToken {
                content: get_str(t, "content").unwrap_or("").to_string(),
                single_word: b("single_word", false),
                lstrip: b("lstrip", false),
                rstrip: b("rstrip", false),
                normalized: b("normalized", !special),
                special,
            });
        }
        let added = Added::new(
            tokens,
            |c| model.token_to_id(c),
            model.vocab_size(),
            normalizer.as_ref(),
        );
        let overlap = added
            .map
            .keys()
            .filter(|k| model.token_to_id(k).is_some())
            .count();
        let vocab_size = model.vocab_size() + added.map.len() - overlap;
        let mut special_ids: Vec<u32> = added
            .by_id
            .iter()
            .filter(|(_, t)| t.special)
            .map(|(id, _)| *id)
            .collect();
        special_ids.sort_unstable();
        Ok(Tokenizer {
            normalizer,
            pre,
            model,
            post,
            decoder,
            added,
            vocab_size,
            named: Vec::new(),
            special_ids,
            clean_up: false,
        })
    }

    /// Named and extra special tokens and the space cleanup, from tokenizer_config.json, as
    /// transformers 5 reads them. `defaults` fill names the config leaves unset.
    fn configure(&mut self, cfg: &Value, defaults: &[(String, String)]) {
        let mut named: Vec<(String, String)> = Vec::new();
        for k in NAMED {
            match cfg.get(k) {
                Some(v) if !v.is_null() => {
                    if let Some(c) = content(v) {
                        named.push((k.to_string(), c));
                    }
                }
                _ => {
                    if let Some((_, c)) = defaults.iter().find(|(n, _)| n == k) {
                        named.push((k.to_string(), c.clone()));
                    }
                }
            }
        }
        let mut extra: Vec<String> = Vec::new();
        let pick = |k: &str| {
            cfg.get(k).filter(|v| match v {
                Value::Array(a) => !a.is_empty(),
                Value::Object(o) => !o.is_empty(),
                Value::Null => false,
                _ => true,
            })
        };
        match pick("extra_special_tokens").or_else(|| pick("additional_special_tokens")) {
            Some(Value::Array(a)) => extra.extend(a.iter().filter_map(content)),
            Some(Value::Object(o)) => extra.extend(o.values().filter_map(content)),
            _ => {}
        }
        if extra.is_empty() {
            extra.extend(
                defaults
                    .iter()
                    .filter(|(n, _)| n == "additional_special_tokens")
                    .map(|(_, c)| c.clone()),
            );
        }
        let mut seen = std::collections::HashSet::new();
        let mut ids = Vec::new();
        for name in named.iter().map(|(_, c)| c).chain(extra.iter()) {
            if seen.insert(name.clone()) {
                if let Some(id) = self.token_id(name) {
                    ids.push(id);
                }
            }
        }
        self.special_ids = ids;
        self.named = named;
        self.clean_up = cfg
            .get("clean_up_tokenization_spaces")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && !self.model.is_bpe();
    }

    /// Text to ids. Added tokens in the text become their ids; `add_special_tokens` runs the
    /// post-processor (BOS/EOS and the like).
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut splits = self
            .added
            .extract_and_normalize(self.normalizer.as_ref(), text);
        if let Some(p) = &self.pre {
            splits = p.apply(splits);
        }
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        for sp in &splits {
            match sp {
                Split::Text(p) => self.model.tokenize(&p.s, &mut ids),
                Split::Token(id) => ids.push(*id),
            }
        }
        match (&self.post, add_special_tokens) {
            (Some(p), true) => p.apply(ids),
            _ => ids,
        }
    }

    fn tokens(&self, ids: &[u32], skip_special: bool, raw: bool) -> Vec<String> {
        ids.iter()
            .filter_map(|&id| {
                let t = self
                    .added
                    .token(id)
                    .or_else(|| self.model.id_to_token(id))?;
                if skip_special && self.added.special.contains(t) {
                    return None;
                }
                Some(if raw {
                    decoder::escape_token(t)
                } else {
                    t.to_string()
                })
            })
            .collect()
    }

    fn decode_text(&self, ids: &[u32], skip_special: bool, raw: bool) -> String {
        let tokens = self.tokens(ids, skip_special, raw);
        let mut text = match &self.decoder {
            Some(d) => d.chain(tokens, raw).concat(),
            None => tokens.join(" "),
        };
        if self.clean_up {
            for (a, b) in [
                (" .", "."),
                (" ?", "?"),
                (" !", "!"),
                (" ,", ","),
                (" ' ", "'"),
                (" n't", "n't"),
                (" 'm", "'m"),
                (" 's", "'s"),
                (" 've", "'ve"),
                (" 're", "'re"),
            ] {
                if text.contains(a) {
                    text = text.replace(a, b);
                }
            }
        }
        text
    }

    /// Ids to text, as transformers 5 decodes (`skip_special` drops special added tokens).
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        self.decode_text(ids, skip_special, false)
    }

    /// Ids to bytes, keeping bytes that are not (yet) valid UTF-8 as they are, for a stream that
    /// may end inside a character. Equal to `decode` wherever the bytes are valid UTF-8.
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        decoder::unescape(&self.decode_text(ids, skip_special, true))
    }

    /// The id of a token string (an added token's content, or a vocab entry).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.added
            .map
            .get(token)
            .copied()
            .or_else(|| self.model.token_to_id(token))
    }

    /// The token string of an id.
    pub fn id_token(&self, id: u32) -> Option<&str> {
        self.added.token(id).or_else(|| self.model.id_to_token(id))
    }

    /// The vocabulary size with added tokens.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// An added token marked special, or one of the special ids.
    pub fn is_special(&self, id: u32) -> bool {
        self.added.by_id.get(&id).is_some_and(|t| t.special) || self.special_ids.contains(&id)
    }

    /// transformers' all_special_ids: the named tokens, then the extra special tokens.
    pub fn special_ids(&self) -> &[u32] {
        &self.special_ids
    }

    /// A named special token's text: "bos_token", "eos_token", "unk_token", ...
    pub fn named(&self, name: &str) -> Option<&str> {
        self.named
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, c)| c.as_str())
    }

    pub fn eos_id(&self) -> Option<u32> {
        self.named("eos_token").and_then(|t| self.token_id(t))
    }

    pub fn unk_id(&self) -> Option<u32> {
        self.named("unk_token").and_then(|t| self.token_id(t))
    }
}

/// Text from a stream of ids, a piece at a time, as `tokenizers`' `DecodeStream` gives it: a
/// piece is only released once it is valid text, and decoders that look at neighbouring tokens
/// (leading-space stripping, byte fallback) see them.
pub struct DecodeStream {
    skip_special: bool,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl DecodeStream {
    pub fn new(skip_special: bool) -> DecodeStream {
        DecodeStream {
            skip_special,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }

    /// The new text after `id`, if any is ready.
    pub fn step(&mut self, t: &Tokenizer, id: u32) -> Option<String> {
        self.ids.push(id);
        let s = t.decode(&self.ids, self.skip_special);
        if s.len() > self.prefix.len() && !s.ends_with('\u{fffd}') {
            let new = match s.get(self.prefix.len()..) {
                Some(n) if s.starts_with(&self.prefix) => n.to_string(),
                _ => {
                    // the decoder rewrote earlier text: start a fresh window here
                    let n = s.clone();
                    self.ids.clear();
                    self.prefix.clear();
                    self.prefix_index = 0;
                    return Some(n);
                }
            };
            let new_prefix_index = self.ids.len() - self.prefix_index;
            self.ids.drain(..self.prefix_index);
            self.prefix = t.decode(&self.ids, self.skip_special);
            self.prefix_index = new_prefix_index;
            Some(new)
        } else {
            None
        }
    }

    /// Whatever is still held at the end of the stream (an unfinished character shows as U+FFFD).
    pub fn finish(&mut self, t: &Tokenizer) -> String {
        let s = t.decode(&self.ids, self.skip_special);
        let rest = match s.get(self.prefix.len()..) {
            Some(r) if s.starts_with(&self.prefix) => r.to_string(),
            _ => String::new(),
        };
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        rest
    }
}

/// Exposed for the generator-free tests: the Unicode forms this tokenizer uses.
pub fn normalize(s: &str, form: Form) -> String {
    unicode::normalize(s, form)
}

/// Exposed for tests: each text through a tokenizer.json "normalizer" object.
pub fn normalize_json(normalizer: &str, texts: &[&str]) -> Result<Vec<String>> {
    let v: Value = serde_json::from_str(normalizer).map_err(|e| bad(format!("normalizer: {e}")))?;
    let n = Normalizer::from_json(&v)?;
    Ok(texts.iter().map(|t| n.normalize_str(t)).collect())
}

/// Exposed for tests: each text through a tokenizer.json "pre_tokenizer" object, as pieces.
pub fn pre_tokenize_json(pre_tokenizer: &str, texts: &[&str]) -> Result<Vec<Vec<String>>> {
    let v: Value =
        serde_json::from_str(pre_tokenizer).map_err(|e| bad(format!("pre_tokenizer: {e}")))?;
    let p = PreTokenizer::from_json(&v)?;
    Ok(texts
        .iter()
        .map(|t| {
            p.apply(vec![Split::Text(Piece::new(t))])
                .into_iter()
                .filter_map(|s| match s {
                    Split::Text(p) => Some(p.s),
                    Split::Token(_) => None,
                })
                .collect()
        })
        .collect())
}

/// Exposed for tests: the extended grapheme clusters of `s`.
pub fn graphemes(s: &str) -> Vec<&str> {
    unicode::graphemes(s)
}

/// Exposed for tests: the byte ranges a split pattern matches, as Oniguruma would find them.
pub fn split_matches(pattern: &str, text: &str) -> Result<Vec<(usize, usize)>> {
    let s = onig::Splitter::new(pattern).map_err(bad)?;
    Ok(s.find_iter(text))
}

#[allow(dead_code)]
fn _assert_send_sync() {
    fn f<T: Send + Sync>() {}
    f::<Tokenizer>();
}
