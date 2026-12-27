// SPDX-License-Identifier: AGPL-3.0-only
//! A SentencePiece `tokenizer.model` (a protobuf ModelProto, read by hand) turned into the
//! tokenizer.json pipeline transformers 5 builds for it when a model ships no tokenizer.json:
//!   - tokenizer_class LlamaTokenizer(Fast): `LlamaTokenizer` (byte-fallback BPE, Metaspace,
//!     merges from `generate_merges`, BOS added);
//!   - tokenizer_class T5Tokenizer(Fast): `T5Tokenizer` (Unigram, precompiled charsmap,
//!     WhitespaceSplit + Metaspace, `</s>` appended, `<extra_id_N>` sentinels);
//!   - anything else: `SpmConverter.build_tokenizer_from_spm_proto`, which follows the model's
//!     own normalizer spec.

use serde_json::{json, Map, Value};

use super::{bad, base64_encode, get_bool, get_str, Result};

const NORMAL: u64 = 1;
const CONTROL: u64 = 3;
const USER_DEFINED: u64 = 4;

pub struct Piece {
    pub piece: String,
    pub score: f32,
    pub kind: u64,
}

pub struct Proto {
    pub pieces: Vec<Piece>,
    pub model_type: u64,
    pub byte_fallback: bool,
    pub unk_id: i64,
    pub bos_id: i64,
    pub eos_id: i64,
    pub unk_piece: String,
    pub bos_piece: String,
    pub eos_piece: String,
    pub charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .b
                .get(self.at)
                .ok_or_else(|| bad("tokenizer.model: truncated"))?;
            self.at += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("tokenizer.model: bad varint"))
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| bad("tokenizer.model: truncated"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    /// The next field.
    fn field(&mut self) -> Result<Option<Field<'a>>> {
        if self.at >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let (num, wt) = (key >> 3, key & 7);
        Ok(Some(match wt {
            0 => (num, wt, self.varint()?, &[][..]),
            1 => (
                num,
                wt,
                u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()),
                &[][..],
            ),
            2 => {
                let n = self.varint()? as usize;
                (num, wt, 0, self.bytes(n)?)
            }
            5 => (
                num,
                wt,
                u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()) as u64,
                &[][..],
            ),
            _ => return Err(bad(format!("tokenizer.model: wire type {wt}"))),
        }))
    }
}

/// A protobuf field: (number, wire type, varint or fixed value, length-delimited bytes).
type Field<'a> = (u64, u64, u64, &'a [u8]);

fn text(b: &[u8]) -> Result<String> {
    String::from_utf8(b.to_vec()).map_err(|_| bad("tokenizer.model: a string is not UTF-8"))
}

impl Proto {
    pub fn parse(b: &[u8]) -> Result<Proto> {
        let mut p = Proto {
            pieces: Vec::new(),
            model_type: 1,
            byte_fallback: false,
            unk_id: 0,
            bos_id: 1,
            eos_id: 2,
            unk_piece: "<unk>".into(),
            bos_piece: "<s>".into(),
            eos_piece: "</s>".into(),
            charsmap: Vec::new(),
            add_dummy_prefix: true,
            remove_extra_whitespaces: true,
            escape_whitespaces: true,
        };
        let mut r = Reader { b, at: 0 };
        while let Some((num, _, _, data)) = r.field()? {
            match num {
                1 => {
                    let mut piece = Piece {
                        piece: String::new(),
                        score: 0.0,
                        kind: NORMAL,
                    };
                    let mut pr = Reader { b: data, at: 0 };
                    while let Some((n, _, v, d)) = pr.field()? {
                        match n {
                            1 => piece.piece = text(d)?,
                            2 => piece.score = f32::from_bits(v as u32),
                            3 => piece.kind = v,
                            _ => {}
                        }
                    }
                    p.pieces.push(piece);
                }
                2 => {
                    let mut tr = Reader { b: data, at: 0 };
                    while let Some((n, _, v, d)) = tr.field()? {
                        match n {
                            3 => p.model_type = v,
                            35 => p.byte_fallback = v != 0,
                            40 => p.unk_id = v as i64 as i32 as i64,
                            41 => p.bos_id = v as i64 as i32 as i64,
                            42 => p.eos_id = v as i64 as i32 as i64,
                            45 => p.unk_piece = text(d)?,
                            46 => p.bos_piece = text(d)?,
                            47 => p.eos_piece = text(d)?,
                            _ => {}
                        }
                    }
                }
                3 => {
                    let mut nr = Reader { b: data, at: 0 };
                    while let Some((n, _, v, d)) = nr.field()? {
                        match n {
                            2 => p.charsmap = d.to_vec(),
                            3 => p.add_dummy_prefix = v != 0,
                            4 => p.remove_extra_whitespaces = v != 0,
                            5 => p.escape_whitespaces = v != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if p.pieces.is_empty() {
            return Err(bad("tokenizer.model has no pieces"));
        }
        Ok(p)
    }
}

/// What `build` gives the loader: a tokenizer.json value and default special token names.
pub struct Built {
    pub json: Value,
    pub named: Vec<(String, String)>,
}

fn added(content: &str, special: bool, normalized: bool) -> Value {
    json!({"content": content, "single_word": false, "lstrip": false, "rstrip": false,
           "normalized": normalized, "special": special})
}

/// tokenizer_config.json's `added_tokens_decoder` on top of the model's own pieces, as
/// transformers applies it to a .model: its flags (rstrip after `</s>`, say) win, and tokens the
/// .model lacks are appended in id order.
fn with_config_added(mut tokens: Vec<Value>, cfg: &Value) -> Vec<Value> {
    let Some(dec) = cfg.get("added_tokens_decoder").and_then(Value::as_object) else {
        return tokens;
    };
    let mut entries: Vec<(u64, &Value)> = dec
        .iter()
        .filter_map(|(k, v)| k.parse::<u64>().ok().map(|id| (id, v)))
        .collect();
    entries.sort_by_key(|(id, _)| *id);
    for (_, e) in entries {
        let Some(content) = e.get("content").and_then(Value::as_str) else {
            continue;
        };
        let b = |k: &str, d: bool| e.get(k).and_then(Value::as_bool).unwrap_or(d);
        let special = b("special", false);
        let t = json!({"content": content, "single_word": b("single_word", false),
                       "lstrip": b("lstrip", false), "rstrip": b("rstrip", false),
                       "normalized": b("normalized", !special), "special": special});
        match tokens
            .iter_mut()
            .find(|x| x.get("content").and_then(Value::as_str) == Some(content))
        {
            Some(x) => *x = t,
            None => tokens.push(t),
        }
    }
    tokens
}

/// `{piece: id}` in id order, a later duplicate taking the id (as a Python dict does).
fn piece_ids(p: &Proto) -> Vec<(String, u32)> {
    let mut seen: std::collections::HashMap<&str, usize> = Default::default();
    let mut out: Vec<(String, u32)> = Vec::new();
    for (i, pc) in p.pieces.iter().enumerate() {
        match seen.get(pc.piece.as_str()) {
            Some(&at) => out[at].1 = i as u32,
            None => {
                seen.insert(&pc.piece, out.len());
                out.push((pc.piece.clone(), i as u32));
            }
        }
    }
    out
}

fn vocab_object(v: &[(String, u32)]) -> Value {
    let mut m = Map::new();
    for (k, id) in v {
        m.insert(k.clone(), json!(id));
    }
    Value::Object(m)
}

/// transformers' `generate_merges(vocab)`: every split of a piece into two pieces, ordered by
/// the piece's id, then the lengths of the halves, then their ids.
fn generate_merges(vocab: &[(String, u32)], skip: &[String]) -> Vec<Value> {
    let ids: std::collections::HashMap<&str, u32> =
        vocab.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let mut merges: Vec<(u32, usize, usize, u32, u32, &str, &str)> = Vec::new();
    for (piece, id) in vocab {
        if skip.contains(piece) {
            continue;
        }
        let bounds: Vec<usize> = piece.char_indices().map(|(b, _)| b).skip(1).collect();
        for b in bounds {
            let (l, r) = piece.split_at(b);
            if skip.iter().any(|s| s == l || s == r) {
                continue;
            }
            if let (Some(&il), Some(&ir)) = (ids.get(l), ids.get(r)) {
                merges.push((*id, l.chars().count(), r.chars().count(), il, ir, l, r));
            }
        }
    }
    merges.sort_by_key(|m| (m.0, m.1, m.2, m.3, m.4));
    merges.into_iter().map(|m| json!([m.5, m.6])).collect()
}

fn byte_fallback_decoders(add_prefix: bool) -> Value {
    let mut d = vec![
        json!({"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}),
        json!({"type": "ByteFallback"}),
        json!({"type": "Fuse"}),
    ];
    if add_prefix {
        d.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    }
    json!({"type": "Sequence", "decoders": d})
}

fn cfg_str(cfg: &Value, k: &str) -> Option<String> {
    match cfg.get(k) {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Object(o)) => o.get("content").and_then(Value::as_str).map(str::to_string),
        _ => None,
    }
}

/// The pipeline for a SentencePiece model, per tokenizer_config.json's tokenizer_class.
pub fn build(model: &[u8], cfg: &Value) -> Result<Built> {
    let p = Proto::parse(model)?;
    let class = get_str(cfg, "tokenizer_class").unwrap_or("");
    match class {
        "LlamaTokenizer" | "LlamaTokenizerFast" => llama(&p, cfg),
        "T5Tokenizer" | "T5TokenizerFast" => t5(&p, cfg),
        _ => generic(&p, cfg),
    }
}

/// transformers 5 `LlamaTokenizer` from a .model file.
fn llama(p: &Proto, cfg: &Value) -> Result<Built> {
    let add_prefix = get_bool(cfg, "add_prefix_space").unwrap_or(true);
    let legacy = get_bool(cfg, "legacy").unwrap_or(false);
    let unk = cfg_str(cfg, "unk_token").unwrap_or_else(|| "<unk>".into());
    let bos = cfg_str(cfg, "bos_token").unwrap_or_else(|| "<s>".into());
    let eos = cfg_str(cfg, "eos_token").unwrap_or_else(|| "</s>".into());
    let vocab = piece_ids(p);
    let merges = generate_merges(&vocab, &[]);
    let scheme = if !add_prefix {
        "never"
    } else if legacy {
        "always"
    } else {
        "first"
    };
    let mut tokens: Vec<Value> = p
        .pieces
        .iter()
        .filter(|pc| pc.kind == CONTROL || pc.kind == USER_DEFINED)
        .map(|pc| added(&pc.piece, pc.kind == CONTROL, false))
        .collect();
    for t in [&unk, &bos, &eos] {
        tokens.push(added(t, true, false));
    }
    // transformers 5 adds BOS/EOS only when the config asks
    let add_bos = get_bool(cfg, "add_bos_token").unwrap_or(false);
    let add_eos = get_bool(cfg, "add_eos_token").unwrap_or(false);
    let id_of = |t: &str| vocab.iter().find(|(k, _)| k == t).map(|(_, i)| *i);
    let mut single = Vec::new();
    let mut specials = Map::new();
    if add_bos {
        if let Some(id) = id_of(&bos) {
            single.push(json!({"SpecialToken": {"id": bos, "type_id": 0}}));
            specials.insert(
                bos.clone(),
                json!({"id": bos, "ids": [id], "tokens": [bos]}),
            );
        }
    }
    single.push(json!({"Sequence": {"id": "A", "type_id": 0}}));
    if add_eos {
        if let Some(id) = id_of(&eos) {
            single.push(json!({"SpecialToken": {"id": eos, "type_id": 0}}));
            specials.insert(
                eos.clone(),
                json!({"id": eos, "ids": [id], "tokens": [eos]}),
            );
        }
    }
    let json = json!({
        "version": "1.0",
        "added_tokens": with_config_added(tokens, cfg),
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}",
                          "prepend_scheme": scheme, "split": false},
        "post_processor": {"type": "TemplateProcessing", "single": single,
                           "special_tokens": specials},
        "decoder": byte_fallback_decoders(add_prefix),
        "model": {"type": "BPE", "vocab": vocab_object(&vocab), "merges": merges,
                  "fuse_unk": true, "byte_fallback": true, "unk_token": unk},
    });
    Ok(Built {
        json,
        named: vec![
            ("unk_token".into(), unk.clone()),
            ("bos_token".into(), bos.clone()),
            ("eos_token".into(), eos.clone()),
        ]
        .into_iter()
        .chain(extras(p, true))
        .collect(),
    })
}

/// transformers 5 `T5Tokenizer` from a .model file.
fn t5(p: &Proto, cfg: &Value) -> Result<Built> {
    let extra_ids = cfg.get("extra_ids").and_then(Value::as_u64).unwrap_or(100);
    let eos = cfg_str(cfg, "eos_token").unwrap_or_else(|| "</s>".into());
    let unk = cfg_str(cfg, "unk_token").unwrap_or_else(|| "<unk>".into());
    let pad = cfg_str(cfg, "pad_token").unwrap_or_else(|| "<pad>".into());
    let mut vocab: Vec<Value> = p
        .pieces
        .iter()
        .map(|pc| json!([pc.piece, pc.score as f64]))
        .collect();
    let mut extra: Vec<String> = Vec::new();
    for i in (0..extra_ids).rev() {
        let t = format!("<extra_id_{i}>");
        vocab.push(json!([t, 0.0]));
    }
    for i in 0..extra_ids {
        extra.push(format!("<extra_id_{i}>"));
    }
    let mut tokens: Vec<Value> = p
        .pieces
        .iter()
        .filter(|pc| pc.kind == CONTROL)
        .map(|pc| added(&pc.piece, true, false))
        .collect();
    for t in [&eos, &unk, &pad] {
        tokens.push(added(t, true, false));
    }
    for t in &extra {
        tokens.push(added(t, true, false));
    }
    let eos_id = vocab
        .iter()
        .position(|v| v[0].as_str() == Some(eos.as_str()))
        .ok_or_else(|| bad("T5 tokenizer.model has no eos piece"))?;
    let mut normalizers = Vec::new();
    if !p.charsmap.is_empty() {
        normalizers.push(
            json!({"type": "Precompiled", "precompiled_charsmap": base64_encode(&p.charsmap)}),
        );
    }
    let json = json!({
        "version": "1.0",
        "added_tokens": with_config_added(tokens, cfg),
        "normalizer": if normalizers.is_empty() { Value::Null } else { normalizers.remove(0) },
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true}]},
        "post_processor": {"type": "TemplateProcessing",
            "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}],
            "special_tokens": {"</s>": {"id": "</s>", "ids": [eos_id], "tokens": ["</s>"]}}},
        "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true},
        "model": {"type": "Unigram", "unk_id": 2, "vocab": vocab, "byte_fallback": false},
    });
    let mut named = vec![
        ("eos_token".to_string(), eos),
        ("unk_token".to_string(), unk),
        ("pad_token".to_string(), pad),
    ];
    named.extend(extras(p, false));
    named.extend(
        extra
            .into_iter()
            .map(|e| ("additional_special_tokens".to_string(), e)),
    );
    Ok(Built { json, named })
}

/// The extra special tokens transformers reports for a .model: control pieces, and for Llama
/// the user-defined ones too, in piece order.
fn extras(p: &Proto, user_defined: bool) -> Vec<(String, String)> {
    p.pieces
        .iter()
        .filter(|pc| pc.kind == CONTROL || (user_defined && pc.kind == USER_DEFINED))
        .map(|pc| ("additional_special_tokens".to_string(), pc.piece.clone()))
        .collect()
}

/// `SpmConverter.build_tokenizer_from_spm_proto`.
fn generic(p: &Proto, cfg: &Value) -> Result<Built> {
    let legacy = get_bool(cfg, "legacy").unwrap_or(true);
    let user_defined: Vec<&str> = p
        .pieces
        .iter()
        .filter(|pc| pc.kind == USER_DEFINED)
        .map(|pc| pc.piece.as_str())
        .collect();
    let unk_piece = p.unk_piece.clone();
    let model = if p.model_type == 2 {
        let vocab = piece_ids(p);
        // only normal pieces merge, ranked by score, then id
        let mut normal: std::collections::HashMap<&str, (f32, usize)> = Default::default();
        for (i, pc) in p.pieces.iter().enumerate() {
            if pc.kind == NORMAL {
                normal.insert(&pc.piece, (pc.score, i));
            }
        }
        let mut ranked: Vec<(f32, usize, &str, &str)> = Vec::new();
        for (tok, &(score, id)) in &normal {
            for (b, _) in tok.char_indices().skip(1) {
                let (l, r) = tok.split_at(b);
                if normal.contains_key(l) && normal.contains_key(r) {
                    ranked.push((score, id, l, r));
                }
            }
        }
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(b.2))
                .then(a.3.cmp(b.3))
        });
        let merges: Vec<Value> = ranked.iter().map(|m| json!([m.2, m.3])).collect();
        json!({"type": "BPE", "vocab": vocab_object(&vocab), "merges": merges, "unk_token": unk_piece,
               "fuse_unk": true, "byte_fallback": p.byte_fallback, "ignore_merges": !user_defined.is_empty()})
    } else if p.model_type == 1 {
        let vocab: Vec<Value> = p
            .pieces
            .iter()
            .map(|pc| json!([pc.piece, pc.score as f64]))
            .collect();
        json!({"type": "Unigram", "vocab": vocab, "unk_id": p.unk_id, "byte_fallback": p.byte_fallback})
    } else {
        return Err(bad(format!(
            "tokenizer.model: model type {} (word/char) is not supported",
            p.model_type
        )));
    };
    let mut norms = Vec::new();
    if !p.charsmap.is_empty() {
        norms.push(
            json!({"type": "Precompiled", "precompiled_charsmap": base64_encode(&p.charsmap)}),
        );
    }
    if p.remove_extra_whitespaces {
        norms.push(json!({"type": "Replace", "pattern": {"Regex": r"\A +| +\z"}, "content": ""}));
        norms.push(json!({"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}));
    }
    if p.escape_whitespaces {
        norms.push(json!({"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"}));
    }
    if p.add_dummy_prefix && legacy {
        norms.push(json!({"type": "Replace", "pattern": {"Regex": "\\A\u{2581}"}, "content": "\u{2581}\u{2581}"}));
    }
    let mut pres = Vec::new();
    if p.add_dummy_prefix {
        pres.push(json!({"type": "Metaspace", "replacement": "\u{2581}",
                         "prepend_scheme": if legacy { "always" } else { "first" }, "split": false}));
    }
    if !user_defined.is_empty() {
        let mut ud: Vec<&str> = user_defined.clone();
        ud.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let pattern: Vec<String> = ud.iter().map(|s| python_re_escape(s)).collect();
        pres.push(
            json!({"type": "Split", "pattern": {"Regex": pattern.join("|")},
                         "behavior": "Isolated", "invert": false}),
        );
    }
    let mut decs =
        vec![json!({"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "})];
    if p.byte_fallback {
        decs.push(json!({"type": "ByteFallback"}));
    }
    if p.add_dummy_prefix {
        decs.push(json!({"type": "Fuse"}));
        decs.push(json!({"type": "Strip", "content": " ", "start": 1, "stop": 0}));
    } else if p.byte_fallback {
        decs.push(json!({"type": "Fuse"}));
    }
    // the backend's added tokens: control pieces, then the named ones (user-defined pieces are
    // left to the Split above)
    let mut tokens: Vec<Value> = p
        .pieces
        .iter()
        .filter(|pc| pc.kind == CONTROL)
        .map(|pc| added(&pc.piece, true, false))
        .collect();
    let mut named = Vec::new();
    if p.bos_id >= 0 {
        named.push(("bos_token".to_string(), p.bos_piece.clone()));
    }
    if p.eos_id >= 0 {
        named.push(("eos_token".to_string(), p.eos_piece.clone()));
    }
    if p.unk_id >= 0 {
        named.push(("unk_token".to_string(), p.unk_piece.clone()));
    }
    for (k, c) in named.iter_mut() {
        if let Some(v) = cfg_str(cfg, k) {
            *c = v;
        }
        tokens.push(added(c, true, false));
    }
    named.extend(extras(p, false));
    let json = json!({
        "version": "1.0",
        "added_tokens": with_config_added(tokens, cfg),
        "normalizer": {"type": "Sequence", "normalizers": norms},
        "pre_tokenizer": if pres.is_empty() { Value::Null } else { json!({"type": "Sequence", "pretokenizers": pres}) },
        "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": decs},
        "model": model,
    });
    Ok(Built { json, named })
}

/// Python's `re.escape` (3.7+): escapes regex metacharacters and whitespace.
fn python_re_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if "()[]{}?*+-|^$\\.&~# \t\n\r\u{b}\u{c}".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}
