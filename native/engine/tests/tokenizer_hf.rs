// SPDX-License-Identifier: AGPL-3.0-only
//! The Rust tokenizer against Hugging Face `tokenizers` / transformers.
//!
//! tests/data/tokenizers/ holds small tokenizers covering every component, with the ids and text
//! Python gives for a hard corpus (scripts/gen_tokenizer_fixtures.py fixtures writes them).
//! BRAHMA_TOKENIZER_DIRS (colon-separated) adds real model folders, or folders of them, that hold a
//! brahma_tokref.json from `scripts/gen_tokenizer_fixtures.py ref DIR...`.
use brahma_engine::tokenizer::Tokenizer;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn opt_id(v: &Value) -> Option<u32> {
    v.as_u64().map(|x| x as u32)
}

/// Compares one folder; returns the mismatch messages.
fn check(dir: &Path, want: &Value, texts: &[String]) -> Vec<String> {
    let name = dir.display().to_string();
    let t = match Tokenizer::from_dir(dir) {
        Ok(t) => t,
        Err(e) => return vec![format!("{name}: load failed: {}", e.0)],
    };
    let mut bad = Vec::new();
    let mut note = |m: String| {
        if bad.len() < 40 {
            bad.push(format!("{name}: {m}"));
        }
    };
    if t.vocab_size() as u64 != want["vocab_size"].as_u64().unwrap() {
        note(format!(
            "vocab_size {} want {}",
            t.vocab_size(),
            want["vocab_size"]
        ));
    }
    let mut sp = ids(&want["special_ids"]);
    sp.sort_unstable();
    sp.dedup();
    let mut got_sp = t.special_ids().to_vec();
    got_sp.sort_unstable();
    if got_sp != sp {
        note(format!("special_ids {got_sp:?} want {sp:?}"));
    }
    if t.eos_id() != opt_id(&want["eos_id"]) {
        note(format!("eos_id {:?} want {}", t.eos_id(), want["eos_id"]));
    }
    if t.unk_id() != opt_id(&want["unk_id"]) {
        note(format!("unk_id {:?} want {}", t.unk_id(), want["unk_id"]));
    }
    for pair in want["id_to_token"].as_array().unwrap() {
        let id = pair[0].as_u64().unwrap() as u32;
        let tok = pair[1].as_str();
        if t.id_token(id) != tok {
            note(format!("id_token({id}) {:?} want {tok:?}", t.id_token(id)));
        }
        if let Some(s) = tok {
            let back = opt_id(&pair[2]);
            if t.token_id(s) != back {
                note(format!("token_id({s:?}) {:?} want {back:?}", t.token_id(s)));
            }
        }
    }
    let enc = want["encode"].as_array().unwrap();
    let enc_sp = want["encode_special"].as_array().unwrap();
    for (i, text) in texts.iter().enumerate() {
        let w = &enc[i];
        let got = t.encode(text, false);
        if !same_ids(w, &got) {
            note(format!("encode {text:?}\n  want {w}\n  got  {got:?}"));
        }
        let w = if enc_sp[i].is_null() { w } else { &enc_sp[i] };
        let got = t.encode(text, true);
        if !same_ids(w, &got) {
            note(format!(
                "encode+special {text:?}\n  want {w}\n  got  {got:?}"
            ));
        }
    }
    let seqs = want["decode_ids"].as_array().unwrap();
    let dec = want["decode"].as_array().unwrap();
    let dec_skip = want["decode_skip"].as_array().unwrap();
    for (i, s) in seqs.iter().enumerate() {
        let s = ids(s);
        for (skip, w) in [(false, &dec[i]), (true, &dec_skip[i])] {
            let w = w.as_str().unwrap();
            let got = t.decode(&s, skip);
            if got != w {
                note(format!(
                    "decode(skip={skip}) {s:?}\n  want {w:?}\n  got  {got:?}"
                ));
            }
            // byte tokens that do not make UTF-8 decode to U+FFFD per token in text; the bytes
            // stay raw for streaming, so only clean text must match
            if !w.contains('\u{fffd}') && String::from_utf8_lossy(&t.decode_bytes(&s, skip)) != w {
                note(format!("decode_bytes(skip={skip}) {s:?} differs from text"));
            }
        }
    }
    bad
}

fn fixture_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/tokenizers")
}

fn read_json(p: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn fixtures_match_python() {
    let root = fixture_root();
    let texts: Vec<String> = serde_json::from_value(read_json(&root.join("corpus.json"))).unwrap();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.join("expected.json").is_file())
        .collect();
    dirs.sort();
    assert!(dirs.len() >= 30, "fixtures missing in {}", root.display());
    let mut bad = Vec::new();
    for d in &dirs {
        bad.extend(check(d, &read_json(&d.join("expected.json")), &texts));
    }
    assert!(
        bad.is_empty(),
        "{} mismatches:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn model_dirs_match_python() {
    let Ok(list) = std::env::var("BRAHMA_TOKENIZER_DIRS") else {
        return;
    };
    let mut dirs = Vec::new();
    for d in list.split(':').filter(|s| !s.is_empty()) {
        let d = PathBuf::from(d);
        if d.join("brahma_tokref.json").is_file() {
            dirs.push(d);
        } else if let Ok(rd) = std::fs::read_dir(&d) {
            let mut sub: Vec<PathBuf> = rd
                .map(|e| e.unwrap().path())
                .filter(|p| p.join("brahma_tokref.json").is_file())
                .collect();
            sub.sort();
            dirs.extend(sub);
        }
    }
    assert!(
        !dirs.is_empty(),
        "no brahma_tokref.json under BRAHMA_TOKENIZER_DIRS"
    );
    let mut bad = Vec::new();
    for d in &dirs {
        let want = read_json(&d.join("brahma_tokref.json"));
        let texts: Vec<String> = serde_json::from_value(want["texts"].clone()).unwrap();
        bad.extend(check(d, &want, &texts));
        eprintln!("checked {}", d.display());
    }
    assert!(
        bad.is_empty(),
        "{} mismatches:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

#[test]
fn long_prompt_is_fast() {
    let root = fixture_root();
    let texts: Vec<String> = serde_json::from_value(read_json(&root.join("corpus.json"))).unwrap();
    let joined = texts.join(" ");
    for case in [
        "bpe_llama3",
        "bpe_llama2_legacy",
        "unigram_metaspace",
        "wordpiece_bert",
    ] {
        let t = Tokenizer::from_dir(&root.join(case)).unwrap();
        let mut text = String::new();
        while t.encode(&text, false).len() < 32_000 {
            text.push_str(&joined);
            text.push('\n');
        }
        // a fresh tokenizer, so the word cache starts empty
        let t = Tokenizer::from_dir(&root.join(case)).unwrap();
        let start = Instant::now();
        let n = t.encode(&text, false).len();
        let took = start.elapsed();
        eprintln!("{case}: {n} tokens in {took:?}");
        // generous for a debug build on a shared machine; release is a few ms
        assert!(took.as_secs_f64() < 5.0, "{case}: {n} tokens took {took:?}");
        let back = t.decode(&t.encode(&text, false), false);
        assert!(!back.is_empty());
    }
}

#[test]
fn tokenizer_is_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<Tokenizer>();
}

/// Every code point's membership in the character classes model split patterns use, against
/// Oniguruma (tests/data/tokenizers/classes.json).
#[test]
fn regex_classes_match_oniguruma() {
    let want = read_json(&fixture_root().join("classes.json"));
    let cps: Vec<char> = (0..0x11_0000u32).filter_map(char::from_u32).collect();
    let text: String = cps.iter().collect();
    let mut bad = Vec::new();
    for (pattern, ranges) in want.as_object().unwrap() {
        let matches = match brahma_engine::tokenizer::split_matches(pattern, &text) {
            Ok(m) => m,
            Err(e) => {
                bad.push(format!("{pattern}: {}", e.0));
                continue;
            }
        };
        let mut got: Vec<[u32; 2]> = Vec::new();
        for (s, e) in matches {
            for c in text[s..e].chars() {
                let c = c as u32;
                match got.last_mut() {
                    Some(r) if r[1] + 1 == c || (r[1] == 0xD7FF && c == 0xE000) => r[1] = c,
                    _ => got.push([c, c]),
                }
            }
        }
        let want: Vec<[u32; 2]> = serde_json::from_value(ranges.clone()).unwrap();
        if got != want {
            let diff: Vec<String> = got
                .iter()
                .filter(|r| !want.contains(r))
                .chain(want.iter().filter(|r| !got.contains(r)))
                .take(8)
                .map(|r| format!("{:X}-{:X}", r[0], r[1]))
                .collect();
            bad.push(format!("{pattern}: ranges differ near {diff:?}"));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Expected ids in full, or as the generator's hash of "1,2,3" (FNV-1a 64, 16 hex digits).
fn same_ids(want: &Value, got: &[u32]) -> bool {
    match want.as_str() {
        Some(hash) => {
            let text: Vec<String> = got.iter().map(u32::to_string).collect();
            format!("{:016x}", fnv64(text.join(",").as_bytes())) == hash
        }
        None => ids(want) == got,
    }
}

fn fnv64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3);
    }
    h
}

/// Every code point through each normalizer alone, against `tokenizers`
/// (tests/data/tokenizers/normalizers.json holds a count and a hash of the changes).
#[test]
fn normalizers_match_per_code_point() {
    let want = read_json(&fixture_root().join("normalizers.json"));
    let chars: Vec<char> = (0..0x11_0000u32).filter_map(char::from_u32).collect();
    let owned: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    let strs: Vec<&str> = owned.iter().map(String::as_str).collect();
    let mut bad = Vec::new();
    for case in want.as_array().unwrap() {
        let mut j = case[0].clone();
        if let Some(model) = j["precompiled_charsmap"]
            .as_str()
            .filter(|s| s.ends_with(".model"))
        {
            let b = std::fs::read(fixture_root().join(model)).unwrap();
            j["precompiled_charsmap"] = Value::String(base64(&spm_charsmap(&b)));
        }
        let j = j.to_string();
        let mut buf = Vec::new();
        let mut count = 0u64;
        let outs = brahma_engine::tokenizer::normalize_json(&j, &strs).unwrap();
        for ((c, s), o) in chars.iter().zip(&strs).zip(outs) {
            if o != *s {
                count += 1;
                buf.extend_from_slice(format!("{}:{o}\n", *c as u32).as_bytes());
            }
        }
        let hash = format!("{:016x}", fnv64(&buf));
        if count != case[1].as_u64().unwrap() || hash != case[2].as_str().unwrap() {
            let name: String = j.chars().take(120).collect();
            bad.push(format!(
                "{name}: {count} changed, hash {hash}; want {} {}",
                case[1], case[2]
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn varint(b: &[u8], i: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let x = b[*i];
        *i += 1;
        v |= u64::from(x & 0x7f) << shift;
        if x < 0x80 {
            return v;
        }
        shift += 7;
    }
}

/// The fields of one protobuf message: (field number, bytes for length-delimited ones).
fn proto_fields(b: &[u8]) -> Vec<(u64, &[u8])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i);
        match key & 7 {
            0 => {
                varint(b, &mut i);
            }
            1 => i += 8,
            5 => i += 4,
            2 => {
                let n = varint(b, &mut i) as usize;
                out.push((key >> 3, &b[i..i + n]));
                i += n;
            }
            w => panic!("wire type {w}"),
        }
    }
    out
}

/// normalizer_spec (field 3) . precompiled_charsmap (field 2) of a SentencePiece model.
fn spm_charsmap(model: &[u8]) -> Vec<u8> {
    let spec = proto_fields(model)
        .into_iter()
        .find(|f| f.0 == 3)
        .unwrap()
        .1;
    proto_fields(spec)
        .into_iter()
        .find(|f| f.0 == 2)
        .unwrap()
        .1
        .to_vec()
}

fn base64(b: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for c in b.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                s.push(A[(n >> (18 - 6 * k)) as usize & 63] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

/// "a" + each code point + "a" through each pre-tokenizer, against `tokenizers`
/// (tests/data/tokenizers/pre_tokenizers.json holds a count and a hash of the splits).
#[test]
fn pre_tokenizers_match_per_code_point() {
    let want = read_json(&fixture_root().join("pre_tokenizers.json"));
    let chars: Vec<char> = (0..0x11_0000u32).filter_map(char::from_u32).collect();
    let owned: Vec<String> = chars.iter().map(|c| format!("a{c}a")).collect();
    let strs: Vec<&str> = owned.iter().map(String::as_str).collect();
    let mut bad = Vec::new();
    for case in want.as_array().unwrap() {
        let j = case[0].to_string();
        let mut buf = Vec::new();
        let mut count = 0u64;
        let outs = brahma_engine::tokenizer::pre_tokenize_json(&j, &strs).unwrap();
        for ((c, s), pieces) in chars.iter().zip(&strs).zip(outs) {
            if pieces.len() != 1 || pieces[0] != *s {
                count += 1;
                buf.extend_from_slice(
                    format!("{}:{}\n", *c as u32, pieces.join("\u{1}")).as_bytes(),
                );
            }
        }
        let hash = format!("{:016x}", fnv64(&buf));
        if count != case[1].as_u64().unwrap() || hash != case[2].as_str().unwrap() {
            bad.push(format!(
                "{j}: {count} split, hash {hash}; want {} {}",
                case[1], case[2]
            ));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
