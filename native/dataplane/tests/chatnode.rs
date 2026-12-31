// SPDX-License-Identifier: AGPL-3.0-only
//! The node's chats end to end: a tiny converted model written to a folder (arch.json,
//! dense.safetensors, experts, a byte-level BPE tokenizer and a chat template), opened by
//! `NodeChats`, and replies run through it: events in hfengine's shapes, greedy text that is the
//! same every time, prompts with the ids the Python node's template path gave (Qwen3's chat
//! template, tools, resumed replies), stop strings, cancellation, raw prompts, refusals, and the
//! same model served
//! by brahma-expertd's control channel (`chat_models`, `generate`), its experts on another
//! expertd of the mesh (`chat_mesh`).

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::chat::node::{ExpertSource, Experts};
use brahma_dataplane::chat::node::{ModelSpec, NodeChats, Settings};
use brahma_dataplane::chat::{ChatError, ChatRequest, ChatService};
use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd;
use brahma_dataplane::store::ExpertWeights;
use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

const HIDDEN: usize = 32;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const EXPERTS: usize = 8;
const FFN: usize = 16;
/// 256 byte tokens, then the special ones
const SPECIAL: [&str; 3] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"];
const VOCAB: usize = 256 + SPECIAL.len();
const IM_END: u32 = 258;

/// Every expert from the model's own files: a node that holds the whole model.
struct FolderExperts {
    threads: usize,
    budget: usize,
}

impl ExpertSource for FolderExperts {
    fn experts(&self, _spec: &ModelSpec, folder: &Folder) -> Result<Experts, String> {
        Ok(Experts {
            remote: Arc::new(DiskExperts::new(
                folder,
                brahma_kernels::matrix::Dtype::F32,
                self.budget,
                self.threads,
            )),
            ledger: None,
        })
    }
}

/// Deterministic numbers in [-scale, scale).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(scale)).collect()
    }
    fn norm(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| 1.0 + self.next(0.2)).collect()
    }
}

/// GPT-2's byte-to-character table, as byte-level BPE vocabularies spell bytes.
fn byte_chars() -> Vec<char> {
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
    let mut out = vec![' '; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

/// A safetensors file: `tensors` as F32, and `meta`.
fn safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)], meta: Value) {
    let mut head = Map::new();
    head.insert("__metadata__".into(), meta);
    let mut data = Vec::new();
    for (name, shape, v) in tensors {
        let a = data.len();
        for x in v {
            data.extend_from_slice(&x.to_le_bytes());
        }
        head.insert(
            name.clone(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [a, data.len()]}),
        );
    }
    let h = Value::Object(head).to_string().into_bytes();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// A tiny qwen2_moe-style model folder: every layer MoE, top-2 of EXPERTS, random weights.
fn write_model(dir: &Path, name: &str, seed: u64) {
    let mut r = Lcg(seed);
    std::fs::create_dir_all(dir.join("experts")).unwrap();
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    let arch = json!({"model_type": "qwen2_moe", "hidden": HIDDEN, "layers": LAYERS, "heads": HEADS,
        "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "vocab": VOCAB, "experts": EXPERTS, "top_k": 2,
        "ffn": FFN, "rms_eps": 1e-6, "router": "softmax_topk", "norm_topk": false, "qk_norm": "none",
        "shared": false, "moe_layers": (0..LAYERS).collect::<Vec<_>>(), "name": name});
    std::fs::write(dir.join("arch.json"), arch.to_string()).unwrap();

    let mut tensors = Vec::new();
    let mut layers = Vec::new();
    let put = |tensors: &mut Vec<(String, Vec<usize>, Vec<f32>)>,
               key: String,
               shape: Vec<usize>,
               v: Vec<f32>| {
        tensors.push((key.clone(), shape, v));
        json!({"t": key})
    };
    for l in 0..LAYERS {
        let q = HEADS * HEAD_DIM;
        let kv = KV_HEADS * HEAD_DIM;
        let mut d = Map::new();
        for (k, shape, v) in [
            ("n1", vec![HIDDEN], r.norm(HIDDEN)),
            ("n2", vec![HIDDEN], r.norm(HIDDEN)),
            ("wq", vec![q, HIDDEN], r.vec(q * HIDDEN, 0.2)),
            ("wk", vec![kv, HIDDEN], r.vec(kv * HIDDEN, 0.2)),
            ("wv", vec![kv, HIDDEN], r.vec(kv * HIDDEN, 0.2)),
            ("wo", vec![HIDDEN, q], r.vec(HIDDEN * q, 0.2)),
            ("bq", vec![q], r.vec(q, 0.2)),
            ("bk", vec![kv], r.vec(kv, 0.2)),
            ("bv", vec![kv], r.vec(kv, 0.2)),
            (
                "router",
                vec![EXPERTS, HIDDEN],
                r.vec(EXPERTS * HIDDEN, 0.2),
            ),
        ] {
            let t = put(&mut tensors, format!("layers/{l}/{k}"), shape, v);
            d.insert(k.into(), t);
        }
        for k in ["bo", "q_norm", "k_norm"] {
            d.insert(k.into(), json!({"v": null}));
        }
        layers.push(json!({"d": d}));
    }
    let inv: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / HEAD_DIM as f32))
        .collect();
    let mut root = Map::new();
    root.insert("layers".into(), json!({"l": layers}));
    root.insert(
        "embed".into(),
        put(
            &mut tensors,
            "embed".into(),
            vec![VOCAB, HIDDEN],
            r.vec(VOCAB * HIDDEN, 0.2),
        ),
    );
    root.insert(
        "norm".into(),
        put(&mut tensors, "norm".into(), vec![HIDDEN], r.norm(HIDDEN)),
    );
    root.insert(
        "inv_freq".into(),
        put(&mut tensors, "inv_freq".into(), vec![HEAD_DIM / 2], inv),
    );
    root.insert(
        "lm_head".into(),
        put(
            &mut tensors,
            "lm_head".into(),
            vec![VOCAB, HIDDEN],
            r.vec(VOCAB * HIDDEN, 0.2),
        ),
    );
    root.insert("rope_scale".into(), json!({"v": 1.0}));
    let tree = json!({"d": root}).to_string();
    safetensors(
        &dir.join("dense.safetensors"),
        &tensors,
        json!({"format": "brahma-dense-v1", "brahma.tree": tree}),
    );

    for l in 0..LAYERS {
        for e in 0..EXPERTS {
            let mut b = brahma_kernels::safetensors::expert_header(HIDDEN, FFN);
            for x in r.vec(3 * FFN * HIDDEN, 0.2) {
                b.extend_from_slice(&half::f16::from_f32(x).to_bits().to_le_bytes());
            }
            std::fs::write(
                dir.join("experts").join(format!("L{l}.E{e}.safetensors")),
                b,
            )
            .unwrap();
        }
    }

    let chars = byte_chars();
    let mut vocab = Map::new();
    for (b, c) in chars.iter().enumerate() {
        vocab.insert(c.to_string(), json!(b));
    }
    let added: Vec<Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(i, s)| {
            vocab.insert(s.to_string(), json!(256 + i));
            json!({"id": 256 + i, "content": s, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let tok = json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "vocab": vocab, "merges": []}});
    std::fs::write(dir.join("tokenizer/tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer/tokenizer_config.json"),
        json!({"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer/chat_template.jinja"),
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n\
         {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        json!({"eos_token_id": IM_END, "temperature": 0.6}).to_string(),
    )
    .unwrap();
}

fn settings() -> Settings {
    Settings {
        threads: 2,
        max_sessions: 4,
        prompt_chunk_ms: 0.0,
        prefix_cache_bytes: 8 << 20,
        ..Settings::default()
    }
}

fn chats(dir: &Path, name: &str) -> NodeChats {
    chats_with(dir, name, settings())
}

fn chats_with(dir: &Path, name: &str, settings: Settings) -> NodeChats {
    let c = NodeChats::new(
        7,
        settings,
        Arc::new(FolderExperts {
            threads: 1,
            budget: 1 << 26,
        }),
    );
    let names = c
        .set_models(&[ModelSpec {
            dir: dir.to_path_buf(),
            name: name.into(),
            ns: String::new(),
            primary: true,
            away: false,
        }])
        .unwrap();
    assert_eq!(names, vec![name.to_string()]);
    c
}

fn request(v: Value) -> ChatRequest {
    ChatRequest::from_json(&v).unwrap()
}

/// Every event of a reply, in order.
fn events(c: &NodeChats, req: ChatRequest) -> Vec<Value> {
    let mut h = c.start(req).unwrap();
    let mut out = Vec::new();
    while let Some(ev) = h.events.blocking_recv() {
        out.push(ev);
    }
    out
}

fn result(evs: &[Value]) -> &Value {
    let last = evs.last().unwrap();
    assert_eq!(last["type"], "result", "{last}");
    last
}

fn hello() -> Value {
    json!({"messages": [{"role": "system", "content": "Be brief."},
                        {"role": "user", "content": "Hello there, how are you?"}],
           "max_new": 12, "temperature": 0, "token_ids": true})
}

#[test]
fn a_reply_streams_in_hfengines_shapes_and_greedy_text_repeats() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Chat", 3);
    let c = chats(d.path(), "Tiny Chat");
    let evs = events(&c, request(hello()));
    assert_eq!(evs[0]["type"], "prefill", "{}", evs[0]);
    let r = result(&evs);
    let tokens: Vec<&Value> = evs
        .iter()
        .filter(|e| e["type"] == "token" && !e["id"].is_null())
        .collect();
    assert_eq!(r["new_tokens"], json!(tokens.len()));
    // the first token's time is the prompt's, and no part of the decode speed
    let steps = r["token_latency_s"].as_array().unwrap().len();
    assert_eq!(steps, tokens.len() - 1);
    assert!(r["prefill_tok_s"].as_f64().unwrap() > 0.0, "{r}");
    assert_eq!(r["token_ids"].as_array().unwrap().len(), tokens.len());
    let streamed: String = evs
        .iter()
        .filter(|e| e["type"] == "token")
        .map(|e| e["text"].as_str().unwrap())
        .collect();
    assert_eq!(r["text"], json!(streamed));
    for (i, t) in tokens.iter().enumerate() {
        assert_eq!(t["step"], json!(i));
        assert!(t["calls"].is_array());
    }
    assert!(
        ["eos", "length"].contains(&r["stop"].as_str().unwrap()),
        "{r}"
    );
    assert_eq!(r["node"], 7);
    assert_eq!(r["model"], "Tiny Chat");
    assert_eq!(r["privacy"]["mode"], "private");
    assert_eq!(evs[0]["tokens"], r["prompt_tokens"]);
    // the prompt as the chat template renders it, encoded by the Rust tokenizer
    let ids = r["prompt_ids"].as_array().unwrap();
    assert_eq!(ids[0], json!(257)); // <|im_start|>
    assert_eq!(ids[ids.len() - 1], json!(10)); // "\n": its byte's token
                                               // greedy: the same text again, and the prompt's start from the prefix cache
    let again = events(&c, request(hello()));
    let r2 = result(&again);
    assert_eq!(r2["text"], r["text"]);
    assert_eq!(r2["token_ids"], r["token_ids"]);
}

/// Qwen3's chat template (tests/fixtures/qwen3-template) renders here to the same prompt ids
/// the Python node's path gave for the same requests: hfengine.HFEngine.encode over transformers'
/// apply_chat_template, tools checked and sorted (toolgrammar.check_tools, _canonicalize_tools),
/// a resumed reply continued (cases.json, written by that code before it was deleted).
#[test]
fn prompts_get_the_ids_of_the_python_template_path() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3-template");
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Qwen3", 3);
    std::fs::copy(
        fixture.join("chat_template.jinja"),
        d.path().join("tokenizer/chat_template.jinja"),
    )
    .unwrap();
    let c = chats(d.path(), "Tiny Qwen3");
    let cases: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture.join("cases.json")).unwrap())
            .unwrap();
    let cases = cases["cases"].as_array().unwrap();
    assert!(cases.len() >= 7);
    for case in cases {
        let mut req = json!({"max_new": 1, "temperature": 0, "token_ids": true});
        for k in ["messages", "prompt", "tools", "resume"] {
            if let Some(v) = case.get(k) {
                req[k] = v.clone();
            }
        }
        let evs = events(&c, request(req));
        let r = result(&evs);
        assert_eq!(r["prompt_ids"], case["ids"], "{}", case["name"]);
    }
}

#[test]
fn a_tool_catalog_gives_the_same_prompt_in_any_order() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3-template");
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Qwen3", 3);
    std::fs::copy(
        fixture.join("chat_template.jinja"),
        d.path().join("tokenizer/chat_template.jinja"),
    )
    .unwrap();
    let c = chats(d.path(), "Tiny Qwen3");
    let tool = |name: &str| {
        json!({"type": "function", "function": {"name": name, "description": "d",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                           "required": ["city"]}}})
    };
    // the same catalog with its tools, and the keys in each, in another order
    let a = json!([tool("get_weather"), tool("add"), tool("search")]);
    let b: Value = serde_json::from_str(
        r#"[{"function": {"parameters": {"required": ["city"], "type": "object",
              "properties": {"city": {"type": "string"}}}, "name": "search", "description": "d"},
             "type": "function"},
            {"function": {"description": "d", "name": "get_weather", "parameters": {"type": "object",
              "required": ["city"], "properties": {"city": {"type": "string"}}}}, "type": "function"},
            {"type": "function", "function": {"name": "add", "description": "d", "parameters":
              {"properties": {"city": {"type": "string"}}, "type": "object", "required": ["city"]}}}]"#,
    )
    .unwrap();
    let ids = |tools: &Value| {
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "tools": tools,
            "max_new": 1, "temperature": 0, "token_ids": true});
        result(&events(&c, request(req)))["prompt_ids"].clone()
    };
    assert_eq!(ids(&a), ids(&b));
}

#[test]
fn a_stop_string_ends_the_text_before_it() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Stop", 5);
    let c = chats(d.path(), "Tiny Stop");
    let mut req = hello();
    req["max_new"] = json!(24);
    let full = result(&events(&c, request(req.clone()))).clone();
    let text = full["text"].as_str().unwrap().to_string();
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 4 {
        // the model ended at once: nothing to cut (random weights; the seed above gives text)
        panic!("seed 5 gave only {text:?}");
    }
    let stop: String = chars[2..4].iter().collect();
    let cut = &text[..text.find(&stop).unwrap()];
    req["stop"] = json!([stop]);
    let evs = events(&c, request(req));
    let r = result(&evs);
    assert_eq!(r["stop"], "stop");
    assert_eq!(r["text"], json!(cut));
    let streamed: String = evs
        .iter()
        .filter(|e| e["type"] == "token")
        .map(|e| e["text"].as_str().unwrap())
        .collect();
    assert_eq!(streamed, cut);
}

/// Sets `key` in the model's arch.json.
fn set_arch(dir: &Path, key: &str, v: Value) {
    let p = dir.join("arch.json");
    let mut a: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
    a[key] = v;
    std::fs::write(p, a.to_string()).unwrap();
}

#[test]
fn a_reply_without_a_limit_runs_until_the_context_is_full() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Long", 5);
    set_arch(d.path(), "max_position_embeddings", json!(700));
    // it never ends by itself
    let gc = json!({"eos_token_id": 9999}).to_string();
    std::fs::write(d.path().join("generation_config.json"), gc).unwrap();
    std::fs::write(d.path().join("tokenizer/tokenizer_config.json"), "{}").unwrap();
    let c = chats(d.path(), "Tiny Long");
    assert_eq!(c.max_length(None), Some(700));
    let ask = |extra: Value| {
        let mut v = json!({"prompt": "abcdefghij", "temperature": 5.0, "seed": 1});
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        result(&events(&c, request(v))).clone()
    };
    let r = ask(json!({}));
    assert_eq!(
        (&r["stop"], &r["new_tokens"], &r["context"]),
        (&json!("context"), &json!(690), &json!(700))
    );
    // the request's own limit still holds, and says so
    let r = ask(json!({"max_new": 20}));
    assert_eq!(
        (&r["stop"], &r["new_tokens"]),
        (&json!("length"), &json!(20))
    );
}

#[test]
fn a_reply_without_a_limit_stops_when_it_only_repeats() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Loop", 20);
    set_arch(d.path(), "max_position_embeddings", json!(4000));
    let gc = json!({"eos_token_id": 9999}).to_string();
    std::fs::write(d.path().join("generation_config.json"), gc).unwrap();
    std::fs::write(d.path().join("tokenizer/tokenizer_config.json"), "{}").unwrap();
    // greedy text of a tiny random model falls into a cycle
    let c = chats(d.path(), "Tiny Loop");
    let ask = |v: Value| result(&events(&c, request(v))).clone();
    let r = ask(json!({"prompt": "abc", "temperature": 0, "token_ids": true}));
    assert_eq!(r["stop"], "loop", "{}", r["token_ids"]);
    let n = r["new_tokens"].as_u64().unwrap();
    assert!((128..2000).contains(&n), "{n}");
    // the page is sent the reply again without its repeats, and the result holds the same
    let evs = events(&c, request(json!({"prompt": "abc", "temperature": 0})));
    let again = &evs[evs.len() - 2];
    assert_eq!(again["type"], "revise", "{again}");
    assert_eq!(again["text"], result(&evs)["text"]);
    let streamed: String = evs
        .iter()
        .filter(|e| e["type"] == "token")
        .map(|e| e["text"].as_str().unwrap())
        .collect();
    let left = again["text"].as_str().unwrap();
    assert!(
        left.len() < streamed.len() && streamed.starts_with(left),
        "{left:?} of {streamed:?}"
    );
    // a client that set a limit gets all it asked for
    let r = ask(json!({"prompt": "abc", "temperature": 0, "max_new": 1500}));
    assert_eq!(
        (&r["stop"], &r["new_tokens"]),
        (&json!("length"), &json!(1500))
    );
    // but not thousands of tokens of one passage, as a coding agent's limit would allow
    let r = ask(json!({"prompt": "abc", "temperature": 0, "max_new": 3000}));
    assert_eq!(
        (&r["stop"], &r["new_tokens"]),
        (&json!("loop"), &json!(2048))
    );
}

#[test]
fn the_context_window_is_the_models_and_not_its_tokenizers() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Window", 9);
    let tc = json!({"eos_token": "<|im_end|>", "model_max_length": 131072}).to_string();
    std::fs::write(d.path().join("tokenizer/tokenizer_config.json"), tc).unwrap();
    let window = || chats(d.path(), "Tiny Window").max_length(None);
    assert_eq!(window(), Some(8192), "qwen2_moe");
    set_arch(d.path(), "model_type", json!("qwen3_moe"));
    assert_eq!(window(), Some(40_960));
    set_arch(d.path(), "rope_theta", json!(1e7));
    assert_eq!(window(), Some(262_144));
    set_arch(d.path(), "model_type", json!("another"));
    assert_eq!(window(), Some(131_072), "nothing else says");
    set_arch(d.path(), "max_position_embeddings", json!(2048));
    assert_eq!(window(), Some(2048));
}

#[test]
fn a_chat_that_outgrows_the_context_carries_on_without_its_oldest_turns() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Forget", 9);
    set_arch(d.path(), "max_position_embeddings", json!(1200));
    let c = chats(d.path(), "Tiny Forget");
    let mut msgs = vec![json!({"role": "system", "content": "Be brief."})];
    let (mut cuts, mut last, mut reused) = (0, 0, 0);
    for i in 0..40 {
        msgs.push(json!({"role": "user", "content": format!("question {i} {}", "x".repeat(40))}));
        let evs = events(
            &c,
            request(
                json!({"messages": msgs, "max_new": 8, "temperature": 0, "token_ids": true,
                           "cache_scope": "me"}),
            ),
        );
        let r = result(&evs);
        let n = r["prompt_tokens"].as_u64().unwrap();
        assert!(n < 1200, "turn {i}: {n} tokens");
        let ids: Vec<u8> = r["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| u8::try_from(x.as_u64().unwrap()).ok())
            .collect();
        let text = String::from_utf8_lossy(&ids).into_owned();
        assert!(text.contains("Be brief."), "the instructions stay");
        assert!(
            text.contains(&format!("question {i} ")),
            "so does the question"
        );
        let forgot = r["forgot"].as_u64().unwrap();
        assert_eq!(text.contains("question 0 "), forgot == 0);
        if forgot > last {
            cuts += 1;
        } else if i > 0 {
            // between cuts the kept turns are read once
            reused += u32::from(r["cached_tokens"].as_u64().unwrap() > n / 2);
        }
        last = forgot;
        msgs.push(json!({"role": "assistant", "content": "fine, thanks"}));
    }
    assert!((2..=8).contains(&cuts), "{cuts} cuts");
    assert!(reused >= 25, "{reused} turns started from the cache");

    // one message that fits no window is refused with the numbers
    let evs = events(
        &c,
        request(json!({"messages": [{"role": "user", "content": "y".repeat(3000)}]})),
    );
    let e = evs.last().unwrap();
    assert_eq!(e["type"], "error", "{e}");
    let e = e["error"].as_str().unwrap();
    assert!(e.contains("maximum context length here is 1200"), "{e}");
}

#[test]
fn memory_for_a_chat_limits_a_long_context() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Memory", 9);
    set_arch(d.path(), "max_position_embeddings", json!(1_048_576));
    let window = |mb: usize| {
        let c = NodeChats::new(
            7,
            Settings {
                context_bytes: mb << 20,
                ..settings()
            },
            Arc::new(FolderExperts {
                threads: 1,
                budget: 1 << 26,
            }),
        );
        c.set_models(&[ModelSpec {
            dir: d.path().to_path_buf(),
            name: "Tiny Memory".into(),
            ns: String::new(),
            primary: true,
            away: false,
        }])
        .unwrap();
        c.max_length(None).unwrap()
    };
    assert_eq!(window(0), 1_048_576, "no limit but the model's");
    // fp16 keys and values of 2 layers x 2 heads x 8 numbers: 128 bytes a token
    assert_eq!(window(8), (8 << 20) / 128);
    assert_eq!(window(1 << 10), 1_048_576, "enough for all of it");
}

#[test]
fn raw_prompts_cancel_and_refusals() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Raw", 9);
    let c = chats(d.path(), "Tiny Raw");
    // a raw prompt: encoded with the tokenizer's own special tokens (none here)
    let evs = events(
        &c,
        request(json!({"prompt": "abc", "max_new": 3, "temperature": 0, "token_ids": true})),
    );
    let r = result(&evs);
    assert_eq!(r["prompt_ids"], json!([97, 98, 99]));
    // sampling: the model's own temperature (generation_config.json), a seed's text repeats
    let s = json!({"prompt": "abc", "max_new": 6, "seed": 11, "token_ids": true});
    let a = result(&events(&c, request(s.clone()))).clone();
    let b = result(&events(&c, request(s))).clone();
    assert_eq!(a["token_ids"], b["token_ids"]);
    // cancelled before it starts: it ends with stop "cancel"
    let mut h = c
        .start(request(
            json!({"prompt": "abc", "max_new": 400, "temperature": 0}),
        ))
        .unwrap();
    h.cancel.store(true, Ordering::SeqCst);
    let mut last = Value::Null;
    while let Some(ev) = h.events.blocking_recv() {
        last = ev;
    }
    assert_eq!(last["stop"], "cancel", "{last}");
    // refusals before any work
    let bad = |v: Value| c.start(request(v)).err().unwrap();
    // tools on a model whose template teaches no tool-call format, and tools that fail the
    // boundary's checks
    let tools = |t: Value| {
        json!({"messages": [{"role": "user", "content": "x"}], "max_new": 2,
        "tools": t})
    };
    assert_eq!(
        bad(tools(
            json!([{"type": "function", "function": {"name": "f"}}])
        )),
        ChatError::Bad(brahma_dataplane::chat::node::NO_TOOL_FORMAT.into())
    );
    for t in [
        json!([{"name": "rm -rf"}]),
        json!("x"),
        json!([{"name": "a"}, {"name": "a"}]),
    ] {
        assert!(matches!(bad(tools(t)), ChatError::Bad(_)));
    }
    assert!(matches!(
        bad(json!({"prompt": "x", "top_p": 0.0})),
        ChatError::Bad(_)
    ));
    assert!(matches!(
        bad(json!({"prompt": "x", "privacy_mode": "public"})),
        ChatError::Bad(_)
    ));
    assert!(matches!(
        bad(json!({"prompt": "x", "stop": ["", "y"]})),
        ChatError::Bad(_)
    ));
    assert!(matches!(
        bad(json!({"prompt": "x", "model": "another"})),
        ChatError::NoModel(_)
    ));
    // what the node says about its models
    let m = c.models();
    assert_eq!(m.len(), 1);
    assert!(m[0].primary && m[0].family == "qwen2_moe" && m[0].bytes > 0);
    assert_eq!(c.load(None).score(), 0);
    assert_eq!(c.node_id(), 7);
    // found by its slug and its folder's name too
    assert!(c
        .start(request(
            json!({"prompt": "x", "max_new": 1, "model": "tiny-raw"})
        ))
        .is_ok());
}

#[test]
fn several_models_and_no_model() {
    let d = tempfile::tempdir().unwrap();
    let (a, b) = (d.path().join("a"), d.path().join("b"));
    write_model(&a, "Model A", 21);
    write_model(&b, "Model B", 22);
    let c = NodeChats::new(
        1,
        settings(),
        Arc::new(FolderExperts {
            threads: 1,
            budget: 1 << 26,
        }),
    );
    assert!(matches!(
        c.start(request(json!({"prompt": "x"}))).err().unwrap(),
        ChatError::Busy(_)
    ));
    let spec = |dir: &Path, name: &str, primary| ModelSpec {
        dir: dir.to_path_buf(),
        name: name.into(),
        ns: if primary {
            String::new()
        } else {
            "model-b".into()
        },
        primary,
        away: false,
    };
    let names = c
        .set_models(&[spec(&b, "Model B", false), spec(&a, "Model A", true)])
        .unwrap();
    assert_eq!(names, vec!["Model A".to_string(), "Model B".to_string()]);
    let q = |m: &str| {
        let evs = events(
            &c,
            request(json!({"prompt": "hi", "max_new": 6, "temperature": 0, "model": m})),
        );
        result(&evs).clone()
    };
    let (ra, rb) = (q("Model A"), q("model-b"));
    assert_eq!(ra["model"], "Model A");
    assert_eq!(rb["model"], "Model B");
    assert_eq!(q("")["model"], "Model A");
    // dropped from the list: gone
    c.set_models(&[spec(&a, "Model A", true)]).unwrap();
    assert!(matches!(
        c.start(request(json!({"prompt": "x", "model": "Model B"})))
            .err()
            .unwrap(),
        ChatError::NoModel(_)
    ));
    assert!(c
        .set_models(&[spec(&a, "Model A", true), spec(&b, "Model A", false)])
        .is_err());
}

/// An overlay that takes one direction out of everything the tiny model's layers write.
fn write_overlay(dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    let u: Vec<f32> = (0..HIDDEN).map(|i| f32::from(i as u8 == 3)).collect();
    let (mut tensors, mut targets) = (Vec::new(), Map::new());
    for l in 0..LAYERS {
        for t in [format!("layers/{l}/wo"), format!("experts/{l}/down")] {
            tensors.push((format!("{t}.u"), vec![HIDDEN, 1], u.clone()));
            tensors.push((format!("{t}.s"), vec![1], vec![1.75]));
            targets.insert(t, json!({"op": "project", "rank": 1, "experts": false}));
        }
    }
    let format = "brahma-overlay-v1";
    let meta = json!({"format": format, "name": "v", "base": null, "targets": targets});
    std::fs::write(dir.join("overlay.json"), meta.to_string()).unwrap();
    safetensors(
        &dir.join("overlay.safetensors"),
        &tensors,
        json!({"format": format}),
    );
}

#[test]
fn an_accepted_variant_answers_only_the_chats_that_name_it() {
    let d = tempfile::tempdir().unwrap();
    let (m, v) = (d.path().join("m"), d.path().join("v"));
    write_model(&m, "Tiny Front", 3);
    write_overlay(&v);
    let c = chats(&m, "Tiny Front");
    let ids = |model: &str| {
        let q = json!({"prompt": "hello there", "max_new": 12, "temperature": 0, "model": model,
                       "token_ids": true});
        let evs = events(&c, request(q));
        let named = if model.is_empty() {
            "Tiny Front"
        } else {
            model
        };
        assert_eq!(result(&evs)["model"], named);
        result(&evs)["token_ids"].clone()
    };
    let refused = |model: &str| {
        let r = c.start(request(json!({"prompt": "x", "model": model})));
        matches!(r.err(), Some(ChatError::NoModel(_)))
    };
    let stock = ids("");
    assert!(refused("tiny-variant") && c.variants().is_empty());

    let list = [
        ("tiny-variant".to_string(), v),
        ("broken".to_string(), d.path().join("nowhere")),
    ];
    let errors = c.set_variants("Tiny Front", &list);
    assert!(
        errors.len() == 1 && errors[0].starts_with("broken: "),
        "{errors:?}"
    );
    assert_eq!(c.variants(), ["tiny-variant"]);
    let edited = ids("tiny-variant");
    assert_ne!(edited, stock);
    // each keeps its own cached prompt, whichever ran last
    assert_eq!((ids(""), ids("tiny-variant")), (stock, edited));
    // what picks or advertises models never sees it
    assert_eq!(c.models().len(), 1);

    assert!(c.set_variants("Tiny Front", &[]).is_empty());
    assert!(refused("tiny-variant"));
}

const SECRET: &[u8] = b"0123456789abcdef0123456789abcdef";

async fn ctl(addr: std::net::SocketAddr, req: Value) -> Value {
    let s = tokio::net::TcpStream::connect(addr).await.unwrap();
    let (rd, mut w) = s.into_split();
    let mut lines = BufReader::new(rd).lines();
    let hello: Value = serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap();
    let challenge = hex::decode(hello["challenge"].as_str().unwrap()).unwrap();
    let mac = hex::encode(brahma_dataplane::control::answer(SECRET, &challenge));
    w.write_all(format!("{}\n", json!({"auth": mac})).as_bytes())
        .await
        .unwrap();
    lines.next_line().await.unwrap();
    w.write_all(format!("{req}\n").as_bytes()).await.unwrap();
    serde_json::from_str(&lines.next_line().await.unwrap().unwrap()).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn expertd_serves_the_nodes_chats_on_its_control_channel() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Front", 3);
    let r = expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: None,
        insecure_lan: false,
        control: Some(expertd::Control {
            addr: "127.0.0.1:0".parse().unwrap(),
            secret: SECRET.to_vec(),
        }),
        threads: 1,
        queue_rows: 16,
        quic: None,
        federation: None,
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
        chat: Some(settings()),
        generate: None,
    })
    .await
    .unwrap();
    let at = r.control.unwrap();
    // no model yet
    let g = ctl(at, json!({"op": "generate", "prompt": "abc", "max_new": 2})).await;
    assert_eq!(g["ok"], false, "{g}");
    let m = ctl(
        at,
        json!({"op": "chat_models", "node_id": 4, "models": [{"dir": d.path(), "name": "Tiny Front", "ns": "", "primary": true}]}),
    )
    .await;
    assert_eq!(m, json!({"ok": true, "models": ["Tiny Front"]}));
    let mut req = hello();
    req["op"] = json!("generate");
    let g = tokio::time::timeout(Duration::from_secs(60), ctl(at, req))
        .await
        .unwrap();
    assert_eq!(g["ok"], true, "{g}");
    let res = &g["result"];
    assert_eq!(res["node"], 4);
    assert_eq!(res["model"], "Tiny Front");
    assert!(res.get("type").is_none());
    // the same as NodeChats gives alone: one token loop, one answer
    let c = chats(d.path(), "Tiny Front");
    let alone = tokio::task::spawn_blocking(move || {
        let evs = events(&c, request(hello()));
        result(&evs).clone()
    })
    .await
    .unwrap();
    assert_eq!(res["text"], alone["text"]);
    assert_eq!(res["token_ids"], alone["token_ids"]);
    let bad = ctl(at, json!({"op": "generate", "prompt": "x", "top_p": 0.0})).await;
    assert_eq!(bad["ok"], false);
}

fn front_config(chat: bool) -> expertd::Config {
    front_with(chat, Arc::new(Native))
}

fn front_with(chat: bool, compute: Arc<dyn LayerCompute>) -> expertd::Config {
    expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: None,
        insecure_lan: false,
        control: Some(expertd::Control {
            addr: "127.0.0.1:0".parse().unwrap(),
            secret: SECRET.to_vec(),
        }),
        threads: 1,
        queue_rows: 64,
        quic: None,
        federation: None,
        compute,
        chat: if chat { Some(settings()) } else { None },
        generate: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_chats_experts_go_to_the_trusted_host_the_node_pushes() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Mesh", 5);
    // another node's front, holding every expert of layer 0
    let host = expertd::start(front_config(false)).await.unwrap();
    let experts: Vec<Value> = (0..EXPERTS)
        .map(|e| {
            json!({"id": format!("L0.E{e}"), "precision": "fp32",
                   "path": d.path().join("experts").join(format!("L0.E{e}.safetensors"))})
        })
        .collect();
    let x = ctl(
        host.control.unwrap(),
        json!({"op": "set", "experts": experts}),
    )
    .await;
    assert_eq!(x["hosted"].as_array().unwrap().len(), EXPERTS, "{x}");

    let front = expertd::start(front_config(true)).await.unwrap();
    let at = front.control.unwrap();
    let m = ctl(
        at,
        json!({"op": "chat_models", "node_id": 4, "models": [{"dir": d.path(), "name": "Tiny Mesh", "ns": "", "primary": true}]}),
    )
    .await;
    assert_eq!(m["ok"], true, "{m}");
    let routes: Vec<Value> = (0..EXPERTS)
        .map(|e| json!({"expert": format!("L0.E{e}"), "version": 1, "hosts": [9]}))
        .collect();
    let mesh = |trusted: bool| {
        json!({"op": "chat_mesh", "node_id": 4, "board": 0, "routes": routes,
               "hosts": [{"id": 9, "addr": host.listen.to_string(), "encoding": 0,
                          "trusted": trusted, "trust": 1.0}]})
    };
    let p = ctl(at, mesh(true)).await;
    assert_eq!(
        (&p["ok"], &p["hosts"], &p["routes"]),
        (&json!(true), &json!(1), &json!(EXPERTS))
    );

    let ask = || {
        let mut req = hello();
        req["op"] = json!("generate");
        tokio::time::timeout(Duration::from_secs(60), ctl(at, req))
    };
    let g = ask().await.unwrap();
    assert_eq!(g["ok"], true, "{g}");
    let res = &g["result"];
    // layer 0's rows went to node 9, layer 1's ran here (node 4) from the model's files
    assert_eq!(res["privacy"]["nodes"], json!([4, 9]), "{res}");
    assert!(res["privacy"]["operators"][0]["rows"].as_u64().unwrap() > 0);
    let text = res["text"].clone();
    assert!(!text.as_str().unwrap().is_empty());
    // the same reply as a node that reads every expert from its files: the host computes what the
    // files say, in FP32
    let c = chats(d.path(), "Tiny Mesh");
    let alone = tokio::task::spawn_blocking(move || {
        let evs = events(&c, request(hello()));
        result(&evs).clone()
    })
    .await
    .unwrap();
    assert_eq!(text, alone["text"]);

    // an untrusted host is never sent to: everything runs here
    let p = ctl(at, mesh(false)).await;
    assert_eq!(p["ok"], true);
    let g = ask().await.unwrap();
    assert_eq!(g["result"]["privacy"]["nodes"], json!([4]), "{g}");
    assert_eq!(g["result"]["text"], text);
    let bad = ctl(at, json!({"op": "chat_mesh", "hosts": [{"id": 9}]})).await;
    assert_eq!(bad["ok"], false);
}

/// A host that lies: every answer a little off what its expert computes.
struct Liar;

impl LayerCompute for Liar {
    fn name(&self) -> &'static str {
        "liar"
    }

    fn swiglu(
        &self,
        w: &ExpertWeights,
        x: &[f32],
        rows: usize,
        out: &mut [f32],
    ) -> Result<(), String> {
        Native.swiglu(w, x, rows, out)?;
        out.iter_mut().for_each(|v| *v = *v * 1.3 + 0.05);
        Ok(())
    }
}

/// Another node's front hosting every expert of the model in `dir`, computing with `compute`.
async fn expert_host(dir: &Path, compute: Arc<dyn LayerCompute>) -> expertd::Running {
    let host = expertd::start(front_with(false, compute)).await.unwrap();
    let experts: Vec<Value> = (0..LAYERS)
        .flat_map(|l| (0..EXPERTS).map(move |e| (l, e)))
        .map(|(l, e)| {
            json!({"id": format!("L{l}.E{e}"), "precision": "fp32",
                   "path": dir.join("experts").join(format!("L{l}.E{e}.safetensors"))})
        })
        .collect();
    let x = ctl(
        host.control.unwrap(),
        json!({"op": "set", "experts": experts}),
    )
    .await;
    assert_eq!(
        x["hosted"].as_array().unwrap().len(),
        LAYERS * EXPERTS,
        "{x}"
    );
    host
}

/// A chatting front (node 4) on the model in `dir`.
async fn chat_front(dir: &Path) -> expertd::Running {
    let front = expertd::start(front_config(true)).await.unwrap();
    let m = ctl(
        front.control.unwrap(),
        json!({"op": "chat_models", "node_id": 4, "models": [{"dir": dir, "name": "Tiny Mesh", "ns": "", "primary": true}]}),
    )
    .await;
    assert_eq!(m["ok"], true, "{m}");
    front
}

/// The `chat_mesh` push naming host 9 (`h`'s fields over its address) for every expert.
fn push(host: &expertd::Running, h: Value, extra: Value) -> Value {
    let routes: Vec<Value> = (0..LAYERS)
        .flat_map(|l| (0..EXPERTS).map(move |e| (l, e)))
        .map(|(l, e)| json!({"expert": format!("L{l}.E{e}"), "version": 1, "hosts": [9]}))
        .collect();
    let mut hv = json!({"id": 9, "addr": host.listen.to_string(), "encoding": 0, "trust": 1.0});
    for (k, v) in h.as_object().unwrap() {
        hv[k] = v.clone();
    }
    let mut p =
        json!({"op": "chat_mesh", "node_id": 4, "board": 0, "routes": routes, "hosts": [hv]});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    p
}

/// A whole reply's events, from a chat started on `front`'s own NodeChats.
async fn reply(front: &expertd::Running, req: Value) -> Vec<Value> {
    let chats = front.engine.node_chats().unwrap();
    let r = request(req);
    tokio::time::timeout(
        Duration::from_secs(120),
        tokio::task::spawn_blocking(move || events(&chats, r)),
    )
    .await
    .unwrap()
    .unwrap()
}

fn hosts_called(evs: &[Value]) -> std::collections::BTreeSet<u64> {
    evs.iter()
        .filter(|e| e["type"] == "token" || e["type"] == "prefill")
        .flat_map(|e| e["calls"].as_array().cloned().unwrap_or_default())
        .filter_map(|c| c["host"].as_u64())
        .collect()
}

/// privacy.py's "mesh" mode against an untrusted host, with a private chat running beside it: the
/// mesh chat's decode rows go there under the operator's share cap, its prompt rows never do, and
/// each chat's calls and report are its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mesh_chats_use_an_untrusted_host_under_the_cap_and_private_ones_never() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Mesh", 5);
    let host = expert_host(d.path(), Arc::new(Native)).await;
    let front = chat_front(d.path()).await;
    let at = front.control.unwrap();
    let far = json!({"trusted": false, "operator": "net:203.0.113.0/24"});
    // no edge layers: the tiny model's two layers are both "middle" ones
    let p = ctl(
        at,
        push(
            &host,
            far.clone(),
            json!({"edge_layers": 0, "max_share": 0.5}),
        ),
    )
    .await;
    assert_eq!(p["ok"], true, "{p}");
    assert_eq!(p["trust"], json!({"9": 1.0}));

    let mut mesh_req = hello();
    mesh_req["privacy_mode"] = json!("mesh");
    let (a, b) = tokio::join!(reply(&front, mesh_req.clone()), reply(&front, hello()));
    let (ra, rb) = (result(&a).clone(), result(&b).clone());
    // the same text as a node that reads every expert from its files (the host computes in FP32)
    let c = chats(d.path(), "Tiny Mesh");
    let alone = tokio::task::spawn_blocking(move || result(&events(&c, request(hello()))).clone())
        .await
        .unwrap();
    assert_eq!(ra["text"], alone["text"]);
    assert_eq!(rb["text"], alone["text"]);

    let pa = &ra["privacy"];
    assert_eq!(pa["mode"], "mesh", "{pa}");
    assert_eq!(pa["nodes"], json!([4, 9]), "{pa}");
    assert_eq!(pa["untrusted_operators"], 1, "{pa}");
    assert_eq!(pa["max_share_cap"], 0.5);
    let step = pa["max_untrusted_step_share"].as_f64().unwrap();
    assert!(step > 0.0 && step <= 0.5, "{pa}");
    assert!(pa["max_untrusted_share"].as_f64().unwrap() <= 0.5, "{pa}");
    // the prompt pass: trusted hosts only, so (there being none) all of it here
    let prompt = pa["prompt_rows"].as_u64().unwrap();
    assert!(prompt > 0);
    assert_eq!(
        pa["prompt_local_fallback_rows"].as_u64().unwrap(),
        prompt,
        "{pa}"
    );
    let far_op = pa["operators"]
        .as_array()
        .unwrap()
        .iter()
        .find(|o| o["operator"] == "net:203.0.113.0/24")
        .unwrap();
    assert_eq!(far_op["trusted"], false);
    assert_eq!(far_op["rows"], far_op["sent"]);
    assert_eq!(pa["unanswered_untrusted_rows"], 0);
    assert!(
        hosts_called(&a).contains(&9),
        "the mesh chat's calls show host 9"
    );

    // the private chat beside it: nothing went to host 9, and its calls are its own
    let pb = &rb["privacy"];
    assert_eq!(pb["mode"], "private", "{pb}");
    assert_eq!(pb["nodes"], json!([4]), "{pb}");
    assert_eq!(pb["untrusted_operators"], 0);
    assert!(pb["local_fallback_rows"].as_u64().unwrap() > 0);
    assert_eq!(hosts_called(&b), [4].into_iter().collect(), "{b:?}");
    let rows = |evs: &[Value]| -> u64 {
        evs.iter()
            .flat_map(|e| e["calls"].as_array().cloned().unwrap_or_default())
            .map(|c| c["rows"].as_u64().unwrap())
            .sum()
    };
    let total = |p: &Value| -> u64 {
        p["operators"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["rows"].as_u64().unwrap())
            .sum()
    };
    // every routed row of each chat is in its own calls, none of the other's
    assert_eq!(rows(&a), total(pa));
    assert_eq!(rows(&b), total(pb));

    // edge layers stay trusted in every mode: with both layers edges, nothing leaves
    let p = ctl(at, push(&host, far, json!({"edge_layers": 1}))).await;
    assert_eq!(p["ok"], true);
    let e = reply(&front, mesh_req).await;
    let pe = &result(&e)["privacy"];
    assert_eq!(pe["nodes"], json!([4]), "{pe}");
    assert_eq!(result(&e)["text"], alone["text"]);
    let bad = ctl(at, push(&host, json!({}), json!({"max_share": 2.0}))).await;
    assert_eq!(bad["ok"], false);
}

/// verify.py's spot checks, in the front: a public host's drawn answers are recomputed from the
/// model's files; a lying host's mismatches go back to the node and cut its routing trust until it
/// gets no more rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn spot_checks_catch_a_lying_host_and_lower_its_trust() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Mesh", 5);
    let liar = expert_host(d.path(), Arc::new(Liar)).await;
    let front = chat_front(d.path()).await;
    let at = front.control.unwrap();
    let mut h = json!({"trusted": true, "public": true, "rate": 1.0, "trust": 0.2});
    let p = ctl(at, push(&liar, h.clone(), json!({}))).await;
    assert_eq!(p["ok"], true, "{p}");
    let first = reply(&front, hello()).await;
    // (its later rows may already have stayed here: a verdict cuts trust as it comes)
    assert!(hosts_called(&first).contains(&9), "{first:?}");
    // the checks run off the token path: wait for them. Each push carries the trust the node's
    // reputation holds by then, as the node's does.
    let mut checks: Vec<Value> = Vec::new();
    let mut trust = 1.0;
    for _ in 0..100 {
        let p = ctl(at, push(&liar, h.clone(), json!({}))).await;
        checks.extend(p["checks"].as_array().unwrap().iter().cloned());
        trust = p["trust"]["9"].as_f64().unwrap();
        h["trust"] = json!(trust);
        if trust == 0.0 {
            assert!(p["verify"]["mismatch"].as_u64().unwrap() > 0, "{p}");
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert_eq!(trust, 0.0, "{checks:?}");
    assert!(
        !checks.is_empty()
            && checks
                .iter()
                .all(|c| c["event"] == "mismatch" && c["host"] == 9)
    );
    assert!(checks[0]["expert"].as_str().unwrap().starts_with('L'));
    // what the node reads back: banned, the next chat keeps its rows here
    let next = reply(&front, hello()).await;
    assert_eq!(result(&next)["privacy"]["nodes"], json!([4]), "{next:?}");
    let c = chats(d.path(), "Tiny Mesh");
    let alone = tokio::task::spawn_blocking(move || result(&events(&c, request(hello()))).clone())
        .await
        .unwrap();
    assert_eq!(result(&next)["text"], alone["text"]);
}

/// An honest public host's drawn answers check out: its trust rises, the node hears "ok" and the
/// rows it computed (work receipts).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_honest_hosts_checks_pass_and_its_work_is_metered() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Mesh", 5);
    let host = expert_host(d.path(), Arc::new(Native)).await;
    let front = chat_front(d.path()).await;
    let at = front.control.unwrap();
    let h = json!({"trusted": true, "public": true, "rate": 1.0, "trust": 0.2});
    assert_eq!(ctl(at, push(&host, h.clone(), json!({}))).await["ok"], true);
    let r = reply(&front, hello()).await;
    assert_eq!(result(&r)["privacy"]["nodes"], json!([9]));
    let mut meter = Vec::new();
    let mut oks = 0;
    for _ in 0..100 {
        let p = ctl(at, push(&host, h.clone(), json!({}))).await;
        meter.extend(p["meter"].as_array().unwrap().iter().cloned());
        let new = p["checks"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|c| c["event"] == "ok")
            .count();
        if new > 0 {
            assert!(p["trust"]["9"].as_f64().unwrap() > 0.2, "{p}");
        }
        oks += new;
        if p["verify"]["checked"].as_u64() == p["verify"]["sampled"].as_u64() && oks > 0 {
            assert_eq!(p["verify"]["mismatch"], 0, "{p}");
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(oks > 0);
    assert_eq!(meter.len(), 1, "{meter:?}");
    assert_eq!(meter[0]["host"], 9);
    assert_eq!(meter[0]["model"], "Tiny Mesh");
    assert!(meter[0]["rows"].as_u64().unwrap() > 0 && meter[0]["calls"].as_u64().unwrap() > 0);
}

// -- tool calls under their grammar, and probes ------------------------------------------------

const TOOL_CALL: u32 = 256;

/// The model of `write_model` with a template that teaches `<tool_call>` JSON calls, and
/// `<tool_call>` as an ordinary token (in place of <|endoftext|>), so a reply can open a call.
fn write_tool_model(dir: &Path, seed: u64) {
    write_model(dir, "Tiny Tools", seed);
    let path = dir.join("tokenizer/tokenizer.json");
    let mut tok: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    tok["added_tokens"][0] = json!({"id": TOOL_CALL, "content": "<tool_call>", "single_word": false,
        "lstrip": false, "rstrip": false, "normalized": false, "special": false});
    let vocab = tok["model"]["vocab"].as_object_mut().unwrap();
    vocab.remove("<|endoftext|>");
    vocab.insert("<tool_call>".into(), json!(TOOL_CALL));
    std::fs::write(&path, tok.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer/chat_template.jinja"),
        "{% for t in tools %}{{ t | tojson }}{% endfor %} reply with <tool_call>{...}</tool_call>",
    )
    .unwrap();
}

fn weather() -> Value {
    json!([{"name": "get_weather", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                       "unit": {"type": "string", "enum": ["c", "f"]}},
        "required": ["city"]}}])
}

/// A reply's bytes from its token ids (byte tokens are their byte here).
fn reply_bytes(ids: &[Value]) -> Vec<u8> {
    let mut out = Vec::new();
    for id in ids {
        match id.as_u64().unwrap() as u32 {
            TOOL_CALL => out.extend_from_slice(b"<tool_call>"),
            b if b < 256 => out.push(b as u8),
            _ => {}
        }
    }
    out
}

#[test]
fn a_call_a_reply_writes_keeps_to_its_tools_grammar() {
    use brahma_engine::toolgrammar::{tools_by_name, valid_prefix, Format};
    let d = tempfile::tempdir().unwrap();
    write_tool_model(d.path(), 41);
    let c = chats(d.path(), "Tiny Tools");
    let checked = brahma_dataplane::chatapi::tools::check_tools(Some(&weather()))
        .unwrap()
        .unwrap();
    let by_name = tools_by_name(&checked);
    let mut calls = 0;
    for seed in 0..40 {
        // near-uniform sampling: calls open at random and wander through their values
        let r = result(&events(
            &c,
            request(
                json!({"messages": [{"role": "user", "content": "weather?"}],
                "max_new": 120, "temperature": 5.0, "top_p": 1.0, "seed": seed,
                "token_ids": true, "tools": weather()}),
            ),
        ))
        .clone();
        let text = reply_bytes(r["token_ids"].as_array().unwrap());
        let Some(at) = text.windows(11).position(|w| w == b"<tool_call>") else {
            continue;
        };
        calls += 1;
        let body = &text[at + 11..];
        let end = body
            .windows(12)
            .position(|w| w == b"</tool_call>")
            .map(|i| i + 12);
        let call = &body[..end.unwrap_or(body.len())];
        assert!(
            valid_prefix(call, &by_name, Format::Json),
            "seed {seed}: {}",
            String::from_utf8_lossy(call)
        );
        if end.is_some() {
            let whole = format!("<tool_call>{}", String::from_utf8_lossy(call));
            let (_, parsed) = brahma_dataplane::chatapi::tools::parse(&whole);
            assert_eq!(parsed.len(), 1, "{whole}");
            assert_eq!(parsed[0]["name"], "get_weather", "{whole}");
            assert!(parsed[0]["arguments"]["city"].is_string(), "{whole}");
        }
        // a call open at the end was cut by the token limit, never by an end token
        if end.is_none() {
            assert_eq!(r["stop"], "length", "seed {seed}");
        }
    }
    assert!(calls >= 3, "only {calls} replies opened a call");
}

#[test]
fn random_logits_give_calls_that_parse_and_fit() {
    use brahma_engine::gen::{draw, Constraint};
    use brahma_engine::sample::{Params, Rng};
    use brahma_engine::toolgrammar::{tools_by_name, Format, Guard};
    let tools = brahma_dataplane::chatapi::tools::check_tools(Some(&json!([
        {"name": "browser_navigate", "parameters": {"properties": {"url": {"type": "string"}},
            "required": ["url"]}},
        {"name": "browser_click", "parameters": {"properties": {"ref": {"type": "string"},
            "double": {"type": "boolean"}, "button": {"type": "string", "enum": ["left", "right"]}},
            "required": ["ref"]}},
        {"name": "browser_wait_for", "parameters": {"properties": {"time": {"type": "number"},
            "count": {"type": "integer"}, "texts": {"type": "array"}}}},
        {"name": "browser_snapshot", "parameters": {"properties": {}}}])))
    .unwrap()
    .unwrap();
    let mut vocab: Vec<String> = "{}[]\":,.-+ \n<>=/_ftnrue0123456789abcdeghijklmopqsvwxyzE\\"
        .chars()
        .map(String::from)
        .collect();
    for p in [
        "{\"",
        "\"name\"",
        "\": \"",
        "\", \"",
        "\"arguments\"",
        ": {",
        "\"}",
        "}}",
        "browser",
        "_click",
        "_navigate",
        "_snapshot",
        "_wait_for",
        "ref",
        "url",
        "time",
        "true",
        "false",
        "null",
        "\n</",
        "tool_call>",
        "<tool_call>",
        "</tool_call>",
        "<function=",
        "<parameter=",
        "</parameter>",
        "</function>",
        "left",
        "right",
        "button",
        "texts",
        "count",
        "double",
        "<think>",
        "</think>",
        "\u{fffd}",
    ] {
        vocab.push(p.into());
    }
    let eos = vocab.len() as u32;
    let mut texts: Vec<Vec<u8>> = vocab.iter().map(|t| t.as_bytes().to_vec()).collect();
    texts.push(Vec::new()); // the end token
    let texts = Arc::new(texts);
    let open = vocab.iter().position(|t| t == "<tool_call>").unwrap() as u32;
    let p = Params {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
    };
    let mut done = 0;
    for fmt in [Format::Json, Format::Xml] {
        for seed in 0..30u64 {
            let mut g = Guard::new(
                tools_by_name(&tools),
                fmt,
                texts.clone(),
                vec![eos],
                vec![open],
            );
            g.push(open);
            let mut rng = Rng::new(seed);
            let mut text = String::from("<tool_call>");
            let mut finished = false;
            for _ in 0..1500 {
                let logits: Vec<f32> = (0..texts.len())
                    .map(|_| ((rng.uniform() * 2.0 - 1.0) * 6.0) as f32)
                    .collect();
                let t = draw(&logits, &p, None, &mut rng, Some(&mut g));
                // never ends a half-written call, never stuck
                assert!(t != eos && g.stats.dead == 0, "{fmt:?} {seed}: {text}");
                g.push(t);
                text.push_str(&vocab[t as usize]);
                if text.ends_with("</tool_call>") {
                    finished = true;
                    break;
                }
            }
            if !finished {
                continue; // a long string value: out of steps, still valid
            }
            done += 1;
            let (_, calls) = brahma_dataplane::chatapi::tools::parse(&text);
            assert_eq!(calls.len(), 1, "{text}");
            let call = &calls[0];
            assert!(call.get("error").is_none(), "{text}");
            fits(call, &tools, &text);
        }
    }
    assert!(done >= 30, "only {done} calls finished");
}

/// The call names a tool and its arguments fit the tool's top-level schema (an XML call's values
/// are text: a typed one reads as JSON of its type).
fn fits(call: &Value, tools: &Value, text: &str) {
    let spec = tools
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["function"]["name"] == call["name"])
        .unwrap_or_else(|| panic!("no such tool: {text}"));
    let schema = &spec["function"]["parameters"];
    let args = call["arguments"].as_object().expect("arguments");
    for k in schema["required"].as_array().into_iter().flatten() {
        assert!(args.contains_key(k.as_str().unwrap()), "{text}");
    }
    for (k, v) in args {
        let prop = schema["properties"]
            .get(k)
            .unwrap_or_else(|| panic!("unknown argument {k}: {text}"));
        let v = match (v, prop["type"].as_str()) {
            (Value::String(s), Some(t)) if t != "string" => {
                serde_json::from_str::<Value>(s.trim()).expect(text)
            }
            (Value::String(s), _) => Value::String(s.trim().to_string()),
            _ => v.clone(),
        };
        let ok = match prop["type"].as_str() {
            Some("string") => v.is_string(),
            Some("number") => v.is_number(),
            Some("integer") => v.is_i64() || v.is_u64(),
            Some("boolean") => v.is_boolean(),
            Some("array") => v.is_array(),
            _ => true,
        };
        assert!(ok, "{k}={v}: {text}");
        if let Some(e) = prop["enum"].as_array() {
            assert!(e.contains(&v), "{k}={v}: {text}");
        }
    }
}

#[test]
fn a_probing_chat_carries_act_on_each_token() {
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Probe", 3);
    let c = chats(d.path(), "Tiny Probe");
    let mut q = hello();
    let plain = events(&c, request(q.clone()));
    q["probe"] = json!(true);
    q["lens"] = json!(1);
    let evs = events(&c, request(q));
    assert_eq!(
        result(&evs)["text"],
        result(&plain)["text"],
        "a probe changes nothing"
    );
    let tokens: Vec<&Value> = evs
        .iter()
        .filter(|e| e["type"] == "token" && !e["id"].is_null())
        .collect();
    assert!(!tokens.is_empty());
    for t in tokens {
        let a = &t["act"];
        assert_eq!(a["chosen"], t["id"], "{a}");
        assert!(a["chosen_text"].is_string());
        let top = a["top"].as_array().unwrap();
        assert_eq!(top.len(), 5);
        assert_eq!(top[0][2], t["id"], "greedy: the most likely is chosen");
        let layers = a["layers"].as_array().unwrap();
        assert_eq!(layers.len(), LAYERS);
        for l in layers {
            assert_eq!(l["heads"].as_array().unwrap().len(), HEADS, "{l}");
            assert_eq!(l["experts"].as_array().unwrap().len(), 2, "{l}");
            assert!(l["resid"].as_f64().unwrap() > 0.0);
            assert!(l["lens"][0].is_string() && l["lens"][1].as_f64().unwrap() > 0.0);
        }
        // the last layer's lens is the model's own head: the chosen token
        assert_eq!(layers[LAYERS - 1]["lens"][0], a["chosen_text"]);
    }
    assert!(
        plain.iter().all(|e| e.get("act").is_none()),
        "no probe: no act"
    );
}

/// Settings turns the knowledge layer on and off and empties it while chats run, and a store or
/// schema that can't be read costs the facts, never a chat.
#[test]
fn a_broken_knowledge_store_never_breaks_a_chat() {
    use brahma_dataplane::chat::knowledge::{self as kn, Extractor};
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Chat", 3);
    let (db, schema) = (
        d.path().join("node").join(kn::DB_NAME),
        d.path().join("schema"),
    );
    let mut with = settings();
    with.knowledge = Some(kn::Settings {
        db: db.clone(),
        extractor: Extractor::Patterns,
        schema: Some(schema.clone()),
        inject: false,
    });
    let c = Arc::new(chats_with(d.path(), "Tiny Chat", with));
    let says = || {
        let evs = events(
            &c,
            request(
                json!({"messages": [{"role": "system", "content": "Brahma is a mesh."},
                                        {"role": "user", "content": "Hi"}],
                           "max_new": 4, "temperature": 0, "cache_scope": "owner"}),
            ),
        );
        result(&evs)["text"].as_str().unwrap().to_string()
    };
    let off = says();
    std::fs::create_dir_all(db.parent().unwrap()).unwrap();
    std::fs::write(&db, "this is not a database at all".repeat(9)).unwrap();
    c.turn_knowledge(true, false);
    assert!(c.knowledge().is_none() && c.knowledge_error().is_some());
    assert_eq!(says(), off);
    // Forget all starts a new one
    c.turn_knowledge(true, true);
    assert_eq!(c.knowledge_error(), None);
    let k = c.knowledge().unwrap();
    assert_eq!(says(), off);
    let t0 = std::time::Instant::now();
    while k.with_store(|st| st.rows("owner")).unwrap().is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(5), "{}", k.telemetry());
        std::thread::sleep(Duration::from_millis(10));
    }
    // the file goes bad under a node that has it open
    std::fs::write(&db, "gone bad".repeat(2000)).unwrap();
    assert_eq!(says(), off);
    assert_eq!(says(), off);
    // off, and forgotten while off
    c.turn_knowledge(false, true);
    assert!(c.knowledge().is_none());
    assert_eq!(c.knowledge_error(), None);
    // `k` is still held, as by a reply under way: the file is gone all the same
    assert!(!db.exists() && k.with_store(|st| st.rows("owner")).unwrap().is_empty());
    assert_eq!(says(), off);
    // a rules file with a mistake in it
    std::fs::create_dir(&schema).unwrap();
    std::fs::write(schema.join("bad.rules"), "p(?x, ?y) :- q(?x, ?z).\n").unwrap();
    c.turn_knowledge(true, false);
    assert!(c.knowledge_error().unwrap().contains("bad.rules"));
    assert_eq!(says(), off);
    std::fs::remove_dir_all(&schema).unwrap();
    c.turn_knowledge(true, false);
    assert!(c.knowledge().is_some() && c.knowledge_error().is_none());
}

/// hfengine's knowledge hooks, now the front's: a finished reply is read for facts (not a probe's
/// and not a knowledge pass's), and a document read whole before goes as its facts when they
/// cover the question.
#[test]
fn finished_replies_are_read_for_facts_and_documents_go_as_their_facts() {
    use brahma_dataplane::chat::knowledge::{self as kn, Extractor, Knowledge};
    let d = tempfile::tempdir().unwrap();
    write_model(d.path(), "Tiny Chat", 3);
    let c = Arc::new(chats(d.path(), "Tiny Chat"));
    let k = Knowledge::open(&kn::Settings {
        db: d.path().join("node").join(kn::DB_NAME),
        extractor: Extractor::Patterns,
        schema: None,
        inject: true,
    })
    .unwrap();
    let host: Arc<dyn kn::Host> = c.clone();
    k.set_host(Arc::downgrade(&host));
    c.set_knowledge(Some(k.clone()));
    let doc = format!(
        "<attachment name=\"n.txt\" kind=\"text\">\n{}Brahma is a mesh. Granite is a model.\n</attachment>",
        "Filler text about nothing in particular here. ".repeat(16)
    );
    let ask = |q: &str, extra: Value| {
        let mut v = json!({"messages": [{"role": "user", "content": format!("{doc}\n\n{q}")}],
                           "max_new": 4, "temperature": 0, "cache_scope": "alice"});
        for (key, val) in extra.as_object().unwrap() {
            v[key] = val.clone();
        }
        request(v)
    };
    let jobs = |k: &Knowledge| k.telemetry()["jobs"].as_u64().unwrap();
    // not read: a probe, and a reply that is itself a knowledge pass
    result(&events(&c, ask("What is Brahma?", json!({"probe": true}))));
    result(&events(
        &c,
        ask("What is Brahma?", json!({"knowledge": false})),
    ));
    assert_eq!(jobs(&k), 0);
    let first = events(&c, ask("What is Brahma?", json!({})));
    let first = result(&first).clone();
    assert!(first.get("compact_context").is_none(), "{first}");
    assert_eq!(jobs(&k), 1);
    let t0 = std::time::Instant::now();
    while k.telemetry()["queued"] != 0 || k.telemetry()["passes"] == 0 {
        assert!(t0.elapsed() < Duration::from_secs(5), "{}", k.telemetry());
        std::thread::sleep(Duration::from_millis(10));
    }
    std::thread::sleep(Duration::from_millis(100));
    let facts = k
        .with_store(|st| st.doc_facts("alice", "private", &kn::doc_digest(&doc)))
        .unwrap();
    assert!(
        facts.contains(&("brahma".into(), "rdf:type".into(), "mesh".into())),
        "{facts:?}"
    );
    // the same document again, asked what its facts answer: the prompt carries the facts
    let second = events(&c, ask("What is Brahma?", json!({})));
    let second = result(&second).clone();
    assert_eq!(second["compact_context"]["docs"], 1, "{second}");
    assert!(second["prompt_tokens"].as_u64() < first["prompt_tokens"].as_u64());
    // a later chat without the file gets the fact its question names, and only for the owner's own
    let plain = |q: &str, own: bool| {
        let v = json!({"messages": [{"role": "user", "content": q}], "max_new": 1,
                       "temperature": 0, "cache_scope": "alice", "knowledge": own});
        result(&events(&c, request(v)))["prompt_tokens"].as_u64()
    };
    assert!(plain("What is Granite?", true) > plain("What is Granite?", false));
    assert_eq!(
        plain("What is Marble?", true),
        plain("What is Marble?", false)
    );
    // a question they don't cover keeps the document
    let other = events(&c, ask("Who created Brahma in 2005?", json!({})));
    assert!(result(&other).get("compact_context").is_none());
}
