// SPDX-License-Identifier: AGPL-3.0-only
//! Chats with images on a model with a vision tower, end to end in Rust: a tiny converted model
//! with a vision tower (arch.json's vision and mrope_section, vision.safetensors in FP16,
//! preprocessor_config.json, a tokenizer with the image markers) opened by `NodeChats`, and an
//! image chat's reply compared with the engine run by hand the way the Python node's
//! vision.py and hfengine did it: markers before the last user message's text, the placeholder widened to the
//! image's cells, the tower's rows in the prompt pass, greedy decoding; and such a prompt never
//! read from or kept in the prefix cache, never split into chunks. And a chat with Tools on, over
//! the dashboard's own port: the agent asks there what the model can do and sends it the camera's
//! picture.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brahma_dataplane::agents::host::{Host, Senses};
use brahma_dataplane::chat::node::{ExpertSource, Experts, ModelSpec, NodeChats, Settings};
use brahma_dataplane::chat::{image_json, ChatRequest, ChatService};
use brahma_dataplane::chatapi::senses::NodeAsk;
use brahma_dataplane::compute::Native;
use brahma_dataplane::connectors::Connectors;
use brahma_dataplane::pool::Pool;
use brahma_dataplane::server::Engine;
use brahma_engine::disk::DiskExperts;
use brahma_engine::folder::Folder;
use brahma_engine::image::{expand, Processor, Rgb};
use brahma_engine::tokenizer::Tokenizer;
use brahma_engine::{Image, Item, KvType, Model, Session};
use brahma_kernels::matrix::Dtype;
use brahma_media::audio::AudioMeta;
use brahma_media::extract::{Caption, Extractor, Models, Parse, Transcribe};
use brahma_media::image::ImageMeta;
use brahma_media::limits::Times;
use brahma_media::office::Office;
use brahma_media::pdf::{self, Pdf};
use brahma_media::shape::{Format, Shape};
use brahma_media::video::Video;
use futures::future::BoxFuture;
use serde_json::{json, Map, Value};

const HIDDEN: usize = 32;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const FFN: usize = 48;
/// the vision tower: hidden, heads, ffn, patch, temporal patch, merge, positions
const VH: usize = 16;
const VHEADS: usize = 2;
const VFFN: usize = 24;
const PATCH: usize = 2;
const TPATCH: usize = 2;
const MERGE: usize = 2;
const NPOS: usize = 16;
/// 256 byte tokens, then the special ones
const SPECIAL: [&str; 7] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
];
const VOCAB: usize = 256 + SPECIAL.len();
const IM_END: u32 = 258;
const VS: u32 = 259;
const IMG: u32 = 260;
const VE: u32 = 261;
const VID: u32 = 262;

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

type Tensor = (String, Vec<usize>, Vec<f32>);

/// A safetensors file of `tensors` (F16 when `half`, else F32) with `meta`.
fn safetensors(path: &Path, tensors: &[Tensor], meta: Value, half: bool) {
    let mut head = Map::new();
    head.insert("__metadata__".into(), meta);
    let mut data = Vec::new();
    for (name, shape, v) in tensors {
        let a = data.len();
        for x in v {
            if half {
                data.extend_from_slice(&half::f16::from_f32(*x).to_bits().to_le_bytes());
            } else {
                data.extend_from_slice(&x.to_le_bytes());
            }
        }
        head.insert(
            name.clone(),
            json!({"dtype": if half { "F16" } else { "F32" }, "shape": shape,
                   "data_offsets": [a, data.len()]}),
        );
    }
    let h = Value::Object(head).to_string().into_bytes();
    let mut out = (h.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&h);
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// A tiny dense model folder; `vision`: with a vision tower.
fn write_model(dir: &Path, vision: bool) {
    let mut r = Lcg(11);
    std::fs::create_dir_all(dir.join("experts")).unwrap();
    std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
    let mut arch = json!({"model_type": "qwen3_vl", "hidden": HIDDEN, "layers": LAYERS,
        "heads": HEADS, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "vocab": VOCAB, "experts": 4,
        "top_k": 2, "ffn": FFN, "rms_eps": 1e-6, "router": "softmax_topk", "qk_norm": "none",
        "shared": false, "moe_layers": [], "name": "Tiny VL"});
    if vision {
        arch["mrope_section"] = json!([2, 1, 1]);
        arch["vision"] = json!({"depth": 1, "hidden": VH, "heads": VHEADS, "ffn": VFFN,
            "in_channels": 3, "patch": PATCH, "temporal_patch": TPATCH, "merge": MERGE,
            "out_hidden": HIDDEN, "num_positions": NPOS, "rope_theta": 10000.0,
            "image_token": IMG, "video_token": VID, "vision_start": VS, "vision_end": VE});
    }
    std::fs::write(dir.join("arch.json"), arch.to_string()).unwrap();

    let mut tensors: Vec<Tensor> = Vec::new();
    let mut layers = Vec::new();
    let put = |tensors: &mut Vec<Tensor>, key: String, shape: Vec<usize>, v: Vec<f32>| {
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
            ("wq", vec![q, HIDDEN], r.vec(q * HIDDEN, 0.3)),
            ("wk", vec![kv, HIDDEN], r.vec(kv * HIDDEN, 0.3)),
            ("wv", vec![kv, HIDDEN], r.vec(kv * HIDDEN, 0.3)),
            ("wo", vec![HIDDEN, q], r.vec(HIDDEN * q, 0.3)),
        ] {
            let t = put(&mut tensors, format!("layers/{l}/{k}"), shape, v);
            d.insert(k.into(), t);
        }
        let mut mlp = Map::new();
        for (k, shape) in [
            ("gate", vec![FFN, HIDDEN]),
            ("up", vec![FFN, HIDDEN]),
            ("down", vec![HIDDEN, FFN]),
        ] {
            let n = shape.iter().product();
            let t = put(
                &mut tensors,
                format!("layers/{l}/mlp/{k}"),
                shape,
                r.vec(n, 0.3),
            );
            mlp.insert(k.into(), t);
        }
        d.insert("mlp".into(), json!({"d": mlp}));
        layers.push(json!({"d": d}));
    }
    let inv: Vec<f32> = (0..HEAD_DIM / 2)
        .map(|i| 1.0 / 10000f32.powf(2.0 * i as f32 / HEAD_DIM as f32))
        .collect();
    let mut root = Map::new();
    root.insert("layers".into(), json!({"l": layers}));
    for (k, shape, v) in [
        ("embed", vec![VOCAB, HIDDEN], r.vec(VOCAB * HIDDEN, 1.0)),
        ("norm", vec![HIDDEN], r.norm(HIDDEN)),
        ("inv_freq", vec![HEAD_DIM / 2], inv),
        ("lm_head", vec![VOCAB, HIDDEN], r.vec(VOCAB * HIDDEN, 0.5)),
    ] {
        let t = put(&mut tensors, k.into(), shape, v);
        root.insert(k.into(), t);
    }
    root.insert("rope_scale".into(), json!({"v": 1.0}));
    let tree = json!({"d": root}).to_string();
    safetensors(
        &dir.join("dense.safetensors"),
        &tensors,
        json!({"format": "brahma-dense-v1", "brahma.tree": tree}),
        false,
    );

    if vision {
        let pd = 3 * TPATCH * PATCH * PATCH;
        let mh = VH * MERGE * MERGE;
        let mut v: Vec<Tensor> = Vec::new();
        let mut t = |name: &str, shape: Vec<usize>, scale: f32, base: f32| {
            let n = shape.iter().product();
            let x = r.vec(n, scale).into_iter().map(|x| x + base).collect();
            v.push((name.to_string(), shape, x));
        };
        t("patch_embed.proj.weight", vec![VH, pd], 0.4, 0.0);
        t("patch_embed.proj.bias", vec![VH], 0.1, 0.0);
        t("pos_embed.weight", vec![NPOS, VH], 0.5, 0.0);
        let p = "blocks.0";
        for n in ["norm1", "norm2"] {
            t(&format!("{p}.{n}.weight"), vec![VH], 0.2, 1.0);
            t(&format!("{p}.{n}.bias"), vec![VH], 0.1, 0.0);
        }
        for (n, o, i) in [
            ("attn.qkv", 3 * VH, VH),
            ("attn.proj", VH, VH),
            ("mlp.linear_fc1", VFFN, VH),
            ("mlp.linear_fc2", VH, VFFN),
        ] {
            t(&format!("{p}.{n}.weight"), vec![o, i], 0.4, 0.0);
            t(&format!("{p}.{n}.bias"), vec![o], 0.1, 0.0);
        }
        t("merger.norm.weight", vec![VH], 0.2, 1.0);
        t("merger.norm.bias", vec![VH], 0.1, 0.0);
        t("merger.linear_fc1.weight", vec![mh, mh], 0.3, 0.0);
        t("merger.linear_fc1.bias", vec![mh], 0.1, 0.0);
        t("merger.linear_fc2.weight", vec![HIDDEN, mh], 0.3, 0.0);
        t("merger.linear_fc2.bias", vec![HIDDEN], 0.1, 0.0);
        safetensors(
            &dir.join("vision.safetensors"),
            &v,
            json!({"format": "brahma-vision-1"}),
            true,
        );
        std::fs::write(
            dir.join("preprocessor_config.json"),
            json!({"min_pixels": 16, "max_pixels": 1024}).to_string(),
        )
        .unwrap();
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
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
         {% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
    )
    .unwrap();
    std::fs::write(
        dir.join("generation_config.json"),
        json!({"eos_token_id": IM_END}).to_string(),
    )
    .unwrap();
}

struct FolderExperts;

impl ExpertSource for FolderExperts {
    fn experts(&self, _spec: &ModelSpec, folder: &Folder) -> Result<Experts, String> {
        Ok(Experts {
            remote: Arc::new(DiskExperts::new(folder, Dtype::F32, 1 << 20, 1)),
            ledger: None,
        })
    }
}

fn chats(dirs: &[(&Path, &str)], prompt_chunk_ms: f64) -> NodeChats {
    let c = NodeChats::new(
        3,
        Settings {
            threads: 2,
            max_sessions: 4,
            prompt_chunk_ms,
            prefix_cache_bytes: 8 << 20,
            speculate: false,
            ..Settings::default()
        },
        Arc::new(FolderExperts),
    );
    let specs: Vec<ModelSpec> = dirs
        .iter()
        .enumerate()
        .map(|(i, (d, n))| ModelSpec {
            dir: d.to_path_buf(),
            name: n.to_string(),
            ns: if i == 0 {
                String::new()
            } else {
                format!("m{i}")
            },
            primary: i == 0,
            away: false,
        })
        .collect();
    c.set_models(&specs).unwrap();
    c
}

/// A test image with structure in both directions and all three channels.
fn pattern(w: usize, h: usize, seed: usize) -> Rgb {
    let mut v = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                v.push(((x * 37 + y * 101 + c * 53 + seed * 29 + (x * y) % 7 * 11) % 256) as u8);
            }
        }
    }
    Rgb::new(w, h, v).unwrap()
}

/// The reply's last event: generate's return dict.
fn reply(c: &NodeChats, req: Value) -> Value {
    let mut h = c.start(ChatRequest::from_json(&req).unwrap()).unwrap();
    let mut last = Value::Null;
    while let Some(ev) = h.events.blocking_recv() {
        last = ev;
    }
    last
}

/// The engine run by hand on `text` (the rendered prompt, markers included) and `images`, as
/// hfengine did: expanded ids, then greedy tokens until IM_END or `n`.
fn by_hand(dir: &Path, text: &str, images: &[Rgb], n: usize) -> (Vec<u32>, Vec<u32>) {
    let folder = Folder::open(dir).unwrap();
    let model: Model = folder.model(Dtype::F32).unwrap();
    let tok = Tokenizer::from_json(
        &std::fs::read_to_string(dir.join("tokenizer/tokenizer.json")).unwrap(),
    )
    .unwrap();
    let cfg: Value = serde_json::from_str(
        &std::fs::read_to_string(dir.join("preprocessor_config.json")).unwrap(),
    )
    .unwrap();
    let proc = Processor::new(model.cfg.vision.as_ref().unwrap(), Some(&cfg)).unwrap();
    let mut px = Vec::new();
    let mut grids = Vec::new();
    for im in images {
        let p = proc.image(im).unwrap();
        px.extend_from_slice(&p.pixels);
        grids.push(p.grid);
    }
    let cells: Vec<[usize; 3]> = grids.iter().map(|&g| proc.cells(g)).collect();
    let (ids, rows) = expand(&tok.encode(text, false), IMG, &cells).unwrap();
    let emb = model.vision.as_ref().unwrap().run(&px, &grids, 1).unwrap();
    let mut at = 0;
    let imgs: Vec<Image> = rows
        .iter()
        .zip(&cells)
        .map(|(&row, g)| {
            let k = g.iter().product::<usize>() * HIDDEN;
            let im = Image {
                row,
                grid: *g,
                embeds: &emb[at..at + k],
            };
            at += k;
            im
        })
        .collect();
    let mut s = Session::for_model(&model.cfg, KvType::F32);
    let argmax = |l: &[f32]| {
        l.iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b })
            .0 as u32
    };
    let mut items = [Item {
        sess: &mut s,
        ids: &ids,
        images: &imgs,
    }];
    let mut logits = model
        .forward(&mut items, false, None, 1, true, false, None)
        .unwrap()
        .logits;
    let mut out = Vec::new();
    while out.len() < n {
        let t = argmax(&logits);
        if t == IM_END {
            break;
        }
        out.push(t);
        let mut items = [Item {
            sess: &mut s,
            ids: &[t],
            images: &[],
        }];
        logits = model
            .forward(&mut items, false, None, 1, true, false, None)
            .unwrap()
            .logits;
    }
    (ids, out)
}

const MARKS: &str = "<|vision_start|><|image_pad|><|vision_end|>";

#[test]
fn an_image_chat_is_the_engine_run_by_hand_and_skips_the_prefix_cache() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("vl");
    write_model(&dir, true);
    let c = chats(&[(&dir, "Tiny VL")], 0.0);
    assert!(c.reads_images(None) && c.reads_images(Some("Tiny VL")));
    // 21x13 is resized to 20x12 (whole 4-pixel merges): Pillow's bicubic, in Rust
    let img = pattern(21, 13, 1);
    let req = json!({"messages": [{"role": "system", "content": "be brief"},
                                  {"role": "user", "content": "what is it"}],
                     "max_new": 8, "temperature": 0, "token_ids": true,
                     "images": [image_json(&img)]});
    let text = format!(
        "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\n{MARKS}what is it<|im_end|>\n<|im_start|>assistant\n"
    );
    let (want_ids, want) = by_hand(&dir, &text, &[img], 8);
    // one placeholder widened to the 3x5 merged cells of the 6x10 patch grid
    assert_eq!(want_ids.iter().filter(|&&t| t == IMG).count(), 15);
    let r = reply(&c, req.clone());
    assert_eq!(r["type"], "result", "{r}");
    assert_eq!(r["prompt_ids"], json!(want_ids));
    assert_eq!(r["token_ids"], json!(want), "{r}");
    assert_eq!(r["prompt_tokens"], json!(want_ids.len()));
    // the same chat again: nothing was kept or looked up (the placeholders are the same for every
    // image), and the reply is the same
    let again = reply(&c, req);
    assert_eq!(again["token_ids"], r["token_ids"]);
    assert_eq!(again["cached_tokens"], 0);
    // the cache's counters are published after a pass; no lookup was a hit or a miss
    assert_eq!(c.prefix_cache("Tiny VL"), Some((0, 0)));
}

#[test]
fn two_images_in_a_raw_prompt_and_a_prompt_beside_other_chats_stay_whole() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("vl");
    write_model(&dir, true);
    // a tiny chunk budget: any other prompt is cut while a chat decodes beside it
    let c = chats(&[(&dir, "Tiny VL")], 0.001);
    let a = pattern(8, 8, 2);
    let b = pattern(12, 4, 3);
    let req = json!({"prompt": "two of them", "max_new": 6, "temperature": 0, "token_ids": true,
                     "images": [image_json(&a), image_json(&b)]});
    let (want_ids, want) = by_hand(
        &dir,
        &format!("{MARKS}{MARKS}two of them"),
        &[a.clone(), b.clone()],
        6,
    );
    // another chat decodes while the image prompt is read
    let busy = ChatRequest::from_json(&json!({"prompt": "busy busy busy", "max_new": 400,
        "temperature": 0}))
    .unwrap();
    let mut h = c.start(busy).unwrap();
    let first = h.events.blocking_recv().unwrap();
    assert_eq!(first["type"], "prefill");
    let r = reply(&c, req);
    h.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    while h.events.blocking_recv().is_some() {}
    assert_eq!(r["prompt_ids"], json!(want_ids), "{r}");
    assert_eq!(r["token_ids"], json!(want));
}

#[test]
fn images_are_refused_where_they_cannot_be_read() {
    let d = tempfile::tempdir().unwrap();
    let (vl, plain) = (d.path().join("vl"), d.path().join("plain"));
    write_model(&vl, true);
    write_model(&plain, false);
    let c = chats(&[(&vl, "Tiny VL"), (&plain, "Tiny")], 0.0);
    assert!(c.reads_images(Some("Tiny VL")) && !c.reads_images(Some("Tiny")));
    let img = image_json(&pattern(8, 8, 0));
    let err = |req: Value| {
        let r = reply(&c, req);
        assert_eq!(r["type"], "error", "{r}");
        r["error"].as_str().unwrap().to_string()
    };
    let e = err(json!({"model": "Tiny", "prompt": "x", "max_new": 2, "images": [img]}));
    assert!(e.contains("no vision tower"), "{e}");
    let e = err(
        json!({"messages": [{"role": "system", "content": "x"}], "max_new": 2,
                       "images": [img]}),
    );
    assert!(e.contains("need a user message"), "{e}");
    let e = err(
        json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}],
                       "max_new": 2, "images": [img]}),
    );
    assert!(e.contains("text message"), "{e}");
    // malformed pixels never reach the model
    let bad = json!({"width": 2, "height": 2, "rgb": "AAAA"});
    assert!(ChatRequest::from_json(&json!({"prompt": "x", "images": [bad]})).is_err());
}

#[test]
fn the_folder_opens_the_tower_from_its_fp16_file() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path().join("vl");
    write_model(&dir, true);
    let f = Folder::open(&dir).unwrap();
    assert_eq!(f.vision().unwrap()["vision_start"], VS);
    let m = f.model(Dtype::F32).unwrap();
    let v = m.vision.as_ref().unwrap();
    let img = pattern(8, 8, 0);
    let p = Processor::new(m.cfg.vision.as_ref().unwrap(), None).unwrap();
    let x = p.image(&img).unwrap();
    let e = v.run(&x.pixels, &[x.grid], 1).unwrap();
    assert_eq!(e.len(), p.cells(x.grid).iter().product::<usize>() * HIDDEN);
    assert!(e.iter().all(|v| v.is_finite()));
    // the tower missing from the folder is named
    std::fs::remove_file(dir.join("vision.safetensors")).unwrap();
    let e = Folder::open(&dir).unwrap().model(Dtype::F32).err().unwrap();
    assert!(e.0.contains("vision.safetensors is missing"), "{}", e.0);
}

/// Every picture is `pattern`, opened without a parser process and counted.
#[derive(Default)]
struct Opened(AtomicUsize);

impl Parse for Opened {
    fn image(
        &self,
        _: &[u8],
        _: usize,
        _: usize,
        _: Duration,
    ) -> brahma_media::Result<(Rgb, ImageMeta)> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let meta = ImageMeta {
            width: 21,
            height: 13,
            format: "jpeg".into(),
            frames: None,
        };
        Ok((pattern(21, 13, 1), meta))
    }
    fn audio(&self, _: &[u8], _: f64, _: Duration) -> brahma_media::Result<(Vec<f32>, AudioMeta)> {
        unreachable!("a picture")
    }
    fn video(&self, _: &[u8], _: f64, _: usize, _: Duration) -> brahma_media::Result<Video> {
        unreachable!("a picture")
    }
    fn pdf(&self, _: &[u8], _: &pdf::Limits, _: Duration) -> brahma_media::Result<Pdf> {
        unreachable!("a picture")
    }
    fn office(&self, _: &[u8], _: usize, _: usize, _: Duration) -> brahma_media::Result<Office> {
        unreachable!("a picture")
    }
    fn shape(&self, _: &[u8], _: Format, _: usize, _: Duration) -> brahma_media::Result<Shape> {
        unreachable!("a picture")
    }
}

/// No captioner: what the model gets of a picture is the picture.
struct NoModels;

impl Models for NoModels {
    fn captioner(&self) -> Option<Arc<dyn Caption>> {
        None
    }
    fn transcriber(&self) -> Option<Arc<dyn Transcribe>> {
        None
    }
}

/// A node whose camera is on and has a frame.
struct Camera;

impl NodeAsk for Camera {
    fn ask(&self, op: &str, _: Value, _: Duration) -> BoxFuture<'static, Result<Value, String>> {
        let r = match op {
            "front_capabilities" => Ok(json!({"perception.vision": true})),
            // "/9j/": a JPEG's first bytes
            "front_eyes" => Ok(json!({"frame": "/9j/", "caption": false, "items": [
                {"kind": "camera", "name": "camera", "bytes": 3, "text": "I can see a cup.",
                 "meta": {}, "warnings": [], "ms": 1, "why": "look"}]})),
            _ => Err(format!("{op} failed")),
        };
        Box::pin(async move { r })
    }
}

/// How often a picture was opened for the model of `dir` in a chat with Tools on and the camera's
/// look: the agent, the dashboard's port as the node starts it, and the model behind it.
fn pictures_with_tools_on(dir: &Path) -> usize {
    let rt = tokio::runtime::Runtime::new().unwrap();
    let home = tempfile::tempdir().unwrap();
    let opened = Arc::new(Opened::default());
    let engine = Engine::new(Pool::new(1, 16), Arc::new(Native), Some("bridge".into()));
    let files = Extractor::new(opened.clone(), Arc::new(NoModels), Times::default());
    assert!(engine.files.set(Arc::new(files)).is_ok());
    *engine.node_chats.write().unwrap() = Some(Arc::new(chats(&[(dir, "Tiny VL")], 0.0)));
    // the Python side is not asked for anything here
    let front = json!({"addr": "127.0.0.1:9", "home": home.path(), "port": 0});
    let front = rt.block_on(brahma_dataplane::dashfront::control(&engine, &front));
    assert_eq!(front["ok"], true, "{front}");
    let host = Host::new(
        home.path(),
        Arc::new(Connectors::from_env(home.path())),
        Senses {
            node: Arc::new(Camera),
            files: engine.files.get().cloned(),
        },
        rt.handle().clone(),
        front["port"].as_u64().unwrap() as u16,
        front["secret"].as_str().unwrap(),
    );
    let ask = json!({"messages": [{"role": "user", "content": "what do you see?"}],
                     "eyes": {"look_id": "l1", "why": "look"}});
    let run = host.start(ask.as_object().unwrap()).unwrap();
    // the model's weights are random: once it has begun to answer, it has read the message
    let (mut after, end) = (0, Instant::now() + Duration::from_secs(120));
    loop {
        assert!(Instant::now() < end, "the model did not answer");
        let got = run.wait(after, Duration::from_secs(1));
        let all = got["events"].as_array().unwrap();
        assert!(all.iter().all(|e| e["type"] != "error"), "{got}");
        if got["done"] == true || all.iter().any(|e| e["type"] == "text") {
            break;
        }
        after = got["next"].as_u64().unwrap() as usize;
    }
    run.stop();
    opened.0.load(Ordering::SeqCst)
}

#[test]
fn with_tools_on_a_model_that_reads_pictures_gets_the_cameras() {
    let d = tempfile::tempdir().unwrap();
    let (vl, plain) = (d.path().join("vl"), d.path().join("plain"));
    write_model(&vl, true);
    write_model(&plain, false);
    for dir in [&vl, &plain] {
        let template = dir.join("tokenizer/chat_template.jinja");
        let chat = std::fs::read_to_string(&template).unwrap();
        let tools = "{% if tools %}<|im_start|>system\n{{ tools | tojson }}\nCall one as \
                     <tool_call>\n{\"name\": ..., \"arguments\": ...}\n</tool_call><|im_end|>\n{% endif %}";
        std::fs::write(&template, format!("{tools}{chat}")).unwrap();
    }
    assert_eq!(pictures_with_tools_on(&vl), 1);
    assert_eq!(pictures_with_tools_on(&plain), 0);
}
