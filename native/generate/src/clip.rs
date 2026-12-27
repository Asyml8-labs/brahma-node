// SPDX-License-Identifier: AGPL-3.0-only
//! CLIP's text half: its tokenizer and transformer (Segmind Vega uses two of them, FLUX one).
use std::path::Path;

use brahma_engine::tokenizer::Tokenizer;
use brahma_ggml_sys::backend::Device;
use brahma_ggml_sys::graph::{Net, Tensors};
use brahma_ggml_sys::{ggml_type, GGML_TYPE_F16, GGML_TYPE_F32};
use serde_json::{json, Value};

use crate::nn::Build;
use crate::weights::{load, usual, Files, Put};
use crate::{err, read_json, Result};

/// CLIP reads this many tokens, start and end included.
pub const TOKENS: usize = 77;

/// CLIP's words and merges as the engine's tokenizer runs them, with the pipeline transformers
/// gives them (CLIPTokenizer).
pub struct ClipTokenizer {
    t: Tokenizer,
    pad: u32,
}

impl ClipTokenizer {
    pub fn from_dir(dir: &Path) -> Result<ClipTokenizer> {
        let vocab = read_json(&dir.join("vocab.json"))?;
        let merges = std::fs::read_to_string(dir.join("merges.txt"))?;
        // the first line is a version comment
        let merges: Vec<&str> = merges
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"))
            .collect();
        let special = |t: &str| {
            json!({"id": vocab[t], "content": t, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        };
        let (bos, eos) = ("<|startoftext|>", "<|endoftext|>");
        let words = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+";
        let spec = json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [special(bos), special(eos)],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "NFC"},
                {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
                {"type": "Lowercase"}]},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": words}, "behavior": "Removed", "invert": true},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                 "use_regex": true}]},
            "post_processor": {"type": "RobertaProcessing", "sep": [eos, vocab[eos]],
                               "cls": [bos, vocab[bos]], "trim_offsets": false,
                               "add_prefix_space": false},
            "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true,
                        "use_regex": true},
            "model": {"type": "BPE", "dropout": null, "unk_token": eos,
                      "continuing_subword_prefix": "", "end_of_word_suffix": "</w>",
                      "fuse_unk": false, "byte_fallback": false, "vocab": vocab,
                      "merges": merges},
        });
        let t = Tokenizer::from_json(&spec.to_string())?;
        // Vega's second tokenizer pads with "!"; the others with the end token
        let map = dir.join("special_tokens_map.json");
        let map = if map.exists() {
            read_json(&map)?
        } else {
            Value::Null
        };
        let pad = &map["pad_token"];
        let pad = pad["content"].as_str().or(pad.as_str()).unwrap_or(eos);
        let pad = t
            .token_id(pad)
            .ok_or_else(|| err("CLIP: no padding token"))?;
        Ok(ClipTokenizer { t, pad })
    }

    /// Exactly TOKENS ids and the place of the end token: cut or padded.
    pub fn encode(&self, text: &str) -> (Vec<i32>, usize) {
        let mut ids = self.t.encode(text, true);
        if ids.len() > TOKENS {
            let end = ids[ids.len() - 1];
            ids.truncate(TOKENS - 1);
            ids.push(end);
        }
        let end = ids.len() - 1;
        ids.resize(TOKENS, self.pad);
        (ids.into_iter().map(|i| i as i32).collect(), end)
    }
}

pub struct ClipText {
    tok: ClipTokenizer,
    w: Tensors,
    layers: usize,
    heads: i64,
    quick: bool,
    eps: f32,
}

/// What a text encoder made of a prompt.
pub struct Text {
    /// [features, TOKENS], the layer before the last (what SDXL reads)
    pub penultimate: Vec<f32>,
    /// the end token's features after the last layer, through the projection where there is one
    pub pooled: Vec<f32>,
}

impl ClipText {
    pub fn load(
        dev: &Device,
        tok: &Path,
        dir: &Path,
        files: &Files,
        ty: ggml_type,
        threads: usize,
    ) -> Result<ClipText> {
        let c = read_json(&dir.join("config.json"))?;
        let n = |k: &str| {
            c[k].as_u64()
                .ok_or_else(|| err(format!("CLIP config: no {k}")))
        };
        Ok(ClipText {
            tok: ClipTokenizer::from_dir(tok)?,
            w: load(dev, files, threads, |name, e| {
                Some(Put::new(name, usual(e, ty, ty)))
            })?,
            layers: n("num_hidden_layers")? as usize,
            heads: n("num_attention_heads")? as i64,
            quick: c["hidden_act"] == "quick_gelu",
            eps: c["layer_norm_eps"].as_f64().unwrap_or(1e-5) as f32,
        })
    }

    pub fn encode(&self, dev: &Device, text: &str) -> Result<Text> {
        let (ids, end) = self.tok.encode(text);
        self.run(dev.net().map_err(err)?, &ids, end)
    }

    fn run(&self, net: Net<'_>, ids: &[i32], end: usize) -> Result<Text> {
        let mut b = Build { g: net, w: &self.w };
        let n = ids.len() as i64;
        let toks = b.input_i32(ids);
        let pos = b.input_i32(&(0..n as i32).collect::<Vec<_>>());
        // each token looks at itself and the ones before it
        let mask: Vec<f32> = (0..n * n)
            .map(|i| {
                if i % n > i / n {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect();
        let mask = b.input(&mask, [n, n, 1, 1]);
        let mask = b.cast(mask, GGML_TYPE_F16);
        let emb = "text_model.embeddings";
        let mut x = b.add(
            b.get_rows(b.weight(&format!("{emb}.token_embedding.weight")), toks),
            b.get_rows(b.weight(&format!("{emb}.position_embedding.weight")), pos),
        );
        let mut penultimate = x;
        for i in 0..self.layers {
            penultimate = x;
            let l = format!("text_model.encoder.layers.{i}");
            let h = b.layer_norm(&format!("{l}.layer_norm1"), x, self.eps);
            let p = |k: &str| b.heads(b.linear(&format!("{l}.self_attn.{k}_proj"), h), self.heads);
            let a = b.attention(p("q"), p("k"), p("v"), Some(mask));
            x = b.add(x, b.linear(&format!("{l}.self_attn.out_proj"), a));
            let h = b.layer_norm(&format!("{l}.layer_norm2"), x, self.eps);
            let h = b.linear(&format!("{l}.mlp.fc1"), h);
            let h = if self.quick {
                b.gelu_quick(h)
            } else {
                b.gelu(h)
            };
            x = b.add(x, b.linear(&format!("{l}.mlp.fc2"), h));
        }
        let last = b.layer_norm("text_model.final_layer_norm", x, self.eps);
        let mut pooled = b.cont(b.slice(last, 1, end as i64, 1));
        if b.has("text_projection.weight") {
            pooled = b.linear("text_projection", pooled);
        }
        let penultimate = b.cont(penultimate);
        b.output(penultimate);
        b.output(pooled);
        let mut out = b.g.run(None).map_err(err)?;
        let pooled = out.pop().unwrap();
        Ok(Text {
            penultimate: out.pop().unwrap(),
            pooled,
        })
    }
}

/// The type text encoders run in: FP32 on the CPU, FP16 on a GPU.
pub fn text_type(cpu: bool) -> ggml_type {
    if cpu {
        GGML_TYPE_F32
    } else {
        GGML_TYPE_F16
    }
}
