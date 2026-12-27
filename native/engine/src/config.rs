// SPDX-License-Identifier: AGPL-3.0-only
//! The model's shape and options, read from its arch.json record (brahma/hfmoe.py `Arch`).

use serde_json::Value;

use crate::{err, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Router {
    /// top-k of the logits, softmax over those k (Granite)
    TopkSoftmax,
    /// softmax over every expert, then top-k, renormalized when `norm_topk`
    SoftmaxTopk,
    /// sigmoid scores; the bias picks the experts but does not weigh them (Ergo)
    SigmoidBias,
    /// a dense model's MLP cut into column slices: every slice, weight 1
    Dense,
    /// DeepSeek-V4: scores sqrt(softplus(logits)), the top k of scores + bias (or, on its hash
    /// layers, the token's experts from a table), weights the chosen scores normalized x routed_scale
    V4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QkNorm {
    None,
    /// per head, weight [head_dim]
    Head,
    /// over all heads at once, weight [heads * head_dim]
    Full,
}

/// Qwen3.8-Flash-Next / Qwen4 (qwen4_exp): the residual stream as `hc` gated copies, n-gram
/// embeddings (PLE) on some DeltaNet layers, and Qwen Sparse Attention's indexer on the attention
/// layers (qwen4.rs; brahma/qwen4exp.py writes the record).
#[derive(Clone, Debug)]
pub struct Qwen4 {
    /// residual copies and the rank of their read gates
    pub hc: usize,
    pub hc_rank: usize,
    /// zero-indexed layers with PLE
    pub ple_layers: Vec<usize>,
    pub ple_dim: usize,
    /// the PLE conv's kernel; its dilation is ngram_size
    pub ple_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_base: u64,
    pub seed: u64,
    /// token that starts a new n-gram segment
    pub eos: u32,
    /// QSA indexer: query heads (one key head), their size, the token budget, tokens per block
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
}

impl Qwen4 {
    /// hashed heads per position (table rows read per token)
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// token ids a session keeps for the next position's n-grams
    pub fn ngram_ctx(&self) -> usize {
        self.ngram_size - 1
    }

    /// the PLE conv's inputs a session keeps: (kernel - 1) * dilation
    pub fn ple_state(&self) -> usize {
        (self.ple_kernel - 1) * self.ngram_size
    }

    /// blocks QSA keeps per query
    pub fn keep_blocks(&self) -> usize {
        self.idx_budget / self.idx_ratio
    }

    /// The last position whose query still sees every key (at most budget + ratio - 1 visible).
    pub fn dense_until(&self) -> usize {
        (self.keep_blocks() + 1) * self.idx_ratio - 2
    }
}

/// V4.1's two-level indexer: the candidate source keeps, per query, the `blocks` blocks of
/// `block_size` entries with the best entry score (the query's newest block always); the index
/// sources after it pick inside those blocks.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub source: usize,
    pub blocks: usize,
    pub block_size: usize,
}

/// V4.1's engram: on `layers`, the 2- to `ngram`-grams ending at each position hash into `heads`
/// rows each of the layer's table (rows of `dim` FP8 values, an E8M0 scale per 32).
#[derive(Clone, Debug)]
pub struct Engram {
    pub layers: Vec<usize>,
    pub rows: Vec<usize>,
    pub ngram: usize,
    pub heads: usize,
    pub dim: usize,
}

impl Engram {
    /// Table rows each position reads per engram layer.
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }
}

/// DeepSeek-V4 (deepseek_v4) and V4.1 (deepseek_v41): arch.dsv4, written by brahma/dsv4.py
/// (dsv4.rs runs it). Per layer: its compress ratio, the layer whose compressor's entries it reads
/// (V4: itself) and the layer whose indexer picks them (V4: itself on csa layers; none: every causal
/// entry).
#[derive(Clone, Debug)]
pub struct Dsv4 {
    /// V4.1: no per-head query norm, compressors without position bias or overlap, index keys from
    /// the compressed latent, the delayed hyper-connection read and no head mix, the engram
    pub v41: bool,
    pub q_lora: usize,
    /// interleaved RoPE on each head's last rope_dim dims
    pub rope_dim: usize,
    pub o_groups: usize,
    pub o_lora: usize,
    /// positions each query sees, its own included
    pub window: usize,
    /// tokens per compressed entry (0: the window only)
    pub ratios: Vec<usize>,
    pub kv_src: Vec<Option<usize>>,
    pub ix_src: Vec<Option<usize>>,
    /// layers whose experts come from the token id (tid2eid)
    pub hash_layers: Vec<usize>,
    pub index_heads: usize,
    pub index_dim: usize,
    pub index_topk: usize,
    pub candidate: Option<Candidate>,
    pub engram: Option<Engram>,
    /// hyper-connections: residual streams, Sinkhorn iterations, epsilon
    pub hc: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
}

impl Dsv4 {
    /// Tokens per compressed entry of layer l (0: the window only).
    pub fn ratio(&self, l: usize) -> usize {
        self.ratios[l]
    }

    /// Layer l has a compressor (its entries are its own and later layers').
    pub fn compresses(&self, l: usize) -> bool {
        self.kv_src[l] == Some(l)
    }

    /// Layer l's indexer scores entries (its picks are its own and later layers').
    pub fn scores(&self, l: usize) -> bool {
        self.ix_src[l] == Some(l)
    }

    /// V4's csa compressors pool overlapping windows (2 x ratio rows).
    pub fn overlap(&self, l: usize) -> bool {
        !self.v41 && self.scores(l)
    }
}

/// MLA: low-rank attention with separate nope and rope head dims (Qwen3.5-MLA).
#[derive(Clone, Debug)]
pub struct Mla {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
}

/// The latest of `sources` at or before l.
fn latest(sources: &[usize], l: usize) -> Option<usize> {
    sources.iter().copied().filter(|&s| s <= l).max()
}

fn dsv4_of(v: &Value, layers: usize) -> Result<Option<Dsv4>> {
    let Some(d) = v
        .get("dsv4")
        .filter(|d| d.as_object().is_some_and(|o| !o.is_empty()))
    else {
        return Ok(None);
    };
    let ints_of = |d: &Value, k: &str| -> Result<Vec<usize>> {
        d.get(k)
            .and_then(Value::as_array)
            .ok_or_else(|| err(format!("arch: dsv4.{k} missing")))?
            .iter()
            .map(|x| {
                x.as_u64()
                    .map(|x| x as usize)
                    .ok_or_else(|| err(format!("arch: dsv4.{k} takes integers")))
            })
            .collect()
    };
    let ints = |k: &str| ints_of(d, k);
    let present = |k: &str| {
        d.get(k)
            .filter(|x| x.as_object().is_some_and(|o| !o.is_empty()))
    };
    let v41 = d.get("ratios").is_some();
    let (ratios, kv_src, ix_src, hash_layers) = if v41 {
        let ratios = ints("ratios")?;
        let (kv, ix) = (ints("kv_sources")?, ints("index_sources")?);
        let src = |s: &[usize]| -> Vec<Option<usize>> {
            (0..ratios.len())
                .map(|l| (ratios[l] > 0).then(|| latest(s, l)).flatten())
                .collect()
        };
        let (kv_src, ix_src) = (src(&kv), src(&ix));
        for (l, &r) in ratios.iter().enumerate() {
            let ok = |s: Option<usize>| s.is_some_and(|s| ratios[s] == r);
            if r > 0
                && !(ok(kv_src[l]) && ok(ix_src[l]) && kv_src[ix_src[l].unwrap_or(0)] == kv_src[l])
            {
                return Err(err(format!(
                    "arch: dsv4 layer {l} (ratio {r}) has no KV or index source of its ratio before it"
                )));
            }
        }
        (ratios, kv_src, ix_src, Vec::new())
    } else {
        let (csa, hca) = (int(d, "csa_ratio")?, int(d, "hca_ratio")?);
        let mut ratios = Vec::new();
        let mut ix_src = Vec::new();
        for (l, k) in d
            .get("kinds")
            .and_then(Value::as_array)
            .ok_or_else(|| err("arch: dsv4.kinds missing"))?
            .iter()
            .enumerate()
        {
            let (r, ix) = match k.as_str() {
                Some("sliding") => (0, None),
                Some("csa") => (csa, Some(l)),
                Some("hca") => (hca, None),
                other => return Err(err(format!("arch: dsv4 layer kind {other:?}"))),
            };
            ratios.push(r);
            ix_src.push(ix);
        }
        let kv_src = (0..ratios.len())
            .map(|l| (ratios[l] > 0).then_some(l))
            .collect();
        (ratios, kv_src, ix_src, ints("hash_layers")?)
    };
    let candidate = match present("candidate") {
        Some(c) => Some(Candidate {
            source: int(c, "source")?,
            blocks: int(c, "blocks")?,
            block_size: int(c, "block_size")?,
        }),
        None => None,
    };
    let engram = match present("engram") {
        Some(e) => Some(Engram {
            layers: ints_of(e, "layers")?,
            rows: ints_of(e, "rows")?,
            ngram: int(e, "ngram")?,
            heads: int(e, "heads")?,
            dim: int(e, "dim")?,
        }),
        None => None,
    };
    let v4 = Dsv4 {
        v41,
        q_lora: int(d, "q_lora")?,
        rope_dim: int(d, "rope_dim")?,
        o_groups: int(d, "o_groups")?,
        o_lora: int(d, "o_lora")?,
        window: int(d, "window")?,
        ratios,
        kv_src,
        ix_src,
        hash_layers,
        index_heads: int(d, "index_heads")?,
        index_dim: int(d, "index_dim")?,
        index_topk: int(d, "index_topk")?,
        candidate,
        engram,
        hc: int(d, "hc_mult")?,
        hc_iters: int(d, "hc_iters")?,
        hc_eps: num(d, "hc_eps")? as f32,
    };
    let bad_candidate = v4.candidate.as_ref().is_some_and(|c| {
        c.source >= layers
            || !v4.scores(c.source)
            || c.block_size == 0
            || c.blocks * c.block_size < v4.index_topk
    });
    let bad_engram = v4.engram.as_ref().is_some_and(|e| {
        e.ngram < 2
            || e.heads == 0
            || e.dim == 0
            || e.dim % 32 != 0
            || e.rows.len() != e.layers.len()
            || e.layers.iter().any(|&l| l >= layers)
    });
    if v4.ratios.len() != layers
        || v4.window == 0
        || v4.o_groups == 0
        || v4.rope_dim % 2 != 0
        || v4.rope_dim > v4.index_dim
        || v4.index_heads == 0
        || v4.index_topk == 0
        || v4.hc == 0
        || v4.hc_iters == 0
        || v4.hash_layers.iter().any(|&l| l >= layers)
        || (!v4.v41 && (v4.candidate.is_some() || v4.engram.is_some()))
        || bad_candidate
        || bad_engram
    {
        return Err(err(format!("arch: dsv4 settings {v4:?}")));
    }
    Ok(Some(v4))
}

#[derive(Clone, Debug)]
pub struct Config {
    pub model_type: String,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub experts: usize,
    pub top_k: usize,
    pub rms_eps: f32,
    pub router: Router,
    pub norm_topk: bool,
    pub qk_norm: QkNorm,
    pub clip_qkv: Option<f32>,
    pub attn_scale: f32,
    pub emb_mult: f32,
    pub resid_mult: f32,
    pub logits_div: f32,
    pub moe_layers: Vec<usize>,
    pub sandwich: bool,
    pub routed_scale: f32,
    /// RoPE on interleaved pairs (Ergo) instead of the two halves
    pub rope_pairs: bool,
    /// RoPE on a head's first rotary_dim dims
    pub rotary_dim: usize,
    pub window: usize,
    pub global_every: usize,
    pub global_qk_scale: Option<f32>,
    /// per layer: Gated DeltaNet (linear attention) instead of attention (Qwen3.5 / Qwen3-Next)
    pub linear: Vec<bool>,
    /// q_proj also yields a per-head output gate: out * sigmoid(gate)
    pub attn_gate: bool,
    /// DeltaNet query/key heads, value heads (each with a [k_dim][v_dim] state), their sizes, and
    /// the causal depthwise conv's kernel over q, k and v
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    pub conv_kernel: usize,
    /// the DeltaNet output norm's gate: sigmoid (qwen4_exp) instead of silu
    pub delta_sigmoid: bool,
    pub qwen4: Option<Qwen4>,
    /// MLA settings (Qwen3.5-MLA style)
    pub mla: Option<Mla>,
    /// M-RoPE (images): rotary frequencies interleaved over (t, h, w) positions, this many each
    /// for h and w (Qwen3-VL's mrope_section; all zero for text-only models)
    pub mrope: [usize; 3],
    pub vision: Option<Vision>,
    /// SwiGLU experts' clamp (gate <= limit, up in [-limit, limit]; 0: none), routed and shared
    pub swiglu_limit: f32,
    pub dsv4: Option<Dsv4>,
}

/// The vision tower (Qwen3-VL style ViT with a 2x2 patch merger; vision.rs).
#[derive(Clone, Debug)]
pub struct Vision {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub ffn: usize,
    pub in_ch: usize,
    pub patch: usize,
    pub tpatch: usize,
    pub merge: usize,
    /// the merger's output size (the text model's hidden size)
    pub out: usize,
    /// learned position grid: npos = side * side
    pub npos: usize,
    pub theta: f32,
    /// the placeholder token an image's rows carry in the prompt
    pub image_token: u32,
    pub video_token: u32,
}

impl Vision {
    /// one patch's pixel values: channels x temporal patch x patch x patch
    pub fn patch_dim(&self) -> usize {
        self.in_ch * self.tpatch * self.patch * self.patch
    }

    pub fn side(&self) -> usize {
        (self.npos as f64).sqrt().round() as usize
    }
}

fn vision_of(v: &Value) -> Result<Option<Vision>> {
    let Some(x) = v
        .get("vision")
        .filter(|x| x.as_object().is_some_and(|o| !o.is_empty()))
    else {
        return Ok(None);
    };
    let vc = Vision {
        depth: int(x, "depth")?,
        hidden: int(x, "hidden")?,
        heads: int(x, "heads")?,
        ffn: int(x, "ffn")?,
        in_ch: int(x, "in_channels")?,
        patch: int(x, "patch")?,
        tpatch: int(x, "temporal_patch")?,
        merge: int(x, "merge")?,
        out: int(x, "out_hidden")?,
        npos: int(x, "num_positions")?,
        theta: num(x, "rope_theta")? as f32,
        image_token: num(x, "image_token")? as u32,
        video_token: num(x, "video_token")? as u32,
    };
    let side = vc.side();
    if vc.heads == 0
        || vc.hidden % vc.heads != 0
        || (vc.hidden / vc.heads) % 4 != 0
        || vc.merge == 0
        || side * side != vc.npos
        || side < 2
    {
        return Err(err(format!("arch: vision settings {vc:?}")));
    }
    Ok(Some(vc))
}

fn mla_of(v: &Value) -> Result<Option<Mla>> {
    let present = |k: &str| v.get(k).is_some();
    let all_present = [
        "mla_q_lora_rank",
        "mla_kv_lora_rank",
        "mla_qk_nope_head_dim",
        "mla_qk_rope_head_dim",
        "mla_v_head_dim",
    ]
    .iter()
    .all(|&k| present(k));
    let any_present = [
        "mla_q_lora_rank",
        "mla_kv_lora_rank",
        "mla_qk_nope_head_dim",
        "mla_qk_rope_head_dim",
        "mla_v_head_dim",
    ]
    .iter()
    .any(|&k| present(k));
    if any_present && !all_present {
        return Err(err(
            "arch: MLA config: all five fields must be present or none",
        ));
    }
    if !all_present {
        return Ok(None);
    }
    let m = v
        .get("mla_q_lora_rank")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| err("arch: mla_q_lora_rank missing"))?;
    let k = v
        .get("mla_kv_lora_rank")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| err("arch: mla_kv_lora_rank missing"))?;
    let q = v
        .get("mla_qk_nope_head_dim")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| err("arch: mla_qk_nope_head_dim missing"))?;
    let r = v
        .get("mla_qk_rope_head_dim")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| err("arch: mla_qk_rope_head_dim missing"))?;
    let v = v
        .get("mla_v_head_dim")
        .and_then(Value::as_u64)
        .map(|x| x as usize)
        .ok_or_else(|| err("arch: mla_v_head_dim missing"))?;
    Ok(Some(Mla {
        q_lora_rank: m,
        kv_lora_rank: k,
        qk_nope_head_dim: q,
        qk_rope_head_dim: r,
        v_head_dim: v,
    }))
}

fn num(v: &Value, k: &str) -> Result<f64> {
    v.get(k)
        .and_then(Value::as_f64)
        .ok_or_else(|| err(format!("arch: {k} missing or not a number")))
}

fn opt_num(v: &Value, k: &str) -> Option<f64> {
    v.get(k).and_then(Value::as_f64)
}

fn int(v: &Value, k: &str) -> Result<usize> {
    Ok(num(v, k)? as usize)
}

fn qwen4_of(v: &Value, layers: usize) -> Result<Option<Qwen4>> {
    let Some(q) = v
        .get("qwen4")
        .filter(|q| q.as_object().is_some_and(|o| !o.is_empty()))
    else {
        return Ok(None);
    };
    let ple_layers: Vec<usize> = q
        .get("ple_layers")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_u64)
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default();
    let q4 = Qwen4 {
        hc: int(q, "hc")?,
        hc_rank: int(q, "hc_rank")?,
        ple_dim: int(q, "ple_dim")?,
        ple_kernel: int(q, "ple_kernel")?,
        ngram_size: int(q, "ngram_size")?,
        heads_per_ngram: int(q, "heads_per_ngram")?,
        ngram_base: num(q, "ngram_base")? as u64,
        seed: num(q, "seed")? as u64,
        eos: opt_num(q, "eos").unwrap_or(0.0) as u32,
        idx_heads: int(q, "idx_heads")?,
        idx_dim: int(q, "idx_dim")?,
        idx_budget: int(q, "idx_budget")?,
        idx_ratio: int(q, "idx_ratio")?,
        ple_layers,
    };
    if q4.hc == 0
        || q4.ngram_size < 2
        || q4.heads_per_ngram == 0
        || q4.ple_dim % q4.ngram_heads() != 0
        || q4.ple_kernel < 1
        || q4.idx_ratio == 0
        || q4.idx_budget < q4.idx_ratio
        || q4.ple_layers.iter().any(|&l| l >= layers)
    {
        return Err(err(format!("arch: qwen4 settings {q4:?}")));
    }
    if !q4.ple_layers.is_empty() && q.get("eos").and_then(Value::as_u64).is_none() {
        return Err(err("arch: qwen4 PLE needs eos"));
    }
    Ok(Some(q4))
}

fn text<'a>(v: &'a Value, k: &str, default: &'a str) -> &'a str {
    v.get(k).and_then(Value::as_str).unwrap_or(default)
}

impl Config {
    /// From an arch.json record (Arch.record()).
    pub fn from_json(s: &str) -> Result<Config> {
        let v: Value = serde_json::from_str(s).map_err(|e| err(format!("arch: {e}")))?;
        let layers = int(&v, "layers")?;
        let linear: Vec<bool> = match v.get("layer_types").and_then(Value::as_array) {
            None => vec![false; layers],
            Some(t) if t.is_empty() => vec![false; layers],
            Some(t) => t
                .iter()
                .map(|x| match x.as_str() {
                    Some("linear_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => Err(err(format!("arch: layer type {other:?}"))),
                })
                .collect::<Result<_>>()?,
        };
        if linear.len() != layers {
            return Err(err(format!(
                "arch: {} layer types for {layers} layers",
                linear.len()
            )));
        }
        let head_dim = int(&v, "head_dim")?;
        let router = match text(&v, "router", "softmax_topk") {
            "topk_softmax" => Router::TopkSoftmax,
            "softmax_topk" => Router::SoftmaxTopk,
            "sigmoid_bias" => Router::SigmoidBias,
            "dense" => Router::Dense,
            "v4" => Router::V4,
            r => return Err(err(format!("arch: router {r:?}"))),
        };
        let qk_norm = match text(&v, "qk_norm", "none") {
            "none" => QkNorm::None,
            "head" => QkNorm::Head,
            "full" => QkNorm::Full,
            q => return Err(err(format!("arch: qk_norm {q:?}"))),
        };
        let dsv4 = dsv4_of(&v, layers)?;
        let rotary = match &dsv4 {
            Some(d) => d.rope_dim,
            None => opt_num(&v, "rotary_dim").unwrap_or(0.0) as usize,
        };
        let c = Config {
            model_type: text(&v, "model_type", "").to_string(),
            hidden: int(&v, "hidden")?,
            layers,
            heads: int(&v, "heads")?,
            kv_heads: int(&v, "kv_heads")?,
            head_dim,
            vocab: int(&v, "vocab")?,
            experts: int(&v, "experts")?,
            top_k: int(&v, "top_k")?,
            rms_eps: num(&v, "rms_eps")? as f32,
            router,
            norm_topk: v.get("norm_topk").and_then(Value::as_bool).unwrap_or(false),
            qk_norm,
            clip_qkv: opt_num(&v, "clip_qkv").map(|x| x as f32),
            attn_scale: opt_num(&v, "attn_scale")
                .map(|x| x as f32)
                .unwrap_or(1.0 / (head_dim as f32).sqrt()),
            emb_mult: opt_num(&v, "emb_mult").unwrap_or(1.0) as f32,
            resid_mult: opt_num(&v, "resid_mult").unwrap_or(1.0) as f32,
            logits_div: opt_num(&v, "logits_div").unwrap_or(1.0) as f32,
            moe_layers: v
                .get("moe_layers")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default(),
            sandwich: v.get("sandwich").and_then(Value::as_bool).unwrap_or(false),
            routed_scale: opt_num(&v, "routed_scale").unwrap_or(1.0) as f32,
            rope_pairs: text(&v, "rope_style", "half") == "pairs",
            rotary_dim: if rotary == 0 { head_dim } else { rotary },
            window: match &dsv4 {
                Some(d) => d.window,
                None => opt_num(&v, "window").unwrap_or(0.0) as usize,
            },
            global_every: opt_num(&v, "global_every").unwrap_or(0.0) as usize,
            global_qk_scale: opt_num(&v, "global_qk_scale").map(|x| x as f32),
            attn_gate: v.get("attn_gate").and_then(Value::as_bool).unwrap_or(false),
            lin_k_heads: opt_num(&v, "lin_k_heads").unwrap_or(0.0) as usize,
            lin_v_heads: opt_num(&v, "lin_v_heads").unwrap_or(0.0) as usize,
            lin_k_dim: opt_num(&v, "lin_k_dim").unwrap_or(0.0) as usize,
            lin_v_dim: opt_num(&v, "lin_v_dim").unwrap_or(0.0) as usize,
            conv_kernel: opt_num(&v, "conv_kernel").unwrap_or(0.0) as usize,
            delta_sigmoid: v
                .get("qwen4")
                .and_then(|q| q.get("gate_act"))
                .and_then(Value::as_str)
                == Some("sigmoid"),
            qwen4: qwen4_of(&v, layers)?,
            mla: mla_of(&v)?,
            mrope: match v.get("mrope_section").and_then(Value::as_array) {
                Some(a) if a.len() == 3 => {
                    let m: Vec<usize> = a
                        .iter()
                        .filter_map(Value::as_u64)
                        .map(|x| x as usize)
                        .collect();
                    if m.len() != 3 {
                        return Err(err("arch: mrope_section takes 3 integers"));
                    }
                    [m[0], m[1], m[2]]
                }
                // Python's Arch writes an empty list for text-only models
                Some(a) if a.is_empty() => [0; 3],
                None => [0; 3],
                Some(_) => return Err(err("arch: mrope_section takes 3 integers")),
            },
            vision: vision_of(&v)?,
            swiglu_limit: opt_num(&v, "swiglu_limit").unwrap_or(0.0) as f32,
            dsv4,
            linear,
        };
        if let Some(d) = &c.dsv4 {
            if c.kv_heads != 1
                || c.router != Router::V4
                || c.hybrid()
                || c.vision.is_some()
                || (c.heads * c.head_dim) % d.o_groups != 0
                || d.rope_dim > c.head_dim
            {
                return Err(err(
                    "arch: DeepSeek-V4 takes one K=V head, the v4 router, no DeltaNet layers or vision, and o_groups dividing its heads",
                ));
            }
        } else if c.router == Router::V4 {
            return Err(err("arch: the v4 router needs the dsv4 settings"));
        }
        if let Some(vc) = &c.vision {
            if vc.out != c.hidden || c.mrope == [0; 3] || vc.image_token as usize >= c.vocab {
                return Err(err(
                    "arch: a vision tower needs out_hidden = hidden, an mrope_section and its image token in the vocabulary",
                ));
            }
        }
        if let Some(q) = &c.qwen4 {
            if q.ple_layers.iter().any(|&l| !c.linear[l]) || c.rotary_dim > q.idx_dim {
                return Err(err(
                    "arch: qwen4 PLE on a DeltaNet layer only, RoPE within the indexer's head",
                ));
            }
        }
        if let Some(m) = &c.mla {
            if m.q_lora_rank == 0
                || m.kv_lora_rank == 0
                || m.qk_nope_head_dim == 0
                || m.qk_rope_head_dim == 0
                || m.v_head_dim == 0
            {
                return Err(err(format!(
                    "arch: MLA fields must be positive, got {:?}",
                    m
                )));
            }
        }
        if c.hybrid()
            && (c.lin_k_heads == 0
                || c.lin_v_heads % c.lin_k_heads != 0
                || c.lin_k_dim == 0
                || c.lin_v_dim == 0
                || c.conv_kernel < 2)
        {
            return Err(err(format!(
                "arch: DeltaNet {} key heads of {}, {} value heads of {}, conv kernel {}",
                c.lin_k_heads, c.lin_k_dim, c.lin_v_heads, c.lin_v_dim, c.conv_kernel
            )));
        }
        if c.heads == 0 || c.kv_heads == 0 || c.heads % c.kv_heads != 0 {
            return Err(err(format!(
                "arch: {} heads over {} kv heads",
                c.heads, c.kv_heads
            )));
        }
        if c.rotary_dim > head_dim || c.rotary_dim % 2 != 0 {
            return Err(err(format!(
                "arch: rotary_dim {} for head_dim {head_dim}",
                c.rotary_dim
            )));
        }
        if c.top_k == 0 || c.top_k > c.experts {
            return Err(err(format!(
                "arch: top_k {} of {} experts",
                c.top_k, c.experts
            )));
        }
        Ok(c)
    }

    /// Layer l attends to everything, without rotary positions (Ergo's every n-th layer).
    pub fn is_global(&self, l: usize) -> bool {
        self.global_every > 0 && (l + 1) % self.global_every == 0
    }

    /// How many positions, the newest included, layer l attends to (0: all).
    pub fn window_of(&self, l: usize) -> usize {
        if self.is_global(l) {
            0
        } else {
            self.window
        }
    }

    /// Some layers are Gated DeltaNet, with a fixed-size state instead of a growing K/V cache.
    pub fn hybrid(&self) -> bool {
        self.linear.iter().any(|&x| x)
    }

    /// Width of a DeltaNet layer's conv input: q, k and v of every head.
    pub fn lin_conv(&self) -> usize {
        2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim
    }

    /// A DeltaNet layer's recurrent state: [v_heads][k_dim][v_dim].
    pub fn lin_state(&self) -> usize {
        self.lin_v_heads * self.lin_k_dim * self.lin_v_dim
    }

    /// Width of the q section of the fused QKV row: with an output gate, each head's queries are
    /// followed by its gate values.
    pub fn q_width(&self) -> usize {
        if self.attn_gate {
            2 * self.q_dim()
        } else {
            self.q_dim()
        }
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Width of the residual stream: hidden, or hc copies of it (qwen4_exp).
    pub fn resid(&self) -> usize {
        self.qwen4.as_ref().map_or(1, |q| q.hc) * self.hidden
    }
}

#[cfg(test)]
mod tests {
    use super::Config;

    fn arch(mrope: &str) -> String {
        format!(
            r#"{{"hidden": 64, "layers": 1, "heads": 4, "kv_heads": 2, "head_dim": 16,
                "vocab": 8, "experts": 2, "top_k": 1, "rms_eps": 1e-6,
                "router": "softmax_topk"{mrope}}}"#
        )
    }

    /// Python's Arch record writes `"mrope_section": []` for every text-only model, so an
    /// empty list has to read as "no M-RoPE" or no converted folder opens.
    #[test]
    fn an_empty_mrope_section_means_plain_rope() {
        assert_eq!(Config::from_json(&arch("")).unwrap().mrope, [0; 3]);
        let empty = Config::from_json(&arch(r#", "mrope_section": []"#)).unwrap();
        assert_eq!(empty.mrope, [0; 3]);
        let set = Config::from_json(&arch(r#", "mrope_section": [2, 3, 3]"#)).unwrap();
        assert_eq!(set.mrope, [2, 3, 3]);
        assert!(Config::from_json(&arch(r#", "mrope_section": [2, 3]"#)).is_err());
    }

    #[test]
    fn mla_config_parses_and_exposes_all_fields() {
        let json = arch(
            r#", "mla_q_lora_rank": 64, "mla_kv_lora_rank": 128,
          "mla_qk_nope_head_dim": 32, "mla_qk_rope_head_dim": 16, "mla_v_head_dim": 128"#,
        );
        let c = Config::from_json(&json).unwrap();
        let m = c.mla.unwrap();
        assert_eq!(m.q_lora_rank, 64);
        assert_eq!(m.kv_lora_rank, 128);
        assert_eq!(m.qk_nope_head_dim, 32);
        assert_eq!(m.qk_rope_head_dim, 16);
        assert_eq!(m.v_head_dim, 128);
    }

    #[test]
    fn mla_absent_is_none() {
        let c = Config::from_json(&arch("")).unwrap();
        assert!(c.mla.is_none());
    }

    #[test]
    fn partial_mla_config_is_an_error() {
        let json = arch(
            r#", "mla_q_lora_rank": 64, "mla_kv_lora_rank": 128,
          "mla_qk_nope_head_dim": 32, "mla_qk_rope_head_dim": 16"#,
        );
        assert!(Config::from_json(&json).is_err());
    }
}
