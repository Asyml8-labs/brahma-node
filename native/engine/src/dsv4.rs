// SPDX-License-Identifier: AGPL-3.0-only
//! DeepSeek-V4 (deepseek_v4: DeepSeek-V4-Flash, V4-Pro) and V4.1 (deepseek_v41: DeepSeek-V4.1-Flash),
//! the passes brahma/dsv4.py's `Reference` and `Reference41` define, over the engine's matrices,
//! routed experts and sessions.
//!
//!   attention   one K = V head after a low-rank query projection; interleaved RoPE on each head's
//!               last rope_dim dims (the main tables on window-only layers, the compressed YaRN tables
//!               on compressed layers), a learned sink logit per head, the output de-rotated at the
//!               query's position and projected per group of heads (o_groups) then back to hidden.
//!               Every query sees the last `window` positions; a compressed layer also sees entries
//!               a compressor makes, one per `ratio` tokens (softmax-gated pooling of the window's
//!               projected rows, RMSNorm, RoPE at the window's start; ratio 1: the projected row).
//!               V4: csa layers pool overlapping windows and see the top index_topk entries a
//!               Lightning Indexer picks (its own compressor; per head ReLU(q . k), weighted per
//!               token; ties at the k-th score go to the earliest entries); hca layers every causal
//!               entry. V4.1: only KV sources compress, later layers of the ratio read the latest
//!               source's entries; index keys come from the source's latent (wk, k_norm), only index
//!               sources score and the layers between reuse their picks; the candidate source keeps
//!               per query the best blocks of entries (its newest block always), and the index
//!               sources after it pick inside them.
//!   residual    hc streams per token: before attention and before the MoE a mix reads them
//!               (sigmoid weights), writes the branch back (2 sigmoid) and mixes the streams (a
//!               softmax made doubly stochastic by Sinkhorn steps). V4: each branch reads with its
//!               own mix and a head folds the streams for the LM head. V4.1: a branch reads with the
//!               mix computed before the previous branch, and the last FFN's folds the streams.
//!   engram      V4.1, on its engram layers before the block: the n-grams ending at each position,
//!               over a compressed token map, hash to rows of a memory-mapped FP8 table; their
//!               projection gives a key per stream and a shared value, added to each stream by
//!               sigmoid(signed sqrt(normalized stream . key)).
//!   moe         scores sqrt(softplus), hash routing (tid2eid) on V4's first layers, bias-corrected
//!               top k on the rest; the SwiGLU clamp (Opts::swiglu_limit) on routed and shared alike.
//!
//! A session (`State`) keeps per layer the last window - 1 keys and, per compressor, the rows of
//! the window it is filling (and, overlapping, the one before), every entry made (and V4.1's index
//! keys), and for the engram the last token ids. A pass stages each session's new state and commits
//! it only when the whole pass succeeded.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use brahma_kernels::{pool, Dtype, Matrix, Opts, Store};

use crate::config::{Config, Dsv4};
use crate::forward::{Item, Out, Remote, Times};
use crate::model::{block, lin, matrix, Builder, Ffn, Layer, Lin, Mixer, Model, Moe};
use crate::ops;
use crate::{err, Result};

/// A hyper-connection mix: `w` [outputs][hc * hidden] (FP32: it weighs the residual itself),
/// `base` [outputs] and `scale` (3 for a layer's read, write and stream mix; 1 for the head).
pub struct Mix {
    w: Matrix,
    base: Vec<f32>,
    scale: Vec<f32>,
}

/// One engram layer's FP8 table: [rows][dim] E4M3 bytes and [rows][dim / 32] E8M0 scales, memory-
/// mapped from engram.safetensors (map_engram) or kept alive from the caller's buffers.
pub struct EngramTable {
    rows: usize,
    dim: usize,
    w: Store<u8>,
    s: Store<u8>,
}

impl EngramTable {
    pub fn new(w: Store<u8>, s: Store<u8>, rows: usize, dim: usize) -> Result<EngramTable> {
        if dim % 32 != 0
            || w.as_slice().len() != rows * dim
            || s.as_slice().len() != rows * dim / 32
        {
            return Err(err(format!(
                "engram table: {} values and {} scales for [{rows}, {dim}]",
                w.as_slice().len(),
                s.as_slice().len()
            )));
        }
        Ok(EngramTable { rows, dim, w, s })
    }

    /// Row r widened to FP32 (each value times its block's scale, exactly).
    fn row(&self, r: usize, out: &mut [f32]) {
        let lut = e4m3();
        let w = &self.w.as_slice()[r * self.dim..(r + 1) * self.dim];
        let s = &self.s.as_slice()[r * self.dim / 32..(r + 1) * self.dim / 32];
        for ((o, v), &sc) in out.chunks_exact_mut(32).zip(w.chunks_exact(32)).zip(s) {
            let f = (sc as f32 - 127.0).exp2();
            o.iter_mut()
                .zip(v)
                .for_each(|(o, &b)| *o = lut[b as usize] * f);
        }
    }
}

/// FP8 E4M3 (fn: no infinities, 0x7f / 0xff NaN) for each byte.
fn e4m3() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (b, v) in t.iter_mut().enumerate() {
            let (e, m) = ((b >> 3) & 15, (b & 7) as f32);
            let x = if e == 15 && b & 7 == 7 {
                f32::NAN
            } else if e == 0 {
                m / 8.0 * (-6f32).exp2()
            } else {
                (1.0 + m / 8.0) * (e as f32 - 7.0).exp2()
            };
            *v = if b & 0x80 != 0 { -x } else { x };
        }
        t
    })
}

/// The engram tables of an engram file (dsv4.ENGRAM_FILE: safetensors, "L<layer>.weight" [rows][dim]
/// and "L<layer>.scale" [rows][dim / 32], U8, format "brahma-engram-v1"), memory-mapped: layer ->
/// table. A token reads a few rows, so only the pages a chat touches are ever read.
pub fn map_engram(path: &Path) -> Result<Vec<(usize, EngramTable)>> {
    let e = |m: String| err(format!("{}: {m}", path.display()));
    let f = std::fs::File::open(path).map_err(|x| e(x.to_string()))?;
    // SAFETY: the file is only ever replaced by rename, never truncated in place (as expert files).
    let map = Arc::new(unsafe { memmap2::Mmap::map(&f) }.map_err(|x| e(x.to_string()))?);
    if map.len() < 8 {
        return Err(e("too short".into()));
    }
    let hl = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
    if 8 + hl > map.len() {
        return Err(e("header past the end".into()));
    }
    let head: serde_json::Value =
        serde_json::from_slice(&map[8..8 + hl]).map_err(|x| e(x.to_string()))?;
    let obj = head
        .as_object()
        .ok_or_else(|| e("header not an object".into()))?;
    let fmt = obj
        .get("__metadata__")
        .and_then(|m| m.get("format"))
        .and_then(|f| f.as_str());
    if fmt != Some("brahma-engram-v1") {
        return Err(e(format!("not a brahma engram table (format {fmt:?})")));
    }
    let base = 8 + hl;
    // per layer: its values and its scales, each (bytes, rows, columns)
    type Part = Option<(Store<u8>, usize, usize)>;
    let mut parts: HashMap<usize, [Part; 2]> = HashMap::new();
    for (name, t) in obj {
        if name == "__metadata__" {
            continue;
        }
        let (l, kind) = name
            .strip_prefix('L')
            .and_then(|x| x.split_once('.'))
            .and_then(|(l, k)| Some((l.parse::<usize>().ok()?, k)))
            .ok_or_else(|| e(format!("tensor {name}")))?;
        let slot = match kind {
            "weight" => 0,
            "scale" => 1,
            _ => return Err(e(format!("tensor {name}"))),
        };
        let nums = |k: &str| -> Vec<usize> {
            t.get(k)
                .and_then(|s| s.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as usize)
                        .collect()
                })
                .unwrap_or_default()
        };
        let (shape, offs) = (nums("shape"), nums("data_offsets"));
        if shape.len() != 2
            || offs.len() != 2
            || t.get("dtype").and_then(|d| d.as_str()) != Some("U8")
            || offs[1] - offs[0] != shape[0] * shape[1]
        {
            return Err(e(format!("{name}: shape {shape:?}, offsets {offs:?}")));
        }
        let st = Store::from_mmap(map.clone(), base + offs[0], shape[0] * shape[1])
            .map_err(|x| e(x.to_string()))?;
        parts.entry(l).or_default()[slot] = Some((st, shape[0], shape[1]));
    }
    let mut out = Vec::new();
    for (l, [w, s]) in parts {
        let (Some((w, rows, dim)), Some((s, _, _))) = (w, s) else {
            return Err(e(format!(
                "layer {l}: a table without its weights or scales"
            )));
        };
        out.push((l, EngramTable::new(w, s, rows, dim)?));
    }
    out.sort_by_key(|x| x.0);
    Ok(out)
}

/// How an engram layer hashes: per n-gram position its multiplier [ngram], and per (n, head) the
/// bucket modulus and the bucket's first row [(ngram - 1) * heads].
#[derive(Clone, Debug)]
pub struct EngramHash {
    pub mult: Vec<i64>,
    pub primes: Vec<i64>,
    pub offsets: Vec<i64>,
}

/// The engram's hashing parameters (dense["engram"]): each token id's id in the compressed
/// vocabulary, the pad token's (positions before the sequence), and each layer's EngramHash.
#[derive(Clone, Debug, Default)]
pub struct EngramSpec {
    pub token_map: Vec<u32>,
    pub pad: u32,
    pub layers: HashMap<usize, EngramHash>,
}

/// An engram layer: the rows' projection to a key per stream then the value [(hc + 1) * hidden]
/// [(ngram - 1) * heads * dim], the streams' gate weights q x k [hc * hidden], the table, the hash.
pub struct Engram {
    wkv: Lin,
    qk: Vec<f32>,
    table: EngramTable,
    hash: EngramHash,
}

/// A layer's parts outside attention and the MoE: the hyper-connections before each, on a hash
/// layer each token's experts [vocab][top_k] (tid2eid), and on an engram layer its engram.
pub struct Parts {
    attn: Mix,
    ffn: Mix,
    tid2eid: Option<Vec<u32>>,
    engram: Option<Engram>,
}

impl Parts {
    pub fn nbytes(&self) -> usize {
        self.attn.w.nbytes()
            + self.ffn.w.nbytes()
            + self.tid2eid.as_ref().map_or(0, |t| 4 * t.len())
            + self.engram.as_ref().map_or(0, |e| e.wkv.nbytes())
    }
}

/// The model-wide parts: V4's head that folds the streams, the compressed RoPE (the main RoPE is
/// Model::inv_freq and rope_scale), and the engram's token map and pad id.
pub struct Head {
    mix: Option<Mix>,
    inv_freq: Vec<f32>,
    scale: f32,
    token_map: Vec<u32>,
    pad: u32,
}

/// A compressor: kv (then gate) rows fused, [(1 or 2) * wide][hidden]; V4's position bias
/// [ratio][wide] (empty: none); the entries' norm [width]. `wide` is 2 * width when windows
/// overlap (V4's csa), else width. Without a gate (V4.1's ratio 1) an entry is its row.
pub struct Comp {
    proj: Lin,
    ape: Vec<f32>,
    norm: Vec<f32>,
    width: usize,
    ratio: usize,
    overlap: bool,
    gated: bool,
}

impl Comp {
    fn wide(&self) -> usize {
        if self.overlap {
            2 * self.width
        } else {
            self.width
        }
    }

    /// Values per projected row.
    fn row_width(&self) -> usize {
        if self.gated {
            2 * self.wide()
        } else {
            self.wide()
        }
    }

    fn ape(&self, s: usize, j: usize) -> f32 {
        if self.ape.is_empty() {
            0.0
        } else {
            self.ape[s * self.wide() + j]
        }
    }
}

/// An indexer that scores: its queries [heads * dim][q_lora] and the per-token weights of its
/// heads [heads][hidden] (FP32: they pick entries); V4's has its own compressor for the keys.
pub struct Indexer {
    comp: Option<Comp>,
    wq: Lin,
    wproj: Matrix,
}

/// V4.1's index keys on a KV source: from each latent, wk [index_dim][head_dim] then k_norm.
pub struct KeyProj {
    wk: Lin,
    norm: Vec<f32>,
}

pub struct Attn {
    wq_a: Lin,
    q_norm: Vec<f32>,
    wq_b: Lin,
    wkv: Lin,
    kv_norm: Vec<f32>,
    /// per group [o_lora][heads * head_dim / o_groups]
    wo_a: Vec<Lin>,
    wo_b: Lin,
    sinks: Vec<f32>,
    comp: Option<Comp>,
    index: Option<Indexer>,
    keys: Option<KeyProj>,
}

impl Attn {
    pub fn nbytes(&self) -> usize {
        let comp = |c: &Comp| c.proj.nbytes();
        self.wq_a.nbytes()
            + self.wq_b.nbytes()
            + self.wkv.nbytes()
            + self.wo_a.iter().map(Lin::nbytes).sum::<usize>()
            + self.wo_b.nbytes()
            + self.comp.as_ref().map_or(0, comp)
            + self.index.as_ref().map_or(0, |i| {
                i.comp.as_ref().map_or(0, comp) + i.wq.nbytes() + i.wproj.nbytes()
            })
            + self.keys.as_ref().map_or(0, |k| k.wk.nbytes())
    }
}

/// A compressor's session state: the projected rows (kv | gate, before any position bias) from
/// position `row0` on, the entries made so far [count][width], and (V4.1) their index keys
/// [count][index_dim].
#[derive(Clone, Default)]
struct Pooled {
    rows: Vec<f32>,
    row0: usize,
    entries: Vec<f32>,
    keys: Vec<f32>,
}

#[derive(Clone, Default)]
struct LayerState {
    /// the rotated K (= V) rows of the last window - 1 positions
    win: Vec<f32>,
    comp: Option<Pooled>,
    index: Option<Pooled>,
}

impl LayerState {
    /// The compressor's state (index: V4's indexer's).
    fn pooled(&self, index: bool) -> &Pooled {
        if index { &self.index } else { &self.comp }
            .as_ref()
            .expect("compressor state")
    }
}

/// A DeepSeek-V4 / V4.1 session's cache.
#[derive(Clone)]
pub struct State {
    layers: Vec<LayerState>,
    /// the engram's n-grams: the last ngram - 1 token ids
    ids: Vec<u32>,
}

impl State {
    pub fn new(d: &Dsv4) -> State {
        State {
            layers: (0..d.ratios.len())
                .map(|l| LayerState {
                    win: Vec::new(),
                    comp: d.compresses(l).then(Pooled::default),
                    index: (!d.v41 && d.scores(l)).then(Pooled::default),
                })
                .collect(),
            ids: Vec::new(),
        }
    }

    pub fn nbytes(&self) -> usize {
        let p = |x: &Option<Pooled>| {
            x.as_ref()
                .map_or(0, |p| p.rows.len() + p.entries.len() + p.keys.len())
        };
        4 * (self.ids.len()
            + self
                .layers
                .iter()
                .map(|l| l.win.len() + p(&l.comp) + p(&l.index))
                .sum::<usize>())
    }

    fn commit(&mut self, staged: Vec<LayerState>, ids: Vec<u32>) {
        self.ids = ids;
        for (st, new) in self.layers.iter_mut().zip(staged) {
            st.win = new.win;
            for (old, new) in [(&mut st.comp, new.comp), (&mut st.index, new.index)] {
                if let (Some(o), Some(n)) = (old.as_mut(), new) {
                    o.rows = n.rows;
                    o.row0 = n.row0;
                    o.entries.extend_from_slice(&n.entries);
                    o.keys.extend_from_slice(&n.keys);
                }
            }
        }
    }
}

// -- loading ------------------------------------------------------------------------------------

impl Builder {
    fn v4_lin(&mut self, name: &str, n: usize, k: usize, dtype: Dtype) -> Result<Lin> {
        let gpu = self.gpu();
        let w = self.vec(name, n * k)?;
        let m = matrix(w, n, k, dtype, gpu.as_ref(), name, &mut self.fb)?;
        Ok(lin(m, gpu.as_ref(), name, &mut self.fb))
    }

    fn v4_f32(&mut self, name: &str, n: usize, k: usize) -> Result<Matrix> {
        Matrix::from_f32(Store::from_vec(self.vec(name, n * k)?), n, k, Dtype::F32)
            .map_err(|e| err(format!("{name}: {e}")))
    }

    fn v4_mix(
        &mut self,
        pre: &str,
        outs: usize,
        hc: usize,
        h: usize,
        scales: usize,
    ) -> Result<Mix> {
        Ok(Mix {
            w: self.v4_f32(&format!("{pre}.fn"), outs, hc * h)?,
            base: self.vec(&format!("{pre}.base"), outs)?,
            scale: self.vec(&format!("{pre}.scale"), scales)?,
        })
    }

    /// A compressor from "{pre}.wkv", ".wgate" (gated), ".ape" (V4) and ".norm".
    #[allow(clippy::too_many_arguments)]
    fn v4_comp(
        &mut self,
        pre: &str,
        width: usize,
        ratio: usize,
        overlap: bool,
        v41: bool,
        h: usize,
        dtype: Dtype,
    ) -> Result<Comp> {
        let wide = if overlap { 2 * width } else { width };
        let gated = !v41 || ratio > 1;
        let mut w = self.vec(&format!("{pre}.wkv"), wide * h)?;
        if gated {
            w.extend(self.vec(&format!("{pre}.wgate"), wide * h)?);
        }
        let rw = w.len() / h;
        self.put(&format!("{pre}.kv_gate"), w, vec![rw, h])?;
        Ok(Comp {
            proj: self.v4_lin(&format!("{pre}.kv_gate"), rw, h, dtype)?,
            ape: if v41 {
                Vec::new()
            } else {
                self.vec(&format!("{pre}.ape"), ratio * wide)?
            },
            norm: self.vec(&format!("{pre}.norm"), width)?,
            width,
            ratio,
            overlap,
            gated,
        })
    }

    /// Layer l of a DeepSeek-V4 or V4.1 model (brahma/dsv4.py export_model's and dsv4_export's keys).
    pub(crate) fn v4_layer(
        &mut self,
        cfg: &Config,
        l: usize,
        dtype: Dtype,
        shift: f32,
    ) -> Result<Layer> {
        let d = cfg.dsv4.as_ref().expect("dsv4");
        let (h, hd, heads, e) = (cfg.hidden, cfg.head_dim, cfg.heads, cfg.experts);
        let p = |k: &str| format!("L{l}.{k}");
        let (ql, g, ol, id) = (d.q_lora, d.o_groups, d.o_lora, d.index_dim);
        let gw = heads * hd / g;
        let wo_a = self.vec(&p("wo_a"), g * ol * gw)?;
        let mut groups = Vec::with_capacity(g);
        for (i, w) in wo_a.chunks_exact(ol * gw).enumerate() {
            let name = p(&format!("wo_a.{i}"));
            self.put(&name, w.to_vec(), vec![ol, gw])?;
            groups.push(self.v4_lin(&name, ol, gw, dtype)?);
        }
        let r = d.ratio(l);
        let comp = match d.compresses(l) {
            true => Some(self.v4_comp(&p("comp"), hd, r, d.overlap(l), d.v41, h, dtype)?),
            false => None,
        };
        let index = match d.scores(l) {
            true => Some(Indexer {
                comp: match d.v41 {
                    true => None,
                    false => Some(self.v4_comp(&p("index"), id, r, true, false, h, dtype)?),
                },
                wq: self.v4_lin(&p("index.wq_b"), d.index_heads * id, ql, dtype)?,
                wproj: self.v4_f32(&p("index.wproj"), d.index_heads, h)?,
            }),
            false => None,
        };
        let keys = match d.v41 && d.compresses(l) {
            true => Some(KeyProj {
                wk: self.v4_lin(&p("index.wk"), id, hd, dtype)?,
                norm: self.norm_of(&p("index.k_norm"), id, shift)?,
            }),
            false => None,
        };
        let attn = Attn {
            wq_a: self.v4_lin(&p("wq_a"), ql, h, dtype)?,
            q_norm: self.norm_of(&p("q_norm"), ql, shift)?,
            wq_b: self.v4_lin(&p("wq_b"), heads * hd, ql, dtype)?,
            wkv: self.v4_lin(&p("wkv"), hd, h, dtype)?,
            kv_norm: self.norm_of(&p("kv_norm"), hd, shift)?,
            wo_a: groups,
            wo_b: self.v4_lin(&p("wo_b"), h, g * ol, dtype)?,
            sinks: self.vec(&p("sinks"), heads)?,
            comp,
            index,
            keys,
        };
        let engram = match d.engram.as_ref().filter(|en| en.layers.contains(&l)) {
            Some(en) => {
                let table = self
                    .engram
                    .remove(&l)
                    .ok_or_else(|| err(format!("layer {l}: its engram table is not loaded")))?;
                let hash = self
                    .engram_spec
                    .as_ref()
                    .and_then(|s| s.layers.get(&l))
                    .cloned()
                    .ok_or_else(|| err(format!("layer {l}: its engram hashing is not loaded")))?;
                let i = en
                    .layers
                    .iter()
                    .position(|&x| x == l)
                    .expect("engram layer");
                let cols = en.cols();
                if table.dim != en.dim
                    || table.rows != en.rows[i]
                    || hash.mult.len() != en.ngram
                    || hash.primes.len() != cols
                    || hash.offsets.len() != cols
                    || (0..cols).any(|j| {
                        hash.primes[j] <= 0 || hash.offsets[j] + hash.primes[j] > table.rows as i64
                    })
                {
                    return Err(err(format!(
                        "layer {l}: engram table [{}, {}] or hashing {hash:?} against {en:?}",
                        table.rows, table.dim
                    )));
                }
                let mut qk = self.vec(&p("engram.q"), d.hc * h)?;
                let k = self.vec(&p("engram.k"), d.hc * h)?;
                qk.iter_mut().zip(&k).for_each(|(q, &k)| *q *= k);
                Some(Engram {
                    wkv: self.v4_lin(&p("engram.wkv"), (d.hc + 1) * h, cols * en.dim, dtype)?,
                    qk,
                    table,
                    hash,
                })
            }
            None => None,
        };
        let mw = (2 + d.hc) * d.hc;
        let hash = d.hash_layers.contains(&l);
        let tid2eid = if hash {
            let t = self.vec(&p("tid2eid"), cfg.vocab * cfg.top_k)?;
            if t.iter()
                .any(|&x| x < 0.0 || x as usize >= e || x.fract() != 0.0)
            {
                return Err(err(format!("{}: experts outside 0..{e}", p("tid2eid"))));
            }
            Some(t.into_iter().map(|x| x as u32).collect())
        } else {
            None
        };
        let router = self.v4_f32(&p("router"), e, h)?;
        let bias = if hash {
            None
        } else {
            Some(self.vec(&p("bias"), e)?)
        };
        let mut fb = std::mem::take(&mut self.fb);
        // on the CPU: the GPU's FFN graph has no SwiGLU clamp
        let shared = block(self, &p("shared"), h, cfg.rms_eps, dtype, None, &mut fb);
        self.fb = fb;
        Ok(Layer {
            n1: self.norm_of(&p("n1"), h, shift)?,
            n2: self.norm_of(&p("n2"), h, shift)?,
            hca: None,
            hcm: None,
            ple: None,
            v4: Some(Box::new(Parts {
                attn: self.v4_mix(&p("hc_attn"), mw, d.hc, h, 3)?,
                ffn: self.v4_mix(&p("hc_ffn"), mw, d.hc, h, 3)?,
                tid2eid,
                engram,
            })),
            post_attn: None,
            post_ffn: None,
            gate_attn: None,
            gate_ffn: None,
            mixer: Mixer::V4(Box::new(attn)),
            ffn: Ffn::Moe(Moe {
                router,
                bias,
                shared: Some(shared?),
                shared_gate: None,
                experts: std::sync::RwLock::new(vec![None; e]),
                hot: Box::new(crate::hot::Hot::new(e)),
            }),
        })
    }

    /// V4's head ("hc_head.fn", ".base", ".scale"; V4.1 has none), the compressed RoPE
    /// ("inv_freq_compress", "rope_scale_compress") and the engram's token map.
    pub(crate) fn v4_head(&mut self, cfg: &Config) -> Result<Head> {
        let d = cfg.dsv4.as_ref().expect("dsv4");
        let (token_map, pad) = match (&d.engram, self.engram_spec.take()) {
            (None, _) => (Vec::new(), 0),
            (Some(_), Some(s)) => (s.token_map, s.pad),
            (Some(_), None) => return Err(err("the engram's hashing is not loaded")),
        };
        Ok(Head {
            mix: match d.v41 {
                true => None,
                false => Some(self.v4_mix("hc_head", d.hc, d.hc, cfg.hidden, 1)?),
            },
            inv_freq: self.vec("inv_freq_compress", d.rope_dim / 2)?,
            scale: self.vec("rope_scale_compress", 1)?[0],
            token_map,
            pad,
        })
    }
}

// -- row operations -------------------------------------------------------------------------------

/// x * rsqrt(mean(x^2) + eps), in place (an RMSNorm without a weight).
fn rms_plain(x: &mut [f32], eps: f32) {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    x.iter_mut().for_each(|v| *v *= r);
}

/// cos and sin of position p for each frequency, times `scale` (FP32, as torch computes them).
fn angles(inv: &[f32], scale: f32, p: usize, cos: &mut [f32], sin: &mut [f32]) {
    for (j, &f) in inv.iter().enumerate() {
        let a = p as f32 * f;
        cos[j] = a.cos() * scale;
        sin[j] = a.sin() * scale;
    }
}

/// V4's RoPE: interleaved pairs on the last 2 * cos.len() dims of x; `back` turns them back (the
/// output's de-rotation).
fn rope(x: &mut [f32], cos: &[f32], sin: &[f32], back: bool) {
    let off = x.len() - 2 * cos.len();
    for j in 0..cos.len() {
        let (a, b) = (x[off + 2 * j], x[off + 2 * j + 1]);
        let s = if back { -sin[j] } else { sin[j] };
        x[off + 2 * j] = a * cos[j] - b * s;
        x[off + 2 * j + 1] = b * cos[j] + a * s;
    }
}

fn linear(w: &Matrix, x: &[f32], m: usize, out: &mut [f32], opts: &Opts) -> Result<()> {
    brahma_kernels::linear(w, x, m, out, opts).map_err(|e| err(e.to_string()))
}

/// The mixes of the streams `hs` [n][hc][H]: each row's read weights [n][hc], write weights
/// [n][hc] and stream mix [n][hc][hc] (row i: what stream i gives each new stream; Sinkhorn-
/// normalized).
fn hc_mix(
    d: &Dsv4,
    eps: f32,
    mix: &Mix,
    hs: &[f32],
    n: usize,
    opts: &Opts,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let hc = d.hc;
    let rw = hs.len() / n;
    let mw = (2 + hc) * hc;
    let mut flat = hs.to_vec();
    flat.chunks_exact_mut(rw).for_each(|r| rms_plain(r, eps));
    let mut mixes = vec![0f32; n * mw];
    linear(&mix.w, &flat, n, &mut mixes, opts)?;
    let (b, s) = (&mix.base, &mix.scale);
    let mut pre = vec![0f32; n * hc];
    let mut post = vec![0f32; n * hc];
    let mut comb = vec![0f32; n * hc * hc];
    let ce = d.hc_eps;
    for r in 0..n {
        let m = &mixes[r * mw..(r + 1) * mw];
        for k in 0..hc {
            pre[r * hc + k] = ops::sigmoid(m[k] * s[0] + b[k]) + ce;
            post[r * hc + k] = 2.0 * ops::sigmoid(m[hc + k] * s[1] + b[hc + k]);
        }
        let c = &mut comb[r * hc * hc..(r + 1) * hc * hc];
        for i in 0..hc {
            let row = &mut c[i * hc..(i + 1) * hc];
            for (j, v) in row.iter_mut().enumerate() {
                *v = m[2 * hc + i * hc + j] * s[2] + b[2 * hc + i * hc + j];
            }
            let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            row.iter_mut().for_each(|v| *v = *v / sum + ce);
        }
        let cols = |c: &mut [f32]| {
            for j in 0..hc {
                let sum: f32 = (0..hc).map(|i| c[i * hc + j]).sum::<f32>() + ce;
                (0..hc).for_each(|i| c[i * hc + j] /= sum);
            }
        };
        cols(c);
        for _ in 1..d.hc_iters {
            for row in c.chunks_exact_mut(hc) {
                let sum = row.iter().sum::<f32>() + ce;
                row.iter_mut().for_each(|v| *v /= sum);
            }
            cols(c);
        }
    }
    Ok((pre, post, comb))
}

/// x [n][H]: each row's streams (`hs` [n][hc][H]) weighed by its read weights `pre` [n][hc].
fn hc_read(pre: &[f32], hs: &[f32], hc: usize, x: &mut [f32]) {
    let h = hs.len() / (pre.len() / hc) / hc;
    for ((xr, pr), row) in x
        .chunks_exact_mut(h)
        .zip(pre.chunks_exact(hc))
        .zip(hs.chunks_exact(hc * h))
    {
        xr.iter_mut().for_each(|v| *v = 0.0);
        for (&pk, src) in pr.iter().zip(row.chunks_exact(h)) {
            xr.iter_mut().zip(src).for_each(|(a, &v)| *a += pk * v);
        }
    }
}

/// Writes a branch's output y [n][H] back: stream j becomes post[j] * y + sum_i comb[i][j] * h_i.
fn hc_write(hs: &mut [f32], y: &[f32], post: &[f32], comb: &[f32], hc: usize) {
    let h = y.len() / (post.len() / hc);
    let rw = hc * h;
    let mut old = vec![0f32; rw];
    let mut acc = vec![0f32; h];
    for (r, row) in hs.chunks_exact_mut(rw).enumerate() {
        old.copy_from_slice(row);
        let c = &comb[r * hc * hc..(r + 1) * hc * hc];
        let yr = &y[r * h..(r + 1) * h];
        for j in 0..hc {
            acc.iter_mut().for_each(|v| *v = 0.0);
            for i in 0..hc {
                let w = c[i * hc + j];
                acc.iter_mut()
                    .zip(&old[i * h..(i + 1) * h])
                    .for_each(|(a, &v)| *a += w * v);
            }
            let pj = post[r * hc + j];
            for ((o, &yv), &a) in row[j * h..(j + 1) * h].iter_mut().zip(yr).zip(&acc) {
                *o = pj * yv + a;
            }
        }
    }
}

/// A compressor's state after positions [p0, end) whose projected rows are `new`: the rows it
/// keeps and the normalized latent of every window they complete (only those, not rotated yet:
/// `entries` holds the new ones; the first is entry `st.entries.len() / width`).
fn compress(cm: &Comp, st: &Pooled, new: &[f32], p0: usize, end: usize, eps: f32) -> Pooled {
    let (r, w, big) = (cm.ratio, cm.width, cm.wide());
    let rw = cm.row_width();
    let row = |q: usize| -> &[f32] {
        if q < p0 {
            &st.rows[(q - st.row0) * rw..(q - st.row0 + 1) * rw]
        } else {
            &new[(q - p0) * rw..(q - p0 + 1) * rw]
        }
    };
    let (first, last) = (st.entries.len() / w, end / r);
    let mut entries = Vec::with_capacity(last.saturating_sub(first) * w);
    let mut slots: Vec<(f32, f32)> = Vec::with_capacity(2 * r);
    let mut out = vec![0f32; w];
    for e in first..last {
        if !cm.gated {
            // one row per entry (ratio 1): the projection itself
            out.copy_from_slice(&row(e)[..w]);
        } else {
            for (t, o) in out.iter_mut().enumerate() {
                slots.clear();
                if cm.overlap {
                    // the window before gives its first half (none before the first window)
                    if e > 0 {
                        for s in 0..r {
                            let x = row((e - 1) * r + s);
                            slots.push((x[t], x[big + t] + cm.ape(s, t)));
                        }
                    }
                    for s in 0..r {
                        let x = row(e * r + s);
                        slots.push((x[w + t], x[big + w + t] + cm.ape(s, w + t)));
                    }
                } else {
                    for s in 0..r {
                        let x = row(e * r + s);
                        slots.push((x[t], x[big + t] + cm.ape(s, t)));
                    }
                }
                let mx = slots.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = slots.iter().map(|s| (s.1 - mx).exp()).sum();
                *o = slots.iter().map(|s| s.0 * ((s.1 - mx).exp() / sum)).sum();
            }
        }
        ops::rmsnorm_inplace(&mut out, &cm.norm, eps);
        entries.extend_from_slice(&out);
    }
    // the next window's rows, and (overlapping) the window before it
    let keep = if cm.overlap && last > 0 {
        (last - 1) * r
    } else {
        last * r
    };
    let mut rows = Vec::with_capacity((end - keep) * rw);
    for q in keep..end {
        rows.extend_from_slice(row(q));
    }
    Pooled {
        rows,
        row0: keep,
        entries,
        keys: Vec::new(),
    }
}

/// Rotates rows [count][width] made from entries first.. of a compressor of `ratio`: each at its
/// window's first position, with the compressed tables.
fn rotate(rows: &mut [f32], width: usize, first: usize, ratio: usize, head: &Head) {
    let half = head.inv_freq.len();
    let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
    for (j, x) in rows.chunks_exact_mut(width).enumerate() {
        angles(
            &head.inv_freq,
            head.scale,
            (first + j) * ratio,
            &mut cos,
            &mut sin,
        );
        rope(x, &cos, &sin, false);
    }
}

/// Entry j of a compressor: made before this pass (`old`) or in it (`new`).
fn entry<'a>(old: &'a [f32], new: &'a [f32], w: usize, j: usize) -> &'a [f32] {
    let n0 = old.len() / w;
    if j < n0 {
        &old[j * w..(j + 1) * w]
    } else {
        &new[(j - n0) * w..(j - n0 + 1) * w]
    }
}

/// The indexes of the top k of `scores` (-inf: not a candidate; fewer finite than k: every
/// finite one), ties at the k-th score going to the earliest (dsv4.topk_mask), in order.
fn top_k(scores: &[f32], k: usize, out: &mut Vec<usize>) {
    out.clear();
    let mut fin: Vec<f32> = scores
        .iter()
        .copied()
        .filter(|&s| s > f32::NEG_INFINITY)
        .collect();
    if fin.len() <= k {
        out.extend((0..scores.len()).filter(|&j| scores[j] > f32::NEG_INFINITY));
        return;
    }
    fin.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let kth = fin[k - 1];
    let mut ties = k - scores.iter().filter(|&&s| s > kth).count();
    for (j, &s) in scores.iter().enumerate() {
        if s > kth {
            out.push(j);
        } else if s == kth && ties > 0 {
            out.push(j);
            ties -= 1;
        }
    }
}

/// The indexer's score of each of the first `vis` keys for one query (`iq` [heads][dim], head
/// weights `iw`): sum over heads of ReLU(q . k) x sc x w.
fn index_scores(
    iq: &[f32],
    iw: &[f32],
    old: &[f32],
    new: &[f32],
    dim: usize,
    sc: f32,
    vis: usize,
) -> Vec<f32> {
    (0..vis)
        .map(|j| {
            let key = entry(old, new, dim, j);
            let mut s = 0.0;
            for (q, &w) in iq.chunks_exact(dim).zip(iw) {
                s += ops::dot(q, key).max(0.0) * sc * w;
            }
            s
        })
        .collect()
}

/// V4.1's candidate blocks for one query seeing `vis` entries scored `scores`: the top `blocks`
/// blocks of `size` by their best entry, the query's newest block always (dsv4.Reference41._pick).
fn candidates(scores: &[f32], vis: usize, blocks: usize, size: usize, out: &mut Vec<usize>) {
    let nb = vis.div_ceil(size);
    let mut best: Vec<f32> = (0..nb)
        .map(|b| {
            scores[b * size..((b + 1) * size).min(vis)]
                .iter()
                .cloned()
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .collect();
    if nb > 0 {
        best[nb - 1] = f32::INFINITY;
    }
    top_k(&best, blocks, out);
}

#[derive(Clone, Copy)]
struct Ptr(*mut f32);
// SAFETY: each task of pool::for_each below writes only its own row of the buffer behind this
// pointer, and the buffer outlives the call (for_each joins every task before returning).
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

impl Ptr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

/// One session's keys for a layer in this pass: the window before it and the new rows (`keys`,
/// from position `k0`), the entries it reads and their index keys (each: before the pass, and
/// made in it).
struct Ctx<'a> {
    keys: Vec<f32>,
    k0: usize,
    comp: Option<(&'a [f32], &'a [f32])>,
    index: Option<(&'a [f32], &'a [f32])>,
}

/// Per-row RoPE tables: [rows][rope_dim / 2] cos and sin.
struct Tables {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

impl Tables {
    fn new(inv: &[f32], scale: f32, pos: &[usize]) -> Tables {
        let half = inv.len();
        let (mut cos, mut sin) = (vec![0f32; pos.len() * half], vec![0f32; pos.len() * half]);
        for (r, &p) in pos.iter().enumerate() {
            angles(
                inv,
                scale,
                p,
                &mut cos[r * half..(r + 1) * half],
                &mut sin[r * half..(r + 1) * half],
            );
        }
        Tables { cos, sin, half }
    }

    fn row(&self, r: usize) -> (&[f32], &[f32]) {
        let s = r * self.half..(r + 1) * self.half;
        (&self.cos[s.clone()], &self.sin[s])
    }
}

/// The picks of the pass's rows, kept from an index source for the layers after it (V4.1), and
/// each row's candidate blocks from the candidate source.
struct Picks {
    rows: Vec<Vec<usize>>,
    blocks: Vec<Vec<usize>>,
}

/// The table rows an engram layer reads for each new position [n][cols]: each n-gram (2..=ngram)
/// ending there, over compressed token ids (positions before the sequence: the pad), hashed per
/// head into its bucket (dsv4.Reference41._engram_ids). `seq` holds the token ids of positions
/// base.. (the last ngram - 1 before p0, then the new ones).
fn engram_rows(
    head: &Head,
    hash: &EngramHash,
    heads: usize,
    seq: &[u32],
    base: usize,
    p0: usize,
    out: &mut Vec<usize>,
) -> Result<()> {
    let n = hash.mult.len();
    let mut tok = vec![0i64; n];
    for q in p0..base + seq.len() {
        for (s, t) in tok.iter_mut().enumerate() {
            *t = if q < s {
                head.pad as i64
            } else {
                let id = seq[q - s - base] as usize;
                *head.token_map.get(id).ok_or_else(|| {
                    err(format!(
                        "token {id} outside the engram's token map of {}",
                        head.token_map.len()
                    ))
                })? as i64
            };
        }
        let mut rolling = tok[0].wrapping_mul(hash.mult[0]);
        for i in 1..n {
            rolling ^= tok[i].wrapping_mul(hash.mult[i]);
            for hh in 0..heads {
                let j = (i - 1) * heads + hh;
                out.push((rolling.rem_euclid(hash.primes[j]) + hash.offsets[j]) as usize);
            }
        }
    }
    Ok(())
}

/// Layer l's engram on the streams `hs` [n][hc][H], each row reading the table rows `rows`
/// [n][cols]: each stream gains the rows' value, gated by sigmoid(signed sqrt) of its normalized
/// dot with its key (dsv4.Reference41._engram).
fn engram(
    en: &Engram,
    hc: usize,
    eps: f32,
    hs: &mut [f32],
    rows: &[usize],
    opts: &Opts,
) -> Result<()> {
    let dim = en.table.dim;
    let cols = en.hash.primes.len();
    let n = rows.len() / cols;
    let h = hs.len() / n / hc;
    let mut emb = vec![0f32; n * cols * dim];
    for (x, &r) in emb.chunks_exact_mut(dim).zip(rows) {
        en.table.row(r, x);
    }
    let kw = (hc + 1) * h;
    let mut kv = vec![0f32; n * kw];
    en.wkv.run(&emb, n, &mut kv, opts)?;
    let sd = (h as f32).powf(-0.5);
    for (row, k) in hs.chunks_exact_mut(hc * h).zip(kv.chunks_exact(kw)) {
        let value = &k[hc * h..];
        for (j, s) in row.chunks_exact_mut(h).enumerate() {
            let key = &k[j * h..(j + 1) * h];
            let qk = &en.qk[j * h..(j + 1) * h];
            let ms = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>() / h as f32;
            let rstd = 1.0 / (ms(s) + eps).sqrt() * (1.0 / (ms(key) + eps).sqrt());
            let dot: f32 = s
                .iter()
                .zip(qk)
                .zip(key)
                .map(|((a, b), c)| a * b * c)
                .sum::<f32>()
                * rstd
                * sd;
            let g = ops::sigmoid(dot.abs().max(1e-6).sqrt().copysign(dot));
            s.iter_mut().zip(value).for_each(|(a, &v)| *a += g * v);
        }
    }
    Ok(())
}

// -- the pass -----------------------------------------------------------------------------------

impl Model {
    /// A DeepSeek-V4 / V4.1 pass (Model::forward hands these models here): every layer's
    /// hyper-connections, engram, attention and MoE over all rows, the sessions' new state committed
    /// at the end.
    pub(crate) fn v4_pass(
        &self,
        items: &mut [Item<'_>],
        all_logits: bool,
        remote: Option<&dyn Remote>,
        threads: usize,
        local: bool,
    ) -> Result<Out> {
        let c = &self.cfg;
        let d = c.dsv4.as_ref().expect("dsv4");
        let head = self.v4.as_ref().expect("a DeepSeek-V4 model's head");
        let (h, hc) = (c.hidden, d.hc);
        let n: usize = items.iter().map(|it| it.ids.len()).sum();
        let opts = Opts {
            gemm: items.len() == 1 && !all_logits && n >= 4,
            swiglu_limit: c.swiglu_limit,
            ..Opts::threads(threads.max(1))
        };
        let mut x0 = Vec::with_capacity(items.len());
        let mut pos = Vec::with_capacity(n);
        let mut tokens = Vec::with_capacity(n);
        for it in items.iter() {
            if it.sess.v4.is_none() {
                return Err(err("forward: a session without DeepSeek-V4 state"));
            }
            x0.push(pos.len());
            for (t, &id) in it.ids.iter().enumerate() {
                if id as usize >= c.vocab {
                    return Err(err(format!(
                        "token {id} outside the vocabulary of {}",
                        c.vocab
                    )));
                }
                pos.push(it.sess.len + t);
                tokens.push(id);
            }
        }
        // the engram: the table rows each engram layer reads per row, and each session's last ids
        let mut eng_rows: Vec<Vec<usize>> = vec![Vec::new(); c.layers];
        let mut ids_next: Vec<Vec<u32>> = Vec::with_capacity(items.len());
        for it in items.iter() {
            let st = it.sess.v4.as_ref().expect("V4 state");
            let Some(en) = &d.engram else {
                ids_next.push(Vec::new());
                continue;
            };
            let mut seq = st.ids.clone();
            seq.extend_from_slice(it.ids);
            let base = it.sess.len - st.ids.len();
            for &l in &en.layers {
                let e = self.layers[l]
                    .v4
                    .as_ref()
                    .and_then(|p| p.engram.as_ref())
                    .ok_or_else(|| err(format!("layer {l} has no engram")))?;
                engram_rows(
                    head,
                    &e.hash,
                    en.heads,
                    &seq,
                    base,
                    it.sess.len,
                    &mut eng_rows[l],
                )?;
            }
            ids_next.push(seq[seq.len().saturating_sub(en.ngram - 1)..].to_vec());
        }
        let main = Tables::new(&self.inv_freq, self.rope_scale, &pos);
        let compressed = Tables::new(&head.inv_freq, head.scale, &pos);
        let rw = hc * h;
        let mut hs = vec![0f32; n * rw];
        for (row, &id) in hs.chunks_exact_mut(rw).zip(&tokens) {
            let e = &self.embed[id as usize * h..(id as usize + 1) * h];
            row.chunks_exact_mut(h).for_each(|s| s.copy_from_slice(e));
        }
        let mut staged: Vec<Vec<LayerState>> =
            items.iter().map(|_| Vec::with_capacity(c.layers)).collect();
        let mut picks = Picks {
            rows: vec![Vec::new(); n],
            blocks: vec![Vec::new(); n],
        };
        // V4.1: the read weights of the next branch (the mix computed before the previous one);
        // before the first layer every stream is the embedding: stream 0
        let mut carry = Vec::new();
        if d.v41 {
            carry = vec![0f32; n * hc];
            carry.iter_mut().step_by(hc).for_each(|v| *v = 1.0);
        }
        let mut routes = Vec::with_capacity(c.layers * n * c.top_k);
        let (mut xn, mut y) = (vec![0f32; n * h], vec![0f32; n * h]);
        let mut tm = Times::default();
        let mut t = std::time::Instant::now();
        let lap = |slot: &mut f64, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            *slot += (now - *t).as_secs_f64();
            *t = now;
        };
        for (l, layer) in self.layers.iter().enumerate() {
            let (Some(hy), Mixer::V4(a), Ffn::Moe(m)) = (&layer.v4, &layer.mixer, &layer.ffn)
            else {
                return Err(err(format!("layer {l} is not a DeepSeek-V4 layer")));
            };
            if let Some(en) = &hy.engram {
                engram(en, hc, c.rms_eps, &mut hs, &eng_rows[l], &opts)?;
            }
            let (pre_a, post, comb) = hc_mix(d, c.rms_eps, &hy.attn, &hs, n, &opts)?;
            hc_read(if d.v41 { &carry } else { &pre_a }, &hs, hc, &mut xn);
            xn.chunks_exact_mut(h)
                .for_each(|r| ops::rmsnorm_inplace(r, &layer.n1, c.rms_eps));
            lap(&mut tm.other, &mut t);
            let rope = if d.ratio(l) == 0 { &main } else { &compressed };
            let att = self.v4_attention(
                l,
                a,
                items,
                &x0,
                &xn,
                &pos,
                rope,
                &compressed,
                &mut staged,
                &mut picks,
                threads,
                &opts,
            )?;
            lap(&mut tm.attn, &mut t);
            self.v4_out(a, &att, n, &mut y, &opts)?;
            lap(&mut tm.wo, &mut t);
            hc_write(&mut hs, &y, &post, &comb, hc);
            let (pre_f, post, comb) = hc_mix(d, c.rms_eps, &hy.ffn, &hs, n, &opts)?;
            hc_read(if d.v41 { &pre_a } else { &pre_f }, &hs, hc, &mut xn);
            xn.chunks_exact_mut(h)
                .for_each(|r| ops::rmsnorm_inplace(r, &layer.n2, c.rms_eps));
            lap(&mut tm.other, &mut t);
            let hash = hy.tid2eid.as_deref().map(|t| (tokens.as_slice(), t));
            self.moe(
                l,
                m,
                &xn,
                n,
                hash,
                &mut y,
                &mut routes,
                remote,
                local,
                &opts,
                &mut tm,
                None,
                None,
            )?;
            t = std::time::Instant::now();
            hc_write(&mut hs, &y, &post, &comb, hc);
            if d.v41 {
                carry = pre_f;
            }
        }
        // the head: fold each picked row's streams (V4: by the head's mix; V4.1: by the last
        // FFN's), the final norm, the LM head
        let pick: Vec<usize> = if all_logits {
            (0..n).collect()
        } else {
            items
                .iter()
                .zip(&x0)
                .map(|(it, &r0)| r0 + it.ids.len() - 1)
                .collect()
        };
        let mut rows = Vec::with_capacity(pick.len() * rw);
        for &r in &pick {
            rows.extend_from_slice(&hs[r * rw..(r + 1) * rw]);
        }
        let pre = match &head.mix {
            Some(mix) => {
                let mut flat = rows.clone();
                flat.chunks_exact_mut(rw)
                    .for_each(|r| rms_plain(r, c.rms_eps));
                let mut mixes = vec![0f32; pick.len() * hc];
                linear(&mix.w, &flat, pick.len(), &mut mixes, &opts)?;
                for (k, v) in mixes.iter_mut().enumerate() {
                    *v = ops::sigmoid(*v * mix.scale[0] + mix.base[k % hc]) + d.hc_eps;
                }
                mixes
            }
            None => pick
                .iter()
                .flat_map(|&r| carry[r * hc..(r + 1) * hc].iter().copied())
                .collect(),
        };
        let mut fin = vec![0f32; pick.len() * h];
        hc_read(&pre, &rows, hc, &mut fin);
        fin.chunks_exact_mut(h)
            .for_each(|x| ops::rmsnorm_inplace(x, &self.norm, c.rms_eps));
        let mut logits = vec![0f32; pick.len() * c.vocab];
        self.lm_head.run(&fin, pick.len(), &mut logits, &opts)?;
        lap(&mut tm.head, &mut t);
        for ((it, st), ids) in items.iter_mut().zip(staged).zip(ids_next) {
            it.sess.v4.as_mut().expect("V4 state").commit(st, ids);
            it.sess.len += it.ids.len();
        }
        Ok(Out {
            logits,
            rows: pick.len(),
            routes,
            times: tm,
            probe: Vec::new(),
        })
    }

    /// Layer l's attention for every row: [n][heads * head_dim], each head's output de-rotated.
    /// Pushes each session's staged state for the layer; an index source sets the rows' picks
    /// (and the candidate source their blocks) for itself and the layers after it.
    #[allow(clippy::too_many_arguments)]
    fn v4_attention(
        &self,
        l: usize,
        a: &Attn,
        items: &[Item<'_>],
        x0: &[usize],
        xn: &[f32],
        pos: &[usize],
        rope_t: &Tables,
        comp_t: &Tables,
        staged: &mut [Vec<LayerState>],
        picks: &mut Picks,
        threads: usize,
        opts: &Opts,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d = c.dsv4.as_ref().expect("dsv4");
        let head = self.v4.as_ref().expect("V4 head");
        let (hd, heads, eps) = (c.head_dim, c.heads, c.rms_eps);
        let n = pos.len();
        let (ql, qd) = (d.q_lora, heads * hd);
        let mut qr = vec![0f32; n * ql];
        a.wq_a.run(xn, n, &mut qr, opts)?;
        qr.chunks_exact_mut(ql)
            .for_each(|r| ops::rmsnorm_inplace(r, &a.q_norm, eps));
        let mut q = vec![0f32; n * qd];
        a.wq_b.run(&qr, n, &mut q, opts)?;
        let mut kv = vec![0f32; n * hd];
        a.wkv.run(xn, n, &mut kv, opts)?;
        for r in 0..n {
            let (cos, sin) = rope_t.row(r);
            for x in q[r * qd..(r + 1) * qd].chunks_exact_mut(hd) {
                if !d.v41 {
                    rms_plain(x, eps);
                }
                rope(x, cos, sin, false);
            }
            let k = &mut kv[r * hd..(r + 1) * hd];
            ops::rmsnorm_inplace(k, &a.kv_norm, eps);
            rope(k, cos, sin, false);
        }
        let proj = |cm: &Comp| -> Result<Vec<f32>> {
            let mut out = vec![0f32; n * cm.row_width()];
            cm.proj.run(xn, n, &mut out, opts)?;
            Ok(out)
        };
        let crow = a.comp.as_ref().map(proj).transpose()?;
        let icomp = a.index.as_ref().and_then(|ix| ix.comp.as_ref());
        let irow = icomp.map(proj).transpose()?;
        // the indexer's queries (compressed RoPE) and head weights
        let (ih, id) = (d.index_heads, d.index_dim);
        let (mut iq, mut iw) = (Vec::new(), Vec::new());
        if let Some(ix) = &a.index {
            iq = vec![0f32; n * ih * id];
            ix.wq.run(&qr, n, &mut iq, opts)?;
            for r in 0..n {
                let (cos, sin) = comp_t.row(r);
                for x in iq[r * ih * id..(r + 1) * ih * id].chunks_exact_mut(id) {
                    rope(x, cos, sin, false);
                }
            }
            iw = vec![0f32; n * ih];
            linear(&ix.wproj, xn, n, &mut iw, opts)?;
            // V4 scales the scores by index_dim^-0.5 (below), V4.1 the weights by both at once
            let s = if d.v41 {
                ((id as f64).powf(-0.5) * (ih as f64).powf(-0.5)) as f32
            } else {
                (ih as f32).powf(-0.5)
            };
            iw.iter_mut().for_each(|v| *v *= s);
        }
        // each session's staged state: its window, and its compressors' new entries (rotated) and
        // V4.1's index keys made from them
        let mut item_of = vec![0usize; n];
        for (i, it) in items.iter().enumerate() {
            let (p0, rows) = (it.sess.len, it.ids.len());
            let end = p0 + rows;
            let r0 = x0[i];
            item_of[r0..r0 + rows].iter_mut().for_each(|v| *v = i);
            let st = &it.sess.v4.as_ref().expect("V4 state").layers[l];
            let mut win = st.win.clone();
            win.extend_from_slice(&kv[r0 * hd..(r0 + rows) * hd]);
            let keep = (d.window - 1).min(win.len() / hd);
            let mut next = LayerState {
                win: win.split_off(win.len() - keep * hd),
                comp: None,
                index: None,
            };
            let run = |cm: &Comp, old: &Pooled, new: &[f32]| -> (Pooled, usize) {
                let w = cm.row_width();
                let p = compress(cm, old, &new[r0 * w..(r0 + rows) * w], p0, end, eps);
                (p, old.entries.len() / cm.width)
            };
            if let (Some(cm), Some(old), Some(new)) = (&a.comp, &st.comp, &crow) {
                let (mut p, first) = run(cm, old, new);
                let made = p.entries.len() / hd;
                if let (Some(kp), true) = (&a.keys, made > 0) {
                    let mut k = vec![0f32; made * id];
                    kp.wk.run(&p.entries, made, &mut k, opts)?;
                    k.chunks_exact_mut(id)
                        .for_each(|x| ops::rmsnorm_inplace(x, &kp.norm, eps));
                    rotate(&mut k, id, first, cm.ratio, head);
                    p.keys = k;
                }
                rotate(&mut p.entries, hd, first, cm.ratio, head);
                next.comp = Some(p);
            }
            if let (Some(cm), Some(old), Some(new)) = (icomp, &st.index, &irow) {
                let (mut p, first) = run(cm, old, new);
                rotate(&mut p.entries, id, first, cm.ratio, head);
                next.index = Some(p);
            }
            staged[i].push(next);
        }
        // what each session reads: its window and new keys, and the entries (and index keys) of
        // the layer that compresses for this one
        let staged = &*staged;
        let ctxs: Vec<Ctx> = items
            .iter()
            .enumerate()
            .map(|(i, it)| {
                let (p0, rows, r0) = (it.sess.len, it.ids.len(), x0[i]);
                let st = &it.sess.v4.as_ref().expect("V4 state").layers;
                let mut keys = st[l].win.clone();
                keys.extend_from_slice(&kv[r0 * hd..(r0 + rows) * hd]);
                let k0 = p0 + rows - keys.len() / hd;
                let pooled =
                    |s: usize, index: bool| (st[s].pooled(index), staged[i][s].pooled(index));
                let comp = d.kv_src[l].map(|s| {
                    let (o, n) = pooled(s, false);
                    (o.entries.as_slice(), n.entries.as_slice())
                });
                let index = match (d.scores(l), d.kv_src[l]) {
                    (true, Some(s)) if d.v41 => {
                        let (o, n) = pooled(s, false);
                        Some((o.keys.as_slice(), n.keys.as_slice()))
                    }
                    (true, _) => {
                        let (o, n) = pooled(l, true);
                        Some((o.entries.as_slice(), n.entries.as_slice()))
                    }
                    _ => None,
                };
                Ctx {
                    keys,
                    k0,
                    comp,
                    index,
                }
            })
            .collect();
        let ratio = d.ratio(l);
        if d.scores(l) {
            // this layer's picks (and, at the candidate source, its blocks) for every row
            let sc = if d.v41 { 1.0 } else { (id as f32).powf(-0.5) };
            let k = d.index_topk;
            let cand = d.candidate.as_ref().filter(|cd| l >= cd.source);
            let slots: Vec<std::sync::Mutex<(Vec<usize>, Vec<usize>)>> = (0..n)
                .map(|r| std::sync::Mutex::new((Vec::new(), std::mem::take(&mut picks.blocks[r]))))
                .collect();
            pool::for_each(threads, n, |r| {
                let mut g = slots[r].lock().unwrap_or_else(|p| p.into_inner());
                let (sel, blocks) = &mut *g;
                sel.clear();
                let vis = (pos[r] + 1) / ratio;
                let (old, new) = ctxs[item_of[r]].index.expect("index keys");
                let iqr = &iq[r * ih * id..(r + 1) * ih * id];
                let iwr = &iw[r * ih..(r + 1) * ih];
                match cand {
                    Some(cd) => {
                        let mut scores = index_scores(iqr, iwr, old, new, id, sc, vis);
                        if cd.source == l {
                            candidates(&scores, vis, cd.blocks, cd.block_size, blocks);
                        } else {
                            // outside the candidate blocks: never picked
                            let mut inside = vec![false; vis];
                            for &b in blocks.iter() {
                                let s = b * cd.block_size..((b + 1) * cd.block_size).min(vis);
                                inside[s].iter_mut().for_each(|x| *x = true);
                            }
                            for (s, &ok) in scores.iter_mut().zip(&inside) {
                                if !ok {
                                    *s = f32::NEG_INFINITY;
                                }
                            }
                        }
                        top_k(&scores, k, sel);
                    }
                    None if vis <= k => sel.extend(0..vis),
                    None => top_k(&index_scores(iqr, iwr, old, new, id, sc, vis), k, sel),
                }
            });
            for (r, s) in slots.into_iter().enumerate() {
                let (sel, blocks) = s.into_inner().unwrap_or_else(|p| p.into_inner());
                picks.rows[r] = sel;
                picks.blocks[r] = blocks;
            }
        }
        let picks = &*picks;
        let mut att = vec![0f32; n * qd];
        let out = Ptr(att.as_mut_ptr());
        pool::for_each(threads, n, |r| {
            let cx = &ctxs[item_of[r]];
            let p = pos[r];
            let lo = (p + 1).saturating_sub(d.window).max(cx.k0);
            let mut keys: Vec<&[f32]> = (lo..=p)
                .map(|q| &cx.keys[(q - cx.k0) * hd..(q - cx.k0 + 1) * hd])
                .collect();
            if let Some((old, new)) = cx.comp {
                match d.ix_src[l] {
                    Some(_) => keys.extend(picks.rows[r].iter().map(|&j| entry(old, new, hd, j))),
                    None => keys.extend((0..(p + 1) / ratio).map(|j| entry(old, new, hd, j))),
                }
            }
            // SAFETY: row r of `att` is this task's alone; `att` outlives the pool call.
            let dst = unsafe { std::slice::from_raw_parts_mut(out.get().add(r * qd), qd) };
            let (cos, sin) = rope_t.row(r);
            let mut w = vec![0f32; keys.len()];
            for (hh, o) in dst.chunks_exact_mut(hd).enumerate() {
                let qh = &q[r * qd + hh * hd..r * qd + (hh + 1) * hd];
                let sink = a.sinks[hh];
                let mut mx = sink;
                for (wj, k) in w.iter_mut().zip(&keys) {
                    *wj = ops::dot(qh, k) * c.attn_scale;
                    mx = mx.max(*wj);
                }
                let mut sum = (sink - mx).exp();
                for wj in w.iter_mut() {
                    *wj = (*wj - mx).exp();
                    sum += *wj;
                }
                o.iter_mut().for_each(|v| *v = 0.0);
                for (&wj, k) in w.iter().zip(&keys) {
                    let pj = wj / sum;
                    o.iter_mut().zip(k.iter()).for_each(|(a, &v)| *a += pj * v);
                }
                rope(o, cos, sin, true);
            }
        });
        Ok(att)
    }

    /// The grouped output projection: each group of heads through its own wo_a, then wo_b.
    fn v4_out(&self, a: &Attn, att: &[f32], n: usize, y: &mut [f32], opts: &Opts) -> Result<()> {
        let g = a.wo_a.len();
        let qd = att.len() / n;
        let gw = qd / g;
        let ol = a.wo_a[0].n();
        let mut part = vec![0f32; n * gw];
        let mut o = vec![0f32; n * ol];
        let mut mid = vec![0f32; n * g * ol];
        for (i, wa) in a.wo_a.iter().enumerate() {
            for r in 0..n {
                part[r * gw..(r + 1) * gw]
                    .copy_from_slice(&att[r * qd + i * gw..r * qd + (i + 1) * gw]);
            }
            wa.run(&part, n, &mut o, opts)?;
            for r in 0..n {
                mid[r * g * ol + i * ol..r * g * ol + (i + 1) * ol]
                    .copy_from_slice(&o[r * ol..(r + 1) * ol]);
            }
        }
        a.wo_b.run(&mid, n, y, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_ties_go_to_the_earliest_entries() {
        // entry scores 0, 3, 0, 0, 2, 0 (ReLU zeros tie)
        let scores = [0.0, 3.0, 0.0, 0.0, 2.0, 0.0];
        let mut sel = Vec::new();
        top_k(&scores, 3, &mut sel);
        assert_eq!(sel, [0, 1, 4]);
        top_k(&scores, 2, &mut sel);
        assert_eq!(sel, [1, 4]);
        // no more candidates than the budget: every one, the excluded (-inf) never
        let ninf = f32::NEG_INFINITY;
        top_k(&[ninf, 1.0, ninf, -5.0], 3, &mut sel);
        assert_eq!(sel, [1, 3]);
    }

    #[test]
    fn index_scores_weigh_relu_per_head() {
        // two heads of dim 2; keys (old then new) (1, 0), (0, -1), (2, 2)
        let keys = [1.0, 0.0, 0.0, -1.0, 2.0, 2.0];
        let s = index_scores(
            &[1.0, 1.0, 0.0, -1.0],
            &[1.0, 0.5],
            &keys[..2],
            &keys[2..],
            2,
            2.0,
            3,
        );
        assert_eq!(s, [2.0, 1.0, 8.0]);
    }

    #[test]
    fn candidate_blocks_keep_the_best_and_the_newest() {
        // blocks of 2 over 7 entries: maxima 1, 5, 0, then the newest block (entry 6) pinned
        let scores = [1.0, 0.0, 5.0, 2.0, 0.0, -1.0, -9.0];
        let mut sel = Vec::new();
        candidates(&scores, 7, 2, 2, &mut sel);
        assert_eq!(sel, [1, 3]);
        candidates(&scores, 7, 3, 2, &mut sel);
        assert_eq!(sel, [0, 1, 3]);
        candidates(&scores, 0, 3, 2, &mut sel);
        assert!(sel.is_empty());
    }

    #[test]
    fn e4m3_decodes_as_torch() {
        let t = e4m3();
        assert_eq!(t[0x00], 0.0);
        assert_eq!(t[0x38], 1.0);
        assert_eq!(t[0xb8], -1.0);
        assert_eq!(t[0x7e], 448.0);
        assert_eq!(t[0x01], (-9f32).exp2());
        assert!(t[0x7f].is_nan() && t[0xff].is_nan());
    }

    #[test]
    fn rope_back_undoes_rope() {
        let mut x = [0.3, -1.2, 0.5, 2.0, -0.7, 0.1];
        let (mut cos, mut sin) = ([0f32; 2], [0f32; 2]);
        angles(&[1.0, 0.01], 1.0, 37, &mut cos, &mut sin);
        let before = x;
        rope(&mut x, &cos, &sin, false);
        assert_eq!(x[..2], before[..2], "the first dims are not rotated");
        assert!(x[2..] != before[2..]);
        rope(&mut x, &cos, &sin, true);
        for (a, b) in x.iter().zip(&before) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
