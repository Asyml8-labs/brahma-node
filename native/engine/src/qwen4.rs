// SPDX-License-Identifier: AGPL-3.0-only
//! Qwen3.8-Flash-Next / Qwen4 (qwen4_exp): what it adds to the Qwen3.5 hybrid, the math of
//! transformers 5.27's modeling_qwen4_exp (brahma/qwen4exp.py describes the model).
//!
//! - Gated residual (`Hc`): the residual stream is `hc` copies of the hidden state. Before each
//!   attention and MoE block a read gate mixes the copies (each RMS-normed on its own); a write gate
//!   adds the block's output back into every copy. A final mixer (a read gate) feeds the LM head.
//! - PLE (`Ple`): on some DeltaNet layers, bigram and trigram ids hashed from the token ids pick rows
//!   of a large table (memory-mapped, `Table`); a key per copy gates a shared value against the copy,
//!   and a dilated depthwise conv adds local context. A session keeps the last ngram_size - 1 ids
//!   and the conv's last inputs.
//! - QSA (`Indexer`): on the attention layers, an indexer scores blocks of `idx_ratio` keys per query
//!   and the query attends to the best `idx_budget / idx_ratio` blocks plus its unfinished block.
//!   While a query sees at most budget + ratio - 1 keys it keeps them all (flash attention as for any
//!   model); past that, `sparse_rows` attends to the chosen keys. A session keeps each attention
//!   layer's raw indexer keys and the block keys made from them.

use std::path::Path;
use std::sync::Arc;

use brahma_ggml_sys as gg;
use brahma_kernels::conv::{bf16_to_f32, f16_to_f32};
use brahma_kernels::{pool, Matrix, Opts, Store};

use crate::config::{Config, Qwen4};
use crate::model::Lin;
use crate::ops;
use crate::session::Session;
use crate::{err, Result};

// -- the gated residual -----------------------------------------------------------------------

/// A read gate (and, before a block, its write gate): `norm` [hc * H] (shift added), `down`
/// [rank][hc * H], `up` [hc * H][rank], `inj` [hc][hc * H] (None for the final mixer).
pub struct Hc {
    pub norm: Vec<f32>,
    pub down: Lin,
    pub up: Lin,
    pub inj: Option<Matrix>,
}

/// RMSNorm of each hidden-size group of `x` [hc * H] times `w` [hc * H], into `out`.
pub fn gnorm(x: &[f32], w: &[f32], h: usize, eps: f32, out: &mut [f32]) {
    for ((xg, wg), og) in x
        .chunks_exact(h)
        .zip(w.chunks_exact(h))
        .zip(out.chunks_exact_mut(h))
    {
        ops::rmsnorm(xg, wg, eps, og);
    }
}

/// One row's block input `x` [H]: the mean of its normed copies `hn` [hc * H], each value times the
/// sigmoid of its gate `u` [hc * H].
fn fold(u: &[f32], hn: &[f32], x: &mut [f32]) {
    let h = x.len();
    let hc = (u.len() / h) as f32;
    x.fill(0.0);
    for (uk, hk) in u.chunks_exact(h).zip(hn.chunks_exact(h)) {
        for ((o, &g), &v) in x.iter_mut().zip(uk).zip(hk) {
            *o += ops::sigmoid(g) * v;
        }
    }
    x.iter_mut().for_each(|v| *v /= hc);
}

ops::wide! {
    /// One row of `write`.
    fn write_row(hr: &mut [f32], y: &[f32], g: &[f32]) {
        for (copy, &g) in hr.chunks_exact_mut(y.len()).zip(g) {
            for (a, &b) in copy.iter_mut().zip(y) {
                *a += b * g;
            }
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Hc {
    /// Rows `hs` [n][hc * H] -> the block input `x` [n][H] and, with a write gate, `inj` [n][hc].
    pub fn read(
        &self,
        c: &Config,
        hs: &[f32],
        n: usize,
        x: &mut [f32],
        inj: &mut [f32],
        opts: &Opts,
    ) -> Result<()> {
        let q = c.qwen4.as_ref().expect("qwen4");
        let (h, hc, rank) = (c.hidden, q.hc, q.hc_rank);
        let r = hc * h;
        let mut hn = vec![0f32; n * r];
        ops::each_row(opts.threads, &mut hn, r, |i, dst| {
            gnorm(&hs[i * r..(i + 1) * r], &self.norm, h, c.rms_eps, dst)
        });
        let mut m = vec![0f32; n * rank];
        self.down.run(&hn, n, &mut m, opts)?;
        m.iter_mut().for_each(|v| *v = silu(*v / hc as f32));
        let mut u = vec![0f32; n * r];
        self.up.run(&m, n, &mut u, opts)?;
        ops::each_row(opts.threads, &mut x[..n * h], h, |i, xr| {
            fold(&u[i * r..(i + 1) * r], &hn[i * r..(i + 1) * r], xr)
        });
        if let Some(w) = &self.inj {
            brahma_kernels::linear(w, &hn, n, inj, opts).map_err(|e| err(e.to_string()))?;
            inj.iter_mut()
                .for_each(|v| *v = 2.0 * ops::sigmoid(*v / hc as f32));
        }
        Ok(())
    }
}

/// The write gate: every copy of `hs` [n][hc * H] gets the block output `y` [n][H] times its gate.
pub fn write(hs: &mut [f32], y: &[f32], inj: &[f32], h: usize, hc: usize, threads: usize) {
    ops::each_row(threads, hs, hc * h, |i, hr| {
        write_row(hr, &y[i * h..(i + 1) * h], &inj[i * hc..(i + 1) * hc])
    });
}

// -- the n-gram table and its hash ----------------------------------------------------------

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(v: u64) -> u64 {
    let v = v.wrapping_add(GAMMA);
    let v = (v ^ (v >> 30)).wrapping_mul(M1);
    let v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v % 2 == 0 {
        return v == 2;
    }
    let mut d = 3;
    while d * d <= v {
        if v % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

/// One PLE layer's hash: an odd multiplier per n-gram position, and per hashed head its prime
/// modulus and its first row in the layer's table (the reference's _build_layer_multipliers and
/// ngram_heads_vocab_sizes / offsets).
#[derive(Clone, Debug, PartialEq)]
pub struct Hash {
    pub mult: Vec<i64>,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
}

impl Hash {
    /// For the `ple_index`-th PLE layer (0 for the first).
    pub fn new(q: &Qwen4, vocab: usize, ple_index: usize) -> Hash {
        let half = (((1u64 << 63) - 1) / vocab.max(1) as u64 / 2).max(1);
        let base = q.seed.wrapping_add(PRIME_1 * ple_index as u64);
        let mult = (0..q.ngram_size)
            .map(|i| {
                let v = splitmix64(base.wrapping_add(GAMMA.wrapping_mul(i as u64 + 1)));
                (2 * (v % half) + 1) as i64
            })
            .collect();
        // head h of this layer: the (ple_index * heads + h + 1)-th prime from ngram_base on
        let heads = q.ngram_heads();
        let mut p = q.ngram_base.saturating_sub(1);
        let mut next = || {
            p += 1;
            while !is_prime(p) {
                p += 1;
            }
            p
        };
        for _ in 0..ple_index * heads {
            next();
        }
        let mut sizes = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut total = 0i64;
        for _ in 0..heads {
            let s = next() as i64;
            sizes.push(s);
            offsets.push(total);
            total += s;
        }
        Hash {
            mult,
            sizes,
            offsets,
        }
    }

    /// Table rows [T][heads] for new `ids` after the session's last ids `ctx` (ngram_size - 1 of
    /// them; EOS before the first token): per n-gram order the ids shifted within their EOS-delimited
    /// segment (EOS where the segment starts later), times the multipliers, XORed, modulo each
    /// head's prime, plus the head's offset (int64 wrapping, as the reference's torch int64).
    pub fn rows(&self, q: &Qwen4, ctx: &[u32], ids: &[u32], out: &mut Vec<usize>) {
        let (n, hpn, eos) = (q.ngram_size, q.heads_per_ngram, q.eos as i64);
        let hist: Vec<i64> = ctx.iter().chain(ids).map(|&x| x as i64).collect();
        let c = ctx.len();
        let mut sh = vec![0i64; n];
        out.clear();
        for t in 0..ids.len() {
            let i = c + t;
            for (s, v) in sh.iter_mut().enumerate() {
                // the id s back, unless an EOS sits in [i - s, i): then the segment starts after it
                *v = if s > i || hist[i - s..i].contains(&eos) {
                    eos
                } else {
                    hist[i - s]
                };
            }
            for order in 2..=n {
                let s0 = (order - 2) * hpn;
                let mut mixed = sh[0].wrapping_mul(self.mult[0]);
                for j in 1..order {
                    mixed ^= sh[j].wrapping_mul(self.mult[j]);
                }
                for hh in s0..s0 + hpn {
                    out.push((mixed.rem_euclid(self.sizes[hh]) + self.offsets[hh]) as usize);
                }
            }
        }
    }
}

enum Rows {
    F32(Store<f32>),
    Bf16(Store<u16>),
    F16(Store<u16>),
    /// ggml blocks of this type, `bytes` a row
    Blocks {
        t: gg::ggml_type,
        bytes: usize,
        data: Store<u8>,
    },
}

/// Weights in a block of Q8_0 and Q5_0.
const BLOCK: usize = 32;

/// The block formats an n-gram table can be stored in (qwen4exp.TABLE_BLOCKS): its rows are too
/// short for the K-quants' 256-weight blocks.
fn block_type(name: &str) -> Option<gg::ggml_type> {
    match name {
        "q8_0" => Some(gg::GGML_TYPE_Q8_0),
        "q5_0" => Some(gg::GGML_TYPE_Q5_0),
        _ => None,
    }
}

/// One PLE layer's n-gram table [rows][dim]: FP32 in memory, or BF16 / FP16 / FP32 / block rows of the
/// memory-mapped ngram.safetensors (one token reads ngram_heads rows of it, so only the pages a
/// chat touches are ever read).
pub struct Table {
    rows: usize,
    dim: usize,
    data: Rows,
}

impl Table {
    pub fn from_f32(v: Vec<f32>, rows: usize, dim: usize) -> Result<Table> {
        if v.len() != rows * dim {
            return Err(err(format!(
                "n-gram table: {} values for [{rows}, {dim}]",
                v.len()
            )));
        }
        Ok(Table {
            rows,
            dim,
            data: Rows::F32(Store::from_vec(v)),
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Row r into `out` [dim].
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let s = r * self.dim..(r + 1) * self.dim;
        match &self.data {
            Rows::F32(d) => out.copy_from_slice(&d.as_slice()[s]),
            Rows::Bf16(d) => {
                for (o, &x) in out.iter_mut().zip(&d.as_slice()[s]) {
                    *o = bf16_to_f32(x);
                }
            }
            Rows::F16(d) => {
                for (o, &x) in out.iter_mut().zip(&d.as_slice()[s]) {
                    *o = f16_to_f32(x);
                }
            }
            Rows::Blocks { t, bytes, data } => {
                gg::dequantize_row(*t, &data.as_slice()[r * bytes..(r + 1) * bytes], out)
            }
        }
    }
}

/// Every table of an n-gram file (qwen4exp.NGRAM_FILE: safetensors, tensors "L<layer>" [rows][dim],
/// metadata format "brahma-ngram-v1"), memory-mapped: layer -> table. With a metadata `blocks` (q8_0,
/// q5_0) the tensors are U8 [rows][row bytes].
pub fn map_tables(path: &Path) -> Result<Vec<(usize, Table)>> {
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
    let meta = |k: &str| {
        obj.get("__metadata__")
            .and_then(|m| m.get(k))
            .and_then(|f| f.as_str())
    };
    let fmt = meta("format");
    if fmt != Some("brahma-ngram-v1") {
        return Err(e(format!("not a brahma n-gram table (format {fmt:?})")));
    }
    let blocks = match meta("blocks") {
        Some(b) => Some(block_type(b).ok_or_else(|| e(format!("n-gram blocks {b}")))?),
        None => None,
    };
    let base = 8 + hl;
    let mut out = Vec::new();
    for (name, t) in obj {
        if name == "__metadata__" {
            continue;
        }
        let l: usize = name
            .strip_prefix('L')
            .and_then(|x| x.parse().ok())
            .ok_or_else(|| e(format!("tensor {name}")))?;
        let shape: Vec<usize> = t
            .get("shape")
            .and_then(|s| s.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        let offs: Vec<usize> = t
            .get("data_offsets")
            .and_then(|s| s.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_u64())
                    .map(|x| x as usize)
                    .collect()
            })
            .unwrap_or_default();
        let dt = t.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
        if shape.len() != 2 || offs.len() != 2 {
            return Err(e(format!("{name}: shape {shape:?}, offsets {offs:?}")));
        }
        let (rows, dim) = (shape[0], shape[1]);
        let size = match dt {
            "U8" if blocks.is_some() => 1,
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => return Err(e(format!("{name}: dtype {dt}"))),
        };
        if offs[1] - offs[0] != rows * dim * size || base + offs[1] > map.len() {
            return Err(e(format!("{name}: data {offs:?} for [{rows}, {dim}] {dt}")));
        }
        let at = base + offs[0];
        let n = rows * dim;
        if let (Some(t), "U8") = (blocks, dt) {
            let block = gg::row_bytes(t, BLOCK);
            if dim == 0 || dim % block != 0 {
                return Err(e(format!(
                    "{name}: rows of {dim} bytes are not whole blocks"
                )));
            }
            let data = Rows::Blocks {
                t,
                bytes: dim,
                data: Store::from_mmap(map.clone(), at, n).map_err(|x| e(x.to_string()))?,
            };
            let dim = dim / block * BLOCK;
            out.push((l, Table { rows, dim, data }));
            continue;
        }
        let data = match dt {
            "BF16" => {
                Rows::Bf16(Store::from_mmap(map.clone(), at, n).map_err(|x| e(x.to_string()))?)
            }
            "F16" => Rows::F16(Store::from_mmap(map.clone(), at, n).map_err(|x| e(x.to_string()))?),
            _ => Rows::F32(Store::from_mmap(map.clone(), at, n).map_err(|x| e(x.to_string()))?),
        };
        out.push((l, Table { rows, dim, data }));
    }
    Ok(out)
}

// -- PLE ----------------------------------------------------------------------------------------

/// A PLE layer: `key` [hc * H][ple_dim], `value` [H][ple_dim], the zero-centered norms (shift added)
/// of the keys, of the copies as queries, and of the conv's input, each [hc * H]; the depthwise
/// conv [hc * H][kernel]; the table and its hash.
pub struct Ple {
    pub key: Lin,
    pub value: Lin,
    pub nkey: Vec<f32>,
    pub nquery: Vec<f32>,
    pub nconv: Vec<f32>,
    pub conv: Vec<f32>,
    pub table: Table,
    pub hash: Hash,
}

/// A PLE layer's session state: the last ngram_size - 1 ids and the conv's last inputs [C][S]. A pass
/// writes `next_*` and the pass swaps them in when it succeeds; the state before stays in `next_*`
/// and, after a pass that kept its inputs (`rec_ids`, `rec_x` [rows][C]), truncate() rewinds into it.
#[derive(Clone, Default)]
pub struct PleState {
    pub ctx: Vec<u32>,
    pub conv: Vec<f32>,
    pub(crate) next_ctx: Vec<u32>,
    pub(crate) next_conv: Vec<f32>,
    pub(crate) rec_ids: Vec<u32>,
    pub(crate) rec_x: Vec<f32>,
}

impl PleState {
    pub fn new(q: &Qwen4, channels: usize) -> PleState {
        PleState {
            ctx: vec![q.eos; q.ngram_ctx()],
            conv: vec![0.0; channels * q.ple_state()],
            ..Default::default()
        }
    }

    pub(crate) fn swap(&mut self) {
        std::mem::swap(&mut self.ctx, &mut self.next_ctx);
        std::mem::swap(&mut self.conv, &mut self.next_conv);
    }

    /// Back to `kept` positions into the last pass, from the state before it and its kept inputs.
    pub(crate) fn rewind(&mut self, kept: usize, channels: usize) {
        let s = self.next_conv.len() / channels.max(1);
        let ids: Vec<u32> = self
            .next_ctx
            .iter()
            .chain(&self.rec_ids[..kept])
            .copied()
            .collect();
        self.ctx
            .copy_from_slice(&ids[ids.len() - self.next_ctx.len()..]);
        conv_tail(
            &self.next_conv,
            &self.rec_x[..kept * channels],
            channels,
            s,
            &mut self.conv,
        );
        self.rec_ids.truncate(kept);
        self.rec_x.truncate(kept * channels);
    }
}

/// The last s inputs [C][s] after `prev` [C][s] and new rows `x` [T][C].
fn conv_tail(prev: &[f32], x: &[f32], ch: usize, s: usize, out: &mut [f32]) {
    let t = x.len() / ch.max(1);
    for c in 0..ch {
        for j in 0..s {
            // position j of the window = sequence index t + j of [prev | x]
            let i = t + j;
            out[c * s + j] = if i < s {
                prev[c * s + i]
            } else {
                x[(i - s) * ch + c]
            };
        }
    }
}

impl Ple {
    /// PLE's addition to the copies `hs` [n][hc * H] of one session's rows `ids`, with its state `st`
    /// (written to st.next_*): the n-gram embeddings, the gated values and the dilated conv.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &self,
        c: &Config,
        st: &mut PleState,
        ids: &[u32],
        hs: &mut [f32],
        opts: &Opts,
        record: bool,
    ) -> Result<()> {
        let q = c.qwen4.as_ref().expect("qwen4");
        let (h, hc) = (c.hidden, q.hc);
        let r = hc * h;
        let n = ids.len();
        let heads = q.ngram_heads();
        let dim = self.table.dim();
        // the n-gram embeddings [n][ple_dim]
        let mut rows = Vec::with_capacity(n * heads);
        self.hash.rows(q, &st.ctx, ids, &mut rows);
        let mut e = vec![0f32; n * q.ple_dim];
        for (k, &row) in rows.iter().enumerate() {
            if row >= self.table.rows() {
                return Err(err(format!(
                    "n-gram row {row} past the table's {}",
                    self.table.rows()
                )));
            }
            self.table.row(row, &mut e[k * dim..(k + 1) * dim]);
        }
        let mut key = vec![0f32; n * r];
        self.key.run(&e, n, &mut key, opts)?;
        let mut value = vec![0f32; n * h];
        self.value.run(&e, n, &mut value, opts)?;
        let mut gv = vec![0f32; n * r];
        let mut gvn = vec![0f32; n * r];
        let (mut kn, mut qn) = (vec![0f32; r], vec![0f32; r]);
        let scale = (h as f32).sqrt();
        for t in 0..n {
            gnorm(&key[t * r..(t + 1) * r], &self.nkey, h, c.rms_eps, &mut kn);
            gnorm(&hs[t * r..(t + 1) * r], &self.nquery, h, c.rms_eps, &mut qn);
            for k in 0..hc {
                let g = ops::dot(&kn[k * h..(k + 1) * h], &qn[k * h..(k + 1) * h]) / scale;
                // sign(g) * sqrt(max(|g|, 1e-6)), with sign(0) = 0
                let g = if g == 0.0 {
                    0.0
                } else {
                    g.abs().max(1e-6).sqrt().copysign(g)
                };
                let s = ops::sigmoid(g);
                for (o, &v) in gv[t * r + k * h..t * r + (k + 1) * h]
                    .iter_mut()
                    .zip(&value[t * h..(t + 1) * h])
                {
                    *o = s * v;
                }
            }
            gnorm(
                &gv[t * r..(t + 1) * r],
                &self.nconv,
                h,
                c.rms_eps,
                &mut gvn[t * r..(t + 1) * r],
            );
        }
        // the dilated causal depthwise conv over [the session's last inputs | these rows], silu
        let (kk, dil, s) = (q.ple_kernel, q.ngram_size, q.ple_state());
        for t in 0..n {
            let out = &mut hs[t * r..(t + 1) * r];
            for ch in 0..r {
                let w = &self.conv[ch * kk..(ch + 1) * kk];
                let mut acc = 0f32;
                for (k, &wk) in w.iter().enumerate() {
                    let i = t + k * dil;
                    let x = if i < s {
                        st.conv[ch * s + i]
                    } else {
                        gvn[(i - s) * r + ch]
                    };
                    acc += wk * x;
                }
                out[ch] += gv[t * r + ch] + silu(acc);
            }
        }
        st.next_conv.resize(st.conv.len(), 0.0);
        conv_tail(&st.conv, &gvn, r, s, &mut st.next_conv);
        let all: Vec<u32> = st.ctx.iter().chain(ids).copied().collect();
        st.next_ctx.clear();
        st.next_ctx
            .extend_from_slice(&all[all.len() - st.ctx.len()..]);
        st.rec_ids.clear();
        st.rec_x.clear();
        if record {
            st.rec_ids.extend_from_slice(ids);
            st.rec_x.extend_from_slice(&gvn);
        }
        Ok(())
    }
}

// -- QSA ----------------------------------------------------------------------------------------

/// The indexer of an attention layer: `qk` [(idx_heads + 1) * idx_dim][H] (queries, then the one key
/// head), and the zero-centered norms (shift added) of its queries and of its block keys.
pub struct Indexer {
    pub qk: Lin,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
}

/// An attention layer's session state: every position's raw indexer key [len][idx_dim] and the block
/// keys [blocks][idx_dim] made from complete blocks so far (made when first needed, then kept).
#[derive(Clone)]
pub struct IdxState {
    dim: usize,
    ratio: usize,
    pub keys: Vec<f32>,
    pub blocks: Vec<f32>,
}

impl IdxState {
    pub fn new(dim: usize, ratio: usize) -> IdxState {
        IdxState {
            dim,
            ratio,
            keys: Vec::new(),
            blocks: Vec::new(),
        }
    }

    /// Keeps the first n positions (and the blocks all of whose keys stay).
    pub(crate) fn truncate(&mut self, n: usize) {
        self.keys.truncate(n * self.dim);
        self.blocks.truncate(n / self.ratio * self.dim);
    }
}

/// One session's rows of a QSA layer past the dense range, for `sparse_rows`.
pub struct SparseSeq<'a> {
    pub sess: &'a Session,
    /// the pass's row index of each sparse row, with its position
    pub rows: Vec<(usize, usize)>,
}

impl Indexer {
    /// Queries [n][idx_heads][idx_dim] (normed, rotated) and raw keys [n][idx_dim] of rows `xn`.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        c: &Config,
        xn: &[f32],
        n: usize,
        cos: &[f32],
        sin: &[f32],
        iq: &mut [f32],
        ik: &mut [f32],
        opts: &Opts,
    ) -> Result<()> {
        let q = c.qwen4.as_ref().expect("qwen4");
        let (ih, d) = (q.idx_heads, q.idx_dim);
        let w = (ih + 1) * d;
        let half = cos.len() / n.max(1);
        let mut qk = vec![0f32; n * w];
        self.qk.run(xn, n, &mut qk, opts)?;
        for r in 0..n {
            let row = &qk[r * w..(r + 1) * w];
            for hh in 0..ih {
                let dst = &mut iq[(r * ih + hh) * d..(r * ih + hh + 1) * d];
                ops::rmsnorm(&row[hh * d..(hh + 1) * d], &self.q_norm, c.rms_eps, dst);
                ops::rotate(
                    c,
                    dst,
                    &cos[r * half..(r + 1) * half],
                    &sin[r * half..(r + 1) * half],
                );
            }
            ik[r * d..(r + 1) * d].copy_from_slice(&row[ih * d..]);
        }
        Ok(())
    }

    /// Makes the block keys of complete blocks up to `nb`: each block's mean raw key, normed and
    /// rotated to the block's first position.
    pub fn make_blocks(
        &self,
        c: &Config,
        inv_freq: &[f32],
        rope_scale: f32,
        mpos: &[[u32; 4]],
        st: &mut IdxState,
        nb: usize,
    ) {
        let q = c.qwen4.as_ref().expect("qwen4");
        let (d, ratio) = (q.idx_dim, q.idx_ratio);
        let half = inv_freq.len();
        let (mut cos, mut sin) = (vec![0f32; half], vec![0f32; half]);
        let mut mean = vec![0f32; d];
        let mut out = vec![0f32; d];
        for b in st.blocks.len() / d..nb {
            mean.fill(0.0);
            for t in 0..ratio {
                for (m, &k) in mean
                    .iter_mut()
                    .zip(&st.keys[(b * ratio + t) * d..(b * ratio + t + 1) * d])
                {
                    *m += k;
                }
            }
            mean.iter_mut().for_each(|m| *m /= ratio as f32);
            ops::rmsnorm(&mean, &self.k_norm, c.rms_eps, &mut out);
            // the block's first position's rotary angles (M-RoPE: its (t, h, w))
            let p = mpos.get(b * ratio).map_or([b * ratio; 3], |p| {
                [p[0] as usize, p[1] as usize, p[2] as usize]
            });
            ops::rope_angles3(c, inv_freq, rope_scale, p, &mut cos, &mut sin);
            ops::rotate(c, &mut out, &cos, &sin);
            st.blocks.extend_from_slice(&out);
        }
    }
}

/// The keys a query at position p keeps: its best keep_blocks complete blocks by indexer score
/// (equal scores keep the earliest block, the reference's deterministic choice) and its unfinished
/// block, as ascending positions.
pub fn choose(q: &Qwen4, iq: &[f32], blocks: &[f32], p: usize, keys: &mut Vec<usize>) {
    let (d, ratio, kb) = (q.idx_dim, q.idx_ratio, q.keep_blocks());
    let ncb = (p + 1) / ratio;
    let scale = (d as f32).sqrt();
    let mut scored: Vec<(f32, usize)> = (0..ncb)
        .map(|b| {
            let bk = &blocks[b * d..(b + 1) * d];
            let s: f32 = iq.chunks_exact(d).map(|qh| ops::dot(qh, bk).max(0.0)).sum();
            (s / scale, b)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut chosen: Vec<usize> = scored.iter().take(kb).map(|x| x.1).collect();
    chosen.sort_unstable();
    keys.clear();
    for b in chosen {
        keys.extend(b * ratio..(b + 1) * ratio);
    }
    keys.extend(ncb * ratio..=p);
}

/// Attention of the sparse rows of each seq over the keys `choose` keeps: `qkv` [n][w] holds each
/// row's queries first; `iq` [n][idx_heads * idx_dim]; writes those rows of `out` [n][heads * hd].
/// The sessions' block keys must be made up to each row's complete blocks.
#[allow(clippy::too_many_arguments)]
pub fn sparse_rows(
    c: &Config,
    l: usize,
    seqs: &[SparseSeq<'_>],
    qkv: &[f32],
    w: usize,
    iq: &[f32],
    out: &mut [f32],
    threads: usize,
) {
    let q = c.qwen4.as_ref().expect("qwen4");
    let (hd, heads, kvh) = (c.head_dim, c.heads, c.kv_heads);
    let (kvd, qd, rep) = (c.kv_dim(), c.q_dim(), heads / kvh);
    let iw = q.idx_heads * q.idx_dim;
    let jobs: Vec<(usize, usize, usize)> = seqs
        .iter()
        .enumerate()
        .flat_map(|(s, sq)| sq.rows.iter().map(move |&(r, p)| (s, r, p)))
        .collect();
    let outp = SendPtr(out.as_mut_ptr());
    pool::for_each(threads, jobs.len(), |j| {
        let (s, r, p) = jobs[j];
        let sess = seqs[s].sess;
        let blocks = &sess.idx[l].as_ref().expect("indexer keys").blocks;
        let mut keys = Vec::new();
        choose(q, &iq[r * iw..(r + 1) * iw], blocks, p, &mut keys);
        let (mut kr, mut vr) = (vec![0f32; kvd], vec![0f32; kvd]);
        let mut kk = vec![0f32; keys.len() * kvd];
        let mut vv = vec![0f32; keys.len() * kvd];
        for (i, &pos) in keys.iter().enumerate() {
            sess.kv_row(l, pos, &mut kr, &mut vr);
            kk[i * kvd..(i + 1) * kvd].copy_from_slice(&kr);
            vv[i * kvd..(i + 1) * kvd].copy_from_slice(&vr);
        }
        // SAFETY: row r of `out` is this job's alone; `out` outlives the pool call.
        let dst = unsafe { std::slice::from_raw_parts_mut(outp.get().add(r * qd), qd) };
        let mut sc = vec![0f32; keys.len()];
        for hh in 0..heads {
            let g = hh / rep;
            let qh = &qkv[r * w + hh * hd..r * w + (hh + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for (i, s) in sc.iter_mut().enumerate() {
                *s = ops::dot(qh, &kk[i * kvd + g * hd..i * kvd + (g + 1) * hd]) * c.attn_scale;
                mx = mx.max(*s);
            }
            let mut sum = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let o = &mut dst[hh * hd..(hh + 1) * hd];
            o.fill(0.0);
            for (i, &s) in sc.iter().enumerate() {
                let pr = s / sum;
                for (a, &b) in o
                    .iter_mut()
                    .zip(&vv[i * kvd + g * hd..i * kvd + (g + 1) * hd])
                {
                    *a += pr * b;
                }
            }
        }
    });
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
// SAFETY: sparse_rows' jobs each write their own row of the buffer behind the pointer.
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    fn get(&self) -> *mut f32 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q4() -> Qwen4 {
        Qwen4 {
            hc: 4,
            hc_rank: 256,
            ple_layers: vec![1],
            ple_dim: 2048,
            ple_kernel: 4,
            ngram_size: 3,
            heads_per_ngram: 8,
            ngram_base: 10_000_000,
            seed: 1234,
            eos: 248044,
            idx_heads: 4,
            idx_dim: 128,
            idx_budget: 2048,
            idx_ratio: 4,
        }
    }

    #[test]
    fn primes_follow_the_base() {
        let h = Hash::new(&q4(), 248320, 0);
        assert_eq!(h.sizes[0], 10_000_019);
        assert!(h
            .sizes
            .windows(2)
            .all(|w| w[0] < w[1] && is_prime(w[1] as u64)));
        assert_eq!(h.offsets[1], h.sizes[0]);
        assert!(h.mult.iter().all(|m| m % 2 == 1 && *m > 0));
    }

    #[test]
    fn release_ids_match_the_reference() {
        // transformers 5.27.1's _build_layer_multipliers and _shift_right_ignore_eos on the release
        // config (vocab 248320, seed 1234, base 1e7), positions 1, 5 and 8 of this history
        let q = q4();
        let h = Hash::new(&q, 248320, 0);
        assert_eq!(h.mult, vec![23703573157769, 20109073645365, 8052911324071]);
        let hist = [5, 248319, 7, 248000, q.eos, 3, 248001, 9, 9];
        let mut ids = Vec::new();
        h.rows(&q, &[], &hist, &mut ids);
        let at = |t: usize| ids[t * 16..(t + 1) * 16].to_vec();
        assert_eq!(
            at(1),
            [
                8841330, 15816682, 25265658, 36849040, 46572120, 55562423, 60864904, 72583601,
                82028947, 94425000, 104674730, 112445451, 122118777, 138819724, 140009346,
                159531066
            ]
        );
        assert_eq!(
            at(5),
            [
                4336390, 17194655, 22894147, 34877035, 49181080, 56098950, 64845265, 71832259,
                82310142, 95609052, 104920458, 117829598, 129334474, 135971667, 142723492,
                158253017
            ]
        );
        assert_eq!(
            at(8),
            [
                2773181, 15850592, 25083892, 32009731, 48936447, 56372874, 60482394, 74847630,
                81780433, 95175553, 103987379, 113133858, 120899048, 139200396, 148603130,
                155567327
            ]
        );
    }

    #[test]
    fn a_table_in_blocks_reads_as_its_values() {
        let dir = std::env::temp_dir().join(format!("brahma-ngram-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let v: Vec<f32> = (0..3 * 64).map(|i| (i as f32 * 0.37).sin()).collect();
        let write = |blocks: &str, cols: usize, data: &[u8]| {
            let h = serde_json::json!({"L1": {"dtype": "U8", "shape": [3, cols], "data_offsets": [0, data.len()]},
                "__metadata__": {"format": "brahma-ngram-v1", "blocks": blocks}})
            .to_string();
            let mut f = (h.len() as u64).to_le_bytes().to_vec();
            f.extend(h.as_bytes());
            f.extend(data);
            std::fs::write(&path, f).unwrap();
        };
        for (name, t) in [("q8_0", gg::GGML_TYPE_Q8_0), ("q5_0", gg::GGML_TYPE_Q5_0)] {
            let q = gg::quantize(t, &v, 3, 64).unwrap();
            write(name, q.len() / 3, &q);
            let tables = map_tables(&path).unwrap();
            let (l, tab) = &tables[0];
            assert_eq!((*l, tab.rows(), tab.dim()), (1, 3, 64));
            let mut row = vec![0f32; 64];
            tab.row(2, &mut row);
            assert_eq!(row, gg::dequantize(t, &q, 3, 64)[128..]);
            assert!(row
                .iter()
                .zip(&v[128..])
                .all(|(a, b)| (a - b).abs() <= 1.0 / 16.0));
        }
        write("q8_0", 33, &[0; 99]);
        assert!(map_tables(&path).is_err());
        write("q4_k", 34, &[0; 102]);
        assert!(map_tables(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn eos_starts_a_segment() {
        let q = q4();
        let h = Hash::new(&q, 248320, 0);
        let mut a = Vec::new();
        let mut b = Vec::new();
        // after an EOS the context before it doesn't matter
        h.rows(&q, &[5, 6], &[q.eos, 9, 10], &mut a);
        h.rows(&q, &[7, 8], &[q.eos, 9, 10], &mut b);
        assert_eq!(a[16..], b[16..]);
        assert_ne!(a[..16], b[..16]);
    }

    #[test]
    fn conv_tail_keeps_the_last_inputs() {
        // 2 channels, a window of 3: prev [0 1 2 | 10 11 12], then rows (5, 15), (6, 16)
        let mut out = vec![0f32; 6];
        conv_tail(
            &[0., 1., 2., 10., 11., 12.],
            &[5., 15., 6., 16.],
            2,
            3,
            &mut out,
        );
        assert_eq!(out, vec![2., 5., 6., 12., 15., 16.]);
    }
}
