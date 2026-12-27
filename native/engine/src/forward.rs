// SPDX-License-Identifier: AGPL-3.0-only
//! The layer loop: embedding, every layer's attention and FFN, final norm and logits, for any mix
//! of sessions and rows in one call. A prompt is one item with many rows; a decode step is several
//! items with one row each; a speculative check is one item with a few rows and every row's logits.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

use brahma_kernels::device::{run_ffns, DevFfn, FfnJob};
use brahma_kernels::{Expert, Job, Opts};

use crate::attn;
use crate::config::Config;
use crate::delta;
use crate::edit::Write;
use crate::model::{Attn, Delta, Ffn, Mixer, Model};
use crate::ops;
use crate::qwen4;
use crate::session::Session;
use crate::{err, Result};

/// Routed experts this node doesn't hold: `keys[i]` = (expert, row) and `x` holds those rows in
/// key order ([keys.len()][hidden]); fills `out` the same way.
pub trait Remote {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> std::result::Result<(), String>;

    /// `run` knowing whose rows these are: `rows.tags[r]` is row r of the pass (the row index
    /// `keys` carry). A remote that treats chats differently (a privacy mode per chat, a prompt
    /// row kept off hosts a decode row may use, each chat's own record of its calls) needs it;
    /// the rest compute the same either way.
    fn run_tagged(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
        rows: &Rows<'_>,
    ) -> std::result::Result<(), String> {
        let _ = rows;
        self.run(layer, keys, x, out)
    }
}

/// One row of a pass: the chat it belongs to (the generator request's `tag`) and whether it
/// reads the chat's prompt (a prompt chunk) or decodes (a step, or a speculative check).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RowTag {
    pub chat: u64,
    pub prompt: bool,
}

/// A pass's rows, for `Remote::run_tagged`. `pass` numbers the passes of one generator, so a
/// remote sees where a token step begins (every layer of a pass carries the same number).
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    pub pass: u64,
    pub tags: &'a [RowTag],
}

/// A remote seen through one pass's tags: forward() calls `run`, which hands the tags on.
pub struct Tagged<'a> {
    pub inner: &'a dyn Remote,
    pub rows: Rows<'a>,
}

impl Remote for Tagged<'_> {
    fn run(
        &self,
        layer: usize,
        keys: &[(u32, u32)],
        x: &[f32],
        out: &mut [f32],
    ) -> std::result::Result<(), String> {
        self.inner.run_tagged(layer, keys, x, out, &self.rows)
    }
}

/// Attention and dense FFN computed elsewhere (vertex compute on owner shards): `x` [n][H] is the
/// layer's normed input for one session's rows at positions p0..; `out` [n][H] gets the summed
/// messages (attention's output projection and bias included). The engine keeps the norms, the
/// router, the routed experts, the shared expert's gate and the LM head, and holds no keys or values
/// for such a session.
pub trait Vertices {
    fn attend(
        &self,
        layer: usize,
        x: &[f32],
        n: usize,
        p0: usize,
        out: &mut [f32],
    ) -> std::result::Result<(), String>;
    /// `shared`: the MoE layer's shared expert, else the layer's dense MLP
    fn ffn(
        &self,
        layer: usize,
        shared: bool,
        x: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> std::result::Result<(), String>;
}

/// One session's new tokens.
pub struct Item<'a> {
    pub sess: &'a mut Session,
    pub ids: &'a [u32],
    /// images in these tokens (their rows carry the image token), in row order
    pub images: &'a [Image<'a>],
}

/// An image's rows in an item's tokens: from `row`, one per merged patch of the (t, h, w) grid
/// (after the 2x2 merge), taking `embeds` (the vision tower's output, [t*h*w][hidden]) in place
/// of the token embedding, at M-RoPE positions over the grid.
pub struct Image<'a> {
    pub row: usize,
    pub grid: [usize; 3],
    pub embeds: &'a [f32],
}

/// What fired in one layer for the probed row (the last row of a one-session pass): each attention
/// head's message size (its output through wo), the routed experts and gates, the dense MLP's and
/// shared expert's intermediate activations (silu(gate) * up, or relu(up)^2), the shared expert's
/// gate, and the residual stream after the layer.
#[derive(Default, Clone, Debug, PartialEq)]
pub struct LayerProbe {
    pub heads: Vec<f32>,
    pub experts: Vec<(u32, f32)>,
    pub mlp: Vec<f32>,
    pub shared: Vec<f32>,
    pub shared_gate: Option<f32>,
    pub resid: Vec<f32>,
}

pub struct Out {
    /// [rows][vocab]: each item's last row, or every row with `all_logits`
    pub logits: Vec<f32>,
    pub rows: usize,
    /// per MoE layer (in layer order), each input row's top_k experts: [moe layers][N][top_k]
    pub routes: Vec<u32>,
    pub times: Times,
    /// per layer, with `probe`
    pub probe: Vec<LayerProbe>,
}

/// Seconds per part of a pass, summed over layers (BRAHMA_ENGINE_PROFILE=1 prints them per call).
#[derive(Default, Debug, Clone, Copy)]
pub struct Times {
    pub qkv: f64,
    pub attn: f64,
    pub wo: f64,
    pub router: f64,
    pub experts: f64,
    pub remote: f64,
    pub shared: f64,
    pub mlp: f64,
    pub head: f64,
    pub other: f64,
}

pub(crate) fn profiling() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BRAHMA_ENGINE_PROFILE").is_ok_and(|v| v == "1"))
}

/// An expert computed here: its kernel, its first row in the pass's expert buffer, its rows.
type LocalRows = (Arc<Expert>, usize, usize);
type GpuRows = (Arc<DevFfn>, usize, usize);

/// An item's images: in row order, inside its tokens, not overlapping, on image tokens, with
/// one embedding per grid cell, for a model with a vision tower.
fn check_images(c: &Config, it: &Item<'_>) -> Result<()> {
    if it.images.is_empty() {
        return Ok(());
    }
    let Some(v) = &c.vision else {
        return Err(err("forward: images for a model without a vision tower"));
    };
    let mut end = 0;
    for im in it.images {
        let cells: usize = im.grid.iter().product();
        if im.row < end
            || cells == 0
            || im.row + cells > it.ids.len()
            || im.embeds.len() != cells * c.hidden
        {
            return Err(err(format!(
                "forward: an image at row {} of grid {:?} doesn't fit the tokens",
                im.row, im.grid
            )));
        }
        if it.ids[im.row..im.row + cells]
            .iter()
            .any(|&t| t != v.image_token && t != v.video_token)
        {
            return Err(err(format!(
                "forward: an image's rows from {} are not image tokens",
                im.row
            )));
        }
        end = im.row + cells;
    }
    Ok(())
}

impl Model {
    /// One pass for some sessions' new tokens. Every session needs at least one token. On an error
    /// (a remote expert failing, say) every session is back at its length before the call, so a
    /// retry never attends to the failed pass's keys.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        items: &mut [Item<'_>],
        all_logits: bool,
        remote: Option<&dyn Remote>,
        threads: usize,
        local: bool,
        probe: bool,
        vertices: Option<&dyn Vertices>,
    ) -> Result<Out> {
        if let Some(i) = items.iter().position(|it| it.ids.is_empty()) {
            return Err(err(format!("forward: session {i} has no tokens")));
        }
        if probe && items.len() != 1 {
            return Err(err("forward: a probe follows one session"));
        }
        if vertices.is_some() && (items.len() != 1 || self.cfg.hybrid() || self.cfg.sandwich) {
            return Err(err(
                "forward: vertex compute takes one session of a model without DeltaNet layers or sandwich norms",
            ));
        }
        if self.cfg.dsv4.is_some() {
            if probe || vertices.is_some() || items.iter().any(|it| !it.images.is_empty()) {
                return Err(err(
                    "forward: DeepSeek-V4 takes text only, without a probe or vertex compute",
                ));
            }
            // a failed V4 pass leaves its sessions as they were (it commits their state at the end)
            return self.v4_pass(items, all_logits, remote, threads, local);
        }
        let before: Vec<usize> = items.iter().map(|it| it.sess.len).collect();
        let out = self.pass(items, all_logits, remote, threads, local, probe, vertices);
        self.gpu_attn.done();
        if out.is_err() {
            for (it, &n) in items.iter_mut().zip(&before) {
                it.sess.truncate_kv(n);
            }
        }
        out
    }

    /// The logit lens: the logits a probe's residual row (`LayerProbe::resid`, [hidden]) gives
    /// when the model's head reads it as if the layers ended there, through the final norm (a
    /// mixer's readout is already in the probe's residual).
    pub fn lens(&self, resid: &[f32], threads: usize) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if resid.len() != c.hidden {
            return Err(err(format!(
                "lens: a residual of {} values, not {}",
                resid.len(),
                c.hidden
            )));
        }
        let opts = Opts::threads(threads.max(1));
        let mut logits = vec![0f32; c.vocab];
        match &self.mix {
            Some(_) => self.lm_head.run(resid, 1, &mut logits, &opts)?,
            None => self
                .lm_head
                .run_normed(resid, &self.norm, c.rms_eps, 1, &mut logits, &opts)?,
        }
        if c.logits_div != 1.0 {
            logits.iter_mut().for_each(|v| *v /= c.logits_div);
        }
        Ok(logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        items: &mut [Item<'_>],
        all_logits: bool,
        remote: Option<&dyn Remote>,
        threads: usize,
        local: bool,
        probe: bool,
        vertices: Option<&dyn Vertices>,
    ) -> Result<Out> {
        let c = &self.cfg;
        let mut probes: Vec<LayerProbe> = Vec::new();
        let h = c.hidden;
        let n_rows: usize = items.iter().map(|it| it.ids.len()).sum();
        // One session's prompt may take ggml's 4-row GEMM (its rows' last bits then depend on the
        // rows beside them); decode steps and speculation (every row's logits) keep each row its
        // one-row result.
        let opts = Opts {
            gemm: items.len() == 1 && !all_logits && n_rows >= 4,
            swiglu_limit: c.swiglu_limit,
            ..Opts::threads(threads.max(1))
        };
        // a pass with every row's logits (speculation) keeps its DeltaNet inputs, so truncate()
        // can rewind into it; any new pass ends the previous one's
        let record = all_logits && c.hybrid();
        let before: Vec<usize> = items.iter().map(|it| it.sess.len).collect();
        for it in items.iter_mut() {
            it.sess.rec_base = None;
        }
        let n: usize = items.iter().map(|it| it.ids.len()).sum();
        if n == 0 {
            return Err(err("forward: no tokens"));
        }
        // row r belongs to item owner[r] at rotary position pos[r] (t, h, w)
        let mut owner = Vec::with_capacity(n);
        let mut pos = Vec::with_capacity(n);
        let mut x0 = Vec::with_capacity(items.len());
        for (i, it) in items.iter_mut().enumerate() {
            x0.push(owner.len());
            check_images(c, it)?;
            let mut next = it.sess.next_pos();
            let mut imgs = it.images.iter().peekable();
            let mut t = 0;
            while t < it.ids.len() {
                let p0 = it.sess.len + t;
                match imgs.next_if(|im| im.row == t) {
                    Some(im) => {
                        let [gt, gh, gw] = im.grid;
                        for j in 0..gt * gh * gw {
                            let p = [next + j / (gh * gw), next + (j / gw) % gh, next + j % gw];
                            owner.push(i);
                            pos.push(p);
                            it.sess.push_pos(p0 + j, p);
                        }
                        t += gt * gh * gw;
                        next += gt.max(gh).max(gw);
                    }
                    None => {
                        owner.push(i);
                        pos.push([next; 3]);
                        it.sess.push_pos(p0, [next; 3]);
                        t += 1;
                        next += 1;
                    }
                }
            }
        }
        // the residual stream: one hidden state per row, or hc copies of it (qwen4_exp)
        let rw = c.resid();
        let hc = rw / h;
        let mut hs = vec![0f32; n * rw];
        let mut r = 0;
        for it in items.iter() {
            for &id in it.ids {
                let id = id as usize;
                if id >= c.vocab {
                    return Err(err(format!(
                        "token {id} outside the vocabulary of {}",
                        c.vocab
                    )));
                }
                for k in 0..hc {
                    let dst = &mut hs[r * rw + k * h..r * rw + (k + 1) * h];
                    dst.copy_from_slice(&self.embed[id * h..(id + 1) * h]);
                    if c.emb_mult != 1.0 {
                        dst.iter_mut().for_each(|v| *v *= c.emb_mult);
                    }
                }
                r += 1;
            }
        }
        for (it, &r0) in items.iter().zip(&x0) {
            for im in it.images {
                for (j, e) in im.embeds.chunks_exact(h).enumerate() {
                    let r = r0 + im.row + j;
                    for k in 0..hc {
                        hs[r * rw + k * h..r * rw + (k + 1) * h].copy_from_slice(e);
                    }
                }
            }
        }
        let half = self.inv_freq.len();
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        for r in 0..n {
            ops::rope_angles3(
                c,
                &self.inv_freq,
                self.rope_scale,
                pos[r],
                &mut cos[r * half..(r + 1) * half],
                &mut sin[r * half..(r + 1) * half],
            );
        }
        let moe_n = self
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, Ffn::Moe(_)))
            .count();
        let mut routes = Vec::with_capacity(moe_n * n * c.top_k);
        let mut xn = vec![0f32; n * h];
        let mut y = vec![0f32; n * h];
        let mut inj = vec![0f32; n * hc];
        let mut tm = Times::default();
        let t_all = std::time::Instant::now();
        let mut t = std::time::Instant::now();
        let lap = |slot: &mut f64, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            *slot += (now - *t).as_secs_f64();
            *t = now;
        };
        for (l, layer) in self.layers.iter().enumerate() {
            let mut pr = probe.then(LayerProbe::default);
            if let Some(ple) = &layer.ple {
                for (i, it) in items.iter_mut().enumerate() {
                    let rows = x0[i]..x0[i] + it.ids.len();
                    let st = it.sess.ple[l]
                        .as_mut()
                        .ok_or_else(|| err(format!("session has no n-gram state for layer {l}")))?;
                    ple.add(
                        c,
                        st,
                        it.ids,
                        &mut hs[rows.start * rw..rows.end * rw],
                        &opts,
                        record,
                    )?;
                }
            }
            // attention
            match &layer.hca {
                Some(g) => g.read(c, &hs, n, &mut xn, &mut inj, &opts)?,
                None => par_rows(threads, &mut xn[..n * h], h, |r, row| {
                    ops::rmsnorm(&hs[r * h..(r + 1) * h], &layer.n1, c.rms_eps, row)
                }),
            }
            lap(&mut tm.other, &mut t);
            match &layer.mixer {
                Mixer::Attn(_) if vertices.is_some() => {
                    let p0 = items[0].sess.len;
                    vertices
                        .unwrap()
                        .attend(l, &xn, n, p0, &mut y)
                        .map_err(|e| err(format!("layer {l} attention: {e}")))?;
                    lap(&mut tm.attn, &mut t);
                }
                Mixer::Attn(a) => {
                    self.attn_mixer(
                        l,
                        a,
                        items,
                        &x0,
                        &xn,
                        n,
                        &cos,
                        &sin,
                        &mut y,
                        threads,
                        &opts,
                        &mut tm,
                        pr.as_mut(),
                    )?;
                }
                Mixer::Delta(d) => {
                    self.delta_mixer(l, d, items, &x0, &xn, n, &mut y, threads, &opts, record)?;
                    lap(&mut tm.attn, &mut t);
                }
                Mixer::V4(_) => return Err(err("a DeepSeek-V4 layer outside v4_pass")),
            }
            edited(l, Write::Mixer, items, &x0, &mut y, h);
            t = std::time::Instant::now();
            if layer.hca.is_some() {
                qwen4::write(&mut hs, &y, &inj, h, hc, threads);
            } else {
                for r in 0..n {
                    ops::join(
                        c,
                        &mut hs[r * h..(r + 1) * h],
                        &mut y[r * h..(r + 1) * h],
                        layer.post_attn.as_deref(),
                        layer.gate_attn.as_deref(),
                    );
                }
            }
            // FFN
            match &layer.hcm {
                Some(g) => g.read(c, &hs, n, &mut xn, &mut inj, &opts)?,
                None => par_rows(threads, &mut xn[..n * h], h, |r, row| {
                    ops::rmsnorm(&hs[r * h..(r + 1) * h], &layer.n2, c.rms_eps, row)
                }),
            }
            lap(&mut tm.other, &mut t);
            match &layer.ffn {
                Ffn::Mlp(_) if vertices.is_some() => {
                    vertices
                        .unwrap()
                        .ffn(l, false, &xn, n, &mut y)
                        .map_err(|e| err(format!("layer {l} mlp: {e}")))?;
                    lap(&mut tm.mlp, &mut t);
                }
                Ffn::Mlp(b) => {
                    b.run(&xn, n, &mut y, &opts)?;
                    if let Some(p) = pr.as_mut() {
                        p.mlp = b.act(&xn[(n - 1) * h..n * h], &opts)?;
                    }
                    lap(&mut tm.mlp, &mut t);
                }
                Ffn::Moe(m) => {
                    self.moe(
                        l,
                        m,
                        &xn,
                        n,
                        None,
                        &mut y,
                        &mut routes,
                        remote,
                        local,
                        &opts,
                        &mut tm,
                        pr.as_mut(),
                        vertices,
                    )?;
                    t = std::time::Instant::now();
                }
            }
            edited(l, Write::Ffn, items, &x0, &mut y, h);
            if layer.hcm.is_some() {
                qwen4::write(&mut hs, &y, &inj, h, hc, threads);
            } else {
                for r in 0..n {
                    ops::join(
                        c,
                        &mut hs[r * h..(r + 1) * h],
                        &mut y[r * h..(r + 1) * h],
                        layer.post_ffn.as_deref(),
                        layer.gate_ffn.as_deref(),
                    );
                }
            }
            if let Some(mut p) = pr {
                // the residual after the layer (qwen4_exp: its copies folded by the final mixer, the
                // LM head's input)
                let last = &hs[(n - 1) * rw..n * rw];
                p.resid = match &self.mix {
                    Some(m) => {
                        let mut x = vec![0f32; h];
                        m.read(c, last, 1, &mut x, &mut [], &opts)?;
                        x
                    }
                    None => last.to_vec(),
                };
                probes.push(p);
            }
        }
        for ((it, &b), &r0) in items.iter_mut().zip(&before).zip(&x0) {
            it.sess.len += it.ids.len();
            if let Some(m) = &mut it.sess.mtp {
                m.push(&hs[r0 * rw..(r0 + it.ids.len()) * rw]);
            }
            for st in it.sess.lin.iter_mut().flatten() {
                std::mem::swap(&mut st.conv, &mut st.next_conv);
                std::mem::swap(&mut st.state, &mut st.next_state);
            }
            for st in it.sess.ple.iter_mut().flatten() {
                st.swap();
            }
            if record {
                it.sess.rec_base = Some(b);
            }
        }
        // logits
        let pick: Vec<usize> = if all_logits {
            (0..n).collect()
        } else {
            items
                .iter()
                .enumerate()
                .map(|(i, it)| x0[i] + it.ids.len() - 1)
                .collect()
        };
        lap(&mut tm.other, &mut t);
        let mut logits = vec![0f32; pick.len() * c.vocab];
        match &self.mix {
            Some(m) => {
                let mut fin = vec![0f32; pick.len() * h];
                let mut rows = Vec::with_capacity(pick.len() * rw);
                for &r in &pick {
                    rows.extend_from_slice(&hs[r * rw..(r + 1) * rw]);
                }
                m.read(c, &rows, pick.len(), &mut fin, &mut [], &opts)?;
                self.lm_head.run(&fin, pick.len(), &mut logits, &opts)?;
            }
            // The step's one row is already contiguous: the final norm fuses with the head's
            // input preparation, and the normalised row never lands in a buffer of its own.
            None if pick.len() == 1 => {
                let r = pick[0];
                self.lm_head.run_normed(
                    &hs[r * h..(r + 1) * h],
                    &self.norm,
                    c.rms_eps,
                    1,
                    &mut logits,
                    &opts,
                )?;
            }
            None => {
                let mut fin = vec![0f32; pick.len() * h];
                for (j, &r) in pick.iter().enumerate() {
                    ops::rmsnorm(
                        &hs[r * h..(r + 1) * h],
                        &self.norm,
                        c.rms_eps,
                        &mut fin[j * h..(j + 1) * h],
                    );
                }
                self.lm_head.run(&fin, pick.len(), &mut logits, &opts)?;
            }
        }
        if c.logits_div != 1.0 {
            logits.iter_mut().for_each(|v| *v /= c.logits_div);
        }
        lap(&mut tm.head, &mut t);
        if profiling() {
            eprintln!(
                "brahma-engine: {n} rows in {} items, {:.2} ms, attention on the GPU in {} layers: {tm:?}",
                items.len(),
                t_all.elapsed().as_secs_f64() * 1e3,
                self.gpu_attn.layers.load(Relaxed)
            );
        }
        Ok(Out {
            logits,
            rows: pick.len(),
            routes,
            times: tm,
            probe: probes,
        })
    }

    /// Attention of layer l (qkv, norms and rotary, each session's cache, output gate, wo): y [n][H].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_mixer(
        &self,
        l: usize,
        a: &Attn,
        items: &mut [Item<'_>],
        x0: &[usize],
        xn: &[f32],
        n: usize,
        cos: &[f32],
        sin: &[f32],
        y: &mut [f32],
        threads: usize,
        opts: &Opts,
        tm: &mut Times,
        probe: Option<&mut LayerProbe>,
    ) -> Result<()> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (qd, qw, kvd) = (c.q_dim(), c.q_width(), c.kv_dim());
        let half = self.inv_freq.len();
        let w = qw + 2 * kvd;
        let mut t = std::time::Instant::now();
        let lap = |slot: &mut f64, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            *slot += (now - *t).as_secs_f64();
            *t = now;
        };
        let mut qkv = vec![0f32; n * w];
        let mut att = vec![0f32; n * qd];
        a.qkv.run(xn, n, &mut qkv, opts)?;
        lap(&mut tm.qkv, &mut t);
        par_rows(threads, &mut qkv, w, |r, row| {
            if let Some(b) = &a.bias {
                row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
            if c.attn_gate {
                // per head: head_dim queries then head_dim gate values -> all queries, then all gates
                let tmp = row[..qw].to_vec();
                for hh in 0..c.heads {
                    row[hh * hd..(hh + 1) * hd]
                        .copy_from_slice(&tmp[2 * hh * hd..(2 * hh + 1) * hd]);
                    row[qd + hh * hd..qd + (hh + 1) * hd]
                        .copy_from_slice(&tmp[(2 * hh + 1) * hd..(2 * hh + 2) * hd]);
                }
            }
            let (qg, rest) = row.split_at_mut(qw);
            let (k, v) = rest.split_at_mut(kvd);
            ops::finish_qkv(
                c,
                l,
                &mut qg[..qd],
                k,
                v,
                a.q_norm.as_deref(),
                a.k_norm.as_deref(),
                &cos[r * half..(r + 1) * half],
                &sin[r * half..(r + 1) * half],
            );
        });
        for (i, it) in items.iter_mut().enumerate() {
            for t in 0..it.ids.len() {
                let row = &qkv[(x0[i] + t) * w..(x0[i] + t + 1) * w];
                it.sess.push(l, &row[qw..qw + kvd], &row[qw + kvd..]);
            }
        }
        lap(&mut tm.other, &mut t);
        match &a.index {
            None => self.attention(l, items, x0, &qkv, &mut att, threads, None),
            Some(ix) => self.qsa(
                l, ix, items, x0, xn, n, cos, sin, &qkv, &mut att, threads, opts,
            )?,
        }
        if let Some(p) = probe {
            // each head's message for the last row: its output alone through wo (before the gate)
            let last = &att[(n - 1) * qd..n * qd];
            let mut one = vec![0f32; c.heads * qd];
            for hh in 0..c.heads {
                one[hh * qd + hh * hd..hh * qd + (hh + 1) * hd]
                    .copy_from_slice(&last[hh * hd..(hh + 1) * hd]);
            }
            let mut msg = vec![0f32; c.heads * h];
            a.wo.run(&one, c.heads, &mut msg, opts)?;
            p.heads = msg
                .chunks_exact(h)
                .map(|m| m.iter().map(|v| v * v).sum::<f32>().sqrt())
                .collect();
        }
        if c.attn_gate {
            for r in 0..n {
                let g = &qkv[r * w + qd..r * w + qw];
                for (o, &gv) in att[r * qd..(r + 1) * qd].iter_mut().zip(g) {
                    *o *= ops::sigmoid(gv);
                }
            }
        }
        lap(&mut tm.attn, &mut t);
        a.wo.run(&att, n, y, opts)?;
        if let Some(b) = &a.bo {
            for yr in y.chunks_exact_mut(h) {
                yr.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
        }
        lap(&mut tm.wo, &mut t);
        Ok(())
    }

    /// Gated DeltaNet layer l: projections over every row, then each session's conv and delta rule
    /// from its state (the new state goes to the session's `next` buffers, swapped in when the
    /// whole pass succeeds), the gated norm and the output projection: y [n][H].
    #[allow(clippy::too_many_arguments)]
    fn delta_mixer(
        &self,
        l: usize,
        d: &Delta,
        items: &mut [Item<'_>],
        x0: &[usize],
        xn: &[f32],
        n: usize,
        y: &mut [f32],
        threads: usize,
        opts: &Opts,
        record: bool,
    ) -> Result<()> {
        let c = &self.cfg;
        let (ch, vh, vd) = (c.lin_conv(), c.lin_v_heads, c.lin_v_dim);
        let pw = ch + vh * vd;
        let mut proj = vec![0f32; n * pw];
        linear(&d.in_proj, xn, n, &mut proj, opts)?;
        let mut ab = vec![0f32; n * 2 * vh];
        linear(&d.ab, xn, n, &mut ab, opts)?;
        let mut gb = vec![0f32; n * 2 * vh];
        for r in 0..n {
            delta::gates(
                d,
                vh,
                &ab[r * 2 * vh..(r + 1) * 2 * vh],
                &mut gb[r * 2 * vh..(r + 1) * 2 * vh],
            );
        }
        let mut o = vec![0f32; n * vh * vd];
        let mut z = vec![0f32; n * vh * vd];
        let mut x = Vec::new();
        for (i, it) in items.iter_mut().enumerate() {
            let rows = it.ids.len();
            let r0 = x0[i];
            x.clear();
            for r in r0..r0 + rows {
                x.extend_from_slice(&proj[r * pw..r * pw + ch]);
                z[r * vh * vd..(r + 1) * vh * vd].copy_from_slice(&proj[r * pw + ch..(r + 1) * pw]);
            }
            let st = it.sess.lin[l]
                .as_mut()
                .ok_or_else(|| err(format!("session has no DeltaNet state for layer {l}")))?;
            st.next_conv.resize(st.conv.len(), 0.0);
            st.next_state.resize(st.state.len(), 0.0);
            delta::run(
                c,
                d,
                rows,
                &x,
                &gb[r0 * 2 * vh..(r0 + rows) * 2 * vh],
                &st.conv,
                &mut st.next_conv,
                &st.state,
                &mut st.next_state,
                &mut o[r0 * vh * vd..(r0 + rows) * vh * vd],
                threads,
            );
            st.rec.clear();
            if record {
                for t in 0..rows {
                    st.rec.extend_from_slice(&x[t * ch..(t + 1) * ch]);
                    st.rec
                        .extend_from_slice(&gb[(r0 + t) * 2 * vh..(r0 + t + 1) * 2 * vh]);
                }
            }
        }
        delta::norm(c, d, &mut o, &z, threads);
        linear(&d.wout, &o, n, y, opts)
    }

    /// Qwen Sparse Attention (qwen4_exp) of layer l: the indexer's queries and keys (its keys kept in
    /// the sessions), then flash attention for the rows that still see every key and the indexer's
    /// choice of keys for the rest.
    #[allow(clippy::too_many_arguments)]
    fn qsa(
        &self,
        l: usize,
        ix: &qwen4::Indexer,
        items: &mut [Item<'_>],
        x0: &[usize],
        xn: &[f32],
        n: usize,
        cos: &[f32],
        sin: &[f32],
        qkv: &[f32],
        att: &mut [f32],
        threads: usize,
        opts: &Opts,
    ) -> Result<()> {
        let c = &self.cfg;
        let q = c.qwen4.as_ref().expect("qwen4");
        let (ih, d) = (q.idx_heads, q.idx_dim);
        let mut iq = vec![0f32; n * ih * d];
        let mut ik = vec![0f32; n * d];
        ix.project(c, xn, n, cos, sin, &mut iq, &mut ik, opts)?;
        let until = q.dense_until();
        let mut dense = Vec::with_capacity(items.len());
        for (i, it) in items.iter_mut().enumerate() {
            let (p0, rows) = (it.sess.len, it.ids.len());
            let sess = &mut *it.sess;
            let mpos = &sess.mpos;
            let st = sess.idx[l]
                .as_mut()
                .ok_or_else(|| err(format!("session has no indexer keys for layer {l}")))?;
            st.keys
                .extend_from_slice(&ik[x0[i] * d..(x0[i] + rows) * d]);
            let nd = (until + 1).saturating_sub(p0).min(rows);
            if nd < rows {
                ix.make_blocks(
                    c,
                    &self.inv_freq,
                    self.rope_scale,
                    mpos,
                    st,
                    (p0 + rows) / q.idx_ratio,
                );
            }
            dense.push(nd);
        }
        self.attention(l, items, x0, qkv, att, threads, Some(&dense));
        let seqs: Vec<qwen4::SparseSeq<'_>> = items
            .iter()
            .zip(x0)
            .zip(&dense)
            .filter(|((it, _), &nd)| nd < it.ids.len())
            .map(|((it, &x0), &nd)| qwen4::SparseSeq {
                sess: &*it.sess,
                rows: (nd..it.ids.len())
                    .map(|t| (x0 + t, it.sess.len + t))
                    .collect(),
            })
            .collect();
        if !seqs.is_empty() {
            let w = c.q_width() + 2 * c.kv_dim();
            qwen4::sparse_rows(c, l, &seqs, qkv, w, &iq, att, threads);
        }
        Ok(())
    }

    /// Each row's attention over its session's cache (already holding this call's keys and
    /// values): flash attention, see attn.rs. `rows`: only each item's first rows[i] rows.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        l: usize,
        items: &[Item<'_>],
        x0: &[usize],
        qkv: &[f32],
        att: &mut [f32],
        threads: usize,
        rows: Option<&[usize]>,
    ) {
        let c = &self.cfg;
        let sh = attn::Shape {
            heads: c.heads,
            kv_heads: c.kv_heads,
            head_dim: c.head_dim,
            window: c.window_of(l),
            scale: c.attn_scale,
        };
        let w = c.q_width() + 2 * c.kv_dim();
        let mut seqs: Vec<attn::Seq<'_>> = items
            .iter()
            .zip(x0)
            .enumerate()
            .map(|(i, (it, &x0))| attn::Seq {
                k: it.sess.k(l),
                v: it.sess.v(l),
                p0: it.sess.len,
                rows: rows.map_or(it.ids.len(), |r| r[i]),
                x0,
            })
            .filter(|s| s.rows > 0)
            .collect();
        if let Some(gpu) = &self.gpu_attn.gpu {
            seqs.retain(|s| {
                if !self.gpu_attn.takes(gpu, s) {
                    return true;
                }
                match self.gpu_attn.attend(gpu, &sh, s, qkv, w, att) {
                    Ok(()) => false,
                    Err(e) => {
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| eprintln!("brahma-engine: attention on the CPU: {e}"));
                        true
                    }
                }
            });
        }
        attn::attend(&sh, &seqs, qkv, w, att, threads);
    }

    /// Router, routed experts (here and through `remote`), shared expert: y [n][H]. `hash`: each
    /// row's token id and the layer's expert table [vocab][top_k] (DeepSeek-V4's hash layers).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe(
        &self,
        l: usize,
        m: &crate::model::Moe,
        x: &[f32],
        n: usize,
        hash: Option<(&[u32], &[u32])>,
        y: &mut [f32],
        routes: &mut Vec<u32>,
        remote: Option<&dyn Remote>,
        local: bool,
        opts: &Opts,
        tm: &mut Times,
        probe: Option<&mut LayerProbe>,
        vertices: Option<&dyn Vertices>,
    ) -> Result<()> {
        let mut t = std::time::Instant::now();
        let lap = |slot: &mut f64, t: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            *slot += (now - *t).as_secs_f64();
            *t = now;
        };
        let c = &self.cfg;
        let (h, e) = (c.hidden, c.experts);
        let k = if c.router == crate::config::Router::Dense {
            e
        } else {
            c.top_k
        };
        let mut logits = vec![0f32; n * e];
        if c.router != crate::config::Router::Dense {
            linear(&m.router, x, n, &mut logits, opts)?;
        }
        lap(&mut tm.router, &mut t);
        let mut idx = vec![0u32; n * k];
        let mut gates = vec![0f32; n * k];
        for r in 0..n {
            let (lg, ix, gt) = (
                &mut logits[r * e..(r + 1) * e],
                &mut idx[r * k..(r + 1) * k],
                &mut gates[r * k..(r + 1) * k],
            );
            match hash {
                Some((tokens, table)) => {
                    let id = tokens[r] as usize;
                    ops::route_hash(c, lg, &table[id * k..(id + 1) * k], ix, gt)
                }
                None => ops::route(c, lg, m.bias.as_deref(), ix, gt),
            }
        }
        let mut probe = probe;
        if let Some(p) = probe.as_mut() {
            let r = n - 1;
            p.experts = (0..c.top_k)
                .map(|j| (idx[r * k + j], gates[r * k + j]))
                .collect();
        }
        if k == c.top_k {
            routes.extend_from_slice(&idx);
        } else {
            for r in 0..n {
                routes.extend_from_slice(&idx[r * k..r * k + c.top_k]);
            }
        }
        // rows per expert, in row order
        let mut by: Vec<Vec<u32>> = vec![Vec::new(); e];
        for r in 0..n {
            for j in 0..k {
                by[idx[r * k + j] as usize].push(r as u32);
            }
        }
        // local = false: every routed row goes to `remote` (a traced or private request records each call)
        let held: Vec<Option<Arc<Expert>>> = if local {
            m.experts.read().unwrap_or_else(|p| p.into_inner()).clone()
        } else {
            vec![None; e]
        };
        // each (row, slot)'s expert output when computed elsewhere: outk[(r * k + j) * h ..]
        let slot = |r: u32, ex: u32| -> usize {
            let r = r as usize;
            (0..k)
                .find(|&j| idx[r * k + j] == ex)
                .map(|j| r * k + j)
                .unwrap()
        };
        // Experts computed here read their rows from one buffer laid out expert by expert and
        // write one buffer in the same layout; both are copied on every core (a prompt's rows
        // are tens of MB a layer). (expert, kernel, first row in the buffer, rows): on the CPU
        // kernels, and on the GPU copies of the cache (hot.rs); both run at once.
        let mut local: Vec<LocalRows> = Vec::new();
        let mut gpu: Vec<GpuRows> = Vec::new();
        let mut far: Vec<(u32, u32)> = Vec::new();
        // the buffer's rows: their row in x; and each (row, slot)'s row in the buffer
        let mut src: Vec<u32> = Vec::new();
        let mut at = vec![u32::MAX; n * k];
        {
            let dev = m.hot.dev.read().unwrap_or_else(|p| p.into_inner());
            let mut place = |ex: usize, rows: &[u32], src: &mut Vec<u32>| -> usize {
                let first = src.len();
                for &r in rows {
                    at[slot(r, ex as u32)] = src.len() as u32;
                    src.push(r);
                }
                first
            };
            for (ex, rows) in by.iter().enumerate() {
                if rows.is_empty() {
                    continue;
                }
                m.hot.hits[ex].fetch_add(rows.len() as u64, Relaxed);
                let Some(a) = &held[ex] else {
                    far.extend(rows.iter().map(|&r| (ex as u32, r)));
                    continue;
                };
                // the GPU copies have no SwiGLU clamp
                match dev[ex].as_ref().filter(|_| c.swiglu_limit <= 0.0) {
                    Some(d) => {
                        let first = place(ex, rows, &mut src);
                        gpu.push((d.clone(), first, rows.len()));
                    }
                    None => {
                        let first = place(ex, rows, &mut src);
                        local.push((a.clone(), first, rows.len()));
                    }
                }
            }
        }
        let on_gpu: usize = gpu.iter().map(|g| g.2).sum();
        let here = src.len();
        m.hot.rows.fetch_add(here as u64, Relaxed);
        m.hot.gpu_rows.fetch_add(on_gpu as u64, Relaxed);
        let mut xin = vec![0f32; here * h];
        par_rows(opts.threads, &mut xin, h, |i, row| {
            let r = src[i] as usize;
            row.copy_from_slice(&x[r * h..(r + 1) * h]);
        });
        lap(&mut tm.router, &mut t);
        let mut oall = vec![0f32; here * h];
        {
            // each expert's slice of the output buffer, in buffer order
            let mut spans: Vec<(bool, usize, usize, usize)> = local
                .iter()
                .enumerate()
                .map(|(i, g)| (false, i, g.1, g.2))
                .chain(gpu.iter().enumerate().map(|(i, g)| (true, i, g.1, g.2)))
                .collect();
            spans.sort_by_key(|s| s.2);
            let mut lout: Vec<Option<&mut [f32]>> = (0..local.len()).map(|_| None).collect();
            let mut gout: Vec<Option<&mut [f32]>> = (0..gpu.len()).map(|_| None).collect();
            let mut rest: &mut [f32] = &mut oall;
            for (on_gpu, i, _, m) in spans {
                let (o, r) = std::mem::take(&mut rest).split_at_mut(m * h);
                rest = r;
                if on_gpu {
                    gout[i] = Some(o);
                } else {
                    lout[i] = Some(o);
                }
            }
            let mut jobs: Vec<Job> = local
                .iter()
                .zip(lout)
                .map(|((a, first, m), o)| Job {
                    expert: a,
                    x: &xin[first * h..(first + m) * h],
                    m: *m,
                    out: o.expect("every expert has its slice"),
                })
                .collect();
            let mut gjobs: Vec<FfnJob> = gpu
                .iter()
                .zip(gout)
                .map(|((d, first, m), o)| FfnJob {
                    ffn: d,
                    x: &xin[first * h..(first + m) * h],
                    m: *m,
                    out: o.expect("every expert has its slice"),
                })
                .collect();
            let (rc, rg) = std::thread::scope(|sc| {
                let g = (!gjobs.is_empty()).then(|| sc.spawn(|| run_ffns(&mut gjobs)));
                let c = if jobs.is_empty() {
                    Ok(())
                } else {
                    brahma_kernels::run_layer(&mut jobs, opts)
                };
                let g = g.map_or(Ok(()), |g| {
                    g.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
                });
                (c, g)
            });
            rc.map_err(|x| err(format!("layer {l} experts: {x}")))?;
            rg.map_err(|x| err(format!("layer {l} GPU experts: {x}")))?;
        }
        drop(xin);
        let mut outk = if far.is_empty() {
            Vec::new()
        } else {
            vec![0f32; n * k * h]
        };
        lap(&mut tm.experts, &mut t);
        // The shared expert needs only `x`: while the remote experts are on their way (a request
        // to an expert server, here or on another machine), compute it on a second thread instead
        // of after the answer. Only for passes of many rows: for a decode step, starting a thread
        // costs about what it saves. BRAHMA_OVERLAP_SHARED=0 keeps the old order, to measure it.
        let early = n >= 16
            && !far.is_empty()
            && vertices.is_none()
            && m.shared.is_some()
            && overlap_shared();
        let mut shared_out: Option<Result<Vec<f32>>> = None;
        std::thread::scope(|sc| -> Result<()> {
            let pending = early.then(|| {
                let b = m.shared.as_ref().expect("checked above");
                sc.spawn(move || -> Result<Vec<f32>> {
                    let mut s = vec![0f32; n * h];
                    b.run(x, n, &mut s, opts)?;
                    Ok(s)
                })
            });
            if !far.is_empty() {
                let rem = remote.ok_or_else(|| {
                    err(format!(
                        "layer {l}: {} expert rows held elsewhere and no remote executor",
                        far.len()
                    ))
                })?;
                // a prompt's rows are tens of MB a layer: copied in and out on every core
                let mut xin = vec![0f32; far.len() * h];
                par_rows(opts.threads, &mut xin, h, |i, row| {
                    let r = far[i].1 as usize;
                    row.copy_from_slice(&x[r * h..(r + 1) * h]);
                });
                let mut o = vec![0f32; far.len() * h];
                rem.run(l, &far, &xin, &mut o)
                    .map_err(|x| err(format!("layer {l} remote experts: {x}")))?;
                // each (row, slot)'s place in `o`
                let mut from = vec![u32::MAX; n * k];
                for (i, &(ex, r)) in far.iter().enumerate() {
                    from[slot(r, ex)] = i as u32;
                }
                par_rows(opts.threads, &mut outk, h, |s, row| {
                    let i = from[s] as usize;
                    if from[s] != u32::MAX {
                        row.copy_from_slice(&o[i * h..(i + 1) * h]);
                    }
                });
            }
            if let Some(p) = pending {
                shared_out = Some(p.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
            }
            Ok(())
        })?;
        lap(&mut tm.remote, &mut t);
        par_rows(opts.threads, &mut y[..n * h], h, |r, yr| {
            yr.iter_mut().for_each(|v| *v = 0.0);
            for j in 0..k {
                let g = gates[r * k + j];
                let o = match at[r * k + j] {
                    u32::MAX => &outk[(r * k + j) * h..(r * k + j + 1) * h],
                    i => &oall[i as usize * h..(i as usize + 1) * h],
                };
                for (a, b) in yr.iter_mut().zip(o) {
                    *a += g * b;
                }
            }
        });
        if let Some(b) = &m.shared {
            let s = match shared_out {
                Some(s) => s?,
                None => {
                    let mut s = vec![0f32; n * h];
                    match vertices {
                        Some(v) => v
                            .ffn(l, true, x, n, &mut s)
                            .map_err(|e| err(format!("layer {l} shared expert: {e}")))?,
                        None => b.run(x, n, &mut s, opts)?,
                    }
                    s
                }
            };
            for r in 0..n {
                let g = m.shared_gate.as_ref().map(|w| {
                    let d = ops::dot(&x[r * h..(r + 1) * h], w);
                    ops::sigmoid(d)
                });
                let yr = &mut y[r * h..(r + 1) * h];
                for (a, b) in yr.iter_mut().zip(&s[r * h..(r + 1) * h]) {
                    *a += g.map_or(*b, |g| g * b);
                }
                if r == n - 1 {
                    if let Some(p) = probe.as_mut() {
                        p.shared = b.act(&x[r * h..(r + 1) * h], opts)?;
                        p.shared_gate = g;
                    }
                }
            }
        }
        lap(&mut tm.shared, &mut t);
        Ok(())
    }
}

fn overlap_shared() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BRAHMA_OVERLAP_SHARED").map_or(true, |v| v != "0"))
}

fn linear(
    w: &brahma_kernels::Matrix,
    x: &[f32],
    m: usize,
    out: &mut [f32],
    opts: &Opts,
) -> Result<()> {
    brahma_kernels::linear(w, x, m, out, opts).map_err(|e| err(e.to_string()))
}

/// Each session's model variant (edit.rs) applied to its rows of `y`, what layer `l` is about to
/// write to the residual stream.
fn edited(l: usize, write: Write, items: &[Item<'_>], x0: &[usize], y: &mut [f32], h: usize) {
    for (it, &r0) in items.iter().zip(x0) {
        if let Some(e) = &it.sess.edit {
            e.apply(l, write, &mut y[r0 * h..(r0 + it.ids.len()) * h], h);
        }
    }
}

/// `f(r, row)` for every row `r` of `buf` (`w` floats a row), the rows split into one block per
/// thread of the pool. A pass of few rows (a decode step) stays on the calling thread: per-row
/// work there is too small to hand out.
fn par_rows<F>(threads: usize, buf: &mut [f32], w: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync + Send,
{
    let n = buf.len().checked_div(w).unwrap_or(0);
    let blocks = threads.min(n / 16).max(1);
    if blocks == 1 {
        buf.chunks_mut(w.max(1))
            .enumerate()
            .for_each(|(r, row)| f(r, row));
        return;
    }
    let per = n.div_ceil(blocks);
    let parts: Vec<std::sync::Mutex<&mut [f32]>> =
        buf.chunks_mut(per * w).map(std::sync::Mutex::new).collect();
    brahma_kernels::pool::for_each(threads, parts.len(), |b| {
        let mut part = parts[b].lock().unwrap_or_else(|p| p.into_inner());
        for (i, row) in part.chunks_mut(w).enumerate() {
            f(b * per + i, row);
        }
    });
}
