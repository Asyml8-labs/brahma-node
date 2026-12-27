// SPDX-License-Identifier: AGPL-3.0-only
//! Qwen4's multi-token prediction (MTP) head: a small part of the model itself, trained with it, that
//! guesses the tokens after the next one. Speculation checks its guesses as it checks prompt lookup's
//! (gen.rs), so they change how fast a reply comes and never its text.
//!
//! The head is one decoder layer (sparse attention, routed and shared experts, both under the gated
//! residual) with a final mixer of its own; the token embedding, the LM head and the rotary table are
//! the model's. Its row p pairs what the model's layers left at position p (the residual copies before
//! the final mixer, [hc * H]) with the embedding of the token at p + 1, and its logits guess the token
//! at p + 2. For a further guess, its own residual and the guess just made take their places.
//!
//! The head's experts are always held here: a guess that had to cross the network would cost about
//! what it saves.
//!
//! A session keeps the head's cache for the rows computed so far and the model's residuals of the
//! positions after them (`Mtp`). Rows are computed when a guess is wanted, together, so reading a
//! prompt does not wait for the head.
//!
//! In a model folder the head is one optional file, `mtp.safetensors` (`FILE`): a folder without it
//! runs without the head.

use std::time::Instant;

use brahma_kernels::Opts;

use crate::config::Config;
use crate::forward::{profiling, Item, Times};
use crate::kv::KvType;
use crate::model::{Ffn, Layer, Lin, Mixer, Model};
use crate::ops;
use crate::qwen4::{self, Hc, IdxState};
use crate::sample;
use crate::session::Session;
use crate::{err, Result};

pub const FILE: &str = "mtp.safetensors";
pub const FORMAT: &str = "brahma-mtp-v1";

/// Most rows of the head's one pass while it catches up with a session.
const CHUNK: usize = 512;
/// Residuals kept for positions the head has not computed, past which a session is caught up or
/// leaves the head (32 KB each for Qwen4-35B-A3B).
pub const LAG: usize = 256;

pub struct Head {
    /// the norms of the token embedding [H] and of the residual copies [hc * H] (shift added)
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    /// [H][H] each: the normed embedding, and every normed copy
    pub fe: Lin,
    pub fh: Lin,
    pub layer: Layer,
    pub mix: Hc,
}

/// A session's part of the head.
#[derive(Clone)]
pub struct Mtp {
    /// the head's keys, values and indexer keys: row p is the pair (position p, token p + 1)
    sess: Session,
    /// the model's residuals [rows][hc * H] of the positions after the head's rows
    pend: Vec<f32>,
    /// hc * H
    rw: usize,
}

impl Mtp {
    pub fn new(c: &Config, ty: KvType) -> Mtp {
        let mut sess = Session::new(1, c.kv_dim(), c.head_dim, ty);
        if let Some(q) = &c.qwen4 {
            sess.idx[0] = Some(IdxState::new(q.idx_dim, q.idx_ratio));
        }
        Mtp {
            sess,
            pend: Vec::new(),
            rw: c.resid(),
        }
    }

    /// The head's rows computed so far.
    pub fn rows(&self) -> usize {
        self.sess.len
    }

    /// Positions of the model the head has not computed.
    pub fn behind(&self) -> usize {
        self.pend.len() / self.rw
    }

    /// The model's residuals of its next positions.
    pub(crate) fn push(&mut self, hs: &[f32]) {
        self.pend.extend_from_slice(hs);
    }

    /// The model's session goes back to n positions. False when the head can't follow: its last row
    /// holds the token at position `rows()`, which must stay.
    pub(crate) fn truncate(&mut self, n: usize) -> bool {
        if n <= self.sess.len {
            return false;
        }
        self.pend.truncate((n - self.sess.len) * self.rw);
        true
    }

    pub fn nbytes(&self) -> usize {
        self.sess.nbytes() + self.pend.len() * 4
    }
}

impl Head {
    pub fn nbytes(&self) -> usize {
        let hc = |x: &Hc| x.down.nbytes() + x.up.nbytes();
        let mut n = self.fe.nbytes() + self.fh.nbytes() + hc(&self.mix);
        n += self.layer.hca.as_ref().map_or(0, hc) + self.layer.hcm.as_ref().map_or(0, hc);
        if let Mixer::Attn(a) = &self.layer.mixer {
            n += a.qkv.nbytes() + a.wo.nbytes();
        }
        if let Ffn::Moe(m) = &self.layer.ffn {
            n += m.router.nbytes() + m.shared.as_ref().map_or(0, |b| b.nbytes());
            let held = m.experts.read().unwrap_or_else(|p| p.into_inner());
            n += held.iter().flatten().map(|e| e.nbytes()).sum::<usize>();
        }
        n
    }
}

impl Model {
    /// Gives a session at position 0 the head's part, when the model has the head.
    pub fn mtp_start(&self, s: &mut Session, kv: KvType) {
        s.mtp = self
            .mtp
            .is_some()
            .then(|| Box::new(Mtp::new(&self.cfg, kv)));
    }

    /// The head's next rows: residuals `hs` [n][hc * H] and the token that follows each. Returns the
    /// head's own residuals [n][hc * H] and advances its session.
    fn mtp_rows(
        &self,
        head: &Head,
        s: &mut Session,
        hs: &[f32],
        next: &[u32],
        opts: &Opts,
        tm: &mut Times,
    ) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (h, rw, n) = (c.hidden, c.resid(), next.len());
        let hc = rw / h;
        let mut xn = vec![0f32; n * h];
        for (&id, x) in next.iter().zip(xn.chunks_exact_mut(h)) {
            let e = self
                .embed
                .get(id as usize * h..(id as usize + 1) * h)
                .ok_or_else(|| err(format!("token {id} outside the vocabulary of {}", c.vocab)))?;
            ops::rmsnorm(e, &head.enorm, c.rms_eps, x);
        }
        let mut emb = vec![0f32; n * h];
        head.fe.run(&xn, n, &mut emb, opts)?;
        // one norm over all the copies of a row, then the same projection for each copy
        let mut hn = vec![0f32; n * rw];
        for (x, o) in hs.chunks_exact(rw).zip(hn.chunks_exact_mut(rw)) {
            ops::rmsnorm(x, &head.hnorm, c.rms_eps, o);
        }
        let mut x = vec![0f32; n * rw];
        head.fh.run(&hn, n * hc, &mut x, opts)?;
        for (row, e) in x.chunks_exact_mut(rw).zip(emb.chunks_exact(h)) {
            for copy in row.chunks_exact_mut(h) {
                copy.iter_mut().zip(e).for_each(|(a, b)| *a += b);
            }
        }
        // row p sits at the rotary position of its token, p + 1
        let half = self.inv_freq.len();
        let (mut cos, mut sin) = (vec![0f32; n * half], vec![0f32; n * half]);
        for r in 0..n {
            let p = [s.len + r + 1; 3];
            s.push_pos(s.len + r, p);
            ops::rope_angles3(
                c,
                &self.inv_freq,
                self.rope_scale,
                p,
                &mut cos[r * half..(r + 1) * half],
                &mut sin[r * half..(r + 1) * half],
            );
        }
        let (Some(ga), Some(gm), Mixer::Attn(attn), Ffn::Moe(moe)) = (
            &head.layer.hca,
            &head.layer.hcm,
            &head.layer.mixer,
            &head.layer.ffn,
        ) else {
            return Err(err(
                "the MTP head is not a gated attention and expert layer",
            ));
        };
        let mut y = vec![0f32; n * h];
        let mut inj = vec![0f32; n * hc];
        ga.read(c, &x, n, &mut xn, &mut inj, opts)?;
        self.attn_mixer(
            0,
            attn,
            &mut [Item {
                sess: &mut *s,
                ids: next,
                images: &[],
            }],
            &[0],
            &xn,
            n,
            &cos,
            &sin,
            &mut y,
            opts.threads,
            opts,
            tm,
            None,
        )?;
        qwen4::write(&mut x, &y, &inj, h, hc, opts.threads);
        gm.read(c, &x, n, &mut xn, &mut inj, opts)?;
        self.moe(
            0,
            moe,
            &xn,
            n,
            None,
            &mut y,
            &mut Vec::new(),
            None,
            true,
            opts,
            tm,
            None,
            None,
        )?;
        qwen4::write(&mut x, &y, &inj, h, hc, opts.threads);
        s.len += n;
        Ok(x)
    }

    /// Computes the head's rows for the positions it is behind: `next` is the token after each of
    /// them. Returns the last row's residual (None: it was not behind).
    fn mtp_catch_up(
        &self,
        head: &Head,
        m: &mut Mtp,
        next: &[u32],
        opts: &Opts,
        tm: &mut Times,
    ) -> Result<Option<Vec<f32>>> {
        let rw = m.rw;
        let pend = std::mem::take(&mut m.pend);
        if pend.len() != next.len() * rw {
            return Err(err(format!(
                "the MTP head is {} positions behind, not {}",
                pend.len() / rw,
                next.len()
            )));
        }
        let mut last = None;
        for (hs, ids) in pend.chunks(CHUNK * rw).zip(next.chunks(CHUNK)) {
            let x = self.mtp_rows(head, &mut m.sess, hs, ids, opts, tm)?;
            last = Some(x[x.len() - rw..].to_vec());
        }
        Ok(last)
    }

    /// The head's guesses for the k tokens after `next`'s last one: the tokens after each position
    /// the head is behind, the last of them the token the model reads next. Empty for a session
    /// without the head. On an error the session goes on without it.
    pub fn mtp_draft(
        &self,
        s: &mut Session,
        next: &[u32],
        k: usize,
        threads: usize,
    ) -> Result<Vec<u32>> {
        let (Some(head), Some(mut m)) = (&self.mtp, s.mtp.take()) else {
            return Ok(Vec::new());
        };
        let c = &self.cfg;
        let opts = Opts {
            gemm: next.len() >= 4,
            ..Opts::threads(threads.max(1))
        };
        let (t0, mut tm) = (Instant::now(), Times::default());
        let Some(mut x) = self.mtp_catch_up(head, &mut m, next, &opts, &mut tm)? else {
            return Err(err("the MTP head has no position to guess from"));
        };
        let opts = Opts {
            gemm: false,
            ..opts
        };
        let sure = m.sess.len;
        let mut out: Vec<u32> = Vec::with_capacity(k);
        let mut fin = vec![0f32; c.hidden];
        let mut logits = vec![0f32; if k > 0 { c.vocab } else { 0 }];
        while out.len() < k {
            if let Some(&t) = out.last() {
                x = self.mtp_rows(head, &mut m.sess, &x, &[t], &opts, &mut tm)?;
            }
            let t = Instant::now();
            head.mix.read(c, &x, 1, &mut fin, &mut [], &opts)?;
            self.lm_head.run(&fin, 1, &mut logits, &opts)?;
            out.push(sample::argmax(&logits));
            tm.head += t.elapsed().as_secs_f64();
        }
        if profiling() {
            eprintln!(
                "brahma-engine: MTP head {} rows behind, {k} guesses, {:.2} ms: {tm:?}",
                next.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        m.sess.truncate_kv(sure);
        s.mtp = Some(m);
        Ok(out)
    }
}
