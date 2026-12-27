// SPDX-License-Identifier: AGPL-3.0-only
//! One chat's state: per attention layer its keys and values [pos][kv_heads][head_dim] back to back,
//! stored as the session's KvType (fp32 as f32, the others as bytes: each head's row its own
//! blocks); per Gated DeltaNet layer its last conv_kernel - 1 conv inputs [channels][K-1] and its
//! recurrent state [v_heads][k_dim][v_dim], which hold the whole history in a fixed size. A qwen4_exp
//! session also keeps each attention layer's indexer keys and each PLE layer's n-gram context and
//! conv inputs (qwen4.rs).

use crate::config::Config;
use crate::edit::Edit;
use crate::kv::KvType;
use crate::qwen4::{IdxState, PleState};
use std::sync::Arc;

#[derive(Clone)]
enum Store {
    F32(Vec<f32>),
    Packed(Vec<u8>),
}

impl Store {
    fn is_empty(&self) -> bool {
        match self {
            Store::F32(b) => b.is_empty(),
            Store::Packed(b) => b.is_empty(),
        }
    }
}

/// One layer's keys or values, as the attention reads them.
#[derive(Clone, Copy)]
pub enum Kv<'a> {
    F32(&'a [f32]),
    Packed(KvType, &'a [u8]),
}

fn view(ty: KvType, s: &Store) -> Kv<'_> {
    match s {
        Store::F32(b) => Kv::F32(b),
        Store::Packed(b) => Kv::Packed(ty, b),
    }
}

/// A DeltaNet layer's state. A pass writes the new state into `next` and swaps it in only when
/// the whole pass succeeded, so a failed pass leaves the session as it was. The state before the
/// last pass stays in `next` (its buffers are reused by the following pass); when that pass kept
/// its inputs (`rec`), truncate() rewinds into it by replaying the kept positions from there.
#[derive(Clone, Default)]
pub struct Lin {
    pub conv: Vec<f32>,
    pub state: Vec<f32>,
    pub(crate) next_conv: Vec<f32>,
    pub(crate) next_state: Vec<f32>,
    /// the last pass's conv inputs and gates per position: [rows][channels + 2 * v_heads]
    pub(crate) rec: Vec<f32>,
}

/// The same loaded variant (or both none).
fn same_edit(a: &Option<Arc<Edit>>, b: &Option<Arc<Edit>>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    }
}

#[derive(Clone)]
pub struct Session {
    k: Vec<Store>,
    v: Vec<Store>,
    kvd: usize,
    ty: KvType,
    /// bytes per position per layer, for keys or for values
    row: usize,
    pub(crate) lin: Vec<Option<Lin>>,
    /// the length before the last pass, when that pass kept its DeltaNet inputs (`Lin::rec`)
    pub(crate) rec_base: Option<usize>,
    /// qwen4_exp: per attention layer its indexer keys, per PLE layer its state (None elsewhere)
    pub(crate) idx: Vec<Option<IdxState>>,
    pub(crate) ple: Vec<Option<PleState>>,
    /// M-RoPE (a prompt with images): per position its rotary position (t, h, w) and the largest
    /// rotary position so far; empty while every position's rotary position is its index
    pub(crate) mpos: Vec<[u32; 4]>,
    /// DeepSeek-V4: per layer its window, compressors and compressed entries (dsv4.rs); its keys
    /// live there, not in `k` and `v`
    pub(crate) v4: Option<Box<crate::dsv4::State>>,
    /// Qwen4's multi-token prediction head: its cache and the positions it has not computed (mtp.rs).
    /// None: this session makes no guesses with it
    pub(crate) mtp: Option<Box<crate::mtp::Mtp>>,
    /// the model variant this session runs (edit.rs); None: the stock model
    pub(crate) edit: Option<Arc<Edit>>,
    /// positions held (every layer holds the same number between calls)
    pub len: usize,
}

impl Session {
    /// A session holding keys and values as `ty` (the block formats fall back to fp16 when a head
    /// isn't whole blocks: see kv_type).
    pub fn new(layers: usize, kv_dim: usize, head_dim: usize, ty: KvType) -> Session {
        Session::hybrid(&vec![false; layers], kv_dim, head_dim, ty, 0, 0)
    }

    /// `linear[l]`: layer l is a DeltaNet layer whose state is `conv` and `state` floats (zeros).
    pub fn hybrid(
        linear: &[bool],
        kv_dim: usize,
        head_dim: usize,
        ty: KvType,
        conv: usize,
        state: usize,
    ) -> Session {
        let ty = ty.for_head_dim(head_dim);
        let store = || {
            (0..linear.len())
                .map(|_| match ty {
                    KvType::F32 => Store::F32(Vec::new()),
                    _ => Store::Packed(Vec::new()),
                })
                .collect()
        };
        let lin = linear
            .iter()
            .map(|&x| {
                x.then(|| Lin {
                    conv: vec![0.0; conv],
                    state: vec![0.0; state],
                    ..Default::default()
                })
            })
            .collect();
        Session {
            k: store(),
            v: store(),
            kvd: kv_dim,
            ty,
            row: ty.bytes(kv_dim),
            lin,
            rec_base: None,
            idx: vec![None; linear.len()],
            ple: vec![None; linear.len()],
            mpos: Vec::new(),
            v4: None,
            mtp: None,
            edit: None,
            len: 0,
        }
    }

    /// A new session for a model: hybrid DeltaNet states and, for qwen4_exp, its indexer and PLE
    /// states.
    pub fn for_model(c: &Config, ty: KvType) -> Session {
        let mut s = Session::hybrid(
            &c.linear,
            c.kv_dim(),
            c.head_dim,
            ty,
            c.lin_conv() * c.conv_kernel.saturating_sub(1),
            c.lin_state(),
        );
        if let Some(q) = &c.qwen4 {
            for l in 0..c.layers {
                if !c.linear[l] {
                    s.idx[l] = Some(IdxState::new(q.idx_dim, q.idx_ratio));
                }
            }
            for &l in &q.ple_layers {
                s.ple[l] = Some(PleState::new(q, c.resid()));
            }
        }
        if let Some(d) = &c.dsv4 {
            s.v4 = Some(Box::new(crate::dsv4::State::new(d)));
        }
        s
    }

    /// The bytes each position adds to a session of this model: its attention layers' keys and
    /// values as `ty` and, for qwen4_exp, their indexer keys and block keys. 0 for DeepSeek-V4,
    /// whose cache doesn't grow by a fixed amount.
    pub fn token_bytes(c: &Config, ty: KvType) -> usize {
        if c.dsv4.is_some() {
            return 0;
        }
        let kv = 2 * ty.for_head_dim(c.head_dim).bytes(c.kv_dim());
        let idx = c
            .qwen4
            .as_ref()
            .map_or(0, |q| 4 * q.idx_dim + (4 * q.idx_dim).div_ceil(q.idx_ratio));
        c.linear.iter().filter(|&&x| !x).count() * (kv + idx)
    }

    /// A DeepSeek-V4 session (its cache is dsv4.rs's: no per-position keys and values to export).
    pub fn is_v4(&self) -> bool {
        self.v4.is_some()
    }

    /// Runs this session as the variant `edit` (None: the stock model). Only before its first
    /// token: positions computed under another edit would not be the variant's.
    pub fn set_edit(&mut self, edit: Option<Arc<Edit>>) -> crate::Result<()> {
        if self.len > 0 && !same_edit(&self.edit, &edit) {
            return Err(crate::err(
                "a session with tokens can't change its model variant",
            ));
        }
        self.edit = edit;
        Ok(())
    }

    /// Whether this session runs the variant `edit`.
    pub fn runs(&self, edit: &Option<Arc<Edit>>) -> bool {
        same_edit(&self.edit, edit)
    }

    pub fn kv_type(&self) -> KvType {
        self.ty
    }

    pub(crate) fn push(&mut self, l: usize, k: &[f32], v: &[f32]) {
        let ty = self.ty;
        for (s, x) in [(&mut self.k[l], k), (&mut self.v[l], v)] {
            match s {
                Store::F32(b) => b.extend_from_slice(x),
                Store::Packed(b) => ty.encode(x, b),
            }
        }
    }

    pub fn k(&self, l: usize) -> Kv<'_> {
        view(self.ty, &self.k[l])
    }

    pub fn v(&self, l: usize) -> Kv<'_> {
        view(self.ty, &self.v[l])
    }

    fn to_f32(&self, s: &Store) -> Vec<f32> {
        match s {
            Store::F32(b) => b.clone(),
            Store::Packed(b) => {
                let mut out = vec![0f32; b.len() / self.row.max(1) * self.kvd];
                for (o, r) in out.chunks_exact_mut(self.kvd).zip(b.chunks_exact(self.row)) {
                    self.ty.decode(r, o);
                }
                out
            }
        }
    }

    /// Layer l's keys as f32 [len][kv_dim] (a prefix cache snapshot; empty for a DeltaNet layer).
    pub fn k_f32(&self, l: usize) -> Vec<f32> {
        self.to_f32(&self.k[l])
    }

    pub fn v_f32(&self, l: usize) -> Vec<f32> {
        self.to_f32(&self.v[l])
    }

    pub fn layers(&self) -> usize {
        self.k.len()
    }

    pub fn kv_dim(&self) -> usize {
        self.kvd
    }

    pub fn is_linear(&self, l: usize) -> bool {
        self.lin[l].is_some()
    }

    pub fn hybrid_state(&self, l: usize) -> Option<&Lin> {
        self.lin[l].as_ref()
    }

    /// Position `pos` of attention layer l: its keys and values [kv_dim] each, as f32.
    pub(crate) fn kv_row(&self, l: usize, pos: usize, k: &mut [f32], v: &mut [f32]) {
        let (kvd, row) = (self.kvd, self.row);
        for (s, out) in [(&self.k[l], k), (&self.v[l], v)] {
            match s {
                Store::F32(b) => out.copy_from_slice(&b[pos * kvd..(pos + 1) * kvd]),
                Store::Packed(b) => self.ty.decode(&b[pos * row..(pos + 1) * row], out),
            }
        }
    }

    /// Position t's rotary position (t, h, w).
    pub fn rope_pos(&self, t: usize) -> [usize; 3] {
        match self.mpos.get(t) {
            Some(p) => [p[0] as usize, p[1] as usize, p[2] as usize],
            None => [t; 3],
        }
    }

    /// The rotary position the next text token takes: one past the largest so far.
    pub fn next_pos(&self) -> usize {
        match self.mpos.last() {
            Some(p) => p[3] as usize + 1,
            None => self.len,
        }
    }

    /// Records position t's rotary position (positions t-1 and before are recorded), switching to
    /// per-position records on the first one that isn't its index.
    pub(crate) fn push_pos(&mut self, t: usize, p: [usize; 3]) {
        if self.mpos.is_empty() {
            if p == [t; 3] {
                return;
            }
            self.mpos = (0..t as u32).map(|i| [i, i, i, i]).collect();
        }
        debug_assert_eq!(self.mpos.len(), t);
        let top = self.mpos.last().map_or(0, |q| q[3]);
        let m = p.iter().copied().max().unwrap_or(0) as u32;
        self.mpos
            .push([p[0] as u32, p[1] as u32, p[2] as u32, top.max(m)]);
    }

    /// A copy of the first n positions, without ever copying the rest.
    pub(crate) fn head(&self, n: usize) -> Session {
        let cut = |x: &[Store]| {
            x.iter()
                .map(|s| match s {
                    Store::F32(b) => Store::F32(b[..b.len().min(n * self.kvd)].to_vec()),
                    Store::Packed(b) => Store::Packed(b[..b.len().min(n * self.row)].to_vec()),
                })
                .collect()
        };
        let mut s = Session {
            k: cut(&self.k),
            v: cut(&self.v),
            kvd: self.kvd,
            ty: self.ty,
            row: self.row,
            lin: self.lin.clone(),
            rec_base: self.rec_base,
            idx: self.idx.clone(),
            ple: self.ple.clone(),
            mpos: self.mpos.clone(),
            v4: self.v4.clone(),
            mtp: self.mtp.clone(),
            edit: self.edit.clone(),
            len: self.len,
        };
        s.truncate_kv(n);
        s
    }

    /// Keeps the first n positions of every attention layer's keys and values. The DeltaNet
    /// states are rewound by Model::truncate, which has the weights a replay needs.
    pub(crate) fn truncate_kv(&mut self, n: usize) {
        let n = n.min(self.len);
        if n < self.len && self.mtp.as_mut().is_some_and(|m| !m.truncate(n)) {
            self.mtp = None;
        }
        let (kvd, row) = (self.kvd, self.row);
        for st in self.idx.iter_mut().flatten() {
            st.truncate(n);
        }
        self.mpos.truncate(n);
        for (l, (k, v)) in self.k.iter_mut().zip(self.v.iter_mut()).enumerate() {
            if self.lin[l].is_some() {
                continue;
            }
            for s in [k, v] {
                match s {
                    Store::F32(b) => b.truncate(n * kvd),
                    Store::Packed(b) => b.truncate(n * row),
                }
            }
        }
        self.len = n;
    }

    /// Keeps the first n positions (speculation rejects the rest). Only for a model without
    /// DeltaNet layers; Model::truncate handles both.
    pub fn truncate(&mut self, n: usize) {
        debug_assert!(self.lin.iter().all(Option::is_none));
        self.truncate_kv(n);
    }

    /// Replaces the cache with `len` positions: f32 keys and values per attention layer (empty
    /// for a DeltaNet layer), stored as this session's type, and, per DeltaNet layer, its conv
    /// inputs and recurrent state at `len` (None for an attention layer). A prefix cache seed.
    pub fn load(
        &mut self,
        k: Vec<Vec<f32>>,
        v: Vec<Vec<f32>>,
        lin: Vec<Option<(Vec<f32>, Vec<f32>)>>,
        len: usize,
    ) -> Result<(), String> {
        let layers = self.k.len();
        if self.idx.iter().any(Option::is_some) || self.ple.iter().any(Option::is_some) {
            return Err(
                "a qwen4_exp session's indexer keys and n-gram state can't be loaded".into(),
            );
        }
        if self.v4.is_some() {
            return Err("a DeepSeek-V4 session's window and compressed entries can't be loaded from keys and values (snapshot it instead)".into());
        }
        if k.len() != layers || v.len() != layers || lin.len() != layers {
            return Err(format!(
                "{} layers of keys, {} of states for a {layers}-layer model",
                k.len(),
                lin.len()
            ));
        }
        for l in 0..layers {
            let want = if self.lin[l].is_some() {
                0
            } else {
                len * self.kvd
            };
            if k[l].len() != want || v[l].len() != want {
                return Err(format!(
                    "layer {l}: keys or values not {} positions of {}",
                    want / self.kvd.max(1),
                    self.kvd
                ));
            }
            match (&self.lin[l], &lin[l]) {
                (Some(s), Some((c, st)))
                    if c.len() == s.conv.len() && st.len() == s.state.len() => {}
                (None, None) => {}
                _ => {
                    return Err(format!(
                        "layer {l}: a DeltaNet state of the wrong shape or kind"
                    ))
                }
            }
        }
        let ty = self.ty;
        let pack = |x: Vec<f32>| match ty {
            KvType::F32 => Store::F32(x),
            _ => {
                let mut b = Vec::with_capacity(ty.bytes(x.len()));
                ty.encode(&x, &mut b);
                Store::Packed(b)
            }
        };
        self.k = k.into_iter().map(pack).collect();
        self.v = v.into_iter().map(pack).collect();
        for (slot, st) in self.lin.iter_mut().zip(lin) {
            if let (Some(s), Some((c, x))) = (slot.as_mut(), st) {
                s.conv = c;
                s.state = x;
                s.rec.clear();
            }
        }
        self.rec_base = None;
        self.mpos.clear();
        self.len = len;
        Ok(())
    }

    /// Moves a session that holds no keys, values or DeltaNet state here to length n (its keys and
    /// values live on vertex owners).
    pub fn skip_to(&mut self, n: usize) -> Result<(), String> {
        if self.v4.is_some()
            || self.lin.iter().any(Option::is_some)
            || self.k.iter().any(|k| !k.is_empty())
        {
            return Err("this session holds its own keys and values".into());
        }
        self.len = n;
        Ok(())
    }

    /// Bytes of keys, values and DeltaNet state held.
    pub fn nbytes(&self) -> usize {
        let kv: usize = self
            .k
            .iter()
            .chain(&self.v)
            .map(|s| match s {
                Store::F32(b) => b.len() * 4,
                Store::Packed(b) => b.len(),
            })
            .sum();
        let lin: usize = self
            .lin
            .iter()
            .flatten()
            .map(|s| {
                (s.conv.len()
                    + s.state.len()
                    + s.next_conv.len()
                    + s.next_state.len()
                    + s.rec.len())
                    * 4
            })
            .sum();
        let q4: usize = self
            .idx
            .iter()
            .flatten()
            .map(|s| (s.keys.len() + s.blocks.len()) * 4)
            .sum::<usize>()
            + self
                .ple
                .iter()
                .flatten()
                .map(|s| (s.conv.len() + s.next_conv.len() + s.rec_x.len()) * 4)
                .sum::<usize>();
        kv + lin
            + q4
            + self.v4.as_ref().map_or(0, |s| s.nbytes())
            + self.mtp.as_ref().map_or(0, |m| m.nbytes())
    }
}
