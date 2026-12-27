// SPDX-License-Identifier: AGPL-3.0-only
//! Flash attention on the CPU: every query row's attention over its session's cache in one pass
//! over the keys, with no score matrix (ggml's flash_attn_ext and FlashAttention's online softmax).
//!
//! Work is split by KV head: the query heads that share a KV head (grouped-query attention) and a
//! block of rows run together, so each tile of keys and values is read once for all of them. Keys
//! come in tiles of `TILE`; per query a running max m, sum l and unnormalised output o are rescaled
//! when a tile raises the max. Tiles group into chunks of `CHUNK` keys, each giving its own
//! (m, l, o), merged in key order at the end. A decode step (a block of one or a few rows) runs its
//! chunks as separate tasks, so a long chat still fills every thread (flash decoding).
//!
//! Tiles and chunks sit at absolute positions (multiples of TILE and CHUNK), and each query only
//! ever sees the keys of its own causal and sliding-window range. So a row's output depends on
//! nothing but its query and its session's keys and values: the same bits whether it runs in a
//! prompt pass, a decode step, a batch of chats or alone, on any number of threads.

use std::cell::RefCell;

use brahma_kernels::pool;

use crate::session::Kv;

/// Keys per tile (one transposed key tile and the matching value rows are shared by a task's queries).
pub const TILE: usize = 64;
/// Keys per chunk (the unit a decode step splits over threads; a multiple of TILE).
pub const CHUNK: usize = 256;
/// Query vectors per task: a block of rows times the query heads of one KV head.
const QUERIES: usize = 128;

/// One session's rows in a pass, with its cache for this layer (already holding those rows' keys
/// and values): [pos][kv_heads][head_dim], fp32 or packed (dequantized a tile at a time).
pub struct Seq<'a> {
    pub k: Kv<'a>,
    pub v: Kv<'a>,
    /// position of the first new row
    pub p0: usize,
    /// new rows
    pub rows: usize,
    /// the first new row's index in the pass
    pub x0: usize,
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// positions attended to, the newest included (0: all)
    pub window: usize,
    pub scale: f32,
}

/// Rows `t0..t1` of seq `s`, the query heads of KV head `kvh`.
#[derive(Clone, Copy)]
struct Group {
    s: usize,
    kvh: usize,
    t0: usize,
    t1: usize,
}

enum Task {
    /// a whole group, every chunk, written straight to the output
    Whole(Group),
    /// one chunk of a group into partial slot `slot`
    Part(Group, usize, usize),
}

/// Attention for every row of every seq: `qkv` [n][w] holds each row's queries first
/// ([heads][head_dim]); writes `out` [n][heads * head_dim].
pub fn attend(
    sh: &Shape,
    seqs: &[Seq<'_>],
    qkv: &[f32],
    w: usize,
    out: &mut [f32],
    threads: usize,
) {
    let (hd, kvh) = (sh.head_dim, sh.kv_heads);
    let rep = sh.heads / kvh;
    let br = QUERIES.div_ceil(rep).max(1);
    let mut groups = Vec::new();
    let mut tasks = Vec::new();
    let mut costs = Vec::new();
    // partial slots: (group index, chunk) and the base offset of each slot's query block
    let mut parts = Vec::new();
    let mut slot_q = 0usize;
    for (si, s) in seqs.iter().enumerate() {
        let mut t0 = 0;
        while t0 < s.rows {
            let t1 = (t0 + br).min(s.rows);
            for h in 0..kvh {
                let g = Group {
                    s: si,
                    kvh: h,
                    t0,
                    t1,
                };
                let (lo, hi) = keys_of(sh, s, t0, t1);
                let (c0, c1) = (lo / CHUNK, hi / CHUNK);
                let nq = (t1 - t0) * rep;
                let gi = groups.len();
                groups.push((g, slot_q));
                if t1 - t0 == s.rows && c1 > c0 {
                    for c in c0..=c1 {
                        tasks.push(Task::Part(g, c, parts.len()));
                        costs.push(nq * CHUNK);
                        parts.push((gi, c, slot_q));
                        slot_q += nq;
                    }
                } else {
                    tasks.push(Task::Whole(g));
                    costs.push(nq * (hi + 1 - lo));
                }
            }
            t0 = t1;
        }
    }
    let mut order: Vec<usize> = (0..tasks.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(costs[i]));

    // partials: m, l per query vector, o per query vector
    let mut pm = vec![0f32; slot_q];
    let mut pl = vec![0f32; slot_q];
    let mut po = vec![0f32; slot_q * hd];
    let (outp, pmp, plp, pop) = (
        SendPtr(out.as_mut_ptr()),
        SendPtr(pm.as_mut_ptr()),
        SendPtr(pl.as_mut_ptr()),
        SendPtr(po.as_mut_ptr()),
    );
    let qd = sh.heads * hd;
    pool::for_each(threads, tasks.len(), |i| {
        SCRATCH.with(|sc| {
            let sc = &mut *sc.borrow_mut();
            match tasks[order[i]] {
                Task::Whole(g) => {
                    let s = &seqs[g.s];
                    let nq = sc.prepare(sh, s, g, qkv, w);
                    let (lo, hi) = keys_of(sh, s, g.t0, g.t1);
                    sc.acc_m[..nq].fill(f32::NEG_INFINITY);
                    sc.acc_l[..nq].fill(0.0);
                    sc.acc_o[..nq * hd].fill(0.0);
                    for c in lo / CHUNK..=hi / CHUNK {
                        sc.chunk(sh, s, g.kvh, nq, c);
                        for q in 0..nq {
                            merge(
                                &mut sc.acc_m[q],
                                &mut sc.acc_l[q],
                                &mut sc.acc_o[q * hd..(q + 1) * hd],
                                sc.m[q],
                                sc.l[q],
                                &sc.o[q * hd..(q + 1) * hd],
                            );
                        }
                    }
                    for q in 0..nq {
                        let (r, hh) = (s.x0 + g.t0 + q / rep, g.kvh * rep + q % rep);
                        // SAFETY: rows t0..t1 of this seq and heads of this KV head belong to this
                        // task alone; `out` outlives the pool call.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(outp.get().add(r * qd + hh * hd), hd)
                        };
                        finish(sc.acc_l[q], &sc.acc_o[q * hd..(q + 1) * hd], dst);
                    }
                }
                Task::Part(g, c, slot) => {
                    let s = &seqs[g.s];
                    let nq = sc.prepare(sh, s, g, qkv, w);
                    sc.chunk(sh, s, g.kvh, nq, c);
                    let base = parts[slot].2;
                    // SAFETY: each slot's range of the partial buffers is this task's alone.
                    unsafe {
                        std::slice::from_raw_parts_mut(pmp.get().add(base), nq)
                            .copy_from_slice(&sc.m[..nq]);
                        std::slice::from_raw_parts_mut(plp.get().add(base), nq)
                            .copy_from_slice(&sc.l[..nq]);
                        std::slice::from_raw_parts_mut(pop.get().add(base * hd), nq * hd)
                            .copy_from_slice(&sc.o[..nq * hd]);
                    }
                }
            }
        })
    });
    if parts.is_empty() {
        return;
    }
    // merge each split group's chunks in key order
    let split: Vec<usize> = {
        let mut v: Vec<usize> = parts.iter().map(|p| p.0).collect();
        v.dedup();
        v
    };
    pool::for_each(threads, split.len(), |i| {
        let gi = split[i];
        let (g, _) = groups[gi];
        let s = &seqs[g.s];
        let nq = (g.t1 - g.t0) * rep;
        let mut acc_o = vec![0f32; hd];
        for q in 0..nq {
            let (mut am, mut al) = (f32::NEG_INFINITY, 0f32);
            acc_o.fill(0.0);
            for p in parts.iter().filter(|p| p.0 == gi) {
                let at = p.2 + q;
                merge(
                    &mut am,
                    &mut al,
                    &mut acc_o,
                    pm[at],
                    pl[at],
                    &po[at * hd..(at + 1) * hd],
                );
            }
            let (r, hh) = (s.x0 + g.t0 + q / rep, g.kvh * rep + q % rep);
            // SAFETY: as above, one task per group.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(outp.get().add(r * qd + hh * hd), hd) };
            finish(al, &acc_o, dst);
        }
    });
}

/// The keys row t of seq s attends to: lo..=hi.
pub(crate) fn range_of(sh: &Shape, s: &Seq<'_>, t: usize) -> (usize, usize) {
    let p = s.p0 + t;
    let lo = if sh.window > 0 && p + 1 > sh.window {
        p + 1 - sh.window
    } else {
        0
    };
    (lo, p)
}

/// The union of rows t0..t1's key ranges.
fn keys_of(sh: &Shape, s: &Seq<'_>, t0: usize, t1: usize) -> (usize, usize) {
    (range_of(sh, s, t0).0, range_of(sh, s, t1 - 1).1)
}

/// Folds one chunk's (m, l, o) into a running (am, al, ao); an empty chunk (l == 0) adds nothing.
fn merge(am: &mut f32, al: &mut f32, ao: &mut [f32], m: f32, l: f32, o: &[f32]) {
    if l == 0.0 {
        return;
    }
    if *al == 0.0 {
        *am = m;
        *al = l;
        ao.copy_from_slice(o);
        return;
    }
    let mn = am.max(m);
    let (a, b) = (expf(*am - mn), expf(m - mn));
    *al = *al * a + l * b;
    for (x, &y) in ao.iter_mut().zip(o) {
        *x = fma(y, b, *x * a);
    }
    *am = mn;
}

fn finish(l: f32, o: &[f32], dst: &mut [f32]) {
    let inv = 1.0 / l;
    for (d, &x) in dst.iter_mut().zip(o) {
        *d = x * inv;
    }
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

#[derive(Default)]
struct Scratch {
    /// the group's query vectors, scaled: [nq][hd]
    q: Vec<f32>,
    /// each query's key range
    rng: Vec<(usize, usize)>,
    /// one key tile transposed: [hd][TILE]
    kt: Vec<f32>,
    /// one tile's values, dequantized (packed caches): [TILE][hd]
    vt: Vec<f32>,
    /// one head's row, dequantized
    row: Vec<f32>,
    /// four queries' scores over a tile
    s: Vec<[f32; TILE]>,
    /// this chunk's running max, sum and output per query
    m: Vec<f32>,
    l: Vec<f32>,
    o: Vec<f32>,
    /// the merged chunks so far (Whole tasks)
    acc_m: Vec<f32>,
    acc_l: Vec<f32>,
    acc_o: Vec<f32>,
}

impl Scratch {
    /// Gathers group g's queries (row-major, then head) and their key ranges; returns their count.
    fn prepare(&mut self, sh: &Shape, s: &Seq<'_>, g: Group, qkv: &[f32], w: usize) -> usize {
        let hd = sh.head_dim;
        let rep = sh.heads / sh.kv_heads;
        let nq = (g.t1 - g.t0) * rep;
        grow(&mut self.q, nq * hd);
        grow(&mut self.m, nq);
        grow(&mut self.l, nq);
        grow(&mut self.o, nq * hd);
        grow(&mut self.acc_m, nq);
        grow(&mut self.acc_l, nq);
        grow(&mut self.acc_o, nq * hd);
        grow(&mut self.kt, hd * TILE);
        grow(&mut self.vt, hd * TILE);
        grow(&mut self.row, hd);
        if self.s.len() < 4 {
            self.s.resize(4, [0.0; TILE]);
        }
        self.rng.clear();
        for t in g.t0..g.t1 {
            let r = s.x0 + t;
            let rg = range_of(sh, s, t);
            for j in 0..rep {
                let hh = g.kvh * rep + j;
                let q = (t - g.t0) * rep + j;
                let src = &qkv[r * w + hh * hd..r * w + (hh + 1) * hd];
                for (d, &x) in self.q[q * hd..(q + 1) * hd].iter_mut().zip(src) {
                    *d = x * sh.scale;
                }
                self.rng.push(rg);
            }
        }
        nq
    }

    /// Chunk c of KV head kvh for the prepared queries: fresh (m, l, o) per query.
    fn chunk(&mut self, sh: &Shape, s: &Seq<'_>, kvh: usize, nq: usize, c: usize) {
        let hd = sh.head_dim;
        let kvd = sh.kv_heads * hd;
        self.m[..nq].fill(f32::NEG_INFINITY);
        self.l[..nq].fill(0.0);
        self.o[..nq * hd].fill(0.0);
        let lo = self.rng[..nq].iter().map(|r| r.0).min().unwrap_or(0);
        let hi = self.rng[..nq].iter().map(|r| r.1).max().unwrap_or(0);
        let a = (c * CHUNK).max(lo / TILE * TILE);
        let b = ((c + 1) * CHUNK).min(hi + 1);
        let mut t0 = a;
        while t0 < b {
            let nk = (b - t0).min(TILE);
            // the tile's keys, transposed; columns past the last key are zero (always masked)
            for j in 0..TILE {
                if j >= nk {
                    for d in 0..hd {
                        self.kt[d * TILE + j] = 0.0;
                    }
                    continue;
                }
                let src: &[f32] = match s.k {
                    Kv::F32(k) => &k[(t0 + j) * kvd + kvh * hd..(t0 + j) * kvd + (kvh + 1) * hd],
                    Kv::Packed(ty, b) => {
                        let (rb, hb) = (ty.bytes(kvd), ty.bytes(hd));
                        let at = (t0 + j) * rb + kvh * hb;
                        ty.decode(&b[at..at + hb], &mut self.row[..hd]);
                        &self.row[..hd]
                    }
                };
                for (d, &x) in src.iter().enumerate() {
                    self.kt[d * TILE + j] = x;
                }
            }
            // the values: read in place (fp32), or the tile's rows dequantized once for every query
            let (v, vj0, vstride): (&[f32], usize, usize) = match s.v {
                Kv::F32(v) => (&v[kvh * hd..], 0, kvd),
                Kv::Packed(ty, b) => {
                    let (rb, hb) = (ty.bytes(kvd), ty.bytes(hd));
                    for j in 0..nk {
                        let at = (t0 + j) * rb + kvh * hb;
                        ty.decode(&b[at..at + hb], &mut self.vt[j * hd..(j + 1) * hd]);
                    }
                    (&self.vt[..nk * hd], t0, hd)
                }
            };
            let mut q = 0;
            while q < nq {
                let n4 = (nq - q).min(4);
                if n4 == 4 {
                    scores4(
                        &self.q[q * hd..(q + 4) * hd],
                        &self.kt,
                        hd,
                        &mut self.s[..4],
                    );
                } else {
                    for i in 0..n4 {
                        scores1(
                            &self.q[(q + i) * hd..(q + i + 1) * hd],
                            &self.kt,
                            hd,
                            &mut self.s[i],
                        );
                    }
                }
                for i in 0..n4 {
                    let qi = q + i;
                    let (rlo, rhi) = self.rng[qi];
                    let ja = rlo.max(t0);
                    let jb = rhi.min(t0 + nk - 1);
                    if ja > jb {
                        continue;
                    }
                    let p = &mut self.s[i][ja - t0..=jb - t0];
                    let mx = p.iter().fold(f32::NEG_INFINITY, |m, &x| m.max(x));
                    let m0 = self.m[qi];
                    let mn = m0.max(mx);
                    let alpha = if m0 == f32::NEG_INFINITY {
                        0.0
                    } else {
                        expf(m0 - mn)
                    };
                    exp_sub(p, mn);
                    let sum = sum8(p);
                    self.l[qi] = self.l[qi] * alpha + sum;
                    let o = &mut self.o[qi * hd..(qi + 1) * hd];
                    if alpha != 1.0 {
                        o.iter_mut().for_each(|x| *x *= alpha);
                    }
                    pv(o, p, v, ja - vj0, vstride);
                    self.m[qi] = mn;
                }
                q += n4;
            }
            t0 += TILE;
        }
    }
}

fn grow(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

/// a * b + c, fused where the target always has FMA (each query's arithmetic is the same however
/// queries are grouped, so either way the bits never depend on batching).
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// Four queries' scores over a key tile: s[i][j] = q_i . k_j, summed over d in order.
fn scores4(q: &[f32], kt: &[f32], hd: usize, s: &mut [[f32; TILE]]) {
    let (q0, q1, q2, q3) = (
        &q[..hd],
        &q[hd..2 * hd],
        &q[2 * hd..3 * hd],
        &q[3 * hd..4 * hd],
    );
    for jb in (0..TILE).step_by(16) {
        let mut acc = [[0f32; 16]; 4];
        for d in 0..hd {
            let k: &[f32; 16] = kt[d * TILE + jb..d * TILE + jb + 16].try_into().unwrap();
            let (a0, a1, a2, a3) = (q0[d], q1[d], q2[d], q3[d]);
            for j in 0..16 {
                acc[0][j] = fma(a0, k[j], acc[0][j]);
                acc[1][j] = fma(a1, k[j], acc[1][j]);
                acc[2][j] = fma(a2, k[j], acc[2][j]);
                acc[3][j] = fma(a3, k[j], acc[3][j]);
            }
        }
        for i in 0..4 {
            s[i][jb..jb + 16].copy_from_slice(&acc[i]);
        }
    }
}

/// One query's scores, the same sums as scores4.
fn scores1(q: &[f32], kt: &[f32], hd: usize, s: &mut [f32; TILE]) {
    for jb in (0..TILE).step_by(16) {
        let mut acc = [0f32; 16];
        for d in 0..hd {
            let k: &[f32; 16] = kt[d * TILE + jb..d * TILE + jb + 16].try_into().unwrap();
            let a = q[d];
            for j in 0..16 {
                acc[j] = fma(a, k[j], acc[j]);
            }
        }
        s[jb..jb + 16].copy_from_slice(&acc);
    }
}

/// o += sum_j p[j] * v_(j0 + j), each element summed over j in order. `v` starts at this KV
/// head's slice of position 0; rows are `stride` apart.
fn pv(o: &mut [f32], p: &[f32], v: &[f32], j0: usize, stride: usize) {
    let hd = o.len();
    let mut d0 = 0;
    while d0 + 32 <= hd {
        let mut acc: [f32; 32] = o[d0..d0 + 32].try_into().unwrap();
        for (j, &pj) in p.iter().enumerate() {
            let off = (j0 + j) * stride + d0;
            let vr: &[f32; 32] = v[off..off + 32].try_into().unwrap();
            for x in 0..32 {
                acc[x] = fma(pj, vr[x], acc[x]);
            }
        }
        o[d0..d0 + 32].copy_from_slice(&acc);
        d0 += 32;
    }
    while d0 + 8 <= hd {
        let mut acc: [f32; 8] = o[d0..d0 + 8].try_into().unwrap();
        for (j, &pj) in p.iter().enumerate() {
            let off = (j0 + j) * stride + d0;
            let vr: &[f32; 8] = v[off..off + 8].try_into().unwrap();
            for x in 0..8 {
                acc[x] = fma(pj, vr[x], acc[x]);
            }
        }
        o[d0..d0 + 8].copy_from_slice(&acc);
        d0 += 8;
    }
    for d in d0..hd {
        let mut a = o[d];
        for (j, &pj) in p.iter().enumerate() {
            a = fma(pj, v[(j0 + j) * stride + d], a);
        }
        o[d] = a;
    }
}

/// A sum in 8 independent lanes, then a fixed reduction (vectorizes, same bits for the same input).
fn sum8(x: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let c = x.chunks_exact(8);
    let r = c.remainder();
    for v in c {
        for i in 0..8 {
            acc[i] += v[i];
        }
    }
    let mut s = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for &v in r {
        s += v;
    }
    s
}

/// x = exp(x - m) in place, for x <= m (vectorizes).
fn exp_sub(x: &mut [f32], m: f32) {
    for v in x.iter_mut() {
        *v = expf(*v - m);
    }
}

/// exp(x) for x <= 0 (Cephes expf: range reduction to [-ln2/2, ln2/2] and a degree-6 polynomial,
/// about 1 ulp), branch-free so loops over it vectorize. exp(x) for x < -87 comes out as exp(-87).
#[inline(always)]
pub(crate) fn expf(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer
    let x = x.clamp(-87.0, 0.0);
    let t = fma(x, LOG2E, MAGIC);
    let n = t - MAGIC;
    let r = fma(n, -C2, fma(n, -C1, x));
    let mut y = 1.987_569_1e-4;
    y = fma(y, r, 1.398_199_9e-3);
    y = fma(y, r, 8.333_452e-3);
    y = fma(y, r, 4.166_579_6e-2);
    y = fma(y, r, 1.666_666_5e-1);
    y = fma(y, r, 0.5);
    y = fma(y, r * r, r + 1.0);
    // 2^n from n's bits in t (the low mantissa bits hold n + 0x400000 as an integer)
    let e = (t.to_bits() as i32 - 0x4B40_0000 + 127) << 23;
    y * f32::from_bits(e as u32)
}

struct SendPtr(*mut f32);
// SAFETY: points into a buffer the caller keeps alive until pool::for_each returns (it joins every
// task); each task writes only its own disjoint range, and the caller reads only after the join.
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

    /// The textbook two-pass softmax attention for one head, in f64.
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kvh: usize,
        sh: &Shape,
        lo: usize,
        hi: usize,
    ) -> Vec<f64> {
        let (hd, kvd) = (sh.head_dim, sh.kv_heads * sh.head_dim);
        let s: Vec<f64> = (lo..=hi)
            .map(|j| {
                let kr = &k[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
                q.iter()
                    .zip(kr)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    * sh.scale as f64
            })
            .collect();
        let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
        let sum: f64 = p.iter().sum();
        let mut o = vec![0f64; hd];
        for (i, j) in (lo..=hi).enumerate() {
            let vr = &v[j * kvd + kvh * hd..j * kvd + (kvh + 1) * hd];
            for d in 0..hd {
                o[d] += p[i] * vr[d] as f64 / sum;
            }
        }
        o
    }

    fn rand(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
            })
            .collect()
    }

    fn run(sh: &Shape, k: &[f32], v: &[f32], p0: usize, q: &[f32], threads: usize) -> Vec<f32> {
        let qd = sh.heads * sh.head_dim;
        let rows = q.len() / qd;
        let mut out = vec![0f32; rows * qd];
        let seq = Seq {
            k: Kv::F32(k),
            v: Kv::F32(v),
            p0,
            rows,
            x0: 0,
        };
        attend(sh, &[seq], q, qd, &mut out, threads);
        out
    }

    #[test]
    fn exp_matches_std() {
        let mut worst = 0f64;
        let mut x = -87.0f32;
        while x <= 0.0 {
            let (a, b) = (expf(x) as f64, (x as f64).exp());
            worst = worst.max(((a - b) / b).abs());
            x += 0.001_3;
        }
        assert!(worst < 3e-7, "relative error {worst}");
        assert_eq!(expf(0.0), 1.0);
    }

    #[test]
    fn matches_reference_over_shapes_windows_and_lengths() {
        let mut seed = 0x9e37_79b9_7f4a_7c15;
        for &(heads, kvh, hd) in &[(8, 2, 64), (4, 4, 80), (16, 2, 128), (6, 3, 36)] {
            for &window in &[0usize, 37, 300] {
                for &(p0, rows) in &[
                    (0usize, 1usize),
                    (0, 70),
                    (500, 1),
                    (700, 3),
                    (40, 300),
                    (1000, 1),
                ] {
                    let sh = Shape {
                        heads,
                        kv_heads: kvh,
                        head_dim: hd,
                        window,
                        scale: 1.0 / (hd as f32).sqrt(),
                    };
                    let (qd, kvd) = (heads * hd, kvh * hd);
                    let n = p0 + rows;
                    let k = rand(n * kvd, &mut seed);
                    let v = rand(n * kvd, &mut seed);
                    let q = rand(rows * qd, &mut seed);
                    let out = run(&sh, &k, &v, p0, &q, 3);
                    for t in 0..rows {
                        let p = p0 + t;
                        let lo = if window > 0 && p + 1 > window {
                            p + 1 - window
                        } else {
                            0
                        };
                        for h in 0..heads {
                            let want = reference(
                                &q[t * qd + h * hd..t * qd + (h + 1) * hd],
                                &k,
                                &v,
                                h / (heads / kvh),
                                &sh,
                                lo,
                                p,
                            );
                            let got = &out[t * qd + h * hd..t * qd + (h + 1) * hd];
                            for d in 0..hd {
                                assert!(
                                    (got[d] as f64 - want[d]).abs() < 2e-5,
                                    "shape {heads}/{kvh}/{hd} window {window} p0 {p0} rows {rows} row {t} head {h} d {d}: {} vs {}",
                                    got[d],
                                    want[d]
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_row_gets_the_same_bits_in_a_prompt_a_decode_step_a_batch_and_on_any_threads() {
        let mut seed = 7;
        let sh = Shape {
            heads: 8,
            kv_heads: 2,
            head_dim: 64,
            window: 0,
            scale: 0.125,
        };
        let (qd, kvd) = (8 * 64, 2 * 64);
        let n = 900;
        let k = rand(n * kvd, &mut seed);
        let v = rand(n * kvd, &mut seed);
        let q = rand(n * qd, &mut seed);
        let whole = run(&sh, &k, &v, 0, &q, 4);
        for &t in &[0usize, 63, 64, 255, 256, 257, 511, 899] {
            for th in [1, 2, 7] {
                let one = run(
                    &sh,
                    &k[..(t + 1) * kvd],
                    &v[..(t + 1) * kvd],
                    t,
                    &q[t * qd..(t + 1) * qd],
                    th,
                );
                assert_eq!(one, whole[t * qd..(t + 1) * qd], "row {t} threads {th}");
            }
        }
        // two chats in one call: each row as it is alone
        let (a, b) = (300usize, 899usize);
        let mut qq = q[a * qd..(a + 1) * qd].to_vec();
        qq.extend_from_slice(&q[b * qd..(b + 1) * qd]);
        let mut out = vec![0f32; 2 * qd];
        let seqs = [
            Seq {
                k: Kv::F32(&k[..(a + 1) * kvd]),
                v: Kv::F32(&v[..(a + 1) * kvd]),
                p0: a,
                rows: 1,
                x0: 0,
            },
            Seq {
                k: Kv::F32(&k[..(b + 1) * kvd]),
                v: Kv::F32(&v[..(b + 1) * kvd]),
                p0: b,
                rows: 1,
                x0: 1,
            },
        ];
        attend(&sh, &seqs, &qq, qd, &mut out, 5);
        assert_eq!(out[..qd], whole[a * qd..(a + 1) * qd]);
        assert_eq!(out[qd..], whole[b * qd..(b + 1) * qd]);
    }

    #[test]
    fn packed_caches_attend_to_exactly_their_dequantized_values() {
        use crate::kv::KvType;
        let mut seed = 11;
        let sh = Shape {
            heads: 8,
            kv_heads: 2,
            head_dim: 64,
            window: 0,
            scale: 0.125,
        };
        let (qd, kvd) = (8 * 64, 2 * 64);
        let n = 600;
        let k = rand(n * kvd, &mut seed);
        let v = rand(n * kvd, &mut seed);
        let q = rand(n * qd, &mut seed);
        for ty in [KvType::F16, KvType::Q8_0, KvType::Q4_0] {
            let (mut kb, mut vb) = (Vec::new(), Vec::new());
            ty.encode(&k, &mut kb);
            ty.encode(&v, &mut vb);
            let (mut kd, mut vd) = (vec![0f32; k.len()], vec![0f32; v.len()]);
            ty.decode(&kb, &mut kd);
            ty.decode(&vb, &mut vd);
            let want = run(&sh, &kd, &vd, 0, &q, 3);
            let packed = |rows: usize, p0: usize, qq: &[f32]| {
                let mut out = vec![0f32; rows * qd];
                let (kr, vr) = (ty.bytes(kvd), ty.bytes(kvd));
                let seq = Seq {
                    k: Kv::Packed(ty, &kb[..(p0 + rows) * kr]),
                    v: Kv::Packed(ty, &vb[..(p0 + rows) * vr]),
                    p0,
                    rows,
                    x0: 0,
                };
                attend(&sh, &[seq], qq, qd, &mut out, 4);
                out
            };
            assert_eq!(packed(n, 0, &q), want, "{ty:?} prompt");
            for t in [0usize, 255, 256, 599] {
                assert_eq!(
                    packed(1, t, &q[t * qd..(t + 1) * qd]),
                    want[t * qd..(t + 1) * qd],
                    "{ty:?} row {t}"
                );
            }
        }
    }
}
