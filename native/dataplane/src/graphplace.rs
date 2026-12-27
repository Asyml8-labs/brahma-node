// SPDX-License-Identifier: AGPL-3.0-only
//! Co-activation placement: keep experts that fire together on the same node.
//!
//! A token waits, at every layer, for the slowest node holding one of that layer's chosen
//! experts. Hashing places each expert on its own, so a token's top-k experts usually land on k
//! different nodes. Routing statistics (routestats.rs) give two weighted graphs over the experts:
//!
//! * per layer, how often two experts are picked for the same token (co-activation);
//! * between consecutive routed layers, how often expert i at layer l is followed by expert j at
//!   layer l+1 (cross-layer affinity, scaled by `cross_weight`), so a token's path through the
//!   layers can stay on few nodes.
//!
//! [`solve`] splits that graph across a group of nodes. Each node gets at most its quota of
//! experts ([`quotas`]): its capacity share of the group plus `mem_slack`, rounded up, never above
//! the `max_experts` its RAM holds; if the group does not fit that way, the node furthest below
//! its share that still has RAM grows first. Each node's expected load (the activation counts of
//! its experts) stays within `load_slack` of its capacity share, or at least does not get worse.
//! Within those bounds the search maximises the weight that lands inside one node, from the
//! current placement:
//!
//! 1. repair: an expert on a node it may not use, or over that node's quota, goes to the node
//!    with room it is most connected to (a node that just joined has none, so it fills here);
//! 2. refine, up to `passes` times: each expert moves to the node with room that gains it the
//!    most (by more than eps = 1e-3 x the mean weighted degree), then, where the best nodes are
//!    full, it swaps with the expert there that gains the pair the most (three nodes tried);
//! 3. with cross-layer edges: refine on co-activation alone first, then align (per layer, two
//!    nodes trade their whole blocks of that layer's experts where that keeps more cross-layer
//!    weight on one node, which leaves the layer's own grouping as it was), then refine on both.
//!
//! No step moves an expert away from where it started once `max_moves` experts have, so a plan
//! only ever asks for a bounded amount of migration.
//!
//! This is `brahma/graphplace.py`, step for step: the same order of float operations (numpy's
//! pairwise sums where it sums a whole array, sequential ones where it accumulates), the first
//! maximum on ties (so ties go to the lower node id), stable sorts, Python's `round` in the
//! report. The one-hot matrix products numpy hands to BLAS are summed here in column order: the
//! same numbers wherever those partial sums are exact or BLAS adds in that order, which held on
//! every parity fixture (tests/fixtures/graphplace). Every coordinator, Python or Rust, plans the
//! same moves from the same inputs. Placement
//! changes only where an expert runs, never what it computes.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;

use crate::placement::py_round;
use crate::routestats::{np_mean, np_sum, Merged};

/// cross-layer edge weight relative to per-layer co-activation
pub const CROSS_WEIGHT: f64 = 0.5;
/// a node may hold its capacity share of experts plus this fraction
pub const MEM_SLACK: f64 = 0.10;
/// and carry its capacity share of activations plus this fraction
pub const LOAD_SLACK: f64 = 0.25;
pub const PASSES: i64 = 12;

/// A node of the group: its capacity and the most experts its RAM holds (None or 0: no limit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeSpec {
    pub capacity: f64,
    pub max_experts: Option<i64>,
}

/// Which node an expert may use; None: every node.
pub type Eligible<'a> = &'a dyn Fn(&str, i64) -> bool;

/// The solver's knobs (graphplace.py's keyword arguments, same defaults).
#[derive(Clone, Copy)]
pub struct Options<'a> {
    pub eligible: Option<Eligible<'a>>,
    pub cross_weight: f64,
    pub mem_slack: f64,
    pub load_slack: f64,
    pub passes: i64,
    pub max_moves: Option<i64>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            eligible: None,
            cross_weight: CROSS_WEIGHT,
            mem_slack: MEM_SLACK,
            load_slack: LOAD_SLACK,
            passes: PASSES,
            max_moves: None,
        }
    }
}

/// The plan's numbers, the keys of graphplace.py's report (hyperplace adds `hosts_per_set*`).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Plan {
    pub experts: usize,
    pub nodes: Vec<i64>,
    pub moved: usize,
    pub quota: BTreeMap<i64, i64>,
    pub load_share: BTreeMap<i64, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hosts_per_set: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hosts_per_set_start: Option<f64>,
    pub coact_inside: f64,
    pub coact_inside_start: f64,
    pub cross_inside: f64,
    pub cross_inside_start: f64,
    pub objective: f64,
    pub objective_start: f64,
    pub total_weight: f64,
    pub improvement: f64,
    pub gain: BTreeMap<String, f64>,
}

/// The solver's report: `skipped` (and nothing else) when there was nothing to plan, else the plan.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Report {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub solver: Option<String>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub plan: Option<Plan>,
}

/// (layer, index) of "L{layer}.E{index}". Panics on another form, as the Python raises.
pub fn parse_eid(eid: &str) -> (usize, usize) {
    let (l, e) = eid.split_once('.').expect("expert id L<layer>.E<index>");
    let num = |s: &str| {
        s.get(1..)
            .and_then(|x| x.parse().ok())
            .expect("expert id L<layer>.E<index>")
    };
    (num(l), num(e))
}

pub fn layer_of(eid: &str) -> usize {
    parse_eid(eid).0
}

pub fn index_of(eid: &str) -> usize {
    parse_eid(eid).1
}

/// First maximum (numpy's argmax) of `f` over `ks`; None when empty.
fn argmax_by(ks: impl IntoIterator<Item = usize>, f: impl Fn(usize) -> f64) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for k in ks {
        let v = f(k);
        if best.map_or(true, |(_, b)| v > b) {
            best = Some((k, v));
        }
    }
    best.map(|(k, _)| k)
}

/// `idx` ordered by `-f` (descending), stable: numpy's `argsort(-x, kind="stable")`.
fn sort_desc(idx: &mut [usize], f: impl Fn(usize) -> f64) {
    idx.sort_by(|&x, &y| {
        (-f(x))
            .partial_cmp(&-f(y))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
}

/// Most experts each node may hold: its capacity share plus `mem_slack`, never above its RAM
/// limit. If the group does not fit that way, nodes below their RAM limit grow first.
pub fn quotas(n: usize, caps: &[f64], limits: &[Option<i64>], mem_slack: f64) -> Vec<i64> {
    let total = np_sum(caps);
    let fair: Vec<f64> = caps.iter().map(|c| n as f64 * c / total).collect();
    let lim: Vec<f64> = limits
        .iter()
        .map(|x| match x {
            Some(v) if *v != 0 => *v as f64,
            _ => f64::INFINITY,
        })
        .collect();
    let mut q: Vec<i64> = fair
        .iter()
        .zip(&lim)
        .map(|(f, l)| (f * (1.0 + mem_slack) - 1e-9).ceil().min(*l) as i64)
        .collect();
    while q.iter().sum::<i64>() < n as i64 {
        let room: Vec<bool> = q.iter().zip(&lim).map(|(&x, &l)| (x as f64) < l).collect();
        let any = room.iter().any(|&r| r);
        let k = argmax_by(0..q.len(), |k| {
            let ratio = q[k] as f64 / fair[k].max(1e-9);
            -(if any && !room[k] {
                f64::INFINITY
            } else {
                ratio
            })
        })
        .expect("a node");
        q[k] += 1;
    }
    q
}

/// The group's experts with their per-layer and cross-layer weights.
pub(crate) struct Graph {
    pub n: usize,
    /// layer index (into `layers`) of each expert
    pub li: Vec<usize>,
    /// position of each expert inside its layer's block
    pub loc: Vec<usize>,
    pub layers: Vec<usize>,
    /// group positions of each layer's experts
    pub pos: Vec<Vec<usize>>,
    /// per layer: co-activation weights [m, m], diagonal zero
    pub w: Vec<Vec<f64>>,
    /// per layer: (next layer's index, cross weights [m, m_next])
    pub x: Vec<Option<(usize, Vec<f64>)>>,
    /// per layer: the previous layer with cross weights into it
    pub xin: Vec<Option<usize>>,
    pub load: Vec<f64>,
}

impl Graph {
    pub fn new(eids: &[String], stats: &Merged, cross_weight: f64) -> Graph {
        let n = eids.len();
        let parsed: Vec<(usize, usize)> = eids.iter().map(|e| parse_eid(e)).collect();
        let mut layers: Vec<usize> = parsed.iter().map(|p| p.0).collect();
        layers.sort_unstable();
        layers.dedup();
        let li: Vec<usize> = parsed
            .iter()
            .map(|p| layers.binary_search(&p.0).unwrap())
            .collect();
        let mut pos = vec![Vec::new(); layers.len()];
        let mut loc = vec![0; n];
        for i in 0..n {
            loc[i] = pos[li[i]].len();
            pos[li[i]].push(i);
        }
        let ex = |i: usize| parsed[i].1;
        let mut w = Vec::with_capacity(layers.len());
        for (t, &l) in layers.iter().enumerate() {
            let p = &pos[t];
            let m = p.len();
            let mut b = vec![0.0; m * m];
            for r in 0..m {
                for c in 0..m {
                    if r != c {
                        b[r * m + c] = stats.co(l, ex(p[r]), ex(p[c]));
                    }
                }
            }
            w.push(b);
        }
        let routed: Vec<usize> = (0..stats.layers)
            .filter(|&l| np_sum(&stats.act[l * stats.experts..(l + 1) * stats.experts]) > 0.0)
            .collect();
        let mut x = vec![None; layers.len()];
        let mut xin = vec![None; layers.len()];
        if cross_weight > 0.0 {
            for (t, &l) in layers.iter().enumerate() {
                let Some(r) = routed.iter().position(|&v| v == l) else {
                    continue;
                };
                let Some(&l2) = routed.get(r + 1) else {
                    continue;
                };
                let Ok(t2) = layers.binary_search(&l2) else {
                    continue;
                };
                let (p, p2) = (&pos[t], &pos[t2]);
                let mut b = Vec::with_capacity(p.len() * p2.len());
                for &i in p {
                    for &j in p2 {
                        b.push(cross_weight * stats.cross(l, ex(i), ex(j)));
                    }
                }
                if b.iter().any(|&v| v != 0.0) {
                    x[t] = Some((t2, b));
                    xin[t2] = Some(t);
                }
            }
        }
        let load: Vec<f64> = parsed.iter().map(|&(l, e)| stats.act(l, e)).collect();
        let load = if np_sum(&load) > 0.0 {
            load
        } else {
            vec![1.0; n]
        };
        Graph {
            n,
            li,
            loc,
            layers,
            pos,
            w,
            x,
            xin,
            load,
        }
    }

    pub fn has_cross(&self) -> bool {
        self.x.iter().any(Option::is_some)
    }

    /// `sum_c x[r, c] * onehot(a[cols[c]])` per row r: a block times the one-hot of where its
    /// columns' experts are, summed in column order. `t`: read x transposed.
    fn block_scores(
        x: &[f64],
        rows: usize,
        cols: &[usize],
        a: &[usize],
        k: usize,
        t: bool,
    ) -> Vec<f64> {
        let nc = cols.len();
        let mut out = vec![0.0; rows * k];
        for r in 0..rows {
            for (c, &j) in cols.iter().enumerate() {
                let v = if t { x[c * rows + r] } else { x[r * nc + c] };
                out[r * k + a[j]] += v;
            }
        }
        out
    }

    /// S[i, k]: weight between expert i and the experts on node k.
    pub fn scores(&self, a: &[usize], k: usize) -> Vec<f64> {
        let mut s = vec![0.0; self.n * k];
        let mut add = |p: &[usize], tmp: Vec<f64>| {
            for (r, &i) in p.iter().enumerate() {
                for c in 0..k {
                    s[i * k + c] += tmp[r * k + c];
                }
            }
        };
        for t in 0..self.layers.len() {
            let p = &self.pos[t];
            add(p, Self::block_scores(&self.w[t], p.len(), p, a, k, false));
        }
        for t in 0..self.layers.len() {
            if let Some((t2, x)) = &self.x[t] {
                let (p, p2) = (&self.pos[t], &self.pos[*t2]);
                add(p, Self::block_scores(x, p.len(), p2, a, k, false));
                add(p2, Self::block_scores(x, p2.len(), p, a, k, true));
            }
        }
        s
    }

    /// Cross-layer part of S for layer t's experts: weight to the experts of t-1 and t+1 on each node.
    pub fn cross_scores(&self, a: &[usize], k: usize, t: usize) -> Vec<f64> {
        let m = self.pos[t].len();
        let mut out = vec![0.0; m * k];
        if let Some((t2, x)) = &self.x[t] {
            for (o, v) in out
                .iter_mut()
                .zip(Self::block_scores(x, m, &self.pos[*t2], a, k, false))
            {
                *o += v;
            }
        }
        if let Some(t0) = self.xin[t] {
            let x = &self.x[t0].as_ref().unwrap().1;
            for (o, v) in out
                .iter_mut()
                .zip(Self::block_scores(x, m, &self.pos[t0], a, k, true))
            {
                *o += v;
            }
        }
        out
    }

    /// S after expert i went src -> dst.
    pub fn update(&self, s: &mut [f64], k: usize, i: usize, src: usize, dst: usize) {
        let (t, c) = (self.li[i], self.loc[i]);
        let p = &self.pos[t];
        let m = p.len();
        let w = &self.w[t];
        for (r, &j) in p.iter().enumerate() {
            s[j * k + src] -= w[r * m + c];
        }
        for (r, &j) in p.iter().enumerate() {
            s[j * k + dst] += w[r * m + c];
        }
        if let Some((t2, x)) = &self.x[t] {
            let p2 = &self.pos[*t2];
            let m2 = p2.len();
            for (q, &j) in p2.iter().enumerate() {
                s[j * k + src] -= x[c * m2 + q];
            }
            for (q, &j) in p2.iter().enumerate() {
                s[j * k + dst] += x[c * m2 + q];
            }
        }
        if let Some(t0) = self.xin[t] {
            let x = &self.x[t0].as_ref().unwrap().1;
            for (r, &j) in self.pos[t0].iter().enumerate() {
                s[j * k + src] -= x[r * m + c];
            }
            for (r, &j) in self.pos[t0].iter().enumerate() {
                s[j * k + dst] += x[r * m + c];
            }
        }
    }

    /// Weights from expert i to every expert of the group (zero outside l-1, l, l+1).
    pub fn weight_row(&self, i: usize) -> Vec<f64> {
        let mut row = vec![0.0; self.n];
        let (t, c) = (self.li[i], self.loc[i]);
        let m = self.pos[t].len();
        for (r, &j) in self.pos[t].iter().enumerate() {
            row[j] = self.w[t][r * m + c];
        }
        if let Some((t2, x)) = &self.x[t] {
            let p2 = &self.pos[*t2];
            for (q, &j) in p2.iter().enumerate() {
                row[j] += x[c * p2.len() + q];
            }
        }
        if let Some(t0) = self.xin[t] {
            let x = &self.x[t0].as_ref().unwrap().1;
            for (r, &j) in self.pos[t0].iter().enumerate() {
                row[j] += x[r * m + c];
            }
        }
        row
    }

    /// (co-activation weight inside nodes, total; cross-layer weight inside nodes, total).
    pub fn split(&self, a: &[usize]) -> (f64, f64, f64, f64) {
        let (mut ci, mut ct, mut xi, mut xt) = (0.0, 0.0, 0.0, 0.0);
        for t in 0..self.layers.len() {
            let p = &self.pos[t];
            let m = p.len();
            let w = &self.w[t];
            let same: Vec<f64> = (0..m * m)
                .filter(|&rc| a[p[rc / m]] == a[p[rc % m]])
                .map(|rc| w[rc])
                .collect();
            ci += np_sum(&same) / 2.0;
            ct += np_sum(w) / 2.0;
        }
        for t in 0..self.layers.len() {
            if let Some((t2, x)) = &self.x[t] {
                let (p, p2) = (&self.pos[t], &self.pos[*t2]);
                let m2 = p2.len();
                let same: Vec<f64> = (0..x.len())
                    .filter(|&rc| a[p[rc / m2]] == a[p2[rc % m2]])
                    .map(|rc| x[rc])
                    .collect();
                xi += np_sum(&same);
                xt += np_sum(x);
            }
        }
        (ci, ct, xi, xt)
    }
}

/// Assignment state for `solve`: node per expert, counts, loads, and S for the active graph.
pub(crate) struct Search {
    pub k: usize,
    pub a0: Vec<usize>,
    pub a: Vec<usize>,
    pub q: Vec<i64>,
    /// [n, k]: expert i may use node k
    pub elig: Vec<bool>,
    pub load: Vec<f64>,
    pub lcap: Vec<f64>,
    pub budget: usize,
    pub cnt: Vec<i64>,
    pub ld: Vec<f64>,
    pub s: Vec<f64>,
    pub eps: f64,
    moved: usize,
}

impl Search {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        g: &Graph,
        a0: Vec<usize>,
        k: usize,
        q: Vec<i64>,
        elig: Vec<bool>,
        load: Vec<f64>,
        lcap: Vec<f64>,
        budget: usize,
    ) -> Search {
        let mut cnt = vec![0; k];
        let mut ld = vec![0.0; k];
        for (i, &x) in a0.iter().enumerate() {
            cnt[x] += 1;
            ld[x] += load[i];
        }
        let mut s = Search {
            k,
            a: a0.clone(),
            a0,
            q,
            elig,
            load,
            lcap,
            budget,
            cnt,
            ld,
            s: Vec::new(),
            eps: 0.0,
            moved: 0,
        };
        s.use_graph(g);
        s
    }

    pub fn use_graph(&mut self, g: &Graph) {
        self.s = g.scores(&self.a, self.k);
        let deg: Vec<f64> = self.s.chunks(self.k).map(np_sum).collect();
        self.eps = if deg.iter().any(|&d| d != 0.0) {
            1e-3 * np_mean(&deg)
        } else {
            1e-9
        };
    }

    pub fn moved(&self) -> usize {
        self.moved
    }

    pub fn elig(&self, i: usize, k: usize) -> bool {
        self.elig[i * self.k + k]
    }

    pub fn mv(&mut self, g: &Graph, i: usize, dst: usize) {
        let src = self.a[i];
        g.update(&mut self.s, self.k, i, src, dst);
        let was = src != self.a0[i];
        self.a[i] = dst;
        let now = dst != self.a0[i];
        self.moved = self.moved + now as usize - was as usize;
        self.cnt[src] -= 1;
        self.cnt[dst] += 1;
        self.ld[src] -= self.load[i];
        self.ld[dst] += self.load[i];
    }

    /// Load as a share of the node's cap (capacities differ, so loads compare this way).
    pub fn rel(&self, k: usize) -> f64 {
        self.ld[k] / self.lcap[k]
    }

    /// A node's load after a change is within its cap, or its share of the cap is no higher than
    /// `worst` (the higher share of the nodes the change touches, before it): no worse.
    pub fn load_ok(&self, k: usize, after: f64, worst: f64) -> bool {
        after <= self.lcap[k] || after / self.lcap[k] <= worst
    }

    /// Experts on a node they may not use, or over its quota, go where they have room.
    pub fn repair(&mut self, g: &Graph) {
        for i in 0..self.a.len() {
            let src = self.a[i];
            if self.elig(i, src) && self.cnt[src] <= self.q[src] {
                continue;
            }
            let ks = (0..self.k).filter(|&k| self.elig(i, k) && self.cnt[k] < self.q[k]);
            if let Some(dst) = argmax_by(ks, |k| self.s[i * self.k + k]) {
                self.mv(g, i, dst);
            }
        }
    }

    /// Single moves to the most connected node with room, then swaps between full nodes.
    pub fn refine(&mut self, g: &Graph, passes: i64) {
        let (n, kk) = (self.a.len(), self.k);
        for _ in 0..passes.max(0) {
            let mut changed = 0;
            for i in 0..n {
                let src = self.a[i];
                if self.a[i] == self.a0[i] && self.moved() >= self.budget {
                    continue;
                }
                let gain: Vec<f64> = (0..kk)
                    .map(|k| self.s[i * kk + k] - self.s[i * kk + src])
                    .collect();
                let ks: Vec<usize> = (0..kk)
                    .filter(|&k| {
                        k != src && self.elig(i, k) && self.cnt[k] < self.q[k] && gain[k] > self.eps
                    })
                    .filter(|&k| {
                        self.load_ok(k, self.ld[k] + self.load[i], self.rel(src).max(self.rel(k)))
                    })
                    .collect();
                if let Some(dst) = argmax_by(ks, |k| gain[k]) {
                    self.mv(g, i, dst);
                    changed += 1;
                }
            }
            for i in 0..n {
                let src = self.a[i];
                let gain: Vec<f64> = (0..kk)
                    .map(|k| self.s[i * kk + k] - self.s[i * kk + src])
                    .collect();
                let mut full: Vec<usize> = (0..kk)
                    .filter(|&k| self.elig(i, k) && self.cnt[k] >= self.q[k] && gain[k] > self.eps)
                    .collect();
                sort_desc(&mut full, |k| gain[k]);
                let mut row: Option<Vec<f64>> = None;
                for &dst in full.iter().take(3) {
                    let fi = self.a[i] == self.a0[i];
                    let js: Vec<usize> = (0..n)
                        .filter(|&j| self.a[j] == dst && self.elig(j, src))
                        .filter(|&j| {
                            self.moved() + (fi || self.a[j] == self.a0[j]) as usize <= self.budget
                        })
                        .collect();
                    if js.is_empty() {
                        continue;
                    }
                    let row = row.get_or_insert_with(|| g.weight_row(i));
                    let worst = max_py(self.rel(src), self.rel(dst));
                    let tot: Vec<f64> = js
                        .iter()
                        .map(|&j| {
                            let ok = self.load_ok(
                                src,
                                self.ld[src] - self.load[i] + self.load[j],
                                worst,
                            ) && self.load_ok(
                                dst,
                                self.ld[dst] + self.load[i] - self.load[j],
                                worst,
                            );
                            if ok {
                                gain[dst] + self.s[j * kk + src]
                                    - self.s[j * kk + dst]
                                    - 2.0 * row[j]
                            } else {
                                f64::NEG_INFINITY
                            }
                        })
                        .collect();
                    let b = argmax_by(0..js.len(), |b| tot[b]).unwrap();
                    if tot[b] > self.eps {
                        self.mv(g, i, dst);
                        self.mv(g, js[b], src);
                        changed += 1;
                        break;
                    }
                }
            }
            if changed == 0 {
                break;
            }
        }
    }

    /// Per layer, swap two nodes' whole blocks of that layer's experts where that keeps more
    /// cross-layer weight on one node (the layer's co-activation inside nodes is unchanged).
    pub fn align(&mut self, g: &Graph, rounds: usize) {
        let kk = self.k;
        for _ in 0..rounds {
            let mut changed = 0;
            for t in 0..g.layers.len() {
                if g.x[t].is_none() && g.xin[t].is_none() {
                    continue;
                }
                let p = &g.pos[t];
                for _ in 0..kk {
                    let al: Vec<usize> = p.iter().map(|&i| self.a[i]).collect();
                    let sx = g.cross_scores(&self.a, kk, t);
                    // M[u, v]: block u's cross weight to node v
                    let mut m = vec![0.0; kk * kk];
                    let mut sizes = vec![0.0; kk];
                    let mut loads = vec![0.0; kk];
                    for (r, &u) in al.iter().enumerate() {
                        for v in 0..kk {
                            m[u * kk + v] += sx[r * kk + v];
                        }
                        sizes[u] += 1.0;
                        loads[u] += self.load[p[r]];
                    }
                    let r: Vec<f64> = (0..kk).map(|k| self.rel(k)).collect();
                    let mut gm = vec![f64::NEG_INFINITY; kk * kk];
                    for u in 0..kk {
                        for v in 0..kk {
                            if u == v {
                                continue;
                            }
                            let (du, dv) = (m[u * kk + u], m[v * kk + v]);
                            let ncu = self.cnt[u] as f64 - sizes[u] + sizes[v];
                            let ncv = self.cnt[v] as f64 - sizes[v] + sizes[u];
                            if ncu > self.q[u] as f64 || ncv > self.q[v] as f64 {
                                continue;
                            }
                            let nlu = self.ld[u] - loads[u] + loads[v];
                            let nlv = self.ld[v] - loads[v] + loads[u];
                            let worst = r[u].max(r[v]);
                            let ok = (nlu <= self.lcap[u] || nlu / self.lcap[u] <= worst)
                                && (nlv <= self.lcap[v] || nlv / self.lcap[v] <= worst);
                            if ok {
                                gm[u * kk + v] = m[u * kk + v] - du + m[v * kk + u] - dv;
                            }
                        }
                    }
                    let best = argmax_by(0..kk * kk, |x| gm[x]).unwrap();
                    let (u, v) = (best / kk, best % kk);
                    if !gt(gm[best], self.eps) {
                        break;
                    }
                    let bu: Vec<usize> = p.iter().copied().filter(|&i| self.a[i] == u).collect();
                    let bv: Vec<usize> = p.iter().copied().filter(|&i| self.a[i] == v).collect();
                    if !(bu.iter().all(|&i| self.elig(i, v)) && bv.iter().all(|&i| self.elig(i, u)))
                    {
                        break;
                    }
                    let mut after = self.a.clone();
                    for &i in &bu {
                        after[i] = v;
                    }
                    for &i in &bv {
                        after[i] = u;
                    }
                    if after.iter().zip(&self.a0).filter(|(x, y)| x != y).count() > self.budget {
                        break;
                    }
                    for &i in &bu {
                        self.mv(g, i, v);
                    }
                    for &i in &bv {
                        self.mv(g, i, u);
                    }
                    changed += 1;
                }
            }
            if changed == 0 {
                break;
            }
        }
    }
}

/// `x > y`, false for NaN: the solver's "gains more than eps" (numpy's `not x > eps`).
pub(crate) fn gt(x: f64, y: f64) -> bool {
    x > y
}

/// Python's `max(x, y)`.
pub(crate) fn max_py(x: f64, y: f64) -> f64 {
    if y > x {
        y
    } else {
        x
    }
}

/// What both solvers set up from the inputs: experts in (layer, index) order, node ids sorted,
/// start columns, quotas, eligibility and load caps.
pub(crate) struct Setup {
    pub eids: Vec<String>,
    pub nids: Vec<i64>,
    pub a0: Vec<usize>,
    pub q: Vec<i64>,
    pub elig: Vec<bool>,
    pub caps: Vec<f64>,
    pub budget: usize,
}

impl Setup {
    pub fn new(
        expert_ids: &[String],
        nodes: &BTreeMap<i64, NodeSpec>,
        start: &HashMap<String, i64>,
        opts: &Options,
    ) -> Setup {
        let mut eids = expert_ids.to_vec();
        eids.sort_by_key(|e| parse_eid(e));
        let nids: Vec<i64> = nodes.keys().copied().collect();
        let k = nids.len();
        let n = eids.len();
        let col = |x: i64| {
            nids.binary_search(&x)
                .expect("start names a node of the group")
        };
        let a0: Vec<usize> = eids.iter().map(|e| col(start[e])).collect();
        let caps: Vec<f64> = nids.iter().map(|x| nodes[x].capacity.max(1e-6)).collect();
        let limits: Vec<Option<i64>> = nids.iter().map(|x| nodes[x].max_experts).collect();
        let q = quotas(n, &caps, &limits, opts.mem_slack);
        let mut elig = vec![true; n * k];
        if let Some(f) = opts.eligible {
            for (i, e) in eids.iter().enumerate() {
                for (c, &x) in nids.iter().enumerate() {
                    elig[i * k + c] = f(e, x);
                }
            }
        }
        let budget = opts.max_moves.map_or(n, |m| m.max(0) as usize);
        Setup {
            eids,
            nids,
            a0,
            q,
            elig,
            caps,
            budget,
        }
    }

    pub fn search(&self, g: &Graph, load_slack: f64) -> Search {
        let lsum = np_sum(&g.load);
        let csum = np_sum(&self.caps);
        let lcap: Vec<f64> = self
            .caps
            .iter()
            .map(|c| (1.0 + load_slack) * lsum * c / csum)
            .collect();
        Search::new(
            g,
            self.a0.clone(),
            self.nids.len(),
            self.q.clone(),
            self.elig.clone(),
            g.load.clone(),
            lcap,
            self.budget,
        )
    }

    /// The report fields both solvers share.
    pub fn plan(&self, s: &Search, g: &Graph, gain: BTreeMap<String, f64>) -> Plan {
        let (ci, ct, xi, xt) = g.split(&s.a);
        let (ci0, _, xi0, _) = g.split(&self.a0);
        let k = self.nids.len();
        let lsum = np_sum(&s.load);
        let share = |x: f64, t: f64| if t != 0.0 { py_round(x / t, 4) } else { 0.0 };
        Plan {
            experts: self.eids.len(),
            nodes: self.nids.clone(),
            moved: gain.len(),
            quota: (0..k).map(|c| (self.nids[c], self.q[c])).collect(),
            load_share: (0..k)
                .map(|c| (self.nids[c], py_round(s.ld[c] / lsum, 4)))
                .collect(),
            hosts_per_set: None,
            hosts_per_set_start: None,
            coact_inside: share(ci, ct),
            coact_inside_start: share(ci0, ct),
            cross_inside: share(xi, xt),
            cross_inside_start: share(xi0, xt),
            objective: py_round(ci + xi, 2),
            objective_start: py_round(ci0 + xi0, 2),
            total_weight: py_round(ct + xt, 2),
            improvement: share(ci + xi - ci0 - xi0, ct + xt),
            gain,
        }
    }

    pub fn assignment(&self, a: &[usize]) -> BTreeMap<String, i64> {
        self.eids
            .iter()
            .zip(a)
            .map(|(e, &c)| (e.clone(), self.nids[c]))
            .collect()
    }
}

/// Nothing to plan: every expert stays where it is.
pub(crate) fn unchanged(
    expert_ids: &[String],
    nodes: &BTreeMap<i64, NodeSpec>,
    start: &HashMap<String, i64>,
) -> (BTreeMap<String, i64>, Report) {
    let out = expert_ids.iter().map(|e| (e.clone(), start[e])).collect();
    let why = if nodes.len() >= 2 {
        "no statistics"
    } else {
        "one node"
    };
    (
        out,
        Report {
            skipped: Some(why.into()),
            ..Report::default()
        },
    )
}

/// Expert -> node for one group. `nodes`: node id -> capacity and RAM limit. `start`: where each
/// expert is now (every expert, on a node of the group; panics otherwise, as the Python raises).
/// Returns (assignment, report).
pub fn solve(
    expert_ids: &[String],
    nodes: &BTreeMap<i64, NodeSpec>,
    stats: Option<&Merged>,
    start: &HashMap<String, i64>,
    opts: &Options,
) -> (BTreeMap<String, i64>, Report) {
    let stats = match stats {
        Some(st) if !expert_ids.is_empty() && nodes.len() >= 2 && !st.empty() => st,
        _ => return unchanged(expert_ids, nodes, start),
    };
    let su = Setup::new(expert_ids, nodes, start, opts);
    let g = Graph::new(&su.eids, stats, opts.cross_weight);
    let mut s = su.search(&g, opts.load_slack);
    s.repair(&g);
    if g.has_cross() {
        // Per-layer groups first (co-activation only), then line consecutive layers' groups up on
        // the same nodes (whole per-layer blocks change node, so each layer's grouping is kept),
        // then a last pass over both kinds of edge.
        let g0 = Graph::new(&su.eids, stats, 0.0);
        s.use_graph(&g0);
        s.refine(&g0, opts.passes);
        s.use_graph(&g);
        s.align(&g, 4);
    }
    s.refine(&g, opts.passes);
    let k = s.k;
    let gain = (0..su.eids.len())
        .filter(|&i| s.a[i] != su.a0[i])
        .map(|i| {
            (
                su.eids[i].clone(),
                py_round(s.s[i * k + s.a[i]] - s.s[i * k + su.a0[i]], 3),
            )
        })
        .collect();
    let plan = su.plan(&s, &g, gain);
    (
        su.assignment(&s.a),
        Report {
            plan: Some(plan),
            ..Report::default()
        },
    )
}

/// Distinct nodes a token touches, from routing traces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Fanout {
    /// per layer (mean)
    pub per_layer: f64,
    /// across all layers (mean)
    pub per_token: f64,
    /// new nodes from one layer to the next (mean)
    pub new_per_layer: f64,
}

/// `paths` [tokens][routed layers][k] expert indices for `layers` (default 0..).
pub fn fanout(
    paths: &[Vec<Vec<usize>>],
    assign: &BTreeMap<String, i64>,
    layers: Option<&[usize]>,
) -> Fanout {
    use std::collections::BTreeSet;
    let r_n = paths.first().map_or(0, Vec::len);
    let layers: Vec<usize> = layers.map_or_else(|| (0..r_n).collect(), <[usize]>::to_vec);
    let node = |r: usize, e: usize| assign[&format!("L{}.E{}", layers[r], e)];
    let (mut per, mut path, mut new) = (0usize, 0usize, 0usize);
    for tok in paths {
        let sets: Vec<BTreeSet<i64>> = tok
            .iter()
            .enumerate()
            .map(|(r, es)| es.iter().map(|&e| node(r, e)).collect())
            .collect();
        per += sets.iter().map(BTreeSet::len).sum::<usize>();
        path += sets.iter().flatten().collect::<BTreeSet<_>>().len();
        new += (1..sets.len())
            .map(|r| sets[r].difference(&sets[r - 1]).count())
            .sum::<usize>();
    }
    let t = paths.len() as f64;
    let new = if r_n > 1 {
        new as f64 / (t * (r_n - 1) as f64)
    } else {
        0.0
    };
    Fanout {
        per_layer: py_round(per as f64 / (t * r_n as f64), 3),
        per_token: py_round(path as f64 / t, 3),
        new_per_layer: py_round(new, 3),
    }
}
