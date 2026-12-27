// SPDX-License-Identifier: AGPL-3.0-only
//! Host fan-out placement: fewest nodes per token per layer (the default solver).
//!
//! At each routed layer a token waits for every node that holds one of its k chosen experts, so
//! the cost of a placement is how many distinct nodes a token's top-k set touches. Taking each
//! sampled top-k set as a hyperedge e with weight w_e (the tokens it stands for, routestats.rs),
//! that is
//!
//! ```text
//! cost = sum_e w_e * (lambda_e - 1),   lambda_e = distinct nodes holding e's experts
//! ```
//!
//! the connectivity (lambda - 1) objective of hypergraph partitioning. The pairwise co-activation
//! graph (graphplace.rs) is its clique expansion: it counts a set split 7 + 1 as 7 cut pairs and a
//! set split 4 + 4 as 16, while both cost one extra node. Minimising the cut keeps pairs together;
//! minimising lambda - 1 keeps whole sets together, which is what a token waits on.
//!
//! [`solve`] takes the same inputs and bounds as `graphplace::solve` and returns the same report
//! (`objective` here is the hosts saved, sum_e w_e * (|e| - lambda_e), against the most that
//! could be saved, sum_e w_e * (|e| - 1); `hosts_per_set` the weighted mean lambda). Per set it
//! keeps Phi[e, node], the set's experts on each node, and from it the exact gain of moving an
//! expert i to node t: the sets where i is alone on its node (Phi = 1) lose a host, the sets with
//! none on t (Phi = 0) gain one. From the current placement, after graphplace's repair:
//!
//! 1. refine: each expert moves to the node with room that saves the most host visits, then,
//!    where the best nodes are full, it swaps (for a partner of the same layer the gain is checked
//!    after the first move, at most three partners per node);
//! 2. Fiduccia-Mattheyses passes, one layer at a time: the best move of an unlocked expert of the
//!    layer, even one that loses, then the next, keeping only the prefix that saved the most;
//! 3. refine again, and with cross-layer edges graphplace's align (whole per-layer blocks change
//!    node, which leaves every layer's lambda as it was), then a last refine.
//!
//! Every move stays within the node's quota, load bound and eligibility and the plan's move
//! budget. Sets are per layer, and the experts of a set that sit outside the group are on nodes
//! the group does not have, so only the group's own experts count (sets with fewer than two of
//! them cannot change and are dropped). Without sampled sets for the group's layers (statistics
//! read back from the hexastore facts carry only pairs) it is `graphplace::solve`, with
//! `solver: "pairs"` in the report.
//!
//! This is `brahma/hyperplace.py` step for step, with the same float order and tie rules as
//! graphplace.rs, so every coordinator plans the same moves.

use std::collections::{BTreeMap, HashMap};

use crate::graphplace::{self, gt, max_py, Graph, NodeSpec, Options, Report, Search, Setup};
use crate::placement::py_round;
use crate::routestats::{np_mean, np_sum, Merged};

/// same-layer swap partners tried exactly per target node
pub const SWAP_TRIES: usize = 3;

/// One layer's sampled sets, restricted to the group, with pin counts per node.
struct Layer {
    /// group positions of this layer's experts
    rows: Vec<usize>,
    w: Vec<f64>,
    /// the group's experts in each set
    size: Vec<usize>,
    /// pins sorted by expert (local index), stably: expert and set of each
    pv: Vec<usize>,
    pe: Vec<usize>,
    /// experts with pins, and where their run of pins starts and ends
    uv: Vec<usize>,
    starts: Vec<usize>,
    ends: Vec<usize>,
    span: Vec<(usize, usize)>,
    /// [m, K]: the set's experts on each node
    phi: Vec<i64>,
}

/// The group's sampled top-k sets per layer, with pin counts per node and exact gains.
struct Hyper {
    k: usize,
    vlayer: Vec<usize>,
    layers: BTreeMap<usize, Layer>,
    eps: f64,
    /// [n, K]: host visits saved by moving expert i to node t (0 where it is)
    g: Vec<f64>,
}

impl Hyper {
    fn new(eids: &[String], stats: &Merged, a: &[usize], k: usize) -> Hyper {
        let parsed: Vec<(usize, usize)> = eids.iter().map(|e| graphplace::parse_eid(e)).collect();
        let vlayer: Vec<usize> = parsed.iter().map(|p| p.0).collect();
        let mut present = vlayer.clone();
        present.sort_unstable();
        present.dedup();
        let mut layers = BTreeMap::new();
        for l in present {
            let Some((sets, w)) = stats.edges.get(&l) else {
                continue;
            };
            let rows: Vec<usize> = (0..eids.len()).filter(|&i| vlayer[i] == l).collect();
            let mut local = vec![-1i64; stats.experts];
            for (t, &i) in rows.iter().enumerate() {
                local[parsed[i].1] = t as i64;
            }
            let (mut pins, mut ws, mut size) = (Vec::new(), Vec::new(), Vec::new());
            for (s, &x) in sets.iter().zip(w) {
                let p: Vec<i64> = s.iter().map(|&e| local[e]).collect();
                let inside = p.iter().filter(|&&v| v >= 0).count();
                if inside >= 2 {
                    // one pin inside: lambda cannot change
                    pins.push(p);
                    ws.push(x);
                    size.push(inside);
                }
            }
            if pins.is_empty() {
                continue;
            }
            let mut flat: Vec<(usize, usize)> = Vec::new(); // (expert, set), sets in order
            for (e, p) in pins.iter().enumerate() {
                for &v in p {
                    if v >= 0 {
                        flat.push((v as usize, e));
                    }
                }
            }
            flat.sort_by_key(|&(v, _)| v); // stable
            let pv: Vec<usize> = flat.iter().map(|f| f.0).collect();
            let pe: Vec<usize> = flat.iter().map(|f| f.1).collect();
            let (mut uv, mut starts) = (Vec::new(), Vec::new());
            for (t, &v) in pv.iter().enumerate() {
                if t == 0 || pv[t - 1] != v {
                    uv.push(v);
                    starts.push(t);
                }
            }
            let ends: Vec<usize> = starts.iter().skip(1).copied().chain([pv.len()]).collect();
            let mut span = vec![(0, 0); rows.len()];
            for (s, &v) in uv.iter().enumerate() {
                span[v] = (starts[s], ends[s]);
            }
            let m = ws.len();
            layers.insert(
                l,
                Layer {
                    rows,
                    w: ws,
                    size,
                    pv,
                    pe,
                    uv,
                    starts,
                    ends,
                    span,
                    phi: vec![0; m * k],
                },
            );
        }
        let eps = if layers.is_empty() {
            0.0
        } else {
            let all: Vec<f64> = layers.values().flat_map(|d| d.w.iter().copied()).collect();
            1e-3 * np_mean(&all)
        };
        let mut h = Hyper {
            k,
            vlayer,
            layers,
            eps,
            g: vec![0.0; eids.len() * k],
        };
        h.rebuild(a);
        h
    }

    fn rebuild(&mut self, a: &[usize]) {
        let ls: Vec<usize> = self.layers.keys().copied().collect();
        for l in ls {
            let k = self.k;
            let d = self.layers.get_mut(&l).unwrap();
            d.phi.iter_mut().for_each(|x| *x = 0);
            for (&v, &e) in d.pv.iter().zip(&d.pe) {
                d.phi[e * k + a[d.rows[v]]] += 1;
            }
            self.gains(l, a);
        }
    }

    /// G[i, t]: host visits saved by moving expert i of layer l to node t (0 where it is).
    fn gains(&mut self, l: usize, a: &[usize]) {
        let k = self.k;
        let d = &self.layers[&l];
        for &i in &d.rows {
            self.g[i * k..(i + 1) * k].iter_mut().for_each(|x| *x = 0.0);
        }
        // np.add.reduceat over each expert's run of sets: the first plus the pairwise sum of the rest
        let term =
            |e: usize, t: usize, c: i64| d.w[e] * if d.phi[e * k + t] == c { 1.0 } else { 0.0 };
        let mut rest = Vec::new();
        for (s, &v) in d.uv.iter().enumerate() {
            let run = &d.pe[d.starts[s]..d.ends[s]];
            let mut sum = |t: usize, c: i64| {
                let first = term(run[0], t, c);
                if run.len() == 1 {
                    return first;
                }
                rest.clear();
                rest.extend(run[1..].iter().map(|&e| term(e, t, c)));
                first + np_sum(&rest)
            };
            let i = d.rows[v];
            let cur = a[i];
            let o = sum(cur, 1);
            for t in 0..k {
                self.g[i * k + t] = if t == cur { 0.0 } else { o - sum(t, 0) };
            }
        }
    }

    /// Phi and layer gains after expert i went src -> dst (a already updated).
    fn mv(&mut self, i: usize, src: usize, dst: usize, a: &[usize]) {
        let l = self.vlayer[i];
        let k = self.k;
        let Some(d) = self.layers.get_mut(&l) else {
            return;
        };
        let loc = d.rows.binary_search(&i).unwrap();
        let (lo, hi) = d.span[loc];
        if hi > lo {
            for t in lo..hi {
                let e = d.pe[t];
                d.phi[e * k + src] -= 1;
                d.phi[e * k + dst] += 1;
            }
            self.gains(l, a);
        }
    }

    /// (sum w * (lambda - 1), sum w * (|e| - 1), sum w * lambda / sum w).
    fn cost(&self) -> (f64, f64, f64) {
        let (mut c, mut tot, mut lam, mut wt) = (0.0, 0.0, 0.0, 0.0);
        for d in self.layers.values() {
            let nz: Vec<f64> = (0..d.w.len())
                .map(|e| {
                    d.phi[e * self.k..(e + 1) * self.k]
                        .iter()
                        .filter(|&&x| x > 0)
                        .count() as f64
                })
                .collect();
            let prod = |f: &dyn Fn(usize) -> f64| -> f64 {
                np_sum(&(0..d.w.len()).map(|e| d.w[e] * f(e)).collect::<Vec<_>>())
            };
            c += prod(&|e| nz[e] - 1.0);
            tot += prod(&|e| d.size[e] as f64 - 1.0);
            lam += prod(&|e| nz[e]);
            wt += np_sum(&d.w);
        }
        (c, tot, if wt != 0.0 { lam / wt } else { 0.0 })
    }
}

fn mv(s: &mut Search, h: &mut Hyper, g: &Graph, i: usize, dst: usize) {
    let src = s.a[i];
    s.mv(g, i, dst);
    h.mv(i, src, dst, &s.a);
}

/// Fiduccia-Mattheyses passes, one layer at a time: the best move of an unlocked expert of the
/// layer, even one that loses, then the next, keeping only the prefix that saved the most.
fn fm(s: &mut Search, h: &mut Hyper, g: &Graph, passes: i64) {
    let kk = s.k;
    let eps = h.eps;
    let ls: Vec<usize> = h.layers.keys().copied().collect();
    for l in ls {
        let rows = h.layers[&l].rows.clone();
        let nl = rows.len();
        let stall = (nl / 4).max(16);
        for _ in 0..passes.max(0) {
            let mut locked = vec![false; nl];
            let mut seq: Vec<(usize, usize)> = Vec::new();
            let (mut cum, mut best, mut best_len, mut since) = (0.0, 0.0, 0usize, 0usize);
            for _ in 0..nl {
                let over = s.moved() >= s.budget;
                let rel: Vec<f64> = (0..kk).map(|t| s.rel(t)).collect();
                let mut pick: Option<(usize, usize, f64)> = None;
                for (r, &i) in rows.iter().enumerate() {
                    let src = s.a[i];
                    if locked[r] || (over && src == s.a0[i]) {
                        continue;
                    }
                    for t in 0..kk {
                        if t == src || !(s.cnt[t] < s.q[t]) || !s.elig(i, t) {
                            continue;
                        }
                        let after = s.ld[t] + s.load[i];
                        let worst = rel[src].max(rel[t]);
                        if !(after <= s.lcap[t] || after / s.lcap[t] <= worst) {
                            continue;
                        }
                        let v = h.g[i * kk + t];
                        if pick.map_or(true, |(_, _, b)| v > b) {
                            pick = Some((r, t, v));
                        }
                    }
                }
                let Some((r, t, gv)) = pick else { break };
                let i = rows[r];
                let frm = s.a[i];
                mv(s, h, g, i, t);
                locked[r] = true;
                seq.push((i, frm));
                cum += gv;
                if cum > best + eps {
                    (best, best_len, since) = (cum, seq.len(), 0);
                } else {
                    since += 1;
                    if since >= stall {
                        break;
                    }
                }
            }
            for &(i, frm) in seq[best_len..].iter().rev() {
                mv(s, h, g, i, frm);
            }
            if best_len == 0 {
                break;
            }
        }
    }
}

/// Single moves to the node saving the most host visits, then swaps between full nodes.
fn refine(s: &mut Search, h: &mut Hyper, g: &Graph, passes: i64) {
    let (eps, n, kk) = (h.eps, s.a.len(), s.k);
    for _ in 0..passes.max(0) {
        let mut changed = 0;
        for i in 0..n {
            let src = s.a[i];
            if s.a[i] == s.a0[i] && s.moved() >= s.budget {
                continue;
            }
            let gain = &h.g[i * kk..(i + 1) * kk];
            let ks: Vec<usize> = (0..kk)
                .filter(|&t| t != src && s.elig(i, t) && s.cnt[t] < s.q[t] && gain[t] > eps)
                .filter(|&t| s.load_ok(t, s.ld[t] + s.load[i], s.rel(src).max(s.rel(t))))
                .collect();
            if let Some(dst) = graphplace_argmax(&ks, gain) {
                mv(s, h, g, i, dst);
                changed += 1;
            }
        }
        for i in 0..n {
            let src = s.a[i];
            let gain: Vec<f64> = h.g[i * kk..(i + 1) * kk].to_vec();
            let mut full: Vec<usize> = (0..kk)
                .filter(|&t| s.elig(i, t) && s.cnt[t] >= s.q[t] && gain[t] > eps)
                .collect();
            if full.is_empty() {
                continue;
            }
            full.sort_by(|&x, &y| {
                (-gain[x])
                    .partial_cmp(&-gain[y])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut done = false;
            for &dst in full.iter().take(3) {
                let fi = s.a[i] == s.a0[i];
                let js: Vec<usize> = (0..n)
                    .filter(|&j| s.a[j] == dst && s.elig(j, src))
                    .filter(|&j| s.moved() + (fi || s.a[j] == s.a0[j]) as usize <= s.budget)
                    .collect();
                if js.is_empty() {
                    continue;
                }
                let worst = max_py(s.rel(src), s.rel(dst));
                // Upper bound: moving i first can only lower a same-layer partner's gain.
                let tot: Vec<f64> = js
                    .iter()
                    .map(|&j| {
                        let ok = s.load_ok(src, s.ld[src] - s.load[i] + s.load[j], worst)
                            && s.load_ok(dst, s.ld[dst] + s.load[i] - s.load[j], worst);
                        if ok {
                            gain[dst] + h.g[j * kk + src]
                        } else {
                            f64::NEG_INFINITY
                        }
                    })
                    .collect();
                let mut order: Vec<usize> = (0..js.len()).collect();
                order.sort_by(|&x, &y| {
                    (-tot[x])
                        .partial_cmp(&-tot[y])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                let mut tried = 0;
                for b in order {
                    if !gt(tot[b], eps) {
                        break;
                    }
                    let j = js[b];
                    if h.vlayer[j] != h.vlayer[i] {
                        // other layer: no shared sets, exact
                        mv(s, h, g, i, dst);
                        mv(s, h, g, j, src);
                        done = true;
                        break;
                    }
                    if tried >= SWAP_TRIES {
                        continue;
                    }
                    tried += 1;
                    mv(s, h, g, i, dst);
                    if gain[dst] + h.g[j * kk + src] > eps {
                        mv(s, h, g, j, src);
                        done = true;
                        break;
                    }
                    mv(s, h, g, i, src); // no gain after all: back
                }
                if done {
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

/// First maximum of `gain` over `ks`.
fn graphplace_argmax(ks: &[usize], gain: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for &k in ks {
        if best.map_or(true, |b| gain[k] > gain[b]) {
            best = Some(k);
        }
    }
    best
}

fn pairs(
    expert_ids: &[String],
    nodes: &BTreeMap<i64, NodeSpec>,
    stats: Option<&Merged>,
    start: &HashMap<String, i64>,
    opts: &Options,
) -> (BTreeMap<String, i64>, Report) {
    let (out, rep) = graphplace::solve(expert_ids, nodes, stats, start, opts);
    (
        out,
        Report {
            solver: Some("pairs".into()),
            ..rep
        },
    )
}

/// Expert -> node for one group, minimising hosts per sampled top-k set (see the module doc).
/// Same arguments and report as `graphplace::solve`, plus `solver` and `hosts_per_set*`.
pub fn solve(
    expert_ids: &[String],
    nodes: &BTreeMap<i64, NodeSpec>,
    stats: Option<&Merged>,
    start: &HashMap<String, i64>,
    opts: &Options,
) -> (BTreeMap<String, i64>, Report) {
    let st = match stats {
        Some(st)
            if !expert_ids.is_empty()
                && nodes.len() >= 2
                && !st.empty()
                && !st.edges.is_empty() =>
        {
            st
        }
        _ => return pairs(expert_ids, nodes, stats, start, opts),
    };
    let su = Setup::new(expert_ids, nodes, start, opts);
    let k = su.nids.len();
    let mut h = Hyper::new(&su.eids, st, &su.a0, k);
    if h.layers.is_empty() {
        return pairs(expert_ids, nodes, stats, start, opts);
    }
    let g = Graph::new(&su.eids, st, opts.cross_weight);
    let mut s = su.search(&g, opts.load_slack);
    let (c0, total, lam0) = h.cost();
    s.repair(&g);
    h.rebuild(&s.a);
    refine(&mut s, &mut h, &g, opts.passes);
    fm(&mut s, &mut h, &g, opts.passes);
    refine(&mut s, &mut h, &g, opts.passes);
    if g.has_cross() {
        s.align(&g, 4); // whole per-layer blocks change node: lambda is unchanged
        h.rebuild(&s.a);
        refine(&mut s, &mut h, &g, opts.passes);
    }
    let (c, _, lam) = h.cost();
    let gain = (0..su.eids.len())
        .filter(|&i| s.a[i] != su.a0[i])
        .map(|i| (su.eids[i].clone(), py_round(-h.g[i * k + su.a0[i]], 3)))
        .collect();
    let mut plan = su.plan(&s, &g, gain);
    plan.hosts_per_set = Some(py_round(lam, 4));
    plan.hosts_per_set_start = Some(py_round(lam0, 4));
    plan.objective = py_round(total - c, 2);
    plan.objective_start = py_round(total - c0, 2);
    plan.total_weight = py_round(total, 2);
    plan.improvement = if total != 0.0 {
        py_round((c0 - c) / total, 4)
    } else {
        0.0
    };
    (
        su.assignment(&s.a),
        Report {
            solver: Some("hosts".into()),
            plan: Some(plan),
            skipped: None,
        },
    )
}
