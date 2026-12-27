// SPDX-License-Identifier: AGPL-3.0-only
//! Routing statistics for co-activation placement (graphplace.rs, hyperplace.rs): the recorder on
//! the token node (`RoutingStats`, `brahma._native.RoutingStats`) and the merge on the coordinator.
//!
//! Each node exports, per routed layer, how often each expert fired (`act`), the heaviest pairs of
//! experts picked for the same token (`co`, upper triangle) and the heaviest transitions from an
//! expert of one routed layer to one of the next (`cross`), plus a uniform sample of whole top-k
//! sets per layer (`edges`: `{"weight", "sets"}`, each set standing for `weight` tokens).
//! `merge` sums the well-formed exports into dense tables ([`Merged`]); an export with a wrong
//! shape, an index out of range, a count that is not a finite non-negative number, a repeated
//! expert in a set, or more pairs or sets than an export may carry is skipped whole, so a bad
//! export only changes where experts run, never what they compute. Each layer keeps at most
//! `MAX_MERGED_EDGES` sets from all sources: past that a weighted sample without replacement,
//! drawn with numpy's generator seeded by the layer (PCG64 and SeedSequence are ported here
//! bit for bit), so every coordinator draws the same sample from the same exports.
//!
//! `export_snapshot` turns a node's own counts ([`Snapshot`]) into the same JSON, so
//! `merge_with_snapshot` folds the node's counts in with its peers'.
//!
//! The recorder ([`RoutingStats`], `brahma._native.RoutingStats` on the token node): per routed
//! layer, how often each expert fired, how often two experts fired for the same token (the
//! per-layer co-activation graph), and how often expert i in one routed layer was followed by
//! expert j in the next routed layer (the cross-layer graph). Besides those counts, each layer
//! keeps a uniform sample of whole top-k sets (the hyperedges the placement minimises hosts over,
//! hyperplace.rs): at most `edges_per_layer` sets per layer, reservoir-sampled, halved in weight
//! with the counts. A layer's sample is shuffled on export on its own, so a row at one layer and
//! a row at another are not the same token. No token ids, positions, text or tensors are stored;
//! a short buffer holds the expert ids of at most `flush_tokens` tokens before they are folded
//! into the counts and samples. One forward pass records through a [`Pass`] (`on_layer` per
//! routed layer, then [`RoutingStats::add_pass`]).
//!
//! Memory is bounded. The counts are dense float32 tables, layers x experts^2 each. If both tables
//! would exceed `max_mb`, only the per-layer table is kept; if that alone would, nothing is
//! recorded. Every `half_life` tokens all counts halve, so the statistics follow current traffic
//! and stay small numbers. `--routing-stats off` turns recording off.
//!
//! Per-model routing profiles ([`save_profile`], [`load_profile`]) store activation frequencies
//! as JSON: `{"version": 1, "layers", "experts", "freq": {"<layer>.<expert>": count}}`.
//!
//! The arithmetic follows numpy: the same order of additions (pairwise for whole-array sums),
//! Python's `round`, numpy's `Generator.choice` and `permutation`.

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

use crate::placement::py_round;

/// export: the heaviest pairs per layer and table
pub const MAX_PAIRS_PER_LAYER: usize = 4096;
/// export: all layers together
pub const MAX_EXPORT_PAIRS: usize = 200_000;
pub const MAX_COUNT: f64 = 1e12;
/// export: sets over all layers together
pub const MAX_EXPORT_EDGES: usize = 49_152;
/// merge: sets kept per layer from all sources
pub const MAX_MERGED_EDGES: usize = 2048;

/// Counts merged from several exports, dense, for the solvers. `act` is [layers, experts],
/// `co` and `cross` [layers, experts, experts], row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Merged {
    pub layers: usize,
    pub experts: usize,
    pub act: Vec<f64>,
    pub co: Vec<f64>,
    pub cross: Vec<f64>,
    pub tokens: f64,
    pub sources: usize,
    /// layer -> (sampled top-k sets, each sorted; the tokens each stands for)
    pub edges: EdgeSets,
}

impl Merged {
    pub fn new(layers: usize, experts: usize) -> Merged {
        Merged {
            layers,
            experts,
            act: vec![0.0; layers * experts],
            co: vec![0.0; layers * experts * experts],
            cross: vec![0.0; layers * experts * experts],
            tokens: 0.0,
            sources: 0,
            edges: BTreeMap::new(),
        }
    }

    pub fn empty(&self) -> bool {
        self.tokens <= 0.0 || !self.co.iter().any(|&x| x != 0.0)
    }

    pub fn act(&self, l: usize, e: usize) -> f64 {
        self.act[l * self.experts + e]
    }

    pub fn co(&self, l: usize, i: usize, j: usize) -> f64 {
        self.co[(l * self.experts + i) * self.experts + j]
    }

    pub fn cross(&self, l: usize, i: usize, j: usize) -> f64 {
        self.cross[(l * self.experts + i) * self.experts + j]
    }
}

// -- numpy's arithmetic -------------------------------------------------------------------------

/// `np.sum` of a contiguous float64 array: numpy's pairwise summation (blocks of 128, eight
/// accumulators).
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// `np.mean` of a float64 array.
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// numpy's `default_rng(seed)`: PCG64 (XSL-RR) seeded through SeedSequence.
pub struct NpRng {
    state: u128,
    inc: u128,
    cached: Option<u32>,
}

const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

impl NpRng {
    pub fn new(seed: u64) -> NpRng {
        let words = seed_sequence(seed);
        let s = ((words[0] as u128) << 64) | words[1] as u128;
        let i = ((words[2] as u128) << 64) | words[3] as u128;
        let mut r = NpRng {
            state: 0,
            inc: (i << 1) | 1,
            cached: None,
        };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if let Some(v) = self.cached.take() {
            return v;
        }
        let v = self.next_u64();
        self.cached = Some((v >> 32) as u32);
        v as u32
    }

    /// `Generator.random()`: a double in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// numpy's `random_interval`: uniform in 0..=max by masked rejection.
    fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        loop {
            let v = if max <= 0xffff_ffff {
                (self.next_u32() as u64) & mask
            } else {
                self.next_u64() & mask
            };
            if v <= max {
                return v;
            }
        }
    }

    /// `Generator.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut out: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            out.swap(i, j);
        }
        out
    }

    /// `Generator.choice(n, size, replace=False, p=p)`, in draw order. None where numpy raises
    /// (fewer positive weights than `size`).
    pub fn choice_weighted(&mut self, p: &[f64], size: usize) -> Option<Vec<usize>> {
        if p.iter().filter(|&&x| x > 0.0).count() < size {
            return None;
        }
        let mut p = p.to_vec();
        let mut found: Vec<usize> = Vec::with_capacity(size);
        while found.len() < size {
            let x: Vec<f64> = (0..size - found.len()).map(|_| self.random()).collect();
            for &f in &found {
                p[f] = 0.0;
            }
            let mut cdf = Vec::with_capacity(p.len());
            let mut acc = 0.0;
            for &v in &p {
                acc += v;
                cdf.push(acc);
            }
            let last = *cdf.last()?;
            for c in &mut cdf {
                *c /= last;
            }
            // searchsorted(side="right"), then the first occurrence of each value, in draw order
            let mut seen = std::collections::HashSet::new();
            for &u in &x {
                let k = cdf.partition_point(|&c| c <= u);
                if seen.insert(k) {
                    found.push(k);
                }
            }
        }
        Some(found)
    }
}

/// SeedSequence(seed).generate_state(4, uint64).
fn seed_sequence(seed: u64) -> [u64; 4] {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_L: u32 = 0xca01_f9dd;
    const MIX_R: u32 = 0x4973_f715;
    let entropy: Vec<u32> = if seed >> 32 == 0 {
        vec![seed as u32]
    } else {
        vec![seed as u32, (seed >> 32) as u32]
    };
    let mut hc = INIT_A;
    let mut hashmix = |v: u32| {
        let mut v = v ^ hc;
        hc = hc.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hc);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for s in 0..4 {
        for d in 0..4 {
            if s != d {
                let h = hashmix(pool[s]);
                pool[d] = mix(pool[d], h);
            }
        }
    }
    let mut hb = INIT_B;
    let mut w = [0u32; 8];
    for (i, out) in w.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hb;
        hb = hb.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hb);
        *out = v ^ (v >> 16);
    }
    [0, 1, 2, 3].map(|i| w[2 * i] as u64 | (w[2 * i + 1] as u64) << 32)
}

// -- export ------------------------------------------------------------------------------------

/// A node's counts and samples ([`RoutingStats::snapshot`]). Tables are float32,
/// row-major: `act` [layers, experts], `co` and `cross` [layers, experts, experts]; `edges`
/// [layers, cap, k] expert ids (-1 empty), with `k`.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub layers: usize,
    pub experts: usize,
    pub tokens: f64,
    pub act: Vec<f32>,
    pub co: Vec<f32>,
    pub cross: Option<Vec<f32>>,
    /// (cap, k, ids)
    pub edges: Option<(usize, usize, Vec<i64>)>,
    pub edge_n: Vec<i64>,
    pub edge_seen: Vec<f64>,
    pub seed: u64,
}

/// JSON-safe counts from a snapshot ([`RoutingStats::export`]): per-expert activations and,
/// per layer, the heaviest pairs and a shuffled sample of top-k sets.
pub fn export_snapshot(snap: Option<&Snapshot>, max_pairs: usize) -> Value {
    let Some(s) = snap else {
        return json!({"on": false});
    };
    let (l_n, e_n) = (s.layers, s.experts);
    let mut rng = NpRng::new(s.seed);
    let tables = if s.cross.is_some() { 2 } else { 1 };
    let per = max_pairs
        .min(MAX_EXPORT_PAIRS / (l_n * tables).max(1))
        .max(1);
    let act: Vec<Value> = (0..l_n)
        .map(|l| {
            let row = &s.act[l * e_n..(l + 1) * e_n];
            Value::from(
                row.iter()
                    .map(|&v| py_round(v as f64, 2))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let (mut co, mut cross) = (Map::new(), Map::new());
    for l in 0..l_n {
        if !s.act[l * e_n..(l + 1) * e_n].iter().any(|&v| v > 0.0) {
            continue;
        }
        let t = &s.co[l * e_n * e_n..(l + 1) * e_n * e_n];
        let mut w = Vec::new();
        let mut ij = Vec::new();
        for i in 0..e_n {
            for j in i + 1..e_n {
                w.push(t[i * e_n + j]);
                ij.push((i, j));
            }
        }
        co.insert(l.to_string(), top_pairs(&w, &ij, per));
        if let Some(c) = &s.cross {
            let t = &c[l * e_n * e_n..(l + 1) * e_n * e_n];
            if t.iter().any(|&v| v > 0.0) {
                let ij: Vec<(usize, usize)> = (0..e_n * e_n).map(|r| (r / e_n, r % e_n)).collect();
                cross.insert(l.to_string(), top_pairs(t, &ij, per));
            }
        }
    }
    let mut out = json!({"on": true, "layers": l_n, "experts": e_n, "tokens": py_round(s.tokens, 2),
                         "act": act, "co": co, "cross": cross});
    if let Some((cap_n, k, ids)) = &s.edges {
        let filled = s.edge_n.iter().filter(|&&n| n > 0).count();
        let cap = (MAX_EXPORT_EDGES / filled.max(1)).max(1);
        let mut edges = Map::new();
        for l in 0..l_n {
            let n = s.edge_n[l];
            if n <= 0 {
                continue;
            }
            let n = n as usize;
            let row = |r: usize| -> Vec<i64> {
                let o = (l * cap_n + r) * k;
                ids[o..o + k].to_vec()
            };
            let order: Vec<usize> = rng.permutation(n).into_iter().take(cap).collect();
            let sets: Vec<Vec<i64>> = order.iter().map(|&r| row(r)).collect();
            edges.insert(
                l.to_string(),
                json!({"weight": py_round(s.edge_seen[l] / sets.len() as f64, 4), "sets": sets}),
            );
        }
        out["edges"] = Value::Object(edges);
    }
    out
}

/// The `n` heaviest positive entries of `w` as `[i, j, w]`, heaviest first; equal weights in index
/// order (torch's `topk` leaves their order open).
pub fn top_pairs(w: &[f32], ij: &[(usize, usize)], n: usize) -> Value {
    let mut idx: Vec<usize> = (0..w.len()).filter(|&r| w[r] > 0.0).collect();
    if idx.is_empty() {
        return json!([]);
    }
    idx.sort_by(|&a, &b| w[b].partial_cmp(&w[a]).unwrap_or(std::cmp::Ordering::Equal));
    idx.truncate(n);
    Value::from(
        idx.into_iter()
            .map(|r| json!([ij[r].0, ij[r].1, py_round(w[r] as f64, 2)]))
            .collect::<Vec<_>>(),
    )
}

// -- merge -------------------------------------------------------------------------------------

/// A count from an export: a finite non-negative number (not a bool), capped at `MAX_COUNT`.
pub fn count(v: Option<&Value>) -> Option<f64> {
    let x = v?.as_f64()?;
    if !x.is_finite() || x < 0.0 {
        return None;
    }
    Some(x.min(MAX_COUNT))
}

/// Python's truthiness of a JSON value.
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|x| x != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python's `v == n` for a JSON value and an int.
fn equals(v: Option<&Value>, n: usize) -> bool {
    match v {
        Some(Value::Bool(b)) => *b as usize == n,
        Some(Value::Number(x)) => match x.as_u64() {
            Some(u) => u == n as u64,
            None => x.as_f64() == Some(n as f64),
        },
        _ => false,
    }
}

/// A JSON int that is not a bool (Python's `isinstance(x, int)` on parsed JSON).
fn int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => Some(n.as_i64().unwrap_or(i64::MAX)),
        _ => None,
    }
}

/// A layer key: decimal digits naming a layer below `layers`.
fn layer_key(k: &str, layers: usize) -> Option<usize> {
    if k.is_empty() || !k.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    k.parse::<usize>().ok().filter(|&l| l < layers)
}

/// Sampled top-k sets and the tokens each stands for.
pub type Sample = (Vec<Vec<usize>>, Vec<f64>);
pub type EdgeSets = BTreeMap<usize, Sample>;

/// An export's sampled top-k sets: {layer: (sets, weights)}; None if malformed. Every set has the
/// same size k (1 <= k < experts) and distinct expert ids in range.
pub fn edge_sets(d: Option<&Value>, layers: usize, experts: usize) -> Option<EdgeSets> {
    let d = match d {
        None | Some(Value::Null) => return Some(BTreeMap::new()),
        Some(Value::Object(o)) if o.len() <= layers => o,
        _ => return None,
    };
    let (mut out, mut total, mut k) = (BTreeMap::new(), 0usize, 0usize);
    for (key, v) in d {
        let l = layer_key(key, layers)?;
        let v = v.as_object()?;
        let w = count(v.get("weight"))?;
        let sets = v.get("sets")?.as_array()?;
        if sets.is_empty() {
            return None;
        }
        total += sets.len();
        if total > MAX_EXPORT_EDGES {
            return None;
        }
        let mut rows = Vec::with_capacity(sets.len());
        for r in sets {
            let r = r.as_array()?;
            if r.is_empty() {
                return None;
            }
            rows.push(r.iter().map(int).collect::<Option<Vec<i64>>>()?);
        }
        if k == 0 {
            k = rows[0].len();
        }
        if !(0 < k && k < experts) || rows.iter().any(|r| r.len() != k) {
            return None;
        }
        let mut sorted = Vec::with_capacity(rows.len());
        for mut r in rows {
            if r.iter().any(|&x| x < 0 || x >= experts as i64) {
                return None;
            }
            r.sort_unstable();
            if r.windows(2).any(|p| p[0] == p[1]) {
                return None;
            }
            sorted.push(r.into_iter().map(|x| x as usize).collect::<Vec<_>>());
        }
        let n = sorted.len();
        out.insert(l, (sorted, vec![w; n]));
    }
    Some(out)
}

/// An export's pair table ([layers, experts, experts]); mirrored when `sym`. None if malformed.
pub fn pairs(d: Option<&Value>, layers: usize, experts: usize, sym: bool) -> Option<Vec<f64>> {
    let mut out = vec![0.0; layers * experts * experts];
    let d = match d {
        None | Some(Value::Null) => return Some(out),
        Some(Value::Object(o)) => o,
        _ => return None,
    };
    if d.len() > layers {
        return None;
    }
    let mut total = 0;
    for (k, rows) in d {
        let l = layer_key(k, layers)?;
        let rows = rows.as_array()?;
        total += rows.len();
        if total > MAX_EXPORT_PAIRS {
            return None;
        }
        for r in rows {
            let r = r.as_array()?;
            if r.len() != 3 {
                return None;
            }
            let (i, j) = (int(&r[0])?, int(&r[1])?);
            if !(0..experts as i64).contains(&i) || !(0..experts as i64).contains(&j) {
                return None;
            }
            let w = count(Some(&r[2]))?;
            if sym && i == j {
                return None;
            }
            let (i, j) = (i as usize, j as usize);
            out[(l * experts + i) * experts + j] += w;
            if sym {
                out[(l * experts + j) * experts + i] += w;
            }
        }
    }
    Some(out)
}

/// Sum the well-formed exports for a model of `layers` x `experts`; anything else is skipped.
pub fn merge(exports: &[Value], layers: usize, experts: usize) -> Merged {
    let mut m = Merged::new(layers, experts);
    let mut parts: BTreeMap<usize, Vec<Sample>> = BTreeMap::new();
    for d in exports {
        let Some(o) = d.as_object() else { continue };
        if !truthy(o.get("on"))
            || !equals(o.get("layers"), layers)
            || !equals(o.get("experts"), experts)
        {
            continue;
        }
        let Some(tokens) = count(o.get("tokens")) else {
            continue;
        };
        let Some(act) = o.get("act").and_then(Value::as_array) else {
            continue;
        };
        if act.len() != layers
            || act
                .iter()
                .any(|r| r.as_array().map(Vec::len) != Some(experts))
        {
            continue;
        }
        let a: Vec<f64> = act
            .iter()
            .flat_map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| count(Some(v)).unwrap_or(0.0))
            })
            .collect();
        let co = pairs(o.get("co"), layers, experts, true);
        let cross = pairs(o.get("cross"), layers, experts, false);
        let edges = edge_sets(o.get("edges"), layers, experts);
        let (Some(co), Some(cross), Some(edges)) = (co, cross, edges) else {
            continue;
        };
        for (l, sw) in edges {
            parts.entry(l).or_default().push(sw);
        }
        for (x, y) in m.act.iter_mut().zip(&a) {
            *x += y;
        }
        for (x, y) in m.co.iter_mut().zip(&co) {
            *x += y;
        }
        for (x, y) in m.cross.iter_mut().zip(&cross) {
            *x += y;
        }
        m.tokens += tokens;
        m.sources += 1;
    }
    for (l, ps) in parts {
        let k = ps[0].0[0].len(); // one top-k per model
        let (mut sets, mut w) = (Vec::new(), Vec::new());
        for (s, x) in ps.into_iter().filter(|(s, _)| s[0].len() == k) {
            sets.extend(s);
            w.extend(x);
        }
        let mut sum = np_sum(&w);
        if sets.len() > MAX_MERGED_EDGES && sum > 0.0 {
            // a weighted sample; each kept set stands for more tokens
            let p: Vec<f64> = w.iter().map(|x| x / sum).collect();
            let mut rng = NpRng::new(l as u64); // the same exports give the same sample
            match rng.choice_weighted(&p, MAX_MERGED_EDGES) {
                Some(mut keep) => {
                    keep.sort_unstable();
                    sets = keep.iter().map(|&i| sets[i].clone()).collect();
                    w = vec![sum / MAX_MERGED_EDGES as f64; MAX_MERGED_EDGES];
                }
                None => {
                    // numpy raises here (fewer positive weights than the sample): keep those
                    let keep: Vec<usize> = (0..w.len()).filter(|&i| w[i] > 0.0).collect();
                    sets = keep.iter().map(|&i| sets[i].clone()).collect();
                    w = keep.iter().map(|&i| w[i]).collect();
                }
            }
            sum = np_sum(&w);
        }
        if sum > 0.0 {
            m.edges.insert(l, (sets, w));
        }
    }
    m
}

/// `merge` of this node's own counts and peers' exports.
pub fn merge_with_snapshot(
    snap: Option<&Snapshot>,
    exports: &[Value],
    layers: usize,
    experts: usize,
) -> Merged {
    let mut all = vec![export_snapshot(snap, MAX_PAIRS_PER_LAYER)];
    all.extend(exports.iter().cloned());
    merge(&all, layers, experts)
}

// -- the recorder ------------------------------------------------------------------------------

/// one-hot elements per fold (tokens x routed layers x experts)
pub const FLUSH_ELEMENTS: usize = 2_000_000;
/// top-k sets sampled per layer (hyperplace.rs)
pub const EDGES_PER_LAYER: usize = 1024;
/// The fewest tokens between two halvings of the counts.
pub const MIN_HALF_LIFE: u64 = 1000;

/// What a node's `routing_calibrate` op routes through the mesh to fill its statistics (greedy, a
/// few tokens each; the text is discarded).
pub const CALIBRATION_PROMPTS: [&str; 16] = [
    "Why do leaves change colour in the autumn?",
    "Write a limerick about a forgetful robot.",
    "Name four everyday uses for baking soda.",
    "What is the tallest mountain in Africa, and how high is it?",
    "Explain how a refrigerator keeps food cold.",
    "Suggest two ways to sleep better at night.",
    "Write a Python function that reverses a string.",
    "Describe the life cycle of a butterfly in one paragraph.",
    "What is 17 times 23? Show your working.",
    "Translate 'good morning, how are you?' into Spanish and German.",
    "Name three causes of the French Revolution.",
    "How does a vaccine train the immune system?",
    "Write a polite email declining a meeting invitation.",
    "What is the difference between a list and a tuple in Python?",
    "Describe the plot of a mystery story in three sentences.",
    "Explain what inflation is to a ten-year-old.",
];

/// One forward pass's routing: `on_layer` per routed layer, then `RoutingStats::add_pass`.
#[derive(Default, Debug, Clone)]
pub struct Pass {
    layers: Vec<i64>,
    /// [tokens, k] per layer, row-major, layer after layer
    ids: Vec<i64>,
    /// (tokens, k) of the first layer kept
    shape: Option<(usize, usize)>,
    /// a layer of another shape was kept: the pass is not recorded
    ragged: bool,
}

impl Pass {
    /// Layer `layer`'s choices: `ids` is [tokens, k] row-major. A layer whose router picks as many
    /// experts as there are (a dense layer) is left out.
    pub fn on_layer(&mut self, experts: usize, layer: i64, tokens: usize, k: usize, ids: &[i64]) {
        if k >= experts || ids.len() != tokens * k {
            return;
        }
        match self.shape {
            None => self.shape = Some((tokens, k)),
            Some(s) if s != (tokens, k) => self.ragged = true,
            _ => {}
        }
        self.layers.push(layer);
        self.ids.extend_from_slice(ids);
    }

    /// The pass as `RoutingStats::add` takes it: (layers, [tokens, routed layers, k], tokens, k),
    /// or None when nothing (or layers of different shapes) was kept.
    fn path(&self) -> Option<(Vec<i64>, Vec<i64>, usize, usize)> {
        let (t, k) = self.shape?;
        if self.ragged {
            return None;
        }
        let r = self.layers.len();
        let mut path = vec![0i64; t * r * k];
        for (li, chunk) in self.ids.chunks(t * k).enumerate() {
            for tok in 0..t {
                let dst = (tok * r + li) * k;
                path[dst..dst + k].copy_from_slice(&chunk[tok * k..(tok + 1) * k]);
            }
        }
        Some((self.layers.clone(), path, t, k))
    }
}

/// One buffered pass: routed layers, [tokens, routed layers, k] ids, tokens, k.
type Buffered = (Vec<usize>, Vec<i64>, usize, usize);

/// The token node's routing statistics (see the module header).
pub struct RoutingStats {
    pub layers: usize,
    pub experts: usize,
    pub enabled: bool,
    pub cross_on: bool,
    pub half_life: u64,
    pub edge_cap: usize,
    rng: NpRng,
    act: Vec<f32>,
    co: Vec<f32>,
    cross: Option<Vec<f32>>,
    /// (k, [layers, edge_cap, k] sampled top-k sets, -1 empty)
    edges: Option<(usize, Vec<i64>)>,
    /// sets offered per layer (decayed with the counts)
    edge_seen: Vec<f64>,
    /// slots filled per layer
    edge_n: Vec<i64>,
    /// tokens folded in (decayed with the counts)
    pub tokens: f64,
    /// tokens recorded since start (not decayed)
    pub seen: u64,
    since_decay: u64,
    buf: Vec<Buffered>,
    buffered: usize,
}

impl RoutingStats {
    /// `seed`: the sampling's generator seed (None: from the OS).
    pub fn new(
        layers: usize,
        experts: usize,
        max_mb: f64,
        half_life: u64,
        enabled: bool,
        edges_per_layer: usize,
        seed: Option<u64>,
    ) -> RoutingStats {
        let table_mb = layers as f64 * (experts * experts) as f64 * 4.0 / 1048576.0;
        let mut s = RoutingStats {
            layers,
            experts,
            cross_on: enabled && 2.0 * table_mb <= max_mb,
            enabled: enabled && table_mb <= max_mb && experts >= 2,
            half_life: half_life.max(MIN_HALF_LIFE),
            edge_cap: edges_per_layer,
            rng: NpRng::new(seed.unwrap_or_else(rand::random)),
            act: Vec::new(),
            co: Vec::new(),
            cross: None,
            edges: None,
            edge_seen: Vec::new(),
            edge_n: Vec::new(),
            tokens: 0.0,
            seen: 0,
            since_decay: 0,
            buf: Vec::new(),
            buffered: 0,
        };
        s.reset();
        s
    }

    /// Forget every count and sample.
    pub fn reset(&mut self) {
        let (l, e) = (self.layers, self.experts);
        let on = self.enabled;
        self.act = if on { vec![0.0; l * e] } else { Vec::new() };
        self.co = if on { vec![0.0; l * e * e] } else { Vec::new() };
        self.cross = (on && self.cross_on).then(|| vec![0.0; l * e * e]);
        self.edges = None;
        self.edge_seen = vec![0.0; l];
        self.edge_n = vec![0; l];
        self.tokens = 0.0;
        self.seen = 0;
        self.since_decay = 0;
        self.buf.clear();
        self.buffered = 0;
    }

    /// Memory the tables and samples take (MB, two decimals).
    pub fn mb(&self) -> f64 {
        let n = self.act.len() + self.co.len() + self.cross.as_ref().map_or(0, Vec::len);
        let item = if self.experts < 32768 { 2 } else { 4 };
        let e = self.edges.as_ref().map_or(0, |(_, ids)| ids.len() * item);
        py_round((n * 4 + e) as f64 / 1048576.0, 2)
    }

    pub fn act(&self) -> &[f32] {
        &self.act
    }

    pub fn co(&self) -> &[f32] {
        &self.co
    }

    pub fn cross(&self) -> Option<&[f32]> {
        self.cross.as_deref()
    }

    /// (k, [layers, edge_cap, k] sampled sets) once a set was sampled.
    pub fn edges(&self) -> Option<(usize, &[i64])> {
        self.edges.as_ref().map(|(k, v)| (*k, v.as_slice()))
    }

    pub fn edge_n(&self) -> &[i64] {
        &self.edge_n
    }

    pub fn edge_seen(&self) -> &[f64] {
        &self.edge_seen
    }

    /// A pass to record into, or None when recording is off.
    pub fn pass(&self) -> Option<Pass> {
        self.enabled.then(Pass::default)
    }

    /// Record a finished pass (nothing when its layers had different shapes).
    pub fn add_pass(&mut self, p: &Pass) {
        if let Some((layers, path, t, k)) = p.path() {
            self.add(&layers, &path, t, k);
        }
    }

    /// `path`: [tokens, layers.len(), k] expert ids, one row per token. A pass naming a layer or
    /// an expert out of range is not recorded.
    pub fn add(&mut self, layers: &[i64], path: &[i64], tokens: usize, k: usize) {
        if !self.enabled || path.is_empty() || layers.is_empty() {
            return;
        }
        if path.len() != tokens * layers.len() * k {
            return;
        }
        if layers.iter().any(|&l| l < 0 || l as usize >= self.layers) {
            return;
        }
        if path.iter().any(|&e| e < 0 || e as usize >= self.experts) {
            return;
        }
        let layers: Vec<usize> = layers.iter().map(|&l| l as usize).collect();
        let routed = layers.len();
        self.buf.push((layers, path.to_vec(), tokens, k));
        self.buffered += tokens;
        self.seen += tokens as u64;
        if self.buffered >= self.flush_tokens(routed) {
            self.fold();
        }
    }

    /// Tokens buffered before a fold, for passes over `routed` layers.
    pub fn flush_tokens(&self, routed: usize) -> usize {
        (FLUSH_ELEMENTS / (routed * self.experts).max(1)).max(8)
    }

    /// Fold the buffered passes into the counts and samples.
    pub fn flush(&mut self) {
        self.fold();
    }

    fn fold(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        self.buffered = 0;
        // passes over the same layers together, in the order they first came
        let mut groups: Vec<(Vec<usize>, usize, Vec<i64>, usize)> = Vec::new();
        for (layers, path, t, k) in buf {
            match groups.iter_mut().find(|g| g.0 == layers && g.1 == k) {
                Some(g) => {
                    g.2.extend(path);
                    g.3 += t;
                }
                None => groups.push((layers, k, path, t)),
            }
        }
        for (layers, k, path, t) in groups {
            let step = self.flush_tokens(layers.len());
            let row = layers.len() * k;
            let mut s = 0;
            while s < t {
                let n = step.min(t - s);
                let chunk = &path[s * row..(s + n) * row];
                self.count(&layers, chunk, n, k);
                self.sample(&layers, chunk, n, k);
                self.tokens += n as f64;
                self.since_decay += n as u64;
                s += n;
            }
        }
        while self.since_decay >= self.half_life {
            self.since_decay -= self.half_life;
            for t in [Some(&mut self.act), Some(&mut self.co), self.cross.as_mut()]
                .into_iter()
                .flatten()
            {
                for x in t.iter_mut() {
                    *x *= 0.5;
                }
            }
            self.tokens /= 2.0;
            for x in self.edge_seen.iter_mut() {
                *x /= 2.0; // newer sets replace sampled ones twice as often
            }
        }
    }

    /// Activations, same-token pairs and next-routed-layer transitions of `n` tokens.
    fn count(&mut self, layers: &[usize], chunk: &[i64], n: usize, k: usize) {
        let e = self.experts;
        let r = layers.len();
        let uniq = |ids: &[i64]| -> Vec<usize> {
            let mut u: Vec<usize> = ids.iter().map(|&x| x as usize).collect();
            u.sort_unstable();
            u.dedup();
            u
        };
        for tok in 0..n {
            let sets: Vec<Vec<usize>> = (0..r)
                .map(|ri| uniq(&chunk[(tok * r + ri) * k..(tok * r + ri + 1) * k]))
                .collect();
            for (ri, &l) in layers.iter().enumerate() {
                let set = &sets[ri];
                for &i in set {
                    self.act[l * e + i] += 1.0;
                    for &j in set {
                        self.co[(l * e + i) * e + j] += 1.0;
                    }
                }
                if let (Some(cross), Some(next)) = (self.cross.as_mut(), sets.get(ri + 1)) {
                    for &i in set {
                        for &j in next {
                            cross[(l * e + i) * e + j] += 1.0;
                        }
                    }
                }
            }
        }
    }

    /// Reservoir-sample each layer's top-k sets (Algorithm R): the first `edge_cap` fill the
    /// slots, each later one replaces a random slot with probability cap / its index.
    fn sample(&mut self, layers: &[usize], chunk: &[i64], n: usize, k: usize) {
        let cap = self.edge_cap;
        if cap == 0 {
            return;
        }
        if self.edges.as_ref().map(|e| e.0) != Some(k) {
            self.edges = Some((k, vec![-1; self.layers * cap * k]));
            self.edge_n.iter_mut().for_each(|x| *x = 0);
            self.edge_seen.iter_mut().for_each(|x| *x = 0.0);
        }
        let r = layers.len();
        let Some((_, edges)) = self.edges.as_mut() else {
            return;
        };
        for (ri, &l) in layers.iter().enumerate() {
            let seen = self.edge_seen[l];
            let filled = self.edge_n[l] as usize;
            let take = (cap - filled).min(n);
            let set = |tok: usize| -> Vec<i64> {
                let mut s = chunk[(tok * r + ri) * k..(tok * r + ri + 1) * k].to_vec();
                s.sort_unstable();
                s
            };
            for tok in 0..take {
                let o = (l * cap + filled + tok) * k;
                edges[o..o + k].copy_from_slice(&set(tok));
            }
            self.edge_n[l] = (filled + take) as i64;
            for (i, tok) in (take..n).enumerate() {
                let pos = seen + take as f64 + i as f64; // the set's index in the stream
                let j = (self.rng.random() * (pos + 1.0)) as usize;
                if j < cap {
                    let o = (l * cap + j) * k;
                    edges[o..o + k].copy_from_slice(&set(tok));
                }
            }
            self.edge_seen[l] = seen + n as f64;
        }
    }

    /// `{"on", "cross_layer", "tokens", "seen", "mb"}`
    pub fn summary(&self) -> Value {
        json!({"on": self.enabled, "cross_layer": self.cross.is_some(),
               "tokens": py_round(self.tokens, 0) as i64, "seen": self.seen,
               "mb": if self.enabled { self.mb() } else { 0.0 }})
    }

    /// A copy of the counts and samples (after a flush), or None when recording is off.
    pub fn snapshot(&mut self) -> Option<Snapshot> {
        self.fold();
        if !self.enabled {
            return None;
        }
        let edges = self
            .edges
            .as_ref()
            .map(|(k, ids)| (self.edge_cap, *k, ids.clone()));
        Some(Snapshot {
            layers: self.layers,
            experts: self.experts,
            tokens: self.tokens,
            act: self.act.clone(),
            co: self.co.clone(),
            cross: self.cross.clone(),
            edges,
            edge_n: self.edge_n.clone(),
            edge_seen: self.edge_seen.clone(),
            seed: self.rng.next_u64() >> 1,
        })
    }

    /// The export the coordinator merges (`routing_stats`), or `{"on": false}`.
    pub fn export(&mut self, max_pairs: usize) -> Value {
        let s = self.snapshot();
        export_snapshot(s.as_ref(), max_pairs)
    }
}

/// Save a routing profile (activation counts) from a snapshot, atomically. -> false (and no
/// file) without a snapshot, when every count is zero, or when the write failed.
pub fn save_profile(path: &std::path::Path, snap: Option<&Snapshot>) -> bool {
    let Some(s) = snap else {
        return false;
    };
    if !s.act.iter().any(|&v| v != 0.0) {
        return false;
    }
    let mut freq = Map::new();
    for l in 0..s.layers {
        for e in 0..s.experts {
            let v = s.act[l * s.experts + e] as f64;
            if v > 0.0 {
                freq.insert(format!("{l}.{e}"), json!(v));
            }
        }
    }
    let body = json!({"version": 1, "layers": s.layers, "experts": s.experts, "freq": freq});
    let dir = match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    let name = path.file_name().map_or("profile".into(), |n| n.to_owned());
    let tmp = dir.join(format!(
        ".{}.{:016x}.tmp",
        name.to_string_lossy(),
        rand::random::<u64>()
    ));
    let ok = std::fs::write(&tmp, body.to_string()).is_ok() && std::fs::rename(&tmp, path).is_ok();
    if !ok {
        let _ = std::fs::remove_file(&tmp);
    }
    ok
}

/// A routing profile's `"<layer>.<expert>"` -> count, or None when the file is missing, not
/// JSON, of another version, or any key or count is out of range.
pub fn load_profile(path: &std::path::Path) -> Option<BTreeMap<String, f64>> {
    let text = std::fs::read_to_string(path).ok()?;
    let data: Value = serde_json::from_str(&text).ok()?;
    let strict_int = |v: Option<&Value>| -> Option<i64> {
        match v? {
            Value::Number(n) if n.is_i64() || n.is_u64() => n.as_i64(),
            _ => None,
        }
    };
    if strict_int(data.get("version"))? != 1 {
        return None;
    }
    let layers = strict_int(data.get("layers"))?;
    let experts = strict_int(data.get("experts"))?;
    if layers < 0 || experts < 0 {
        return None;
    }
    let mut out = BTreeMap::new();
    for (key, val) in data.get("freq")?.as_object()? {
        let (l, e) = key.split_once('.')?;
        if e.contains('.') {
            return None;
        }
        let (l, e): (i64, i64) = (l.trim().parse().ok()?, e.trim().parse().ok()?);
        if !(0..layers).contains(&l) || !(0..experts).contains(&e) {
            return None;
        }
        let x = match val {
            Value::Number(n) => n.as_f64()?,
            _ => return None,
        };
        if !x.is_finite() || x < 0.0 {
            return None;
        }
        out.insert(key.clone(), x);
    }
    Some(out)
}
