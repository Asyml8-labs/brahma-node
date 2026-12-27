// SPDX-License-Identifier: AGPL-3.0-only
//! Co-activation edges as hexastore facts, and the partition's statistics read back from them.
//!
//! The coordinator merges the routing statistics its members record (routestats.rs) and writes
//! the heaviest edges into the sharded hexastore, next to the model graph's `bm:hostedOn` facts,
//! so the graph the partition works from is durable (it survives a coordinator restart),
//! replicated with the rest of the store, and open to the graph explorer and the reasoner:
//!
//! ```text
//! <m>:coact/L3.E5~L3.E9  rdf:type bm:CoActivation ; bm:edgeOf <m>:L3.E5, <m>:L3.E9 ; bm:rate "0.0417"
//! <m>:follows/L3.E5~L4.E2  rdf:type bm:Follows ; bm:edgeFrom <m>:L3.E5 ; bm:edgeTo <m>:L4.E2 ; bm:rate "0.0313"
//! <m>:L3.E5  bm:activationRate "0.25"
//! <m>:model  bm:routedTokens "4096"
//! ```
//!
//! A rate is per routed token, snapped to steps of 2^(1/4), so a fact is rewritten only when its
//! rate moves by a step, and the token count is rounded up to a power of two. Per layer, the
//! heaviest pairs of each kind are kept (`edges_per_layer`); an edge already written stays while
//! it ranks within 1.5x that, so edges near the cut do not churn.
//!
//! Reading back is strict: rows come from whichever members own those shards, so anything that
//! is not a well-formed fact of this model is skipped, and the read is capped. A bad fact can
//! only change where an expert runs.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::routestats::Merged;

pub type Triple = (String, String, String);

pub const RDF_TYPE: &str = "rdf:type";
pub const COACT: &str = "bm:CoActivation";
pub const FOLLOWS: &str = "bm:Follows";
pub const EDGE_OF: &str = "bm:edgeOf";
pub const EDGE_FROM: &str = "bm:edgeFrom";
pub const EDGE_TO: &str = "bm:edgeTo";
pub const RATE: &str = "bm:rate";
pub const ACT_RATE: &str = "bm:activationRate";
pub const TOKENS: &str = "bm:routedTokens";
pub const PREDICATES: [&str; 7] = [
    RDF_TYPE, EDGE_OF, EDGE_FROM, EDGE_TO, RATE, ACT_RATE, TOKENS,
];
pub const MAX_EDGE_TRIPLES: usize = 200_000;
pub const STICKY: f64 = 1.5;
pub const MAX_ROWS: usize = 400_000;
/// rates are read back as counts per SCALE tokens
pub const SCALE: f64 = 1000.0;

/// A model's id in the graph: its name lowercased, runs of anything but [a-z0-9] as one "-".
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            if dash && !out.is_empty() {
                out.push('-');
            }
            dash = false;
            out.push(c);
        } else {
            dash = true;
        }
    }
    if out.is_empty() {
        "model".into()
    } else {
        out
    }
}

/// A literal: the number as a quoted string ("1.0" for whole floats).
fn lit(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e16 {
        format!("\"{x:.1}\"")
    } else {
        format!("\"{x}\"")
    }
}

fn lit_int(x: u64) -> String {
    format!("\"{x}\"")
}

/// A rate in (0, 1] on the 2^(1/4) ladder, 3 significant digits.
pub fn snap_rate(x: f64) -> f64 {
    let step = 2f64.powf(0.25);
    let k = (x.ln() / step.ln()).round();
    format!("{:.2e}", step.powf(k)).parse().unwrap_or(x)
}

fn num(term: &str) -> Option<f64> {
    if term.len() >= 32 || term.len() < 2 || !term.starts_with('"') || !term.ends_with('"') {
        return None;
    }
    let v: f64 = term[1..term.len() - 1].trim().parse().ok()?;
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// Heaviest pairs kept per layer and kind: on synthetic traces 128 of 496 pairs partition within
/// 3% of the full statistics; bigger models keep about two per expert, under a total cap.
pub fn edges_per_layer(layers: usize, experts: usize) -> usize {
    (MAX_EDGE_TRIPLES / (8 * layers.max(1)))
        .min(128.max(2 * experts))
        .max(16)
}

fn t(s: impl Into<String>, p: &str, o: impl Into<String>) -> Triple {
    (s.into(), p.to_string(), o.into())
}

/// The facts for merged statistics. `per_layer`: None for `edges_per_layer`; `keep`: edge
/// entities written before (sticky ranks).
pub fn facts(
    stats: &Merged,
    m: &str,
    per_layer: Option<usize>,
    keep: &BTreeSet<String>,
) -> BTreeSet<Triple> {
    let mut out = BTreeSet::new();
    let tokens = stats.tokens;
    if tokens <= 0.0 {
        return out;
    }
    let (ln, en) = (stats.layers, stats.experts);
    let per_layer = per_layer.unwrap_or_else(|| edges_per_layer(ln, en));
    let rounded = 2u64.pow(tokens.max(1.0).log2().ceil() as u32);
    out.insert(t(format!("{m}:model"), TOKENS, lit_int(rounded)));
    let routed: Vec<usize> = (0..ln)
        .filter(|&l| stats.act[l * en..(l + 1) * en].iter().sum::<f64>() > 0.0)
        .collect();
    let iu: Vec<(usize, usize)> = (0..en)
        .flat_map(|i| (i + 1..en).map(move |j| (i, j)))
        .collect();
    for (k, &l) in routed.iter().enumerate() {
        for e in 0..en {
            let a = stats.act(l, e);
            if a > 0.0 {
                out.insert(t(
                    format!("{m}:L{l}.E{e}"),
                    ACT_RATE,
                    lit(snap_rate((a / tokens).min(1.0))),
                ));
            }
        }
        let w: Vec<f64> = iu.iter().map(|&(i, j)| stats.co(l, i, j)).collect();
        edges(
            &mut out,
            m,
            COACT,
            &w,
            |x| iu[x],
            (l, l),
            tokens,
            per_layer,
            keep,
        );
        if let Some(&next) = routed.get(k + 1) {
            let row = &stats.cross[l * en * en..(l + 1) * en * en];
            if row.iter().any(|&x| x != 0.0) {
                edges(
                    &mut out,
                    m,
                    FOLLOWS,
                    row,
                    |x| (x / en, x % en),
                    (l, next),
                    tokens,
                    per_layer,
                    keep,
                );
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn edges(
    out: &mut BTreeSet<Triple>,
    m: &str,
    kind: &str,
    w: &[f64],
    pair_of: impl Fn(usize) -> (usize, usize),
    (l, l2): (usize, usize),
    tokens: f64,
    per_layer: usize,
    keep: &BTreeSet<String>,
) {
    let mut order: Vec<usize> = (0..w.len()).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a])); // stable: ties keep index order
    let sticky = (per_layer as f64 * STICKY) as usize;
    for (rank, &k) in order.iter().take(sticky).enumerate() {
        if w[k] <= 0.0 {
            break;
        }
        let (i, j) = pair_of(k);
        let (a, b) = (format!("L{l}.E{i}"), format!("L{l2}.E{j}"));
        let tag = if kind == COACT { "coact" } else { "follows" };
        let c = format!("{m}:{tag}/{a}~{b}");
        if rank >= per_layer && !keep.contains(&c) {
            continue;
        }
        out.insert(t(c.clone(), RDF_TYPE, kind));
        if kind == COACT {
            out.insert(t(c.clone(), EDGE_OF, format!("{m}:{a}")));
            out.insert(t(c.clone(), EDGE_OF, format!("{m}:{b}")));
        } else {
            out.insert(t(c.clone(), EDGE_FROM, format!("{m}:{a}")));
            out.insert(t(c.clone(), EDGE_TO, format!("{m}:{b}")));
        }
        out.insert(t(c, RATE, lit(snap_rate((w[k] / tokens).min(1.0)))));
    }
}

/// The edge entities among `triples`.
pub fn edge_entities<'a>(triples: impl IntoIterator<Item = &'a Triple>) -> BTreeSet<String> {
    triples
        .into_iter()
        .filter(|(_, p, o)| p == RDF_TYPE && (o == COACT || o == FOLLOWS))
        .map(|(s, _, _)| s.clone())
        .collect()
}

/// (layer, expert) of "<m>:L<l>.E<e>" within the model's shape.
fn expert(term: &str, m: &str, layers: usize, experts: usize) -> Option<(usize, usize)> {
    let rest = term.strip_prefix(m)?.strip_prefix(':')?;
    let (l, e) = rest.strip_prefix('L')?.split_once(".E")?;
    let ok = |s: &str, max: usize| {
        !s.is_empty() && s.len() <= max && s.bytes().all(|b| b.is_ascii_digit())
    };
    if !ok(l, 4) || !ok(e, 5) {
        return None;
    }
    let (l, e): (usize, usize) = (l.parse().ok()?, e.parse().ok()?);
    (l < layers && e < experts).then_some((l, e))
}

/// Statistics for the solver from the facts (counts per SCALE routed tokens).
pub fn merged<'a>(
    triples: impl IntoIterator<Item = &'a Triple>,
    m: &str,
    layers: usize,
    experts: usize,
) -> Merged {
    let mut out = Merged::new(layers, experts);
    let pre = format!("{m}:");
    let mut kind: BTreeMap<&str, &str> = BTreeMap::new();
    let mut ends: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    let mut frm: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    let mut to: HashMap<&str, BTreeSet<&str>> = HashMap::new();
    let mut rate: HashMap<&str, Vec<f64>> = HashMap::new();
    for (s, p, o) in triples.into_iter().take(MAX_ROWS) {
        if !s.starts_with(&pre) {
            continue;
        }
        match p.as_str() {
            RDF_TYPE if o == COACT || o == FOLLOWS => {
                kind.insert(s, o);
            }
            EDGE_OF => {
                ends.entry(s).or_default().insert(o);
            }
            EDGE_FROM => {
                frm.entry(s).or_default().insert(o);
            }
            EDGE_TO => {
                to.entry(s).or_default().insert(o);
            }
            RATE => {
                if let Some(v) = num(o).filter(|v| *v <= 1.0) {
                    rate.entry(s).or_default().push(v);
                }
            }
            ACT_RATE => {
                if let (Some((l, e)), Some(v)) = (expert(s, m, layers, experts), num(o)) {
                    if v <= 1.0 {
                        let a = &mut out.act[l * experts + e];
                        *a = a.max(v * SCALE);
                    }
                }
            }
            TOKENS if *s == format!("{m}:model") => {
                if let Some(v) = num(o) {
                    out.tokens = out.tokens.max(v);
                }
            }
            _ => {}
        }
    }
    for (c, k) in kind {
        let Some(rs) = rate.get(c).filter(|r| r.len() == 1) else {
            continue; // missing, or two rates for one edge: skip it
        };
        let w = rs[0] * SCALE;
        if k == COACT {
            let es: Vec<Option<(usize, usize)>> = ends
                .get(c)
                .into_iter()
                .flatten()
                .map(|x| expert(x, m, layers, experts))
                .collect();
            let [Some((l, i)), Some((l2, j))] = es[..] else {
                continue;
            };
            if l != l2 || i == j {
                continue;
            }
            out.co[(l * experts + i) * experts + j] = w;
            out.co[(l * experts + j) * experts + i] = w;
        } else {
            let (Some(f), Some(t)) = (frm.get(c), to.get(c)) else {
                continue;
            };
            if f.len() != 1 || t.len() != 1 {
                continue;
            }
            let a = expert(f.first().unwrap(), m, layers, experts);
            let b = expert(t.first().unwrap(), m, layers, experts);
            let (Some(a), Some(b)) = (a, b) else { continue };
            if b.0 <= a.0 {
                continue;
            }
            out.cross[(a.0 * experts + a.1) * experts + b.1] = w;
        }
    }
    if out.co.iter().any(|&x| x != 0.0) {
        out.sources = 1;
    }
    out
}
