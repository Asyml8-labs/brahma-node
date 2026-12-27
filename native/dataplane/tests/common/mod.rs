// SPDX-License-Identifier: AGPL-3.0-only
//! Shared by the placement solver tests: synthetic routing traces, the statistics a coordinator
//! would merge from them, hash placement, and the parity fixtures written by the Python solvers.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

use brahma_dataplane::graphplace::NodeSpec;
use brahma_dataplane::placement::rendezvous;
use brahma_dataplane::routestats::{export_snapshot, merge, Merged, Snapshot, MAX_PAIRS_PER_LAYER};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::Value;

pub type Paths = Vec<Vec<Vec<usize>>>;

/// Tokens follow one of `topics`; each topic prefers a few experts per layer, so experts of a
/// topic co-fire within a layer and follow each other across layers.
pub fn traces(
    l_n: usize,
    e_n: usize,
    k: usize,
    t_n: usize,
    topics: usize,
    seed: u64,
    noise: f64,
) -> Paths {
    let mut rng = StdRng::seed_from_u64(seed);
    let pref: Vec<Vec<Vec<usize>>> = (0..topics)
        .map(|_| {
            (0..l_n)
                .map(|_| (0..2 * k).map(|_| rng.gen_range(0..e_n)).collect())
                .collect()
        })
        .collect();
    (0..t_n)
        .map(|_| {
            let z = rng.gen_range(0..topics);
            (0..l_n)
                .map(|l| {
                    let cand: Vec<usize> = pref[z][l]
                        .iter()
                        .copied()
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    let mut sel = BTreeSet::new();
                    while sel.len() < k {
                        let e = if rng.gen::<f64>() < noise {
                            rng.gen_range(0..e_n)
                        } else {
                            cand[rng.gen_range(0..cand.len())]
                        };
                        sel.insert(e);
                    }
                    sel.into_iter().collect()
                })
                .collect()
        })
        .collect()
}

pub fn ts(l_n: usize, e_n: usize, k: usize) -> Paths {
    traces(l_n, e_n, k, 1500, 8, 1, 0.1)
}

/// What a node's recorder would hold after these tokens (routestats.rs `RoutingStats`, no
/// decay): counts, and a reservoir sample of at most `cap` top-k sets per layer.
pub fn snapshot(paths: &Paths, l_n: usize, e_n: usize, cap: usize, seed: u64) -> Snapshot {
    let mut rng = StdRng::seed_from_u64(seed);
    let k = paths[0][0].len();
    let mut act = vec![0f32; l_n * e_n];
    let mut co = vec![0f32; l_n * e_n * e_n];
    let mut cross = vec![0f32; l_n * e_n * e_n];
    let mut edges = vec![-1i64; l_n * cap * k];
    for (t, tok) in paths.iter().enumerate() {
        for (l, set) in tok.iter().enumerate() {
            for &i in set {
                act[l * e_n + i] += 1.0;
                for &j in set {
                    co[(l * e_n + i) * e_n + j] += 1.0;
                }
                if l + 1 < tok.len() {
                    for &j in &tok[l + 1] {
                        cross[(l * e_n + i) * e_n + j] += 1.0;
                    }
                }
            }
            let slot = if t < cap {
                Some(t)
            } else {
                Some(rng.gen_range(0..=t)).filter(|&j| j < cap)
            };
            if let Some(s) = slot {
                for (c, &e) in set.iter().enumerate() {
                    edges[(l * cap + s) * k + c] = e as i64;
                }
            }
        }
    }
    let n = paths.len();
    Snapshot {
        layers: l_n,
        experts: e_n,
        tokens: n as f64,
        act,
        co,
        cross: Some(cross),
        edges: Some((cap, k, edges)),
        edge_n: vec![n.min(cap) as i64; l_n],
        edge_seen: vec![n as f64; l_n],
        seed,
    }
}

/// Statistics as the coordinator sees them: one node's export, merged.
pub fn stats_for(paths: &Paths, l_n: usize, e_n: usize, seed: u64) -> Merged {
    let ex = export_snapshot(
        Some(&snapshot(paths, l_n, e_n, 1024, seed)),
        MAX_PAIRS_PER_LAYER,
    );
    let ex: Value = serde_json::from_str(&ex.to_string()).unwrap();
    merge(&[ex], l_n, e_n)
}

pub fn eids_for(l_n: usize, e_n: usize) -> Vec<String> {
    (0..l_n)
        .flat_map(|l| (0..e_n).map(move |e| format!("L{l}.E{e}")))
        .collect()
}

pub fn eq_nodes(ids: impl IntoIterator<Item = i64>) -> BTreeMap<i64, NodeSpec> {
    ids.into_iter()
        .map(|n| {
            (
                n,
                NodeSpec {
                    capacity: 1.0,
                    max_experts: None,
                },
            )
        })
        .collect()
}

pub fn node(capacity: f64, max_experts: Option<i64>) -> NodeSpec {
    NodeSpec {
        capacity,
        max_experts,
    }
}

/// The policy's capacity-weighted rendezvous hash.
pub fn hash_start(eids: &[String], nodes: &BTreeMap<i64, NodeSpec>) -> HashMap<String, i64> {
    let ns: Vec<(i64, f64)> = nodes.iter().map(|(&n, m)| (n, m.capacity)).collect();
    eids.iter()
        .map(|e| (e.clone(), rendezvous(e, &ns)))
        .collect()
}

pub fn counts(out: &BTreeMap<String, i64>) -> BTreeMap<i64, usize> {
    let mut c = BTreeMap::new();
    for &n in out.values() {
        *c.entry(n).or_default() += 1;
    }
    c
}

/// Largest node load share over its capacity share, for `assign`.
pub fn worst_load(
    st: &Merged,
    assign: &HashMap<String, i64>,
    nodes: &BTreeMap<i64, NodeSpec>,
) -> f64 {
    let cap: f64 = nodes.values().map(|m| m.capacity).sum();
    let mut load: BTreeMap<i64, f64> = BTreeMap::new();
    for (e, &n) in assign {
        let (l, x) = brahma_dataplane::graphplace::parse_eid(e);
        *load.entry(n).or_default() += st.act(l, x);
    }
    let tot: f64 = load.values().sum();
    load.iter()
        .map(|(n, v)| v / tot / (nodes[n].capacity / cap))
        .fold(f64::MIN, f64::max)
}

pub fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/graphplace")
}

pub fn fixture(name: &str) -> Value {
    let p = fixture_dir().join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p:?}: {e}")))
        .unwrap()
}

/// Same JSON, numbers equal within 1e-9.
pub fn assert_json_close(got: &Value, want: &Value, path: &str) {
    match (got, want) {
        (Value::Number(a), Value::Number(b)) => {
            let (x, y) = (a.as_f64().unwrap(), b.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-9, "{path}: {x} != {y}");
        }
        (Value::Object(a), Value::Object(b)) => {
            let (ka, kb): (BTreeSet<_>, BTreeSet<_>) = (a.keys().collect(), b.keys().collect());
            assert_eq!(ka, kb, "{path}: keys");
            for (k, v) in a {
                assert_json_close(v, &b[k], &format!("{path}.{k}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}: length");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_json_close(x, y, &format!("{path}[{i}]"));
            }
        }
        _ => assert_eq!(got, want, "{path}"),
    }
}

/// A fixture's merged statistics as JSON, in the Python dump's shape.
pub fn merged_json(m: &Merged) -> Value {
    let nz = |t: &[f64]| -> Vec<Value> {
        let e = m.experts;
        t.iter()
            .enumerate()
            .filter(|(_, &v)| v != 0.0)
            .map(|(x, &v)| serde_json::json!([x / (e * e), x / e % e, x % e, v]))
            .collect()
    };
    let act: Vec<Vec<f64>> = m.act.chunks(m.experts).map(<[f64]>::to_vec).collect();
    let edges: serde_json::Map<String, Value> = m
        .edges
        .iter()
        .map(|(l, (s, w))| (l.to_string(), serde_json::json!({"sets": s, "weights": w})))
        .collect();
    serde_json::json!({"tokens": m.tokens, "sources": m.sources, "act": act, "co": nz(&m.co),
                       "cross": nz(&m.cross), "edges": edges})
}

/// Run one solver fixture (written by the Python solver) through the Rust solver: the same
/// assignment, and the same report numbers.
pub fn check_fixture(name: &str) {
    use brahma_dataplane::graphplace::{self, Options};
    use brahma_dataplane::hyperplace;
    let f = fixture(name);
    let (l_n, e_n) = (
        f["layers"].as_u64().unwrap() as usize,
        f["experts"].as_u64().unwrap() as usize,
    );
    let mut st = merge(f["exports"].as_array().unwrap(), l_n, e_n);
    if f["drop_edges"].as_bool().unwrap() {
        st.edges.clear();
    }
    let eids: Vec<String> = f["expert_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let nodes: BTreeMap<i64, NodeSpec> = f["nodes"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, m)| {
            (
                k.parse().unwrap(),
                node(
                    m["capacity"].as_f64().unwrap(),
                    m.get("max_experts").and_then(Value::as_i64),
                ),
            )
        })
        .collect();
    let start: HashMap<String, i64> = f["start"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_i64().unwrap()))
        .collect();
    let bad: BTreeSet<(String, i64)> = f["excluded"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (p[0].as_str().unwrap().to_string(), p[1].as_i64().unwrap()))
        .collect();
    let rule = f["edge_rule"].as_object().map(|r| {
        let ls: Vec<usize> = r["layers"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let tr: Vec<i64> = r["trusted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        (ls, tr)
    });
    let eligible = |e: &str, n: i64| {
        if bad.contains(&(e.to_string(), n)) {
            return false;
        }
        match &rule {
            Some((ls, tr)) => !ls.contains(&graphplace::layer_of(e)) || tr.contains(&n),
            None => true,
        }
    };
    let opts = Options {
        eligible: if bad.is_empty() && rule.is_none() {
            None
        } else {
            Some(&eligible)
        },
        cross_weight: f["cross_weight"].as_f64().unwrap(),
        mem_slack: f["mem_slack"].as_f64().unwrap(),
        load_slack: f["load_slack"].as_f64().unwrap(),
        passes: f["passes"].as_i64().unwrap(),
        max_moves: f["max_moves"].as_i64(),
    };
    let (out, rep) = if f["solver"] == "hyper" {
        hyperplace::solve(&eids, &nodes, Some(&st), &start, &opts)
    } else {
        graphplace::solve(&eids, &nodes, Some(&st), &start, &opts)
    };
    let want: BTreeMap<String, i64> = f["assignment"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_i64().unwrap()))
        .collect();
    let diff = out.iter().filter(|(e, n)| want.get(*e) != Some(n)).count();
    assert_eq!(out.len(), want.len(), "{name}: experts");
    assert_eq!(diff, 0, "{name}: {diff} experts placed differently");
    assert_json_close(&serde_json::to_value(&rep).unwrap(), &f["report"], name);
}
