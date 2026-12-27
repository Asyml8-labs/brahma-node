// SPDX-License-Identifier: AGPL-3.0-only
//! Routing statistics, merge side (routestats.rs): the export and merge cases of
//! tests/test_graphplace.py and tests/test_hyperplace.py, and parity with numpy's generator and
//! the Python merge on the fixtures it wrote (tests/fixtures/graphplace/{rng,merge_sampled,
//! snapshot}.json). The recorder is tested in tests/routestats_recorder.rs.

mod common;

use std::collections::BTreeSet;

use brahma_dataplane::routestats::{
    export_snapshot, merge, merge_with_snapshot, np_sum, NpRng, Snapshot, MAX_MERGED_EDGES,
    MAX_PAIRS_PER_LAYER,
};
use common::*;
use serde_json::{json, Value};

fn with(base: &Value, key: &str, v: Value) -> Value {
    let mut d = base.clone();
    d[key] = v;
    d
}

/// One token, [[0, 1], [2, 3]], at layers 0 and 1 of a 2 x 4 model.
fn one_token() -> Value {
    json!({"on": true, "layers": 2, "experts": 4, "tokens": 1,
           "act": [[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]],
           "co": {"0": [[0, 1, 1.0]], "1": [[2, 3, 1.0]]},
           "cross": {"0": [[0, 2, 1.0], [0, 3, 1.0], [1, 2, 1.0], [1, 3, 1.0]]},
           "edges": {"0": {"weight": 1.0, "sets": [[0, 1]]}, "1": {"weight": 1.0, "sets": [[2, 3]]}}})
}

#[test]
fn export_merge_round_trip_and_only_expert_ids_leave_the_node() {
    let paths = traces(4, 8, 2, 200, 8, 1, 0.1);
    let snap = snapshot(&paths, 4, 8, 1024, 0);
    let d: Value =
        serde_json::from_str(&export_snapshot(Some(&snap), MAX_PAIRS_PER_LAYER).to_string())
            .unwrap();
    let keys: BTreeSet<&str> = d.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        ["act", "co", "cross", "edges", "experts", "layers", "on", "tokens"].into()
    );
    let ek: BTreeSet<&str> = d["edges"]["0"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(ek, ["sets", "weight"].into()); // sampled top-k sets: expert ids and a count
    let m = merge(&[d.clone(), d], 4, 8);
    assert_eq!((m.sources, m.tokens), (2, 400.0));
    for l in 0..4 {
        for i in 0..8 {
            assert_eq!(m.act(l, i), 2.0 * snap.act[l * 8 + i] as f64);
            for j in 0..8 {
                let x = (l * 8 + i) * 8 + j;
                let off = if i == j { 0.0 } else { 2.0 * snap.co[x] as f64 }; // the diagonal travels as `act`
                assert_eq!(m.co(l, i, j), off);
                assert_eq!(m.co(l, i, j), m.co(l, j, i));
                assert_eq!(
                    m.cross(l, i, j),
                    2.0 * snap.cross.as_ref().unwrap()[x] as f64
                );
            }
        }
    }
    assert!(export_snapshot(None, MAX_PAIRS_PER_LAYER) == json!({"on": false}));
}

#[test]
fn merge_skips_malformed_exports() {
    let good = one_token();
    let bad = vec![
        Value::Null,
        json!("x"),
        with(&good, "layers", json!(3)),
        with(&good, "tokens", json!(-1)),
        with(&good, "tokens", json!("nan")),
        with(&good, "co", json!({"0": [[0, 9, 1.0]]})),
        with(&good, "co", json!({"0": [[1, 1, 1.0]]})),
        with(&good, "co", json!({"7": []})),
        with(&good, "cross", json!({"0": [[0, 1, -5]]})),
        with(&good, "act", json!([[1, 2]])),
        with(&good, "co", json!({"0": [[true, 1, 1.0]]})),
        with(&good, "on", json!(false)),
    ];
    let mut all = bad;
    all.push(good);
    let m = merge(&all, 2, 4);
    assert_eq!(m.sources, 1);
    assert_eq!(
        (m.co(0, 0, 1), m.co(0, 1, 0), m.cross(0, 1, 3)),
        (1.0, 1.0, 1.0)
    );
    assert!(!m.empty() && merge(&[], 2, 4).empty());
}

#[test]
fn layers_are_shuffled_apart_on_export() {
    let e = 64;
    let mut rng = NpRng::new(0);
    let paths: Paths = (0..500)
        .map(|_| {
            let mut s: Vec<usize> = rng.permutation(e)[..4].to_vec();
            s.sort_unstable();
            let mut t: Vec<usize> = s.iter().map(|x| (x + 1) % e).collect(); // layer 1 = layer 0 shifted: same token
            t.sort_unstable();
            vec![s, t]
        })
        .collect();
    let d = export_snapshot(Some(&snapshot(&paths, 2, e, 512, 1)), MAX_PAIRS_PER_LAYER);
    let (a, b) = (
        d["edges"]["0"]["sets"].as_array().unwrap(),
        d["edges"]["1"]["sets"].as_array().unwrap(),
    );
    let ids = |v: &Value| -> BTreeSet<u64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap())
            .collect()
    };
    let same = a
        .iter()
        .zip(b)
        .filter(|(x, y)| {
            ids(x)
                .iter()
                .map(|v| (v + 1) % e as u64)
                .collect::<BTreeSet<_>>()
                == ids(y)
        })
        .count();
    assert!((same as f64) < 0.05 * a.len() as f64); // row i at layer 0 and at layer 1: different tokens
    assert_eq!(
        d["edges"]["0"]["weight"].as_f64().unwrap() * a.len() as f64,
        500.0
    );
}

#[test]
fn merge_validates_and_bounds_the_sets() {
    let mut good = one_token();
    good["tokens"] = json!(10);
    good["edges"] = json!({"0": {"weight": 1.0, "sets": vec![[0, 1]; 10]}, "1": {"weight": 1.0, "sets": vec![[2, 3]; 10]}});
    let bad: Vec<Value> = [
        json!({"0": {"weight": 1.0, "sets": [[0, 9]]}}),
        json!({"0": {"weight": 1.0, "sets": [[1, 1]]}}),
        json!({"0": {"weight": -1, "sets": [[0, 1]]}}),
        json!({"0": {"weight": 1.0, "sets": [[0, 1, 2], [0, 1]]}}),
        json!({"5": {"weight": 1.0, "sets": [[0, 1]]}}),
        json!({"0": {"weight": 1.0, "sets": [[true, 1]]}}),
        json!({"0": {"weight": 1.0, "sets": [[0, 1, 2, 3]]}}),
        json!({"0": {"weight": 1.0, "sets": []}}),
        json!([[0, 1]]),
    ]
    .into_iter()
    .map(|x| with(&good, "edges", x))
    .collect();
    let mut all = bad;
    all.extend([good.clone(), good]);
    let m = merge(&all, 2, 4);
    assert_eq!(m.sources, 2);
    let (sets, w) = &m.edges[&0];
    assert!(
        sets.len() == 20 && (np_sum(w) - 20.0).abs() < 1e-9 && sets.iter().all(|s| s == &[0, 1])
    );
    let mut rng = NpRng::new(0);
    let paths: Paths = (0..4096)
        .map(|_| {
            let mut s = rng.permutation(64)[..8].to_vec();
            s.sort_unstable();
            vec![s]
        })
        .collect();
    let m = merge(
        &[export_snapshot(
            Some(&snapshot(&paths, 1, 64, 4096, 0)),
            MAX_PAIRS_PER_LAYER,
        )],
        1,
        64,
    );
    let (sets, w) = &m.edges[&0];
    assert_eq!(sets.len(), MAX_MERGED_EDGES);
    assert!((np_sum(w) - 4096.0).abs() < 1e-6);
}

#[test]
fn numpy_generator_parity() {
    let f = fixture("rng");
    for (seed, want) in f["random"].as_object().unwrap() {
        let mut r = NpRng::new(seed.parse().unwrap());
        let got: Vec<f64> = (0..5).map(|_| r.random()).collect();
        assert_eq!(json!(got), *want, "random, seed {seed}");
    }
    for (seed, want) in f["permutation"].as_object().unwrap() {
        let n = want.as_array().unwrap().len();
        assert_eq!(
            json!(NpRng::new(seed.parse().unwrap()).permutation(n)),
            *want,
            "permutation, seed {seed}"
        );
    }
    let w: Vec<f64> = f["choice"]["weights"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect();
    let s = np_sum(&w);
    let p: Vec<f64> = w.iter().map(|x| x / s).collect();
    assert_eq!(
        json!(NpRng::new(4).choice_weighted(&p, 300).unwrap()),
        f["choice"]["picked"]
    );
}

#[test]
fn merge_parity_with_weighted_sampling() {
    let f = fixture("merge_sampled");
    let m = merge(f["exports"].as_array().unwrap(), 2, 64);
    assert!(m.edges[&0].0.len() == MAX_MERGED_EDGES);
    assert_json_close(&merged_json(&m), &f["merged"], "merge_sampled");
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn export_and_merge_with_snapshot_parity() {
    let f = fixture("snapshot");
    let s = &f["snapshot"];
    let f32s = |v: &Value| -> Vec<f32> { floats(v).into_iter().map(|x| x as f32).collect() };
    let snap = Snapshot {
        layers: 3,
        experts: 8,
        tokens: s["tokens"].as_f64().unwrap(),
        act: f32s(&s["act"]),
        co: f32s(&s["co"]),
        cross: Some(f32s(&s["cross"])),
        edges: Some((
            s["cap"].as_u64().unwrap() as usize,
            s["k"].as_u64().unwrap() as usize,
            s["edges"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect(),
        )),
        edge_n: s["edge_n"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap())
            .collect(),
        edge_seen: floats(&s["edge_seen"]),
        seed: s["seed"].as_u64().unwrap(),
    };
    let mut got = export_snapshot(Some(&snap), MAX_PAIRS_PER_LAYER);
    let mut want = f["export"].clone();
    // pairs of equal weight may come in another order (torch's topk leaves it open): compare as sets
    for t in ["co", "cross"] {
        for d in [&mut got, &mut want] {
            for rows in d[t].as_object_mut().unwrap().values_mut() {
                rows.as_array_mut().unwrap().sort_by_key(|a| a.to_string());
            }
        }
    }
    assert_json_close(&got, &want, "export");
    let m = merge_with_snapshot(Some(&snap), &[f["peer"].clone()], 3, 8);
    assert_eq!(m.sources, 2);
    assert_json_close(&merged_json(&m), &f["merged"], "merge_with_snapshot");
}
