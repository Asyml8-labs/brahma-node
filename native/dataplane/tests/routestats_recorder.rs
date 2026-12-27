// SPDX-License-Identifier: AGPL-3.0-only
//! Routing statistics, recording side (routestats.rs `RoutingStats`, `Pass`): the counts, their
//! bounded memory and halving, the sampled top-k sets, the export the coordinator merges, and the
//! routing profile files.

use std::collections::BTreeSet;

use brahma_dataplane::routestats::{
    load_profile, save_profile, NpRng, RoutingStats, CALIBRATION_PROMPTS, EDGES_PER_LAYER,
    MAX_PAIRS_PER_LAYER,
};
use serde_json::{json, Value};

fn stats(layers: usize, experts: usize) -> RoutingStats {
    RoutingStats::new(
        layers,
        experts,
        32.0,
        200_000,
        true,
        EDGES_PER_LAYER,
        Some(0),
    )
}

/// `t` tokens' sorted top-`k` sets at each of `layers` layers: [t, layers, k].
fn traces(layers: usize, e: usize, k: usize, t: usize, seed: u64) -> Vec<i64> {
    let mut rng = NpRng::new(seed);
    let mut out = Vec::new();
    for _ in 0..t * layers {
        let mut s: Vec<i64> = rng.permutation(e)[..k].iter().map(|&x| x as i64).collect();
        s.sort_unstable();
        out.extend(s);
    }
    out
}

fn at(t: &[f32], e: usize, l: usize, i: usize, j: usize) -> f32 {
    t[(l * e + i) * e + j]
}

#[test]
fn a_pass_counts_activations_pairs_and_layer_transitions() {
    let mut st = stats(3, 4);
    let mut p = st.pass().unwrap();
    p.on_layer(4, 0, 2, 2, &[0, 1, 0, 2]);
    p.on_layer(4, 1, 2, 4, &[0, 1, 2, 3, 0, 1, 2, 3]); // dense: every expert fires, left out
    p.on_layer(4, 2, 2, 2, &[3, 1, 3, 0]); // transitions go 0 -> 2
    st.add_pass(&p);
    st.flush();
    assert_eq!(&st.act()[0..4], &[2.0, 1.0, 1.0, 0.0]);
    assert_eq!(&st.act()[8..12], &[1.0, 1.0, 0.0, 2.0]);
    let (co, cross) = (st.co(), st.cross().unwrap());
    assert!(at(co, 4, 0, 0, 1) == 1.0 && at(co, 4, 0, 1, 0) == 1.0 && at(co, 4, 0, 1, 2) == 0.0);
    assert_eq!(at(co, 4, 0, 0, 0), 2.0); // the diagonal is the activation count
    assert_eq!(at(cross, 4, 0, 0, 3), 2.0);
    assert_eq!(at(cross, 4, 0, 1, 1), 1.0);
    assert_eq!(at(cross, 4, 0, 2, 0), 1.0);
    assert_eq!(cross[16..32].iter().sum::<f32>(), 0.0);
    assert_eq!(st.seen, 2);
    // a pass whose layers differ in shape, or that names an expert or layer out of range, is
    // not recorded
    let mut ragged = st.pass().unwrap();
    ragged.on_layer(4, 0, 2, 2, &[0, 1, 0, 2]);
    ragged.on_layer(4, 2, 1, 2, &[0, 1]);
    st.add_pass(&ragged);
    st.add(&[0], &[0, 4], 1, 2);
    st.add(&[3], &[0, 1], 1, 2);
    st.add(&[-1], &[0, 1], 1, 2);
    assert_eq!(st.seen, 2);
}

#[test]
fn the_export_carries_only_expert_ids_and_counts() {
    let mut st = stats(4, 8);
    st.add(&[0, 1, 2, 3], &traces(4, 8, 2, 200, 1), 200, 2);
    let d: Value = serde_json::from_str(&st.export(MAX_PAIRS_PER_LAYER).to_string()).unwrap();
    let keys: BTreeSet<&str> = d.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        BTreeSet::from(["on", "layers", "experts", "tokens", "act", "co", "cross", "edges"])
    );
    let edge_keys: BTreeSet<&str> = d["edges"]["0"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert_eq!(edge_keys, BTreeSet::from(["weight", "sets"]));
    assert_eq!(d["tokens"], json!(200.0));
    assert_eq!(d["layers"], json!(4));
    assert_eq!(d["experts"], json!(8));
    let off = RoutingStats::new(2, 4, 32.0, 1000, false, 64, Some(0));
    assert!(off.pass().is_none());
    assert_eq!(
        RoutingStats::new(2, 4, 32.0, 1000, false, 64, None).export(10),
        json!({"on": false})
    );
}

#[test]
fn memory_is_bounded_and_counts_decay() {
    let big = RoutingStats::new(94, 1024, 32.0, 200_000, true, EDGES_PER_LAYER, Some(0));
    assert!(!big.enabled && big.pass().is_none() && big.mb() == 0.0); // 94 x 1024^2 x 4 B
    let mid = RoutingStats::new(94, 128, 8.0, 200_000, true, EDGES_PER_LAYER, Some(0));
    assert!(mid.enabled && mid.cross().is_none() && mid.mb() <= 8.0); // one table fits, not two
    let mut st = RoutingStats::new(2, 4, 32.0, 1000, true, EDGES_PER_LAYER, Some(0));
    let block: Vec<i64> = [0, 1, 2, 3].repeat(1000);
    for _ in 0..5 {
        st.add(&[0, 1], &block, 1000, 2);
    }
    st.flush();
    assert_eq!(st.seen, 5000);
    assert!(st.tokens < 1000.0 && at(st.co(), 4, 0, 0, 1) < 1000.0);
    assert_eq!(st.summary()["seen"], json!(5000));
    assert_eq!(st.summary()["on"], json!(true));
    assert_eq!(st.summary()["cross_layer"], json!(true));
    // a half-life below the floor is raised to it
    assert_eq!(
        RoutingStats::new(2, 4, 32.0, 5, true, 64, Some(0)).half_life,
        1000
    );
    st.reset();
    assert_eq!(st.seen, 0);
    assert_eq!(st.act().iter().sum::<f32>(), 0.0);
}

#[test]
fn each_layer_keeps_a_bounded_uniform_sample_of_top_k_sets() {
    let mut st = RoutingStats::new(2, 8, 32.0, 200_000, true, 64, Some(3));
    let (common, rare) = ([0i64, 1], [6i64, 7]);
    let mut path = Vec::new();
    for _ in 0..3000 {
        path.extend(common);
        path.extend([2, 3]);
    }
    for _ in 0..1000 {
        path.extend(rare);
        path.extend([4, 5]); // 75% / 25% at layer 0
    }
    st.add(&[0, 1], &path, 4000, 2);
    st.flush();
    let (k, edges) = st.edges().unwrap();
    assert_eq!((k, edges.len()), (2, 2 * 64 * 2));
    assert_eq!(st.edge_n(), &[64, 64]);
    let share = edges[..128]
        .chunks(2)
        .filter(|s| *s == common.as_slice())
        .count() as f64
        / 64.0;
    assert!(0.55 < share && share < 0.95, "{share}"); // the reservoir follows the stream
    let d = st.export(MAX_PAIRS_PER_LAYER);
    let n = d["edges"]["0"]["sets"].as_array().unwrap().len() as f64;
    assert_eq!(d["edges"]["0"]["weight"].as_f64().unwrap() * n, 4000.0);
    let more: Vec<i64> = [2, 5, 0, 1].repeat(200_000);
    st.add(&[0, 1], &more, 200_000, 2);
    st.flush();
    assert!(st.edge_seen()[0] < 204_000.0 && st.mb() < 1.0); // halved with the counts, bounded
}

#[test]
fn layers_are_shuffled_apart_on_export() {
    let e = 64usize;
    let mut rng = NpRng::new(0);
    let mut path = Vec::new();
    for _ in 0..500 {
        let p0: Vec<i64> = rng.permutation(e)[..4].iter().map(|&x| x as i64).collect();
        path.extend(&p0);
        path.extend(p0.iter().map(|x| (x + 1) % e as i64)); // layer 1 = layer 0 shifted: same token
    }
    let mut st = RoutingStats::new(2, e, 32.0, 200_000, true, 512, Some(1));
    st.add(&[0, 1], &path, 500, 4);
    let d = st.export(MAX_PAIRS_PER_LAYER);
    let rows = |l: &str| -> Vec<BTreeSet<i64>> {
        d["edges"][l]["sets"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                s.as_array()
                    .unwrap()
                    .iter()
                    .filter_map(Value::as_i64)
                    .collect()
            })
            .collect()
    };
    let (a, b) = (rows("0"), rows("1"));
    let same = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| {
            x.iter()
                .map(|v| (v + 1) % e as i64)
                .collect::<BTreeSet<_>>()
                == **y
        })
        .count() as f64
        / a.len() as f64;
    assert!(same < 0.05, "{same}"); // row i at layer 0 and at layer 1: different tokens
}

#[test]
fn a_profile_round_trips_and_bad_files_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mut st = RoutingStats::new(2, 4, 64.0, 200_000, true, EDGES_PER_LAYER, Some(42));
    let mut p = st.pass().unwrap();
    p.on_layer(4, 0, 2, 2, &[1, 2, 0, 1]);
    p.on_layer(4, 1, 2, 2, &[3, 0, 2, 3]);
    st.add_pass(&p);
    let snap = st.snapshot().unwrap();
    assert!(snap.act.iter().sum::<f32>() > 0.0);
    let path = dir.path().join("profile.json");
    assert!(save_profile(&path, Some(&snap)));
    let loaded = load_profile(&path).unwrap();
    for l in 0..2 {
        for e in 0..4 {
            let v = snap.act[l * 4 + e] as f64;
            assert_eq!(
                loaded.get(&format!("{l}.{e}")).copied(),
                (v > 0.0).then_some(v)
            );
        }
    }
    let mut zero = snap.clone();
    zero.act.iter_mut().for_each(|x| *x = 0.0);
    let zp = dir.path().join("zero.json");
    assert!(!save_profile(&zp, Some(&zero)) && !zp.exists());
    let np = dir.path().join("none.json");
    assert!(!save_profile(&np, None) && !np.exists());
    // nothing but the profile is left in the directory (no temporary files)
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    assert!(load_profile(&dir.path().join("missing.json")).is_none());
    let bad = |body: &str| {
        let p = dir.path().join("bad.json");
        std::fs::write(&p, body).unwrap();
        load_profile(&p)
    };
    assert!(bad("not json").is_none());
    for body in [
        json!({"version": 1, "layers": 2, "experts": 4, "freq": {"0.0": -1.0}}),
        json!({"version": 2, "layers": 2, "experts": 4, "freq": {}}),
        json!({"version": 1.0, "layers": 2, "experts": 4, "freq": {}}),
        json!({"layers": 2, "experts": 4, "freq": {}}),
        json!({"version": 1, "layers": 2, "experts": 4}),
        json!({"version": 1, "layers": 2, "experts": 4, "freq": {"0.0": "string"}}),
        json!({"version": 1, "layers": 2, "experts": 4, "freq": {"0.0": true}}),
        json!({"version": 1, "layers": 2, "experts": 4, "freq": {"2.0": 1.0}}),
        json!({"version": 1, "layers": 2, "experts": 4, "freq": {"0.0.1": 1.0}}),
        json!({"version": 1, "layers": -1, "experts": 4, "freq": {}}),
        json!([1, 2]),
    ] {
        assert!(bad(&body.to_string()).is_none(), "{body}");
    }
    // infinity and NaN are not JSON numbers: refused as Python's json.load + checks refused them
    assert!(
        bad(r#"{"version": 1, "layers": 2, "experts": 4, "freq": {"0.0": Infinity}}"#).is_none()
    );
    assert!(bad(r#"{"version": 1, "layers": 2, "experts": 4, "freq": {"0.0": NaN}}"#).is_none());
    assert_eq!(
        bad(r#"{"version": 1, "layers": 2, "experts": 4, "freq": {"1.3": 2}}"#),
        Some([("1.3".to_string(), 2.0)].into_iter().collect())
    );
}

#[test]
fn calibration_prompts_are_short_and_distinct() {
    let set: BTreeSet<&str> = CALIBRATION_PROMPTS.iter().copied().collect();
    assert_eq!(set.len(), 16);
    assert!(CALIBRATION_PROMPTS
        .iter()
        .all(|p| !p.is_empty() && p.len() < 4000));
}
