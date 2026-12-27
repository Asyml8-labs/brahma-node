// SPDX-License-Identifier: AGPL-3.0-only
//! The placement policy (placement.rs, policy.rs): board-aware layer-to-zone plans, network and
//! link factors, RAM and encoding-class limits, the edge-layer privacy rule, Sybil caps, which
//! members may hold which model's experts, and where extra copies go. Ported from
//! tests/test_placement.py and the plan, replica and model tests of test_netplace.py,
//! test_adaptive_zones.py, test_privacy.py, test_federation_node.py, test_performance.py,
//! test_hot_replicas.py and test_multimodel.py.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use brahma_dataplane::placement::{
    self, bw_factor, plan, rtt_factor, Member, Members, PlanInput, Ring,
};
use brahma_dataplane::policy::Policy;
use serde_json::{json, Value};

fn ms(v: Value) -> Members {
    v.as_object()
        .unwrap()
        .iter()
        .map(|(k, m)| (k.parse().unwrap(), Member::from_json(m)))
        .collect()
}

fn experts(layers: i64, per: i64) -> Vec<String> {
    (0..layers)
        .flat_map(|l| (0..per).map(move |e| format!("L{l}.E{e}")))
        .collect()
}

#[derive(Default)]
struct Opts<'a> {
    trusted: Option<&'a BTreeSet<i64>>,
    edge: BTreeSet<i64>,
    own_bw: Option<f64>,
    links: HashMap<String, f64>,
    enc: Option<HashMap<String, i64>>,
}

fn plan_with(m: &Members, ids: &[String], o: &Opts) -> (HashMap<String, i64>, Value) {
    plan(&PlanInput {
        members: m,
        expert_ids: ids,
        token_node: 1,
        trusted: o.trusted,
        edge: &o.edge,
        own_bw: o.own_bw,
        link_factor: &o.links,
        enc_class: o.enc.as_ref(),
    })
}

fn plan1(m: &Members, ids: &[String]) -> (HashMap<String, i64>, Value) {
    plan_with(m, ids, &Opts::default())
}

fn zones(s: &Value) -> Vec<&Value> {
    s["zones"].as_array().unwrap().iter().collect()
}

fn zone<'a>(s: &'a Value, name: &str) -> &'a Value {
    zones(s)
        .into_iter()
        .find(|z| z["zone"] == name)
        .unwrap_or_else(|| panic!("no zone {name}"))
}

fn layers_of(s: &Value) -> BTreeMap<String, Vec<i64>> {
    zones(s)
        .into_iter()
        .map(|z| {
            (
                z["zone"].as_str().unwrap().to_string(),
                z["layers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| l.as_i64().unwrap())
                    .collect(),
            )
        })
        .collect()
}

fn n_layers(s: &Value, name: &str) -> usize {
    layers_of(s).get(name).map_or(0, Vec::len)
}

fn layer_n(e: &str) -> i64 {
    e[1..e.find('.').unwrap()].parse().unwrap()
}

fn digest(mp: &HashMap<String, i64>) -> i64 {
    let mut ks: Vec<&String> = mp.keys().collect();
    ks.sort();
    ks.iter()
        .enumerate()
        .map(|(i, e)| (i as i64 + 1) * mp[*e])
        .sum()
}

// -- parity with the Python it replaced (values from brahma/placement.py and hashing.HashRing) ---

#[test]
fn plans_and_rings_match_the_python_they_replaced() {
    let r = Ring::new([(1, 1.0), (2, 2.5), (7, 0.3)]);
    let got: Vec<i64> = experts(6, 5).iter().map(|e| r.lookup(e).unwrap()).collect();
    assert_eq!(
        got,
        vec![
            2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 2, 2, 1, 2, 1, 2, 2, 7, 2, 2, 7, 2, 2, 2, 1, 2, 2, 1, 2,
            7
        ]
    );

    let (mp, s) = plan1(&boards(2, true), &experts(24, 60));
    assert_eq!(digest(&mp), 81381342);
    assert_eq!((mp["L0.E0"], mp["L23.E59"]), (3, 10));
    let shape: Vec<(i64, usize)> = zones(&s)
        .iter()
        .map(|z| {
            (
                z["board"].as_i64().unwrap(),
                z["layers"].as_array().unwrap().len(),
            )
        })
        .collect();
    assert_eq!(shape, vec![(1, 4), (0, 18), (2, 2)]);
    assert_eq!(s["network_ms_per_token"], 100.0);

    let m = ms(
        json!({"1": {"board": 1}, "2": {"board": 1}, "3": {"board": 1}, "4": {"board": 1},
        "50": {"board": 99, "capacity": 4.0, "zone": "near", "rtt_ms": 8.0},
        "51": {"board": 99, "capacity": 4.0, "zone": "far", "rtt_ms": 180.0, "bw_mb_s": 2.0}}),
    );
    let o = Opts {
        own_bw: Some(40.0),
        links: HashMap::from([("near".into(), 0.5)]),
        ..Default::default()
    };
    let (mp, s) = plan_with(&m, &experts(24, 8), &o);
    assert_eq!(digest(&mp), 296026);
    let shape: Vec<(String, usize, f64, f64, f64)> = zones(&s)
        .iter()
        .map(|z| {
            (
                z["zone"].as_str().unwrap().into(),
                z["layers"].as_array().unwrap().len(),
                z["net_factor"].as_f64().unwrap(),
                z["rtt_factor"].as_f64().unwrap(),
                z["bw_factor"].as_f64().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        shape,
        vec![
            ("1".into(), 18, 1.0, 1.0, 1.0),
            ("near".into(), 6, 2.0, 2.0, 1.0),
            ("far".into(), 0, 0.0625, 0.25, 0.25)
        ]
    );
    assert_eq!(s["network_ms_per_token"], 84.0);
}

// -- test_placement.py -------------------------------------------------------------------------

fn boards(n: i64, tr: bool) -> Members {
    let mut m: Members = (1..=6 * n)
        .map(|i| {
            (
                i,
                Member {
                    board: (i - 1) / 6 + 1,
                    capacity: 1.0,
                    ..lan()
                },
            )
        })
        .collect();
    if tr {
        m.insert(
            99,
            Member {
                board: 0,
                capacity: 40.6,
                ..lan()
            },
        );
    }
    m
}

fn lan() -> Member {
    Member::from_json(&json!({}))
}

#[test]
fn each_layer_stays_in_one_zone() {
    let m = boards(2, true);
    let (mp, s) = plan1(&m, &experts(24, 60));
    for l in 0..24 {
        let bs: BTreeSet<i64> = (0..60)
            .map(|e| m[&mp[&format!("L{l}.E{e}")]].board)
            .collect();
        assert_eq!(bs.len(), 1);
    }
    assert_eq!(layers_of(&s).values().map(Vec::len).sum::<usize>(), 24);
    assert_eq!(zones(&s)[0]["board"], 1); // nearest zone first
}

#[test]
fn capacity_and_locality_shape_the_quotas() {
    let (_, s) = plan1(&boards(2, true), &experts(24, 60));
    let by: HashMap<i64, usize> = zones(&s)
        .iter()
        .map(|z| {
            (
                z["board"].as_i64().unwrap(),
                z["layers"].as_array().unwrap().len(),
            )
        })
        .collect();
    assert!(by[&0] > by[&1] && by[&1] > by[&2]); // big uplink node, then the token node's board
}

#[test]
fn removing_a_node_moves_little() {
    let ids = experts(24, 60);
    let (before, s0) = plan1(&boards(2, false), &ids);
    let mut m = boards(2, false);
    m.remove(&9);
    let (after, s1) = plan1(&m, &ids);
    let zone_of = |s: &Value| -> HashMap<i64, i64> {
        zones(s)
            .iter()
            .flat_map(|z| {
                z["layers"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|l| (l.as_i64().unwrap(), z["board"].as_i64().unwrap()))
            })
            .collect()
    };
    let (z0, z1) = (zone_of(&s0), zone_of(&s1));
    let rezoned: BTreeSet<i64> = z0.keys().copied().filter(|l| z0[l] != z1[l]).collect();
    assert!(rezoned.len() <= 1); // capacity shift moves at most one layer
    for e in &ids {
        if before[e] != after[e] && !rezoned.contains(&layer_n(e)) {
            assert_eq!(before[e], 9); // otherwise only node 9's experts move
        }
    }
}

#[test]
fn spread_inside_a_zone_is_balanced() {
    let (mp, _) = plan1(&boards(2, false), &experts(24, 60));
    let mut counts: HashMap<i64, usize> = HashMap::new();
    for h in mp.values() {
        *counts.entry(*h).or_default() += 1;
    }
    let (mx, mn) = (
        counts.values().max().unwrap(),
        counts.values().min().unwrap(),
    );
    assert!(counts.len() == 12 && *mx < 3 * mn);
}

// -- network factors (test_netplace.py) --------------------------------------------------------

#[test]
fn factors_fall_back_to_one_and_are_clamped() {
    assert_eq!(rtt_factor(None), 1.0);
    assert_eq!(rtt_factor(Some(f64::INFINITY)), 1.0);
    assert_eq!(rtt_factor(Some(placement::INTERNET_RTT_MS)), 1.0);
    assert_eq!(rtt_factor(Some(0.001)), 1.0); // out of range: ignored, not "infinitely close"
    assert_eq!(
        (rtt_factor(Some(1.0)), rtt_factor(Some(9000.0))),
        (2.0, 0.25)
    );
    assert_eq!((rtt_factor(Some(45.0)), rtt_factor(Some(55.0))), (1.0, 1.0)); // noise does not re-plan
    assert_eq!(
        (
            bw_factor(None),
            bw_factor(Some(0.0)),
            bw_factor(Some(f64::NAN))
        ),
        (1.0, 1.0, 1.0)
    );
    assert_eq!((bw_factor(Some(1e9)), bw_factor(Some(0.01))), (1.0, 0.25));
}

fn mesh(far: &[(&str, Value)]) -> Members {
    let mut m: Members = (1..5).map(|n| (n, Member { board: 1, ..lan() })).collect();
    for (i, (z, kv)) in far.iter().enumerate() {
        let mut v = json!({"board": 99, "capacity": 4.0, "zone": z});
        for (k, x) in kv.as_object().unwrap() {
            v[k] = x.clone();
        }
        m.insert(50 + i as i64, Member::from_json(&v));
    }
    m
}

#[test]
fn near_zone_takes_more_layers_than_a_far_one() {
    let ids = experts(24, 8);
    let (_, s) = plan1(
        &mesh(&[
            ("near", json!({"rtt_ms": 8.0})),
            ("far", json!({"rtt_ms": 180.0})),
        ]),
        &ids,
    );
    assert_eq!(zone(&s, "near")["rtt_factor"], 2.0);
    assert!(zone(&s, "far")["rtt_factor"].as_f64().unwrap() < 0.5);
    assert!(n_layers(&s, "near") > 2 * n_layers(&s, "far"));
    let order: Vec<&str> = zones(&s)
        .iter()
        .map(|z| z["zone"].as_str().unwrap())
        .collect();
    assert_eq!(order[..2], ["1", "near"]); // nearest first, as before
}

#[test]
fn without_measurements_placement_is_unchanged() {
    let ids = experts(24, 8);
    let (base, s0) = plan1(&mesh(&[("a", json!({}))]), &ids);
    for junk in [
        json!({"rtt_ms": null}),
        json!({"rtt_ms": "fast"}),
        json!({"rtt_ms": f64::NAN}),
        json!({"rtt_ms": -3}),
        json!({"rtt_ms": 50.0}),
    ] {
        let (mp, s) = plan1(&mesh(&[("a", junk)]), &ids);
        assert_eq!(mp, base);
        assert_eq!(layers_of(&s), layers_of(&s0));
    }
    let lan12: Members = (1..13)
        .map(|n| {
            (
                n,
                Member {
                    board: (n - 1) / 6 + 1,
                    ..lan()
                },
            )
        })
        .collect();
    let thin = Opts {
        own_bw: Some(0.1),
        ..Default::default()
    };
    assert_eq!(plan_with(&lan12, &ids, &thin).0, plan1(&lan12, &ids).0);
}

#[test]
fn low_bandwidth_shrinks_an_internet_zone() {
    let ids = experts(24, 8);
    let m = mesh(&[("a", json!({"rtt_ms": 50.0}))]);
    let (_, fast) = plan_with(
        &m,
        &ids,
        &Opts {
            own_bw: Some(40.0),
            ..Default::default()
        },
    );
    let (_, slow) = plan_with(
        &m,
        &ids,
        &Opts {
            own_bw: Some(0.5),
            ..Default::default()
        },
    ); // our own uplink is thin
    assert!(n_layers(&slow, "a") < n_layers(&fast, "a"));
    assert_eq!(zone(&slow, "a")["bw_factor"], 0.25);
}

#[test]
fn a_bandwidth_claim_can_only_lower_a_zone() {
    let ids = experts(24, 8);
    let own = Opts {
        own_bw: Some(2.0),
        ..Default::default()
    }; // this node measured a thin uplink
    let (_, honest) = plan_with(&mesh(&[("a", json!({"rtt_ms": 50.0}))]), &ids, &own);
    let (_, boast) = plan_with(
        &mesh(&[("a", json!({"rtt_ms": 50.0, "bw_mb_s": 9e4}))]),
        &ids,
        &own,
    );
    assert_eq!(layers_of(&boast), layers_of(&honest)); // claiming a fat pipe attracts nothing
    let (_, modest) = plan1(
        &mesh(&[("a", json!({"rtt_ms": 50.0, "bw_mb_s": 0.1}))]),
        &ids,
    );
    assert!(
        n_layers(&modest, "a")
            < n_layers(
                &plan1(&mesh(&[("a", json!({"rtt_ms": 50.0}))]), &ids).1,
                "a"
            )
    );
}

#[test]
fn the_measured_round_trip_is_the_one_in_the_summary() {
    let ids = experts(24, 8);
    let m = ms(
        json!({"1": {"board": 1}, "7": {"board": 99, "capacity": 4.0, "zone": "net-abc", "rtt_ms": 120.0}}),
    );
    let (_, s) = plan1(&m, &ids);
    let far = zone(&s, "net-abc");
    assert_eq!(far["round_trip_ms"], 120.0);
    assert!(far["rtt_factor"].as_f64().unwrap() < 1.0);
}

#[test]
fn a_peer_naming_another_zone_cannot_shrink_it() {
    let ids = experts(24, 8);
    let mut base = mesh(&[]);
    base.insert(
        50,
        Member::from_json(&json!({"board": 99, "capacity": 4.0, "zone": "net-a", "rtt_ms": 30.0})),
    );
    let (_, s0) = plan1(&base, &ids);
    for evil in [
        json!({"bw_mb_s": 0.01, "rtt_ms": 30.0}),
        json!({"rtt_ms": 5000.0}),
    ] {
        let mut m = base.clone();
        let mut v = json!({"board": 99, "capacity": 0.01, "zone": "net-a"});
        for (k, x) in evil.as_object().unwrap() {
            v[k] = x.clone();
        }
        m.insert(60, Member::from_json(&v));
        assert_eq!(
            n_layers(&plan1(&m, &ids).1, "net-a"),
            n_layers(&s0, "net-a")
        );
    }
}

// -- link factors, RAM caps, encoding classes (test_adaptive_zones.py) ------------------------

fn zoned() -> Members {
    ms(
        json!({"1": {"board": 1, "zone": "a"}, "2": {"board": 1, "zone": "a"},
        "3": {"board": 1, "zone": "b"}, "4": {"board": 1, "zone": "b"},
        "5": {"board": 1, "zone": "c"}, "6": {"board": 1, "zone": "c"}}),
    )
}

fn contiguous(ls: &[i64]) -> bool {
    ls.is_empty() || ls.iter().copied().eq(ls[0]..=*ls.last().unwrap())
}

fn links(kv: &[(&str, f64)]) -> HashMap<String, f64> {
    kv.iter().map(|(k, v)| (k.to_string(), *v)).collect()
}

#[test]
fn a_slow_zone_gives_layers_to_the_others_and_runs_stay_contiguous() {
    let ids = experts(24, 8);
    let (_, s0) = plan1(&zoned(), &ids);
    let (_, s1) = plan_with(
        &zoned(),
        &ids,
        &Opts {
            links: links(&[("c", 0.5)]),
            ..Default::default()
        },
    );
    let (a, b) = (layers_of(&s0), layers_of(&s1));
    assert!(b["c"].len() < a["c"].len() && b.values().map(Vec::len).sum::<usize>() == 24);
    assert!(b.values().all(|v| contiguous(v)));
    assert_eq!(zone(&s1, "c")["link_factor"], 0.5);
}

#[test]
fn link_factors_respect_ram_caps() {
    let ids = experts(24, 8);
    let mut m = zoned();
    for n in [3, 4] {
        m.get_mut(&n).unwrap().max_experts = Some(16); // zone b's two nodes hold 4 layers
    }
    let o = Opts {
        links: links(&[("a", 0.25), ("c", 0.25)]),
        ..Default::default()
    };
    let (_, s0) = plan1(&m, &ids);
    let (mp, s1) = plan_with(&m, &ids, &o);
    let (b0, b1) = (n_layers(&s0, "b"), n_layers(&s1, "b"));
    assert!(b1 <= b0.max(4));
    let held = mp.values().filter(|h| **h == 3 || **h == 4).count();
    assert!(held <= (b0 * 8).max(32));
}

#[test]
fn layers_never_change_encoding_class() {
    let ids = experts(24, 8);
    let m = ms(
        json!({"1": {"board": 1}, "2": {"board": 1}, "3": {"board": 2}, "4": {"board": 2, "zone": "far"}}),
    );
    let enc: HashMap<String, i64> =
        HashMap::from([("1".into(), 0), ("2".into(), 1), ("far".into(), 1)]);
    let (_, s0) = plan1(&m, &ids);
    let (_, s1) = plan_with(
        &m,
        &ids,
        &Opts {
            links: links(&[("2", 0.25)]),
            enc: Some(enc.clone()),
            ..Default::default()
        },
    );
    let by_layer = |s: &Value| -> BTreeMap<i64, String> {
        layers_of(s)
            .into_iter()
            .flat_map(|(z, ls)| ls.into_iter().map(move |l| (l, z.clone())))
            .collect()
    };
    let (before, after) = (by_layer(&s0), by_layer(&s1));
    assert!((0..24).all(|l| enc[&before[&l]] == enc[&after[&l]]));
    assert_ne!(before, after); // the class-1 zones traded layers
    let (_, s2) = plan_with(
        &m,
        &ids,
        &Opts {
            links: links(&[("1", 0.25)]),
            enc: Some(enc),
            ..Default::default()
        },
    );
    assert_eq!(layers_of(&s2)["1"], layers_of(&s0)["1"]); // zone 1 is alone in its class
}

// -- federation and Sybil caps (test_federation_node.py, test_privacy.py) ----------------------

#[test]
fn federated_zone_is_kept_whole_and_far() {
    let ids = experts(24, 8);
    let mut m = mesh(&[]);
    m.insert(
        50,
        Member::from_json(&json!({"board": 99, "capacity": 4.0, "zone": "net-a", "rtt_ms": 40.0})),
    );
    m.insert(
        51,
        Member::from_json(&json!({"board": 99, "capacity": 4.0, "zone": "net-a", "rtt_ms": 45.0})),
    );
    let (mp, s) = plan1(&m, &ids);
    for l in 0..24 {
        let zs: BTreeSet<Option<String>> = (0..8)
            .map(|e| m[&mp[&format!("L{l}.E{e}")]].zone.clone())
            .collect();
        assert_eq!(zs.len(), 1);
    }
    assert_eq!(zones(&s)[0]["zone"], "1");
    assert_eq!(zone(&s, "net-a")["round_trip_ms"], 45.0);
    // Twice the LAN capacity, but the internet bonus keeps it to half the layers or fewer.
    assert!((1..=12).contains(&n_layers(&s, "net-a")));
}

#[test]
fn sybil_caps_per_key_and_subnet() {
    let ids = experts(6, 8);
    let mut m = ms(
        json!({"1": {"board": 1, "host": "10.0.0.1"}, "2": {"board": 1, "host": "10.0.0.2"},
        "60": {"board": 99, "capacity": 1.0, "zone": "net-y", "rtt_ms": 30.0, "public": true, "key": "h", "host": "1.1.1.1"}}),
    );
    // One operator: four big public nodes in one /24, one zone, and one honest public node elsewhere.
    for i in 0..4 {
        m.insert(
            50 + i,
            Member::from_json(
                &json!({"board": 99, "capacity": 10.0, "zone": "net-x", "rtt_ms": 20.0,
            "public": true, "key": format!("s{i}"), "host": format!("8.8.8.{}", i + 1)}),
            ),
        );
    }
    let (mp, s) = plan1(&m, &ids);
    for l in 0..6 {
        let hosts: Vec<i64> = (0..8).map(|e| mp[&format!("L{l}.E{e}")]).collect();
        let keys: BTreeSet<&String> = hosts.iter().filter_map(|h| m[h].key.as_ref()).collect();
        for k in keys {
            assert!(
                hosts
                    .iter()
                    .filter(|h| m[h].key.as_ref() == Some(k))
                    .count()
                    <= 2
            ); // 25% per key
        }
        assert!(hosts.iter().filter(|h| (50..54).contains(*h)).count() <= 4); // 50% per /24
    }
    assert!(s["sybil_caps"]["moved"].as_i64().unwrap() > 0);
    let private: Members = m
        .iter()
        .map(|(n, x)| {
            (
                *n,
                Member {
                    public: false,
                    ..x.clone()
                },
            )
        })
        .collect();
    let (mp2, s2) = plan1(&private, &ids);
    assert!(s2.get("sybil_caps").is_none()); // private meshes: unchanged
    assert_eq!(mp2, plan1(&private, &ids).0);
}

#[test]
fn sybil_caps_never_move_an_edge_expert_to_an_untrusted_node() {
    let ids = experts(4, 8);
    let mut m = ms(
        json!({"1": {"board": 1, "capacity": 0.1, "host": "10.0.0.1"},
        "50": {"board": 1, "capacity": 50.0, "host": "8.8.8.1", "public": true, "key": "t"}}),
    );
    for i in 0..3 {
        m.insert(51 + i, Member::from_json(&json!({"board": 1, "capacity": 50.0, "host": format!("9.9.{i}.1"), "public": true, "key": format!("u{i}")})));
    }
    let trusted = BTreeSet::from([1, 50]);
    let o = Opts {
        trusted: Some(&trusted),
        edge: BTreeSet::from([0, 3]),
        ..Default::default()
    };
    let (mp, s) = plan_with(&m, &ids, &o);
    assert!(s["sybil_caps"]["moved"].as_i64().unwrap() > 0);
    for (e, h) in &mp {
        if [0, 3].contains(&layer_n(e)) {
            assert!(trusted.contains(h), "{e} on {h}");
        }
    }
}

/// A small deterministic generator for the join/leave trials.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn random(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn choice<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len())].clone()
    }
}

#[test]
fn edge_layers_stay_trusted_through_joins_and_departures() {
    let ids = experts(12, 8);
    let edge = BTreeSet::from([0, 1, 10, 11]);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for trial in 0..60 {
        let mut m: Members = BTreeMap::from([(1, Member { board: 1, ..lan() })]);
        for n in 2..(3 + rng.below(5) as i64) {
            let x = if rng.random() < 0.5 {
                Member {
                    board: rng.choice(&[1, 2]),
                    capacity: rng.choice(&[0.5, 1.0, 4.0]),
                    ..lan()
                }
            } else {
                Member {
                    board: 99,
                    capacity: rng.choice(&[1.0, 4.0, 16.0]),
                    zone: Some(rng.choice(&["net-a", "net-b"]).to_string()),
                    rtt_ms: Some(10.0 + 70.0 * rng.random()),
                    key: Some(format!("{n:064x}")),
                    ..lan()
                }
            };
            m.insert(n, x);
        }
        for _ in 0..4 {
            // rebalance: nodes come and go
            let trusted: BTreeSet<i64> = m
                .iter()
                .filter(|(_, x)| x.key.is_none() || rng.random() < 0.2)
                .map(|(n, _)| *n)
                .collect();
            let o = Opts {
                trusted: Some(&trusted),
                edge: edge.clone(),
                ..Default::default()
            };
            let (mp, s) = plan_with(&m, &ids, &o);
            for (e, h) in &mp {
                if edge.contains(&layer_n(e)) {
                    assert!(trusted.contains(h), "trial {trial}: {e} on {h}");
                }
            }
            assert_eq!(layers_of(&s).values().map(Vec::len).sum::<usize>(), 12);
            if trusted.len() == m.len() {
                assert_eq!(
                    mp,
                    plan1(&m, &ids).0,
                    "with everyone trusted the rule changes nothing"
                );
            }
            let others: Vec<i64> = m.keys().copied().filter(|n| *n != 1).collect();
            if m.len() > 2 && rng.random() < 0.5 {
                let gone = rng.choice(&others);
                m.remove(&gone);
            } else {
                let n = m.keys().max().unwrap() + 1;
                m.insert(
                    n,
                    Member {
                        board: 99,
                        capacity: 8.0,
                        zone: Some("net-c".into()),
                        rtt_ms: Some(5.0),
                        key: Some(format!("{n:064x}")),
                        ..lan()
                    },
                );
            }
        }
    }
}

// -- the policy: homes and exclusions under the edge rule (test_privacy.py) --------------------

fn policy(members: Value, extra: Value) -> Policy {
    let mut p = Policy::new(1);
    let mut push = json!({"members": members});
    for (k, v) in extra.as_object().unwrap() {
        push[k] = v.clone();
    }
    p.update(&push);
    p
}

fn model(ids: &[String], edge: &[i64]) -> Value {
    json!({"": {"ids": ids, "edge": edge}})
}

#[test]
fn coordinator_homes_and_exclusions_respect_the_edge_rule() {
    let ids = experts(12, 8);
    for mode in ["ring", "board"] {
        let p = policy(
            json!({"1": {"board": 1}, "2": {"board": 1}, "7": {"board": 1, "capacity": 20.0, "trusted": false},
                   "8": {"board": 1, "capacity": 20.0, "trusted": false}}),
            json!({"placement": mode, "models": model(&ids, &[0, 11])}),
        );
        for e in &ids {
            if [0, 11].contains(&layer_n(e)) {
                assert!([1, 2].contains(&p.home(e, None)), "{mode}: {e}");
            }
        }
        assert_eq!(p.exclude("L0.E1"), BTreeSet::from([7, 8]));
        assert!(p.exclude("L5.E1").is_empty());
    }
}

// -- extra copies (test_performance.py, test_hot_replicas.py) ----------------------------------

fn counts(kv: &[(i64, i64)]) -> HashMap<i64, i64> {
    kv.iter().copied().collect()
}

fn replica_members() -> Value {
    json!({"1": {"board": 1, "max_experts": 10}, "2": {"board": 2, "max_experts": 10},
           "3": {"board": 1, "max_experts": 10},
           "4": {"board": 99, "capacity": 9.0, "max_experts": 1000000, "key": "peerkey", "zone": "far"},
           "5": {"board": 1, "max_experts": 2}})
}

#[test]
fn replicas_go_to_distinct_lan_hosts_with_room_same_zone_first() {
    let p = policy(replica_members(), json!({"replicas": 3, "uniform": true}));
    let mut c = counts(&[(5, 2)]);
    assert_eq!(p.replica_targets("L0.E0", &[1], &mut c), vec![3, 2]); // same board first; 4 federated, 5 full
    assert_eq!((c[&3], c[&2]), (1, 1));
    let hybrid = policy(replica_members(), json!({"replicas": 3})); // a board-2 copy would be INT4
    assert_eq!(
        hybrid.replica_targets("L0.E0", &[1], &mut counts(&[(5, 2)])),
        vec![3]
    );
    let one = policy(replica_members(), json!({"replicas": 1}));
    assert!(one
        .replica_targets("L0.E0", &[1], &mut HashMap::new())
        .is_empty());
    let two = policy(replica_members(), json!({"replicas": 2}));
    for i in 0..30 {
        two.replica_targets(&format!("L0.E{i}"), &[1], &mut c); // room is respected over many experts
    }
    assert!(c[&3] <= 10 && c.get(&2).copied().unwrap_or(0) <= 10 && !c.contains_key(&4));
}

#[test]
fn edge_expert_replicas_skip_untrusted_members() {
    let ids = experts(2, 1);
    let p = policy(
        json!({"1": {"board": 1, "max_experts": 10}, "2": {"board": 1, "capacity": 5.0, "max_experts": 10, "trusted": false},
               "3": {"board": 1, "max_experts": 10}}),
        json!({"replicas": 3, "models": model(&ids, &[0])}),
    );
    assert_eq!(
        p.replica_targets("L0.E0", &[1], &mut HashMap::new()),
        vec![3]
    ); // edge layer: not 2
    let mut mid = p.replica_targets("L1.E0", &[1], &mut HashMap::new());
    mid.sort();
    assert_eq!(mid, vec![2, 3]); // middle: any
}

fn four(extra: Value) -> Policy {
    let m = json!({"1": {"board": 1, "max_experts": 100}, "2": {"board": 1, "max_experts": 100},
                   "3": {"board": 1, "max_experts": 100}, "4": {"board": 1, "max_experts": 100}});
    policy(m, extra)
}

#[test]
fn only_hot_experts_get_extra_copies() {
    let p = four(json!({"hot_copies": 3, "hot": ["L0.E1"]}));
    assert_eq!(
        p.replica_targets("L0.E1", &[1], &mut HashMap::new()).len(),
        2
    );
    assert!(p
        .replica_targets("L0.E2", &[1], &mut HashMap::new())
        .is_empty());
    // off by default: no copies even for a hot expert
    let off = four(json!({"hot": ["L0.E1"]}));
    assert!(off
        .replica_targets("L0.E1", &[1], &mut HashMap::new())
        .is_empty());
}

fn zoned_rooms(caps: [f64; 4], zs: [&str; 4], ids: [i64; 4]) -> Value {
    let mut m = json!({});
    for i in 0..4 {
        m[ids[i].to_string()] =
            json!({"board": 1, "zone": zs[i], "capacity": caps[i], "max_experts": 100});
    }
    m
}

#[test]
fn replica_zones_spread_puts_a_copy_in_every_zone_first() {
    let m = zoned_rooms(
        [1.0, 5.0, 1.0, 1.0],
        ["use1", "use1", "use2", "euw1"],
        [1, 2, 3, 4],
    );
    let p = policy(
        m.clone(),
        json!({"replicas": 3, "uniform": true, "replica_zones": "spread"}),
    );
    for primary in [1, 3] {
        let picks = p.replica_targets("L0.E0", &[primary], &mut HashMap::new());
        let zs: BTreeSet<String> = std::iter::once(primary)
            .chain(picks.iter().copied())
            .map(|h| p.members[&h].zone.clone().unwrap())
            .collect();
        assert_eq!(
            zs,
            BTreeSet::from(["use1".into(), "use2".into(), "euw1".into()])
        );
        assert_eq!(picks.len(), 2);
    }
    let hybrid = policy(m, json!({"replicas": 2, "replica_zones": "spread"})); // spread needs a uniform wire
    assert_eq!(
        hybrid.replica_targets("L0.E0", &[1], &mut HashMap::new()),
        vec![2]
    );
}

#[test]
fn replica_zones_spread_covers_the_coordinators_zone_first() {
    let m = zoned_rooms(
        [1.0, 1.0, 9.0, 9.0],
        ["use1", "use1", "use2", "euw1"],
        [1, 2, 3, 4],
    );
    let p = policy(
        m,
        json!({"replicas": 2, "uniform": true, "replica_zones": "spread"}),
    );
    for i in 0..20 {
        // primary in a far zone: the second copy is home
        let picks = p.replica_targets(&format!("L1.E{i}"), &[3], &mut HashMap::new());
        let zs: Vec<String> = picks
            .iter()
            .map(|h| p.members[h].zone.clone().unwrap())
            .collect();
        assert_eq!(zs, vec!["use1".to_string()]);
    }
}

#[test]
fn replica_rebalance_keeps_every_zone_covered_under_spread() {
    let m = zoned_rooms([1.0; 4], ["use1", "use1", "use2", "use2"], [1, 2, 5, 6]);
    let p = policy(
        m.clone(),
        json!({"replicas": 2, "uniform": true, "replica_zones": "spread"}),
    );
    // anchored on 5 (use2) with its home-zone copy on 2; node 6 (use2) becomes its ring home
    assert_eq!(
        p.replica_rebalance_src(Some(5), &[5, 2], 6, &mut HashMap::new()),
        None
    );
    // a home-zone newcomer may take it: zones stay {use1, use2}
    assert_eq!(
        p.replica_rebalance_src(Some(5), &[5, 2], 1, &mut HashMap::new()),
        Some(2)
    );
    let same = policy(m, json!({"replicas": 2, "uniform": true})); // --replica-zones same: unchanged
    assert_eq!(
        same.replica_rebalance_src(Some(5), &[5, 2], 6, &mut HashMap::new()),
        Some(2)
    );
}

// -- several models (test_multimodel.py) -------------------------------------------------------

#[test]
fn the_coordinator_places_each_model_only_where_it_is() {
    let a: Vec<String> = ["L0.E0", "L0.E1", "L1.E0", "L1.E1"]
        .map(String::from)
        .to_vec();
    let b: Vec<String> = ["coder:L0.E0", "coder:L1.E0"].map(String::from).to_vec();
    let models = json!({"": {"ids": a, "edge": []}, "coder": {"ids": b, "edge": []}});
    let both = json!(["", "coder"]);
    let mut members = json!({"1": {"board": 1, "models": both}, "2": {"board": 1, "models": both},
        "3": {"board": 1},                                                     // an older node: the primary only
        "4": {"board": 1, "models": both, "key": "k", "trusted": false}}); // an untrusted peer
    let p = policy(members.clone(), json!({"models": models}));
    let ids = p.expert_ids();
    assert_eq!(ids[..4], a[..]);
    assert_eq!(ids[4..], b[..]);
    assert_eq!(
        p.model_members("coder", &p.members)
            .keys()
            .copied()
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert_eq!(p.model_members("", &p.members).len(), 4); // the primary: everyone hosts it
    for e in &ids[4..] {
        assert!([1, 2].contains(&p.base_home(e, None)));
        assert_eq!(p.cannot_host(e, &p.members), BTreeSet::from([3, 4]));
        assert!(p.exclude(e).is_superset(&BTreeSet::from([3, 4])));
    }
    // a member whose primary is another model gets none of this mesh's primary experts
    members["5"] = json!({"board": 1, "models": [], "foreign": true});
    let p = policy(members.clone(), json!({"models": models}));
    assert!(
        !p.model_members("", &p.members).contains_key(&5)
            && p.cannot_host("L0.E0", &p.members).contains(&5)
    );
    // one model: the member that runs another is left out too, every other one exactly as before
    let one = json!({"": {"ids": a, "edge": []}});
    let p1 = policy(members.clone(), json!({"models": one}));
    assert!(!p1.model_members("", &p1.members).contains_key(&5));
    assert_eq!(p1.cannot_host("L0.E0", &p1.members), BTreeSet::from([5]));
    assert!(a.iter().all(|e| (1..=4).contains(&p1.base_home(e, None))));
    members.as_object_mut().unwrap().remove("5");
    let p1 = policy(members, json!({"models": one}));
    assert!(p1.cannot_host("L0.E0", &p1.members).is_empty());
    let ring = Ring::new((1..=4).map(|n| (n, 1.0)));
    assert_eq!(p1.base_home("L0.E1", None), ring.lookup("L0.E1").unwrap());
}

#[test]
fn an_uncertified_public_peer_holds_nothing() {
    let p = policy(
        json!({"1": {"board": 1}, "2": {"board": 1}, "3": {"board": 1, "public": true, "may_host": false}}),
        json!({}),
    );
    assert_eq!(p.cannot_host("L0.E0", &p.members), BTreeSet::from([3]));
    assert!(experts(4, 8).iter().all(|e| p.base_home(e, None) != 3));
}
