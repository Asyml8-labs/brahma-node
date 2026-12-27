// SPDX-License-Identifier: AGPL-3.0-only
//! Co-activation placement in the coordinator (coordinator/graph.rs, coact.rs): the plan over the
//! members' routing statistics, the bounded moves that carry it out, the homes they leave (kept in
//! the registry's file), facts in the hexastore and a restart planning from them, slow links,
//! the solver choice, hot experts and the zone moves (level 1) when a link degrades. Ported from
//! the coordinator tests of tests/test_graphplace.py, test_coactfacts.py, test_hyperplace.py,
//! test_adaptive_zones.py and test_hot_replicas.py.

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::coact::{self, Triple};
use brahma_dataplane::coordinator::{Coordinator, NodeLink, Settings};
use brahma_dataplane::discovery::now_s;
use brahma_dataplane::graphplace;
use brahma_dataplane::linkwatch::Change;
use brahma_dataplane::routestats::{export_snapshot, Merged, MAX_PAIRS_PER_LAYER};
use common::{eids_for, snapshot, stats_for, traces, Paths};
use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Value};

/// Members that hold what they are told, node 1's recorder, and a hexastore in memory.
#[derive(Default)]
struct Mesh {
    calls: Mutex<Vec<(i64, String, Value)>>,
    /// node 1's `routing_stats` answer
    stats: Mutex<Value>,
    store: Mutex<BTreeSet<Triple>>,
    store_writes: Mutex<usize>,
    store_down: Mutex<bool>,
}

struct Link(Arc<Mesh>);

fn triple(v: &Value) -> Triple {
    let s = |i: usize| v[i].as_str().unwrap().to_string();
    (s(0), s(1), s(2))
}

impl NodeLink for Link {
    fn call(
        &self,
        node: i64,
        op: &str,
        payload: Value,
        _t: Duration,
    ) -> BoxFuture<'static, Result<Value, String>> {
        let m = self.0.clone();
        let op = op.to_string();
        async move {
            m.calls
                .lock()
                .unwrap()
                .push((node, op.clone(), payload.clone()));
            Ok(match op.as_str() {
                "pull_expert" | "expert_checksum" => json!({"checksum": "c0ffee"}),
                "routing_stats" if node == 1 => m.stats.lock().unwrap().clone(),
                "routing_stats" => json!({"on": false}),
                _ => json!({}),
            })
        }
        .boxed()
    }

    fn store(&self, op: &str, payload: Value) -> BoxFuture<'static, Result<Value, String>> {
        let m = self.0.clone();
        let op = op.to_string();
        async move {
            Ok(match op.as_str() {
                _ if *m.store_down.lock().unwrap() => {
                    return Err("ConnectionError: owner down".into())
                }
                "store_scan" => {
                    let st = m.store.lock().unwrap();
                    let mut rows = BTreeSet::new();
                    for q in payload["scans"].as_array().unwrap() {
                        let (p, o) = (q[1].as_str().unwrap(), q[2].as_str());
                        for t in st.iter() {
                            if t.1 == p && o.map_or(true, |o| t.2 == o) {
                                rows.insert(t.clone());
                            }
                        }
                    }
                    json!({"rows": rows.into_iter().map(|(s, p, o)| json!([s, p, o])).collect::<Vec<_>>()})
                }
                "store_write" => {
                    let mut st = m.store.lock().unwrap();
                    let (add, drop) = (payload["add"].as_array().unwrap(), payload["drop"].as_array().unwrap());
                    for t in drop {
                        st.remove(&triple(t));
                    }
                    for t in add {
                        st.insert(triple(t));
                    }
                    *m.store_writes.lock().unwrap() += add.len() + drop.len();
                    json!({})
                }
                other => return Err(format!("unknown store op {other}")),
            })
        }
        .boxed()
    }

    fn probe(&self, _node: i64, _addr: &str) -> BoxFuture<'static, Option<String>> {
        async { None }.boxed()
    }

    fn push(&self, _update: Value) -> BoxFuture<'static, Result<(), String>> {
        async { Ok(()) }.boxed()
    }
}

fn export(paths: &Paths, l_n: usize, e_n: usize) -> Value {
    let s = export_snapshot(
        Some(&snapshot(paths, l_n, e_n, 1024, 0)),
        MAX_PAIRS_PER_LAYER,
    );
    serde_json::from_str(&s.to_string()).unwrap()
}

struct Setup {
    l_n: usize,
    e_n: usize,
    members: Value,
    extra: Value,
    edge: bool,
}

impl Setup {
    fn new(members: Value) -> Setup {
        Setup {
            l_n: 6,
            e_n: 16,
            members,
            extra: json!({}),
            edge: true,
        }
    }
}

/// A coordinator (node 1) with every expert on its policy home, node 1 having recorded
/// `traces(L, E, k=2, T=600)`; `dir`: where the registry persists.
fn coordinator(
    s: &Setup,
    dir: Option<&Path>,
    mesh: Option<Arc<Mesh>>,
) -> (Arc<Coordinator>, Arc<Mesh>) {
    let mesh = mesh.unwrap_or_default();
    let paths = traces(s.l_n, s.e_n, 2, 600, 8, 1, 0.1);
    *mesh.stats.lock().unwrap() = export(&paths, s.l_n, s.e_n);
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: dir.map(|d| d.join("registry.json")),
            lease_ttl_s: 60.0,
            hold_s: 60.0,
            beat_s: None,
        },
        Arc::new(Link(mesh.clone())),
    )
    .unwrap();
    let edge: Vec<usize> = if s.edge { vec![0, s.l_n - 1] } else { vec![] };
    let mut p = json!({
        "members": s.members, "models": {"": {"ids": eids_for(s.l_n, s.e_n), "edge": edge}},
        "coact_model": "tiny",
        "graph": {"min_tokens": 100, "min_gain": 0.02, "max_moves": 1.0, "moves_per_tick": 4,
                  "cross_weight": 0.5, "interval_s": 120, "cooldown_s": 0},
    });
    for (k, v) in s.extra.as_object().unwrap() {
        match (k.as_str(), v.as_object()) {
            ("graph", Some(g)) => {
                for (gk, gv) in g {
                    p["graph"][gk] = gv.clone();
                }
            }
            _ => p[k] = v.clone(),
        }
    }
    c.set_policy(&p);
    place_on_homes(&c, true);
    c.set_policy(&json!({"assigned": true}));
    (c, mesh)
}

fn homes(c: &Coordinator, base: bool) -> BTreeMap<String, i64> {
    let ids = c.policy().primary_ids().to_vec();
    let pol = c.policy();
    ids.into_iter()
        .map(|e| {
            let h = if base {
                pol.base_home(&e, None)
            } else {
                pol.home(&e, None)
            };
            (e, h)
        })
        .collect()
}

fn place_on_homes(c: &Coordinator, base: bool) {
    for (e, h) in homes(c, base) {
        c.with_registry(|r| {
            let v = r.get(&e).map_or(0, |x| x.version);
            assert!(r.cas(&e, v, &[h], "ACTIVE", Some(h), now_s()).0);
        });
    }
}

fn host_of(c: &Coordinator, eid: &str) -> Vec<i64> {
    c.with_registry(|r| {
        r.get(eid)
            .map(|x| x.live_hosts(now_s()))
            .unwrap_or_default()
    })
}

fn pulls(m: &Mesh) -> usize {
    m.calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, o, _)| o == "pull_expert")
        .count()
}

fn lan(n: i64, extra: Value) -> Value {
    let mut m = json!({});
    for i in 1..=n {
        m[i.to_string()] = json!({"board": 1, "capacity": 1.0});
        for (k, v) in extra.as_object().unwrap() {
            m[i.to_string()][k] = v.clone();
        }
    }
    m
}

fn target(c: &Coordinator) -> usize {
    c.graph_state()["pending_moves"].as_u64().unwrap() as usize
}

async fn drain(c: &Arc<Coordinator>, per: usize) {
    for _ in 0..1000 {
        if target(c) == 0 {
            return;
        }
        c.graph_migrate(per).await;
    }
    panic!("the plan never finished");
}

#[tokio::test]
async fn the_coordinator_plans_and_migrates_a_bounded_number_per_tick() {
    let dir = tempfile::tempdir().unwrap();
    let s = Setup::new(lan(4, json!({"max_experts": 100})));
    let (c, m) = coordinator(&s, Some(dir.path()), None);
    let rep = c.graph_plan(false).await;
    assert_eq!(rep["accepted"], json!(true));
    let pending = target(&c);
    assert!(rep["moves"].as_u64().unwrap() as usize == pending && pending > 8);
    c.graph_migrate(4).await;
    assert_eq!(pulls(&m), 4);
    assert_eq!(target(&c), pending - 4);
    let now = homes(&c, false);
    for (e, n) in c.policy().graph_homes.clone() {
        // the policy's home follows the plan
        assert_eq!(now[&e], n);
        assert_eq!(host_of(&c, &e), vec![n]);
        assert_eq!(c.with_registry(|r| r.get(&e).unwrap().home), Some(n));
    }
    drain(&c, 4).await;
    let saved_homes = c.policy().graph_homes.clone();
    c.with_registry(|r| r.flush());
    let file: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("registry.json")).unwrap()).unwrap();
    assert_eq!(file["graph"]["placement"], json!("ring"));
    let on_disk: HashMap<String, i64> =
        serde_json::from_value(file["graph"]["homes"].clone()).unwrap();
    assert_eq!(on_disk, saved_homes);
    c.clear_graph();
    assert!(c.policy().graph_homes.is_empty());
    assert_eq!(homes(&c, false), homes(&c, true));
    c.stop();
}

#[tokio::test]
async fn saved_homes_come_back_after_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let s = Setup::new(lan(4, json!({"max_experts": 100})));
    let (c, _m) = coordinator(&s, Some(dir.path()), None);
    c.graph_plan(false).await;
    drain(&c, 8).await;
    let saved = c.policy().graph_homes.clone();
    assert!(!saved.is_empty());
    c.stop();
    let (c2, _m2) = coordinator(&s, Some(dir.path()), None);
    c2.graph_tick().await; // loads the homes of this placement
    assert_eq!(c2.policy().graph_homes, saved);
    c2.stop();
}

#[tokio::test]
async fn experts_never_move_across_boards_under_hybrid() {
    let members =
        json!({"1": {"board": 1}, "2": {"board": 1}, "3": {"board": 2}, "4": {"board": 2}});
    let board = |n: i64| members[n.to_string()]["board"].as_i64().unwrap();
    let (c, _) = coordinator(&Setup::new(members.clone()), None, None);
    c.graph_plan(false).await;
    let base = homes(&c, true);
    let moves = c.graph_targets();
    assert!(!moves.is_empty());
    for (e, dst) in &moves {
        assert_eq!(board(*dst), board(base[e]));
    }
    let mut s = Setup::new(members.clone());
    s.extra = json!({"uniform": true}); // one encoding everywhere
    let (c16, _) = coordinator(&s, None, None);
    c16.graph_plan(false).await;
    let base = homes(&c16, true);
    assert!(c16
        .graph_targets()
        .iter()
        .any(|(e, d)| board(*d) != board(base[e])));
}

#[tokio::test]
async fn federated_groups_are_skipped_and_edge_layers_stay_trusted() {
    let mut members = lan(3, json!({}));
    members["3"]["trusted"] = json!(false);
    let (c, _) = coordinator(&Setup::new(members), None, None);
    c.graph_plan(false).await;
    for (e, dst) in c.graph_targets() {
        if [0, 5].contains(&graphplace::layer_of(&e)) {
            assert_ne!(dst, 3);
        }
    }
    let mut fed = lan(3, json!({}));
    fed["3"]["key"] = json!("peer");
    let (cf, _) = coordinator(&Setup::new(fed), None, None);
    let rep = cf.graph_plan(false).await;
    assert!(cf.graph_targets().is_empty());
    assert_eq!(rep["groups"], json!(0));
}

#[tokio::test]
async fn without_statistics_the_plan_waits() {
    let mut s = Setup::new(lan(3, json!({})));
    s.extra = json!({"graph": {"min_tokens": 1e6}});
    let (c, _) = coordinator(&s, None, None);
    let rep = c.graph_plan(false).await;
    assert!(rep["skipped"].is_string());
    assert!(c.graph_targets().is_empty());
    assert_eq!(homes(&c, false), homes(&c, true));
}

#[tokio::test]
async fn the_host_objective_unless_told_pairs() {
    let (c, _) = coordinator(&Setup::new(lan(4, json!({"max_experts": 100}))), None, None);
    let rep = c.graph_plan(false).await;
    assert_eq!(rep["accepted"], json!(true));
    assert_eq!(rep["solver"], json!(["hosts"]));
    assert!(
        rep["hosts_per_set"][0].as_f64().unwrap() < rep["hosts_per_set_start"][0].as_f64().unwrap()
    );
    let mut s = Setup::new(lan(4, json!({"max_experts": 100})));
    s.extra = json!({"graph": {"objective": "pairs"}});
    let (c, _) = coordinator(&s, None, None);
    let rep = c.graph_plan(false).await;
    assert_eq!(rep["accepted"], json!(true), "{rep}");
    assert_eq!(rep["solver"], json!(["pairs"]));
    assert_eq!(rep["hosts_per_set"], json!([null]));
}

// -- facts ---------------------------------------------------------------------------------------

#[tokio::test]
async fn facts_are_written_partitioned_on_and_a_restart_reuses_them() {
    let s = Setup::new(lan(4, json!({"max_experts": 200})));
    let (c, m) = coordinator(&s, None, None);
    let rep = c.graph_plan(false).await;
    assert_eq!(rep["accepted"], json!(true));
    assert_eq!(rep["solver"], json!(["hosts"]));
    let n = m.store.lock().unwrap().len();
    assert!(n > 0 && c.graph_state()["coactivation_facts"] == json!(n));
    assert!(m
        .store
        .lock()
        .unwrap()
        .iter()
        .all(|t| t.0.starts_with("tiny:")));
    let writes = *m.store_writes.lock().unwrap();
    c.graph_plan(false).await; // same statistics: nothing to rewrite
    assert_eq!(*m.store_writes.lock().unwrap(), writes);
    // restarted, nothing recorded yet: planned from the facts alone, pairs only (sets are no facts)
    let (c2, m2) = coordinator(&s, None, Some(m.clone()));
    *m2.stats.lock().unwrap() = json!({"on": false});
    let rep2 = c2.graph_plan(false).await;
    assert_eq!(rep2["accepted"], json!(true));
    assert!(rep2["moves"].as_u64().unwrap() > 0);
    assert_eq!(rep2["solver"], json!(["pairs"]));
}

#[tokio::test]
async fn store_trouble_falls_back_to_fresh_statistics() {
    let mesh = Arc::new(Mesh::default());
    *mesh.store_down.lock().unwrap() = true;
    let (c, _) = coordinator(&Setup::new(lan(3, json!({}))), None, Some(mesh));
    assert_eq!(c.graph_plan(false).await["accepted"], json!(true));
}

fn stats(l_n: usize, e_n: usize, t_n: usize, seed: u64) -> Merged {
    stats_for(&traces(l_n, e_n, 4, t_n, 8, seed, 0.1), l_n, e_n, 0)
}

#[test]
fn facts_round_trip_keeps_the_heavy_edges() {
    let (l_n, e_n) = (12, 32);
    let st = stats(l_n, e_n, 600, 1);
    let fs = coact::facts(&st, "tiny", Some(1000), &BTreeSet::new());
    let back = coact::merged(&fs, "tiny", l_n, e_n);
    let mut checked = 0;
    for l in 0..l_n {
        for i in 0..e_n {
            for j in 0..e_n {
                let a = st.co(l, i, j) / st.tokens * coact::SCALE;
                if i != j && a > 0.0 {
                    let b = back.co(l, i, j);
                    assert!((b - a).abs() <= 0.1 * a, "{a} vs {b}"); // snapped to 2^(1/4) steps
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 100);
    assert!(fs.iter().all(|t| coact::PREDICATES.contains(&t.1.as_str())));
    assert!(fs.iter().any(|t| t.2 == coact::FOLLOWS));
}

#[test]
fn small_changes_rewrite_few_facts() {
    let (l_n, e_n) = (12, 32);
    let a = coact::facts(&stats(l_n, e_n, 2000, 3), "tiny", None, &BTreeSet::new());
    let mut st = stats(l_n, e_n, 2000, 3);
    for x in st.co.iter_mut() {
        *x *= 1.02; // 2% drift
    }
    for x in st.act.iter_mut() {
        *x *= 1.02;
    }
    st.tokens *= 1.02;
    let b = coact::facts(&st, "tiny", None, &coact::edge_entities(&a));
    let changed = a.symmetric_difference(&b).count();
    assert!(changed < a.len() / 10, "{changed} of {}", a.len());
}

#[test]
fn malformed_facts_are_skipped() {
    let (l_n, e_n, m) = (12, 32, "tiny");
    let good = coact::facts(&stats(l_n, e_n, 200, 5), m, None, &BTreeSet::new());
    let c = good.iter().find(|t| t.2 == coact::COACT).unwrap().0.clone();
    let t = |s: &str, p: &str, o: &str| (s.to_string(), p.to_string(), o.to_string());
    let x = format!("{m}:coact/x");
    let y = format!("{m}:follows/y");
    let bad: BTreeSet<Triple> = [
        t(&x, coact::RDF_TYPE, coact::COACT),
        t(&x, coact::EDGE_OF, &format!("{m}:L0.E99")),
        t(&x, coact::EDGE_OF, &format!("{m}:L0.E1")),
        t(&x, coact::RATE, "\"0.5\""),
        t(&c, coact::RATE, "\"7\""),
        t(&c, coact::RATE, "\"nan\""),
        t(&y, coact::RDF_TYPE, coact::FOLLOWS),
        t(&y, coact::EDGE_FROM, &format!("{m}:L3.E1")),
        t(&y, coact::EDGE_TO, &format!("{m}:L2.E1")),
        t(&y, coact::RATE, "\"0.1\""),
        t("other:coact/z", coact::RDF_TYPE, coact::COACT),
        t(&format!("{m}:L99.E0"), coact::ACT_RATE, "\"0.5\""),
    ]
    .into_iter()
    .collect();
    let clean = coact::merged(&good, m, l_n, e_n);
    let all: BTreeSet<Triple> = good.union(&bad).cloned().collect();
    let dirty = coact::merged(&all, m, l_n, e_n);
    assert_eq!(dirty.act, clean.act);
    assert_eq!(dirty.cross, clean.cross);
    assert_eq!(dirty.tokens, clean.tokens);
    // `c` got a bad second rate ("nan" is rejected, "7" is above 1): only its first stays, so the
    // edges equal the clean ones
    assert_eq!(dirty.co, clean.co);
}

// -- slow links ----------------------------------------------------------------------------------

#[tokio::test]
async fn a_far_node_gets_a_sixteenth_share() {
    let mut s = Setup::new(lan(9, json!({})));
    let floors: serde_json::Map<String, Value> = (2..=9)
        .map(|n| {
            (
                n.to_string(),
                json!(if n == 9 { 70.0 } else { 2.0 + n as f64 * 0.01 }),
            )
        })
        .collect();
    s.extra = json!({"floors": floors});
    let (c, _) = coordinator(&s, None, None);
    let nodes: Vec<i64> = (1..=9).collect();
    let slow = brahma_dataplane::coordinator::graph::node_link_factors(&c.policy(), &nodes);
    assert_eq!(slow, BTreeMap::from([(9, 1.0 / 16.0)]));
    c.set_policy(&json!({"graph": {"link_adapt": "off"}}));
    assert!(
        brahma_dataplane::coordinator::graph::node_link_factors(&c.policy(), &nodes).is_empty()
    );
}

// -- hot experts ---------------------------------------------------------------------------------

#[tokio::test]
async fn experts_at_half_of_the_tokens_are_hot() {
    let mut s = Setup::new(lan(2, json!({"max_experts": 8})));
    s.l_n = 2;
    s.e_n = 4;
    s.edge = false;
    s.extra = json!({"hot_copies": 2});
    let (c, m) = coordinator(&s, None, None);
    let mut act = vec![vec![0.0; 4]; 2];
    act[0][1] = 500.0;
    act[0][2] = 499.0;
    act[1][3] = 1000.0;
    let sets = |l: usize| json!({"weight": 1.0, "sets": [[l, l + 1]]});
    *m.stats.lock().unwrap() = json!({"on": true, "layers": 2, "experts": 4, "tokens": 1000.0,
                                     "act": act, "co": {"0": [[1, 2, 400.0]], "1": [[0, 3, 1.0]]},
                                     "edges": {"0": sets(0), "1": sets(1)}});
    let rep = c.refresh_hot(true).await;
    let hot: BTreeSet<String> = c.policy().hot.iter().cloned().collect();
    assert_eq!(hot, ["L0.E1".to_string(), "L1.E3".to_string()].into());
    assert_eq!(rep["added"], json!(2)); // each gets its second copy
}

// -- zones that change (level 1) -----------------------------------------------------------------

fn zoned(room: Option<i64>) -> Value {
    let mut m = json!({});
    for (n, z) in [(1, "a"), (2, "a"), (3, "b"), (4, "b"), (5, "c"), (6, "c")] {
        m[n.to_string()] = json!({"board": 1, "capacity": 1.0, "zone": z});
        if let Some(r) = room {
            m[n.to_string()]["max_experts"] = json!(r);
        }
    }
    m
}

fn zone(members: &Value, n: i64) -> String {
    members[n.to_string()]["zone"].as_str().unwrap().to_string()
}

fn board_setup(members: Value, graph: &str) -> Setup {
    let mut s = Setup::new(members);
    s.l_n = 24;
    s.e_n = 8;
    s.edge = false;
    s.extra = json!({"placement": "board", "graph": {"placement": graph}});
    s
}

#[tokio::test]
async fn layers_move_off_a_degraded_zone_a_few_per_tick() {
    let members = zoned(None);
    let (c, m) = coordinator(&board_setup(members.clone(), "off"), None, None);
    let before: BTreeMap<String, String> = homes(&c, true)
        .into_iter()
        .map(|(e, h)| (e, zone(&members, h)))
        .collect();
    c.set_link_factors([("c".to_string(), 0.125)].into()); // zone c's link got slow
    let rep = c.graph_plan(false).await;
    let base = homes(&c, true);
    let moved: BTreeSet<String> = base
        .iter()
        .filter(|(e, h)| zone(&members, **h) != before[*e])
        .map(|(e, _)| e.clone())
        .collect();
    assert!(!moved.is_empty());
    assert_eq!(rep["zone_moves"], json!(moved.len()));
    assert_eq!(
        c.graph_targets().keys().cloned().collect::<BTreeSet<_>>(),
        moved
    );
    c.graph_migrate(4).await;
    assert_eq!(pulls(&m), 4); // bounded per tick
    drain(&c, 4).await;
    for (e, h) in &base {
        let hs = host_of(&c, e);
        assert_eq!(hs.len(), 1);
        assert_eq!(zone(&members, hs[0]), zone(&members, *h)); // every expert in its layer's new zone
    }
    let in_c = base
        .keys()
        .filter(|e| zone(&members, host_of(&c, e)[0]) == "c")
        .count();
    assert!(in_c < before.values().filter(|z| *z == "c").count());
    assert_eq!(c.graph_plan(false).await["zone_moves"], json!(0)); // converged
}

#[tokio::test]
async fn level_two_runs_inside_the_new_zone_within_capacity() {
    let members = zoned(Some(40)); // 6 x 40 = 240 slots for 192 experts
    let (c, _) = coordinator(&board_setup(members.clone(), "on"), None, None);
    c.set_link_factors([("c".to_string(), 0.125)].into());
    c.graph_plan(true).await;
    drain(&c, 8).await;
    let mut hosted: HashMap<i64, usize> = HashMap::new();
    let base = homes(&c, true);
    let now = homes(&c, false);
    for e in base.keys() {
        let h = host_of(&c, e)[0];
        *hosted.entry(h).or_default() += 1;
        assert_eq!(zone(&members, h), zone(&members, base[e])); // level 1 holds
        assert_eq!(now[e], h);
    }
    assert!(hosted.values().all(|&n| n <= 40)); // RAM at level 2
}

#[tokio::test]
async fn ring_placement_makes_no_zone_moves() {
    let mut s = board_setup(zoned(None), "off");
    s.extra = json!({"placement": "ring", "graph": {"placement": "off"}});
    let (c, _) = coordinator(&s, None, None);
    c.set_link_factors([("c".to_string(), 0.125)].into());
    assert_eq!(c.graph_plan(false).await["zone_moves"], json!(0));
}

#[tokio::test]
async fn the_plan_op_waits_for_every_move_and_plans_again() {
    let (c, _) = coordinator(&Setup::new(lan(4, json!({"max_experts": 100}))), None, None);
    let r = c
        .handle("coord_graph_plan", &json!({"wait": true, "rounds": 3}))
        .await
        .unwrap();
    assert_eq!(r["ok"], json!(true));
    assert_eq!(r["pending_moves"], json!(0));
    assert!(r["homes"].as_u64().unwrap() > 8);
    let rounds = r["rounds"].as_array().unwrap();
    assert!(!rounds.is_empty() && rounds.len() <= 3);
    assert_eq!(rounds[0]["accepted"], json!(true));
    let st = c.handle("coord_graph_state", &json!({})).await.unwrap();
    assert_eq!(st["homes"], r["homes"]);
}

#[tokio::test]
async fn a_new_placement_policy_drops_the_homes() {
    let (c, _) = coordinator(&Setup::new(lan(4, json!({"max_experts": 100}))), None, None);
    c.graph_tick().await; // the homes of this placement are loaded (none yet)
    c.graph_plan(false).await;
    drain(&c, 8).await;
    assert!(!c.policy().graph_homes.is_empty());
    c.set_policy(&json!({"placement": "board"}));
    assert!(c.policy().graph_homes.is_empty());
    assert_eq!(target(&c), 0);
}

#[tokio::test]
async fn the_link_watch_moves_layers_off_a_zone_whose_floor_degrades() {
    let (c, _) = coordinator(&board_setup(zoned(None), "off"), None, None);
    // zone a (node 2) has no calls flowing: it is pinged instead
    let floors = |ms: f64| json!({"floors": {"3": 3.0, "4": 3.0, "5": ms, "6": ms}});
    c.set_policy(&floors(3.0));
    for t in 0..3 {
        assert_eq!(c.watch_links(t as f64).await, None); // first sight sets the normals
    }
    assert!(c.policy().links.is_empty());
    c.set_policy(&floors(30.0)); // zone c's link got slow
    let mut kind = None;
    for t in 3..6 {
        kind = kind.or(c.watch_links(t as f64).await);
    }
    assert_eq!(kind, Some(Change::Worse));
    let links = c.policy().links.clone();
    assert!(links["c"] < 1.0 && !links.contains_key("b"), "{links:?}");
    let st = c.handle("coord_graph_state", &json!({})).await.unwrap();
    assert!(st["links"]["zones"]["c"]["factor"].as_f64().unwrap() < 1.0);
    assert!(st["links"]["zones"]["a"]["ms"]["probe"].is_number());
    assert!(st["links"]["zones"]["a"]["ms"].get("traffic").is_none());
    assert!(c.graph_plan(false).await["zone_moves"].as_u64().unwrap() > 0);
}
