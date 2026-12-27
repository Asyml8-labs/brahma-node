// SPDX-License-Identifier: AGPL-3.0-only
//! Co-activation placement (graphplace.rs): the solver cases of tests/test_graphplace.py, on
//! synthetic traces, and parity with the Python solver on the fixtures it wrote
//! (tests/fixtures/graphplace/graph_*.json).

mod common;

use std::collections::{BTreeMap, HashMap};

use brahma_dataplane::graphplace::{self, fanout, quotas, solve, NodeSpec, Options};
use brahma_dataplane::routestats::merge;
use common::*;

fn plan(rep: &graphplace::Report) -> &graphplace::Plan {
    rep.plan.as_ref().expect("a plan")
}

fn as_map(start: &HashMap<String, i64>) -> BTreeMap<String, i64> {
    start.iter().map(|(k, v)| (k.clone(), *v)).collect()
}

#[test]
fn no_statistics_falls_back_to_the_start_placement() {
    let eids = eids_for(4, 8);
    let nodes = eq_nodes([1, 2]);
    let start = hash_start(&eids, &nodes);
    let (out, rep) = solve(
        &eids,
        &nodes,
        Some(&merge(&[], 4, 8)),
        &start,
        &Options::default(),
    );
    assert_eq!(out, as_map(&start));
    assert_eq!(rep.skipped.as_deref(), Some("no statistics"));
    assert_eq!(
        serde_json::to_value(&rep).unwrap(),
        serde_json::json!({"skipped": "no statistics"})
    );
    let (out, _) = solve(&eids, &nodes, None, &start, &Options::default());
    assert_eq!(out, as_map(&start));
    let one = eq_nodes([1]);
    let st = stats_for(&ts(4, 8, 2), 4, 8, 0);
    let (_, rep) = solve(
        &eids,
        &one,
        Some(&st),
        &eids.iter().map(|e| (e.clone(), 1)).collect(),
        &Options::default(),
    );
    assert_eq!(rep.skipped.as_deref(), Some("one node"));
}

#[test]
fn co_firing_experts_share_nodes_and_fan_out_drops() {
    let (l, e) = (12, 32);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=8);
    let paths = traces(l, e, 4, 1500, 8, 1, 0.1);
    let st = stats_for(&paths[..1000].to_vec(), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (out, rep) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let held = &paths[1000..];
    let (before, after) = (
        fanout(held, &as_map(&start), None),
        fanout(held, &out, None),
    );
    assert!(
        after.per_layer < 0.6 * before.per_layer,
        "{before:?} {after:?}"
    ); // held-out tokens
    let p = plan(&rep);
    assert!(
        p.coact_inside > 3.0 * p.coact_inside_start && p.improvement > 0.0,
        "{p:?}"
    );
}

#[test]
fn capacity_quota_ram_limit_and_load_are_respected() {
    let (l, e) = (12, 32);
    let eids = eids_for(l, e);
    let nodes: BTreeMap<i64, NodeSpec> = [
        (1, node(2.0, None)),
        (2, node(1.0, None)),
        (3, node(1.0, Some(60))),
        (4, node(1.0, None)),
        (5, node(1.0, None)),
    ]
    .into();
    let st = stats_for(&ts(l, e, 4), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let opts = Options {
        mem_slack: 0.1,
        load_slack: 0.25,
        ..Options::default()
    };
    let (out, rep) = solve(&eids, &nodes, Some(&st), &start, &opts);
    let p = plan(&rep);
    let cnt = counts(&out);
    let (n, cap) = (eids.len() as f64, 6.0);
    for (nid, m) in &nodes {
        let c = cnt.get(nid).copied().unwrap_or(0) as i64;
        assert!(c <= (n * m.capacity / cap * 1.1).ceil() as i64);
        assert!(c <= p.quota[nid]);
    }
    assert!(cnt[&3] <= 60);
    let worst0 = worst_load(&st, &start, &nodes);
    let worst = p
        .load_share
        .iter()
        .map(|(k, v)| v / (nodes[k].capacity / cap))
        .fold(f64::MIN, f64::max);
    assert!(worst <= worst0.max(1.25) + 1e-6, "{worst} {worst0}");
}

#[test]
fn a_node_over_its_ram_limit_gives_experts_away() {
    let (l, e) = (4, 16);
    let eids = eids_for(l, e);
    let nodes: BTreeMap<i64, NodeSpec> = [
        (1, node(1.0, Some(10))),
        (2, node(1.0, None)),
        (3, node(1.0, None)),
    ]
    .into();
    let start: HashMap<String, i64> = eids
        .iter()
        .enumerate()
        .map(|(i, x)| (x.clone(), if i < 30 { 1 } else { 2 + i as i64 % 2 }))
        .collect();
    let (out, _) = solve(
        &eids,
        &nodes,
        Some(&stats_for(&ts(l, e, 2), l, e, 0)),
        &start,
        &Options::default(),
    );
    assert!(counts(&out)[&1] <= 10);
}

#[test]
fn solver_is_deterministic() {
    let (l, e) = (8, 16);
    let eids = eids_for(l, e);
    let nodes: BTreeMap<i64, NodeSpec> = [7, 3, 5, 1]
        .into_iter()
        .map(|n| (n, node(1.0 + (n % 2) as f64, None)))
        .collect();
    let st = stats_for(&ts(l, e, 2), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (a, _) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let rev: Vec<String> = eids.iter().rev().cloned().collect();
    let (b, _) = solve(&rev, &nodes, Some(&st), &start, &Options::default());
    assert_eq!(a, b);
}

#[test]
fn cross_layer_edges_keep_a_tokens_path_on_fewer_nodes() {
    let (l, e) = (12, 32);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=8);
    let paths = traces(l, e, 8, 1500, 12, 1, 0.1);
    let st = stats_for(&paths[..1000].to_vec(), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (flat, _) = solve(
        &eids,
        &nodes,
        Some(&st),
        &start,
        &Options {
            cross_weight: 0.0,
            ..Options::default()
        },
    );
    let (deep, rep) = solve(
        &eids,
        &nodes,
        Some(&st),
        &start,
        &Options {
            cross_weight: 0.5,
            ..Options::default()
        },
    );
    let held = &paths[1000..];
    let (f, d) = (fanout(held, &flat, None), fanout(held, &deep, None));
    assert!(d.new_per_layer < 0.8 * f.new_per_layer, "{f:?} {d:?}"); // fewer new nodes from one layer to the next
    assert!(d.per_layer <= 1.1 * f.per_layer, "{f:?} {d:?}"); // without giving the per-layer grouping up
    let p = plan(&rep);
    assert!(p.cross_inside > p.cross_inside_start);
}

#[test]
fn eligibility_keeps_edge_layers_on_trusted_nodes_and_moves_are_capped() {
    let (l, e) = (6, 16);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=4);
    let st = stats_for(&ts(l, e, 2), l, e, 0);
    // trusted 1 and 2 only to begin with
    let start: HashMap<String, i64> = eids
        .iter()
        .enumerate()
        .map(|(i, x)| (x.clone(), 1 + i as i64 % 2))
        .collect();
    let edge = |x: &str| [0, l - 1].contains(&graphplace::layer_of(x));
    let trusted = |x: &str, n: i64| !edge(x) || n == 1 || n == 2;
    let (out, _) = solve(
        &eids,
        &nodes,
        Some(&st),
        &start,
        &Options {
            eligible: Some(&trusted),
            ..Options::default()
        },
    );
    assert!(eids
        .iter()
        .filter(|x| edge(x))
        .all(|x| out[x] == 1 || out[x] == 2));
    let c = counts(&out);
    assert!(c.get(&3).copied().unwrap_or(0) > 0 && c.get(&4).copied().unwrap_or(0) > 0); // empty nodes (just joined) fill up
    let start = hash_start(&eids, &nodes);
    let (capped, rep) = solve(
        &eids,
        &nodes,
        Some(&st),
        &start,
        &Options {
            max_moves: Some(10),
            ..Options::default()
        },
    );
    assert!(
        plan(&rep).moved <= 10 && eids.iter().filter(|x| capped[*x] != start[*x]).count() <= 10
    );
}

#[test]
fn quotas_follow_capacity_and_ram() {
    assert_eq!(
        quotas(100, &[1.0, 1.0, 2.0], &[None, None, None], 0.1),
        vec![28, 28, 55]
    );
    // node 2 holds 10 at most: the others grow, the one furthest below its share first
    assert_eq!(
        quotas(100, &[1.0, 1.0, 2.0], &[None, Some(10), None], 0.0),
        vec![30, 10, 60]
    );
    assert_eq!(
        quotas(10, &[1.0, 1.0], &[Some(3), Some(3)], 0.0),
        vec![5, 5]
    );
}

#[test]
fn fanout_counts_distinct_nodes() {
    let assign: BTreeMap<String, i64> = [("L0.E0", 1), ("L0.E1", 2), ("L1.E0", 1), ("L1.E1", 1)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let paths = vec![vec![vec![0, 1], vec![0, 1]], vec![vec![0, 0], vec![1, 1]]];
    let f = fanout(&paths, &assign, None);
    assert_eq!(
        (f.per_layer, f.per_token, f.new_per_layer),
        (1.25, 1.5, 0.0)
    );
}

#[test]
fn same_plans_as_the_python_solver() {
    let mut names: Vec<String> = std::fs::read_dir(fixture_dir())
        .unwrap()
        .map(|d| d.unwrap().file_name().into_string().unwrap())
        .filter_map(|f| {
            f.strip_prefix("graph_")
                .and_then(|x| x.strip_suffix(".json"))
                .map(|x| format!("graph_{x}"))
        })
        .collect();
    names.sort();
    assert!(names.len() >= 8, "{names:?}");
    let failed: Vec<&String> = names
        .iter()
        .filter(|n| std::panic::catch_unwind(|| check_fixture(n)).is_err())
        .collect();
    assert!(
        failed.is_empty(),
        "differ from the Python solver: {failed:?}"
    );
}
