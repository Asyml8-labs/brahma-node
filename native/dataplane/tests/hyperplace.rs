// SPDX-License-Identifier: AGPL-3.0-only
//! Host fan-out placement (hyperplace.rs): the solver cases of tests/test_hyperplace.py, on
//! synthetic traces, and parity with the Python solver on the fixtures it wrote
//! (tests/fixtures/graphplace/hyper_*.json).

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};

use brahma_dataplane::graphplace::{self, fanout, NodeSpec, Options, Plan, Report};
use brahma_dataplane::hyperplace::solve;
use brahma_dataplane::routestats::{merge, Merged};
use common::*;

fn plan(rep: &Report) -> &Plan {
    rep.plan.as_ref().expect("a plan")
}

fn hosts(paths: &[Vec<Vec<usize>>], assign: &BTreeMap<String, i64>) -> f64 {
    fanout(paths, assign, None).per_layer
}

/// Weighted mean distinct nodes per sampled set of each layer, and the total weight.
fn lam(st: &Merged, assign: &dyn Fn(&str) -> i64) -> (f64, f64) {
    let (mut num, mut tot) = (0.0, 0.0);
    for (l, (sets, w)) in &st.edges {
        for (s, &x) in sets.iter().zip(w) {
            let n: BTreeSet<i64> = s.iter().map(|e| assign(&format!("L{l}.E{e}"))).collect();
            num += n.len() as f64 * x;
            tot += x;
        }
    }
    (num / tot, tot)
}

fn uneven() -> BTreeMap<i64, NodeSpec> {
    [
        (1, node(2.0, None)),
        (2, node(1.0, None)),
        (3, node(1.0, Some(60))),
        (4, node(1.0, None)),
        (5, node(1.0, None)),
    ]
    .into()
}

#[test]
fn without_sets_it_is_the_pair_solver() {
    let (l, e) = (6, 16);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=4);
    let mut st = stats_for(&ts(l, e, 2), l, e, 0);
    let start = hash_start(&eids, &nodes);
    st.edges.clear();
    let (a, rep) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let (b, _) = graphplace::solve(&eids, &nodes, Some(&st), &start, &Options::default());
    assert_eq!(a, b);
    assert_eq!(rep.solver.as_deref(), Some("pairs"));
    let (out, rep) = solve(
        &eids,
        &nodes,
        Some(&merge(&[], l, e)),
        &start,
        &Options::default(),
    );
    assert_eq!(out, start.iter().map(|(k, v)| (k.clone(), *v)).collect());
    assert_eq!(rep.solver.as_deref(), Some("pairs"));
}

#[test]
fn whole_top_k_sets_land_on_fewer_nodes_than_with_pairs() {
    let (l, e, k) = (12, 32, 8);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=8);
    let paths = traces(l, e, k, 1500, 12, 1, 0.15);
    let st = stats_for(&paths[..1000].to_vec(), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (pairs, _) = graphplace::solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let (hyper, rep) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let held = &paths[1000..];
    let start_m: BTreeMap<String, i64> = start.iter().map(|(k, v)| (k.clone(), *v)).collect();
    assert!(hosts(held, &hyper) < 0.5 * hosts(held, &start_m));
    assert!(hosts(held, &hyper) < hosts(held, &pairs));
    let p = plan(&rep);
    assert_eq!(rep.solver.as_deref(), Some("hosts"));
    assert!(p.hosts_per_set < p.hosts_per_set_start && p.improvement > 0.0);
}

#[test]
fn report_is_the_exact_objective_of_the_assignment() {
    let (l, e) = (4, 16);
    let eids = eids_for(l, e);
    let nodes = eq_nodes(1..=4);
    let st = stats_for(&traces(l, e, 4, 400, 8, 1, 0.1), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (out, rep) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let p = plan(&rep);
    let (after, tot) = lam(&st, &|x| out[x]);
    let (before, _) = lam(&st, &|x| start[x]);
    assert!(
        (p.hosts_per_set.unwrap() - after).abs() <= 1e-3
            && (p.hosts_per_set_start.unwrap() - before).abs() <= 1e-3
    );
    let saved: f64 = st
        .edges
        .values()
        .map(|(s, w)| w.iter().map(|x| x * (s[0].len() - 1) as f64).sum::<f64>())
        .sum();
    assert!((p.total_weight - saved).abs() <= 1e-4 * saved);
    let d = (before - after) * tot;
    assert!(((p.objective - p.objective_start) - d).abs() <= 1e-3 * d.abs());
}

#[test]
fn capacity_ram_load_eligibility_and_moves_are_respected() {
    let (l, e) = (12, 32);
    let eids = eids_for(l, e);
    let nodes = uneven();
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
    assert!(
        nodes
            .keys()
            .all(|n| cnt.get(n).copied().unwrap_or(0) as i64 <= p.quota[n])
            && cnt[&3] <= 60
    );
    let cap = 6.0;
    let worst0 = worst_load(&st, &start, &nodes);
    let worst = p
        .load_share
        .iter()
        .map(|(k, v)| v / (nodes[k].capacity / cap))
        .fold(f64::MIN, f64::max);
    assert!(worst <= worst0.max(1.25) + 1e-6);
    let trusted =
        |x: &str, n: i64| ![0, l - 1].contains(&graphplace::layer_of(x)) || n == 1 || n == 2;
    let alt: HashMap<String, i64> = eids
        .iter()
        .enumerate()
        .map(|(i, x)| (x.clone(), 1 + i as i64 % 2))
        .collect();
    let (out, _) = solve(
        &eids,
        &nodes,
        Some(&st),
        &alt,
        &Options {
            eligible: Some(&trusted),
            ..Options::default()
        },
    );
    assert!(eids
        .iter()
        .filter(|x| [0, l - 1].contains(&graphplace::layer_of(x)))
        .all(|x| out[x] == 1 || out[x] == 2));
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

/// Loads compare as shares of each node's cap: a move from a big node to a small one must not
/// count as "no worse" because the small node ends below the big one's absolute load.
#[test]
fn load_bound_holds_with_uneven_capacities_whatever_sets_are_sampled() {
    let (l, e) = (12, 32);
    let eids = eids_for(l, e);
    let layouts = [
        uneven(),
        [
            (1, node(1.0, None)),
            (2, node(3.0, None)),
            (3, node(1.0, Some(50))),
            (4, node(0.25, None)),
            (5, node(2.0, None)),
            (6, node(1.0, None)),
        ]
        .into(),
    ];
    let paths = ts(l, e, 4);
    for nodes in &layouts {
        let start = hash_start(&eids, nodes);
        let cap: f64 = nodes.values().map(|m| m.capacity).sum();
        for seed in 0..6 {
            let st = stats_for(&paths, l, e, seed);
            let worst0 = worst_load(&st, &start, nodes);
            for hyper in [true, false] {
                let opts = Options {
                    mem_slack: 0.1,
                    load_slack: 0.25,
                    ..Options::default()
                };
                let (out, rep) = if hyper {
                    solve(&eids, nodes, Some(&st), &start, &opts)
                } else {
                    graphplace::solve(&eids, nodes, Some(&st), &start, &opts)
                };
                let p = plan(&rep);
                let cnt = counts(&out);
                for (n, m) in nodes {
                    let c = cnt.get(n).copied().unwrap_or(0) as i64;
                    assert!(c <= p.quota[n] && c <= m.max_experts.unwrap_or(i64::MAX));
                }
                let worst = p
                    .load_share
                    .iter()
                    .map(|(k, v)| v / (nodes[k].capacity / cap))
                    .fold(f64::MIN, f64::max);
                assert!(
                    worst <= worst0.max(1.25) + 1e-6,
                    "hyper {hyper} seed {seed}: {worst} {worst0}"
                );
            }
        }
    }
}

#[test]
fn a_full_group_still_improves_by_swapping() {
    let (l, e) = (8, 16);
    let eids = eids_for(l, e);
    let per = (l * e / 4) as i64;
    let nodes: BTreeMap<i64, NodeSpec> = (1..=4).map(|n| (n, node(1.0, Some(per)))).collect(); // no free slot anywhere
    let st = stats_for(&traces(l, e, 4, 1500, 4, 1, 0.1), l, e, 0);
    let start: HashMap<String, i64> = eids
        .iter()
        .enumerate()
        .map(|(i, x)| (x.clone(), 1 + (i as i64 * 7) % 4))
        .collect();
    let (out, rep) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    assert!(counts(&out).values().all(|&c| c as i64 == per));
    let p = plan(&rep);
    assert!(p.hosts_per_set < p.hosts_per_set_start);
}

#[test]
fn solver_is_deterministic() {
    let (l, e) = (8, 16);
    let eids = eids_for(l, e);
    let nodes: BTreeMap<i64, NodeSpec> = [7, 3, 5, 1]
        .into_iter()
        .map(|n| (n, node(1.0 + (n % 2) as f64, None)))
        .collect();
    let st = stats_for(&ts(l, e, 4), l, e, 0);
    let start = hash_start(&eids, &nodes);
    let (a, _) = solve(&eids, &nodes, Some(&st), &start, &Options::default());
    let rev: Vec<String> = eids.iter().rev().cloned().collect();
    let (b, _) = solve(&rev, &nodes, Some(&st), &start, &Options::default());
    assert_eq!(a, b);
}

#[test]
fn cross_layer_alignment_keeps_lambda_and_shortens_paths() {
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
    let (deep, _) = solve(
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
    assert!(
        d.new_per_layer <= f.new_per_layer && d.per_layer <= 1.1 * f.per_layer,
        "{f:?} {d:?}"
    );
}

#[test]
fn same_plans_as_the_python_solver() {
    let mut names: Vec<String> = std::fs::read_dir(fixture_dir())
        .unwrap()
        .map(|d| d.unwrap().file_name().into_string().unwrap())
        .filter_map(|f| {
            f.strip_prefix("hyper_")
                .and_then(|x| x.strip_suffix(".json"))
                .map(|x| format!("hyper_{x}"))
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
