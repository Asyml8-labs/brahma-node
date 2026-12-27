// SPDX-License-Identifier: AGPL-3.0-only
//! Plasticity and homeostasis in the coordinator (coordinator/plasticity.rs), driven by telemetry
//! as the members report it (`node_report`, then `coord_telemetry`): sprouting a clone near the callers, the clone's
//! cool-down, migration toward the calling board (and its pin), hibernation, marks taken off a
//! failed move, the edge rule in the picks (from tests/test_privacy.py) and surplus retires.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::coordinator::plasticity::Tele;
use brahma_dataplane::coordinator::{Coordinator, NodeLink, Settings};
use brahma_dataplane::discovery::now_s;
use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Value};

#[derive(Default)]
struct Mesh {
    calls: Mutex<Vec<(i64, String, Value)>>,
    /// pulls to these nodes fail
    refuse: Mutex<BTreeSet<i64>>,
}

struct Link(Arc<Mesh>);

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
            if op == "pull_expert" && m.refuse.lock().unwrap().contains(&node) {
                return Err("UNAVAILABLE: refused".into());
            }
            m.calls.lock().unwrap().push((node, op.clone(), payload));
            Ok(match op.as_str() {
                "pull_expert" | "expert_checksum" => json!({"checksum": "c0ffee"}),
                "hibernate" => json!({"flushed": 3}),
                _ => json!({}),
            })
        }
        .boxed()
    }

    fn store(&self, op: &str, _req: Value) -> BoxFuture<'static, Result<Value, String>> {
        let op = op.to_string();
        async move { Err(format!("{op}: no hexastore in this test")) }.boxed()
    }

    fn probe(&self, _node: i64, _addr: &str) -> BoxFuture<'static, Option<String>> {
        async { None }.boxed()
    }

    fn push(&self, _u: Value) -> BoxFuture<'static, Result<(), String>> {
        async { Ok(()) }.boxed()
    }
}

/// Node 1 (coordinator) and members on `boards`, eight experts of one layer, cool-down off.
fn coordinator(boards: &[i64], extra: Value) -> (Arc<Coordinator>, Arc<Mesh>) {
    let mesh = Arc::new(Mesh::default());
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: 60.0,
            hold_s: 60.0,
            beat_s: None,
        },
        Arc::new(Link(mesh.clone())),
    )
    .unwrap();
    let mut members = json!({});
    for (i, b) in boards.iter().enumerate() {
        members[(i + 1).to_string()] = json!({"board": b, "capacity": 1.0, "max_experts": 64});
    }
    let ids: Vec<String> = (0..8).map(|i| format!("L0.E{i}")).collect();
    let mut p = json!({"members": members, "models": {"": {"ids": ids, "edge": []}}, "assigned": true,
                       "plasticity": {"migrate_cooldown_s": 0.0, "clone_retire_after_s": 0.0}});
    for (k, v) in extra.as_object().unwrap() {
        p[k] = v.clone();
    }
    c.set_policy(&p);
    (c, mesh)
}

fn put(c: &Coordinator, eid: &str, hosts: &[i64]) {
    c.with_registry(|r| {
        let v = r.get(eid).map_or(0, |x| x.version);
        assert!(r.cas(eid, v, hosts, "ACTIVE", Some(hosts[0]), now_s()).0);
    });
}

fn live(c: &Coordinator, eid: &str) -> Vec<i64> {
    let mut hs = c.with_registry(|r| {
        r.get(eid)
            .map(|x| x.live_hosts(now_s()))
            .unwrap_or_default()
    });
    hs.sort();
    hs
}

fn idle(n: i64) -> (String, Value) {
    (
        n.to_string(),
        json!({"status": "ACTIVE", "busy": 0, "pressure": 0.0, "idle_s": 1.0, "resident": []}),
    )
}

/// Telemetry from `node` hosting `eid` with these calls by board, busy, rejects.
fn hot(node: i64, eid: &str, calls: f64, by_board: Value, busy: f64) -> (String, Value) {
    (
        node.to_string(),
        json!({"status": "ACTIVE", "busy": busy, "pressure": 0.0, "idle_s": 0.0, "resident": [eid],
               "experts": {eid: {"calls": calls, "busy": busy, "rejects": 0, "by_board": by_board}}}),
    )
}

async fn tick(c: &Arc<Coordinator>, fresh: Vec<(String, Value)>) -> Value {
    for (n, t) in fresh {
        c.report(n.parse().unwrap(), t);
    }
    let r = c.handle("coord_telemetry", &json!({})).await.unwrap();
    for _ in 0..200 {
        // the tick runs in the background; it is done once a state read shows it settled
        tokio::time::sleep(Duration::from_millis(10)).await;
        if c.plasticity_running() {
            continue;
        }
        break;
    }
    r
}

#[tokio::test]
async fn a_hot_queued_expert_sprouts_a_clone_near_its_callers_and_it_cools_down() {
    let (c, m) = coordinator(&[1, 1, 2], json!({}));
    put(&c, "L0.E0", &[1]);
    // 300 calls in the 6 s window (50/s), 5 queued on node 1, called from board 1
    tick(
        &c,
        vec![
            hot(1, "L0.E0", 300.0, json!({"1": 300}), 5.0),
            idle(2),
            idle(3),
        ],
    )
    .await;
    assert_eq!(live(&c, "L0.E0"), vec![1, 2]); // board 1's idle node takes the clone
    assert!(c.policy().cloned.contains("L0.E0"));
    let st = c.handle("coord_plasticity", &json!({})).await.unwrap();
    assert_eq!(st["clones"], json!({"L0.E0": [2]}));
    // traffic gone: the clone retires (routes first, then the copy drains)
    tick(&c, vec![idle(1), idle(2), idle(3)]).await;
    tick(&c, vec![idle(1), idle(2), idle(3)]).await;
    assert_eq!(live(&c, "L0.E0"), vec![1]);
    assert!(m
        .calls
        .lock()
        .unwrap()
        .iter()
        .any(|(n, o, _)| *n == 2 && o == "release_expert"));
    assert!(!c.policy().cloned.contains("L0.E0"));
}

#[tokio::test]
async fn a_single_copy_called_from_another_board_migrates_there_and_is_pinned() {
    let (c, _) = coordinator(&[1, 2, 2], json!({}));
    put(&c, "L0.E1", &[1]);
    put(&c, "L0.E2", &[2]); // node 2 is busier than node 3
    tick(
        &c,
        vec![
            hot(1, "L0.E1", 100.0, json!({"2": 90, "1": 10}), 0.0),
            idle(2),
            idle(3),
        ],
    )
    .await;
    assert_eq!(live(&c, "L0.E1"), vec![3]);
    assert!(c.policy().pinned.contains("L0.E1"));
}

#[tokio::test]
async fn a_failed_move_takes_its_mark_off() {
    let (c, m) = coordinator(&[1, 2], json!({}));
    m.refuse.lock().unwrap().insert(2);
    put(&c, "L0.E1", &[1]);
    tick(
        &c,
        vec![hot(1, "L0.E1", 100.0, json!({"2": 100}), 0.0), idle(2)],
    )
    .await;
    assert_eq!(live(&c, "L0.E1"), vec![1]);
    assert!(!c.policy().pinned.contains("L0.E1"));
    put(&c, "L0.E0", &[1]);
    tick(
        &c,
        vec![hot(1, "L0.E0", 300.0, json!({"1": 300}), 5.0), idle(2)],
    )
    .await;
    assert!(!c.policy().cloned.contains("L0.E0"));
}

#[tokio::test]
async fn an_idle_node_hibernates_and_a_lone_node_does_nothing() {
    let (c, m) = coordinator(&[1, 1], json!({}));
    let sleepy = (
        "2".to_string(),
        json!({"status": "ACTIVE", "idle_s": 30.0, "resident": ["L0.E3"]}),
    );
    tick(&c, vec![idle(1), sleepy.clone()]).await;
    assert!(m
        .calls
        .lock()
        .unwrap()
        .iter()
        .any(|(n, o, _)| *n == 2 && o == "hibernate"));
    let (alone, m1) = coordinator(&[1], json!({}));
    tick(&alone, vec![sleepy]).await;
    assert!(m1.calls.lock().unwrap().is_empty());
}

#[tokio::test]
async fn plasticity_off_and_homeostasis_off_are_obeyed() {
    let (c, _) = coordinator(
        &[1, 2, 2],
        json!({"plasticity": {"plasticity": false, "homeostasis": false}}),
    );
    put(&c, "L0.E1", &[1]);
    tick(
        &c,
        vec![
            hot(1, "L0.E1", 100.0, json!({"2": 100}), 9.0),
            idle(2),
            idle(3),
        ],
    )
    .await;
    assert_eq!(live(&c, "L0.E1"), vec![1]);
}

#[tokio::test]
async fn picks_keep_edge_experts_off_untrusted_nodes() {
    // big but untrusted 7 and 8: sprouting picks the biggest idle node and migration the least
    // loaded on the board, never 7 or 8 for an edge-layer expert
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: 60.0,
            hold_s: 60.0,
            beat_s: None,
        },
        Arc::new(Link(Arc::new(Mesh::default()))),
    )
    .unwrap();
    let ids: Vec<String> = (0..12)
        .flat_map(|l| (0..2).map(move |e| format!("L{l}.E{e}")))
        .collect();
    c.set_policy(&json!({
        "members": {"1": {"board": 1}, "2": {"board": 1},
                    "7": {"board": 1, "capacity": 20.0, "trusted": false},
                    "8": {"board": 1, "capacity": 20.0, "trusted": false}},
        "models": {"": {"ids": ids, "edge": [0, 11]}}}));
    let fresh: BTreeMap<i64, Tele> = [1, 2, 7, 8]
        .into_iter()
        .map(|n| {
            (
                n,
                Tele::from_json(&json!({"status": "ACTIVE", "idle_s": 5})),
            )
        })
        .collect();
    let ex = |e: &str| -> BTreeSet<i64> {
        let mut x = c.policy().exclude(e);
        x.insert(1);
        x
    };
    let none = HashMap::new();
    assert_eq!(c.pick_borrower(&fresh, &ex("L11.E0"), 1, &none), Some(2));
    assert_eq!(
        c.pick_on_board(&fresh, 1, &ex("L0.E0"), &none, &Default::default()),
        Some(2)
    );
    let mid = c.pick_borrower(&fresh, &BTreeSet::from([1]), 1, &none);
    assert!(matches!(mid, Some(7) | Some(8))); // middle layers may
}

#[tokio::test]
async fn a_surplus_copy_is_retired_and_named() {
    let (c, m) = coordinator(&[1, 1], json!({}));
    put(&c, "L0.E4", &[1, 2]);
    let r = c.handle("coord_retire_surplus", &json!({})).await.unwrap();
    assert_eq!(r["copy"], json!(["L0.E4", 2]));
    assert_eq!(live(&c, "L0.E4"), vec![1]);
    assert!(m
        .calls
        .lock()
        .unwrap()
        .iter()
        .any(|(n, o, _)| *n == 2 && o == "release_expert"));
    let r = c.handle("coord_retire_surplus", &json!({})).await.unwrap();
    assert_eq!(r["copy"], Value::Null);
}

#[tokio::test]
async fn short_only_retires_just_the_copy_on_a_host_over_its_room() {
    let mut members = json!({});
    for n in 1..=3 {
        members[n.to_string()] = json!({"board": 1, "capacity": 1.0, "max_experts": 64});
    }
    members["2"]["max_experts"] = json!(1); // node 2 holds two experts: one over its room
    let (c, _) = coordinator(&[1, 1, 1], json!({ "members": members }));
    put(&c, "L0.E0", &[1, 2]);
    put(&c, "L0.E1", &[2, 3]);
    put(&c, "L0.E2", &[1, 3]); // ordinary surplus: waits for the settled pass
    let r = c
        .handle("coord_retire_surplus", &json!({"short_only": true}))
        .await
        .unwrap();
    let copy = &r["copy"];
    assert_eq!(copy[1], json!(2));
    let r = c
        .handle("coord_retire_surplus", &json!({"short_only": true}))
        .await
        .unwrap();
    assert_eq!(r["copy"], Value::Null);
    assert_eq!(live(&c, "L0.E2"), vec![1, 3]);
}

#[tokio::test]
async fn members_reports_are_cleaned_checked_and_kept_while_fresh() {
    use brahma_dataplane::pb::ControlRequest;
    use brahma_dataplane::server::{node_report, Session};
    let (c, _m) = coordinator(&[1, 1, 2], json!({}));
    let msg = |body: Value| ControlRequest {
        op: "node_report".into(),
        json: body.to_string(),
    };
    let session = |node_id| Session {
        expires: f64::MAX,
        node_id,
        trusted: false,
        key: "ab".into(),
    };
    let report = json!({"node_id": 2, "telemetry": {"status": "ACTIVE", "busy": 1, "pid": 9,
                                                   "experts": {"<b>": {"calls": 1}}}});
    // no coordinator here: refused
    assert!(node_report(None, None, &msg(report.clone())).is_err());
    // a LAN member's report: cleaned and kept
    assert_eq!(
        node_report(Some(&c), None, &msg(report.clone())),
        Ok(json!({"ok": true}))
    );
    // a federated member reports only its own id, and must be a member
    let err = node_report(Some(&c), Some(&session(3)), &msg(report.clone())).unwrap_err();
    assert!(err.contains("own node id"), "{err}");
    let err = node_report(Some(&c), Some(&session(9)), &msg(json!({"node_id": 9}))).unwrap_err();
    assert!(err.contains("not a member"), "{err}");
    assert!(node_report(Some(&c), None, &msg(json!({"telemetry": {}}))).is_err());
    assert!(node_report(
        Some(&c),
        Some(&session(3)),
        &msg(json!({"node_id": 3, "telemetry": {"status": "HIBERNATING"}}))
    )
    .is_ok());
    // a report from outside the membership is kept but not read
    assert!(node_report(
        Some(&c),
        None,
        &msg(json!({"node_id": 42, "telemetry": {}}))
    )
    .is_ok());
    let r = c.handle("coord_reports", &json!({})).await.unwrap();
    let reports = r["reports"].as_object().unwrap();
    assert_eq!(reports.keys().collect::<Vec<_>>(), ["2", "3"]);
    let two = &reports["2"];
    assert_eq!(two["status"], json!("ACTIVE"));
    assert_eq!(two["busy"], json!(1.0));
    assert!(two.get("pid").is_none());
    assert_eq!(two["experts"], json!({}));
    assert_eq!(reports["3"]["status"], json!("HIBERNATING"));
}
