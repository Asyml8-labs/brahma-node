// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's control loop (registry.rs, leases.rs, coordinator.rs): soft leases and
//! digests, persistence, suspicion before re-homing, batched invalidations the loop never waits
//! on, and the two-phase move. Ported from tests/test_leases.py (AWS round 4, 2026-11-15: at 24
//! nodes under load, lease state in SQLite on the event loop let leases lapse together and emptied
//! routes) and the AWS round 4 scenarios of #66.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brahma_dataplane::coordinator::{Coordinator, Move, NodeLink, Settings};
use brahma_dataplane::discovery::now_s;
use brahma_dataplane::leases::LeaseKeeper;
use brahma_dataplane::registry::{hosted_digest, Registry};
use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Value};

const TTL: f64 = 6.0;

fn cas(reg: &mut Registry, eid: &str, v: u64, hosts: &[i64]) -> bool {
    reg.cas(eid, v, hosts, "ACTIVE", None, now_s()).0
}

fn strs(v: &[&str]) -> Vec<Value> {
    v.iter().map(|s| json!(s)).collect()
}

// -- registry: soft leases, digests, persistence --------------------------------------------

#[test]
fn hosted_digest_is_order_free_and_tracks_the_registry() {
    let mut reg = Registry::memory(TTL);
    for e in ["L0.E1", "L0.E2", "L1.E7"] {
        cas(&mut reg, e, 0, &[2, 3]);
    }
    assert_eq!(
        hosted_digest(["L1.E7", "L0.E1", "L0.E2"]),
        hosted_digest(["L0.E2", "L0.E1", "L1.E7", "L0.E1"])
    );
    assert_eq!(reg.digest_of(2), hosted_digest(["L0.E1", "L0.E2", "L1.E7"]));
    cas(&mut reg, "L0.E2", 1, &[3]); // 2 leaves one route
    assert_eq!(reg.digest_of(2), hosted_digest(["L0.E1", "L1.E7"]));
    assert_eq!(reg.digest_of(9), hosted_digest([]));
}

#[test]
fn renew_with_a_digest_is_o1_and_asks_for_the_list_on_a_mismatch() {
    let mut reg = Registry::memory(TTL);
    cas(&mut reg, "L0.E1", 0, &[2]);
    let t = now_s();
    let d = hosted_digest(["L0.E1"]);
    assert_eq!(reg.renew(2, None, Some(&d), t + 5.0), Some(vec![]));
    assert_eq!(reg.leases[&2], t + 5.0 + TTL); // the lease moved, whatever the digest says
    let other = hosted_digest(["L0.E1", "L0.E9"]);
    assert_eq!(reg.renew(2, None, Some(&other), t + 6.0), None); // send the list
    assert_eq!(
        reg.renew(2, Some(&strs(&["L0.E1", "L0.E9"])), None, t + 6.0),
        Some(vec!["L0.E9".to_string()]) // it should drop E9
    );
    assert_eq!(reg.renew(2, None, Some("not hex"), t + 6.0), None);
    assert_eq!(reg.renew(2, None, None, t + 6.0), None);
}

#[test]
fn renewals_write_nothing_and_placement_changes_persist_off_the_caller() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("registry.json");
    let mut reg = Registry::open(&path, TTL, now_s()).unwrap();
    let _: Result<(), ()> = reg.transaction(|r| {
        for i in 0..100 {
            cas(r, &format!("L0.E{i}"), 0, &[1 + i % 3]);
        }
        Ok(())
    });
    reg.flush();
    assert_eq!(reg.writes(), (100, 1));
    for _ in 0..50 {
        for h in [1, 2, 3] {
            let d = reg.digest_of(h);
            reg.renew(h, None, Some(&d), now_s());
        }
    }
    reg.flush();
    assert_eq!(reg.writes().0, 100); // leases are soft state: nothing written per renewal
    cas(&mut reg, "L0.E0", 1, &[2]);
    reg.close();
    drop(reg);
    let again = Registry::open(&path, TTL, now_s()).unwrap();
    let r = again.get("L0.E0").unwrap();
    assert_eq!((r.version, r.live_hosts(now_s())), (2, vec![2]));
    // a restart gives every listed host one lease to renew
    assert!(again.lease_live(1, now_s()) && again.lease_live(2, now_s()));
}

#[test]
fn a_rolled_back_transaction_takes_back_the_leases_it_granted() {
    let mut reg = Registry::memory(TTL);
    let r: Result<(), &str> = reg.transaction(|r| {
        cas(r, "L0.E1", 0, &[5]);
        Err("boom")
    });
    assert!(r.is_err());
    assert!(reg.get("L0.E1").is_none() && !reg.leases.contains_key(&5));
    assert!(reg.routes_of(5).is_empty());
}

#[test]
fn a_renewal_sent_before_a_move_committed_does_not_unlist_the_new_copy() {
    let mut reg = Registry::memory(TTL);
    cas(&mut reg, "L0.E1", 0, &[2]);
    cas(&mut reg, "L0.E1", 1, &[2, 3]); // 3 has just taken a copy...
    assert_eq!(reg.renew(3, Some(&[]), None, now_s()), Some(vec![])); // ...this renewal left before
    assert!(reg.prune_unclaimed(now_s()).is_empty());
    let later = now_s() + TTL + 1.0; // a whole lease later it still does not claim it
    reg.renew(3, Some(&[]), None, later);
    let pruned = reg.prune_unclaimed(later);
    assert_eq!(pruned.len(), 1);
    assert_eq!(pruned[0].hosts.keys().copied().collect::<Vec<_>>(), vec![2]);
}

#[test]
fn prune_expired_needs_no_scan_and_drops_only_lapsed_hosts() {
    let mut reg = Registry::memory(TTL);
    for i in 0..1000 {
        cas(
            &mut reg,
            &format!("L{}.E{}", i / 100, i % 100),
            0,
            &[1 + i % 4],
        );
    }
    let t = now_s() + 2.0 * TTL;
    for h in [1, 2, 4] {
        let d = reg.digest_of(h);
        reg.renew(h, None, Some(&d), t - 1.0);
    }
    let changed = reg.prune_expired(t);
    assert_eq!(changed.len(), 250);
    assert!(changed.iter().all(|r| r.live_hosts(t).is_empty()));
    assert!(reg.routes_of(3).is_empty() && reg.routes_of(1).len() == 250);
    assert!(reg.prune_expired(t).is_empty());
}

#[test]
fn live_routes_are_rebuilt_only_when_a_route_or_a_host_changes() {
    let mut reg = Registry::memory(6.0);
    let now = now_s();
    for i in 0..8 {
        cas(&mut reg, &format!("L0.E{i}"), 0, &[i % 2]);
    }
    let first = reg.live_routes(now);
    assert!(Arc::ptr_eq(&first, &reg.live_routes(now + 1.0))); // nothing changed: no rebuild
    cas(&mut reg, "L0.E0", 1, &[0, 1]);
    let second = reg.live_routes(now + 1.0);
    assert!(!Arc::ptr_eq(&second, &first));
    assert_eq!(second["L0.E0"], (2, vec![0, 1], None));
    let lapsed = reg.live_routes(now + 60.0); // both leases ran out: no live hosts
    assert!(!Arc::ptr_eq(&lapsed, &second));
    assert_eq!(lapsed["L0.E0"], (2, vec![], None));
}

// -- the lease keeper: suspect, hold, back, dead ----------------------------------------------

fn keeper(hold_s: f64) -> (Registry, LeaseKeeper) {
    let mut reg = Registry::memory(TTL);
    cas(&mut reg, "solo", 0, &[2]);
    cas(&mut reg, "pair", 0, &[2, 3]);
    (reg, LeaseKeeper::new(TTL, hold_s, None)) // steps far apart here: no stall credit
}

fn view(ids: &[i64]) -> BTreeSet<i64> {
    ids.iter().copied().collect()
}

fn none() -> BTreeSet<i64> {
    BTreeSet::new()
}

fn kinds(evs: &[(&'static str, Value)]) -> Vec<&'static str> {
    evs.iter().map(|(k, _)| *k).collect()
}

#[test]
fn a_late_host_is_suspect_held_and_restored_without_moving_anything() {
    let (mut reg, mut k) = keeper(15.0);
    let m = view(&[1, 2, 3]);
    let p = HashSet::new();
    let t = now_s() + TTL + 1.0; // 2's lease lapsed; 3 renewed
    reg.renew(3, Some(&strs(&["pair"])), None, t - 1.0);
    let r = k.step(&mut reg, t, Some(&m), &none(), &p);
    let ch: Vec<_> = r
        .changes
        .iter()
        .map(|(r, w)| (r.expert_id.clone(), r.live_hosts(t), *w))
        .collect();
    assert_eq!(ch, vec![("pair".to_string(), vec![3], "SUSPECT")]);
    assert!(r.rehome.is_empty() && kinds(&r.events) == ["HOST_SUSPECT"]);
    assert_eq!(reg.get("solo").unwrap().live_hosts(t), vec![2]); // its sole copy stays routable
    reg.renew(3, Some(&strs(&["pair"])), None, t + 4.0);
    let r = k.step(&mut reg, t + 5.0, Some(&m), &none(), &p);
    assert!(r.changes.is_empty() && r.rehome.is_empty());
    reg.renew(2, Some(&strs(&["solo", "pair"])), None, t + 6.0); // it was only stalled
    let r = k.step(&mut reg, t + 6.0, Some(&m), &none(), &p);
    let ch: Vec<_> = r
        .changes
        .iter()
        .map(|(r, w)| (r.expert_id.clone(), r.live_hosts(t + 6.0), *w))
        .collect();
    assert_eq!(ch, vec![("pair".to_string(), vec![2, 3], "RECOVER")]);
    assert_eq!(kinds(&r.events), ["HOST_RECOVERED"]);
    assert!(k.suspect.is_empty());
}

#[test]
fn a_host_that_stays_silent_past_the_hold_is_dead_and_its_sole_copies_rehome() {
    let (mut reg, mut k) = keeper(10.0);
    let m = view(&[1, 2, 3]);
    let p = HashSet::new();
    let t = now_s() + TTL + 1.0;
    reg.renew(3, Some(&strs(&["pair"])), None, t);
    k.step(&mut reg, t, Some(&m), &none(), &p);
    reg.renew(3, Some(&strs(&["pair"])), None, t + 10.0);
    let r = k.step(&mut reg, t + 10.5, Some(&m), &none(), &p);
    assert_eq!(r.rehome, vec!["solo"]);
    assert!(r
        .events
        .iter()
        .any(|(e, kv)| *e == "LEASE_EXPIRED" && kv["host"] == 2));
    assert!(reg.get("solo").unwrap().live_hosts(t + 10.5).is_empty());
    assert!(reg.routes_of(2).is_empty() && !reg.leases.contains_key(&2));
}

#[test]
fn a_suspect_host_waits_for_a_fresh_list_before_it_is_restored() {
    let (mut reg, mut k) = keeper(15.0);
    let m = view(&[1, 2, 3]);
    let p = HashSet::new();
    reg.renew(2, Some(&strs(&["solo", "pair"])), None, now_s()); // a list from before the trouble
    let t = now_s() + TTL + 1.0;
    reg.renew(3, Some(&strs(&["pair"])), None, t);
    k.step(&mut reg, t, Some(&m), &none(), &p);
    let d = reg.digest_of(2);
    reg.renew(2, None, Some(&d), t + 2.0); // back, digest only (it mismatches: "pair" left)
    assert!(k
        .step(&mut reg, t + 2.0, Some(&m), &none(), &p)
        .changes
        .is_empty()); // the old list does not count
    reg.renew(2, Some(&strs(&["solo"])), None, t + 2.1); // it dropped "pair" meanwhile
    let r = k.step(&mut reg, t + 2.1, Some(&m), &none(), &p);
    assert!(r.changes.is_empty() && k.suspect.is_empty());
    assert_eq!(reg.get("pair").unwrap().live_hosts(t + 2.1), vec![3]);
}

#[test]
fn before_the_first_view_only_leases_count() {
    // a coordinator that just restarted knows only itself until the view arrives; the hosts its
    // registry lists must not look as if they had left
    let (mut reg, mut k) = keeper(15.0);
    let p = HashSet::new();
    let r = k.step(&mut reg, now_s(), None, &none(), &p);
    assert!(r.changes.is_empty() && k.suspect.is_empty());
    // with a view, a host missing from it is suspect
    assert!(!k
        .step(&mut reg, now_s(), Some(&view(&[1])), &none(), &p)
        .changes
        .is_empty());
}

#[test]
fn a_stall_of_the_coordinators_own_loop_is_credited_not_blamed_on_the_hosts() {
    let mut reg = Registry::memory(TTL);
    cas(&mut reg, "solo", 0, &[2]);
    let mut k = LeaseKeeper::new(TTL, 0.0, Some(0.5)); // no hold: only the credit can save it
    let m = view(&[1, 2]);
    let p = HashSet::new();
    let t = now_s();
    reg.renew(2, Some(&strs(&["solo"])), None, t);
    k.step(&mut reg, t + 0.5, Some(&m), &none(), &p);
    let r = k.step(&mut reg, t + 9.0, Some(&m), &none(), &p); // 8 s stall: 2's lease lapsed in it
    assert!(r.changes.is_empty() && r.rehome.is_empty());
    assert!(r
        .events
        .iter()
        .any(|(e, kv)| *e == "LEASE_STALL" && kv["seconds"] == 8.0));
    assert!(reg.lease_live(2, t + 9.0) && k.suspect.is_empty());
    let mut rehome = Vec::new();
    for i in 1..20 {
        // then silent while the loop runs on time
        rehome.extend(
            k.step(&mut reg, t + 9.0 + 0.5 * i as f64, Some(&m), &none(), &p)
                .rehome,
        );
    }
    assert_eq!(rehome, vec!["solo"]);
    assert_eq!(k.stall_credit_s, 8.0);
}

// -- the coordinator -------------------------------------------------------------------------

/// Members whose Control calls are recorded; they can hang, refuse, or answer each op as told.
#[derive(Default)]
struct Mesh {
    calls: Mutex<Vec<(i64, String, Value)>>,
    hang: bool,
    refuse: HashSet<i64>,
    /// (node, op) -> its answer (Err: the call fails)
    answers: Mutex<HashMap<(i64, String), Result<Value, String>>>,
    probe: Mutex<Option<String>>,
    pushes: Mutex<Vec<Value>>,
    /// ops that take 100 ms
    slow: HashSet<&'static str>,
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
            if m.hang {
                tokio::time::sleep(Duration::from_secs(3600)).await;
            }
            if m.slow.contains(op.as_str()) {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            if m.refuse.contains(&node) {
                return Err(format!(
                    "PermissionError: {op} is not offered to federated peers"
                ));
            }
            m.calls.lock().unwrap().push((node, op.clone(), payload));
            m.answers
                .lock()
                .unwrap()
                .get(&(node, op))
                .cloned()
                .unwrap_or(Ok(json!({})))
        }
        .boxed()
    }

    fn store(&self, op: &str, _req: Value) -> BoxFuture<'static, Result<Value, String>> {
        let op = op.to_string();
        async move { Err(format!("{op}: no hexastore in this test")) }.boxed()
    }

    fn probe(&self, _node: i64, _addr: &str) -> BoxFuture<'static, Option<String>> {
        let v = self.0.probe.lock().unwrap().clone();
        async move { v }.boxed()
    }

    fn push(&self, update: Value) -> BoxFuture<'static, Result<(), String>> {
        self.0.pushes.lock().unwrap().push(update);
        async { Ok(()) }.boxed()
    }
}

fn coordinator(members: &[i64], hold_s: f64, mesh: Mesh) -> (Arc<Coordinator>, Arc<Mesh>) {
    let mesh = Arc::new(mesh);
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: TTL,
            hold_s,
            beat_s: None, // the tests run lease passes themselves
        },
        Arc::new(Link(mesh.clone())),
    )
    .unwrap();
    c.set_view(
        members.to_vec(),
        true,
        members.to_vec(),
        HashMap::new(),
        &none(),
    );
    (c, mesh)
}

fn ccas(c: &Coordinator, eid: &str, v: u64, hosts: &[i64]) {
    c.with_registry(|r| assert!(cas(r, eid, v, hosts)));
}

fn live(c: &Coordinator, eid: &str) -> Vec<i64> {
    c.with_registry(|r| {
        r.get(eid)
            .map(|r| r.live_hosts(now_s()))
            .unwrap_or_default()
    })
}

async fn news(c: &Coordinator) -> Value {
    c.push_now().await.unwrap_or(json!({}))
}

fn event_kinds(u: &Value) -> Vec<String> {
    u["events"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|e| e["kind"].as_str().unwrap().to_string())
        .collect()
}

#[tokio::test]
async fn the_lease_pass_never_waits_on_invalidations() {
    // the old loop awaited one broadcast per expired expert (24 members, 0.5 s timeout, 3 tries
    // each): one dead host held the coordinator's loop for seconds to minutes
    let members: Vec<i64> = (1..25).collect();
    let (c, _) = coordinator(
        &members,
        0.0,
        Mesh {
            hang: true,
            ..Mesh::default()
        },
    );
    c.with_registry(|r| {
        for i in 0..500 {
            cas(r, &format!("L{}.E{}", i / 100, i % 100), 0, &[7]);
        }
        r.leases.insert(7, now_s() - 1.0);
    });
    let t0 = Instant::now();
    for _ in 0..5 {
        c.lease_pass(&none());
    }
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "every RPC hangs, the passes do not"
    );
    let u = news(&c).await;
    assert_eq!(c.homeless().len(), 500); // no members pushed yet: they wait to be placed
    assert_eq!(
        event_kinds(&u)
            .iter()
            .filter(|k| *k == "LEASE_EXPIRED")
            .count(),
        1
    ); // one per host
    c.stop();
}

#[tokio::test]
async fn invalidations_go_out_as_one_call_per_node_newest_version_wins() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    let f1 = c.notify("L0.E1", 4, vec![2], "PRUNE");
    let f2 = c.notify("L0.E1", 5, vec![3], "REBALANCE");
    let f3 = c.notify("L0.E2", 9, vec![2, 3], "SPROUTING");
    let got = tokio::time::timeout(Duration::from_secs(2), async {
        (f1.await.unwrap(), f2.await.unwrap(), f3.await.unwrap())
    })
    .await
    .unwrap();
    assert_eq!(got, (3, 3, 3));
    let calls = mesh.calls.lock().unwrap().clone();
    let mut nodes: Vec<i64> = calls.iter().map(|c| c.0).collect();
    nodes.sort();
    assert_eq!(nodes, vec![1, 2, 3]); // this node too: its own routing takes the update
    assert!(calls.iter().all(|c| c.1 == "invalidate_routes"));
    assert_eq!(
        calls[0].2["routes"],
        json!([
            ["L0.E1", 5, [3], "REBALANCE"],
            ["L0.E2", 9, [2, 3], "SPROUTING"]
        ])
    );
    assert_eq!(c.broadcast("L0.E3", 1, vec![2], "PRUNE").await, 3); // a move waits for delivery
    news(&c).await;
    // the debounced push may have sent some of the counts already: add up every push
    let pushed = |k: &str| -> f64 {
        mesh.pushes
            .lock()
            .unwrap()
            .iter()
            .map(|u| u["counts"][k].as_f64().unwrap_or(0.0))
            .sum()
    };
    assert_eq!(pushed("broadcasts"), 3.0);
    assert_eq!(pushed("invalidation_batches"), 2.0);
    c.stop();
}

#[tokio::test]
async fn a_node_refusing_invalidations_is_counted_not_sent_another_way() {
    let (c, _) = coordinator(
        &[1, 2, 3],
        15.0,
        Mesh {
            refuse: [3].into(),
            ..Mesh::default()
        },
    );
    assert_eq!(c.broadcast("L0.E1", 2, vec![2], "PRUNE").await, 2);
    assert_eq!(news(&c).await["counts"]["broadcast_failures"], 1.0);
    c.stop();
}

#[tokio::test]
async fn a_stopped_flush_still_answers_its_waiters() {
    let (c, _) = coordinator(
        &[1, 2, 3],
        15.0,
        Mesh {
            hang: true,
            ..Mesh::default()
        },
    );
    let f = c.notify("L0.E1", 2, vec![2], "PRUNE");
    tokio::time::sleep(Duration::from_millis(50)).await;
    c.stop();
    let got = tokio::time::timeout(Duration::from_secs(1), f)
        .await
        .unwrap();
    assert_eq!(got.unwrap_or(0), 0);
}

#[tokio::test]
async fn a_departed_host_is_held_before_its_experts_are_rehomed() {
    // a host out of the view (GC pause, loaded host) used to be re-homed at once: a migration
    let (c, _) = coordinator(&[1, 2, 3], 30.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    ccas(&c, "L0.E2", 0, &[2, 3]);
    c.set_view(vec![1, 3], true, vec![1, 3], HashMap::new(), &view(&[2]));
    let u = news(&c).await;
    assert!(c.homeless().is_empty()); // nothing re-homed during the hold
    assert_eq!(live(&c, "L0.E1"), vec![2]); // held
    assert_eq!(live(&c, "L0.E2"), vec![3]); // off the route that has another copy
    assert_eq!(u["routes"]["L0.E2"], json!([2, [3], null]));
    c.with_keeper(|k, _| k.hold_s = 0.0);
    c.lease_pass(&none());
    assert_eq!(c.homeless(), ["L0.E1"]);
    c.stop();
}

#[tokio::test]
async fn a_suspect_host_that_refuses_connections_is_rehomed_without_waiting_out_the_hold() {
    // a crashed process refuses the connection at once; a stalled one is only slow
    let (c, mesh) = coordinator(&[1, 2, 3], 60.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    c.set_view(
        vec![1, 2, 3],
        true,
        vec![1, 2, 3],
        [(2, "127.0.0.1:1".to_string())].into(),
        &none(),
    );
    c.with_registry(|r| r.leases.insert(2, now_s() - 1.0)); // its lease lapsed
    c.lease_pass(&none());
    tokio::time::sleep(Duration::from_millis(50)).await;
    let u = news(&c).await;
    assert!(c.homeless().is_empty()); // slow is not dead: still held
    assert!(u["leases"]["suspect_since"].get("2").is_some());
    *mesh.probe.lock().unwrap() = Some("refuses connections".into());
    tokio::time::sleep(Duration::from_millis(1000)).await; // the next probe is due
    c.lease_pass(&none());
    tokio::time::sleep(Duration::from_millis(50)).await;
    let u = news(&c).await;
    assert_eq!(c.homeless(), ["L0.E1"]);
    assert_eq!(u["counts"]["probe_dead"], 1.0);
    assert!(u["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["kind"] == "LEASE_EXPIRED" && e["why"] == "refuses connections"));
    c.stop();
}

#[tokio::test]
async fn renew_speaks_digests() {
    let (c, _) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    let r = c
        .serve(
            "renew",
            &json!({"node_id": 2, "experts": ["L0.E1", "L0.E5"]}),
        )
        .unwrap();
    assert_eq!(r, json!({"drop": ["L0.E5"]}));
    let d = hosted_digest(["L0.E1"]);
    assert_eq!(
        c.serve("renew", &json!({"node_id": 2, "digest": d}))
            .unwrap(),
        json!({"drop": []})
    );
    let d = hosted_digest([]);
    assert_eq!(
        c.serve("renew", &json!({"node_id": 2, "digest": d}))
            .unwrap()["resend"],
        true
    );
    let e = c
        .serve("renew", &json!({"node_id": 2, "experts": "L0.E1"}))
        .unwrap_err();
    assert!(e.starts_with("ValueError"), "{e}");
    assert!(c
        .serve("renew", &json!({}))
        .unwrap_err()
        .starts_with("KeyError"));
    c.stop();
}

// -- the scenarios of #66 (fix/lease-expiry-under-load), on this design ---------------------------
// AWS round 4: on 24 c7g nodes with four chats on every node, hosts 12, 22 and 23 stayed in the
// view the whole run, yet all 76 of their leases expired together and sessions failed.

#[tokio::test]
async fn s66_a_late_renewal_from_a_host_in_the_view_keeps_its_route() {
    let (c, _) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L1.E31", 0, &[2]);
    ccas(&c, "L0.E19", 0, &[3]);
    let t = now_s();
    c.with_registry(|r| {
        r.renew(2, Some(&strs(&["L1.E31"])), None, t - 7.0); // 7 s late: ran out 1 s ago
        r.renew(3, Some(&strs(&["L0.E19"])), None, t - 1.0); // on time
    });
    c.lease_pass(&none());
    let u = news(&c).await;
    assert!(!event_kinds(&u).contains(&"LEASE_EXPIRED".to_string()));
    assert!(c.homeless().is_empty());
    let r = c
        .serve("route_get", &json!({"expert_id": "L1.E31"}))
        .unwrap();
    assert_eq!(r["hosts"], json!([2])); // held, still routable
    assert_eq!(
        c.with_keeper(|k, _| k.suspect.keys().copied().collect::<Vec<_>>()),
        vec![2]
    );
    c.stop();
}

#[tokio::test]
async fn s66_a_host_that_left_the_view_leaves_the_routes_that_have_another_copy() {
    let (c, mesh) = coordinator(&[1, 3], 15.0, Mesh::default()); // host 2 is gone: no beacons
    ccas(&c, "L1.E31", 0, &[2, 3]);
    let t = now_s();
    c.with_registry(|r| {
        r.renew(2, Some(&strs(&["L1.E31"])), None, t - 7.0);
        r.renew(3, Some(&strs(&["L1.E31"])), None, t - 1.0);
    });
    c.lease_pass(&none());
    assert_eq!(live(&c, "L1.E31"), vec![3]);
    for _ in 0..100 {
        if mesh.calls.lock().unwrap().len() >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let calls = mesh.calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2); // and every node was told
    assert!(calls
        .iter()
        .all(|c| c.2["routes"] == json!([["L1.E31", 2, [3], "SUSPECT"]])));
    c.stop();
}

#[tokio::test]
async fn s66_a_host_silent_past_the_hold_loses_its_route() {
    let (c, _) = coordinator(&[1, 2, 3], 20.0, Mesh::default());
    ccas(&c, "L1.E31", 0, &[2]);
    c.with_registry(|r| r.renew(2, Some(&strs(&["L1.E31"])), None, now_s() - 7.0));
    c.lease_pass(&none()); // suspect now...
    c.with_keeper(|k, _| *k.suspect.get_mut(&2).unwrap() -= 21.0); // ...silent longer than the hold
    c.lease_pass(&none());
    assert!(live(&c, "L1.E31").is_empty());
    let u = news(&c).await;
    assert_eq!(event_kinds(&u), ["HOST_SUSPECT", "LEASE_EXPIRED"]);
    assert_eq!(c.homeless(), ["L1.E31"]);
    c.stop();
}

#[tokio::test]
async fn s66_a_stalled_coordinator_credits_the_stall_before_a_route_read_answers() {
    let mesh = Arc::new(Mesh::default());
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: TTL,
            hold_s: 0.0, // no hold: only the stall credit can save it
            beat_s: Some(0.5),
        },
        Arc::new(Link(mesh)),
    )
    .unwrap();
    c.set_view(vec![1, 2], true, vec![1, 2], HashMap::new(), &none());
    ccas(&c, "L1.E31", 0, &[2]);
    let t = now_s();
    c.with_keeper(|k, r| {
        r.renew(2, Some(&strs(&["L1.E31"])), None, t - 9.0); // read just before an 8.5 s stall
        k.last_step = Some(t - 8.5);
    });
    assert!(live(&c, "L1.E31").is_empty());
    // the first thing to run after the stall may be a route read, not the lease loop
    let r = c
        .serve("route_get", &json!({"expert_id": "L1.E31"}))
        .unwrap();
    assert_eq!(r["hosts"], json!([2]));
    c.lease_pass(&none());
    let u = news(&c).await;
    assert!(!event_kinds(&u).contains(&"LEASE_EXPIRED".to_string()));
    assert!(u["counts"]["lease_stall_s"].as_f64().unwrap() > 7.0);
    c.stop();
}

#[tokio::test]
async fn s66_a_renewal_counts_from_when_the_coordinator_read_it() {
    let (c, _) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "e", 0, &[2]);
    let t0 = now_s();
    let r = c
        .serve("renew", &json!({"node_id": 2, "experts": ["e", "ghost"]}))
        .unwrap();
    assert_eq!(r["drop"], json!(["ghost"]));
    let lease = c.with_registry(|r| r.leases[&2]);
    assert!(t0 + TTL <= lease && lease <= now_s() + TTL);
    c.stop();
}

#[tokio::test]
async fn a_paused_host_whose_every_copy_is_replicated_comes_back_without_a_migration() {
    let (c, _) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    for e in ["a", "b"] {
        ccas(&c, e, 0, &[2, 3]);
    }
    let t = now_s();
    c.with_registry(|r| {
        r.renew(2, Some(&strs(&["a", "b"])), None, t - 7.0); // paused for 7 s
        r.renew(3, Some(&strs(&["a", "b"])), None, t);
    });
    c.lease_pass(&none());
    assert!(c.with_registry(|r| r.routes_of(2).is_empty())); // off both: each has another copy
    c.lease_pass(&none());
    let u = news(&c).await;
    assert_eq!(u["leases"]["suspect_since"].as_object().unwrap().len(), 1); // still suspect
    assert_eq!(u["held"], json!(["a", "b"])); // so the node makes no replacement copies
    let d = hosted_digest(["a", "b"]);
    let r = c
        .serve("renew", &json!({"node_id": 2, "digest": d}))
        .unwrap();
    assert_eq!(r["resend"], true); // its digest no longer matches: the list, please
    let r = c
        .serve("renew", &json!({"node_id": 2, "experts": ["a", "b"]}))
        .unwrap();
    assert_eq!(r["drop"], json!([])); // not told to drop what it is restored to
    c.lease_pass(&none());
    assert_eq!(live(&c, "a"), vec![2, 3]);
    assert_eq!(live(&c, "b"), vec![2, 3]);
    assert!(c.with_keeper(|k, _| k.suspect.is_empty()));
    // the restored copies have the add grace
    assert!(c
        .with_registry(|r| r.prune_unclaimed(now_s() + 1.0))
        .is_empty());
    let u = news(&c).await;
    assert_eq!(u["held"], json!([]));
    assert!(c.homeless().is_empty());
    c.stop();
}

// -- the two-phase move ----------------------------------------------------------------------------

fn mv(eid: &str, src: Option<i64>, dst: i64, keep_src: bool, change: &str) -> Move {
    Move {
        eid: eid.into(),
        src,
        src_member: src.is_some(),
        dst,
        keep_src,
        change: change.into(),
        quiet: false,
        home: None,
    }
}

fn ops(mesh: &Mesh) -> Vec<(i64, String)> {
    mesh.calls
        .lock()
        .unwrap()
        .iter()
        .filter(|c| c.1 != "invalidate_routes")
        .map(|c| (c.0, c.1.clone()))
        .collect()
}

#[tokio::test]
async fn a_move_copies_confirms_commits_notifies_then_drains_the_source() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    mesh.answers
        .lock()
        .unwrap()
        .insert((3, "pull_expert".into()), Ok(json!({"checksum": "abc"})));
    mesh.answers.lock().unwrap().insert(
        (2, "expert_checksum".into()),
        Ok(json!({"checksum": "abc"})),
    );
    let r = c
        .move_expert(mv("L0.E1", Some(2), 3, false, "REBALANCE"))
        .await;
    assert_eq!(r["moved"], true);
    assert_eq!(r["route"], json!([2, [3], null]));
    assert_eq!(
        ops(&mesh),
        vec![
            (3, "pull_expert".into()),
            (2, "expert_checksum".into()),
            (2, "release_expert".into())
        ]
    );
    // the invalidation reached every node before the source was told to drain
    let calls = mesh.calls.lock().unwrap().clone();
    let release = calls.iter().position(|c| c.1 == "release_expert").unwrap();
    assert_eq!(
        calls[..release]
            .iter()
            .filter(|c| c.1 == "invalidate_routes")
            .count(),
        3
    );
    assert_eq!(r["events"][0]["kind"], "REBALANCE");
    assert_eq!(r["events"][0]["hosts"], json!([3]));
    assert!(c.pending().is_empty());
    // the same move again: the destination has it already
    let again = c
        .move_expert(mv("L0.E1", Some(2), 3, false, "REBALANCE"))
        .await;
    assert_eq!(again["moved"], false);
    c.stop();
}

#[tokio::test]
async fn orders_about_this_models_experts_carry_its_id_and_skip_other_models() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    c.set_policy(&json!({"model_id": "tiny-moe", "members": {
        "1": {}, "2": {}, "3": {"foreign": true}}}));
    ccas(&c, "L0.E1", 0, &[2]);
    for (n, op) in [(1, "pull_expert"), (2, "expert_checksum")] {
        mesh.answers
            .lock()
            .unwrap()
            .insert((n, op.into()), Ok(json!({"checksum": "abc"})));
    }
    // 3 runs another model: the copy is never ordered there
    let r = c
        .move_expert(mv("L0.E1", Some(2), 3, false, "REBALANCE"))
        .await;
    assert_eq!(r["moved"], false);
    assert!(r["events"][0]["error"]
        .as_str()
        .unwrap()
        .contains("node 3 runs another model"));
    assert!(ops(&mesh).iter().all(|(n, _)| *n != 3), "{:?}", ops(&mesh));
    // a member of this model gets it, the orders stamped
    let r = c
        .move_expert(mv("L0.E1", Some(2), 1, false, "REBALANCE"))
        .await;
    assert_eq!(r["moved"], true, "{r}");
    let calls = mesh.calls.lock().unwrap().clone();
    assert!(calls.iter().any(|c| c.1 == "release_expert"));
    for (n, op, p) in &calls {
        if [
            "host_experts",
            "pull_expert",
            "drop_expert",
            "release_expert",
            "invalidate_routes",
        ]
        .contains(&op.as_str())
        {
            assert_eq!(p["model_id"], "tiny-moe", "{n} {op}");
        } else {
            assert!(p.get("model_id").is_none(), "{n} {op}");
        }
    }
    c.stop();
}

#[tokio::test]
async fn a_checksum_mismatch_aborts_before_the_route_changes() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    mesh.answers
        .lock()
        .unwrap()
        .insert((3, "pull_expert".into()), Ok(json!({"checksum": "abc"})));
    mesh.answers.lock().unwrap().insert(
        (2, "expert_checksum".into()),
        Ok(json!({"checksum": "xyz"})),
    );
    let r = c
        .move_expert(mv("L0.E1", Some(2), 3, false, "REBALANCE"))
        .await;
    assert_eq!(r["moved"], false);
    assert_eq!(r["events"][0]["kind"], "MOVE_ABORT");
    assert_eq!(r["events"][0]["reason"], "checksum");
    assert_eq!(r["route"], json!([1, [2], null])); // the old route, untouched
    assert_eq!(ops(&mesh).last().unwrap(), &(3, "drop_expert".to_string()));
    c.stop();
}

#[tokio::test]
async fn a_failed_copy_drops_the_destination_and_leaves_the_route() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    mesh.answers
        .lock()
        .unwrap()
        .insert((3, "host_experts".into()), Err("OSError: disk full".into()));
    let r = c.move_expert(mv("L0.E1", None, 3, true, "REPLICA")).await;
    assert_eq!(r["moved"], false);
    assert_eq!(r["events"][0]["kind"], "MOVE_FAILED");
    assert_eq!(r["events"][0]["error"], "OSError: disk full");
    assert_eq!(
        ops(&mesh),
        vec![(3, "host_experts".into()), (3, "drop_expert".into())]
    );
    assert_eq!(live(&c, "L0.E1"), vec![2]);
    c.stop();
}

#[tokio::test]
async fn a_route_changed_during_the_copy_aborts_the_move() {
    let mesh = Mesh {
        slow: ["host_experts"].into(),
        ..Mesh::default()
    };
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, mesh);
    ccas(&c, "L0.E1", 0, &[2]);
    // the destination's copy takes a while; meanwhile another change commits
    let slow = c.clone();
    let m = tokio::spawn(async move {
        slow.move_expert(mv("L0.E1", None, 3, true, "REPLICA"))
            .await
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    ccas(&c, "L0.E1", 1, &[1, 2]);
    let r = m.await.unwrap();
    assert_eq!(r["moved"], false);
    assert_eq!(r["events"][0]["reason"], "version conflict");
    assert_eq!(
        ops(&mesh),
        vec![(3, "host_experts".into()), (3, "drop_expert".into())]
    );
    assert_eq!(r["route"], json!([2, [1, 2], null]));
    c.stop();
}

#[tokio::test]
async fn one_move_at_a_time_per_expert() {
    let (c, _) = coordinator(
        &[1, 2, 3],
        15.0,
        Mesh {
            hang: true,
            ..Mesh::default()
        },
    );
    ccas(&c, "L0.E1", 0, &[2]);
    let first = c.clone();
    let running = tokio::spawn(async move {
        first
            .move_expert(mv("L0.E1", None, 3, true, "REPLICA"))
            .await
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert!(c.pending().contains("L0.E1"));
    let r = c.move_expert(mv("L0.E1", None, 1, true, "REPLICA")).await;
    assert_eq!(r["moved"], false);
    // a host renewing while the move runs is not told to drop the expert it is taking
    let renew = c
        .serve("renew", &json!({"node_id": 3, "experts": ["L0.E1"]}))
        .unwrap();
    assert_eq!(renew["drop"], json!([]));
    running.abort();
    c.stop();
}

#[tokio::test]
async fn retiring_a_clone_switches_the_route_first_then_drains_it() {
    let (c, mesh) = coordinator(&[1, 2, 3], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2, 3]);
    let r = c.retire_clone("L0.E1", 3).await.unwrap();
    assert_eq!(r["retired"], true);
    assert_eq!(r["route"], json!([2, [2], null]));
    assert_eq!(r["events"][0]["kind"], "COOLDOWN");
    assert_eq!(ops(&mesh), vec![(3, "release_expert".into())]);
    // never the last copy
    assert_eq!(c.retire_clone("L0.E1", 2).await.unwrap()["retired"], false);
    c.stop();
}

#[tokio::test]
async fn assign_commits_every_route_in_one_write() {
    let dir = tempfile::tempdir().unwrap();
    let mesh = Arc::new(Mesh::default());
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: Some(dir.path().join("registry.json")),
            lease_ttl_s: TTL,
            hold_s: 15.0,
            beat_s: None,
        },
        Arc::new(Link(mesh)),
    )
    .unwrap();
    let routes: Vec<Value> = (0..50)
        .map(|i| json!([format!("L0.E{i}"), 0, [1 + i % 2], 1 + i % 2]))
        .collect();
    let r = c.assign(&routes);
    assert_eq!(r["failed"], json!([]));
    c.with_registry(|r| {
        r.flush();
        assert_eq!(r.writes(), (50, 1));
    });
    let snap = c.snapshot();
    assert_eq!(snap["routes"]["L0.E3"], json!([1, [2], 2]));
    // a route someone else changed since is left alone
    let r = c.assign(&[json!(["L0.E3", 0, [1], 1])]);
    assert_eq!(r["failed"], json!(["L0.E3"]));
    c.stop();
}

#[tokio::test]
async fn a_cas_with_no_copy_announces_the_new_route() {
    let (c, mesh) = coordinator(&[1, 2], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[1, 2]);
    let r = c.cas("L0.E1", 1, &[1, 2], Some(2), "COACTIVATION").await;
    assert_eq!(r["committed"], true);
    assert_eq!(r["took"], 2);
    assert_eq!(r["route"], json!([2, [1, 2], 2]));
    assert_eq!(
        c.cas("L0.E1", 1, &[1], None, "PRIVACY").await["committed"],
        false
    );
    assert_eq!(mesh.calls.lock().unwrap().len(), 2);
    c.stop();
}

#[tokio::test]
async fn the_nodes_copy_hears_only_what_changed() {
    let (c, mesh) = coordinator(&[1, 2], 15.0, Mesh::default());
    ccas(&c, "L0.E1", 0, &[2]);
    let u = news(&c).await;
    assert_eq!(u["routes"], json!({"L0.E1": [1, [2], null]}));
    assert!(c.push_now().await.is_none()); // nothing new
    ccas(&c, "L0.E2", 0, &[1]);
    assert!(news(&c).await["routes"].get("L0.E2").is_some());
    assert_eq!(mesh.pushes.lock().unwrap().len(), 2);
    c.stop();
}
