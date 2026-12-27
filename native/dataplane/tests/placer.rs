// SPDX-License-Identifier: AGPL-3.0-only
//! The coordinator's placement actions (coordinator/placer.rs) with the policy pushed as the node
//! pushes it (`coord_policy`): the first assignment, replica top-up, the rebalance when a node
//! joins (and its retries), surplus copies, moves with the policy applied, re-homing, edge-layer
//! enforcement and folded rebalances. Ported from the replica, rebalance and surplus tests of
//! tests/test_performance.py and the policy tests of tests/test_leases.py and test_privacy.py.

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brahma_dataplane::coordinator::{Coordinator, NodeLink, Settings};
use brahma_dataplane::discovery::now_s;
use brahma_dataplane::placement::Ring;
use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Value};

/// Members that hold whatever they are told: a pull or a checksum answers the same checksum.
/// `fail(node, op, payload)` -> Some(error) makes that call fail.
#[derive(Default)]
struct Mesh {
    calls: Mutex<Vec<(i64, String, Value)>>,
    #[allow(clippy::type_complexity)]
    fail: Mutex<Option<Box<dyn FnMut(i64, &str, &Value) -> Option<String> + Send>>>,
    /// what the coordinator pushed to the node on its own
    pushes: Mutex<Vec<Value>>,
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
            if let Some(f) = m.fail.lock().unwrap().as_mut() {
                if let Some(e) = f(node, &op, &payload) {
                    return Err(e);
                }
            }
            m.calls.lock().unwrap().push((node, op.clone(), payload));
            Ok(match op.as_str() {
                "pull_expert" | "expert_checksum" => json!({"checksum": "c0ffee"}),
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

    fn push(&self, update: Value) -> BoxFuture<'static, Result<(), String>> {
        self.0.pushes.lock().unwrap().push(update);
        async { Ok(()) }.boxed()
    }
}

fn eids(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("L0.E{i}")).collect()
}

fn lan(boards: &[i64], room: i64) -> Value {
    let mut m = json!({});
    for (i, b) in boards.iter().enumerate() {
        m[(i + 1).to_string()] = json!({"board": b, "max_experts": room});
    }
    m
}

/// A coordinator (node 1) told `push`: the members, and the models' expert ids (eight, one layer)
/// unless given.
fn coordinator(push: Value) -> (Arc<Coordinator>, Arc<Mesh>) {
    coordinator_held(push, 15.0)
}

fn coordinator_held(push: Value, hold_s: f64) -> (Arc<Coordinator>, Arc<Mesh>) {
    let mesh = Arc::new(Mesh::default());
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: 6.0,
            hold_s,
            beat_s: None,
        },
        Arc::new(Link(mesh.clone())),
    )
    .unwrap();
    let mut p = json!({"models": {"": {"ids": eids(8), "edge": []}}});
    for (k, v) in push.as_object().unwrap() {
        p[k] = v.clone();
    }
    c.set_policy(&p);
    (c, mesh)
}

fn put(c: &Coordinator, eid: &str, hosts: &[i64], home: Option<i64>) {
    c.with_registry(|r| {
        let v = r.get(eid).map_or(0, |x| x.version);
        assert!(r.cas(eid, v, hosts, "ACTIVE", home, now_s()).0);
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

fn home(c: &Coordinator, eid: &str) -> Option<i64> {
    c.with_registry(|r| r.get(eid).and_then(|x| x.home))
}

fn calls(m: &Mesh, op: &str) -> Vec<(i64, Value)> {
    m.calls
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, o, _)| o == op)
        .map(|(n, _, p)| (*n, p.clone()))
        .collect()
}

async fn until(what: &str, mut cond: impl FnMut() -> bool, secs: f64) {
    let end = now_s() + secs;
    while !cond() {
        assert!(now_s() < end, "timed out waiting for {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn ask(c: &Coordinator, op: &str, req: Value) -> Value {
    c.handle(op, &req).await.unwrap()
}

/// The events the node's copy got since the last look (pushed on its own, or now).
async fn events(c: &Coordinator, m: &Mesh) -> Vec<Value> {
    let mut ups: Vec<Value> = std::mem::take(&mut *m.pushes.lock().unwrap());
    ups.extend(c.push_now().await);
    ups.iter()
        .flat_map(|u| u["events"].as_array().cloned().unwrap_or_default())
        .collect()
}

// -- the first assignment ----------------------------------------------------------------------

#[tokio::test]
async fn assign_places_every_expert_on_two_hosts() {
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100), "replicas": 2}));
    let r = ask(&c, "coord_assign", json!({})).await;
    assert_eq!(r["failed"], json!([]));
    for e in eids(8) {
        assert_eq!(live(&c, &e), vec![1, 2]);
        assert!([Some(1), Some(2)].contains(&home(&c, &e)));
    }
    let pushed = calls(&m, "host_experts");
    assert_eq!(
        pushed.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        vec![2, 1]
    ); // peers first
    for (_, p) in pushed {
        let mut got: Vec<String> = p["eids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_str().unwrap().into())
            .collect();
        got.sort();
        let mut want = eids(8);
        want.sort();
        assert_eq!(got, want);
    }
    assert!(c.policy().assigned);
}

#[tokio::test]
async fn assign_after_a_restart_takes_the_kept_experts_back_in_one_order() {
    // the routes on disk still list this node (1) and its peer, but a fresh node holds nothing
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100)}));
    for (i, e) in eids(8).iter().enumerate() {
        put(&c, e, &[1 + (i as i64 % 2)], Some(1 + (i as i64 % 2)));
    }
    ask(&c, "coord_assign", json!({})).await;
    let told = calls(&m, "host_experts");
    assert_eq!(told.len(), 1, "the peer kept its own: {told:?}");
    let (host, p) = &told[0];
    assert_eq!(*host, 1);
    let mut got: Vec<&str> = (p["eids"].as_array().unwrap().iter())
        .map(|e| e.as_str().unwrap())
        .collect();
    got.sort();
    assert_eq!(got, ["L0.E0", "L0.E2", "L0.E4", "L0.E6"]);
    for (i, e) in eids(8).iter().enumerate() {
        assert_eq!(live(&c, e), vec![1 + (i as i64 % 2)], "no route changed");
    }
}

#[tokio::test]
async fn a_node_that_joins_during_the_first_assignment_gets_its_experts() {
    // node 2 comes into the view while node 1 is still loading what the assignment gave it
    let (c, m) = coordinator(json!({"members": lan(&[1], 100)}));
    let joins = c.clone();
    *m.fail.lock().unwrap() = Some(Box::new(move |_, op, _| {
        if op == "host_experts" {
            joins.set_policy(&json!({"members": lan(&[1, 1], 100)}));
        }
        None
    }));
    ask(&c, "coord_assign", json!({})).await;
    *m.fail.lock().unwrap() = None;
    rebalanced(&c, &m).await;
    let r = ring(&[1, 2]);
    assert!(eids(8).iter().any(|e| r.lookup(e) == Some(2)));
    for e in eids(8) {
        assert_eq!(live(&c, &e), vec![r.lookup(&e).unwrap()]);
    }
}

#[tokio::test]
async fn assign_tells_the_node_which_host_did_not_take_its_experts() {
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100)}));
    *m.fail.lock().unwrap() = Some(Box::new(|n, op, _| {
        (n == 2 && op == "host_experts").then(|| "gone".into())
    }));
    ask(&c, "coord_assign", json!({})).await;
    let kinds: Vec<String> = events(&c, &m)
        .await
        .iter()
        .map(|e| e["kind"].as_str().unwrap().into())
        .collect();
    assert!(kinds.contains(&"ASSIGN_HOST_FAILED".into()) && kinds.contains(&"ASSIGN".into()));
}

// -- replicas ----------------------------------------------------------------------------------

#[tokio::test]
async fn top_up_pulls_missing_copies_from_the_home_and_respects_board_and_room() {
    // 3 is on another board: another encoding under the hybrid wire
    let (c, m) = coordinator(json!({"members": lan(&[1, 1, 2], 100), "replicas": 2}));
    put(&c, "L0.E0", &[1, 2], Some(2));
    for e in ["L0.E1", "L0.E2"] {
        put(&c, e, &[2], Some(2));
    }
    assert_eq!(ask(&c, "coord_top_up", json!({})).await["added"], 2);
    let mut pulls: Vec<(i64, String, i64)> = calls(&m, "pull_expert")
        .into_iter()
        .map(|(n, p)| {
            (
                n,
                p["expert_id"].as_str().unwrap().into(),
                p["src"].as_i64().unwrap(),
            )
        })
        .collect();
    pulls.sort();
    assert_eq!(pulls, vec![(1, "L0.E1".into(), 2), (1, "L0.E2".into(), 2)]);
    assert!(calls(&m, "release_expert").is_empty()); // copies: the source keeps its own
    assert_eq!(live(&c, "L0.E1"), vec![1, 2]);

    let (c2, m2) =
        coordinator(json!({"members": lan(&[1, 1, 2], 0), "replicas": 2, "uniform": true}));
    put(&c2, "L0.E0", &[3], Some(3));
    assert_eq!(ask(&c2, "coord_top_up", json!({})).await["added"], 0); // no room on board 1
    let mut room = lan(&[1, 1, 2], 0);
    room["2"]["max_experts"] = json!(5);
    c2.set_policy(&json!({"members": room}));
    assert_eq!(ask(&c2, "coord_top_up", json!({})).await["added"], 1);
    assert_eq!(
        calls(&m2, "pull_expert")
            .iter()
            .map(|(n, p)| (*n, p["src"].clone()))
            .collect::<Vec<_>>(),
        vec![(2, json!(3))]
    );
    c.set_policy(&json!({"replicas": 1})); // default: no-op
    assert_eq!(ask(&c, "coord_top_up", json!({})).await["added"], 0);
}

#[tokio::test]
async fn a_dead_host_tops_replicas_up_only_when_copies_are_wanted() {
    for (replicas, want) in [(1, vec![2]), (2, vec![1, 2])] {
        let (c, _) = coordinator_held(
            json!({"members": lan(&[1, 1, 1], 100), "replicas": replicas, "assigned": true}),
            0.0,
        );
        put(&c, "L0.E0", &[2, 3], Some(2));
        c.set_policy(&json!({"members": lan(&[1, 1], 100)}));
        c.lease_pass(&BTreeSet::from([3])); // 3 left: its copy goes, then the top-up
        let w = want.clone();
        until("the copies", || live(&c, "L0.E0") == w, 10.0).await;
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert_eq!(live(&c, "L0.E0"), want);
    }
}

// -- a node joins ------------------------------------------------------------------------------

fn ring(members: &[i64]) -> Ring {
    Ring::new(members.iter().map(|n| (*n, 1.0)))
}

async fn rebalanced(c: &Coordinator, m: &Mesh) -> Vec<Value> {
    let mut seen = Vec::new();
    let end = now_s() + 30.0;
    loop {
        let evs = events(c, m).await;
        let done = evs.iter().any(|e| e["kind"] == "REBALANCE_DONE");
        seen.extend(evs);
        if done {
            return seen;
        }
        assert!(now_s() < end, "no rebalance: {seen:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn a_node_joining_a_replicated_mesh_takes_over_copies() {
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100), "replicas": 2}));
    ask(&c, "coord_assign", json!({})).await;
    let homes: HashMap<String, Option<i64>> = eids(8)
        .into_iter()
        .map(|e| (e.clone(), home(&c, &e)))
        .collect();
    m.calls.lock().unwrap().clear();
    c.set_policy(&json!({"members": lan(&[1, 1, 1], 100)}));
    let seen = rebalanced(&c, &m).await;
    let owned: Vec<String> = eids(8)
        .into_iter()
        .filter(|e| ring(&[1, 2, 3]).lookup(e) == Some(3))
        .collect();
    let mine: Vec<String> = eids(8)
        .into_iter()
        .filter(|e| live(&c, e).contains(&3))
        .collect();
    assert!(!owned.is_empty());
    assert_eq!(mine, owned);
    for e in eids(8) {
        assert_eq!(live(&c, &e).len(), 2); // still two copies each
    }
    for e in &mine {
        assert!(live(&c, e).contains(&homes[e].unwrap())); // the anchor copy stayed
    }
    assert!(seen
        .iter()
        .any(|e| e["kind"] == "REBALANCE_DONE" && e["moves"] == owned.len()));
    assert_eq!(calls(&m, "release_expert").len(), owned.len()); // moved (drained), not copied
}

#[tokio::test]
async fn a_node_joining_after_far_copies_were_dropped_still_gets_experts() {
    // a far member came (two copies of every expert), then left (one is wanted, the copies stay):
    // a LAN node that joins now must still take its share
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100), "replicas": 2}));
    ask(&c, "coord_assign", json!({})).await;
    c.set_policy(&json!({"replicas": 1}));
    m.calls.lock().unwrap().clear();
    let mut members = lan(&[1, 1], 100);
    members["4"] = json!({"board": 1, "max_experts": 100});
    c.set_policy(&json!({"members": members}));
    rebalanced(&c, &m).await;
    let owned: Vec<String> = eids(8)
        .into_iter()
        .filter(|e| ring(&[1, 2, 4]).lookup(e) == Some(4))
        .collect();
    let mine: Vec<String> = eids(8)
        .into_iter()
        .filter(|e| live(&c, e).contains(&4))
        .collect();
    assert!(!owned.is_empty());
    assert_eq!(mine, owned);
    assert_eq!(calls(&m, "release_expert").len(), owned.len());
    for e in eids(8) {
        assert_eq!(live(&c, &e).len(), 2);
    }
}

#[tokio::test]
async fn a_node_that_comes_back_gets_its_experts_when_the_first_moves_fail() {
    // a restarted node is in the view before calls to it get through: the rebalance waits for it
    // to answer a ping and retries the moves that failed (AWS round 8)
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100)}));
    ask(&c, "coord_assign", json!({})).await;
    let pings = Arc::new(Mutex::new(0));
    let tries: Arc<Mutex<HashMap<String, usize>>> = Arc::default();
    let (p, t) = (pings.clone(), tries.clone());
    *m.fail.lock().unwrap() = Some(Box::new(move |n, op, pl| {
        if n == 3 && op == "ping" {
            let mut p = p.lock().unwrap();
            *p += 1;
            return (*p < 3).then(|| "failed to connect to all addresses".into());
        }
        if n == 3 && op == "pull_expert" {
            let mut t = t.lock().unwrap();
            let k = t
                .entry(pl["expert_id"].as_str().unwrap().to_string())
                .or_default();
            *k += 1;
            return (*k == 1).then(|| "UNAVAILABLE".into());
        }
        None
    }));
    c.set_policy(&json!({"members": lan(&[1, 1, 1], 100)}));
    let seen = rebalanced(&c, &m).await;
    let owned: Vec<String> = eids(8)
        .into_iter()
        .filter(|e| ring(&[1, 2, 3]).lookup(e) == Some(3))
        .collect();
    assert!(!owned.is_empty() && *pings.lock().unwrap() == 3);
    assert_eq!(
        eids(8)
            .into_iter()
            .filter(|e| live(&c, e).contains(&3))
            .collect::<Vec<_>>(),
        owned
    );
    assert!(owned.iter().all(|e| tries.lock().unwrap()[e] == 2));
    assert!(!seen
        .iter()
        .any(|e| e["kind"] == "REBALANCE_INCOMPLETE" || e["kind"] == "JOIN_UNREACHABLE"));
}

#[tokio::test]
async fn rings_that_change_during_a_rebalance_fold_into_one_follow_up() {
    let (c, m) = coordinator(json!({"members": lan(&[1, 1], 100)}));
    ask(&c, "coord_assign", json!({})).await;
    let pings: Arc<Mutex<Vec<(i64, f64)>>> = Arc::default();
    let p = pings.clone();
    *m.fail.lock().unwrap() = Some(Box::new(move |n, op, _| {
        if op == "ping" {
            p.lock().unwrap().push((n, now_s()));
        }
        None
    }));
    let three = lan(&[1, 1, 1], 100);
    let mut four = three.clone();
    four["4"] = json!({"board": 1, "max_experts": 100});
    let mut five = four.clone();
    five["5"] = json!({"board": 1, "max_experts": 100});
    c.set_policy(&json!({"members": three}));
    c.set_policy(&json!({"members": four})); // two changes while the first runs
    c.set_policy(&json!({"members": five}));
    until("both rebalances", || pings.lock().unwrap().len() >= 3, 30.0).await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    let pings = pings.lock().unwrap().clone();
    // the first for 3, then one follow-up from the ring the first change left to the latest: 4 and
    // 5 joined together (one ping round), not one rebalance each
    assert_eq!(pings.iter().map(|p| p.0).collect::<Vec<_>>()[..1], [3]);
    let mut rest: Vec<i64> = pings[1..].iter().map(|p| p.0).collect();
    rest.sort();
    assert_eq!(rest, vec![4, 5]);
    assert!((pings[1].1 - pings[2].1).abs() < 0.5, "{pings:?}");
    let ring5 = ring(&[1, 2, 3, 4, 5]);
    for e in eids(8) {
        assert_eq!(live(&c, &e), vec![ring5.lookup(&e).unwrap()]);
    }
}

#[tokio::test]
async fn reconcile_moves_single_copies_whose_home_changed() {
    let (c, _) = coordinator(json!({"members": lan(&[1, 1, 1], 100)}));
    for e in eids(8) {
        put(&c, &e, &[1], Some(1));
    }
    let r = ring(&[1, 2, 3]);
    let away = eids(8).iter().filter(|e| r.lookup(e) != Some(1)).count();
    assert_eq!(
        ask(&c, "coord_reconcile", json!({"passes": 3})).await["moved"],
        away
    );
    for e in eids(8) {
        assert_eq!(live(&c, &e), vec![r.lookup(&e).unwrap()]);
    }
}

// -- surplus copies ----------------------------------------------------------------------------

/// Every expert on two hosts (made while the mesh was far), then one copy wanted again.
async fn surplus(members: Value) -> (Arc<Coordinator>, Arc<Mesh>) {
    let (c, m) = coordinator(json!({"members": members, "replicas": 2}));
    ask(&c, "coord_assign", json!({})).await;
    c.set_policy(&json!({"replicas": 1}));
    (c, m)
}

async fn surplus_copy(c: &Coordinator, short_only: bool) -> Option<(String, i64)> {
    let r = ask(c, "coord_surplus", json!({"short_only": short_only})).await;
    serde_json::from_value(r["copy"].clone()).unwrap()
}

#[tokio::test]
async fn surplus_copies_are_retired_and_never_the_anchor() {
    let (c, m) = surplus(lan(&[1, 1, 1], 100)).await;
    let homes: HashMap<String, i64> = eids(8)
        .into_iter()
        .map(|e| (e.clone(), home(&c, &e).unwrap()))
        .collect();
    assert!(eids(8).iter().all(|e| live(&c, e).len() == 2));
    assert_eq!(surplus_copy(&c, true).await, None); // every host has room: nothing at once
    let mut retired = 0;
    while let Some((eid, host)) = surplus_copy(&c, false).await {
        assert_ne!(host, homes[&eid]);
        c.retire_clone(&eid, host).await.unwrap();
        retired += 1;
    }
    assert_eq!(retired, 8);
    assert!(eids(8).iter().all(|e| live(&c, e) == vec![homes[e]])); // the anchor stays
    assert_eq!(calls(&m, "release_expert").len(), 8);
}

#[tokio::test]
async fn surplus_copies_on_a_host_short_of_room_go_first_and_others_wait() {
    let (c, _) = surplus(lan(&[1, 1, 1], 100)).await;
    let count = |h: i64| eids(8).iter().filter(|e| live(&c, e).contains(&h)).count() as i64;
    let full = (1..=3).max_by_key(|h| (count(*h), -h)).unwrap();
    let mut members = lan(&[1, 1, 1], 100);
    members[full.to_string()]["max_experts"] = json!(count(full) - 2); // its RAM budget is now short by 2
    c.set_policy(&json!({"members": members}));
    let (eid, host) = surplus_copy(&c, true).await.unwrap();
    assert_eq!(host, full);
    assert_ne!(home(&c, &eid), Some(full));
    for _ in 0..2 {
        let (e, h) = surplus_copy(&c, true).await.unwrap();
        c.retire_clone(&e, h).await.unwrap();
    }
    assert_eq!(surplus_copy(&c, true).await, None); // back within its room
    assert!(surplus_copy(&c, false).await.is_some()); // the other copies wait for the hold
}

#[tokio::test]
async fn surplus_copies_never_take_a_zones_last_copy_under_spread() {
    // hosts 1 and 2 in zone 1, host 3 in zone 2
    let (c, _) = surplus(lan(&[1, 1, 2], 100)).await;
    c.set_policy(&json!({"replica_zones": "spread", "uniform": true}));
    let eid = eids(8)
        .into_iter()
        .find(|e| matches!(home(&c, e), Some(1) | Some(2)))
        .unwrap();
    for e in eids(8) {
        let h = home(&c, &e).unwrap();
        put(
            &c,
            &e,
            if e == eid {
                &[1, 2, 3]
            } else {
                std::slice::from_ref(&h)
            },
            Some(h),
        );
    }
    let on3 = eids(8).iter().filter(|e| live(&c, e).contains(&3)).count() as i64;
    let mut members = lan(&[1, 1, 2], 100);
    members["3"]["max_experts"] = json!(on3 - 1); // zone 2's host is over its room
    c.set_policy(&json!({"members": members}));
    assert_eq!(surplus_copy(&c, true).await, None); // its copy is zone 2's last: it stays
    c.set_policy(&json!({"replica_zones": "same"}));
    assert_eq!(surplus_copy(&c, true).await, Some((eid, 3))); // without spread it would go
}

#[tokio::test]
async fn surplus_copies_skip_cloned_and_hot_experts() {
    let (c, _) = surplus(lan(&[1, 1], 100)).await;
    let ids = eids(8);
    c.set_policy(&json!({"cloned": [ids[0]], "hot": ids[1..], "hot_copies": 2})); // hot ones still want both
    assert_eq!(surplus_copy(&c, false).await, None);
}

// -- moves with the policy applied -------------------------------------------------------------

#[tokio::test]
async fn a_move_applies_the_policy_before_the_protocol_runs() {
    let mut members = lan(&[1, 1, 1], 100);
    members["9"] = json!({"board": 1, "trusted": false});
    members["7"] = json!({"board": 1, "foreign": true});
    let (c, m) = coordinator(json!({"members": members}));
    put(&c, "L0.E1", &[2], Some(2));
    let mv = |src: Value, dst: i64, keep: bool| json!({"expert_id": "L0.E1", "src": src, "dst": dst, "keep_src": keep, "change": "REBALANCE"});
    let r = ask(&c, "coord_move", mv(json!(2), 2, false)).await; // already there: nothing asked
    assert_eq!(
        (r["moved"].clone(), r["refused"].clone()),
        (json!(false), json!("destination"))
    );
    let r = ask(&c, "coord_move", mv(json!(2), 7, false)).await; // 7 runs another model
    assert_eq!(r["refused"], "destination");
    assert!(m.calls.lock().unwrap().is_empty());
    // 9 is untrusted: built from the model files on 3, not copied from 9
    assert_eq!(
        ask(&c, "coord_move", mv(json!(9), 3, true)).await["moved"],
        true
    );
    assert_eq!(
        calls(&m, "host_experts"),
        vec![(3, json!({"eids": ["L0.E1"]}))]
    );
    assert!(calls(&m, "pull_expert").is_empty());
    // a trusted member: copied, checked, released
    assert_eq!(
        ask(&c, "coord_move", mv(json!(2), 1, false)).await["moved"],
        true
    );
    assert_eq!(
        calls(&m, "pull_expert"),
        vec![(1, json!({"expert_id": "L0.E1", "src": 2}))]
    );
    assert_eq!(calls(&m, "release_expert")[0].0, 2);
    assert_eq!(live(&c, "L0.E1"), vec![1, 3]);
    // "anchor": the live home, else the first live copy
    let r = ask(&c, "coord_move", mv(json!("anchor"), 2, true)).await;
    assert_eq!(r["moved"], true);
    assert_eq!(calls(&m, "pull_expert")[1].1["src"], 1);
    // a signed release checks copies: then an untrusted source may be copied from
    c.set_policy(&json!({"release": true}));
    put(&c, "L0.E2", &[9], Some(9));
    let r = ask(
        &c,
        "coord_move",
        json!({"expert_id": "L0.E2", "src": 9, "dst": 2, "keep_src": true, "change": "REPLICA"}),
    )
    .await;
    assert_eq!(r["moved"], true);
    assert_eq!(
        calls(&m, "pull_expert")[2].1,
        json!({"expert_id": "L0.E2", "src": 9})
    );
}

#[tokio::test]
async fn an_extra_models_expert_goes_only_to_members_that_host_it() {
    let both = json!(["", "coder"]);
    let members = json!({"1": {"board": 1, "models": both}, "2": {"board": 1, "models": both}, "3": {"board": 1}});
    let models = json!({"": {"ids": eids(2), "edge": []}, "coder": {"ids": ["coder:L0.E0", "coder:L0.E1"], "edge": []}});
    let (c, _) = coordinator(json!({"members": members, "models": models}));
    ask(&c, "coord_assign", json!({})).await;
    for e in ["coder:L0.E0", "coder:L0.E1"] {
        assert!(
            live(&c, e).iter().all(|h| [1, 2].contains(h)),
            "{e}: {:?}",
            live(&c, e)
        );
    }
    let r = ask(&c, "coord_move", json!({"expert_id": "coder:L0.E0", "src": null, "dst": 3, "keep_src": true, "change": "REPLICA"})).await;
    assert_eq!(r["refused"], "destination");
}

// -- re-homing and edge layers -----------------------------------------------------------------

#[tokio::test]
async fn experts_that_lost_their_last_copy_are_rehomed_once_members_are_known() {
    let mesh = Arc::new(Mesh::default());
    let c = Coordinator::start(
        Settings {
            node_id: 1,
            path: None,
            lease_ttl_s: 6.0,
            hold_s: 0.0,
            beat_s: None,
        },
        Arc::new(Link(mesh.clone())),
    )
    .unwrap();
    c.set_view(
        vec![1, 2, 3, 4],
        true,
        vec![1, 2, 3, 4],
        HashMap::new(),
        &BTreeSet::new(),
    );
    put(&c, "L0.E2", &[4], None);
    c.lease_pass(&BTreeSet::from([4])); // 4 left with the only copy, before any policy came
    until(
        "the expert to wait",
        || c.homeless() == vec!["L0.E2".to_string()],
        5.0,
    )
    .await;
    let members = json!({"1": {"board": 1}, "2": {"board": 1}, "3": {"board": 1}});
    c.set_policy(&json!({"members": members, "models": {"": {"ids": ["L0.E2"], "edge": []}}}));
    let want = ring(&[1, 2, 3]).lookup("L0.E2").unwrap();
    until("the re-home", || live(&c, "L0.E2") == vec![want], 5.0).await;
    assert!(c.homeless().is_empty());
    assert_eq!(
        calls(&mesh, "host_experts"),
        vec![(want, json!({"eids": ["L0.E2"]}))]
    ); // from the model files
}

#[tokio::test]
async fn untrusting_a_peer_moves_its_edge_experts_back() {
    let ids: Vec<String> = ["L0.E0", "L5.E0", "L11.E1"].map(String::from).to_vec();
    let members = json!({"1": {"board": 1}, "2": {"board": 1}, "9": {"board": 1}});
    let (c, m) =
        coordinator(json!({"members": members, "models": {"": {"ids": ids, "edge": [0, 11]}}}));
    put(&c, "L0.E0", &[9], Some(9)); // placed on 9 while it was trusted
    put(&c, "L11.E1", &[2, 9], Some(2)); // a clone on 9, a trusted copy on 2
    put(&c, "L5.E0", &[9], Some(9)); // a middle layer may stay
    let mut untrusted = members.clone();
    untrusted["9"]["trusted"] = json!(false);
    c.set_policy(&json!({"members": untrusted}));
    assert_eq!(c.enforce_edges().await, 2);
    assert!(live(&c, "L0.E0").iter().all(|h| [1, 2].contains(h)) && !live(&c, "L0.E0").is_empty());
    assert_eq!(live(&c, "L11.E1"), vec![2]);
    assert_eq!(live(&c, "L5.E0"), vec![9]);
    assert!(calls(&m, "release_expert").iter().any(|(n, _)| *n == 9));
    assert!(
        calls(&m, "pull_expert").is_empty(),
        "never copied from the untrusted host"
    );
}
