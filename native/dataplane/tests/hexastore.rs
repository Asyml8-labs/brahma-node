// SPDX-License-Identifier: AGPL-3.0-only
//! The sharded hexastore across real fronts (hexastore.rs): rows on their owners at the
//! replication factor, scans that find them from any member, deletes everywhere, and the handoff
//! when the ring changes. Ported from the behaviour brahma/storeclient.py and nodestore.py had.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use brahma_dataplane::compute::{LayerCompute, Native};
use brahma_dataplane::expertd::{self, Running};
use brahma_dataplane::hashring::HashRing;
use brahma_dataplane::hexastore::{self, placement_key};
use brahma_dataplane::triplestore::{permute, PERMS};
use serde_json::{json, Value};

const KEY: &str = "hexastore-mesh-key";

async fn front() -> Running {
    expertd::start(expertd::Config {
        files: None,
        listen: "127.0.0.1:0".parse().unwrap(),
        mesh_key: Some(KEY.into()),
        insecure_lan: false,
        control: None,
        threads: 1,
        queue_rows: 16,
        quic: None,
        federation: None,
        compute: Arc::new(Native) as Arc<dyn LayerCompute>,
        chat: None,
        generate: None,
    })
    .await
    .unwrap()
}

struct Mesh {
    fronts: Vec<Running>,
    _dirs: Vec<tempfile::TempDir>,
}

impl Mesh {
    async fn new(n: usize) -> Mesh {
        let mut fronts = Vec::new();
        let mut dirs = Vec::new();
        for _ in 0..n {
            fronts.push(front().await);
            dirs.push(tempfile::tempdir().unwrap());
        }
        let m = Mesh {
            fronts,
            _dirs: dirs,
        };
        for i in 0..n {
            let path = m._dirs[i].path().to_path_buf();
            let r = m
                .op(i, "store", json!({"path": path, "node_id": i as i64 + 1}))
                .await;
            assert_eq!(r["ok"], json!(true), "{r}");
        }
        m
    }

    async fn op(&self, i: usize, op: &str, req: Value) -> Value {
        hexastore::handle(&self.fronts[i].engine, op, &req)
            .await
            .unwrap()
    }

    /// Every front's view: members 1..=n of `members`, replication `rf`.
    async fn ring(&self, members: &[usize], rf: usize) {
        let nodes: serde_json::Map<String, Value> = members
            .iter()
            .map(|i| ((i + 1).to_string(), json!(1.0)))
            .collect();
        let peers: serde_json::Map<String, Value> = members
            .iter()
            .map(|i| {
                (
                    (i + 1).to_string(),
                    json!({"addr": self.fronts[*i].listen.to_string(), "pinned": false}),
                )
            })
            .collect();
        for i in members {
            let r = self
                .op(
                    *i,
                    "store",
                    json!({"replication": rf, "nodes": nodes, "peers": peers,
                           "handoff_window_s": 15.0}),
                )
                .await;
            assert_eq!(r["ok"], json!(true), "{r}");
        }
    }

    fn local(&self, i: usize) -> Arc<hexastore::Hexastore> {
        self.fronts[i].engine.hexastore().unwrap()
    }

    async fn settled(&self, members: &[usize]) {
        for _ in 0..200 {
            if members.iter().all(|i| {
                let s = self.local(*i).status();
                s["settled"] == json!(true) && s["handing_off"] == json!(false)
            }) {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("the handoff did not settle");
    }
}

fn facts(n: usize) -> Vec<(String, String, String)> {
    (0..n)
        .map(|i| {
            (
                format!(":e{i}"),
                if i % 3 == 0 { "rdf:type" } else { ":rel" }.to_string(),
                format!(":c{}", i % 7),
            )
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rows_live_on_their_owners_and_every_member_finds_them() {
    let m = Mesh::new(3).await;
    m.ring(&[0, 1, 2], 2).await;
    m.settled(&[0, 1, 2]).await;
    let fs = facts(60);
    let r = m.op(0, "store_write", json!({"add": fs})).await;
    assert_eq!(r["added"], json!(60), "{r}");
    // each permutation row is on exactly its RF owners
    let ring = HashRing::new([(1, 1.0), (2, 1.0), (3, 1.0)]);
    for (p, perm) in PERMS.iter().enumerate() {
        for t in &fs {
            let row = permute(t, p);
            let owners = ring.lookup_n(&placement_key(p, &row), 2);
            for i in 0..3 {
                let held = !m
                    .local(i)
                    .local
                    .scan(perm, &row.0, Some(&row.1), 0)
                    .unwrap()
                    .iter()
                    .all(|r| *r != row);
                assert_eq!(held, owners.contains(&(i as i64 + 1)), "{perm} {row:?}");
            }
        }
    }
    // a scan from any member sees the whole mesh's rows, whole triples, sorted
    let want: BTreeSet<_> = fs.iter().filter(|t| t.1 == "rdf:type").cloned().collect();
    for i in 0..3 {
        let r = m
            .op(
                i,
                "store_scan",
                json!({"scans": [["pso", "rdf:type", null]]}),
            )
            .await;
        let got: Vec<(String, String, String)> = serde_json::from_value(r["rows"].clone()).unwrap();
        assert_eq!(got, want.iter().cloned().collect::<Vec<_>>());
        let r = m
            .op(i, "store_scan", json!({"scans": [["ops", ":c3", ":rel"]]}))
            .await;
        assert!(r["rows"]
            .as_array()
            .unwrap()
            .iter()
            .all(|t| t[2] == ":c3" && t[1] == ":rel"));
    }
    // a delete reaches every copy
    let drop: Vec<_> = fs[..30].to_vec();
    m.op(2, "store_write", json!({"drop": drop})).await;
    let total: usize = (0..3)
        .map(|i| m.local(i).local.counts().iter().sum::<usize>())
        .sum();
    assert_eq!(total, 30 * 6 * 2);
    // one member down: reads go to the other copy
    let peers_without_1 = json!({"2": {"addr": "127.0.0.1:1", "pinned": false},
                                 "3": {"addr": m.fronts[2].listen.to_string(), "pinned": false}});
    m.op(
        0,
        "store",
        json!({"nodes": {"1": 1.0, "2": 1.0, "3": 1.0}, "peers": peers_without_1}),
    )
    .await;
    let r = m
        .op(0, "store_scan", json!({"scans": [["pso", ":rel", null]]}))
        .await;
    assert_eq!(
        r["rows"].as_array().unwrap().len(),
        fs[30..].iter().filter(|t| t.1 == ":rel").count()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_member_gets_its_rows_and_a_leaver_hands_its_rows_on() {
    let m = Mesh::new(3).await;
    m.ring(&[0, 1], 1).await;
    m.settled(&[0, 1]).await;
    let fs = facts(80);
    m.op(1, "store_write", json!({"add": fs})).await;
    let count = |i: usize| m.local(i).local.counts().iter().sum::<usize>();
    assert_eq!(count(0) + count(1), 80 * 6);
    assert_eq!(count(2), 0);
    // node 3 joins: the rows it now owns move to it, and leave their old owner (RF 1)
    m.ring(&[0, 1, 2], 1).await;
    m.settled(&[0, 1, 2]).await;
    let ring = HashRing::new([(1, 1.0), (2, 1.0), (3, 1.0)]);
    let owned_by_3 = (0..PERMS.len())
        .flat_map(|p| fs.iter().map(move |t| (p, permute(t, p))))
        .filter(|(p, row)| ring.lookup(&placement_key(*p, row)) == Some(3))
        .count();
    assert!(owned_by_3 > 0);
    assert_eq!(count(2), owned_by_3);
    assert_eq!(count(0) + count(1) + count(2), 80 * 6);
    for i in 0..3 {
        let r = m
            .op(i, "store_scan", json!({"scans": [["spo", ":e5", null]]}))
            .await;
        assert_eq!(r["rows"], json!([[":e5", ":rel", ":c5"]]));
    }
    let rep = m.local(0).status();
    assert!(rep["handoff"]["dropped"].as_u64().is_some(), "{rep}");
    // node 1 leaves: its rows go to their new owners before it drops them
    m.ring(&[1, 2], 1).await;
    m.op(
        0,
        "store",
        json!({"nodes": {"2": 1.0, "3": 1.0},
        "peers": {"2": {"addr": m.fronts[1].listen.to_string(), "pinned": false},
                  "3": {"addr": m.fronts[2].listen.to_string(), "pinned": false}}}),
    )
    .await;
    m.settled(&[0, 1, 2]).await;
    assert_eq!(count(0), 0);
    assert_eq!(count(1) + count(2), 80 * 6);
}
