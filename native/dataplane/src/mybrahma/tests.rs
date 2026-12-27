// SPDX-License-Identifier: AGPL-3.0-only
//! The agent against a fake mothership (the contract of tests/mybrahma_mock.py, in process): the
//! heartbeat and its pacing, renewal, unpair and evict, relayed and LAN mesh keys, the admin
//! rekey, feature-use counts, the LAN account check and join, and mesh admission.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;
use futures::FutureExt as _;
use serde_json::{json, Map, Value};

use super::agent::{Agent, Link};
use super::api::Transport;
use super::cert::tests::{cert_for, revocations, sign};
use super::seal::{self, Ident};
use super::store::{Store, NOTICE};
use super::{admit_with, cert};
use crate::auth::jose;

const ACCT: &str = "acct-1";
const DAY: f64 = 86400.0;
const START: f64 = 1_700_000_000.0;
const FIRST_KEY: &str = "0123456789abcdef0123456789abcdef";

struct Row {
    name: String,
    status: &'static str,
    notice: Value,
    cert_exp: f64,
}

/// The mothership's side: one account, its devices, the relay, and what was called.
#[derive(Default)]
struct Ms {
    now: f64,
    nodes: BTreeMap<String, Row>,
    blobs: HashMap<String, Value>,
    next_blob: i64,
    rekey: Option<Value>,
    revoked: Vec<String>,
    calls: Vec<(String, String)>,
    bodies: Vec<Value>,
    /// the next unpair is taken but its reply lost
    lose_reply: bool,
    /// the account has no key left that could bring its only device back
    no_key: bool,
    /// the next unpair is refused with this status and code
    refuse: Option<(u16, &'static str)>,
}

fn reply(status: u16, v: Value) -> Result<(u16, Vec<u8>), String> {
    Ok((status, v.to_string().into_bytes()))
}

impl Ms {
    fn active(&self) -> Vec<Value> {
        self.nodes
            .iter()
            .filter(|(_, r)| r.status == "active")
            .map(
                |(pk, r)| json!({"public_key": pk, "name": r.name, "k": format!("k-{}", &pk[..8])}),
            )
            .collect()
    }

    fn active_keys(&self) -> HashSet<String> {
        self.active()
            .iter()
            .map(|d| d["public_key"].as_str().unwrap().to_string())
            .collect()
    }

    fn store_blobs(&mut self, from: &str, keys: &Map<String, Value>, reason: &str) {
        for (pk, blob) in keys {
            self.next_blob += 1;
            self.blobs.insert(
                pk.clone(),
                json!({"id": self.next_blob, "reason": reason, "from": from, "blob": blob}),
            );
        }
    }

    fn handle(
        &mut self,
        f: &str,
        query: &str,
        caller: &str,
        body: Value,
    ) -> Result<(u16, Vec<u8>), String> {
        self.calls.push((f.into(), caller.into()));
        let now = self.now;
        match f {
            "revocations" => {
                let subs: Vec<&str> = self.revoked.iter().map(String::as_str).collect();
                reply(200, revocations(&subs, now))
            }
            "directory" => reply(
                200,
                json!({"jws": sign(json!({"iss": cert::CA_ISSUER, "iat": now, "exp": now + 300.0,
                                          "count": 0, "nodes": [], "clusters": []}),
                                   cert::TYP_DIRECTORY)}),
            ),
            "node-speedtest" if query == "mode=rtt" => reply(200, json!({"t": 1})),
            "node-speedtest" if query.starts_with("mode=down") => Ok((200, vec![7u8; 4096])),
            "node-speedtest" => reply(200, json!({"bytes": 1, "ms": 1})),
            "node-heartbeat" | "node-unpair" => {
                let Some(r) = self.nodes.get(caller) else {
                    return reply(404, json!({"error": "unknown_node"}));
                };
                if r.status != "active" {
                    return reply(410, json!({"error": "unpaired", "notice": r.notice}));
                }
                if f == "node-heartbeat" {
                    self.heartbeat(caller, body)
                } else {
                    self.unpair(caller, body)
                }
            }
            _ => reply(404, json!({"error": "not_found"})),
        }
    }

    fn heartbeat(&mut self, caller: &str, body: Value) -> Result<(u16, Vec<u8>), String> {
        let now = self.now;
        if let Some(acks) = body.get("mesh_keys_ack").and_then(Value::as_array) {
            if self
                .blobs
                .get(caller)
                .is_some_and(|b| acks.contains(&b["id"]))
            {
                self.blobs.remove(caller);
            }
        }
        self.bodies.push(body);
        let devices = self.active();
        let r = self.nodes.get_mut(caller).unwrap();
        let renew = r.cert_exp - now < 3.0 * DAY;
        let mut out = json!({"ok": true, "renew": renew, "next_heartbeat_s": 900,
                             "node": {"name": r.name}, "devices": devices,
                             "mesh_keys": self.blobs.get(caller).into_iter().collect::<Vec<_>>(),
                             "rekey": self.rekey});
        if renew {
            r.cert_exp = now + 7.0 * DAY;
            out["certificate"] = cert_for(caller, ACCT, "gold", now, 7.0 * DAY).into();
            out["expires_at"] = r.cert_exp.into();
        }
        reply(200, out)
    }

    fn unpair(&mut self, caller: &str, body: Value) -> Result<(u16, Vec<u8>), String> {
        if let Some((status, code)) = self.refuse.take() {
            return reply(status, json!({"error": code}));
        }
        let keys = body
            .get("mesh_keys")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let given: HashSet<String> = keys.keys().cloned().collect();
        let mode = body["mode"].as_str().unwrap_or_default().to_string();
        let mut others = self.active_keys();
        others.remove(caller);
        let out = if mode == "rekey" {
            if self.rekey.is_none() {
                return reply(409, json!({"error": "nothing_to_rekey"}));
            }
            if given != others {
                return reply(400, json!({"error": "invalid_request", "missing": true}));
            }
            self.store_blobs(caller, &keys, "rekey");
            self.rekey = None;
            json!({"ok": true, "mode": "rekey", "devices": self.active()})
        } else {
            let target = body["target"].as_str().unwrap_or_default().to_string();
            if !self.active_keys().contains(&target) {
                return reply(404, json!({"error": "unknown_node"}));
            }
            if self.active().len() <= 1 && self.no_key {
                return reply(409, json!({"error": "last_device"}));
            }
            if mode == "evict" {
                others.remove(&target);
                if given != others {
                    return reply(400, json!({"error": "invalid_request", "missing": true}));
                }
            }
            let by = if target == caller { "self" } else { "device" };
            let t = self.nodes.get_mut(&target).unwrap();
            t.status = if mode == "evict" {
                "evicted"
            } else {
                "unpaired"
            };
            t.notice = json!({"mode": mode, "at": self.now, "by": by});
            self.revoked.push(target.clone());
            self.blobs.remove(&target);
            if mode == "evict" {
                self.store_blobs(caller, &keys, "evict");
            }
            json!({"ok": true, "mode": mode, "revoked_at": self.now, "devices": self.active()})
        };
        if std::mem::take(&mut self.lose_reply) {
            return Err("connection reset".into());
        }
        reply(200, out)
    }

    /// The console's eviction: it can't make a mesh key, so the account gets a rekey request.
    fn admin_evict(&mut self, pk: &str) {
        let t = self.nodes.get_mut(pk).unwrap();
        t.status = "evicted";
        t.notice = json!({"mode": "evict", "by": "admin"});
        self.revoked.push(pk.into());
        self.rekey = Some(json!({"at": self.now, "reason": "evicted"}));
    }

    fn count(&self, f: &str, caller: &str) -> usize {
        self.calls
            .iter()
            .filter(|(g, c)| g == f && (caller.is_empty() || c == caller))
            .count()
    }
}

#[derive(Clone)]
struct Fake(Arc<Mutex<Ms>>);

impl Transport for Fake {
    fn send(
        &self,
        _method: &'static str,
        url: String,
        headers: Vec<(&'static str, String)>,
        body: Option<Vec<u8>>,
    ) -> BoxFuture<'static, Result<(u16, Vec<u8>), String>> {
        let path = url.rsplit('/').next().unwrap_or_default().to_string();
        let (f, query) = path.split_once('?').unwrap_or((&path, ""));
        let caller = headers
            .iter()
            .find(|(k, _)| *k == "x-brahma-node")
            .map(|(_, v)| v.clone())
            .unwrap_or_default();
        let body = body
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Value::Null);
        let out = self.0.lock().unwrap().handle(f, query, &caller, body);
        async move { out }.boxed()
    }
}

/// The node's side: restarts and LAN sends, recorded.
#[derive(Default)]
struct Node {
    restarts: Mutex<Vec<String>>,
    sent: Mutex<Vec<(&'static str, Value)>>,
}

impl Link for Node {
    fn expert_calls(&self) -> Option<u64> {
        Some(42)
    }

    fn lan_send(&self, op: &'static str, payload: Value) -> BoxFuture<'static, usize> {
        self.sent.lock().unwrap().push((op, payload));
        async { 0 }.boxed()
    }

    fn restart(&self, reason: &str) {
        self.restarts.lock().unwrap().push(reason.into());
    }
}

struct Device {
    _dir: tempfile::TempDir,
    a: Agent,
    node: Arc<Node>,
}

impl Device {
    fn key(&self) -> String {
        self.a.ident.key.clone()
    }

    fn mesh_key(&self) -> String {
        self.a.store.config()["mesh_key"]
            .as_str()
            .unwrap_or_default()
            .into()
    }

    fn state(&self) -> Map<String, Value> {
        self.a.store.state()
    }

    fn lan_payload(&self) -> Value {
        let sent = self.node.sent.lock().unwrap();
        sent.iter()
            .rev()
            .find(|(op, _)| *op == "mybrahma_mesh_key")
            .map(|(_, p)| p.clone())
            .expect("a mesh key went to the LAN")
    }
}

struct World {
    ms: Arc<Mutex<Ms>>,
}

impl World {
    fn new() -> World {
        cert::tests::ca();
        World {
            ms: Arc::new(Mutex::new(Ms {
                now: START,
                ..Ms::default()
            })),
        }
    }

    fn advance(&self, s: f64) {
        self.ms.lock().unwrap().now += s;
    }

    fn now(&self) -> f64 {
        self.ms.lock().unwrap().now
    }

    /// An activated device of the account, on the account's first LAN mesh key.
    fn device(&self, name: &str) -> Device {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let seed: [u8; 32] = rand::random();
        let mut der = hex::decode("302e020100300506032b657004220420").unwrap();
        der.extend_from_slice(&seed);
        std::fs::write(
            home.join("node.key"),
            pem::encode(&pem::Pem::new("PRIVATE KEY", der)),
        )
        .unwrap();
        std::fs::write(
            home.join("config.json"),
            json!({"mesh_key": FIRST_KEY}).to_string(),
        )
        .unwrap();
        let pk = Ident::from_seed(seed).unwrap().key;
        let now = self.now();
        let store = Store::new(home);
        std::fs::create_dir_all(&store.dir).unwrap();
        store
            .save_certificate(&cert_for(&pk, ACCT, "gold", now, 7.0 * DAY))
            .unwrap();
        store
            .update(obj(
                json!({"account": ACCT, "base_url": "http://127.0.0.1:9", "name": name}),
            ))
            .unwrap();
        self.ms.lock().unwrap().nodes.insert(
            pk,
            Row {
                name: name.into(),
                status: "active",
                notice: Value::Null,
                cert_exp: now + 7.0 * DAY,
            },
        );
        let node = Arc::new(Node::default());
        let ms = self.ms.clone();
        let a = Agent::new(
            home,
            Arc::new(Fake(self.ms.clone())),
            Arc::new(move || ms.lock().unwrap().now),
            node.clone(),
        )
        .unwrap();
        Device { _dir: dir, a, node }
    }
}

fn obj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap()
}

// test_mybrahma_node.py::test_heartbeat_renews_silently_and_the_agent_paces_itself
#[tokio::test]
async fn heartbeat_renews_silently_and_the_agent_paces_itself() {
    let w = World::new();
    let d = w.device("desk");
    let cert0 = d.a.store.certificate().unwrap();
    w.ms.lock()
        .unwrap()
        .nodes
        .get_mut(&d.key())
        .unwrap()
        .cert_exp = START + DAY;
    w.advance(10.0);
    let wait = d.a.step().await;
    assert!((800.0..=900.0).contains(&wait), "{wait}");
    {
        let ms = w.ms.lock().unwrap();
        assert_eq!(ms.count("node-heartbeat", ""), 1);
        assert_eq!(ms.count("node-speedtest", ""), 7); // 5 round trips, down, up
        assert_eq!(ms.count("revocations", ""), 1);
        assert_eq!(
            ms.bodies[0]["activity"],
            json!({"contribution": false, "expert_calls": 42})
        );
    }
    assert_ne!(d.a.store.certificate().unwrap(), cert0);
    assert!(d.state()["devices"].as_array().unwrap().len() == 1);
    assert!(d.state()["speed"]["down_mbps"].as_f64().is_some());
    // nothing more until the heartbeat is due
    w.advance(60.0);
    d.a.step().await;
    assert_eq!(w.ms.lock().unwrap().count("node-heartbeat", ""), 1);
    // a wake beats again, but at most once a minute
    d.a.wake();
    d.a.step().await;
    assert_eq!(w.ms.lock().unwrap().count("node-heartbeat", ""), 1);
    w.advance(1.0);
    d.a.step().await;
    assert_eq!(w.ms.lock().unwrap().count("node-heartbeat", ""), 2);
    w.advance(901.0);
    d.a.step().await;
    let ms = w.ms.lock().unwrap();
    assert_eq!(ms.count("node-heartbeat", ""), 3);
    assert_eq!(ms.count("node-speedtest", ""), 7); // once a day
    assert_eq!(ms.count("revocations", ""), 1); // once an hour
}

// test_mybrahma_node.py::test_an_unreachable_mothership_never_stops_the_node...
#[tokio::test]
async fn an_unactivated_node_fetches_only_the_revocation_list_and_the_directory_on_demand() {
    let w = World::new();
    let d = w.device("desk");
    std::fs::remove_file(d.a.store.path(super::store::CERT)).unwrap();
    assert!(!d.a.activated());
    d.a.step().await;
    d.a.want_directory();
    d.a.step().await;
    let ms = w.ms.lock().unwrap();
    assert_eq!(ms.count("node-heartbeat", ""), 0);
    assert_eq!(ms.count("revocations", ""), 1);
    assert_eq!(ms.count("directory", ""), 1);
    drop(ms);
    assert_eq!(d.a.revoked(), Some(HashSet::new()));
    assert!(d
        .a
        .store
        .signed(super::store::DIRECTORY)
        .contains_key("jws"));
}

// test_mybrahma_node.py::test_evict_replaces_the_mesh_key_on_every_remaining_device...
#[tokio::test]
async fn evict_replaces_the_mesh_key_on_every_remaining_device() {
    let w = World::new();
    let (a, b, c) = (w.device("a"), w.device("b"), w.device("c"));
    for d in [&a, &b, &c] {
        d.a.heartbeat(None).await.unwrap();
    }
    w.advance(5.0);
    a.a.remove("c", true).await.unwrap();
    let new_key = a.mesh_key();
    assert_ne!(new_key, FIRST_KEY);
    assert_eq!(*a.node.restarts.lock().unwrap(), ["evict"]);
    assert!(a.state()["own_mesh_key"].is_null());
    let lan = a.lan_payload();
    assert_eq!(lan["from"], json!(a.key()));
    assert_eq!(
        lan["mesh_keys"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<Vec<_>>(),
        [&b.key()]
    );
    // b, offline meanwhile, gets it from the relay and acknowledges it on the next heartbeat
    w.advance(5.0);
    b.a.heartbeat(None).await.unwrap();
    assert_eq!(b.mesh_key(), new_key);
    assert_eq!(b.state()["mesh_key_from"], json!(a.key()));
    assert_eq!(*b.node.restarts.lock().unwrap(), ["relay"]);
    assert!(w.ms.lock().unwrap().blobs.contains_key(&b.key()));
    b.a.heartbeat(None).await.unwrap();
    assert!(!w.ms.lock().unwrap().blobs.contains_key(&b.key()));
    assert_eq!(b.node.restarts.lock().unwrap().len(), 1);
    // c leaves the account and its LAN mesh
    let e = c.a.heartbeat(None).await.unwrap_err();
    assert_eq!(e.code, "unpaired");
    assert!(!c.a.activated());
    assert_eq!(c.a.store.notice()["mode"], json!("evict"));
    assert!(![FIRST_KEY.to_string(), new_key].contains(&c.mesh_key()));
    assert_eq!(*c.node.restarts.lock().unwrap(), ["left"]);
}

// test_mybrahma_node.py::test_two_evictions_in_a_row_both_replace_the_mesh_key, on a clock that stands still
#[tokio::test]
async fn two_evictions_in_the_same_second_both_replace_the_mesh_key() {
    let w = World::new();
    let (a, b, c, d) = (w.device("a"), w.device("b"), w.device("c"), w.device("d"));
    let ts = |x: &Device| x.a.store.state()["mesh_key_ts"].as_i64().unwrap();
    a.a.remove("c", true).await.unwrap();
    let (first, ts1) = (a.mesh_key(), ts(&a));
    a.a.remove("d", true).await.unwrap();
    assert_ne!(a.mesh_key(), first);
    // the clock stood still: the second key is stamped one second past the first, not refused
    assert_eq!(w.now() as i64, ts1);
    assert_eq!(ts(&a), ts1 + 1);
    b.a.heartbeat(None).await.unwrap();
    assert_eq!(b.mesh_key(), a.mesh_key());
    drop((c, d));
}

// test_mybrahma_node.py::test_lan_keys_come_only_from_listed_devices...
#[tokio::test]
async fn a_lan_key_waits_for_a_heartbeat_and_an_evicted_sender_is_ignored() {
    let w = World::new();
    let (a, b, c) = (w.device("a"), w.device("b"), w.device("c"));
    for d in [&a, &b, &c] {
        d.a.heartbeat(None).await.unwrap();
    }
    w.advance(5.0);
    a.a.remove("c", true).await.unwrap();
    // handed over on the LAN: pending until a heartbeat vouches for the sender
    assert_eq!(
        b.a.receive_lan(&a.lan_payload()),
        json!({"ok": true, "pending": true})
    );
    assert_eq!(b.a.receive_lan(&a.lan_payload()), json!({"ok": false})); // one slot per sender
    assert_eq!(b.mesh_key(), FIRST_KEY);
    let ts = w.now() as i64;
    w.advance(61.0);
    w.ms.lock().unwrap().blobs.clear(); // the relay copy never came
    b.a.step().await;
    assert_eq!(b.mesh_key(), a.mesh_key());
    assert_eq!(*b.node.restarts.lock().unwrap(), ["lan"]);
    assert!(b.state()["lan_mesh_keys"].is_null());
    // the evicted device, still on the same LAN, can't plant a key of its own
    let blob = seal::seal_mesh_key(&c.a.ident, &b.key(), "e".repeat(48).as_str(), ts + 30).unwrap();
    let planted = json!({"from": c.key(), "mesh_keys": {b.key(): jose::b64e(&blob)}});
    assert_eq!(b.a.receive_lan(&planted), json!({"ok": false}));
    // a stale list still naming it: the key waits, and the heartbeat drops it
    let mut st = b.state();
    let mut devs = st["devices"].as_array().unwrap().clone();
    devs.push(json!({"public_key": c.key(), "name": "c"}));
    st.insert("devices".into(), devs.into());
    b.a.store.save_state(&st).unwrap();
    assert_eq!(b.a.receive_lan(&planted)["ok"], json!(true));
    w.advance(61.0);
    b.a.step().await;
    assert_eq!(b.mesh_key(), a.mesh_key());
}

// test_mybrahma_node.py::test_an_older_mesh_key_replayed..., ..._stamped_far_in_the_future...
#[tokio::test]
async fn an_older_or_future_stamped_mesh_key_is_refused() {
    let w = World::new();
    let (a, b) = (w.device("a"), w.device("b"));
    b.a.heartbeat(None).await.unwrap();
    let now = w.now() as i64;
    let me = a.key();
    assert_eq!(
        b.a.apply_mesh_key(&"1".repeat(48), "relay", Some(now), Some(&me)),
        Ok(true)
    );
    assert_eq!(
        b.a.apply_mesh_key(&"2".repeat(48), "relay", Some(now - 1), Some(&me)),
        Ok(false)
    );
    assert_eq!(
        b.a.apply_mesh_key(&"3".repeat(48), "relay", Some(now + 3600), Some(&me)),
        Ok(false)
    );
    assert_eq!(b.mesh_key(), "1".repeat(48));
    // a replay on the LAN is refused before it waits
    let blob = seal::seal_mesh_key(&a.a.ident, &b.key(), &"4".repeat(48), now).unwrap();
    let p = json!({"from": a.key(), "mesh_keys": {b.key(): jose::b64e(&blob)}});
    assert_eq!(b.a.receive_lan(&p), json!({"ok": false}));
    // still refused once unpaired and paired again: the notice keeps the time
    w.ms.lock().unwrap().nodes.get_mut(&b.key()).unwrap().status = "unpaired";
    b.a.heartbeat(None).await.unwrap_err();
    let notice = b.a.store.notice();
    assert_eq!(notice["mesh_key_ts"], json!(now));
    assert_eq!(notice["mesh_key_from"], json!(a.key()));
    assert!(b.a.store.path(NOTICE).exists());
}

// test_mybrahma_node.py::test_an_admin_eviction_is_answered_by_one_device_with_a_new_key
#[tokio::test]
async fn an_admin_eviction_is_answered_by_one_device_with_a_new_key() {
    let w = World::new();
    let mut ds = vec![w.device("a"), w.device("b"), w.device("c")];
    ds.sort_by_key(Device::key);
    let gone = ds.pop().unwrap();
    for d in &ds {
        d.a.heartbeat(None).await.unwrap();
    }
    w.ms.lock().unwrap().admin_evict(&gone.key());
    // the second in key order waits its turn
    ds[1].a.heartbeat(None).await.unwrap();
    assert_eq!(w.ms.lock().unwrap().count("node-unpair", ""), 0);
    ds[0].a.heartbeat(None).await.unwrap();
    assert_eq!(w.ms.lock().unwrap().count("node-unpair", &ds[0].key()), 1);
    assert!(w.ms.lock().unwrap().rekey.is_none());
    assert_ne!(ds[0].mesh_key(), FIRST_KEY);
    assert_eq!(*ds[0].node.restarts.lock().unwrap(), ["rekey"]);
    ds[1].a.heartbeat(None).await.unwrap();
    assert_eq!(ds[1].mesh_key(), ds[0].mesh_key());
    // past the stagger, a request nobody answered is the next device's
    w.ms.lock().unwrap().rekey = Some(json!({"at": w.now()}));
    w.advance(1801.0);
    ds[1].a.heartbeat(None).await.unwrap();
    assert_eq!(w.ms.lock().unwrap().count("node-unpair", &ds[1].key()), 1);
}

// test_mybrahma_node.py::test_an_evicting_device_takes_its_own_new_key_when_the_reply_is_lost
#[tokio::test]
async fn an_evicting_device_takes_its_own_key_when_the_reply_is_lost() {
    let w = World::new();
    let (a, b, c) = (w.device("a"), w.device("b"), w.device("c"));
    w.ms.lock().unwrap().lose_reply = true;
    let e = a.a.remove("c", true).await.unwrap_err();
    assert_eq!(e.code, "unreachable");
    let held = a.state()["own_mesh_key"]["mesh_key"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(a.mesh_key(), FIRST_KEY);
    a.a.heartbeat(None).await.unwrap();
    assert_eq!(a.mesh_key(), held);
    assert!(a.state()["own_mesh_key"].is_null());
    b.a.heartbeat(None).await.unwrap();
    assert_eq!(b.mesh_key(), held);
    drop(c);
}

// test_mybrahma_node.py::test_a_refused_evict_drops_the_held_key, ..._a_young_held_key_is_left_alone
#[tokio::test]
async fn a_refused_evict_drops_the_held_key_and_a_young_one_is_left_alone() {
    let w = World::new();
    let (a, b, c) = (w.device("a"), w.device("b"), w.device("c"));
    w.ms.lock().unwrap().refuse = Some((403, "account_banned"));
    assert_eq!(
        a.a.remove("c", true).await.unwrap_err().code,
        "account_banned"
    );
    assert!(a.state()["own_mesh_key"].is_null());
    // a key held by a call still in flight (the CLI) while the node heartbeats
    let mut st = a.state();
    st.insert(
        "own_mesh_key".into(),
        json!({"mesh_key": "9".repeat(48), "ts": w.now() as i64, "reason": "evict",
               "target": c.key(), "at": w.now() as i64}),
    );
    a.a.store.save_state(&st).unwrap();
    a.a.heartbeat(None).await.unwrap();
    assert_eq!(a.mesh_key(), FIRST_KEY);
    assert!(a.state()["own_mesh_key"].is_object());
    w.advance(121.0);
    a.a.heartbeat(None).await.unwrap();
    assert!(a.state()["own_mesh_key"].is_null());
    assert_eq!(a.mesh_key(), FIRST_KEY); // c is still listed: never taken
    drop(b);
}

// test_mybrahma_node.py::test_unpair_and_unregistering_the_only_device
#[tokio::test]
async fn unpair_and_unregistering_the_only_device() {
    let w = World::new();
    let (a, b) = (w.device("a"), w.device("b"));
    assert_eq!(
        a.a.remove("", false).await.unwrap_err().code,
        "unknown_node"
    );
    assert_eq!(
        a.a.remove("self", true).await.unwrap_err().code,
        "invalid_request"
    );
    a.a.remove("self", false).await.unwrap();
    assert!(!a.a.activated());
    assert_eq!(a.a.store.notice()["by"], json!("self"));
    assert_eq!(*a.node.restarts.lock().unwrap(), ["left"]);
    // the only device stays while no key could bring it back, and leaves once one can
    w.ms.lock().unwrap().no_key = true;
    let e = b.a.remove("b", false).await.unwrap_err();
    assert_eq!(e.code, "last_device");
    assert!(e.message.contains("stays registered") && b.a.activated());
    w.ms.lock().unwrap().no_key = false;
    // an unpair of another device nudges the LAN
    let c = w.device("c");
    b.a.remove(&c.key()[..10], false).await.unwrap();
    assert_eq!(b.node.sent.lock().unwrap()[0].0, "mybrahma_nudge");
    b.a.remove("self", false).await.unwrap();
    assert!(!b.a.activated());
}

#[tokio::test]
async fn the_loop_waits_a_minute_after_a_heartbeat_the_cli_sent() {
    // the app pairs with the CLI, whose first heartbeat came two seconds before the node's own
    let w = World::new();
    let d = w.device("io");
    d.a.heartbeat(None).await.unwrap();
    let beats = || w.ms.lock().unwrap().count("node-heartbeat", &d.key());
    w.advance(2.0);
    d.a.wake();
    d.a.step().await;
    assert_eq!(beats(), 1);
    let late = w.device("laptop"); // paired elsewhere: on the list a minute later, not in 15
    w.advance(60.0);
    d.a.step().await;
    assert_eq!(beats(), 2);
    let listed = d.state()["devices"].to_string();
    assert!(listed.contains(&late.key()));
}

// test_mybrahma_node.py::test_heartbeat_sends_feature_use_once..., test_unpairing_deletes_unsent...
#[tokio::test]
async fn feature_use_goes_out_once_and_unpairing_drops_what_was_not_sent() {
    let w = World::new();
    let d = w.device("desk");
    std::fs::write(d.a.home.join("usage.log"), "chat\nchat\n").unwrap();
    d.a.heartbeat(None).await.unwrap();
    d.a.heartbeat(None).await.unwrap();
    {
        let ms = w.ms.lock().unwrap();
        assert_eq!(ms.bodies[0]["usage"], json!({"chat": 2}));
        assert!(ms.bodies[1].get("usage").is_none());
    }
    std::fs::write(d.a.home.join("usage.log"), "search\n").unwrap();
    w.ms.lock().unwrap().nodes.get_mut(&d.key()).unwrap().status = "unpaired";
    d.a.heartbeat(None).await.unwrap_err();
    assert!(!d.a.home.join("usage.log").exists());
}

#[tokio::test]
async fn the_profile_goes_out_as_changed_fields() {
    let w = World::new();
    let d = w.device("desk");
    let p = obj(json!({"os": "Linux", "cores": 8, "ram_gb": 16.0, "secret": "no"}));
    d.a.heartbeat(Some(p.clone())).await.unwrap();
    let mut p2 = p;
    p2.insert("ram_gb".into(), json!(16.5)); // within 10%
    p2.insert("cores".into(), json!(16));
    d.a.heartbeat(Some(p2)).await.unwrap();
    let ms = w.ms.lock().unwrap();
    assert_eq!(
        ms.bodies[0]["profile"],
        json!({"os": "Linux", "cores": 8, "ram_gb": 16.0})
    );
    assert_eq!(ms.bodies[1]["profile"], json!({"cores": 16}));
}

#[tokio::test]
async fn the_lan_account_check_refreshes_the_device_list_at_most_every_ten_minutes() {
    let w = World::new();
    let (a, b) = (w.device("a"), w.device("b"));
    assert!(a.a.same_account(&b.key()).await);
    let late = w.device("late");
    assert!(a.a.same_account(&late.key()).await); // unknown: the list is fetched again
    let beats = w.ms.lock().unwrap().count("node-heartbeat", &a.key());
    let stranger = Ident::from_seed(rand::random()).unwrap().key;
    assert!(!a.a.same_account(&stranger).await);
    assert!(!a.a.same_account(&stranger).await);
    assert_eq!(
        w.ms.lock().unwrap().count("node-heartbeat", &a.key()),
        beats
    );
    w.advance(601.0);
    assert!(!a.a.same_account(&stranger).await);
    assert_eq!(
        w.ms.lock().unwrap().count("node-heartbeat", &a.key()),
        beats + 1
    );
}

#[tokio::test]
async fn a_lan_join_saves_the_key_and_gives_up_coordinating() {
    let w = World::new();
    let d = w.device("desk");
    d.a.adopt_key(&"5".repeat(48), true).unwrap();
    assert_eq!(d.mesh_key(), "5".repeat(48));
    assert_eq!(d.a.store.config()["coordinator"], json!(false));
    assert_eq!(*d.node.restarts.lock().unwrap(), ["lan"]);
    d.a.adopt_key(&"6".repeat(48), false).unwrap();
    assert_eq!(d.a.store.config()["coordinator"], json!(true));
    std::fs::remove_file(d.a.home.join("config.json")).unwrap();
    assert!(d.a.adopt_key(&"7".repeat(48), false).is_err());
}

// test_mybrahma_node.py::test_admission_follows_the_specs_table, the node-level cases
#[tokio::test]
async fn admission_marks_the_member_and_refuses_a_revoked_public_peer() {
    let w = World::new();
    let (a, b) = (w.device("a"), w.device("b"));
    let now = w.now();
    let other = Ident::from_seed(rand::random()).unwrap().key;
    let info = |key: &str, cert: Option<String>| {
        let mut m = obj(json!({"key": key}));
        if let Some(c) = cert {
            m.insert("mbcert".into(), c.into());
        }
        m
    };
    let none = HashSet::new();
    // a certified device of this account, publicly
    let mut m = info(&b.key(), Some(cert_for(&b.key(), ACCT, "gold", now, DAY)));
    admit_with(Some(&a.a), &mut m, &none, &none, true, now).unwrap();
    assert_eq!(
        (
            m["public"].clone(),
            m["work"].clone(),
            m["mb_status"].clone(),
            m["mb_tier"].clone(),
            m["mb_own"].clone()
        ),
        (
            json!(true),
            json!("full"),
            json!("certified"),
            json!("gold"),
            json!(true)
        )
    );
    // an uncertified public peer may join but gets no work
    let mut m = info(&other, None);
    admit_with(Some(&a.a), &mut m, &none, &none, true, now).unwrap();
    assert_eq!(
        (m["work"].clone(), m["mb_status"].clone()),
        (json!("untrusted"), json!("none"))
    );
    // the same peer allowlisted: full work, not public
    let trusted: HashSet<String> = [other.clone()].into();
    let mut m = info(&other, None);
    admit_with(Some(&a.a), &mut m, &trusted, &none, true, now).unwrap();
    assert_eq!(
        (m["public"].clone(), m["work"].clone()),
        (json!(false), json!("full"))
    );
    // marked public by the owner even when this node is not in public mode
    let mut m = info(&other, None);
    admit_with(Some(&a.a), &mut m, &none, &trusted, false, now).unwrap();
    assert_eq!(
        (m["public"].clone(), m["work"].clone()),
        (json!(true), json!("untrusted"))
    );
    // a stranger on a node that is not in public mode is not in the public pool
    let mut m = info(&other, None);
    admit_with(Some(&a.a), &mut m, &none, &none, false, now).unwrap();
    assert_eq!(m["public"], json!(false));
    // a record that claims `public` only adds caps, even for an allowlisted key
    let mut m = info(&other, None);
    m.insert("public".into(), json!(true));
    admit_with(Some(&a.a), &mut m, &trusted, &none, false, now).unwrap();
    assert_eq!(m["public"], json!(true));
    // revoked: refused in public, kept (flagged) when allowlisted, even with no certificate shown
    let doc = revocations(&[&other], now);
    a.a.store
        .save_signed(super::store::REVOCATIONS, &doc)
        .unwrap();
    let mut m = info(&other, Some(cert_for(&other, "acct-2", "gold", now, DAY)));
    assert!(admit_with(Some(&a.a), &mut m, &none, &none, true, now).is_err());
    let mut m = info(&other, None);
    admit_with(Some(&a.a), &mut m, &trusted, &none, false, now).unwrap();
    assert_eq!(
        (m["mb_status"].clone(), m["work"].clone()),
        (json!("revoked"), json!("full"))
    );
    // no agent: no account, no list
    let mut m = info(&b.key(), Some(cert_for(&b.key(), ACCT, "gold", now, DAY)));
    admit_with(None, &mut m, &none, &none, true, now).unwrap();
    assert_eq!(
        (m["mb_status"].clone(), m["mb_own"].clone()),
        (json!("certified"), json!(false))
    );
}
