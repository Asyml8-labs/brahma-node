// SPDX-License-Identifier: AGPL-3.0-only
//! The node's membership in brahma-expertd: LAN discovery (discovery.rs), the automatic LAN mesh
//! (lanmesh.rs), federation with allowlisted internet peers (federation.rs), the public pool and
//! its DHT (publicnet.rs) and the NAT relays (relay.rs), and how the Python node reads and feeds
//! them.
//!
//! The node pushes over the control channel (control.rs), op `membership`: the discovery settings
//! (once), its own record, the unicast beacon peers, when the automatic LAN mesh is on its
//! settings, and when federation is on its settings (`federation`: node key path, allowlist,
//! trusted keys, record fields, lease, extra open ops, public-pool and relay settings). The first
//! push starts each; later ones update the record, the lists and the policy. It pushes everything
//! again after a restart of this process.
//!
//! This process tells the node over the bridge (Bridge::own, Control ops the node takes from this
//! process only and the ports refuse):
//!
//! * `front_membership`: the view, the peer table, the refused peers and counters, whenever they
//!   change. The node's ring, routing and pages read that copy; it keeps no membership logic.
//! * `front_link_token` `{key}` -> `{"token"}`, `front_pair` `{token}` -> `{"ok"}`, or `{"why"}`:
//!   both owners approved a link, so the activated node vouches for the new one, which pairs.
//! * `front_adopt_key` `{mesh_key, coordinated}`: a LAN join's new mesh key on a node without
//!   Mybrahma, saved by the node (config.json and the restart a new key needs) before this process
//!   says "done".
//! * `front_admit` `{info}` -> `{"info": ...}`: the node's admission policy for a federated peer
//!   whose handshake verified (probation, the capacity bound for untrusted peers, coordinator
//!   claims), after Mybrahma admission here (mybrahma::admit); an error refuses it.
//!
//! The LAN mesh's account check, the device list after a link, and a LAN join's new mesh key when
//! Mybrahma is on, are the Mybrahma agent's (mybrahma::account, mybrahma::linked,
//! mybrahma::adopt_key), in this process.
//!
//! The snapshot `front_membership` carries also has `federation` when it is on: the peers this
//! process pinned (address, key, certificate DER as hex, the session they issued us, whether
//! sessions run both ways), the admitted node ids, refusals and counters. The node dials
//! federated peers itself (token loop, coordinator, gateway) with those pins and sessions.
//!
//! Control ops for the node's pages: `members` (the snapshot), `lan_status`, `lan_decide`
//! `{id, ok}`, `lan_search`, `lan_link` `{key}`, `lan_hide` `{hidden}`, `public_find` `{item}`, `public_peers`. The LAN port serves Control `view` (the
//! view a follower fetches) natively; every port serves the handshake (`peer_challenge`,
//! `peer_hello`) and, in public mode, the pool's open ops natively (`open_op`).

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::FutureExt;
use serde_json::{json, Map, Value};

use crate::bridge::OWN_OPS_PREFIX;
use crate::client::{DataPlane, Trust};
use crate::discovery::{self, now_s, Discovery, Settings};
use crate::federation::{self, Federation, Policy, Protocol};
use crate::lanmesh::{self, Account, Identity, LanMesh, Model, Timing};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::publicnet::{self, PublicNet};
use crate::relay::{self, RelayDialer, RelayListener, RelayServer};
use crate::server::{Engine, Session};

/// How long a follower waits for the leader's view.
const VIEW_FETCH: Duration = Duration::from_secs(2);
/// How long a bridged question to the node may take.
const ASK_NODE: Duration = Duration::from_secs(20);
/// Pairing with the account server: a device profile, a few round trips and its answer.
const PAIR_NODE: Duration = Duration::from_secs(90);
const NO_ANSWER: &str = "the device could not finish linking. Try again";

#[derive(Default)]
pub struct Membership {
    mesh_key: OnceLock<Option<String>>,
    disc: Mutex<Option<Arc<Discovery>>>,
    lan: Mutex<Option<Arc<LanMesh>>>,
    lan_error: Mutex<Option<String>>,
    /// what the node pushed last: (record, unicast peers)
    last: Mutex<Option<(Value, Value)>>,
    lan_client: OnceLock<Option<Arc<DataPlane>>>,
    /// one `membership` push at a time
    pushing: tokio::sync::Mutex<()>,
    fed: Mutex<Option<Arc<Federation>>>,
    fed_error: Mutex<Option<String>>,
    public: Mutex<Option<Arc<PublicNet>>>,
    relay_server: Mutex<Option<Arc<RelayServer>>>,
    relay_listeners: Mutex<Vec<Arc<RelayListener>>>,
    dialer: OnceLock<Arc<RelayDialer>>,
    /// federated peers this node holds sessions with both ways (its record's `reach`)
    reach: Mutex<Vec<i64>>,
}

/// Ops the node's ports never take from a caller (the node takes them from this process).
pub fn own_op(op: &str) -> bool {
    op.starts_with(OWN_OPS_PREFIX)
}

struct NodeLink {
    engine: Weak<Engine>,
}

impl NodeLink {
    fn ask(
        &self,
        op: &'static str,
        payload: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>> {
        let bridge = self.engine.upgrade().and_then(|e| e.bridge());
        async move {
            let b = bridge.ok_or_else(|| "the node's bridge is not up yet".to_string())?;
            let req = pb::ControlRequest {
                op: op.into(),
                json: payload.to_string(),
            };
            let mut client = b.client();
            let r = tokio::time::timeout(timeout, client.control(b.own(req)))
                .await
                .map_err(|_| format!("{op}: the node did not answer"))?
                .map_err(|e| format!("{op}: {}", e.message()))?
                .into_inner();
            if !r.ok {
                return Err(r.error);
            }
            if r.json.is_empty() {
                return Ok(Value::Null);
            }
            serde_json::from_str(&r.json).map_err(|e| e.to_string())
        }
        .boxed()
    }

    fn membership(&self) -> Option<Arc<Discovery>> {
        self.engine
            .upgrade()
            .and_then(|e| e.membership.disc.lock().unwrap().clone())
    }
}

impl discovery::Link for NodeLink {
    fn fetch_view(&self, host: String, port: u16) -> BoxFuture<'static, Result<Value, String>> {
        let ch = self
            .engine
            .upgrade()
            .map(|e| e.membership.lan_channel(&host, port));
        async move {
            let ch = ch.ok_or("stopping")??;
            let req = pb::ControlRequest {
                op: "view".into(),
                json: String::new(),
            };
            let r =
                tokio::time::timeout(VIEW_FETCH, ClusterMeshServiceClient::new(ch).control(req))
                    .await
                    .map_err(|_| "timed out".to_string())?
                    .map_err(|e| e.message().to_string())?
                    .into_inner();
            if !r.ok {
                return Err(r.error);
            }
            serde_json::from_str(&r.json).map_err(|e| e.to_string())
        }
        .boxed()
    }

    fn changed(&self, snapshot: Value) -> BoxFuture<'static, bool> {
        let ask = self.ask("front_membership", snapshot, Duration::from_secs(5));
        async move {
            match ask.await {
                Ok(_) => true,
                Err(e) => {
                    log::debug!("membership notice: {e}");
                    false
                }
            }
        }
        .boxed()
    }
}

/// The node's answer about a link: `why` is its reason for the owner; anything else goes to the log.
fn answer(r: Result<Value, String>) -> Result<Value, String> {
    match r {
        Ok(v) => match v.get("why").and_then(Value::as_str) {
            Some(why) => Err(why.to_string()),
            None => Ok(v),
        },
        Err(e) => {
            log::warn!("lan: {e}");
            Err(NO_ANSWER.into())
        }
    }
}

impl lanmesh::Hooks for NodeLink {
    fn members(&self) -> i64 {
        self.membership()
            .map_or(1, |d| d.state.lock().unwrap().view_members() as i64)
    }

    fn coordinates(&self, model: Option<&str>) -> bool {
        self.membership()
            .is_some_and(|d| d.state.lock().unwrap().coordinates(model))
    }

    fn account(&self, key: &str) -> BoxFuture<'static, Account> {
        let key = key.to_string();
        async move { crate::mybrahma::account(&key).await }.boxed()
    }

    fn link_token(&self, key: &str) -> BoxFuture<'static, Result<String, String>> {
        let ask = self.ask("front_link_token", json!({"key": key}), ASK_NODE);
        async move {
            let v = answer(ask.await)?;
            let token = v.get("token").and_then(Value::as_str);
            token.map(str::to_string).ok_or_else(|| NO_ANSWER.into())
        }
        .boxed()
    }

    fn pair(&self, token: &str) -> BoxFuture<'static, Result<(), String>> {
        let ask = self.ask("front_pair", json!({"token": token}), PAIR_NODE);
        async move { answer(ask.await).map(|_| ()) }.boxed()
    }

    fn linked(&self) {
        tokio::spawn(crate::mybrahma::linked());
    }

    fn apply_key(
        &self,
        mesh_key: &str,
        coordinated: bool,
    ) -> BoxFuture<'static, Result<(), String>> {
        if let Some(r) = crate::mybrahma::adopt_key(mesh_key, coordinated) {
            return async move { r }.boxed();
        }
        let ask = self.ask(
            "front_adopt_key",
            json!({"mesh_key": mesh_key, "coordinated": coordinated}),
            ASK_NODE,
        );
        async move { ask.await.map(|_| ()) }.boxed()
    }
}

impl federation::Hooks for NodeLink {
    fn admit(
        &self,
        info: Map<String, Value>,
    ) -> BoxFuture<'static, Result<Map<String, Value>, String>> {
        let ask = self.ask("front_admit", json!({"info": info}), ASK_NODE);
        async move {
            ask.await?
                .get("info")
                .and_then(Value::as_object)
                .cloned()
                .ok_or_else(|| "the node admitted no entry".to_string())
        }
        .boxed()
    }

    fn join(&self, info: Map<String, Value>, view: Option<Value>) {
        if let Some(d) = self.membership() {
            d.state.lock().unwrap().admit(info, view, now_s());
            d.tell();
        }
    }

    fn forget(&self, node_id: i64) {
        if let Some(d) = self.membership() {
            d.state.lock().unwrap().forget(node_id);
            d.tell();
        }
    }

    fn view(&self) -> Value {
        self.membership()
            .map_or(json!({}), |d| d.state.lock().unwrap().view.clone())
    }

    fn sessions(&self, sessions: HashMap<[u8; 32], Session>) {
        if let Some(e) = self.engine.upgrade() {
            *e.sessions.lock().unwrap() = sessions;
        }
    }

    fn changed(&self, reach: Vec<i64>, snapshot: Value) {
        let Some(e) = self.engine.upgrade() else {
            return;
        };
        *e.membership.reach.lock().unwrap() = reach.clone();
        if let Some(d) = e.membership.discovery() {
            let mut st = d.state.lock().unwrap();
            if st.info.get("reach") != Some(&json!(reach)) {
                let mut info = st.info.clone();
                info.insert("reach".into(), json!(reach));
                st.set_info(info, now_s());
            }
            st.extra.insert("federation".into(), snapshot);
            drop(st);
            d.tell();
        }
    }
}

fn ipv4(v: Option<&Value>, what: &str) -> Result<Ipv4Addr, String> {
    v.and_then(Value::as_str)
        .ok_or_else(|| format!("{what} missing"))?
        .parse()
        .map_err(|_| format!("{what}: an IPv4 address"))
}

fn port(v: Option<&Value>, what: &str) -> Result<u16, String> {
    v.and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .ok_or_else(|| format!("{what}: a port"))
}

fn strings(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

impl Membership {
    /// The mesh key this process got from its environment (expertd::start).
    pub fn set_mesh_key(&self, key: Option<String>) {
        let _ = self.mesh_key.set(key);
    }

    fn key(&self) -> Option<String> {
        self.mesh_key.get().cloned().flatten()
    }

    /// The mesh key (hosting.rs dials pull sources with it).
    pub fn mesh_key(&self) -> Option<String> {
        self.key()
    }

    /// A channel to a LAN member's port (mesh-CA mTLS), shared by every call to it.
    pub fn lan_channel(&self, host: &str, port: u16) -> Result<tonic::transport::Channel, String> {
        let host = if host.contains(':') {
            format!("[{host}]")
        } else {
            host.to_string()
        };
        self.channel(&format!("{host}:{port}"), &Trust::Lan)
    }

    /// A channel to a member's port (`host:port`) from this process: view fetches, the
    /// hexastore's rows (hexastore.rs).
    pub fn channel(&self, addr: &str, trust: &Trust) -> Result<tonic::transport::Channel, String> {
        self.client()?
            .channel(addr, trust)
            .map_err(|e| e.to_string())
    }

    /// This process's one client to other members, so a member behind a relay costs one circuit
    /// whoever calls it (views, the hexastore's rows, the node's chats: chat/mesh.rs). Made on
    /// the runtime's first call (its QUIC endpoint binds a socket there).
    pub fn client(&self) -> Result<Arc<DataPlane>, String> {
        self.lan_client
            .get_or_init(|| {
                DataPlane::new(self.key().as_deref())
                    .map(Arc::new)
                    .map_err(|e| log::warn!("member channels: {e}"))
                    .ok()
            })
            .clone()
            .ok_or_else(|| "no LAN client".to_string())
    }

    /// Drop the channel to `addr` (the peer went away; one that comes back gets a new one).
    pub fn forget_channel(&self, addr: &str, trust: &Trust) {
        if let Some(Some(dp)) = self.lan_client.get() {
            dp.forget(addr, trust);
        }
    }

    pub fn discovery(&self) -> Option<Arc<Discovery>> {
        self.disc.lock().unwrap().clone()
    }

    pub fn lan(&self) -> Option<Arc<LanMesh>> {
        self.lan.lock().unwrap().clone()
    }

    /// The view, for Control `view` on the LAN port.
    pub fn view(&self) -> Option<Value> {
        self.discovery()
            .map(|d| d.state.lock().unwrap().view.clone())
    }

    /// Stop beaconing (a `leaving` beacon) and the LAN mesh: the node is shutting down.
    pub async fn stop(&self) {
        if let Some(f) = self.fed.lock().unwrap().take() {
            f.stop();
        }
        if let Some(p) = self.public.lock().unwrap().take() {
            p.stop();
        }
        if let Some(r) = self.relay_server.lock().unwrap().take() {
            r.stop();
        }
        for l in self.relay_listeners.lock().unwrap().drain(..) {
            l.stop();
        }
        if let Some(d) = self.dialer.get() {
            d.close();
        }
        let lan = self.lan.lock().unwrap().take();
        if let Some(l) = lan {
            l.stop();
        }
        let d = self.disc.lock().unwrap().take();
        if let Some(d) = d {
            d.stop().await;
        }
    }

    /// Control ops of the membership; None for any other op.
    pub async fn handle(&self, engine: &Arc<Engine>, op: &str, req: &Value) -> Option<Value> {
        Some(match op {
            "membership" => match self.push(engine, req).await {
                Ok(v) => v,
                Err(e) => json!({"ok": false, "error": e}),
            },
            "members" => match self.discovery() {
                Some(d) => {
                    let mut s = d.state.lock().unwrap().snapshot();
                    s["ok"] = json!(true);
                    s["unicast"] = json!(d
                        .unicast()
                        .iter()
                        .map(|i| i.to_string())
                        .collect::<Vec<_>>());
                    s
                }
                None => json!({"ok": false, "error": "membership is not running"}),
            },
            "lan_status" => match self.lan() {
                Some(l) => {
                    let mut s = l.status();
                    s["ok"] = json!(true);
                    s
                }
                None => {
                    json!({"ok": true, "on": false, "error": self.lan_error.lock().unwrap().clone()})
                }
            },
            "lan_decide" => match self.lan() {
                Some(l) => {
                    let id = req.get("id").and_then(Value::as_str).unwrap_or("");
                    let ok = req.get("ok") == Some(&json!(true));
                    let (waiting, there) = l.decide(id, ok);
                    json!({"ok": true, "decided": waiting, "approved_there": there})
                }
                None => json!({"ok": false, "error": "the automatic LAN mesh is off on this node"}),
            },
            "lan_search" | "lan_hide" | "lan_link" => match self.lan() {
                Some(l) => match op {
                    "lan_link" => {
                        match l.link(req.get("key").and_then(Value::as_str).unwrap_or("")) {
                            Ok(()) => json!({"ok": true}),
                            Err(why) => json!({"ok": true, "why": why}),
                        }
                    }
                    "lan_hide" => {
                        l.hide(req.get("hidden") == Some(&json!(true)));
                        json!({"ok": true})
                    }
                    _ => {
                        l.search();
                        json!({"ok": true})
                    }
                },
                None => json!({"ok": false, "error": "the automatic LAN mesh is off on this node"}),
            },
            "public_find" => match self.public() {
                Some(p) => {
                    let item = federation::pystr(req.get("item"));
                    let found: Vec<Value> = p
                        .find_providers(&item)
                        .await
                        .into_iter()
                        .map(|b| {
                            json!({"key": b.get("key"), "node_id": b.get("node_id"),
                                   "addrs": b.get("addrs"),
                                   "relays": b.get("relays").cloned().unwrap_or(json!([]))})
                        })
                        .collect();
                    json!({"ok": true, "providers": found})
                }
                None => json!({"ok": false, "error": "public mode is off on this node"}),
            },
            "public_peers" => match self.public() {
                Some(p) => {
                    let mut v = p.peers();
                    v["ok"] = json!(true);
                    v
                }
                None => json!({"ok": false, "error": "public mode is off on this node"}),
            },
            _ => return None,
        })
    }

    pub fn federation(&self) -> Option<Arc<Federation>> {
        self.fed.lock().unwrap().clone()
    }

    pub fn public(&self) -> Option<Arc<PublicNet>> {
        self.public.lock().unwrap().clone()
    }

    fn dialer(&self) -> Arc<RelayDialer> {
        self.dialer
            .get_or_init(|| Arc::new(RelayDialer::default()))
            .clone()
    }

    /// For control `status` (the node's telemetry): null while off.
    pub fn federation_status(&self) -> Value {
        match self.federation() {
            Some(f) => {
                let s = f.snapshot();
                json!({"key": f.key(), "rejected": s["rejected"], "refusals": s["refusals"],
                       "admitted": s["admitted"], "reach": f.reach()})
            }
            None => match self.fed_error.lock().unwrap().clone() {
                Some(e) => json!({"error": e}),
                None => Value::Null,
            },
        }
    }

    pub fn public_status(&self) -> Value {
        self.public().map_or(Value::Null, |p| p.summary())
    }

    pub fn relay_status(&self) -> Value {
        let server = self.relay_server.lock().unwrap().clone();
        let listeners: Vec<Value> = self
            .relay_listeners
            .lock()
            .unwrap()
            .iter()
            .map(|l| l.summary())
            .collect();
        if server.is_none() && listeners.is_empty() {
            return Value::Null;
        }
        let mut out = server.map_or(json!({}), |s| s.summary());
        out["via"] = json!(listeners);
        out
    }

    /// A Control op the ports serve without the node: the federation handshake and, in public
    /// mode, the pool's open ops. None for any other op. `session` is the key of the caller's live
    /// session, if it has one.
    pub async fn open_op(
        &self,
        op: &str,
        raw: &str,
        src: Option<IpAddr>,
        session: Option<String>,
    ) -> Option<Result<Value, String>> {
        let ip = src.unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
        if federation::OPEN_OPS.contains(&op) {
            let Some(f) = self.federation() else {
                return Some(Err("PermissionError: federation is off on this node".into()));
            };
            if raw.len() > federation::HANDSHAKE_MAX_BYTES {
                return Some(Err(format!("PermissionError: {op}: request too large")));
            }
            if !f.allow(&publicnet::rate_key(ip), session.as_deref()) {
                return Some(Err("PermissionError: rate limited".into()));
            }
            let p: Value = match parse(raw) {
                Ok(p) => p,
                Err(e) => return Some(Err(e)),
            };
            return Some(match op {
                "peer_challenge" => Ok(f.op_peer_challenge()),
                _ => f
                    .op_peer_hello(&p)
                    .await
                    .map_err(|e| format!("RecordError: {e}")),
            });
        }
        if publicnet::OPEN_OPS.contains(&op) {
            let p = self.public()?;
            if raw.len() > publicnet::MAX_REQUEST_BYTES {
                return Some(Err("ValueError: request too large".into()));
            }
            let v: Value = match parse(raw) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            return Some(
                p.handle(op, &v, ip)
                    .await
                    .map_err(|e| format!("PermissionError: {e}")),
            );
        }
        None
    }

    /// Start or update federation, the public pool and the relays from the node's settings.
    async fn federate(
        &self,
        engine: &Arc<Engine>,
        c: &Map<String, Value>,
        link: Arc<NodeLink>,
    ) -> Result<(), String> {
        let policy = Policy::from_json(c)?;
        let public = c.get("public").and_then(Value::as_object);
        let items = strings(public.and_then(|p| p.get("items")));
        let fed = self.federation();
        let fed = match fed {
            Some(f) => {
                f.set_policy(policy.clone());
                f
            }
            None => {
                let path = c
                    .get("identity")
                    .and_then(Value::as_str)
                    .ok_or("federation.identity missing")?;
                let ident = Arc::new(Identity::from_pem_file(std::path::Path::new(path))?);
                let proto = Protocol::of(policy.record.get("protocol"))
                    .ok_or("federation.record has no protocol")?;
                let f = Federation::new(
                    ident.clone(),
                    proto.clone(),
                    policy.clone(),
                    link,
                    self.dialer(),
                )?;
                if let Some(p) = public {
                    let net = PublicNet::new(
                        ident.clone(),
                        proto,
                        publicnet::Settings::from_json(p),
                        policy.record.clone(),
                        items.clone(),
                        self.dialer(),
                    );
                    net.start();
                    *self.public.lock().unwrap() = Some(net);
                }
                if let Some(r) = c.get("relay").and_then(Value::as_object) {
                    self.start_relays(&ident, r).await;
                }
                *self.fed.lock().unwrap() = Some(f.clone());
                f.start();
                f
            }
        };
        if let (Some(net), Some(p)) = (self.public(), public) {
            net.set_settings(publicnet::Settings::from_json(p));
            net.update(policy.record.clone(), items);
        }
        let mut ops: HashSet<String> = federation::OPEN_OPS.iter().map(|s| s.to_string()).collect();
        if self.public().is_some() {
            ops.extend(publicnet::OPEN_OPS.iter().map(|s| s.to_string()));
        }
        ops.extend(strings(c.get("open_ops")));
        let ident = c.get("identity").and_then(Value::as_str).unwrap_or("");
        let seeding = &engine.seeding;
        seeding.configure(engine, std::path::Path::new(ident), c.get("seeding"))?;
        if seeding.get().is_some() {
            ops.extend(crate::seeding::OPEN_OPS.iter().map(|s| s.to_string()));
        }
        *engine.open_ops.write().unwrap() = ops;
        drop(fed);
        Ok(())
    }

    /// The relay this node runs for others (`port`, `bind`) and its registrations at relays
    /// (`via`), which turn circuits into connections to its own federation port (`local`).
    async fn start_relays(&self, ident: &Arc<Identity>, r: &Map<String, Value>) {
        if let Some(port) = r.get("port").and_then(Value::as_u64).filter(|p| *p > 0) {
            let host = r.get("bind").and_then(Value::as_str).unwrap_or("0.0.0.0");
            let bind = format!("{}:{port}", bracket(host));
            match bind.parse::<SocketAddr>() {
                Ok(a) => match RelayServer::start(ident.clone(), a, relay::Limits::default()).await
                {
                    Ok(s) => {
                        log::info!("relay: listening on {}", s.addr);
                        *self.relay_server.lock().unwrap() = Some(s);
                    }
                    Err(e) => log::warn!("relay: cannot listen on {bind}: {e}"),
                },
                Err(e) => log::warn!("relay: {bind}: {e}"),
            }
        }
        let local = r.get("local").and_then(Value::as_str).unwrap_or("");
        for spec in strings(r.get("via")) {
            let l = RelayListener::start(
                ident.clone(),
                &spec,
                local,
                Duration::from_secs(30),
                16,
                8.0,
            );
            self.relay_listeners.lock().unwrap().push(l);
        }
    }

    async fn push(&self, engine: &Arc<Engine>, req: &Value) -> Result<Value, String> {
        let _one = self.pushing.lock().await;
        let info = req
            .get("info")
            .and_then(Value::as_object)
            .cloned()
            .ok_or("info missing")?;
        let unicast = strings(req.get("unicast"));
        let link = Arc::new(NodeLink {
            engine: Arc::downgrade(engine),
        });
        let disc = self.discovery();
        let disc = match disc {
            Some(d) => d,
            None => {
                let c = req
                    .get("config")
                    .and_then(Value::as_object)
                    .ok_or("config missing")?;
                let node_id =
                    discovery::node_id(info.get("node_id")).ok_or("info.node_id missing")?;
                let interval_s = c.get("interval_s").and_then(Value::as_f64).unwrap_or(0.5);
                let miss_limit = c.get("miss_limit").and_then(Value::as_u64).unwrap_or(3) as u32;
                let s = Settings {
                    node_id,
                    group: ipv4(c.get("group"), "group")?,
                    port: port(c.get("port"), "port")?,
                    interface: ipv4(c.get("interface"), "interface")?,
                    interval_s,
                    miss_limit,
                    suspect_s: c
                        .get("suspect_s")
                        .and_then(Value::as_f64)
                        .map_or(2.0 * interval_s * miss_limit as f64, |s| s.max(0.0)),
                    key: self.key().map(String::into_bytes),
                    insecure: c.get("insecure") == Some(&json!(true)),
                };
                let d = Discovery::start(s, info.clone(), unicast.clone(), link.clone())
                    .await
                    .map_err(|e| format!("discovery: {e}"))?;
                *self.disc.lock().unwrap() = Some(d.clone());
                *self.last.lock().unwrap() = Some((json!(info), json!(unicast)));
                d
            }
        };
        let (old_info, old_unicast) = self.last.lock().unwrap().clone().unwrap_or_default();
        if old_info != json!(info) {
            let mut i = info.clone();
            i.insert("reach".into(), json!(*self.reach.lock().unwrap()));
            disc.state.lock().unwrap().set_info(i, now_s());
        }
        if old_unicast != json!(unicast) {
            disc.set_unicast(&unicast).await;
            if let Some(l) = self.lan() {
                l.set_peers(&unicast);
            }
        }
        *self.last.lock().unwrap() = Some((json!(info), json!(unicast)));
        disc.tell();
        let fed = match req.get("federation").and_then(Value::as_object) {
            Some(c) if self.fed_error.lock().unwrap().is_none() => {
                match self.federate(engine, c, link.clone()).await {
                    Ok(()) => json!("on"),
                    Err(e) if self.federation().is_none() => {
                        log::warn!("federation: off ({e})");
                        *self.fed_error.lock().unwrap() = Some(e.clone());
                        json!(e)
                    }
                    Err(e) => json!(e),
                }
            }
            Some(_) => json!(self.fed_error.lock().unwrap().clone()),
            None => json!("off"),
        };
        let lan = match req.get("lan").and_then(Value::as_object) {
            Some(c) if self.lan().is_none() && self.lan_error.lock().unwrap().is_none() => {
                match self.start_lan(c, &unicast, link).await {
                    Ok(l) => {
                        *self.lan.lock().unwrap() = Some(l);
                        json!("on")
                    }
                    Err(e) => {
                        log::warn!(
                            "lan: automatic LAN mesh off ({e}); join by hand: brahma join <key>"
                        );
                        *self.lan_error.lock().unwrap() = Some(e.clone());
                        json!(e)
                    }
                }
            }
            Some(_) => match (self.lan(), self.lan_error.lock().unwrap().clone()) {
                (Some(_), _) => json!("on"),
                (None, e) => json!(e),
            },
            None => json!("off"),
        };
        Ok(json!({"ok": true, "lan": lan, "federation": fed,
                  "peers": disc.state.lock().unwrap().peers.len()}))
    }

    async fn start_lan(
        &self,
        c: &Map<String, Value>,
        peers: &[String],
        link: Arc<NodeLink>,
    ) -> Result<Arc<LanMesh>, String> {
        let mesh_key = self.key().ok_or("no mesh key")?;
        let path = c
            .get("identity")
            .and_then(Value::as_str)
            .ok_or("identity missing")?;
        let ident = Identity::from_pem_file(std::path::Path::new(path))?;
        let host = c
            .get("host")
            .and_then(Value::as_str)
            .ok_or("host missing")?
            .to_string();
        let bind_host: IpAddr = c
            .get("bind_host")
            .and_then(Value::as_str)
            .unwrap_or(&host)
            .parse()
            .map_err(|_| "bind_host: an IP address".to_string())?;
        let cfg = lanmesh::Config {
            ident,
            mesh_key,
            interface: ipv4(c.get("interface"), "interface")?,
            host,
            bind_host,
            name: lanmesh::clean_name(c.get("name"), "a Brahma node"),
            model: Model::clean(c.get("model")),
            group: ipv4(c.get("group"), "group")?,
            hello_port: port(c.get("hello_port"), "hello_port").unwrap_or(lanmesh::HELLO_PORT),
            pair_port: port(c.get("pair_port"), "pair_port").unwrap_or(lanmesh::PAIR_PORT),
            peers: peers.to_vec(),
            hidden: c.get("hidden") == Some(&json!(true)),
            timing: Timing::default(),
        };
        LanMesh::start(cfg, link).await.map_err(|e| e.to_string())
    }
}

fn parse(raw: &str) -> Result<Value, String> {
    if raw.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw).map_err(|e| format!("ValueError: {e}"))
}

fn bracket(host: &str) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    }
}
