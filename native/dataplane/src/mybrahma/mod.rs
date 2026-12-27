// SPDX-License-Identifier: AGPL-3.0-only
//! Mybrahma in the node process: the agent's loop (agent.rs), the ops the node's LAN members and
//! its own LAN mesh ask of it, and mesh admission by certificate (cert.rs).
//!
//! The Python node starts the agent once over the control channel, then reaches it through the
//! same op (control.rs, op `mybrahma`, field `action`):
//!
//! * `start` `{home, app_version, profile}`: run the agent for BRAHMA_HOME `home` (again: a new
//!   version or profile). `profile` is profile.collect without benchmarks; heartbeats send its
//!   changed fields, with the disk's free space read again each time.
//! * `heartbeat` `{profile?}` -> `{reply}`: one heartbeat now (the dashboard's device list).
//! * `speed_test` -> `{speed}`.
//! * `remove` `{target, mode: "unpair" | "evict"}` -> `{reply}`: unpair or evict a device of the
//!   account; an eviction's new mesh key goes to the LAN members at once.
//! * `wake` `{directory?}`: heartbeat soon (a rename, a contribution switch, an activation), or
//!   fetch the directory for the globe.
//!
//! A refusal is `{"ok": false, "error": <code>, "message": <plain words>}`. The CLI runs the same
//! actions without a node: `brahma-expertd mybrahma HOME` with the request on stdin prints the
//! answer, and `mesh_key_replaced` when a key landed in config.json (the CLI then asks the running
//! node to restart onto it).
//!
//! Served here instead of by the Python node:
//!
//! * Control `mybrahma_mesh_key` (a LAN member hands over a sealed mesh key after an eviction) and
//!   `mybrahma_nudge` (a LAN member unpaired a device: heartbeat now), on the LAN port only;
//! * the LAN mesh's account check (lanmesh::Hooks::account), the device list after a
//!   link (lanmesh::Hooks::linked) and a LAN join's new key (lanmesh::Hooks::apply_key);
//! * mesh admission of federated peers (`admit`, before the node's own policy): the public-pool
//!   decision, certificate status, `work`, `mb_status`, `mb_tier` and `mb_own` in the member entry.
//!
//! A new key in config.json restarts the node: this process asks it over the bridge,
//! `front_restart` `{reason}`.

pub mod agent;
pub mod api;
pub mod cert;
pub mod seal;
pub mod store;

use std::collections::HashSet;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, Weak};
use std::time::Duration;

use futures::future::BoxFuture;
use futures::FutureExt as _;
use serde_json::{json, Map, Value};

use self::agent::{Agent, AgentError, Clock, Link};
use crate::canon::truthy;
use crate::lanmesh::Account;
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::Engine;

/// How long a LAN member may take to answer a mesh-key handover or a nudge.
const LAN_SEND: Duration = Duration::from_secs(5);
/// How long a LAN handshake waits for the account check (it may ask the mothership).
const SAME_ACCOUNT: Duration = Duration::from_secs(20);

static AGENT: Mutex<Option<(Arc<Agent>, tokio::task::JoinHandle<()>)>> = Mutex::new(None);

/// The node's agent, once the node started it.
pub fn agent() -> Option<Arc<Agent>> {
    AGENT.lock().unwrap().as_ref().map(|(a, _)| a.clone())
}

fn system_clock() -> Clock {
    Arc::new(crate::auth::now)
}

fn failed(e: AgentError) -> Value {
    json!({"ok": false, "error": e.code, "message": e.message})
}

/// The node's half of the agent: its counters, its LAN members, its restart.
struct EngineLink {
    engine: Weak<Engine>,
}

impl Link for EngineLink {
    fn expert_calls(&self) -> Option<u64> {
        self.engine
            .upgrade()
            .map(|e| e.counters.served.load(Ordering::Relaxed))
    }

    fn lan_send(&self, op: &'static str, payload: Value) -> BoxFuture<'static, usize> {
        let Some(e) = self.engine.upgrade() else {
            return async { 0 }.boxed();
        };
        let m = &e.membership;
        let me = m
            .discovery()
            .and_then(|d| crate::discovery::node_id(d.state.lock().unwrap().info.get("node_id")));
        let far: HashSet<i64> = m
            .federation()
            .map(|f| f.admitted().into_keys().collect())
            .unwrap_or_default();
        // the view lists far peers other LAN nodes federate with: not those
        let view = m.view().unwrap_or_default();
        let mut calls = Vec::new();
        for (k, mem) in view
            .get("members")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let Ok(nid) = k.parse::<i64>() else {
                continue;
            };
            let board = mem.get("board").and_then(Value::as_i64);
            if Some(nid) == me
                || board == Some(crate::federation::INTERNET_BOARD)
                || far.contains(&nid)
            {
                continue;
            }
            let host = mem.get("host").and_then(Value::as_str).unwrap_or_default();
            let port = mem.get("port").and_then(Value::as_u64).unwrap_or(0) as u16;
            let ch = match m.lan_channel(host, port) {
                Ok(ch) => ch,
                Err(err) => {
                    log::info!("mybrahma: {op} to node {nid} failed: {err}");
                    continue;
                }
            };
            let req = pb::ControlRequest {
                op: op.into(),
                json: payload.to_string(),
            };
            calls.push(async move {
                let r =
                    tokio::time::timeout(LAN_SEND, ClusterMeshServiceClient::new(ch).control(req))
                        .await;
                match r {
                    Ok(Ok(r)) if r.get_ref().ok => 1,
                    Ok(Ok(r)) => {
                        log::info!("mybrahma: {op} to node {nid} failed: {}", r.get_ref().error);
                        0
                    }
                    Ok(Err(s)) => {
                        log::info!("mybrahma: {op} to node {nid} failed: {}", s.message());
                        0
                    }
                    Err(_) => {
                        log::info!("mybrahma: {op} to node {nid} timed out");
                        0
                    }
                }
            });
        }
        async move { futures::future::join_all(calls).await.into_iter().sum() }.boxed()
    }

    fn restart(&self, reason: &str) {
        let Some(b) = self.engine.upgrade().and_then(|e| e.bridge()) else {
            log::warn!("mybrahma: the LAN mesh key changed; restart this node to use it");
            return;
        };
        let req = pb::ControlRequest {
            op: "front_restart".into(),
            json: json!({"reason": reason}).to_string(),
        };
        tokio::spawn(async move {
            let mut c = b.client();
            match tokio::time::timeout(Duration::from_secs(10), c.control(b.own(req))).await {
                Ok(Ok(r)) if r.get_ref().ok => {}
                Ok(Ok(r)) => {
                    log::warn!("mybrahma: the node did not restart: {}", r.get_ref().error)
                }
                Ok(Err(s)) => log::warn!("mybrahma: the node did not restart: {}", s.message()),
                Err(_) => log::warn!("mybrahma: the node did not answer the restart"),
            }
        });
    }
}

/// The CLI's half: no LAN, no counters; a replaced key is reported back to the CLI.
#[derive(Default)]
struct CliLink {
    replaced: Mutex<Option<String>>,
}

impl Link for CliLink {
    fn expert_calls(&self) -> Option<u64> {
        None
    }

    fn lan_send(&self, _op: &'static str, _payload: Value) -> BoxFuture<'static, usize> {
        async { 0 }.boxed()
    }

    fn restart(&self, reason: &str) {
        *self.replaced.lock().unwrap() = Some(reason.into());
    }
}

/// An action on an agent (the control op and the CLI share it).
async fn act(a: &Agent, req: &Value) -> Value {
    let action = req.get("action").and_then(Value::as_str).unwrap_or("");
    match action {
        "heartbeat" => {
            let profile = req.get("profile").and_then(Value::as_object).cloned();
            match a.heartbeat(profile).await {
                Ok(r) => json!({"ok": true, "reply": r}),
                Err(e) => failed(e),
            }
        }
        "speed_test" => match a.speed_test().await {
            Ok(s) => json!({"ok": true, "speed": s}),
            Err(e) => failed(e),
        },
        "remove" => {
            let target = req.get("target").and_then(Value::as_str).unwrap_or("");
            let evict = match req.get("mode").and_then(Value::as_str) {
                Some("evict") => true,
                Some("unpair") => false,
                _ => {
                    return failed(AgentError {
                        code: "invalid_request".into(),
                        message: "mode is \"unpair\" or \"evict\"".into(),
                    })
                }
            };
            match a.remove(target, evict).await {
                Ok(r) => json!({"ok": true, "reply": r}),
                Err(e) => failed(e),
            }
        }
        "wake" => {
            if truthy(req.get("directory")) {
                a.want_directory();
            } else {
                a.wake();
            }
            json!({"ok": true})
        }
        other => json!({"ok": false, "error": "invalid_request",
                        "message": format!("unknown mybrahma action {other:?}")}),
    }
}

/// Control op `mybrahma` (control.rs).
pub async fn control(engine: &Arc<Engine>, req: &Value) -> Value {
    if req.get("action").and_then(Value::as_str) == Some("start") {
        let Some(home) = req.get("home").and_then(Value::as_str) else {
            return json!({"ok": false, "error": "invalid_request", "message": "start needs home"});
        };
        let a = match agent().filter(|a| a.home == Path::new(home)) {
            Some(a) => a,
            None => {
                let link = Arc::new(EngineLink {
                    engine: Arc::downgrade(engine),
                });
                let made = Agent::new(
                    Path::new(home),
                    Arc::new(api::Http::new()),
                    system_clock(),
                    link,
                );
                let a = match made {
                    Ok(a) => Arc::new(a),
                    Err(e) => return json!({"ok": false, "error": "invalid_request", "message": e}),
                };
                let task = tokio::spawn(a.clone().run());
                if let Some((_, old)) = AGENT.lock().unwrap().replace((a.clone(), task)) {
                    old.abort();
                }
                a
            }
        };
        a.configure(
            req.get("app_version").and_then(Value::as_str),
            req.get("profile").and_then(Value::as_object).cloned(),
        );
        a.wake.notify_one();
        return json!({"ok": true, "public_key": a.ident.key});
    }
    match agent() {
        Some(a) => act(&a, req).await,
        None => {
            json!({"ok": false, "error": "not_started", "message": "Mybrahma is off on this node"})
        }
    }
}

/// Control `mybrahma_mesh_key` and `mybrahma_nudge` from a LAN member; None for other ops.
pub fn lan_op(op: &str, payload: &str) -> Option<Result<Value, String>> {
    match op {
        "mybrahma_mesh_key" => Some(match agent() {
            Some(a) => {
                let p: Value = serde_json::from_str(payload).unwrap_or_default();
                Ok(a.receive_lan(&p))
            }
            None => Err("PermissionError: Mybrahma is off on this node".into()),
        }),
        "mybrahma_nudge" => {
            if let Some(a) = agent() {
                a.wake();
            }
            Some(Ok(json!({"ok": true})))
        }
        _ => None,
    }
}

/// The LAN mesh's account check: is `key` one of this node's account's devices, and can this node
/// add one to it?
pub async fn account(key: &str) -> Account {
    match agent() {
        Some(a) => Account {
            same: tokio::time::timeout(SAME_ACCOUNT, a.same_account(key))
                .await
                .unwrap_or(false),
            activated: a.can_vouch(),
        },
        None => Account::default(),
    }
}

/// A device paired with this node's token: a heartbeat's reply is the new device list.
pub async fn linked() {
    if let Some(a) = agent() {
        if let Err(e) = a.heartbeat(None).await {
            log::info!("lan: the device list is not refreshed yet: {e}");
            a.wake(); // the loop tries again
        }
    }
}

/// A LAN join's new mesh key: saved (config.json) and the node restarted onto it. None when
/// Mybrahma is off on this node: the node saves the key itself (`front_adopt_key`).
pub fn adopt_key(mesh_key: &str, coordinated: bool) -> Option<Result<(), String>> {
    agent().map(|a| a.adopt_key(mesh_key, coordinated))
}

/// Mesh admission for a federated peer whose handshake verified (federation.rs, before the
/// node's own policy): the public-pool decision and the certificate table (cert.rs). A peer is
/// public when its record says so, the owner marked its key public (`public_peers`), or this node
/// is in public mode and the key is not trusted. Refuses a public peer whose certificate is
/// revoked.
pub fn admit(
    info: &mut Map<String, Value>,
    trusted: &HashSet<String>,
    public_peers: &HashSet<String>,
    public_mode: bool,
) -> Result<(), String> {
    let now = crate::auth::now();
    admit_with(
        agent().as_deref(),
        info,
        trusted,
        public_peers,
        public_mode,
        now,
    )
}

fn admit_with(
    a: Option<&Agent>,
    info: &mut Map<String, Value>,
    trusted: &HashSet<String>,
    public_peers: &HashSet<String>,
    public_mode: bool,
    now: f64,
) -> Result<(), String> {
    let key = info
        .get("key")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let is_trusted = trusted.contains(&key);
    // a record that leaves `public` out cannot opt out
    let public =
        truthy(info.get("public")) || public_peers.contains(&key) || (public_mode && !is_trusted);
    let path = if public && !is_trusted {
        cert::Path::Public
    } else {
        cert::Path::Allowlist
    };
    let revoked = a.and_then(Agent::revoked);
    let (status, claims) = cert::peer_status(info, revoked.as_ref(), now);
    let d = cert::decide(path, status);
    if !d.admit {
        return Err("peer's Mybrahma certificate is revoked".into());
    }
    let own = a.and_then(|a| {
        a.store
            .state()
            .get("account")
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    let acct = claims
        .as_ref()
        .and_then(|c| c.get("acct"))
        .and_then(Value::as_str);
    let mb_own = status == cert::Status::Certified && own.is_some() && acct == own.as_deref();
    info.insert("public".into(), public.into());
    info.insert("work".into(), json!(d.work));
    info.insert("mb_status".into(), status.name().into());
    info.insert(
        "mb_tier".into(),
        claims
            .as_ref()
            .and_then(|c| c.get("tier"))
            .cloned()
            .unwrap_or(Value::Null),
    );
    info.insert("mb_own".into(), mb_own.into());
    if d.flag == Some("revoked") {
        log::warn!(
            "allowlisted peer {} has a revoked Mybrahma certificate; it stays allowlisted \
             (remove it with brahma peer remove {key})",
            key.get(..16).unwrap_or(&key)
        );
    }
    Ok(())
}

/// `brahma-expertd mybrahma HOME`: one action for the CLI, the request on stdin, the answer on
/// stdout. Returns the exit code.
pub fn cli(args: &[String]) -> i32 {
    let Some(home) = args.first() else {
        eprintln!("usage: brahma-expertd mybrahma HOME   (a JSON request on stdin)");
        return 2;
    };
    let mut raw = String::new();
    let _ = std::io::Read::read_to_string(&mut std::io::stdin(), &mut raw);
    let req: Value = serde_json::from_str(&raw).unwrap_or_default();
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("brahma-expertd mybrahma: {e}");
            return 1;
        }
    };
    let out = rt.block_on(async {
        let link = Arc::new(CliLink::default());
        let a = match Agent::new(
            Path::new(home),
            Arc::new(api::Http::new()),
            system_clock(),
            link.clone(),
        ) {
            Ok(a) => a,
            Err(e) => return json!({"ok": false, "error": "not_activated", "message": e}),
        };
        a.configure(req.get("app_version").and_then(Value::as_str), None);
        let mut out = act(&a, &req).await;
        if let Some(r) = link.replaced.lock().unwrap().take() {
            out["mesh_key_replaced"] = r.into();
        }
        out
    });
    println!("{out}");
    0
}

#[cfg(test)]
mod tests;
