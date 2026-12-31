// SPDX-License-Identifier: AGPL-3.0-only
//! The node's control channel to brahma-expertd: loopback TCP, one JSON object per line each way,
//! the same on every platform. Any local process can open a connection to a loopback port, so
//! each one must first prove it holds the secret the node gave this process on its stdin (never
//! argv, which other users can read): on accept expertd sends `{"challenge": <32 random bytes,
//! hex>}`, the client answers `{"auth": HMAC-SHA256(secret, CLIENT_LABEL || challenge)}`, and
//! expertd replies `{"ok": true}` or `{"ok": false, "error": "auth"}` and closes. No request is
//! read before that, the secret itself never crosses the socket, a client gets AUTH_DEADLINE to
//! answer and at most PENDING_AUTH unauthenticated connections are open at once. Placement
//! policy stays in Python; the node plans its expert precision with precision.rs (in process,
//! brahma._native.plan_precision) before it pushes `set`. This channel says which expert files to
//! serve and how, and carries the node's requests to the coordinator (coordinator.rs). Membership (LAN,
//! federation, the public network, relays) is membership.rs.
//!
//! Requests (`{"op": ...}`) and replies (`{"ok": true, ...}` or `{"ok": false, "error": ...}`):
//!
//! * `hello` -> version, pid, threads, listen addresses, capabilities
//! * `set` `{"experts": [{"id", "path", "precision", "digest"?, "kernel"?, "swiglu_limit"?, "in_place"?}], "warm_mb"?}` ->
//!   the full hosted set: new or changed entries are loaded, missing ones dropped. Reply lists
//!   `hosted` and `errors`. `swiglu_limit` is the expert's model's SwiGLU clamp (DeepSeek-V4).
//!   `warm_mb`: read that much of the `in_place` files into memory after, in the order given
//! * `host` / `drop` -> add or remove some entries
//!   `set` may carry `"model"`: the node's model id (FetchExpert of another model goes to the node)
//! * `devices` `{port, bind, home, node_id, browser_dir, version, https?}` -> start the devices
//!   hub (devices/mod.rs) once; its stats. `status` carries the same stats under `devices`.
//! * `bridge` `{"addr": "127.0.0.1:port"}` -> where the node's loopback bridge listens
//!   (bridge.rs): calls this process does not serve natively go there
//! * `status` -> counters and pool state (`hosting_gen`: the hosted set's generation; `store`;
//!   `gateway`: LAN members' calls forwarded to far peers, gateway.rs)
//! * `telemetry_push` `{"report", "trusted"}`: the node's report and the members it trusts;
//!   `telemetry` `{"view": "full" | "peer" | "untrusted"}` -> `{"telemetry"}` (telemetry.rs)
//! * `hosting` (the node's hosting settings, and on the first push its hosted set), `hosted` ->
//!   `{hosted, gen}`, `unhost` `{experts, delete}`: the hosted set this process owns (hosting.rs,
//!   which also serves the hosting ops for the coordinator and peers); the hosting ops themselves
//!   (`host_experts`, ...) for the node's own orders
//! * `coordinator` `{node_id, path, lease_ttl_s, hold_s}`: start the routing registry, lease
//!   keeping and the move protocol (coordinator.rs) on a coordinator node; `coordinator_stop`;
//!   `coord_view`, `coord_assign`, `coord_move`, `coord_retire`, `coord_cas`, `coord_call`,
//!   `coord_snapshot`, `coord_telemetry` (a plasticity tick), `coord_reports` (the members' fresh
//!   reports): what the node's placement asks of it
//! * `member_call` `{node, call, payload, timeout_s}` -> `{result}`: a Control op on another
//!   member, dialled on the route the node gives for it (coordinator/nodelink.rs); the node's
//!   speech and generation services ask members this way
//! * `chat_models`, `generate`: the node's models and one reply on them (chat/ops.rs)
//! * `chat_start`, `chat_events`, `chat_cancel`, `chat_load`: chat placement (chatplace.rs), for
//!   the node's own callers, which `--chat-placement off` does not stop (it is about LAN
//!   members' chats); the reply is the op's answer with `"ok": true`
//! * `receipts` `{identity, node_id, dir, arch, period_s, publish, mesh_key}`: start the signed
//!   work log (receipts.rs); `receipts_work` `{work, verified, flush?}`: what the token loop
//!   counted since its last push (`flush`: sign it now, at stop); `receipts_mirror` `{peers}`:
//!   one pass over the members' logs the node mirrors -> `{mirrors}`; `receipts_operator`
//!   `{reputation?}`: the /operator page's data
//! * `store`, `store_write`, `store_scan`, `store_counts`, `delete_rows`: the node's slice of the
//!   sharded hexastore and the mesh's view of it (hexastore.rs)
//! * `shutdown`
//! * `mybrahma` `{action, ...}`: the Mybrahma agent (mybrahma/mod.rs): `start` it for the node's
//!   home, then `heartbeat`, `speed_test`, `remove` (unpair or evict a device) and `wake`

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hmac::{Hmac, Mac};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::Sha256;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use crate::bridge::Bridge;
use crate::chat::knowledge;
use crate::server::Engine;
use crate::store::{open_expert_with_kernel, ExpertWeights, Precision};

#[derive(Deserialize, Clone, Debug)]
pub struct HostEntry {
    pub id: String,
    pub path: PathBuf,
    #[serde(default = "fp32")]
    pub precision: String,
    #[serde(default)]
    pub digest: Option<String>,
    /// The kernel file for a ggml precision (`brahma quantize`), when it is not beside `path`.
    #[serde(default)]
    pub kernel: Option<PathBuf>,
    /// The expert's model's SwiGLU clamp (arch.json `swiglu_limit`, DeepSeek-V4; 0: none).
    #[serde(default)]
    pub swiglu_limit: f32,
    /// The hosted set is over the node's expert RAM: an expert stored in blocks runs from its mapped
    /// file, which the system can page out, not from a faster copy. Read when the expert is opened.
    #[serde(default)]
    pub in_place: bool,
}

fn fp32() -> String {
    "fp32".into()
}

/// What the binary tells `hello` about itself.
#[derive(Clone, Default)]
pub struct Info {
    pub listen: String,
    pub quic: Option<String>,
    pub federation: Option<String>,
    pub security: String,
}

pub fn status(engine: &Engine) -> Value {
    let c = &engine.counters;
    let p = &engine.pool.stats;
    let hosted = engine.hosted.read().unwrap();
    let resident: usize = hosted.values().map(|e| e.resident_bytes()).sum();
    json!({
        "ok": true,
        "hosted": hosted.len(),
        "resident_mb": (resident as f64 / 1048576.0 * 10.0).round() / 10.0,
        "batches": c.batches.load(Ordering::Relaxed),
        "items": c.items.load(Ordering::Relaxed),
        "served": c.served.load(Ordering::Relaxed),
        "not_hosted": c.not_hosted.load(Ordering::Relaxed),
        "overloaded": c.overloaded.load(Ordering::Relaxed),
        "refused": c.refused.load(Ordering::Relaxed),
        "fetches": c.fetches.load(Ordering::Relaxed),
        "bridged": c.bridged.load(Ordering::Relaxed),
        "threads": engine.pool.threads,
        "threads_alive": p.alive.load(Ordering::Relaxed),
        "panics": p.panics.load(Ordering::Relaxed),
        "busy": p.busy.load(Ordering::Relaxed),
        "queued_rows": p.queued_rows.load(Ordering::Relaxed),
        "queue_rows": engine.pool.queue_rows,
        "jobs": p.jobs.load(Ordering::Relaxed),
        "rows": p.rows.load(Ordering::Relaxed),
        "busy_s": p.busy_ns.load(Ordering::Relaxed) as f64 / 1e9,
        "uptime_s": engine.started.elapsed().as_secs_f64(),
        "compute": engine.compute.name(),
        "federation": engine.membership.federation_status(),
        "public": engine.membership.public_status(),
        "relay": engine.membership.relay_status(),
        "chat_placement": engine.chats.stats(),
        // chat/knowledge.rs: counts only (no facts, no text: those never leave this machine)
        "knowledge": engine
            .node_chats()
            .and_then(|c| c.knowledge())
            .map_or_else(|| json!({"on": false}), |k| k.telemetry()),
        // a reply or a read-ahead runs or waits here (the node holds background work for it)
        "chatting": engine
            .node_chats()
            .is_some_and(|c| knowledge::Host::busy(&*c)),
        // the tasks offered to trusted members (null: none), for the node's report
        "generate": engine.generate().map_or(Value::Null, |s| s.telemetry()),
        "gateway": engine.gateway.summary(),
        "seeding": engine.seeding.status(),
        "devices": engine.devices.status(),
        "store": engine.hexastore().map(|h| h.status()),
        "hosting_gen": engine.hosting.gen(),
    })
}

type Loaded = (
    Vec<(String, Arc<crate::store::ExpertWeights>)>,
    HashMap<String, String>,
);

/// How many experts are opened before they are put to use: the first of the order given serve chats
/// while the rest still load.
const LOAD_BATCH: usize = 256;

/// The longest one batch waits for running chats, so a node that is never quiet still loads.
const GIVE_WAY: Duration = Duration::from_secs(10);

/// The longest reading experts into memory waits for the chats to open: a member may have none.
const OPEN_WAIT: Duration = Duration::from_secs(120);

/// The longest that reading waits for running chats, in all: a node that is never quiet still gets it.
const CHAT_WAIT: Duration = Duration::from_secs(60);

/// Opens `entries`, on one thread per core: quantizing a large expert at load takes seconds, and a
/// host's set is thousands of them. While `chatting`, it waits: a person watches that reply, and the
/// experts it needs meanwhile are read from the model's files.
fn load(entries: &[HostEntry], chatting: &(dyn Fn() -> bool + Sync)) -> Loaded {
    let until = Instant::now() + GIVE_WAY;
    let open = |e: &HostEntry| {
        Precision::parse(&e.precision).and_then(|p| {
            open_expert_with_kernel(
                &e.id,
                &e.path,
                p,
                e.digest.as_deref(),
                e.kernel.as_deref(),
                e.in_place,
            )
            .map(|mut w| {
                w.kernel = e.kernel.clone();
                w.swiglu_limit = e.swiglu_limit;
                w
            })
        })
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(entries.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<_> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        while chatting() && Instant::now() < until {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(e) = entries.get(i) else { break };
                        // a panic while opening one expert is that expert's error, not a lost batch
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| open(e)))
                            .unwrap_or_else(|_| {
                                Err(crate::store::StoreError(format!(
                                    "{}: loading panicked",
                                    e.id
                                )))
                            });
                        mine.push((i, r));
                    }
                    mine
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().expect("load workers catch each entry's panic"))
            .collect()
    });
    let mut ok = Vec::new();
    let mut errors = HashMap::new();
    for (i, r) in results {
        let id = entries[i].id.clone();
        match r {
            Ok(w) => ok.push((id, Arc::new(w))),
            Err(err) => {
                errors.insert(id, err.to_string());
            }
        }
    }
    (ok, errors)
}

/// Whether `e` asks for something other than the hosted copy `w`: another file, digest,
/// precision, kernel file or SwiGLU clamp.
fn needs_load(w: &ExpertWeights, e: &HostEntry) -> bool {
    w.path != e.path
        || w.kernel != e.kernel
        || w.swiglu_limit != e.swiglu_limit
        || Precision::parse(&e.precision)
            .map(|p| p != w.precision)
            .unwrap_or(true)
        || e.digest.as_deref().is_some_and(|d| d != w.digest)
}

async fn host(engine: &Arc<Engine>, entries: Vec<HostEntry>, replace: bool) -> Value {
    // a request that arrives during a load waits for it, then loads only what is still missing
    let _one_load = engine.loading.lock().await;
    // skip entries already hosted from the same file at the same precision
    let todo: Vec<HostEntry> = {
        let h = engine.hosted.read().unwrap();
        entries
            .iter()
            .filter(|e| h.get(&e.id).map_or(true, |w| needs_load(w, e)))
            .cloned()
            .collect()
    };
    let wanted: HashSet<String> = entries.iter().map(|e| e.id.clone()).collect();
    let mut errors = HashMap::new();
    for batch in todo.chunks(LOAD_BATCH) {
        let (batch, chats) = (batch.to_vec(), engine.node_chats());
        let (loaded, failed) = tokio::task::spawn_blocking(move || {
            load(&batch, &|| {
                chats.as_ref().is_some_and(|c| knowledge::Host::busy(&**c))
            })
        })
        .await
        .unwrap_or_default();
        engine.hosted.write().unwrap().extend(loaded);
        errors.extend(failed);
    }
    let mut h = engine.hosted.write().unwrap();
    if replace {
        h.retain(|id, _| wanted.contains(id) && !errors.contains_key(id));
    }
    let mut ids: Vec<&String> = h.keys().collect();
    ids.sort();
    json!({"ok": true, "hosted": ids, "errors": errors})
}

/// Reads `files` into the system's file cache, in order, up to `budget` bytes. Experts that run in
/// place are only mapped when they are opened: without this the first replies wait for the disk at
/// every expert. The budget keeps the last files from pushing the first ones out again. One file at
/// a time on one thread; a later call takes over from an earlier one. It starts once `chats_open`:
/// opening the model reads the same disk, and on a slow one it would wait for all of these files.
/// It pauses while `chatting`, for the same reason, but for no longer than `CHAT_WAIT` in all.
fn warm_files(
    files: Vec<PathBuf>,
    budget: u64,
    chats_open: impl Fn() -> bool + Send + 'static,
    chatting: impl Fn() -> bool + Send + 'static,
) {
    static CALL: AtomicU64 = AtomicU64::new(0);
    let call = CALL.fetch_add(1, Ordering::Relaxed) + 1;
    if files.is_empty() || budget == 0 {
        return;
    }
    let read = move || {
        let go_on = || CALL.load(Ordering::Relaxed) == call;
        wait_open(chats_open, OPEN_WAIT, go_on);
        let until = Instant::now() + CHAT_WAIT;
        let n = read_files(&files, budget, || {
            while go_on() && chatting() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(20));
            }
            go_on()
        });
        log::info!("read {} MB of experts into memory", n >> 20);
    };
    if let Err(e) = std::thread::Builder::new().name("warm".into()).spawn(read) {
        log::warn!("the experts are read as chats need them: {e}");
    }
}

/// Returns once the chats are `open`, after `most`, or when `go_on` says no.
fn wait_open(open: impl Fn() -> bool, most: Duration, go_on: impl Fn() -> bool) {
    let until = Instant::now() + most;
    while go_on() && !open() && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Reads whole files until `budget` bytes are read or `go_on` says no. -> the bytes read.
fn read_files(files: &[PathBuf], budget: u64, go_on: impl Fn() -> bool) -> u64 {
    let (mut buf, mut done) = (vec![0u8; 1 << 20], 0u64);
    for f in files {
        if done >= budget || !go_on() {
            break;
        }
        let Ok(mut f) = std::fs::File::open(f) else {
            continue;
        };
        while let Ok(n @ 1..) = std::io::Read::read(&mut f, &mut buf) {
            done += n as u64;
            if !go_on() {
                break; // a newer set is being read: not two threads on the same big file
            }
        }
    }
    done
}

/// The longest a member call may take.
const MEMBER_CALL_MAX: Duration = Duration::from_secs(1200);

/// `member_call`: a Control op on another member, on the node's route to it.
async fn member_call(engine: &Engine, req: &Value) -> Value {
    let (Some(node), Some(op)) = (
        req.get("node").and_then(Value::as_i64),
        req.get("call")
            .and_then(Value::as_str)
            .filter(|o| !o.is_empty()),
    ) else {
        return json!({"ok": false, "error": "member_call needs node and call"});
    };
    let secs = req.get("timeout_s").and_then(Value::as_f64).unwrap_or(30.0);
    if secs.is_nan() || secs <= 0.0 {
        return json!({"ok": false, "error": "member_call: timeout_s must be positive"});
    }
    let timeout = Duration::from_secs_f64(secs.min(MEMBER_CALL_MAX.as_secs_f64()));
    let payload = req.get("payload").cloned().unwrap_or(json!({}));
    match crate::coordinator::nodelink::call_member(engine, node, op, &payload, timeout).await {
        Ok(v) => json!({"ok": true, "result": v}),
        Err(e) => json!({"ok": false, "error": e}),
    }
}

async fn handle(engine: &Arc<Engine>, info: &Info, req: Value) -> (Value, bool) {
    let op = req
        .get("op")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let entries = || -> Result<Vec<HostEntry>, String> {
        serde_json::from_value(req.get("experts").cloned().unwrap_or(json!([])))
            .map_err(|e| e.to_string())
    };
    if let Some(v) = engine.membership.handle(engine, &op, &req).await {
        return (v, false);
    }
    if crate::chatplace::OPS.contains(&op.as_str()) {
        let raw = req.to_string();
        // the node's own layer and multiplexed chats (chat/ops.rs start_orchestrated)
        let orchestrated = if op == "chat_start" {
            crate::chat::ops::start_orchestrated(engine, &req)
        } else {
            None
        };
        let out = match match orchestrated {
            Some(r) => r,
            None => crate::chatplace::serve(engine, &op, &raw, true).await,
        } {
            Ok(Value::Object(mut v)) => {
                v.insert("ok".into(), json!(true));
                Value::Object(v)
            }
            Ok(v) => json!({"ok": true, "result": v}),
            Err(e) => json!({"ok": false, "error": e}),
        };
        return (out, false);
    }
    if let Some(v) = crate::chat::ops::handle(engine, &op, &req).await {
        return (v, false);
    }
    if let Some(v) = crate::receipts::handle(engine, &op, &req).await {
        return (v, false);
    }
    if let Some(v) = crate::hexastore::handle(engine, &op, &req).await {
        return (v, false);
    }
    if let Some(v) = crate::telemetry::handle(engine, &op, &req) {
        return (v, false);
    }
    if op == "senses" {
        return (crate::senses::speech::control(engine, &req), false);
    }
    if op == "member_call" {
        return (member_call(engine, &req).await, false);
    }
    if op == "coordinator" {
        return (crate::coordinator::start_from(engine, &req), false);
    }
    if op == "mybrahma" {
        return (crate::mybrahma::control(engine, &req).await, false);
    }
    if op == "coordinator_stop" {
        if let Some(c) = engine.coord.lock().unwrap().take() {
            c.stop();
        }
        return (json!({"ok": true}), false);
    }
    if let Some(v) = engine.hosting.control(&op, &req) {
        return (v, false);
    }
    if crate::hosting::OPS.contains(&op.as_str()) {
        // the node's own orders (it hosts its whole model when no coordinator runs it)
        let out = match crate::hosting::serve(engine, &op, &req.to_string(), None).await {
            Ok(Value::Object(mut m)) => {
                m.insert("ok".into(), json!(true));
                Value::Object(m)
            }
            Ok(v) => json!({"ok": true, "result": v}),
            Err(e) => json!({"ok": false, "error": e}),
        };
        return (out, false);
    }
    if op.starts_with("coord_") {
        let out = match engine.coordinator() {
            Some(c) => c.handle(&op, &req).await,
            None => Some(json!({"ok": false, "error": "the coordinator is not running here"})),
        };
        if let Some(v) = out {
            return (v, false);
        }
    }
    let out = match op.as_str() {
        "hello" => json!({
            "ok": true, "server": "brahma-expertd", "version": crate::VERSION, "pid": std::process::id(),
            "threads": engine.pool.threads, "listen": info.listen, "quic": info.quic,
            "federation": info.federation, "security": info.security,
            "caps": if info.quic.is_some() { json!(["h2", "quic"]) } else { json!(["h2"]) },
            "precisions": ["fp32", "fp16", "bf16", "int8", "q8_0", "q6_k", "q5_k", "q4_k", "mxfp4"], "compute": engine.compute.name(),
        }),
        "set" | "host" => match entries() {
            Ok(e) => {
                if let Some(m) = req.get("model") {
                    *engine.model.write().unwrap() = m.as_str().map(str::to_string);
                }
                let warm = req.get("warm_mb").and_then(Value::as_f64).unwrap_or(0.0);
                let files: Vec<PathBuf> = (e.iter().filter(|e| e.in_place))
                    .map(|e| e.path.clone())
                    .collect();
                let r = host(engine, e, op == "set").await;
                let (open, busy) = (engine.clone(), engine.clone());
                warm_files(
                    files,
                    (warm.max(0.0) * 1048576.0) as u64,
                    move || open.node_chats().is_some_and(|c| c.is_open()),
                    move || (busy.node_chats()).is_some_and(|c| knowledge::Host::busy(&*c)),
                );
                r
            }
            Err(e) => json!({"ok": false, "error": e}),
        },
        "drop" => {
            let ids: Vec<String> =
                serde_json::from_value(req.get("experts").cloned().unwrap_or(json!([])))
                    .unwrap_or_default();
            let mut h = engine.hosted.write().unwrap();
            for id in &ids {
                h.remove(id);
            }
            json!({"ok": true, "hosted": h.len()})
        }
        "devices" => crate::devices::control(engine, &req).await,
        "bridge" => {
            let addr = req.get("addr").and_then(|v| v.as_str()).unwrap_or("");
            let made = match (&engine.bridge_token, addr.parse::<SocketAddr>()) {
                (Some(t), Ok(a)) => Bridge::new(a, t),
                (None, _) => Err("no control secret, so no bridge token".into()),
                (_, Err(e)) => Err(format!("bridge address {addr:?}: {e}")),
            };
            match made {
                Ok(b) => {
                    *engine.bridge.write().unwrap() = Some(b);
                    json!({"ok": true})
                }
                Err(e) => json!({"ok": false, "error": e}),
            }
        }
        "dashboard" => crate::dashfront::control(engine, &req).await,
        "dashboard_listening" => crate::dashfront::listening(engine, &req).await,
        "in_use" => crate::dashfront::in_use(engine).await,
        "dashboard_stop" => {
            if let Some(mut d) = engine.dashboard.lock().await.take() {
                d.front.key.withdraw();
                let agents = d.agents.clone();
                let _ = tokio::task::spawn_blocking(move || agents.stop()).await;
                if let Some(t) = d.team.take() {
                    t.stop().await;
                }
            }
            json!({"ok": true})
        }
        "compat" => crate::chatapi::compat::control(engine, &req).await,
        "compat_status" => crate::chatapi::compat::status(engine).await,
        // Settings > What Brahma learns from your chats: on or off now, forget everything
        "knowledge" => {
            let (engine, req) = (engine.clone(), req.clone());
            let turn = move || {
                let Some(chats) = engine.node_chats() else {
                    return json!({"ok": false, "error": "this node runs no chats"});
                };
                if let Some(on) = req.get("on").and_then(Value::as_bool) {
                    let forget = req.get("forget").and_then(Value::as_bool).unwrap_or(false);
                    chats.turn_knowledge(on, forget);
                }
                json!({"ok": true, "on": chats.knowledge().is_some(), "error": chats.knowledge_error()})
            };
            tokio::task::spawn_blocking(turn)
                .await
                .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()}))
        }
        "team" => crate::teamfront::control(engine, &req).await,
        "team_stop" => {
            if let Some(d) = engine.dashboard.lock().await.as_mut() {
                if let Some(t) = d.team.take() {
                    t.stop().await;
                }
            }
            json!({"ok": true})
        }
        "status" => status(engine),
        "shutdown" => return (json!({"ok": true}), true),
        other => json!({"ok": false, "error": format!("unknown op {other:?}")}),
    };
    (out, false)
}

/// What the HMAC of a client's answer covers before the challenge.
pub const CLIENT_LABEL: &[u8] = b"brahma-expertd control v1 client";
/// The shortest secret expertd takes (bytes).
pub const MIN_SECRET: usize = 16;
/// How long a new connection has to authenticate.
pub const AUTH_DEADLINE: Duration = Duration::from_secs(5);
/// Connections open at once that have not authenticated yet; more are closed at once.
pub const PENDING_AUTH: usize = 16;
/// The longest line read before authentication (the answer is about 80 bytes).
const AUTH_LINE: u64 = 512;

/// The control channel's address and the secret every connection must prove.
#[derive(Clone)]
pub struct Control {
    pub addr: SocketAddr,
    pub secret: Vec<u8>,
}

/// `HMAC-SHA256(secret, CLIENT_LABEL || challenge)`: what a client sends for `challenge`.
pub fn answer(secret: &[u8], challenge: &[u8]) -> Vec<u8> {
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(secret).expect("HMAC takes any key");
    m.update(CLIENT_LABEL);
    m.update(challenge);
    m.finalize().into_bytes().to_vec()
}

fn answer_ok(secret: &[u8], challenge: &[u8], got: &str) -> bool {
    let Ok(got) = hex::decode(got) else {
        return false;
    };
    let mut m = <Hmac<Sha256> as Mac>::new_from_slice(secret).expect("HMAC takes any key");
    m.update(CLIENT_LABEL);
    m.update(challenge);
    m.verify_slice(&got).is_ok() // constant time
}

/// Bind the control listener. Only a loopback address is taken: the channel is for the parent
/// node on this machine. On Windows the port is bound for exclusive use, so no other process can
/// bind it too and take connections meant for this one.
pub fn bind(addr: SocketAddr) -> std::io::Result<TcpListener> {
    if !addr.ip().is_loopback() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("the control address must be loopback, not {addr}"),
        ));
    }
    let sock = if addr.is_ipv4() {
        tokio::net::TcpSocket::new_v4()?
    } else {
        tokio::net::TcpSocket::new_v6()?
    };
    #[cfg(windows)]
    exclusive(&sock)?;
    sock.bind(addr)?;
    sock.listen(64)
}

#[cfg(windows)]
fn exclusive(sock: &tokio::net::TcpSocket) -> std::io::Result<()> {
    use std::os::windows::io::AsRawSocket;
    use windows_sys::Win32::Networking::WinSock::{
        setsockopt, SOCKET, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
    };
    let on: i32 = 1;
    // SAFETY: a live socket handle, and a pointer to an i32 of the length given
    let r = unsafe {
        setsockopt(
            sock.as_raw_socket() as SOCKET,
            SOL_SOCKET,
            SO_EXCLUSIVEADDRUSE,
            &on as *const i32 as *const u8,
            std::mem::size_of::<i32>() as i32,
        )
    };
    if r == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

async fn read_line_limited<R: AsyncRead + Unpin>(r: &mut BufReader<R>, max: u64) -> Option<String> {
    use tokio::io::AsyncReadExt;
    let mut line = String::new();
    let mut lim = r.take(max);
    match lim.read_line(&mut line).await {
        Ok(n) if n > 0 && line.ends_with('\n') => Some(line),
        _ => None,
    }
}

/// The challenge-response on a new connection. -> the stream's halves once the client proved
/// the secret, or None (the connection is closed).
async fn authenticate(
    stream: TcpStream,
    secret: &[u8],
) -> Option<(
    BufReader<tokio::net::tcp::OwnedReadHalf>,
    tokio::net::tcp::OwnedWriteHalf,
)> {
    let challenge: [u8; 32] = rand::random();
    let (r, mut w) = stream.into_split();
    let mut r = BufReader::new(r);
    let hello = format!("{}\n", json!({"challenge": hex::encode(challenge)}));
    w.write_all(hello.as_bytes()).await.ok()?;
    let line = read_line_limited(&mut r, AUTH_LINE).await;
    let ok = line
        .as_deref()
        .and_then(|l| serde_json::from_str::<Value>(l).ok())
        .and_then(|v| {
            v.get("auth")
                .and_then(|a| a.as_str())
                .map(|a| answer_ok(secret, &challenge, a))
        })
        .unwrap_or(false);
    if !ok {
        let _ = w.write_all(b"{\"ok\": false, \"error\": \"auth\"}\n").await;
        return None;
    }
    w.write_all(b"{\"ok\": true}\n").await.ok()?;
    Some((r, w))
}

/// Serve the control channel until a `shutdown` op (returns then).
pub async fn serve(listener: TcpListener, secret: Vec<u8>, engine: Arc<Engine>, info: Info) {
    let secret: Arc<[u8]> = secret.into();
    let pending = Arc::new(tokio::sync::Semaphore::new(PENDING_AUTH));
    let (stop_tx, mut stop_rx) = tokio::sync::watch::channel(false);
    loop {
        tokio::select! {
            _ = stop_rx.changed() => return,
            acc = listener.accept() => {
                let Ok((stream, peer)) = acc else { continue };
                let Ok(permit) = pending.clone().try_acquire_owned() else {
                    log::warn!("control: too many unauthenticated connections; closed one from {peer}");
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let (engine, info, stop_tx, secret) = (engine.clone(), info.clone(), stop_tx.clone(), secret.clone());
                tokio::spawn(async move {
                    let authed = tokio::time::timeout(AUTH_DEADLINE, authenticate(stream, &secret)).await;
                    drop(permit);
                    let Ok(Some((r, mut w))) = authed else {
                        log::warn!("control: refused a connection from {peer} that did not prove the secret");
                        return;
                    };
                    let mut lines = r.lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        let (out, stop) = match serde_json::from_str::<Value>(&line) {
                            Ok(req) => handle(&engine, &info, req).await,
                            Err(e) => (json!({"ok": false, "error": format!("bad json: {e}")}), false),
                        };
                        let mut s = out.to_string();
                        s.push('\n');
                        if w.write_all(s.as_bytes()).await.is_err() {
                            break;
                        }
                        if stop {
                            let _ = stop_tx.send(true);
                            break;
                        }
                    }
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{open_expert, write_expert};
    use half::f16;
    use std::path::Path;

    fn entry(p: &Path, precision: &str) -> HostEntry {
        HostEntry {
            id: "L0.E1".into(),
            path: p.to_path_buf(),
            precision: precision.into(),
            digest: None,
            kernel: None,
            swiglu_limit: 0.0,
            in_place: false,
        }
    }

    #[test]
    fn experts_are_read_ahead_only_once_the_chats_are_open() {
        // on a slow disk the read-ahead held up the model's own load: 42 s to the first chat, not 13
        let start = Instant::now();
        let after = |ms| move || start.elapsed() >= Duration::from_millis(ms);
        wait_open(after(300), OPEN_WAIT, || true);
        assert!(start.elapsed() >= Duration::from_millis(300));
        // a member with no chats, and a load replaced by a later one, don't wait for good
        let t = Instant::now();
        wait_open(|| false, Duration::from_millis(200), || true);
        wait_open(|| false, OPEN_WAIT, || false);
        assert!(t.elapsed() < Duration::from_secs(10));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_set_sent_during_a_load_waits_for_it_and_loads_nothing_twice() {
        // the node gives up on a slow load and asks again on a new connection: the second set
        // must not open a second copy of every expert beside the first (round 13: OOM at 2x)
        let dir = tempfile::tempdir().unwrap();
        let entries: Vec<HostEntry> = (0..64)
            .map(|i| {
                let p = dir.path().join(format!("L0.E{i}.safetensors"));
                crate::store::tests::relu2_sample(&p);
                HostEntry {
                    id: format!("L0.E{i}"),
                    ..entry(&p, "fp16")
                }
            })
            .collect();
        let engine = Engine::new(
            crate::pool::Pool::new(1, 4),
            Arc::new(crate::compute::Reference),
            None,
        );
        let (a, b) = (engine.clone(), engine.clone());
        let (ea, eb) = (entries.clone(), entries.clone());
        let first = tokio::spawn(async move { host(&a, ea, true).await });
        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        let second = tokio::spawn(async move { host(&b, eb, true).await });
        first.await.unwrap();
        let after_first: Vec<usize> = {
            let h = engine.hosted.read().unwrap();
            entries
                .iter()
                .map(|e| Arc::as_ptr(&h[&e.id]) as usize)
                .collect()
        };
        second.await.unwrap();
        let h = engine.hosted.read().unwrap();
        assert_eq!(h.len(), 64);
        let after_second: Vec<usize> = entries
            .iter()
            .map(|e| Arc::as_ptr(&h[&e.id]) as usize)
            .collect();
        assert_eq!(
            after_first, after_second,
            "the second set reloaded experts the first had loaded"
        );
    }

    #[test]
    fn loading_waits_for_the_chat_that_runs() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        crate::store::tests::relu2_sample(&p);
        let e = [entry(&p, "fp16")];
        let end = Instant::now() + Duration::from_millis(200);
        let (ok, errors) = load(&e, &|| Instant::now() < end);
        assert!(Instant::now() >= end, "opened while a reply ran");
        assert_eq!((ok.len(), errors.len()), (1, 0));
    }

    #[test]
    fn files_are_read_in_order_up_to_the_budget() {
        let dir = tempfile::tempdir().unwrap();
        let mut files = vec![dir.path().join("missing")];
        for i in 0..4 {
            files.push(dir.path().join(i.to_string()));
            std::fs::write(&files[i + 1], [0u8; 100]).unwrap();
        }
        assert_eq!(read_files(&files, 150, || true), 200, "whole files");
        assert_eq!(read_files(&files, 1 << 20, || true), 400);
        assert_eq!(read_files(&files, 1 << 20, || false), 0);
        // stopped inside a file, not at its end
        std::fs::write(&files[1], vec![0u8; 3 << 20]).unwrap();
        let asked = std::cell::Cell::new(0);
        let go_on = || asked.replace(asked.get() + 1) < 1;
        assert_eq!(read_files(&files[1..], 1 << 30, go_on), 1 << 20);
    }

    #[test]
    fn a_relu2_expert_is_served_and_reloaded_at_its_requested_precision() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("L0.E1.safetensors");
        crate::store::tests::relu2_sample(&p);
        let w = open_expert("L0.E1", &p, Precision::Fp16, None).unwrap();
        assert_eq!(w.precision, Precision::Fp16);
        assert!(matches!(w.weights, crate::store::Weights::Kernel(_)));
        assert!(!needs_load(&w, &entry(&p, "fp16")));
        assert!(needs_load(&w, &entry(&p, "fp32")));
        assert!(needs_load(&w, &entry(&dir.path().join("other"), "fp16")));
        assert!(needs_load(
            &w,
            &HostEntry {
                digest: Some("sha256:00".into()),
                ..entry(&p, "fp16")
            }
        ));
        // a later set that names a kernel file the hosted copy was not loaded from reloads it
        assert!(needs_load(
            &w,
            &HostEntry {
                kernel: Some(dir.path().join("L0.E1.q4_k.kernel")),
                ..entry(&p, "fp16")
            }
        ));
        // and one that names another SwiGLU clamp
        assert!(needs_load(
            &w,
            &HostEntry {
                swiglu_limit: 10.0,
                ..entry(&p, "fp16")
            }
        ));
        // a version 1 expert still reloads when its precision changes
        let q = dir.path().join("L0.E2.safetensors");
        let gu: Vec<f16> = (0..16).map(|i| f16::from_f32(i as f32 * 0.25)).collect();
        let down: Vec<f16> = (0..8).map(|i| f16::from_f32(-(i as f32))).collect();
        write_expert(&q, 4, 2, &gu, &down).unwrap();
        let v1 = open_expert("L0.E2", &q, Precision::Fp16, None).unwrap();
        assert!(!needs_load(&v1, &entry(&q, "fp16")));
        assert!(needs_load(&v1, &entry(&q, "fp32")));
    }
}
