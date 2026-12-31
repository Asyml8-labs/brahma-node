// SPDX-License-Identifier: AGPL-3.0-only
//! Chats placed on a less busy node of the owner's own LAN (roadmap 5b, second part).
//!
//! The chat page talks to one node. With several chats open, that node would read every prompt
//! and step every reply while the owner's other machines only served experts, so a chat that
//! arrives while this node is busy runs on the least busy LAN member instead, and its events
//! stream back as if it ran here: `place` returns one `ChatHandle` either way.
//!
//! * who: only LAN members (they hold the mesh key, so they are the owner's machines) whose
//!   beacons this node verified itself at the address the view gives (`candidates_in`, the rule
//!   of privacy.first_hand), not public, running this node's model; never a federated peer, and
//!   never with `--chat-placement off`.
//! * when: only when this node already runs a chat, and only to a member at least MOVE_MARGIN
//!   chats less busy that serves the same model (an extra model: a member whose `chat_load` lists
//!   it). A chat whose prompt this node's prefix cache mostly holds (an earlier turn, a
//!   read-ahead) stays here (`ChatService::cached_share`).
//! * how: `chat_start` on the member runs the chat and keeps its events, `chat_events` returns
//!   them (waiting up to EVENTS_WAIT_S for new ones), `chat_cancel` stops it. If the member cannot
//!   be reached before the chat starts there, or refuses it (it already runs MAX_RUNNING chats for
//!   others), the chat runs here.
//!
//! The prompt goes to the member, as it does to the token node of any chat; the member applies
//! its own privacy rules to the experts (same mesh, same trust view). The four ops are answered
//! here, not by the Python node: on the LAN port for other members, on the control channel for
//! the Python node's own callers. The federation port refuses them (they are LAN-only).
//! * always: a model shared by computers of which this one can't hold the dense layers
//!   (brahma/meshswitch.py) has its chats run on the biggest that does (`Biggest`). Such a computer
//!   takes no chats from others.
//!
//! What a member sends back is a peer's data: strings lose the characters HTML gives meaning to
//! (`plain`), except model text, which the pages escape.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use tokio::sync::{mpsc, watch};
use tonic::transport::Channel;

use crate::chat::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};
use crate::discovery::{clean_model_id, Peer};
use crate::pb;
use crate::pb::cluster_mesh_service_client::ClusterMeshServiceClient;
use crate::server::Engine;

/// A member must be at least this many chats less busy to take a chat.
pub const MOVE_MARGIN: usize = 2;
/// How long members get to say how busy they are; their answers are reused this long.
pub const LOAD_TIMEOUT: Duration = Duration::from_millis(400);
/// How long a member gets to start a chat before it runs here.
pub const START_TIMEOUT: Duration = Duration::from_secs(5);
/// A prompt this node's prefix cache holds this much of stays here.
pub const CACHED_SHARE: f64 = 0.5;
/// `chat_events` waits this long for a new event before answering (the default `wait_s`)...
pub const EVENTS_WAIT_S: f64 = 1.0;
/// ... and never longer than this, whatever the caller asks.
pub const EVENTS_WAIT_MAX_S: f64 = 10.0;
/// Events per `chat_events` answer.
pub const EVENTS_MAX: usize = 512;
/// A finished remote chat is kept this long for its last `chat_events`.
pub const KEEP: Duration = Duration::from_secs(120);
/// Remote chats run here at once; past it `chat_start` is refused (the caller runs it).
pub const MAX_RUNNING: usize = 8;
/// Remote chats held, running or finished; the oldest finished go first.
pub const MAX_KEPT: usize = 64;
/// What the chat page shows of a per-token expert call: the rest (activations, rows) stays here.
pub const CALL_KEYS: [&str; 7] = ["layer", "expert", "host", "board", "enc", "ms", "device"];
/// The Control ops of chat placement (LAN-only).
pub const OPS: [&str; 4] = ["chat_start", "chat_events", "chat_cancel", "chat_load"];
/// The privacy modes a request may name (privacy.MODES).
const MODES: [&str; 2] = ["private", "mesh"];
/// A placed chat's `chat_events` call may take its wait plus this.
const EVENTS_SLACK: Duration = Duration::from_secs(10);

/// A peer's JSON for a page to show: strings and keys lose the characters HTML gives meaning to,
/// except string values under the keys in `keep` (model text, which pages escape).
pub fn plain(v: &Value, keep: &[&str]) -> Value {
    fn strip(s: &str) -> String {
        s.chars().filter(|c| !"<>&\"'`".contains(*c)).collect()
    }
    match v {
        Value::String(s) => Value::String(strip(s)),
        Value::Array(a) => Value::Array(a.iter().map(|x| plain(x, keep)).collect()),
        Value::Object(o) => Value::Object(
            o.iter()
                .map(|(k, x)| {
                    let x = match x {
                        Value::String(_) if keep.contains(&k.as_str()) => x.clone(),
                        _ => plain(x, keep),
                    };
                    (strip(k), x)
                })
                .collect(),
        ),
        _ => v.clone(),
    }
}

/// What `chat_start` carries for `r`: the keywords `ChatRequest::from_json` reads back. A chat
/// with images is never handed on (`choose`), so its images are not among them.
pub fn request_json(r: &ChatRequest) -> Value {
    let mut o = Map::new();
    if let Some(m) = &r.messages {
        o.insert("messages".into(), Value::Array(m.clone()));
    }
    if !r.prompt.is_empty() {
        o.insert("prompt".into(), json!(r.prompt));
    }
    if let Some(n) = r.max_new {
        o.insert("max_new".into(), json!(n));
    }
    for (k, v) in [
        ("temperature", r.temperature),
        ("top_p", r.top_p),
        ("repetition_penalty", r.repetition_penalty),
    ] {
        if let Some(v) = v {
            o.insert(k.into(), json!(v));
        }
    }
    if let Some(k) = r.top_k {
        o.insert("top_k".into(), json!(k));
    }
    o.insert("seed".into(), json!(r.seed));
    if let Some(m) = &r.model {
        o.insert("model".into(), json!(m));
    }
    if !r.stop.is_empty() {
        o.insert("stop".into(), json!(r.stop));
    }
    if let Some(t) = &r.tools {
        o.insert("tools".into(), t.clone());
    }
    o.insert("resume".into(), json!(r.resume));
    o.insert("privacy_mode".into(), json!(r.privacy_mode));
    o.insert("cache_scope".into(), json!(r.cache_scope));
    o.insert("probe".into(), json!(r.probe));
    o.insert("lens".into(), json!(r.lens));
    o.insert("fallback".into(), json!(r.fallback));
    o.insert("token_ids".into(), json!(r.token_ids));
    // facts stay on the machine the chat was typed on: the member does not read it for them
    o.insert("knowledge".into(), json!(false));
    o.insert("facts".into(), json!(r.facts));
    Value::Object(o)
}

/// The return dict a reply's last event carries: its own keys beside "type", or a "result"
/// object when the event nests it.
fn result_of(ev: &Value) -> Value {
    if let Some(r) = ev.get("result").filter(|r| r.is_object()) {
        return r.clone();
    }
    let mut o = ev.as_object().cloned().unwrap_or_default();
    o.remove("type");
    Value::Object(o)
}

/// Python's truthiness of a JSON value (a view entry's "key" or "public").
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(_) => true,
    }
}

fn addr_of(m: &Map<String, Value>) -> (String, String) {
    let s = |k: &str| match m.get(k) {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "null".into(),
    };
    (s("host"), s("port"))
}

/// A LAN member that may take this node's chats, and where its LAN port is.
#[derive(Clone, Debug, PartialEq)]
pub struct Member {
    pub id: i64,
    pub host: String,
    pub port: u16,
}

/// The members of `view_members` (a view's "members" object) that may take this node's chats:
/// not this node, keyless (a keyed entry is a federated peer), not public, running `model_id`
/// (this node's model), and heard first-hand: with federation on, a view can carry another
/// site's claims, so a member counts only while this node hears its own mesh-key-signed beacons
/// (a LAN peer, no lease) from the address the view gives; with federation off the view itself
/// comes from this LAN's signed beacons (privacy.first_hand).
pub fn candidates_in(
    view_members: &Value,
    peers: &BTreeMap<i64, Peer>,
    me: i64,
    model_id: &Value,
    federation: bool,
) -> Vec<Member> {
    let Some(ms) = view_members.as_object() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (k, m) in ms {
        let (Ok(id), Some(m)) = (k.parse::<i64>(), m.as_object()) else {
            continue;
        };
        if id == me || truthy(m.get("key")) || truthy(m.get("public")) {
            continue;
        }
        if &clean_model_id(m.get("model_id")) != model_id {
            continue; // another model (multimodel.py)
        }
        if federation {
            let heard = peers
                .get(&id)
                .is_some_and(|p| p.expires.is_none() && addr_of(&p.info) == addr_of(m));
            if !heard {
                continue;
            }
        }
        let host = m.get("host").and_then(Value::as_str).unwrap_or("");
        let port = m
            .get("port")
            .and_then(Value::as_u64)
            .and_then(|p| u16::try_from(p).ok());
        if let (false, Some(port)) = (host.is_empty(), port) {
            out.push(Member {
                id,
                host: host.to_string(),
                port,
            });
        }
    }
    out
}

/// One Control call to a member's LAN port.
async fn call(ch: &Channel, op: &str, payload: &Value, timeout: Duration) -> Result<Value, String> {
    let req = pb::ControlRequest {
        op: op.into(),
        json: payload.to_string(),
    };
    let r = tokio::time::timeout(
        timeout,
        ClusterMeshServiceClient::new(ch.clone()).control(req),
    )
    .await
    .map_err(|_| format!("{op}: no answer in {:.1}s", timeout.as_secs_f64()))?
    .map_err(|e| format!("{op}: {}", e.message()))?
    .into_inner();
    if !r.ok {
        return Err(format!("{op} failed: {}", r.error));
    }
    if r.json.is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(&r.json).map_err(|e| format!("{op}: {e}"))
}

// -- chats this node runs for other members ---------------------------------------------------------

/// One chat run here for another member.
struct Remote {
    events: Vec<Value>,
    done_at: Option<Instant>,
    result: Value,
    error: Value,
    cancel: Arc<AtomicBool>,
    /// bumped on every new event and at the end: `chat_events` waits on it
    wake: watch::Sender<()>,
}

/// Chats this node runs for another LAN member (`chat_start` / `chat_events` / `chat_cancel`).
#[derive(Default)]
pub struct RemoteChats {
    chats: Mutex<HashMap<String, Remote>>,
    started: AtomicU64,
    finished: AtomicU64,
    cancelled: AtomicU64,
}

/// Finished chats older than KEEP go; past MAX_KEPT the oldest finished go too, so a new one has
/// room. A running chat is never dropped.
fn sweep(chats: &mut HashMap<String, Remote>, now: Instant) {
    chats.retain(|_, c| c.done_at.map_or(true, |d| now.duration_since(d) <= KEEP));
    if chats.len() >= MAX_KEPT {
        let mut done: Vec<(Instant, String)> = chats
            .iter()
            .filter_map(|(k, c)| c.done_at.map(|d| (d, k.clone())))
            .collect();
        done.sort();
        for (_, k) in done.into_iter().take(chats.len() + 1 - MAX_KEPT) {
            chats.remove(&k);
        }
    }
}

fn running_in(chats: &HashMap<String, Remote>) -> usize {
    chats.values().filter(|c| c.done_at.is_none()).count()
}

/// A per-token event as kept for the member: its expert calls only with what the page shows.
fn kept(mut ev: Value) -> Value {
    if let Some(Value::Array(calls)) = ev.get_mut("calls") {
        *calls = calls
            .iter()
            .filter_map(Value::as_object)
            .map(|c| {
                Value::Object(
                    CALL_KEYS
                        .iter()
                        .filter_map(|k| c.get(*k).map(|v| (k.to_string(), v.clone())))
                        .collect(),
                )
            })
            .collect();
    }
    ev
}

fn id_of(p: &Value) -> String {
    match p.get("id") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(v) => v.to_string(),
    }
}

impl RemoteChats {
    pub fn running(&self) -> usize {
        running_in(&self.chats.lock().unwrap())
    }

    /// `chat_start`: run `p` (a ChatRequest's JSON) here and keep its events. -> {id, node}
    pub fn start(self: &Arc<Self>, svc: &dyn ChatService, p: &Value) -> Result<Value, String> {
        {
            let mut chats = self.chats.lock().unwrap();
            sweep(&mut chats, Instant::now());
            if running_in(&chats) >= MAX_RUNNING {
                return Err(format!(
                    "PermissionError: node {} already runs {MAX_RUNNING} chats for other members",
                    svc.node_id()
                ));
            }
        }
        if let Some(m) = p.get("privacy_mode").filter(|m| !m.is_null()) {
            // a typo never means "mesh": refused before any work
            let s = m.as_str().unwrap_or("").trim().to_lowercase();
            if !s.is_empty() && !MODES.contains(&s.as_str()) {
                return Err(format!(
                    "ValueError: privacy_mode must be one of {}, not {m}",
                    MODES.join(", ")
                ));
            }
        }
        let req = ChatRequest::from_json(p).map_err(|e| format!("ValueError: {e}"))?;
        let mut h = svc.start(req).map_err(|e| match e {
            ChatError::Bad(s) => format!("ValueError: {s}"),
            ChatError::NoModel(s) => format!("KeyError: {s}"),
            ChatError::Busy(s) => format!("RuntimeError: {s}"),
        })?;
        let cid = hex::encode(rand::random::<[u8; 16]>());
        let (wake, _) = watch::channel(());
        let cancel = h.cancel.clone();
        {
            let mut chats = self.chats.lock().unwrap();
            if running_in(&chats) >= MAX_RUNNING {
                // another start won the last slot meanwhile
                cancel.store(true, Ordering::Relaxed);
                return Err(format!(
                    "PermissionError: node {} already runs {MAX_RUNNING} chats for other members",
                    svc.node_id()
                ));
            }
            chats.insert(
                cid.clone(),
                Remote {
                    events: Vec::new(),
                    done_at: None,
                    result: Value::Null,
                    error: Value::Null,
                    cancel: cancel.clone(),
                    wake,
                },
            );
        }
        self.started.fetch_add(1, Ordering::Relaxed);
        let me = self.clone();
        let id = cid.clone();
        tokio::spawn(async move {
            let mut end: Result<Value, String> = Err("the reply ended without a result".into());
            while let Some(ev) = h.events.recv().await {
                match ev.get("type").and_then(Value::as_str) {
                    Some("result") => {
                        end = Ok(result_of(&ev));
                        break;
                    }
                    Some("error") => {
                        end = Err(match ev.get("error") {
                            Some(Value::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "the reply failed".into(),
                        });
                        break;
                    }
                    _ => {
                        let ev = kept(ev);
                        if let Some(c) = me.chats.lock().unwrap().get_mut(&id) {
                            c.events.push(ev);
                            c.wake.send_modify(|_| {});
                        }
                    }
                }
            }
            let cancelled = cancel.load(Ordering::Relaxed);
            match (&end, cancelled) {
                (_, true) => me.cancelled.fetch_add(1, Ordering::Relaxed),
                (Ok(_), false) => me.finished.fetch_add(1, Ordering::Relaxed),
                (Err(_), false) => 0,
            };
            if let Some(c) = me.chats.lock().unwrap().get_mut(&id) {
                match end {
                    Ok(r) => c.result = r,
                    Err(e) => c.error = json!(e),
                }
                c.done_at = Some(Instant::now());
                c.wake.send_modify(|_| {});
            }
        });
        Ok(json!({"id": cid, "node": svc.node_id()}))
    }

    /// `chat_events` `{id, after, wait_s}`: the events after `after` (at most EVENTS_MAX), waiting
    /// up to `wait_s` for a new one. -> {events, next, done, and when done result and error}
    pub async fn events(&self, p: &Value) -> Result<Value, String> {
        let id = id_of(p);
        let after = p.get("after").and_then(Value::as_i64).unwrap_or(0).max(0) as usize;
        let wait = p
            .get("wait_s")
            .and_then(Value::as_f64)
            .unwrap_or(EVENTS_WAIT_S)
            .clamp(0.0, EVENTS_WAIT_MAX_S);
        let rx = {
            let mut chats = self.chats.lock().unwrap();
            sweep(&mut chats, Instant::now());
            let c = chats
                .get(&id)
                .ok_or_else(|| "KeyError: no such chat".to_string())?;
            // subscribed under the lock: an event pushed after this wakes the wait below
            (after >= c.events.len() && c.done_at.is_none() && wait > 0.0)
                .then(|| c.wake.subscribe())
        };
        if let Some(mut rx) = rx {
            let _ = tokio::time::timeout(Duration::from_secs_f64(wait), rx.changed()).await;
        }
        let chats = self.chats.lock().unwrap();
        let c = chats
            .get(&id)
            .ok_or_else(|| "KeyError: no such chat".to_string())?;
        let from = after.min(c.events.len());
        let evs: Vec<Value> = c.events[from..].iter().take(EVENTS_MAX).cloned().collect();
        let next = from + evs.len();
        let done = c.done_at.is_some() && next >= c.events.len();
        let mut out = json!({"events": evs, "next": next, "done": done});
        if done {
            out["result"] = c.result.clone();
            out["error"] = c.error.clone();
        }
        Ok(out)
    }

    /// `chat_cancel` `{id}`: stop it at its next token. -> {ok, held: whether it is held here}
    /// (`ok` as the Python node answered; `held` survives the control channel's own "ok")
    pub fn cancel(&self, p: &Value) -> Value {
        let chats = self.chats.lock().unwrap();
        let c = chats.get(&id_of(p));
        if let Some(c) = c.filter(|c| c.done_at.is_none()) {
            c.cancel.store(true, Ordering::Relaxed);
        }
        json!({"ok": c.is_some(), "held": c.is_some()})
    }

    pub fn stats(&self) -> Value {
        let mut chats = self.chats.lock().unwrap();
        sweep(&mut chats, Instant::now());
        json!({"running": running_in(&chats), "held": chats.len(),
               "started": self.started.load(Ordering::Relaxed),
               "finished": self.finished.load(Ordering::Relaxed),
               "cancelled": self.cancelled.load(Ordering::Relaxed)})
    }
}

// -- where this node's own chats run --------------------------------------------------------------

/// Members' `chat_load` answers, by node id.
type Loads = BTreeMap<i64, Value>;

#[derive(Default)]
struct Counts {
    /// chats decided here and not ended yet
    inflight: usize,
    /// member -> chats sent there and not ended yet
    sent: BTreeMap<i64, usize>,
}

/// Where this node's own chats run.
#[derive(Default)]
pub struct Placer {
    local: AtomicU64,
    moved: AtomicU64,
    fallbacks: AtomicU64,
    kept_cached: AtomicU64,
    rr: AtomicUsize,
    /// Chats arriving together would each look before any has started on the engine, whose
    /// counters alone would then show an idle node: decide one at a time, counting chats
    /// already decided (`counts`).
    decide: tokio::sync::Mutex<()>,
    counts: Mutex<Counts>,
    /// wanted model -> when members were asked, and the answers kept
    asked: Mutex<HashMap<Option<String>, (Instant, Loads)>>,
    /// `chat_load` questions sent (all members of one decision count once)
    pub asks: AtomicU64,
}

/// The chat service of this front and how it shares chats with the LAN.
pub struct Chats {
    service: RwLock<Option<Arc<dyn ChatService>>>,
    placement: AtomicBool,
    pub remote: Arc<RemoteChats>,
    pub placer: Placer,
}

impl Default for Chats {
    fn default() -> Self {
        Chats {
            service: RwLock::new(None),
            placement: AtomicBool::new(true),
            remote: Arc::default(),
            placer: Placer::default(),
        }
    }
}

/// Ends a local chat's count when the chat ends.
struct Inflight(Arc<Chats>);

impl Drop for Inflight {
    fn drop(&mut self) {
        let mut c = self.0.placer.counts.lock().unwrap();
        c.inflight = c.inflight.saturating_sub(1);
    }
}

/// Ends a placed chat's count on its member when the chat ends.
struct Sent(Arc<Chats>, i64);

impl Sent {
    /// Counts a chat sent to member `id`.
    fn to(chats: &Arc<Chats>, id: i64) -> Sent {
        let mut c = chats.placer.counts.lock().unwrap();
        *c.sent.entry(id).or_insert(0) += 1;
        Sent(chats.clone(), id)
    }
}

impl Drop for Sent {
    fn drop(&mut self) {
        let mut c = self.0.placer.counts.lock().unwrap();
        if let Some(n) = c.sent.get_mut(&self.1) {
            *n -= 1;
            if *n == 0 {
                c.sent.remove(&self.1);
            }
        }
    }
}

impl Chats {
    /// The service this front's chats run on (brahma-expertd sets it once its model is open).
    pub fn set_service(&self, s: Arc<dyn ChatService>) {
        *self.service.write().unwrap() = Some(s);
    }

    pub fn service(&self) -> Option<Arc<dyn ChatService>> {
        self.service.read().unwrap().clone()
    }

    /// `--chat-placement on|off`: off, this node neither hands chats on nor takes others'.
    pub fn set_placement(&self, on: bool) {
        self.placement.store(on, Ordering::Relaxed);
    }

    pub fn placement(&self) -> bool {
        self.placement.load(Ordering::Relaxed)
    }

    /// This node's load score, counting chats decided but not ended: the larger of the service's
    /// count and this node's own chats plus those it runs for members.
    pub fn busy(&self, load: Load) -> usize {
        let inflight = self.placer.counts.lock().unwrap().inflight;
        load.score().max(inflight + self.remote.running())
    }

    pub fn stats(&self) -> Value {
        let p = &self.placer;
        let c = p.counts.lock().unwrap();
        let sent: Map<String, Value> = c
            .sent
            .iter()
            .map(|(n, k)| (n.to_string(), json!(k)))
            .collect();
        json!({"on": self.placement(), "local": p.local.load(Ordering::Relaxed),
               "moved": p.moved.load(Ordering::Relaxed),
               "fallbacks": p.fallbacks.load(Ordering::Relaxed),
               "kept_cached": p.kept_cached.load(Ordering::Relaxed),
               "inflight": c.inflight, "sent": sent, "taken": self.remote.stats()})
    }

    /// `chat_load` `{model?}`: how busy this node is as a token node, and what it serves.
    fn load_answer(&self, p: &Value) -> Value {
        let Some(svc) = self.service() else {
            return json!({"active": 0, "in_pass": 0, "queued": 0, "score": 0, "model": null,
                          "node": null, "models": [], "accepts": false});
        };
        let models = svc.models();
        let want = p
            .get("model")
            .and_then(Value::as_str)
            .filter(|m| models.iter().any(|i| i.id == *m));
        let ld = svc.load(want);
        let primary = models.iter().find(|m| m.primary).map(|m| m.id.clone());
        json!({"active": ld.active, "in_pass": ld.in_pass, "queued": ld.queued,
               "score": self.busy(ld), "model": primary, "node": svc.node_id(),
               "models": models.iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
               "accepts": self.placement() && svc.runs_here()})
    }
}

/// A chat placement op (`OPS`) from a LAN member or, `own`, from the node's own Python over the
/// control channel (hfengine.generate's streamed replies). The placement switch is about LAN
/// members' chats only: with it off a member's `chat_start` is refused, the node's own still
/// runs here. Errors read "<Python exception name>: why", as the node's Control errors do.
pub async fn serve(engine: &Engine, op: &str, raw: &str, own: bool) -> Result<Value, String> {
    let p: Value = if raw.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(raw).map_err(|e| format!("ValueError: {e}"))?
    };
    let chats = &engine.chats;
    match op {
        "chat_load" => Ok(chats.load_answer(&p)),
        "chat_start" => {
            if !own && !chats.placement() {
                return Err("PermissionError: chat placement is off on this node".into());
            }
            let svc = chats
                .service()
                .ok_or("RuntimeError: this node has no model open for chats")?;
            if !own && !svc.runs_here() {
                return Err("PermissionError: this computer's own chats run on another one".into());
            }
            let model = p["model"].as_str().unwrap_or_default();
            if !own && svc.variants().iter().any(|v| v == model) {
                return Err("PermissionError: that model is only for this node's owner".into());
            }
            chats.remote.start(svc.as_ref(), &p)
        }
        "chat_events" => chats.remote.events(&p).await,
        "chat_cancel" => Ok(chats.remote.cancel(&p)),
        _ => Err(format!("ValueError: {op} is not a chat placement op")),
    }
}

/// The members that may take this node's chats now (`candidates_in` over the front's view).
pub fn candidates(engine: &Engine) -> Vec<Member> {
    let Some(d) = engine.membership.discovery() else {
        return Vec::new();
    };
    let federation = engine.membership.federation().is_some();
    let st = d.state.lock().unwrap();
    candidates_in(
        &st.view["members"],
        &st.peers,
        st.s.node_id,
        &clean_model_id(st.info.get("model_id")),
        federation,
    )
}

/// How long a chat waits for a computer that holds the model: after a shared switch it restarts too.
const BIGGEST_WAIT: Duration = Duration::from_secs(30);
const BIGGEST_RETRY: Duration = Duration::from_secs(2);

/// The service of a computer that shares a model but can't hold its dense layers: every chat runs on
/// the owner's computer with the most memory that runs the same model and takes it.
pub struct Biggest {
    engine: Weak<Engine>,
    rt: tokio::runtime::Handle, // chats start from plain threads too (NodeChats::generate)
}

impl Biggest {
    /// Call it on the async runtime.
    pub fn new(engine: &Arc<Engine>) -> Biggest {
        Biggest {
            engine: Arc::downgrade(engine),
            rt: tokio::runtime::Handle::current(),
        }
    }
}

/// `candidates`, the one with the most memory first.
fn by_memory(engine: &Engine) -> Vec<Member> {
    let mut all = candidates(engine);
    let Some(d) = engine.membership.discovery() else {
        return all;
    };
    let st = d.state.lock().unwrap();
    let ram = |m: &Member| {
        let gb = &st.view["members"][m.id.to_string()]["hw"]["ram_gb"];
        gb.as_f64().unwrap_or(0.0)
    };
    all.sort_by(|a, b| ram(b).total_cmp(&ram(a)));
    all
}

impl ChatService for Biggest {
    fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
        let engine = self.engine.upgrade();
        let engine = engine.ok_or_else(|| ChatError::Busy("the node is stopping".into()))?;
        let (tx, events) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let handle = ChatHandle {
            events,
            cancel: cancel.clone(),
        };
        self.rt.spawn(async move {
            let t0 = Instant::now();
            let mut why = None;
            while !cancel.load(Ordering::Relaxed) && !tx.is_closed() {
                for member in by_memory(&engine) {
                    let sent = Sent::to(&engine.chats, member.id);
                    match begin(&engine, &member, &req).await {
                        Ok((ch, cid)) => {
                            return stream(ch, member.id, cid, tx, cancel, sent).await;
                        }
                        // the request itself is wrong: no other computer takes it either
                        Err(e) if e.contains("ValueError") => {
                            let e = plain(&json!(format!("on node {}: {e}", member.id)), &[]);
                            let _ = tx.send(json!({"type": "error", "error": e}));
                            return;
                        }
                        Err(e) => why = Some(format!("node {} said: {e}", member.id)),
                    }
                }
                if t0.elapsed() >= BIGGEST_WAIT {
                    break;
                }
                tokio::time::sleep(BIGGEST_RETRY).await;
            }
            let why = why.unwrap_or_else(|| "none of them is on this network now".into());
            let e = format!(
                "This computer is too small to run this model alone, and no linked computer that can \
                 answers for it ({why}). It may still be loading the model. Try again in a minute, \
                 or pick a model that fits here."
            );
            let _ = tx.send(json!({"type": "error", "error": plain(&json!(e), &[])}));
        });
        Ok(handle)
    }

    fn models(&self) -> Vec<ModelInfo> {
        Vec::new()
    }

    fn load(&self, _model: Option<&str>) -> Load {
        Load::default()
    }

    fn node_id(&self) -> u32 {
        0
    }
}

/// Start `req` on `member`: the channel to it, and the chat's id there.
async fn begin(
    engine: &Engine,
    member: &Member,
    req: &ChatRequest,
) -> Result<(Channel, String), String> {
    let ch = engine.membership.lan_channel(&member.host, member.port)?;
    let r = call(&ch, "chat_start", &request_json(req), START_TIMEOUT).await?;
    match r.get("id") {
        Some(Value::String(id)) if !id.is_empty() => Ok((ch, id.clone())),
        _ => Err(format!("chat_start: no chat id in {r}")),
    }
}

/// Starts `req` on the node `choose` picks: here (ChatService::start), or on a less busy LAN
/// member, whose events then stream into the returned handle. The HTTP routes call this instead
/// of ChatService::start.
pub async fn place(engine: &Arc<Engine>, req: ChatRequest) -> Result<ChatHandle, ChatError> {
    let chats = engine.chats.clone();
    let svc = chats
        .service()
        .ok_or_else(|| ChatError::Busy("this node has no model open for chats".into()))?;
    let target = {
        let _one = chats.placer.decide.lock().await;
        let t = choose(engine, &chats, &svc, &req).await;
        let mut c = chats.placer.counts.lock().unwrap();
        match &t {
            None => c.inflight += 1,
            Some(m) => *c.sent.entry(m.id).or_insert(0) += 1,
        }
        t
    };
    let Some(member) = target else {
        return local(&chats, &svc, req);
    };
    let sent = Sent(chats.clone(), member.id);
    let (ch, cid) = match begin(engine, &member, &req).await {
        Ok(s) => s,
        Err(e) => {
            // not started there: run it here
            log::info!(
                "chat placement: node {} did not take the chat ({e}); running it here",
                member.id
            );
            chats.placer.fallbacks.fetch_add(1, Ordering::Relaxed);
            chats.placer.counts.lock().unwrap().inflight += 1;
            drop(sent);
            return local(&chats, &svc, req);
        }
    };
    chats.placer.moved.fetch_add(1, Ordering::Relaxed);
    let (tx, events) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    tokio::spawn(stream(ch, member.id, cid, tx, cancel.clone(), sent));
    Ok(ChatHandle { events, cancel })
}

/// The node to run `req`: this one (None) unless a LAN member is clearly less busy.
async fn choose(
    engine: &Engine,
    chats: &Chats,
    svc: &Arc<dyn ChatService>,
    req: &ChatRequest,
) -> Option<Member> {
    // image chats stay here, as they did in the Python node: the pixels never go to a member
    if !chats.placement() || !req.images.is_empty() {
        return None;
    }
    let models = svc.models();
    let primary = models.iter().find(|m| m.primary).map(|m| m.id.clone());
    // the primary goes by the members' own primary; an extra model by its id in their list
    let want = match req.model.as_deref() {
        None => None,
        Some(m) if primary.as_deref() == Some(m) => None,
        Some(m) if models.iter().any(|i| i.id == m) => Some(m.to_string()),
        Some(_) => return None, // not a model here: the service says so
    };
    let mine = chats.busy(svc.load(want.as_deref()));
    if mine < 1 {
        return None;
    }
    let cands = candidates(engine);
    if cands.is_empty() {
        return None;
    }
    let (s, r) = (svc.clone(), req.clone());
    let share = tokio::task::spawn_blocking(move || s.cached_share(&r))
        .await
        .unwrap_or(0.0);
    if share >= CACHED_SHARE {
        chats.placer.kept_cached.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // answers are reused for LOAD_TIMEOUT, so a burst of chats waits on members once; `sent`
    // counts what was decided since
    let fresh = chats
        .placer
        .asked
        .lock()
        .unwrap()
        .get(&want)
        .filter(|(at, _)| at.elapsed() <= LOAD_TIMEOUT)
        .map(|(_, a)| a.clone());
    let asked = match fresh {
        Some(a) => a,
        None => {
            let a = loads(engine, &cands, want.as_deref(), primary.as_deref()).await;
            chats.placer.asks.fetch_add(1, Ordering::Relaxed);
            chats
                .placer
                .asked
                .lock()
                .unwrap()
                .insert(want.clone(), (Instant::now(), a.clone()));
            a
        }
    };
    let sent = chats.placer.counts.lock().unwrap().sent.clone();
    let rr = chats.placer.rr.fetch_add(1, Ordering::Relaxed) as i64;
    let best = cands
        .iter()
        .filter_map(|m| {
            let r = asked.get(&m.id)?;
            let score = r.get("score").and_then(Value::as_u64).unwrap_or(0) as usize;
            Some((score.max(sent.get(&m.id).copied().unwrap_or(0)), m))
        })
        .min_by_key(|(score, m)| (*score, (m.id + rr).rem_euclid(997)))?;
    (mine >= best.0 + MOVE_MARGIN).then(|| best.1.clone())
}

/// Members' `chat_load` answers, kept for those that take chats and serve `want` (None: this
/// node's primary model, by its id).
async fn loads(
    engine: &Engine,
    cands: &[Member],
    want: Option<&str>,
    primary: Option<&str>,
) -> BTreeMap<i64, Value> {
    let payload = match want {
        Some(m) => json!({"model": m}),
        None => json!({}),
    };
    let asks = cands.iter().map(|m| {
        let ch = engine.membership.lan_channel(&m.host, m.port);
        let payload = &payload;
        async move {
            let r = call(&ch.ok()?, "chat_load", payload, LOAD_TIMEOUT)
                .await
                .ok()?;
            takes(&r, want, primary).then_some((m.id, r))
        }
    });
    futures::future::join_all(asks)
        .await
        .into_iter()
        .flatten()
        .collect()
}

/// Whether a member's `chat_load` answer `r` says it takes chats of `want` (None: the primary,
/// which must be this node's `primary` too; an extra model only when its list names it).
pub fn takes(r: &Value, want: Option<&str>, primary: Option<&str>) -> bool {
    if !r.is_object() || r.get("accepts") == Some(&json!(false)) {
        return false;
    }
    match want {
        Some(w) => r
            .get("models")
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|x| x.as_str() == Some(w))),
        None => primary.map_or(true, |p| r.get("model").and_then(Value::as_str) == Some(p)),
    }
}

/// A chat decided here: its events through to the caller, its count held until it ends.
fn local(
    chats: &Arc<Chats>,
    svc: &Arc<dyn ChatService>,
    req: ChatRequest,
) -> Result<ChatHandle, ChatError> {
    let guard = Inflight(chats.clone());
    chats.placer.local.fetch_add(1, Ordering::Relaxed);
    let mut h = svc.start(req)?;
    let (tx, events) = mpsc::unbounded_channel();
    let cancel = h.cancel.clone();
    tokio::spawn(async move {
        let _count = guard;
        while let Some(ev) = h.events.recv().await {
            if tx.send(ev).is_err() {
                // nobody reads the rest: stop it, and keep counting it until it has stopped
                h.cancel.store(true, Ordering::Relaxed);
            }
        }
    });
    Ok(ChatHandle { events, cancel })
}

/// A chat running on `target`: its events polled into `tx` until it ends there. A cancel, or a
/// caller that went away, cancels it there (nobody reads the rest).
async fn stream(
    ch: Channel,
    target: i64,
    cid: String,
    tx: mpsc::UnboundedSender<Value>,
    cancel: Arc<AtomicBool>,
    _sent: Sent,
) {
    let id = json!({"id": cid});
    let mut after = 0usize;
    let mut told = false;
    loop {
        if !told && (cancel.load(Ordering::Relaxed) || tx.is_closed()) {
            told = true;
            let _ = call(&ch, "chat_cancel", &id, START_TIMEOUT).await;
            if tx.is_closed() {
                return;
            }
        }
        let ask = json!({"id": cid, "after": after, "wait_s": EVENTS_WAIT_S});
        let wait = Duration::from_secs_f64(EVENTS_WAIT_S) + EVENTS_SLACK;
        let r = match call(&ch, "chat_events", &ask, wait).await {
            Ok(r) => r,
            Err(e) => {
                if !told {
                    let _ = call(&ch, "chat_cancel", &id, START_TIMEOUT).await;
                }
                let _ =
                    tx.send(json!({"type": "error", "error": format!("on node {target}: {e}")}));
                return;
            }
        };
        let evs = r
            .get("events")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        after += evs.len();
        for ev in evs {
            // the end comes with `done`, never as one of the events
            let kind = ev.get("type").and_then(Value::as_str);
            if !ev.is_object() || matches!(kind, Some("result" | "error")) {
                continue;
            }
            let _ = tx.send(plain(&ev, &["text"]));
        }
        if r.get("done") == Some(&json!(true)) {
            let err = r.get("error").filter(|e| truthy(Some(e)));
            let ev = match err {
                Some(e) => {
                    let e = e.as_str().map_or_else(|| e.to_string(), str::to_string);
                    json!({"type": "error", "error": plain(&json!(format!("on node {target}: {e}")), &[])})
                }
                None => {
                    let mut res = plain(&r.get("result").cloned().unwrap_or(json!({})), &["text"]);
                    if !res.is_object() {
                        res = json!({});
                    }
                    res["type"] = json!("result");
                    res["placed_on"] = json!(target);
                    res
                }
            };
            let _ = tx.send(ev);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn done(at: Instant) -> Remote {
        let (wake, _) = watch::channel(());
        Remote {
            events: Vec::new(),
            done_at: Some(at),
            result: Value::Null,
            error: Value::Null,
            cancel: Arc::default(),
            wake,
        }
    }

    fn running() -> Remote {
        let mut r = done(Instant::now());
        r.done_at = None;
        r
    }

    #[test]
    fn chatplace_sweep_drops_old_finished_chats_and_keeps_room_but_never_a_running_one() {
        let now = Instant::now() + KEEP * 2;
        let mut m = HashMap::new();
        m.insert("old".to_string(), done(now - KEEP - Duration::from_secs(1)));
        m.insert("fresh".to_string(), done(now - Duration::from_secs(1)));
        m.insert("run".to_string(), running());
        sweep(&mut m, now);
        let mut ks: Vec<_> = m.keys().cloned().collect();
        ks.sort();
        assert_eq!(ks, ["fresh", "run"]);
        // full: the oldest finished go first, running ones stay, one slot is left
        let mut m = HashMap::new();
        for i in 0..MAX_KEPT - 4 {
            m.insert(
                format!("d{i:03}"),
                done(now - Duration::from_secs(100 - i as u64)),
            );
        }
        for i in 0..4 {
            m.insert(format!("r{i}"), running());
        }
        sweep(&mut m, now);
        assert_eq!(m.len(), MAX_KEPT - 1);
        assert!(!m.contains_key("d000") && m.contains_key("d001"));
        assert_eq!(running_in(&m), 4);
    }

    #[test]
    fn chatplace_keeps_only_the_call_fields_the_page_shows() {
        let ev = json!({"type": "token", "text": "a", "calls": [
            {"layer": 0, "expert": "L0.E1", "host": 2, "board": 1, "enc": "fp16", "ms": 1.0,
             "act": [0.1, 0.2], "row": [1, 2, 3]}, "junk"]});
        assert_eq!(
            kept(ev)["calls"],
            json!([{"layer": 0, "expert": "L0.E1", "host": 2, "board": 1, "enc": "fp16", "ms": 1.0}])
        );
    }

    #[test]
    fn chatplace_plain_strips_markup_everywhere_but_model_text() {
        let x = "<img src=x onerror=alert(1)>\"'`&";
        let ev = json!({"type": "prefill", "tokens": x, "calls": [{"enc": x, x: 1}],
                        "text": "a < b & c", "ms": 1.5});
        let p = plain(&ev, &["text"]);
        let mut flat = p.clone();
        flat.as_object_mut().unwrap().remove("text");
        assert!(!flat
            .to_string()
            .replace("\\\"", "")
            .chars()
            .any(|c| "<>&'`".contains(c)));
        assert_eq!(p["text"], "a < b & c");
        assert_eq!(p["ms"], 1.5);
        // only a string keeps its markup
        assert_eq!(
            plain(&json!({"text": {"x": x}}), &["text"])["text"]["x"],
            plain(&json!(x), &[])
        );
    }

    #[test]
    fn chatplace_a_request_crosses_to_the_member_whole() {
        let r = ChatRequest::from_json(&json!({
            "messages": [{"role": "user", "content": "hi"}], "max_new": 7, "temperature": 0.5,
            "top_p": 0.9, "top_k": 20, "repetition_penalty": 1.1, "seed": 3, "model": "m2",
            "stop": ["\n\n"], "tools": [{"type": "function"}], "resume": true,
            "privacy_mode": "mesh", "cache_scope": "alice", "probe": true, "lens": 2,
            "fallback": false, "token_ids": true, "knowledge": false, "facts": true}))
        .unwrap();
        let back = ChatRequest::from_json(&request_json(&r)).unwrap();
        assert_eq!(format!("{back:?}"), format!("{r:?}"));
    }

    #[test]
    fn chatplace_an_extra_models_chat_goes_only_to_a_member_that_lists_it() {
        let older = json!({"model": "tiny", "score": 0}); // no "models"
        let both = json!({"model": "tiny", "models": ["tiny", "coder"], "score": 0});
        let other = json!({"model": "other", "models": ["other"], "score": 0});
        let off = json!({"model": "tiny", "models": ["tiny", "coder"], "accepts": false});
        let who = |want, primary| -> Vec<usize> {
            [&older, &both, &other, &off]
                .iter()
                .enumerate()
                .filter(|(_, r)| takes(r, want, primary))
                .map(|(i, _)| i)
                .collect()
        };
        assert_eq!(who(Some("coder"), Some("tiny")), [1]);
        assert_eq!(who(None, Some("tiny")), [0, 1]); // the primary, as before
        assert!(!takes(&json!(null), None, None));
    }

    fn peer(host: &str, port: u64, expires: Option<f64>) -> Peer {
        Peer {
            info: json!({"host": host, "port": port})
                .as_object()
                .cloned()
                .unwrap(),
            last_seen: 0.0,
            suspect_since: None,
            expires,
            heard: BTreeMap::new(),
        }
    }

    #[test]
    fn chatplace_candidates_are_first_hand_lan_members_of_this_model_only() {
        let mid = json!("00112233aabbccdd");
        let other = json!("ffffffffffffffff");
        let view = json!({
            "1": {"host": "10.0.0.1", "port": 7000, "model_id": mid},            // this node
            "2": {"host": "10.0.0.2", "port": 7000, "model_id": mid},            // a LAN member
            "3": {"host": "10.0.0.3", "port": 7000, "model_id": mid, "key": "k3"},  // federated
            "4": {"host": "10.0.0.4", "port": 7000, "model_id": mid, "public": true},
            "5": {"host": "10.0.0.5", "port": 7000, "model_id": other},          // another model
            "6": {"host": "10.0.0.6", "port": 7000, "model_id": mid},            // not heard here
            "7": {"host": "10.0.0.7", "port": 7000, "model_id": mid},            // heard elsewhere
        });
        let mut peers = BTreeMap::new();
        peers.insert(2, peer("10.0.0.2", 7000, None));
        peers.insert(3, peer("10.0.0.3", 7000, Some(1e12)));
        peers.insert(7, peer("10.0.0.99", 7000, None));
        let ids = |fed| -> Vec<i64> {
            candidates_in(&view, &peers, 1, &mid, fed)
                .iter()
                .map(|m| m.id)
                .collect()
        };
        assert_eq!(ids(true), [2]);
        // federation off: the view is this LAN's own signed beacons
        assert_eq!(ids(false), [2, 6, 7]);
        assert_eq!(
            candidates_in(&view, &peers, 1, &mid, true)[0],
            Member {
                id: 2,
                host: "10.0.0.2".into(),
                port: 7000
            }
        );
    }
}
