// SPDX-License-Identifier: AGPL-3.0-only
//! The chat page's `POST /api/chat` (brahma/dashboard.py): the reply as a text/event-stream,
//! `data: {json}\n\n` per event (the engine's prefill and token events, then one `done` or
//! `error`), with `: ping` comment lines while nothing comes, so a closed tab or Stop is noticed
//! even while a large model is quiet. The reply stops when the client goes.
//!
//! Before a request runs, a `ChatPrep` turns its body into a `ChatRequest` and the fields the
//! `done` event adds. `DefaultPrep` serves a chat in Rust: effort, tools and stop strings, the
//! privacy mode, the model it names, and attached images for a model that reads them itself
//! (a vision tower, chat/media.rs), or the layer cake (`{"mode":
//! "layers"}` or the virtual model "brahma/auto:deep", chat/layers.rs) and the multiplexer (its
//! virtual model, chat/mux.rs), which run as services of their own (`Prepared::via`). What the
//! page puts around the conversation is built here too (context.rs: attached documents, a camera
//! look and connector context as attachment blocks fitted to the context, the room's transcript,
//! the voice prompt, the chat's plugin modes and /command), from what the node's own subsystems
//! read or fetch (senses.rs: attached files, the camera, the senses host, the
//! skill packs); and a reply can be read aloud while it streams (speak.rs). A question about
//! Brahma or Asyml8 gets the help bot's facts in front of it, and one about the founder a fixed
//! reply no model writes (brahma_engine::about, fixed.rs), whatever model is loaded.
//!
//! The dashboard mounts `chat_routes` behind its own gate (auth/web.rs on the public listener):
//! a request served for a signed-in account carries it as a `SignedIn` extension; one without is
//! the owner at the machine.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::response::Response;
use brahma_engine::about::{self, Topic};
use brahma_media::extract::{self, is_shape, Extractor};
use brahma_media::shape::VIEWS;
use brahma_media::sniff::image_kind;
use brahma_media::text::clean_name;
use futures::future::BoxFuture;
use futures::stream::{self, StreamExt};
use serde_json::{json, Map, Value};

use super::context::{self, File, PluginTurn};
use super::senses::{self as node_senses, NodeAsk, NodeTts};
use super::speak::{Speaker, Tts};
use super::{effort, fixed::Fixed, json_response, next, pyjson, tools, CancelOnDrop, Event};
use crate::auth::web::SignedIn;
use crate::chat::layers::LayerCake;
use crate::chat::media::{ImageDecoder, Pictures};
use crate::chat::mux::Mux;
use crate::chat::orchestra::Orchestra;
use crate::chat::{ChatHandle, ChatRequest, ChatService, ModelInfo};
use crate::connectors::Connectors;
use crate::plugins::Plugins;

/// The largest POST the dashboard reads (base64 attachments add a third).
pub const MAX_BODY_BYTES: usize = 45 << 20;
/// How long the stream stays quiet before a `: ping` line (mux.rs).
pub const PING: Duration = Duration::from_secs(5);
/// The virtual models of layer mode (layercake.py) and the multiplexer (chat/mux.rs).
pub const LAYER_MODELS: [&str; 1] = ["brahma/auto:deep"];
pub const MUX_MODEL: &str = crate::chat::mux::MODEL_ID;
/// What a reply's per-call report keeps of each expert call ("device": a paired phone answered).
pub const CALL_KEYS: [&str; 7] = ["layer", "expert", "host", "board", "enc", "ms", "device"];

/// Who a request is served for.
#[derive(Debug, Clone, PartialEq)]
pub struct Caller {
    /// a signed-in account that is not an owner (a member, or a service token)
    pub member: bool,
    /// "owner", "member", "service", ...
    pub role: String,
    /// whose prompts' K/V the reply may reuse: the account id, "owner" for the local user
    pub scope: String,
}

impl Caller {
    /// The person at the machine itself.
    pub fn owner() -> Caller {
        Caller {
            member: false,
            role: "owner".into(),
            scope: "owner".into(),
        }
    }

    fn of(req: &http::Request<Body>) -> Caller {
        match req.extensions().get::<SignedIn>() {
            None => Caller::owner(),
            Some(SignedIn(u)) => Caller {
                member: u.role != "owner",
                role: u.role.clone(),
                scope: if u.id.is_empty() {
                    "owner".into()
                } else {
                    u.id.clone()
                },
            },
        }
    }
}

/// A request the page answers before any stream: {"error": message} with this status.
#[derive(Debug, Clone, PartialEq)]
pub struct PrepError {
    pub status: u16,
    pub message: String,
}

impl PrepError {
    pub fn new(status: u16, message: impl Into<String>) -> PrepError {
        PrepError {
            status,
            message: message.into(),
        }
    }
}

/// A request ready to run: what the engine gets, what the `done` event adds to the result's
/// own fields (effort, max_new; model and model_reason when the node hosts several models; the
/// plugins used), and events the page gets before the reply's (`attachments` events for what was
/// attached). A "model" in `done` is replaced by the model that answered when the result names
/// one. `via`: the service that runs it instead of the page's own (an orchestrated chat: the
/// layer cake, the multiplexer). `fail`: what went wrong getting the chat ready after the request
/// was accepted (a connector, a parser, the node): the page sends the opening events and this
/// error, and runs nothing. `speak`: the reply is read aloud with it while it streams.
#[derive(Clone)]
pub struct Prepared {
    pub req: ChatRequest,
    pub done: Map<String, Value>,
    pub opening: Vec<Value>,
    pub via: Option<Arc<dyn ChatService>>,
    pub fail: Option<String>,
    pub speak: Option<Arc<dyn Tts>>,
}

impl Prepared {
    /// A request that runs as it is, with nothing before or around it.
    pub fn new(req: ChatRequest, done: Map<String, Value>) -> Prepared {
        Prepared {
            req,
            done,
            opening: Vec::new(),
            via: None,
            fail: None,
            speak: None,
        }
    }
}

/// Turns a chat request's body into a `ChatRequest`.
pub trait ChatPrep: Send + Sync {
    fn prepare<'a>(
        &'a self,
        body: Map<String, Value>,
        caller: &'a Caller,
    ) -> BoxFuture<'a, Result<Prepared, PrepError>>;
}

/// The dashboard's live activity view: listeners turn the chat's probe on (and ask for a logit
/// lens depth), and every run's events are published to them.
pub trait LiveView: Send + Sync {
    /// Some(the deepest lens a listener asked for) while anyone listens.
    fn listening(&self) -> Option<u32>;
    fn publish(&self, ev: Value);
}

/// What `chat_routes` serves with.
pub struct ChatPage {
    pub service: Arc<dyn ChatService>,
    pub prep: Arc<dyn ChatPrep>,
    pub live: Option<Arc<dyn LiveView>>,
    /// the quiet time before a ping line (PING)
    pub ping: Duration,
    runs: AtomicU64,
}

impl ChatPage {
    pub fn new(
        service: Arc<dyn ChatService>,
        prep: Arc<dyn ChatPrep>,
        live: Option<Arc<dyn LiveView>>,
    ) -> ChatPage {
        ChatPage {
            service,
            prep,
            live,
            ping: PING,
            runs: AtomicU64::new(0),
        }
    }

    pub fn with_ping(mut self, ping: Duration) -> ChatPage {
        self.ping = ping;
        self
    }
}

/// The chat page's POST /api/chat.
pub fn chat_routes(state: Arc<ChatPage>) -> axum::Router {
    axum::Router::new()
        .route("/api/chat", axum::routing::post(chat))
        .with_state(state)
}

fn err(status: u16, message: &str) -> Response {
    json_response(status, &json!({"error": message}))
}

async fn body_of(
    headers: &http::HeaderMap,
    body: Body,
) -> Result<Map<String, Value>, Box<Response>> {
    let n = match headers.get("content-length") {
        None => 0,
        Some(v) => v
            .to_str()
            .ok()
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(-1),
    };
    if n < 0 {
        return Err(err(400, "Content-Length must be a non-negative number.").into());
    }
    let too_large = || {
        err(
            413,
            &format!("Request is over {} MB.", MAX_BODY_BYTES >> 20),
        )
    };
    if n as u64 > MAX_BODY_BYTES as u64 {
        return Err(too_large().into());
    }
    let bytes = axum::body::to_bytes(body, MAX_BODY_BYTES)
        .await
        .map_err(|_| too_large())?;
    let v = if bytes.is_empty() {
        Ok(Value::Object(Map::new()))
    } else {
        serde_json::from_slice::<Value>(&bytes)
    };
    match v {
        Ok(Value::Object(m)) => Ok(m),
        _ => Err(err(400, "Body must be a JSON object.").into()),
    }
}

/// The text of the latest user message.
fn last_user(body: &Map<String, Value>) -> String {
    body.get("messages")
        .and_then(Value::as_array)
        .and_then(|m| {
            m.iter()
                .rev()
                .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        })
        .and_then(|m| m.get("content"))
        .map(|c| match c {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .unwrap_or_default()
}

async fn chat(State(page): State<Arc<ChatPage>>, req: http::Request<Body>) -> Response {
    let caller = Caller::of(&req);
    let (parts, body) = req.into_parts();
    let body = match body_of(&parts.headers, body).await {
        Ok(b) => b,
        Err(r) => return *r,
    };
    let body_probe = body.get("probe").is_some_and(pyjson::truthy);
    let source = match body.get("source") {
        Some(Value::String(s)) => s.clone(),
        Some(v) if !v.is_null() => v.to_string(),
        _ => "chat".into(),
    };
    let resume = body.get("continue").is_some_and(pyjson::truthy);
    let prompt = if caller.member {
        String::new()
    } else {
        last_user(&body)
    };
    let prepared = match page.prep.prepare(body, &caller).await {
        Ok(p) => p,
        Err(e) => return err(e.status, &e.message),
    };
    let mut req = prepared.req.clone();
    let listening = page.live.as_ref().and_then(|l| l.listening());
    req.probe = req.probe || listening.is_some();
    if req.lens == 0 {
        req.lens = listening.unwrap_or(0);
    }
    let run = page.runs.fetch_add(1, Ordering::Relaxed) + 1;
    let live = page.live.clone().map(|l| Live {
        view: l,
        member: caller.member,
        run,
    });
    if let Some(l) = &live {
        l.publish(
            json!({"type": "start", "run": run, "source": source, "prompt": prompt,
                         "continue": resume}),
        );
    }
    if let Some(l) = &live {
        for ev in &prepared.opening {
            let mut ev = ev.clone();
            // the live view shows what was read, not the text taken from it
            if let Value::Object(m) = &mut ev {
                m.remove("context");
            }
            if let Some(Value::Array(items)) = ev.get_mut("items") {
                for it in items.iter_mut().filter_map(Value::as_object_mut) {
                    it.retain(|k, _| {
                        ["name", "kind", "meta", "warnings", "ms"].contains(&k.as_str())
                    });
                }
            }
            l.publish(ev);
        }
    }
    let service = prepared.via.clone().unwrap_or_else(|| page.service.clone());
    let first = match &prepared.fail {
        Some(e) => Err(e.clone()),
        None => service.start(req).map_err(|e| e.to_string()),
    };
    let speaker = match (&first, &prepared.speak) {
        (Ok(_), Some(tts)) => Some(Speaker::start(tts.clone())),
        _ => None,
    };
    let st = Run {
        h: None,
        _guard: None,
        done_extra: prepared.done.clone(),
        node: page.service.node_id(),
        body_probe,
        live,
        ping: page.ping,
        speaker,
        written: false,
        over: false,
    };
    let mut opening: Vec<Bytes> = prepared.opening.iter().map(data).collect();
    let st = match first {
        Ok(h) => Run {
            _guard: Some(CancelOnDrop(h.cancel.clone())),
            h: Some(h),
            ..st
        },
        Err(e) => {
            let ev = json!({"type": "error", "error": e});
            if let Some(l) = &st.live {
                l.publish(ev.clone());
            }
            opening.push(data(&ev));
            Run { over: true, ..st }
        }
    };
    let events = stream::unfold(st, |mut st| async move {
        if st.over {
            return None;
        }
        let out = st.step().await;
        Some((out, st))
    });
    let body = stream::iter(opening)
        .chain(events)
        .map(Ok::<Bytes, std::convert::Infallible>);
    http::Response::builder()
        .status(200)
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-cache")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn data(ev: &Value) -> Bytes {
    Bytes::from(format!(
        "data: {}\n\n",
        serde_json::to_string(ev).unwrap_or_default()
    ))
}

/// The live view for one run: a member's words stay out of it.
struct Live {
    view: Arc<dyn LiveView>,
    member: bool,
    run: u64,
}

impl Live {
    fn publish(&self, ev: Value) {
        let mut ev = ev;
        if let Value::Object(m) = &mut ev {
            if self.member {
                for k in ["text", "prompt", "items"] {
                    m.remove(k);
                }
            }
            m.insert("run".into(), json!(self.run));
        }
        self.view.publish(ev);
    }
}

/// One reply on its way to the page.
struct Run {
    h: Option<ChatHandle>,
    _guard: Option<CancelOnDrop>,
    done_extra: Map<String, Value>,
    node: u32,
    body_probe: bool,
    live: Option<Live>,
    ping: Duration,
    /// the reply read aloud: its speech events come between the reply's, and after its end
    speaker: Option<Speaker>,
    /// the reply has ended (done or error sent); the speaker may still speak
    written: bool,
    over: bool,
}

/// What the page waits for next.
enum Next {
    Reply(Event),
    Speech(Option<Value>),
}

impl Run {
    /// The next bytes for the page: an event, the done or error event, a speech event, or a ping.
    async fn step(&mut self) -> Bytes {
        loop {
            let h = if self.written { None } else { self.h.as_mut() };
            let wait = async {
                match (h, self.speaker.as_mut()) {
                    (Some(h), Some(sp)) => tokio::select! {
                        ev = next(h) => Next::Reply(ev),
                        s = sp.next() => Next::Speech(s),
                    },
                    (Some(h), None) => Next::Reply(next(h).await),
                    (None, Some(sp)) => Next::Speech(sp.next().await),
                    (None, None) => Next::Speech(None),
                }
            };
            let got = match tokio::time::timeout(self.ping, wait).await {
                Err(_) => return Bytes::from_static(b": ping\n\n"),
                Ok(g) => g,
            };
            let ev = match got {
                Next::Speech(Some(ev)) => return data(&ev),
                Next::Speech(None) => {
                    // the speaking is over (or never was): the stream ends with the reply
                    self.speaker = None;
                    if self.written || self.h.is_none() {
                        self.over = true;
                        return Bytes::new();
                    }
                    continue;
                }
                Next::Reply(ev) => ev,
            };
            let out = match ev {
                Event::Token(text, ev) => {
                    if let Some(sp) = self.speaker.as_mut() {
                        sp.feed(&text);
                    }
                    self.forward(ev)
                }
                Event::Other(ev) => self.forward(ev),
                Event::Result(r) => {
                    self.written = true;
                    done(&r, &self.done_extra, self.node)
                }
                Event::Error(e) => {
                    self.written = true;
                    json!({"type": "error", "error": e})
                }
            };
            if self.written {
                if let Some(l) = &self.live {
                    l.publish(out.clone());
                }
                match self.speaker.as_mut() {
                    Some(sp) => sp.finish(),
                    None => self.over = true,
                }
            }
            return data(&out);
        }
    }

    /// An engine event as the page gets it: expert calls cut to what the page shows, published
    /// to the live view, "act" (the probe's activations) only when the request asked to probe.
    fn forward(&self, mut ev: Value) -> Value {
        if let Some(Value::Array(list)) = ev.get_mut("calls") {
            for c in list.iter_mut() {
                if let Value::Object(m) = c {
                    m.retain(|k, _| CALL_KEYS.contains(&k.as_str()));
                }
            }
        }
        if let Some(l) = &self.live {
            l.publish(ev.clone());
        }
        if !self.body_probe {
            if let Value::Object(m) = &mut ev {
                m.remove("act");
            }
        }
        ev
    }
}

/// Python's round(x) (half to even), as an integer.
fn round_int(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The page's `done` event from a reply's result and the request's own fields.
pub fn done(r: &Map<String, Value>, extra: &Map<String, Value>, node: u32) -> Value {
    let num = |k: &str| r.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let new_tokens = r.get("new_tokens").cloned().unwrap_or(json!(0));
    let decode: f64 = r
        .get("token_latency_s")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_f64).sum())
        .unwrap_or(0.0);
    let tok_s = if decode != 0.0 {
        json!(((num("new_tokens") - 1.0) / decode * 10.0).round_ties_even() / 10.0)
    } else {
        json!(0)
    };
    let mut d = Map::new();
    d.insert("type".into(), json!("done"));
    d.insert("new_tokens".into(), new_tokens);
    d.insert(
        "prompt_tokens".into(),
        r.get("prompt_tokens").cloned().unwrap_or(json!(0)),
    );
    d.insert("ttft_ms".into(), json!(round_int(num("ttft_s") * 1e3)));
    d.insert("node".into(), r.get("node").cloned().unwrap_or(json!(node)));
    d.insert(
        "cached_tokens".into(),
        r.get("cached_tokens").cloned().unwrap_or(json!(0)),
    );
    d.insert(
        "stop".into(),
        r.get("stop").cloned().unwrap_or(json!("eos")),
    );
    // messages the model wasn't sent, because the chat has outgrown its context window
    if num("forgot") > 0.0 {
        d.insert("forgot".into(), r["forgot"].clone());
    }
    d.insert("tok_s".into(), tok_s);
    for k in ["prefill_tok_s", "elapsed_s", "context"] {
        if let Some(v) = r.get(k) {
            d.insert(k.into(), v.clone());
        }
    }
    d.insert(
        "privacy".into(),
        r.get("privacy").cloned().unwrap_or(Value::Null),
    );
    for (k, v) in extra {
        d.insert(k.clone(), v.clone());
    }
    if d.contains_key("model") {
        if let Some(m) = r.get("model").filter(|m| pyjson::truthy(m)) {
            d.insert("model".into(), m.clone());
        }
    }
    if let Some(f) = r.get("fallback").filter(|f| pyjson::truthy(f)) {
        d.insert(
            "model".into(),
            r.get("model").cloned().unwrap_or(Value::Null),
        );
        d.insert("fallback".into(), f.clone());
    }
    Value::Object(d)
}

// -- the default preparation ---------------------------------------------------------------------

/// A chat in Rust: effort, tools, stop strings, the privacy mode and the model by name, or the
/// layer cake or the multiplexer; with what the chat page puts around it (attachments, the
/// camera, connectors, the room, voice, plugins) and the reply read aloud.
pub struct DefaultPrep {
    pub service: Arc<dyn ChatService>,
    /// the owner lets member accounts run chats in mesh privacy mode (config.json members_mesh)
    pub members_mesh: bool,
    /// reads attached files, and opens images for a model that reads them itself (None: a chat
    /// with files is refused)
    pub files: Option<Arc<Extractor>>,
    /// what layer mode reads besides the models (chat/ops.rs `orchestra` builds the node's)
    pub orchestra: Orchestra,
    /// the node's own subsystems: camera, senses host (senses.rs)
    pub node: Arc<dyn NodeAsk>,
    /// the skill packs (plugins/)
    pub plugins: Arc<Plugins>,
    /// the MCP servers the user connected (connectors/)
    pub connectors: Arc<Connectors>,
}

fn text_of(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => pyjson::str_of(other),
    }
}

/// multimodel.slug: lower case, every run of other characters one "-".
fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            if dash && !out.is_empty() {
                out.push('-');
            }
            dash = false;
            out.push(c);
        } else {
            dash = true;
        }
    }
    if out.is_empty() {
        "model".into()
    } else {
        out
    }
}

/// The model a request names: by its id, its slug, its folder, or the folder's name.
pub fn resolve_model(models: &[ModelInfo], named: &str) -> Result<String, String> {
    let s: String = slug(named).chars().take(64).collect();
    let s = s.trim_matches('-');
    for m in models {
        let base = m
            .path
            .trim_end_matches('/')
            .rsplit('/')
            .next()
            .unwrap_or("");
        if m.id == named || m.id == s || m.path == named || (!base.is_empty() && slug(base) == s) {
            return Ok(m.id.clone());
        }
    }
    let names: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
    Err(format!(
        "this node does not host model {} (it hosts {})",
        pyjson::repr_str(pyjson::cut(named, 80)),
        names.join(", ")
    ))
}

/// A request that passed its checks: what getting it ready reads.
struct Checked {
    body: Map<String, Value>,
    gen: effort::Settings,
    lens: i64,
    files: Vec<File>,
    selections: Vec<Value>,
    deep: bool,
    mux: bool,
    tools: Option<Value>,
    stops: Vec<String>,
    privacy: String,
    model: Option<String>,
    /// `model` is a variant the owner accepted
    variant: bool,
    /// why the model was picked, for a chat that named none on a node hosting several
    model_reason: Option<String>,
    several: bool,
    messages: Vec<Value>,
    /// what the chat is about, for a person's chat; a program's (a service token, or a request
    /// with tools) goes to the model as it was sent
    topic: Topic,
    /// typed by this node's owner: the finished chat may be read for facts (chat/knowledge.rs). A
    /// team member can't see that or turn it off, and a program's chat is not the owner's words
    own: bool,
    scope: String,
}

/// Images decoded for a model that reads them, what the page shows of each
/// (media.native_images' items), and the files that are not images it could open: they are read
/// as documents (an image that can't be decoded says why there).
async fn read_images(
    dec: &dyn ImageDecoder,
    files: Vec<File>,
) -> (Vec<brahma_engine::image::Rgb>, Vec<Value>, Vec<File>) {
    let mut images = Vec::new();
    let mut shown = Vec::new();
    let mut rest = Vec::new();
    for f in files {
        if image_kind(&f.data).is_none() {
            rest.push(f);
            continue;
        }
        let t0 = std::time::Instant::now();
        let d = match dec.decode(f.data.clone()).await {
            Ok(d) => d,
            Err(_) => {
                rest.push(f);
                continue;
            }
        };
        let mut meta = match d.meta {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        meta.insert("read_by".into(), json!("model"));
        let ms = (t0.elapsed().as_secs_f64() * 1e3).round_ties_even() as u64;
        shown.push(
            json!({"name": clean_name(&f.name), "kind": "image",
            "bytes": f.data.len(), "meta": meta, "warnings": [], "ms": ms, "text": "", "chars": 0}),
        );
        images.push(d.image);
    }
    (images, shown, rest)
}

/// Each file's four views (brahma_media::shape), for the files that hold a 3D model.
async fn draw_shapes(
    files: Arc<Extractor>,
    docs: &[File],
) -> Result<Vec<Option<brahma_engine::image::Rgb>>, String> {
    if !docs.iter().any(|f| is_shape(&f.name, &f.data).is_some()) {
        return Ok(Vec::new());
    }
    let docs = docs.to_vec();
    tokio::task::spawn_blocking(move || {
        let file = |f: &File| {
            files.views(&extract::File {
                name: &f.name,
                data: &f.data,
                mime: f.mime.as_deref(),
            })
        };
        docs.iter().map(file).collect()
    })
    .await
    .map_err(|e| format!("drawing an attached 3D model failed: {e}"))
}

impl DefaultPrep {
    /// The request's checks, in dashboard.py's order: each refusal is an HTTP error.
    fn check(&self, mut body: Map<String, Value>, caller: &Caller) -> Result<Checked, PrepError> {
        let bad = |e: String| PrepError::new(400, e);
        let lens = match body.get("lens") {
            Some(v) if pyjson::truthy(v) => effort::py_int(v)
                .filter(|&l| l >= 0)
                .ok_or_else(|| PrepError::new(400, "lens must be a number."))?,
            _ => 0,
        };
        if caller.member {
            // the camera, the room's microphone, voice and the owner's connected accounts belong
            // to the node's owner, not to a member
            for k in [
                "eyes",
                "sounds",
                "ambient",
                "speak",
                "voice_input",
                "connectors",
            ] {
                body.remove(k);
            }
            if caller.role == "service" {
                body.remove("attachments"); // a server with a token: text in, text out
            }
            // mesh mode sends a member's hidden states to outside operators: the owner decides
            let mode = text_of(body.get("privacy_mode")).trim().to_lowercase();
            if mode == "mesh" && !self.members_mesh {
                return Err(PrepError::new(
                    403,
                    "Mesh privacy mode needs the owner's permission (config.json members_mesh).",
                ));
            }
        }
        let gen = effort::resolve(&body).map_err(bad)?;
        let files = match body.get("attachments") {
            Some(v) if pyjson::truthy(v) => {
                let files = context::decode_items(v).map_err(|(st, e)| PrepError::new(st, e))?;
                context::check_limits(&files).map_err(|(st, e)| PrepError::new(st, e))?;
                files
            }
            _ => Vec::new(),
        };
        let selections = context::connector_selections(body.get("connectors")).map_err(bad)?;
        let named = text_of(body.get("model"));
        let deep = text_of(body.get("mode")) == "layers" || LAYER_MODELS.contains(&named.as_str());
        if deep && caller.member {
            return Err(PrepError::new(
                403,
                "Layer mode is the owner's (it can consult partner meshes).",
            ));
        }
        // the observer picks the layers' models, the multiplexer runs them all: the model field
        // names the mode, not a hosted model
        let mux = !deep && named.to_lowercase() == MUX_MODEL.to_lowercase();
        let named = if deep || mux { String::new() } else { named };
        let tools = tools::check_tools(body.get("tools")).map_err(bad)?;
        let stops = tools::check_stop(body.get("stop")).map_err(bad)?;
        if (tools.is_some() || !stops.is_empty()) && (deep || mux) {
            return Err(PrepError::new(
                400,
                "tools and stop work with one model, not layer or multiplexed mode.",
            ));
        }
        let privacy = match body.get("privacy_mode") {
            None | Some(Value::Null) => "private".to_string(),
            Some(Value::String(s)) if s.is_empty() => "private".to_string(),
            Some(v) => {
                let m = text_of(Some(v)).trim().to_lowercase();
                if m != "private" && m != "mesh" {
                    return Err(bad(format!(
                        "privacy_mode must be one of private, mesh, not {}",
                        pyjson::repr(v)
                    )));
                }
                m
            }
        };
        let models = self.service.models();
        let variant = !named.is_empty() && self.service.variants().contains(&named);
        if variant && (caller.member || caller.role == "service") {
            // the owner accepted its terms for themselves, not for the people they serve
            return Err(PrepError::new(
                403,
                "This model is only for the node's owner.",
            ));
        }
        let model = if variant {
            Some(named)
        } else if named.is_empty() {
            models
                .iter()
                .find(|m| m.primary)
                .or_else(|| models.first())
                .map(|m| m.id.clone())
        } else {
            Some(resolve_model(&models, &named).map_err(bad)?)
        };
        let messages = match body.get("messages") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a.clone(),
            Some(_) => return Err(bad("messages must be a list".into())),
        };
        let topic = if caller.role == "service" || tools.is_some() {
            Topic::Other
        } else {
            about::topic_of(&messages)
        };
        let program = tools.is_some();
        Ok(Checked {
            body,
            gen,
            lens,
            files,
            selections,
            deep,
            mux,
            tools,
            stops,
            privacy,
            model,
            variant,
            model_reason: None,
            several: models.len() > 1,
            messages,
            topic,
            own: !caller.member && caller.role != "service" && !program,
            scope: caller.scope.clone(),
        })
    }

    /// The tokens attached text may take for the chat's model, and the messages with it attached
    /// (in a blocking thread: the model's tokenizer counts it).
    async fn attach(
        &self,
        model: Option<String>,
        messages: Vec<Value>,
        processed: Vec<Value>,
        max_new: Option<usize>,
    ) -> Result<Vec<Value>, String> {
        let svc = self.service.clone();
        tokio::task::spawn_blocking(move || {
            let m = model.as_deref();
            let count = |s: &str| {
                svc.count_tokens(m, s)
                    .unwrap_or_else(|| context::approx_tokens(s))
            };
            let budget = context::context_budget(svc.max_length(m), &messages, max_new, &count);
            context::attach_to_messages(&messages, &processed, Some(budget), &count)
        })
        .await
        .map_err(|e| format!("RuntimeError: attaching the files failed: {e}"))
    }

    /// Everything between the checks and the reply, in dashboard.py's order: the plugins, the
    /// camera and connector context, the images the model reads, the documents (one
    /// `attachments` event each step), the room, voice, the plugins' system text and /command,
    /// and the effort instruction last. A failure here is the stream's error event.
    async fn ready(&self, c: Checked) -> Prepared {
        let mut opening = Vec::new();
        let r = self.ready_steps(c, &mut opening).await;
        match r {
            Ok(mut p) => {
                p.opening = opening;
                p
            }
            Err(e) => Prepared {
                opening,
                fail: Some(e),
                ..Prepared::new(ChatRequest::default(), Map::new())
            },
        }
    }

    async fn ready_steps(&self, c: Checked, opening: &mut Vec<Value>) -> Result<Prepared, String> {
        let node = self.node.as_ref();
        let on = |k: &str| c.body.get(k).is_some_and(pyjson::truthy);
        // capabilities.enabled: the microphone and speaker, the camera
        let mut refs = Vec::new();
        if ["speak", "ambient", "voice_input", "sounds"]
            .into_iter()
            .any(on)
        {
            refs.push("perception.hearing");
        }
        if on("eyes") {
            refs.push("perception.vision");
        }
        let caps = if refs.is_empty() {
            Default::default()
        } else {
            node_senses::enabled(node, &refs).await?
        };
        let cap = |r: &str| caps.get(r).copied().unwrap_or(false);
        let hearing = cap("perception.hearing");
        let reads = !c.deep && !c.mux && self.service.reads_images(c.model.as_deref());
        let (mut extra, mut frame) = (Vec::new(), None);
        if on("eyes") && cap("perception.vision") {
            let reads = reads && self.files.is_some();
            let eyes = &c.body["eyes"];
            (extra, frame) = node_senses::eyes(node, self.files.clone(), eyes, reads).await?;
        }
        if on("sounds") {
            extra.extend(node_senses::sounds(node, &c.body["sounds"], hearing).await?);
        }
        // plugins: the chat's modes and /commands, only for the chat page itself (API clients
        // and other pages don't say source "chat")
        let chat_page = c.body.get("source").and_then(Value::as_str) == Some("chat");
        let plug = if chat_page && !c.deep {
            PluginTurn::of(self.plugins.turn("chat", &context::typed(&c.messages)))
        } else {
            None
        };
        if !c.selections.is_empty() {
            let t0 = std::time::Instant::now();
            let blocks = self.connectors.context(&c.selections).await;
            let ms = (t0.elapsed().as_secs_f64() * 1e4).round() / 10.0;
            extra.extend(context::connector_items(&blocks, ms));
        }
        let mut msgs = c.messages.clone();
        let mut docs = c.files;
        let mut images = Vec::new();
        if let (false, true, Some(files)) = (docs.is_empty(), reads, self.files.as_ref()) {
            // a model with a vision tower reads images itself
            let (im, shown, rest) = read_images(&Pictures(files.clone()), docs).await;
            images = im;
            docs = rest;
            if !shown.is_empty() {
                opening.push(json!({"type": "attachments", "items": shown, "context": ""}));
            }
        }
        // it also sees the shape of a 3D file, which is read as a document too: the number of each
        // file's picture
        let mut drawn = Vec::new();
        if let (true, Some(files)) = (reads, self.files.as_ref()) {
            for views in draw_shapes(files.clone(), &docs).await? {
                let drew = views.is_some();
                images.extend(views);
                drawn.push(drew.then_some(images.len()));
            }
        }
        if let (Some(frame), Some(files)) = (frame, self.files.as_ref()) {
            // last, after the user's own pictures
            let seen = Pictures(files.clone()).decode(frame).await;
            images.push(
                seen.map_err(|e| format!("the camera's picture: {e}"))?
                    .image,
            );
        }
        if !docs.is_empty() || !extra.is_empty() {
            let mut processed = if docs.is_empty() {
                Vec::new()
            } else {
                node_senses::extract(node, self.reader()?, docs).await?
            };
            for (picture, item) in drawn.into_iter().zip(&mut processed) {
                if let Some(n) = picture {
                    let text = item["text"].as_str().unwrap_or_default();
                    let seen = format!("Picture {n} of this message shows the model four times");
                    item["text"] = json!(format!("{seen}: {VIEWS}.\n{text}"));
                }
            }
            processed.extend(extra);
            msgs = self
                .attach(c.model.clone(), msgs, processed.clone(), c.gen.max_new)
                .await?;
            opening.push(
                json!({"type": "attachments", "items": context::summary(&processed),
                                "context": context::last_user_content(&msgs)}),
            );
        }
        if on("ambient") && hearing {
            // ambient mode: the room's transcript as context
            let (tr, minutes) = node_senses::ambient(node).await?;
            msgs = context::with_ambient(&msgs, &tr, minutes);
        }
        if on("voice_input") && hearing {
            msgs = context::with_voice_system(&msgs);
        }
        if let Some(p) = plug.as_ref().filter(|p| !p.system.is_empty()) {
            // the modes in front, the same every turn (the prefix cache keeps them)
            msgs = context::with_system(&msgs, &p.system);
        }
        if chat_page && context::asks_what_it_can_do(&c.messages) {
            msgs = context::with_system(&msgs, context::CAN_DO);
        }
        if chat_page && !c.deep && context::asks_about(&c.messages) {
            // who the model is and the date, first (the multiplexer runs several models)
            let models = self.service.models();
            let name = models
                .iter()
                .find(|m| !c.mux && Some(&m.id) == c.model.as_ref())
                .and_then(|m| context::model_name(&m.path));
            let today = context::today(c.body.get("today"));
            msgs = context::with_system(&msgs, &context::about(name.as_deref(), today));
        }
        if let Some(cmd) = plug.as_ref().and_then(|p| p.command.as_deref()) {
            // this turn's /command, in front of its message, after the context went to the page
            msgs = context::with_command(&msgs, cmd);
        }
        if let Topic::Brahma(facts) = &c.topic {
            // only in this request: the page keeps the message as it was typed
            msgs = about::with_facts(&msgs, facts);
        }
        // after the attachments: the instruction ends the user's message
        let msgs = effort::apply(&msgs, c.gen.hint);
        let seed = {
            use rand::Rng;
            rand::thread_rng().gen_range(0..1u64 << 30)
        };
        let mut kw = json!({
            "messages": msgs,
            "seed": seed,
            "resume": c.body.get("continue").is_some_and(pyjson::truthy),
            "probe": c.body.get("probe").is_some_and(pyjson::truthy),
            "lens": c.lens,
            "privacy_mode": c.privacy,
            // loadfallback.py: false keeps the model, and so do a chat with images and one on a
            // variant, which would otherwise be answered by a model nobody asked for
            "fallback": c.body.get("fallback") != Some(&Value::Bool(false)) && images.is_empty() && !c.variant,
            "cache_scope": c.scope,
            "facts": matches!(c.topic, Topic::Brahma(_)),
            "knowledge": c.own && !matches!(c.topic, Topic::Brahma(_)),
        });
        if let Some(n) = c.gen.max_new {
            kw["max_new"] = json!(n);
        }
        if let Some(t) = c.gen.temperature {
            kw["temperature"] = json!(t);
        }
        if let Some(m) = &c.model {
            kw["model"] = json!(m);
        }
        if let Some(t) = c.tools {
            kw["tools"] = t;
        }
        if !c.stops.is_empty() {
            kw["stop"] = json!(c.stops);
        }
        let mut req = ChatRequest::from_json(&kw).map_err(|e| format!("ValueError: {e}"))?;
        req.images = images;
        let mut done = Map::new();
        done.insert("effort".into(), json!(c.gen.level));
        if let Some(n) = c.gen.max_new {
            done.insert("max_new".into(), json!(n));
        }
        let mut via: Option<Arc<dyn ChatService>> = None;
        if c.deep {
            // the layer report names every model that ran
            done.insert("model".into(), json!("layer cake"));
            done.insert(
                "model_reason".into(),
                json!("brahma/auto:deep: see the layer report"),
            );
            via = Some(Arc::new(LayerCake::new(
                self.service.clone(),
                self.orchestra.clone(),
            )));
        } else if c.mux {
            // the report names every model that ran
            done.insert("model".into(), json!(MUX_MODEL));
            done.insert(
                "model_reason".into(),
                json!("multiplexed: see the report under the reply"),
            );
            via = Some(Arc::new(Mux::new(self.service.clone())));
        } else if c.several || c.variant {
            // several models: which one answered, and why when the chat named none
            if let Some(m) = c.model {
                done.insert("model".into(), json!(m));
            }
            if let Some(r) = c.model_reason {
                done.insert("model_reason".into(), json!(r));
            }
        }
        if let Topic::Founder(reply) = &c.topic {
            // a reply no model writes, so it is always the same
            done.insert("fixed".into(), json!(true));
            done.remove("model");
            done.remove("model_reason");
            via = Some(Arc::new(Fixed::new(reply.clone(), self.service.node_id())));
        }
        if let Some(p) = plug.filter(|p| !p.used.is_empty()) {
            done.insert("plugins".into(), json!(p.used));
        }
        let speak: Option<Arc<dyn Tts>> = (on("speak") && hearing).then(|| {
            // speak the reply while it is written
            let engine = match c.body.get("tts_engine") {
                None => "auto".to_string(),
                Some(v) => pyjson::str_of(v),
            };
            Arc::new(NodeTts {
                node: self.node.clone(),
                voice: c.body.get("voice").cloned().unwrap_or(Value::Null),
                engine,
            }) as Arc<dyn Tts>
        });
        Ok(Prepared {
            via,
            speak,
            ..Prepared::new(req, done)
        })
    }
}

/// What is read at send time, not with the draft: `/api/read_ahead` answers these itself.
const SENT_ONLY: [&str; 6] = [
    "connectors",
    "eyes",
    "sounds",
    "ambient",
    "voice_input",
    "continue",
];

impl DefaultPrep {
    fn reader(&self) -> Result<Arc<Extractor>, String> {
        self.files
            .clone()
            .ok_or_else(|| "this node reads no attached files".to_string())
    }

    /// POST /api/attach/preview {name, mime, data_b64}: what Brahma sees in one file, without
    /// running the language model.
    async fn preview(&self, body: Map<String, Value>) -> Result<Value, PrepError> {
        let refused = |(st, e)| PrepError::new(st, e);
        let files = context::decode_items(&json!([body])).map_err(refused)?;
        context::check_limits(&files).map_err(refused)?;
        let failed = |e| PrepError::new(500, e);
        let reader = self.reader().map_err(failed)?;
        let items = node_senses::extract(self.node.as_ref(), reader, files)
            .await
            .map_err(failed)?;
        Ok(items.into_iter().next().unwrap_or(Value::Null))
    }

    /// POST /api/read_ahead: the draft's attached files put into its last message, as /api/chat
    /// will put them there, so the sent message starts with the same tokens. The node, which
    /// decides what is read ahead (hfengine.read_ahead), gets the body with `messages` holding
    /// the text and `attached` naming the files. Err: the answer, when nothing goes to the node.
    async fn draft(
        &self,
        mut body: Map<String, Value>,
    ) -> Result<Map<String, Value>, Box<Response>> {
        let skipped = |more: Value| {
            let mut v = json!({"status": "skipped"});
            v.as_object_mut()
                .expect("an object")
                .extend(more.as_object().cloned().unwrap_or_default());
            Box::new(json_response(200, &v))
        };
        body.remove("attached"); // named here, never by the page
        let on = |k: &str| body.get(k).is_some_and(pyjson::truthy);
        if !on("attachments") || SENT_ONLY.iter().any(|k| on(k)) {
            body.remove("attachments");
            return Ok(body);
        }
        let c = self
            .check(body.clone(), &Caller::owner())
            .map_err(|e| Box::new(err(e.status, &e.message)))?;
        let seen = |f: &File| image_kind(&f.data).is_some() || is_shape(&f.name, &f.data).is_some();
        if c.files.iter().any(seen) && self.service.reads_images(c.model.as_deref()) {
            // the model reads the picture itself: there is no text to read ahead
            return Err(skipped(json!({"reason": "images"})));
        }
        let named: Vec<Value> = c
            .files
            .iter()
            .map(|f| json!({"name": f.name, "mime": f.mime}))
            .collect();
        let attached = async {
            let items = node_senses::extract(self.node.as_ref(), self.reader()?, c.files).await?;
            self.attach(c.model, c.messages, items, c.gen.max_new).await
        };
        let messages = attached
            .await
            .map_err(|e| skipped(json!({"reason": "error", "error": e})))?;
        body.remove("attachments");
        body.insert("messages".into(), json!(messages));
        body.insert("attached".into(), json!(named));
        Ok(body)
    }

    /// The request [`draft`](Self::draft) makes of a page's, for the node.
    pub async fn read_ahead(
        &self,
        req: http::Request<Body>,
    ) -> Result<http::Request<Body>, Box<Response>> {
        let (mut parts, body) = req.into_parts();
        let body = body_of(&parts.headers, body).await?;
        let body = Value::Object(self.draft(body).await?).to_string();
        parts
            .headers
            .insert(http::header::CONTENT_LENGTH, body.len().into());
        parts.headers.remove(http::header::TRANSFER_ENCODING);
        Ok(http::Request::from_parts(parts, Body::from(body)))
    }
}

/// The composer's POST /api/attach/preview.
pub fn attach_routes(prep: Arc<DefaultPrep>) -> axum::Router {
    axum::Router::new()
        .route("/api/attach/preview", axum::routing::post(attach_preview))
        .with_state(prep)
}

async fn attach_preview(
    State(prep): State<Arc<DefaultPrep>>,
    req: http::Request<Body>,
) -> Response {
    let (parts, body) = req.into_parts();
    let body = match body_of(&parts.headers, body).await {
        Ok(b) => b,
        Err(r) => return *r,
    };
    match prep.preview(body).await {
        Ok(v) => json_response(200, &v),
        Err(e) => err(e.status, &e.message),
    }
}

impl DefaultPrep {
    /// A chat that names no model, on a node hosting several, goes to the model the node's
    /// orchestrator picks from the prompt and its attachments (orchestrator.py). The primary
    /// stays when the node can't say.
    async fn pick(&self, c: &mut Checked) {
        let named = pyjson::truthy(c.body.get("model").unwrap_or(&Value::Null));
        if !c.several || named || c.deep || c.mux {
            return;
        }
        match node_senses::pick_model(self.node.as_ref(), &c.messages, &c.files, &c.scope).await {
            Ok((m, reason)) => match resolve_model(&self.service.models(), &m) {
                Ok(id) => {
                    c.model = Some(id);
                    c.model_reason = Some(reason);
                }
                Err(e) => log::warn!("chat: the orchestrator picked {m:?}: {e}"),
            },
            Err(e) => log::warn!("chat: no model pick, the primary answers: {e}"),
        }
    }
}

impl ChatPrep for DefaultPrep {
    fn prepare<'a>(
        &'a self,
        body: Map<String, Value>,
        caller: &'a Caller,
    ) -> BoxFuture<'a, Result<Prepared, PrepError>> {
        Box::pin(async move {
            let mut c = self.check(body, caller)?;
            self.pick(&mut c).await;
            Ok(self.ready(c).await)
        })
    }
}
