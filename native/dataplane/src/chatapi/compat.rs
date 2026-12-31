// SPDX-License-Identifier: AGPL-3.0-only
//! The compatible API listener (brahma/compat/server.py and ollama.py): OpenAI's and Ollama's
//! routes over the node's `ChatService`, on their own port. The node turns it on and off while it
//! runs (control op `compat`, `control` below): Settings > Use Brahma in other apps.
//!
//! On loopback every request first passes `same_machine` (Host, Origin, Sec-Fetch-Site, Referer:
//! a web page elsewhere can reach 127.0.0.1 through the user's browser, by DNS rebinding or a
//! plain cross-site POST). With a token configured, every path needs `Authorization: Bearer`:
//! /api/chat and /api/generate run the model like /v1/chat/completions does. Errors use OpenAI's
//! shape, {"error": {"message", "type", "code"}}, on /v1 and /metrics, and Ollama's
//! {"error": text} on /api/.
//!
//! `/v1/chat/completions` streams SSE chunks as the tokens come (`data: [DONE]` last); with tools
//! the text goes out as it comes too, the thinking as `reasoning_content`, and the calls as
//! `tool_calls` at the end.
//! `/api/chat` and `/api/generate` stream NDJSON lines as the tokens come; a reply that fails
//! before its first token is a 500 with {"error"}, so the status says it failed. `/api/chat` takes
//! `tools` as well: the thinking comes in `message.thinking`, the calls in `message.tool_calls`.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::response::Response;
use futures::stream::{self, StreamExt};
use serde_json::{json, Map, Value};
use tokio::time::{timeout_at, Instant};

use brahma_engine::image::Rgb;
use brahma_engine::toolgrammar::OPEN;
use brahma_media::sniff::image_kind;

use super::tools::{self, Piece, ReplyReader};
use super::ChatSlot;
use super::{collect, int_of, json_response, next, result_text, CancelOnDrop, Event};
use crate::chat::media::{self, ImageDecoder};
use crate::chat::{ChatError, ChatHandle, ChatRequest, ChatService, ModelInfo};
use crate::server::Engine;

pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
pub const LOOPBACK: [&str; 3] = ["127.0.0.1", "localhost", "::1"];
/// The stops a client reads as "length": the request's limit, a full context, and a reply ended
/// because it only repeated itself (chat/node.rs).
const CUT_SHORT: [&str; 3] = ["length", "context", "loop"];
/// The longest a stream says nothing: OpenCode ends one after 5 quiet minutes and asks again, and a
/// computer without a GPU can take longer to read its long prompt.
const QUIET: Duration = Duration::from_secs(30);
pub const NDJSON_CONTENT_TYPE: &str = "application/x-ndjson";
pub const JSON_CONTENT_TYPE: &str = "application/json";

/// What the compatible listener serves with.
pub struct CompatApi {
    pub service: Arc<dyn ChatService>,
    /// None: no token needed
    pub token: Option<String>,
    /// the Brahma release /api/version reports
    pub version: String,
    /// bound to a loopback address: every request must come from this machine (same_machine)
    pub loopback: bool,
    /// decodes the images of a request for a model that reads them (None: images are refused)
    pub images: Option<Arc<dyn ImageDecoder>>,
}

/// The compatible API as a Router (one handler: every path answers in its API's error shape).
pub fn compat_router(api: Arc<CompatApi>) -> axum::Router {
    axum::Router::new().fallback(handle).with_state(api)
}

/// OpenAI's two routes, and what a model can do, for the dashboard's own port, behind its gate
/// (dashfront.rs): a program that holds the launch key, as the chat's agents do, reaches the model
/// with this listener off.
pub fn local_routes(api: Arc<CompatApi>) -> axum::Router {
    axum::Router::new()
        .route("/v1/models", axum::routing::any(handle))
        .route("/v1/chat/completions", axum::routing::any(handle))
        .route("/api/show", axum::routing::any(handle))
        .with_state(api)
}

/// Serves the compatible API on `listener` until `stop` ends: then it takes no new connection,
/// closes the idle ones and lets a reply being written finish. Requests are checked with
/// same_machine when the listener is on a loopback address.
pub async fn serve_compat(
    listener: tokio::net::TcpListener,
    service: Arc<dyn ChatService>,
    token: Option<String>,
    version: String,
    images: Option<Arc<dyn ImageDecoder>>,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    let loopback = listener.local_addr()?.ip().is_loopback();
    let api = Arc::new(CompatApi {
        service,
        token: token.filter(|t| !t.is_empty()),
        version,
        loopback,
        images,
    });
    axum::serve(listener, compat_router(api))
        .with_graceful_shutdown(stop)
        .await
}

/// The running listener. Dropping it stops the serving (serve_compat's `stop`).
pub struct Listening {
    pub addr: SocketAddr,
    _stop: tokio::sync::oneshot::Sender<()>,
}

/// Binds `addr` and serves the compatible API in a task. Err when the port is taken; the node goes
/// on without it.
pub async fn start_compat(
    addr: SocketAddr,
    service: Arc<dyn ChatService>,
    token: Option<String>,
    version: String,
    images: Option<Arc<dyn ImageDecoder>>,
) -> std::io::Result<Listening> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    let (_stop, stopped) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let stop = async move { drop(stopped.await) };
        if let Err(e) = serve_compat(listener, service, token, version, images, stop).await {
            log::warn!("compatible API on {bound} stopped: {e}");
        }
    });
    Ok(Listening { addr: bound, _stop })
}

/// Control op `compat` {addr, version}: serve the compatible API on `addr`, or stop with addr null.
/// It answers from the node's own chats; a bearer token comes from `BRAHMA_COMPAT_TOKEN`, never the
/// channel. -> {ok, addr}, or an error when the port is taken.
pub async fn control(engine: &Arc<Engine>, req: &Value) -> Value {
    let mut held = engine.compat.lock().await;
    let Some(addr) = req.get("addr").and_then(Value::as_str) else {
        *held = None;
        return json!({"ok": true, "addr": null});
    };
    let addr: SocketAddr = match addr.parse() {
        Ok(a) => a,
        Err(e) => return json!({"ok": false, "error": format!("address {addr:?}: {e}")}),
    };
    if held.as_ref().map(|h| h.addr) != Some(addr) {
        let slot = ChatSlot::new();
        if let Some(chats) = engine.node_chats() {
            slot.set(Some(chats as Arc<dyn ChatService>));
        }
        let token = std::env::var("BRAHMA_COMPAT_TOKEN").ok();
        let version = (req.get("version").and_then(Value::as_str)).unwrap_or(crate::VERSION);
        let images = media::Pictures::of(engine);
        match start_compat(addr, Arc::new(slot), token, version.into(), images).await {
            Ok(h) => *held = Some(h),
            Err(e) => {
                let why = match e.kind() {
                    std::io::ErrorKind::AddrInUse => {
                        format!("another program is using port {}", addr.port())
                    }
                    _ => format!("port {}: {e}", addr.port()),
                };
                return json!({"ok": false, "error": why});
            }
        }
    }
    json!({"ok": true, "addr": held.as_ref().map(|h| h.addr.to_string())})
}

/// Control op `compat_status`: where the listener is (null: off), and the models an app can name,
/// each with its context window in tokens, the node's own model first.
pub async fn status(engine: &Arc<Engine>) -> Value {
    let addr = engine.compat.lock().await.as_ref().map(|h| h.addr);
    let mut models: Vec<Value> = vec![];
    if let Some(chats) = engine.node_chats() {
        for m in chats.models() {
            let v = json!({"id": m.id, "context": chats.max_length(Some(&m.id))});
            models.insert(if m.primary { 0 } else { models.len() }, v);
        }
    }
    json!({"ok": true, "addr": addr.map(|a| a.to_string()), "models": models})
}

// -- same_machine (brahma/dashboard.py) -------------------------------------------------------

/// urlparse(url).netloc: what follows "//" (after an optional scheme) up to the path.
fn netloc(url: &str) -> &str {
    let mut rest = url;
    if let Some(i) = url.find(':') {
        let scheme = &url[..i];
        if !scheme.is_empty()
            && scheme
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && scheme
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            rest = &url[i + 1..];
        }
    }
    let Some(r) = rest.strip_prefix("//") else {
        return "";
    };
    let end = r.find(['/', '?', '#']).unwrap_or(r.len());
    &r[..end]
}

/// urlparse(...).hostname of a netloc: no userinfo or port, lower case; None when empty.
fn hostname(netloc: &str) -> Option<String> {
    let hp = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let h = if let Some(b) = hp.strip_prefix('[') {
        b.split_once(']').map_or("", |(h, _)| h)
    } else {
        hp.split_once(':').map_or(hp, |(h, _)| h)
    };
    (!h.is_empty()).then(|| h.to_ascii_lowercase())
}

fn loopback_host(h: Option<String>) -> bool {
    h.is_some_and(|h| LOOPBACK.contains(&h.as_str()))
}

/// Whether a request comes from this machine, not from a web page elsewhere through the user's
/// browser: a loopback Host (a DNS-rebinding page's Host is its own domain), and for a POST or an
/// /api/ route an Origin, when present, that is this listener's own, no cross-site or same-site
/// Sec-Fetch-Site, and a Referer, when present, on this host. Programs without a browser send
/// neither header.
pub fn same_machine(headers: &http::HeaderMap, post: bool, path: &str) -> bool {
    let h = |n: &str| headers.get(n).and_then(|v| v.to_str().ok());
    let host = h("host").unwrap_or("");
    if !loopback_host(hostname(netloc(&format!("//{host}")))) {
        return false;
    }
    if post || path.starts_with("/api/") {
        if let Some(origin) = h("origin") {
            let n = netloc(origin);
            if !loopback_host(hostname(n)) || n != host {
                return false;
            }
        }
        let site = h("sec-fetch-site").unwrap_or("").to_ascii_lowercase();
        if site == "cross-site" || site == "same-site" {
            return false;
        }
        if let Some(r) = h("referer") {
            if !r.is_empty() && netloc(r) != host {
                return false;
            }
        }
    }
    true
}

// -- the handler ------------------------------------------------------------------------------

/// An error in the path's API shape: Ollama's {"error": text} on /api/, OpenAI's elsewhere.
fn error(path: &str, status: u16, message: &str, etype: &str, code: &str) -> Response {
    if path.starts_with("/api/") {
        return json_response(status, &json!({"error": message}));
    }
    json_response(
        status,
        &json!({"error": {"message": message, "type": etype, "code": code}}),
    )
}

fn bad(path: &str, message: &str) -> Response {
    error(
        path,
        400,
        message,
        "invalid_request_error",
        "invalid_request",
    )
}

/// A reply the service would not start: a bad request, a model it does not have, or no room.
fn refused(path: &str, e: &ChatError) -> Response {
    match e {
        ChatError::Bad(m) => bad(path, m),
        ChatError::NoModel(m) => error(path, 404, m, "invalid_request_error", "model_not_found"),
        ChatError::Busy(m) => error(path, 503, m, "server_error", "overloaded"),
    }
}

fn failed(path: &str, message: &str) -> Response {
    error(path, 500, message, "server_error", "internal_error")
}

fn not_allowed(path: &str, method: &str) -> Response {
    error(
        path,
        405,
        &format!("method {method} not allowed"),
        "invalid_request_error",
        "method_not_allowed",
    )
}

fn authorized(api: &CompatApi, headers: &http::HeaderMap) -> bool {
    let Some(token) = api.token.as_deref() else {
        return true;
    };
    let header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let (scheme, value) = header.split_once(' ').unwrap_or((header, ""));
    let supplied = if scheme.eq_ignore_ascii_case("bearer") {
        value.trim()
    } else {
        ""
    };
    use subtle::ConstantTimeEq;
    !supplied.is_empty() && bool::from(supplied.as_bytes().ct_eq(token.as_bytes()))
}

/// The request's JSON object body; an error response for a body too large, not JSON or not an
/// object.
async fn json_body(
    path: &str,
    headers: &http::HeaderMap,
    body: Body,
) -> Result<Map<String, Value>, Box<Response>> {
    if let Some(v) = headers.get("content-length") {
        let n: i64 = v
            .to_str()
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .ok_or_else(|| bad(path, "Content-Length must be a number."))?;
        if n < 0 {
            return Err(bad(path, "Content-Length must be a non-negative number.").into());
        }
        if n as u64 > MAX_BODY_BYTES as u64 {
            return Err(too_large(path).into());
        }
    }
    let bytes = axum::body::to_bytes(body, MAX_BODY_BYTES)
        .await
        .map_err(|_| too_large(path))?;
    let v: Value = if bytes.is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_slice(&bytes).map_err(|_| bad(path, "Body must be JSON."))?
    };
    match v {
        Value::Object(m) => Ok(m),
        _ => Err(bad(path, "Body must be a JSON object.").into()),
    }
}

fn too_large(path: &str) -> Response {
    let mut r = error(
        path,
        413,
        &format!("Request is over {} MB.", MAX_BODY_BYTES >> 20),
        "invalid_request_error",
        "request_too_large",
    );
    r.headers_mut()
        .insert("connection", http::HeaderValue::from_static("close"));
    r
}

async fn handle(State(api): State<Arc<CompatApi>>, req: http::Request<Body>) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path().to_string();
    let method = parts.method.as_str().to_string();
    if api.loopback && !same_machine(&parts.headers, true, &path) {
        return error(
            &path,
            403,
            "request refused: not from this machine",
            "invalid_request_error",
            "forbidden",
        );
    }
    if !authorized(&api, &parts.headers) {
        return error(
            &path,
            401,
            "a valid bearer token is required",
            "invalid_request_error",
            "invalid_api_key",
        );
    }
    if path.starts_with("/api/") {
        return ollama(&api, &path, &method, &parts.headers, body).await;
    }
    match path.as_str() {
        "/metrics" if method != "GET" => not_allowed(&path, &method),
        "/metrics" => metrics(&api),
        "/v1/models" if method != "GET" => not_allowed(&path, &method),
        "/v1/models" => models(&api),
        "/v1/chat/completions" if method != "POST" => not_allowed(&path, &method),
        "/v1/chat/completions" => match json_body(&path, &parts.headers, body).await {
            Ok(b) => chat_completions(&api, &path, b).await,
            Err(r) => *r,
        },
        _ => error(
            &path,
            404,
            &format!("unknown path {}", super::pyjson::cut(&path, 200)),
            "invalid_request_error",
            "not_found",
        ),
    }
}

fn model_names(api: &CompatApi) -> Vec<String> {
    api.service.models().into_iter().map(|m| m.id).collect()
}

fn metrics(api: &CompatApi) -> Response {
    let mut lines = Vec::new();
    for name in model_names(api) {
        if let Some((hits, misses)) = api.service.prefix_cache(&name) {
            lines.push(format!(
                "brahma_prefix_cache_hits_total{{model=\"{name}\"}} {hits}"
            ));
            lines.push(format!(
                "brahma_prefix_cache_misses_total{{model=\"{name}\"}} {misses}"
            ));
        }
    }
    let mut body = lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }
    http::Response::builder()
        .status(200)
        .header("Content-Type", "text/plain; version=0.0.4")
        .header("Content-Length", body.len().to_string())
        .body(Body::from(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

fn models(api: &CompatApi) -> Response {
    let mut listed = api.service.models();
    listed.sort_by_key(|m| !m.primary); // the node's own model first, as in `status`
    let data: Vec<Value> = listed
        .into_iter()
        .map(|m| {
            let n = m.id;
            let mut e = json!({"id": n, "object": "model", "owned_by": "brahma"});
            if let Some(tokens) = api.service.max_length(Some(&n)) {
                e["context_length"] = json!(tokens); // apps such as Hermes read their limit here
            }
            if let Some((hits, misses)) = api.service.prefix_cache(&n) {
                e["prefix_cache"] = json!({"hits": hits, "misses": misses});
            }
            e
        })
        .collect();
    json_response(200, &json!({"object": "list", "data": data}))
}

// -- /v1/chat/completions -----------------------------------------------------------------------

fn random_hex(n: usize) -> String {
    use rand::RngCore;
    let mut b = vec![0u8; n];
    rand::thread_rng().fill_bytes(&mut b);
    hex::encode(b)
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// A number that is not a JSON boolean (Python's bool is an int; the API refuses it).
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// The request as /v1/chat/completions checked it.
struct OpenAiRequest {
    model: String,
    max_new: Option<i64>,
    tool_choice_none: bool,
    tools: Option<Value>,
    stream: bool,
    include_usage: bool,
    req: ChatRequest,
    /// the image files of the last user message, to decode (decode_images)
    images: Vec<Vec<u8>>,
}

fn check_openai(
    path: &str,
    api: &CompatApi,
    body: &Map<String, Value>,
) -> Result<OpenAiRequest, Box<Response>> {
    let model = match body.get("model") {
        Some(Value::String(m)) if !m.is_empty() => m.clone(),
        _ => return Err(bad(path, "model is required").into()),
    };
    if !model_names(api).contains(&model) {
        return Err(error(
            path,
            404,
            &format!("model '{model}' not found"),
            "invalid_request_error",
            "model_not_found",
        )
        .into());
    }
    let messages = match body.get("messages") {
        Some(Value::Array(m)) if !m.is_empty() && m.iter().all(Value::is_object) => m.clone(),
        _ => return Err(bad(path, "messages must be a non-empty list of message objects").into()),
    };
    let roles = ["system", "user", "assistant", "tool"];
    if messages.iter().any(|m| {
        !m.get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| roles.contains(&r))
    }) {
        return Err(bad(
            path,
            "messages: role must be system, user, assistant or tool",
        )
        .into());
    }
    let mut messages = messages;
    let images = openai_images(&mut messages).map_err(|e| bad(path, &e))?;
    tools::open_arguments(&mut messages).map_err(|e| bad(path, &e))?;
    let rf = body.get("response_format");
    if rf.and_then(Value::as_str) == Some("json_schema")
        || rf.and_then(|r| r.get("type")).and_then(Value::as_str) == Some("json_schema")
    {
        return Err(error(
            path,
            400,
            "response_format json_schema is not supported yet",
            "invalid_request_error",
            "unsupported_response_format",
        )
        .into());
    }
    let max_tokens = match body.get("max_tokens") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) if n.as_i64().is_some_and(|x| x > 0) => n.as_i64(),
        Some(_) => return Err(bad(path, "max_tokens must be a positive integer").into()),
    };
    let temperature = match body.get("temperature") {
        None | Some(Value::Null) => None,
        Some(v) => match number(v) {
            Some(t) if (0.0..=2.0).contains(&t) => Some(t),
            _ => return Err(bad(path, "temperature must be between 0 and 2").into()),
        },
    };
    let top_p = match body.get("top_p") {
        None | Some(Value::Null) => None,
        Some(v) => match number(v) {
            Some(t) if (0.0..=1.0).contains(&t) => Some(t),
            _ => return Err(bad(path, "top_p must be between 0 and 1").into()),
        },
    };
    let tool_choice = match body.get("tool_choice") {
        None | Some(Value::Null) => "auto",
        Some(Value::String(s)) if s == "auto" || s == "none" => s.as_str(),
        Some(_) => return Err(bad(path, "tool_choice must be auto or none").into()),
    };
    let mut tools = None;
    if let Some(t) = body.get("tools").filter(|t| super::pyjson::truthy(t)) {
        if !t.is_array() {
            return Err(bad(path, "tools must be a list").into());
        }
        tools = tools::check_tools(Some(t)).map_err(|e| bad(path, &e))?;
        if tool_choice == "none" {
            tools = None;
        }
    }
    let mut stop = Vec::new();
    if let Some(s) = body.get("stop").filter(|s| !s.is_null()) {
        stop = tools::check_stop(Some(s)).map_err(|e| bad(path, &e))?;
    }
    let stream = match body.get("stream") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(path, "stream must be true or false").into()),
    };
    let empty = Map::new();
    let stream_options = match body.get("stream_options") {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(o)) => o,
        Some(_) => return Err(bad(path, "stream_options must be an object").into()),
    };
    let include_usage = match stream_options.get("include_usage") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => {
            return Err(bad(path, "stream_options.include_usage must be true or false").into())
        }
    };
    let mut kw = json!({"messages": messages, "model": model,
                        "cache_scope": "compat", "privacy_mode": "private",
                        // another program's chats are not read for facts (chat/knowledge.rs)
                        "knowledge": false});
    if let Some(n) = max_tokens {
        kw["max_new"] = json!(n);
    }
    if let Some(t) = temperature {
        kw["temperature"] = json!(t);
    }
    if let Some(p) = top_p {
        kw["top_p"] = json!(p);
    }
    if !stop.is_empty() {
        kw["stop"] = json!(stop);
    }
    if let Some(t) = &tools {
        kw["tools"] = t.clone();
    }
    let req = ChatRequest::from_json(&kw).map_err(|e| refused(path, &e))?;
    Ok(OpenAiRequest {
        model,
        max_new: max_tokens,
        tool_choice_none: tool_choice == "none",
        tools,
        stream,
        include_usage,
        req,
        images,
    })
}

/// An OpenAI image part's file: a data URL (this node fetches nothing).
fn image_part(p: &Value) -> Result<Vec<u8>, String> {
    let url = match p.get("image_url") {
        Some(Value::String(u)) => u.as_str(),
        Some(o) => o.get("url").and_then(Value::as_str).unwrap_or(""),
        None => "",
    };
    if !url.starts_with("data:") {
        return Err("image_url must be a data: URL with the image in base64".into());
    }
    media::base64_data(url)
}

/// The image parts of `messages` (OpenAI's content lists), which a model with a vision tower
/// reads before the text of the last user message: that message's content becomes its text
/// parts, joined, and its images are returned in order. Images in any other message are refused
/// (they would be read in the wrong place); text-only lists pass to the chat template as sent.
fn openai_images(messages: &mut [Value]) -> Result<Vec<Vec<u8>>, String> {
    let is_image = |p: &Value| p.get("type").and_then(Value::as_str) == Some("image_url");
    let last_user = messages
        .iter()
        .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let mut out = Vec::new();
    for (i, m) in messages.iter_mut().enumerate() {
        let Some(parts) = m.get("content").and_then(Value::as_array) else {
            continue;
        };
        if !parts.iter().any(is_image) {
            continue;
        }
        if Some(i) != last_user {
            return Err("images are read from the last user message only".into());
        }
        let mut text = String::new();
        for p in parts {
            match p.get("type").and_then(Value::as_str) {
                Some("image_url") => out.push(image_part(p)?),
                Some("text") => text.push_str(p.get("text").and_then(Value::as_str).unwrap_or("")),
                _ => return Err("content parts must be text or image_url".into()),
            }
        }
        m["content"] = json!(text);
    }
    Ok(out)
}

/// `files` decoded for `model`, which must read images itself.
async fn decode_images(
    api: &CompatApi,
    path: &str,
    model: &str,
    files: Vec<Vec<u8>>,
) -> Result<Vec<Rgb>, Box<Response>> {
    if files.is_empty() {
        return Ok(Vec::new());
    }
    let dec = match api.images.as_ref() {
        Some(d) if api.service.reads_images(Some(model)) => d,
        _ => {
            return Err(Box::new(bad(
                path,
                &format!("model '{model}' does not read images"),
            )))
        }
    };
    let sizes: Vec<&[u8]> = files.iter().map(Vec::as_slice).collect();
    media::check_limits(&sizes).map_err(|e| Box::new(bad(path, &e)))?;
    let mut out = Vec::with_capacity(files.len());
    for f in files {
        if image_kind(&f).is_none() {
            return Err(Box::new(bad(
                path,
                "an image is not in a format this node opens (PNG, JPEG, GIF, WebP, BMP, TIFF)",
            )));
        }
        let d = dec
            .decode(f)
            .await
            .map_err(|e| Box::new(bad(path, &format!("could not decode an image: {e}"))))?;
        out.push(d.image);
    }
    Ok(out)
}

/// A whole reply to a request with tools: its text, its thinking and its calls.
fn read_reply(tools: &Value, text: &str) -> (String, String, Vec<Value>) {
    let mut reader = ReplyReader::new(tools);
    let mut pieces = reader.push(text);
    let (rest, calls) = reader.finish();
    pieces.extend(rest);
    let (mut content, mut thinking) = (String::new(), String::new());
    for p in pieces {
        match p {
            Piece::Text(t) => content.push_str(&t),
            Piece::Thinking(t) => thinking.push_str(&t),
        }
    }
    (content, thinking, calls)
}

/// The tool calls a result names itself, if any.
fn result_calls(r: &Map<String, Value>) -> Option<Vec<Value>> {
    let raw = r.get("tool_calls").filter(|c| super::pyjson::truthy(c))?;
    Some(tools::normalise(raw).1)
}

/// A whole reply as /v1/chat/completions answers it.
struct Finished {
    content: String,
    thinking: String,
    calls: Vec<Value>,
}

fn finish(o: &OpenAiRequest, streamed: String, r: &Map<String, Value>) -> Finished {
    let mut out = Finished {
        content: streamed,
        thinking: String::new(),
        calls: Vec::new(),
    };
    if out.content.is_empty() {
        out.content = result_text(r);
    }
    if let Some(t) = &o.tools {
        (out.content, out.thinking, out.calls) = read_reply(t, &out.content);
    } else if !o.tool_choice_none && out.content.contains(OPEN) {
        (out.content, out.calls) = tools::parse_tool_text(&out.content);
    }
    if !o.tool_choice_none {
        if let Some(calls) = result_calls(r) {
            out.calls = calls;
        }
    }
    out
}

/// The reply's usage and finish_reason.
fn usage_and_reason(
    o: &OpenAiRequest,
    r: &Map<String, Value>,
    called: bool,
) -> (Value, &'static str) {
    let prompt = int_of(r, "prompt_tokens");
    let completion = if r.contains_key("new_tokens") {
        int_of(r, "new_tokens")
    } else {
        int_of(r, "completion_tokens")
    };
    let cached = int_of(r, "cached_tokens");
    let usage = json!({"prompt_tokens": prompt, "completion_tokens": completion,
                       "total_tokens": prompt + completion,
                       "prompt_tokens_details": {"cached_tokens": cached}});
    let stop = r
        .get("stop")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_lowercase();
    let finish_reason = if called {
        "tool_calls"
    } else if CUT_SHORT.contains(&stop.as_str()) || o.max_new.is_some_and(|n| completion >= n) {
        "length"
    } else {
        "stop"
    };
    (usage, finish_reason)
}

fn sse(data: &Value) -> Bytes {
    Bytes::from(format!(
        "data: {}\n\n",
        serde_json::to_string(data).unwrap_or_default()
    ))
}

fn chunk(id: &str, created: i64, model: &str, delta: Value, finish_reason: Option<&str>) -> Bytes {
    sse(
        &json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}),
    )
}

fn indexed(calls: &[Value]) -> Value {
    Value::Array(
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut c = c.clone();
                if let Value::Object(m) = &mut c {
                    let mut out = Map::new();
                    out.insert("index".into(), json!(i));
                    out.extend(std::mem::take(m));
                    *m = out;
                }
                c
            })
            .collect(),
    )
}

/// OpenAI POST /v1/chat/completions over the node's ChatService.
async fn chat_completions(api: &CompatApi, path: &str, body: Map<String, Value>) -> Response {
    let mut o = match check_openai(path, api, &body) {
        Ok(o) => o,
        Err(r) => return *r,
    };
    let mut req = std::mem::take(&mut o.req);
    req.images = match decode_images(api, path, &o.model, std::mem::take(&mut o.images)).await {
        Ok(x) => x,
        Err(r) => return *r,
    };
    let mut h = match api.service.start(req) {
        Ok(h) => h,
        Err(e) => return refused(path, &e),
    };
    let id = format!("chatcmpl-{}", random_hex(16));
    let created = now_secs();
    if !o.stream {
        let guard = CancelOnDrop(h.cancel.clone());
        let (streamed, r) = match collect(&mut h).await {
            Ok(x) => x,
            Err(e) => return failed(path, &e),
        };
        drop(guard);
        let f = finish(&o, streamed, &r);
        let (usage, finish_reason) = usage_and_reason(&o, &r, !f.calls.is_empty());
        let mut message = json!({"role": "assistant", "content": f.content});
        if !f.thinking.is_empty() {
            message["reasoning_content"] = json!(f.thinking);
        }
        if !f.calls.is_empty() {
            if f.content.is_empty() {
                message["content"] = Value::Null;
            }
            message["tool_calls"] = Value::Array(f.calls);
        }
        return json_response(
            200,
            &json!({"id": id, "object": "chat.completion", "created": created, "model": o.model,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                    "usage": usage}),
        );
    }
    let reader = o.tools.as_ref().map(ReplyReader::new);
    let first = chunk(
        &id,
        created,
        &o.model,
        json!({"role": "assistant", "content": ""}),
        None,
    );
    struct St {
        h: ChatHandle,
        _guard: CancelOnDrop,
        o: OpenAiRequest,
        id: String,
        created: i64,
        text: String,
        /// sorts the reply to a request with tools
        reader: Option<ReplyReader>,
        done: bool,
    }
    impl St {
        fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Bytes {
            chunk(&self.id, self.created, &self.o.model, delta, finish_reason)
        }
        fn pieces(&self, pieces: Vec<Piece>) -> Vec<Bytes> {
            let delta = |p| match p {
                Piece::Text(t) => json!({"content": t}),
                Piece::Thinking(t) => json!({"reasoning_content": t}),
            };
            pieces
                .into_iter()
                .map(|p| self.chunk(delta(p), None))
                .collect()
        }
    }
    let st = St {
        _guard: CancelOnDrop(h.cancel.clone()),
        h,
        o,
        id,
        created,
        text: String::new(),
        reader,
        done: false,
    };
    let rest = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let end = Instant::now() + QUIET;
        loop {
            let Ok(event) = timeout_at(end, next(&mut st.h)).await else {
                return Some((vec![Bytes::from_static(b": still working\n\n")], st));
            };
            match event {
                Event::Token(t, _) => {
                    st.text.push_str(&t);
                    let pieces = match st.reader.as_mut() {
                        Some(r) => r.push(&t),
                        None if t.is_empty() => Vec::new(),
                        None => vec![Piece::Text(t)],
                    };
                    if !pieces.is_empty() {
                        return Some((st.pieces(pieces), st));
                    }
                }
                Event::Other(_) => {}
                Event::Error(e) => {
                    st.done = true;
                    let out = vec![
                        sse(&json!({"error": {"message": e, "type": "server_error",
                                              "code": "internal_error"}})),
                        Bytes::from_static(b"data: [DONE]\n\n"),
                    ];
                    return Some((out, st));
                }
                Event::Result(r) => {
                    st.done = true;
                    let streamed = std::mem::take(&mut st.text);
                    let (mut out, calls) = match st.reader.take() {
                        Some(mut reader) => {
                            // a result can carry the text itself, with no tokens before it
                            let mut pieces = match streamed.is_empty() {
                                true => reader.push(&result_text(&r)),
                                false => Vec::new(),
                            };
                            let (rest, calls) = reader.finish();
                            pieces.extend(rest);
                            (st.pieces(pieces), result_calls(&r).unwrap_or(calls))
                        }
                        None => (Vec::new(), finish(&st.o, streamed, &r).calls),
                    };
                    let (usage, finish_reason) = usage_and_reason(&st.o, &r, !calls.is_empty());
                    if !calls.is_empty() {
                        out.push(st.chunk(json!({"tool_calls": indexed(&calls)}), None));
                    }
                    out.push(st.chunk(json!({}), Some(finish_reason)));
                    if st.o.include_usage {
                        out.push(sse(&json!({"id": st.id, "object": "chat.completion.chunk",
                                             "created": st.created, "model": st.o.model,
                                             "choices": [], "usage": usage})));
                    }
                    out.push(Bytes::from_static(b"data: [DONE]\n\n"));
                    return Some((out, st));
                }
            }
        }
    });
    let body = stream::once(async move { vec![first] })
        .chain(rest)
        .flat_map(|v| stream::iter(v.into_iter().map(Ok::<Bytes, std::convert::Infallible>)));
    http::Response::builder()
        .status(200)
        .header("Content-Type", "text/event-stream")
        .header("Cache-Control", "no-cache")
        .header("Connection", "close")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}

// -- Ollama ---------------------------------------------------------------------------------------

/// The details Ollama's clients read for a model.
fn details(m: Option<&ModelInfo>) -> Value {
    let family = m.map(|m| m.family.clone()).filter(|f| !f.is_empty());
    json!({
        "parent_model": "",
        "format": "gguf",
        "family": family.clone().unwrap_or_else(|| "unknown".into()),
        "families": family.map(|f| vec![f]).unwrap_or_default(),
        "parameter_size": "",
        "quantization_level": "",
    })
}

const ZERO_TIME: &str = "0001-01-01T00:00:00.000000000Z";

/// When the model folder last changed, as Ollama writes times (RFC 3339, nanoseconds).
fn modified_at(m: &ModelInfo) -> String {
    let t = std::fs::metadata(&m.path).and_then(|md| md.modified()).ok();
    let Some(t) = t else {
        return ZERO_TIME.into();
    };
    let fmt = time::macros::format_description!(
        "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:9]Z"
    );
    time::OffsetDateTime::from(t)
        .format(&fmt)
        .unwrap_or_else(|_| ZERO_TIME.into())
}

/// Now, as Ollama's created_at (RFC 3339, microseconds, UTC).
pub fn created_at() -> String {
    let fmt = time::macros::format_description!(
        "[year]-[month]-[day]T[hour]:[minute]:[second].[subsecond digits:6]Z"
    );
    time::OffsetDateTime::now_utc()
        .format(&fmt)
        .unwrap_or_else(|_| ZERO_TIME.into())
}

fn tag(m: &ModelInfo) -> Value {
    json!({
        "name": m.id,
        "model": m.id,
        "modified_at": modified_at(m),
        "size": m.bytes,
        "digest": "0".repeat(64),
        "details": details(Some(m)),
    })
}

async fn ollama(
    api: &CompatApi,
    path: &str,
    method: &str,
    headers: &http::HeaderMap,
    body: Body,
) -> Response {
    let want = match path {
        "/api/version" | "/api/tags" | "/api/ps" => "GET",
        "/api/show" | "/api/chat" | "/api/generate" => "POST",
        _ => {
            return error(
                path,
                404,
                &format!("unknown Ollama path {}", super::pyjson::cut(path, 200)),
                "invalid_request_error",
                "not_found",
            )
        }
    };
    if method != want {
        return not_allowed(path, method);
    }
    match path {
        "/api/version" => json_response(200, &json!({"version": api.version})),
        "/api/tags" => {
            let models: Vec<Value> = api.service.models().iter().map(tag).collect();
            json_response(200, &json!({"models": models}))
        }
        "/api/ps" => {
            // every model this node lists is loaded: the service serves from memory
            let models: Vec<Value> = api
                .service
                .models()
                .iter()
                .map(|m| {
                    let mut t = tag(m);
                    t["expires_at"] = json!(ZERO_TIME);
                    t["size_vram"] = json!(0);
                    t
                })
                .collect();
            json_response(200, &json!({"models": models}))
        }
        _ => {
            let body = match json_body(path, headers, body).await {
                Ok(b) => b,
                Err(r) => return *r,
            };
            let model = match body.get("model") {
                Some(Value::String(m)) if !m.is_empty() => m.clone(),
                _ => return bad(path, "model is required"),
            };
            let all = api.service.models();
            let Some(info) = all.iter().find(|m| m.id == model) else {
                return error(
                    path,
                    404,
                    &format!("model '{model}' not found"),
                    "invalid_request_error",
                    "model_not_found",
                );
            };
            match path {
                "/api/show" => json_response(
                    200,
                    &json!({"modelfile": "", "parameters": "", "template": "",
                            "details": details(Some(info)), "models": [],
                            "capabilities": capabilities(api, info)}),
                ),
                "/api/chat" => ollama_chat(api, path, &body, info).await,
                _ => ollama_generate(api, path, &body, info).await,
            }
        }
    }
}

/// What the model can do, as Ollama's clients look it up before they offer tools or images.
fn capabilities(api: &CompatApi, info: &ModelInfo) -> Vec<&'static str> {
    let mut out = vec!["completion"];
    if api.service.calls_tools(Some(&info.id)) {
        out.push("tools");
    }
    if api.images.is_some() && api.service.reads_images(Some(&info.id)) {
        out.push("vision");
    }
    out
}

/// The model folder's generation_config.json, or an empty object.
fn generation_config(m: &ModelInfo) -> Map<String, Value> {
    std::fs::read(std::path::Path::new(&m.path).join("generation_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| match v {
            Value::Object(o) => Some(o),
            _ => None,
        })
        .unwrap_or_default()
}

/// Ollama `options` as the chat request's keys. `num_predict` and `repeat_penalty` become
/// `max_new` and `repetition_penalty`; `temperature`, `top_p`, `top_k`, `seed` and `stop` keep
/// their names. A sampling value the request leaves out comes from the model's
/// generation_config, then effort's defaults, so the result always names the four sampling
/// values; seed and stop only when the request sets them, and max_new only when the request or the
/// model limits the reply (Ollama's -1 and -2 don't).
pub fn options_to_sampler(
    options: &Map<String, Value>,
    gc: &Map<String, Value>,
) -> Result<Map<String, Value>, String> {
    use super::effort::{py_float, py_int};
    let set = |m: &Map<String, Value>, k: &str| m.get(k).filter(|v| !v.is_null()).cloned();
    let mut out = Map::new();
    let max_new = set(options, "num_predict")
        .or_else(|| set(gc, "max_new"))
        .or_else(|| set(gc, "max_new_tokens"))
        .or_else(|| set(gc, "max_length"));
    if let Some(v) = max_new {
        let n = py_int(&v).ok_or("options: num_predict must be a whole number")?;
        if n >= 0 {
            out.insert("max_new".into(), json!(n));
        }
    }
    let sampling: [(&str, &str, Value); 4] = [
        (
            "temperature",
            "temperature",
            json!(super::effort::TEMPERATURE),
        ),
        ("top_p", "top_p", json!(super::effort::TOP_P)),
        ("top_k", "top_k", json!(super::effort::TOP_K)),
        (
            "repetition_penalty",
            "repeat_penalty",
            json!(super::effort::REPETITION_PENALTY),
        ),
    ];
    for (name, ollama_name, default) in sampling {
        let v = set(options, ollama_name)
            .or_else(|| set(gc, name))
            .unwrap_or(default);
        let v = if name == "top_k" {
            json!(py_int(&v).ok_or_else(|| format!("options: {ollama_name} must be a number"))?)
        } else {
            json!(py_float(&v).ok_or_else(|| format!("options: {ollama_name} must be a number"))?)
        };
        out.insert(name.into(), v);
    }
    if let Some(s) = set(options, "seed") {
        let seed = py_int(&s).ok_or("options: seed must be a whole number")?;
        out.insert("seed".into(), json!(seed as u64));
    }
    if let Some(s) = set(options, "stop") {
        out.insert("stop".into(), s);
    }
    Ok(out)
}

/// Ollama's done_reason: a length stop is "length", everything else "stop".
fn done_reason(r: &Map<String, Value>) -> &'static str {
    let stop = r.get("stop").and_then(Value::as_str).unwrap_or("");
    if CUT_SHORT.contains(&stop) {
        "length"
    } else {
        "stop"
    }
}

/// A part of a reply.
enum Said {
    Text(String),
    Thinking(String),
    /// as OpenAI function calls (tools.rs)
    Calls(Vec<Value>),
}

impl From<Piece> for Said {
    fn from(p: Piece) -> Said {
        match p {
            Piece::Text(t) => Said::Text(t),
            Piece::Thinking(t) => Said::Thinking(t),
        }
    }
}

/// OpenAI function calls as Ollama writes them: the arguments an object, not its JSON text.
fn ollama_calls(calls: &[Value]) -> Value {
    calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let f = &c["function"];
            let args = f["arguments"]
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({}));
            json!({"id": c["id"], "function": {"index": i, "name": f["name"], "arguments": args}})
        })
        .collect()
}

/// /api/chat's "message" is a message object; /api/generate's "response" is the text itself.
fn field(kind: Kind, said: &[Said]) -> (&'static str, Value) {
    let mut text = String::new();
    let mut thinking = String::new();
    let mut calls: &[Value] = &[];
    for s in said {
        match s {
            Said::Text(t) => text.push_str(t),
            Said::Thinking(t) => thinking.push_str(t),
            Said::Calls(c) => calls = c,
        }
    }
    if kind == Kind::Generate {
        return ("response", json!(text));
    }
    let mut m = json!({"role": "assistant", "content": text});
    if !thinking.is_empty() {
        m["thinking"] = json!(thinking);
    }
    if !calls.is_empty() {
        m["tool_calls"] = ollama_calls(calls);
    }
    ("message", m)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Chat,
    Generate,
}

/// The common part of an Ollama reply's last object.
fn base(model: &str, r: &Map<String, Value>) -> Map<String, Value> {
    let eval = if r.contains_key("new_tokens") {
        int_of(r, "new_tokens")
    } else {
        int_of(r, "completion_tokens")
    };
    let mut b = Map::new();
    b.insert("model".into(), json!(model));
    b.insert("created_at".into(), json!(created_at()));
    b.insert("done_reason".into(), json!(done_reason(r)));
    b.insert(
        "prompt_eval_count".into(),
        json!(int_of(r, "prompt_tokens")),
    );
    b.insert("eval_count".into(), json!(eval));
    b
}

/// A reply's part as one NDJSON line, done false.
fn part(model: &str, kind: Kind, said: Said) -> Bytes {
    let (k, v) = field(kind, &[said]);
    let mut o = Map::new();
    o.insert("model".into(), json!(model));
    o.insert("created_at".into(), json!(created_at()));
    o.insert(k.into(), v);
    o.insert("done".into(), json!(false));
    line(&Value::Object(o))
}

fn line(v: &Value) -> Bytes {
    let mut s = serde_json::to_string(v).unwrap_or_default();
    s.push('\n');
    Bytes::from(s)
}

fn last(model: &str, kind: Kind, r: &Map<String, Value>, said: &[Said]) -> Value {
    let mut o = base(model, r);
    let (k, v) = field(kind, said);
    o.insert(k.into(), v);
    o.insert("done".into(), json!(true));
    Value::Object(o)
}

/// An Ollama request's stream flag and sampling keys, checked.
fn ollama_settings(
    path: &str,
    body: &Map<String, Value>,
    info: &ModelInfo,
) -> Result<(bool, Map<String, Value>), Box<Response>> {
    let stream = match body.get("stream") {
        None => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad(path, "stream must be true or false").into()),
    };
    let empty = Map::new();
    let options = match body.get("options") {
        None => &empty,
        Some(Value::Object(o)) => o,
        Some(_) => return Err(bad(path, "options must be an object").into()),
    };
    let sampler =
        options_to_sampler(options, &generation_config(info)).map_err(|e| bad(path, &e))?;
    Ok((stream, sampler))
}

fn ollama_request(
    path: &str,
    info: &ModelInfo,
    sampler: Map<String, Value>,
    messages: Vec<Value>,
    tools: Option<&Value>,
) -> Result<ChatRequest, Box<Response>> {
    let mut kw = Map::new();
    kw.insert("messages".into(), Value::Array(messages));
    kw.insert("model".into(), json!(info.id));
    kw.insert("cache_scope".into(), json!("compat"));
    kw.insert("privacy_mode".into(), json!("private"));
    kw.insert("knowledge".into(), json!(false));
    kw.extend(sampler);
    if let Some(t) = tools {
        kw.insert("tools".into(), t.clone());
    }
    ChatRequest::from_json(&Value::Object(kw)).map_err(|e| refused(path, &e).into())
}

async fn ollama_chat(
    api: &CompatApi,
    path: &str,
    body: &Map<String, Value>,
    info: &ModelInfo,
) -> Response {
    let messages = match body.get("messages") {
        Some(Value::Array(m)) if !m.is_empty() => m,
        _ => return bad(path, "messages is required"),
    };
    let (stream, sampler) = match ollama_settings(path, body, info) {
        Ok(x) => x,
        Err(r) => return *r,
    };
    let tools = match tools::check_tools(body.get("tools")) {
        Ok(t) => t,
        Err(e) => return bad(path, &e),
    };
    let roles = ["user", "assistant", "system", "tool"];
    let mut msgs = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .filter(|r| roles.contains(r));
        let calls = m.get("tool_calls").filter(|c| super::pyjson::truthy(c));
        let content = match m.get("content") {
            None | Some(Value::Null) if calls.is_some() => Some(""),
            c => c.and_then(Value::as_str),
        };
        let (Some(role), Some(content)) = (role, content) else {
            return bad(
                path,
                &format!(
                    "messages[{i}]: each message is {{role: user|assistant|system|tool, content: text}}"
                ),
            );
        };
        let mut msg = json!({"role": role, "content": content});
        if let Some(c) = calls {
            msg["tool_calls"] = c.clone();
        }
        // Ollama's names for what the chat templates read
        for (from, to) in [
            ("thinking", "reasoning_content"),
            ("tool_name", "name"),
            ("tool_call_id", "tool_call_id"),
        ] {
            if let Some(v) = m.get(from).filter(|v| super::pyjson::truthy(v)) {
                msg[to] = v.clone();
            }
        }
        msgs.push(msg);
    }
    if let Err(e) = tools::open_arguments(&mut msgs) {
        return bad(path, &e);
    }
    // Ollama's images: base64 files beside a message's text, read with the last user message's
    let last_user = msgs.iter().rposition(|m| m["role"] == "user");
    let mut files = Vec::new();
    for (i, m) in messages.iter().enumerate() {
        let list = match ollama_images(m.get("images")) {
            Ok(l) => l,
            Err(e) => return bad(path, &format!("messages[{i}]: {e}")),
        };
        if !list.is_empty() && Some(i) != last_user {
            return bad(path, "images are read from the last user message only");
        }
        files.extend(list);
    }
    let images = match decode_images(api, path, &info.id, files).await {
        Ok(x) => x,
        Err(r) => return *r,
    };
    match ollama_request(path, info, sampler, msgs, tools.as_ref()) {
        Ok(mut req) => {
            req.images = images;
            ollama_reply(api, path, req, &info.id, stream, Kind::Chat).await
        }
        Err(r) => *r,
    }
}

async fn ollama_generate(
    api: &CompatApi,
    path: &str,
    body: &Map<String, Value>,
    info: &ModelInfo,
) -> Response {
    let prompt = match body.get("prompt") {
        Some(Value::String(p)) if !p.is_empty() => p.clone(),
        _ => return bad(path, "prompt is required"),
    };
    let (stream, sampler) = match ollama_settings(path, body, info) {
        Ok(x) => x,
        Err(r) => return *r,
    };
    let files = match ollama_images(body.get("images")) {
        Ok(l) => l,
        Err(e) => return bad(path, &e),
    };
    let images = match decode_images(api, path, &info.id, files).await {
        Ok(x) => x,
        Err(r) => return *r,
    };
    let msgs = vec![json!({"role": "user", "content": prompt})];
    match ollama_request(path, info, sampler, msgs, None) {
        Ok(mut req) => {
            req.images = images;
            ollama_reply(api, path, req, &info.id, stream, Kind::Generate).await
        }
        Err(r) => *r,
    }
}

/// An Ollama "images" list: base64 image files.
fn ollama_images(v: Option<&Value>) -> Result<Vec<Vec<u8>>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(a)) => a
            .iter()
            .map(|x| {
                x.as_str()
                    .ok_or_else(|| "images must be base64 strings".to_string())
                    .and_then(media::base64_data)
            })
            .collect(),
        Some(_) => Err("images must be a list".into()),
    }
}

/// Runs the reply and answers as Ollama does: one JSON object, or NDJSON lines as the tokens come
/// with the done line last. A reply that fails before its first token is a 500 with {"error"};
/// one that fails later ends the stream with an {"error"} line. The calls of a reply to a request
/// with tools come in one line before the done line.
async fn ollama_reply(
    api: &CompatApi,
    path: &str,
    req: ChatRequest,
    model: &str,
    stream: bool,
    kind: Kind,
) -> Response {
    let tools = req.tools.clone();
    let mut h = match api.service.start(req) {
        Ok(h) => h,
        Err(e) => return refused(path, &e),
    };
    let guard = CancelOnDrop(h.cancel.clone());
    if !stream {
        return match collect(&mut h).await {
            Ok((streamed, r)) => {
                drop(guard);
                let mut text = result_text(&r);
                if text.is_empty() {
                    text = streamed;
                }
                let said = match &tools {
                    Some(t) => {
                        let (text, thinking, calls) = read_reply(t, &text);
                        let calls = result_calls(&r).unwrap_or(calls);
                        vec![
                            Said::Text(text),
                            Said::Thinking(thinking),
                            Said::Calls(calls),
                        ]
                    }
                    None => vec![Said::Text(text)],
                };
                json_response(200, &last(model, kind, &r, &said))
            }
            Err(e) => failed(path, &e),
        };
    }
    struct St {
        h: ChatHandle,
        _guard: CancelOnDrop,
        model: String,
        kind: Kind,
        /// sorts the reply to a request with tools
        reader: Option<ReplyReader>,
        /// a token has come
        begun: bool,
        done: bool,
    }
    impl St {
        /// The next token's lines (none while a call is held), or the end's.
        async fn lines(&mut self) -> Result<Vec<Bytes>, String> {
            let mut said: Vec<Said> = Vec::new();
            let mut end = None;
            loop {
                match next(&mut self.h).await {
                    Event::Token(t, _) if t.is_empty() => {}
                    Event::Token(t, _) => {
                        self.begun = true;
                        match self.reader.as_mut() {
                            Some(r) => said.extend(r.push(&t).into_iter().map(Said::from)),
                            None => said.push(Said::Text(t)),
                        }
                        break;
                    }
                    Event::Other(_) => {}
                    Event::Error(e) => {
                        self.done = true;
                        return Err(e);
                    }
                    Event::Result(r) => {
                        self.done = true;
                        // a result can carry the text itself, with no tokens before it
                        let whole = (!self.begun).then(|| result_text(&r));
                        match self.reader.take() {
                            Some(mut reader) => {
                                let mut pieces = reader.push(&whole.unwrap_or_default());
                                let (rest, calls) = reader.finish();
                                pieces.extend(rest);
                                said.extend(pieces.into_iter().map(Said::from));
                                let calls = result_calls(&r).unwrap_or(calls);
                                if !calls.is_empty() {
                                    said.push(Said::Calls(calls));
                                }
                            }
                            None => said.extend(whole.map(Said::Text)),
                        }
                        end = Some(line(&last(&self.model, self.kind, &r, &[])));
                        break;
                    }
                }
            }
            let parts = said.into_iter().map(|s| part(&self.model, self.kind, s));
            Ok(parts.chain(end).collect())
        }
    }
    let mut st = St {
        h,
        _guard: guard,
        model: model.to_string(),
        kind,
        reader: tools.as_ref().map(ReplyReader::new),
        begun: false,
        done: false,
    };
    // the status waits for the reply's first token (or its end)
    let first = match st.lines().await {
        Ok(l) => l,
        Err(e) => return failed(path, &e),
    };
    let rest = stream::unfold(st, |mut st| async move {
        if st.done {
            return None;
        }
        let lines = match st.lines().await {
            Ok(l) => l,
            Err(e) => vec![line(&json!({"error": e}))],
        };
        Some((stream::iter(lines), st))
    });
    let body = stream::iter(first)
        .chain(rest.flatten())
        .map(Ok::<Bytes, std::convert::Infallible>);
    http::Response::builder()
        .status(200)
        .header("Content-Type", NDJSON_CONTENT_TYPE)
        .header("Connection", "close")
        .body(Body::from_stream(body))
        .unwrap_or_else(|_| Response::new(Body::empty()))
}
