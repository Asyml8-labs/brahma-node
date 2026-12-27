// SPDX-License-Identifier: AGPL-3.0-only
//! The node's chat HTTP APIs, over `ChatService` (chat/mod.rs):
//!
//! * `compat`: the compatible API listener (brahma/compat): OpenAI's `/v1/models` and
//!   `/v1/chat/completions`, Ollama's `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
//!   `/api/chat` and `/api/generate`, and `/metrics`. `serve_compat` runs it on its own port
//!   (`brahma-expertd --compat ADDR`).
//! * `page`: the chat page's `POST /api/chat` (an SSE stream of the reply's events), as a Router
//!   the dashboard mounts. What a request needs before it can run (effort, tools, the model it
//!   names, attachments, the camera, connectors, the room, voice, plugins) is a `ChatPrep`;
//!   `context` frames what is attached, `senses` asks the node's own subsystems for it, and
//!   `speak` reads a reply aloud while it streams.
//!
//! The JSON, SSE and NDJSON these send are the shapes the Python listeners sent, so the chat page,
//! the apps and API clients see the same objects.

pub mod compat;
pub mod context;
pub mod effort;
mod fixed;
pub mod page;
pub mod pyjson;
pub mod senses;
pub mod speak;
pub mod tools;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use serde_json::{Map, Value};

use crate::chat::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};

pub use compat::{compat_router, local_routes, serve_compat, start_compat, CompatApi, Listening};
pub use page::{
    attach_routes, chat_routes, Caller, ChatPage, ChatPrep, DefaultPrep, LiveView, PrepError,
    Prepared,
};

/// A `ChatService` that is there from the node's start and serves once the model is in: the API
/// listeners bind at once (a taken port shows up front), the model folder opens after. Until
/// `set` every chat is refused as Busy (HTTP 503) and no model is listed.
#[derive(Clone, Default)]
pub struct ChatSlot {
    inner: Arc<RwLock<Option<Arc<dyn ChatService>>>>,
}

impl ChatSlot {
    pub fn new() -> ChatSlot {
        ChatSlot::default()
    }

    pub fn set(&self, service: Option<Arc<dyn ChatService>>) {
        *self.inner.write().unwrap_or_else(|e| e.into_inner()) = service;
    }

    pub fn get(&self) -> Option<Arc<dyn ChatService>> {
        self.inner.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

impl ChatService for ChatSlot {
    fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
        match self.get() {
            Some(s) => s.start(req),
            None => Err(ChatError::Busy(
                "no model is loaded on this node yet".into(),
            )),
        }
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.get().map(|s| s.models()).unwrap_or_default()
    }

    fn variants(&self) -> Vec<String> {
        self.get().map(|s| s.variants()).unwrap_or_default()
    }

    fn load(&self, model: Option<&str>) -> Load {
        self.get().map(|s| s.load(model)).unwrap_or_default()
    }

    fn node_id(&self) -> u32 {
        self.get().map(|s| s.node_id()).unwrap_or(0)
    }

    fn prefix_cache(&self, model: &str) -> Option<(u64, u64)> {
        self.get().and_then(|s| s.prefix_cache(model))
    }

    fn cached_share(&self, req: &ChatRequest) -> f64 {
        self.get().map_or(0.0, |s| s.cached_share(req))
    }

    fn reads_images(&self, model: Option<&str>) -> bool {
        self.get().is_some_and(|s| s.reads_images(model))
    }

    fn calls_tools(&self, model: Option<&str>) -> bool {
        self.get().is_some_and(|s| s.calls_tools(model))
    }

    fn count_tokens(&self, model: Option<&str>, text: &str) -> Option<usize> {
        self.get().and_then(|s| s.count_tokens(model, text))
    }

    fn max_length(&self, model: Option<&str>) -> Option<usize> {
        self.get().and_then(|s| s.max_length(model))
    }
}

/// Stops a reply when whoever waits for it goes away: a closed tab, a client that hung up. Set on
/// drop; setting it after the reply ended changes nothing.
pub struct CancelOnDrop(pub Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// One event of a reply, sorted out.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// a token's text ({"type": "token", "text": ...}); the whole event in `1`
    Token(String, Value),
    /// any other progress event (prefill, ...)
    Other(Value),
    /// the reply's result dict (text, prompt_tokens, new_tokens, stop, ...)
    Result(Map<String, Value>),
    Error(String),
}

/// What `ChatHandle.events` carried: the result event holds the result dict's keys next to
/// "type" (or under "result").
pub fn event(ev: Value) -> Event {
    let kind = ev.get("type").and_then(Value::as_str).unwrap_or("");
    match kind {
        "token" => {
            let text = ev
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            Event::Token(text, ev)
        }
        "result" => {
            let mut m = match ev {
                Value::Object(m) => m,
                _ => Map::new(),
            };
            if let Some(Value::Object(r)) = m.remove("result") {
                return Event::Result(r);
            }
            m.remove("type");
            Event::Result(m)
        }
        "error" => Event::Error(
            ev.get("error")
                .map(|e| {
                    e.as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| e.to_string())
                })
                .unwrap_or_else(|| "the reply failed".into()),
        ),
        _ => Event::Other(ev),
    }
}

/// The next event of a reply; a channel that closes without a result is an error.
pub async fn next(h: &mut ChatHandle) -> Event {
    match h.events.recv().await {
        Some(ev) => event(ev),
        None => Event::Error("the reply ended without a result".into()),
    }
}

/// A whole reply: the tokens' text joined, and the result. Err with the reply's error.
pub async fn collect(h: &mut ChatHandle) -> Result<(String, Map<String, Value>), String> {
    let mut text = String::new();
    loop {
        match next(h).await {
            Event::Token(t, _) => text.push_str(&t),
            Event::Other(_) => {}
            Event::Result(r) => return Ok((text, r)),
            Event::Error(e) => return Err(e),
        }
    }
}

/// An integer field of a result (0 when absent or not a number).
pub fn int_of(r: &Map<String, Value>, k: &str) -> i64 {
    r.get(k)
        .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|x| x as i64)))
        .unwrap_or(0)
}

/// The reply's text in a result dict: the first non-empty of text, content, generated_text.
pub fn result_text(r: &Map<String, Value>) -> String {
    ["text", "content", "generated_text"]
        .iter()
        .filter_map(|k| r.get(*k).and_then(Value::as_str))
        .find(|s| !s.is_empty())
        .unwrap_or("")
        .to_string()
}

/// A JSON response with a status.
pub fn json_response(status: u16, body: &Value) -> axum::response::Response {
    let data = serde_json::to_vec(body).unwrap_or_default();
    http::Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .header("Content-Length", data.len().to_string())
        .body(axum::body::Body::from(data))
        .unwrap_or_else(|_| axum::response::Response::new(axum::body::Body::empty()))
}
