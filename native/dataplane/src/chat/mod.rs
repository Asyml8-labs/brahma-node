// SPDX-License-Identifier: AGPL-3.0-only
//! Chats on the Rust node: one token loop (brahma-engine's `gen::Generator`) behind one service.
//!
//! Everything that starts a reply goes through `ChatService`: the chat page's /api/chat, the
//! OpenAI-style /v1 routes and the Ollama routes (chatapi.rs), a chat another LAN member hands this
//! node (chatplace.rs: chat_start / chat_events / chat_cancel), and the Python features not ported
//! yet (read-ahead, benchmarks), which reach it over Control the same way. The layer cake
//! (layers.rs) and the multiplexer (mux.rs) are services over it; facts are read out of finished
//! replies by knowledge.rs.
//!
//! Requests and events are JSON with the shapes the Python engine used (hfengine.generate's
//! keywords and on_event dicts), so the pages, apps and API clients see the same objects.

pub mod knowledge;
pub mod layers;
pub mod media;
pub mod mesh;
pub mod mux;
pub mod node;
pub mod ops;
pub mod orchestra;
pub mod privacy;
pub mod probe;
pub mod reason;
pub mod sqlite;
pub mod verify;
pub mod window;

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use brahma_engine::image::Rgb;
use serde_json::Value;
use tokio::sync::mpsc;

/// What one reply generates with: hfengine.generate's keywords. Unknown keys are ignored;
/// `messages` (OpenAI-style list) or `prompt` (raw text) is required.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub messages: Option<Vec<Value>>,
    pub prompt: String,
    /// the most tokens the reply may have; None: until the model ends it or its context is full
    pub max_new: Option<usize>,
    /// None: the model's own default (generation_config.json, else effort defaults)
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f64>,
    pub seed: u64,
    /// which model (multimodel); None: the node's primary
    pub model: Option<String>,
    /// strings that end the reply; the text ends before the first one and `stop` is "stop"
    pub stop: Vec<String>,
    /// OpenAI function specs, rendered by the chat template
    pub tools: Option<Value>,
    /// continue the last assistant message instead of starting a new one
    pub resume: bool,
    pub privacy_mode: String,
    /// whose prompts' K/V may be reused (an account id, "owner" for the local user)
    pub cache_scope: String,
    pub probe: bool,
    pub lens: u32,
    /// false keeps the chat on the model asked for however long it waits
    pub fallback: bool,
    /// the reply also carries prompt_ids and token_ids
    pub token_ids: bool,
    /// images the model reads itself (its vision tower: `ChatService::reads_images`), placed
    /// before the text of the last user message (of the prompt, for a raw prompt). JSON:
    /// `"images": [{"width", "height", "rgb": base64 of the RGB bytes}]`.
    pub images: Vec<Rgb>,
    /// the finished chat is read for facts (knowledge.rs; when the node keeps knowledge). False
    /// for the knowledge layer's own passes and for the drafts of orchestrated chats.
    pub knowledge: bool,
    /// the reply answers from Brahma's own facts: it ends where it would say a sentence again
    /// (brahma-engine's about::said_twice)
    pub facts: bool,
}

impl ChatRequest {
    /// From the JSON object hfengine.generate took as keywords (and chat_start carries).
    pub fn from_json(v: &Value) -> Result<ChatRequest, ChatError> {
        let o = v
            .as_object()
            .ok_or_else(|| ChatError::Bad("a chat request is a JSON object".into()))?;
        let f = |k: &str| o.get(k).and_then(Value::as_f64);
        let u = |k: &str| o.get(k).and_then(Value::as_u64);
        let s = |k: &str| o.get(k).and_then(Value::as_str).map(str::to_string);
        let b = |k: &str, d: bool| o.get(k).and_then(Value::as_bool).unwrap_or(d);
        let messages = match o.get("messages") {
            None | Some(Value::Null) => None,
            Some(Value::Array(a)) => Some(a.clone()),
            Some(_) => return Err(ChatError::Bad("messages must be a list".into())),
        };
        let prompt = s("prompt").unwrap_or_default();
        if messages.is_none() && prompt.is_empty() {
            return Err(ChatError::Bad("messages or prompt is required".into()));
        }
        let stop = match o.get("stop") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::String(x)) => vec![x.clone()],
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| ChatError::Bad("stop must be strings".into()))
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(ChatError::Bad("stop must be a string or a list".into())),
        };
        let images = match o.get("images") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(a)) => a.iter().map(image_of).collect::<Result<_, _>>()?,
            Some(_) => return Err(ChatError::Bad("images must be a list".into())),
        };
        Ok(ChatRequest {
            messages,
            prompt,
            max_new: u("max_new").map(|n| n as usize),
            temperature: f("temperature"),
            top_p: f("top_p"),
            top_k: u("top_k").map(|x| x as usize),
            repetition_penalty: f("repetition_penalty"),
            seed: u("seed").unwrap_or(0),
            model: s("model").filter(|m| !m.is_empty()),
            stop,
            tools: o.get("tools").filter(|t| !t.is_null()).cloned(),
            resume: b("resume", false),
            privacy_mode: s("privacy_mode").unwrap_or_else(|| "private".into()),
            cache_scope: s("cache_scope").unwrap_or_else(|| "owner".into()),
            probe: b("probe", false),
            lens: u("lens").unwrap_or(0) as u32,
            fallback: b("fallback", true),
            token_ids: b("token_ids", false),
            images,
            knowledge: b("knowledge", true),
            facts: b("facts", false),
        })
    }
}

/// One image of a request's JSON: {"width", "height", "rgb": base64}.
pub(crate) fn image_of(v: &Value) -> Result<Rgb, ChatError> {
    use base64::Engine as _;
    let bad = |why: &str| ChatError::Bad(format!("images: {why}"));
    let n = |k: &str| {
        v.get(k)
            .and_then(Value::as_u64)
            .filter(|&x| x > 0 && x <= media::MAX_SIDE as u64)
            .map(|x| x as usize)
            .ok_or_else(|| {
                bad(&format!(
                    "each image takes a {k} from 1 to {}",
                    media::MAX_SIDE
                ))
            })
    };
    let (w, h) = (n("width")?, n("height")?);
    let rgb = v
        .get("rgb")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("each image takes its RGB bytes as base64 (rgb)"))?;
    let rgb = base64::engine::general_purpose::STANDARD
        .decode(rgb)
        .map_err(|_| bad("rgb is not valid base64"))?;
    Rgb::new(w, h, rgb).map_err(|e| bad(&e.0))
}

/// An image as `ChatRequest::from_json` reads it back.
pub fn image_json(img: &Rgb) -> Value {
    use base64::Engine as _;
    serde_json::json!({"width": img.width, "height": img.height,
        "rgb": base64::engine::general_purpose::STANDARD.encode(&img.rgb)})
}

/// A reply in progress. `events` carries hfengine's on_event dicts in order
/// ({"type": "prefill", ...}, {"type": "token", "text", "id", "step", "ms", "calls"}, ...) and
/// ends with exactly one {"type": "result", ...} holding hfengine.generate's return dict
/// (text, prompt_tokens, cached_tokens, new_tokens, ttft_s, token_latency_s, elapsed_s, stop,
/// node, model, privacy) or one {"type": "error", "error": "..."}; then the channel closes.
pub struct ChatHandle {
    pub events: mpsc::UnboundedReceiver<Value>,
    /// set to stop the reply at its next token; the result's stop is then "cancel"
    pub cancel: Arc<AtomicBool>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChatError {
    /// a bad request (HTTP 400)
    Bad(String),
    /// no such model (HTTP 404)
    NoModel(String),
    /// the node can't take it now: no model loaded, or every slot busy (HTTP 503)
    Busy(String),
}

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChatError::Bad(s) | ChatError::NoModel(s) | ChatError::Busy(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for ChatError {}

/// A model this node can chat with (/v1/models, /api/tags).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    /// the model folder
    pub path: String,
    pub primary: bool,
    pub bytes: u64,
    /// arch.json's model_type ("qwen3_moe", ...)
    pub family: String,
}

/// How busy this node is as a token node (chatplace.load_of).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Load {
    pub active: usize,
    pub in_pass: usize,
    pub queued: usize,
}

impl Load {
    pub fn score(&self) -> usize {
        self.active + self.in_pass + self.queued
    }
}

pub trait ChatService: Send + Sync {
    /// Starts a reply on this node (never forwarded: placement is chatplace.rs's).
    fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError>;
    fn models(&self) -> Vec<ModelInfo>;
    /// The model variants this node's owner accepted (brahma/variants.py). A chat names one as its
    /// model. `models` leaves them out, so nothing picks, advertises or forwards to one.
    fn variants(&self) -> Vec<String> {
        Vec::new()
    }
    fn load(&self, model: Option<&str>) -> Load;
    /// False when the primary's chats run on another computer (chatplace.rs `Biggest`): this one
    /// then takes no other computer's chats.
    fn runs_here(&self) -> bool {
        true
    }
    /// This node's id (the result's "node").
    fn node_id(&self) -> u32;
    /// How much of `req`'s prompt (0.0 to 1.0) this node's prefix cache holds for the request's
    /// cache scope: chat placement keeps such a chat here (chatplace.CACHED_SHARE). May tokenize
    /// the prompt, so callers run it off the async threads. A service without a prefix cache
    /// holds none.
    fn cached_share(&self, _req: &ChatRequest) -> f64 {
        0.0
    }
    /// A model's prompt-prefix cache counters (hits, misses), for /metrics and /v1/models; None
    /// when the model keeps none.
    fn prefix_cache(&self, _model: &str) -> Option<(u64, u64)> {
        None
    }
    /// The model (None: the primary) reads images itself (a vision tower), so a chat's images
    /// go into `ChatRequest::images`. A service that runs no such model reads none.
    fn reads_images(&self, _model: Option<&str>) -> bool {
        false
    }
    /// The model's (None: the primary's) chat template teaches a tool-call format the reply
    /// parser reads, so it takes `ChatRequest::tools`.
    fn calls_tools(&self, _model: Option<&str>) -> bool {
        false
    }
    /// How many tokens `text` is in the model's (None: the primary's) tokenizer, no special
    /// tokens added: the chat page fits attached text into the context with it. None: the
    /// service has no tokenizer at hand (the page then estimates).
    fn count_tokens(&self, _model: Option<&str>, _text: &str) -> Option<usize> {
        None
    }
    /// The model's (None: the primary's) context window: the tokens a prompt and its reply may
    /// have together. None: the service doesn't know it.
    fn max_length(&self, _model: Option<&str>) -> Option<usize> {
        None
    }
}
