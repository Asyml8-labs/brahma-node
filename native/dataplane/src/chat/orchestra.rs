// SPDX-License-Identifier: AGPL-3.0-only
//! What the node's orchestrated chats share (the layer cake, layers.rs; the multiplexer,
//! mux.rs): one reply on one of the node's models run to its end as a step of a larger answer,
//! a step run on its own thread with a time limit, and the stream of events the chat page reads.
//!
//! Each orchestrated chat is a `ChatService` over the node's own: it starts like any reply, and
//! its events are the shown model's (prefill, token), its own (revise, mux, a report), then one
//! result. The steps it runs are replies sent with `knowledge: false`, so the knowledge layer
//! reads only the answer the chat shows (from the page, never a draft).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use tokio::sync::mpsc as tmpsc;

use super::knowledge::Knowledge;
use super::layers::MeshAsk;
use super::{ChatRequest, ChatService};

/// How often a waiting step looks at whether its chat was stopped.
const POLL: Duration = Duration::from_millis(50);

/// What the layer cake reads besides the node's models.
#[derive(Clone, Default)]
pub struct Orchestra {
    /// the node's knowledge store (the reasoner layer), when --knowledge is on
    pub knowledge: Option<Arc<Knowledge>>,
    /// partner meshes, through the Python node's mesh link (mesh layers)
    pub mesh: Option<Arc<dyn MeshAsk>>,
    /// BRAHMA_HOME, where layers.json is
    pub home: Option<PathBuf>,
}

/// Where an orchestrated chat's events go.
#[derive(Clone)]
pub struct Out {
    tx: tmpsc::UnboundedSender<Value>,
}

impl Out {
    pub fn new(tx: tmpsc::UnboundedSender<Value>) -> Out {
        Out { tx }
    }

    pub fn send(&self, ev: Value) {
        let _ = self.tx.send(ev);
    }

    /// The chat's result (the shown reply's), without its "model": the page names the mode
    /// itself, and the report names every model that ran.
    pub fn result(&self, r: &Value) {
        let mut m = r.as_object().cloned().unwrap_or_default();
        m.remove("model");
        m.insert("type".into(), json!("result"));
        self.send(Value::Object(m));
    }

    pub fn error(&self, e: &str) {
        self.send(json!({"type": "error", "error": e}));
    }
}

/// Why an orchestrated chat with images is refused: the layer cake's and the multiplexer's passes
/// read text only.
pub const NO_IMAGES: &str = "the layer cake and the multiplexer read text only: no images";

/// One reply on one of the node's models, run to its end: its result dict. `stream`: its events
/// go to `out` as they come (the reply the chat shows); otherwise the reply is a quiet draft (no
/// probe, no logit lens). `cancel` stops it at its next token.
pub fn generate(
    service: &dyn ChatService,
    base: &ChatRequest,
    model: &str,
    messages: Vec<Value>,
    max_new: Option<usize>,
    stream: Option<&Out>,
    cancel: &Arc<AtomicBool>,
) -> Result<Value, String> {
    let mut req = ChatRequest {
        messages: Some(messages),
        prompt: String::new(),
        max_new,
        temperature: base.temperature,
        seed: base.seed,
        model: if model.is_empty() {
            None
        } else {
            Some(model.to_string())
        },
        privacy_mode: base.privacy_mode.clone(),
        cache_scope: base.cache_scope.clone(),
        probe: base.probe,
        lens: base.lens,
        fallback: true,
        knowledge: false,
        ..ChatRequest::default()
    };
    if stream.is_none() {
        req.probe = false;
        req.lens = 0;
    }
    let mut h = service.start(req).map_err(|e| e.to_string())?;
    // the chat's stop reaches the reply while this thread waits for its events
    let done = Arc::new(AtomicBool::new(false));
    {
        let (done, cancel, mine) = (done.clone(), cancel.clone(), h.cancel.clone());
        std::thread::Builder::new()
            .name("chat-step".into())
            .spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    if cancel.load(Ordering::Relaxed) {
                        mine.store(true, Ordering::Relaxed);
                        return;
                    }
                    std::thread::sleep(POLL);
                }
            })
            .map_err(|e| format!("no thread for the step: {e}"))?;
    }
    let out = loop {
        let Some(ev) = h.events.blocking_recv() else {
            break Err("the reply ended without a result".to_string());
        };
        match ev.get("type").and_then(Value::as_str) {
            Some("result") => {
                let mut m: Map<String, Value> = ev.as_object().cloned().unwrap_or_default();
                m.remove("type");
                break Ok(Value::Object(m));
            }
            Some("error") => {
                break Err(ev
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("the reply failed")
                    .to_string())
            }
            _ => {
                if let Some(o) = stream {
                    o.send(ev);
                }
            }
        }
    };
    done.store(true, Ordering::Relaxed);
    out
}

/// A reply's text ("" when it has none).
pub fn text_of(r: &Value) -> String {
    r.get("text")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string()
}

/// Python's round(x) to an integer (half to even), for the reports' milliseconds.
pub fn ms(d: Duration) -> i64 {
    (d.as_secs_f64() * 1e3).round_ties_even() as i64
}

/// A step's time limit; a nonsensical one (negative, NaN) ends it at once.
pub fn limit(seconds: f64) -> Duration {
    if seconds.is_finite() && seconds > 0.0 {
        Duration::from_secs_f64(seconds.min(1e9))
    } else {
        Duration::ZERO
    }
}

/// The chat an orchestrated step belonged to was stopped (its reader is gone).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stopped;

/// One step on its own thread, with a time limit.
pub struct Step<T> {
    rx: mpsc::Receiver<Result<T, String>>,
    pub cancel: Arc<AtomicBool>,
    t0: Instant,
    limit: Duration,
}

impl<T: Send + 'static> Step<T> {
    pub fn spawn(
        limit: Duration,
        f: impl FnOnce(Arc<AtomicBool>) -> Result<T, String> + Send + 'static,
    ) -> Step<T> {
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let c = cancel.clone();
        let spawned = std::thread::Builder::new()
            .name("chat-step".into())
            .spawn(move || {
                let _ = tx.send(f(c));
            });
        if let Err(e) = spawned {
            let (tx, rx2) = mpsc::channel();
            let _ = tx.send(Err(format!("no thread for the step: {e}")));
            return Step {
                rx: rx2,
                cancel,
                t0: Instant::now(),
                limit,
            };
        }
        Step {
            rx,
            cancel,
            t0: Instant::now(),
            limit,
        }
    }

    /// Waits for the step: ("ok", Some(out), ms), ("timeout", None, ms) or ("error: why", None,
    /// ms). A step past its limit, or whose chat `stop` ended, is cancelled; Err when `stop`
    /// was set (the chat is gone).
    pub fn wait(self, stop: &AtomicBool) -> Result<(String, Option<T>, i64), Stopped> {
        let deadline = self.t0 + self.limit;
        loop {
            if stop.load(Ordering::Relaxed) {
                self.cancel.store(true, Ordering::Relaxed);
                return Err(Stopped);
            }
            let now = Instant::now();
            if now >= deadline {
                self.cancel.store(true, Ordering::Relaxed);
                return Ok(("timeout".into(), None, ms(self.t0.elapsed())));
            }
            match self.rx.recv_timeout((deadline - now).min(POLL)) {
                Ok(Ok(v)) => return Ok(("ok".into(), Some(v), ms(self.t0.elapsed()))),
                Ok(Err(e)) => {
                    let status: String = format!("error: {e}").chars().take(300).collect();
                    return Ok((status, None, ms(self.t0.elapsed())));
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => {
                    return Ok((
                        "error: the step ended without an answer".into(),
                        None,
                        ms(self.t0.elapsed()),
                    ))
                }
            }
        }
    }
}
