// SPDX-License-Identifier: AGPL-3.0-only
//! The Brahma multiplexer (experimental): one prompt over a stack of the node's
//! MoE models.
//!
//! The chat page's model picker lists it under Experimental. A chat that names it runs on every
//! model this node hosts, smallest first:
//!
//! 1. the smallest model streams its reply, so the first token comes as fast as this node can
//!    make one;
//! 2. when that draft is complete, the larger models start on the same conversation. Not sooner:
//!    every model's attention runs on this node, and a larger model running beside the draft
//!    slowed it from 10 tokens a second to under 1 (Granite 1B beside Qwen1.5 MoE, M4 Max);
//! 3. each larger model's reply replaces the one on screen as it arrives (`{"type": "revise"}`;
//!    the chat page wipes the old text into the new), unless a larger model's reply is already
//!    shown.
//!
//! A model that fails or runs out of time drops out. A node with one model answers as usual. The
//! chat gets `{"type": "mux_report", "report": {"tiers", "total_ms"}}` before its result.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::sync::mpsc as tmpsc;

use super::orchestra::{self, Out};
use super::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};

pub const MODEL_ID: &str = "Brahma-multiplexer-v0.1-exp";
/// per model: a large model writing a full reply on a slow node passed 180 s
pub const TIMEOUT: Duration = Duration::from_secs(600);
/// how often the run looks at whether its chat was stopped
const POLL: Duration = Duration::from_millis(50);

/// One tier's reply: `(tier, cancel)` -> its result.
pub type TierFn = Arc<dyn Fn(usize, &Arc<AtomicBool>) -> Result<Value, String> + Send + Sync>;

/// The models to multiplex over, smallest first (by the size of their files, which their experts
/// make up); [""] (the node's one model) when it lists none.
pub fn tiers(models: &[ModelInfo]) -> Vec<String> {
    if models.is_empty() {
        return vec![String::new()];
    }
    let mut m: Vec<&ModelInfo> = models.iter().collect();
    m.sort_by_key(|x| x.bytes);
    m.into_iter().map(|x| x.id.clone()).collect()
}

fn shown_name(m: &str) -> &str {
    if m.is_empty() {
        "primary"
    } else {
        m
    }
}

/// What one tier's run came to.
struct Done {
    tier: usize,
    status: String,
    out: Option<Value>,
    ms: i64,
}

/// The draft is in (tier 0 ended, however it ended): the larger tiers may start.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.cv.notify_all();
    }

    /// Waits until open; false when `quit` says to give up first.
    fn wait(&self, quit: &dyn Fn() -> bool) -> bool {
        let mut g = self.open.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if *g {
                return true;
            }
            if quit() {
                return false;
            }
            g = self
                .cv
                .wait_timeout(g, POLL)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }
}

/// Runs one tier of the stack: `generate(tier, cancel)` is its reply. Tier 0 opens the gate when
/// it ends; the others wait for it, outside their own time limit.
#[allow(clippy::too_many_arguments)]
fn tier(
    i: usize,
    gate: Arc<Gate>,
    stopped: Arc<Vec<AtomicBool>>,
    finished: Arc<Vec<AtomicBool>>,
    stop: Arc<AtomicBool>,
    timeout: Duration,
    generate: TierFn,
    tx: mpsc::Sender<Done>,
) {
    let quit = || stopped[i].load(Ordering::Relaxed) || stop.load(Ordering::Relaxed);
    let send = |d: Done| {
        finished[i].store(true, Ordering::Relaxed);
        let _ = tx.send(d);
    };
    let not_needed = || Done {
        tier: i,
        status: "not needed".into(),
        out: None,
        ms: 0,
    };
    if i > 0 && !gate.wait(&quit) {
        send(not_needed());
        return;
    }
    let step = {
        let g = generate.clone();
        orchestra::Step::spawn(timeout, move |cancel| g(i, &cancel))
    };
    let cancel = step.cancel.clone();
    let watch_stop = Arc::new(AtomicBool::new(false));
    // the step's own wait watches the chat's stop; this tier's own stop (a larger model is
    // already shown) is passed on to it here
    {
        let (stopped, w, c) = (stopped.clone(), watch_stop.clone(), cancel.clone());
        std::thread::spawn(move || {
            while !w.load(Ordering::Relaxed) {
                if stopped[i].load(Ordering::Relaxed) {
                    c.store(true, Ordering::Relaxed);
                    return;
                }
                std::thread::sleep(POLL);
            }
        });
    }
    let r = step.wait(&stop);
    // the watcher ends at its next look; the tier's answer does not wait for it
    watch_stop.store(true, Ordering::Relaxed);
    if i == 0 && !stop.load(Ordering::Relaxed) {
        gate.open();
    }
    match r {
        _ if stopped[i].load(Ordering::Relaxed) => send(not_needed()),
        Ok((status, out, ms)) => send(Done {
            tier: i,
            status,
            out,
            ms,
        }),
        // the chat was stopped: the run ends without this tier
        Err(orchestra::Stopped) => send(not_needed()),
    }
}

/// Multiplexes one conversation over `stack` (models, smallest first). `generate(tier, cancel)`
/// runs that tier's model (tier 0 streams to the chat); `emit` sends the chat an event; `stop`
/// is the chat's own. Returns (the shown reply's result, the report).
pub fn run(
    stack: &[String],
    generate: TierFn,
    emit: &dyn Fn(Value),
    timeout: Duration,
    stop: Arc<AtomicBool>,
) -> Result<(Value, Value), String> {
    let t0 = Instant::now();
    let n = stack.len();
    let gate = Arc::new(Gate::default());
    let stopped: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
    let finished: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
    let (tx, rx) = mpsc::channel();
    for i in 0..n {
        let (g, s, f, st, gen, tx) = (
            gate.clone(),
            stopped.clone(),
            finished.clone(),
            stop.clone(),
            generate.clone(),
            tx.clone(),
        );
        std::thread::Builder::new()
            .name("mux-tier".into())
            .spawn(move || tier(i, g, s, f, st, timeout, gen, tx))
            .map_err(|e| format!("no thread for a tier: {e}"))?;
    }
    drop(tx);
    let mut rows: Vec<Value> = stack
        .iter()
        .enumerate()
        .map(|(i, m)| {
            json!({"model": shown_name(m), "tier": i, "status": "running", "ms": 0, "chars": 0,
                   "shown": false})
        })
        .collect();
    let mut shown: Option<usize> = None;
    let mut fin: Option<Value> = None;
    let mut ttft: Option<Value> = None;
    // tier 0 first, then the rest as they end
    let mut early: HashMap<usize, Done> = HashMap::new();
    let stop_all = |stopped: &[AtomicBool]| {
        for s in stopped {
            s.store(true, Ordering::Relaxed);
        }
    };
    let mut next = |want_first: bool| -> Result<Done, String> {
        if want_first {
            if let Some(d) = early.remove(&0) {
                return Ok(d);
            }
        } else if let Some(&k) = early.keys().next() {
            return Ok(early.remove(&k).expect("a buffered tier"));
        }
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err("the chat was stopped".to_string());
            }
            match rx.recv_timeout(POLL) {
                Ok(d) if want_first && d.tier != 0 => {
                    early.insert(d.tier, d);
                }
                Ok(d) => return Ok(d),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("a tier ended without an answer".to_string())
                }
            }
        }
    };
    let mut out = Ok(());
    for k in 0..n {
        let d = match next(k == 0) {
            Ok(d) => d,
            Err(e) => {
                out = Err(e);
                break;
            }
        };
        let i = d.tier;
        let text = match (&d.out, d.status.as_str()) {
            (Some(r), "ok") => orchestra::text_of(r),
            _ => String::new(),
        };
        rows[i]["status"] = json!(d.status);
        rows[i]["ms"] = json!(d.ms);
        rows[i]["chars"] = json!(text.chars().count());
        if i == 0 && !text.trim().is_empty() {
            shown = Some(0);
            ttft = d.out.as_ref().and_then(|r| r.get("ttft_s").cloned());
            fin = d.out;
            rows[0]["shown"] = json!(true);
        } else if !text.trim().is_empty() && shown.map_or(true, |s| i > s) {
            let same = fin
                .as_ref()
                .is_some_and(|f| orchestra::text_of(f).trim() == text.trim());
            shown = Some(i);
            fin = d.out;
            rows[i]["shown"] = json!(true);
            for s in stopped.iter().take(i).skip(1) {
                // a smaller model's reply would not be shown now
                s.store(true, Ordering::Relaxed);
            }
            if same {
                rows[i]["status"] = json!("ok, same text");
                continue;
            }
        } else {
            continue;
        }
        let from = shown.map_or(0, |s| s + 1);
        let pending: Vec<&str> = (from..n)
            .filter(|&j| !finished[j].load(Ordering::Relaxed))
            .map(|j| stack[j].as_str())
            .collect();
        if i > 0 || !pending.is_empty() {
            // a draft with nothing behind it is the answer: no event
            let mut ev = json!({"type": if i > 0 { "revise" } else { "mux" },
                                "model": shown_name(&stack[i]), "tier": i, "pending": pending});
            if i > 0 {
                ev["text"] = json!(text);
            }
            emit(ev);
        }
    }
    stop_all(&stopped);
    out?;
    let Some(mut r) = fin else {
        let why: Vec<String> = rows
            .iter()
            .map(|r| {
                format!(
                    "{} {}",
                    r["model"].as_str().unwrap_or(""),
                    r["status"].as_str().unwrap_or("")
                )
            })
            .collect();
        return Err(format!("no model produced an answer: {}", why.join("; ")));
    };
    if let Some(t) = ttft {
        // the first token the reader saw was the draft's
        r["ttft_s"] = t;
    }
    let report = json!({"tiers": rows, "total_ms": orchestra::ms(t0.elapsed())});
    Ok((r, report))
}

/// The multiplexer as a chat over the node's models.
pub struct Mux {
    service: Arc<dyn ChatService>,
    timeout: Duration,
}

impl Mux {
    pub fn new(service: Arc<dyn ChatService>) -> Mux {
        Mux {
            service,
            timeout: TIMEOUT,
        }
    }

    /// Each model's time limit (TIMEOUT).
    pub fn with_timeout(mut self, t: Duration) -> Mux {
        self.timeout = t;
        self
    }
}

impl ChatService for Mux {
    fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
        if !req.images.is_empty() {
            // its passes read text only: the images would be dropped unseen
            return Err(ChatError::Bad(orchestra::NO_IMAGES.into()));
        }
        let stack = tiers(&self.service.models());
        let (tx, rx) = tmpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = Out::new(tx);
        let (service, timeout, stop) = (self.service.clone(), self.timeout, cancel.clone());
        std::thread::Builder::new()
            .name("mux".into())
            .spawn(move || {
                let messages = req.messages.clone().unwrap_or_default();
                let models = stack.clone();
                let o = out.clone();
                let generate: TierFn = Arc::new(move |i: usize, cancel: &Arc<AtomicBool>| {
                    orchestra::generate(
                        service.as_ref(),
                        &req,
                        &models[i],
                        messages.clone(),
                        req.max_new,
                        (i == 0).then_some(&o),
                        cancel,
                    )
                });
                match run(&stack, generate, &|ev| out.send(ev), timeout, stop) {
                    Ok((r, report)) => {
                        out.send(json!({"type": "mux_report", "report": report}));
                        out.result(&r);
                    }
                    Err(e) => out.error(&e),
                }
            })
            .map_err(|e| ChatError::Busy(format!("no thread for the chat: {e}")))?;
        Ok(ChatHandle { events: rx, cancel })
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.service.models()
    }

    fn load(&self, model: Option<&str>) -> Load {
        self.service.load(model)
    }

    fn node_id(&self) -> u32 {
        self.service.node_id()
    }
}
