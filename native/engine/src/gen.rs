// SPDX-License-Identifier: AGPL-3.0-only
//! The node's token loop: every chat on this model, from its prompt to its last token, on one
//! worker thread that owns the chats' sessions.
//!
//! Each turn of the worker is one `Model::forward` over every decoding chat's next token and at
//! most one chunk of one chat's prompt. A decode step costs about one round of expert calls per
//! layer whatever its row count, so chats that decode together share each round instead of
//! queueing for it, and the engine gives each row exactly what it gives alone, so a chat's text
//! does not depend on who else is decoding.
//!
//! Prompts are scheduled the way brahma/promptsched.py did: with nothing else running a prompt
//! runs whole; otherwise it runs in chunks of about `prompt_chunk_ms` of work (tokens from this
//! node's measured prompt speed, slow start until a chunk has been timed), so chats already
//! replying lose at most that long per token. The waiting prompt with the fewest tokens left
//! goes next, and a prompt gains priority for each turn another took, so a long one is never
//! starved.
//!
//! Sampling is per chat (sample.rs: its own seeded Rng and repetition penalty). A chat decoding
//! alone may speculate (draft.rs): its next token and a few guessed ones go through one pass with
//! every row's logits, and each guess is kept while the token sampled at its position is the
//! guess itself. The sampled token is what plain decoding draws there from the same generator, so
//! the text is the text decoded one token at a time, greedy or seeded; a rejected guess's rows are
//! rewound (Model::truncate). Where the text so far suggests no guess, a model with a multi-token
//! prediction head (mtp.rs) makes them, while that measures faster than going without (draft::Pace).
//!
//! A request may carry a `Constraint` (toolgrammar.rs: a tool call's grammar): each token is
//! then drawn as usual and kept only if the constraint allows it, else masked out and drawn again,
//! which samples the allowed tokens in proportion as the unconstrained sampler would; after
//! `REJECTS` refusals the allowed ones among the `SCAN` most likely are worked out directly.
//! Speculation checks each guess against that same constrained draw, so a constrained chat's text
//! is still its one-token-at-a-time text.
//!
//! A request may ask for a probe (the chat page's live view of what fired): its passes then run
//! on their own (the engine probes one session's last row), without speculation, and each token
//! carries the per-layer activations of the pass that produced it, the five most likely tokens
//! and, every `lens` layers, the logit lens's top token.
//!
//! A finished chat's session is kept, keyed by its cache scope, in an LRU bounded in bytes; a
//! later request in the same scope starts from the longest common token prefix (brahma/
//! prefix_cache.py). A session with recurrent state (DeltaNet, qwen4_exp, DeepSeek-V4) can't be
//! cut back, so it is reused only at its full length.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use serde_json::{json, Value};

use crate::draft::{Drafter, Mtp, Pace, Stats as SpecStats, Window, MAX_DRAFT};
use crate::forward::{profiling, RowTag, Rows, Tagged};
use crate::mtp::LAG;
use crate::sample::{self, Params, Rng, Seen};
use crate::{Edit, Image, Item, KvType, LayerProbe, Model, Remote, Session};

/// How a generator runs.
#[derive(Debug, Clone)]
pub struct GenOptions {
    /// the engine's threads per pass
    pub threads: usize,
    /// KV cache precision of new sessions
    pub kv: KvType,
    /// chats decoding or reading their prompt at once; more wait in a queue
    pub max_sessions: usize,
    /// the work one prompt chunk may take while other chats wait (0: prompts always run whole)
    pub prompt_chunk_ms: f64,
    /// bytes of finished sessions kept for prefix reuse (0: off)
    pub prefix_cache_bytes: usize,
    /// most guessed tokens a speculative pass checks (0: no speculation)
    pub speculate: usize,
    /// whether the model's multi-token prediction head guesses too (nothing without `speculate`,
    /// nor for a model that has none)
    pub mtp: Mtp,
}

impl Default for GenOptions {
    fn default() -> Self {
        GenOptions {
            threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
            kv: KvType::F16,
            max_sessions: 8,
            prompt_chunk_ms: 6000.0,
            prefix_cache_bytes: 512 << 20,
            speculate: MAX_DRAFT,
            mtp: Mtp::Auto,
        }
    }
}

/// Which tokens may come next in one chat, beyond what sampling picks (a tool call's grammar,
/// toolgrammar.rs). The worker owns it for the chat's life and tells it every kept token.
pub trait Constraint: Send {
    /// Whether this step is constrained at all (false: drawn as usual, nothing checked). Called
    /// once per draw, before any `allows`.
    fn active(&mut self) -> bool;
    /// Whether token `t` may come next.
    fn allows(&mut self, t: u32) -> bool;
    /// None of the likely tokens is allowed: the step is drawn unconstrained, and the constraint
    /// may stop checking what it was checking (rather than block the loop on the whole vocabulary).
    fn dead(&mut self);
    /// Token `t` was kept (an end token never is).
    fn push(&mut self, t: u32);
    /// A copy in its current state (a cloned Request carries its own).
    fn fork(&self) -> Box<dyn Constraint>;
}

/// Draws refused before a constrained step's allowed set is worked out directly.
pub const REJECTS: usize = 8;
/// The most likely tokens checked when it is; if none is allowed the step is left unconstrained.
pub const SCAN: usize = 256;

/// What fired while computing the logits a token was drawn from (a probing request's tokens).
#[derive(Debug, Clone, PartialEq)]
pub struct Probe {
    /// per layer, in order
    pub layers: Vec<LayerProbe>,
    /// per layer: the logit lens's top token and its probability, every `lens` layers and at the
    /// last one (None between)
    pub lens: Vec<Option<(u32, f32)>>,
    /// the five most likely next tokens and their probabilities (softmax of the logits)
    pub top: Vec<(u32, f32)>,
}

/// One reply to generate.
pub struct Request {
    /// the full prompt's tokens
    pub prompt: Vec<u32>,
    pub params: Params,
    pub seed: u64,
    pub max_new: usize,
    /// end tokens: the reply ends before them (reason "eos")
    pub eos: Vec<u32>,
    /// token sequences that end the reply (reason "stop"); they are not emitted
    pub stop_ids: Vec<Vec<u32>>,
    /// who is asking: prefix reuse never crosses scopes (None: no reuse, nothing kept)
    pub cache_scope: Option<String>,
    /// set from any thread to end the reply at its next step (reason "cancel")
    pub cancel: Arc<AtomicBool>,
    /// the tokens allowed next (None: any)
    pub constraint: Option<Box<dyn Constraint>>,
    /// each token carries the Probe of its pass (not for DeepSeek-V4, whose passes take none)
    pub probe: bool,
    /// with `probe`: the logit lens every this many layers (0: none)
    pub lens: u32,
    /// who the reply's rows belong to, as the remote sees them (`RowTag::chat`): a caller that
    /// keeps per-chat records in its remote gives each reply its own
    pub tag: u64,
    /// the model variant to run (edit.rs); None: the stock model
    pub edit: Option<Arc<Edit>>,
    /// images in the prompt (a model with a vision tower), in row order. Such a prompt is never
    /// served from or kept in the prefix cache (its placeholder tokens are the same for every
    /// image) and is read in one pass (an image's rows are never split across chunks).
    pub images: Vec<PromptImage>,
}

impl Clone for Request {
    fn clone(&self) -> Request {
        Request {
            prompt: self.prompt.clone(),
            params: self.params,
            seed: self.seed,
            max_new: self.max_new,
            eos: self.eos.clone(),
            stop_ids: self.stop_ids.clone(),
            cache_scope: self.cache_scope.clone(),
            cancel: self.cancel.clone(),
            constraint: self.constraint.as_ref().map(|c| c.fork()),
            probe: self.probe,
            lens: self.lens,
            tag: self.tag,
            edit: self.edit.clone(),
            images: self.images.clone(),
        }
    }
}

impl std::fmt::Debug for Request {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Request")
            .field("prompt", &self.prompt.len())
            .field("params", &self.params)
            .field("seed", &self.seed)
            .field("max_new", &self.max_new)
            .field("eos", &self.eos)
            .field("stop_ids", &self.stop_ids)
            .field("cache_scope", &self.cache_scope)
            .field("constraint", &self.constraint.is_some())
            .field("probe", &self.probe)
            .field("lens", &self.lens)
            .field("tag", &self.tag)
            .field("edit", &self.edit.as_ref().map(|e| &e.name))
            .field("images", &self.images.len())
            .finish()
    }
}

/// An image in a prompt: its rows from `row` (each the image token), its merged (t, h, w) grid,
/// and the vision tower's embeddings for them ([t*h*w][hidden], `VisionModel::run`).
#[derive(Debug, Clone, PartialEq)]
pub struct PromptImage {
    pub row: usize,
    pub grid: [usize; 3],
    pub embeds: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// The prompt has been read, once, before the first token: its length and how much of it
    /// came from the prefix cache.
    Prefill { tokens: usize, cached: usize },
    /// A kept token, in order. `ms`: the latency of the step that produced it (the time to the
    /// first token for the first). `probe`: what fired for it, when the request probes.
    Token {
        id: u32,
        step: usize,
        ms: f64,
        probe: Option<Box<Probe>>,
    },
    /// The last event, exactly once.
    Done(Finished),
}

/// How a reply ended, and its counts.
#[derive(Debug, Clone, PartialEq)]
pub struct Finished {
    /// "eos" | "length" | "stop" | "cancel" | "error"
    pub reason: &'static str,
    pub error: Option<String>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub new_tokens: usize,
    pub ttft_s: f64,
    /// per token after the first: the seconds of the step that produced it
    pub token_latency_s: Vec<f64>,
    pub elapsed_s: f64,
    pub prompt_ids: Vec<u32>,
    pub token_ids: Vec<u32>,
    /// this reply's speculation (draft::Stats::summary)
    pub spec: Value,
}

/// What the generator holds now.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Load {
    /// chats admitted (reading their prompt or decoding)
    pub active: usize,
    /// of those, still reading their prompt
    pub in_pass: usize,
    /// waiting for a place (past max_sessions)
    pub queued: usize,
}

/// The token loop's handle: submit requests from any thread; the worker thread stops when
/// shutdown() is called or the generator is dropped.
pub struct Generator {
    shared: Arc<Shared>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

struct Shared {
    st: Mutex<State>,
    cv: Condvar,
}

struct Job {
    req: Request,
    tx: Sender<Event>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Job>,
    stop: bool,
    load: Load,
    c: Counters,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Generator {
    /// Starts the worker thread. `remote`: the routed experts this node doesn't hold.
    pub fn new(
        model: Arc<Model>,
        remote: Option<Arc<dyn Remote + Send + Sync>>,
        o: GenOptions,
    ) -> Generator {
        let shared = Arc::new(Shared {
            st: Mutex::new(State::default()),
            cv: Condvar::new(),
        });
        let sh = shared.clone();
        let w = Worker::new(model, remote, o, shared.clone());
        let handle = std::thread::Builder::new()
            .name("brahma-gen".into())
            .spawn(move || worker(sh, w))
            .expect("spawn the generator's worker thread");
        Generator {
            shared,
            worker: Mutex::new(Some(handle)),
        }
    }

    /// Queues a request; its events arrive on the receiver, ending with one Done.
    pub fn submit(&self, r: Request) -> Receiver<Event> {
        let (tx, rx) = channel();
        let mut st = lock(&self.shared.st);
        if st.stop {
            drop(st);
            let f = finished_early(&r, "error", "the generator is shut down");
            let _ = tx.send(Event::Done(f));
            return rx;
        }
        st.queue.push_back(Job { req: r, tx });
        st.load.queued = st.queue.len();
        drop(st);
        self.shared.cv.notify_all();
        rx
    }

    pub fn load(&self) -> Load {
        lock(&self.shared.st).load
    }

    /// Steps, batched rows, prompt chunks, the prefix cache, speculation and tokens generated.
    pub fn stats(&self) -> Value {
        let st = lock(&self.shared.st);
        st.c.json(st.load)
    }

    /// Ends every chat (reason "cancel") and stops the worker thread.
    pub fn shutdown(&self) {
        lock(&self.shared.st).stop = true;
        self.shared.cv.notify_all();
        if let Some(h) = lock(&self.worker).take() {
            let _ = h.join();
        }
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn finished_early(r: &Request, reason: &'static str, why: &str) -> Finished {
    Finished {
        reason,
        error: Some(why.to_string()),
        prompt_tokens: r.prompt.len(),
        cached_tokens: 0,
        new_tokens: 0,
        ttft_s: 0.0,
        token_latency_s: Vec::new(),
        elapsed_s: 0.0,
        prompt_ids: r.prompt.clone(),
        token_ids: Vec::new(),
        spec: SpecStats::default().summary(),
    }
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    match (p.downcast_ref::<&str>(), p.downcast_ref::<String>()) {
        (Some(s), _) => s.to_string(),
        (_, Some(s)) => s.clone(),
        _ => "unknown panic".into(),
    }
}

fn worker(sh: Arc<Shared>, mut w: Worker) {
    loop {
        let mut admitted = Vec::new();
        {
            let mut st = lock(&sh.st);
            loop {
                if st.stop {
                    let queued: Vec<Job> = st.queue.drain(..).collect();
                    st.load = Load::default();
                    drop(st);
                    for j in queued {
                        let f = finished_early(&j.req, "cancel", "the generator stopped");
                        let _ = j.tx.send(Event::Done(f));
                    }
                    w.end_all("cancel", Some("the generator stopped".into()));
                    return;
                }
                // a request cancelled while it waits ends there
                let mut i = 0;
                while i < st.queue.len() {
                    if st.queue[i].req.cancel.load(Ordering::SeqCst) {
                        let j = st.queue.remove(i).expect("a queued job");
                        let mut f = finished_early(&j.req, "cancel", "");
                        f.error = None;
                        let _ = j.tx.send(Event::Done(f));
                    } else {
                        i += 1;
                    }
                }
                while w.runs.len() + admitted.len() < w.o.max_sessions.max(1) {
                    match st.queue.pop_front() {
                        Some(j) => admitted.push(j),
                        None => break,
                    }
                }
                st.load.queued = st.queue.len();
                if !w.runs.is_empty() || !admitted.is_empty() {
                    break;
                }
                st.load = Load::default();
                st = sh.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        let r = catch_unwind(AssertUnwindSafe(|| {
            if !admitted.is_empty() {
                for j in admitted {
                    w.admit(j);
                }
                // counted before any of their events go out
                w.publish_load();
            }
            w.turn();
        }));
        if let Err(p) = r {
            // a session may be half-written: every chat in flight ends, the next ones run
            w.end_all("error", Some(format!("engine panic: {}", panic_text(&*p))));
        }
        w.publish();
    }
}

// ---------------------------------------------------------------------------------------------
// counters

#[derive(Clone, Default)]
struct Counters {
    requests: u64,
    steps: u64,
    batched_steps: u64,
    rows: u64,
    max_rows: usize,
    decode_rows: u64,
    prompt_chunks: u64,
    prompt_tokens: u64,
    rides: u64,
    /// passes that read more than one chat's prompt, and the most prompts one pass read
    shared_prompts: u64,
    max_prompts: usize,
    split: u64,
    tokens_generated: u64,
    errors: u64,
    pass_errors: u64,
    panics: u64,
    finished: std::collections::BTreeMap<&'static str, u64>,
    spec: SpecStats,
    mtp: Value,
    prefix: Value,
    sched: Value,
}

impl Counters {
    fn json(&self, load: Load) -> Value {
        json!({
            "requests": self.requests,
            "steps": self.steps,
            "batched_steps": self.batched_steps,
            "rows": self.rows,
            "max_rows": self.max_rows,
            "mean_rows": if self.steps > 0 { (self.rows as f64 / self.steps as f64 * 100.0).round() / 100.0 } else { 0.0 },
            "decode_rows": self.decode_rows,
            "prompt_chunks": self.prompt_chunks,
            "prompt_tokens": self.prompt_tokens,
            "rides": self.rides,
            "shared_prompts": self.shared_prompts,
            "max_prompts": self.max_prompts,
            "split": self.split,
            "tokens_generated": self.tokens_generated,
            "errors": self.errors,
            "pass_errors": self.pass_errors,
            "panics": self.panics,
            "finished": self.finished.iter().map(|(k, v)| (k.to_string(), Value::from(*v))).collect::<serde_json::Map<_, _>>(),
            "spec": self.spec.summary(),
            "mtp": self.mtp,
            "prefix": self.prefix,
            "prompts": self.sched,
            "active": load.active,
            "in_pass": load.in_pass,
            "queued": load.queued,
        })
    }
}

// ---------------------------------------------------------------------------------------------
// prompt scheduling (before the Rust port: brahma/promptsched.py)

/// A waiting prompt's priority gain, in tokens, for each turn another took.
const AGE_TOKENS_PER_TURN: f64 = 1024.0;
/// Smaller chunks cost more in per-pass overhead than they save, unless they would take longer
/// than the chunk time.
const MIN_CHUNK: usize = 128;
/// Most prompt rows one pass takes when no chat is replying (several prompts share it);
/// BRAHMA_PROMPT_BATCH_ROWS overrides it (0: one prompt per pass, as before).
fn batch_rows() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("BRAHMA_PROMPT_BATCH_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4096)
    })
}
const RATE_ALPHA: f64 = 0.3;
/// A timed pass with this many prompt rows or more counts toward the prompt speed.
const RATE_TOKENS: usize = 4;
/// Attention scores (heads x rows x positions) one prompt pass may work through per layer. None are
/// kept, so this bounds how long a pass runs, not its memory: a chat that arrives, or a stop, waits
/// for the pass. Smaller passes read a long prompt slower: on an M4 Pro 263 rows of MiniCPM5 15B's
/// experts take 0.69 s and 1,010 take 1.55 s.
const PASS_SCORES: usize = 1 << 30;
/// What a pass may work through however slow the machine, and until its speed is known.
const SLOW_PASS_SCORES: usize = PASS_SCORES / 4;
/// Between the two, a pass takes the rows this machine reads in about this long.
const PASS_SECS: f64 = 5.0;
/// A prompt this short (and at most one chunk's work) runs whole.
const SHORT_TOKENS: usize = 512;
/// Decode steps whose times stand in for the prompt speed before a pass was timed.
const DECODE_SAMPLES: usize = 32;

/// The prompt that reads next, of (index, tokens left, turns passed over): the fewest tokens
/// left, less AGE_TOKENS_PER_TURN per turn another took while it waited; the earlier on a tie.
fn next_prompt(cands: impl Iterator<Item = (usize, usize, usize)>) -> Option<usize> {
    let key = |left: usize, passed: usize| left as f64 - AGE_TOKENS_PER_TURN * passed as f64;
    cands
        .min_by(|a, b| key(a.1, a.2).total_cmp(&key(b.1, b.2)).then(a.0.cmp(&b.0)))
        .map(|c| c.0)
}

/// How big the next prompt chunk is: the prompt speed this node measured, slow start, and the
/// bound on attention scores per pass.
#[derive(Debug, Clone)]
struct Sched {
    chunk_ms: f64,
    heads: usize,
    /// prompt tokens/s (a time-weighted EWMA over timed passes; 0: none timed)
    rate: f64,
    tok: f64,
    sec: f64,
    /// slow start's chunk size (0: 2 x MIN_CHUNK); infinite once a chunk was slow
    cap: f64,
    /// recent decode step seconds
    decode: VecDeque<f64>,
}

impl Sched {
    fn new(chunk_ms: f64, heads: usize) -> Sched {
        Sched {
            chunk_ms: chunk_ms.max(0.0),
            heads,
            rate: 0.0,
            tok: 0.0,
            sec: 0.0,
            cap: 0.0,
            decode: VecDeque::new(),
        }
    }

    /// Prompt tokens/s: measured, else what decode steps imply (a prompt reads a token at least
    /// as fast as a step makes one); 0 when unknown.
    fn speed(&self) -> f64 {
        if self.rate > 0.0 {
            return self.rate;
        }
        match self.base() {
            b if b > 0.0 => 1.0 / b,
            _ => 0.0,
        }
    }

    fn note_decode(&mut self, secs: f64) {
        self.decode.push_back(secs);
        while self.decode.len() > DECODE_SAMPLES {
            self.decode.pop_front();
        }
    }

    fn chunk_tokens(&self) -> usize {
        let cap = if self.cap > 0.0 {
            self.cap
        } else {
            (2 * MIN_CHUNK) as f64
        };
        let rate = self.speed();
        if rate <= 0.0 {
            return cap as usize;
        }
        // the pass's base cost comes out of the time a chunk may take
        let ms = (self.chunk_ms - 1000.0 * self.base()).max(0.25 * self.chunk_ms);
        let target = rate * ms / 1000.0;
        // the bound on how long others wait comes before the per-pass overhead
        let floor = if target >= MIN_CHUNK as f64 {
            MIN_CHUNK
        } else {
            1
        };
        (cap.min(target) as usize).max(floor)
    }

    /// Most prompt rows one pass may take when the session will hold `total` positions: attention
    /// works through heads x rows x total scores, at most PASS_SCORES, and past SLOW_PASS_SCORES only
    /// as many as the measured speed gets through in PASS_SECS.
    fn fits(&self, total: usize) -> usize {
        if self.heads == 0 {
            return total.max(1);
        }
        let rows = |scores: usize| scores / (self.heads * total.max(1));
        ((self.rate * PASS_SECS) as usize)
            .clamp(rows(SLOW_PASS_SCORES), rows(PASS_SCORES))
            .max(MIN_CHUNK)
    }

    /// `n` tokens of a prompt that will hold `total` positions are one chunk's work or less.
    fn short(&self, n: usize, total: usize) -> bool {
        if n > SHORT_TOKENS.min(self.fits(total)) {
            return false;
        }
        let rate = self.speed();
        self.chunk_ms <= 0.0 || rate <= 0.0 || n as f64 <= rate * self.chunk_ms / 1000.0
    }

    /// Tokens for the next chunk of a prompt with `left` to read of `total`; `contended`: other
    /// chats are running.
    fn size(&self, left: usize, total: usize, contended: bool) -> usize {
        let n = if self.chunk_ms <= 0.0 || !contended || self.short(left, total) {
            left
        } else {
            left.min(self.chunk_tokens())
        };
        n.min(self.fits(total)).max(1)
    }

    /// What a pass costs whatever its prompt rows (the chats' decode rows, the weights read once):
    /// the median decode step, 0 when none was timed.
    fn base(&self) -> f64 {
        let mut lat: Vec<f64> = self.decode.iter().copied().filter(|&x| x > 0.0).collect();
        if lat.is_empty() {
            return 0.0;
        }
        lat.sort_by(f64::total_cmp);
        lat[lat.len() / 2]
    }

    /// A pass with `tokens` prompt rows took `secs`. The rate counts only the time the prompt rows
    /// added: charged with the pass's base cost too, small chunks measure slow, which makes the
    /// next chunks smaller still (Graviton, 8 chats: chunks fell to 13-17 tokens).
    fn note(&mut self, tokens: usize, secs: f64) {
        let secs = (secs - self.base()).max(secs * 0.25);
        if tokens >= RATE_TOKENS && secs > 0.0 {
            if self.sec <= 0.0 {
                self.tok = tokens as f64;
                self.sec = secs;
            } else {
                self.tok = (1.0 - RATE_ALPHA) * self.tok + RATE_ALPHA * tokens as f64;
                self.sec = (1.0 - RATE_ALPHA) * self.sec + RATE_ALPHA * secs;
            }
            self.rate = self.tok / self.sec;
        }
        if tokens >= MIN_CHUNK && secs > 0.0 && self.cap.is_finite() {
            // slow start: double after a fast chunk, end on a slow one; only a chunk that used
            // the whole cap tested it
            let cap = if self.cap > 0.0 {
                self.cap
            } else {
                (2 * MIN_CHUNK) as f64
            };
            if (tokens as f64) < cap {
                return;
            }
            let fast = secs * 2000.0 < self.chunk_ms;
            self.cap = if fast { 2.0 * cap } else { f64::INFINITY };
        }
    }

    fn json(&self) -> Value {
        json!({
            "chunk_ms": self.chunk_ms,
            "chunk_tokens": self.chunk_tokens(),
            "rate_tok_s": (self.rate * 10.0).round() / 10.0,
            "slow_start": self.cap.is_finite(),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// prefix cache (before the Rust port: brahma/prefix_cache.py)

/// Shorter prefixes cost less to prefill than to keep and look up.
const PREFIX_MIN_TOKENS: usize = 32;
const PREFIX_MAX_ENTRIES: usize = 64;

struct Entry {
    scope: String,
    ids: Vec<u32>,
    sess: Session,
    nbytes: usize,
    /// usable only at its full length (it holds recurrent state)
    exact: bool,
    used: u64,
}

struct PrefixCache {
    budget: usize,
    min_tokens: usize,
    entries: Vec<Entry>,
    nbytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    stores: u64,
    evictions: u64,
    tokens_reused: u64,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl PrefixCache {
    fn new(budget: usize) -> PrefixCache {
        PrefixCache {
            budget,
            min_tokens: PREFIX_MIN_TOKENS,
            entries: Vec::new(),
            nbytes: 0,
            tick: 0,
            hits: 0,
            misses: 0,
            stores: 0,
            evictions: 0,
            tokens_reused: 0,
        }
    }

    fn usable(e: &Entry, n: usize) -> usize {
        if !e.exact || n == e.ids.len() {
            n
        } else {
            0
        }
    }

    /// A session of the variant `edit` holding the longest prefix of `ids` an entry in `scope` has,
    /// and its length.
    /// The length stops one short of `ids`, which leaves a token to compute logits from.
    fn lookup(
        &mut self,
        scope: &str,
        edit: &Option<Arc<Edit>>,
        ids: &[u32],
    ) -> Option<(Session, usize)> {
        let mut best: Option<(usize, usize)> = None;
        if self.budget > 0 && !ids.is_empty() {
            for (i, e) in self.entries.iter().enumerate() {
                if e.scope != scope || !e.sess.runs(edit) {
                    continue;
                }
                let n = Self::usable(e, common(&e.ids, ids).min(ids.len() - 1));
                if n > best.map_or(0, |b| b.1) {
                    best = Some((i, n));
                }
            }
        }
        let (i, n) = match best {
            Some(b) if b.1 >= self.min_tokens => b,
            _ => {
                self.misses += 1;
                return None;
            }
        };
        self.hits += 1;
        self.tokens_reused += n as u64;
        // a chat larger than the whole budget is never held twice: it moves to the run, which
        // brings it back longer
        if self.entries[i].nbytes > self.budget && n == self.entries[i].ids.len() {
            let e = self.entries.swap_remove(i);
            self.nbytes -= e.nbytes;
            return Some((e.sess, n));
        }
        self.tick += 1;
        let e = &mut self.entries[i];
        e.used = self.tick;
        let s = if e.sess.len > n {
            e.sess.head(n)
        } else {
            e.sess.clone()
        };
        Some((s, n))
    }

    /// Keeps `sess`, whose positions hold `ids`, unless an entry in `scope` already covers it.
    /// Entries it extends are dropped (it covers them); least recently used ones go past the
    /// budget. The last chat larger than the whole budget stays beside them: without it a long chat
    /// would be read again from its first token on every turn, and a short one that runs beside it
    /// (an agent's request for a title) would drop it.
    fn add(&mut self, scope: &str, ids: Vec<u32>, mut sess: Session, exact: bool) -> bool {
        let p = ids.len();
        if self.budget == 0 || p < self.min_tokens || sess.len != p {
            return false;
        }
        let covered = self.entries.iter().any(|e| {
            e.scope == scope
                && e.sess.runs(&sess.edit)
                && (if exact {
                    e.ids.len() == p
                } else {
                    e.ids.len() >= p
                })
                && common(&e.ids, &ids) >= p
        });
        if covered {
            return false;
        }
        // the last pass's DeltaNet inputs only serve a rewind into that pass, which a kept
        // session never makes
        for l in sess.lin.iter_mut().flatten() {
            l.rec = Vec::new();
        }
        sess.rec_base = None;
        let nbytes = sess.nbytes();
        let mut i = 0;
        while i < self.entries.len() {
            let e = &self.entries[i];
            let extended = e.scope == scope
                && e.sess.runs(&sess.edit)
                && (if exact {
                    e.ids.len() == p
                } else {
                    e.ids.len() <= p
                })
                && common(&e.ids, &ids) == e.ids.len();
            if extended {
                let e = self.entries.swap_remove(i);
                self.nbytes -= e.nbytes;
            } else {
                i += 1;
            }
        }
        self.tick += 1;
        self.entries.push(Entry {
            scope: scope.to_string(),
            ids,
            sess,
            nbytes,
            exact,
            used: self.tick,
        });
        self.nbytes += nbytes;
        self.stores += 1;
        // the budget is for the chats that fit in it; the last one that doesn't stays beside them
        let long = self
            .entries
            .iter()
            .filter(|e| e.nbytes > self.budget)
            .map(|e| e.used)
            .max();
        loop {
            let rest = self.entries.iter().filter(|e| Some(e.used) != long);
            let held: usize = rest.clone().map(|e| e.nbytes).sum();
            if held <= self.budget && self.entries.len() <= PREFIX_MAX_ENTRIES {
                break;
            }
            // the longer chats before it go first, then the least recently used
            let old = rest
                .min_by_key(|e| (e.nbytes <= self.budget, e.used))
                .map(|e| e.used)
                .expect("an entry");
            let i = self.entries.iter().position(|e| e.used == old);
            let e = self.entries.swap_remove(i.expect("an entry"));
            self.nbytes -= e.nbytes;
            self.evictions += 1;
        }
        true
    }

    fn json(&self) -> Value {
        json!({
            "enabled": self.budget > 0,
            "budget_bytes": self.budget,
            "bytes": self.nbytes,
            "entries": self.entries.len(),
            "hits": self.hits,
            "misses": self.misses,
            "stores": self.stores,
            "evictions": self.evictions,
            "tokens_reused": self.tokens_reused,
            "longest": self.entries.iter().map(|e| e.ids.len()).max().unwrap_or(0),
        })
    }
}

// ---------------------------------------------------------------------------------------------
// one chat

struct Run {
    req: Request,
    tx: Sender<Event>,
    t0: Instant,
    sess: Session,
    /// the tokens the session holds, in order (sess.len == fed.len())
    fed: Vec<u32>,
    cached: usize,
    /// turns other prompts took while this one waited
    passed: usize,
    rng: Rng,
    seen: Option<Seen>,
    drafter: Option<Drafter>,
    window: Window,
    /// the same for the multi-token prediction head's guesses
    mtp_window: Window,
    spec: SpecStats,
    /// tokens kept so far (the last ones may be held back for a stop sequence) and the step
    /// latency of each
    out: Vec<u32>,
    ms: Vec<f64>,
    /// with a probe: each kept token's
    probes: Vec<Option<Box<Probe>>>,
    /// the probe of the pass whose logits the next token is drawn from
    pending: Option<Box<Probe>>,
    emitted: usize,
    lat: Vec<f64>,
    /// per-token seconds of the pass that made the next token
    carry: Option<f64>,
    ttft: Option<f64>,
    /// decoding: the token the next pass feeds
    feed: Option<u32>,
    /// the receiver went away
    gone: bool,
}

/// Most guesses the head makes at a time: each builds on the one before, so they get worse.
const MAX_MTP: usize = 3;

impl Run {
    /// Positions the multi-token prediction head has not computed.
    fn behind(&self) -> usize {
        self.sess.mtp.as_ref().map_or(0, |m| m.behind())
    }

    /// Brings the head up to every position whose next token is known, then makes up to k guesses
    /// (none unless the chat is decoding). A head that fails leaves the chat, which goes on.
    fn mtp_guess(&mut self, model: &Model, k: usize, threads: usize) -> Vec<u32> {
        let Some(m) = &self.sess.mtp else {
            return Vec::new();
        };
        let mut next = self.fed[m.rows() + 1..].to_vec();
        match self.feed {
            Some(t) => next.push(t),
            None => match self.req.prompt.get(self.fed.len()) {
                Some(&t) => next.push(t),
                None => return Vec::new(),
            },
        }
        model
            .mtp_draft(&mut self.sess, &next, k, threads)
            .unwrap_or_else(|e| {
                eprintln!("brahma-engine: multi-token prediction off for this chat: {e}");
                Vec::new()
            })
    }

    fn in_prompt(&self) -> bool {
        self.feed.is_none() && self.fed.len() < self.req.prompt.len()
    }

    fn send(&mut self, e: Event) {
        if self.tx.send(e).is_err() {
            self.gone = true;
        }
    }

    /// The next token: `forced` (the token sampled where a guess was rejected), else a draw from
    /// `logits`. Some(reason) when the reply ends.
    fn next(&mut self, logits: &[f32], forced: Option<u32>) -> Option<&'static str> {
        if self.out.len() >= self.req.max_new {
            return Some("length");
        }
        let t = match forced {
            Some(t) => t,
            None => self.draw(logits),
        };
        let r = self.accept(t, true);
        if r.is_none() {
            self.feed = Some(t);
        }
        r
    }

    /// A token from `logits`: a plain draw, or with a constraint the draw it allows.
    fn draw(&mut self, logits: &[f32]) -> u32 {
        let c = self
            .req
            .constraint
            .as_mut()
            .map(|b| &mut **b as &mut dyn Constraint);
        draw(
            logits,
            &self.req.params,
            self.seen.as_ref(),
            &mut self.rng,
            c,
        )
    }

    /// Keeps token t: an end token ends the reply, a stop sequence ends it without its tokens,
    /// and tokens that may begin one wait until that is decided. `tell`: the constraint hears of
    /// it here (false: it already has, while a guess was checked).
    fn accept(&mut self, t: u32, tell: bool) -> Option<&'static str> {
        if let Some(s) = self.seen.as_mut() {
            s.add(t);
        }
        let probe = self.pending.take();
        if self.req.eos.contains(&t) {
            return Some("eos");
        }
        if tell {
            if let Some(c) = self.req.constraint.as_deref_mut() {
                c.push(t);
            }
        }
        let secs = match self.carry {
            Some(c) => {
                self.lat.push(c);
                c
            }
            None => self.ttft.unwrap_or(0.0),
        };
        self.out.push(t);
        self.ms.push(secs);
        self.probes.push(probe);
        if let Some(d) = self.drafter.as_mut() {
            d.extend(&[t]);
        }
        let hit = self
            .req
            .stop_ids
            .iter()
            .filter(|s| !s.is_empty() && self.out.ends_with(s))
            .map(Vec::len)
            .max();
        if let Some(n) = hit {
            let keep = self.out.len() - n;
            self.out.truncate(keep);
            self.ms.truncate(keep);
            self.probes.truncate(keep);
            self.emitted = self.emitted.min(keep);
            return Some("stop");
        }
        self.release(self.held());
        if self.out.len() >= self.req.max_new {
            return Some("length");
        }
        None
    }

    /// How many of the last tokens not yet sent could begin a stop sequence.
    fn held(&self) -> usize {
        let open = self.out.len() - self.emitted;
        let mut best = 0;
        for s in &self.req.stop_ids {
            for k in (best + 1)..=open.min(s.len().saturating_sub(1)) {
                if self.out[self.out.len() - k..] == s[..k] {
                    best = k;
                }
            }
        }
        best
    }

    /// Sends every kept token but the last `hold`.
    fn release(&mut self, hold: usize) {
        let upto = self.out.len() - hold;
        while self.emitted < upto {
            let i = self.emitted;
            let e = Event::Token {
                id: self.out[i],
                step: i,
                ms: self.ms[i] * 1e3,
                probe: self.probes[i].take(),
            };
            self.send(e);
            self.emitted += 1;
        }
    }
}

/// The next token from `logits`, as a chat's step draws it: sample.rs's draw, or with an active
/// constraint a draw it allows. Draws refused are masked out and drawn again, so the allowed
/// tokens are sampled in proportion; after REJECTS refusals, the allowed ones among the SCAN most
/// likely are found directly and drawn from. None of those allowed: `c.dead()`, and a plain draw.
pub fn draw(
    logits: &[f32],
    p: &Params,
    seen: Option<&Seen>,
    rng: &mut Rng,
    c: Option<&mut dyn Constraint>,
) -> u32 {
    if let Some(c) = c {
        if c.active() {
            return constrained(logits, p, seen, rng, c);
        }
    }
    sample::sample(logits, p, seen, rng)
}

fn constrained(
    logits: &[f32],
    p: &Params,
    seen: Option<&Seen>,
    rng: &mut Rng,
    c: &mut dyn Constraint,
) -> u32 {
    let mut masked: Option<Vec<f32>> = None;
    for _ in 0..REJECTS {
        let t = sample::sample(masked.as_deref().unwrap_or(logits), p, seen, rng);
        if c.allows(t) {
            return t;
        }
        let m = masked.get_or_insert_with(|| logits.to_vec());
        match m.get_mut(t as usize) {
            Some(x) => *x = f32::NEG_INFINITY,
            None => break,
        }
    }
    let base = masked.as_deref().unwrap_or(logits);
    let mut order: Vec<u32> = (0..base.len() as u32)
        .filter(|&i| base[i as usize] > f32::NEG_INFINITY)
        .collect();
    let by = |a: &u32, b: &u32| {
        base[*b as usize]
            .total_cmp(&base[*a as usize])
            .then(a.cmp(b))
    };
    if order.len() > SCAN {
        order.select_nth_unstable_by(SCAN - 1, by);
        order.truncate(SCAN);
    }
    order.sort_unstable_by(by);
    let good: Vec<u32> = order.into_iter().filter(|&t| c.allows(t)).collect();
    if good.is_empty() {
        c.dead();
        return sample::sample(logits, p, seen, rng);
    }
    let mut keep = vec![f32::NEG_INFINITY; base.len()];
    for t in good {
        keep[t as usize] = base[t as usize];
    }
    sample::sample(&keep, p, seen, rng)
}

/// What fired for the next token: the engine's per-layer probe of its pass, the five most likely
/// tokens of `logits`, and the logit lens every `stride` layers (and at the last).
fn probe_of(model: &Model, layers: Vec<LayerProbe>, logits: &[f32], stride: u32) -> Probe {
    let soft = |z: &[f32]| -> Vec<f32> {
        let m = z.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = z.iter().map(|&x| (x - m).exp()).collect();
        let s: f32 = e.iter().sum();
        e.into_iter().map(|x| x / s).collect()
    };
    let p = soft(logits);
    let mut idx: Vec<u32> = (0..p.len() as u32).collect();
    let by = |a: &u32, b: &u32| p[*b as usize].total_cmp(&p[*a as usize]).then(a.cmp(b));
    let k = 5.min(idx.len());
    if k > 0 && idx.len() > k {
        idx.select_nth_unstable_by(k - 1, by);
        idx.truncate(k);
    }
    idx.sort_unstable_by(by);
    let top = idx.into_iter().map(|i| (i, p[i as usize])).collect();
    let n = layers.len();
    let s = stride as usize;
    let lens = layers
        .iter()
        .enumerate()
        .map(|(l, lp)| {
            if s == 0 || !(l % s == s - 1 || l + 1 == n) || lp.resid.is_empty() {
                return None;
            }
            let z = model.lens(&lp.resid, 1).ok()?;
            let q = soft(&z);
            let t = sample::argmax(&q);
            Some((t, q[t as usize]))
        })
        .collect();
    Probe { layers, lens, top }
}

// ---------------------------------------------------------------------------------------------
// the worker

enum Kind {
    Prompt,
    Plain,
    Spec(Vec<u32>),
}

/// Whose turn a lone chat's decode step was, for `Pace` and the stats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    /// prompt lookup's guesses, or a step that had no choice of guesser
    Other,
    /// no guesses, though the head could have made them
    Plain,
    /// the head's guesses
    Mtp,
    /// the head's, after it caught up with more than a step's tokens: not timed
    Late,
}

/// One run's rows in a pass.
struct Plan {
    run: usize,
    ids: Vec<u32>,
    kind: Kind,
    by: By,
    /// seconds spent guessing
    guess_secs: f64,
}

struct Worker {
    model: Arc<Model>,
    remote: Option<Arc<dyn Remote + Send + Sync>>,
    o: GenOptions,
    runs: Vec<Run>,
    cache: PrefixCache,
    sched: Sched,
    c: Counters,
    /// sessions with recurrent state are reused only at their full length and can't take a
    /// speculative rewind everywhere
    exact: bool,
    can_rewind: bool,
    /// whether the multi-token prediction head pays here
    pace: Pace,
    /// passes run so far (each pass's number for the remote)
    passes: u64,
    /// the engine probes this model's passes (DeepSeek-V4's take no probe)
    can_probe: bool,
    sh: Arc<Shared>,
}

/// One pass's logits rows per plan ([rows][vocab]), and with a probe its per-layer probe.
type Passed = (Vec<Vec<f32>>, Vec<LayerProbe>);
/// One plan's part of a pass: its logits rows or the pass's error, the pass's seconds, and its
/// probe (empty without one).
type Passed1 = (Result<Vec<f32>, String>, f64, Vec<LayerProbe>);

/// One pass over `plans` (ascending run indices) -> per plan its logits rows. The remote sees
/// each row's chat and kind (`Remote::run_tagged`), the pass numbered `id`. `probe`: one plan,
/// whose last row the engine probes.
fn pass(
    model: &Model,
    remote: Option<&dyn Remote>,
    id: u64,
    threads: usize,
    runs: &mut [Run],
    plans: &[&Plan],
    probe: bool,
) -> crate::Result<Passed> {
    let all = plans.iter().any(|p| matches!(p.kind, Kind::Spec(_)));
    let mut parts = Vec::with_capacity(plans.len());
    let mut tags = Vec::new();
    let mut it = runs.iter_mut().enumerate();
    for p in plans {
        let (_, r) = it
            .by_ref()
            .find(|(i, _)| *i == p.run)
            .expect("plans in run order");
        let tag = RowTag {
            chat: r.req.tag,
            prompt: matches!(p.kind, Kind::Prompt),
        };
        tags.extend(std::iter::repeat(tag).take(p.ids.len()));
        // a prompt chunk's images, their rows counted from the chunk's first token
        let at = r.fed.len();
        let images: Vec<Image<'_>> = match p.kind {
            Kind::Prompt => r
                .req
                .images
                .iter()
                .filter(|im| im.row >= at && im.row < at + p.ids.len())
                .map(|im| Image {
                    row: im.row - at,
                    grid: im.grid,
                    embeds: &im.embeds,
                })
                .collect(),
            _ => Vec::new(),
        };
        parts.push((&mut r.sess, &p.ids, images));
    }
    let mut items: Vec<Item<'_>> = parts
        .iter_mut()
        .map(|(sess, ids, images)| Item { sess, ids, images })
        .collect();
    let tagged = remote.map(|inner| Tagged {
        inner,
        rows: Rows {
            pass: id,
            tags: &tags,
        },
    });
    let remote = tagged.as_ref().map(|t| t as &dyn Remote);
    let out = model.forward(&mut items, all, remote, threads.max(1), true, probe, None)?;
    let v = model.cfg.vocab;
    let mut at = 0;
    let mut rows = Vec::with_capacity(plans.len());
    for p in plans {
        let n = if all { p.ids.len() } else { 1 };
        rows.push(out.logits[at * v..(at + n) * v].to_vec());
        at += n;
    }
    Ok((rows, out.probe))
}

impl Worker {
    fn new(
        model: Arc<Model>,
        remote: Option<Arc<dyn Remote + Send + Sync>>,
        o: GenOptions,
        sh: Arc<Shared>,
    ) -> Worker {
        let c = &model.cfg;
        let exact = c.hybrid() || c.qwen4.is_some() || c.dsv4.is_some();
        let can_rewind = c.dsv4.is_none();
        let can_probe = c.dsv4.is_none();
        let sched = Sched::new(o.prompt_chunk_ms, c.heads);
        let cache = PrefixCache::new(o.prefix_cache_bytes);
        Worker {
            model,
            remote,
            o,
            runs: Vec::new(),
            cache,
            sched,
            c: Counters::default(),
            exact,
            can_rewind,
            pace: Pace::default(),
            passes: 0,
            can_probe,
            sh,
        }
    }

    fn set_load(&self, st: &mut State) {
        st.load.active = self.runs.len();
        st.load.in_pass = self.runs.iter().filter(|r| r.in_prompt()).count();
        st.load.queued = st.queue.len();
    }

    fn publish_load(&self) {
        self.set_load(&mut lock(&self.sh.st));
    }

    /// The load and counters as they are now, for load() and stats().
    fn publish(&self) {
        let mut st = lock(&self.sh.st);
        self.set_load(&mut st);
        st.c = self.c.clone();
        st.c.prefix = self.cache.json();
        st.c.sched = self.sched.json();
        st.c.mtp = match &self.model.mtp {
            Some(_) if self.o.speculate > 0 && self.o.mtp != Mtp::Off => self.pace.summary(),
            _ => Value::Null,
        };
    }

    fn admit(&mut self, j: Job) {
        self.c.requests += 1;
        let req = j.req;
        let vocab = self.model.cfg.vocab;
        let bad = if req.prompt.is_empty() {
            Some("the prompt is empty".to_string())
        } else {
            req.prompt
                .iter()
                .find(|&&t| t as usize >= vocab)
                .map(|t| format!("token {t} is outside the vocabulary of {vocab}"))
        };
        let bad = bad.or_else(|| {
            (!req.images.is_empty() && self.model.vision.is_none())
                .then(|| "images for a model without a vision tower".to_string())
        });
        if let Some(why) = bad {
            self.c.errors += 1;
            *self.c.finished.entry("error").or_default() += 1;
            let _ = j.tx.send(Event::Done(finished_early(&req, "error", &why)));
            return;
        }
        let hit = match &req.cache_scope {
            Some(s) if req.images.is_empty() => self.cache.lookup(s, &req.edit, &req.prompt),
            _ => None,
        };
        let (mut sess, cached) = hit.unwrap_or_else(|| {
            let mut s = Session::for_model(&self.model.cfg, self.o.kv);
            s.edit = req.edit.clone();
            (s, 0)
        });
        let seen = req
            .params
            .penalizes()
            .then(|| Seen::new(vocab, &req.prompt));
        // a probing chat's passes run alone and each probes one row: no guesses to check
        let drafter = (self.o.speculate > 0 && self.can_rewind && !req.probe)
            .then(|| Drafter::new(&req.prompt));
        // an image's rows have no next token to pair with, so such a chat goes without the head
        if drafter.is_none() || self.o.mtp == Mtp::Off || !req.images.is_empty() {
            sess.mtp = None;
        } else if cached == 0 {
            self.model.mtp_start(&mut sess, self.o.kv);
        }
        let mtp_window = Window {
            k: 2.min(self.o.speculate.max(1)),
            lo: 1,
            hi: self.o.speculate.clamp(1, MAX_MTP),
        };
        let window = Window {
            hi: self.o.speculate.clamp(1, MAX_DRAFT),
            k: Window::default().k.min(self.o.speculate.max(1)),
            lo: 1,
        };
        let run = Run {
            rng: Rng::new(req.seed),
            fed: req.prompt[..cached].to_vec(),
            req,
            tx: j.tx,
            t0: Instant::now(),
            sess,
            cached,
            passed: 0,
            seen,
            drafter,
            window,
            mtp_window,
            spec: SpecStats::default(),
            out: Vec::new(),
            ms: Vec::new(),
            probes: Vec::new(),
            pending: None,
            emitted: 0,
            lat: Vec::new(),
            carry: None,
            ttft: None,
            feed: None,
            gone: false,
        };
        self.runs.push(run);
    }

    /// Ends run i: its held tokens go out, then Done; its session is kept for prefix reuse.
    fn end(&mut self, i: usize, reason: &'static str, error: Option<String>) {
        let mut r = self.runs.remove(i);
        r.release(0);
        let elapsed = r.t0.elapsed().as_secs_f64();
        let f = Finished {
            reason,
            error,
            prompt_tokens: r.req.prompt.len(),
            cached_tokens: r.cached,
            new_tokens: r.out.len(),
            ttft_s: r.ttft.unwrap_or(elapsed),
            token_latency_s: std::mem::take(&mut r.lat),
            elapsed_s: elapsed,
            prompt_ids: r.req.prompt.clone(),
            token_ids: r.out.clone(),
            spec: r.spec.summary(),
        };
        self.c.tokens_generated += r.out.len() as u64;
        *self.c.finished.entry(reason).or_default() += 1;
        if reason == "error" {
            self.c.errors += 1;
        }
        if let (Some(scope), false) = (
            &r.req.cache_scope,
            reason == "error" || !r.req.images.is_empty(),
        ) {
            if r.sess.len == r.fed.len() {
                if r.sess.mtp.as_ref().is_some_and(|m| m.behind() > LAG) {
                    r.sess.mtp = None; // more to keep than it would save the next reply
                }
                self.cache.add(scope, r.fed, r.sess, self.exact);
            }
        }
        // whoever reads Done next sees the load and counters without this chat
        self.publish();
        let _ = r.tx.send(Event::Done(f));
    }

    fn end_all(&mut self, reason: &'static str, error: Option<String>) {
        if reason == "error" {
            self.c.panics += 1;
        }
        while !self.runs.is_empty() {
            self.end(self.runs.len() - 1, reason, error.clone());
        }
    }

    /// One turn: cancelled chats end, then one pass over every decoding chat's rows and at most
    /// one prompt chunk.
    fn turn(&mut self) {
        let mut i = 0;
        while i < self.runs.len() {
            let r = &self.runs[i];
            if r.gone || r.req.cancel.load(Ordering::SeqCst) {
                self.end(i, "cancel", None);
            } else {
                i += 1;
            }
        }
        if self.runs.is_empty() {
            return;
        }
        let alone = self.runs.len() == 1;
        let mut plans = Vec::new();
        for (i, r) in self.runs.iter_mut().enumerate() {
            let Some(t) = r.feed else { continue };
            let mut guess = Vec::new();
            let mut by = By::Other;
            let t0 = Instant::now();
            if let Some(d) = r.drafter.as_mut() {
                if alone {
                    let left = r.req.max_new.saturating_sub(r.out.len());
                    guess = d.propose(r.window.k.min(left));
                    if guess.is_empty() && left > 0 && r.sess.mtp.is_some() {
                        if self.o.mtp == Mtp::On || self.pace.on() {
                            let late = r.behind() > MAX_DRAFT + 1;
                            guess =
                                r.mtp_guess(&self.model, r.mtp_window.k.min(left), self.o.threads);
                            by = match (guess.is_empty(), late) {
                                (true, _) => By::Other,
                                (false, true) => By::Late,
                                (false, false) => By::Mtp,
                            };
                        } else {
                            by = By::Plain;
                        }
                    }
                } else {
                    r.spec.plain += 1;
                    self.c.spec.plain += 1;
                }
            }
            let mut ids = vec![t];
            ids.extend_from_slice(&guess);
            let kind = if guess.is_empty() {
                Kind::Plain
            } else {
                Kind::Spec(guess)
            };
            let guess_secs = t0.elapsed().as_secs_f64();
            plans.push(Plan {
                run: i,
                ids,
                kind,
                by,
                guess_secs,
            });
        }
        // Prompt work this turn. While chats are replying, about one chunk's work in all (they
        // wait for it each token); with none replying, nobody waits, so prompts fill the pass up
        // to batch_rows(): one pass over several prompts gives each expert more rows at once than
        // several passes of one prompt each. Prompts join in next_prompt order.
        let replying = !plans.is_empty();
        let batch = batch_rows();
        let mut budget = if replying || batch == 0 {
            self.sched.chunk_tokens()
        } else {
            batch
        };
        let mut took: Vec<usize> = Vec::new();
        loop {
            let pick = next_prompt(
                self.runs
                    .iter()
                    .enumerate()
                    .filter(|(i, r)| r.in_prompt() && !took.contains(i))
                    // a prompt with images runs whole, on its own
                    .filter(|(_, r)| took.is_empty() || r.req.images.is_empty())
                    .map(|(i, r)| (i, r.req.prompt.len() - r.fed.len(), r.passed)),
            );
            let Some(p) = pick else { break };
            let contended = self.runs.len() > 1;
            let r = &self.runs[p];
            let (left, total) = (r.req.prompt.len() - r.fed.len(), r.req.prompt.len());
            let n = if !r.req.images.is_empty() {
                left
            } else if took.is_empty() && (replying || batch == 0) {
                // the first prompt: whole when short or alone, else one chunk, since the chats
                // replying wait for the pass
                self.sched.size(left, total, contended)
            } else {
                // later prompts share what is left of the chunk; with nobody replying, nobody
                // waits for the pass, so prompts take as much as the batch takes
                left.min(budget).min(self.sched.fits(total))
            };
            if n == 0 {
                break;
            }
            if n < left && r.fed.len() == r.cached {
                self.c.split += 1;
            }
            let ids = r.req.prompt[r.fed.len()..r.fed.len() + n].to_vec();
            let images = !r.req.images.is_empty();
            let at = plans.partition_point(|q| q.run < p);
            plans.insert(
                at,
                Plan {
                    run: p,
                    ids,
                    kind: Kind::Prompt,
                    by: By::Other,
                    guess_secs: 0.0,
                },
            );
            took.push(p);
            budget = budget.saturating_sub(n);
            if images || batch == 0 || budget < MIN_CHUNK {
                break;
            }
        }
        for (i, r) in self.runs.iter_mut().enumerate() {
            if r.in_prompt() && !took.contains(&i) {
                r.passed += 1;
            }
        }
        if plans.is_empty() {
            return;
        }
        // a plan probed (a probing chat's decode step or last prompt chunk) runs alone; the
        // others share one pass
        let probed: Vec<bool> = plans
            .iter()
            .map(|p| {
                let r = &self.runs[p.run];
                self.can_probe
                    && r.req.probe
                    && match p.kind {
                        Kind::Plain => true,
                        Kind::Prompt => r.fed.len() + p.ids.len() == r.req.prompt.len(),
                        Kind::Spec(_) => false,
                    }
            })
            .collect();
        let mut results: Vec<Option<Passed1>> = (0..plans.len()).map(|_| None).collect();
        let shared: Vec<usize> = (0..plans.len()).filter(|&i| !probed[i]).collect();
        if !shared.is_empty() {
            let refs: Vec<&Plan> = shared.iter().map(|&i| &plans[i]).collect();
            for (i, r) in shared.iter().zip(self.batch(&refs)) {
                results[*i] = Some(r);
            }
        }
        for i in (0..plans.len()).filter(|&i| probed[i]) {
            let t = Instant::now();
            let remote = self.remote.as_deref().map(|r| r as &dyn Remote);
            let p = &plans[i];
            self.passes += 1;
            let r = pass(
                &self.model,
                remote,
                self.passes,
                self.o.threads,
                &mut self.runs,
                &[p],
                true,
            );
            if r.is_ok() {
                self.count(&[p]);
            }
            let secs = t.elapsed().as_secs_f64();
            results[i] = Some(match r {
                Ok((mut rows, probe)) => (Ok(rows.remove(0)), secs, probe),
                Err(e) => (Err(e.to_string()), secs, Vec::new()),
            });
        }
        // the prompt speed, from each pass's prompt rows together (several prompts may share one)
        let mut timed: Vec<(f64, usize)> = Vec::new();
        for (p, res) in plans.iter().zip(&results) {
            if let (Kind::Prompt, Some((Ok(_), secs, _))) = (&p.kind, res) {
                match timed.iter_mut().find(|t| t.0 == *secs) {
                    Some(t) => t.1 += p.ids.len(),
                    None => timed.push((*secs, p.ids.len())),
                }
            }
        }
        for (secs, rows) in timed {
            self.sched.note(rows, secs);
        }
        let mut ended: Vec<(usize, &'static str, Option<String>)> = Vec::new();
        for (p, res) in plans.iter().zip(results) {
            let (res, secs, probe) = res.expect("every plan passed");
            let logits = match res {
                Ok(l) => l,
                Err(e) => {
                    ended.push((p.run, "error", Some(e)));
                    continue;
                }
            };
            if !probe.is_empty() {
                let lens = self.runs[p.run].req.lens;
                let pr = probe_of(&self.model, probe, &logits, lens);
                self.runs[p.run].pending = Some(Box::new(pr));
            }
            if let Some((reason, e)) = self.after(p, &logits, secs + p.guess_secs) {
                ended.push((p.run, reason, e));
            }
        }
        for i in 0..self.runs.len() {
            if ended.iter().all(|e| e.0 != i) {
                self.keep_up(i);
            }
        }
        ended.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (i, reason, e) in ended {
            self.end(i, reason, e);
        }
    }

    /// One pass over `refs` (ascending run indices); if it fails with more than one, each alone,
    /// so the others go on with exactly what they get in the batch. Per plan: its logits or
    /// error and the pass's seconds.
    fn batch(&mut self, refs: &[&Plan]) -> Vec<Passed1> {
        let t0 = Instant::now();
        let remote = self.remote.as_deref().map(|r| r as &dyn Remote);
        self.passes += 1;
        let res = pass(
            &self.model,
            remote,
            self.passes,
            self.o.threads,
            &mut self.runs,
            refs,
            false,
        );
        let secs = t0.elapsed().as_secs_f64();
        match res {
            Ok((rows, _)) => {
                self.count(refs);
                rows.into_iter()
                    .map(|r| (Ok(r), secs, Vec::new()))
                    .collect()
            }
            Err(e) if refs.len() == 1 => vec![(Err(e.to_string()), secs, Vec::new())],
            Err(_) => {
                // which chat failed? each alone
                self.c.pass_errors += 1;
                let mut out = Vec::with_capacity(refs.len());
                for p in refs {
                    let t = Instant::now();
                    let remote = self.remote.as_deref().map(|r| r as &dyn Remote);
                    self.passes += 1;
                    let r = pass(
                        &self.model,
                        remote,
                        self.passes,
                        self.o.threads,
                        &mut self.runs,
                        &[*p],
                        false,
                    );
                    if r.is_ok() {
                        self.count(&[*p]);
                    }
                    let s = t.elapsed().as_secs_f64();
                    out.push((
                        r.map(|(mut v, _)| v.remove(0)).map_err(|e| e.to_string()),
                        s,
                        Vec::new(),
                    ));
                }
                out
            }
        }
    }

    /// A chat whose head has fallen LAG positions behind (a long prompt, or decoding with others,
    /// when nothing is guessed) catches up while the head pays here, else goes on without it.
    fn keep_up(&mut self, i: usize) {
        let r = &mut self.runs[i];
        if r.behind() <= LAG {
            return;
        }
        if r.feed.is_some() && self.runs.len() == 1 {
            return; // it guesses next, and catches up there if it does
        }
        let r = &mut self.runs[i];
        if self.o.mtp == Mtp::On || self.pace.on() {
            r.mtp_guess(&self.model, 0, self.o.threads);
        } else {
            r.sess.mtp = None;
        }
    }

    fn count(&mut self, plans: &[&Plan]) {
        let rows: usize = plans.iter().map(|p| p.ids.len()).sum();
        self.c.steps += 1;
        if plans.len() > 1 {
            self.c.batched_steps += 1;
        }
        self.c.rows += rows as u64;
        self.c.max_rows = self.c.max_rows.max(rows);
        let prompt: usize = plans
            .iter()
            .filter(|p| matches!(p.kind, Kind::Prompt))
            .map(|p| p.ids.len())
            .sum();
        let prompts = plans
            .iter()
            .filter(|p| matches!(p.kind, Kind::Prompt))
            .count();
        if prompts > 1 {
            self.c.shared_prompts += 1;
        }
        self.c.max_prompts = self.c.max_prompts.max(prompts);
        self.c.decode_rows += (rows - prompt) as u64;
        if prompt > 0 {
            self.c.prompt_chunks += 1;
            self.c.prompt_tokens += prompt as u64;
            if plans.len() > 1 {
                self.c.rides += 1;
            }
        }
    }

    /// A plan's pass came back with `logits`: the run moves on. Some(reason) when it ends.
    fn after(
        &mut self,
        p: &Plan,
        logits: &[f32],
        secs: f64,
    ) -> Option<(&'static str, Option<String>)> {
        let v = self.model.cfg.vocab;
        let model = self.model.clone();
        match &p.kind {
            Kind::Prompt => {
                let r = &mut self.runs[p.run];
                r.fed.extend_from_slice(&p.ids);
                if r.fed.len() < r.req.prompt.len() {
                    return None;
                }
                let ttft = r.t0.elapsed().as_secs_f64();
                r.ttft = Some(ttft);
                let e = Event::Prefill {
                    tokens: r.req.prompt.len(),
                    cached: r.cached,
                };
                r.send(e);
                r.next(logits, None).map(|x| (x, None))
            }
            Kind::Plain => {
                self.sched.note_decode(secs);
                if p.by == By::Plain {
                    self.pace.note(secs, 1);
                }
                let r = &mut self.runs[p.run];
                r.fed.push(p.ids[0]);
                r.feed = None;
                r.carry = Some(secs);
                r.next(logits, None).map(|x| (x, None))
            }
            Kind::Spec(guess) => {
                let r = &mut self.runs[p.run];
                let base = r.fed.len();
                r.feed = None;
                // keep each guess while the token sampled at its position is the guess: the
                // draws plain decoding makes, so the text is the same
                // a constraint draws there as it does in plain decoding, having heard of the
                // guesses kept before
                let mut kept = 0;
                let mut forced = None;
                for (i, &g) in guess.iter().enumerate() {
                    let t = r.draw(&logits[i * v..(i + 1) * v]);
                    if t != g {
                        forced = Some(t);
                        break;
                    }
                    kept += 1;
                    if let Some(s) = r.seen.as_mut() {
                        s.add(g);
                    }
                    if r.req.eos.contains(&g) {
                        break;
                    }
                    if let Some(c) = r.req.constraint.as_deref_mut() {
                        c.push(g);
                    }
                }
                if kept < guess.len() {
                    if let Err(e) = model.truncate(&mut r.sess, base + 1 + kept) {
                        return Some(("error", Some(e.0)));
                    }
                }
                r.fed.extend_from_slice(&p.ids[..1 + kept]);
                if profiling() {
                    eprintln!(
                        "brahma-engine: {:?} guessed {}, {kept} kept, {:.2} ms",
                        p.by,
                        guess.len(),
                        secs * 1e3
                    );
                }
                if matches!(p.by, By::Mtp | By::Late) {
                    r.mtp_window.update(guess.len(), kept);
                    r.spec.note_mtp(guess.len(), kept);
                    self.c.spec.note_mtp(guess.len(), kept);
                } else {
                    r.window.update(guess.len(), kept);
                    r.spec.note(guess.len(), kept);
                    self.c.spec.note(guess.len(), kept);
                }
                if p.by == By::Mtp && self.o.mtp == Mtp::Auto {
                    self.pace.note(secs, kept + 1);
                }
                let per = secs / (kept + 1) as f64;
                self.sched.note_decode(per);
                let r = &mut self.runs[p.run];
                r.carry = Some(per);
                for &g in &guess[..kept] {
                    if let Some(reason) = r.accept(g, false) {
                        return Some((reason, None));
                    }
                }
                match forced {
                    Some(t) => r.next(&[], Some(t)),
                    None => r.next(&logits[kept * v..(kept + 1) * v], None),
                }
                .map(|x| (x, None))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fewest_tokens_left_go_first_and_waiting_ages() {
        assert_eq!(
            next_prompt([(0, 5000, 0), (1, 100, 0)].into_iter()),
            Some(1)
        );
        // five turns passed over: 5000 - 5 * 1024 < 100
        assert_eq!(
            next_prompt([(0, 5000, 5), (1, 100, 0)].into_iter()),
            Some(0)
        );
        assert_eq!(next_prompt([(3, 10, 0), (4, 10, 0)].into_iter()), Some(3));
        assert_eq!(next_prompt(std::iter::empty()), None);
    }

    #[test]
    fn prompts_split_only_while_another_chat_runs_and_chunks_follow_measured_speed() {
        let mut s = Sched::new(6000.0, 4);
        assert_eq!(s.size(5000, 5000, false), 5000);
        // nothing timed yet: slow start's first size
        assert_eq!(s.size(5000, 5000, true), 2 * MIN_CHUNK);
        // a fast full chunk: the speed is measured and the cap doubles
        s.note(256, 0.1);
        assert_eq!(s.rate, 2560.0);
        assert_eq!(s.cap, 512.0);
        assert_eq!(s.size(5000, 5000, true), 512);
        // a slow one ends slow start: chunks are the chunk time's worth
        s.note(512, 4.0);
        assert!(s.cap.is_infinite());
        let want = (s.rate * 6.0) as usize;
        assert_eq!(s.size(50_000, 50_000, true), want.min(s.fits(50_000)));
        // a prompt's short tail chunk says nothing about the cap
        let mut t = Sched::new(6000.0, 4);
        t.note(200, 0.01);
        assert_eq!(t.cap, 0.0);
        // chunk time 0: prompts always run whole
        let z = Sched::new(0.0, 4);
        assert_eq!(z.size(5000, 5000, true), 5000);
    }

    #[test]
    fn before_any_pass_is_timed_decode_steps_set_the_speed() {
        let mut s = Sched::new(6000.0, 4);
        assert_eq!(s.speed(), 0.0);
        for x in [0.5, 0.4, 0.6, 0.5, 9.0] {
            s.note_decode(x);
        }
        assert_eq!(s.speed(), 2.0);
        // 11 tokens of work in the 5.5 s a chunk adds to a 0.5 s pass: the chunk is held to that,
        // under MIN_CHUNK
        assert_eq!(s.chunk_tokens(), 11);
        assert_eq!(s.size(1000, 1000, true), 11);
        for _ in 0..DECODE_SAMPLES * 2 {
            s.note_decode(0.001);
        }
        assert_eq!(s.decode.len(), DECODE_SAMPLES);
    }

    /// A chunk sharing a pass with decoding chats pays for their rows too: only the time it added
    /// counts toward the prompt speed, so small chunks don't measure slow and shrink the next ones.
    #[test]
    fn the_prompt_speed_leaves_out_what_the_pass_costs_anyway() {
        let mut s = Sched::new(250.0, 4);
        for _ in 0..8 {
            s.note_decode(0.05);
        }
        s.note(14, 0.25); // 0.2 s of it were the 14 tokens
        assert!((s.speed() - 70.0).abs() < 1e-9);
        // 0.2 s a chunk beyond the pass's own 0.05 s
        assert_eq!(s.chunk_tokens(), 14);
        s.note(14, 0.06); // never charged less than a quarter of the pass
        assert!(s.speed() > 0.0 && s.speed().is_finite());
    }

    #[test]
    fn a_short_prompt_runs_whole_and_a_long_cached_chat_is_cut_to_what_fits() {
        let mut s = Sched::new(6000.0, 4);
        assert!(s.short(100, 100));
        assert!(!s.short(SHORT_TOKENS + 1, SHORT_TOKENS + 1));
        s.note(40, 4.0); // 10 tokens/s: 60 tokens per chunk time
        assert!(s.short(50, 50));
        assert!(!s.short(100, 100));
        assert_eq!(s.size(50, 50, true), 50);
        // a short question on a long session still scores every cached position
        let total = 100_000_000;
        assert_eq!(s.fits(total), MIN_CHUNK);
        assert_eq!(s.size(MIN_CHUNK * 3, total, false), MIN_CHUNK);
        assert_eq!(Sched::new(6000.0, 0).fits(77), 77);
    }

    #[test]
    fn a_long_prompts_pass_grows_only_as_far_as_the_machine_reads_in_five_seconds() {
        // the first pass of 31,794 tokens over 32 heads for a machine that reads `rate` tokens/s
        let pass = |rate: f64| {
            let mut s = Sched::new(250.0, 32);
            if rate > 0.0 {
                s.note(1000, 1000.0 / rate);
            }
            s.size(31_794, 31_794, false)
        };
        assert_eq!(pass(0.0), 263, "not measured yet");
        assert_eq!(pass(33.0), 263, "4 cores and no GPU: as before, not 32 s");
        assert_eq!(pass(100.0), 500);
        assert_eq!(pass(345.0), 1055, "a Mac's GPU");
        // it slows down as the chat gets deeper: the passes follow
        let mut s = Sched::new(250.0, 32);
        s.note(1010, 2.9);
        for _ in 0..20 {
            let n = s.size(31_794, 31_794, false);
            s.note(n, n as f64 / 80.0);
        }
        let n = s.size(31_794, 31_794, false);
        assert!((395..=420).contains(&n), "{n}");
        // a prompt of a thousand tokens is one pass on any machine, as before
        let mut s = Sched::new(250.0, 32);
        s.note(100, 3.0);
        assert_eq!(s.size(1010, 1010, false), 1010);
    }

    fn sess(n: usize) -> Session {
        let mut s = Session::new(1, 2, 2, KvType::F32);
        for i in 0..n {
            s.push(0, &[i as f32, 1.0], &[0.5, i as f32]);
        }
        s.len = n;
        s
    }

    fn ids(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 1000 + i).collect()
    }

    #[test]
    fn lookup_reuses_the_longest_shared_prefix_and_leaves_a_token_to_run() {
        let mut c = PrefixCache::new(1 << 20);
        let a = ids(1, 40);
        assert!(c.add("s", a.clone(), sess(40), false));
        // the whole entry but one token: that token's logits start the reply
        let (s, n) = c.lookup("s", &None, &a).unwrap();
        assert_eq!((n, s.len), (39, 39));
        let mut longer = a.clone();
        longer.extend([7, 8]);
        assert_eq!(c.lookup("s", &None, &longer).unwrap().1, 40);
        // shared for 35 tokens: those 35 positions, as they were
        let mut other = a[..35].to_vec();
        other.extend([9, 9, 9, 9]);
        let (s, n) = c.lookup("s", &None, &other).unwrap();
        assert_eq!(n, 35);
        assert_eq!(s.k_f32(0), sess(35).k_f32(0));
        // under the minimum: a miss
        let mut short = a[..10].to_vec();
        short.extend([5; 30]);
        assert!(c.lookup("s", &None, &short).is_none());
        assert_eq!((c.hits, c.misses, c.tokens_reused), (3, 1, 39 + 40 + 35));
    }

    #[test]
    fn model_variants_never_share_snapshots() {
        let edit = |name: &str| Some(Arc::new(Edit::empty(name)));
        let (one, two) = (edit("one"), edit("two"));
        let mut c = PrefixCache::new(1 << 20);
        let a = ids(1, 40);
        for e in [&None, &one] {
            let mut s = sess(40);
            s.edit = e.clone();
            assert!(c.add("s", a.clone(), s, false));
        }
        let longer = ids(1, 41);
        for e in [&None, &one] {
            assert!(c.lookup("s", e, &longer).unwrap().0.runs(e));
        }
        assert!(c.lookup("s", &two, &longer).is_none());
    }

    #[test]
    fn scopes_never_share_snapshots() {
        let mut c = PrefixCache::new(1 << 20);
        let a = ids(1, 40);
        c.add("alice", a.clone(), sess(40), false);
        assert!(c.lookup("bob", &None, &a).is_none());
        assert!(c.add("bob", a.clone(), sess(40), false));
        assert_eq!(c.entries.len(), 2);
    }

    #[test]
    fn a_longer_prefix_supersedes_the_one_it_extends_and_duplicates_are_skipped() {
        let mut c = PrefixCache::new(1 << 20);
        let a = ids(1, 60);
        assert!(c.add("s", a[..40].to_vec(), sess(40), false));
        assert!(c.add("s", a.clone(), sess(60), false));
        assert_eq!(c.entries.len(), 1);
        assert!(!c.add("s", a[..50].to_vec(), sess(50), false));
        assert!(!c.add("s", a.clone(), sess(60), false));
        assert_eq!(c.nbytes, sess(60).nbytes());
        // too short to keep, or a session that doesn't hold the ids
        assert!(!c.add("s", ids(2, 10), sess(10), false));
        assert!(!c.add("s", ids(2, 40), sess(39), false));
    }

    #[test]
    fn budget_evicts_least_recently_used() {
        let one = sess(40).nbytes();
        let mut c = PrefixCache::new(2 * one);
        c.add("s", ids(1, 40), sess(40), false);
        c.add("s", ids(2, 40), sess(40), false);
        assert!(c.lookup("s", &None, &ids(1, 41)).is_some()); // 1 is now the most recent
        c.add("s", ids(3, 40), sess(40), false);
        assert_eq!(c.evictions, 1);
        assert!(c.lookup("s", &None, &ids(2, 41)).is_none());
        assert!(c.lookup("s", &None, &ids(1, 41)).is_some());
        assert!(c.lookup("s", &None, &ids(3, 41)).is_some());
        assert!(c.nbytes <= 2 * one);
    }

    #[test]
    fn the_last_chat_over_the_budget_stays_beside_it_and_moves_to_its_next_turn() {
        let mut c = PrefixCache::new(2 * sess(40).nbytes());
        c.add("s", ids(1, 40), sess(40), false);
        assert!(c.add("s", ids(4, 200), sess(200), false));
        assert_eq!(c.entries.len(), 2);
        // short chats come and go within the budget; the long one's next turn still starts from it
        for k in [5, 6, 7] {
            assert!(c.add("s", ids(k, 40), sess(40), false));
        }
        assert_eq!((c.entries.len(), c.evictions), (3, 2));
        assert_eq!(c.nbytes, sess(200).nbytes() + 2 * sess(40).nbytes());
        let (s, n) = c.lookup("s", &None, &ids(4, 210)).unwrap();
        assert_eq!((s.len, n), (200, 200));
        assert_eq!((c.entries.len(), c.nbytes), (2, 2 * sess(40).nbytes()));
        assert!(c.add("s", ids(4, 210), sess(210), false));
        // part of it is a copy of that part: the rest may still be asked for
        let (s, n) = c.lookup("s", &None, &ids(4, 100)).unwrap();
        assert_eq!((n, s.nbytes()), (99, sess(99).nbytes()));
        assert_eq!(s.k_f32(0), sess(99).k_f32(0));
        assert_eq!(c.entries.len(), 3);
        // only one such chat is held: the next takes its place, and the short ones stay
        assert!(c.add("s", ids(8, 220), sess(220), false));
        assert!(c.lookup("s", &None, &ids(4, 211)).is_none());
        assert!(c.lookup("s", &None, &ids(7, 41)).is_some());
        assert_eq!(c.nbytes, sess(220).nbytes() + 2 * sess(40).nbytes());
    }

    #[test]
    fn disabled_cache_stores_nothing() {
        let mut c = PrefixCache::new(0);
        assert!(!c.add("s", ids(1, 40), sess(40), false));
        assert!(c.lookup("s", &None, &ids(1, 41)).is_none());
    }

    #[test]
    fn a_recurrent_state_serves_its_own_length_only() {
        let mut c = PrefixCache::new(1 << 20);
        let a = ids(1, 40);
        c.add("s", a.clone(), sess(40), true);
        let mut longer = a.clone();
        longer.push(3);
        assert_eq!(c.lookup("s", &None, &longer).unwrap().1, 40);
        // all of it would leave no token to run; part of it can't be cut back to
        assert!(c.lookup("s", &None, &a).is_none());
        let mut other = a[..35].to_vec();
        other.extend([9; 10]);
        assert!(c.lookup("s", &None, &other).is_none());
        // a longer exact entry does not stand in for a shorter one
        assert!(c.add("s", a[..39].to_vec(), sess(39), true));
        assert_eq!(c.entries.len(), 2);
    }
}
