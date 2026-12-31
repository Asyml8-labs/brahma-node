// SPDX-License-Identifier: AGPL-3.0-only
//! The node's own chats: `NodeChats`, the `ChatService` brahma-expertd answers with.
//!
//! Each model the node serves (its primary and any extra models, multimodel.py) is opened here
//! from its converted folder: the dense layers at the node's dense precision, the tokenizer and
//! the chat template from `tokenizer/` (brahma-engine's HF-exact tokenizer and Jinja renderer,
//! so a prompt gets the ids transformers' apply_chat_template gave the Python node), and one
//! `gen::Generator` that runs every reply on that model (batched decode across chats, chunked
//! prompt passes, sampling, speculation, the prefix cache). Routed experts come
//! from an `ExpertSource`: on a node, the mesh (meshremote.rs: this node's hosted experts, then
//! other nodes' through the Router and Hedger), or the folder itself when the node holds the
//! whole model.
//!
//! What stays per chat, on the chat's own thread: the prompt's tokens, the text (whole UTF-8
//! characters, special tokens hidden), stop strings (text that could begin one is held back until
//! it can't), and the events in the shapes hfengine.generate sent: `prefill`, `token` (with `act`
//! when the request probes: probe.rs), then one `result` holding generate's return dict.
//!
//! A request with tools is checked at the start (chatapi/tools.rs check_tools) and refused on a
//! model whose chat template teaches no tool-call format; its reply is decoded under the call
//! grammar (brahma-engine toolgrammar.rs), so a call it writes parses and fits its tool's schema.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use brahma_engine::about;
use brahma_engine::attn_gpu::GpuAttn;
use brahma_engine::chattemplate::{Apply, ChatTemplate};
use brahma_engine::draft::Mtp;
use brahma_engine::edit::Edit;
use brahma_engine::folder::Folder;
use brahma_engine::gen::{Event, Finished, GenOptions, Generator, PromptImage, Request};
use brahma_engine::image::Processor;
use brahma_engine::jinja::{Clock, Map as JMap, Value as JValue};
use brahma_engine::kv::KvType;
use brahma_engine::sample::Params;
use brahma_engine::stops::{check_stop, cut_stop};
use brahma_engine::tokenizer::{DecodeStream, Tokenizer};
use brahma_engine::toolgrammar::{self, Format, Guard};
use brahma_engine::{Model, Remote, Session};
use brahma_kernels::matrix::Dtype;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use super::knowledge::{self, Knowledge};
use super::privacy::{ChatPrivacy, Mode, MAX_OPERATOR_SHARE};
use super::window;
use super::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};

/// effort.py's DEFAULTS: what a model without generation_config.json samples with.
pub const DEFAULT_SAMPLING: Params = Params {
    temperature: 0.7,
    top_p: 0.9,
    top_k: 0,
    repetition_penalty: 1.0,
};

/// Why a request with tools is refused on a model whose template teaches no call format: it
/// would drop the tools unseen (Qwen1.5) or teach a format the reply parser can't read.
pub const NO_TOOL_FORMAT: &str =
    "this model can't use tools: its chat template has no tool-call format Brahma \
reads. Pick one that can in Settings, such as MiniCPM5 or Qwen4";
/// privacy.py's modes.
pub const PRIVACY_MODES: [&str; 2] = ["private", "mesh"];

/// How the node runs its models: the node's own options (config.py), passed to brahma-expertd
/// on its command line by brahma/expertd.py.
#[derive(Debug, Clone)]
pub struct Settings {
    /// --dense-precision (None: auto, each model's own: dense_for)
    pub dense: Option<Dtype>,
    /// --kv-cache
    pub kv: KvType,
    /// --dense-threads (0: the machine's cores less one above two, as node.matmul_threads)
    pub threads: usize,
    /// --max-sessions (0: 4 per logical core, at least 8: hfengine.auto_sessions)
    pub max_sessions: usize,
    /// --prompt-chunk-ms
    pub prompt_chunk_ms: f64,
    /// --prefix-cache-mb, in bytes
    pub prefix_cache_bytes: usize,
    /// --context-mb, in bytes: the most one chat's keys and values may take (0: no limit but the
    /// model's own)
    pub context_bytes: usize,
    /// --speculate on
    pub speculate: bool,
    /// --mtp: a model's multi-token prediction head guesses too
    pub mtp: Mtp,
    /// --knowledge-db and its options: facts read out of finished replies (knowledge.rs)
    pub knowledge: Option<knowledge::Settings>,
    /// --knowledge: whether it reads from the start (`NodeChats::turn_knowledge` changes it later)
    pub knowledge_on: bool,
    /// --home: BRAHMA_HOME, where the layer cake's layers.json is (layers.rs)
    pub home: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            dense: None,
            kv: KvType::F16,
            threads: 0,
            max_sessions: 0,
            prompt_chunk_ms: 250.0,
            prefix_cache_bytes: 512 << 20,
            context_bytes: 0,
            speculate: true,
            mtp: Mtp::Auto,
            knowledge: None,
            knowledge_on: false,
            home: None,
        }
    }
}

impl Settings {
    /// The precision of a model's dense layers: the one asked for, else Q8_0 for MiniCPM5, whose FP32
    /// layers leave a 16 GB machine short of memory, and FP32 for every other model.
    pub fn dense_for(&self, model_type: &str) -> Dtype {
        self.dense.unwrap_or(match model_type {
            "minicpm5_moe" => Dtype::Q8_0,
            _ => Dtype::F32,
        })
    }

    /// Engine threads: --dense-threads, else the cores less one above two (the event loop and the
    /// expert pool keep a core, as node.matmul_threads did).
    pub fn engine_threads(&self) -> usize {
        if self.threads > 0 {
            return self.threads;
        }
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        if n > 2 {
            n - 1
        } else {
            n
        }
    }

    /// Chats run at once per model: --max-sessions, or 4 per logical core and at least 8.
    pub fn sessions(&self) -> usize {
        if self.max_sessions > 0 {
            return self.max_sessions;
        }
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        (4 * cores).max(8)
    }
}

/// A model the node serves: its folder, its name, and the namespace its expert ids carry ("" for
/// the primary, multimodel.py).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub dir: PathBuf,
    pub name: String,
    pub ns: String,
    pub primary: bool,
    /// this computer can't hold its dense layers: its chats run on another (`set_elsewhere`)
    pub away: bool,
}

/// The routed experts of one model, and what the chat events show of them.
pub struct Experts {
    pub remote: Arc<dyn Remote + Send + Sync>,
    /// Each chat's record of its calls; None when the source keeps none (every expert is
    /// computed here: the chat's report then says so).
    pub ledger: Option<Arc<dyn ChatLedger>>,
}

/// What a source keeps per chat, by the tag its rows carry (`gen::Request::tag`).
pub trait ChatLedger: Send + Sync {
    /// A chat starts, in privacy mode `mode` ("private" or "mesh"): its rows route by it.
    fn open(&self, chat: u64, mode: &str);
    /// The chat's expert calls since the last take (shown with each token, as the chat page's
    /// expert map draws them), in hfengine's trace shape.
    fn calls(&self, chat: u64) -> Vec<Value>;
    /// The chat ended: its privacy report (privacy.RequestPrivacy.report's keys).
    fn close(&self, chat: u64) -> Option<Value>;
}

/// Where a model's routed experts come from.
pub trait ExpertSource: Send + Sync {
    fn experts(&self, spec: &ModelSpec, folder: &Folder) -> Result<Experts, String>;
}

/// One model, loaded.
struct Loaded {
    spec: ModelSpec,
    family: String,
    bytes: u64,
    gen: Generator,
    tok: Tokenizer,
    /// None: the model has no chat template, and takes raw prompts only
    template: Option<ChatTemplate>,
    eos: Vec<u32>,
    sampling: Params,
    vocab: usize,
    /// the tokens a prompt and its reply may have together: `trained`, or what --context-mb holds
    context: usize,
    /// the model's own context window
    trained: usize,
    ledger: Option<Arc<dyn ChatLedger>>,
    /// the tool-call format the chat template teaches (None: tools are refused)
    tool_format: Option<Format>,
    /// the token that opens a call, when the tokenizer has one (banned inside thinking)
    open_ids: Vec<u32>,
    /// each token's bytes, for the call grammar: built at the first chat with tools
    texts: OnceLock<Arc<Vec<Vec<u8>>>>,
    /// a model with a vision tower: how it reads a chat's images
    vision: Option<Reader>,
    threads: usize,
    /// the dense layers `gen` runs, which a variant's edit is checked against
    model: Arc<Model>,
    /// the variants the owner accepted (brahma/variants.py), by the name a chat gives
    variants: RwLock<Vec<(String, Arc<Edit>)>>,
}

/// How a model with a vision tower reads images (once brahma/vision.py's job in the Python node):
/// the preprocessing, the markers the chat template writes for one image, and the tower.
struct Reader {
    proc: Processor,
    /// vision start, the image placeholder, vision end: the tokenizer's own strings
    markers: String,
    model: Arc<Model>,
}

impl Loaded {
    fn texts(&self) -> Arc<Vec<Vec<u8>>> {
        self.texts
            .get_or_init(|| Arc::new(toolgrammar::token_texts(&self.tok)))
            .clone()
    }

    fn variant(&self, name: &str) -> Option<Arc<Edit>> {
        let v = self.variants.read().unwrap();
        v.iter().find(|(n, _)| n == name).map(|(_, e)| e.clone())
    }
}

/// A model whose chats run on another of the owner's computers (`ModelSpec::away`): what the chat
/// page and the APIs ask of a model, without its dense layers.
struct Away {
    spec: ModelSpec,
    family: String,
    bytes: u64,
    tok: Tokenizer,
    trained: usize,
    tools: bool,
}

/// Whether a request's `want` names this model: its name, slug, path or folder name.
fn named(spec: &ModelSpec, want: &str) -> bool {
    let s = slug(want);
    let file = spec.dir.file_name();
    spec.name == want
        || slug(&spec.name) == s
        || spec.dir.to_string_lossy() == want
        || file.is_some_and(|f| slug(&f.to_string_lossy()) == s)
}

/// The chats of one node: every model it serves, each with its generator.
pub struct NodeChats {
    node_id: std::sync::atomic::AtomicU32,
    settings: Settings,
    source: Arc<dyn ExpertSource>,
    models: RwLock<Vec<Arc<Loaded>>>,
    /// the primary, when its chats run on another computer; `models` then holds the extra ones only
    away: RwLock<Option<Arc<Away>>>,
    /// where the chats of `away` run
    elsewhere: OnceLock<Arc<dyn ChatService>>,
    /// one load at a time (a model's dense layers can take minutes)
    loading: std::sync::Mutex<()>,
    /// the last chat tag given out (each reply's rows carry their own)
    tags: AtomicU64,
    /// facts read out of finished replies (--knowledge on)
    knowledge: RwLock<Option<Arc<Knowledge>>>,
    /// why the knowledge layer could not start or be emptied, the last time it was asked to
    knowledge_error: std::sync::Mutex<Option<String>>,
}

impl NodeChats {
    pub fn new(node_id: u32, settings: Settings, source: Arc<dyn ExpertSource>) -> NodeChats {
        NodeChats {
            node_id: std::sync::atomic::AtomicU32::new(node_id),
            settings,
            source,
            models: RwLock::new(Vec::new()),
            away: RwLock::new(None),
            elsewhere: OnceLock::new(),
            loading: std::sync::Mutex::new(()),
            tags: AtomicU64::new(0),
            knowledge: RwLock::new(None),
            knowledge_error: std::sync::Mutex::new(None),
        }
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn set_node_id(&self, id: u32) {
        self.node_id.store(id, Ordering::Relaxed);
    }

    /// The service that runs the chats of a model this computer can't hold (`ModelSpec::away`).
    pub fn set_elsewhere(&self, s: Arc<dyn ChatService>) {
        let _ = self.elsewhere.set(s);
    }

    /// The model `want` names (None: the primary), when its chats run on another computer.
    fn away(&self, want: Option<&str>) -> Option<Arc<Away>> {
        let a = self.away.read().unwrap().clone()?;
        match want {
            None | Some("") => Some(a),
            Some(w) => named(&a.spec, w).then_some(a),
        }
    }

    /// The node's knowledge layer: finished replies are read for facts, and attached documents
    /// may be replaced by the facts already read from them (knowledge.rs).
    /// The one it takes over from stops reading at once.
    pub fn set_knowledge(&self, k: Option<Arc<Knowledge>>) {
        let old = std::mem::replace(&mut *self.knowledge.write().unwrap(), k);
        if let Some(old) = old {
            old.close();
        }
    }

    /// Turns the knowledge layer on or off now, and with `forget` empties its store first. A
    /// store or schema that can't be read leaves it off: chats never depend on it.
    pub fn turn_knowledge(self: &Arc<Self>, on: bool, forget: bool) {
        let mut error = self
            .knowledge_error
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if on && !forget && self.knowledge().is_some() {
            return;
        }
        self.set_knowledge(None);
        let turn = || -> Result<(), String> {
            let Some(s) = self.settings.knowledge.as_ref() else {
                return Err("this node has no knowledge store".into());
            };
            if forget {
                knowledge::Store::wipe(&s.db)?;
            }
            if on {
                let k = Knowledge::open(s)?;
                let host: std::sync::Weak<dyn knowledge::Host> = Arc::downgrade(self) as _;
                k.set_host(host);
                self.set_knowledge(Some(k));
            }
            Ok(())
        };
        *error = turn().err();
        if let Some(e) = error.as_ref() {
            log::warn!("knowledge: {e}; chats run on without it");
        }
    }

    /// Why the knowledge layer is not running though it was asked to, or was not emptied.
    pub fn knowledge_error(&self) -> Option<String> {
        self.knowledge_error
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn knowledge(&self) -> Option<Arc<Knowledge>> {
        self.knowledge.read().unwrap().clone()
    }

    /// A model is open: chats can run.
    pub fn is_open(&self) -> bool {
        !self.models.read().unwrap().is_empty() || self.away(None).is_some()
    }

    /// The models to serve, primary first: new ones are opened (blocking: call it off the async
    /// runtime), ones no longer listed are dropped once their chats end. Errors name the model.
    pub fn set_models(&self, specs: &[ModelSpec]) -> Result<Vec<String>, String> {
        let _one = self.loading.lock().unwrap_or_else(|p| p.into_inner());
        if specs.iter().filter(|s| s.primary).count() > 1 {
            return Err("more than one primary model".into());
        }
        let mut seen = HashSet::new();
        for s in specs {
            if !seen.insert(slug(&s.name)) {
                return Err(format!("model {:?} is listed twice", s.name));
            }
        }
        let have: Vec<Arc<Loaded>> = self.models.read().unwrap().clone();
        let mut out = Vec::with_capacity(specs.len());
        let away = specs.iter().find(|s| s.away);
        if away.is_some_and(|s| !s.primary) {
            return Err("only the primary model's chats can run on another computer".into());
        }
        let same = |a: &Arc<Away>| Some(&a.spec) == away;
        let kept = self.away(None).filter(same);
        let away = match (away, kept) {
            (Some(s), None) => Some(Arc::new(
                open_away(s).map_err(|e| format!("{}: {e}", s.name))?,
            )),
            (_, kept) => kept,
        };
        for s in specs.iter().filter(|s| !s.away) {
            match have.iter().find(|m| &m.spec == s) {
                Some(m) => out.push(m.clone()),
                None => out.push(Arc::new(
                    self.open(s, specs.len())
                        .map_err(|e| format!("{}: {e}", s.name))?,
                )),
            }
        }
        out.sort_by_key(|m| !m.spec.primary);
        let names = away.iter().map(|a| a.spec.name.clone());
        let names = names
            .chain(out.iter().map(|m| m.spec.name.clone()))
            .collect();
        *self.models.write().unwrap() = out;
        *self.away.write().unwrap() = away;
        Ok(names)
    }

    /// The variants chats may name on model `name`, in place of those it had: (name, overlay
    /// folder). One whose overlay doesn't open is left out, and what went wrong is returned.
    pub fn set_variants(&self, name: &str, list: &[(String, PathBuf)]) -> Vec<String> {
        if self
            .away
            .read()
            .unwrap()
            .as_ref()
            .is_some_and(|a| a.spec.name == name)
        {
            return Vec::new(); // they edit dense layers, which are not here
        }
        let models = self.models.read().unwrap();
        let Some(m) = models.iter().find(|m| m.spec.name == name) else {
            return vec![format!("{name}: not a model of this node")];
        };
        let (mut open, mut errors) = (Vec::new(), Vec::new());
        for (id, dir) in list {
            match Edit::open(dir, &m.model) {
                Ok(e) => open.push((id.clone(), Arc::new(e))),
                Err(e) => errors.push(format!("{id}: {e}")),
            }
        }
        *m.variants.write().unwrap() = open;
        errors
    }

    /// One model's folder, tokenizer, chat template and token loop. `of`: how many models the node
    /// serves, which share the prefix cache's budget evenly (a model kept from an earlier list
    /// keeps the share it opened with).
    fn open(&self, spec: &ModelSpec, of: usize) -> Result<Loaded, String> {
        let dir = &spec.dir;
        let mut folder = Folder::open(dir).map_err(|e| e.to_string())?;
        folder.mtp = self.settings.speculate && self.settings.mtp != Mtp::Off;
        let tdir = dir.join("tokenizer");
        let tok = Tokenizer::from_dir(&tdir).map_err(|e| format!("{}: {e}", tdir.display()))?;
        let template =
            ChatTemplate::from_dir(&tdir).map_err(|e| format!("{}: {e}", tdir.display()))?;
        let eos = end_tokens(dir, &tok);
        let tool_format = toolgrammar::format_of(template.as_ref().map(ChatTemplate::source));
        let open_ids: Vec<u32> = tool_format
            .and_then(|f| tok.token_id(f.open()))
            .into_iter()
            .collect();
        let sampling = sampling_for(dir);
        let family = folder.cfg.model_type.clone();
        let vocab = folder.cfg.vocab;
        let trained = context_window(&folder);
        let experts = self.source.experts(spec, &folder)?;
        let mut model = folder
            .model(self.settings.dense_for(&family))
            .map_err(|e| e.to_string())?;
        // the dense layers stay on the CPU kernels; a long prompt's attention goes where the
        // experts are
        model.gpu_attn = GpuAttn::new(brahma_kernels::device::default_gpu());
        let model = Arc::new(model);
        let kv = self.settings.kv.for_head_dim(model.cfg.head_dim);
        let context = held(
            trained,
            self.settings.context_bytes,
            Session::token_bytes(&model.cfg, kv),
        );
        let vision = reader(&folder, &model, &tok)?;
        let gen = Generator::new(
            model.clone(),
            Some(experts.remote),
            GenOptions {
                threads: self.settings.engine_threads(),
                kv,
                max_sessions: self.settings.sessions(),
                prompt_chunk_ms: self.settings.prompt_chunk_ms,
                prefix_cache_bytes: self.settings.prefix_cache_bytes / of.max(1),
                speculate: if self.settings.speculate {
                    brahma_engine::draft::MAX_DRAFT
                } else {
                    0
                },
                mtp: self.settings.mtp,
            },
        );
        Ok(Loaded {
            spec: spec.clone(),
            family,
            bytes: folder_bytes(dir),
            gen,
            tok,
            template,
            eos,
            sampling,
            vocab,
            context,
            trained,
            ledger: experts.ledger,
            tool_format,
            open_ids,
            texts: OnceLock::new(),
            vision,
            threads: self.settings.engine_threads(),
            model,
            variants: RwLock::default(),
        })
    }

    /// The model a request names (its name, slug, or folder name, or one of its variants); the
    /// primary for None.
    fn resolve(&self, model: Option<&str>) -> Result<Arc<Loaded>, ChatError> {
        let models = self.models.read().unwrap();
        let Some(first) = models.first() else {
            if let (Some(a), Some(w)) = (self.away(None), model) {
                return Err(ChatError::NoModel(format!(
                    "this computer runs {}, on another of its owner's computers, not {:?}",
                    a.spec.name,
                    w.chars().take(80).collect::<String>()
                )));
            }
            return Err(ChatError::Busy("this node has no model loaded yet".into()));
        };
        let want = match model {
            None | Some("") => return Ok(first.clone()),
            Some(m) => m,
        };
        let hit = models.iter().find(|m| named(&m.spec, want));
        let hit = hit.or_else(|| models.iter().find(|m| m.variant(want).is_some()));
        hit.cloned().ok_or_else(|| {
            let names: Vec<&str> = models.iter().map(|m| m.spec.name.as_str()).collect();
            ChatError::NoModel(format!(
                "this node does not host model {:?} (it hosts {})",
                want.chars().take(80).collect::<String>(),
                names.join(", ")
            ))
        })
    }

    /// A reply run to its end: generate's return dict, or the error.
    pub fn generate(&self, req: ChatRequest) -> Result<Value, String> {
        let mut h = self.start(req).map_err(|e| e.to_string())?;
        let mut last = None;
        while let Some(ev) = h.events.blocking_recv() {
            last = Some(ev);
        }
        match last {
            Some(mut ev) if ev.get("type").and_then(Value::as_str) == Some("result") => {
                if let Some(o) = ev.as_object_mut() {
                    o.remove("type");
                }
                Ok(ev)
            }
            Some(ev) => Err(ev
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("the reply ended without a result")
                .to_string()),
            None => Err("the reply ended without a result".into()),
        }
    }
}

impl ChatService for NodeChats {
    fn start(&self, mut req: ChatRequest) -> Result<ChatHandle, ChatError> {
        if self.away(req.model.as_deref()).is_some() {
            let to = self.elsewhere.get();
            let to =
                to.ok_or_else(|| ChatError::Busy("no other computer runs chats here".into()))?;
            if !req.images.is_empty() {
                let why = "this computer's chats run on another one, which takes no images from it";
                return Err(ChatError::Bad(why.into()));
            }
            req.model = None; // the one both run, whatever its folder is called there
            return to.start(req);
        }
        let m = self.resolve(req.model.as_deref())?;
        let params = params_of(&req, m.sampling)?;
        check_stop(&req.stop).map_err(|e| ChatError::Bad(e.to_string()))?;
        let tools = tools_for(&m, req.tools.as_ref()).map_err(ChatError::Bad)?;
        if !PRIVACY_MODES.contains(&req.privacy_mode.as_str()) {
            return Err(ChatError::Bad(format!(
                "privacy_mode must be one of private, mesh, not {:?}",
                req.privacy_mode
            )));
        }
        if req.max_new == Some(0) {
            return Err(ChatError::Bad("max_new must be at least 1".into()));
        }
        let knowledge = self.knowledge();
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let edit = req.model.as_deref().and_then(|n| m.variant(n));
        let job = Job {
            m,
            edit,
            req,
            params,
            tools,
            knowledge,
            cancel: cancel.clone(),
            node: self.node_id.load(Ordering::Relaxed),
            tag: self.tags.fetch_add(1, Ordering::Relaxed) + 1,
            tx,
        };
        std::thread::Builder::new()
            .name("chat".into())
            .spawn(move || job.run())
            .map_err(|e| ChatError::Busy(format!("no thread for the chat: {e}")))?;
        Ok(ChatHandle { events: rx, cancel })
    }

    fn models(&self) -> Vec<ModelInfo> {
        let info = |spec: &ModelSpec, bytes: u64, family: &str| ModelInfo {
            id: spec.name.clone(),
            path: spec.dir.to_string_lossy().into_owned(),
            primary: spec.primary,
            bytes,
            family: family.to_string(),
        };
        let away = self.away(None);
        let away = away.iter().map(|a| info(&a.spec, a.bytes, &a.family));
        let models = self.models.read().unwrap();
        let here = models.iter().map(|m| info(&m.spec, m.bytes, &m.family));
        away.chain(here).collect()
    }

    fn runs_here(&self) -> bool {
        self.away(None).is_none()
    }

    fn variants(&self) -> Vec<String> {
        let models = self.models.read().unwrap();
        let names = |m: &Arc<Loaded>| -> Vec<String> {
            let v = m.variants.read().unwrap();
            v.iter().map(|(n, _)| n.clone()).collect()
        };
        models.iter().flat_map(names).collect()
    }

    fn load(&self, model: Option<&str>) -> Load {
        if self.away(model).is_some() {
            return Load::default();
        }
        match self.resolve(model) {
            Ok(m) => {
                let l = m.gen.load();
                Load {
                    active: l.active,
                    in_pass: l.in_pass,
                    queued: l.queued,
                }
            }
            Err(_) => Load::default(),
        }
    }

    fn node_id(&self) -> u32 {
        self.node_id.load(Ordering::Relaxed)
    }

    fn prefix_cache(&self, model: &str) -> Option<(u64, u64)> {
        if self.away(Some(model)).is_some() {
            return None;
        }
        let m = self.resolve(Some(model)).ok()?;
        let st = m.gen.stats();
        let p = st.get("prefix")?;
        if !p.get("enabled").and_then(Value::as_bool).unwrap_or(false) {
            return None;
        }
        let n = |k: &str| p.get(k).and_then(Value::as_u64).unwrap_or(0);
        Some((n("hits"), n("misses")))
    }

    fn reads_images(&self, model: Option<&str>) -> bool {
        self.away(model).is_none() && self.resolve(model).is_ok_and(|m| m.vision.is_some())
    }

    fn calls_tools(&self, model: Option<&str>) -> bool {
        if let Some(a) = self.away(model) {
            return a.tools;
        }
        self.resolve(model).is_ok_and(|m| m.tool_format.is_some())
    }

    fn count_tokens(&self, model: Option<&str>, text: &str) -> Option<usize> {
        if let Some(a) = self.away(model) {
            return Some(a.tok.encode(text, false).len());
        }
        let m = self.resolve(model).ok()?;
        let n = m.tok.encode(text, false).len();
        Some(n)
    }

    fn max_length(&self, model: Option<&str>) -> Option<usize> {
        if let Some(a) = self.away(model) {
            return Some(a.trained);
        }
        Some(self.resolve(model).ok()?.context)
    }
}

/// What this node needs of a model whose chats run on another computer: no dense layer is read.
fn open_away(spec: &ModelSpec) -> Result<Away, String> {
    let folder = Folder::open(&spec.dir).map_err(|e| e.to_string())?;
    let tdir = spec.dir.join("tokenizer");
    let at = |e: String| format!("{}: {e}", tdir.display());
    let tok = Tokenizer::from_dir(&tdir).map_err(|e| at(e.to_string()))?;
    let template = ChatTemplate::from_dir(&tdir).map_err(|e| at(e.to_string()))?;
    Ok(Away {
        spec: spec.clone(),
        family: folder.cfg.model_type.clone(),
        bytes: folder_bytes(&spec.dir),
        tok,
        trained: context_window(&folder),
        tools: toolgrammar::format_of(template.as_ref().map(ChatTemplate::source)).is_some(),
    })
}

/// The context window of a model that names none anywhere.
const DEFAULT_CONTEXT: usize = 4096;
/// Too little memory for a chat's keys and values never cuts the window below this.
const MIN_CONTEXT: usize = 4096;
/// The tokens the chat template writes around a message, about.
const MESSAGE_TOKENS: usize = 8;

/// The window a machine gives a model trained for `trained` tokens: what `bytes` hold at
/// `per_token` (either 0: no limit).
fn held(trained: usize, bytes: usize, per_token: usize) -> usize {
    if bytes == 0 || per_token == 0 {
        return trained;
    }
    trained.min((bytes / per_token).max(MIN_CONTEXT))
}

/// The tokens the model was trained to hold, prompt and reply together: arch.json's
/// max_position_embeddings; for a folder converted without it, its family's. A tokenizer's
/// model_max_length comes last, because it can be far above what the model was trained on
/// (Marco-Nano's says 131,072 and its config 32,768).
fn context_window(folder: &Folder) -> usize {
    let c = &folder.cfg;
    if let Some(n) = folder
        .arch
        .get("max_position_embeddings")
        .and_then(Value::as_u64)
        .filter(|&n| n > 0)
    {
        return n as usize;
    }
    let theta = folder.arch.get("rope_theta").and_then(Value::as_f64);
    let theta = theta.unwrap_or(0.0);
    match c.model_type.as_str() {
        "granitemoe" => 131_072,
        "qwen2_moe" => 8192,
        // the 2507 and Coder releases, told by their RoPE base, then Marco-Nano, then Qwen3
        "qwen3_moe" if theta >= 5e6 => 262_144,
        "qwen3_moe" if c.hidden == 1024 => 32_768,
        "qwen3_moe" => 40_960,
        "qwen4_moe" | "qwen4_moe_text" => 1_048_576,
        _ => {
            let p = folder.dir.join("tokenizer").join("tokenizer_config.json");
            std::fs::read_to_string(p)
                .ok()
                .and_then(|t| serde_json::from_str::<Value>(&t).ok())
                .and_then(|v| v.get("model_max_length").and_then(Value::as_f64))
                // a real number: tokenizers that name none write 1e30
                .filter(|n| (1.0..1e7).contains(n))
                .map_or(DEFAULT_CONTEXT, |n| n as usize)
        }
    }
}

/// The longest passage, in tokens, whose repeats count as a loop.
const LOOP_PERIOD: usize = 256;
/// A loop is a passage said this many times over, and at least LOOP_TOKENS of it.
const LOOP_TIMES: usize = 8;
/// About eighteen times "I'm going to say less.", a few seconds of a reply.
const LOOP_TOKENS: usize = 128;
/// A unit this short may be a row of zeros, dots or dashes that belongs in the reply: it takes
/// LOOP_SHORT_TOKENS of it.
const LOOP_SHORT: usize = 4;
const LOOP_SHORT_TOKENS: usize = 512;
/// A reply the caller gave a length may repeat itself up to here. Coding agents ask for thousands
/// of tokens, and a loop would hold them for minutes.
const LOOP_LIMITED: usize = 2048;
/// A reply is checked for a loop every this many tokens.
const LOOP_EVERY: usize = 16;

/// Whether the reply has come to repeat one passage and nothing else, and how many of its tokens
/// to keep then: up to the end of the passage's second time. Without a limit on its length such a
/// reply would run until the context is full.
fn looping(out: &[u32]) -> Option<usize> {
    // the shortest period is the passage: longer ones only repeat it
    let (p, same) = (1..=LOOP_PERIOD)
        .map(|p| {
            // this many of the last tokens equal the ones p before them
            let same = out
                .iter()
                .rev()
                .zip(out.iter().rev().skip(p))
                .take_while(|(a, b)| a == b)
                .count();
            (p, same)
        })
        .find(|&(p, same)| same >= LOOP_TOKENS.max(p * LOOP_TIMES))?;
    // the loop began p tokens before those
    (p > LOOP_SHORT || same >= LOOP_SHORT_TOKENS).then(|| out.len() - same + p)
}

/// The kept part of a looping reply, up to its last whole sentence or line when one ends in its
/// second half (a loop is found at any token of its passage).
fn whole(text: &str) -> &str {
    let end = text
        .char_indices()
        .rev()
        .find(|(_, c)| matches!(c, '\n' | '.' | '!' | '?' | '。' | '！' | '？'))
        .map_or(0, |(i, c)| i + c.len_utf8());
    if end * 2 > text.len() {
        text[..end].trim_end()
    } else {
        text.trim_end()
    }
}

/// A model's image reader, when its folder has a vision tower: preprocessor_config.json (the
/// checkpoint's mean, std and pixel bounds) and the markers for one image, which must be single
/// tokens of its tokenizer.
fn reader(folder: &Folder, model: &Arc<Model>, tok: &Tokenizer) -> Result<Option<Reader>, String> {
    let (Some(v), Some(arch)) = (model.cfg.vision.as_ref(), folder.vision()) else {
        return Ok(None);
    };
    let path = folder.dir.join("preprocessor_config.json");
    let config: Option<Value> = match std::fs::read_to_string(&path) {
        Ok(t) => Some(serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display()))?),
        Err(_) => None,
    };
    let proc = Processor::new(v, config.as_ref()).map_err(|e| e.to_string())?;
    let id = |k: &str| {
        arch.get(k)
            .and_then(Value::as_u64)
            .map(|x| x as u32)
            .ok_or_else(|| format!("arch.json: vision.{k} missing"))
    };
    let ids = [id("vision_start")?, v.image_token, id("vision_end")?];
    let markers = tok.decode(&ids, false);
    if tok.encode(&markers, false) != ids {
        return Err(format!(
            "the tokenizer does not read the image markers {markers:?} as the tokens {ids:?}"
        ));
    }
    Ok(Some(Reader {
        proc,
        markers,
        model: model.clone(),
    }))
}

/// The messages with `n` images' markers in front of the last user message's text
/// (vision.with_markers).
fn with_markers(msgs: &[Value], marks: &str) -> Result<Vec<Value>, String> {
    let mut out = msgs.to_vec();
    for m in out.iter_mut().rev() {
        if m.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        let text = match m.get("content") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(_) => return Err("images go with a text message".into()),
        };
        m["content"] = json!(format!("{marks}{text}"));
        return Ok(out);
    }
    Err("images need a user message".into())
}

impl knowledge::Host for NodeChats {
    fn busy(&self) -> bool {
        self.models.read().unwrap().iter().any(|m| {
            let l = m.gen.load();
            l.active + l.queued > 0
        })
    }

    fn generate(&self, req: ChatRequest) -> Result<Value, String> {
        NodeChats::generate(self, req)
    }
}

/// One reply, on its own thread.
struct Job {
    m: Arc<Loaded>,
    /// the variant the chat names
    edit: Option<Arc<Edit>>,
    req: ChatRequest,
    params: Params,
    /// the request's tools, checked and in canonical order
    tools: Option<Value>,
    knowledge: Option<Arc<Knowledge>>,
    cancel: Arc<AtomicBool>,
    node: u32,
    /// this reply's rows' tag (its record in the model's ledger)
    tag: u64,
    tx: mpsc::UnboundedSender<Value>,
}

impl Job {
    fn run(self) {
        let t0 = Instant::now();
        if let Some(l) = &self.m.ledger {
            l.open(self.tag, &self.req.privacy_mode);
        }
        let out = self.reply(t0);
        if let Some(l) = &self.m.ledger {
            l.close(self.tag);
        }
        let ev = match out {
            Ok(r) => r,
            Err(e) => json!({"type": "error", "error": e}),
        };
        let _ = self.tx.send(ev);
    }

    /// The prompt's tokens; `messages` stand for the request's (compacted by the knowledge layer).
    /// The conversation goes through the model's chat template (as transformers'
    /// apply_chat_template, then encoded without special tokens around it), a raw prompt is
    /// encoded with them, as hfengine.encode did.
    fn prompt(&self, messages: Option<&Vec<Value>>) -> Result<Vec<u32>, String> {
        let m = &self.m;
        let req = &self.req;
        let (mut messages, mut prompt) = (messages.cloned(), req.prompt.clone());
        if !req.images.is_empty() {
            // one placeholder per image before the last user message's text (vision.with_markers)
            let r = m
                .vision
                .as_ref()
                .ok_or("this model has no vision tower: images go through the captioner")?;
            let marks = r.markers.repeat(req.images.len());
            match messages.as_mut() {
                Some(msgs) => *msgs = with_markers(msgs, &marks)?,
                None => prompt = format!("{marks}{prompt}"),
            }
        }
        match messages.as_deref() {
            Some(msgs) if !msgs.is_empty() => {
                let t = m.template.as_ref().ok_or_else(|| {
                    "this model has no chat template: send a raw prompt".to_string()
                })?;
                let text = render(t, msgs, self.tools.as_ref(), req.resume)?;
                Ok(m.tok.encode(&text, false))
            }
            _ => Ok(m.tok.encode(&prompt, true)),
        }
    }

    /// The prompt's tokens, without the chat's oldest turns when it has outgrown the context window
    /// (window.rs), and how many messages that left out.
    fn fitted(&self, messages: Option<&Vec<Value>>) -> Result<(Vec<u32>, usize), String> {
        let m = &self.m;
        let all = self.prompt(messages)?;
        let mut room = window::prompt_room(m.context, self.req.max_new);
        let Some(msgs) = messages.filter(|_| all.len() > room) else {
            return Ok((all, 0));
        };
        let count = |v: &Value| {
            let text = |v: &Value| match v {
                Value::Null => 0,
                Value::String(s) => m.tok.encode(s, false).len(),
                v => m.tok.encode(&v.to_string(), false).len(),
            };
            let get = |k| v.get(k).map_or(0, text);
            get("content") + get("reasoning_content") + get("tool_calls") + MESSAGE_TOKENS
        };
        let tools = self.tools.as_ref().map_or(0, |t| {
            m.tok.encode(&t.to_string(), false).len() + MESSAGE_TOKENS
        });
        // counts come out a little under the template's own: a prompt still too long is cut again
        // to a smaller room, until only the last turn is left
        loop {
            let (kept, gone) = window::fit(msgs, room, tools, &count);
            let ids = self.prompt(Some(&kept))?;
            if ids.len() < m.context || room < MESSAGE_TOKENS {
                return Ok((ids, gone));
            }
            room /= 2;
        }
    }

    fn reply(&self, t0: Instant) -> Result<Value, String> {
        let m = &self.m;
        let req = &self.req;
        // the knowledge layer: attached documents the question's facts cover go as those facts
        let kn = self.knowledge.as_ref().filter(|_| req.knowledge);
        let mut compacted = None;
        let mut messages = req.messages.clone();
        if let (Some(k), Some(msgs)) = (kn.filter(|k| k.inject()), req.messages.as_ref()) {
            if !msgs.is_empty() {
                let count = |t: &str| m.tok.encode(t, false).len();
                let (out, report) = k.compact(msgs, &req.cache_scope, &req.privacy_mode, &count);
                messages = Some(out);
                compacted = Some(report);
            }
        }
        // and the kept facts the question names go in front of it
        if let (Some(k), Some(msgs)) = (kn.filter(|_| !req.probe), messages.as_ref()) {
            let facts = k.recall(msgs, &req.cache_scope, &req.privacy_mode);
            messages = Some(knowledge::with_recalled(msgs, &facts));
        }
        let (ids, forgot) = self.fitted(messages.as_ref())?;
        let eos = &m.eos;
        if ids.is_empty() {
            return Err("the prompt is empty".into());
        }
        let (ids, images) = self.images(ids)?;
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= m.vocab) {
            return Err(format!("token {bad} is outside the model's vocabulary"));
        }
        let scope = format!("{}|{}", req.cache_scope, req.privacy_mode);
        // a call the reply writes keeps to its tools' grammar
        let constraint = match (self.tools.as_ref(), m.tool_format) {
            (Some(tools), Some(fmt)) => Some(Box::new(Guard::new(
                toolgrammar::tools_by_name(tools),
                fmt,
                m.texts(),
                eos.to_vec(),
                m.open_ids.clone(),
            ))
                as Box<dyn brahma_engine::gen::Constraint>),
            _ => None,
        };
        // the reply may fill what the context has left; the request's own limit can be lower
        let room = m.context.saturating_sub(ids.len());
        if room == 0 {
            return Err(format!(
                "this is too long for the model: {} tokens, and its maximum context length here is {}",
                ids.len(),
                m.context
            ));
        }
        let max_new = req.max_new.map_or(room, |n| n.min(room));
        let events = m.gen.submit(Request {
            prompt: ids.clone(),
            params: self.params,
            seed: req.seed,
            max_new,
            eos: eos.to_vec(),
            stop_ids: Vec::new(),
            cache_scope: Some(scope),
            cancel: self.cancel.clone(),
            tag: self.tag,
            constraint,
            probe: req.probe,
            lens: req.lens,
            edit: self.edit.clone(),
            images,
        });
        let mut text = TextOut::new(&req.stop);
        let mut dec = DecodeStream::new(false);
        let mut out: Vec<u32> = Vec::new();
        let mut lat: Vec<f64> = Vec::new();
        // why this loop ended the reply before the generator did
        let mut ended: Option<&str> = None;
        // a looping reply's tokens before its repeats
        let mut kept: Option<usize> = None;
        // an answer from the facts, before it says a sentence again
        let mut once: Option<String> = None;
        let mut ttft = 0.0;
        let mut cached = 0usize;
        // what each step called goes out with its event and is not kept
        let take_calls = || m.ledger.as_ref().map_or_else(Vec::new, |l| l.calls(self.tag));
        let fin: Finished = loop {
            let ev = match events.recv() {
                Ok(ev) => ev,
                Err(_) => return Err("the model's generator stopped".into()),
            };
            match ev {
                Event::Prefill { tokens, cached: c } => {
                    cached = c;
                    ttft = t0.elapsed().as_secs_f64();
                    let calls = take_calls();
                    self.send(json!({"type": "prefill", "tokens": tokens, "cached": c,
                        "ms": round1(ttft * 1e3), "calls": calls}));
                }
                Event::Token { id, ms, probe, .. } => {
                    if ended.is_some() || eos.contains(&id) {
                        continue;
                    }
                    out.push(id);
                    if out.len() > 1 {
                        lat.push(ms / 1e3); // the first token's time is the prompt's (ttft_s)
                    }
                    // whole characters only: a token can end inside one
                    let piece = if m.tok.is_special(id) {
                        None
                    } else {
                        dec.step(&m.tok, id)
                    };
                    let (delta, hit) = text.add(piece.as_deref().unwrap_or(""));
                    let calls = take_calls();
                    let mut ev = json!({"type": "token", "text": delta, "id": id,
                        "step": out.len() - 1, "ms": round1(ms), "calls": calls});
                    if let Some(p) = probe {
                        ev["act"] = super::probe::act(&p, id, &m.tok);
                    }
                    self.send(ev);
                    if hit {
                        ended = Some("stop");
                    } else if let Some(n) =
                        req.facts.then(|| about::said_twice(&text.text)).flatten()
                    {
                        once = Some(text.text[..n].trim_end().to_string());
                        ended = Some("stop");
                    } else if (req.max_new.is_none() || out.len() >= LOOP_LIMITED)
                        && out.len() % LOOP_EVERY == 0
                    {
                        kept = looping(&out);
                        if kept.is_some() {
                            ended = Some("loop");
                        }
                    }
                    if ended.is_some() {
                        self.cancel.store(true, Ordering::SeqCst);
                    }
                }
                Event::Done(f) => break f,
            }
        };
        if let Some(e) = fin.error.as_ref() {
            return Err(e.clone());
        }
        if ended != Some("stop") {
            // the bytes of an unfinished character, shown as the replacement character
            text.add(&dec.finish(&m.tok));
        }
        let rest = text.finish();
        if !rest.is_empty() {
            // text held back for a stop string that never came
            self.send(json!({"type": "token", "text": rest, "id": Value::Null,
                "step": out.len().saturating_sub(1), "ms": 0.0, "calls": []}));
        }
        if let Some(n) = kept {
            // the page shows the reply without the repeats, and the chat's next turn is sent it
            // without them: a model that reads its own loop falls back into it
            let mut dec = DecodeStream::new(false);
            let said: String = out[..n]
                .iter()
                .filter(|&&t| !m.tok.is_special(t))
                .filter_map(|&t| dec.step(&m.tok, t))
                .collect();
            once = Some(whole(&said).to_string());
        }
        if let Some(said) = once {
            text.text = said;
            self.send(json!({"type": "revise", "text": text.text}));
        }
        let stop = ended.unwrap_or_else(|| match stop_name(fin.reason) {
            "length" if req.max_new.map_or(true, |n| n > max_new) => "context",
            s => s,
        });
        if fin.ttft_s > 0.0 {
            ttft = fin.ttft_s;
        }
        let mut r = Map::new();
        r.insert("type".into(), json!("result"));
        r.insert("vertex_compute".into(), json!("local"));
        r.insert("vertex_fallback".into(), json!(false));
        let report = m.ledger.as_ref().and_then(|l| l.close(self.tag));
        r.insert(
            "privacy".into(),
            report.unwrap_or_else(|| local_report(&req.privacy_mode, self.node)),
        );
        r.insert("text".into(), json!(text.text));
        r.insert("prompt_tokens".into(), json!(ids.len()));
        r.insert("cached_tokens".into(), json!(cached.max(fin.cached_tokens)));
        r.insert("read_by".into(), Value::Null);
        r.insert("new_tokens".into(), json!(out.len()));
        r.insert("ttft_s".into(), json!(ttft));
        r.insert(
            "prefill_tok_s".into(),
            json!(prefill_rate(ids.len(), cached.max(fin.cached_tokens), ttft)),
        );
        if req.token_ids {
            r.insert("prompt_ids".into(), json!(ids));
            r.insert("token_ids".into(), json!(out));
        }
        r.insert("stop".into(), json!(stop));
        r.insert("context".into(), json!(m.context));
        r.insert("context_trained".into(), json!(m.trained));
        r.insert("forgot".into(), json!(forgot));
        r.insert("token_latency_s".into(), json!(lat));
        r.insert("elapsed_s".into(), json!(t0.elapsed().as_secs_f64()));
        r.insert("node".into(), json!(self.node));
        // a variant's reply says so: it must not pass for the stock model's
        let variant = req.model.as_ref().filter(|_| self.edit.is_some());
        r.insert("model".into(), json!(variant.unwrap_or(&m.spec.name)));
        if let Some(c) = compacted.filter(|c| c.get("docs").and_then(Value::as_u64) > Some(0)) {
            r.insert("compact_context".into(), c);
        }
        if let Some(k) = kn.filter(|_| !req.probe && !text.text.is_empty()) {
            // read for facts after the reply, off its path: the chat as it was sent
            let asked = req
                .messages
                .clone()
                .unwrap_or_else(|| vec![json!({"role": "user", "content": req.prompt})]);
            k.observe(
                &asked,
                &text.text,
                &req.cache_scope,
                &req.privacy_mode,
                &m.spec.name,
            );
        }
        Ok(Value::Object(r))
    }

    /// The prompt's image placeholders widened to the images' rows, and the vision tower's
    /// embeddings for them (vision.prompt_images): the tower runs once over all the images.
    fn images(&self, ids: Vec<u32>) -> Result<(Vec<u32>, Vec<PromptImage>), String> {
        if self.req.images.is_empty() {
            return Ok((ids, Vec::new()));
        }
        let r = self
            .m
            .vision
            .as_ref()
            .ok_or("this model has no vision tower")?;
        let mut pixels = Vec::new();
        let mut grids = Vec::with_capacity(self.req.images.len());
        for img in &self.req.images {
            let p = r.proc.image(img).map_err(|e| e.to_string())?;
            pixels.extend_from_slice(&p.pixels);
            grids.push(p.grid);
        }
        let cells: Vec<[usize; 3]> = grids.iter().map(|&g| r.proc.cells(g)).collect();
        let (ids, rows) = brahma_engine::image::expand(&ids, r.proc.image_token, &cells)
            .map_err(|e| e.to_string())?;
        let tower = r
            .model
            .vision
            .as_ref()
            .ok_or("this model has no vision tower")?;
        let embeds = tower
            .run(&pixels, &grids, self.m.threads)
            .map_err(|e| e.to_string())?;
        let h = r.model.cfg.hidden;
        let mut out = Vec::with_capacity(rows.len());
        let mut at = 0;
        for (row, grid) in rows.into_iter().zip(cells) {
            let n: usize = grid.iter().product::<usize>() * h;
            out.push(PromptImage {
                row,
                grid,
                embeds: embeds[at..at + n].to_vec(),
            });
            at += n;
        }
        Ok((ids, out))
    }

    fn send(&self, v: Value) {
        let _ = self.tx.send(v);
    }
}

/// Tokens of the prompt read in a second: those not held from an earlier turn, over the time to the
/// first token. Nothing read: 0.
fn prefill_rate(prompt: usize, cached: usize, ttft_s: f64) -> f64 {
    if ttft_s <= 0.0 {
        return 0.0;
    }
    round1(prompt.saturating_sub(cached) as f64 / ttft_s)
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// The generator's reason as hfengine named it: "eos" (an end token), "length" (max_new),
/// "stop" (a stop string), "cancel".
fn stop_name(reason: &str) -> &'static str {
    match reason {
        "eos" => "eos",
        "stop" => "stop",
        "cancel" => "cancel",
        _ => "length",
    }
}

/// The request's sampling, its unset values the model's (generation_config.json over DEFAULTS),
/// in the ranges effort.check allows.
fn params_of(req: &ChatRequest, d: Params) -> Result<Params, ChatError> {
    let check = |name: &str, v: Option<f64>, lo: f64, hi: f64| -> Result<(), ChatError> {
        match v {
            Some(x) if !(lo..=hi).contains(&x) => Err(ChatError::Bad(format!(
                "{name} must be a number from {lo} to {hi}"
            ))),
            _ => Ok(()),
        }
    };
    check("temperature", req.temperature, 0.0, 5.0)?;
    check("top_p", req.top_p, 1e-6, 1.0)?;
    check(
        "top_k",
        req.top_k.map(|k| k as f64),
        0.0,
        (1u64 << 20) as f64,
    )?;
    check("repetition_penalty", req.repetition_penalty, 0.5, 2.0)?;
    Ok(Params {
        temperature: req.temperature.map_or(d.temperature, |x| x as f32),
        top_p: req.top_p.map_or(d.top_p, |x| x as f32),
        top_k: req.top_k.unwrap_or(d.top_k),
        repetition_penalty: req
            .repetition_penalty
            .map_or(d.repetition_penalty, |x| x as f32),
    })
}

/// generation_config.json's sampling over DEFAULT_SAMPLING (effort.sampling_for): values out of
/// effort's ranges are ignored.
pub fn sampling_for(dir: &Path) -> Params {
    let mut p = DEFAULT_SAMPLING;
    let Some(cfg) = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
    else {
        return p;
    };
    let num = |k: &str, lo: f64, hi: f64| {
        cfg.get(k)
            .filter(|v| !v.is_boolean())
            .and_then(Value::as_f64)
            .filter(|x| (lo..=hi).contains(x))
    };
    if let Some(x) = num("temperature", 0.0, 5.0) {
        p.temperature = x as f32;
    }
    if let Some(x) = num("top_p", 1e-6, 1.0) {
        p.top_p = x as f32;
    }
    if let Some(x) = num("top_k", 0.0, (1u64 << 20) as f64).filter(|x| x.fract() == 0.0) {
        p.top_k = x as usize;
    }
    if let Some(x) = num("repetition_penalty", 0.5, 2.0) {
        p.repetition_penalty = x as f32;
    }
    p
}

/// The tokens that end a reply: generation_config.json's eos_token_id (a number or a list), the
/// tokenizer's end token and its special tokens (hfengine's eos_token_id plus all_special_ids).
pub fn end_tokens(dir: &Path, tok: &Tokenizer) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut add = |id: u32| {
        if !out.contains(&id) {
            out.push(id);
        }
    };
    if let Some(v) = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|g| g.get("eos_token_id").cloned())
    {
        match v {
            Value::Number(n) => n.as_u64().into_iter().for_each(|x| add(x as u32)),
            Value::Array(a) => a
                .iter()
                .filter_map(Value::as_u64)
                .for_each(|x| add(x as u32)),
            _ => {}
        }
    }
    tok.eos_id().into_iter().for_each(&mut add);
    tok.special_ids().iter().copied().for_each(add);
    out
}

/// The request's tools as the chat template takes them (toolgrammar.check_tools), in an order
/// that doesn't change the prompt's tokens: by function name, each tool's keys sorted (serde_json
/// keeps object keys sorted; hfengine sorted them the same way). Tools need a chat template that
/// teaches a tool-call format the API reads back (Qwen3's <tool_call> JSON or Qwen3-Coder's XML):
/// another would drop them unseen or teach calls no parser reads.
fn tools_for(m: &Loaded, tools: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(Value::Array(mut list)) = crate::chatapi::tools::check_tools(tools)? else {
        return Ok(None);
    };
    if m.tool_format.is_none() {
        return Err(NO_TOOL_FORMAT.into());
    }
    let name = |t: &Value| t["function"]["name"].as_str().unwrap_or("").to_string();
    list.sort_by_key(name);
    Ok(Some(Value::Array(list)))
}

/// The conversation through the chat template: a resumed reply (the last message the assistant's)
/// continues that message, anything else gets the assistant's turn opened. A template that
/// refuses a system message (Mistral's) gets it folded into the first user message.
fn render(
    t: &ChatTemplate,
    msgs: &[Value],
    tools: Option<&Value>,
    resume: bool,
) -> Result<String, String> {
    let cont = resume
        && msgs
            .last()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            == Some("assistant");
    let opts = Apply {
        tools: tools.map(JValue::from_json),
        documents: None,
        add_generation_prompt: !cont,
        continue_final_message: cont,
        vars: JMap::new(),
        now: Clock::now_local(),
    };
    let apply = |msgs: Vec<Value>| t.apply(&JValue::from_json(&Value::Array(msgs)), &opts);
    match apply(msgs.to_vec()) {
        Ok(text) => Ok(text),
        Err(e) => match fold_system(msgs) {
            Some(folded) => apply(folded).map_err(|e| e.to_string()),
            None => Err(e.to_string()),
        },
    }
}

/// System messages folded into the first user message, for chat templates without a system
/// role; None when there is nothing to fold (no system message, one whose content is not text,
/// or no user message with text).
fn fold_system(msgs: &[Value]) -> Option<Vec<Value>> {
    let role = |m: &Value| m.get("role").and_then(Value::as_str).map(str::to_string);
    let mut texts = Vec::new();
    for m in msgs.iter().filter(|m| role(m).as_deref() == Some("system")) {
        texts.push(m.get("content")?.as_str()?.to_string());
    }
    if texts.is_empty() {
        return None;
    }
    let mut rest: Vec<Value> = msgs
        .iter()
        .filter(|m| role(m).as_deref() != Some("system"))
        .cloned()
        .collect();
    let i = rest.iter().position(|m| {
        role(m).as_deref() == Some("user") && m.get("content").is_some_and(Value::is_string)
    })?;
    let first = rest[i]["content"].as_str().unwrap_or("").to_string();
    texts.push(first);
    rest[i]["content"] = Value::String(texts.join("\n\n"));
    Some(rest)
}

/// model_graph.slug as multimodel.model_slug uses it: lower case letters, digits and dashes.
pub fn slug(name: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for c in name.chars().flat_map(char::to_lowercase) {
        if c.is_ascii_alphanumeric() {
            if dash && !out.is_empty() {
                out.push('-');
            }
            dash = false;
            out.push(c);
        } else {
            dash = true;
        }
    }
    let s: String = out.chars().take(64).collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "model".into()
    } else {
        s
    }
}

fn folder_bytes(dir: &Path) -> u64 {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
    let mut n = size(&dir.join("dense.safetensors"));
    if let Ok(rd) = std::fs::read_dir(dir.join("experts")) {
        n += rd
            .filter_map(|e| e.ok())
            .map(|e| size(&e.path()))
            .sum::<u64>();
    }
    n
}

/// The privacy report of a reply whose experts all ran in this process (a source that keeps no
/// ledger holds the whole model): nothing left this node.
fn local_report(mode: &str, me: u32) -> Value {
    let mode = Mode::parse(mode).unwrap_or(Mode::Private);
    ChatPrivacy::new(mode, me, MAX_OPERATOR_SHARE, HashSet::new()).report()
}

/// The reply's text, cut before the first stop string, with any tail that could begin one held
/// back until the next token shows it doesn't (brahma-engine's stops::cut_stop over the text a
/// stop string could still touch).
struct TextOut {
    stops: Vec<String>,
    /// bytes of the longest stop string
    longest: usize,
    /// all the text decided so far (cut at a stop string once one came up)
    text: String,
    /// bytes of `text` already sent
    shown: usize,
}

impl TextOut {
    fn new(stops: &[String]) -> TextOut {
        TextOut {
            stops: stops.to_vec(),
            longest: stops.iter().map(String::len).max().unwrap_or(0),
            text: String::new(),
            shown: 0,
        }
    }

    /// The text to send now for the next piece of the reply, and whether a stop string came up.
    fn add(&mut self, piece: &str) -> (String, bool) {
        // no stop string came up before, so one can start at most `longest` bytes back
        let mut from = self.text.len().saturating_sub(self.longest);
        while !self.text.is_char_boundary(from) {
            from -= 1;
        }
        self.text.push_str(piece);
        let (kept, hit, safe) = cut_stop(&self.text[from..], &self.stops);
        let (kept, safe) = (from + kept, from + safe);
        if hit {
            self.text.truncate(kept);
        }
        let end = if hit { kept } else { safe };
        let delta = self.text.get(self.shown..end).unwrap_or("").to_string();
        self.shown = self.shown.max(end);
        (delta, hit)
    }

    /// What is still unsent at the end: text held for a stop string that never came.
    fn finish(&mut self) -> String {
        let rest = self.text.get(self.shown..).unwrap_or("").to_string();
        self.shown = self.text.len();
        rest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stops(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn only_minicpm5_gets_q8_dense_layers_and_a_set_precision_wins() {
        let auto = Settings::default();
        assert_eq!(auto.dense_for("minicpm5_moe"), Dtype::Q8_0);
        for other in [
            "qwen4_moe",
            "qwen3_moe",
            "qwen3_5_moe",
            "granitemoe",
            "ergo",
        ] {
            assert_eq!(auto.dense_for(other), Dtype::F32, "{other}");
        }
        let set = Settings {
            dense: Some(Dtype::F32),
            ..Settings::default()
        };
        assert_eq!(set.dense_for("minicpm5_moe"), Dtype::F32);
    }

    #[test]
    fn text_before_a_stop_string_waits_until_it_cannot_be_one() {
        let mut t = TextOut::new(&stops(&["END", "\n\n"]));
        assert_eq!(t.add("Hello E"), ("Hello ".into(), false));
        assert_eq!(t.add("N"), ("".into(), false));
        assert_eq!(t.add("ough"), ("ENough".into(), false));
        assert_eq!(t.add(" now\n"), (" now".into(), false));
        assert_eq!(t.add("\nmore"), ("".into(), true));
        assert_eq!(t.text, "Hello ENough now");
        assert_eq!(t.finish(), "");
    }

    #[test]
    fn a_stop_string_split_across_tokens_cuts_the_text() {
        let mut t = TextOut::new(&stops(&["</s>"]));
        assert_eq!(t.add("ab<"), ("ab".into(), false));
        assert_eq!(t.add("/"), ("".into(), false));
        assert_eq!(t.add("s>tail"), ("".into(), true));
        assert_eq!(t.text, "ab");
    }

    #[test]
    fn held_text_goes_out_at_the_end() {
        let mut t = TextOut::new(&stops(&["xyz"]));
        assert_eq!(t.add("abx"), ("ab".into(), false));
        assert_eq!(t.finish(), "x");
        assert_eq!(t.text, "abx");
    }

    #[test]
    fn without_stops_text_streams_as_it_comes() {
        let mut t = TextOut::new(&[]);
        assert_eq!(t.add("é"), ("é".into(), false));
        assert_eq!(t.add(" b"), (" b".into(), false));
        assert_eq!(t.finish(), "");
    }

    #[test]
    fn a_stop_string_after_multibyte_text_cuts_on_a_character() {
        let mut t = TextOut::new(&stops(&["ab"]));
        assert_eq!(t.add("中文a"), ("中文".into(), false));
        assert_eq!(t.add("bc"), ("".into(), true));
        assert_eq!(t.text, "中文");
    }

    #[test]
    fn a_reply_that_only_repeats_is_a_loop() {
        let of = |unit: &[u32], n: usize| -> Vec<u32> {
            let mut v: Vec<u32> = (10_000..10_300).collect(); // the part before the loop
            v.extend(unit.iter().cycle().take(n));
            v
        };
        // 300 tokens before the loop, and what is kept of it: the passage twice
        assert_eq!(
            looping(&of(&[7], 600)),
            Some(302),
            "one token over and over"
        );
        assert_eq!(looping(&of(&[7], 400)), None, "a long rule in a table");
        assert_eq!(looping(&of(&[1, 2, 3, 4, 5, 6, 7], 140)), Some(314));
        assert_eq!(looping(&of(&[1, 2, 3, 4, 5, 6, 7], 100)), None);
        let page: Vec<u32> = (0..200).collect();
        assert_eq!(looping(&of(&page, 1800)), Some(700));
        assert_eq!(
            looping(&of(&page, 1200)),
            None,
            "a paragraph said six times"
        );
        // a numbered list repeats its words, not its numbers
        let list: Vec<u32> = (0..3000)
            .map(|i| if i % 6 == 0 { 500 + i } else { i % 6 })
            .collect();
        assert_eq!(looping(&list), None);
        assert_eq!(looping(&[]), None);
    }

    /// Marco-Nano's answer to "say less" on 0.5.2523b (24 Dec 2026), a word or mark to a token.
    #[test]
    fn say_less_stops_within_seconds_and_keeps_two_of_its_lines() {
        let start = "So:\nI'm going to say less.\nI'm going to say nothing.\n";
        let line = "I'm going to say less.\n";
        let mut words: Vec<&str> = Vec::new();
        let mut out: Vec<u32> = Vec::new();
        let mut ends = None;
        for part in std::iter::once(start).chain(std::iter::repeat_n(line, 100)) {
            for w in part.split_inclusive([' ', '\'', '.', '\n']) {
                let id = words.iter().position(|x| *x == w).unwrap_or(words.len());
                if id == words.len() {
                    words.push(w);
                }
                out.push(id as u32);
                if out.len() % LOOP_EVERY == 0 && ends.is_none() {
                    ends = looping(&out).map(|keep| (keep, out.len()));
                }
            }
        }
        let (keep, at) = ends.expect("a loop");
        assert!(at < 200, "stopped after {at} tokens; the old limit was 512");
        let said: String = out[..keep].iter().map(|&t| words[t as usize]).collect();
        assert_eq!(whole(&said), format!("{start}{line}{line}").trim_end());
    }

    #[test]
    fn a_looping_reply_keeps_whole_sentences() {
        let say = "So:\nI'm going to say less.\nI'm going to say less.\nI'm going";
        assert_eq!(
            whole(say),
            "So:\nI'm going to say less.\nI'm going to say less."
        );
        assert_eq!(whole("Hi. ha ha ha ha ha ha "), "Hi. ha ha ha ha ha ha");
        assert_eq!(whole(""), "");
    }

    #[test]
    fn system_messages_fold_into_the_first_user_message() {
        let msgs = vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "hi"}),
            json!({"role": "assistant", "content": "hello"}),
            json!({"role": "user", "content": "more"}),
        ];
        assert_eq!(
            fold_system(&msgs).unwrap(),
            vec![
                json!({"role": "user", "content": "Be brief.\n\nhi"}),
                json!({"role": "assistant", "content": "hello"}),
                json!({"role": "user", "content": "more"}),
            ]
        );
        assert!(fold_system(&msgs[1..]).is_none());
        let pictures = vec![
            json!({"role": "system", "content": "x"}),
            json!({"role": "user", "content": [{"type": "text", "text": "hi"}]}),
        ];
        assert!(fold_system(&pictures).is_none());
    }

    #[test]
    fn a_template_that_refuses_system_messages_gets_them_folded() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("chat_template.jinja"),
            "{% for m in messages %}{% if m['role'] == 'system' %}\
             {{ raise_exception('Conversation roles must alternate') }}{% endif %}\
             [{{ m['role'] }}]{{ m['content'] }}{% endfor %}",
        )
        .unwrap();
        std::fs::write(d.path().join("tokenizer_config.json"), "{}").unwrap();
        let t = ChatTemplate::from_dir(d.path()).unwrap().unwrap();
        let msgs = vec![
            json!({"role": "system", "content": "abc"}),
            json!({"role": "user", "content": "de"}),
        ];
        assert_eq!(render(&t, &msgs, None, false).unwrap(), "[user]abc\n\nde");
        // nothing to fold: the template's own error stands
        assert!(render(&t, &msgs[..1], None, false).is_err());
    }

    #[test]
    fn stop_reasons_get_python_names() {
        assert_eq!(stop_name("eos"), "eos");
        assert_eq!(stop_name("length"), "length");
        assert_eq!(stop_name("cancel"), "cancel");
    }

    #[test]
    fn sampling_is_checked_and_defaulted() {
        let mut r = ChatRequest {
            prompt: "x".into(),
            max_new: Some(4),
            ..Default::default()
        };
        let p = params_of(&r, DEFAULT_SAMPLING).unwrap();
        assert_eq!(p, DEFAULT_SAMPLING);
        r.temperature = Some(0.0);
        r.top_k = Some(5);
        let p = params_of(&r, DEFAULT_SAMPLING).unwrap();
        assert_eq!((p.temperature, p.top_k, p.top_p), (0.0, 5, 0.9));
        r.top_p = Some(0.0);
        assert!(matches!(
            params_of(&r, DEFAULT_SAMPLING),
            Err(ChatError::Bad(_))
        ));
    }

    #[test]
    fn generation_config_sets_the_defaults() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("generation_config.json"),
            r#"{"temperature": 0.6, "top_k": 20, "top_p": 7, "repetition_penalty": true}"#,
        )
        .unwrap();
        let p = sampling_for(d.path());
        assert_eq!(p.temperature, 0.6);
        assert_eq!(p.top_k, 20);
        assert_eq!(p.top_p, 0.9); // out of range: ignored
        assert_eq!(p.repetition_penalty, 1.0);
    }

    #[test]
    fn slugs() {
        assert_eq!(slug("Tiny MoE"), "tiny-moe");
        assert_eq!(slug("Qwen/Qwen3-30B_A3B"), "qwen-qwen3-30b-a3b");
        assert_eq!(slug("!!"), "model");
    }

    #[test]
    fn a_whole_model_nodes_report_says_nothing_left_it() {
        let r = local_report("mesh", 1);
        assert_eq!(r["mode"], "mesh");
        assert_eq!(r["nodes"], json!([]));
        assert_eq!(r["max_untrusted_share"], 0.0);
        assert_eq!(r["max_share_cap"], MAX_OPERATOR_SHARE);
    }
}
