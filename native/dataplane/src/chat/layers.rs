// SPDX-License-Identifier: AGPL-3.0-only
//! The layer cake (the chat page's layer mode, "brahma/auto:deep"; docs/layer-cake.md): several
//! layers answer one prompt, and an observer plans and combines them. Was brahma/layercake.py.
//!
//! A layer is one of:
//!
//!   model     a model this node hosts, with an instruction: the general model, or a specialist
//!             added when the prompt names one of its domains
//!   reasoner  this node's knowledge store (knowledge.rs) and the reasoner (reason.rs): the facts
//!             the prompt's terms touch, and what follows from them, each with its lineage
//!   mesh      another mesh, under a signed Brahma Mesh Policy agreement (the Python node's mesh
//!             link, brahma/meshlink.py, asked over the bridge): it derives over its own facts and
//!             the facts our agreement lets us send, and returns conclusions only
//!
//! The observer builds a plan per prompt, in three stages:
//!
//! 1. facts: the reasoner and mesh layers, in parallel;
//! 2. drafts: the model layers, in parallel, each given the facts and its own instruction;
//! 3. combine: one model writes the answer from the drafts and the facts. Skipped when there is
//!    one draft, or when the drafts agree (the first is shown).
//!
//! A layer that fails or runs past its timeout drops out; the answer comes from the rest and the
//! report says which layer is missing. The chat gets the answer, then `{"type": "layers",
//! "report"}` with the plan and what each layer contributed. The observer keeps no prompt text.
//!
//! Configuration: BRAHMA_HOME/layers.json. Without one, the plan is the reasoner (when the node
//! keeps knowledge) and the node's primary model.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Map, Value};
use tokio::sync::mpsc;

use super::knowledge::{self, Knowledge};
use super::orchestra::{self, limit, Orchestra, Out, Step};
use super::{ChatError, ChatHandle, ChatRequest, ChatService, Load, ModelInfo};
use crate::chatapi::pyjson;

pub const KINDS: [&str; 3] = ["model", "reasoner", "mesh"];
pub const CONFIG_FILE: &str = "layers.json";
pub const DEFAULT_TIMEOUT_S: f64 = 180.0;
/// facts given to the model layers
pub const MAX_FACTS: usize = 40;
/// a draft is the answer and its key reasoning, not an essay
pub const MAX_DRAFT_TOKENS: usize = 400;
/// word overlap at which two drafts count as the same answer
pub const AGREE: f64 = 0.85;

pub const GENERAL_INSTRUCTION: &str = "Answer the question. Use the facts below where they apply \
and cite them by number, for example [2]. Say what is a hypothesis and what is established.";
pub const COMBINE_INSTRUCTION: &str = "You combine answers from several specialist layers into \
one answer. Keep each fact as given and cite it by number, for example [2]. Mark hypotheses as \
hypotheses. Where the layers disagree, say so. Do not add claims none of them made.";

#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub name: String,
    pub kind: String,
    /// model layers: the model on this node ("" = primary)
    pub model: String,
    /// terms that make the observer add the layer
    pub domains: Vec<String>,
    /// model layers: the layer's role
    pub instruction: String,
    /// mesh layers: the partner mesh in meshlink.json
    pub peer: String,
    pub timeout_s: f64,
}

impl Layer {
    pub fn new(name: &str, kind: &str) -> Result<Layer, String> {
        Layer {
            name: name.into(),
            kind: kind.into(),
            model: String::new(),
            domains: Vec::new(),
            instruction: String::new(),
            peer: String::new(),
            timeout_s: DEFAULT_TIMEOUT_S,
        }
        .checked()
    }

    pub fn checked(self) -> Result<Layer, String> {
        if !KINDS.contains(&self.kind.as_str()) {
            return Err(format!(
                "layer {}: kind must be one of ('model', 'reasoner', 'mesh')",
                pyjson::repr_str(&self.name)
            ));
        }
        if self.kind == "mesh" && self.peer.is_empty() {
            return Err(format!(
                "layer {}: a mesh layer names its peer",
                pyjson::repr_str(&self.name)
            ));
        }
        Ok(self)
    }

    /// One entry of layers.json (keys other than the layer's own are ignored).
    pub fn from_json(v: &Value) -> Result<Layer, String> {
        let o = v
            .as_object()
            .ok_or("layers.json: each layer is an object")?;
        let text = |k: &str, need: bool| -> Result<String, String> {
            match o.get(k) {
                Some(Value::String(s)) => Ok(s.clone()),
                None if !need => Ok(String::new()),
                None => Err(format!("layers.json: a layer needs its {k}")),
                Some(other) => Err(format!("layers.json: {k} must be text, not {other}")),
            }
        };
        let domains = match o.get("domains") {
            None => Vec::new(),
            Some(Value::Array(a)) => a
                .iter()
                .map(|d| {
                    d.as_str()
                        .map(str::to_string)
                        .ok_or_else(|| "layers.json: domains are text".to_string())
                })
                .collect::<Result<_, _>>()?,
            Some(_) => return Err("layers.json: domains must be a list".into()),
        };
        let timeout_s = match o.get("timeout_s") {
            None => DEFAULT_TIMEOUT_S,
            Some(t) => t
                .as_f64()
                .filter(|_| !t.is_boolean())
                .ok_or("layers.json: timeout_s must be a number")?,
        };
        Layer {
            name: text("name", true)?,
            kind: text("kind", true)?,
            model: text("model", false)?,
            domains,
            instruction: text("instruction", false)?,
            peer: text("peer", false)?,
            timeout_s,
        }
        .checked()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub layers: Vec<Layer>,
    /// the model that combines drafts ("" = primary)
    pub combiner: String,
    /// model layers in one plan (an interactive budget)
    pub max_model_layers: usize,
}

impl Config {
    pub fn from_json(d: &Value) -> Result<Config, String> {
        let o = d.as_object().ok_or("layers.json must hold an object")?;
        let layers = match o.get("layers") {
            None => Vec::new(),
            Some(Value::Array(a)) => a.iter().map(Layer::from_json).collect::<Result<_, _>>()?,
            Some(_) => return Err("layers.json: layers must be a list".into()),
        };
        let mut names = HashSet::new();
        for l in &layers {
            if !names.insert(l.name.as_str()) {
                return Err("layers.json: layer names must be unique".into());
            }
        }
        let combiner = o.get("combiner").map_or(String::new(), pyjson::str_of);
        let max_model_layers = match o.get("max_model_layers") {
            None => 2,
            Some(v) => crate::chatapi::effort::py_int(v)
                .ok_or("layers.json: max_model_layers must be a whole number")?
                .max(1) as usize,
        };
        Ok(Config {
            layers,
            combiner,
            max_model_layers,
        })
    }

    /// The default plan's layers: the reasoner (when the node keeps knowledge) and the primary.
    pub fn default_for(knowledge: bool) -> Config {
        let mut layers = Vec::new();
        if knowledge {
            layers.push(plain("knowledge", "reasoner"));
        }
        let mut general = plain("general", "model");
        general.instruction = GENERAL_INSTRUCTION.into();
        layers.push(general);
        Config {
            layers,
            combiner: String::new(),
            max_model_layers: 2,
        }
    }
}

fn plain(name: &str, kind: &str) -> Layer {
    Layer {
        name: name.into(),
        kind: kind.into(),
        model: String::new(),
        domains: Vec::new(),
        instruction: String::new(),
        peer: String::new(),
        timeout_s: DEFAULT_TIMEOUT_S,
    }
}

/// layers.json from `home`; without one, the reasoner (if the node keeps knowledge) and the
/// primary model.
pub fn load_config(home: Option<&Path>, knowledge: bool) -> Result<Config, String> {
    if let Some(h) = home {
        let path = h.join(CONFIG_FILE);
        if path.exists() {
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            return Config::from_json(&v);
        }
    }
    Ok(Config::default_for(knowledge))
}

/// Whether layer mode can change an answer on this node: its plan has more than one layer. With
/// no layers.json and knowledge off, the plan is the primary model alone, a plain chat. A broken
/// layers.json is not useful either (layer mode fails on it too).
pub fn useful(home: Option<&Path>, knowledge: bool) -> bool {
    load_config(home, knowledge).is_ok_and(|c| c.layers.len() > 1)
}

/// Python's `\w`, and the hyphen: what a whole term may not touch.
fn wordish(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '-'
}

/// Whether `term` appears in `text` as whole words, ignoring case and spacing.
pub fn mentions(text: &str, term: &str) -> bool {
    let term = term
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if term.is_empty() {
        return false;
    }
    let text = text
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut from = 0;
    while let Some(k) = text[from..].find(&term) {
        let at = from + k;
        let before = text[..at].chars().next_back();
        let after = text[at + term.len()..].chars().next();
        if !before.is_some_and(wordish) && !after.is_some_and(wordish) {
            return true;
        }
        from = at + text[at..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// The known terms `text` mentions, longest first, each once (a term inside a longer one found
/// in the same place is dropped).
pub fn entities_in(text: &str, terms: &HashSet<String>) -> Vec<String> {
    let mut found: Vec<&String> = terms
        .iter()
        .filter(|t| t.chars().count() > 2 && mentions(text, t))
        .collect();
    found.sort_by(|a, b| {
        b.chars()
            .count()
            .cmp(&a.chars().count())
            .then_with(|| a.cmp(b))
    });
    let mut out: Vec<String> = Vec::new();
    for t in found {
        if !out.iter().any(|o| mentions(o, t)) {
            out.push(t.clone());
        }
    }
    out
}

// -- facts with lineage ---------------------------------------------------------------------------

/// A fact a layer contributed, with where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct LFact {
    pub s: String,
    pub p: String,
    pub o: String,
    pub layer: String,
    /// the mesh that holds or derived it ("" = this node)
    pub mesh: String,
    /// fact | hypothesis | known (a derived fact already on record)
    pub status: String,
    pub confidence: f64,
    pub rule: String,
    /// [{mesh, triple | null, id}]
    pub premises: Vec<Value>,
    /// the BMP terms the fact carries
    pub terms: Option<Value>,
}

impl LFact {
    pub fn new(s: &str, p: &str, o: &str, layer: &str) -> LFact {
        LFact {
            s: s.into(),
            p: p.into(),
            o: o.into(),
            layer: layer.into(),
            mesh: String::new(),
            status: "fact".into(),
            confidence: 0.0,
            rule: String::new(),
            premises: Vec::new(),
            terms: None,
        }
    }

    pub fn to_json(&self) -> Value {
        json!({"s": self.s, "p": self.p, "o": self.o, "layer": self.layer, "mesh": self.mesh,
               "status": self.status, "confidence": self.confidence, "rule": self.rule,
               "premises": self.premises, "terms": self.terms.clone().unwrap_or(Value::Null)})
    }

    /// A fact as the mesh link sends it (meshlink.py's LFact as JSON).
    pub fn from_json(v: &Value) -> Result<LFact, String> {
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        let need = |k: &str| s(k).ok_or_else(|| format!("a mesh fact without its {k}"));
        Ok(LFact {
            s: need("s")?,
            p: need("p")?,
            o: need("o")?,
            layer: s("layer").unwrap_or_default(),
            mesh: s("mesh").unwrap_or_default(),
            status: s("status").unwrap_or_else(|| "fact".into()),
            confidence: v.get("confidence").and_then(Value::as_f64).unwrap_or(0.0),
            rule: s("rule").unwrap_or_default(),
            premises: v
                .get("premises")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
            terms: v.get("terms").filter(|t| !t.is_null()).cloned(),
        })
    }

    fn key(&self) -> (String, String, String) {
        (self.s.clone(), self.p.clone(), self.o.clone())
    }
}

/// Chat-template markers broken by a zero-width space (rolemarks.py): facts come from
/// documents and partner meshes, and must not read as a turn boundary.
pub fn break_role_marks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, c) in text.char_indices() {
        out.push(c);
        let rest = &text[i + c.len_utf8()..];
        let low = rest.chars().take(16).collect::<String>().to_lowercase();
        let mark = match c {
            '<' => {
                rest.starts_with('|')
                    || rest.starts_with('\u{ff5c}')
                    || low.starts_with("s>")
                    || low.starts_with("/s>")
                    || low.starts_with("tool_")
                    || low.starts_with("/tool_")
                    || low.starts_with("start_of_turn>")
                    || low.starts_with("end_of_turn>")
            }
            '[' => low.starts_with("inst]") || low.starts_with("/inst]"),
            _ => false,
        };
        if mark {
            out.push('\u{200b}');
        }
    }
    out
}

/// The numbered facts block the model layers read.
pub fn format_facts(facts: &[LFact]) -> String {
    if facts.is_empty() {
        return String::new();
    }
    let mut out =
        vec!["Facts from the network, numbered. Each says where it came from.".to_string()];
    for (i, f) in facts.iter().enumerate() {
        let mut where_ = format!("layer {}", f.layer);
        if !f.mesh.is_empty() {
            where_ += &format!(", mesh {}", f.mesh);
        }
        let mut line = format!(
            "[{}] {} | {} | {} ({}, {where_}",
            i + 1,
            f.s,
            f.p,
            f.o,
            f.status
        );
        if f.confidence != 0.0 {
            line += &format!(", confidence {:.2}", f.confidence);
        }
        if !f.premises.is_empty() {
            let parts: Vec<String> = f
                .premises
                .iter()
                .map(|pr| {
                    let mesh = pr.get("mesh");
                    let named = mesh.filter(|m| pyjson::truthy(m)).map(pyjson::str_of);
                    match pr.get("triple").filter(|t| pyjson::truthy(t)) {
                        Some(Value::Array(t)) => {
                            let t: Vec<String> = t.iter().map(pyjson::str_of).collect();
                            format!(
                                "{} ({})",
                                t.join(" | "),
                                named.unwrap_or_else(|| "this node".into())
                            )
                        }
                        _ => format!(
                            "a fact held by {} (not shared)",
                            mesh.map_or_else(
                                || "None".to_string(),
                                |m| match m {
                                    Value::Null => "None".into(),
                                    other => pyjson::str_of(other),
                                }
                            )
                        ),
                    }
                })
                .collect();
            line += &format!("; from {}", parts.join("; "));
        }
        out.push(line + ")");
    }
    break_role_marks(&out.join("\n"))
}

/// One list, hypotheses first, each triple once (the most confident copy), at most MAX_FACTS.
pub fn merge_facts(groups: &[Vec<LFact>]) -> Vec<LFact> {
    let mut order: Vec<(String, String, String)> = Vec::new();
    let mut best: HashMap<(String, String, String), LFact> = HashMap::new();
    for g in groups {
        for f in g {
            let k = f.key();
            match best.get(&k) {
                None => {
                    order.push(k.clone());
                    best.insert(k, f.clone());
                }
                Some(b) if f.confidence > b.confidence => {
                    best.insert(k, f.clone());
                }
                _ => {}
            }
        }
    }
    let rank = |s: &str| match s {
        "hypothesis" => 0,
        "known" => 1,
        "fact" => 2,
        _ => 3,
    };
    let mut out: Vec<LFact> = order.into_iter().filter_map(|k| best.remove(&k)).collect();
    out.sort_by(|a, b| {
        rank(&a.status)
            .cmp(&rank(&b.status))
            .then(b.confidence.total_cmp(&a.confidence))
    });
    out.truncate(MAX_FACTS);
    out
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// The reasoner layer over a knowledge store: facts within `hops` of the terms `text` names, and
/// what the reasoner derives from them that touches those terms. Returns (facts, the terms
/// found).
pub fn local_facts(
    k: &Knowledge,
    text: &str,
    layer: &str,
    scope: &str,
    hops: usize,
) -> Result<(Vec<LFact>, Vec<String>), String> {
    let rows = k.with_store(|st| st.rows(scope))?;
    Ok(facts_near(&rows, Some(k.schema()), text, layer, hops))
}

/// `local_facts` over rows already read (tests read them from their own store).
pub fn facts_near(
    rows: &[knowledge::Row],
    schema: Option<&knowledge::Schema>,
    text: &str,
    layer: &str,
    hops: usize,
) -> (Vec<LFact>, Vec<String>) {
    let n = knowledge::near(rows, schema, text, hops, &|t, terms| entities_in(t, terms));
    let mut out: Vec<LFact> = n
        .facts
        .iter()
        .map(|((s, p, o), c)| {
            let mut f = LFact::new(s, p, o, layer);
            f.confidence = round3(*c);
            f
        })
        .collect();
    for ((s, p, o), rule, premises, conf, known) in n.derived {
        let mut f = LFact::new(&s, &p, &o, layer);
        f.status = if known { "known" } else { "hypothesis" }.into();
        f.confidence = round3(conf);
        f.rule = pyjson::cut(&rule, 200).to_string();
        f.premises = premises
            .iter()
            .map(|(a, b, c)| json!({"mesh": "", "triple": [a, b, c], "id": ""}))
            .collect();
        out.push(f);
    }
    (out, n.ents)
}

// -- the plan -------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub facts: Vec<Layer>,
    pub drafts: Vec<Layer>,
    pub combine: bool,
    pub combiner: String,
    pub reason: String,
}

impl Plan {
    pub fn to_json(&self) -> Value {
        let names = |l: &[Layer]| l.iter().map(|x| x.name.clone()).collect::<Vec<_>>();
        json!({"facts": names(&self.facts), "drafts": names(&self.drafts), "combine": self.combine,
               "combiner": if self.combiner.is_empty() { "primary" } else { self.combiner.as_str() },
               "reason": self.reason})
    }
}

/// Plans which layers answer a prompt (rules first; see the module doc).
pub fn plan(cfg: &Config, text: &str) -> Plan {
    let mut why = Vec::new();
    let mut facts = Vec::new();
    for x in &cfg.layers {
        if x.kind == "reasoner" {
            facts.push(x.clone());
        } else if x.kind == "mesh" {
            let hit: Vec<&str> = x
                .domains
                .iter()
                .filter(|d| mentions(text, d))
                .map(String::as_str)
                .collect();
            if x.domains.is_empty() || !hit.is_empty() {
                facts.push(x.clone());
                if !hit.is_empty() {
                    why.push(format!("{}: {}", x.name, hit.join(", ")));
                }
            }
        }
    }
    let models: Vec<&Layer> = cfg.layers.iter().filter(|x| x.kind == "model").collect();
    let mut drafts: Vec<Layer> = models
        .iter()
        .filter(|x| x.domains.is_empty())
        .take(1)
        .map(|x| (*x).clone())
        .collect();
    for x in &models {
        let hit: Vec<&str> = x
            .domains
            .iter()
            .filter(|d| mentions(text, d))
            .map(String::as_str)
            .collect();
        if !hit.is_empty() {
            drafts.push((*x).clone());
            why.push(format!("{}: {}", x.name, hit.join(", ")));
        }
    }
    drafts.truncate(cfg.max_model_layers);
    if drafts.is_empty() {
        let mut g = plain("general", "model");
        g.instruction = GENERAL_INSTRUCTION.into();
        drafts.push(g);
    }
    let reason = if why.is_empty() {
        "no specialist domain named".to_string()
    } else {
        format!("domains named: {}", why.join("; "))
    };
    Plan {
        combine: drafts.len() > 1,
        facts,
        drafts,
        combiner: cfg.combiner.clone(),
        reason,
    }
}

// -- running a plan -------------------------------------------------------------------------------

/// What a plan runs against: the node's (NodeContext), or a test's own.
pub trait Context: Send + Sync {
    /// One reply; `stream`: its events go to the chat. `cancel` stops it.
    fn generate(
        &self,
        model: &str,
        messages: Vec<Value>,
        max_new: Option<usize>,
        stream: bool,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Value, String>;
    /// Shows a reply that was not streamed (a draft returned as the answer).
    fn emit_text(&self, text: &str);
    fn reason(&self, layer: &Layer, text: &str) -> Result<Vec<LFact>, String>;
    /// (facts, what was sent to the partner)
    fn ask_mesh(&self, layer: &Layer, text: &str) -> Result<(Vec<LFact>, Value), String>;
}

/// Asks a partner mesh to derive over its facts (the Python node's meshlink.ask): (facts, what
/// was sent).
pub trait MeshAsk: Send + Sync {
    fn ask(&self, peer: &str, text: &str, layer: &str) -> Result<(Vec<LFact>, Value), String>;
}

fn ascii_words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit()))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// Whether two drafts say the same thing (word overlap at or above AGREE).
pub fn agree(a: &str, b: &str) -> bool {
    let (wa, wb) = (ascii_words(a), ascii_words(b));
    if wa.is_empty() || wb.is_empty() {
        return false;
    }
    let inter = wa.intersection(&wb).count() as f64;
    let union = wa.union(&wb).count() as f64;
    inter / union >= AGREE
}

/// The conversation with `system` in front (merged into a system message already there).
pub fn with_system(messages: &[Value], system: &str) -> Vec<Value> {
    let mut msgs = messages.to_vec();
    if let Some(Value::Object(first)) = msgs.first_mut() {
        if first.get("role").and_then(Value::as_str) == Some("system") {
            let old = first.get("content").map_or(String::new(), pyjson::str_of);
            first.insert("content".into(), json!(format!("{system}\n\n{old}")));
            return msgs;
        }
    }
    let mut out = vec![json!({"role": "system", "content": system})];
    out.extend(msgs);
    out
}

/// The text of the latest user message.
pub fn last_user(messages: &[Value]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(|m| m.get("content").map_or(String::new(), pyjson::str_of))
        .unwrap_or_default()
}

/// The answer a plan gave: its text, the result of the reply that wrote it, and the report.
pub struct Answer {
    pub text: String,
    pub result: Value,
    pub report: Value,
}

/// Runs `plan` for the conversation `messages`. `stop` ends it (the chat is gone): Err then too.
pub fn run(
    plan: &Plan,
    messages: &[Value],
    ctx: Arc<dyn Context>,
    max_new: Option<usize>,
    stop: &AtomicBool,
) -> Result<Answer, String> {
    let gone = || "the chat was stopped".to_string();
    let t0 = Instant::now();
    let question = last_user(messages);
    let mut rows: Vec<Value> = Vec::new();
    let mut sent = Map::new();

    // 1. facts: reasoner and mesh layers in parallel
    let steps: Vec<_> = plan
        .facts
        .iter()
        .map(|x| {
            let (ctx, x2, q) = (ctx.clone(), x.clone(), question.clone());
            Step::spawn(limit(x.timeout_s), move |_| {
                if x2.kind == "reasoner" {
                    ctx.reason(&x2, &q).map(|f| (f, Value::Null))
                } else {
                    ctx.ask_mesh(&x2, &q)
                }
            })
        })
        .collect();
    let mut groups = Vec::new();
    for (x, step) in plan.facts.iter().zip(steps) {
        let (status, out, ms) = step.wait(stop).map_err(|_| gone())?;
        let (got, s) = out.unwrap_or_default();
        if pyjson::truthy(&s) {
            sent.insert(x.name.clone(), s);
        }
        rows.push(json!({"name": x.name, "kind": x.kind,
            "where": if x.peer.is_empty() { "this node" } else { x.peer.as_str() },
            "stage": "facts", "status": status, "ms": ms, "facts": got.len(),
            "hypotheses": got.iter().filter(|f| f.status == "hypothesis").count()}));
        groups.push(got);
    }
    let facts = merge_facts(&groups);
    let block = format_facts(&facts);

    // 2. drafts: model layers in parallel (the only one streams when there is nothing to combine)
    let stream_one = !plan.combine;
    let steps: Vec<_> = plan
        .drafts
        .iter()
        .map(|x| {
            let system = format!(
                "{}{}",
                if x.instruction.is_empty() {
                    GENERAL_INSTRUCTION
                } else {
                    x.instruction.as_str()
                },
                if block.is_empty() {
                    String::new()
                } else {
                    format!("\n\n{block}")
                }
            );
            let msgs = with_system(messages, &system);
            let n = if stream_one {
                max_new
            } else {
                Some(max_new.map_or(MAX_DRAFT_TOKENS, |n| n.min(MAX_DRAFT_TOKENS)))
            };
            let (ctx, model) = (ctx.clone(), x.model.clone());
            Step::spawn(limit(x.timeout_s), move |cancel| {
                ctx.generate(&model, msgs, n, stream_one, &cancel)
            })
        })
        .collect();
    let mut drafts: Vec<(&Layer, String, Value)> = Vec::new();
    for (x, step) in plan.drafts.iter().zip(steps) {
        let (status, out, ms) = step.wait(stop).map_err(|_| gone())?;
        let text = out.as_ref().map(orchestra::text_of).unwrap_or_default();
        rows.push(json!({"name": x.name, "kind": "model",
            "where": if x.model.is_empty() { "primary" } else { x.model.as_str() },
            "stage": "draft", "status": status, "ms": ms, "chars": text.chars().count()}));
        if !text.trim().is_empty() {
            drafts.push((x, text, out.unwrap_or(Value::Null)));
        }
    }
    if drafts.is_empty() {
        let why: Vec<String> = rows
            .iter()
            .filter(|r| r["stage"] == "draft")
            .map(|r| {
                format!(
                    "{} {}",
                    r["name"].as_str().unwrap_or(""),
                    r["status"].as_str().unwrap_or("")
                )
            })
            .collect();
        return Err(format!("no layer produced an answer: {}", why.join("; ")));
    }

    // 3. combine
    let mut combined = false;
    let mut early_exit = false;
    let (text, result) = if drafts.len() == 1 {
        let (_, text, out) = drafts.swap_remove(0);
        if plan.combine {
            // several planned, one answered: show it as it is
            ctx.emit_text(&text);
        }
        (text, out)
    } else if drafts[1..].iter().all(|d| agree(&drafts[0].1, &d.1)) {
        let (_, text, out) = drafts.swap_remove(0);
        early_exit = true;
        ctx.emit_text(&text);
        (text, out)
    } else {
        let body: Vec<String> = drafts
            .iter()
            .map(|(x, t, _)| format!("Answer from layer {}:\n{t}", x.name))
            .collect();
        let system = format!(
            "{COMBINE_INSTRUCTION}{}\n\n{}",
            if block.is_empty() {
                String::new()
            } else {
                format!("\n\n{block}")
            },
            body.join("\n\n")
        );
        let t1 = Instant::now();
        let step = {
            let (ctx, combiner, msgs) = (
                ctx.clone(),
                plan.combiner.clone(),
                with_system(messages, &system),
            );
            // the combiner has no time limit of its own; the chat's stop ends it
            Step::spawn(limit(1e9), move |cancel| {
                ctx.generate(&combiner, msgs, max_new, true, &cancel)
            })
        };
        let (status, out, _) = step.wait(stop).map_err(|_| gone())?;
        let out = match (status.as_str(), out) {
            ("ok", Some(r)) => r,
            _ => return Err(status.trim_start_matches("error: ").to_string()),
        };
        let text = orchestra::text_of(&out);
        combined = true;
        rows.push(json!({"name": "combine", "kind": "model",
            "where": if plan.combiner.is_empty() { "primary" } else { plan.combiner.as_str() },
            "stage": "combine", "status": "ok", "ms": orchestra::ms(t1.elapsed()),
            "chars": text.chars().count()}));
        (text, out)
    };
    let report = json!({"plan": plan.to_json(), "layers": rows,
        "facts": facts.iter().map(LFact::to_json).collect::<Vec<_>>(), "sent": sent,
        "combined": combined, "early_exit": early_exit,
        "total_ms": orchestra::ms(t0.elapsed())});
    Ok(Answer {
        text,
        result,
        report,
    })
}

// -- the node's context ---------------------------------------------------------------------------

/// A plan run on the node: model layers on its models, the reasoner on its knowledge store, mesh
/// layers through the Python node's mesh link.
pub struct NodeContext {
    service: Arc<dyn ChatService>,
    base: ChatRequest,
    orchestra: Orchestra,
    out: Out,
}

impl Context for NodeContext {
    fn generate(
        &self,
        model: &str,
        messages: Vec<Value>,
        max_new: Option<usize>,
        stream: bool,
        cancel: &Arc<AtomicBool>,
    ) -> Result<Value, String> {
        orchestra::generate(
            self.service.as_ref(),
            &self.base,
            model,
            messages,
            max_new,
            stream.then_some(&self.out),
            cancel,
        )
    }

    fn emit_text(&self, text: &str) {
        self.out
            .send(json!({"type": "token", "text": text, "ms": 0}));
    }

    fn reason(&self, layer: &Layer, text: &str) -> Result<Vec<LFact>, String> {
        match &self.orchestra.knowledge {
            None => Ok(Vec::new()),
            Some(k) => local_facts(k, text, &layer.name, "", 2).map(|(f, _)| f),
        }
    }

    fn ask_mesh(&self, layer: &Layer, text: &str) -> Result<(Vec<LFact>, Value), String> {
        if self.orchestra.knowledge.is_none() {
            return Err("mesh layers need this node's knowledge store, which is off (Settings, or --knowledge on)".into());
        }
        let mesh = self
            .orchestra
            .mesh
            .as_ref()
            .ok_or("mesh layers need the node's mesh link, which is not reachable")?;
        mesh.ask(&layer.peer, text, &layer.name)
    }
}

/// The layer cake as a chat: `start` plans the request's conversation and runs the plan.
pub struct LayerCake {
    service: Arc<dyn ChatService>,
    orchestra: Orchestra,
}

impl LayerCake {
    pub fn new(service: Arc<dyn ChatService>, orchestra: Orchestra) -> LayerCake {
        LayerCake { service, orchestra }
    }
}

impl ChatService for LayerCake {
    fn start(&self, req: ChatRequest) -> Result<ChatHandle, ChatError> {
        if !req.images.is_empty() {
            // its passes read text only: the images would be dropped unseen
            return Err(ChatError::Bad(orchestra::NO_IMAGES.into()));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = Out::new(tx);
        let ctx = NodeContext {
            service: self.service.clone(),
            base: req.clone(),
            orchestra: self.orchestra.clone(),
            out: out.clone(),
        };
        let (home, knowledge) = (
            self.orchestra.home.clone(),
            self.orchestra.knowledge.is_some(),
        );
        let stop = cancel.clone();
        std::thread::Builder::new()
            .name("layer-cake".into())
            .spawn(move || {
                let messages = req.messages.clone().unwrap_or_default();
                let run = load_config(home.as_deref(), knowledge).and_then(|cfg| {
                    let p = plan(&cfg, &last_user(&messages));
                    run(&p, &messages, Arc::new(ctx), req.max_new, &stop)
                });
                match run {
                    Ok(a) => {
                        out.send(json!({"type": "layers", "report": a.report}));
                        out.result(&a.result);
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
