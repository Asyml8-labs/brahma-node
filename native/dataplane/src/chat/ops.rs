// SPDX-License-Identifier: AGPL-3.0-only
//! brahma-expertd's side of the node's chats: the control ops that load models and run a reply
//! (`chat_models`, `chat_mesh`, `generate`).
//!
//! * `chat_models` `{"node_id", "models": [{"dir", "name", "ns", "primary", "variants", "away"}]}` ->
//!   `{"models": [names], "variant_errors"?}`: the models to serve, primary first, sent by the node once it has checked each
//!   model's files against its release (hfengine.load). New models are opened, missing ones
//!   dropped; the reply comes when they are loaded. `variants` `[{"id", "dir"}]` are the overlays
//!   chats may name on the model, checked and accepted (brahma/variants.py). `away`: this computer is
//!   too small for the model's dense layers, so its chats run on another (chatplace.rs `Biggest`).
//! * `chat_mesh` `{"node_id", "board", "hosts", "routes"}`: where the chats' experts are on the
//!   mesh, pushed by the node at load and every few seconds (mesh.rs).
//! * `generate` `{<hfengine.generate's keywords>}` -> `{"result": <its return dict>}`: one reply
//!   run to its end, for callers that need no events (benchmarks, knowledge passes, LAN members'
//!   run_session).
//! * `chat_start` with `"orchestrate": "layers" | "mux"`, on this channel only (the node's own
//!   Python, never a LAN member): the layer cake or the multiplexer runs over the node's chats
//!   here, its events kept and read with `chat_events` as any chat's (`start_orchestrated`).
//!   dashboard.py's /api/chat sends its layer and multiplexed chats so while its page is Python's.
//!
//! The node answers `front_` ops from this process only, never from a caller of its ports:
//! `front_mesh_ask` `{"peer", "text", "layer"}` -> `{"facts": [...], "sent": {...}}`: the layer
//! cake's mesh layers (layers.rs) ask a partner mesh through the node's mesh link
//! (brahma/meshlink.py), which holds the signed agreements and the partner keys. The chat page's
//! own `front_` ops (the camera, the node's capabilities) are listed in
//! chatapi/senses.rs; they go through `BridgeNode`.

use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::Duration;

use serde_json::{json, Value};

use futures::future::BoxFuture;

use super::layers::{LFact, LayerCake, MeshAsk};
use super::mux::Mux;
use super::node::{ModelSpec, NodeChats};
use super::orchestra::Orchestra;
use super::{ChatError, ChatRequest, ChatService};
use crate::pb;
use crate::server::Engine;

/// Bytes of a model's experts a generator keeps in RAM when it reads them from the folder.
pub const FOLDER_EXPERT_BUDGET: usize = 1 << 30;

/// The node's own subsystems the chat page reads (chatapi/senses.rs), each a `front_` op over the
/// bridge, and the senses host, which this process talks to itself (senses/speech.rs).
pub struct BridgeNode {
    engine: Weak<Engine>,
}

impl BridgeNode {
    pub fn new(engine: &Arc<Engine>) -> BridgeNode {
        BridgeNode {
            engine: Arc::downgrade(engine),
        }
    }
}

impl crate::chatapi::senses::NodeAsk for BridgeNode {
    fn ask(
        &self,
        op: &str,
        req: Value,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<Value, String>> {
        let engine = self.engine.clone();
        let op = op.to_string();
        Box::pin(async move {
            let engine = engine.upgrade();
            if let Some(e) = &engine {
                if let Some(r) = crate::senses::speech::ask(e, &op, &req).await {
                    return r;
                }
            }
            let b = engine
                .and_then(|e| e.bridge())
                .ok_or_else(|| "RuntimeError: the node's bridge is not up yet".to_string())?;
            let msg = pb::ControlRequest {
                op: op.clone(),
                json: req.to_string(),
            };
            let r = tokio::time::timeout(timeout, b.client().control(b.own(msg)))
                .await
                .map_err(|_| format!("TimeoutError: {op}: the node did not answer in time"))?
                .map_err(|e| e.message().to_string())?
                .into_inner();
            if !r.ok {
                return Err(r.error);
            }
            serde_json::from_str(&r.json).map_err(|e| e.to_string())
        })
    }
}

/// How long a partner mesh may take (the layer's own timeout is usually shorter).
const MESH_TIMEOUT: Duration = Duration::from_secs(600);

/// One `front_` request to the node over the bridge, from a thread outside the async runtime.
fn ask_node(
    engine: &Weak<Engine>,
    rt: &tokio::runtime::Handle,
    op: &str,
    req: &Value,
    timeout: Duration,
) -> Result<Value, String> {
    let b = engine
        .upgrade()
        .and_then(|e| e.bridge())
        .ok_or_else(|| "the node's bridge is not up yet".to_string())?;
    let msg = pb::ControlRequest {
        op: op.into(),
        json: req.to_string(),
    };
    let r =
        rt.block_on(
            async move { tokio::time::timeout(timeout, b.client().control(b.own(msg))).await },
        );
    let r = r
        .map_err(|_| format!("{op}: the node did not answer in time"))?
        .map_err(|e| e.message().to_string())?
        .into_inner();
    if !r.ok {
        return Err(r.error);
    }
    serde_json::from_str(&r.json).map_err(|e| e.to_string())
}

/// Partner meshes, through the node's mesh link (`front_mesh_ask`).
pub struct BridgeMeshAsk {
    engine: Weak<Engine>,
    rt: tokio::runtime::Handle,
}

impl MeshAsk for BridgeMeshAsk {
    fn ask(&self, peer: &str, text: &str, layer: &str) -> Result<(Vec<LFact>, Value), String> {
        let v = ask_node(
            &self.engine,
            &self.rt,
            "front_mesh_ask",
            &json!({"peer": peer, "text": text, "layer": layer}),
            MESH_TIMEOUT,
        )?;
        let facts = v
            .get("facts")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(LFact::from_json)
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?
            .unwrap_or_default();
        Ok((facts, v.get("sent").cloned().unwrap_or(Value::Null)))
    }
}

/// What the chat page's layer mode reads on this node: its knowledge store, the mesh link, and
/// BRAHMA_HOME (layers.json). `rt`: the runtime the bridge calls run on.
pub fn orchestra(engine: &Arc<Engine>, rt: tokio::runtime::Handle) -> Orchestra {
    let chats = engine.node_chats();
    Orchestra {
        knowledge: chats.as_ref().and_then(|c| c.knowledge()),
        mesh: Some(Arc::new(BridgeMeshAsk {
            engine: Arc::downgrade(engine),
            rt,
        })),
        home: chats.and_then(|c| c.settings().home.clone()),
    }
}

/// `chat_start` with "orchestrate" (see the module doc): the chat runs through the layer cake
/// or the multiplexer, kept as the chat placement ops keep a chat. None without "orchestrate".
pub fn start_orchestrated(engine: &Arc<Engine>, req: &Value) -> Option<Result<Value, String>> {
    let how = req.get("orchestrate").filter(|v| !v.is_null())?;
    let svc = match engine.chats.service() {
        Some(s) => s,
        None => {
            return Some(Err(
                "RuntimeError: this node has no model open for chats".into()
            ))
        }
    };
    let via: Arc<dyn ChatService> = match how.as_str() {
        Some("layers") => Arc::new(LayerCake::new(
            svc,
            orchestra(engine, tokio::runtime::Handle::current()),
        )),
        Some("mux") => Arc::new(Mux::new(svc)),
        _ => {
            return Some(Err(format!(
                "ValueError: orchestrate must be layers or mux, not {how}"
            )))
        }
    };
    Some(engine.chats.remote.start(via.as_ref(), req))
}

/// `chat_models` and `generate`; None for any other op.
pub async fn handle(engine: &Arc<Engine>, op: &str, req: &Value) -> Option<Value> {
    if op != "chat_models" && op != "generate" && op != "chat_mesh" {
        return None;
    }
    if op == "chat_mesh" {
        let mesh = engine.chat_mesh.read().unwrap().clone();
        return Some(match mesh {
            None => json!({"ok": false, "error": "this node runs no chats"}),
            Some(m) => m
                .apply(req)
                .unwrap_or_else(|e| json!({"ok": false, "error": e})),
        });
    }
    let Some(chats) = engine.node_chats() else {
        return Some(json!({"ok": false, "error": "this node runs no chats"}));
    };
    Some(match op {
        "chat_models" => chat_models(&chats, req).await,
        _ => generate(&chats, req).await,
    })
}

async fn chat_models(chats: &Arc<NodeChats>, req: &Value) -> Value {
    if let Some(id) = req.get("node_id").and_then(Value::as_u64) {
        chats.set_node_id(id as u32);
    }
    let specs = match specs_of(req) {
        Ok(s) => s,
        Err(e) => return json!({"ok": false, "error": e}),
    };
    let variants = variants_of(req);
    let c = chats.clone();
    let load = move || {
        let names = c.set_models(&specs)?;
        let errors = variants.iter().flat_map(|(m, v)| c.set_variants(m, v));
        Ok::<_, String>((names, errors.collect::<Vec<_>>()))
    };
    match tokio::task::spawn_blocking(load).await {
        Ok(Ok((names, errors))) => {
            let mut r = json!({"ok": true, "models": names});
            if !errors.is_empty() {
                r["variant_errors"] = json!(errors);
            }
            r
        }
        Ok(Err(e)) => json!({"ok": false, "error": e}),
        Err(e) => json!({"ok": false, "error": format!("loading the models failed: {e}")}),
    }
}

/// Each listed model's variants, an empty list included: it takes back those accepted before.
fn variants_of(req: &Value) -> Vec<(String, Vec<(String, PathBuf)>)> {
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let s = |v: &Value, k: &str| v[k].as_str().map(str::to_string);
    list(&req["models"])
        .iter()
        .filter_map(|m| {
            let of = list(&m["variants"])
                .iter()
                .filter_map(|v| Some((s(v, "id")?, PathBuf::from(s(v, "dir")?))))
                .collect();
            Some((s(m, "name").or_else(|| s(m, "dir"))?, of))
        })
        .collect()
}

fn specs_of(req: &Value) -> Result<Vec<ModelSpec>, String> {
    let list = req
        .get("models")
        .and_then(Value::as_array)
        .ok_or("chat_models: models must be a list")?;
    list.iter()
        .map(|m| {
            let s = |k: &str| m.get(k).and_then(Value::as_str).map(str::to_string);
            let dir = s("dir").ok_or("chat_models: each model needs its dir")?;
            Ok(ModelSpec {
                dir: PathBuf::from(&dir),
                name: s("name").unwrap_or_else(|| dir.clone()),
                ns: s("ns").unwrap_or_default(),
                primary: m.get("primary").and_then(Value::as_bool).unwrap_or(false),
                away: m.get("away").and_then(Value::as_bool).unwrap_or(false),
            })
        })
        .collect()
}

async fn generate(chats: &Arc<NodeChats>, req: &Value) -> Value {
    let r = match ChatRequest::from_json(req) {
        Ok(r) => r,
        Err(e) => return refused(e),
    };
    let c = chats.clone();
    match tokio::task::spawn_blocking(move || c.generate(r)).await {
        Ok(Ok(result)) => json!({"ok": true, "result": result}),
        Ok(Err(e)) => json!({"ok": false, "error": e}),
        Err(e) => json!({"ok": false, "error": format!("the reply failed: {e}")}),
    }
}

fn refused(e: ChatError) -> Value {
    let kind = match e {
        ChatError::Bad(_) => "bad",
        ChatError::NoModel(_) => "no_model",
        ChatError::Busy(_) => "busy",
    };
    json!({"ok": false, "error": e.to_string(), "kind": kind})
}
