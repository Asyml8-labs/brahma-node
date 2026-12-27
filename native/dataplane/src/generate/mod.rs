// SPDX-License-Identifier: AGPL-3.0-only
//! Pictures, video, music and speech made on this machine (docs/generation.md).
//!
//! * `GET /api/generate` -> `{"status", "models": [registry entries of kind "generate"]}`.
//! * `POST /api/generate` `{"modality", "task"?, "model"?, "prompt", ...}` -> `{"mime",
//!   "data_b64", ...}`, on the dashboard and the team listener.
//! * `generate` and `generate_status`, the same for the mesh's members: answered only with
//!   generate_service = trusted, and only for callers this node trusts.
//!
//! The prompt and what is made of it stay on this machine, unless its owner set generate_service =
//! trusted and no model here does the task: a trusted member's model is asked then.
pub mod encode;
pub mod install;
pub mod models;
pub mod service;

use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::response::Response;
use base64::Engine as _;
use serde_json::{json, Value};

use self::service::{task_of, Machine, Mode, Refusal, Service, Settings, Why};
use crate::chatapi::json_response;
use crate::server::Engine;

pub const OPS: [&str; 2] = ["generate", "generate_status"];
const MAX_BODY: usize = service::MAX_INPUT_BYTES * 4 / 3 + 65536;
/// How long a member may take beyond its own limit.
const REMOTE_EXTRA_S: f64 = 60.0;
/// What a member may answer with: the page builds a data: URL from it.
const REMOTE_MIMES: [&str; 3] = ["image/png", "image/webp", "audio/wav"];

/// The engine's service, started with the node's settings.
pub fn start(engine: &Arc<Engine>, settings: Settings) {
    let node = Arc::new(crate::chat::ops::BridgeNode::new(engine));
    let s = Service::new(
        settings,
        node,
        engine.files.get().cloned(),
        Machine::default(),
    );
    *engine.generate.write().unwrap() = Some(s);
}

/// Members that announce `task` and that this node trusts.
fn hosts(engine: &Engine, task: &str) -> Vec<i64> {
    let Some(c) = engine.coordinator() else {
        return Vec::new();
    };
    let offers = |t: &Value| {
        let tasks = t["generate"]["tasks"].as_array();
        tasks.is_some_and(|a| a.iter().any(|x| x == task))
    };
    let all = c.fresh_reports();
    let fit = all
        .iter()
        .filter(|(&n, t)| n != c.node_id && offers(t) && engine.telemetry.trusts(n));
    fit.map(|(&n, _)| n).collect()
}

/// A member's reply, refused unless it is what this service itself hands out.
fn checked(v: Value) -> Result<Value, Refusal> {
    let bad = |s: &str| Err(Refusal::new(Why::Request, s));
    if !REMOTE_MIMES.iter().any(|m| v["mime"] == *m) {
        return bad("the trusted member answered with a media type this node does not show");
    }
    let b64 = base64::engine::general_purpose::STANDARD;
    let data = v["data_b64"].as_str().and_then(|s| b64.decode(s).ok());
    let numbers = [
        "width", "height", "frames", "fps", "seconds", "steps", "ms", "load_ms", "seed", "sr",
        "channels",
    ];
    let fine = |k: &str| v[k].is_null() || v[k].is_number();
    if data.is_none() || !numbers.iter().all(|k| fine(k)) {
        return bad("the trusted member's reply is malformed");
    }
    Ok(v)
}

fn refused(r: &Refusal) -> Response {
    json_response(
        r.status(),
        &json!({"error": r.text, "kind": models::KIND, "refused": r.name()}),
    )
}

/// `/api/generate` for the dashboard and the team listener.
pub fn routes(engine: &Arc<Engine>) -> axum::Router {
    axum::Router::new()
        .route("/api/generate", axum::routing::get(show).post(make))
        .with_state(Arc::downgrade(engine))
}

fn service_of(engine: &Weak<Engine>) -> Result<(Arc<Engine>, Arc<Service>), Refusal> {
    let e = engine.upgrade();
    e.and_then(|e| Some((e.clone(), e.generate()?)))
        .ok_or_else(|| Refusal::new(Why::Off, "generation is off on this node"))
}

async fn show(State(engine): State<Weak<Engine>>) -> Response {
    let (engine, s) = match service_of(&engine) {
        Ok(x) => x,
        Err(r) => return refused(&r),
    };
    let mut status = s.status();
    status["remote_hosts"] = match s.mode() {
        Mode::Trusted => models::TASKS
            .iter()
            .map(|t| (t.0.to_string(), json!(hosts(&engine, t.0))))
            .collect(),
        _ => json!({}),
    };
    json_response(200, &json!({"status": status, "models": s.entries()}))
}

async fn make(
    State(engine): State<Weak<Engine>>,
    headers: http::HeaderMap,
    body: Body,
) -> Response {
    let (engine, s) = match service_of(&engine) {
        Ok(x) => x,
        Err(r) => return refused(&r),
    };
    let error = |status, m: &str| json_response(status, &json!({"error": m}));
    let kind = headers.get("content-type").and_then(|v| v.to_str().ok());
    if !kind.is_some_and(|k| k.contains("json")) {
        return error(415, "send application/json");
    }
    let Ok(body) = axum::body::to_bytes(body, MAX_BODY).await else {
        let mb = service::MAX_INPUT_BYTES >> 20;
        let m = format!("request too large (an input picture may be {mb} MB)");
        return error(413, &m);
    };
    let body = if body.is_empty() { &b"{}"[..] } else { &body };
    let Ok(p) = serde_json::from_slice::<Value>(body) else {
        return error(400, "the body is not JSON");
    };
    let task = match task_of(&p) {
        Ok(t) => t.1,
        Err(r) => return refused(&r),
    };
    if s.mode() == Mode::Trusted && s.why_not(task).is_some() {
        // no model here for this task, and the owner lets trusted members be asked
        if let Some(&host) = hosts(&engine, task).first() {
            let _turn = match s.ask_member() {
                Ok(t) => t,
                Err(r) => return refused(&r),
            };
            let wait = Duration::from_secs_f64(s.limits.timeout_s.clamp(0.0, 1e8) + REMOTE_EXTRA_S);
            let r = crate::coordinator::nodelink::call_member(&engine, host, "generate", &p, wait)
                .await;
            return match r.map(checked) {
                Ok(Ok(mut v)) => {
                    v["node_local"] = json!(false);
                    v["host"] = json!(host);
                    json_response(200, &v)
                }
                Ok(Err(r)) => refused(&r),
                Err(e) => {
                    let e: String = e.chars().take(300).collect();
                    let m = format!("the trusted member's generation service: {e}");
                    json_response(502, &json!({"error": m, "kind": models::KIND}))
                }
            };
        }
    }
    match s.generate(&p).await {
        Ok(v) => json_response(200, &v),
        Err(r) => refused(&r),
    }
}

/// Whether a member may have this node generate. `trusted`: it is on this node's LAN mesh, or a peer
/// its owner trusts.
fn allowed(mode: Mode, trusted: bool) -> Result<(), &'static str> {
    match mode {
        Mode::Off => Err("generation is off on this node"),
        Mode::Local => Err(
            "generation on this node is local only (generate_service = local): prompts and what is \
             made from them never leave it; its owner can set generate_service = trusted",
        ),
        Mode::Trusted if !trusted => Err(
            "generation requests are answered only for members this node trusts, never for \
             untrusted peers",
        ),
        Mode::Trusted => Ok(()),
    }
}

/// `generate` and `generate_status` from a member.
pub async fn serve(s: &Arc<Service>, op: &str, req: &str, trusted: bool) -> Result<Value, String> {
    allowed(s.mode(), trusted)?;
    if op == "generate_status" {
        return Ok(s.status());
    }
    if req.len() > MAX_BODY {
        return Err("generate: request too large".into());
    }
    let p: Value =
        serde_json::from_str(if req.is_empty() { "{}" } else { req }).map_err(|e| e.to_string())?;
    let r = s.generate(&p).await;
    r.map_err(|e| format!("{}: {e}", e.name()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_trusted_member_may_ask_and_only_when_the_owner_says_so() {
        assert!(allowed(Mode::Off, true).is_err());
        assert!(allowed(Mode::Local, true).is_err());
        assert!(allowed(Mode::Trusted, false).is_err());
        assert!(allowed(Mode::Trusted, true).is_ok());
    }

    #[test]
    fn a_members_reply_is_one_of_our_files() {
        let good = json!({"mime": "image/png", "data_b64": "aGk=", "width": 5});
        assert!(checked(good.clone()).is_ok());
        let with = |k: &str, v: Value| {
            let mut g = good.clone();
            g[k] = v;
            checked(g).is_err()
        };
        assert!(with("mime", json!("text/html")));
        assert!(with("data_b64", json!("<script>")));
        assert!(with("data_b64", Value::Null));
        assert!(with("width", json!("\"><script>")));
        assert!(checked(json!([])).is_err());
    }
}
