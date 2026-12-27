// SPDX-License-Identifier: AGPL-3.0-only
//! The camera for the other nodes of a private mesh: Control op `vision_call` (docs/vision.md).
//!
//! By default no other node may (`BRAHMA_EYES_MESH=local`; `off` is the same for them). With
//! `private`, a member of this mesh that signs with the mesh key and calls from the address its
//! member record gives may use the services below, and never a federated (internet) peer, which
//! server.rs refuses before this. The senses host still applies the camera's gate (a chat page
//! open on this machine, its camera turned on) and that page shows every use.
//!
//! ```text
//! {"service", "args", "caller": node id, "ts": unix seconds, "nonce", "mac"}
//! ```
//!
//! `mac` is the hex HMAC-SHA256, with the mesh key, of the canonical JSON (canon.rs) of
//! `{"s": service, "a": args, "c": caller, "t": ts, "n": nonce}`. A refusal is an answer,
//! `{"error", "message"}`. A caller gets the report as text, and a frame only when the owner set
//! `BRAHMA_EYES_SHARE_FRAMES=1`.

use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::Mutex;
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use hmac::{Hmac, Mac as _};
use serde_json::{json, Map, Value};
use sha2::Sha256;

use super::host::VISION_OFF;
use super::plugin::OpError;
use crate::auth;
use crate::canon::canon;
use crate::federation::INTERNET_BOARD;
use crate::server::Engine;

pub const OP: &str = "vision_call";
/// A service's name, a short query, flags.
const MAX_REQUEST: usize = 4096;
/// The report as text and its compact structure, and a frame that fits beside them.
const MAX_REPLY: usize = 64 << 10;
const MAX_SKEW_S: f64 = 60.0;
const MAX_QUERY_CHARS: usize = 200;
const MAX_WAIT_S: f64 = 10.0;
const TIMEOUT: Duration = Duration::from_secs(60);
/// A shared frame that has to be smaller than this in base64 is not worth sending.
const MIN_FRAME: usize = 4096;
/// The sizes a shared frame is tried at, longest side and JPEG quality.
const FRAMES: [(usize, u32); 6] = [
    (768, 70),
    (640, 65),
    (512, 60),
    (384, 55),
    (320, 50),
    (240, 45),
];
const PARTS: [&str; 5] = ["objects", "people", "hands", "text", "depth"];

/// The nonces of the last minutes, so that no request counts twice.
#[derive(Default)]
pub struct Seen(Mutex<HashMap<String, f64>>);

impl Seen {
    /// Whether `nonce` is new at `now`.
    fn first(&self, nonce: &str, now: f64) -> bool {
        let mut seen = self.0.lock().unwrap();
        seen.retain(|_, at| now - *at <= 2.0 * MAX_SKEW_S);
        seen.insert(nonce.to_owned(), now).is_none()
    }
}

/// What the owner allows (environment of the node).
struct Policy {
    private: bool,
    frames: bool,
}

impl Policy {
    fn now() -> Policy {
        let of = |k| std::env::var(k).unwrap_or_default();
        Policy {
            private: of("BRAHMA_EYES_MESH")
                .trim()
                .eq_ignore_ascii_case("private"),
            frames: of("BRAHMA_EYES_SHARE_FRAMES") == "1",
        }
    }
}

/// The camera's op behind `service`.
fn op_of(service: &str) -> Option<&'static str> {
    Some(match service {
        "look" => "look",
        "find" => "find",
        "read_text" => "read_text",
        "watch" => "events",
        _ => return None,
    })
}

fn signed(
    key: &str,
    service: &str,
    args: &Value,
    caller: i64,
    ts: i64,
    nonce: &str,
) -> Hmac<Sha256> {
    let body = json!({"s": service, "a": args, "c": caller, "t": ts, "n": nonce});
    let mut mac = Hmac::<Sha256>::new_from_slice(key.as_bytes()).expect("any key length");
    mac.update(&canon(&body));
    mac
}

fn refused(message: impl Into<String>) -> OpError {
    OpError::new("refused", message)
}

/// A request that passed: who calls, the camera's op and its arguments.
#[derive(Debug, PartialEq)]
struct Asked {
    caller: i64,
    op: &'static str,
    args: Value,
}

/// Checks all but where the request came from.
fn check(
    req: &str,
    key: Option<&str>,
    policy: &Policy,
    seen: &Seen,
    now: f64,
) -> Result<Asked, OpError> {
    if req.len() > MAX_REQUEST {
        let m = format!("request over {MAX_REQUEST} bytes");
        return Err(OpError::new("too_large", m));
    }
    if !policy.private {
        return Err(refused("this node's eyes are not shared on the mesh"));
    }
    let key = key.filter(|k| !k.is_empty()).ok_or_else(|| {
        refused("this mesh has no key, so a caller cannot prove it belongs to the private mesh")
    })?;
    let bad = |m: &str| OpError::new("bad_request", m);
    let req: Value = serde_json::from_str(req).map_err(|e| bad(&e.to_string()))?;
    let service = req["service"].as_str().unwrap_or("");
    let op = op_of(service)
        .ok_or_else(|| OpError::new("unknown_service", format!("no service vision:{service}")))?;
    let args = match &req["args"] {
        a @ Value::Object(_) => a.clone(),
        _ => json!({}),
    };
    let (Some(caller), Some(ts), Some(nonce)) = (
        req["caller"].as_i64(),
        req["ts"].as_i64(),
        req["nonce"].as_str(),
    ) else {
        return Err(bad("caller, ts and nonce are required"));
    };
    let mac = hex::decode(req["mac"].as_str().unwrap_or("")).unwrap_or_default();
    if signed(key, service, &args, caller, ts, nonce)
        .verify_slice(&mac)
        .is_err()
    {
        return Err(refused("bad MAC: the caller is not in this private mesh"));
    }
    if (now - ts as f64).abs() > MAX_SKEW_S {
        return Err(refused("stale request"));
    }
    if !seen.first(nonce, now) {
        return Err(refused("replayed request"));
    }
    let mut args = clean(service, &args);
    args["include_image"] = policy.frames.into(); // a caller never sends a picture of its own
    args["remote_caller"] = caller.into(); // the camera checks its gate and records the use
    Ok(Asked { caller, op, args })
}

/// Only what `service` takes from another node.
fn clean(service: &str, args: &Value) -> Value {
    match service {
        "look" => {
            let parts = args["parts"].as_array().into_iter().flatten();
            let known = |p: &&Value| p.as_str().is_some_and(|p| PARTS.contains(&p));
            json!({"parts": parts.filter(known).collect::<Vec<_>>()})
        }
        "find" => {
            let query = args["query"].as_str().unwrap_or("");
            json!({"query": query.chars().take(MAX_QUERY_CHARS).collect::<String>()})
        }
        "watch" => {
            let wait = args["wait_s"].as_f64().unwrap_or(0.0);
            json!({"since": args["since"].as_i64().unwrap_or(0),
                   "wait_s": wait.clamp(0.0, MAX_WAIT_S)})
        }
        _ => json!({}),
    }
}

/// The address the member `caller` is known by: every member holds the same key, so the MAC
/// proves membership and not which member it is.
fn member_host(view: Option<&Value>, caller: i64) -> Option<String> {
    let m = view?["members"].get(caller.to_string())?;
    if m["board"] == INTERNET_BOARD {
        return None;
    }
    Some(m["host"].as_str().unwrap_or("").to_owned())
}

/// Whether `from` is one of `host`'s addresses. Loopback is loopback: nodes on one machine cannot
/// be told apart by address.
async fn same_host(from: IpAddr, host: &str) -> bool {
    let from = from.to_canonical();
    let host = host.trim_matches(['[', ']']);
    let host = host.split('%').next().unwrap_or("");
    let ips: Vec<IpAddr> = match host.parse() {
        Ok(ip) => vec![ip],
        Err(_) => match tokio::net::lookup_host((host, 0)).await {
            Ok(found) => found.map(|a| a.ip()).collect(),
            Err(_) => return false,
        },
    };
    ips.iter()
        .map(IpAddr::to_canonical)
        .any(|ip| ip == from || (ip.is_loopback() && from.is_loopback()))
}

/// `vision_call` for a caller on this LAN at `from`.
pub async fn serve(engine: &Engine, body: &str, from: Option<IpAddr>) -> Result<Value, String> {
    let v = engine
        .voice()
        .ok_or("SensesUnavailable: the node is starting; try again in a moment")?;
    if !v.on("vision") {
        return Err(format!("CapabilityOff: {VISION_OFF}"));
    }
    let policy = Policy::now();
    let key = engine.membership.mesh_key();
    let asked = check(body, key.as_deref(), &policy, &v.mesh_eyes, auth::now());
    let Asked { caller, op, args } = match asked {
        Ok(a) => a,
        Err(e) => return Ok(e.to_json()),
    };
    let Some(host) = member_host(engine.membership.view().as_ref(), caller) else {
        let m = format!("node {caller} is not a current member of this mesh");
        return Ok(refused(m).to_json());
    };
    let there = match from {
        Some(ip) => same_host(ip, &host).await,
        None => false,
    };
    if !there {
        let m = format!("the request did not come from node {caller}'s address");
        return Ok(refused(m).to_json());
    }
    Ok(match v.eyes(op, args, TIMEOUT).await {
        // off the async threads: a frame may be decoded and made smaller
        Ok(said) => tokio::task::spawn_blocking(move || bounded(said, policy.frames))
            .await
            .map_err(|e| format!("RuntimeError: {e}"))?,
        Err(e) => e.to_json(),
    })
}

/// What leaves this node: no frame unless frames are shared, and at most `MAX_REPLY` bytes.
fn bounded(mut said: Value, frames: bool) -> Value {
    let frame = said
        .as_object_mut()
        .and_then(|s| s.remove("image_jpeg_b64"));
    if let Some(r) = said["report"].as_object_mut() {
        r.remove("coordinate_system");
    }
    if said.to_string().len() > MAX_REPLY {
        let mut short = Map::new();
        for k in ["summary", "ms", "source", "query", "cursor"] {
            if let Some(v) = said.get(k).filter(|v| v.to_string().len() < MAX_REPLY / 16) {
                short.insert(k.into(), v.clone());
            }
        }
        let mut text: String = said["text"].as_str().unwrap_or("").into();
        while json!(text).to_string().len() > MAX_REPLY / 2 {
            text = text.chars().take(text.chars().count() * 3 / 4).collect();
        }
        short.insert("text".into(), text.into());
        short.insert("trimmed".into(), true.into());
        said = short.into();
    }
    if let Some(Value::String(frame)) = frame.filter(|_| frames) {
        let room = MAX_REPLY.saturating_sub(said.to_string().len() + 64);
        match fit(frame, room) {
            Some(b) => said["image_jpeg_b64"] = b.into(),
            None => said["frame_dropped"] = "the frame does not fit in the reply".into(),
        }
    }
    said
}

/// The frame, made smaller until its base64 is at most `room` bytes.
fn fit(frame: String, room: usize) -> Option<String> {
    if frame.len() <= room {
        return Some(frame);
    }
    if room < MIN_FRAME {
        return None;
    }
    let img = super::eyes::decode(&STANDARD.decode(frame).ok()?).ok()?;
    FRAMES
        .iter()
        .map(|&(side, quality)| STANDARD.encode(brahma_vision::jpeg::encode(&img, side, quality)))
        .find(|b| b.len() <= room)
}

#[cfg(test)]
#[path = "eyes_mesh_tests.rs"]
mod tests;
