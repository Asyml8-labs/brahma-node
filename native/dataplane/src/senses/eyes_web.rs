// SPDX-License-Identifier: AGPL-3.0-only
//! The camera's routes on the dashboard, on the 127.0.0.1 port only (docs/vision.md):
//!
//! ```text
//! GET  /senses/eyes.js              the camera button and live view for <div id="eyes-slot">
//! GET  /api/senses/eyes/status
//! GET  /api/senses/eyes/preview     a small JPEG for the button's thumbnail
//! GET  /api/senses/eyes/events      server-sent events: what the watcher saw change (?since=ID)
//! POST /api/senses/eyes/look        {image_jpeg_b64?, parts?} -> the report, look_id, image_b64
//! POST /api/senses/eyes/find        {query, threshold?}
//! POST /api/senses/eyes/read_text   {}
//! POST /api/senses/eyes/track       {image_jpeg_b64?}: a small frame and what is tracked in it
//! POST /api/senses/eyes/pause, resume, watch_start, watch_stop
//! ```
//!
//! The front never opens the camera or loads a vision model: each route asks the senses host, which
//! decides whether the camera may be on (a chat page's heartbeat in the last seconds, web.rs, and
//! not paused). None of them starts the host. A failure is `{"error": code, "message"}`.
//!
//! Only this computer's own page may turn a camera on or read a frame: the front's gate has asked
//! for the launch key (dashfront.rs), and here the Host must be this very port, a cross-site
//! Origin or Sec-Fetch-Site is refused again, and a POST must be JSON, which another site's page cannot
//! send without a preflight that is never granted.

use std::sync::{Arc, Weak};
use std::time::Duration;

use axum::body::Body;
use axum::extract::Path;
use axum::routing::{any, get};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use http::{header, Method, Request, Response, StatusCode};
use serde_json::{json, Value};

use super::host::VISION_OFF;
use super::plugin::OpError;
use super::speech::Voice;
use super::web::{object, off, ok, own_host, reply};
use crate::dashfront::same_machine;
use crate::server::Engine;

const EYES_JS: &str = include_str!("../pages/eyes.js");
/// A picture from the browser's camera, in base64 (wire.rs `MAX_LINE` has room for it).
const MAX_BODY: usize = 12 << 20;
const PREVIEW: Duration = Duration::from_secs(5);
const QUICK: Duration = Duration::from_secs(10);
/// The first look loads the models.
const LOOK: Duration = Duration::from_secs(60);
/// The host answers `events` as soon as there is one, or after this many seconds.
const EVENTS_WAIT_S: u64 = 10;
const EVENTS: Duration = Duration::from_secs(EVENTS_WAIT_S + 5);
/// Until the events are asked for again after a failure.
const RETRY: Duration = Duration::from_secs(5);
/// What a page may ask of an op.
const ARGS: [&str; 6] = [
    "image_jpeg_b64",
    "parts",
    "query",
    "threshold",
    "config",
    "mirrored",
];

type Reply = Response<Body>;

pub(super) fn router(engine: Weak<Engine>, port: u16) -> axum::Router {
    let voice = move || engine.upgrade().and_then(|e| e.voice());
    let v = voice.clone();
    let script = move || {
        let v = v();
        async move { script(v) }
    };
    let op = move |Path(op): Path<String>, req: Request<Body>| {
        let v = voice();
        async move { answer(v, port, &op, req).await }
    };
    axum::Router::new()
        .route("/senses/eyes.js", get(script))
        .route("/api/senses/eyes/{op}", any(op))
}

fn vision_off() -> Reply {
    off("perception.vision", VISION_OFF)
}

fn typed(kind: &'static str, cache: &'static str, body: impl Into<Body>) -> Reply {
    let mut r = Response::new(body.into());
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, header::HeaderValue::from_static(kind));
    let cache = header::HeaderValue::from_static(cache);
    h.insert(header::CACHE_CONTROL, cache);
    r
}

fn script(voice: Option<Arc<Voice>>) -> Reply {
    match voice {
        Some(v) if !v.on("vision") => vision_off(),
        _ => typed("text/javascript; charset=utf-8", "no-cache", EYES_JS),
    }
}

fn failed(e: &OpError) -> Reply {
    let status = match e.code.as_str() {
        "camera_off" => StatusCode::CONFLICT,
        "camera_error" | "host_down" => StatusCode::SERVICE_UNAVAILABLE,
        "bad_request" => StatusCode::BAD_REQUEST,
        "too_large" => StatusCode::PAYLOAD_TOO_LARGE,
        "unknown_op" => StatusCode::NOT_FOUND,
        "refused" => StatusCode::FORBIDDEN,
        "capability_off" => return vision_off(),
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    reply(status, e.to_json())
}

fn refuse(code: &str, message: impl Into<String>) -> Reply {
    failed(&OpError::new(code, message))
}

async fn answer(voice: Option<Arc<Voice>>, port: u16, op: &str, req: Request<Body>) -> Reply {
    let Some(v) = voice else {
        return refuse("host_down", "The node is starting. Try again in a moment.");
    };
    if !v.on("vision") {
        return vision_off();
    }
    let h = req.headers();
    if !own_host(h, port) || !same_machine(h, true, "/api/") {
        let m = "The camera only answers this computer's own Brahma page.";
        return refuse("refused", m);
    }
    if req.method() == Method::GET {
        let since = req.uri().query().unwrap_or("");
        let since = since.split('&').find_map(|q| q.strip_prefix("since="));
        return see(&v, op, since.and_then(|n| n.parse().ok()).unwrap_or(0)).await;
    }
    if req.method() != Method::POST {
        let e = OpError::new("bad_request", "send GET or POST");
        return reply(StatusCode::METHOD_NOT_ALLOWED, e.to_json());
    }
    act(&v, op, req).await
}

async fn see(v: &Arc<Voice>, op: &str, since: i64) -> Reply {
    match op {
        "status" => match v.eyes("status", json!({}), QUICK).await {
            Ok(s) => ok(s),
            Err(e) => failed(&e),
        },
        "preview" => match v.eyes("preview", json!({}), PREVIEW).await {
            Ok(p) => match STANDARD.decode(p["image_jpeg_b64"].as_str().unwrap_or("")) {
                Ok(jpeg) => typed("image/jpeg", "no-store", jpeg),
                Err(e) => refuse("failed", e.to_string()),
            },
            Err(e) => failed(&e),
        },
        "events" => events(v.clone(), since),
        _ => unknown(op),
    }
}

fn unknown(op: &str) -> Reply {
    refuse("unknown_op", format!("no such camera route: {op}"))
}

async fn act(v: &Arc<Voice>, op: &str, req: Request<Body>) -> Reply {
    let (op, timeout) = match op {
        "look" => ("look", LOOK),
        "find" => ("find", LOOK),
        "read_text" => ("read_text", LOOK),
        "track" => ("track", LOOK),
        "pause" => ("pause", QUICK),
        "resume" => ("resume", QUICK),
        "watch_start" => ("watch_start", QUICK),
        "watch_stop" => ("watch_stop", QUICK),
        _ => return unknown(op),
    };
    let kind = req.headers().get(header::CONTENT_TYPE);
    if !kind
        .and_then(|k| k.to_str().ok())
        .is_some_and(|k| k.contains("json"))
    {
        let e = OpError::new("bad_request", "send application/json");
        return reply(StatusCode::UNSUPPORTED_MEDIA_TYPE, e.to_json());
    }
    let mut args = match object(req.into_body(), MAX_BODY).await {
        Ok(b) => b,
        Err((code, e)) => return reply(code, e),
    };
    if let Some(a) = args.as_object_mut() {
        a.retain(|k, _| ARGS.contains(&k.as_str()));
    }
    let mut said = match v.eyes(op, args, timeout).await {
        Ok(said) => said,
        Err(e) => return failed(&e),
    };
    if op == "look" {
        let id = v.looks.keep(said.clone());
        said["look_id"] = id.into();
        said["image_b64"] = said["image_jpeg_b64"].take();
        if let Some(s) = said.as_object_mut() {
            s.remove("image_jpeg_b64");
        }
    }
    ok(said)
}

/// What the watcher saw change since the event `since`, until the page is gone.
fn events(v: Arc<Voice>, since: i64) -> Reply {
    let start = (v, since, None::<Duration>);
    let stream = futures::stream::unfold(start, |(v, mut since, wait)| async move {
        // at once for the first, so that the page sees the connection open
        let Some(wait) = wait else {
            let hello = ": connected\n\n".to_owned();
            return Some((hello, (v, since, Some(Duration::ZERO))));
        };
        tokio::time::sleep(wait).await;
        let args = json!({"since": since, "wait_s": EVENTS_WAIT_S});
        let (text, wait) = match v.eyes("events", args, EVENTS).await {
            Ok(said) => (told(&said, &mut since), Duration::ZERO),
            Err(e) => (
                format!("event: eyes-error\ndata: {}\n\n", e.to_json()),
                RETRY,
            ),
        };
        Some((text, (v, since, Some(wait))))
    });
    let stream = futures::StreamExt::map(stream, Ok::<_, std::convert::Infallible>);
    typed("text/event-stream", "no-cache", Body::from_stream(stream))
}

/// The host's answer to `events` for the page; `since` moves past them.
fn told(said: &Value, since: &mut i64) -> String {
    if said["cursor"].as_i64().is_some_and(|c| c < *since) {
        *since = 0; // the host restarted and counts from the start again
    }
    let mut text = String::new();
    for ev in said["events"].as_array().into_iter().flatten() {
        *since = ev["id"].as_i64().map_or(*since, |id| id.max(*since));
        text.push_str(&format!("data: {ev}\n\n"));
    }
    text + ": ping\n\n"
}

#[cfg(test)]
#[path = "eyes_web_tests.rs"]
mod tests;
