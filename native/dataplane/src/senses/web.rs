// SPDX-License-Identifier: AGPL-3.0-only
//! The dashboard's voice routes, on the 127.0.0.1 port only (never the team listener):
//!
//! ```text
//! GET  /api/senses/status          host status (does not start the host)
//! GET  /api/senses/events          server-sent events from the host: partial, utterance, status, ...
//! GET  /api/senses/ambient         the in-memory room transcript (ambient mode)
//! GET  /api/senses/voices          Kokoro, Pocket TTS and `say` voices
//! POST /api/senses/listen          {on, mode, page, source, headphones, call_capture, consent}
//! POST /api/senses/heartbeat       {page}, {want}: the chat page is open (every few seconds)
//! POST /api/senses/pause|resume    one-click pause ("Brahma, stop listening" does the same)
//! POST /api/senses/talk            {on}: push to talk, pressed and let go
//! POST /api/senses/mode            {mode: direct|ambient}
//! POST /api/senses/speaking        {on, for_s}: the page is playing Brahma's voice (mic ducking)
//! POST /api/senses/audio           raw 16 kHz mono 16-bit PCM from the browser microphone
//! POST /api/senses/transcribe      the same PCM, at most 60 s: its words (a paired phone's push to talk)
//! POST /api/senses/sounds          the same PCM, at most 10 s, recorded because the user asked what
//!                                  Brahma hears: {sound_id, heard, words}; the chat names the id
//! POST /api/senses/say             {text, voice, engine}: one WAV (tests, "read this aloud")
//! POST /api/senses/play            {wav_b64}: play on this machine's speakers (autoplay fallback)
//! POST /api/senses/ambient_clear, stop_playback
//! POST /api/senses/page_closed     {page} (navigator.sendBeacon on pagehide)
//! ```
//!
//! The heartbeat is one for every sense: the voice page sends `page`, the camera's button `want`,
//! and the answer has a part for each. The camera's own routes are eyes_web.rs.
//!
//! These control a microphone, so every request must come from the dashboard itself. The front's
//! gate has asked for the launch key and this machine's own origin (dashfront.rs); besides, the
//! Host must be this very port, and a POST carries the X-Brahma header, which a cross-site form or
//! fetch cannot set without a preflight that is never granted. page_closed is exempt (sendBeacon
//! cannot set a header; it can only turn listening off), and so is the heartbeat (the camera's
//! button sends none).
//!
//! None of these hang on a senses host that is down or still starting (client.rs starts it in the
//! background): the heartbeat, status, events and every background call wait for no start and use
//! short timeouts, and answer 503 {"error": "unavailable", "state", "message", "retry_after_s"}
//! with a Retry-After header. Only a user's own action (listen, say) waits for a start, at most
//! `START_WAIT`. The chat page backs off its polls while the host is unavailable.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::Path;
use axum::routing::any;
use bytes::Bytes;
use http::{header, HeaderMap, Method, Request, Response, StatusCode};
use serde_json::{json, Value};

use super::client::{Error, START_WAIT};
use super::eyes_web;
use super::host::HEARING_OFF;
use super::speech::Voice;
use crate::server::Engine;

/// One browser chunk (2 s of 16 kHz int16 is 64 KB).
const MAX_AUDIO: usize = 64 << 10;
/// 60 s, the most the host transcribes in one go.
const MAX_CLIP: usize = 60 * 16_000 * 2;
/// 10 s, the most the host names the sounds of in one go.
const MAX_SOUNDS: usize = 10 * 16_000 * 2;
const MAX_BODY: usize = 8 << 20;
const MAX_HEARTBEAT: usize = 64 << 10;
const MAX_PAGE_CHARS: usize = 64;
/// A live host answers a heartbeat in milliseconds.
const HEARTBEAT: Duration = Duration::from_secs(3);
const SHORT: Duration = Duration::from_secs(5);
const QUICK: Duration = Duration::from_secs(10);
/// Turning listening on may load a model.
const LISTEN: Duration = Duration::from_secs(30);
const SAY: Duration = Duration::from_secs(60);
const NO_WAIT: Duration = Duration::ZERO;
/// A comment on a quiet event stream this often, so that nothing between closes it.
const PING: Duration = Duration::from_secs(15);

const PERCEPTION_OFF: &str = "Camera and voice is turned off on this machine. Turn it on in \
    Settings (/settings) or with: brahma capabilities enable perception";

type Reply = Response<Body>;

/// The routes of the dashboard at 127.0.0.1:`port`.
pub fn router(engine: Weak<Engine>, port: u16) -> axum::Router {
    eyes_web::router(engine.clone(), port).route(
        "/api/senses/{op}",
        any(move |Path(op): Path<String>, req: Request<Body>| {
            let voice = engine.upgrade().and_then(|e| e.voice());
            async move { answer(voice, port, &op, req).await }
        }),
    )
}

/// The same paths on a team's listener: a microphone and a camera belong to the page beside them.
pub fn refused_elsewhere() -> axum::Router {
    let no = || async {
        refuse(
            StatusCode::FORBIDDEN,
            "Voice and the camera only answer this computer's own Brahma page. Open Brahma from \
             the app on the computer it runs on.",
        )
    };
    axum::Router::new()
        .route("/api/senses/{op}", any(no))
        .route("/api/senses/eyes/{op}", any(no))
        .route("/senses/eyes.js", any(no))
}

pub(super) fn reply(status: StatusCode, v: Value) -> Reply {
    let mut r = Response::new(Body::from(v.to_string()));
    *r.status_mut() = status;
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, "application/json".parse().unwrap());
    h.insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    r
}

pub(super) fn ok(v: Value) -> Reply {
    reply(StatusCode::OK, v)
}

fn refuse(status: StatusCode, why: impl Into<String>) -> Reply {
    reply(status, json!({"error": why.into()}))
}

/// `e` as the page reads it, with `parts` beside it.
fn failed(e: &Error, parts: Value) -> Reply {
    let Error::Unavailable {
        state,
        message,
        retry_after_s,
    } = e
    else {
        return refuse(StatusCode::SERVICE_UNAVAILABLE, e.message());
    };
    let mut body = json!({"error": "unavailable", "state": state, "message": message,
                          "retry_after_s": retry_after_s});
    if let (Some(b), Value::Object(p)) = (body.as_object_mut(), parts) {
        b.extend(p);
    }
    let mut r = reply(StatusCode::SERVICE_UNAVAILABLE, body);
    let after = retry_after_s.round().max(1.0);
    r.headers_mut()
        .insert(header::RETRY_AFTER, (after as u64).into());
    r
}

fn said(r: Result<Value, Error>) -> Reply {
    r.map_or_else(|e| failed(&e, Value::Null), ok)
}

pub(super) fn off(part: &str, message: &str) -> Reply {
    let body = json!({"error": "capability_off", "capability": part, "message": message});
    reply(StatusCode::FORBIDDEN, body)
}

pub(super) fn own_host(h: &HeaderMap, port: u16) -> bool {
    let host = h.get(header::HOST).and_then(|v| v.to_str().ok());
    let host = host.unwrap_or("").to_ascii_lowercase();
    ["127.0.0.1", "localhost", "[::1]"]
        .iter()
        .any(|n| host == format!("{n}:{port}"))
}

async fn answer(voice: Option<Arc<Voice>>, port: u16, op: &str, req: Request<Body>) -> Reply {
    let Some(v) = voice else {
        let e = Error::Unavailable {
            state: "starting",
            message: "the node is starting".into(),
            retry_after_s: 2.0,
        };
        return failed(&e, Value::Null);
    };
    if op == "heartbeat" {
        if !v.on("") {
            return off("perception", PERCEPTION_OFF);
        }
    } else if !v.on("hearing") {
        return off("perception.hearing", HEARING_OFF);
    }
    let not_ours = || {
        refuse(
            StatusCode::FORBIDDEN,
            format!(
                "Voice only answers this computer's own Brahma page. Open Brahma from the app, \
                 or at http://localhost:{port}/chat in a browser on this computer."
            ),
        )
    };
    if !own_host(req.headers(), port) {
        return not_ours();
    }
    let method = req.method().clone();
    if method == Method::GET || method == Method::HEAD {
        return get(&v, op).await;
    }
    if method != Method::POST {
        return refuse(StatusCode::METHOD_NOT_ALLOWED, "send GET or POST");
    }
    let marked = req.headers().get("x-brahma").is_some_and(|x| x == "1");
    if !marked && op != "page_closed" && op != "heartbeat" {
        return not_ours();
    }
    post(&v, op, req.into_body()).await
}

async fn get(v: &Arc<Voice>, op: &str) -> Reply {
    match op {
        "status" => {
            let me = v.clone();
            let look = move || match me.client.running() {
                true => None,
                false => Some(json!({"running": false, "available": me.available(),
                                     "host": me.client.state()})),
            };
            if let Ok(Some(down)) = tokio::task::spawn_blocking(look).await {
                return ok(down);
            }
            let r = v.call("status", json!({}), SHORT, NO_WAIT).await;
            said(r.map(|mut s| {
                s["running"] = true.into();
                s
            }))
        }
        "ambient" => {
            let args = json!({"max_chars": 20000});
            said(v.call("ambient", args, QUICK, NO_WAIT).await)
        }
        "voices" => said(v.call("voices", json!({}), QUICK, NO_WAIT).await),
        "events" => events(v).await,
        _ => no_route(op),
    }
}

fn no_route(op: &str) -> Reply {
    refuse(StatusCode::NOT_FOUND, format!("no such senses route: {op}"))
}

/// A body that is a JSON object (nothing is an empty one).
pub(super) async fn object(body: Body, most: usize) -> Result<Value, (StatusCode, Value)> {
    let b = axum::body::to_bytes(body, most).await.map_err(|_| {
        let m = format!("request is over {} MB", most >> 20);
        let e = json!({"error": "too_large", "message": m});
        (StatusCode::PAYLOAD_TOO_LARGE, e)
    })?;
    if b.is_empty() {
        return Ok(json!({}));
    }
    match serde_json::from_slice(&b) {
        Ok(v @ Value::Object(_)) => Ok(v),
        _ => Err((
            StatusCode::BAD_REQUEST,
            json!({"error": "bad_request", "message": "body must be a JSON object"}),
        )),
    }
}

fn page(body: &Value) -> Option<String> {
    let p = body["page"].as_str().filter(|p| !p.is_empty())?;
    Some(p.chars().take(MAX_PAGE_CHARS).collect())
}

async fn post(v: &Arc<Voice>, op: &str, body: Body) -> Reply {
    let sound = match op {
        "audio" => Some(("audio", MAX_AUDIO, QUICK, NO_WAIT)),
        "transcribe" => Some(("transcribe", MAX_CLIP, SAY, START_WAIT)),
        "sounds" => Some(("sounds", MAX_SOUNDS, SAY, START_WAIT)),
        _ => None,
    };
    if let Some((op, most, timeout, wait)) = sound {
        use base64::Engine as _;
        let Ok(raw) = axum::body::to_bytes(body, most).await else {
            return refuse(StatusCode::PAYLOAD_TOO_LARGE, "too much sound at once");
        };
        let pcm = base64::engine::general_purpose::STANDARD.encode(&raw);
        let mut r = v.call(op, json!({"pcm_b64": pcm}), timeout, wait).await;
        if let (Ok(heard), "sounds") = (&mut r, op) {
            heard["sound_id"] = v.sounds.keep(heard.clone()).into();
        }
        // the page says so in the chat, where the model tells the user how to add it
        if matches!(&r, Err(Error::Refused(e)) if e.code == "no_sounds") {
            return ok(json!({"state": "missing"}));
        }
        return said(r);
    }
    if op == "heartbeat" {
        return match object(body, MAX_HEARTBEAT).await {
            Ok(b) => heartbeat(v, &b).await,
            Err((code, e)) => reply(code, e),
        };
    }
    // what the user has just asked for is worth waiting for a start
    let (op, timeout, wait) = match op {
        "listen" => ("listen", LISTEN, START_WAIT),
        "say" => ("tts", SAY, START_WAIT),
        "pause" => ("pause", QUICK, NO_WAIT),
        "resume" => ("resume", QUICK, NO_WAIT),
        "talk" => ("talk", QUICK, NO_WAIT),
        "mode" => ("mode", QUICK, NO_WAIT),
        "speaking" => ("speaking", QUICK, NO_WAIT),
        "play" => ("play", QUICK, NO_WAIT),
        "ambient_clear" => ("ambient_clear", QUICK, NO_WAIT),
        "stop_playback" => ("stop_playback", QUICK, NO_WAIT),
        "page_closed" => ("page_closed", SHORT, NO_WAIT),
        _ => return no_route(op),
    };
    let mut args = match object(body, MAX_BODY).await {
        Ok(b) => b,
        Err((code, e)) => return reply(code, e),
    };
    match op {
        "tts" => {
            if let Some(a) = args.as_object_mut() {
                a.retain(|k, _| ["text", "voice", "engine"].contains(&k.as_str()));
            }
        }
        "page_closed" => {
            // a host that is not running has nothing to close, and is not started for it
            let (c, args) = (
                v.client.clone(),
                json!({"page": page(&args).unwrap_or_default()}),
            );
            let _ = tokio::task::spawn_blocking(move || c.call("page_closed", &args, SHORT, None))
                .await;
            return ok(json!({"ok": true}));
        }
        _ => {}
    }
    said(v.call(op, args, timeout, wait).await)
}

/// Starts the host in the background if needed, but never waits for it: a host that is down or
/// starting answers 503 "unavailable" at once, with the parts the page reads.
async fn heartbeat(v: &Arc<Voice>, body: &Value) -> Reply {
    let mut args = json!({});
    if let Some(p) = page(body) {
        args["page"] = p.into();
    }
    let camera = body.get("want").map(|w| w == &json!(true));
    if let Some(want) = camera {
        args["want"] = want.into();
    }
    let gone = |m: &str| json!({"error": "host_down", "message": m});
    let mut r = match v.call("heartbeat", args, HEARTBEAT, NO_WAIT).await {
        Ok(r) => r,
        Err(e @ Error::Unavailable { .. }) => {
            let m = e.message();
            let mut parts = json!({"voice": {"error": "unavailable", "message": m}});
            if camera.is_some() {
                parts["eyes"] = gone(&format!("The senses host is unavailable: {m}"));
            }
            return failed(&e, parts);
        }
        Err(e) => json!({"voice": {"error": e.message()}}),
    };
    if camera.is_some() && r.get("eyes").is_none() {
        r["eyes"] = gone("the camera is not part of the senses host");
    }
    let hears = r["voice"]["listening"] == true && r["voice"]["paused"] != true;
    let live = hears || r["eyes"]["camera_live"] == true;
    let mut r = ok(r);
    if live {
        r.extensions_mut().insert(crate::inuse::Live);
    }
    r
}

/// The host's events, until either side is gone.
async fn events(v: &Arc<Voice>) -> Reply {
    let c = v.client.clone();
    // connect first: an unavailable host is a 503, not a stream
    let stream = match tokio::task::spawn_blocking(move || c.events(Some(NO_WAIT))).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => return failed(&e, Value::Null),
        Err(e) => return refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(256);
    let send = move || {
        if tx.blocking_send(": connected\n\n".into()).is_err() {
            return;
        }
        let mut last = Instant::now();
        for ev in stream {
            let text = if ev["event"] != "tick" {
                format!("data: {ev}\n\n")
            } else if last.elapsed() > PING {
                ": ping\n\n".to_owned()
            } else if tx.is_closed() {
                return;
            } else {
                continue;
            };
            if tx.blocking_send(text.into()).is_err() {
                return;
            }
            last = Instant::now();
        }
    };
    // a thread of its own: it lives as long as the page
    if let Err(e) = std::thread::Builder::new()
        .name("senses-events".into())
        .spawn(send)
    {
        return refuse(StatusCode::INTERNAL_SERVER_ERROR, e.to_string());
    }
    let body = futures::stream::unfold(rx, |mut rx| async move {
        let b = rx.recv().await?;
        Some((Ok::<_, std::convert::Infallible>(b), rx))
    });
    let mut r = Response::new(Body::from_stream(body));
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
    h.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    r
}

#[cfg(test)]
#[path = "web_tests.rs"]
mod tests;
