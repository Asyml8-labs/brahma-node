// SPDX-License-Identifier: AGPL-3.0-only
//! The dashboard's voice routes against a stand-in host (client_tests.rs).
#![cfg(unix)]

use std::path::Path as FsPath;

use super::*;
use crate::senses::client::tests::{home, serve, stand_in, starts};

const PORT: u16 = 8077;

fn voice(home: &FsPath, script: &str) -> Arc<Voice> {
    Arc::new(Voice::new(stand_in(home, script), true))
}

/// The host answers with the op and arguments it was asked.
fn echo(home: &FsPath) {
    serve(home, |op, args| Ok(json!({"op": op, "args": args})));
}

fn req(method: &str, body: impl Into<Body>) -> Request<Body> {
    Request::builder()
        .method(method)
        .header("host", "127.0.0.1:8077")
        .header("x-brahma", "1")
        .body(body.into())
        .unwrap()
}

async fn send(v: &Arc<Voice>, op: &str, r: Request<Body>) -> (u16, HeaderMap, Value) {
    let r = answer(Some(v.clone()), PORT, op, r).await;
    let (head, body) = r.into_parts();
    let b = axum::body::to_bytes(body, 1 << 20).await.unwrap();
    let v = serde_json::from_slice(&b)
        .unwrap_or_else(|_| String::from_utf8_lossy(&b).into_owned().into());
    (head.status.as_u16(), head.headers, v)
}

async fn post_json(v: &Arc<Voice>, op: &str, body: Value) -> (u16, Value) {
    let (code, _, b) = send(v, op, req("POST", body.to_string())).await;
    (code, b)
}

#[tokio::test]
async fn only_this_dashboards_own_page_is_answered() {
    let h = home();
    echo(h.path());
    let v = voice(h.path(), "");
    for host in ["evil.example", "127.0.0.1:9999", "127.0.0.1", ""] {
        let mut r = req("GET", "");
        r.headers_mut().insert("host", host.parse().unwrap());
        let (code, _, b) = send(&v, "voices", r).await;
        assert_eq!(code, 403, "{host}");
        assert!(b["error"].as_str().unwrap().contains(":8077/chat"));
    }
    for host in ["localhost:8077", "LOCALHOST:8077", "[::1]:8077"] {
        let mut r = req("GET", "");
        r.headers_mut().insert("host", host.parse().unwrap());
        assert_eq!(send(&v, "voices", r).await.0, 200, "{host}");
    }
    // a cross-site form cannot set the header; the two that may go without it only end listening
    // or say that the page is open
    for (op, want) in [
        ("listen", 403),
        ("say", 403),
        ("page_closed", 200),
        ("heartbeat", 200),
    ] {
        let mut r = req("POST", "{}");
        r.headers_mut().remove("x-brahma");
        assert_eq!(send(&v, op, r).await.0, want, "{op}");
    }
    assert_eq!(send(&v, "listen", req("PUT", "{}")).await.0, 405);
}

#[tokio::test]
async fn each_route_asks_the_host_for_its_op() {
    let h = home();
    echo(h.path());
    let v = voice(h.path(), "");
    let page = "p".repeat(99);
    let cut = "p".repeat(64);
    for (op, body, host_op, args) in [
        (
            "listen",
            json!({"on": true, "page": "a"}),
            "listen",
            json!({"on": true, "page": "a"}),
        ),
        (
            "say",
            json!({"text": "hi", "voice": "af_heart", "engine": "kokoro", "x": 1}),
            "tts",
            json!({"text": "hi", "voice": "af_heart", "engine": "kokoro"}),
        ),
        (
            "mode",
            json!({"mode": "ambient"}),
            "mode",
            json!({"mode": "ambient"}),
        ),
        ("ambient_clear", json!({}), "ambient_clear", json!({})),
        (
            "heartbeat",
            json!({"page": page, "other": 1}),
            "heartbeat",
            json!({"page": cut}),
        ),
    ] {
        let (code, b) = post_json(&v, op, body).await;
        assert_eq!((code, &b), (200, &json!({"op": host_op, "args": args})));
    }
    let (_, _, b) = send(&v, "audio", req("POST", vec![1u8, 2, 3])).await;
    assert_eq!(b, json!({"op": "audio", "args": {"pcm_b64": "AQID"}}));
    let (_, _, b) = send(&v, "ambient", req("GET", "")).await;
    assert_eq!(b, json!({"op": "ambient", "args": {"max_chars": 20000}}));
    let (_, _, b) = send(&v, "status", req("GET", "")).await;
    assert!(b["op"] == "status" && b["running"] == true);
    let b = post_json(&v, "page_closed", json!({"page": "a"})).await;
    assert_eq!(b, (200, json!({"ok": true})));
    // the camera's button gets a part of its own even from a host that has none
    let (_, b) = post_json(&v, "heartbeat", json!({"want": true})).await;
    assert_eq!(b["args"], json!({"want": true}));
    assert_eq!(b["eyes"]["error"], "host_down");

    for (method, op) in [("GET", "listen"), ("POST", "status"), ("POST", "nope")] {
        let (code, _, b) = send(&v, op, req(method, "")).await;
        let want = json!({"error": format!("no such senses route: {op}")});
        assert_eq!((code, b), (404, want));
    }
    for (op, body, want) in [
        ("listen", b"[1]".to_vec(), 400),
        ("listen", b"{".to_vec(), 400),
        ("audio", vec![0; MAX_AUDIO + 1], 413),
        ("heartbeat", vec![b' '; MAX_HEARTBEAT + 1], 413),
    ] {
        assert_eq!(send(&v, op, req("POST", body)).await.0, want, "{op}");
    }
}

#[tokio::test]
async fn a_refusal_of_the_hosts_is_passed_on() {
    let h = home();
    serve(h.path(), |_, _| Err("no microphone".into()));
    let v = voice(h.path(), "");
    let (code, b) = post_json(&v, "listen", json!({"on": true})).await;
    assert_eq!((code, b), (503, json!({"error": "no microphone"})));
    let (code, b) = post_json(&v, "heartbeat", json!({"page": "a"})).await;
    let want = json!({"voice": {"error": "no microphone"}});
    assert_eq!((code, b), (200, want));
}

#[tokio::test]
async fn a_host_that_cannot_start_holds_no_request() {
    let h = home();
    let v = voice(h.path(), "exec sleep 2");
    let t = Instant::now();
    let r = send(
        &v,
        "heartbeat",
        req("POST", json!({"page": "a", "want": true}).to_string()),
    )
    .await;
    let (code, head, b) = r;
    assert_eq!(code, 503);
    assert_eq!(
        (&b["error"], &b["state"]),
        (&json!("unavailable"), &json!("starting"))
    );
    assert!(head["retry-after"] == "2" && b["retry_after_s"] == 2.0);
    assert_eq!(b["voice"]["error"], "unavailable");
    assert_eq!(b["eyes"]["error"], "host_down");
    let (_, b) = post_json(&v, "heartbeat", json!({"page": "a"})).await;
    assert!(
        b.get("eyes").is_none(),
        "the voice page asked nothing of the camera"
    );
    let (code, _, b) = send(&v, "status", req("GET", "")).await;
    assert_eq!((code, &b["running"]), (200, &json!(false)));
    assert_eq!(b["host"], json!({"state": "starting"}));
    assert!(b["available"].is_object());
    let (code, head, _) = send(&v, "events", req("GET", "")).await;
    assert!(code == 503 && head["content-type"] == "application/json");
    assert_eq!(post_json(&v, "pause", json!({})).await.0, 503);
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
}

#[tokio::test]
async fn status_and_a_closed_page_start_no_host() {
    let h = home();
    let v = voice(h.path(), "exit 1");
    let (_, _, b) = send(&v, "status", req("GET", "")).await;
    assert_eq!(b["host"], json!({"state": "idle"}));
    assert_eq!(
        post_json(&v, "page_closed", json!({"page": "a"})).await.0,
        200
    );
    assert!(starts(h.path()).is_empty());
}

#[tokio::test]
async fn events_are_a_stream_of_the_hosts() {
    let h = home();
    echo(h.path());
    let v = voice(h.path(), "");
    let (code, head, b) = send(&v, "events", req("GET", "")).await;
    assert!(code == 200 && head["content-type"] == "text/event-stream");
    let mut parts = b.as_str().unwrap().split("\n\n");
    assert_eq!(parts.next(), Some(": connected"));
    let said: Vec<Value> = parts
        .filter_map(|p| p.strip_prefix("data: "))
        .map(|p| serde_json::from_str(p).unwrap())
        .collect();
    assert_eq!(said[1], json!({"event": "status", "state": "off"}));
    assert_eq!(said[2], json!({"event": "partial", "text": "hel"}));
}

#[tokio::test]
async fn before_the_node_says_how_the_page_is_told_to_try_again() {
    let r = answer(None, PORT, "status", req("GET", "")).await;
    assert_eq!(r.status(), 503);
    assert_eq!(r.headers()["retry-after"], "2");
}

#[tokio::test]
async fn a_phones_clip_goes_to_the_host_whole_and_at_most_a_minute_of_it() {
    use base64::Engine as _;
    let h = home();
    echo(h.path());
    let v = voice(h.path(), "");
    let clip = vec![7u8; 3 * 32_000]; // over what one browser chunk may hold
    let r = |b: Vec<u8>| req("POST", b);
    let (code, _, b) = send(&v, "transcribe", r(clip.clone())).await;
    assert_eq!(code, 200, "{b}");
    let want = base64::engine::general_purpose::STANDARD.encode(&clip);
    assert_eq!(b["op"], "transcribe");
    assert_eq!(b["args"], json!({"pcm_b64": want}));
    assert_eq!(send(&v, "audio", r(clip)).await.0, 413);
    let long = vec![0u8; MAX_CLIP + 1];
    assert_eq!(send(&v, "transcribe", r(long)).await.0, 413);
}

#[tokio::test]
async fn sounds_are_named_and_kept_for_the_chat() {
    let h = home();
    echo(h.path());
    let v = voice(h.path(), "");
    let clip = |n: usize| req("POST", vec![0u8; n]);
    let (code, _, b) = send(&v, "sounds", clip(160_000)).await;
    assert_eq!((code, &b["op"]), (200, &json!("sounds")), "{b}");
    let id = b["sound_id"].as_str().unwrap();
    let items = v.sounds.for_chat(&json!({"sound_id": id}));
    assert_eq!(items["items"][0]["kind"], "sound");
    assert_eq!(items["items"][0]["warnings"], json!([]));
    assert_eq!(send(&v, "sounds", clip(MAX_SOUNDS + 1)).await.0, 413);

    let h = home();
    serve(h.path(), |_, _| Err("no_sounds".into()));
    let (code, _, b) = send(&voice(h.path(), ""), "sounds", clip(32_000)).await;
    assert_eq!((code, b), (200, json!({"state": "missing"})));
}
