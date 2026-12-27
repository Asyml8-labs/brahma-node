// SPDX-License-Identifier: AGPL-3.0-only
//! The camera's routes against a senses host with a stand-in camera.

use std::sync::Mutex;

use super::*;
use crate::senses::client::Launch;
use crate::senses::plugin::Plugin;
use crate::senses::tests::{start, Asked, Running};

const PORT: u16 = 8077;

/// A camera that sees a cup once it is turned on, and what it was asked.
#[derive(Default)]
struct Cup {
    on: Mutex<bool>,
    asked: Asked,
}

impl Plugin for Cup {
    fn name(&self) -> &str {
        "eyes"
    }

    fn handle(&self, op: &str, args: Value) -> Result<Value, OpError> {
        self.asked.lock().unwrap().push((op.into(), args.clone()));
        let mut on = self.on.lock().unwrap();
        match op {
            "resume" => *on = true,
            "status" => return Ok(json!({"camera_live": *on})),
            "events" if args["since"] == 0 => {
                let ev = json!({"id": 3, "kind": "gesture", "text": "Right hand: thumbs up."});
                return Ok(json!({"events": [ev], "cursor": 3}));
            }
            "events" => return Err(OpError::new("camera_error", "It was unplugged.")),
            "find" => return Err(OpError::new("bad_request", "find needs words")),
            _ if !*on => return Err(OpError::new("camera_off", "The camera is off.")),
            _ => {}
        }
        Ok(json!({"seen": "Objects: cup (center).", "image_jpeg_b64": "/9j/", "ms": {"total": 9}}))
    }
}

/// The front's side of a host with that camera.
fn cup() -> (Running, Arc<Voice>, Asked) {
    let cup = Arc::new(Cup::default());
    let asked = cup.asked.clone();
    let host = start(move |o| o.plugins.push(("eyes", Box::new(move |_| cup))));
    let launch = Launch {
        home: host.home.path().into(),
        ..Launch::default()
    };
    (host, Arc::new(Voice::new(launch, false)), asked)
}

fn req(method: &str, body: impl Into<Body>) -> Request<Body> {
    Request::builder()
        .method(method)
        .header("host", "127.0.0.1:8077")
        .header("content-type", "application/json")
        .body(body.into())
        .unwrap()
}

async fn send(v: &Arc<Voice>, op: &str, r: Request<Body>) -> (u16, Value) {
    let r = answer(Some(v.clone()), PORT, op, r).await;
    let status = r.status().as_u16();
    let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&b).unwrap_or(Value::Null))
}

async fn post(v: &Arc<Voice>, op: &str, body: Value) -> (u16, Value) {
    send(v, op, req("POST", body.to_string())).await
}

#[tokio::test]
async fn a_look_is_kept_for_the_chat() {
    let (_host, v, asked) = cup();
    let off = json!({"error": "camera_off", "message": "The camera is off."});
    assert_eq!(post(&v, "look", json!({})).await, (409, off));
    assert_eq!(post(&v, "resume", json!({})).await.0, 200);
    let ask = json!({"parts": ["people"], "remote_caller": 7, "include_image": false});
    let (code, r) = post(&v, "look", ask).await;
    assert_eq!((code, &r["image_b64"]), (200, &json!("/9j/")));
    assert!(r.get("image_jpeg_b64").is_none());
    let last = asked.lock().unwrap().last().cloned().unwrap();
    assert_eq!(last, ("look".into(), json!({"parts": ["people"]})));

    let eyes = json!({"look_id": r["look_id"], "include_frame": true});
    let kept = v.looks.for_chat(&eyes);
    assert_eq!(kept["items"][0]["text"], "Objects: cup (center).");
    assert_eq!(kept["frame"], "/9j/");

    let r = answer(Some(v.clone()), PORT, "preview", req("GET", "")).await;
    assert_eq!(r.headers()["content-type"], "image/jpeg");
    let b = axum::body::to_bytes(r.into_body(), 99).await.unwrap();
    assert_eq!(b.as_ref(), b"\xff\xd8\xff");
}

#[tokio::test]
async fn only_this_computers_own_page_is_answered() {
    let (_host, v, asked) = cup();
    for (name, value) in [
        ("origin", "http://evil.example"),
        ("origin", "http://127.0.0.1:9999"),
        ("origin", "null"),
        ("sec-fetch-site", "cross-site"),
        ("sec-fetch-site", "same-site"),
        ("host", "evil.example:8077"),
        ("host", "127.0.0.1:9999"),
    ] {
        for (method, op) in [("POST", "look"), ("POST", "track"), ("GET", "preview")] {
            let mut r = req(method, "{}");
            r.headers_mut().insert(name, value.parse().unwrap());
            let (code, b) = send(&v, op, r).await;
            assert_eq!((code, &b["error"]), (403, &json!("refused")), "{value}");
        }
    }
    assert!(asked.lock().unwrap().is_empty());
    let mut r = req("GET", "");
    let h = r.headers_mut();
    h.insert("origin", "http://127.0.0.1:8077".parse().unwrap());
    h.insert("sec-fetch-site", "same-origin".parse().unwrap());
    let want = json!({"camera_live": false});
    assert_eq!(send(&v, "status", r).await, (200, want));
}

#[tokio::test]
async fn a_bad_request_is_told_what_is_wrong() {
    let (_host, v, asked) = cup();
    let mut form = req("POST", "{}");
    let kind = "text/plain".parse().unwrap();
    form.headers_mut().insert("content-type", kind);
    let ran = [
        (415, "bad_request", "look", form),
        (400, "bad_request", "look", req("POST", "[1]")),
        (400, "bad_request", "look", req("POST", "{")),
        (
            413,
            "too_large",
            "look",
            req("POST", vec![b' '; MAX_BODY + 1]),
        ),
        (404, "unknown_op", "heartbeat", req("POST", "{}")),
        (404, "unknown_op", "look", req("GET", "")),
        (405, "bad_request", "look", req("PUT", "{}")),
    ];
    for (code, error, op, r) in ran {
        let (got, b) = send(&v, op, r).await;
        assert_eq!((got, &b["error"]), (code, &json!(error)), "{op}");
        assert!(b["message"].is_string());
    }
    assert!(asked.lock().unwrap().is_empty(), "none reached the camera");
    assert_eq!(post(&v, "find", json!({"query": ""})).await.0, 400);
    // the largest picture a page may send gets there
    let big = "A".repeat(MAX_BODY - 100);
    let (code, _) = post(&v, "track", json!({"image_jpeg_b64": big})).await;
    assert_eq!(code, 409);
    let last = asked.lock().unwrap().last().cloned().unwrap();
    assert_eq!(last.1["image_jpeg_b64"].as_str().unwrap().len(), big.len());
}

#[tokio::test]
async fn events_go_on_from_the_last_one_and_say_what_failed() {
    let (_host, v, asked) = cup();
    let r = answer(Some(v.clone()), PORT, "events", req("GET", "")).await;
    assert_eq!(r.headers()["content-type"], "text/event-stream");
    let mut parts = r.into_body().into_data_stream();
    let mut text = String::new();
    for _ in 0..3 {
        let b = futures::StreamExt::next(&mut parts).await.unwrap().unwrap();
        text.push_str(std::str::from_utf8(&b).unwrap());
    }
    let mut said = text.split("\n\n");
    assert_eq!(said.next(), Some(": connected"));
    let ev = said.next().unwrap().strip_prefix("data: ").unwrap();
    let ev: Value = serde_json::from_str(ev).unwrap();
    assert_eq!(ev["text"], "Right hand: thumbs up.");
    assert_eq!(said.next(), Some(": ping"));
    let failed = said.next().unwrap();
    assert!(failed.starts_with("event: eyes-error\ndata: {") && failed.contains("unplugged"));
    let since: Vec<Value> = (asked.lock().unwrap().iter())
        .map(|(_, a)| a["since"].clone())
        .collect();
    assert_eq!(since, [0, 3]);

    let mut since = 9;
    let said = json!({"events": [{"id": 2}], "cursor": 2});
    assert_eq!(told(&said, &mut since), "data: {\"id\":2}\n\n: ping\n\n");
    assert_eq!(since, 2, "a new host counts from the start");
}

#[tokio::test]
async fn a_camera_that_is_off_in_settings_or_has_no_host_says_so() {
    let (host, v, asked) = cup();
    let off = json!({"capabilities": {"perception": {"parts": {"vision": false}}}});
    std::fs::write(host.home.path().join("settings.json"), off.to_string()).unwrap();
    for (method, op) in [("GET", "status"), ("POST", "look"), ("GET", "events")] {
        let (code, b) = send(&v, op, req(method, "{}")).await;
        let error = (&b["error"], &b["capability"]);
        assert_eq!(code, 403);
        let want = (&json!("capability_off"), &json!("perception.vision"));
        assert_eq!(error, want);
    }
    assert_eq!(script(Some(v)).status(), 403);
    assert!(asked.lock().unwrap().is_empty());

    let empty = tempfile::tempdir().unwrap();
    let launch = Launch {
        home: empty.path().into(),
        ..Launch::default()
    };
    let v = Arc::new(Voice::new(launch, false));
    let (code, b) = post(&v, "look", json!({})).await;
    assert_eq!((code, &b["error"]), (503, &json!("host_down")));
    assert_eq!(
        v.client.state(),
        json!({"state": "idle"}),
        "and starts none"
    );
    let r = script(Some(v));
    assert_eq!(
        r.headers()["content-type"],
        "text/javascript; charset=utf-8"
    );
    assert_eq!(r.headers()["cache-control"], "no-cache");
    let r = answer(None, PORT, "status", req("GET", "")).await;
    assert_eq!(r.status(), 503);
}
