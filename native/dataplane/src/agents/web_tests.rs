// SPDX-License-Identifier: AGPL-3.0-only
//! The /api/agent routes as the page asks them, and the gate in front of them (dashfront.rs).

use super::*;
use crate::auth::local::{LocalKey, HEADER};
use crate::dashfront::{self, Front};
use axum::body::Body;

fn say(role: &str) -> Value {
    json!([{"role": role, "content": "x"}])
}

#[test]
fn only_the_owners_own_page_gets_through() {
    let a = app();
    let key = LocalKey::new(8077, &a.home, Some(KEY.into()));
    // nobody is behind it: what the routes don't answer would be a 502
    let front = Front::new(key, ([127, 0, 0, 1], 1).into(), "tok").unwrap();
    let front = Arc::new(front);
    let ask = |post: bool, headers: &[(&str, &str)]| {
        let (method, route) = if post {
            ("POST", "run")
        } else {
            ("GET", "settings")
        };
        let mut req = http::Request::builder()
            .method(method)
            .uri(format!("/api/agent/{route}"))
            .header("content-type", "application/json");
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let routes = crate::agents::web::router(a.host.clone());
        let app = dashfront::app(front.clone(), routes);
        a.send(req.body(Body::from("{}")).unwrap(), app)
    };
    let (host, key) = (("host", "127.0.0.1:8077"), (HEADER, KEY));
    assert_eq!(ask(false, &[host, key]), (200, json!({"on": true})));
    assert_eq!(ask(true, &[host, key]).0, 400); // it is asked, for nothing
    for post in [false, true] {
        assert_eq!(ask(post, &[host]).0, 401);
        assert_eq!(ask(post, &[key]).0, 403);
        assert_eq!(ask(post, &[("host", "evil.example:8077"), key]).0, 403);
        for bad in [
            ("origin", "https://evil.example"),
            ("origin", "null"),
            ("sec-fetch-site", "cross-site"),
            ("sec-fetch-site", "same-site"),
        ] {
            assert_eq!(ask(post, &[host, key, bad]).0, 403, "{bad:?}");
        }
    }
}

#[test]
fn bad_requests_are_told_why() {
    let a = app();
    let user = say("user");
    let gone = a.home.join("no/such");
    for (body, why) in [
        (json!({}), "messages is a list"),
        (json!({"messages": []}), "messages is a list"),
        (json!({"messages": say("system")}), "messages is a list"),
        (
            json!({"messages": [{"role": "user"}]}),
            "messages is a list",
        ),
        (
            json!({"messages": say("assistant")}),
            "the last message is the user's",
        ),
        (json!({"messages": user, "agent": "who"}), "no such agent"),
        (json!({"messages": user, "folder": "relative"}), "full path"),
        (
            json!({"messages": user, "folder": gone}),
            "not there any more",
        ),
    ] {
        let (status, got) = a.post("run", body.clone());
        assert!(
            status == 400 && got["error"].to_string().contains(why),
            "{body}: {got}"
        );
    }
    let gone = (404, json!({"error": "no such run"}));
    for id in [json!("../../x"), json!("0".repeat(24)), Value::Null] {
        for route in ["stop", "undo", "answer"] {
            assert_eq!(a.post(route, json!({ "run": id })), gone, "{route} {id}");
        }
    }
    assert_eq!(a.get(&format!("events?run={}", "0".repeat(24))), gone);
    assert_eq!(a.get("events"), gone);
    assert_eq!(a.get("events?after=x").0, 400);
    let nothing = (404, json!({"error": "unknown agent route"}));
    assert_eq!(a.get("nothing"), nothing);
    assert_eq!(a.get("run"), nothing);
    assert_eq!(a.post("events", json!({})), nothing);
    let op = json!({"op": "grant", "kind": "read_files", "target": a.folder});
    assert_eq!(
        a.post("permissions", op),
        (400, json!({"error": "op is revoke"}))
    );
}

#[test]
fn a_body_that_is_not_json_or_too_large() {
    let a = app();
    let send = |kind: &str, body: String| {
        let req = http::Request::post("/api/agent/run").header("content-type", kind);
        let routes = crate::agents::web::router(a.host.clone());
        a.send(req.body(Body::from(body)).unwrap(), routes).0
    };
    let json = "application/json";
    assert_eq!(send("text/plain", "{}".into()), 415);
    assert_eq!(send(json, "{".into()), 400);
    assert_eq!(send(json, "[]".into()), 400);
    assert_eq!(
        send(json, format!("{{\"x\": \"{}\"}}", "x".repeat(2 << 20))),
        413
    );
    // a long chat is not
    *held(&a.model.says) = vec![Say::Words("ok")].into();
    let chat = json!({"messages": [{"role": "user", "content": "x".repeat(1 << 20)}]});
    assert_eq!(send(json, chat.to_string()), 200);
}

#[test]
fn the_switches() {
    use crate::agents::{state_dir, switched_on, COMPUTER, TOOLS};
    let a = app();
    let (off, on) = (json!({"on": false}), json!({"on": true}));
    // never touched
    assert_eq!(a.get("settings"), (200, on.clone()));
    assert!(switched_on(&a.home, COMPUTER));
    assert_eq!(a.post("settings", off.clone()), (200, off.clone()));
    assert_eq!(a.get("settings"), (200, off.clone()));
    for route in ["settings", "computer"] {
        let why = json!({"error": "on is true or false"});
        assert_eq!(a.post(route, json!({"on": "yes"})), (400, why));
    }
    // one leaves the other as it is
    assert!(switched_on(&a.home, COMPUTER));
    assert_eq!(a.post("computer", off).0, 200);
    assert_eq!(a.post("settings", on).0, 200);
    let both = || [TOOLS, COMPUTER].map(|k| switched_on(&a.home, k));
    assert_eq!(both(), [true, false]);
    // a file that can't be read may have said off, for the other switch too
    let file = state_dir(&a.home).join("settings.json");
    std::fs::write(&file, "{").unwrap();
    assert_eq!(both(), [false, false]);
    assert_eq!(a.post("settings", json!({"on": true})).0, 200);
    assert_eq!(both(), [true, false]);
    std::fs::write(&file, r#"{"computer": "no"}"#).unwrap();
    assert_eq!(both(), [true, false]);
}
