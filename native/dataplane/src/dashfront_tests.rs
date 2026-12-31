// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::agents::host::{Host, Senses};
use futures::StreamExt;
use std::path::Path;

fn hm(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.append(
            http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
            HeaderValue::from_str(v).unwrap(),
        );
    }
    h
}

const H: (&str, &str) = ("Host", "127.0.0.1:8077");

#[test]
fn same_machine_rules() {
    // the vectors of tests/test_dashboard_guard.py
    let ok = hm(&[H]);
    assert!(same_machine(&ok, false, "") && same_machine(&ok, true, ""));
    assert!(same_machine(
        &hm(&[
            ("Host", "localhost:8077"),
            ("Origin", "http://localhost:8077")
        ]),
        true,
        ""
    ));
    assert!(same_machine(
        &hm(&[("Host", "[::1]:8077"), ("Sec-Fetch-Site", "same-origin")]),
        true,
        ""
    ));
    assert!(!same_machine(
        &hm(&[("Host", "evil.example:8077")]),
        false,
        ""
    ));
    assert!(!same_machine(&hm(&[]), false, ""));
    for origin in ["https://evil.example", "null", "http://127.0.0.1:9999"] {
        assert!(
            !same_machine(&hm(&[H, ("Origin", origin)]), true, ""),
            "{origin}"
        );
    }
    assert!(!same_machine(
        &hm(&[H, ("Sec-Fetch-Site", "cross-site")]),
        true,
        ""
    ));
    assert!(same_machine(
        &hm(&[H, ("Sec-Fetch-Site", "cross-site")]),
        false,
        ""
    ));
    for site in ["cross-site", "same-site"] {
        for path in ["/api/connectors/resources", "/api/senses/voices"] {
            assert!(!same_machine(
                &hm(&[H, ("Sec-Fetch-Site", site)]),
                false,
                path
            ));
        }
    }
    assert!(same_machine(
        &hm(&[H, ("Sec-Fetch-Site", "same-origin")]),
        false,
        "/api/state"
    ));
    assert!(!same_machine(
        &hm(&[H, ("Referer", "https://evil.example/")]),
        false,
        "/api/x"
    ));
    assert!(same_machine(
        &hm(&[H, ("Referer", "http://127.0.0.1:8077/chat")]),
        false,
        "/api/x"
    ));
    assert!(same_machine(
        &hm(&[H, ("Sec-Fetch-Site", "cross-site")]),
        false,
        "/chat"
    ));
}

#[test]
fn netloc_follows_urlparse() {
    assert_eq!(netloc("http://a:1/x?y"), "a:1");
    assert_eq!(netloc("//h/x"), "h");
    assert_eq!(netloc("null"), "");
    assert_eq!(netloc("/chat"), "");
    assert_eq!(hostname("u@[::1]:80").as_deref(), Some("::1"));
    assert_eq!(hostname("LocalHost:80").as_deref(), Some("localhost"));
}

/// A stand-in Python dashboard: answers every request with what it saw, and only with the token.
async fn upstream(token: &'static str) -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let app = axum::Router::new().fallback(move |req: Request<Body>| async move {
        let h = req.headers();
        if h.get(BRIDGE_HEADER).and_then(|v| v.to_str().ok()) != Some(token) {
            return reply(StatusCode::FORBIDDEN, "text/plain", "no token");
        }
        let seen = json!({
            "method": req.method().as_str(),
            "path": req.uri().to_string(),
            "local": h.get(local::HEADER).is_some(),
            "user": h.get(USER_HEADER).is_some(),
        });
        json_reply(StatusCode::OK, seen)
    });
    tokio::spawn(async move { axum::serve(l, app).await });
    at
}

fn front(home: &Path, python: SocketAddr) -> Arc<Front> {
    Arc::new(
        Front::new(
            LocalKey::new(8077, home, Some("s".repeat(43))),
            python,
            "tok",
        )
        .unwrap(),
    )
}

async fn call(
    f: &Arc<Front>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
) -> (u16, HeaderMap, String) {
    let mut b = Request::builder().method(method).uri(uri);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    let native =
        axum::Router::new().route("/api/native", axum::routing::get(|| async { "native" }));
    let r = {
        use tower::ServiceExt;
        app(f.clone(), native)
            .oneshot(b.body(Body::empty()).unwrap())
            .await
            .unwrap()
    };
    let status = r.status().as_u16();
    let h = r.headers().clone();
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    (status, h, String::from_utf8_lossy(&body).into_owned())
}

#[tokio::test]
async fn the_gate_passes_only_the_owner_to_python() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let key = f.key.secret.clone();

    // no key: JSON 401 for the API, the locked page for a page, both close the connection
    let (st, h, body) = call(&f, "GET", "/api/state", &[H]).await;
    assert_eq!(st, 401);
    assert_eq!(h.get("connection").unwrap(), "close");
    assert!(body.contains("brahma open"));
    let (st, _, body) = call(&f, "GET", "/chat", &[H]).await;
    assert_eq!(st, 401);
    assert_eq!(body, local::LOCKED_PAGE);
    // every response carries the headers
    assert_eq!(h.get("x-frame-options").unwrap(), "DENY");
    assert_eq!(h.get("content-security-policy").unwrap(), CSP);

    // the header passes, and Python gets the bridge token (a forged one is replaced)
    let (st, _, body) = call(
        &f,
        "POST",
        "/api/chat?x=1",
        &[H, (local::HEADER, &key), (BRIDGE_HEADER, "forged")],
    )
    .await;
    assert_eq!(st, 200, "{body}");
    let seen: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(seen["path"], "/api/chat?x=1");
    assert_eq!(seen["method"], "POST");

    // a wrong key, another Host, another origin: refused before Python
    let (st, _, _) = call(&f, "GET", "/api/state", &[H, (local::HEADER, "nope")]).await;
    assert_eq!(st, 401);
    let (st, _, _) = call(
        &f,
        "GET",
        "/api/state",
        &[("Host", "evil.example"), (local::HEADER, &key)],
    )
    .await;
    assert_eq!(st, 403);
    let (st, _, _) = call(
        &f,
        "POST",
        "/api/chat",
        &[H, (local::HEADER, &key), ("Origin", "https://evil.example")],
    )
    .await;
    assert_eq!(st, 403);

    // routes served here are behind the same gate
    let (st, _, body) = call(&f, "GET", "/api/native", &[H, (local::HEADER, &key)]).await;
    assert_eq!((st, body.as_str()), (200, "native"));
    let (st, _, _) = call(&f, "GET", "/api/native", &[H]).await;
    assert_eq!(st, 401);

    // the app's manifest needs no key
    let (st, _, _) = call(&f, "GET", "/app/manifest.webmanifest", &[H]).await;
    assert_eq!(st, 200);
}

#[tokio::test]
async fn a_refusal_reads_the_body_first_but_not_for_long() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let ask = |body| {
        let req = Request::post("/api/chat")
            .header(H.0, H.1)
            .body(body)
            .unwrap();
        f.handle(req, |_| async { unreachable!("no key") })
    };
    let sent = Arc::new(AtomicUsize::new(0));
    let count = sent.clone();
    let part = move |i: usize| {
        count.store(i + 1, Ordering::SeqCst);
        Ok::<_, std::io::Error>(vec![0u8; 1024])
    };
    // a body that arrives after its headers is read to its end, so closing does not reset the answer
    let body = Body::from_stream(futures::stream::iter(0..3).map(part.clone()));
    assert_eq!(ask(body).await.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(sent.load(Ordering::SeqCst), 3);
    // a long one only up to 64 KB, and one that never comes for a second
    let body = Body::from_stream(futures::stream::iter(0..1000).map(part));
    assert_eq!(ask(body).await.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(sent.load(Ordering::SeqCst), 64);
    let never = Body::from_stream(futures::stream::pending::<Result<Vec<u8>, std::io::Error>>());
    let r = tokio::time::timeout(Duration::from_secs(5), ask(never)).await;
    assert_eq!(r.unwrap().status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_one_time_code_sets_the_cookie_once() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let code = local::mint_code(&f.key.secret, 60.0, crate::auth::now());
    let uri = format!("/auth/local?code={code}&next=/settings");
    let (st, h, _) = call(&f, "GET", &uri, &[H]).await;
    assert_eq!(st, 303);
    assert_eq!(h.get("location").unwrap(), "/settings");
    let cookie = h.get("set-cookie").unwrap().to_str().unwrap().to_string();
    let pair = cookie.split(';').next().unwrap().to_string();
    let (st, _, _) = call(&f, "GET", "/api/state", &[H, ("Cookie", &pair)]).await;
    assert_eq!(st, 200);
    // the same code again, and an off-site next
    let (st, _, _) = call(&f, "GET", &uri, &[H]).await;
    assert_eq!(st, 403);
    let code = local::mint_code(&f.key.secret, 60.0, crate::auth::now());
    let (st, h, _) = call(
        &f,
        "GET",
        &format!("/auth/local?code={code}&next=https://evil.example"),
        &[H],
    )
    .await;
    assert_eq!(st, 303);
    assert_eq!(h.get("location").unwrap(), "/chat");
}

#[tokio::test]
async fn the_challenge_answers_without_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let nonce = "ab".repeat(32);
    let (st, _, body) = call(
        &f,
        "GET",
        &format!("/api/local/challenge?nonce={nonce}"),
        &[H],
    )
    .await;
    assert_eq!(st, 200);
    let want = local::answer(&f.key.secret, &nonce).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).unwrap()["answer"],
        want
    );
    for bad in [
        "",
        "?nonce=ab",
        "?nonce=zz",
        &format!("?nonce={nonce}&nonce={nonce}"),
    ] {
        let (st, _, _) = call(&f, "GET", &format!("/api/local/challenge{bad}"), &[H]).await;
        assert_eq!(st, 400, "{bad}");
    }
    let (st, _, _) = call(
        &f,
        "GET",
        &format!("/api/local/challenge?nonce={nonce}"),
        &[("Host", "evil.example")],
    )
    .await;
    assert_eq!(st, 403);
}

#[tokio::test]
async fn python_down_is_a_502() {
    let dir = tempfile::tempdir().unwrap();
    // a port nothing listens on
    let gone = TcpListener::bind("127.0.0.1:0")
        .await
        .unwrap()
        .local_addr()
        .unwrap();
    let f = front(dir.path(), gone);
    let key = f.key.secret.clone();
    let (st, _, _) = call(&f, "GET", "/api/state", &[H, (local::HEADER, &key)]).await;
    assert_eq!(st, 502);
}

#[tokio::test]
async fn the_team_page_is_answered_here_and_no_account_header_reaches_python() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let key = f.key.secret.clone();
    let local = Arc::new(crate::teamfront::LocalTeam::new(dir.path()));
    let connectors = Arc::new(crate::connectors::Connectors::from_env(dir.path()));
    let handle = tokio::runtime::Handle::current();
    let agents = Host::new(
        dir.path(),
        connectors.clone(),
        Senses::none(),
        handle,
        0,
        "",
    );
    let go = |method: &str, uri: &str, headers: &[(&str, &str)]| {
        let mut b = Request::builder().method(method).uri(uri);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        use tower::ServiceExt;
        app(
            f.clone(),
            native_routes(
                dir.path(),
                local.clone(),
                Arc::new(crate::plugins::Plugins::new(dir.path())),
                connectors.clone(),
                agents.clone(),
                axum::Router::new(),
            ),
        )
        .oneshot(b.body(Body::empty()).unwrap())
    };
    let r = go("GET", "/team", &[H, (local::HEADER, &key)])
        .await
        .unwrap();
    assert_eq!(r.status(), StatusCode::OK);
    assert_eq!(r.headers()["content-security-policy"], CSP);
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("<h1>Team</h1>"));
    // behind the launch key like everything else
    let r = go("GET", "/team", &[H]).await.unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    // and so are the chat's agents
    let r = go("GET", "/api/agent/agents", &[H]).await.unwrap();
    assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
    let r = go("GET", "/api/agent/agents", &[H, (local::HEADER, &key)]);
    let body = axum::body::to_bytes(r.await.unwrap().into_body(), 1 << 20);
    let all: serde_json::Value = serde_json::from_slice(&body.await.unwrap()).unwrap();
    assert_eq!(all["agents"][0]["id"], "brahma");
    // the account header is the team listener's to set; here it is dropped
    let r = go(
        "GET",
        "/api/state",
        &[
            H,
            (local::HEADER, &key),
            (USER_HEADER, r#"{"role":"member"}"#),
        ],
    )
    .await
    .unwrap();
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let seen: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(seen["user"], false);
}

#[tokio::test]
async fn the_model_routes_need_the_launch_key_and_this_origin() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), upstream("tok").await);
    let key = f.key.secret.clone();
    let local = Arc::new(crate::teamfront::LocalTeam::new(dir.path()));
    let connectors = Arc::new(crate::connectors::Connectors::from_env(dir.path()));
    let handle = tokio::runtime::Handle::current();
    let agents = Host::new(
        dir.path(),
        connectors.clone(),
        Senses::none(),
        handle,
        0,
        "",
    );
    let model = crate::chatapi::local_routes(Arc::new(crate::chatapi::CompatApi {
        service: Arc::new(crate::chatapi::ChatSlot::new()),
        token: None,
        version: "0".into(),
        loopback: true,
        images: None,
    }));
    let go = |headers: &[(&str, &str)]| {
        let mut b = Request::builder().method("GET").uri("/v1/models");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        use tower::ServiceExt;
        app(
            f.clone(),
            native_routes(
                dir.path(),
                local.clone(),
                Arc::new(crate::plugins::Plugins::new(dir.path())),
                connectors.clone(),
                agents.clone(),
                model.clone(),
            ),
        )
        .oneshot(b.body(Body::empty()).unwrap())
    };
    let k = (local::HEADER, key.as_str());
    assert_eq!(go(&[H, k]).await.unwrap().status(), StatusCode::OK);
    // another user's program has no key; a web page elsewhere has another origin
    assert_eq!(go(&[H]).await.unwrap().status(), StatusCode::UNAUTHORIZED);
    for bad in [
        ("Origin", "https://evil.example"),
        ("Sec-Fetch-Site", "cross-site"),
    ] {
        assert_eq!(
            go(&[H, k, bad]).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
    }
    let rebound = [("Host", "evil.example:8077"), k];
    assert_eq!(go(&rebound).await.unwrap().status(), StatusCode::FORBIDDEN);
}

/// A stand-in Python dashboard that answers a page's facts: a redirect for /chat until it has
/// been asked once, then the facts; it records each path it was asked about.
async fn facts_upstream(asked: Arc<std::sync::Mutex<Vec<String>>>) -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let app = axum::Router::new().fallback(move |req: Request<Body>| {
        let asked = asked.clone();
        async move {
            if req.headers().get(BRIDGE_HEADER).and_then(|v| v.to_str().ok()) != Some("tok") {
                return reply(StatusCode::FORBIDDEN, "text/plain", "no token");
            }
            if req.uri().path() != PAGE_FACTS {
                return json_reply(StatusCode::OK, json!({"python": req.uri().path()}));
            }
            let q = parse_qs(req.uri().query().unwrap_or(""), false);
            let path = q.get("path").cloned().unwrap_or_default();
            let first = {
                let mut a = asked.lock().unwrap();
                a.push(path.clone());
                a.len() == 1
            };
            if first {
                return json_reply(StatusCode::OK, json!({"redirect": "/activate"}));
            }
            let facts = json!({"source": {"url": "https://x.example/src", "commit": "ab".repeat(20), "license": "L"},
                               "source_line": "line", "caps": [["perception.hearing", false]], "scripts": [],
                               "effort": [{"id": "low", "label": "Low", "note": "n"}], "effort_default": "low"});
            json_reply(StatusCode::OK, json!({"facts": facts}))
        }
    });
    tokio::spawn(async move { axum::serve(l, app).await });
    at
}

#[tokio::test]
async fn pages_are_served_here_with_the_facts_python_gives() {
    let dir = tempfile::tempdir().unwrap();
    let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
    let f = front(dir.path(), facts_upstream(asked.clone()).await);
    let key = f.key.secret.clone();
    let owner = [H, (local::HEADER, key.as_str())];

    // the activation gate is Python's answer
    let (st, h, _) = call(&f, "GET", "/chat?x=1", &owner).await;
    assert_eq!(st, 303);
    assert_eq!(h.get("location").unwrap(), "/activate");
    assert_eq!(h.get("cache-control").unwrap(), "no-store");
    // then the page, put together here
    let (st, h, body) = call(&f, "GET", "/chat", &owner).await;
    assert_eq!(st, 200);
    assert_eq!(h.get("content-type").unwrap(), "text/html; charset=utf-8");
    assert_eq!(h.get("content-security-policy").unwrap(), CSP);
    assert!(body.contains("<body class=\"nohear\">") && body.contains("<option value=\"low\""));
    assert!(body.contains("href=\"https://x.example/src\""));
    let (st, _, body) = call(&f, "GET", "/", &owner).await;
    assert_eq!(st, 200);
    assert!(body.contains("<title>Brahma Mesh</title>"));
    assert_eq!(*asked.lock().unwrap(), ["/chat", "/chat", "/"]);

    // the globe's files need no facts; anything else under /netmap/ is missing
    let (st, h, body) = call(&f, "GET", "/netmap/globe.js", &owner).await;
    assert_eq!(st, 200);
    assert!(h
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("text/javascript"));
    assert!(body.len() > 1000);
    let (st, _, _) = call(&f, "GET", "/netmap/x", &owner).await;
    assert_eq!(st, 404);
    assert_eq!(asked.lock().unwrap().len(), 3);

    // the facts are Python's answer to the front alone; other routes still go to Python
    let (st, _, _) = call(&f, "GET", "/api/pagefacts?path=/chat", &owner).await;
    assert_eq!(st, 404);
    let (st, _, body) = call(&f, "GET", "/api/state", &owner).await;
    assert_eq!((st, body.as_str()), (200, "{\"python\":\"/api/state\"}"));
    // a page without the key gets the locked page, and Python is not asked
    let (st, _, _) = call(&f, "GET", "/viz", &[H]).await;
    assert_eq!(st, 401);
    assert_eq!(asked.lock().unwrap().len(), 3);
    // the app's files: public, from here
    let (st, h, body) = call(&f, "GET", "/app/manifest.webmanifest", &[H]).await;
    assert_eq!(st, 200);
    assert_eq!(h.get("content-type").unwrap(), "application/manifest+json");
    assert!(body.contains("\"start_url\": \"/chat\""));
}

async fn call_raw(
    f: &Arc<Front>,
    uri: &str,
    headers: &[(&str, &str)],
) -> (u16, HeaderMap, Vec<u8>) {
    let mut b = Request::builder().method("GET").uri(uri);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    let r = {
        use tower::ServiceExt;
        app(f.clone(), axum::Router::new())
            .oneshot(b.body(Body::empty()).unwrap())
            .await
            .unwrap()
    };
    let status = r.status().as_u16();
    let h = r.headers().clone();
    let body = axum::body::to_bytes(r.into_body(), 1 << 22).await.unwrap();
    (status, h, body.to_vec())
}

#[tokio::test]
async fn pages_go_gzipped_and_a_reload_that_has_the_page_gets_a_304() {
    let dir = tempfile::tempdir().unwrap();
    let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
    let f = front(dir.path(), facts_upstream(asked.clone()).await);
    let key = f.key.secret.clone();
    let owner = [H, (local::HEADER, key.as_str())];
    let _ = call_raw(&f, "/chat", &owner).await; // the activation gate's answer comes first

    let (st, plain_h, plain) = call_raw(&f, "/chat", &owner).await;
    assert_eq!(st, 200);
    assert!(plain_h.get("content-encoding").is_none()); // no Accept-Encoding: as it is
    assert_eq!(plain_h.get("vary").unwrap(), "Accept-Encoding");
    assert_eq!(plain_h.get("cache-control").unwrap(), "no-cache");
    let tag = plain_h.get("etag").unwrap().to_str().unwrap().to_string();

    let gz = [
        H,
        (local::HEADER, key.as_str()),
        ("accept-encoding", "br, gzip;q=0.8"),
    ];
    let (st, h, packed) = call_raw(&f, "/chat", &gz).await;
    assert_eq!(st, 200);
    assert_eq!(h.get("content-encoding").unwrap(), "gzip");
    assert_eq!(h.get("etag").unwrap().to_str().unwrap(), tag); // the tag names the page, not its encoding
    assert_eq!(crate::gzip::gunzip(&packed, 1 << 22).unwrap(), plain);
    assert!(
        packed.len() * 2 < plain.len(),
        "{} of {}",
        packed.len(),
        plain.len()
    );
    let again = call_raw(&f, "/chat", &gz).await.2; // from the cache: the same bytes
    assert_eq!(again, packed);

    // gzip;q=0 refuses it
    let no = [
        H,
        (local::HEADER, key.as_str()),
        ("accept-encoding", "gzip;q=0"),
    ];
    assert!(call_raw(&f, "/chat", &no)
        .await
        .1
        .get("content-encoding")
        .is_none());

    // a reload that still has this page: 304, no body; facts that changed the page: the page
    let has = [
        H,
        (local::HEADER, key.as_str()),
        ("if-none-match", tag.as_str()),
    ];
    let (st, h, body) = call_raw(&f, "/chat", &has).await;
    assert_eq!((st, body.len()), (304, 0));
    assert_eq!(h.get("etag").unwrap().to_str().unwrap(), tag);
    let stale = [
        H,
        (local::HEADER, key.as_str()),
        ("if-none-match", "\"0-0\""),
    ];
    assert_eq!(call_raw(&f, "/chat", &stale).await.0, 200);

    // the redirect of the activation gate is never kept or tagged (asked again here)
    asked.lock().unwrap().clear();
    let (st, h, _) = call_raw(&f, "/chat", &gz).await;
    assert_eq!(st, 303);
    assert!(h.get("etag").is_none() && h.get("content-encoding").is_none());
}

/// A stand-in Python dashboard that answers with the body it got.
async fn echo_upstream() -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let app = axum::Router::new().fallback(|req: Request<Body>| async move {
        let path = req.uri().to_string();
        let body = axum::body::to_bytes(req.into_body(), 1 << 20)
            .await
            .unwrap();
        json_reply(
            StatusCode::OK,
            json!({"python": path, "body": String::from_utf8_lossy(&body)}),
        )
    });
    tokio::spawn(async move { axum::serve(l, app).await });
    at
}

/// The Rust chat's preparation, as far as routing goes: every request is answered here.
struct Answers;

impl crate::chatapi::ChatPrep for Answers {
    fn prepare<'a>(
        &'a self,
        _body: serde_json::Map<String, serde_json::Value>,
        _caller: &'a crate::chatapi::Caller,
    ) -> futures::future::BoxFuture<'a, Result<crate::chatapi::Prepared, crate::chatapi::PrepError>>
    {
        Box::pin(async move { Err(crate::chatapi::PrepError::new(400, "answered in Rust")) })
    }
}

#[tokio::test]
async fn the_chat_runs_in_rust_and_never_reaches_python() {
    let dir = tempfile::tempdir().unwrap();
    let f = front(dir.path(), echo_upstream().await);
    let key = f.key.secret.clone();
    let service: Arc<dyn crate::chat::ChatService> = Arc::new(crate::chatapi::ChatSlot::new());
    let page = Arc::new(ChatPage::new(service, Arc::new(Answers), None));
    let post = |body: &'static str| {
        use tower::ServiceExt;
        let req = Request::builder()
            .method("POST")
            .uri("/api/chat")
            .header(H.0, H.1)
            .header(local::HEADER, key.as_str())
            .header("content-type", "application/json")
            .header("content-length", body.len().to_string())
            .body(Body::from(body))
            .unwrap();
        app(f.clone(), crate::chatapi::chat_routes(page.clone())).oneshot(req)
    };
    for body in [r#"{"messages":[]}"#, r#"{"messages":[],"speak":true}"#] {
        let r = post(body).await.unwrap();
        let st = r.status();
        let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(
            (st, v["error"].as_str()),
            (StatusCode::BAD_REQUEST, Some("answered in Rust")),
            "{body}"
        );
        assert!(v.get("python").is_none());
    }
}
