// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::auth::local::LocalKey;
use crate::bridge::BRIDGE_HEADER;
use http::StatusCode;
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

const TOKEN: &str = "tok";

/// A stand-in Python dashboard: answers with what it saw (only with the bridge token). Asked for
/// a page's facts (dashfront.rs PAGE_FACTS), it answers them as brahma/pages.py does, with the
/// role of the account in the account header.
async fn upstream() -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = l.local_addr().unwrap();
    let app = axum::Router::new().fallback(|req: Request<Body>| async move {
        let h = req.headers();
        if h.get(BRIDGE_HEADER).and_then(|v| v.to_str().ok()) != Some(TOKEN) {
            return Response::builder()
                .status(403)
                .body(Body::from("no token"))
                .unwrap();
        }
        let user: Value = h
            .get(USER_HEADER)
            .map(|v| serde_json::from_slice(v.as_bytes()).unwrap())
            .unwrap_or(Value::Null);
        if req.uri().path() == crate::dashfront::PAGE_FACTS {
            let role = (!user.is_null()).then(|| json!({"role": user["role"]}));
            let facts = json!({"source": {"url": "https://x.example/src", "commit": "ab".repeat(20),
                                          "license": "L"},
                               "source_line": "line", "caps": [["perception.hearing", true]],
                               "scripts": ["/cap/eyes.js"], "effort": [], "effort_default": "",
                               "user": role});
            return Response::builder()
                .header("content-type", "application/json")
                .body(Body::from(json!({"facts": facts}).to_string()))
                .unwrap();
        }
        let seen = json!({"path": req.uri().to_string(), "user": user,
                          "users": h.get_all(USER_HEADER).iter().count()});
        Response::builder()
            .header("content-type", "application/json")
            .body(Body::from(seen.to_string()))
            .unwrap()
    });
    tokio::spawn(async move { axum::serve(l, app).await });
    at
}

struct Node {
    dir: tempfile::TempDir,
    owner: String,
    member: String,
    member_id: String,
}

/// A home with an owner and a member signed in, and the sign-in config.
fn node(cfg: Value) -> Node {
    let dir = tempfile::tempdir().unwrap();
    let auth = dir.path().join("auth");
    std::fs::create_dir_all(&auth).unwrap();
    std::fs::write(auth.join("config.json"), cfg.to_string()).unwrap();
    let store = FileStore::new(auth.join("accounts.json"));
    let o = store.create_user("owner", "Olga", "", None).unwrap();
    let m = store
        .create_user("member", "Zoë", "z@example.com", None)
        .unwrap();
    Node {
        owner: store.create_session(&o.id, "passkey", "", "", 1.0).unwrap(),
        member: store.create_session(&m.id, "passkey", "", "", 1.0).unwrap(),
        member_id: m.id,
        dir,
    }
}

fn auth_for(n: &Node) -> Arc<Auth> {
    let cfg = config::load_from(&n.dir.path().join("auth/config.json")).unwrap();
    Arc::new(sign_in(
        n.dir.path(),
        cfg,
        Arc::new(Arc::new(Https::new())),
        Edition::default(),
    ))
}

async fn front(home: &Path) -> Arc<Front> {
    Arc::new(Front::new(LocalKey::new(8077, home, None), upstream().await, TOKEN).unwrap())
}

/// One HTTP/1.1 request over `io`: (status, headers, body).
async fn send<S>(io: S, req: Request<Body>) -> (u16, http::HeaderMap, String)
where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let (mut s, conn) = hyper::client::conn::http1::handshake(TokioIo::new(io))
        .await
        .unwrap();
    tokio::spawn(conn);
    let r = s.send_request(req).await.unwrap();
    let st = r.status().as_u16();
    let h = r.headers().clone();
    let body = http_body_util::BodyExt::collect(r.into_body())
        .await
        .unwrap()
        .to_bytes();
    (st, h, String::from_utf8_lossy(&body).into_owned())
}

fn req(
    method: &str,
    path: &str,
    host: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> Request<Body> {
    let mut b = Request::builder()
        .method(method)
        .uri(path)
        .header("host", host);
    for (k, v) in headers {
        b = b.header(*k, *v);
    }
    b.body(Body::from(body.to_string())).unwrap()
}

fn cookie(tok: &str, secure: bool) -> String {
    format!(
        "{}brahma_session={tok}",
        if secure { "__Host-" } else { "" }
    )
}

#[test]
fn settings_follow_the_config() {
    let c = |v: Value| Config::from_value(v);
    assert!(settings(&c(json!({}))).unwrap().is_none());
    assert!(settings(&c(json!({"public_url": "https://a.example"})))
        .unwrap()
        .is_none());
    let s = settings(&c(
        json!({"public_url": "http://team.localhost:9", "listen": "127.0.0.1:9"}),
    ))
    .unwrap()
    .unwrap();
    assert!(s.tls.is_none() && !s.behind_proxy && s.listen.port() == 9);
    let e = settings(&c(
        json!({"public_url": "https://a.example", "listen": "0.0.0.0:8443"}),
    ))
    .err()
    .unwrap();
    assert!(e.contains("tls_cert and tls_key"), "{e}");
    let e = settings(&c(
        json!({"public_url": "https://a.example", "listen": "0.0.0.0:8443", "behind_proxy": true}),
    ))
    .err()
    .unwrap();
    assert!(e.contains("loopback"), "{e}");
    let s = settings(&c(
        json!({"public_url": "https://a.example", "listen": "[::1]:8443", "behind_proxy": true}),
    ))
    .unwrap()
    .unwrap();
    assert!(s.tls.is_none() && s.behind_proxy && s.listen.ip().is_loopback());
    assert_eq!(
        Limits::for_settings(&s).per_ip,
        None,
        "behind a proxy every client is the proxy"
    );
    for bad in ["8443", "0.0.0.0:x", "example.com:8443", "0.0.0.0:99999"] {
        assert!(listen_addr(bad).is_err(), "{bad}");
    }
    assert_eq!(listen_addr(":8443").unwrap().to_string(), "0.0.0.0:8443");
    assert!(settings(&c(
        json!({"public_url": "http://a.example", "listen": "0.0.0.0:1"})
    ))
    .is_err());
}

#[test]
fn the_caps_count_per_address_and_overall() {
    let limits = Limits {
        max: 3,
        per_ip: Some(2),
        handshake: HANDSHAKE_TIMEOUT,
        idle: IDLE_TIMEOUT,
    };
    let caps = Caps::new(limits);
    let a: IpAddr = "10.0.0.1".parse().unwrap();
    let b: IpAddr = "10.0.0.2".parse().unwrap();
    let a1 = caps.admit(a).unwrap();
    let _a2 = caps.admit(a).unwrap();
    assert!(caps.admit(a).is_none(), "per address");
    let _b1 = caps.admit(b).unwrap();
    assert!(caps.admit(b).is_none(), "overall");
    drop(a1);
    assert!(caps.admit(b).is_some());
    assert_eq!(caps.refused(), 2);
    let open = Caps::new(Limits {
        per_ip: None,
        ..limits
    });
    let held: Vec<_> = (0..3).map(|_| open.admit(a).unwrap()).collect();
    assert!(open.admit(a).is_none() && open.open() == 3);
    drop(held);
    assert_eq!(open.open(), 0);
}

#[test]
fn the_user_header_is_ascii() {
    let v = json!({"name": "Zoë 😀\u{7f}", "role": "member"});
    let s = crate::dashfront::ascii_json(&v);
    assert!(s.is_ascii() && HeaderValue::from_str(&s).is_ok(), "{s}");
    assert!(s.contains(r"\u00eb") && s.contains(r"\ud83d\ude00"));
    assert_eq!(serde_json::from_str::<Value>(&s).unwrap(), v);
}

/// A self-signed certificate for `host`, written as PEM files in `dir`: (cert, key, DER).
fn cert_files(dir: &Path, host: &str) -> (PathBuf, PathBuf, Vec<u8>) {
    let kp = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
    let cert = rcgen::CertificateParams::new(vec![host.into()])
        .unwrap()
        .self_signed(&kp)
        .unwrap();
    let (c, k) = (dir.join("cert.pem"), dir.join("key.pem"));
    std::fs::write(&c, cert.pem()).unwrap();
    std::fs::write(&k, kp.serialize_pem()).unwrap();
    (c, k, cert.der().to_vec())
}

fn tls_client(der: Vec<u8>) -> tokio_rustls::TlsConnector {
    let mut roots = rustls::RootCertStore::empty();
    roots.add(der.into()).unwrap();
    let cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    tokio_rustls::TlsConnector::from(Arc::new(cfg))
}

#[tokio::test]
async fn the_listener_serves_tls_and_passes_the_signed_in_account_on() {
    let certs = tempfile::tempdir().unwrap();
    let (c, k, der) = cert_files(certs.path(), "team.example");
    let n = node(
        json!({"public_url": "https://team.example", "listen": "127.0.0.1:0",
                        "tls_cert": c, "tls_key": k}),
    );
    let cfg = config::load_from(&n.dir.path().join("auth/config.json")).unwrap();
    let s = settings(&cfg).unwrap().unwrap();
    assert!(s.tls.is_some());
    let f = front(n.dir.path()).await;
    let l = start(
        &s,
        app(auth_for(&n), f, n.dir.path(), axum::Router::new()),
        Limits::for_settings(&s),
    )
    .await
    .unwrap();
    let tls = tls_client(der);
    let call = |r: Request<Body>| {
        let tls = tls.clone();
        let at = l.addr;
        async move {
            let tcp = TcpStream::connect(at).await.unwrap();
            let name = rustls_pki_types::ServerName::try_from("team.example").unwrap();
            let io = tls.connect(name, tcp).await.unwrap();
            send(io, r).await
        }
    };
    const HOST: &str = "team.example";
    let member = cookie(&n.member, true);
    let owner = cookie(&n.owner, true);

    // a member's page is served here, with its facts asked of Python as the member (with the
    // bridge token): the member's chat, without the capabilities' scripts or the owner's links.
    // A forged account header is dropped, and the response carries HSTS and the dashboard's
    // headers
    let forged = r#"{"id":"x","role":"owner"}"#;
    let (st, h, body) = call(req(
        "GET",
        "/chat?x=1",
        HOST,
        &[("cookie", &member), (USER_HEADER, forged)],
        "",
    ))
    .await;
    assert_eq!(st, 200, "{body}");
    assert_eq!(h["content-type"], "text/html; charset=utf-8");
    assert!(body.contains(crate::pages::MEMBER_THEME_HINT));
    assert!(body.contains("<div class=\"links\"><a href=\"/account\">Your account</a></div>"));
    assert!(!body.contains("/cap/eyes.js") && !body.contains("href=\"/team\""));
    assert_eq!(h["strict-transport-security"], "max-age=31536000");
    assert_eq!(h["x-frame-options"], "DENY");
    assert_eq!(h["cross-origin-opener-policy"], "same-origin");
    assert!(h
        .get_all("content-security-policy")
        .iter()
        .any(|v| v == CSP));
    // the owner's chat: the capabilities' scripts and the owner's links, with Team
    let (st, _, body) = call(req("GET", "/chat", HOST, &[("cookie", &owner)], "")).await;
    assert_eq!(st, 200, "{body}");
    assert!(body.contains(crate::pages::THEME_HINT) && body.contains("/cap/eyes.js"));
    assert!(body.contains("<a href=\"/account\">Your account</a><a href=\"/team\">Team</a></div>"));
    // what is not a page goes to Python as the account, once
    let (st, _, body) = call(req(
        "GET",
        "/api/info",
        HOST,
        &[("cookie", &member), (USER_HEADER, forged)],
        "",
    ))
    .await;
    assert_eq!(st, 200, "{body}");
    let seen: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(seen["path"], "/api/info");
    assert_eq!(seen["users"], 1);
    assert_eq!(seen["user"]["id"], n.member_id.as_str());
    assert_eq!(seen["user"]["role"], "member");
    assert_eq!(seen["user"]["name"], "Zoë");
    // the pages' facts are Python's answer to the fronts alone
    let (st, _, _) = call(req(
        "GET",
        "/api/pagefacts?path=/chat",
        HOST,
        &[("cookie", &owner)],
        "",
    ))
    .await;
    assert_eq!(st, 404);
    // the app's manifest and icons need no sign-in
    let (st, h, body) = call(req("GET", "/app/manifest.webmanifest", HOST, &[], "")).await;
    assert_eq!(st, 200);
    assert_eq!(h["content-type"], "application/manifest+json");
    assert!(body.contains("\"start_url\": \"/chat\""));

    // the owner's pages and the member's refusals
    let (st, _, body) = call(req("GET", "/settings", HOST, &[("cookie", &owner)], "")).await;
    assert_eq!(st, 200, "{body}");
    assert!(body.contains("<html"));
    let (st, _, _) = call(req("GET", "/settings", HOST, &[("cookie", &member)], "")).await;
    assert_eq!(st, 403);

    // this machine's microphone and voice are for the page beside it, whoever signed in
    for who in [&owner, &member] {
        for op in ["status", "ambient", "events", "heartbeat"] {
            let path = format!("/api/senses/{op}");
            let (st, _, body) = call(req("GET", &path, HOST, &[("cookie", who)], "")).await;
            assert!(st == 403 && !body.contains("\"user\""), "{op}: {body}");
        }
        for op in ["listen", "say", "heartbeat"] {
            let path = format!("/api/senses/{op}");
            let from = [
                ("cookie", who.as_str()),
                ("origin", "https://team.example"),
                ("content-type", "application/json"),
            ];
            let (st, _, body) = call(req("POST", &path, HOST, &from, "{}")).await;
            assert!(st == 403 && !body.contains("\"user\""), "{op}: {body}");
        }
    }

    // no session: never reaches Python, whatever the header says
    let (st, h, _) = call(req("GET", "/chat", HOST, &[(USER_HEADER, forged)], "")).await;
    assert_eq!(st, 303);
    assert_eq!(h["location"], "/auth/login?next=/chat");
    let (st, _, _) = call(req("GET", "/api/info", HOST, &[(USER_HEADER, forged)], "")).await;
    assert_eq!(st, 401);
    // the sign-in page is the gate's own, with its own CSP beside the dashboard's
    let (st, h, body) = call(req("GET", "/auth/login", HOST, &[], "")).await;
    assert!(st == 200 && body.contains("Sign in"));
    assert_eq!(h.get_all("content-security-policy").iter().count(), 2);

    // the member's saved chats are served here, from their own folder
    let (st, _, body) = call(req(
        "POST",
        "/api/chats",
        HOST,
        &[
            ("cookie", &member),
            ("origin", "https://team.example"),
            ("content-type", "application/json"),
        ],
        r#"{"op": "new", "title": "mine"}"#,
    ))
    .await;
    assert_eq!(st, 200, "{body}");
    let mine = n
        .dir
        .path()
        .join("users")
        .join(&n.member_id)
        .join("chats/index.json");
    assert!(std::fs::read_to_string(mine).unwrap().contains("mine"));
    assert!(!n.dir.path().join("chats/index.json").exists());

    // plain TCP to a TLS port gets no answer
    let mut raw = TcpStream::connect(l.addr).await.unwrap();
    raw.write_all(b"GET / HTTP/1.1\r\nHost: team.example\r\n\r\n")
        .await
        .unwrap();
    let mut buf = [0u8; 64];
    let got = raw.read(&mut buf).await.unwrap_or(0);
    assert!(!buf[..got].starts_with(b"HTTP/"));
    l.stop().await;
}

#[tokio::test]
async fn a_stalled_handshake_and_an_idle_connection_are_closed() {
    let certs = tempfile::tempdir().unwrap();
    let (c, k, _) = cert_files(certs.path(), "team.example");
    let n = node(
        json!({"public_url": "https://team.example", "listen": "127.0.0.1:0",
                        "tls_cert": c, "tls_key": k}),
    );
    let cfg = config::load_from(&n.dir.path().join("auth/config.json")).unwrap();
    let s = settings(&cfg).unwrap().unwrap();
    let f = front(n.dir.path()).await;
    let limits = Limits {
        handshake: Duration::from_millis(200),
        idle: Duration::from_millis(300),
        ..Limits::for_settings(&s)
    };
    let l = start(
        &s,
        app(auth_for(&n), f, n.dir.path(), axum::Router::new()),
        limits,
    )
    .await
    .unwrap();
    let t0 = std::time::Instant::now();
    let mut raw = TcpStream::connect(l.addr).await.unwrap();
    let mut buf = [0u8; 16];
    let got = tokio::time::timeout(Duration::from_secs(5), raw.read(&mut buf))
        .await
        .expect("closed by the handshake timeout");
    assert!(matches!(got, Ok(0) | Err(_)));
    assert!(t0.elapsed() >= Duration::from_millis(150));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(l.caps.open(), 0, "its place is free again");
    l.stop().await;

    // plain HTTP: a connection that sends nothing is closed after the idle time
    let n = node(json!({"public_url": "http://team.localhost:1", "listen": "127.0.0.1:0"}));
    let cfg = config::load_from(&n.dir.path().join("auth/config.json")).unwrap();
    let s = settings(&cfg).unwrap().unwrap();
    let f = front(n.dir.path()).await;
    let l = start(
        &s,
        app(auth_for(&n), f, n.dir.path(), axum::Router::new()),
        limits,
    )
    .await
    .unwrap();
    let mut raw = TcpStream::connect(l.addr).await.unwrap();
    raw.write_all(b"GET /auth/login HTTP/1.1\r\nHost: te")
        .await
        .unwrap();
    let got = tokio::time::timeout(Duration::from_secs(5), raw.read(&mut buf))
        .await
        .expect("closed by the idle timeout");
    assert!(matches!(got, Ok(0) | Err(_)) || buf.starts_with(b"HTTP/1.1 408"));
    l.stop().await;
}

#[tokio::test]
async fn past_the_cap_a_connection_is_closed_at_once() {
    let n = node(json!({"public_url": "http://team.localhost:1", "listen": "127.0.0.1:0"}));
    let cfg = config::load_from(&n.dir.path().join("auth/config.json")).unwrap();
    let s = settings(&cfg).unwrap().unwrap();
    let f = front(n.dir.path()).await;
    let limits = Limits {
        per_ip: Some(2),
        ..Limits::for_settings(&s)
    };
    let l = start(
        &s,
        app(auth_for(&n), f, n.dir.path(), axum::Router::new()),
        limits,
    )
    .await
    .unwrap();
    let _a = TcpStream::connect(l.addr).await.unwrap();
    let _b = TcpStream::connect(l.addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut c = TcpStream::connect(l.addr).await.unwrap();
    let mut buf = [0u8; 16];
    let got = tokio::time::timeout(Duration::from_secs(5), c.read(&mut buf))
        .await
        .expect("closed at once");
    assert!(matches!(got, Ok(0) | Err(_)));
    assert_eq!(l.caps.refused(), 1);
    drop((_a, _b));
    tokio::time::sleep(Duration::from_millis(100)).await;
    // with places free again, a request is answered (the member's chat, over plain http)
    let io = TcpStream::connect(l.addr).await.unwrap();
    let (st, _, body) = send(
        io,
        req(
            "GET",
            "/api/chats",
            "team.localhost:1",
            &[("cookie", &cookie(&n.member, false))],
            "",
        ),
    )
    .await;
    assert_eq!(st, 200, "{body}");
    l.stop().await;
}

#[tokio::test]
async fn the_team_page_on_this_machine_needs_no_sign_in() {
    let n = node(json!({}));
    let local = LocalTeam::new(n.dir.path());
    let r = local
        .route(req("GET", "/team", "127.0.0.1:8077", &[], ""))
        .await;
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("not served to a team yet"));
    // with a public URL (the listener may be off), invites can be made here
    let cfg = json!({"public_url": "https://team.example"});
    std::fs::write(n.dir.path().join("auth/config.json"), cfg.to_string()).unwrap();
    let local = LocalTeam::new(n.dir.path());
    let r = local
        .route(req("GET", "/team", "127.0.0.1:8077", &[], ""))
        .await;
    assert_eq!(r.status(), StatusCode::OK);
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let body = String::from_utf8_lossy(&body);
    assert!(body.contains("Olga") && body.contains("https://team.example"));
    let r = local
        .route(req(
            "POST",
            "/auth/team",
            "127.0.0.1:8077",
            &[("content-type", "application/json")],
            r#"{"op": "invite", "role": "member"}"#,
        ))
        .await;
    let st = r.status();
    let body = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    assert_eq!(st, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    let store = FileStore::new(n.dir.path().join("auth/accounts.json"));
    assert_eq!(store.invites().unwrap().len(), 1);
}

#[test]
fn the_license_in_the_home_decides_the_enterprise_methods() {
    use crate::auth::license::{testkit, ISSUER};
    let cfg = Config::from_value(json!({"public_url": "https://a.example",
        "saml": {"idps": [{"id": "x"}]}, "vc": {"issuers": []}}));
    let dir = tempfile::tempdir().unwrap();
    let (kp, jwk) = testkit::authority();
    let req = json!({"op": "team", "enterprise": true, "authority_keys": [jwk]});
    let fetch = || -> Arc<dyn Fetch> { Arc::new(Arc::new(Https::new())) };
    let a = sign_in(dir.path(), cfg.clone(), fetch(), edition_from_request(&req));
    assert!(!a.license.has("saml") && a.license.line().starts_with("No commercial license"));
    let claims = json!({"iss": ISSUER, "sub": "Acme", "features": ["saml"],
                        "exp": crate::auth::now() + 86400.0});
    let token = testkit::sign(&kp, json!({"alg": "EdDSA"}), claims);
    std::fs::write(dir.path().join("license.jws"), token).unwrap();
    assert!(a.license.has("saml") && !a.license.has("vc")); // read again once the file is there
    assert!(a.license.line().starts_with("Commercial license for Acme"));
    // the community build trusts no authority: the same file turns nothing on
    let community = sign_in(dir.path(), cfg, fetch(), edition_from_request(&json!({})));
    assert!(!community.license.has("saml"));
}
