// SPDX-License-Identifier: AGPL-3.0-only
//! Signing in, against a local service: an MCP server that takes only its own tokens, and the
//! server that gives them. It shares nothing with the SDK the client uses.

use super::super::catalog::Catalog;
use super::super::store::Store;
use super::super::tests::fakemcp;
use super::super::{Connectors, Limits};
use super::*;
use axum::extract::{RawQuery, State};
use axum::response::{IntoResponse as _, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use serde_json::{json, Map, Value};
use sha2::Digest as _;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

type Pairs = HashMap<String, String>;

/// A query, or a form.
fn pairs(s: &str) -> Pairs {
    let u: Url = format!("http://x/?{s}").parse().unwrap();
    u.query_pairs().into_owned().collect()
}

fn json(status: u16, v: &Value) -> Response {
    crate::jsonapi::reply(status, v)
}

struct Service {
    url: String,
    mcp: String,
    /// seconds an access token lasts
    lasts: u64,
    /// give its clients a secret, and want it back
    secret: bool,
    seen: Mutex<Seen>,
}

#[derive(Default)]
struct Seen {
    registered: Vec<Value>,
    asked: Pairs,
    tokens: Vec<Pairs>,
    /// the tokens it takes now
    access: String,
    refresh: String,
    n: u32,
}

type S = State<Arc<Service>>;

async fn register(State(s): S, body: String) -> Response {
    let v: Value = serde_json::from_str(&body).unwrap();
    let mut seen = s.seen.lock().unwrap();
    seen.registered.push(v.clone());
    let mut out = v;
    out["client_id"] = format!("client-{}", seen.registered.len()).into();
    if s.secret {
        out["client_secret"] = "shh".into();
    }
    json(201, &out)
}

/// The service's page, where the person says yes at once.
async fn authorize(State(s): S, RawQuery(q): RawQuery) -> Response {
    let q = pairs(&q.unwrap());
    let to = format!(
        "{}?code=the-code&state={}",
        q["redirect_uri"],
        q["state"].replace('+', "%2B")
    );
    s.seen.lock().unwrap().asked = q;
    axum::response::Redirect::to(&to).into_response()
}

async fn token(State(s): S, head: http::HeaderMap, body: String) -> Response {
    let f = pairs(&body);
    let mut seen = s.seen.lock().unwrap();
    seen.tokens.push(f.clone());
    let no = |e: &str| json(400, &json!({ "error": e }));
    if s.secret {
        let basic = base64::engine::general_purpose::STANDARD
            .encode(format!("client-{}:shh", seen.registered.len()));
        if head.get("authorization").and_then(|v| v.to_str().ok())
            != Some(&format!("Basic {basic}"))
        {
            return no("invalid_client");
        }
    }
    match f["grant_type"].as_str() {
        "authorization_code" => {
            let sum = sha2::Sha256::digest(f["code_verifier"].as_bytes());
            let sum = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(sum);
            if f["code"] != "the-code" || seen.asked["code_challenge"] != sum {
                return no("invalid_grant");
            }
        }
        _ if f["refresh_token"] == seen.refresh => {}
        _ => return no("invalid_grant"),
    }
    seen.n += 1;
    seen.access = format!("access-{}", seen.n);
    seen.refresh = format!("refresh-{}", seen.n);
    json(
        200,
        &json!({"access_token": seen.access, "refresh_token": seen.refresh,
                "token_type": "Bearer", "expires_in": s.lasts}),
    )
}

async fn mcp(State(s): S, head: http::HeaderMap, body: String) -> Response {
    let want = format!("Bearer {}", s.seen.lock().unwrap().access);
    if head.get("authorization").and_then(|v| v.to_str().ok()) != Some(&want) {
        let where_ = format!(
            "Bearer resource_metadata=\"{}/.well-known/oauth-protected-resource\"",
            s.url
        );
        return (
            http::StatusCode::UNAUTHORIZED,
            [("www-authenticate", where_)],
        )
            .into_response();
    }
    let r = plain().post(format!("{}/mcp", s.mcp)).body(body).send();
    let r = r.await.unwrap();
    (
        http::StatusCode::from_u16(r.status().as_u16()).unwrap(),
        [("content-type", "application/json")],
        r.text().await.unwrap(),
    )
        .into_response()
}

fn plain() -> reqwest::Client {
    reqwest::Client::builder()
        .no_proxy()
        .tls_backend_preconfigured(crate::auth::net::client_config().unwrap())
        .build()
        .unwrap()
}

async fn serve(lasts: u64, secret: bool) -> Arc<Service> {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let s = Arc::new(Service {
        url: format!("http://{}", l.local_addr().unwrap()),
        mcp: fakemcp::serve().await.0,
        lasts,
        secret,
        seen: Mutex::default(),
    });
    let resource = json!({"resource": format!("{}/mcp", s.url),
        "authorization_servers": [s.url], "scopes_supported": ["notes"]});
    let methods = if secret {
        "client_secret_basic"
    } else {
        "none"
    };
    let server = json!({"issuer": s.url,
        "authorization_endpoint": format!("{}/authorize", s.url),
        "token_endpoint": format!("{}/token", s.url),
        "registration_endpoint": format!("{}/register", s.url),
        "scopes_supported": ["notes", "admin", "offline_access"],
        "response_types_supported": ["code"], "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": [methods]});
    let app = axum::Router::new()
        .route(
            "/.well-known/oauth-protected-resource",
            get(|| async move { json(200, &resource) }),
        )
        .route(
            "/.well-known/oauth-authorization-server",
            get(|| async move { json(200, &server) }),
        )
        .route("/register", post(register))
        .route("/authorize", get(authorize))
        .route("/token", post(token))
        .route("/mcp", post(mcp))
        .with_state(s.clone());
    tokio::spawn(async move { axum::serve(l, app).await });
    s
}

fn connectors(dir: &Path, s: &Service) -> Arc<Connectors> {
    let mut e = fakemcp::entry("notes");
    e["endpoint"] = json!({"url": format!("{}/mcp", s.url), "sign_in": {}});
    e["config"] = json!([]);
    let p = dir.join("extra.json");
    std::fs::write(&p, json!({"connectors": [e]}).to_string()).unwrap();
    let catalog = Catalog::load(Some(&p)).unwrap();
    let c = Connectors::new(dir, catalog, false, Limits::default());
    c.install("notes", &Map::new(), &Map::new()).unwrap();
    Arc::new(c)
}

fn row(c: &Connectors) -> Value {
    let rows = c.installed();
    let mut rows = rows.as_array().unwrap().iter();
    rows.find(|r| r["id"] == "notes").unwrap().clone()
}

async fn until(c: &Connectors, state: &str) {
    for _ in 0..200 {
        if row(c)["sign_in"] == *state {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("never {state}: {}", row(c));
}

/// The person's browser: opens the page, follows it back, and reads what it is left on.
async fn browse(url: &str) -> String {
    let r = plain().get(url).send().await.unwrap();
    r.text().await.unwrap()
}

async fn sign_in(c: &Arc<Connectors>) -> String {
    let v = c.sign_in("notes").await.unwrap();
    assert_eq!(row(c)["sign_in"], "waiting");
    let page = browse(v["url"].as_str().unwrap()).await;
    until(c, "done").await;
    page
}

#[tokio::test]
async fn a_service_signed_in_to() {
    let dir = tempfile::tempdir().unwrap();
    let s = serve(3600, false).await;
    let c = connectors(dir.path(), &s);
    assert_eq!(row(&c)["sign_in"], "needed");
    let e = c.tools("notes").await.unwrap_err().to_string();
    assert!(e.contains(SIGN_IN), "{e}");

    let page = sign_in(&c).await;
    assert!(page.contains("signed in to Fake notes"), "{page}");
    // the page is whole, and its policy lets nothing run or load
    assert!(!page.contains("__") && !page.contains("<script") && !page.contains("url(h"));
    assert!(page.contains("aria-label=\"Brahma\""), "{page}");
    assert_eq!(row(&c)["error"], Value::Null);
    assert_eq!(c.tools("notes").await.unwrap().len(), 2);
    {
        let seen = s.seen.lock().unwrap();
        // what the server says it needs, never all it could give
        assert_eq!(seen.asked["scope"], "notes offline_access");
        assert_eq!(seen.asked["resource"], format!("{}/mcp", s.url));
        assert_eq!(seen.asked["code_challenge_method"], "S256");
        assert_eq!(seen.registered[0]["client_name"], "Brahma");
    }
    // nothing the API or the disk shows holds a token
    let shown = c.installed().to_string();
    let store = Store::new(dir.path(), false);
    let raw = std::fs::read(dir.path().join("connectors/notes/sign-in")).unwrap();
    let raw = String::from_utf8_lossy(&raw);
    assert!(!shown.contains("access-1") && !raw.contains("access-1"));
    let plain = String::from_utf8(store.sign_in("notes").unwrap()).unwrap();
    assert!(plain.contains("access-1"));

    // the node after a restart
    let c = connectors_again(dir.path());
    assert_eq!(c.tools("notes").await.unwrap().len(), 2);
    assert_eq!(s.seen.lock().unwrap().registered.len(), 1);

    assert!(c.remove("notes").await.unwrap());
    assert!(!dir.path().join("connectors/notes/sign-in").exists());
    let secrets = std::fs::read_to_string(dir.path().join("connector-secrets.json")).unwrap();
    assert!(!secrets.contains("notes"), "{secrets}");
}

fn connectors_again(dir: &Path) -> Arc<Connectors> {
    let catalog = Catalog::load(Some(&dir.join("extra.json"))).unwrap();
    Arc::new(Connectors::new(dir, catalog, false, Limits::default()))
}

#[tokio::test]
async fn a_token_that_runs_out_and_a_client_secret() {
    let dir = tempfile::tempdir().unwrap();
    let s = serve(1, true).await;
    let c = connectors(dir.path(), &s);
    sign_in(&c).await;
    tokio::time::sleep(Duration::from_millis(1100)).await;
    let c = connectors_again(dir.path());
    assert_eq!(c.tools("notes").await.unwrap().len(), 2);
    let kinds: Vec<String> = {
        let seen = s.seen.lock().unwrap();
        seen.tokens
            .iter()
            .map(|t| t["grant_type"].clone())
            .collect()
    };
    assert_eq!(kinds[..2], ["authorization_code", "refresh_token"]);

    // the service takes the sign-in back: said in words, and offered again
    {
        let mut seen = s.seen.lock().unwrap();
        (seen.access, seen.refresh) = ("gone".into(), "gone".into());
    }
    let e = c.tools("notes").await.unwrap_err().to_string();
    assert!(e.contains(SIGN_IN), "{e}");
    assert_eq!(row(&c)["sign_in"], "needed");
    sign_in(&c).await;
    assert_eq!(c.tools("notes").await.unwrap().len(), 2);
}

#[tokio::test]
async fn an_answer_that_is_not_ours() {
    let dir = tempfile::tempdir().unwrap();
    let s = serve(3600, false).await;
    let c = connectors(dir.path(), &s);
    let v = c.sign_in("notes").await.unwrap();
    let page: Url = v["url"].as_str().unwrap().parse().unwrap();
    let q: Pairs = page.query_pairs().into_owned().collect();
    let back = &q["redirect_uri"];
    assert!(back.starts_with("http://127.0.0.1:"));
    let left = browse(&format!("{back}?code=theirs&state=wrong")).await;
    assert!(left.contains("not the sign-in"), "{left}");
    assert_eq!(row(&c)["sign_in"], "waiting");
    // the real one, declined; what the service says is shown as text
    let left = browse(&format!(
        "{back}?error=server_error&error_description=%3Cscript%3E&state={}",
        q["state"]
    ))
    .await;
    assert!(
        left.contains("&lt;script&gt;") && !left.contains("<script"),
        "{left}"
    );
    until(&c, "needed").await;
    assert_eq!(row(&c)["error"], "<script>");
    assert!(s.seen.lock().unwrap().tokens.is_empty());
    // asked for again: the first page's answer is no longer taken
    c.sign_in("notes").await.unwrap();
    let first = c.sign_in("notes").await.unwrap();
    assert!(first["url"].is_string());
    assert!(plain().get(back).send().await.is_err());
    assert!(c.remove("notes").await.unwrap());
}

#[tokio::test]
async fn addresses_inside_are_not_contacted() {
    let out: Url = "https://mcp.example.com/mcp".parse().unwrap();
    let http = Http::new(&out).unwrap();
    for u in [
        "http://127.0.0.1:1/x",
        "http://192.168.1.1/x",
        "http://169.254.169.254/x",
    ] {
        let e = http.policy.allows_url(&u.parse().unwrap());
        assert!(!e, "{u}");
    }
    let name = "localhost".parse::<Name>().unwrap();
    assert!(Public(http.policy).resolve(name).await.is_err());
}

#[test]
fn only_a_web_page_is_opened_to_sign_in() {
    let ok = |u: &str| opens(&u.parse().unwrap());
    assert!(ok("https://service.example/authorize"));
    assert!(ok("http://127.0.0.1:4000/authorize"));
    for u in [
        "http://service.example/authorize",
        "javascript:alert(1)",
        "javascript://127.0.0.1/%0aalert(1)",
        "data:text/html,x",
        "file:///etc/passwd",
    ] {
        assert!(!ok(u), "{u}");
    }
}
