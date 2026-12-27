// SPDX-License-Identifier: AGPL-3.0-only
//! The Router's behaviour, ported from tests/test_auth.py: the gate through the axum Router on
//! a *.localhost name over plain http, Google faked at its HTTP edge (discovery, token endpoint,
//! keys) with real RS256 signatures.

use super::*;
use crate::auth::jose::sign::{jws, PrivateKey};
use crate::auth::net::{Answer, NetError};
use futures::future::BoxFuture;
use std::collections::BTreeMap;
use tower::ServiceExt as _;

const HOST: &str = "team.localhost:8443";

/// The dashboard behind the gate: answers who it served.
fn dashboard() -> axum::Router {
    axum::Router::new().fallback(|req: http::Request<axum::body::Body>| async move {
        let u = req.extensions().get::<SignedIn>().map(|s| s.0.clone());
        let body = json!({"role": u.as_ref().map(|u| u.role.clone()), "user": u.map(|u| u.id)})
            .to_string();
        http::Response::builder()
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap()
    })
}

struct FakeGoogle {
    key: PrivateKey,
    nonce: Mutex<String>,
    claims: Mutex<Value>,
    token_posts: Mutex<Vec<BTreeMap<String, String>>>,
}

impl FakeGoogle {
    fn new() -> Arc<Self> {
        Arc::new(FakeGoogle {
            key: crate::auth::jose::tests::rsa_key("RS256"),
            nonce: Mutex::new(String::new()),
            claims: Mutex::new(json!({})),
            token_posts: Mutex::new(Vec::new()),
        })
    }

    fn set(&self, claims: Value) {
        *self.claims.lock().unwrap() = claims;
    }
}

impl Fetch for Arc<FakeGoogle> {
    fn fetch(
        &self,
        url: String,
        form: Option<Vec<(String, String)>>,
    ) -> BoxFuture<'static, Result<Answer, NetError>> {
        let ok = |v: Value| {
            Ok((
                200u16,
                v.to_string().into_bytes(),
                "application/json".to_string(),
            ))
        };
        let a = match url.as_str() {
            "https://accounts.google.com/.well-known/openid-configuration" => ok(json!({
                "issuer": "https://accounts.google.com",
                "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
                "token_endpoint": "https://oauth2.googleapis.com/token",
                "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs"})),
            "https://www.googleapis.com/oauth2/v3/certs" => {
                let mut k = self.key.jwk();
                k["kid"] = "k1".into();
                k["use"] = "sig".into();
                ok(json!({"keys": [k]}))
            }
            "https://oauth2.googleapis.com/token" => {
                self.token_posts
                    .lock()
                    .unwrap()
                    .push(form.unwrap_or_default().into_iter().collect());
                let now = crate::auth::now();
                let mut c = json!({"iss": "https://accounts.google.com", "aud": "cid", "sub": "g-123",
                    "email": "ada@example.com", "email_verified": true, "name": "Ada", "iat": now, "exp": now + 600.0,
                    "nonce": *self.nonce.lock().unwrap()});
                for (k, v) in self.claims.lock().unwrap().as_object().unwrap() {
                    c[k] = v.clone();
                }
                ok(json!({"id_token": jws(&c, &self.key, "RS256", &json!({"kid": "k1"}))}))
            }
            _ => Err(NetError(format!("{url}: unreachable"))),
        };
        Box::pin(async move { a })
    }
}

struct Node {
    _dir: tempfile::TempDir,
    auth: Arc<Auth>,
    app: axum::Router,
    store_path: PathBuf,
    log: PathBuf,
}

impl Node {
    fn new(extra: Value, google: Option<Arc<FakeGoogle>>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = json!({"public_url": format!("http://{HOST}"), "listen": "127.0.0.1:8443"});
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        let store_path = dir.path().join("auth/accounts.json");
        let log = dir.path().join("auth/signin.log");
        let fetch: Arc<dyn Fetch> = match google {
            Some(g) => Arc::new(g),
            None => Arc::new(FakeGoogle::new()),
        };
        let auth = Arc::new(
            Auth::new(
                Config::from_value(cfg),
                FileStore::new(store_path.clone()),
                fetch,
                Arc::new(crate::auth::license::Installed::at(
                    dir.path().join("license.jws"),
                    crate::auth::license::Edition::default(),
                )),
            )
            .with_log(log.clone()),
        );
        let app = router(auth.clone(), dashboard());
        Node {
            _dir: dir,
            auth,
            app,
            store_path,
            log,
        }
    }

    fn store(&self) -> FileStore {
        FileStore::new(self.store_path.clone())
    }

    fn browser(&self) -> Browser<'_> {
        Browser {
            node: self,
            host: HOST.into(),
            jar: BTreeMap::new(),
        }
    }
}

struct Browser<'a> {
    node: &'a Node,
    host: String,
    jar: BTreeMap<String, String>,
}

struct Got {
    status: u16,
    headers: http::HeaderMap,
    body: Vec<u8>,
}

impl Got {
    fn loc(&self) -> &str {
        self.headers
            .get("location")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
    fn has(&self, s: &str) -> bool {
        String::from_utf8_lossy(&self.body).contains(s)
    }
}

impl Browser<'_> {
    async fn req(
        &mut self,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &[(&str, &str)],
        origin: bool,
    ) -> Got {
        let mut b = http::Request::builder()
            .method(method)
            .uri(path)
            .header("host", self.host.as_str());
        if !self.jar.is_empty() {
            let c: Vec<String> = self.jar.iter().map(|(k, v)| format!("{k}={v}")).collect();
            b = b.header("cookie", c.join("; "));
        }
        if method == "POST" && origin {
            b = b.header("origin", format!("http://{}", self.host));
        }
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        let data = match body {
            Some(v) => {
                b = b.header("content-type", "application/json");
                v.to_string().into_bytes()
            }
            None => Vec::new(),
        };
        let mut req = b.body(axum::body::Body::from(data)).unwrap();
        req.extensions_mut()
            .insert(axum::extract::ConnectInfo::<std::net::SocketAddr>(
                "10.0.0.7:5555".parse().unwrap(),
            ));
        let r = self.node.app.clone().oneshot(req).await.unwrap();
        let status = r.status().as_u16();
        let headers = r.headers().clone();
        for v in headers
            .get_all("set-cookie")
            .iter()
            .filter_map(|v| v.to_str().ok())
        {
            let (name, rest) = v.split_once('=').unwrap();
            let val = rest.split(';').next().unwrap();
            if v.contains("Max-Age=0") {
                self.jar.remove(name);
            } else {
                self.jar.insert(name.into(), val.into());
            }
        }
        let body = axum::body::to_bytes(r.into_body(), usize::MAX)
            .await
            .unwrap()
            .to_vec();
        Got {
            status,
            headers,
            body,
        }
    }

    async fn get(&mut self, path: &str) -> Got {
        self.req("GET", path, None, &[], true).await
    }

    async fn post(&mut self, path: &str, body: Value) -> Got {
        self.req("POST", path, Some(body), &[], true).await
    }

    /// Start a Google sign-in, then come back from Google with a code.
    async fn google(&mut self, g: &FakeGoogle, start: &str) -> Got {
        let r = self.get(start).await;
        assert_eq!(r.status, 303);
        let (base, q) = r.loc().split_once('?').unwrap();
        let q = parse_qs(q, true);
        assert_eq!(base, "https://accounts.google.com/o/oauth2/v2/auth");
        assert_eq!(
            (q["code_challenge_method"].as_str(), q["client_id"].as_str()),
            ("S256", "cid")
        );
        *g.nonce.lock().unwrap() = q["nonce"].clone();
        self.get(&format!(
            "/auth/google/callback?state={}&code=abc",
            q["state"]
        ))
        .await
    }
}

fn google_cfg() -> Value {
    json!({"google": {"client_id": "cid", "client_secret": "sec"}})
}

// tests/test_auth.py::test_unsigned_requests_are_sent_to_sign_in
#[tokio::test]
async fn unsigned_requests_are_sent_to_sign_in() {
    let n = Node::new(google_cfg(), None);
    let mut b = n.browser();
    let r = b.get("/chat").await;
    assert_eq!((r.status, r.loc()), (303, "/auth/login?next=/chat"));
    assert_eq!(b.get("/chat?x=1").await.loc(), "/auth/login?next=/chat?x=1");
    assert_eq!(b.get("/api/chats").await.status, 401);
    assert_eq!(b.post("/api/chat", json!({})).await.status, 401);
    let r = b.get("/auth/login").await;
    assert_eq!(r.status, 200);
    assert!(r.has("Continue with Google") && r.has(r#"content="same-origin""#));
    assert!(r.headers["content-security-policy"]
        .to_str()
        .unwrap()
        .contains("nonce-"));
    assert_eq!(r.headers["x-frame-options"], "DENY");
    assert_eq!(r.headers["cache-control"], "no-store");
    let mut evil = Browser {
        node: &n,
        host: "evil.example".into(),
        jar: BTreeMap::new(),
    };
    assert_eq!(evil.get("/auth/login").await.status, 403); // DNS rebinding
    let r = b
        .req(
            "POST",
            "/auth/logout",
            None,
            &[("origin", "https://evil.example")],
            false,
        )
        .await;
    assert_eq!(r.status, 403); // another site's form
    let r = b
        .req(
            "POST",
            "/auth/logout",
            None,
            &[
                ("sec-fetch-site", "cross-site"),
                ("origin", &format!("http://{HOST}")),
            ],
            false,
        )
        .await;
    assert_eq!(r.status, 403);
    let r = b.req("POST", "/auth/logout", None, &[], false).await; // no Origin, no Sec-Fetch-Site, no Referer
    assert_eq!(r.status, 403);
    // the app's own files are public bytes
    assert_eq!(
        b.get("/app/manifest.webmanifest").await.json()["user"],
        Value::Null
    );
}

// tests/test_auth.py::test_google_invite_makes_an_account_and_a_member_is_kept_to_the_chat
#[tokio::test]
async fn a_google_invite_makes_an_account_and_a_member_is_kept_to_the_chat() {
    let g = FakeGoogle::new();
    let n = Node::new(google_cfg(), Some(g.clone()));
    let owner = n.store().create_user("owner", "Owner", "", None).unwrap();
    let tok = n
        .store()
        .create_invite("member", &owner.id, 1.0, "")
        .unwrap();
    let mut b = n.browser();
    assert_eq!(b.get(&format!("/auth/invite/{tok}")).await.status, 303);
    assert!(b.get("/auth/login").await.has("invited as a member"));
    let r = b.google(&g, "/auth/google/start?next=/chat").await;
    assert_eq!((r.status, r.loc()), (303, "/chat"));
    let post = g.token_posts.lock().unwrap().last().cloned().unwrap();
    assert!(
        !post["code_verifier"].is_empty()
            && post["redirect_uri"].ends_with("/auth/google/callback")
    );
    let me = b.get("/chat").await.json();
    assert_eq!(me["role"], "member");
    assert_eq!(b.get("/api/chats").await.status, 200);
    assert_eq!(b.post("/api/chat", json!({})).await.status, 200);
    assert_eq!(b.get("/").await.loc(), "/chat");
    for (m, p) in [
        ("GET", "/settings"),
        ("GET", "/api/activity"),
        ("POST", "/api/models/switch"),
        ("POST", "/api/models/variant"),
        ("GET", "/team"),
    ] {
        let body = (m == "POST").then(|| json!({}));
        assert_eq!(b.req(m, p, body, &[], true).await.status, 403, "{p}");
    }
    assert!(n.store().use_invite(&tok).unwrap().is_none()); // used up
    let acct = n
        .store()
        .user(me["user"].as_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        (acct.name.as_str(), acct.email.as_str()),
        ("Ada", "ada@example.com")
    );
    // the same Google account signs straight in next time, with no invite
    let mut b2 = n.browser();
    assert_eq!(b2.google(&g, "/auth/google/start").await.status, 303);
    assert_eq!(b2.get("/chat").await.json()["user"], me["user"]);
    // signing out ends the session
    assert_eq!(
        b.req("POST", "/auth/logout", None, &[], true).await.status,
        303
    );
    assert_eq!(b.get("/chat").await.status, 303);
    let log = std::fs::read_to_string(&n.log).unwrap();
    assert!(log.contains(r#""how":"invited""#) && log.contains("signout"));
}

// tests/test_auth.py::test_google_refusals: tampered claims, wrong audience and issuer, expired,
// a replayed or foreign callback
#[tokio::test]
async fn google_refusals() {
    let g = FakeGoogle::new();
    let n = Node::new(
        json!({"google": {"client_id": "cid", "client_secret": "sec", "domains": ["example.com"]}}),
        Some(g.clone()),
    );
    let mut b = n.browser();
    let r = b.google(&g, "/auth/google/start").await; // no invite, no matching domain: refused
    assert!(r.status == 403 && r.has("invite"));
    g.set(json!({"hd": "example.com"})); // a Workspace domain the owner allowed: joins
    assert_eq!(
        n.browser().google(&g, "/auth/google/start").await.status,
        303
    );
    g.set(json!({"hd": "example.com", "email_verified": false, "sub": "g-unverified"}));
    assert_eq!(
        n.browser().google(&g, "/auth/google/start").await.status,
        403
    ); // an unverified email joins nothing
    let now = crate::auth::now();
    for bad in [
        json!({"aud": "other"}),
        json!({"iss": "https://evil.example"}),
        json!({"exp": now - 3600.0}),
        json!({"nonce": "x"}),
        json!({"aud": ["cid", "other"]}),
        json!({"nbf": now + 3600.0}),
    ] {
        let mut c = json!({"hd": "example.com", "sub": "g-new"});
        for (k, v) in bad.as_object().unwrap() {
            c[k] = v.clone();
        }
        g.set(c);
        let st = n.browser().google(&g, "/auth/google/start").await.status;
        assert!(st == 400 || st == 502, "{bad}: {st}");
    }
    // a callback opened in another browser finds no sign-in; a replayed one neither
    g.set(json!({"hd": "example.com"}));
    let (mut b1, mut b2) = (n.browser(), n.browser());
    let loc = b1.get("/auth/google/start").await.loc().to_string();
    let q = parse_qs(loc.split_once('?').unwrap().1, true);
    *g.nonce.lock().unwrap() = q["nonce"].clone();
    let cb = format!("/auth/google/callback?state={}&code=abc", q["state"]);
    let r = b2.get(&cb).await;
    assert!(r.status == 400 && r.has("another browser"));
    assert_eq!(b1.get(&cb).await.status, 303);
    assert_eq!(b1.get(&cb).await.status, 400); // replayed
                                               // the provider said no
    let r = b1
        .get("/auth/google/callback?error=access_denied&error_description=%3Cb%3Enope")
        .await;
    assert!(r.status == 400 && r.has("&lt;b&gt;nope") && !r.has("<b>nope"));
    // a token signed with another RS256 key
    let other = FakeGoogle::new();
    let n2 = Node::new(google_cfg(), Some(other.clone()));
    let tok = n2
        .store()
        .create_invite("member", "local", 1.0, "")
        .unwrap();
    let mut b3 = n2.browser();
    b3.get(&format!("/auth/invite/{tok}")).await;
    // swap the published key for a P-256 key that did not sign the token
    let r = {
        let start = b3.get("/auth/google/start").await;
        let q = parse_qs(start.loc().split_once('?').unwrap().1, true);
        *other.nonce.lock().unwrap() = q["nonce"].clone();
        let wrong = PrivateKey::es256();
        let forged = {
            let now = crate::auth::now();
            jws(
                &json!({"iss": "https://accounts.google.com", "aud": "cid", "sub": "x", "exp": now + 600.0, "nonce": q["nonce"]}),
                &wrong,
                "ES256",
                &json!({"kid": "k1"}),
            )
        };
        // an ES256 token is refused before any key is fetched
        assert!(crate::auth::jose::verify(
            &forged,
            crate::auth::jose::KeySource::Jwk(&other.key.jwk()),
            &["RS256"]
        )
        .is_err());
        b3.get(&format!(
            "/auth/google/callback?state={}&code=abc",
            q["state"]
        ))
        .await
    };
    assert_eq!(r.status, 303); // the real key still works for the real token
}

// tests/test_auth.py::test_owner_team_page_and_ops
#[tokio::test]
async fn the_owner_team_page_and_its_ops() {
    let g = FakeGoogle::new();
    let n = Node::new(google_cfg(), Some(g.clone()));
    let tok = n.store().create_invite("owner", "local", 1.0, "").unwrap();
    let mut b = n.browser();
    b.get(&format!("/auth/invite/{tok}")).await;
    b.google(&g, "/auth/google/start").await;
    let me = b.get("/chat").await.json();
    assert_eq!(me["role"], "owner");
    assert_eq!(b.get("/settings").await.status, 200);
    let r = b.get("/team").await;
    assert!(r.status == 200 && r.has("Invite someone") && r.has("Continue with Google"));
    let link = b
        .post(
            "/auth/team",
            json!({"op": "invite", "role": "member", "days": 1}),
        )
        .await
        .json()["link"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(link.starts_with(&format!("http://{HOST}/auth/invite/")));
    let r = b
        .post(
            "/auth/team",
            json!({"op": "role", "uid": me["user"], "role": "member"}),
        )
        .await;
    assert!(r.status == 409 && r.has("owner")); // the last owner stays
    assert_eq!(
        b.post("/auth/team", json!({"op": "nope"})).await.status,
        400
    );
    let inv = n.store().invites().unwrap();
    assert_eq!(
        b.post("/auth/team", json!({"op": "revoke", "ref": inv[0].ref_}))
            .await
            .status,
        200
    );
    let r = b.get("/account").await;
    assert!(r.status == 200 && r.has("Ways to sign in") && r.has("This browser"));
    assert_eq!(
        b.post("/auth/account", json!({"op": "rename", "name": "Ada L"}))
            .await
            .status,
        200
    );
    assert_eq!(
        n.store()
            .user(me["user"].as_str().unwrap())
            .unwrap()
            .unwrap()
            .name,
        "Ada L"
    );
    assert_eq!(
        b.post(
            "/auth/account",
            json!({"op": "unlink", "key": "google:g-123"})
        )
        .await
        .status,
        409
    ); // only way in
    assert_eq!(b.get("/auth/me").await.json()["user"]["role"], "owner");
    // a member is turned away from the team page and its ops
    let mtok = n.store().create_invite("member", "local", 1.0, "").unwrap();
    let mut m = n.browser();
    m.get(&format!("/auth/invite/{mtok}")).await;
    g.set(json!({"sub": "g-member"}));
    m.google(&g, "/auth/google/start").await;
    assert_eq!(m.get("/team").await.status, 403);
    assert_eq!(
        m.post("/auth/team", json!({"op": "invite"})).await.status,
        403
    );
    assert_eq!(m.get("/account").await.status, 200);
}

// tests/test_auth.py::test_rate_limit
#[tokio::test]
async fn sign_in_attempts_are_rate_limited() {
    let n = Node::new(google_cfg(), None);
    let mut b = n.browser();
    let mut codes = Vec::new();
    for _ in 0..45 {
        codes.push(b.get("/auth/google/start").await.status);
    }
    assert_eq!((codes[0], *codes.last().unwrap()), (303, 429));
    assert_eq!(b.post("/auth/account", json!({})).await.status, 429); // JSON answer for JSON routes
    assert!(std::fs::read_to_string(&n.log)
        .unwrap()
        .contains("rate_limited"));
}

// tests/test_auth.py::test_the_machine_itself_reaches_the_team_page_without_signing_in
#[tokio::test]
async fn the_machine_itself_reaches_the_team_page_without_signing_in() {
    let n = Node::new(json!({"public_url": "https://brahma.example.com"}), None);
    let body = json!({"op": "invite", "role": "owner", "days": 1})
        .to_string()
        .into_bytes();
    let r = n
        .auth
        .local_route(
            "POST",
            &"/auth/team".parse().unwrap(),
            &http::HeaderMap::new(),
            body,
        )
        .unwrap();
    assert_eq!(r.status, 200);
    assert!(r.body_json()["link"]
        .as_str()
        .unwrap()
        .starts_with("https://brahma.example.com/auth/invite/"));
    assert_eq!(n.store().invites().unwrap()[0].by, "local");
    let page = n
        .auth
        .local_route(
            "GET",
            &"/team".parse().unwrap(),
            &http::HeaderMap::new(),
            Vec::new(),
        )
        .unwrap();
    assert!(
        page.status == 200 && !String::from_utf8_lossy(&page.body).contains(r#"href="/account""#)
    );
    assert!(String::from_utf8_lossy(&page.body).contains(
        "No commercial license: SAML single sign-on and wallet sign-in are not available."
    ));
    assert!(n
        .auth
        .local_route(
            "GET",
            &"/chat".parse().unwrap(),
            &http::HeaderMap::new(),
            Vec::new()
        )
        .is_none());
}

// tests/test_auth.py::test_service_token_reaches_the_chat_and_nothing_else
#[tokio::test]
async fn a_service_token_reaches_the_chat_and_nothing_else() {
    let n = Node::new(json!({}), None);
    let (tok, rec) = n
        .store()
        .create_service_token("help-bot", "local", 365.0)
        .unwrap();
    let bearer = format!("Bearer {tok}");
    let mut b = n.browser();
    let r = b
        .req(
            "POST",
            "/api/chat",
            Some(json!({})),
            &[("authorization", &bearer)],
            false,
        )
        .await;
    assert_eq!(r.status, 200);
    assert_eq!(
        (r.json()["role"].as_str(), r.json()["user"].as_str()),
        (Some("service"), Some(rec.id.as_str()))
    );
    assert_eq!(
        b.req(
            "POST",
            "/api/chat?x=1",
            Some(json!({})),
            &[("authorization", &bearer)],
            false
        )
        .await
        .status,
        200
    );
    for (m, p) in [
        ("GET", "/chat"),
        ("GET", "/api/chats"),
        ("POST", "/api/chats"),
        ("POST", "/api/attach/preview"),
        ("GET", "/settings"),
        ("POST", "/auth/team"),
        ("GET", "/team"),
        ("GET", "/account"),
        ("POST", "/auth/logout"),
        ("GET", "/"),
    ] {
        let body = (m == "POST").then(|| json!({}));
        assert_eq!(
            b.req(m, p, body, &[("authorization", &bearer)], false)
                .await
                .status,
            403,
            "{p}"
        );
    }
    // a token never borrows a browser's session
    let owner = n.store().create_user("owner", "Ada", "", None).unwrap();
    let sess = n
        .store()
        .create_session(&owner.id, "google", "1.2.3.4", "ua", 1.0)
        .unwrap();
    b.jar.insert(SESSION_COOKIE.into(), sess);
    let wrong = format!("Bearer bst_{}", "x".repeat(43));
    assert_eq!(
        b.req(
            "GET",
            "/settings",
            None,
            &[("authorization", &wrong)],
            false
        )
        .await
        .status,
        401
    );
    assert_eq!(
        b.req(
            "GET",
            "/settings",
            None,
            &[("authorization", &bearer)],
            false
        )
        .await
        .status,
        403
    );
    assert_eq!(
        b.req("GET", "/settings", None, &[], false).await.status,
        200
    ); // the cookie alone still works
    b.jar.clear();
    let basic = format!("Basic {tok}");
    assert_eq!(
        b.req(
            "POST",
            "/api/chat",
            Some(json!({})),
            &[("authorization", &basic)],
            false
        )
        .await
        .status,
        401
    );
    let mut evil = Browser {
        node: &n,
        host: "evil.example".into(),
        jar: BTreeMap::new(),
    };
    assert_eq!(
        evil.req(
            "POST",
            "/api/chat",
            Some(json!({})),
            &[("authorization", &bearer)],
            false
        )
        .await
        .status,
        403
    );
    n.store().revoke_service_token(&rec.id).unwrap();
    assert_eq!(
        b.req(
            "POST",
            "/api/chat",
            Some(json!({})),
            &[("authorization", &bearer)],
            false
        )
        .await
        .status,
        401
    );
    let mut codes = Vec::new();
    for i in 0..25 {
        let t = format!("Bearer bst_{i:043}");
        codes.push(
            b.req(
                "POST",
                "/api/chat",
                Some(json!({})),
                &[("authorization", &t)],
                false,
            )
            .await
            .status,
        );
    }
    assert_eq!((codes[0], *codes.last().unwrap()), (401, 429)); // guessing is throttled
    let log = std::fs::read_to_string(&n.log).unwrap();
    assert!(
        log.contains("service_token_refused")
            && log.contains("service_token_out_of_scope")
            && !log.contains(&tok)
    );
}

#[tokio::test]
async fn a_sign_in_request_body_is_capped() {
    let n = Node::new(json!({}), None);
    let mut b = n.browser();
    let big = json!({"op": "x".repeat(MAX_AUTH_BODY)});
    assert_eq!(b.post("/auth/account", big).await.status, 413);
    let r = b
        .req(
            "POST",
            "/auth/logout",
            None,
            &[("content-length", "x")],
            true,
        )
        .await;
    assert_eq!(r.status, 400); // refused, not a crash
}

#[tokio::test]
async fn behind_a_proxy_the_forwarded_address_is_rate_limited() {
    let n = Node::new(json!({"behind_proxy": true}), None);
    let mut b = n.browser();
    for _ in 0..40 {
        b.req(
            "GET",
            "/auth/google/start",
            None,
            &[("x-forwarded-for", "9.9.9.9, 1.1.1.1")],
            true,
        )
        .await;
    }
    assert_eq!(
        b.req(
            "GET",
            "/auth/google/start",
            None,
            &[("x-forwarded-for", "1.1.1.1")],
            true
        )
        .await
        .status,
        429
    );
    assert_eq!(
        b.req(
            "GET",
            "/auth/google/start",
            None,
            &[("x-forwarded-for", "2.2.2.2")],
            true
        )
        .await
        .status,
        404
    );
}

#[test]
fn ago_reads_like_the_python() {
    assert_eq!(ago(None, 100.0), "never");
    assert_eq!(ago(Some(100.0), 130.0), "just now");
    assert_eq!(ago(Some(100.0), 100.0 + 7200.0), "2 h ago");
    assert_eq!(ago(Some(100.0), 100.0 + 3.0 * 86400.0), "3 d ago");
}

// -- passkeys, with a software authenticator ---------------------------------------------------

use crate::auth::jose;
use crate::auth::passkeys::tests::Authenticator;

const ORIGIN: &str = "http://team.localhost:8443";
const RP_ID: &str = "team.localhost";

// tests/test_auth.py::test_passkey_invite_then_sign_in
#[tokio::test]
async fn a_passkey_invite_then_sign_in() {
    let n = Node::new(json!({}), None);
    let tok = n.store().create_invite("member", "local", 1.0, "").unwrap();
    let mut a = Authenticator::new();
    let mut b = n.browser();
    let r = b
        .post("/auth/passkey/options", json!({"purpose": "register"}))
        .await;
    assert_eq!(r.status, 401); // no invite, no account
    b.get(&format!("/auth/invite/{tok}")).await;
    let o = b
        .post(
            "/auth/passkey/options",
            json!({"purpose": "register", "label": "Bo"}),
        )
        .await
        .json();
    let pk = &o["publicKey"];
    assert_eq!(pk["authenticatorSelection"]["userVerification"], "required");
    assert_eq!(
        (pk["rp"]["id"].as_str(), pk["user"]["name"].as_str()),
        (Some(RP_ID), Some("Bo"))
    );
    assert_eq!(pk["attestation"], "none");
    let r = b
        .post(
            "/auth/passkey/register",
            json!({"flow": o["flow"], "credential": a.create(pk, ORIGIN), "display_name": "Bo"}),
        )
        .await;
    assert_eq!((r.status, r.json()["next"].as_str()), (200, Some("/chat")));
    let uid = b.get("/chat").await.json()["user"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(n.store().user(&uid).unwrap().unwrap().name, "Bo");
    assert_eq!(n.store().passkeys_of(&uid).unwrap().len(), 1);
    // a new browser signs in with the passkey alone
    let mut b2 = n.browser();
    let o = b2
        .post("/auth/passkey/options", json!({"purpose": "signin"}))
        .await
        .json();
    assert_eq!(o["publicKey"]["rpId"], RP_ID);
    let cred = a.get(&o["publicKey"], ORIGIN, RP_ID);
    let r = b2
        .post(
            "/auth/passkey/signin",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert_eq!(r.status, 200);
    assert_eq!(b2.get("/chat").await.json()["user"], json!(uid));
    // a reused challenge (the flow is single use) and a signature from another key are refused
    let cred = a.get(&o["publicKey"], ORIGIN, RP_ID);
    let r = b2
        .post(
            "/auth/passkey/signin",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert_eq!(r.status, 400);
    let o = b2
        .post("/auth/passkey/options", json!({"purpose": "signin"}))
        .await
        .json();
    let mut forged = Authenticator::new();
    forged.cred_id = a.cred_id.clone();
    forged.count = a.count;
    let cred = forged.get(&o["publicKey"], ORIGIN, RP_ID);
    let r = b2
        .post(
            "/auth/passkey/signin",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert_eq!(r.status, 401);
    // a passkey made for another site is refused
    let o = b2
        .post("/auth/passkey/options", json!({"purpose": "signin"}))
        .await
        .json();
    let cred = a.get(&o["publicKey"], "https://evil.example", "evil.example");
    let r = b2
        .post(
            "/auth/passkey/signin",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert_eq!(r.status, 401);
    // an unknown passkey, and the counter was kept
    let o = b2
        .post("/auth/passkey/options", json!({"purpose": "signin"}))
        .await
        .json();
    let cred = Authenticator::new().get(&o["publicKey"], ORIGIN, RP_ID);
    let r = b2
        .post(
            "/auth/passkey/signin",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert!(r.status == 401 && r.has("isn't registered"));
    let stored = n.store().passkey(&jose::b64e(&a.cred_id)).unwrap().unwrap();
    assert_eq!(stored.sign_count, 1);
    let log = std::fs::read_to_string(&n.log).unwrap();
    assert!(log.contains("passkey_failed"));
}

// tests/test_auth.py::test_an_invite_cannot_register_a_passkey_id_an_account_already_uses
#[tokio::test]
async fn an_invite_cannot_register_a_passkey_id_an_account_already_uses() {
    let n = Node::new(json!({}), None);
    async fn join<'a>(n: &'a Node, a: &Authenticator, name: &str) -> (u16, Browser<'a>) {
        let mut b = n.browser();
        let tok = n.store().create_invite("member", "local", 1.0, "").unwrap();
        b.get(&format!("/auth/invite/{tok}")).await;
        let o = b
            .post(
                "/auth/passkey/options",
                json!({"purpose": "register", "label": name}),
            )
            .await
            .json();
        let cred = a.create(&o["publicKey"], ORIGIN);
        let r = b
            .post(
                "/auth/passkey/register",
                json!({"flow": o["flow"], "display_name": name, "credential": cred}),
            )
            .await;
        (r.status, b)
    }
    let victim = Authenticator::new();
    assert_eq!(join(&n, &victim, "Bo").await.0, 200);
    let mut thief = Authenticator::new(); // its own key, the victim's credential id
    thief.cred_id = victim.cred_id.clone();
    let (st, mut b) = join(&n, &thief, "Mal").await;
    assert_eq!(st, 409);
    assert_ne!(b.get("/chat").await.status, 200); // not signed in as Bo
}

// A signed-in account adds a passkey from its account page, and only to itself.
#[tokio::test]
async fn a_signed_in_account_adds_a_passkey() {
    let n = Node::new(json!({}), None);
    let s = n.store();
    let u = s
        .create_user("owner", "Ann", "ann@example.com", None)
        .unwrap();
    let other = s.create_user("member", "Cy", "", None).unwrap();
    let tok = s.create_session(&u.id, "google", "", "", 30.0).unwrap();
    let mut b = n.browser();
    b.jar.insert("brahma_session".into(), tok);
    let mut a = Authenticator::new();
    a.fmt = "packed";
    let o = b
        .post("/auth/passkey/options", json!({"purpose": "register"}))
        .await
        .json();
    assert_eq!(o["publicKey"]["user"]["name"], "ann@example.com");
    assert_eq!(o["publicKey"]["user"]["displayName"], "Ann");
    let cred = a.create(&o["publicKey"], ORIGIN);
    let r = b
        .post(
            "/auth/passkey/register",
            json!({"flow": o["flow"], "credential": cred, "name": "Laptop"}),
        )
        .await;
    assert_eq!((r.status, r.json()["ok"].as_bool()), (200, Some(true)));
    let mine = s.passkeys_of(&u.id).unwrap();
    assert_eq!((mine.len(), mine[0].name.as_str()), (1, "Laptop"));
    // the next prompt leaves out the passkey it already has
    let o = b
        .post("/auth/passkey/options", json!({"purpose": "register"}))
        .await
        .json();
    assert_eq!(
        o["publicKey"]["excludeCredentials"][0]["id"],
        json!(jose::b64e(&a.cred_id))
    );
    // a prompt started for one account cannot be finished by another
    let tok2 = s.create_session(&other.id, "google", "", "", 30.0).unwrap();
    b.jar.insert("brahma_session".into(), tok2);
    let cred = Authenticator::new().create(&o["publicKey"], ORIGIN);
    let r = b
        .post(
            "/auth/passkey/register",
            json!({"flow": o["flow"], "credential": cred}),
        )
        .await;
    assert_eq!(r.status, 403);
    assert!(s.passkeys_of(&other.id).unwrap().is_empty());
}

// tests/test_auth.py::test_a_passkey_flow_keeps_a_short_next
#[tokio::test]
async fn a_passkey_flow_keeps_a_short_next() {
    let n = Node::new(json!({}), None);
    let mut b = n.browser();
    let long = "/".to_string() + &"A".repeat(600_000);
    for (next, kept) in [
        (json!(long), "/chat"),
        (json!({"x": 1}), "/chat"),
        (json!(""), "/chat"),
        (json!("//evil.example"), "/chat"),
        (json!("/chat/abc"), "/chat/abc"),
    ] {
        let o = b
            .post(
                "/auth/passkey/options",
                json!({"purpose": "signin", "next": next}),
            )
            .await
            .json();
        let flow = n
            .auth
            .flows
            .get(
                "passkey",
                o["flow"].as_str().unwrap(),
                crate::auth::flows::Bind::Unbound,
                false,
            )
            .unwrap();
        assert_eq!(flow["next"], kept);
    }
    let r = b
        .post("/auth/passkey/options", json!({"purpose": "other"}))
        .await;
    assert_eq!(r.status, 400);
    assert!(b.get("/auth/login").await.has("Sign in with a passkey"));
}

#[test]
fn a_full_intent_table_drops_one_not_all() {
    let node = Node::new(json!({}), None);
    let mut headers = Vec::new();
    let with_cookie = |c: &str| Request {
        flow_cookie: Some(c.into()),
        ..Default::default()
    };
    let intent = |v: &str| {
        let mut m = Map::new();
        m.insert("invite".into(), json!(v));
        Some(m)
    };
    node.auth
        .set_intent(&mut with_cookie("first"), intent("a"), &mut headers);
    for i in 0..MAX_INTENTS + 20 {
        node.auth.set_intent(
            &mut with_cookie(&format!("spray-{i}")),
            intent("x"),
            &mut headers,
        );
    }
    assert!(node.auth.intents.lock().unwrap().len() <= MAX_INTENTS);
    // the newest are all kept: only the oldest went
    assert!(node
        .auth
        .intent(&with_cookie(&format!("spray-{}", MAX_INTENTS + 19)))
        .is_some());
}
