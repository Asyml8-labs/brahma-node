// SPDX-License-Identifier: AGPL-3.0-only
//! The node's 127.0.0.1 dashboard port (phase 5a of the Rust node runtime).
//!
//! brahma-expertd owns the dashboard port, as it owns the gRPC ports. Everything a request has
//! to pass before a page or an API sees it happens here:
//!
//! - every response carries the dashboard's headers: no framing, and a CSP that keeps an
//!   injected script from sending anything off this machine;
//! - `same_machine`: a loopback Host on every request (a DNS-rebinding page's Host is its own
//!   domain), and no other origin on a POST or an /api/ route;
//! - the launch key (auth/local.rs): the owner's CLI by header, the owner's browser by the
//!   cookie that `brahma open`'s one-time link (/auth/local) sets; the desktop app's challenge
//!   (/api/local/challenge);
//! - the app's manifest and icons, which browsers fetch without cookies, need no key.
//!
//! What passed is served here when it is one of the routes moved from Python:
//!
//! - the pages (pages.rs: the chat, the owner pages, the activation screen and the globe's
//!   files). For each page the front asks the Python dashboard for what only the node knows
//!   (`GET /api/pagefacts`: the activation gate, the capabilities, the source offer, the signed-in
//!   account's role), and the page view is counted there;
//! - the saved chats (chats.rs);
//! - the chat itself, `POST /api/chat` (chatapi/page.rs `chat_routes`, on the node's token loop;
//!   a front started without `--chats` serves none). The Python dashboard keeps the live activity view (/api/activity): while anyone listens there (control
//!   op `dashboard_listening`), the Rust chat's events go to it over the bridge
//!   (`front_activity`), in order ([`BridgeLive`]);
//! - the voice routes, `/api/senses/...` but the camera's (senses/web.rs), on this port only;
//! - OpenAI's `/v1/models` and `/v1/chat/completions`, and `/api/show` (chatapi/compat.rs
//!   `local_routes`), for the chat's agents (agents/), which send the launch key;
//! - what a chat's attached file holds, `POST /api/attach/preview` (chatapi/page.rs
//!   `attach_routes`), and the files of a draft that is read ahead (`POST /api/read_ahead`, which
//!   goes on to Python with their text);
//! - the team page, `/team` and `/auth/team`, answered by `Auth::local_route` with the person at
//!   the machine as an owner (teamfront.rs `LocalTeam`).
//!
//! The rest goes to the Python dashboard (brahma/dashboard.py) on its loopback port, with the
//! bridge token (bridge.rs) that it requires of every request: no other process can reach it.
//! The team listener (teamfront.rs) serves the same pages ([`rest`]) and proxies to the same
//! Python dashboard, adding the signed-in account ([`USER_HEADER`]).
//! Responses stream back as they come (the chat's and the activity feed's event streams). The
//! routes move here from Python, and the proxy shrinks, with the rest of phase 5a.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::Duration;

use axum::body::Body;
use http::{header, HeaderMap, HeaderValue, Method, Request, Response, StatusCode};
use http_body_util::BodyExt;
use hyper_util::rt::TokioIo;
use serde_json::json;
use tokio::net::{TcpListener, TcpStream};

use crate::auth::local::{self, LocalKey};
use crate::auth::methods::{parse_qs, safe_next};
use crate::bridge::BRIDGE_HEADER;
use crate::chatapi::{ChatPage, DefaultPrep, LiveView};
use crate::inuse::InUse;
use crate::pages;

/// The pages are inline HTML and JS; the audio worklet loads from a blob: URL (pages/chat.html).
pub const CSP: &str = "default-src 'self'; script-src 'self' 'unsafe-inline' blob:; style-src 'self' 'unsafe-inline'; \
img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; \
font-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

const LOOPBACK: [&str; 3] = ["127.0.0.1", "localhost", "::1"];

/// Pages a browser opens by address: without the launch cookie they get a page that says how to
/// open the dashboard. Everything else (the API, scripts, data files) gets a JSON 401.
const PAGE_PATHS: [&str; 10] = [
    "/chat",
    "/viz",
    "/graph",
    "/explore",
    "/network",
    "/operator",
    "/connectors",
    "/marketplace",
    "/settings",
    "/activate",
];

/// The Python dashboard's answer to the front alone: a page's facts (pages.rs).
pub const PAGE_FACTS: &str = "/api/pagefacts";

/// The composer's draft: its attached files are read here, the rest is Python's.
const READ_AHEAD: &str = "/api/read_ahead";

/// The signed-in account a team listener's request is for (teamfront.rs), as JSON
/// (`auth::web::public_user`, ASCII). Only the fronts set it: it is removed from every request
/// that comes in, so the Python dashboard can trust it as it trusts the bridge token beside it.
pub const USER_HEADER: &str = "brahma-user";

const NOT_HERE: &str = "the dashboard answers only its own pages on this machine";

/// The netloc of a URL (`urllib.parse.urlparse(u).netloc`): between `//` and the path.
fn netloc(url: &str) -> &str {
    let Some(i) = url.find("//") else {
        return "";
    };
    // urlparse only reads a netloc after a scheme, or at the start
    let scheme = &url[..i];
    if !(scheme.is_empty()
        || scheme.ends_with(':')
            && scheme[..scheme.len() - 1]
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)))
    {
        return "";
    }
    let rest = &url[i + 2..];
    &rest[..rest.find(['/', '?', '#']).unwrap_or(rest.len())]
}

/// The host of a netloc, lowercased, without user info, port or IPv6 brackets.
fn hostname(netloc: &str) -> Option<String> {
    let h = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let h = if let Some(r) = h.strip_prefix('[') {
        &r[..r.find(']')?]
    } else {
        h.split(':').next().unwrap_or("")
    };
    (!h.is_empty()).then(|| h.to_ascii_lowercase())
}

fn loopback(netloc: &str) -> bool {
    hostname(netloc).is_some_and(|h| LOOPBACK.contains(&h.as_str()))
}

fn header<'a>(h: &'a HeaderMap, name: &str) -> Option<&'a str> {
    h.get(name).and_then(|v| v.to_str().ok())
}

/// The dashboard listens on 127.0.0.1, but a web page on another site can still reach it
/// through the user's browser. Every request must name a loopback Host, and a POST, or a GET of
/// an /api/ route (some start processes: a connector's server, the senses host), must not come
/// from another origin: a present Origin is the dashboard's own, and Sec-Fetch-Site, when the
/// browser sends it, is not cross-site or same-site. A plain GET of a page may (a link from
/// elsewhere). Programs without a browser (the CLI, tests) send neither header.
pub fn same_machine(h: &HeaderMap, post: bool, path: &str) -> bool {
    let host = header(h, "host").unwrap_or("");
    if !loopback(host) {
        return false;
    }
    if post || path.starts_with("/api/") {
        if let Some(origin) = h.get(header::ORIGIN) {
            let o = origin.to_str().unwrap_or("");
            let n = netloc(o);
            if !loopback(n) || n != host {
                return false;
            }
        }
        let site = header(h, "sec-fetch-site")
            .unwrap_or("")
            .to_ascii_lowercase();
        if site == "cross-site" || site == "same-site" {
            return false;
        }
        // browsers without Sec-Fetch-* still send it
        if let Some(r) = header(h, "referer").filter(|r| !r.is_empty()) {
            if netloc(r) != host {
                return false;
            }
        }
    }
    true
}

/// One dashboard port: its launch key and where the Python dashboard listens.
pub struct Front {
    pub key: LocalKey,
    /// where the Python dashboard listens: it moves when the node restarts its Python side
    python: RwLock<SocketAddr>,
    token: HeaderValue,
    /// puts a draft's attached files into it before the node reads it ahead (None: no chat here)
    drafts: std::sync::OnceLock<Arc<DefaultPrep>>,
    /// pages already gzipped, by their ETag ([`Front::packed`])
    gzipped: std::sync::Mutex<Vec<(String, bytes::Bytes)>>,
    /// when someone last used this node through a front
    pub in_use: InUse,
}

fn reply(status: StatusCode, ctype: &str, body: impl Into<Body>) -> Response<Body> {
    let mut r = Response::new(body.into());
    *r.status_mut() = status;
    r.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_str(ctype).unwrap());
    r
}

/// Pages smaller than this go as they are: gzip would save less than its header costs.
const GZIP_FROM: usize = 1024;
/// How many gzipped pages a front keeps (a page per account and theme at most).
const GZIP_KEPT: usize = 16;

/// Whether the request's Accept-Encoding takes gzip (and does not refuse it with q=0).
fn takes_gzip(asked: &HeaderMap) -> bool {
    asked
        .get_all(header::ACCEPT_ENCODING)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|c| {
            let mut parts = c.split(';').map(str::trim);
            let name = parts.next().unwrap_or("");
            let q = parts
                .find_map(|p| p.strip_prefix("q="))
                .and_then(|q| q.parse::<f32>().ok())
                .unwrap_or(1.0);
            (name.eq_ignore_ascii_case("gzip") || name == "*") && q > 0.0
        })
}

fn json_reply(status: StatusCode, v: serde_json::Value) -> Response<Body> {
    reply(status, "application/json", v.to_string())
}

/// A refusal that also ends the connection (Python's `close_connection`).
fn refuse(mut r: Response<Body>) -> Response<Body> {
    r.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    r
}

/// Read and drop the body of a request that is answered from its headers alone, up to 64 KB and for
/// at most a second. Closing the connection with it unread resets it, and the caller (on Windows
/// above all) can get a connection error in place of the refusal.
async fn drain(mut body: Body) {
    let read = async {
        let mut left = 64 * 1024usize;
        while let Some(Ok(frame)) = body.frame().await {
            left = left.saturating_sub(frame.data_ref().map_or(0, |d| d.len()));
            if left == 0 {
                break;
            }
        }
    };
    let _ = tokio::time::timeout(Duration::from_secs(1), read).await;
}

/// What the gate decided about a request.
enum Gate {
    /// answered here (refused, or the challenge and the one-time link)
    Answer(Response<Body>),
    /// the owner's request: to the routes served here, then Python
    Pass,
}

fn harden(mut r: Response<Body>) -> Response<Body> {
    let h = r.headers_mut();
    // No framing (a page on another site could frame /settings and steer one click onto the
    // camera toggle), and a CSP that keeps an injected script from sending anything off this
    // machine (connect, images, forms stay on this origin).
    h.insert("content-security-policy", HeaderValue::from_static(CSP));
    h.insert("x-frame-options", HeaderValue::from_static("DENY"));
    h.insert(
        "x-content-type-options",
        HeaderValue::from_static("nosniff"),
    );
    h.insert("referrer-policy", HeaderValue::from_static("same-origin"));
    h.insert(
        "cross-origin-opener-policy",
        HeaderValue::from_static("same-origin"),
    );
    r
}

impl Front {
    pub fn new(key: LocalKey, python: SocketAddr, token: &str) -> Result<Front, String> {
        if !python.ip().is_loopback() {
            return Err(format!(
                "the Python dashboard must listen on loopback, not {python}"
            ));
        }
        let token = HeaderValue::from_str(token).map_err(|_| "bad bridge token".to_string())?;
        Ok(Front {
            key,
            python: RwLock::new(python),
            token,
            drafts: std::sync::OnceLock::new(),
            gzipped: std::sync::Mutex::new(Vec::new()),
            in_use: InUse::default(),
        })
    }

    /// Point the proxy at a new Python dashboard (the node restarted its Python side).
    pub fn repoint(&self, python: SocketAddr) -> Result<(), String> {
        if !python.ip().is_loopback() {
            return Err(format!(
                "the Python dashboard must listen on loopback, not {python}"
            ));
        }
        *self.python.write().unwrap() = python;
        Ok(())
    }

    /// One request through the gate, then to `inner` (the routes served here, else Python).
    pub async fn handle<F, Fut>(&self, req: Request<Body>, inner: F) -> Response<Body>
    where
        F: FnOnce(Request<Body>) -> Fut,
        Fut: std::future::Future<Output = Response<Body>>,
    {
        harden(match self.gate(&req) {
            Gate::Answer(r) => {
                drain(req.into_body()).await;
                r
            }
            Gate::Pass => self.in_use.during(req, inner).await,
        })
    }

    fn gate(&self, req: &Request<Body>) -> Gate {
        let path = req.uri().path().to_string();
        let query = req.uri().query().unwrap_or("").to_string();
        let post = req.method() != Method::GET && req.method() != Method::HEAD;
        if !post && path == "/api/local/challenge" {
            if !same_machine(req.headers(), false, &path) {
                return Gate::Answer(refuse(json_reply(
                    StatusCode::FORBIDDEN,
                    json!({"error": NOT_HERE}),
                )));
            }
            return Gate::Answer(self.challenge(&query));
        }
        if !same_machine(req.headers(), post, &path) {
            return Gate::Answer(refuse(json_reply(
                StatusCode::FORBIDDEN,
                json!({"error": NOT_HERE}),
            )));
        }
        if let Some(r) = app_file(req.method(), &path) {
            return Gate::Answer(r); // the installable app's manifest and icons: no key
        }
        if !post && path == "/auth/local" {
            return Gate::Answer(self.open_with_code(&query));
        }
        if !self.key.allows(req.headers()) {
            if post || !(path == "/" || PAGE_PATHS.iter().any(|p| path.starts_with(p))) {
                return Gate::Answer(refuse(json_reply(
                    StatusCode::UNAUTHORIZED,
                    json!({"error": "open the dashboard with `brahma open` on this machine (it needs this \
                                      launch's key; programs send the X-Brahma-Local header)"}),
                )));
            }
            let mut r = reply(
                StatusCode::UNAUTHORIZED,
                "text/html; charset=utf-8",
                local::LOCKED_PAGE,
            );
            r.headers_mut()
                .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            return Gate::Answer(refuse(r));
        }
        Gate::Pass
    }

    /// GET /api/local/challenge?nonce=<64 hex>: the desktop app checks it reached this launch.
    fn challenge(&self, query: &str) -> Response<Body> {
        let mut nonces = query
            .split('&')
            .filter_map(|p| p.split_once('=').or(Some((p, ""))))
            .filter(|(k, _)| crate::auth::methods::unquote_plus(k) == "nonce")
            .map(|(_, v)| crate::auth::methods::unquote_plus(v));
        let (Some(nonce), None) = (nonces.next(), nonces.next()) else {
            return json_reply(StatusCode::BAD_REQUEST, json!({"error": "bad nonce"}));
        };
        match local::answer(&self.key.secret, &nonce).filter(|_| nonce.len() == 64) {
            Some(answer) => json_reply(StatusCode::OK, json!({"answer": answer})),
            None => json_reply(StatusCode::BAD_REQUEST, json!({"error": "bad nonce"})),
        }
    }

    /// GET /auth/local?code=..&next=/chat: a one-time code from `brahma open` sets the cookie.
    fn open_with_code(&self, query: &str) -> Response<Body> {
        let q = parse_qs(query, false);
        if !self
            .key
            .redeem(q.get("code").map_or("", String::as_str), crate::auth::now())
        {
            return refuse(reply(
                StatusCode::FORBIDDEN,
                "text/html; charset=utf-8",
                local::LOCKED_PAGE,
            ));
        }
        let to = safe_next(q.get("next").map(String::as_str), "/chat");
        let mut r = Response::new(Body::empty());
        *r.status_mut() = StatusCode::SEE_OTHER;
        let h = r.headers_mut();
        h.insert(
            header::LOCATION,
            HeaderValue::from_str(&to).unwrap_or(HeaderValue::from_static("/chat")),
        );
        h.insert(
            header::SET_COOKIE,
            HeaderValue::from_str(&self.key.set_cookie()).expect("ASCII cookie"),
        );
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        r
    }

    /// GET of a page (pages.rs): its facts from the Python dashboard, asked for `user` (a team
    /// listener's signed-in account: a member gets the member's chat), then the page. A fixed
    /// file needs none.
    async fn page(
        &self,
        asked: &HeaderMap,
        path: &str,
        user: Option<&crate::auth::store::User>,
    ) -> Response<Body> {
        let answer = match pages::route(path) {
            Some(pages::Route::Page(_)) => {
                let uri = format!("{PAGE_FACTS}?path={}", pages::quote(path));
                let req = Request::get(uri)
                    .header(header::HOST, format!("127.0.0.1:{}", self.key.port))
                    .body(Body::empty())
                    .expect("a GET");
                let resp = self.proxy_as(req, user).await;
                if resp.status() != StatusCode::OK {
                    return resp; // Python is down (502), or refused
                }
                let body = match axum::body::to_bytes(resp.into_body(), 1 << 22).await {
                    Ok(b) => b,
                    Err(_) => return self.down(),
                };
                match serde_json::from_slice(&body) {
                    Ok(v) => v,
                    Err(_) => return self.down(),
                }
            }
            _ => serde_json::Value::Null,
        };
        let Some(p) = pages::get(path, &answer) else {
            return json_reply(StatusCode::NOT_FOUND, json!({"error": "not found"}));
        };
        if p.status == 200 && p.location.is_none() {
            return self.packed(asked, p);
        }
        let mut r = Response::new(Body::from(p.body));
        *r.status_mut() = StatusCode::from_u16(p.status).unwrap_or(StatusCode::OK);
        let h = r.headers_mut();
        match p.location {
            Some(to) => {
                if let Ok(v) = HeaderValue::from_str(&to) {
                    h.insert(header::LOCATION, v);
                }
            }
            None => {
                h.insert(header::CONTENT_TYPE, HeaderValue::from_static(p.ctype));
            }
        }
        if p.no_store {
            h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        }
        r
    }

    /// A page or file that answered 200, packed for the wire: its ETag (so a reload that still
    /// has it gets a 304 and no body) and, when the browser takes gzip, gzipped (the chat page
    /// is 135 KB of HTML and script; a phone over Wi-Fi gets about a fifth of that). The gzip of
    /// each recent body is kept, so a page is compressed once, not on every load.
    fn packed(&self, asked: &HeaderMap, p: pages::Reply) -> Response<Body> {
        let tag = format!("\"{:08x}-{:x}\"", crate::gzip::crc32(&p.body), p.body.len());
        let cache = if p.no_store {
            HeaderValue::from_static("no-store")
        } else {
            HeaderValue::from_static("no-cache") // keep it, but ask again (the facts change)
        };
        let fresh = !p.no_store
            && asked
                .get_all(header::IF_NONE_MATCH)
                .iter()
                .filter_map(|v| v.to_str().ok())
                .flat_map(|v| v.split(','))
                .any(|t| t.trim() == tag || t.trim() == "*");
        let mut r = if fresh {
            let mut r = Response::new(Body::empty());
            *r.status_mut() = StatusCode::NOT_MODIFIED;
            r
        } else if p.body.len() >= GZIP_FROM && takes_gzip(asked) {
            let mut r = Response::new(Body::from(self.gzipped(&tag, &p.body)));
            r.headers_mut()
                .insert(header::CONTENT_ENCODING, HeaderValue::from_static("gzip"));
            r
        } else {
            Response::new(Body::from(p.body))
        };
        let h = r.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static(p.ctype));
        h.insert(header::CACHE_CONTROL, cache);
        h.insert(header::VARY, HeaderValue::from_static("Accept-Encoding"));
        if !p.no_store {
            h.insert(header::ETAG, HeaderValue::from_str(&tag).expect("hex"));
        }
        r
    }

    /// `body` gzipped, from the cache of recent pages when it is there.
    fn gzipped(&self, tag: &str, body: &[u8]) -> bytes::Bytes {
        let mut kept = self.gzipped.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = kept.iter().position(|(t, _)| t == tag) {
            let hit = kept.remove(i);
            let out = hit.1.clone();
            kept.push(hit); // most recent last
            return out;
        }
        let out = bytes::Bytes::from(crate::gzip::gzip(body));
        if kept.len() >= GZIP_KEPT {
            kept.remove(0);
        }
        kept.push((tag.to_string(), out.clone()));
        out
    }

    fn down(&self) -> Response<Body> {
        json_reply(
            StatusCode::BAD_GATEWAY,
            json!({"error": "the node is starting or restarting; try again in a moment"}),
        )
    }

    /// The request, as it came, to the Python dashboard with the bridge token, for `user` (a team
    /// listener's signed-in account, None on 127.0.0.1): the Python dashboard reads the account
    /// from [`USER_HEADER`], and whatever the request itself said there is dropped. The response
    /// streams back.
    pub(crate) async fn proxy_as(
        &self,
        req: Request<Body>,
        user: Option<&crate::auth::store::User>,
    ) -> Response<Body> {
        let down = || self.down();
        let (mut parts, body) = req.into_parts();
        parts.headers.remove(BRIDGE_HEADER); // only this process sets it
        parts.headers.insert(BRIDGE_HEADER, self.token.clone());
        parts.headers.remove(USER_HEADER); // nor this one
        if let Some(u) = user {
            let v = ascii_json(&crate::auth::web::public_user(u));
            match HeaderValue::from_str(&v) {
                Ok(v) => {
                    parts.headers.insert(USER_HEADER, v);
                }
                Err(_) => {
                    return json_reply(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({"error": "this account cannot be passed on"}),
                    )
                }
            }
        }
        let pq = parts
            .uri
            .path_and_query()
            .map_or("/", |p| p.as_str())
            .to_string();
        parts.uri = pq.parse().unwrap_or_else(|_| "/".parse().unwrap());
        let python = *self.python.read().unwrap();
        let Ok(stream) = TcpStream::connect(python).await else {
            return down();
        };
        let _ = stream.set_nodelay(true);
        let Ok((mut send, conn)) =
            hyper::client::conn::http1::handshake(TokioIo::new(stream)).await
        else {
            return down();
        };
        tokio::spawn(conn);
        match send.send_request(Request::from_parts(parts, body)).await {
            Ok(resp) => resp.map(Body::new),
            Err(_) => down(),
        }
    }
}

/// JSON with every character past printable ASCII written as a `\u` escape (what a header value
/// can carry; Python's json reads it back as it was).
pub fn ascii_json(v: &serde_json::Value) -> String {
    let mut out = String::new();
    for c in v.to_string().chars() {
        if c.is_ascii() && c != '\x7f' {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for u in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

/// Bind the dashboard port on 127.0.0.1: `port`, or any free one when it is taken (or 0).
pub async fn bind(port: u16) -> std::io::Result<TcpListener> {
    let at = |p| SocketAddr::from(([127, 0, 0, 1], p));
    match TcpListener::bind(at(port)).await {
        Ok(l) => Ok(l),
        Err(_) if port != 0 => TcpListener::bind(at(0)).await,
        Err(e) => Err(e),
    }
}

/// What a front serves after its gate and its own routes, for `user` (None on 127.0.0.1, the
/// signed-in account on the team listener): a page (pages.rs), with its facts asked for `user`,
/// and the rest to Python as `user`. The pages' facts are Python's answer to the fronts alone.
pub(crate) async fn rest(
    front: &Front,
    req: Request<Body>,
    user: Option<&crate::auth::store::User>,
) -> Response<Body> {
    let path = req.uri().path().to_string();
    let get = req.method() == Method::GET || req.method() == Method::HEAD;
    if path == PAGE_FACTS {
        json_reply(StatusCode::NOT_FOUND, json!({"error": "not found"}))
    } else if get && pages::route(&path).is_some() {
        front.page(req.headers(), &path, user).await
    } else if let (READ_AHEAD, false, Some(prep)) = (path.as_str(), get, front.drafts.get()) {
        match prep.read_ahead(req).await {
            Ok(req) => front.proxy_as(req, user).await,
            Err(answer) => *answer,
        }
    } else {
        front.proxy_as(req, user).await
    }
}

/// The installable app's manifest and icons (pages.rs, `Route::Public`) for a GET of `path`:
/// public bytes that browsers fetch without cookies, so no key or sign-in comes first.
pub(crate) fn app_file(method: &Method, path: &str) -> Option<Response<Body>> {
    if method != Method::GET && method != Method::HEAD {
        return None;
    }
    if pages::route(path) != Some(pages::Route::Public) {
        return None;
    }
    pages::file(path).map(|(ctype, body)| reply(StatusCode::OK, ctype, body))
}

/// The routes served here rather than by Python: `native`, then the pages; what they don't
/// match goes to Python ([`rest`]).
pub fn app(front: Arc<Front>, native: axum::Router) -> axum::Router {
    let to_python = front.clone();
    let routes = native.fallback(move |req: Request<Body>| {
        let front = to_python.clone();
        async move { rest(&front, req, None).await }
    });
    axum::Router::new().fallback_service(gated(front, routes))
}

/// Every request through the gate first, then into `routes`.
fn gated(front: Arc<Front>, routes: axum::Router) -> axum::routing::MethodRouter {
    axum::routing::any(move |req: Request<Body>| {
        let front = front.clone();
        let routes = routes.clone();
        async move {
            front
                .handle(req, |req| async move {
                    use tower::ServiceExt;
                    match routes.oneshot(req).await {
                        Ok(r) => r,
                        Err(never) => match never {},
                    }
                })
                .await
        }
    })
}

/// Serve `app` on `listener` until the task is dropped.
pub async fn serve(listener: TcpListener, app: axum::Router) {
    let _ = axum::serve(listener, app).await;
}

/// A dashboard port being served; dropping it stops serving (and the team listener with it).
pub struct Running {
    pub front: Arc<Front>,
    /// the team page on 127.0.0.1 (/team, /auth/team), answered without sign-in
    pub local: Arc<crate::teamfront::LocalTeam>,
    /// the Rust chat's events for the Python dashboard's live view
    pub live: Arc<BridgeLive>,
    /// `POST /api/chat`, which the team listener serves too (to its signed-in accounts)
    pub chat: axum::Router,
    /// the team listener, when the node is served to a team (control op `team`)
    pub team: Option<crate::teamfront::Listener>,
    /// the runs of the chat's tools and agents
    pub agents: Arc<crate::agents::host::Host>,
    task: tokio::task::JoinHandle<()>,
}

impl Drop for Running {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// The routes served here: the saved chats (chats.rs), for the machine's own store, the plugins
/// (plugins/web.rs), the connectors (connectors/web.rs), the chat's tools and agents
/// (agents/web.rs), the chat (chatapi `chat_routes`), and the team page, where the person at the
/// machine is an owner without signing in (`Auth::local_route`).
fn native_routes(
    home: &Path,
    local: Arc<crate::teamfront::LocalTeam>,
    plugins: Arc<crate::plugins::Plugins>,
    connectors: Arc<crate::connectors::Connectors>,
    agents: Arc<crate::agents::host::Host>,
    chat: axum::Router,
) -> axum::Router {
    let team = axum::routing::any(move |req: Request<Body>| {
        let local = local.clone();
        async move { local.route(req).await }
    });
    let routes = crate::chats::router(Arc::new(crate::chats::Chats::new(home)))
        .route("/team", team.clone())
        .route("/auth/team", team)
        .merge(crate::plugins::web::router(plugins))
        .merge(crate::connectors::web::router(connectors))
        .merge(crate::agents::web::router(agents))
        .merge(chat);
    crate::usage::counted(home.to_path_buf(), routes)
}

/// How many of a chat's events may wait for the bridge before the live view drops some (the
/// Python dashboard's listener queues drop when full too).
const LIVE_QUEUE: usize = 4096;
/// How long one event may take to reach the node.
const LIVE_SEND: Duration = Duration::from_secs(5);

/// The Rust chat's side of the Python dashboard's live activity view (/api/activity): while
/// anyone listens there, a chat's events go to the node over the bridge (`front_activity`), one
/// at a time and in order. Nobody listening, nothing is sent.
pub struct BridgeLive {
    /// Some(the deepest lens a listener asked for) while anyone listens (`dashboard_listening`)
    lens: Mutex<Option<u32>>,
    tx: tokio::sync::mpsc::Sender<serde_json::Value>,
}

impl BridgeLive {
    /// The view and the task that carries its events, which ends with the view.
    pub fn start(engine: Weak<crate::server::Engine>) -> Arc<BridgeLive> {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<serde_json::Value>(LIVE_QUEUE);
        tokio::spawn(async move {
            while let Some(ev) = rx.recv().await {
                let Some(b) = engine.upgrade().and_then(|e| e.bridge()) else {
                    continue;
                };
                let msg = crate::pb::ControlRequest {
                    op: "front_activity".into(),
                    json: json!({ "event": ev }).to_string(),
                };
                let _ = tokio::time::timeout(LIVE_SEND, b.client().control(b.own(msg))).await;
            }
        });
        Arc::new(BridgeLive {
            lens: Mutex::new(None),
            tx,
        })
    }

    /// Who listens now, as the node tells it: None for nobody, else the deepest lens asked for.
    pub fn set_listening(&self, lens: Option<u32>) {
        *self.lens.lock().unwrap() = lens;
    }
}

impl LiveView for BridgeLive {
    fn listening(&self) -> Option<u32> {
        *self.lens.lock().unwrap()
    }

    fn publish(&self, ev: serde_json::Value) {
        if self.listening().is_some() {
            let _ = self.tx.try_send(ev);
        }
    }
}

/// What the chat page's requests are made ready with: the node's token loop (chat/node.rs) with
/// what they read besides it (attached files, layer mode's facts, the senses host, the skill packs
/// and the connectors).
fn chat_prep(
    chats: Arc<crate::chat::node::NodeChats>,
    engine: &Arc<crate::server::Engine>,
    plugins: Arc<crate::plugins::Plugins>,
    connectors: Arc<crate::connectors::Connectors>,
    members_mesh: bool,
) -> Arc<DefaultPrep> {
    Arc::new(DefaultPrep {
        service: chats,
        members_mesh,
        files: engine.files.get().cloned(),
        orchestra: crate::chat::ops::orchestra(engine, tokio::runtime::Handle::current()),
        node: Arc::new(crate::chat::ops::BridgeNode::new(engine)),
        plugins,
        connectors,
    })
}

/// Control op `dashboard_listening` {lens: n | null}: who listens on the Python dashboard's live
/// view now (None: nobody).
pub async fn listening(
    engine: &Arc<crate::server::Engine>,
    req: &serde_json::Value,
) -> serde_json::Value {
    let lens = req
        .get("lens")
        .and_then(|v| v.as_u64())
        .map(|l| u32::try_from(l).unwrap_or(u32::MAX));
    match engine.dashboard.lock().await.as_ref() {
        Some(r) => {
            r.live.set_listening(lens);
            json!({"ok": true})
        }
        None => json!({"ok": false, "error": "the dashboard is not running"}),
    }
}

/// Control op `in_use`: {idle_s, busy} (inuse.rs) for the dashboard, its team listener, and the
/// work that outlives the request that asked for it, here or on a linked computer.
pub async fn in_use(engine: &Arc<crate::server::Engine>) -> serde_json::Value {
    let running = engine.dashboard.lock().await;
    let Some(r) = running.as_ref() else {
        return json!({"ok": false, "error": "the dashboard is not running"});
    };
    let chats = engine.node_chats();
    let mut out = r.front.in_use.report(&[
        (
            "chat",
            chats.is_some_and(|c| crate::chat::knowledge::Host::busy(&*c)),
        ),
        ("agent", r.agents.running() > 0),
        ("generate", engine.generate().is_some_and(|s| s.working())),
    ]);
    out["ok"] = true.into();
    out
}

/// Control op `dashboard` {addr, port, home, secret?}: serve the dashboard on 127.0.0.1:`port`
/// (any free port when it is taken) in front of the Python dashboard at `addr`, and publish its
/// launch key under `home`/run. `secret` keeps the key of an earlier launch (a restart). Asked
/// again, it points the running port at a new `addr`. Answers {ok, port, secret}.
pub async fn control(
    engine: &Arc<crate::server::Engine>,
    req: &serde_json::Value,
) -> serde_json::Value {
    let fail = |e: String| json!({"ok": false, "error": e});
    let s = |k: &str| req.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let python: SocketAddr = match s("addr").parse() {
        Ok(a) => a,
        Err(e) => return fail(format!("dashboard address {:?}: {e}", s("addr"))),
    };
    let Some(token) = engine.bridge_token.clone() else {
        return fail("no control secret, so no bridge token".into());
    };
    let mut running = engine.dashboard.lock().await;
    if let Some(r) = running.as_ref() {
        if let Err(e) = r.front.repoint(python) {
            return fail(e);
        }
        return json!({"ok": true, "port": r.front.key.port, "secret": r.front.key.secret});
    }
    let home = PathBuf::from(s("home"));
    if !home.is_absolute() {
        return fail(format!("dashboard home {home:?} is not an absolute path"));
    }
    let wanted = req.get("port").and_then(|v| v.as_u64()).unwrap_or(0);
    let Ok(wanted) = u16::try_from(wanted) else {
        return fail(format!("dashboard port {wanted}"));
    };
    let secret = Some(s("secret").to_string()).filter(|s| s.len() >= 32);
    let listener = match bind(wanted).await {
        Ok(l) => l,
        Err(e) => return fail(format!("dashboard port: {e}")),
    };
    let port = match listener.local_addr() {
        Ok(a) => a.port(),
        Err(e) => return fail(e.to_string()),
    };
    let front = match Front::new(LocalKey::new(port, &home, secret), python, &token) {
        Ok(f) => Arc::new(f),
        Err(e) => return fail(e),
    };
    if let Err(e) = front.key.publish() {
        return fail(format!("publishing the launch key: {e}"));
    }
    let local = Arc::new(crate::teamfront::LocalTeam::new(&home));
    let live = BridgeLive::start(Arc::downgrade(engine));
    let members_mesh = req.get("members_mesh") == Some(&json!(true));
    let plugins = Arc::new(crate::plugins::Plugins::from_env(&home));
    let connectors = Arc::new(crate::connectors::Connectors::from_env(&home));
    let agents = crate::agents::host::Host::new(
        &home,
        connectors.clone(),
        crate::agents::host::Senses {
            node: Arc::new(crate::chat::ops::BridgeNode::new(engine)),
            files: engine.files.get().cloned(),
        },
        tokio::runtime::Handle::current(),
        port,
        &front.key.secret,
    );
    // a front started without --chats has no token loop: no chat here
    let (chat, model) = match engine.node_chats() {
        Some(chats) => {
            let prep = chat_prep(
                chats.clone(),
                engine,
                plugins.clone(),
                connectors.clone(),
                members_mesh,
            );
            let _ = front.drafts.set(prep.clone());
            let page = ChatPage::new(prep.service.clone(), prep.clone(), Some(live.clone()));
            let chat = crate::chatapi::chat_routes(Arc::new(page))
                .merge(crate::chatapi::attach_routes(prep));
            // this port only, never the team listener, which gets `chat` alone
            let model = crate::chatapi::local_routes(Arc::new(crate::chatapi::CompatApi {
                service: chats,
                token: None, // the gate already asked for the launch key
                version: crate::VERSION.into(),
                loopback: true,
                images: crate::chat::media::Pictures::of(engine),
            }));
            (chat, model)
        }
        None => (axum::Router::new(), axum::Router::new()),
    };
    let chat = chat.merge(crate::generate::routes(engine));
    let task = tokio::spawn(serve(
        listener,
        app(
            front.clone(),
            native_routes(
                &home,
                local.clone(),
                plugins,
                connectors,
                agents.clone(),
                chat.clone().merge(model),
            )
            .merge(crate::senses::web::router(Arc::downgrade(engine), port)),
        ),
    ));
    let out = json!({"ok": true, "port": port, "secret": front.key.secret});
    *running = Some(Running {
        front,
        local,
        live,
        chat,
        team: None,
        agents,
        task,
    });
    out
}

#[cfg(test)]
#[path = "dashfront_tests.rs"]
mod tests;
