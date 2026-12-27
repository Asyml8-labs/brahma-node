// SPDX-License-Identifier: AGPL-3.0-only
//! The types every sign-in method shares.
//!
//! A method (Google, a passkey, SAML, a wallet) owns a few routes under /auth/<id>/. Its handler
//! takes a Request and a Context and returns a Response, or Done once the method has verified
//! who the person is. web.rs turns Done into an account and a session; a method never makes
//! accounts or sessions itself, and never links an identity to an account by email.

use super::flows::{Bind, FlowStore};
use super::store::{StoreError, User};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Where sign-in may send someone afterwards: a path on this site in a strict character set
/// (no quotes, angle brackets, spaces, backslashes or percent-escapes in the path), with an
/// optional query of the same plus = & % +. Anything else falls back to `default`.
pub fn safe_next(n: Option<&str>, default: &str) -> String {
    let Some(n) = n else {
        return default.to_string();
    };
    if n.len() > 500 || !next_shape(n) {
        return default.to_string();
    }
    let walk = format!("{n}/");
    if n.starts_with("/auth/") || walk.contains("/../") || walk.contains("/./") {
        return default.to_string();
    }
    n.to_string()
}

fn next_shape(n: &str) -> bool {
    let b = n.as_bytes();
    if b.first() != Some(&b'/') || matches!(b.get(1), Some(b'/') | Some(b'\\')) {
        return false;
    }
    let (path, query) = match n.find('?') {
        Some(i) => (&n[1..i], Some(&n[i + 1..])),
        None => (&n[1..], None),
    };
    let base = |c: char| c.is_ascii_alphanumeric() || "._~/-".contains(c);
    path.chars().all(base)
        && query.map_or(true, |q| q.chars().all(|c| base(c) || "=&%+".contains(c)))
}

/// Someone a method has verified. `key` is stable and unique across methods, prefixed by the
/// method ("google:<sub>", "microsoft:<tid>:<oid>", "passkey:<credential id>",
/// "saml:<idp entity id>:<NameID>", "vc:<issuer>:<subject>").
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Identity {
    pub provider: String,
    pub key: String,
    pub name: String,
    pub email: String,
    pub email_verified: bool,
    /// Facts the join rules read: hd, tid, idp, issuer, vct.
    pub detail: Map<String, Value>,
    /// The method's own rule lets this person join as a member.
    pub auto_join: bool,
}

/// A request to the sign-in layer.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub method: String,
    /// Without the query string.
    pub path: String,
    /// The first value of each query parameter.
    pub query: BTreeMap<String, String>,
    pub headers: http::HeaderMap,
    pub body: Vec<u8>,
    pub client_ip: String,
    /// "https://brahma.example.com" (no trailing slash).
    pub public_url: String,
    /// Binds a sign-in started in this browser.
    pub flow_cookie: Option<String>,
    /// The signed-in account, if any.
    pub user: Option<User>,
    pub session_id: Option<String>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).and_then(|v| v.to_str().ok())
    }

    pub fn q(&self, key: &str) -> Option<&str> {
        self.query.get(key).map(String::as_str)
    }

    /// The body as a urlencoded form (first value of each field, blanks kept).
    pub fn form(&self) -> BTreeMap<String, String> {
        parse_qs(&String::from_utf8_lossy(&self.body), true)
    }

    /// The body as JSON: None when it is not JSON; an empty body is `{}`.
    pub fn json(&self) -> Option<Value> {
        if self.body.is_empty() {
            return Some(Value::Object(Map::new()));
        }
        serde_json::from_slice(&self.body).ok()
    }

    /// The JSON body when it is an object, else an empty object (Python's `req.json() or {}`).
    pub fn json_obj(&self) -> Map<String, Value> {
        match self.json() {
            Some(Value::Object(m)) => m,
            _ => Map::new(),
        }
    }
}

/// urllib.parse.parse_qs, keeping the first value of each key.
pub fn parse_qs(s: &str, keep_blank: bool) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for part in s.split(['&', ';']) {
        if part.is_empty() {
            continue;
        }
        let (k, v) = part.split_once('=').unwrap_or((part, ""));
        if v.is_empty() && !keep_blank {
            continue;
        }
        out.entry(unquote_plus(k))
            .or_insert_with(|| unquote_plus(v));
    }
    out
}

/// Percent-decoding with + as space (invalid escapes are kept as they are).
pub fn unquote_plus(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len()
                && b[i + 1].is_ascii_hexdigit()
                && b[i + 2].is_ascii_hexdigit() =>
            {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("00");
                out.push(u8::from_str_radix(hex, 16).unwrap_or(0));
                i += 2;
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Percent-encoding for a query value (urllib.parse.quote with `safe`).
pub fn quote(s: &str, safe: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &c in s.as_bytes() {
        if c.is_ascii_alphanumeric() || b"_.-~".contains(&c) || safe.as_bytes().contains(&c) {
            out.push(c as char);
        } else {
            out.push_str(&format!("%{c:02X}"));
        }
    }
    out
}

/// urlencode a list of pairs (application/x-www-form-urlencoded).
pub fn urlencode(pairs: &[(&str, &str)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| {
            format!(
                "{}={}",
                quote(k, "").replace("%20", "+"),
                quote(v, "").replace("%20", "+")
            )
        })
        .collect::<Vec<_>>()
        .join("&")
}

/// What a handler answers.
#[derive(Debug, Clone, PartialEq)]
pub struct Response {
    pub status: u16,
    pub body: Vec<u8>,
    pub ctype: String,
    pub headers: Vec<(String, String)>,
}

impl Default for Response {
    fn default() -> Self {
        Response {
            status: 200,
            body: Vec::new(),
            ctype: "text/html; charset=utf-8".into(),
            headers: Vec::new(),
        }
    }
}

impl Response {
    pub fn redirect(url: &str) -> Self {
        Response {
            status: 303,
            ctype: "text/plain".into(),
            headers: vec![("Location".into(), url.into())],
            ..Default::default()
        }
    }

    pub fn json(obj: Value, status: u16) -> Self {
        Response {
            status,
            body: obj.to_string().into_bytes(),
            ctype: "application/json".into(),
            ..Default::default()
        }
    }

    pub fn error(msg: &str, status: u16) -> Self {
        Self::json(serde_json::json!({ "error": msg }), status)
    }

    pub fn html(text: String, status: u16) -> Self {
        Response {
            status,
            body: text.into_bytes(),
            ..Default::default()
        }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn body_json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap_or(Value::Null)
    }
}

/// A method has verified who the person is.
#[derive(Debug, Clone, Default)]
pub struct Done {
    pub identity: Identity,
    pub next: String,
    /// The flow's own record: the passkey to add, the account id to use.
    pub flow: Map<String, Value>,
}

/// A failure the person should read: shown on the sign-in page (or as {"error"}), and logged in
/// the sign-in log unless it came from the account store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignInError {
    pub msg: String,
    pub status: u16,
    pub logged: bool,
}

impl SignInError {
    pub fn new(msg: impl Into<String>, status: u16) -> Self {
        SignInError {
            msg: msg.into(),
            status,
            logged: true,
        }
    }

    pub fn bad(msg: impl Into<String>) -> Self {
        Self::new(msg, 400)
    }
}

impl std::fmt::Display for SignInError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for SignInError {}

impl From<StoreError> for SignInError {
    fn from(e: StoreError) -> Self {
        SignInError {
            msg: e.msg,
            status: e.status,
            logged: false,
        }
    }
}

pub enum Outcome {
    Response(Response),
    Done(Done),
}

impl From<Response> for Outcome {
    fn from(r: Response) -> Self {
        Outcome::Response(r)
    }
}

impl From<Done> for Outcome {
    fn from(d: Done) -> Self {
        Outcome::Done(d)
    }
}

pub type Handled<'a> = futures::future::BoxFuture<'a, Result<Outcome, SignInError>>;

/// A sign-in method.
pub trait Method: Send + Sync {
    /// "google", "saml".
    fn id(&self) -> &str;
    /// The sign-in button: "Continue with Google".
    fn label(&self) -> &str;
    /// Where the button goes, e.g. "/auth/google/start".
    fn start(&self) -> String;
    /// (HTTP method, path) pairs it answers; a path ending in "/" is a prefix.
    fn routes(&self) -> Vec<(&'static str, String)>;
    fn configured(&self) -> bool;
    /// "core" or "enterprise".
    fn edition(&self) -> &str {
        "core"
    }
    /// "redirect" (a link), "passkey" or "wallet" (page script).
    fn kind(&self) -> &str {
        "redirect"
    }
    fn handle<'a>(&'a self, req: &'a mut Request, ctx: &'a Context) -> Handled<'a>;
}

/// The sign-in log's writer.
pub type Audit = Arc<dyn Fn(&str, Value) + Send + Sync>;

/// What a handler may use besides the request. web.rs makes one per request.
pub struct Context {
    pub cfg: Arc<super::config::Config>,
    /// What this browser is in the middle of: {"invite": token}.
    pub intent: Option<Map<String, Value>>,
    pub flows: Arc<FlowStore>,
    pub audit: Audit,
    pub node_name: String,
}

impl Context {
    pub fn audit(&self, event: &str, detail: Value) {
        (self.audit)(event, detail)
    }

    /// Start a sign-in step bound to this browser. Returns the flow key and the Set-Cookie
    /// header to send with the response (the binding cookie, when the browser has none).
    pub fn new_flow(
        &self,
        req: &mut Request,
        kind: &str,
        data: Map<String, Value>,
        ttl_s: f64,
    ) -> (String, Vec<(String, String)>) {
        self.flows.start(req, kind, data, ttl_s)
    }

    /// The flow's data if it exists, is of this kind, and was started in this browser.
    pub fn flow(
        &self,
        req: &Request,
        kind: &str,
        key: &str,
        consume: bool,
    ) -> Option<Map<String, Value>> {
        self.flows
            .get(kind, key, Bind::Cookie(req.flow_cookie.as_deref()), consume)
    }

    /// For a request that cannot carry the browser's cookie (a wallet posting from a phone, an
    /// IdP's cross-site POST). The browser step that follows must call flow().
    pub fn flow_unbound(&self, kind: &str, key: &str, consume: bool) -> Option<Map<String, Value>> {
        self.flows.get(kind, key, Bind::Unbound, consume)
    }

    pub fn update_flow(&self, kind: &str, key: &str, data: Map<String, Value>) -> bool {
        self.flows.update(kind, key, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_next_keeps_to_this_site() {
        let d = "/chat";
        assert_eq!(safe_next(Some("//evil.example"), d), "/chat");
        assert_eq!(safe_next(Some("/chat?x=1"), d), "/chat?x=1");
        assert_eq!(safe_next(Some("https://evil.example"), d), "/chat");
        assert_eq!(safe_next(Some("/auth/logout"), d), "/chat");
        assert_eq!(safe_next(Some("/\\evil"), d), "/chat");
        assert_eq!(safe_next(Some("/a/../b"), d), "/chat");
        assert_eq!(safe_next(Some("/a/."), d), "/chat");
        assert_eq!(safe_next(Some("/x\"onload"), d), "/chat");
        assert_eq!(safe_next(Some("/team"), d), "/team");
        assert_eq!(safe_next(None, d), "/chat");
        assert_eq!(
            safe_next(Some(&format!("/{}", "a".repeat(500))), d),
            "/chat"
        );
    }

    #[test]
    fn query_strings_decode_like_parse_qs() {
        let q = parse_qs("a=1&a=2&b=x+y%2Fz&c=&d=%zz", true);
        assert_eq!(q["a"], "1");
        assert_eq!(q["b"], "x y/z");
        assert_eq!(q["c"], "");
        assert_eq!(q["d"], "%zz");
        assert!(!parse_qs("c=", false).contains_key("c"));
        assert_eq!(quote("/chat?x=1 2", "/?=&"), "/chat?x=1%202");
    }
}
