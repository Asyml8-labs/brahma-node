// SPDX-License-Identifier: AGPL-3.0-only
//! The sign-in layer of a node served to a team: the gate in front of every remote request, the
//! /auth routes, and the sign-in, account and team pages.
//!
//! The gate, for a request on the public listener:
//!   1. The Host is the public host, and a POST (or an /api/ or /auth/ call) comes from the
//!      public origin.
//!   2. /auth/... and the account and team pages are answered here.
//!   3. Anything else needs a session. Pages redirect to the sign-in page; API calls get 401.
//!   4. A member may use the chat and their own saved chats, nothing else (MEMBER_GET,
//!      MEMBER_POST). An owner may use everything the dashboard offers on 127.0.0.1.
//!   5. A request with `Authorization: Bearer <service token>` is a server calling, not a
//!      browser: no cookie counts, and the token may make one call, POST /api/chat, as an account
//!      with role "service" that the dashboard treats like a member. A wrong token is refused
//!      (401) and counted per address like a sign-in attempt.
//!
//! Turning a verified Identity into a session (complete):
//!   - an identity already linked to an account signs in to that account;
//!   - a browser holding an invite makes a new account with the invite's role (used up);
//!   - a signed-in person linking another sign-in method adds it to their own account;
//!   - a method's own join rule (a Google Workspace domain, a Microsoft tenant, a SAML IdP, a
//!     trusted wallet issuer the owner listed) makes a member;
//!   - everyone else is refused. An email address never joins two sign-ins into one account.
//!
//! `router` wraps the dashboard's own Router with the gate; a request the gate lets through
//! carries the account as a `SignedIn` extension.

use super::config::{self, Config};
use super::flows::FlowStore;
use super::license::Installed;
use super::limits::RateLimit;
use super::methods::{
    parse_qs, quote, safe_next, Audit, Context, Done, Method, Outcome, Request, Response,
    SignInError,
};
use super::net::Fetch;
use super::store::{FileStore, NewPasskey, StoreError, User};
use super::ui::{self, esc, js_literal};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

pub const MEMBER_GET: &[&str] = &[
    "/chat",
    "/api/info",
    "/api/models",
    "/api/chats",
    "/account",
    "/source",
];
/// Browsers whose pending invite or link the node remembers at most.
pub const MAX_INTENTS: usize = 5000;
pub const MEMBER_GET_PREFIX: &[&str] = &["/api/chats/"];
pub const MEMBER_POST: &[&str] = &["/api/chat", "/api/chats", "/api/attach/preview"];
/// All a service token reaches.
pub const SERVICE_POST: &[&str] = &["/api/chat"];
/// No cookie authority there: an IdP's or a wallet's own POST.
pub const CROSS_SITE_POST: &[&str] = &["/auth/saml/acs", "/auth/vc/response", "/auth/vc/request/"];
pub const MAX_AUTH_BODY: usize = 640 * 1024;
pub const SESSION_COOKIE: &str = "brahma_session";
const LOG_ROTATE_BYTES: u64 = 5 << 20;

/// The account a request is served for (the dashboard reads it from the request's extensions).
#[derive(Debug, Clone, PartialEq)]
pub struct SignedIn(pub User);

/// The person at the machine itself (127.0.0.1): an owner who never signs in.
pub fn local_owner() -> User {
    User {
        id: "local".into(),
        name: "This machine".into(),
        role: "owner".into(),
        ..Default::default()
    }
}

/// The cookies of a request (the first value of each name).
pub fn cookies(headers: &http::HeaderMap) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for v in headers
        .get_all(http::header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
    {
        for part in v.split(';') {
            let (k, val) = part.trim().split_once('=').unwrap_or((part.trim(), ""));
            if !k.is_empty() {
                out.entry(k.to_string()).or_insert_with(|| val.to_string());
            }
        }
    }
    out
}

pub fn public_user(u: &User) -> Value {
    json!({"id": u.id, "name": u.name, "email": u.email, "role": u.role})
}

/// "3 d ago", "2 h ago", "5 min ago", "just now".
pub fn ago(t: Option<f64>, now: f64) -> String {
    let Some(t) = t.filter(|t| *t != 0.0) else {
        return "never".into();
    };
    let s = now - t;
    for (n, unit) in [(86400.0, "d"), (3600.0, "h"), (60.0, "min")] {
        if s >= n {
            return format!("{} {unit} ago", (s / n).floor() as i64);
        }
    }
    "just now".into()
}

fn utc(t: f64, fmt: &[time::format_description::FormatItem<'_>]) -> String {
    time::OffsetDateTime::from_unix_timestamp(t as i64)
        .ok()
        .and_then(|d| d.format(fmt).ok())
        .unwrap_or_default()
}

fn s<'a>(m: &'a Map<String, Value>, k: &str) -> &'a str {
    m.get(k).and_then(Value::as_str).unwrap_or("")
}

/// A value as Python's str(x or ""): strings as they are, numbers as written, null/false empty.
fn text(m: &Map<String, Value>, k: &str) -> String {
    match m.get(k) {
        None | Some(Value::Null) | Some(Value::Bool(false)) => String::new(),
        Some(Value::String(v)) => v.clone(),
        Some(v) => v.to_string(),
    }
}

/// The sign-in layer.
/// A pending account change: its fields and when it was asked for.
type Intent = (Map<String, Value>, f64);

pub struct Auth {
    pub cfg: Arc<Config>,
    pub public_url: String,
    pub secure: bool,
    pub store: Arc<FileStore>,
    pub flows: Arc<FlowStore>,
    pub limit: RateLimit,
    /// Wrong service tokens per address.
    pub bad_tokens: RateLimit,
    pub node_name: String,
    intents: Mutex<HashMap<String, Intent>>,
    log_path: PathBuf,
    log_lock: Arc<Mutex<()>>,
    /// Passkeys, Google and Microsoft: always offered when set up.
    core: Vec<Arc<dyn Method>>,
    /// The enterprise methods the config sets up, by feature; offered while the license covers
    /// them ([`Auth::methods`]).
    enterprise: Vec<(&'static str, Vec<Arc<dyn Method>>)>,
    /// The installed commercial license (the team page shows it).
    pub license: Arc<Installed>,
}

impl Auth {
    /// The sign-in layer for `cfg`: passkeys, Google and Microsoft (over `fetch`), then the
    /// enterprise methods that `license` covers.
    pub fn new(
        cfg: Config,
        store: FileStore,
        fetch: Arc<dyn Fetch>,
        license: Arc<Installed>,
    ) -> Self {
        let public_url = cfg.public_url().trim_end_matches('/').to_string();
        let secure = cfg.secure();
        let node_name = match cfg.str("name") {
            "" => config::host_of(config::netloc(&public_url))
                .filter(|h| !h.is_empty())
                .unwrap_or_else(|| "Brahma".into()),
            n => n.to_string(),
        };
        let enterprise = super::ee::configured(&cfg, &fetch);
        let shared = super::oidc::Shared::new(fetch);
        let store = Arc::new(store);
        let mut core: Vec<Arc<dyn Method>> = vec![Arc::new(super::passkeys::Passkeys::new(
            store.clone(),
            &node_name,
        ))];
        core.extend(super::oidc::methods(&cfg, &shared));
        Auth {
            cfg: Arc::new(cfg),
            public_url,
            secure,
            store,
            flows: Arc::new(FlowStore::new(secure)),
            limit: RateLimit::default(),
            bad_tokens: RateLimit::new(20, 300.0),
            node_name,
            intents: Mutex::new(HashMap::new()),
            log_path: super::auth_dir().join("signin.log"),
            log_lock: Arc::new(Mutex::new(())),
            core,
            enterprise,
            license,
        }
    }

    /// The sign-in methods offered now: the core ones, then the enterprise ones the installed
    /// license covers at this moment (it is read again when the file changes or the license
    /// expires, so neither needs a restart).
    pub fn methods(&self) -> Vec<Arc<dyn Method>> {
        let mut m = self.core.clone();
        m.extend(super::ee::licensed(&self.enterprise, &self.license));
        m
    }

    /// Where the sign-in log goes (BRAHMA_HOME/auth/signin.log by default).
    pub fn with_log(mut self, path: PathBuf) -> Self {
        self.log_path = path;
        self
    }

    // -- cookies and intents ---------------------------------------------------------------------
    pub fn session_cookie(&self) -> String {
        format!(
            "{}{SESSION_COOKIE}",
            if self.secure { "__Host-" } else { "" }
        )
    }

    fn set_session(&self, token: Option<&str>, max_age: i64) -> (String, String) {
        let attrs = format!(
            "; Path=/; HttpOnly; SameSite=Lax{}",
            if self.secure { "; Secure" } else { "" }
        );
        let v = match token {
            None => format!("{}=; Max-Age=0{attrs}", self.session_cookie()),
            Some(t) => format!("{}={t}; Max-Age={max_age}{attrs}", self.session_cookie()),
        };
        ("Set-Cookie".into(), v)
    }

    fn bkey(req: &Request) -> Option<String> {
        req.flow_cookie.as_deref().map(super::sha256_hex)
    }

    /// What this browser is in the middle of: {"invite": token, "role"} or {"link": uid}.
    pub fn intent(&self, req: &Request) -> Option<Map<String, Value>> {
        let k = Self::bkey(req)?;
        let mut it = self.intents.lock().unwrap_or_else(|e| e.into_inner());
        match it.get(&k) {
            Some((_, exp)) if *exp < super::now() => {
                it.remove(&k);
                None
            }
            Some((d, _)) => Some(d.clone()),
            None => None,
        }
    }

    fn set_intent(
        &self,
        req: &mut Request,
        data: Option<Map<String, Value>>,
        headers: &mut Vec<(String, String)>,
    ) {
        if data.is_some() && req.flow_cookie.is_none() {
            let (_, c) = self.flows.start(req, "intent", Map::new(), 60.0); // gives this browser a binding cookie
            headers.extend(c);
        }
        let Some(k) = Self::bkey(req) else { return };
        let mut it = self.intents.lock().unwrap_or_else(|e| e.into_inner());
        match data {
            None => {
                it.remove(&k);
            }
            Some(d) => {
                if it.len() >= MAX_INTENTS && !it.contains_key(&k) {
                    // Full: drop the expired ones, then the one closest to expiring; never all.
                    let now = super::now();
                    it.retain(|_, (_, exp)| *exp >= now);
                    if it.len() >= MAX_INTENTS {
                        if let Some(old) = it
                            .iter()
                            .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
                            .map(|(k, _)| k.clone())
                        {
                            it.remove(&old);
                        }
                    }
                }
                it.insert(k, (d, super::now() + 1800.0));
            }
        }
    }

    /// The sign-in log: one JSON object a line, rotated at 5 MB.
    pub fn audit(&self, event: &str, detail: Value) {
        audit_to(&self.log_path, &self.log_lock, event, detail)
    }

    fn audit_fn(&self) -> Audit {
        let (p, l) = (self.log_path.clone(), self.log_lock.clone());
        Arc::new(move |event: &str, detail: Value| audit_to(&p, &l, event, detail))
    }

    pub fn ctx(&self, req: &Request) -> Context {
        Context {
            cfg: self.cfg.clone(),
            intent: self.intent(req),
            flows: self.flows.clone(),
            audit: self.audit_fn(),
            node_name: self.node_name.clone(),
        }
    }

    fn idle_days(&self) -> f64 {
        self.cfg.num("idle_days", 7.0)
    }

    // -- the request -----------------------------------------------------------------------------
    /// The sign-in layer's view of a request, with its session's account when it has one.
    pub fn request(
        &self,
        method: &str,
        uri: &http::Uri,
        headers: &http::HeaderMap,
        body: Vec<u8>,
        client_ip: &str,
    ) -> Request {
        let ck = cookies(headers);
        let mut req = Request {
            method: method.to_string(),
            path: uri.path().to_string(),
            query: parse_qs(uri.query().unwrap_or(""), false),
            headers: headers.clone(),
            body,
            client_ip: client_ip.to_string(),
            public_url: self.public_url.clone(),
            flow_cookie: ck.get(&self.flows.cookie_name()).cloned(),
            user: None,
            session_id: None,
        };
        if let Some(token) = ck.get(&self.session_cookie()).filter(|t| !t.is_empty()) {
            if let Ok(Some((_, u))) = self.store.session(token, self.idle_days()) {
                req.session_id = Some(token.clone());
                req.user = Some(u);
            }
        }
        req
    }

    /// The Host is the public host, and a POST (or an /api/ or /auth/ call) comes from the
    /// public origin.
    pub fn same_origin(&self, headers: &http::HeaderMap, post: bool, path: &str) -> bool {
        let h = |n: &str| headers.get(n).and_then(|v| v.to_str().ok());
        if h("host").unwrap_or("").to_ascii_lowercase() != config::netloc(&self.public_url) {
            return false;
        }
        if post && CROSS_SITE_POST.iter().any(|p| path.starts_with(p)) {
            return true;
        }
        if post || path.starts_with("/api/") || path.starts_with("/auth/") {
            let origin = h("origin");
            if let Some(o) = origin {
                if o != "null" && o.trim_end_matches('/').to_ascii_lowercase() != self.public_url {
                    return false;
                }
                if o == "null" && post {
                    return false;
                }
            }
            let site = h("sec-fetch-site").unwrap_or("").to_ascii_lowercase();
            if post && (site == "cross-site" || site == "same-site") {
                return false;
            }
            if post && origin.is_none() && site.is_empty() {
                // a browser always sends one of them on a POST
                if !h("referer")
                    .unwrap_or("")
                    .starts_with(&format!("{}/", self.public_url))
                {
                    return false;
                }
            }
        }
        true
    }

    /// A server calling with a service token: POST /api/chat and nothing else.
    pub fn service_gate(
        &self,
        headers: &http::HeaderMap,
        client_ip: &str,
        post: bool,
        path: &str,
    ) -> Result<User, Response> {
        let h = |n: &str| headers.get(n).and_then(|v| v.to_str().ok());
        if h("host").unwrap_or("").to_ascii_lowercase() != config::netloc(&self.public_url) {
            return Err(closing(Response::error(
                "this request did not come for this site",
                403,
            )));
        }
        let auth = h("authorization").unwrap_or("");
        let (scheme, token) = auth.split_once(' ').unwrap_or((auth, ""));
        let rec = if scheme.eq_ignore_ascii_case("bearer") {
            self.store.service_token(token.trim()).ok().flatten()
        } else {
            None
        };
        let Some(rec) = rec else {
            if !self.bad_tokens.allow(client_ip) {
                self.audit(
                    "rate_limited",
                    json!({"ip": client_ip, "path": path, "what": "service token"}),
                );
                return Err(closing(Response::error(
                    "too many wrong tokens; wait a few minutes",
                    429,
                )));
            }
            self.audit(
                "service_token_refused",
                json!({"ip": client_ip, "path": path}),
            );
            return Err(closing(Response::error(
                "that token is not valid here",
                401,
            )));
        };
        if !(post && SERVICE_POST.contains(&path)) {
            self.audit(
                "service_token_out_of_scope",
                json!({"ip": client_ip, "path": path, "token": rec.id}),
            );
            return Err(closing(Response::error(
                "a service token may only call POST /api/chat",
                403,
            )));
        }
        Ok(User {
            id: rec.id,
            role: "service".into(),
            name: rec.name,
            ..Default::default()
        })
    }

    /// For a request that is not the sign-in layer's own: the account to serve it for, or the
    /// answer (sign in first, or not for members).
    pub fn admit(&self, req: &Request, raw_path_and_query: &str) -> Result<User, Response> {
        let post = req.method == "POST";
        let Some(u) = req.user.clone() else {
            if post || req.path.starts_with("/api/") {
                return Err(Response::json(
                    json!({"error": "sign in first", "signin": "/auth/login"}),
                    401,
                ));
            }
            let next = safe_next(Some(raw_path_and_query), "/chat");
            return Err(Response::redirect(&format!(
                "/auth/login?next={}",
                quote(&next, "/?=&")
            )));
        };
        if u.role == "owner" {
            return Ok(u);
        }
        if req.path == "/" {
            return Err(Response::redirect("/chat"));
        }
        let p = req.path.as_str();
        if (!post
            && (MEMBER_GET.contains(&p) || MEMBER_GET_PREFIX.iter().any(|x| p.starts_with(x))))
            || (post && MEMBER_POST.contains(&p))
        {
            return Ok(u);
        }
        Err(Response::error(
            "members can use the chat; this part of the node is for its owners",
            403,
        ))
    }

    /// The sign-in layer's own paths.
    pub fn owns(path: &str) -> bool {
        path.starts_with("/auth/") || path == "/account" || path == "/team"
    }

    // -- /auth routes ----------------------------------------------------------------------------
    pub async fn dispatch(&self, mut req: Request) -> Response {
        let (p, m) = (req.path.clone(), req.method.clone());
        let json_mode =
            p.starts_with("/auth/passkey/") || p == "/auth/account" || p == "/auth/team";
        if (m == "POST" || p.ends_with("/callback") || p.ends_with("/start"))
            && !self.limit.allow(&req.client_ip)
        {
            self.audit("rate_limited", json!({"ip": req.client_ip, "path": p}));
            return if json_mode {
                Response::error("too many sign-in attempts; wait a few minutes", 429)
            } else {
                ui::error_page(
                    "Too many sign-in attempts from this address. Wait a few minutes.",
                    429,
                    "/auth/login",
                )
            };
        }
        match self.route(&mut req, json_mode).await {
            Ok(r) => r,
            Err(e) => {
                if e.logged {
                    self.audit(
                        "signin_error",
                        json!({"path": p, "ip": req.client_ip, "reason": cut(&e.msg, 200)}),
                    );
                }
                if json_mode {
                    Response::error(&e.msg, e.status)
                } else {
                    ui::error_page(&e.msg, e.status, "/auth/login")
                }
            }
        }
    }

    async fn route(&self, req: &mut Request, json_mode: bool) -> Result<Response, SignInError> {
        let (m, p) = (req.method.as_str(), req.path.as_str());
        match (m, p) {
            ("GET", "/auth/login") => return self.login_page(req),
            ("GET", _) if p.starts_with("/auth/invite/") => {
                let token = p.rsplit('/').next().unwrap_or("").to_string();
                return self.open_invite(req, &token);
            }
            ("POST", "/auth/logout") => return self.logout(req),
            ("GET", "/auth/me") => {
                return Ok(Response::json(
                    json!({"user": req.user.as_ref().map(public_user)}),
                    200,
                ));
            }
            ("GET", "/account") => {
                return if req.user.is_some() {
                    self.account_page(req)
                } else {
                    Ok(Response::redirect("/auth/login?next=/account"))
                };
            }
            ("POST", "/auth/account") => return self.account_op(req),
            ("GET", "/team") => return self.team_page(req),
            ("POST", "/auth/team") => return self.team_op(req),
            _ => {}
        }
        let hit = self.methods().into_iter().find(|md| {
            md.routes().iter().any(|(rm, rp)| {
                *rm == m && (rp == p || (rp.ends_with('/') && p.starts_with(rp.as_str())))
            })
        });
        let Some(method) = hit else {
            return Ok(if json_mode {
                Response::error("not found", 404)
            } else {
                ui::error_page("There is no such page.", 404, "/auth/login")
            });
        };
        if !method.configured() {
            return Err(SignInError::new(
                format!("{} is not set up on this node", method.label()),
                404,
            ));
        }
        let mut hdrs = Vec::new();
        if req.q("link") == Some("1") && req.path.ends_with("/start") {
            if let Some(uid) = req.user.as_ref().map(|u| u.id.clone()) {
                let mut d = Map::new();
                d.insert("link".into(), uid.into());
                self.set_intent(req, Some(d), &mut hdrs);
            }
        }
        let ctx = self.ctx(req);
        let mut res = match method.handle(req, &ctx).await? {
            Outcome::Response(r) => r,
            Outcome::Done(d) => self.complete(req, d, json_mode)?,
        };
        res.headers.extend(hdrs); // the binding cookie, if this browser had none
        Ok(res)
    }

    /// A verified identity becomes a session (see the module's notes).
    pub fn complete(
        &self,
        req: &mut Request,
        done: Done,
        json_mode: bool,
    ) -> Result<Response, SignInError> {
        let ident = &done.identity;
        let intent = self.intent(req).unwrap_or_default();
        let mut u = self.store.user_for_identity(&ident.key)?;
        let pk: Option<NewPasskey> = done
            .flow
            .get("passkey")
            .and_then(Value::as_object)
            .map(|p| NewPasskey {
                id: s(p, "id").into(),
                public_key: s(p, "public_key").into(),
                sign_count: p.get("sign_count").and_then(Value::as_u64).unwrap_or(0),
                transports: p
                    .get("transports")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(Value::as_str)
                            .map(String::from)
                            .collect()
                    })
                    .unwrap_or_default(),
                aaguid: s(p, "aaguid").into(),
                name: s(p, "name").into(),
            });
        if pk.is_some() && u.is_some() {
            // a new passkey with an id an account already uses
            return Err(SignInError::new("That passkey is already registered.", 409));
        }
        let attach = |uid: &str| -> Result<(), StoreError> {
            match &pk {
                Some(p) => self.store.add_passkey(uid, p),
                None => self.store.link(&ident.key, uid),
            }
        };
        let how;
        if let Some(link) = intent
            .get("link")
            .and_then(Value::as_str)
            .filter(|l| !l.is_empty())
        {
            let me = req.user.clone().filter(|me| me.id == link);
            let Some(me) = me else {
                return Err(SignInError::new(
                    "Sign in again before adding a sign-in method.",
                    401,
                ));
            };
            if u.as_ref().is_some_and(|u| u.id != me.id) {
                return Err(SignInError::new(
                    "That sign-in already belongs to another account on this node.",
                    409,
                ));
            }
            if u.is_none() {
                attach(&me.id)?;
            }
            u = self.store.user(&me.id)?;
            how = "linked";
        } else if u.is_none()
            && intent
                .get("invite")
                .and_then(Value::as_str)
                .is_some_and(|i| !i.is_empty())
        {
            let Some(inv) = self.store.use_invite(s(&intent, "invite"))? else {
                return Err(SignInError::new(
                    "This invite has expired or was already used. Ask the node's owner for a new one.",
                    410,
                ));
            };
            let nu = self.store.create_user(
                &inv.role,
                &ident.name,
                &ident.email,
                done.flow.get("uid").and_then(Value::as_str),
            )?;
            attach(&nu.id)?;
            u = Some(nu);
            how = "invited";
        } else if u.is_none() && ident.auto_join {
            let nu = self
                .store
                .create_user("member", &ident.name, &ident.email, None)?;
            attach(&nu.id)?;
            u = Some(nu);
            how = "joined";
        } else if u.is_none() {
            self.audit(
                "signin_refused",
                json!({"provider": ident.provider, "key": ident.key, "ip": req.client_ip}),
            );
            return Err(SignInError::new(
                "No account on this node uses that sign-in. Ask the node's owner for an invite link.",
                403,
            ));
        } else {
            how = "existing";
        }
        let u = u.ok_or_else(|| SignInError::new("no such account", 404))?;
        self.set_intent(req, None, &mut Vec::new());
        if let Some(old) = req.session_id.take() {
            // a new session each time someone signs in
            self.store.end_session(&old)?;
        }
        let days = self.cfg.num("session_days", 14.0);
        let ua = req.header("user-agent").unwrap_or("").to_string();
        let token = self
            .store
            .create_session(&u.id, &ident.provider, &req.client_ip, &ua, days)?;
        self.audit(
            "signin",
            json!({"uid": u.id, "provider": ident.provider, "how": how, "ip": req.client_ip}),
        );
        let next = if how == "linked" {
            "/account".to_string()
        } else {
            safe_next(Some(&done.next), "/chat")
        };
        let mut r = if json_mode {
            Response::json(json!({"next": next}), 200)
        } else {
            Response::redirect(&next)
        };
        r.headers
            .push(self.set_session(Some(&token), (days * 86400.0) as i64));
        Ok(r)
    }

    fn logout(&self, req: &mut Request) -> Result<Response, SignInError> {
        if let Some(sid) = req.session_id.clone() {
            self.store.end_session(&sid)?;
            self.audit(
                "signout",
                json!({"uid": req.user.as_ref().map(|u| u.id.clone()), "ip": req.client_ip}),
            );
        }
        self.set_intent(req, None, &mut Vec::new()); // an unfinished "link a sign-in" ends with the session
        let mut r = Response::redirect("/auth/login");
        r.headers.push(self.set_session(None, 0));
        Ok(r)
    }

    fn open_invite(&self, req: &mut Request, token: &str) -> Result<Response, SignInError> {
        let Some(inv) = self.store.invite(token)? else {
            return Ok(ui::error_page(
                "This invite has expired or was already used. Ask the node's owner for a new one.",
                410,
                "/auth/login",
            ));
        };
        let mut hdrs = Vec::new();
        let mut d = Map::new();
        d.insert("invite".into(), token.into());
        d.insert("role".into(), inv.role.into());
        self.set_intent(req, Some(d), &mut hdrs);
        let mut r = Response::redirect("/auth/login");
        r.headers.extend(hdrs);
        Ok(r)
    }

    fn has_passkeys(&self) -> bool {
        self.core
            .iter()
            .any(|m| m.kind() == "passkey" && m.configured())
    }

    // -- pages -----------------------------------------------------------------------------------
    fn login_page(&self, req: &Request) -> Result<Response, SignInError> {
        let intent = self.intent(req);
        if req.user.is_some() && intent.is_none() {
            return Ok(Response::redirect(&safe_next(req.q("next"), "/chat")));
        }
        let nxt = safe_next(req.q("next"), "/chat");
        let intent = intent.unwrap_or_default();
        let invited = intent
            .get("invite")
            .and_then(Value::as_str)
            .is_some_and(|i| !i.is_empty());
        let methods = self.methods();
        let ready: Vec<&Arc<dyn Method>> = methods.iter().filter(|m| m.configured()).collect();
        let mut links = Vec::new();
        for m in &ready {
            if m.kind() == "passkey" {
                continue;
            }
            let start = m.start();
            let sep = if start.contains('?') { "&" } else { "?" };
            links.push(format!(
                r#"<a class="btn" href="{}{sep}next={}">{}</a>"#,
                esc(&start),
                esc(&quote(&nxt, "/")),
                esc(m.label())
            ));
        }
        let pk = ready.iter().any(|m| m.kind() == "passkey");
        let role = if s(&intent, "role") == "owner" {
            "an owner"
        } else {
            "a member"
        };
        let name = esc(&self.node_name);
        let head = if invited {
            format!("<h1>Join {name}</h1><p class=mut>You're invited as {role}. Choose how you'll sign in; you can add more ways later from your account page.</p>")
        } else {
            format!("<h1>Sign in to {name}</h1><p class=mut>This Brahma node is shared with its team. Sign in with an account its owner has invited.</p>")
        };
        let mut body = vec![
            head,
            r#"<div class="card">"#.into(),
            r#"<div id="msg" role="alert" aria-live="polite"></div>"#.into(),
        ];
        if pk {
            if invited {
                body.push(r#"<label class="small mut block" for="pkname">Your name</label><input id="pkname" autocomplete="name" maxlength="120" class="full">"#.into());
                body.push(r#"<button class="btn primary" id="pk" data-mode="register">Create a passkey</button>"#.into());
            } else {
                body.push(r#"<button class="btn primary" id="pk" data-mode="signin">Sign in with a passkey</button>"#.into());
            }
        }
        if !links.is_empty() {
            if pk {
                body.push(r#"<div class="or">or</div>"#.into());
            }
            body.extend(links.iter().cloned());
        }
        if !pk && links.is_empty() {
            body.push("<p>No sign-in method is set up on this node yet. The owner can set one up with <code>brahma remote</code> on the node itself.</p>".into());
        }
        body.push("</div>".into());
        if !invited {
            body.push(r#"<p class="small mut">New here? You need an invite link from the node's owner.</p>"#.into());
        }
        let script = format!("{}wire({});", ui::PASSKEY_JS, js_literal(&Value::from(nxt)));
        Ok(ui::page(
            &format!("Sign in · {}", self.node_name),
            &body.concat(),
            &script,
            200,
            false,
        ))
    }

    fn account_page(&self, req: &Request) -> Result<Response, SignInError> {
        let me = req
            .user
            .clone()
            .ok_or_else(|| SignInError::new("sign in first", 401))?;
        let u = self.store.user(&me.id)?.unwrap_or(me);
        let keys = self.store.identities_of(&u.id)?;
        let names: HashMap<String, String> = self
            .store
            .passkeys_of(&u.id)?
            .into_iter()
            .map(|p| (p.id, p.name))
            .collect();
        let mut rows = Vec::new();
        for k in &keys {
            let (prov, rest) = k.split_once(':').unwrap_or((k, ""));
            let label = match prov {
                "google" => "Google",
                "microsoft" => "Microsoft",
                "passkey" => "Passkey",
                "saml" => "Single sign-on",
                "vc" => "Digital wallet",
                other => other,
            };
            let detail = match prov {
                "passkey" => names.get(rest).cloned().unwrap_or_default(),
                "saml" | "vc" => rest
                    .rsplit_once(':')
                    .map(|(a, _)| a)
                    .unwrap_or(rest)
                    .to_string(),
                _ => String::new(),
            };
            let action = if keys.len() > 1 {
                format!(
                    r#"<button class="btn inline" data-op="unlink" data-key="{}">Remove</button>"#,
                    esc(k)
                )
            } else {
                r#"<span class="small mut">Only sign-in</span>"#.to_string()
            };
            rows.push(format!(
                r#"<tr><td>{}</td><td class="mut small">{}</td><td>{action}</td></tr>"#,
                esc(label),
                esc(&detail)
            ));
        }
        let mut adds = Vec::new();
        if self.has_passkeys() {
            adds.push(
                r#"<button class="btn inline" id="pk" data-mode="add">Add a passkey</button>"#
                    .to_string(),
            );
        }
        for m in &self.core {
            if m.configured()
                && m.kind() == "redirect"
                && (m.id() == "google" || m.id() == "microsoft")
            {
                let who = m
                    .label()
                    .strip_prefix("Continue with ")
                    .unwrap_or(m.label());
                adds.push(format!(
                    r#"<a class="btn inline" href="{}?link=1">Link {}</a>"#,
                    esc(&m.start()),
                    esc(who)
                ));
            }
        }
        let cur_ref = match &req.session_id {
            Some(sid) => self
                .store
                .session(sid, self.idle_days())?
                .map(|(s, _)| s.ref_),
            None => None,
        };
        let now = super::now();
        let mut sess = Vec::new();
        for x in self.store.sessions_of(&u.id)? {
            let this = Some(&x.ref_) == cur_ref.as_ref();
            let ua: String = x.ua.chars().take(60).collect();
            let action = if this {
                r#"<span class="tag">This browser</span>"#.to_string()
            } else {
                format!(
                    r#"<button class="btn inline" data-op="end" data-ref="{}">Sign out</button>"#,
                    esc(&x.ref_)
                )
            };
            sess.push(format!(
                r#"<tr><td>{}<div class="small mut">{} · {} · last seen {}</div></td><td>{action}</td></tr>"#,
                esc(if ua.is_empty() { "Unknown browser" } else { &ua }),
                esc(&x.ip),
                esc(&x.method),
                esc(&ago(Some(x.seen), now))
            ));
        }
        let who = if !u.name.is_empty() {
            u.name.clone()
        } else if !u.email.is_empty() {
            u.email.clone()
        } else {
            "Unnamed".into()
        };
        let body = format!(
            concat!(
                r#"<h1>Your account</h1><p class="mut">{who} · {role} of {node}</p>"#,
                r#"<div id="msg" role="alert" aria-live="polite"></div>"#,
                r#"<div class="card"><h2 class="first">Name</h2><div class="row">"#,
                r#"<input id="name" value="{name}" maxlength="120" aria-label="Name">"#,
                r#"<button class="btn inline" data-op="rename">Save</button></div></div>"#,
                r#"<div class="card"><h2 class="first">Ways to sign in</h2>"#,
                r#"<table>{rows}</table><div class="row mt">{adds}</div></div>"#,
                r#"<div class="card"><h2 class="first">Signed-in browsers</h2>"#,
                r#"<table>{sess}</table><div class="row mt">"#,
                r#"<button class="btn inline" data-op="end_others">Sign out everywhere else</button></div></div>"#,
                r#"<form method="post" action="/auth/logout"><button class="btn">Sign out</button></form>"#,
                r#"<p class="small"><a href="/chat">Back to the chat</a>{team}</p>"#
            ),
            who = esc(&who),
            role = if u.role == "owner" { "Owner" } else { "Member" },
            node = esc(&self.node_name),
            name = esc(&u.name),
            rows = rows.concat(),
            adds = adds.concat(),
            sess = sess.concat(),
            team = if u.role == "owner" {
                r#" · <a href="/team">Team</a>"#
            } else {
                ""
            },
        );
        let script = format!("{}{}wire(\"/account\");", ui::PASSKEY_JS, ui::ACCOUNT_JS);
        Ok(ui::page("Your account", &body, &script, 200, false))
    }

    fn account_op(&self, req: &Request) -> Result<Response, SignInError> {
        let Some(me) = &req.user else {
            return Ok(Response::error("sign in first", 401));
        };
        let b = req.json_obj();
        let uid = me.id.as_str();
        match s(&b, "op") {
            "rename" => {
                self.store.rename(uid, &text(&b, "name"))?;
            }
            "unlink" => {
                self.store.unlink(uid, &text(&b, "key"))?;
                self.audit("method_removed", json!({"uid": uid, "key": b.get("key")}));
            }
            "end" => self.store.end_session_ref(uid, &text(&b, "ref"))?,
            "end_others" => {
                self.store.end_sessions(uid, req.session_id.as_deref())?;
            }
            _ => return Ok(Response::error("unknown op", 400)),
        }
        Ok(Response::json(json!({"ok": true}), 200))
    }

    // -- team (owners; also from the machine itself) ---------------------------------------------
    fn owner<'a>(&self, req: &'a Request) -> Option<&'a User> {
        req.user.as_ref().filter(|u| u.role == "owner")
    }

    pub fn team_page(&self, req: &Request) -> Result<Response, SignInError> {
        let Some(me) = self.owner(req) else {
            return Ok(if req.user.is_none() {
                Response::redirect("/auth/login?next=/team")
            } else {
                ui::error_page("The team page is for the node's owners.", 403, "/chat")
            });
        };
        let local = me.id == "local";
        let now = super::now();
        let mut rows = Vec::new();
        for m in self.store.users()? {
            let u = &m.user;
            let is_me = u.id == me.id;
            let opts: String = ["owner", "member"]
                .iter()
                .map(|r| {
                    format!(
                        r#"<option value="{r}"{}>{}</option>"#,
                        if u.role == *r { " selected" } else { "" },
                        if *r == "owner" { "Owner" } else { "Member" }
                    )
                })
                .collect();
            let who = if u.name.is_empty() { &u.email } else { &u.name };
            let sel = format!(
                r#"<select data-op="role" data-uid="{}" aria-label="Role for {}">{opts}</select>"#,
                esc(&u.id),
                esc(who)
            );
            let methods = if m.methods.is_empty() {
                "none".to_string()
            } else {
                m.methods.join(", ")
            };
            let seen = if u.last_seen.is_some_and(|t| t != 0.0) {
                ago(u.last_seen, now)
            } else {
                "never".into()
            };
            rows.push(format!(
                r#"<tr><td>{}{}<div class="small mut">{}</div></td><td>{sel}</td><td class="small">{}</td><td class="small mut">{}</td><td><button class="btn inline" data-op="remove" data-uid="{}">Remove</button></td></tr>"#,
                esc(if u.name.is_empty() { "Unnamed" } else { &u.name }),
                if is_me { " <span class=tag>you</span>" } else { "" },
                esc(&u.email),
                esc(&methods),
                esc(&seen),
                esc(&u.id)
            ));
        }
        let fmt = time::macros::format_description!("[day] [month repr:short] [hour]:[minute] UTC");
        let invites: String = self
            .store
            .invites()?
            .iter()
            .map(|i| {
                let role = if i.role == "owner" { "Owner" } else { "Member" };
                format!(
                    r#"<tr><td>{}</td><td class="small mut">{}</td><td class="small mut">expires {}</td><td><button class="btn inline" data-op="revoke" data-ref="{}">Revoke</button></td></tr>"#,
                    esc(role),
                    esc(&i.note),
                    esc(&utc(i.expires, fmt)),
                    esc(&i.ref_)
                )
            })
            .collect();
        let mut meth = Vec::new();
        for m in &self.methods() {
            meth.push(format!(
                r#"<tr><td>{}</td><td class="small">{}</td><td class="small mut">{}</td></tr>"#,
                esc(m.label()),
                if m.configured() {
                    "ready"
                } else {
                    "not set up"
                },
                if m.edition() == "enterprise" {
                    "Enterprise"
                } else {
                    "Included"
                }
            ));
        }
        for (feature, why) in &super::ee::held_back(&self.cfg, &self.license) {
            meth.push(format!(
                r#"<tr><td>{}</td><td class="small">held back</td><td class="small mut">{}</td></tr>"#,
                esc(&feature.to_uppercase()),
                esc(why)
            ));
        }
        let where_ = if self.public_url.is_empty() {
            "This node is not served to a team yet. On the node, run <code>brahma remote enable --public-url https://… --tls-cert … --tls-key …</code>.".to_string()
        } else {
            format!("Served at <code>{}</code>.", esc(&self.public_url))
        };
        let people = if rows.is_empty() {
            "<tr><td colspan=5 class=mut>No accounts yet. Invite the first person below.</td></tr>"
                .to_string()
        } else {
            rows.concat()
        };
        let body = format!(
            concat!(
                r#"<h1>Team</h1><p class="mut">{where_}</p><div id="msg" role="alert" aria-live="polite"></div>"#,
                r#"<div class="card"><h2 class="first">People</h2>"#,
                r#"<table><tr><th>Name</th><th>Role</th><th>Signs in with</th><th>Last seen</th><th></th></tr>{people}</table></div>"#,
                r#"<div class="card"><h2 class="first">Invite someone</h2>"#,
                r#"<div class="row"><label class="small mut" for="irole">Role</label><select id="irole">"#,
                r#"<option value="member">Member: chat only</option><option value="owner">Owner: everything</option></select>"#,
                r#"<label class="small mut" for="idays">Valid for</label><select id="idays"><option value="1">1 day</option>"#,
                r#"<option value="7" selected>7 days</option><option value="30">30 days</option></select>"#,
                r#"<input id="inote" placeholder="Note (who it is for)" maxlength="120" aria-label="Note">"#,
                r#"<button class="btn inline primary" data-op="invite"{disabled}>Make invite link</button></div>"#,
                r#"<p id="ilink" class="mono mt"></p>"#,
                r#"<p class="small mut">An invite link works once. Send it privately; whoever opens it first gets the account.</p>"#,
                r#"{invites}</div>"#,
                r#"<div class="card"><h2 class="first">Sign-in methods</h2>"#,
                r#"<table>{meth}</table><p class="small mut mt">{lic}</p>"#,
                r#"<p class="small mut">Set them up on the node with <code>brahma remote google</code>, "#,
                r#"<code>brahma remote microsoft</code>, <code>brahma remote saml</code> and <code>brahma remote vc</code> "#,
                r#"(docs/sign-in.md).</p></div>{links}"#
            ),
            where_ = where_,
            people = people,
            disabled = if self.public_url.is_empty() {
                " disabled"
            } else {
                ""
            },
            invites = if invites.is_empty() {
                String::new()
            } else {
                format!("<table>{invites}</table>")
            },
            meth = meth.concat(),
            lic = esc(&self.license.line()),
            links = if local {
                ""
            } else {
                r#"<p class="small"><a href="/account">Your account</a> · <a href="/chat">Chat</a></p>"#
            },
        );
        Ok(ui::page("Team", &body, ui::TEAM_JS, 200, true))
    }

    pub fn team_op(&self, req: &Request) -> Result<Response, SignInError> {
        let Some(owner) = self.owner(req) else {
            return Ok(Response::error(
                "the team page is for the node's owners",
                403,
            ));
        };
        let b = req.json_obj();
        let role = match text(&b, "role") {
            r if r.is_empty() => "member".to_string(),
            r => r,
        };
        match s(&b, "op") {
            "invite" => {
                if self.public_url.is_empty() {
                    return Ok(Response::error(
                        "serve the node to a team first (brahma remote enable)",
                        409,
                    ));
                }
                let days = b
                    .get("days")
                    .and_then(Value::as_f64)
                    .filter(|d| *d != 0.0)
                    .unwrap_or(7.0);
                let token = self
                    .store
                    .create_invite(&role, &owner.id, days, &text(&b, "note"))?;
                self.audit(
                    "invite_created",
                    json!({"by": owner.id, "role": b.get("role")}),
                );
                return Ok(Response::json(
                    json!({"link": format!("{}/auth/invite/{token}", self.public_url)}),
                    200,
                ));
            }
            "revoke" => self.store.revoke_invite(&text(&b, "ref"))?,
            "role" => {
                self.store.set_role(&text(&b, "uid"), &text(&b, "role"))?;
                self.audit(
                    "role_changed",
                    json!({"by": owner.id, "uid": b.get("uid"), "role": b.get("role")}),
                );
            }
            "remove" => {
                self.store.remove_user(&text(&b, "uid"))?;
                self.audit(
                    "account_removed",
                    json!({"by": owner.id, "uid": b.get("uid")}),
                );
            }
            _ => return Ok(Response::error("unknown op", 400)),
        }
        Ok(Response::json(json!({"ok": true}), 200))
    }

    /// On 127.0.0.1 the person at the machine is an owner: the team page works there (to make
    /// the first invite) without anyone signing in. None when the path is not the team page's.
    pub fn local_route(
        &self,
        method: &str,
        uri: &http::Uri,
        headers: &http::HeaderMap,
        body: Vec<u8>,
    ) -> Option<Response> {
        let path = uri.path();
        if path != "/team" && path != "/auth/team" {
            return None;
        }
        let mut req = self.request(method, uri, headers, body, "127.0.0.1");
        req.user = Some(local_owner());
        req.session_id = None;
        let r = if method == "GET" {
            self.team_page(&req)
        } else {
            self.team_op(&req)
        };
        Some(r.unwrap_or_else(|e| Response::error(&e.msg, e.status)))
    }
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// The connection ends after this answer.
fn closing(mut r: Response) -> Response {
    r.headers.push(("Connection".into(), "close".into()));
    r
}

fn audit_to(path: &std::path::Path, lock: &Mutex<()>, event: &str, detail: Value) {
    use std::io::Write as _;
    let mut line = Map::new();
    line.insert("t".into(), (super::now().round() as i64).into());
    line.insert("event".into(), event.into());
    if let Value::Object(d) = detail {
        line.extend(d);
    }
    let _g = lock.lock().unwrap_or_else(|e| e.into_inner());
    let res = (|| -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            super::make_private_dir(dir)?;
        }
        if std::fs::metadata(path).is_ok_and(|m| m.len() > LOG_ROTATE_BYTES) {
            let mut old = path.as_os_str().to_owned();
            old.push(".1");
            std::fs::rename(path, old)?;
        }
        let mut o = std::fs::OpenOptions::new();
        o.append(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            o.mode(0o600);
        }
        writeln!(o.open(path)?, "{}", Value::Object(line))
    })();
    let _ = res; // the log never stops a sign-in
}

// -- the axum Router ---------------------------------------------------------------------------

/// The answer as an HTTP response (Cache-Control: no-store unless it says otherwise).
pub fn to_http(r: Response) -> axum::response::Response {
    let mut b = http::Response::builder()
        .status(r.status)
        .header(http::header::CONTENT_TYPE, r.ctype.as_str());
    if !r
        .headers
        .iter()
        .any(|(k, _)| k.eq_ignore_ascii_case("cache-control"))
    {
        b = b.header(http::header::CACHE_CONTROL, "no-store");
    }
    for (k, v) in &r.headers {
        b = b.header(k.as_str(), v.as_str());
    }
    b.body(axum::body::Body::from(r.body)).unwrap_or_else(|_| {
        let mut e = axum::response::Response::new(axum::body::Body::from("bad response header"));
        *e.status_mut() = http::StatusCode::INTERNAL_SERVER_ERROR;
        e
    })
}

#[derive(Clone)]
struct Gate {
    auth: Arc<Auth>,
    inner: axum::Router,
    proxied: bool,
}

/// The address a request came from (the last X-Forwarded-For hop behind a reverse proxy).
fn client_ip(req: &http::Request<axum::body::Body>, proxied: bool) -> String {
    let peer = req
        .extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|c| c.0.ip().to_string())
        .unwrap_or_default();
    if proxied {
        let fwd = req
            .headers()
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if let Ok(ip) = fwd
            .rsplit(',')
            .next()
            .unwrap_or("")
            .trim()
            .parse::<std::net::IpAddr>()
        {
            return ip.to_string();
        }
    }
    peer
}

async fn gate(
    axum::extract::State(g): axum::extract::State<Gate>,
    req: http::Request<axum::body::Body>,
) -> axum::response::Response {
    use tower::ServiceExt as _;
    let mut res = gated(&g, req).await;
    let h = res.headers_mut();
    if g.auth.secure {
        h.insert(
            http::header::STRICT_TRANSPORT_SECURITY,
            http::HeaderValue::from_static("max-age=31536000"),
        );
    }
    h.insert(
        http::header::X_FRAME_OPTIONS,
        http::HeaderValue::from_static("DENY"),
    );
    h.insert(
        http::header::X_CONTENT_TYPE_OPTIONS,
        http::HeaderValue::from_static("nosniff"),
    );
    h.insert(
        http::header::REFERRER_POLICY,
        http::HeaderValue::from_static("same-origin"),
    );
    return res;

    async fn gated(g: &Gate, req: http::Request<axum::body::Body>) -> axum::response::Response {
        let path = req.uri().path().to_string();
        let post = req.method() == http::Method::POST;
        let ip = client_ip(&req, g.proxied);
        let pass = |mut req: http::Request<axum::body::Body>, u: User| {
            req.extensions_mut().insert(SignedIn(u));
            g.inner.clone().oneshot(req)
        };
        // the installable app's manifest and icons (pages.rs): public bytes, before any check
        if req.method() == http::Method::GET
            && crate::pages::route(&path) == Some(crate::pages::Route::Public)
        {
            return g
                .inner
                .clone()
                .oneshot(req)
                .await
                .unwrap_or_else(|e| match e {});
        }
        if req.headers().contains_key(http::header::AUTHORIZATION) {
            return match g.auth.service_gate(req.headers(), &ip, post, &path) {
                Ok(u) => pass(req, u).await.unwrap_or_else(|e| match e {}),
                Err(r) => to_http(r),
            };
        }
        if !g.auth.same_origin(req.headers(), post, &path) {
            return to_http(closing(Response::error(
                "this request did not come from this site's own pages",
                403,
            )));
        }
        if Auth::owns(&path) {
            let (parts, body) = req.into_parts();
            let declared = parts
                .headers
                .get(http::header::CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok());
            if let Some(n) = declared {
                match n.parse::<usize>() {
                    Ok(n) if n > MAX_AUTH_BODY => {
                        return to_http(closing(Response::error("the request is too large", 413)))
                    }
                    Ok(_) => {}
                    Err(_) => return to_http(closing(Response::error("bad Content-Length", 400))),
                }
            }
            let Ok(bytes) = axum::body::to_bytes(body, MAX_AUTH_BODY).await else {
                return to_http(closing(Response::error("the request is too large", 413)));
            };
            let r = g.auth.request(
                parts.method.as_str(),
                &parts.uri,
                &parts.headers,
                bytes.to_vec(),
                &ip,
            );
            return to_http(g.auth.dispatch(r).await);
        }
        let r = g.auth.request(
            req.method().as_str(),
            req.uri(),
            req.headers(),
            Vec::new(),
            &ip,
        );
        let raw = req
            .uri()
            .path_and_query()
            .map(|p| p.as_str().to_string())
            .unwrap_or_else(|| path.clone());
        match g.auth.admit(&r, &raw) {
            Ok(u) => pass(req, u).await.unwrap_or_else(|e| match e {}),
            Err(resp) => to_http(resp),
        }
    }
}

/// The public listener's Router: the gate, then `inner` (the dashboard) for what it lets through.
pub fn router(auth: Arc<Auth>, inner: axum::Router) -> axum::Router {
    let proxied = auth
        .cfg
        .0
        .get("behind_proxy")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    axum::Router::new().fallback(gate).with_state(Gate {
        auth,
        inner,
        proxied,
    })
}

#[cfg(test)]
#[path = "web_tests.rs"]
mod tests;
