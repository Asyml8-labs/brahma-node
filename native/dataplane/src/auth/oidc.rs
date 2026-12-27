// SPDX-License-Identifier: AGPL-3.0-only
//! Google and Microsoft sign-in (OpenID Connect, authorization code flow with PKCE).
//!
//! The node is a confidential client: the owner registers it with Google and/or Microsoft
//! (docs/sign-in.md) and gives Brahma the client id and secret. The redirect URI to register is
//! <public_url>/auth/google/callback or <public_url>/auth/microsoft/callback.
//!
//! What is checked on the way back: the state belongs to a sign-in this browser started
//! (flows.rs), the code is exchanged with its PKCE verifier, and the ID token is signed by the
//! provider's published key (RS256), names this client as audience, comes from the expected
//! issuer, is in date, and carries the nonce this sign-in sent.
//!
//! Identity keys: google:<sub>, microsoft:<tid>:<oid>. An email address never links a Google or
//! Microsoft sign-in to an existing account; a Microsoft email is not even verified.

use super::jose::{self, JoseError, JwksCache, KeySource};
use super::methods::{
    urlencode, Context, Done, Handled, Identity, Method, Request, Response, SignInError,
};
use super::net::{self, Fetch, NetError};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

pub const PROVIDERS: &[&str] = &["google", "microsoft"];
const GOOGLE_DISCOVERY: &str = "https://accounts.google.com/.well-known/openid-configuration";
const GOOGLE_ISSUERS: &[&str] = &["https://accounts.google.com", "accounts.google.com"];
const MICROSOFT_DISCOVERY: &str =
    "https://login.microsoftonline.com/{tenant}/v2.0/.well-known/openid-configuration";

/// A GUID in lower case, as Microsoft writes tenant and object ids.
pub fn is_guid(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 36
        && b.iter().enumerate().all(|(i, &c)| match i {
            8 | 13 | 18 | 23 => c == b'-',
            _ => c.is_ascii_digit() || (b'a'..=b'f').contains(&c),
        })
}

/// What the providers share: the network, discovery documents (kept a day) and key sets.
pub struct Shared {
    pub fetch: Arc<dyn Fetch>,
    disc: Mutex<HashMap<String, (f64, Value)>>,
    pub jwks: JwksCache,
}

impl Shared {
    pub fn new(fetch: Arc<dyn Fetch>) -> Arc<Self> {
        let f = fetch.clone();
        let jwks = JwksCache::new(Arc::new(move |uri: &str| {
            let f = f.clone();
            let uri = uri.to_string();
            Box::pin(async move { net::get_json(&*f, &uri, None).await.map_err(|e| e.0) })
        }));
        Arc::new(Shared {
            fetch,
            disc: Mutex::new(HashMap::new()),
            jwks,
        })
    }

    pub async fn discovery(&self, url: &str) -> Result<Value, NetError> {
        if let Some((at, doc)) = self.disc.lock().unwrap_or_else(|e| e.into_inner()).get(url) {
            if super::now() - at < 86400.0 {
                return Ok(doc.clone());
            }
        }
        let doc = net::get_json(&*self.fetch, url, None).await?;
        for k in [
            "authorization_endpoint",
            "token_endpoint",
            "jwks_uri",
            "issuer",
        ] {
            if !doc.get(k).is_some_and(Value::is_string) {
                return Err(NetError(format!("{url} has no {k}")));
            }
        }
        self.disc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(url.into(), (super::now(), doc.clone()));
        Ok(doc)
    }
}

pub struct Provider {
    pub id: &'static str,
    pub sec: Map<String, Value>,
    shared: Arc<Shared>,
}

fn s<'a>(m: &'a Map<String, Value>, k: &str) -> &'a str {
    m.get(k).and_then(Value::as_str).unwrap_or("")
}

fn list_lower(m: &Map<String, Value>, k: &str) -> Vec<String> {
    m.get(k)
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_ascii_lowercase)
                .collect()
        })
        .unwrap_or_default()
}

impl Provider {
    pub fn new(id: &'static str, cfg: &super::config::Config, shared: Arc<Shared>) -> Self {
        Provider {
            id,
            sec: cfg.section(id),
            shared,
        }
    }

    fn who(&self) -> &'static str {
        if self.id == "google" {
            "Google"
        } else {
            "Microsoft"
        }
    }

    fn tenant(&self) -> Result<String, SignInError> {
        let t = match s(&self.sec, "tenant") {
            "" => "organizations",
            t => t,
        };
        let named = !t.is_empty()
            && t.bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'.' || c == b'-');
        if !(["common", "organizations", "consumers"].contains(&t) || is_guid(t) || named) {
            return Err(SignInError::bad(
                "the Microsoft tenant setting is not valid",
            ));
        }
        Ok(t.to_string())
    }

    fn disc_url(&self) -> Result<String, SignInError> {
        Ok(if self.id == "microsoft" {
            MICROSOFT_DISCOVERY.replace("{tenant}", &self.tenant()?)
        } else {
            GOOGLE_DISCOVERY.to_string()
        })
    }

    fn redirect_uri(&self, req: &Request) -> String {
        format!("{}/auth/{}/callback", req.public_url, self.id)
    }

    async fn begin(&self, req: &mut Request, ctx: &Context) -> Result<Response, SignInError> {
        let d = self
            .shared
            .discovery(&self.disc_url()?)
            .await
            .map_err(|e| {
                SignInError::new(format!("{} could not be reached: {e}", self.who()), 502)
            })?;
        let verifier = super::token_urlsafe(48);
        let nonce = super::token_urlsafe(24);
        let next = req.q("next").unwrap_or("/chat").to_string();
        let data = json!({"provider": self.id, "verifier": verifier, "nonce": nonce, "next": next});
        let (key, cookies) = ctx.new_flow(
            req,
            "oidc",
            data.as_object().cloned().unwrap_or_default(),
            600.0,
        );
        let challenge = jose::b64e(&Sha256::digest(verifier.as_bytes()));
        let redirect = self.redirect_uri(req);
        let q = urlencode(&[
            ("client_id", s(&self.sec, "client_id")),
            ("response_type", "code"),
            ("scope", "openid email profile"),
            ("redirect_uri", &redirect),
            ("state", &key),
            ("nonce", &nonce),
            ("code_challenge", &challenge),
            ("code_challenge_method", "S256"),
            ("prompt", "select_account"),
        ]);
        let mut r = Response::redirect(&format!(
            "{}?{q}",
            s(
                d.as_object().unwrap_or(&Map::new()),
                "authorization_endpoint"
            )
        ));
        r.headers.extend(cookies);
        Ok(r)
    }

    async fn callback(&self, req: &mut Request, ctx: &Context) -> Result<Done, SignInError> {
        let who = self.who();
        if let Some(e) = req.q("error") {
            let msg = req
                .q("error_description")
                .filter(|d| !d.is_empty())
                .unwrap_or(e)
                .to_string();
            ctx.audit(
                "oidc_failed",
                json!({"provider": self.id, "reason": cut(&msg, 200)}),
            );
            return Err(SignInError::bad(format!(
                "{who} did not sign you in: {}",
                cut(&msg, 300)
            )));
        }
        let state = req.q("state").unwrap_or("").to_string();
        let flow = ctx
            .flow(req, "oidc", &state, true)
            .filter(|f| f.get("provider").and_then(Value::as_str) == Some(self.id))
            .ok_or_else(|| {
                SignInError::bad("This sign-in expired or was started in another browser. Start again from the sign-in page.")
            })?;
        let code = req
            .q("code")
            .filter(|c| !c.is_empty())
            .ok_or_else(|| SignInError::bad(format!("{who} sent no authorization code")))?;
        let res: Result<Map<String, Value>, Failure> = async {
            let d = self.shared.discovery(&self.disc_url()?).await?;
            let form = vec![
                ("grant_type".into(), "authorization_code".into()),
                ("code".into(), code.to_string()),
                ("redirect_uri".into(), self.redirect_uri(req)),
                ("client_id".into(), s(&self.sec, "client_id").into()),
                ("client_secret".into(), s(&self.sec, "client_secret").into()),
                ("code_verifier".into(), s(&flow, "verifier").into()),
            ];
            let tok = net::get_json(
                &*self.shared.fetch,
                d["token_endpoint"].as_str().unwrap_or(""),
                Some(form),
            )
            .await?;
            let Some(id_token) = tok.get("id_token").and_then(Value::as_str) else {
                return Err(Failure::SignIn(SignInError::bad(format!(
                    "{who} sent no ID token"
                ))));
            };
            let jwks_uri = d["jwks_uri"].as_str().unwrap_or("").to_string();
            let header = jose::split(id_token)?.header;
            if header.get("alg").and_then(Value::as_str) != Some("RS256") {
                // refused before any key is fetched, as jose::verify would refuse it
                jose::verify(id_token, KeySource::Jwk(&Value::Null), &["RS256"])?;
            }
            let key = self.shared.jwks.key_for(&jwks_uri, &header).await?;
            let (_, claims) = jose::verify(id_token, KeySource::Jwk(&key), &["RS256"])?;
            self.check_claims(&claims, &d, s(&flow, "nonce"))?;
            Ok(claims)
        }
        .await;
        let claims = match res {
            Ok(c) => c,
            Err(Failure::SignIn(e)) => return Err(e),
            Err(f) => {
                let (msg, status) = match &f {
                    Failure::Net(e) => (e.0.clone(), 502),
                    Failure::Jose(e) => (e.0.clone(), 400),
                    Failure::SignIn(_) => unreachable!(),
                };
                ctx.audit(
                    "oidc_failed",
                    json!({"provider": self.id, "reason": cut(&msg, 200)}),
                );
                return Err(SignInError::new(
                    format!("The {who} sign-in could not be checked: {msg}"),
                    status,
                ));
            }
        };
        Ok(Done {
            identity: self.identity(&claims),
            next: flow
                .get("next")
                .and_then(Value::as_str)
                .unwrap_or("/chat")
                .to_string(),
            flow: Map::new(),
        })
    }

    pub fn check_claims(
        &self,
        c: &Map<String, Value>,
        disc: &Value,
        nonce: &str,
    ) -> Result<(), JoseError> {
        let cid = s(&self.sec, "client_id");
        let aud = c.get("aud");
        let listed = aud.and_then(Value::as_array);
        let ok = aud.and_then(Value::as_str) == Some(cid)
            || listed.is_some_and(|a| a.iter().any(|x| x == cid));
        if !ok {
            return Err(JoseError("the ID token is for another application".into()));
        }
        if listed.is_some_and(|a| a.len() > 1) && c.get("azp").and_then(Value::as_str) != Some(cid)
        {
            return Err(JoseError(
                "the ID token's authorized party is another application".into(),
            ));
        }
        let iss = c.get("iss").and_then(Value::as_str);
        if self.id == "google" {
            if !iss.is_some_and(|i| GOOGLE_ISSUERS.contains(&i)) {
                return Err(JoseError("the ID token is not from Google".into()));
            }
        } else {
            let tid = c.get("tid").and_then(Value::as_str).filter(|t| is_guid(t));
            let Some(tid) = tid else {
                return Err(JoseError("the ID token has no tenant".into()));
            };
            let want = disc
                .get("issuer")
                .and_then(Value::as_str)
                .unwrap_or("")
                .replace("{tenantid}", tid);
            if iss != Some(want.as_str()) {
                return Err(JoseError(
                    "the ID token is not from the expected Microsoft tenant".into(),
                ));
            }
        }
        jose::check_times(c, None, 120.0, true)?;
        if !c
            .get("sub")
            .and_then(Value::as_str)
            .is_some_and(|x| !x.is_empty())
        {
            return Err(JoseError("the ID token names no subject".into()));
        }
        let got = match c.get("nonce") {
            Some(Value::String(n)) => n.clone(),
            Some(Value::Null) | None => String::new(),
            Some(v) => v.to_string(),
        };
        if !super::same(&got, nonce) {
            return Err(JoseError(
                "the ID token does not belong to this sign-in (nonce)".into(),
            ));
        }
        Ok(())
    }

    pub fn identity(&self, c: &Map<String, Value>) -> Identity {
        let str_of = |k: &str| match c.get(k) {
            Some(Value::String(v)) => v.clone(),
            Some(Value::Null) | None => String::new(),
            Some(v) => v.to_string(),
        };
        let name = cut(&str_of("name"), 120);
        if self.id == "google" {
            let verified = matches!(c.get("email_verified"), Some(Value::Bool(true)))
                || c.get("email_verified") == Some(&json!("true"));
            let hd = str_of("hd").to_ascii_lowercase();
            let domains = list_lower(&self.sec, "domains");
            let mut detail = Map::new();
            detail.insert("hd".into(), hd.clone().into());
            return Identity {
                provider: "google".into(),
                key: format!("google:{}", str_of("sub")),
                name,
                email: str_of("email"),
                email_verified: verified,
                auto_join: verified && !hd.is_empty() && domains.contains(&hd),
                detail,
            };
        }
        let tid = str_of("tid");
        let oid = c
            .get("oid")
            .and_then(Value::as_str)
            .filter(|o| is_guid(o))
            .map(str::to_string)
            .unwrap_or_else(|| str_of("sub"));
        let email = match str_of("email") {
            e if !e.is_empty() => e,
            _ => str_of("preferred_username"),
        };
        let mut detail = Map::new();
        detail.insert("tid".into(), tid.clone().into());
        Identity {
            provider: "microsoft".into(),
            key: format!("microsoft:{tid}:{oid}"),
            name,
            email,
            email_verified: false,
            auto_join: list_lower(&self.sec, "tenants").contains(&tid),
            detail,
        }
    }
}

enum Failure {
    Net(NetError),
    Jose(JoseError),
    SignIn(SignInError),
}

impl From<NetError> for Failure {
    fn from(e: NetError) -> Self {
        Failure::Net(e)
    }
}

impl From<JoseError> for Failure {
    fn from(e: JoseError) -> Self {
        Failure::Jose(e)
    }
}

impl From<SignInError> for Failure {
    fn from(e: SignInError) -> Self {
        Failure::SignIn(e)
    }
}

fn cut(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

impl Method for Provider {
    fn id(&self) -> &str {
        self.id
    }

    fn label(&self) -> &str {
        if self.id == "google" {
            "Continue with Google"
        } else {
            "Continue with Microsoft"
        }
    }

    fn start(&self) -> String {
        format!("/auth/{}/start", self.id)
    }

    fn routes(&self) -> Vec<(&'static str, String)> {
        vec![
            ("GET", format!("/auth/{}/start", self.id)),
            ("GET", format!("/auth/{}/callback", self.id)),
        ]
    }

    fn configured(&self) -> bool {
        !s(&self.sec, "client_id").is_empty() && !s(&self.sec, "client_secret").is_empty()
    }

    fn handle<'a>(&'a self, req: &'a mut Request, ctx: &'a Context) -> Handled<'a> {
        Box::pin(async move {
            if req.path.ends_with("/start") {
                Ok(self.begin(req, ctx).await?.into())
            } else {
                Ok(self.callback(req, ctx).await?.into())
            }
        })
    }
}

/// Google and Microsoft, as sign-in methods.
pub fn methods(cfg: &super::config::Config, shared: &Arc<Shared>) -> Vec<Arc<dyn Method>> {
    PROVIDERS
        .iter()
        .map(|&p| Arc::new(Provider::new(p, cfg, shared.clone())) as Arc<dyn Method>)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guids_and_tenants() {
        assert!(is_guid("9188040d-6c67-4c5b-b112-36a304b66dad"));
        assert!(!is_guid("9188040D-6C67-4C5B-B112-36A304B66DAD"));
        assert!(!is_guid("9188040d6c674c5bb11236a304b66dad"));
        let shared = Shared::new(Arc::new(
            Arc::new(super::super::net::tests::Fake::default()),
        ));
        let mut cfg = super::super::config::Config::default();
        for (t, ok) in [
            ("organizations", true),
            ("contoso.onmicrosoft.com", true),
            ("../x?", false),
            ("Bad", false),
        ] {
            cfg.0.insert("microsoft".into(), json!({"tenant": t}));
            assert_eq!(
                Provider::new("microsoft", &cfg, shared.clone())
                    .tenant()
                    .is_ok(),
                ok,
                "{t}"
            );
        }
    }
}
