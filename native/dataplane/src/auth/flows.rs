// SPDX-License-Identifier: AGPL-3.0-only
//! Short-lived sign-in state, held in memory: OAuth state and PKCE verifiers, WebAuthn
//! challenges, SAML request ids, wallet requests.
//!
//! Each flow is bound to the browser that started it by a random cookie (FLOW_COOKIE), so a
//! callback carried to another browser (a login CSRF, a forwarded link) finds nothing. Flows are
//! single use unless a step asks to keep one, expire after a few minutes, and are capped in
//! number. A restart forgets them, which only means a half-finished sign-in starts over.

use super::methods::Request;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Mutex;

pub const FLOW_COOKIE: &str = "brahma_flow";
pub const MAX_FLOWS: usize = 5000;

/// Which browser a step must come from.
#[derive(Debug, Clone, Copy)]
pub enum Bind<'a> {
    /// The browser's binding cookie (None, when it sent none, finds nothing).
    Cookie(Option<&'a str>),
    /// A step that cannot carry the cookie (Context::flow_unbound).
    Unbound,
}

struct Flow {
    kind: String,
    bind: String,
    exp: f64,
    data: Map<String, Value>,
}

pub struct FlowStore {
    pub secure: bool,
    max_flows: usize,
    d: Mutex<HashMap<String, Flow>>,
}

impl FlowStore {
    pub fn new(secure: bool) -> Self {
        Self::with_cap(secure, MAX_FLOWS)
    }

    pub fn with_cap(secure: bool, max_flows: usize) -> Self {
        FlowStore {
            secure,
            max_flows,
            d: Mutex::new(HashMap::new()),
        }
    }

    pub fn cookie_name(&self) -> String {
        format!("{}{FLOW_COOKIE}", if self.secure { "__Host-" } else { "" })
    }

    fn sweep(&self, d: &mut HashMap<String, Flow>, now: f64) {
        d.retain(|_, f| f.exp >= now);
        while d.len() >= self.max_flows {
            let oldest = d
                .iter()
                .min_by(|a, b| a.1.exp.total_cmp(&b.1.exp))
                .map(|(k, _)| k.clone());
            match oldest {
                Some(k) => {
                    d.remove(&k);
                }
                None => break,
            }
        }
    }

    pub fn start(
        &self,
        req: &mut Request,
        kind: &str,
        data: Map<String, Value>,
        ttl_s: f64,
    ) -> (String, Vec<(String, String)>) {
        let mut headers = Vec::new();
        let bind = match req.flow_cookie.as_deref() {
            Some(b) if b.len() >= 32 => b.to_string(),
            _ => {
                let b = super::token_urlsafe(32);
                let attrs = format!(
                    "; Path=/; HttpOnly; SameSite=Lax; Max-Age=1800{}",
                    if self.secure { "; Secure" } else { "" }
                );
                headers.push((
                    "Set-Cookie".to_string(),
                    format!("{}={b}{attrs}", self.cookie_name()),
                ));
                req.flow_cookie = Some(b.clone());
                b
            }
        };
        let key = super::token_urlsafe(24);
        let now = super::now();
        let mut d = self.d.lock().unwrap_or_else(|e| e.into_inner());
        self.sweep(&mut d, now);
        d.insert(
            key.clone(),
            Flow {
                kind: kind.into(),
                bind: super::sha256_hex(&bind),
                exp: now + ttl_s,
                data,
            },
        );
        (key, headers)
    }

    pub fn get(
        &self,
        kind: &str,
        key: &str,
        bind: Bind<'_>,
        consume: bool,
    ) -> Option<Map<String, Value>> {
        if key.is_empty() {
            return None;
        }
        let want = match bind {
            Bind::Cookie(Some(b)) if !b.is_empty() => Some(super::sha256_hex(b)),
            Bind::Cookie(_) => return None,
            Bind::Unbound => None,
        };
        let mut d = self.d.lock().unwrap_or_else(|e| e.into_inner());
        let f = d.get(key)?;
        if f.kind != kind || f.exp < super::now() {
            return None;
        }
        if let Some(w) = want {
            if !super::same(&f.bind, &w) {
                return None;
            }
        }
        let data = f.data.clone();
        if consume {
            d.remove(key);
        }
        Some(data)
    }

    pub fn update(&self, kind: &str, key: &str, data: Map<String, Value>) -> bool {
        let mut d = self.d.lock().unwrap_or_else(|e| e.into_inner());
        match d.get_mut(key) {
            Some(f) if f.kind == kind && f.exp >= super::now() => {
                f.data.extend(data);
                true
            }
            _ => false,
        }
    }

    pub fn len(&self) -> usize {
        self.d.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn a_flow_is_single_use_and_bound_to_its_browser() {
        let fs = FlowStore::new(true);
        let mut req = Request::default();
        let (key, cookies) = fs.start(&mut req, "oidc", obj(json!({"nonce": "n"})), 600.0);
        assert_eq!(cookies.len(), 1);
        assert!(cookies[0].1.starts_with("__Host-brahma_flow=") && cookies[0].1.contains("Secure"));
        let mine = req.flow_cookie.clone().unwrap();
        // another browser, no cookie, another kind: nothing
        assert!(fs
            .get(
                "oidc",
                &key,
                Bind::Cookie(Some(&crate::auth::token_urlsafe(32))),
                true
            )
            .is_none());
        assert!(fs.get("oidc", &key, Bind::Cookie(None), true).is_none());
        assert!(fs
            .get("saml", &key, Bind::Cookie(Some(&mine)), true)
            .is_none());
        // kept, then used once (a replay finds nothing)
        assert!(fs
            .get("oidc", &key, Bind::Cookie(Some(&mine)), false)
            .is_some());
        assert_eq!(
            fs.get("oidc", &key, Bind::Cookie(Some(&mine)), true)
                .unwrap()["nonce"],
            "n"
        );
        assert!(fs
            .get("oidc", &key, Bind::Cookie(Some(&mine)), true)
            .is_none());
        // a browser that has a cookie gets no new one
        let (_, again) = fs.start(&mut req, "oidc", Map::new(), 600.0);
        assert!(again.is_empty());
    }

    #[test]
    fn flows_expire_and_are_capped() {
        let fs = FlowStore::with_cap(false, 3);
        let mut req = Request::default();
        let (old, _) = fs.start(&mut req, "k", Map::new(), -1.0);
        assert!(fs.get("k", &old, Bind::Unbound, false).is_none());
        let keys: Vec<_> = (0..5)
            .map(|_| fs.start(&mut req, "k", Map::new(), 600.0).0)
            .collect();
        assert!(fs.len() <= 3);
        assert!(fs
            .get("k", keys.last().unwrap(), Bind::Unbound, false)
            .is_some());
        assert!(fs.update("k", keys.last().unwrap(), obj(json!({"x": 1}))));
        assert!(!fs.update("other", keys.last().unwrap(), Map::new()));
    }
}
