// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Verifiable Credentials sign-in: a person signs in by presenting a credential from a wallet
//! (port of brahma/ee/vc).
//!
//! The node is a verifier. It asks with OpenID for Verifiable Presentations 1.0
//! (openid4vp.rs), and trusts a credential only when an issuer listed in the config signed it,
//! it is still valid and not revoked, and the person presenting it proves they hold it.
//!
//! ```text
//! openid4vp.rs  OpenID4VP 1.0: DCQL, vp_token, direct_post, request_uri (GET or POST),
//!               client identifier prefixes x509_san_dns and redirect_uri
//! sdjwt.rs      SD-JWT (RFC 9901) and SD-JWT VC: format dc+sd-jwt
//! w3c.rs        W3C VC Data Model 1.1 and 2.0, VC-JWT and VC-JOSE-COSE: format jwt_vc_json
//! ldp.rs        W3C VC Data Integrity (ldp_vc): eddsa-rdfc-2022, ecdsa-rdfc-2019 (P-256)
//! jsonld/       JSON-LD 1.1 expansion, toRdf and RDFC-1.0, for ldp.rs
//! dids.rs       did:key, did:jwk, did:web
//! issuers.rs    the trusted issuers in cfg["vc"], their keys (pinned, metadata, DID, x5c)
//! status.rs     IETF Token Status List, W3C Bitstring Status List
//! ```
//!
//! The config is cfg["vc"], as brahma/ee/vc/__init__.py describes it. The identity is
//! "vc:<issuer id>:<subject>"; the email a credential carries is never treated as verified.

pub mod dids;
mod inflate;
pub mod issuers;
pub mod jsonld;
pub mod ldp;
pub mod openid4vp;
mod qr;
pub mod sdjwt;
pub mod status;
pub mod w3c;

use crate::auth::jose::{JoseError, JwksCache};
use crate::auth::methods::{Context, Handled, Method, Request};
use crate::auth::net::{self, Fetch};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Clock skew allowed on iat, nbf and exp.
pub const LEEWAY_S: f64 = 60.0;

/// Why a credential or presentation was refused. `Jose` is a token that does not parse, which
/// the caller may name more precisely.
#[derive(Debug, Clone, PartialEq)]
pub enum VcError {
    Fail(String),
    Jose(String),
}

impl std::fmt::Display for VcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VcError::Fail(m) | VcError::Jose(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for VcError {}

pub type VcResult<T> = Result<T, VcError>;

pub fn err(msg: impl Into<String>) -> VcError {
    VcError::Fail(msg.into())
}

pub fn fail<T>(msg: impl Into<String>) -> VcResult<T> {
    Err(err(msg))
}

pub fn from_jose(e: JoseError) -> VcError {
    VcError::Jose(e.0)
}

/// A value as Python's repr() shows it in the messages brahma/ee/vc gives: None when missing,
/// strings in single quotes, anything else as JSON.
pub fn repr(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(other) => other.to_string(),
    }
}

/// What the wallet sign-in keeps between requests: the fetcher and its caches (issuer
/// metadata, did:web documents, JWKS).
pub struct Shared {
    pub fetch: Arc<dyn Fetch>,
    pub jwks: JwksCache,
    pub meta: Mutex<HashMap<String, (f64, Value)>>,
    pub web: Mutex<HashMap<String, (f64, Value)>>,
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
            jwks,
            meta: Mutex::new(HashMap::new()),
            web: Mutex::new(HashMap::new()),
        })
    }
}

/// The "Sign in with a digital wallet" button and its six routes.
pub struct Vc {
    shared: Arc<Shared>,
}

impl Method for Vc {
    fn id(&self) -> &str {
        "vc"
    }

    fn label(&self) -> &str {
        "Sign in with a digital wallet"
    }

    fn start(&self) -> String {
        openid4vp::START.into()
    }

    fn routes(&self) -> Vec<(&'static str, String)> {
        use openid4vp::{DONE, REQUEST, RESPONSE, START, STATUS};
        vec![
            ("GET", START.into()),
            ("GET", REQUEST.into()), // a trailing / matches /auth/vc/request/<key>
            ("POST", REQUEST.into()),
            ("POST", RESPONSE.into()),
            ("GET", STATUS.into()),
            ("GET", DONE.into()),
        ]
    }

    fn configured(&self) -> bool {
        true
    }

    fn edition(&self) -> &str {
        "enterprise"
    }

    fn kind(&self) -> &str {
        "wallet"
    }

    fn handle<'a>(&'a self, req: &'a mut Request, ctx: &'a Context) -> Handled<'a> {
        Box::pin(async move {
            let path = req.path.clone();
            Ok(match (req.method.as_str(), path.as_str()) {
                ("GET", openid4vp::START) => openid4vp::start(req, ctx).into(),
                (_, p) if p.starts_with(openid4vp::REQUEST) => openid4vp::request(req, ctx).into(),
                ("POST", openid4vp::RESPONSE) => {
                    openid4vp::response(&self.shared, req, ctx).await.into()
                }
                ("GET", openid4vp::STATUS) => openid4vp::status(req, ctx).into(),
                _ => openid4vp::done(req, ctx),
            })
        })
    }
}

/// The wallet sign-in method, when at least one issuer is trusted. A config that is set up but
/// wrong still shows the button: the start page says why.
pub fn methods(cfg: &crate::auth::config::Config, shared: &Arc<Shared>) -> Vec<Arc<dyn Method>> {
    match issuers::load(cfg) {
        Ok(v) if v.is_empty() => vec![],
        _ => vec![Arc::new(Vc {
            shared: shared.clone(),
        }) as Arc<dyn Method>],
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
