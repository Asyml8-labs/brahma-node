// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! OpenID for Verifiable Presentations 1.0 (final, 2025): the node as a verifier, cross-device.
//!
//! ```text
//! browser  GET  /auth/vc/start            a flow (nonce, state) and a page with a QR code of
//!                                         openid4vp://?client_id=...&request_uri=...
//! wallet   GET  /auth/vc/request/<key>    the request object (application/oauth-authz-req+jwt);
//!          POST                           the same, for request_uri_method=post (wallet_nonce)
//! wallet   POST /auth/vc/response         direct_post: vp_token and state, verified here
//! browser  GET  /auth/vc/status?f=<key>   waiting | verified | failed, polled by the page
//! browser  GET  /auth/vc/done?f=<key>     the verified identity, handed to web.rs as Done
//! ```
//!
//! The wallet's two requests cannot carry the browser's cookie, so they find the flow unbound
//! (by its key, which is also the OAuth `state`); the browser's status and done steps are bound
//! to the cookie, so a verified presentation signs in only the browser that showed the QR code.
//! A flow is answered once: a second response to the same state is refused, whatever it holds.
//!
//! The request asks with DCQL (section 6), one Credential Query per trusted issuer and format,
//! and a credential_set that any one of them satisfies. The client identifier (section 5.9) is
//! `x509_san_dns:<host>` when the node has a TLS certificate naming its host (the request object
//! is signed with the TLS key, the chain in x5c; the EU reference wallet requires this prefix),
//! else `redirect_uri:<response_uri>` with an unsigned request object (alg none), which the
//! spec allows only for that prefix. cfg["vc"]["client_id_prefix"] forces one.

use super::issuers::{load, Issuer, JWS_ALGS};
use super::{ldp, sdjwt, w3c, Shared, VcResult};
use crate::auth::jose;
use crate::auth::methods::{quote, safe_next, Context, Done, Identity, Outcome, Request, Response};
use crate::auth::ui;
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use rustls::pki_types::PrivateKeyDer;
use rustls::sign::SigningKey;
use rustls::SignatureScheme;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};
use x509_parser::prelude::{FromDer, GeneralName, X509Certificate};

pub const KIND: &str = "vc";
pub const TTL_S: f64 = 600.0;
pub const AUD: &str = "https://self-issued.me/v2";
pub const REQ_TYP: &str = "oauth-authz-req+jwt";
pub const VC_ANY: &str = "https://www.w3.org/2018/credentials#VerifiableCredential";
pub const START: &str = "/auth/vc/start";
pub const REQUEST: &str = "/auth/vc/request/";
pub const RESPONSE: &str = "/auth/vc/response";
pub const STATUS: &str = "/auth/vc/status";
pub const DONE: &str = "/auth/vc/done";

fn short(fmt: &str) -> &'static str {
    match fmt {
        "dc+sd-jwt" => "sdjwt",
        "jwt_vc_json" => "jwtvc",
        _ => "ldpvc",
    }
}

fn default_name(fmt: &str) -> &'static str {
    if fmt == "dc+sd-jwt" {
        "name"
    } else {
        "credentialSubject.name"
    }
}

fn default_email(fmt: &str) -> &'static str {
    if fmt == "dc+sd-jwt" {
        "email"
    } else {
        "credentialSubject.email"
    }
}

// -- the request -----------------------------------------------------------------------------

fn path(p: &str) -> Vec<Value> {
    p.split('.')
        .filter(|x| !x.is_empty())
        .map(|x| {
            if x.bytes().all(|c| c.is_ascii_digit()) {
                x.parse::<u64>()
                    .map(Value::from)
                    .unwrap_or_else(|_| Value::from(x))
            } else {
                Value::from(x)
            }
        })
        .collect()
}

/// The DCQL query, and the format each Credential Query id stands for.
pub fn build_dcql(
    issuers: &[Issuer],
    request_claims: &[String],
) -> (Value, BTreeMap<String, String>) {
    let mut creds = Vec::new();
    let mut queries = BTreeMap::new();
    for (n, iss) in issuers.iter().enumerate() {
        for fmt in &iss.formats {
            let qid = format!("c{n}_{}", short(fmt));
            let mut named: Vec<(String, String)> =
                vec![("subject".into(), iss.subject_path(fmt).into())];
            if !iss.name_claim.is_empty() {
                named.push(("name".into(), iss.name_claim.clone()));
            }
            if !iss.email_claim.is_empty() {
                named.push(("email".into(), iss.email_claim.clone()));
            }
            named.extend(
                request_claims
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (format!("r{i}"), c.clone())),
            );
            let mut claims = Vec::new();
            let mut seen = BTreeSet::new();
            let mut ids: Vec<String> = Vec::new();
            for (cid, p) in named {
                if seen.insert(p.clone()) {
                    claims.push(json!({"id": cid, "path": path(&p)}));
                    ids.push(cid);
                }
            }
            let mut sets: Vec<Vec<String>> = vec![ids.clone()];
            for s in [vec!["subject", "name"], vec!["subject"]] {
                let s: Vec<String> = s.into_iter().map(String::from).collect();
                if s.iter().all(|x| ids.contains(x)) && s != ids && !sets.contains(&s) {
                    sets.push(s);
                }
            }
            let meta = if fmt == "dc+sd-jwt" {
                json!({"vct_values": iss.types})
            } else if iss.types.is_empty() {
                json!({"type_values": [[VC_ANY]]})
            } else {
                json!({"type_values": iss.types.iter().map(|t| vec![t]).collect::<Vec<_>>()})
            };
            let mut q = json!({"id": qid, "format": fmt, "meta": meta, "claims": claims});
            if sets.len() > 1 {
                q["claim_sets"] = json!(sets);
            }
            creds.push(q);
            queries.insert(qid, fmt.clone());
        }
    }
    let options: Vec<Value> = creds.iter().map(|q| json!([q["id"]])).collect();
    (
        json!({"credentials": creds, "credential_sets": [{"options": options, "required": true}]}),
        queries,
    )
}

pub fn formats_supported(fmts: &BTreeSet<String>) -> Value {
    let mut out = Map::new();
    if fmts.contains("dc+sd-jwt") {
        out.insert(
            "dc+sd-jwt".into(),
            json!({"sd-jwt_alg_values": JWS_ALGS, "kb-jwt_alg_values": JWS_ALGS}),
        );
    }
    if fmts.contains("jwt_vc_json") {
        out.insert("jwt_vc_json".into(), json!({"alg_values": JWS_ALGS}));
    }
    if fmts.contains("ldp_vc") {
        out.insert(
            "ldp_vc".into(),
            json!({"proof_type_values": ["DataIntegrityProof"], "cryptosuite_values": ldp::CRYPTOSUITES}),
        );
    }
    Value::Object(out)
}

/// The node's TLS key, ready to sign a request object.
#[derive(Clone)]
pub struct TlsSigner {
    key: Arc<dyn SigningKey>,
    pub alg: &'static str,
    pub x5c: Vec<String>,
}

impl TlsSigner {
    fn sign(&self, data: &[u8]) -> VcResult<Vec<u8>> {
        let schemes = [
            SignatureScheme::ECDSA_NISTP256_SHA256,
            SignatureScheme::ECDSA_NISTP384_SHA384,
            SignatureScheme::ED25519,
            SignatureScheme::RSA_PSS_SHA256,
        ];
        let signer = self.key.choose_scheme(&schemes).ok_or_else(|| {
            super::err("the TLS key is of a type that cannot sign a request object")
        })?;
        let sig = signer
            .sign(data)
            .map_err(|e| super::err(format!("the TLS key cannot sign: {e}")))?;
        let size = match self.alg {
            "ES256" => 32,
            "ES384" => 48,
            _ => return Ok(sig),
        };
        crate::auth::der::ecdsa_fixed(&sig, size)
            .ok_or_else(|| super::err("the TLS key signed something that is not ECDSA"))
    }
}

type Stamp = (
    String,
    String,
    Option<std::time::SystemTime>,
    Option<std::time::SystemTime>,
    String,
);
type Loaded = Result<Option<TlsSigner>, String>;
static TLS_CACHE: Mutex<Option<(Stamp, Loaded)>> = Mutex::new(None);

/// The DER of the secp521r1 curve OID (1.3.132.0.35), as a P-521 key file carries it.
const P521_OID: [u8; 7] = [0x06, 0x05, 0x2b, 0x81, 0x04, 0x00, 0x23];

/// What to tell the operator about a TLS key this node cannot sign with.
fn unusable_key(key_p: &str, der: &[u8]) -> String {
    let what = if der.windows(P521_OID.len()).any(|w| w == P521_OID) {
        "a P-521 key, which rustls cannot use"
    } else {
        "of a type this node cannot use"
    };
    format!(
        "the TLS key {key_p} is {what}; make the certificate with a P-256, P-384, RSA or \
         Ed25519 key"
    )
}

/// The signer for a certificate that names `host` (None when it doesn't). A key this node
/// cannot sign with is an error, not a quiet fall back to redirect_uri.
fn load_signer(cert_p: &str, key_p: &str, host: &str) -> Loaded {
    let Some(chain) = std::fs::File::open(cert_p).ok().and_then(|f| {
        rustls_pemfile::certs(&mut std::io::BufReader::new(f))
            .collect::<Result<Vec<_>, _>>()
            .ok()
    }) else {
        return Ok(None);
    };
    let chain: Vec<Vec<u8>> = chain.into_iter().map(|c| c.as_ref().to_vec()).collect();
    let Some(key) = std::fs::File::open(key_p)
        .ok()
        .and_then(|f| rustls_pemfile::private_key(&mut std::io::BufReader::new(f)).ok())
        .flatten()
    else {
        return Ok(None);
    };
    let key: PrivateKeyDer<'static> = key;
    let Some(leaf) = chain
        .first()
        .and_then(|c| X509Certificate::from_der(c).ok())
        .map(|(_, l)| l)
    else {
        return Ok(None);
    };
    let names_host = matches!(leaf.subject_alternative_name(), Ok(Some(san))
        if san.value.general_names.iter().any(|n| matches!(n, GeneralName::DNSName(d) if *d == host)));
    let der = key.secret_der().to_vec();
    let Ok(key) = rustls::crypto::ring::sign::any_supported_type(&key) else {
        return Err(unusable_key(key_p, &der));
    };
    let alg = match key.algorithm() {
        rustls::SignatureAlgorithm::ED25519 => "EdDSA",
        rustls::SignatureAlgorithm::RSA => "PS256",
        rustls::SignatureAlgorithm::ECDSA
            if key
                .choose_scheme(&[SignatureScheme::ECDSA_NISTP256_SHA256])
                .is_some() =>
        {
            "ES256"
        }
        rustls::SignatureAlgorithm::ECDSA
            if key
                .choose_scheme(&[SignatureScheme::ECDSA_NISTP384_SHA384])
                .is_some() =>
        {
            "ES384"
        }
        _ => return Err(unusable_key(key_p, &der)),
    };
    Ok(names_host.then(|| TlsSigner {
        key,
        alg,
        x5c: chain.iter().map(|c| STANDARD.encode(c)).collect(),
    }))
}

/// The signer for the node's TLS certificate, if it names `host`; an error when the key is one
/// this node cannot sign with (P-521).
pub fn tls_signer(cfg: &crate::auth::config::Config, host: &str) -> Loaded {
    let (cert_p, key_p) = (cfg.str("tls_cert"), cfg.str("tls_key"));
    if cert_p.is_empty() || key_p.is_empty() {
        return Ok(None);
    }
    let mtime = |p: &str| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let (cm, km) = (mtime(cert_p), mtime(key_p));
    if cm.is_none() || km.is_none() {
        return Ok(None);
    }
    let stamp: Stamp = (cert_p.into(), key_p.into(), cm, km, host.into());
    let mut cache = TLS_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((s, got)) = cache.as_ref() {
        if *s == stamp {
            return got.clone();
        }
    }
    let got = load_signer(cert_p, key_p, host);
    *cache = Some((stamp, got.clone()));
    got
}

fn host_of(url: &str) -> String {
    let rest = url.split_once("://").map(|x| x.1).unwrap_or(url);
    let auth = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = auth.rsplit('@').next().unwrap_or("");
    let host = if hostport.starts_with('[') {
        hostport
            .split(']')
            .next()
            .unwrap_or("")
            .trim_start_matches('[')
    } else {
        hostport.split(':').next().unwrap_or("")
    };
    host.to_ascii_lowercase()
}

/// (client_id, prefix) for this node.
pub fn client_identity(
    cfg: &crate::auth::config::Config,
    public_url: &str,
) -> VcResult<(String, &'static str)> {
    let response_uri = format!("{public_url}{RESPONSE}");
    let host = host_of(public_url);
    let vc = cfg.section("vc");
    let want = vc
        .get("client_id_prefix")
        .and_then(Value::as_str)
        .unwrap_or("auto");
    // redirect_uri never signs, so only the modes that use the TLS key look at it
    if (want == "auto" || want == "x509_san_dns")
        && tls_signer(cfg, &host).map_err(super::err)?.is_some()
    {
        return Ok((format!("x509_san_dns:{host}"), "x509_san_dns"));
    }
    if want == "x509_san_dns" {
        return super::fail(format!(
            "client_id_prefix is x509_san_dns, but tls_cert/tls_key are missing or the certificate \
             does not name {host}"
        ));
    }
    Ok((format!("redirect_uri:{response_uri}"), "redirect_uri"))
}

fn b64_json(v: &Value) -> String {
    jose::b64e(v.to_string().as_bytes())
}

pub fn request_object(
    cfg: &crate::auth::config::Config,
    flow: &Map<String, Value>,
    state: &str,
    wallet_nonce: Option<&str>,
    now: f64,
) -> VcResult<String> {
    let now = now as i64;
    let s = |k: &str| flow.get(k).cloned().unwrap_or(Value::Null);
    let fmts: BTreeSet<String> = flow
        .get("queries")
        .and_then(Value::as_object)
        .map(|q| {
            q.values()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    let mut payload = json!({"aud": AUD, "client_id": s("client_id"), "response_type": "vp_token",
        "response_mode": "direct_post", "response_uri": s("response_uri"), "nonce": s("nonce"),
        "state": state, "dcql_query": s("dcql"),
        "client_metadata": {"vp_formats_supported": formats_supported(&fmts)},
        "iat": now, "exp": now + TTL_S as i64});
    if let Some(w) = wallet_nonce.filter(|w| !w.is_empty()) {
        payload["wallet_nonce"] = json!(w);
    }
    if flow.get("prefix").and_then(Value::as_str) == Some("x509_san_dns") {
        let cid = flow.get("client_id").and_then(Value::as_str).unwrap_or("");
        let host = cid.split_once(':').map(|x| x.1).unwrap_or("");
        let Some(signer) = tls_signer(cfg, host).map_err(super::err)? else {
            return super::fail(
                "the TLS certificate changed since this sign-in started; start again",
            );
        };
        let head = b64_json(&json!({"alg": signer.alg, "typ": REQ_TYP, "x5c": signer.x5c}));
        let input = format!("{head}.{}", b64_json(&payload));
        let sig = signer.sign(input.as_bytes())?;
        return Ok(format!("{input}.{}", jose::b64e(&sig)));
    }
    // redirect_uri: the one case the spec allows an unsigned request object (alg none).
    Ok(format!(
        "{}.{}.",
        b64_json(&json!({"alg": "none", "typ": REQ_TYP})),
        b64_json(&payload)
    ))
}

// -- the response ----------------------------------------------------------------------------

pub fn claim<'a>(doc: &'a Value, p: &str) -> Option<&'a Value> {
    let mut node = doc;
    for step in path(p) {
        if let (Value::Array(a), false) = (node, step.is_u64()) {
            if a.len() == 1 {
                node = &a[0];
            }
        }
        node = match (node, &step) {
            (Value::Object(o), Value::String(k)) => o.get(k)?,
            (Value::Array(a), Value::Number(i)) => a.get(i.as_u64()? as usize)?,
            _ => return None,
        };
    }
    Some(node)
}

fn first_str(doc: &Value, paths: &[&str]) -> String {
    paths
        .iter()
        .filter_map(|p| claim(doc, p).and_then(Value::as_str))
        .map(str::trim)
        .find(|v| !v.is_empty())
        .unwrap_or("")
        .to_string()
}

pub fn identify(
    issuer: &Issuer,
    claims: &Map<String, Value>,
    ctype: &str,
    fmt: &str,
) -> VcResult<Identity> {
    let doc = Value::Object(claims.clone());
    let p = issuer.subject_path(fmt);
    let subject = match claim(&doc, p) {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) if n.is_i64() || n.is_u64() => n.to_string(),
        _ => {
            return super::fail(format!(
                "the credential does not carry {p}, the claim this node recognises you by"
            ))
        }
    };
    let name_paths: Vec<&str> = if issuer.name_claim.is_empty() {
        vec![default_name(fmt)]
    } else {
        vec![&issuer.name_claim]
    };
    let mut name = first_str(&doc, &name_paths);
    if name.is_empty() && fmt == "dc+sd-jwt" && issuer.name_claim.is_empty() {
        name = [
            first_str(&doc, &["given_name"]),
            first_str(&doc, &["family_name"]),
        ]
        .into_iter()
        .filter(|x| !x.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    }
    let email_paths: Vec<&str> = if issuer.email_claim.is_empty() {
        vec![default_email(fmt)]
    } else {
        vec![&issuer.email_claim]
    };
    let mut detail = Map::new();
    detail.insert("issuer".into(), json!(issuer.id));
    detail.insert("type".into(), json!(ctype));
    detail.insert("format".into(), json!(fmt));
    Ok(Identity {
        provider: "vc".into(),
        key: format!("vc:{}:{subject}", issuer.id),
        name,
        email: first_str(&doc, &email_paths),
        email_verified: false,
        detail,
        auto_join: issuer.auto_join,
    })
}

async fn verify_one(
    sh: &Shared,
    fmt: &str,
    pres: &Value,
    issuers: &[Issuer],
    nonce: &str,
    client_id: &str,
    now: f64,
) -> VcResult<(Issuer, Map<String, Value>, String)> {
    match fmt {
        "dc+sd-jwt" => sdjwt::verify(sh, pres, issuers, nonce, client_id, now).await,
        "jwt_vc_json" => w3c::verify_jwt_vp(sh, pres, issuers, nonce, client_id, now).await,
        _ => ldp::verify_ldp_vp(sh, pres, issuers, nonce, client_id, now).await,
    }
}

/// Every presentation in vp_token verified; the identity from the first.
pub async fn verify_vp_token(
    sh: &Shared,
    raw: &str,
    flow: &Map<String, Value>,
    issuers: &[Issuer],
    now: f64,
) -> VcResult<Identity> {
    let token: Option<Map<String, Value>> = serde_json::from_str::<Value>(raw)
        .ok()
        .and_then(|v| v.as_object().cloned())
        .filter(|o| !o.is_empty());
    let Some(token) = token else {
        return super::fail("vp_token is not a JSON object keyed by credential query id");
    };
    let queries = flow.get("queries").and_then(Value::as_object);
    let nonce = flow.get("nonce").and_then(Value::as_str).unwrap_or("");
    let client_id = flow.get("client_id").and_then(Value::as_str).unwrap_or("");
    let mut found = None;
    for (qid, items) in &token {
        let Some(fmt) = queries.and_then(|q| q.get(qid)).and_then(Value::as_str) else {
            return super::fail(format!(
                "vp_token answers '{qid}', which this request did not ask for"
            ));
        };
        let list = match items {
            Value::Array(a) => a.clone(),
            v => vec![v.clone()],
        };
        for pres in &list {
            let (issuer, claims, ctype) = verify_one(sh, fmt, pres, issuers, nonce, client_id, now)
                .await
                .map_err(|e| match e {
                    super::VcError::Jose(m) => {
                        super::err(format!("a {fmt} presentation is malformed: {m}"))
                    }
                    e => e,
                })?;
            if found.is_none() {
                found = Some(identify(&issuer, &claims, &ctype, fmt)?);
            }
        }
    }
    found.ok_or_else(|| super::err("vp_token holds no presentation"))
}

// -- handlers --------------------------------------------------------------------------------

fn qr_svg(url: &str) -> String {
    super::qr::svg(url, "QR code for your wallet").unwrap_or_default()
}

pub fn page(url: &str, key: &str, labels: &[String], node: &str) -> Response {
    let who = labels
        .iter()
        .map(|x| ui::esc(x))
        .collect::<Vec<_>>()
        .join(", ");
    let body = format!(
        "<h1>Sign in with your wallet</h1>\
         <p class=\"mut\">Scan this with your wallet app and share your credential from {who} \
         to sign in to {}.</p>\
         <div class=\"card\"><div class=\"qr\">{}</div>\
         <a class=\"btn primary\" href=\"{}\">Open wallet on this device</a>\
         <p id=\"vc-status\" class=\"mut\" role=\"status\" aria-live=\"polite\">Waiting for your wallet.</p></div>\
         <p class=\"small\"><a href=\"/auth/login\">Use another way to sign in</a></p>",
        ui::esc(node),
        qr_svg(url),
        ui::esc(url)
    );
    let script = format!(
        "(function(){{var k={},el=document.getElementById('vc-status'),stop=false;\
         function poll(){{if(stop)return;fetch('/auth/vc/status?f='+encodeURIComponent(k),\
         {{credentials:'same-origin',cache:'no-store'}}).then(function(r){{return r.json();}}).then(function(s){{\
         if(s.state==='verified'){{stop=true;el.textContent='Verified. Signing you in.';\
         location.assign('/auth/vc/done?f='+encodeURIComponent(k));}}\
         else if(s.state==='failed'){{stop=true;el.className='err';el.textContent=s.error||'The wallet sign-in failed.';}}\
         else{{setTimeout(poll,1500);}}}}).catch(function(){{setTimeout(poll,4000);}});}}\
         setTimeout(poll,1500);}})();",
        ui::js_literal(&json!(key))
    );
    ui::page("Sign in with your wallet", &body, &script, 200, false)
}

pub fn start(req: &mut Request, ctx: &Context) -> Response {
    let issuers = match load(&ctx.cfg) {
        Ok(i) if i.is_empty() => {
            return ui::error_page(
                "Wallet sign-in is not set up on this node.",
                404,
                "/auth/login",
            )
        }
        Ok(i) => i,
        Err(e) => {
            return ui::error_page(
                &format!("Wallet sign-in is set up wrong: {e}"),
                500,
                "/auth/login",
            )
        }
    };
    let (client_id, prefix) = match client_identity(&ctx.cfg, &req.public_url) {
        Ok(c) => c,
        Err(e) => {
            return ui::error_page(
                &format!("Wallet sign-in is set up wrong: {e}"),
                500,
                "/auth/login",
            )
        }
    };
    let vc = ctx.cfg.section("vc");
    let extra: Vec<String> = vc
        .get("request_claims")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|c| {
                    c.as_str()
                        .map(String::from)
                        .unwrap_or_else(|| c.to_string())
                })
                .collect()
        })
        .unwrap_or_default();
    let (dcql, queries) = build_dcql(&issuers, &extra);
    let mut data = Map::new();
    data.insert("nonce".into(), json!(crate::auth::token_urlsafe(32)));
    data.insert("next".into(), json!(safe_next(req.q("next"), "/chat")));
    data.insert("client_id".into(), json!(client_id));
    data.insert("prefix".into(), json!(prefix));
    data.insert(
        "response_uri".into(),
        json!(format!("{}{RESPONSE}", req.public_url)),
    );
    data.insert("dcql".into(), dcql);
    data.insert("queries".into(), json!(queries));
    let (key, cookies) = ctx.new_flow(req, KIND, data, TTL_S);
    let request_uri = format!("{}{REQUEST}{key}", req.public_url);
    let scheme = vc
        .get("wallet_scheme")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("openid4vp://");
    let url = format!(
        "{scheme}?client_id={}&request_uri={}",
        quote(&client_id, ""),
        quote(&request_uri, "")
    );
    let labels: BTreeSet<String> = issuers.iter().map(|i| i.label.clone()).collect();
    let mut r = page(
        &url,
        &key,
        &labels.into_iter().collect::<Vec<_>>(),
        &ctx.node_name,
    );
    r.headers.extend(cookies);
    r
}

fn text(status: u16, msg: &str) -> Response {
    Response {
        status,
        body: msg.as_bytes().to_vec(),
        ctype: "text/plain; charset=utf-8".into(),
        headers: vec![],
    }
}

pub fn request(req: &mut Request, ctx: &Context) -> Response {
    let key = req.path.strip_prefix(REQUEST).unwrap_or("").to_string();
    let flow = ctx.flow_unbound(KIND, &key, false);
    let Some(flow) = flow.filter(|f| !f.get("answered").is_some_and(|a| a.as_bool() == Some(true)))
    else {
        return text(404, "This sign-in request has expired or was already used.");
    };
    let wallet_nonce = (req.method == "POST")
        .then(|| req.form().get("wallet_nonce").cloned())
        .flatten();
    match request_object(
        &ctx.cfg,
        &flow,
        &key,
        wallet_nonce.as_deref(),
        crate::auth::now(),
    ) {
        Ok(obj) => Response {
            status: 200,
            body: obj.into_bytes(),
            ctype: "application/oauth-authz-req+jwt".into(),
            headers: vec![("Cache-Control".into(), "no-store".into())],
        },
        Err(e) => text(500, &e.to_string()),
    }
}

static ANSWER: Mutex<()> = Mutex::new(());

fn upd(ctx: &Context, state: &str, k: &str, v: Value) {
    let mut m = Map::new();
    m.insert(k.into(), v);
    ctx.update_flow(KIND, state, m);
}

pub async fn response(sh: &Shared, req: &mut Request, ctx: &Context) -> Response {
    let form = req.form();
    let state = form.get("state").cloned().unwrap_or_default();
    let flow = {
        let _one = ANSWER.lock().unwrap_or_else(|e| e.into_inner()); // one answer per flow, even when two race
        let Some(flow) = ctx.flow_unbound(KIND, &state, false) else {
            return Response::json(
                json!({"error": "invalid_request", "error_description": "unknown or expired state"}),
                400,
            );
        };
        if flow
            .get("answered")
            .is_some_and(|a| a.as_bool() == Some(true))
        {
            ctx.audit(
                "vc.refused",
                json!({"reason": "a second response to the same request"}),
            );
            return Response::json(
                json!({"error": "invalid_request", "error_description": "this request was already answered"}),
                400,
            );
        }
        upd(ctx, &state, "answered", json!(true));
        flow
    };
    if let Some(e) = form.get("error").filter(|e| !e.is_empty()) {
        let d = form
            .get("error_description")
            .filter(|d| !d.is_empty())
            .unwrap_or(e);
        let msg = format!("The wallet did not share a credential: {d}");
        upd(ctx, &state, "error", json!(msg));
        ctx.audit("vc.refused", json!({"reason": msg}));
        return Response::json(json!({}), 200);
    }
    let got = match load(&ctx.cfg) {
        Ok(issuers) => {
            let raw = form.get("vp_token").cloned().unwrap_or_default();
            let now = crate::auth::now();
            ldp::with_contexts(&ctx.cfg, verify_vp_token(sh, &raw, &flow, &issuers, now)).await
        }
        Err(e) => Err(e),
    };
    match got {
        Ok(ident) => {
            let result = json!({"provider": ident.provider, "key": ident.key, "name": ident.name,
                "email": ident.email, "email_verified": ident.email_verified,
                "detail": ident.detail, "auto_join": ident.auto_join});
            upd(ctx, &state, "result", result);
            ctx.audit(
                "vc.verified",
                json!({"key": ident.key, "issuer": ident.detail.get("issuer"), "format": ident.detail.get("format")}),
            );
            Response::json(json!({}), 200)
        }
        Err(e) => {
            let msg = e.to_string();
            upd(
                ctx,
                &state,
                "error",
                json!(format!("The credential was not accepted: {msg}")),
            );
            ctx.audit("vc.refused", json!({"reason": msg}));
            Response::json(
                json!({"error": "invalid_request", "error_description": msg}),
                400,
            )
        }
    }
}

pub fn status(req: &mut Request, ctx: &Context) -> Response {
    let Some(flow) = ctx.flow(req, KIND, req.q("f").unwrap_or(""), false) else {
        return Response::json(
            json!({"state": "failed", "error": "This sign-in has expired or was started in another browser. Start again."}),
            404,
        );
    };
    if flow.contains_key("result") {
        return Response::json(json!({"state": "verified"}), 200);
    }
    if let Some(e) = flow.get("error") {
        return Response::json(json!({"state": "failed", "error": e}), 200);
    }
    Response::json(json!({"state": "waiting"}), 200)
}

pub fn done(req: &mut Request, ctx: &Context) -> Outcome {
    let key = req.q("f").unwrap_or("").to_string();
    let Some(flow) = ctx.flow(req, KIND, &key, false) else {
        return ui::error_page(
            "This sign-in has expired or was started in another browser. Start again.",
            400,
            "/auth/login",
        )
        .into();
    };
    if !flow.contains_key("result") && !flow.contains_key("error") {
        return ui::error_page("Your wallet has not answered yet.", 409, START).into();
    }
    let Some(flow) = ctx.flow(req, KIND, &key, true) else {
        return ui::error_page("This sign-in was already finished.", 400, "/auth/login").into();
    };
    if let Some(e) = flow.get("error") {
        return ui::error_page(
            e.as_str().unwrap_or("The wallet sign-in failed."),
            400,
            "/auth/login",
        )
        .into();
    }
    let r = flow.get("result").cloned().unwrap_or(Value::Null);
    let s = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    Done {
        identity: Identity {
            provider: s("provider"),
            key: s("key"),
            name: s("name"),
            email: s("email"),
            email_verified: r
                .get("email_verified")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            detail: r
                .get("detail")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default(),
            auto_join: r.get("auto_join").and_then(Value::as_bool).unwrap_or(false),
        },
        next: flow
            .get("next")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .unwrap_or("/chat")
            .to_string(),
        flow: Map::new(),
    }
    .into()
}
