// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Trusted issuers and their keys.
//!
//! A credential is only as good as the issuer that signed it, so an issuer is trusted only when
//! the node's config lists it (cfg["vc"]["issuers"]), matched exactly by its `iss` URL or its
//! DID. Its keys come from the first of these that the config or the credential offers:
//!
//! ```text
//! keys        JWKs written into the config: nothing is fetched, nothing else is accepted
//! x5c_roots   the JWS carries an x5c chain that must end at one of these PEM roots, and the
//!             leaf must name the issuer (a dNSName for its host, or a URI equal to it)
//! a DID       the issuer is a DID; the JWS "kid" (or the proof's verificationMethod) is a DID
//!             URL of that DID, resolved by dids.rs
//! metadata    an https issuer publishes /.well-known/jwt-vc-issuer (SD-JWT VC, section 5)
//!             with "jwks" or "jwks_uri", and that document must name the issuer
//! ```

use super::{dids, fail, repr, Shared, VcResult};
use crate::auth::der;
use crate::auth::jose::{self, KeySource, Object, PublicKey};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::Value;
use x509_parser::prelude::{FromDer, GeneralName, X509Certificate};

pub const FORMATS: [&str; 3] = ["dc+sd-jwt", "jwt_vc_json", "ldp_vc"];
pub const JWS_ALGS: [&str; 11] = [
    "ES256", "ES384", "ES512", "EdDSA", "Ed25519", "PS256", "PS384", "PS512", "RS256", "RS384",
    "RS512",
];
pub const META_TTL_S: f64 = 3600.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Issuer {
    pub id: String,
    pub label: String,
    pub formats: Vec<String>,
    pub types: Vec<String>,
    pub subject: String,
    pub name_claim: String,
    pub email_claim: String,
    pub keys: Vec<Value>,
    pub x5c_roots: Vec<String>,
    pub auto_join: bool,
}

impl Issuer {
    pub fn subject_path(&self, fmt: &str) -> &str {
        if !self.subject.is_empty() {
            &self.subject
        } else if fmt == "dc+sd-jwt" {
            "sub"
        } else {
            "credentialSubject.id"
        }
    }
}

fn strs(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|x| {
                    x.as_str()
                        .map(String::from)
                        .unwrap_or_else(|| x.to_string())
                })
                .collect()
        })
        .unwrap_or_default()
}

/// An Issuer from one cfg["vc"]["issuers"] entry, with a readable error for a bad one.
pub fn parse(entry: &Value) -> VcResult<Issuer> {
    let Some(iid) = entry
        .get("id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return fail("a trusted issuer in the wallet sign-in config has no id");
    };
    let s = |k: &str| {
        entry
            .get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let mut formats = strs(entry.get("formats"));
    if formats.is_empty() {
        formats = FORMATS.iter().map(|f| f.to_string()).collect();
    }
    if let Some(bad) = formats.iter().find(|f| !FORMATS.contains(&f.as_str())) {
        return fail(format!(
            "issuer {iid}: format '{bad}' is not supported ({} are)",
            FORMATS.join(", ")
        ));
    }
    let types = strs(entry.get("types"));
    if formats.iter().any(|f| f == "dc+sd-jwt") && types.is_empty() {
        return fail(format!(
            "issuer {iid}: an SD-JWT VC issuer needs at least one vct in types"
        ));
    }
    let keys: Vec<Value> = entry
        .get("keys")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    for k in &keys {
        PublicKey::from_jwk(k).map_err(|e| {
            super::err(format!(
                "issuer {iid}: a configured key is not usable: {}",
                e.0
            ))
        })?;
    }
    let x5c_roots = strs(entry.get("x5c_roots"));
    if keys.is_empty()
        && x5c_roots.is_empty()
        && !iid.starts_with("did:")
        && !iid.starts_with("https://")
    {
        return fail(format!(
            "issuer {iid}: without keys or x5c roots the id must be a DID or an https URL"
        ));
    }
    let label = s("label");
    Ok(Issuer {
        id: iid.into(),
        label: if label.is_empty() { iid.into() } else { label },
        formats,
        types,
        subject: s("subject"),
        name_claim: s("name_claim"),
        email_claim: s("email_claim"),
        keys,
        x5c_roots,
        auto_join: entry
            .get("auto_join")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

pub fn load(cfg: &crate::auth::config::Config) -> VcResult<Vec<Issuer>> {
    cfg.section("vc")
        .get("issuers")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(parse).collect())
        .unwrap_or(Ok(vec![]))
}

pub fn find<'a>(issuers: &'a [Issuer], iss: Option<&str>, fmt: &str) -> VcResult<&'a Issuer> {
    let Some(iss) = iss.filter(|s| !s.is_empty()) else {
        return fail("the credential names no issuer");
    };
    match issuers.iter().find(|i| i.id == iss) {
        Some(i) if !i.formats.iter().any(|f| f == fmt) => fail(format!(
            "{} is trusted for {}, not for {fmt}",
            i.label,
            i.formats.join(", ")
        )),
        Some(i) => Ok(i),
        None => fail(format!(
            "the credential was issued by {iss}, which this node does not trust"
        )),
    }
}

/// The credential's type (vct or W3C type) that the issuer is trusted for.
pub fn check_type(issuer: &Issuer, types: Option<&Value>) -> VcResult<String> {
    let have: Vec<String> = match types {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(String::from)
            .collect(),
        _ => vec![],
    };
    if issuer.types.is_empty() {
        return Ok(have
            .iter()
            .find(|t| *t != "VerifiableCredential")
            .or(have.first())
            .cloned()
            .unwrap_or_default());
    }
    if let Some(t) = issuer.types.iter().find(|t| have.contains(t)) {
        return Ok(t.clone());
    }
    fail(format!(
        "{} is trusted for {}; this credential is {}",
        issuer.label,
        issuer.types.join(", "),
        if have.is_empty() {
            "untyped".into()
        } else {
            have.join(", ")
        }
    ))
}

// -- keys for a JWS ------------------------------------------------------------------------

pub fn well_known(iss: &str) -> String {
    let rest = iss.strip_prefix("https://").unwrap_or(iss);
    let (host, path) = match rest.find(['/', '?', '#']) {
        Some(i) => (&rest[..i], rest[i..].split(['?', '#']).next().unwrap_or("")),
        None => (rest, ""),
    };
    format!(
        "https://{host}/.well-known/jwt-vc-issuer{}",
        path.trim_end_matches('/')
    )
}

async fn metadata(sh: &Shared, iss: &str) -> VcResult<Value> {
    let now = crate::auth::now();
    if let Some((at, doc)) = sh.meta.lock().unwrap_or_else(|e| e.into_inner()).get(iss) {
        if now - at < META_TTL_S {
            return Ok(doc.clone());
        }
    }
    let url = well_known(iss);
    let doc = crate::auth::net::get_json(&*sh.fetch, &url, None)
        .await
        .map_err(|e| super::err(format!("the issuer's metadata cannot be fetched: {}", e.0)))?;
    if doc.get("issuer").and_then(Value::as_str) != Some(iss) {
        return fail(format!(
            "the issuer metadata at {url} names {}, not {iss}",
            repr(doc.get("issuer"))
        ));
    }
    sh.meta
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(iss.into(), (now, doc.clone()));
    Ok(doc)
}

fn pick(keys: &[Value], header: &Object) -> Vec<Value> {
    let keys: Vec<Value> = keys.iter().filter(|k| k.is_object()).cloned().collect();
    if let Some(kid) = header.get("kid").filter(|k| !k.is_null()) {
        let named: Vec<Value> = keys
            .iter()
            .filter(|k| k.get("kid") == Some(kid))
            .cloned()
            .collect();
        if !named.is_empty() {
            return named;
        }
    }
    keys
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

/// Does `parent` (a certificate's DER) sign `child`?
pub fn signed_by(child: &X509Certificate<'_>, parent_der: &[u8]) -> bool {
    let Some(jwk) = der::cert_jwk(parent_der) else {
        return false;
    };
    let Ok(key) = PublicKey::from_jwk(&jwk) else {
        return false;
    };
    let oid = child.signature_algorithm.algorithm.to_id_string();
    let alg = match oid.as_str() {
        "1.2.840.113549.1.1.11" => "RS256",
        "1.2.840.113549.1.1.12" => "RS384",
        "1.2.840.113549.1.1.13" => "RS512",
        "1.2.840.10045.4.3.2" => "ES256",
        "1.2.840.10045.4.3.3" => "ES384",
        "1.2.840.10045.4.3.4" => "ES512",
        "1.3.101.112" => "EdDSA",
        _ => return false,
    };
    let sig = child.signature_value.data.as_ref();
    let fixed;
    let sig = match &key {
        PublicKey::Ec { crv, .. } => {
            let size = match *crv {
                "P-256" => 32,
                "P-384" => 48,
                _ => 66,
            };
            match der::ecdsa_fixed(sig, size) {
                Some(f) => {
                    fixed = f;
                    &fixed[..]
                }
                None => return false,
            }
        }
        _ => sig,
    };
    key.verify(alg, child.tbs_certificate.as_ref(), sig).is_ok()
}

fn is_ca(c: &X509Certificate<'_>) -> bool {
    matches!(c.basic_constraints(), Ok(Some(b)) if b.value.ca)
}

fn in_time(c: &X509Certificate<'_>, now: f64) -> bool {
    let v = c.validity();
    (v.not_before.timestamp() as f64) <= now && now <= (v.not_after.timestamp() as f64)
}

fn x5c_key(issuer: &Issuer, header: &Object, now: f64) -> VcResult<Vec<Value>> {
    let Some(chain_b64) = header
        .get("x5c")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    else {
        return fail(format!(
            "{} signs with an X.509 chain, and this token carries none (x5c)",
            issuer.label
        ));
    };
    let ders: Vec<Vec<u8>> = chain_b64
        .iter()
        .map(|c| c.as_str().and_then(|s| STANDARD.decode(s).ok()))
        .collect::<Option<_>>()
        .ok_or_else(|| super::err("the token's x5c chain does not decode"))?;
    let chain: Vec<X509Certificate<'_>> = ders
        .iter()
        .map(|d| {
            X509Certificate::from_der(d)
                .ok()
                .filter(|(rest, _)| rest.is_empty())
                .map(|x| x.1)
        })
        .collect::<Option<_>>()
        .ok_or_else(|| super::err("the token's x5c chain does not decode"))?;
    let mut roots: Vec<Vec<u8>> = Vec::new();
    for p in &issuer.x5c_roots {
        roots.extend(der::pem_certs(p).map_err(|e| {
            super::err(format!(
                "a configured x5c root is not a PEM certificate: {e}"
            ))
        })?);
    }
    for c in &chain {
        if !in_time(c, now) {
            return fail(format!(
                "a certificate in the token's chain is outside its validity ({})",
                c.subject()
            ));
        }
    }
    for i in 0..chain.len() - 1 {
        if !is_ca(&chain[i + 1]) {
            return fail("a certificate in the token's chain signs others without being a CA");
        }
        if !signed_by(&chain[i], &ders[i + 1]) {
            return fail("the token's x5c chain is not signed in order");
        }
    }
    let top = chain.last().expect("not empty");
    let top_der = ders.last().expect("not empty");
    let anchored = roots.iter().any(|r| {
        let Ok((_, rc)) = X509Certificate::from_der(r) else {
            return false;
        };
        in_time(&rc, now) && (r == top_der || (is_ca(&rc) && signed_by(top, r)))
    });
    if !anchored {
        return fail(format!(
            "the token's certificate chain does not end at a root configured for {}",
            issuer.label
        ));
    }
    let leaf = &chain[0];
    if issuer.id.starts_with("https://") {
        let host = host_of(&issuer.id);
        let mut ok = false;
        if let Ok(Some(san)) = leaf.subject_alternative_name() {
            for n in &san.value.general_names {
                match n {
                    GeneralName::DNSName(d) if d.eq_ignore_ascii_case(&host) => ok = true,
                    GeneralName::URI(u) if *u == issuer.id => ok = true,
                    _ => {}
                }
            }
        }
        if !ok {
            return fail(format!(
                "the token's certificate does not name {}",
                issuer.id
            ));
        }
    }
    let jwk = der::cert_jwk(&ders[0])
        .ok_or_else(|| super::err("the token's certificate key cannot be read"))?;
    Ok(vec![jwk])
}

/// The public JWKs that may have signed a JWS from this issuer, given its header.
pub async fn jws_keys(
    sh: &Shared,
    issuer: &Issuer,
    header: &Object,
    now: f64,
) -> VcResult<Vec<Value>> {
    if !issuer.keys.is_empty() {
        return Ok(pick(&issuer.keys, header));
    }
    if !issuer.x5c_roots.is_empty() {
        return x5c_key(issuer, header, now);
    }
    if issuer.id.starts_with("did:") {
        let Some(kid) = header
            .get("kid")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        else {
            return fail(format!("a token from {} names no key (kid)", issuer.id));
        };
        let url = if kid.starts_with('#') {
            format!("{}{kid}", issuer.id)
        } else {
            kid.to_string()
        };
        let did = dids::split_url(&url)?.0;
        if did != issuer.id {
            // before resolving: the kid is the presenter's, a did:web would be fetched
            return fail(format!(
                "the token is signed by a key of {did}, not of the issuer {}",
                issuer.id
            ));
        }
        return Ok(vec![
            dids::resolve(sh, &url, Some("assertionMethod")).await?.1,
        ]);
    }
    if issuer.id.starts_with("https://") {
        let meta = metadata(sh, &issuer.id).await?;
        if let Some(jwks) = meta.get("jwks").filter(|j| j.is_object()) {
            let keys = jwks
                .get("keys")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            return Ok(pick(&keys, header));
        }
        if let Some(uri) = meta.get("jwks_uri").and_then(Value::as_str) {
            return sh
                .jwks
                .key_for(uri, header)
                .await
                .map(|k| vec![k])
                .map_err(|e| super::err(format!("the issuer's keys cannot be read: {}", e.0)));
        }
        return fail(format!(
            "the issuer metadata of {} has neither jwks nor jwks_uri",
            issuer.id
        ));
    }
    fail(format!("no way to find the keys of {}", issuer.id))
}

/// jose::verify against any of several candidate keys; one must verify.
pub fn verify_jws(token: &str, keys: &[Value], what: &str) -> VcResult<(Object, Object)> {
    if keys.is_empty() {
        return fail(format!("no key is known that could have signed the {what}"));
    }
    let mut last = String::new();
    for k in keys {
        match jose::verify(token, KeySource::Jwk(k), &JWS_ALGS) {
            Ok(got) => return Ok(got),
            Err(e) => last = e.0,
        }
    }
    fail(format!("the {what}'s signature does not verify: {last}"))
}

pub async fn verify_issued(
    sh: &Shared,
    token: &str,
    issuer: &Issuer,
    what: &str,
    now: f64,
) -> VcResult<(Object, Object)> {
    let header = jose::split(token)
        .map_err(|e| super::err(format!("the {what} is not a signed token: {}", e.0)))?
        .header;
    let keys = jws_keys(sh, issuer, &header, now).await?;
    verify_jws(token, &keys, what)
}
