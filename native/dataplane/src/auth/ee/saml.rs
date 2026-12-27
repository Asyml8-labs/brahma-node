// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! SAML 2.0 single sign-on, the service-provider side (an enterprise method). The IdP is added with `brahma remote saml add` (the
//! Python CLI writes auth/config.json); this answers the four routes:
//!
//! ```text
//! GET  /auth/saml/metadata   Brahma's SP metadata (entity ID and ACS) for the IdP admin
//! GET  /auth/saml/start      an AuthnRequest by HTTP-Redirect, bound to this browser by a flow
//! POST /auth/saml/acs        the IdP's answer (cross-site, so looked up by RelayState alone),
//!                            checked completely and parked on the flow
//! GET  /auth/saml/done       a same-origin step that carries the flow cookie: only here, in the
//!                            browser that started it, does the result become a sign-in
//! ```
//!
//! The rule that keeps the check safe is "see what is signed": the signature is verified with
//! the IdP's pinned certificate, the element it covers is serialized canonically and parsed again,
//! and every fact that decides who someone is is read from that copy alone. The unsigned
//! document is consulted only for checks that can refuse. That defeats signature wrapping. On
//! top, the document must have the expected shape: one Assertion, and the signed element must be
//! the very one that carries the signature.
//!
//! Refused: SHA-1, encrypted assertions, IdP-initiated sign-in, DOCTYPEs and entities, anything
//! over 256 KB, Canonical XML 1.1 and transforms other than enveloped-signature and C14N 1.0
//! (inclusive or exclusive).

use crate::auth::der;
use crate::auth::jose::PublicKey;
use crate::auth::methods::{
    quote, safe_next, urlencode, Context, Done, Handled, Identity, Method, Outcome, Request,
    Response,
};
use crate::auth::ui;
use crate::auth::xml::{self, C14n, Doc, El};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256, Sha384, Sha512};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

pub const P: &str = "urn:oasis:names:tc:SAML:2.0:protocol";
pub const A: &str = "urn:oasis:names:tc:SAML:2.0:assertion";
pub const DS: &str = "http://www.w3.org/2000/09/xmldsig#";
const MD: &str = "urn:oasis:names:tc:SAML:2.0:metadata";
const POST: &str = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST";
const EXC_NS: &str = "http://www.w3.org/2001/10/xml-exc-c14n#";

pub const MAX_BYTES: usize = 256 * 1024;
pub const SKEW_S: f64 = 120.0;
const SUCCESS: &str = "urn:oasis:names:tc:SAML:2.0:status:Success";
const BEARER: &str = "urn:oasis:names:tc:SAML:2.0:cm:bearer";
const TRANSIENT: &str = "urn:oasis:names:tc:SAML:2.0:nameid-format:transient";
const EMAIL_FMT: &str = "urn:oasis:names:tc:SAML:1.1:nameid-format:emailAddress";

const EMAIL_ATTRS: [&str; 5] = [
    "email",
    "mail",
    "emailaddress",
    "urn:oid:0.9.2342.19200300.100.1.3",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress",
];
const NAME_ATTRS: [&str; 5] = [
    "displayName",
    "name",
    "urn:oid:2.16.840.1.113730.3.1.241",
    "http://schemas.xmlsoap.org/ws/2005/05/identity/claims/name",
    "http://schemas.microsoft.com/identity/claims/displayname",
];

pub const METADATA: &str = "/auth/saml/metadata";
pub const START: &str = "/auth/saml/start";
pub const ACS: &str = "/auth/saml/acs";
pub const DONE: &str = "/auth/saml/done";
const FLOW_TTL_S: f64 = 600.0;

/// Why a response was refused, in words the person (and the sign-in log) can read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamlError(pub String);

impl std::fmt::Display for SamlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn bad<T>(msg: impl Into<String>) -> Result<T, SamlError> {
    Err(SamlError(msg.into()))
}

// -- parsing, times ----------------------------------------------------------------------------

pub fn parse_xml(raw: &[u8], what: &str, max_bytes: usize) -> Result<Doc, SamlError> {
    if raw.len() > max_bytes {
        return bad(format!("{what} is over {} KB", max_bytes >> 10));
    }
    xml::parse(raw).map_err(|e| {
        let e = e.0;
        if e.contains("DOCTYPE") || e.contains("entities") {
            SamlError(format!("{what} {e}"))
        } else {
            SamlError(format!("{what} is not well-formed XML ({e})"))
        }
    })
}

/// The HTTP-POST binding's SAMLResponse field: base64 of the XML.
pub fn decode_post(value: &str) -> Result<Vec<u8>, SamlError> {
    let s: String = value.chars().filter(|c| !c.is_whitespace()).collect();
    if s.is_empty() {
        return bad("the IdP sent no SAMLResponse");
    }
    if s.len() > (MAX_BYTES * 4) / 3 + 4 {
        return bad(format!("the SAML response is over {} KB", MAX_BYTES >> 10));
    }
    STANDARD
        .decode(s)
        .map_err(|_| SamlError("the SAMLResponse field is not valid base64".into()))
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// xs:dateTime as SAML uses it (UTC, often with a Z, sometimes with 7 fraction digits).
pub fn parse_time(s: Option<&str>) -> Result<Option<f64>, SamlError> {
    let Some(s) = s.filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let t = s.trim();
    let no = || SamlError(format!("the time {s:?} is not an xs:dateTime"));
    let b = t.as_bytes();
    if b.len() < 19
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return Err(no());
    }
    let num = |r: std::ops::Range<usize>| -> Result<i64, SamlError> {
        let p = &t[r];
        if p.bytes().all(|c| c.is_ascii_digit()) {
            Ok(p.parse().unwrap())
        } else {
            Err(no())
        }
    };
    let (y, mo, d, h, mi, se) = (
        num(0..4)?,
        num(5..7)?,
        num(8..10)?,
        num(11..13)?,
        num(14..16)?,
        num(17..19)?,
    );
    let mut rest = &t[19..];
    let mut frac = 0.0;
    if let Some(r) = rest.strip_prefix('.') {
        let n = r.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            return Err(no());
        }
        frac = format!("0.{}", &r[..n.min(7)]).parse::<f64>().unwrap();
        rest = &r[n..];
    }
    let off = match rest {
        "" | "Z" => 0,
        o if o.len() == 6 && (o.starts_with('+') || o.starts_with('-')) && &o[3..4] == ":" => {
            let hh: i64 = o[1..3].parse().map_err(|_| no())?;
            let mm: i64 = o[4..6].parse().map_err(|_| no())?;
            if hh > 23 || mm > 59 {
                return Err(no());
            }
            let v = hh * 3600 + mm * 60;
            if o.starts_with('-') {
                -v
            } else {
                v
            }
        }
        _ => return Err(no()),
    };
    let mdays = [
        31,
        if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
            29
        } else {
            28
        },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if !(1..=12).contains(&mo)
        || d < 1
        || d > mdays[(mo - 1) as usize]
        || h > 23
        || mi > 59
        || se > 59
        || y < 1
    {
        return Err(no());
    }
    let secs = days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + se - off;
    Ok(Some(secs as f64 + frac))
}

pub fn iso(t: f64) -> String {
    let secs = t.floor() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // civil_from_days
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// Assertion IDs already used, kept until the assertion would have expired anyway. Bounded:
/// when full, the entries closest to expiry go first.
pub struct ReplayCache {
    max_entries: usize,
    d: Mutex<HashMap<String, f64>>,
}

impl ReplayCache {
    pub fn new(max_entries: usize) -> Self {
        ReplayCache {
            max_entries,
            d: Mutex::new(HashMap::new()),
        }
    }

    /// Record `key`; false if it was already there (a replay).
    pub fn add(&self, key: &str, until: f64, now: f64) -> bool {
        let mut d = self.d.lock().unwrap_or_else(|e| e.into_inner());
        if d.get(key).is_some_and(|&exp| exp >= now) {
            return false;
        }
        if d.len() >= self.max_entries {
            d.retain(|_, v| *v >= now);
            while d.len() >= self.max_entries {
                let k = d
                    .iter()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, _)| k.clone())
                    .unwrap();
                d.remove(&k);
            }
        }
        d.insert(key.to_string(), until + SKEW_S);
        true
    }

    pub fn len(&self) -> usize {
        self.d.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The process-wide replay cache.
pub fn replay() -> &'static ReplayCache {
    static R: OnceLock<ReplayCache> = OnceLock::new();
    R.get_or_init(|| ReplayCache::new(20_000))
}

// -- XML signatures ----------------------------------------------------------------------------

fn trimmed(el: Option<El<'_>>) -> String {
    el.map(|e| e.text().trim().to_string()).unwrap_or_default()
}

fn alg_of(el: Option<El<'_>>) -> &str {
    el.and_then(|e| e.attr("Algorithm")).unwrap_or("")
}

fn c14n_mode(alg: &str, el: El<'_>) -> Result<C14n, String> {
    match alg {
        "http://www.w3.org/2001/10/xml-exc-c14n#"
        | "http://www.w3.org/2001/10/xml-exc-c14n#WithComments" => {
            let list = el
                .find(EXC_NS, "InclusiveNamespaces")
                .and_then(|i| i.attr("PrefixList"))
                .map(|l| l.split_whitespace().map(String::from).collect())
                .unwrap_or_default();
            Ok(C14n::Exclusive(list))
        }
        "http://www.w3.org/TR/2001/REC-xml-c14n-20010315"
        | "http://www.w3.org/TR/2001/REC-xml-c14n-20010315#WithComments" => Ok(C14n::Inclusive),
        a => Err(format!("canonicalization {a} is not supported")),
    }
}

fn sig_alg(uri: &str) -> Option<&'static str> {
    Some(match uri {
        "http://www.w3.org/2001/04/xmldsig-more#rsa-sha256" => "RS256",
        "http://www.w3.org/2001/04/xmldsig-more#rsa-sha384" => "RS384",
        "http://www.w3.org/2001/04/xmldsig-more#rsa-sha512" => "RS512",
        "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha256" => "ES256",
        "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha384" => "ES384",
        "http://www.w3.org/2001/04/xmldsig-more#ecdsa-sha512" => "ES512",
        "http://www.w3.org/2007/05/xmldsig-more#sha256-rsa-MGF1" => "PS256",
        "http://www.w3.org/2007/05/xmldsig-more#sha384-rsa-MGF1" => "PS384",
        "http://www.w3.org/2007/05/xmldsig-more#sha512-rsa-MGF1" => "PS512",
        _ => return None,
    })
}

fn digest(uri: &str, data: &[u8]) -> Option<Vec<u8>> {
    Some(match uri {
        "http://www.w3.org/2001/04/xmlenc#sha256" => Sha256::digest(data).to_vec(),
        "http://www.w3.org/2001/04/xmldsig-more#sha384" => Sha384::digest(data).to_vec(),
        "http://www.w3.org/2001/04/xmlenc#sha512" => Sha512::digest(data).to_vec(),
        _ => return None,
    })
}

fn b64_ws(s: &str) -> Option<Vec<u8>> {
    let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    STANDARD.decode(s).ok()
}

/// What a verified signature covers: the referenced element (its id in the document) and its
/// canonical form parsed again.
pub struct Signed {
    pub element: usize,
    pub doc: Doc,
}

/// Verify the ds:Signature `sig` of `doc` with `key`. Exactly one Reference, to "" or to "#ID";
/// transforms enveloped-signature and C14N 1.0 only.
pub fn verify_signature(doc: &Doc, sig: El<'_>, key: &PublicKey) -> Result<Signed, String> {
    let mut si = sig.find_all(DS, "SignedInfo");
    let (Some(si), None) = (si.next(), si.next()) else {
        return Err("the Signature has no single SignedInfo".into());
    };
    let cm = si
        .find(DS, "CanonicalizationMethod")
        .ok_or("no CanonicalizationMethod")?;
    let si_mode = c14n_mode(alg_of(Some(cm)), cm)?;
    let sm = alg_of(si.find(DS, "SignatureMethod"));
    let alg = sig_alg(sm)
        .ok_or_else(|| format!("signature method {sm:?} is forbidden by configuration"))?;
    let refs: Vec<El<'_>> = si.find_all(DS, "Reference").collect();
    if refs.len() != 1 {
        return Err(format!("expected 1 reference, found {}", refs.len()));
    }
    let r = refs[0];
    let uri = r.attr("URI").ok_or("the Reference has no URI")?;
    let target = if uri.is_empty() {
        doc.root
    } else if let Some(id) = uri.strip_prefix('#') {
        let hits: Vec<usize> = doc
            .root()
            .descendants()
            .into_iter()
            .filter(|e| e.attr("ID") == Some(id))
            .map(|e| e.id)
            .collect();
        match hits[..] {
            [one] => one,
            [] => return Err(format!("the reference {uri} names no element")),
            _ => return Err(format!("the reference {uri} is ambiguous")),
        }
    } else {
        return Err(format!("the reference URI {uri:?} is not supported"));
    };
    let mut enveloped = false;
    let mut mode: Option<C14n> = None;
    if let Some(ts) = r.find(DS, "Transforms") {
        for t in ts.children() {
            if !t.is(DS, "Transform") {
                return Err("unexpected element in Transforms".into());
            }
            let a = alg_of(Some(t));
            if mode.is_some() {
                return Err("a transform after canonicalization is not supported".into());
            }
            if a == "http://www.w3.org/2000/09/xmldsig#enveloped-signature" {
                if enveloped {
                    return Err("enveloped-signature twice".into());
                }
                enveloped = true;
            } else {
                mode = Some(c14n_mode(a, t)?);
            }
        }
    }
    let mode = mode.unwrap_or(C14n::Inclusive);
    let dm = alg_of(r.find(DS, "DigestMethod"));
    let skip = enveloped.then_some(sig.id);
    let octets = xml::canonicalize(doc, target, skip, &mode);
    let got = digest(dm, &octets)
        .ok_or_else(|| format!("digest method {dm:?} is forbidden by configuration"))?;
    let want = r
        .find(DS, "DigestValue")
        .and_then(|d| b64_ws(&d.text()))
        .ok_or("the Reference has no DigestValue")?;
    if got != want {
        return Err("the digest of the signed element does not match".into());
    }
    let sv = sig
        .find(DS, "SignatureValue")
        .and_then(|v| b64_ws(&v.text()))
        .ok_or("the Signature has no SignatureValue")?;
    let si_octets = xml::canonicalize(doc, si.id, None, &si_mode);
    key.verify(alg, &si_octets, &sv)
        .map_err(|e| format!("Signature verification failed: {e}"))?;
    let reparsed = xml::parse(&octets).map_err(|e| format!("the signed part is not XML: {e}"))?;
    Ok(Signed {
        element: target,
        doc: reparsed,
    })
}

fn refuse_sha1(sig: El<'_>) -> Result<(), SamlError> {
    let sha1 = |e: &El<'_>| {
        (e.is(DS, "SignatureMethod") || e.is(DS, "DigestMethod"))
            && e.attr("Algorithm")
                .unwrap_or("")
                .to_ascii_lowercase()
                .ends_with("sha1")
    };
    if sig.descendants().iter().any(sha1) {
        return bad("the IdP signed with SHA-1, which is refused; set it to sign with SHA-256");
    }
    Ok(())
}

/// The IdP settings a check needs.
#[derive(Debug, Clone, Default)]
pub struct Idp {
    pub id: String,
    pub label: String,
    pub entity_id: String,
    pub sso_url: String,
    pub certs: Vec<String>,
    pub name_id_attr: String,
    pub email_attr: String,
    pub name_attr: String,
    pub auto_join: bool,
}

impl Idp {
    pub fn from_value(v: &Value) -> Option<Idp> {
        let o = v.as_object()?;
        let s = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        Some(Idp {
            id: s("id"),
            label: s("label"),
            entity_id: s("entity_id"),
            sso_url: s("sso_url"),
            certs: o
                .get("certs")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default(),
            name_id_attr: s("name_id_attr"),
            email_attr: s("email_attr"),
            name_attr: s("name_attr"),
            auto_join: o.get("auto_join").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    fn shown(&self) -> &str {
        if !self.label.is_empty() {
            &self.label
        } else if !self.id.is_empty() {
            &self.id
        } else {
            "the IdP"
        }
    }

    pub fn usable(&self) -> bool {
        let id_ok = !self.id.is_empty()
            && self.id.len() <= 32
            && self
                .id
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_' || c == b'-');
        id_ok
            && !self.entity_id.is_empty()
            && self.sso_url.starts_with("https://")
            && !self.certs.is_empty()
    }
}

/// Who the IdP says signed in.
#[derive(Debug, Clone, PartialEq)]
pub struct Verified {
    pub subject: String,
    pub name: String,
    pub email: String,
    pub assertion_id: String,
    pub name_id_format: String,
}

/// A pinned certificate: its key and when it is valid.
pub struct Pinned {
    pub key: PublicKey,
    pub not_before: f64,
    pub not_after: f64,
}

/// The certificates configured for `idp`, as signxml loads them.
pub fn pinned(idp: &Idp) -> Result<Vec<Pinned>, SamlError> {
    let label = idp.shown();
    let mut out = Vec::new();
    for pem in &idp.certs {
        let ders = der::pem_certs(pem).map_err(|e| {
            SamlError(format!(
                "the certificate configured for {label} cannot be read: {e}"
            ))
        })?;
        for d in ders {
            let jwk = der::cert_jwk(&d).expect("pem_certs checked the key");
            let key = PublicKey::from_jwk(&jwk).map_err(|e| {
                SamlError(format!(
                    "the certificate configured for {label} cannot be used: {e}"
                ))
            })?;
            let (nb, na) = der::cert_validity(&d).ok_or_else(|| {
                SamlError(format!(
                    "the certificate configured for {label} has no readable validity"
                ))
            })?;
            out.push(Pinned {
                key,
                not_before: nb as f64,
                not_after: na as f64,
            });
        }
    }
    Ok(out)
}

/// Try each pinned certificate valid now (signxml checks the dates of the certificate it is
/// given); the element the signature covers.
pub fn verify_with(
    doc: &Doc,
    sig: El<'_>,
    certs: &[Pinned],
    label: &str,
    now: f64,
) -> Result<Signed, SamlError> {
    let mut last = String::new();
    for c in certs {
        if now < c.not_before {
            last = format!("the certificate is not valid before {}", iso(c.not_before));
            continue;
        }
        if now > c.not_after {
            last = format!("the certificate expired at {}", iso(c.not_after));
            continue;
        }
        match verify_signature(doc, sig, &c.key) {
            Ok(s) => return Ok(s),
            Err(e) => last = e,
        }
    }
    if last.contains("forbidden by configuration") || last.contains("not supported") {
        return bad(format!(
            "the response's signature uses an algorithm that is refused ({last})"
        ));
    }
    bad(format!(
        "the response's signature does not verify with the certificate configured for {label}{}",
        if last.is_empty() {
            String::new()
        } else {
            format!(" ({last})")
        }
    ))
}

/// Check a decoded SAML Response against our AuthnRequest and the IdP's config.
pub fn verify_response(
    raw: &[u8],
    idp: &Idp,
    sp_entity_id: &str,
    acs_url: &str,
    request_id: &str,
    now: f64,
    replay: Option<&ReplayCache>,
) -> Result<Verified, SamlError> {
    let label = idp.shown();
    let entity = idp.entity_id.as_str();
    let doc = parse_xml(raw, "the SAML response", MAX_BYTES)?;
    let root = doc.root();
    if !root.is(P, "Response") {
        return bad("the IdP did not send a SAML Response");
    }

    // Checks on the unsigned envelope: each one can only refuse.
    let code = root.find(P, "Status").and_then(|s| s.find(P, "StatusCode"));
    if code.and_then(|c| c.attr("Value")) != Some(SUCCESS) {
        let last = |v: &str| v.rsplit(':').next().unwrap_or("").to_string();
        let top = code
            .map(|c| last(c.attr("Value").unwrap_or("")))
            .unwrap_or_else(|| "missing".into());
        let inner = code
            .and_then(|c| c.find(P, "StatusCode"))
            .map(|i| last(i.attr("Value").unwrap_or("")))
            .unwrap_or_default();
        let msg = trimmed(
            root.find(P, "Status")
                .and_then(|s| s.find(P, "StatusMessage")),
        );
        let detail: Vec<String> = [top, inner, msg]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect();
        return bad(format!(
            "{label} did not sign you in ({})",
            detail.join(" ")
        ));
    }
    let all = root.descendants();
    if all.iter().any(|e| e.is(A, "EncryptedAssertion")) {
        return bad(
            "the IdP encrypted the assertion, which Brahma does not support yet; turn off assertion \
             encryption for this app at the IdP",
        );
    }
    let assertions: Vec<El<'_>> = all
        .iter()
        .copied()
        .filter(|e| e.is(A, "Assertion"))
        .collect();
    if assertions.len() != 1 {
        return bad(format!(
            "expected exactly one Assertion in the response, found {}",
            assertions.len()
        ));
    }
    let a0 = assertions[0];
    if a0.parent().map(|p| p.id) != Some(root.id) {
        return bad("the Assertion is not where a SAML Response keeps it");
    }
    if let Some(dest) = root.attr("Destination") {
        if dest != acs_url {
            return bad(format!(
                "the response was sent to {dest}, not to this node's ACS ({acs_url})"
            ));
        }
    }
    let root_irt = root.attr("InResponseTo").filter(|s| !s.is_empty());
    if root_irt.is_none()
        && !a0.descendants().iter().any(|s| {
            s.is(A, "SubjectConfirmationData")
                && s.attr("InResponseTo").is_some_and(|v| !v.is_empty())
        })
    {
        return bad(format!(
            "this sign-in was started at {label}, not here; IdP-initiated sign-in is not supported, \
             so start from this node's sign-in page"
        ));
    }
    if root_irt.is_some_and(|v| v != request_id) {
        return bad("the response answers a different sign-in request");
    }

    // The signature, and from here on only what it covers.
    let keys = pinned(idp)?;
    if keys.is_empty() {
        return bad(format!("no signing certificate is configured for {label}"));
    }
    let signed;
    let (assertion, signed_irt, r_issuer): (El<'_>, Option<String>, Option<String>);
    if let Some(sig) = root.find(DS, "Signature") {
        refuse_sha1(sig)?;
        signed = verify_with(&doc, sig, &keys, label, now)?;
        let s = signed.doc.root();
        if signed.element != root.id
            || !s.is(P, "Response")
            || s.attr("ID") != root.attr("ID")
            || root.attr("ID").map_or(true, str::is_empty)
        {
            return bad("the Response's signature covers some other element");
        }
        let got: Vec<El<'_>> = s.find_all(A, "Assertion").collect();
        if got.len() != 1 {
            return bad("the signed Response does not hold exactly one Assertion");
        }
        assertion = got[0];
        signed_irt = s.attr("InResponseTo").map(String::from);
        r_issuer = s.find(A, "Issuer").map(|i| i.text().trim().to_string());
    } else {
        let Some(sig) = a0.find(DS, "Signature") else {
            return bad("neither the Response nor the Assertion is signed");
        };
        refuse_sha1(sig)?;
        signed = verify_with(&doc, sig, &keys, label, now)?;
        let s = signed.doc.root();
        if signed.element != a0.id
            || !s.is(A, "Assertion")
            || s.attr("ID") != a0.attr("ID")
            || s.attr("ID").map_or(true, str::is_empty)
        {
            return bad("the Assertion's signature covers some other element");
        }
        assertion = s;
        signed_irt = None;
        r_issuer = root.find(A, "Issuer").map(|i| i.text().trim().to_string());
    }
    if let Some(ri) = r_issuer {
        if ri != entity {
            return bad(format!("the response is from {ri:?}, not {entity:?}"));
        }
    }
    let a_issuer = trimmed(assertion.find(A, "Issuer"));
    if a_issuer != entity {
        return bad(format!(
            "the assertion is from {a_issuer:?}, not {entity:?}"
        ));
    }
    let Some(aid) = assertion.attr("ID").filter(|s| !s.is_empty()) else {
        return bad("the assertion has no ID");
    };

    let Some(cond) = assertion.find(A, "Conditions") else {
        return bad("the assertion has no Conditions");
    };
    let (nb, noa) = (
        parse_time(cond.attr("NotBefore"))?,
        parse_time(cond.attr("NotOnOrAfter"))?,
    );
    if let Some(nb) = nb.filter(|&nb| now + SKEW_S < nb) {
        return bad(format!(
            "the assertion is not valid until {} (check the clocks)",
            iso(nb)
        ));
    }
    if let Some(noa) = noa.filter(|&noa| now - SKEW_S >= noa) {
        return bad(format!("the assertion expired at {}", iso(noa)));
    }
    let restrictions: Vec<El<'_>> = cond.find_all(A, "AudienceRestriction").collect();
    if restrictions.is_empty() {
        return bad("the assertion names no audience");
    }
    for r in restrictions {
        let auds: Vec<String> = r
            .find_all(A, "Audience")
            .map(|a| a.text().trim().to_string())
            .collect();
        if !auds.iter().any(|a| a == sp_entity_id) {
            let shown = if auds.is_empty() {
                "no one".to_string()
            } else {
                auds.join(", ")
            };
            return bad(format!(
                "the assertion is meant for {shown}, not this node ({sp_entity_id})"
            ));
        }
    }

    let Some(subject) = assertion.find(A, "Subject") else {
        return bad("the assertion has no Subject");
    };
    let mut why = "the assertion has no bearer SubjectConfirmation".to_string();
    let mut until = None;
    for sc in subject.find_all(A, "SubjectConfirmation") {
        if sc.attr("Method") != Some(BEARER) {
            continue;
        }
        let Some(scd) = sc.find(A, "SubjectConfirmationData") else {
            why = "the SubjectConfirmation has no SubjectConfirmationData".into();
            continue;
        };
        let (s_noa, s_nb) = (
            parse_time(scd.attr("NotOnOrAfter"))?,
            parse_time(scd.attr("NotBefore"))?,
        );
        let irt = scd.attr("InResponseTo").filter(|s| !s.is_empty());
        if scd.attr("Recipient") != Some(acs_url) {
            why = format!(
                "the assertion is addressed to {}, not this node's ACS ({acs_url})",
                scd.attr("Recipient")
                    .map(|r| format!("{r:?}"))
                    .unwrap_or_else(|| "None".into())
            );
        } else if s_noa.is_none() {
            why = "the SubjectConfirmation has no NotOnOrAfter".into();
        } else if now - SKEW_S >= s_noa.unwrap() {
            why = format!("the assertion expired at {}", iso(s_noa.unwrap()));
        } else if let Some(s_nb) = s_nb.filter(|&nb| now + SKEW_S < nb) {
            why = format!(
                "the assertion is not valid until {} (check the clocks)",
                iso(s_nb)
            );
        } else if irt.is_some_and(|v| v != request_id) {
            why = "the assertion answers a different sign-in request".into();
        } else if irt.is_none() && signed_irt.as_deref().map_or(true, str::is_empty) {
            why = "the signed part of the response does not say which sign-in request it answers"
                .into();
        } else {
            until = Some(s_noa.unwrap().max(noa.unwrap_or(f64::MIN)));
            break;
        }
    }
    let Some(until) = until else {
        return bad(why);
    };
    if signed_irt
        .as_deref()
        .is_some_and(|v| !v.is_empty() && v != request_id)
    {
        return bad("the response answers a different sign-in request");
    }

    let mut attrs: Vec<(String, Vec<String>)> = Vec::new();
    for st in assertion.find_all(A, "AttributeStatement") {
        for at in st.find_all(A, "Attribute") {
            let vals: Vec<String> = at
                .find_all(A, "AttributeValue")
                .map(|v| v.text().trim().to_string())
                .filter(|v| !v.is_empty())
                .collect();
            for n in [at.attr("Name"), at.attr("FriendlyName")]
                .into_iter()
                .flatten()
            {
                if !n.is_empty() && !attrs.iter().any(|(k, _)| k == n) {
                    attrs.push((n.to_string(), vals.clone()));
                }
            }
        }
    }
    let first = |names: &[&str]| -> String {
        for n in names {
            if let Some((_, v)) = attrs.iter().find(|(k, v)| k == n && !v.is_empty()) {
                return v[0].clone();
            }
        }
        String::new()
    };
    let nid = subject.find(A, "NameID");
    let fmt = nid.and_then(|n| n.attr("Format")).unwrap_or("").to_string();
    let sub = if !idp.name_id_attr.is_empty() {
        let s = first(&[&idp.name_id_attr]);
        if s.is_empty() {
            return bad(format!(
                "the assertion has no {:?} attribute to identify you by",
                idp.name_id_attr
            ));
        }
        s
    } else {
        let s = trimmed(nid);
        if s.is_empty() {
            return bad("the assertion has no NameID");
        }
        if fmt == TRANSIENT {
            return bad(format!(
                "{label} sent a transient NameID, which changes at every sign-in; set it to send a \
                 persistent NameID, or set name_id_attr to a stable attribute"
            ));
        }
        s
    };
    let mut email = if idp.email_attr.is_empty() {
        first(&EMAIL_ATTRS)
    } else {
        first(&[&idp.email_attr])
    };
    if email.is_empty() && fmt == EMAIL_FMT {
        email = trimmed(nid);
    }
    let mut name = if idp.name_attr.is_empty() {
        first(&NAME_ATTRS)
    } else {
        first(&[&idp.name_attr])
    };
    if name.is_empty() {
        let given = first(&["givenName", "urn:oid:2.5.4.42"]);
        let family = first(&["sn", "surname", "urn:oid:2.5.4.4"]);
        name = [given, family]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
    }
    if let Some(r) = replay {
        if !r.add(&format!("{entity}\n{aid}"), until, now) {
            return bad("this assertion was already used to sign in; start again");
        }
    }
    Ok(Verified {
        subject: sub,
        name,
        email,
        assertion_id: aid.to_string(),
        name_id_format: fmt,
    })
}

// -- the routes --------------------------------------------------------------------------------

fn esc_attr(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('"', "&quot;")
}

pub fn sp_entity_id(base: &str) -> String {
    format!("{}{METADATA}", base.trim_end_matches('/'))
}

pub fn acs_url(base: &str) -> String {
    format!("{}{ACS}", base.trim_end_matches('/'))
}

/// What the IdP admin uploads: our entity ID and ACS. We ask for signed assertions.
pub fn sp_metadata(base: &str) -> String {
    format!(
        "<?xml version='1.0' encoding='UTF-8'?>\n\
         <md:EntityDescriptor xmlns:md=\"{MD}\" entityID=\"{}\">\n  \
         <md:SPSSODescriptor AuthnRequestsSigned=\"false\" WantAssertionsSigned=\"true\" protocolSupportEnumeration=\"{P}\">\n    \
         <md:NameIDFormat>urn:oasis:names:tc:SAML:2.0:nameid-format:persistent</md:NameIDFormat>\n    \
         <md:AssertionConsumerService Binding=\"{POST}\" Location=\"{}\" index=\"0\" isDefault=\"true\"/>\n  \
         </md:SPSSODescriptor>\n</md:EntityDescriptor>\n",
        esc_attr(&sp_entity_id(base)),
        esc_attr(&acs_url(base))
    )
}

pub fn authn_request(idp: &Idp, base: &str, req_id: &str, now: f64) -> String {
    format!(
        "<samlp:AuthnRequest xmlns:samlp=\"{P}\" xmlns:saml=\"{A}\" ID=\"{}\" Version=\"2.0\" \
         IssueInstant=\"{}\" Destination=\"{}\" AssertionConsumerServiceURL=\"{}\" ProtocolBinding=\"{POST}\">\
         <saml:Issuer>{}</saml:Issuer><samlp:NameIDPolicy AllowCreate=\"true\"/></samlp:AuthnRequest>",
        esc_attr(req_id),
        iso(now),
        esc_attr(&idp.sso_url),
        esc_attr(&acs_url(base)),
        sp_entity_id(base).replace('&', "&amp;").replace('<', "&lt;"),
    )
}

/// Raw DEFLATE in stored blocks (RFC 1951 BTYPE 00): every inflater reads it, and an
/// AuthnRequest is far too small for compression to matter.
fn deflate_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 5 * (data.len() / 65535 + 1));
    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[][..]]
    } else {
        data.chunks(65535).collect()
    };
    for (i, c) in chunks.iter().enumerate() {
        out.push(u8::from(i + 1 == chunks.len()));
        let n = c.len() as u16;
        out.extend_from_slice(&n.to_le_bytes());
        out.extend_from_slice(&(!n).to_le_bytes());
        out.extend_from_slice(c);
    }
    out
}

/// The HTTP-Redirect binding: raw DEFLATE, then base64, then URL-encoded.
pub fn redirect_url(idp: &Idp, xml: &str, relay_state: &str) -> String {
    let q = urlencode(&[
        (
            "SAMLRequest",
            &STANDARD.encode(deflate_stored(xml.as_bytes())),
        ),
        ("RelayState", relay_state),
    ]);
    let sep = if idp.sso_url.contains('?') { '&' } else { '?' };
    format!("{}{sep}{q}", idp.sso_url)
}

pub fn idps(cfg: &crate::auth::config::Config) -> Vec<Idp> {
    cfg.section("saml")
        .get("idps")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Idp::from_value).collect())
        .unwrap_or_default()
}

pub fn find_idp(cfg: &crate::auth::config::Config, id: Option<&str>) -> Option<Idp> {
    let ok: Vec<Idp> = idps(cfg).into_iter().filter(Idp::usable).collect();
    match id.filter(|i| !i.is_empty()) {
        None if ok.len() == 1 => ok.into_iter().next(),
        Some(id) => ok.into_iter().find(|i| i.id == id),
        None => None,
    }
}

// -- IdP metadata (brahma remote saml add, list) -----------------------------------------------

const REDIRECT: &str = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect";
/// One IdP's metadata; not a whole federation.
pub const METADATA_MAX: usize = 1 << 20;

/// A certificate as PEM text (64-column base64, LF), as the config keeps it.
pub fn pem_of(der: &[u8]) -> String {
    let b64 = STANDARD.encode(der);
    let mut out = String::from("-----BEGIN CERTIFICATE-----\n");
    for line in b64.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(line).unwrap_or(""));
        out.push('\n');
    }
    out.push_str("-----END CERTIFICATE-----\n");
    out
}

/// The entityID, HTTP-Redirect SSO location and signing certificates an IdP's metadata gives:
/// {entity_id, sso_url, certs, wants_signed_requests}. Federation metadata (an
/// EntitiesDescriptor) must hold one IdP, or `entity_id` must pick one.
pub fn idp_from_metadata(raw: &[u8], entity_id: Option<&str>) -> Result<Value, SamlError> {
    let doc = parse_xml(raw, "the metadata", METADATA_MAX)?;
    let mut root = doc.root();
    if root.is(MD, "EntitiesDescriptor") {
        let found: Vec<El<'_>> = root
            .descendants()
            .into_iter()
            .filter(|e| e.is(MD, "EntityDescriptor") && e.find(MD, "IDPSSODescriptor").is_some())
            .filter(|e| entity_id.map_or(true, |id| e.attr("entityID") == Some(id)))
            .collect();
        if found.len() != 1 {
            return bad(format!(
                "the metadata describes {} matching IdPs; name one with --entity-id",
                found.len()
            ));
        }
        root = found[0];
    }
    if !root.is(MD, "EntityDescriptor") {
        return bad("this is not SAML metadata (no EntityDescriptor)");
    }
    let Some(idp) = root.find(MD, "IDPSSODescriptor") else {
        return bad(
            "the metadata has no IDPSSODescriptor: it describes something other than an IdP",
        );
    };
    let sso = idp
        .find_all(MD, "SingleSignOnService")
        .find(|s| s.attr("Binding") == Some(REDIRECT))
        .and_then(|s| s.attr("Location"))
        .filter(|l| !l.is_empty());
    let Some(sso) = sso else {
        return bad("the IdP offers no HTTP-Redirect SingleSignOnService, which Brahma needs");
    };
    let mut certs: Vec<String> = Vec::new();
    for kd in idp.find_all(MD, "KeyDescriptor") {
        if !matches!(kd.attr("use"), None | Some("signing")) {
            continue;
        }
        let x509 = kd
            .find_all(DS, "KeyInfo")
            .flat_map(|k| k.find_all(DS, "X509Data").collect::<Vec<_>>())
            .flat_map(|d| d.find_all(DS, "X509Certificate").collect::<Vec<_>>());
        for c in x509 {
            let b64: String = c.text().chars().filter(|c| !c.is_whitespace()).collect();
            let der = STANDARD.decode(b64).map_err(|_| {
                SamlError(
                    "a signing certificate in the metadata cannot be read: it is not base64".into(),
                )
            })?;
            if der::cert_jwk(&der).is_none() || der::cert_validity(&der).is_none() {
                return bad("a signing certificate in the metadata cannot be read: it is not an X.509 certificate with an RSA, EC or Ed25519 key");
            }
            let pem = pem_of(&der);
            if !certs.contains(&pem) {
                certs.push(pem);
            }
        }
    }
    if certs.is_empty() {
        return bad("the metadata has no signing certificate");
    }
    Ok(json!({
        "entity_id": root.attr("entityID").unwrap_or(""),
        "sso_url": sso,
        "certs": certs,
        // an xs:boolean: "true" or "1"
        "wants_signed_requests": matches!(idp.attr("WantAuthnRequestsSigned"), Some("true" | "1")),
    }))
}

/// The certificates of a PEM file (`--cert-file`), each as its own PEM.
pub fn certs_from_pem(text: &str) -> Result<Vec<String>, SamlError> {
    let ders = der::pem_certs(text).map_err(SamlError)?;
    if ders.iter().any(|d| der::cert_validity(d).is_none()) {
        return bad("a certificate has no readable validity");
    }
    Ok(ders.iter().map(|d| pem_of(d)).collect())
}

/// When each certificate in `pems` stops being valid, as YYYY-MM-DD (UTC).
pub fn cert_expiry(pems: &[String]) -> Result<Vec<String>, SamlError> {
    let fmt = time::macros::format_description!("[year]-[month]-[day]");
    let mut out = Vec::new();
    for p in pems {
        for d in der::pem_certs(p).map_err(SamlError)? {
            let (_, na) = der::cert_validity(&d)
                .ok_or_else(|| SamlError("a certificate has no readable validity".into()))?;
            let day = time::OffsetDateTime::from_unix_timestamp(na)
                .ok()
                .and_then(|t| t.format(&fmt).ok())
                .ok_or_else(|| SamlError("a certificate's expiry is out of range".into()))?;
            out.push(day);
        }
    }
    Ok(out)
}

fn base(ctx: &Context, req: &Request) -> String {
    let b = match ctx.cfg.str("public_url") {
        "" => req.public_url.as_str(),
        b => b,
    };
    b.trim_end_matches('/').to_string()
}

fn fail(ctx: &Context, reason: &str, status: u16, idp: Option<&str>) -> Response {
    let mut d = json!({"reason": reason});
    if let Some(i) = idp {
        d["idp"] = json!(i);
    }
    ctx.audit("saml_failed", d);
    ui::error_page(reason, status, "/auth/login")
}

fn metadata(req: &Request, ctx: &Context) -> Response {
    Response {
        status: 200,
        body: sp_metadata(&base(ctx, req)).into_bytes(),
        ctype: "application/samlmetadata+xml".into(),
        headers: vec![
            ("Cache-Control".into(), "no-cache".into()),
            ("X-Content-Type-Options".into(), "nosniff".into()),
        ],
    }
}

fn start(req: &mut Request, ctx: &Context) -> Response {
    let Some(idp) = find_idp(&ctx.cfg, req.q("idp")) else {
        let asked = req.q("idp").unwrap_or("").to_string();
        return fail(
            ctx,
            "that single sign-on provider is not set up on this node",
            404,
            Some(&asked),
        );
    };
    let b = base(ctx, req);
    let req_id = format!("_{}", crate::auth::token_hex(20)); // an xs:ID must not start with a digit
    let next = safe_next(req.q("next"), "/chat");
    let data = json!({"req_id": req_id, "idp": idp.id, "next": next});
    let (key, cookies) = ctx.new_flow(
        req,
        "saml",
        data.as_object().cloned().unwrap_or_default(),
        FLOW_TTL_S,
    );
    let mut r = Response::redirect(&redirect_url(
        &idp,
        &authn_request(&idp, &b, &req_id, crate::auth::now()),
        &key,
    ));
    r.headers.extend(cookies);
    r.headers.push(("Cache-Control".into(), "no-store".into()));
    r
}

fn acs(req: &mut Request, ctx: &Context) -> Response {
    if req.body.len() > 2 * 1024 * 1024 {
        return fail(ctx, "the SAML response is far too large", 413, None);
    }
    let form = req.form();
    let key = form.get("RelayState").cloned().unwrap_or_default();
    let Some(flow) = ctx.flow_unbound("saml", &key, false) else {
        return fail(
            ctx,
            "this sign-in has expired or was not started on this node; start again from the sign-in page",
            400,
            None,
        );
    };
    let flow_idp = flow
        .get("idp")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if flow.contains_key("result") {
        return fail(
            ctx,
            "this sign-in was already answered; start again from the sign-in page",
            400,
            Some(&flow_idp),
        );
    }
    let Some(idp) = find_idp(&ctx.cfg, Some(&flow_idp)) else {
        return fail(
            ctx,
            "that single sign-on provider is no longer set up on this node",
            400,
            Some(&flow_idp),
        );
    };
    let b = base(ctx, req);
    let req_id = flow.get("req_id").and_then(Value::as_str).unwrap_or("");
    let got =
        decode_post(form.get("SAMLResponse").map(String::as_str).unwrap_or("")).and_then(|raw| {
            verify_response(
                &raw,
                &idp,
                &sp_entity_id(&b),
                &acs_url(&b),
                req_id,
                crate::auth::now(),
                Some(replay()),
            )
        });
    let got = match got {
        Ok(g) => g,
        Err(e) => return fail(ctx, &e.0, 400, Some(&idp.id)),
    };
    let mut upd = Map::new();
    upd.insert(
        "result".into(),
        json!({"subject": got.subject, "name": got.name, "email": got.email,
               "assertion_id": got.assertion_id, "name_id_format": got.name_id_format}),
    );
    if !ctx.update_flow("saml", &key, upd) {
        return fail(
            ctx,
            "this sign-in expired while it was being checked; start again",
            400,
            Some(&idp.id),
        );
    }
    let href = format!("{DONE}?f={}", quote(&key, ""));
    let body = format!(
        "<h1>Signed in with {}</h1><p class=\"mut\">Taking you back to {}.</p>\
         <p><a id=\"go\" class=\"btn primary\" href=\"{}\">Continue</a></p>",
        ui::esc(idp.shown()),
        ui::esc(&ctx.node_name),
        ui::esc(&href)
    );
    ui::page(
        "Signing in",
        &body,
        "location.replace(document.getElementById(\"go\").href);",
        200,
        false,
    )
}

fn done(req: &mut Request, ctx: &Context) -> Outcome {
    // Bound to this browser and single use. A request with no flow cookie at all must find
    // nothing (a missing binding means "unbound", which is right only for flow_unbound()).
    let flow = if req.flow_cookie.is_some() {
        ctx.flow(req, "saml", req.q("f").unwrap_or(""), true)
    } else {
        None
    };
    let got = flow
        .as_ref()
        .and_then(|f| f.get("result"))
        .and_then(Value::as_object)
        .cloned();
    let (Some(flow), Some(got)) = (flow, got) else {
        return fail(
            ctx,
            "this sign-in was not finished in this browser, or it expired; start again from the sign-in page",
            400,
            None,
        )
        .into();
    };
    let flow_idp = flow
        .get("idp")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let Some(idp) = find_idp(&ctx.cfg, Some(&flow_idp)) else {
        return fail(
            ctx,
            "that single sign-on provider is no longer set up on this node",
            400,
            Some(&flow_idp),
        )
        .into();
    };
    let g = |k: &str| got.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let mut detail = Map::new();
    detail.insert("idp".into(), json!(idp.id));
    let rest: Map<String, Value> = flow
        .iter()
        .filter(|(k, _)| *k != "result" && *k != "req_id")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Done {
        identity: Identity {
            provider: "saml".into(),
            key: format!("saml:{}:{}", idp.entity_id, g("subject")),
            name: g("name"),
            email: g("email"),
            email_verified: false,
            detail,
            auto_join: idp.auto_join,
        },
        next: safe_next(flow.get("next").and_then(Value::as_str), "/chat"),
        flow: rest,
    }
    .into()
}

/// One sign-in button per usable IdP. They share the four /auth/saml routes; the IdP is picked
/// by ?idp= at start and carried on the flow.
pub struct Saml {
    id: String,
    label: String,
    idp_id: String,
}

impl Method for Saml {
    fn id(&self) -> &str {
        &self.id
    }

    fn label(&self) -> &str {
        &self.label
    }

    fn start(&self) -> String {
        format!("{START}?idp={}", quote(&self.idp_id, "/"))
    }

    fn routes(&self) -> Vec<(&'static str, String)> {
        vec![
            ("GET", METADATA.into()),
            ("GET", START.into()),
            ("POST", ACS.into()),
            ("GET", DONE.into()),
        ]
    }

    fn configured(&self) -> bool {
        true
    }

    fn edition(&self) -> &str {
        "enterprise"
    }

    fn handle<'a>(&'a self, req: &'a mut Request, ctx: &'a Context) -> Handled<'a> {
        Box::pin(async move {
            Ok(match (req.method.as_str(), req.path.as_str()) {
                ("GET", METADATA) => metadata(req, ctx).into(),
                ("GET", START) => start(req, ctx).into(),
                ("POST", ACS) => acs(req, ctx).into(),
                _ => done(req, ctx),
            })
        })
    }
}

/// The SAML sign-in methods `cfg` sets up (none when it sets up no usable IdP).
pub fn methods(cfg: &crate::auth::config::Config) -> Vec<std::sync::Arc<dyn Method>> {
    idps(cfg)
        .into_iter()
        .filter(Idp::usable)
        .map(|i| {
            std::sync::Arc::new(Saml {
                id: format!("saml-{}", i.id),
                label: format!("Continue with {}", i.shown()),
                idp_id: i.id,
            }) as std::sync::Arc<dyn Method>
        })
        .collect()
}

#[cfg(test)]
#[path = "saml_tests.rs"]
mod tests;
