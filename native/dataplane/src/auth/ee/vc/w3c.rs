// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! W3C Verifiable Credentials, VC Data Model 1.1 and 2.0.
//!
//! ```text
//! jwt_vc_json   JWTs. VCDM 1.1 puts the credential in a `vc` claim and the presentation in `vp`
//!               (iss/sub/nbf/exp beside them); VCDM 2.0 with VC-JOSE-COSE makes the payload
//!               the credential itself, and a presentation carries it as an
//!               EnvelopedVerifiableCredential (data:application/vc+jwt,<jwt>). Both are read.
//!               The presentation is a JWT signed by the holder with this request's `nonce` and
//!               `aud` = client_id; each credential is a JWT signed by a trusted issuer.
//! ldp_vc        JSON-LD with a Data Integrity proof: ldp.rs.
//! ```
//!
//! The holder must be the subject: the presentation's signer is a DID listed as the
//! credential's credentialSubject.id (or 1.1 `sub`), or its key is the credential's `cnf.jwk`.

use super::issuers::{check_type, find, verify_issued, verify_jws, Issuer};
use super::{dids, fail, ldp, status, Shared, VcResult, LEEWAY_S};
use crate::auth::jose;
use serde_json::{Map, Value};

pub type Obj = Map<String, Value>;

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// An ISO 8601 date or date-time as Python's datetime.fromisoformat reads them (a time without
/// an offset is UTC), as Unix seconds.
pub fn when(v: Option<&Value>, field: &str) -> VcResult<f64> {
    let Some(s) = v.and_then(Value::as_str) else {
        return fail(format!("{field} is not a date"));
    };
    let no = || super::err(format!("{field} '{s}' is not an ISO 8601 date"));
    let b = s.as_bytes();
    let digits = |r: std::ops::Range<usize>| -> Option<i64> {
        let p = s.get(r)?;
        p.bytes()
            .all(|c| c.is_ascii_digit())
            .then(|| p.parse().ok())
            .flatten()
    };
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return Err(no());
    }
    let (y, mo, d) = (
        digits(0..4).ok_or_else(no)?,
        digits(5..7).ok_or_else(no)?,
        digits(8..10).ok_or_else(no)?,
    );
    let dim = [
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
    if !(1..=12).contains(&mo) || d < 1 || d > dim[(mo - 1) as usize] {
        return Err(no());
    }
    let mut secs = days_from_civil(y, mo, d) as f64 * 86400.0;
    let rest = &s[10..];
    if rest.is_empty() {
        return Ok(secs);
    }
    let Some(t) = rest.strip_prefix(['T', ' ']) else {
        return Err(no());
    };
    let tb = t.as_bytes();
    if tb.len() < 5 || tb[2] != b':' {
        return Err(no());
    }
    let (h, mi) = (
        digits(11..13).ok_or_else(no)?,
        digits(14..16).ok_or_else(no)?,
    );
    let mut i = 5;
    let mut se = 0;
    let mut frac = 0.0;
    if tb.get(i) == Some(&b':') {
        se = digits(17..19).ok_or_else(no)?;
        i = 8;
        if tb.get(i) == Some(&b'.') || tb.get(i) == Some(&b',') {
            let n = t[i + 1..].bytes().take_while(u8::is_ascii_digit).count();
            if n == 0 {
                return Err(no());
            }
            frac = format!("0.{}", &t[i + 1..i + 1 + n.min(9)])
                .parse::<f64>()
                .map_err(|_| no())?;
            i += 1 + n;
        }
    }
    if h > 23 || mi > 59 || se > 59 {
        return Err(no());
    }
    let off = match &t[i..] {
        "" | "Z" | "z" => 0,
        o => {
            // Byte-wise: a non-ASCII offset must fail, not panic on a slice.
            let ob = o.as_bytes();
            let two = |a: u8, b: u8| -> Option<i64> {
                (a.is_ascii_digit() && b.is_ascii_digit())
                    .then(|| i64::from(a - b'0') * 10 + i64::from(b - b'0'))
            };
            let (sign, hh, mm) = match ob {
                [s @ (b'+' | b'-'), h1, h2, b':', m1, m2] => (
                    *s,
                    two(*h1, *h2).ok_or_else(no)?,
                    two(*m1, *m2).ok_or_else(no)?,
                ),
                _ => return Err(no()),
            };
            if hh > 23 || mm > 59 {
                return Err(no());
            }
            let v = hh * 3600 + mm * 60;
            if sign == b'-' {
                -v
            } else {
                v
            }
        }
    };
    secs += (h * 3600 + mi * 60 + se - off) as f64 + frac;
    Ok(secs)
}

pub fn id_of(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::String(s) => Some(s.clone()),
        Value::Object(o) => o.get("id").and_then(Value::as_str).map(String::from),
        _ => None,
    }
}

pub fn subjects(cred: &Obj) -> Vec<String> {
    match cred.get("credentialSubject") {
        Some(Value::Array(a)) => a.iter().filter_map(|s| id_of(Some(s))).collect(),
        other => id_of(other).into_iter().collect(),
    }
}

pub fn check_dates(cred: &Obj, now: f64) -> VcResult<()> {
    let until = if cred.contains_key("validUntil") {
        Some("validUntil")
    } else if cred.contains_key("expirationDate") {
        Some("expirationDate")
    } else {
        None
    };
    if let Some(f) = until {
        if when(cred.get(f), f)? < now - LEEWAY_S {
            return fail("the credential has expired");
        }
    }
    for f in ["validFrom", "issuanceDate"] {
        if cred.contains_key(f) && when(cred.get(f), f)? > now + LEEWAY_S {
            return fail("the credential is not valid yet");
        }
    }
    Ok(())
}

pub async fn accept(sh: &Shared, cred: &Obj, issuer: &Issuer, now: f64) -> VcResult<String> {
    check_dates(cred, now)?;
    let t = check_type(issuer, cred.get("type"))?;
    status::check_bitstring(sh, cred, issuer, now).await?;
    Ok(t)
}

/// The holder's DID and key, from a did:key or did:jwk only. The holder's proof is checked
/// before anyone is trusted, so resolving a did:web here would fetch whatever host the caller
/// names (an internal address, any port) and echo how it failed.
pub fn holder_key(url: Option<&Value>) -> VcResult<(String, Value)> {
    match url.and_then(Value::as_str) {
        Some(u) if u.starts_with("did:key:") || u.starts_with("did:jwk:") => {
            Ok(dids::resolve_local(u)?.expect("did:key and did:jwk resolve locally"))
        }
        _ => fail("the holder key must be a did:key or did:jwk"),
    }
}

// -- jwt_vc_json -----------------------------------------------------------------------------

/// The credential in a VC JWT (1.1 `vc` claim or 2.0 payload) and the issuer it names.
pub fn vc_from_jwt(token: &str) -> VcResult<(Obj, Option<String>)> {
    let p = jose::split(token).map_err(super::from_jose)?.payload;
    if let Some(vc) = p.get("vc").and_then(Value::as_object) {
        let mut cred = vc.clone();
        let iss = p.get("iss");
        if cred.contains_key("issuer")
            && iss.is_some()
            && id_of(cred.get("issuer")).map(Value::String).as_ref() != iss
        {
            return fail("the credential's iss and vc.issuer disagree");
        }
        if !cred.contains_key("issuer") {
            cred.insert("issuer".into(), iss.cloned().unwrap_or(Value::Null));
        }
        if let (Some(sub), Some(cs)) = (
            p.get("sub").and_then(Value::as_str),
            cred.get("credentialSubject").and_then(Value::as_object),
        ) {
            let mut n = Map::new();
            n.insert("id".into(), Value::String(sub.into()));
            for (k, v) in cs {
                n.insert(k.clone(), v.clone());
            }
            cred.insert("credentialSubject".into(), Value::Object(n));
        }
        let named = iss
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .or_else(|| id_of(cred.get("issuer")));
        return Ok((cred, named));
    }
    let named = id_of(p.get("issuer"));
    Ok((p, named))
}

pub async fn verify_vc_jwt(
    sh: &Shared,
    token: &str,
    issuers: &[Issuer],
    now: f64,
) -> VcResult<(Issuer, Obj, Obj, String)> {
    let (cred, iss) = vc_from_jwt(token)?;
    let issuer = find(issuers, iss.as_deref(), "jwt_vc_json")?;
    let (_, payload) = verify_issued(sh, token, issuer, "credential", now).await?;
    if let Err(e) = jose::check_times(&payload, Some(now), LEEWAY_S, false) {
        return fail(if e.0.contains("expired") {
            "the credential has expired".to_string()
        } else {
            format!("the credential: {}", e.0)
        });
    }
    let t = accept(sh, &cred, issuer, now).await?;
    Ok((issuer.clone(), cred, payload, t))
}

fn enveloped(item: &Value) -> VcResult<String> {
    if let Some(s) = item.as_str() {
        return Ok(s.to_string());
    }
    let ty = item.get("type");
    let is_env = ty.and_then(Value::as_str) == Some("EnvelopedVerifiableCredential")
        || ty
            .and_then(Value::as_array)
            .is_some_and(|a| a.len() == 1 && a[0] == "EnvelopedVerifiableCredential");
    if item.is_object() && is_env {
        let data = item.get("id").and_then(Value::as_str).unwrap_or("");
        for prefix in ["data:application/vc+jwt,", "data:application/vc-ld+jwt,"] {
            if let Some(t) = data.strip_prefix(prefix) {
                return Ok(t.to_string());
            }
        }
    }
    fail("a credential in the presentation is neither a JWT nor an enveloped VC JWT")
}

fn types_include(v: Option<&Value>, t: &str) -> bool {
    match v {
        Some(Value::Array(a)) => a.iter().any(|x| x.as_str() == Some(t)),
        Some(Value::String(s)) => s == t,
        _ => false,
    }
}

pub fn items_of(v: Option<&Value>) -> Vec<Value> {
    match v {
        Some(Value::Array(a)) => a.clone(),
        Some(Value::Null) | None => vec![],
        Some(Value::Bool(false)) => vec![],
        Some(Value::String(s)) if s.is_empty() => vec![],
        Some(Value::Object(o)) if o.is_empty() => vec![],
        Some(Value::Number(n)) if n.as_f64() == Some(0.0) => vec![],
        Some(x) => vec![x.clone()],
    }
}

/// (issuer, credential, type) of a verified jwt_vc_json presentation.
pub async fn verify_jwt_vp(
    sh: &Shared,
    vp: &Value,
    issuers: &[Issuer],
    nonce: &str,
    client_id: &str,
    now: f64,
) -> VcResult<(Issuer, Obj, String)> {
    let Some(vp) = vp.as_str() else {
        return fail("a jwt_vc_json presentation must be a JWT");
    };
    let jws = jose::split(vp).map_err(super::from_jose)?;
    let (header, unverified) = (&jws.header, &jws.payload);
    let mut holder_did = None;
    let key;
    if header
        .get("kid")
        .and_then(Value::as_str)
        .is_some_and(|k| k.starts_with("did:"))
    {
        let (d, k) = holder_key(header.get("kid"))?;
        holder_did = Some(d);
        key = k;
    } else if let Some(j) = header.get("jwk").filter(|j| j.is_object()) {
        key = j.clone();
    } else if unverified
        .get("iss")
        .and_then(Value::as_str)
        .is_some_and(|i| i.starts_with("did:key:") || i.starts_with("did:jwk:"))
    {
        let (d, k) = holder_key(unverified.get("iss"))?;
        holder_did = Some(d);
        key = k;
    } else {
        return fail("the presentation does not say which holder key signed it (kid or jwk)");
    }
    let (_, p) = verify_jws(vp, std::slice::from_ref(&key), "presentation")?;
    if p.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return fail("the presentation is for another sign-in (its nonce does not match)");
    }
    let aud = p.get("aud");
    let aud_ok = aud.and_then(Value::as_str) == Some(client_id)
        || aud
            .and_then(Value::as_array)
            .is_some_and(|a| a.iter().any(|x| x.as_str() == Some(client_id)));
    if !aud_ok {
        return fail("the presentation is addressed to another verifier (aud does not match)");
    }
    jose::check_times(&p, Some(now), LEEWAY_S, false)
        .map_err(|e| super::err(format!("the presentation is not valid now: {}", e.0)))?;
    if let Some(h) = &holder_did {
        if p.get("iss")
            .is_some_and(|i| !i.is_null() && i.as_str() != Some(h.as_str()))
        {
            return fail("the presentation's iss is not the key that signed it");
        }
    }
    let body = p.get("vp").and_then(Value::as_object).unwrap_or(&p);
    if !types_include(body.get("type"), "VerifiablePresentation") {
        return fail("the presentation is not a VerifiablePresentation");
    }
    if let Some(h) = &holder_did {
        if id_of(body.get("holder")).is_some_and(|x| &x != h) {
            return fail("the presentation names another holder than the key that signed it");
        }
    }
    let items = items_of(body.get("verifiableCredential"));
    if items.is_empty() {
        return fail("the presentation carries no credential");
    }
    let tp = jose::thumbprint(&key).map_err(super::from_jose)?;
    let mut first = None;
    for item in &items {
        let (issuer, cred, payload, t) = verify_vc_jwt(sh, &enveloped(item)?, issuers, now).await?;
        let cnf = payload
            .get("cnf")
            .filter(|c| c.is_object())
            .or_else(|| cred.get("cnf"));
        let mut subs = subjects(&cred);
        if let Some(s) = payload.get("sub").and_then(Value::as_str) {
            subs.push(s.into());
        }
        let by_did = holder_did.as_ref().is_some_and(|h| subs.contains(h));
        let by_key = cnf
            .and_then(|c| c.get("jwk"))
            .filter(|j| j.is_object())
            .is_some_and(|j| jose::thumbprint(j).ok().as_ref() == Some(&tp));
        if !(by_did || by_key) {
            return fail("the credential belongs to someone else: the presentation's signer is not its subject");
        }
        if first.is_none() {
            first = Some((issuer, cred, t));
        }
    }
    Ok(first.expect("at least one credential"))
}

// -- status list credentials (status.rs) ------------------------------------------------------

/// A fetched BitstringStatusListCredential, verified as coming from `issuer`.
pub async fn verify_status_credential(
    sh: &Shared,
    raw: &[u8],
    issuer: &Issuer,
    now: f64,
) -> VcResult<Obj> {
    let text = String::from_utf8_lossy(raw).trim().to_string();
    let cred = match serde_json::from_str::<Value>(&text) {
        Ok(Value::Object(doc)) => {
            if id_of(doc.get("issuer")).as_deref() != Some(issuer.id.as_str()) {
                return fail("the status list is issued by another issuer than the credential");
            }
            ldp::verify_proof(
                sh,
                &doc,
                "assertionMethod",
                "status list",
                Some(issuer),
                now,
            )
            .await?;
            doc
        }
        _ => {
            let (cred, iss) = vc_from_jwt(&text)?;
            if iss.as_deref() != Some(issuer.id.as_str()) {
                return fail("the status list is issued by another issuer than the credential");
            }
            let (_, payload) = verify_issued(sh, &text, issuer, "status list", now).await?;
            jose::check_times(&payload, Some(now), LEEWAY_S, false)
                .map_err(|e| super::err(format!("the status list is not current: {}", e.0)))?;
            cred
        }
    };
    check_dates(&cred, now)?;
    Ok(cred)
}
