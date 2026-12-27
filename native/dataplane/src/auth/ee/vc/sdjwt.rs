// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! SD-JWT VC presentations (RFC 9901, draft-ietf-oauth-sd-jwt-vc).
//!
//! A presentation is `<issuer-signed JWT>~<disclosure>~...~<KB-JWT>`. The issuer's signature is
//! checked with a trusted issuer's key, each disclosure is matched to a digest the issuer signed
//! (and put back into the claims), and the Key Binding JWT proves the presenter holds the key
//! the credential is bound to (cnf.jwk), for this request (nonce, aud) and this presentation
//! (sd_hash).

use super::issuers::{check_type, find, verify_issued, verify_jws, Issuer};
use super::{fail, repr, status, Shared, VcResult, LEEWAY_S};
use crate::auth::jose;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

pub const TYPS: [&str; 2] = ["dc+sd-jwt", "vc+sd-jwt"];
pub const KB_MAX_AGE_S: f64 = 300.0;
const RESERVED: [&str; 9] = [
    "iss", "nbf", "exp", "cnf", "vct", "status", "_sd", "_sd_alg", "...",
];

fn digest(disclosure: &str) -> String {
    jose::b64e(&Sha256::digest(disclosure.as_bytes()))
}

fn decode_disclosure(d: &str) -> VcResult<Vec<Value>> {
    let arr: Value = jose::b64d(d)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .ok_or_else(|| super::err("a disclosure in the presentation does not decode"))?;
    let Some(arr) = arr
        .as_array()
        .filter(|a| (a.len() == 2 || a.len() == 3) && a[0].is_string())
    else {
        return fail(
            "a disclosure in the presentation is not [salt, name, value] or [salt, value]",
        );
    };
    if arr.len() == 3 && !arr[1].as_str().is_some_and(|n| n != "_sd" && n != "...") {
        return fail("a disclosure names a reserved or non-string claim");
    }
    Ok(arr.clone())
}

struct Walk {
    table: HashMap<String, Vec<Value>>,
    seen: HashSet<String>,
}

impl Walk {
    fn claim(&mut self, dg: &Value) -> VcResult<Option<Vec<Value>>> {
        let Some(dg) = dg.as_str() else {
            return fail("a digest in the credential is not a string");
        };
        if !self.seen.insert(dg.to_string()) {
            return fail("a digest appears twice in the credential");
        }
        Ok(self.table.get(dg).cloned())
    }

    fn walk(&mut self, node: &Value, top: bool) -> VcResult<Value> {
        match node {
            Value::Object(o) => {
                let mut out = Map::new();
                for (k, v) in o {
                    if k == "_sd" || (top && k == "_sd_alg") {
                        continue;
                    }
                    out.insert(k.clone(), self.walk(v, false)?);
                }
                let sd = match o.get("_sd") {
                    None => vec![],
                    Some(Value::Array(a)) => a.clone(),
                    Some(_) => return fail("_sd in the credential is not a list"),
                };
                for dg in &sd {
                    let Some(arr) = self.claim(dg)? else {
                        continue; // not disclosed, or a decoy
                    };
                    if arr.len() != 3 {
                        return fail("an array-element disclosure is used for an object property");
                    }
                    let name = arr[1].as_str().expect("checked").to_string();
                    if out.contains_key(&name) {
                        return fail(format!(
                            "the disclosed claim '{name}' is already in the credential"
                        ));
                    }
                    if top && RESERVED.contains(&name.as_str()) {
                        return fail(format!(
                            "the claim '{name}' may not be selectively disclosed"
                        ));
                    }
                    let v = self.walk(&arr[2], false)?;
                    out.insert(name, v);
                }
                Ok(Value::Object(out))
            }
            Value::Array(a) => {
                let mut out = Vec::new();
                for v in a {
                    match v.as_object() {
                        Some(o) if o.len() == 1 && o.contains_key("...") => {
                            let Some(arr) = self.claim(&o["..."])? else {
                                continue;
                            };
                            if arr.len() != 2 {
                                return fail(
                                    "an object-property disclosure is used for an array element",
                                );
                            }
                            out.push(self.walk(&arr[1], false)?);
                        }
                        _ => out.push(self.walk(v, false)?),
                    }
                }
                Ok(Value::Array(out))
            }
            v => Ok(v.clone()),
        }
    }
}

/// The claims the issuer signed with the disclosed ones put back, `_sd` digests removed.
pub fn disclose(
    payload: &Map<String, Value>,
    disclosures: &[&str],
) -> VcResult<Map<String, Value>> {
    let mut table = HashMap::new();
    for d in disclosures {
        if table.insert(digest(d), decode_disclosure(d)?).is_some() {
            return fail("the same disclosure appears twice");
        }
    }
    let mut w = Walk {
        table,
        seen: HashSet::new(),
    };
    let claims = w.walk(&Value::Object(payload.clone()), true)?;
    if w.table.keys().any(|k| !w.seen.contains(k)) {
        return fail(
            "a disclosure in the presentation was not signed by the issuer (altered, or from \
             another credential)",
        );
    }
    let Value::Object(claims) = claims else {
        unreachable!("an object walks to an object")
    };
    Ok(claims)
}

/// (issuer, disclosed claims, vct) of a verified SD-JWT VC presentation with key binding.
pub async fn verify(
    sh: &Shared,
    presentation: &Value,
    issuers: &[Issuer],
    nonce: &str,
    client_id: &str,
    now: f64,
) -> VcResult<(Issuer, Map<String, Value>, String)> {
    let Some(presentation) = presentation.as_str().filter(|p| p.contains('~')) else {
        return fail("the SD-JWT presentation is not <jwt>~<disclosures>~<kb-jwt>");
    };
    let parts: Vec<&str> = presentation.split('~').collect();
    let (jwt, disclosures, kb) = (parts[0], &parts[1..parts.len() - 1], parts[parts.len() - 1]);
    if kb.is_empty() {
        return fail(
            "the SD-JWT presentation has no Key Binding JWT, so it does not prove who presents it",
        );
    }
    if disclosures.iter().any(|d| d.is_empty()) {
        return fail("the SD-JWT presentation has an empty disclosure");
    }
    let unverified =
        jose::split(jwt).map_err(|e| super::err(format!("the SD-JWT is not a JWS: {}", e.0)))?;
    let typ = unverified.header.get("typ");
    if !typ
        .and_then(Value::as_str)
        .is_some_and(|t| TYPS.contains(&t))
    {
        return fail(format!(
            "the credential has typ {}, not dc+sd-jwt",
            repr(typ)
        ));
    }
    let issuer = find(
        issuers,
        unverified.payload.get("iss").and_then(Value::as_str),
        "dc+sd-jwt",
    )?;
    let (_, payload) = verify_issued(sh, jwt, issuer, "credential", now).await?;
    jose::check_times(&payload, Some(now), LEEWAY_S, false)
        .map_err(|e| super::err(format!("the credential is not valid now: {}", e.0)))?;
    if payload
        .get("_sd_alg")
        .is_some_and(|a| a.as_str() != Some("sha-256"))
    {
        return fail(format!(
            "the credential hashes disclosures with {}; only sha-256 is supported",
            repr(payload.get("_sd_alg"))
        ));
    }
    let claims = disclose(&payload, disclosures)?;
    let vct = check_type(issuer, payload.get("vct"))?;
    let Some(cnf_jwk) = payload
        .get("cnf")
        .and_then(|c| c.get("jwk"))
        .filter(|j| j.is_object())
    else {
        return fail("the credential is not bound to a holder key (cnf.jwk)");
    };
    let kb_typ = jose::split(kb)
        .ok()
        .and_then(|j| j.header.get("typ").cloned());
    if kb_typ.as_ref().and_then(Value::as_str) != Some("kb+jwt") {
        return fail("the Key Binding JWT is missing or does not have typ kb+jwt");
    }
    let (_, kbp) = verify_jws(kb, std::slice::from_ref(cnf_jwk), "Key Binding JWT")?;
    if kbp.get("nonce").and_then(Value::as_str) != Some(nonce) {
        return fail("the Key Binding JWT is for another sign-in (its nonce does not match)");
    }
    if kbp.get("aud").and_then(Value::as_str) != Some(client_id) {
        return fail("the Key Binding JWT is addressed to another verifier (aud does not match)");
    }
    let iat = kbp
        .get("iat")
        .filter(|v| v.is_number())
        .and_then(Value::as_f64);
    if !iat.is_some_and(|iat| iat.is_finite() && iat <= now + 60.0 && now - iat <= KB_MAX_AGE_S) {
        return fail("the Key Binding JWT is not recent (iat)");
    }
    let shown = &presentation[..presentation.len() - kb.len()];
    if kbp.get("sd_hash").and_then(Value::as_str) != Some(digest(shown).as_str()) {
        return fail("the Key Binding JWT does not cover this presentation (sd_hash)");
    }
    if let Some(st) = payload.get("status") {
        status::check_token_status(sh, st, issuer, now).await?;
    }
    Ok((issuer.clone(), claims, vct))
}
