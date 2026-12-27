// SPDX-License-Identifier: LicenseRef-Brahma-Commercial
//! Decentralized identifiers for issuers and holders: did:key, did:jwk and did:web.
//!
//! ```text
//! did:key   the key is the identifier: multibase base58btc of a multicodec key
//!           (Ed25519 0xed, P-256 0x1200 compressed). Nothing is fetched.
//! did:jwk   the identifier is a base64url JWK; its one key is "#0". Nothing is fetched.
//! did:web   a DID document fetched over HTTPS from the domain the DID names. The document
//!           must name itself, and the key must be listed under the verification relationship
//!           the proof claims (assertionMethod, authentication).
//! ```
//!
//! Other methods are refused with their name, so an operator knows what the wallet sent.

use super::{fail, Shared, VcResult};
use crate::auth::jose::{self, PublicKey};
use crate::auth::methods::unquote_plus;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

const B58: &[u8] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
pub const ED25519_PUB: u64 = 0xED;
pub const P256_PUB: u64 = 0x1200;
pub const WEB_TTL_S: f64 = 300.0;
/// Keys and signatures: a did:key is ~48 characters, P-256 values under 100.
pub const B58_CHARS_MAX: usize = 256;

pub fn b58decode(s: &str) -> VcResult<Vec<u8>> {
    if s.chars().count() > B58_CHARS_MAX {
        return fail(format!(
            "a base58 value of {} characters (at most {B58_CHARS_MAX})",
            s.chars().count()
        ));
    }
    let mut n: Vec<u8> = Vec::new(); // big-endian
    for c in s.chars() {
        let Some(d) = B58.iter().position(|&b| b as char == c) else {
            return fail(format!("'{c}' is not a base58 character"));
        };
        let mut carry = d as u32;
        for byte in n.iter_mut().rev() {
            let x = *byte as u32 * 58 + carry;
            *byte = x as u8;
            carry = x >> 8;
        }
        while carry > 0 {
            n.insert(0, carry as u8);
            carry >>= 8;
        }
    }
    let zeros = s.chars().take_while(|&c| c == '1').count();
    let mut out = vec![0u8; zeros];
    out.extend(n.into_iter().skip_while(|&b| b == 0));
    Ok(out)
}

pub fn b58encode(b: &[u8]) -> String {
    let mut digits: Vec<u8> = Vec::new(); // little-endian base 58
    for &byte in b {
        let mut carry = byte as u32;
        for d in digits.iter_mut() {
            let x = (*d as u32) * 256 + carry;
            *d = (x % 58) as u8;
            carry = x / 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }
    let zeros = b.iter().take_while(|&&x| x == 0).count();
    let mut out = "1".repeat(zeros);
    out.extend(digits.iter().rev().map(|&d| B58[d as usize] as char));
    out
}

/// base58btc ("z") and base64url ("u"), the two encodings these specs use.
pub fn multibase_decode(s: &str) -> VcResult<Vec<u8>> {
    let mut cs = s.chars();
    match (cs.next(), s.chars().count() >= 2) {
        (Some('z'), true) => b58decode(&s[1..]),
        (Some('u'), true) => jose::b64d(&s[1..])
            .map_err(|_| super::err("a multibase base64url value does not decode")),
        (Some(c), true) => fail(format!(
            "multibase prefix '{c}' is not supported (only z and u)"
        )),
        _ => fail("an empty multibase value"),
    }
}

fn varint(b: &[u8]) -> VcResult<(u64, usize)> {
    let mut n = 0u64;
    for (i, &byte) in b.iter().take(9).enumerate() {
        n |= ((byte & 0x7f) as u64) << (7 * i);
        if byte & 0x80 == 0 {
            return Ok((n, i + 1));
        }
    }
    fail("a multicodec prefix does not end")
}

/// A public JWK from a Multikey publicKeyMultibase (or a did:key's method-specific id).
pub fn multikey_to_jwk(mb: &str) -> VcResult<Value> {
    let raw = multibase_decode(mb)?;
    let (code, n) = varint(&raw)?;
    let key = &raw[n..];
    match code {
        ED25519_PUB => {
            if key.len() != 32 {
                return fail("an Ed25519 multikey is not 32 bytes");
            }
            Ok(json!({"kty": "OKP", "crv": "Ed25519", "x": jose::b64e(key)}))
        }
        P256_PUB => {
            let pk = p256::PublicKey::from_sec1_bytes(key)
                .map_err(|_| super::err("a P-256 multikey is not a point on the curve"))?;
            use p256::elliptic_curve::sec1::ToEncodedPoint;
            let pt = pk.to_encoded_point(false);
            Ok(json!({"kty": "EC", "crv": "P-256",
                      "x": jose::b64e(pt.x().expect("uncompressed")),
                      "y": jose::b64e(pt.y().expect("uncompressed"))}))
        }
        _ => fail(format!(
            "multicodec key type 0x{code:x} is not supported (Ed25519 and P-256 are)"
        )),
    }
}

/// The did:key / Multikey form of a public Ed25519 or P-256 JWK.
pub fn jwk_to_multikey(jwk: &Value) -> VcResult<String> {
    let s = |k: &str| jwk.get(k).and_then(Value::as_str).unwrap_or("");
    let d = |k: &str| jose::b64d(s(k)).map_err(|_| super::err("a JWK value does not decode"));
    match (s("kty"), s("crv")) {
        ("OKP", "Ed25519") => {
            let mut b = vec![0xed, 0x01];
            b.extend(d("x")?);
            Ok(format!("z{}", b58encode(&b)))
        }
        ("EC", "P-256") => {
            let y = d("y")?;
            let mut b = vec![0x80, 0x24, 2 + (y.last().copied().unwrap_or(0) & 1)];
            b.extend(d("x")?);
            Ok(format!("z{}", b58encode(&b)))
        }
        _ => fail("only Ed25519 and P-256 keys have a did:key form here"),
    }
}

/// ("did:method:id", "#fragment") of a DID URL; the fragment may be empty.
pub fn split_url(url: &str) -> VcResult<(String, String)> {
    if !url.starts_with("did:") {
        return fail(format!("{url:?} is not a DID"));
    }
    Ok(match url.split_once('#') {
        Some((did, frag)) if !frag.is_empty() => (did.into(), format!("#{frag}")),
        Some((did, _)) => (did.into(), String::new()),
        None => (url.into(), String::new()),
    })
}

/// The same for a JSON value that should be a DID URL string.
pub fn split_value(v: Option<&Value>) -> VcResult<(String, String)> {
    match v.and_then(Value::as_str) {
        Some(s) => split_url(s),
        None => fail(format!(
            "{} is not a DID",
            v.map(Value::to_string).unwrap_or_else(|| "None".into())
        )),
    }
}

fn unquote(s: &str) -> String {
    unquote_plus(&s.replace('+', "%2B"))
}

pub fn web_url(did: &str) -> VcResult<String> {
    let parts: Vec<&str> = did.split(':').skip(2).collect();
    if parts.first().map_or(true, |p| p.is_empty()) {
        return fail(format!("{did} names no domain"));
    }
    let host = unquote(parts[0]);
    if host.contains('/') || host.contains('@') {
        return fail(format!("{did} has a malformed domain"));
    }
    let path: Vec<String> = parts[1..].iter().map(|p| unquote(p)).collect();
    Ok(if path.is_empty() {
        format!("https://{host}/.well-known/did.json")
    } else {
        format!("https://{host}/{}/did.json", path.join("/"))
    })
}

async fn web_doc(sh: &Shared, did: &str) -> VcResult<Value> {
    let now = crate::auth::now();
    if let Some((at, doc)) = sh.web.lock().unwrap_or_else(|e| e.into_inner()).get(did) {
        if now - at < WEB_TTL_S {
            return Ok(doc.clone());
        }
    }
    let doc = crate::auth::net::get_json(&*sh.fetch, &web_url(did)?, None)
        .await
        .map_err(|e| {
            super::err(format!(
                "the DID document of {did} cannot be fetched: {}",
                e.0
            ))
        })?;
    if doc.get("id").and_then(Value::as_str) != Some(did) {
        return fail(format!(
            "the DID document fetched for {did} names {} instead",
            super::repr(doc.get("id"))
        ));
    }
    sh.web
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(did.into(), (now, doc.clone()));
    Ok(doc)
}

fn public_jwk(jwk: &Map<String, Value>) -> VcResult<Value> {
    let kept: Map<String, Value> = jwk
        .iter()
        .filter(|(k, _)| !["d", "p", "q", "dp", "dq", "qi"].contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let v = Value::Object(kept);
    PublicKey::from_jwk(&v).map_err(|e| super::err(format!("a key is not usable: {}", e.0)))?;
    Ok(v)
}

fn vm_jwk(vm: &Map<String, Value>) -> VcResult<Value> {
    if let Some(j) = vm.get("publicKeyJwk").and_then(Value::as_object) {
        return public_jwk(j);
    }
    if let Some(mb) = vm.get("publicKeyMultibase").and_then(Value::as_str) {
        return multikey_to_jwk(mb);
    }
    fail(format!(
        "verification method {} has neither publicKeyJwk nor publicKeyMultibase",
        vm.get("id").and_then(Value::as_str).unwrap_or("None")
    ))
}

fn abs(did: &str, r: &str) -> String {
    if r.starts_with('#') {
        format!("{did}{r}")
    } else {
        r.to_string()
    }
}

/// The DID and public JWK of a did:key or did:jwk, which never fetches anything.
pub fn resolve_local(url: &str) -> VcResult<Option<(String, Value)>> {
    let (did, frag) = split_url(url)?;
    let method = did
        .split(':')
        .nth(1)
        .filter(|_| did.matches(':').count() >= 2)
        .unwrap_or("");
    let rest = did.splitn(3, ':').nth(2).unwrap_or("");
    match method {
        "key" => {
            if !frag.is_empty() && frag[1..] != *rest {
                return fail(format!("{url} names a key that is not the did:key itself"));
            }
            Ok(Some((did.clone(), multikey_to_jwk(rest)?)))
        }
        "jwk" => {
            if !frag.is_empty() && frag != "#0" {
                return fail(format!("a did:jwk has only the key #0, not {frag}"));
            }
            let jwk: Value = jose::b64d(rest)
                .ok()
                .and_then(|b| serde_json::from_slice(&b).ok())
                .ok_or_else(|| super::err(format!("{did} does not hold a JWK")))?;
            let Some(o) = jwk.as_object().filter(|o| !o.contains_key("d")) else {
                return fail(format!("{did} does not hold a public JWK"));
            };
            PublicKey::from_jwk(&Value::Object(o.clone()))
                .map_err(|e| super::err(format!("{did} does not hold a usable key: {}", e.0)))?;
            Ok(Some((did.clone(), jwk)))
        }
        _ => Ok(None),
    }
}

/// The DID and the public JWK a DID URL names. With no fragment, the DID's only key.
/// `purpose` ("assertionMethod", "authentication") is checked against the DID document.
pub async fn resolve(sh: &Shared, url: &str, purpose: Option<&str>) -> VcResult<(String, Value)> {
    if let Some(got) = resolve_local(url)? {
        return Ok(got);
    }
    let (did, frag) = split_url(url)?;
    let method = did
        .split(':')
        .nth(1)
        .filter(|_| did.matches(':').count() >= 2)
        .unwrap_or("");
    if method != "web" {
        return fail(format!(
            "DID method '{}' is not supported (did:key, did:jwk and did:web are)",
            if method.is_empty() { "?" } else { method }
        ));
    }
    let doc = web_doc(sh, &did).await?;
    let mut vms: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
    for vm in doc
        .get("verificationMethod")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        if let (Some(o), Some(id)) = (vm.as_object(), vm.get("id").and_then(Value::as_str)) {
            vms.insert(abs(&did, id), o.clone());
        }
    }
    let mut rel: Option<BTreeSet<String>> = None;
    if let Some(p) = purpose {
        let mut set = BTreeSet::new();
        for r in doc.get(p).and_then(Value::as_array).into_iter().flatten() {
            if let Some(s) = r.as_str() {
                set.insert(abs(&did, s));
            } else if let (Some(o), Some(id)) = (r.as_object(), r.get("id").and_then(Value::as_str))
            {
                vms.entry(abs(&did, id)).or_insert_with(|| o.clone());
                set.insert(abs(&did, id));
            }
        }
        rel = Some(set);
    }
    let want = if !frag.is_empty() {
        format!("{did}{frag}")
    } else {
        let cands: Vec<&String> = match &rel {
            Some(r) => r.iter().collect(),
            None => vms.keys().collect(),
        };
        if cands.len() != 1 {
            return fail(format!(
                "{did} has {} keys and the proof does not say which",
                cands.len()
            ));
        }
        cands[0].clone()
    };
    let Some(vm) = vms.get(&want) else {
        return fail(format!("{did} has no key {want}"));
    };
    if rel.as_ref().is_some_and(|r| !r.contains(&want)) {
        return fail(format!(
            "{want} is not listed under {} in the DID document",
            purpose.unwrap_or("")
        ));
    }
    Ok((did.clone(), vm_jwk(vm)?))
}
