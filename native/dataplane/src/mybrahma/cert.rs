// SPDX-License-Identifier: AGPL-3.0-only
//! Node certificates, the signed directory and revocation list (docs/mybrahma-api.md), and mesh
//! admission by certificate.
//!
//! A peer's certificate counts only when all of these hold (the API's five checks):
//! 1. a CA key this build trusts signed it (the header's `kid` picks the key; several allow a
//!    rotation);
//! 2. `typ` is mybrahma-node+jwt and `iss` is mybrahma-node-ca;
//! 3. it is in date (LEEWAY_S of leeway);
//! 4. `sub` is the identity key the peer proved in the handshake, so a copied certificate is
//!    useless on another machine;
//! 5. `sub` is not on the current revocation list.
//!
//! The trusted CA keys are NODE_CA_KEYS (the production node CA; brahma/mybrahma/cert.py holds the
//! same key for the CLI) and BRAHMA_NODE_CA_JWKS (a JSON list of public JWKs) for a staging
//! mothership and for tests, read from this process's environment.
//!
//! Admission (spec: "How the certificate sits beside the existing ways in"):
//!
//! | Path                     | Admitted | Work                                         |
//! |--------------------------|----------|----------------------------------------------|
//! | LAN beacon (mesh key)    | yes      | everything; no certificate needed            |
//! | Federation allowlist     | yes      | everything; a revoked certificate is flagged, and the owner, who added the key, decides |
//! | Public pool, certified   | yes      | as before (probation, Sybil caps)            |
//! | Public pool, uncertified | yes      | only work that needs no trust: kept out of expert placement (`work: "untrusted"`), so no prompt's vectors reach it |
//! | Public pool, revoked     | no       | refused                                      |
//!
//! "Public pool" is this node's decision (`treat_as_public`): the peer says it is public, or the
//! owner marked the key public (config.json `public_peers`), or this node is in public mode and the
//! owner did not mark the key trusted. A peer the owner marked trusted takes the allowlist path.

use std::collections::HashSet;

use serde_json::{json, Map, Value};

use crate::auth::jose::{self, KeySource};

/// The mothership node CA's public keys (Ed25519 JWKs), made with scripts/node_ca_tool.py on
/// 16 Dec 2026 (its private half never leaves the mothership).
const NODE_CA_KEYS: [(&str, &str); 1] = [(
    "K_p62iBZfZk_A_u7DgocgajrApHEaKmgQ5PiwxK-hSQ",
    "nofk0xt2hrGVblnCiIsO8jXhpwHiaAhzZzMOqe4zi-k",
)];
pub const ENV_KEYS: &str = "BRAHMA_NODE_CA_JWKS";
/// the mothership's signed-request skew: a node it accepts also accepts what it signs
pub const LEEWAY_S: f64 = 300.0;
pub const MAX_CERT_CHARS: usize = 2048;
pub const TYP_CERT: &str = "mybrahma-node+jwt";
pub const TYP_DIRECTORY: &str = "mybrahma-directory+jwt";
pub const TYP_REVOCATIONS: &str = "mybrahma-revocations+jwt";
pub const CA_ISSUER: &str = "mybrahma-node-ca";

pub fn ca_keys() -> Vec<Value> {
    let mut keys: Vec<Value> = NODE_CA_KEYS
        .iter()
        .map(|(x, kid)| json!({"kty": "OKP", "crv": "Ed25519", "x": x, "kid": kid}))
        .collect();
    let raw = std::env::var(ENV_KEYS).unwrap_or_default();
    if !raw.trim().is_empty() {
        let extra = match serde_json::from_str::<Value>(raw.trim()) {
            Ok(Value::Array(a)) => a,
            Ok(v) => vec![v],
            Err(_) => vec![],
        };
        for k in extra {
            let ok = k.get("kty") == Some(&json!("OKP"))
                && k.get("crv").is_some_and(Value::is_string)
                && k.get("x").is_some_and(Value::is_string);
            if ok {
                let mut k = k;
                if let Some(o) = k.as_object_mut() {
                    o.remove("d"); // never keep a private part
                }
                keys.push(k);
            } else {
                log::warn!("mybrahma: a key in {ENV_KEYS} is not an Ed25519 JWK; skipped");
            }
        }
    }
    keys
}

fn verify(jws: &str, typ: &str) -> Result<Map<String, Value>, String> {
    if jws.len() > (1 << 22) {
        return Err("not a signed document".into());
    }
    let header = jose::split(jws).map_err(|e| e.0)?.header;
    let keys = ca_keys();
    let kid = header.get("kid").and_then(Value::as_str).unwrap_or("");
    let by_kid: Vec<&Value> = keys
        .iter()
        .filter(|k| !kid.is_empty() && jose::thumbprint(k).ok().as_deref() == Some(kid))
        .collect();
    let tried: Vec<&Value> = if by_kid.is_empty() {
        keys.iter().collect()
    } else {
        by_kid
    };
    let mut last = String::new();
    for k in tried {
        match jose::verify(jws, KeySource::Jwk(k), &["EdDSA"]) {
            Ok((h, claims)) => {
                if h.get("typ").and_then(Value::as_str) != Some(typ) {
                    return Err(format!(
                        "wrong type {}",
                        h.get("typ").unwrap_or(&Value::Null)
                    ));
                }
                if claims.get("iss").and_then(Value::as_str) != Some(CA_ISSUER) {
                    return Err("wrong issuer".into());
                }
                return Ok(claims);
            }
            Err(e) => last = e.0,
        }
    }
    Err(format!("not signed by the Mybrahma CA ({last})"))
}

/// Why a certificate does not count.
#[derive(Debug)]
pub enum CertError {
    Expired(String),
    Invalid(String),
}

impl std::fmt::Display for CertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CertError::Expired(e) => write!(f, "expired: {e}"),
            CertError::Invalid(e) => f.write_str(e),
        }
    }
}

/// The certificate's claims if it passes the five checks (`key` None skips check 4).
pub fn check_certificate(
    cert: &str,
    key: Option<&str>,
    revoked: Option<&HashSet<String>>,
    now: f64,
    check_time: bool,
) -> Result<Map<String, Value>, CertError> {
    if cert.len() > MAX_CERT_CHARS {
        return Err(CertError::Invalid("no certificate".into()));
    }
    let claims = verify(cert, TYP_CERT).map_err(CertError::Invalid)?;
    let tier_ok = matches!(
        claims.get("tier").and_then(Value::as_str),
        Some("gold" | "silver" | "none")
    );
    if !tier_ok || !claims.get("acct").is_some_and(Value::is_string) {
        return Err(CertError::Invalid("malformed certificate".into()));
    }
    if check_time {
        jose::check_times(&claims, Some(now), LEEWAY_S, true)
            .map_err(|e| CertError::Expired(e.0))?;
    }
    let sub = claims.get("sub").and_then(Value::as_str);
    if key.is_some_and(|k| sub != Some(k)) {
        return Err(CertError::Invalid("issued to another key".into()));
    }
    if revoked.is_some_and(|r| sub.is_some_and(|s| r.contains(s))) {
        return Err(CertError::Invalid("revoked".into()));
    }
    Ok(claims)
}

/// A certificate's status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Certified,
    Expired,
    Revoked,
    Invalid,
    None,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Certified => "certified",
            Status::Expired => "expired",
            Status::Revoked => "revoked",
            Status::Invalid => "invalid",
            Status::None => "none",
        }
    }
}

/// The status, with the claims when they could be read.
pub fn status(
    cert: Option<&str>,
    key: Option<&str>,
    revoked: Option<&HashSet<String>>,
    now: f64,
) -> (Status, Option<Map<String, Value>>) {
    let Some(cert) = cert.filter(|c| !c.is_empty()) else {
        return (Status::None, None);
    };
    let err = match check_certificate(cert, key, revoked, now, true) {
        Ok(c) => return (Status::Certified, Some(c)),
        Err(e) => e,
    };
    let Ok(claims) = check_certificate(cert, key, None, now, false) else {
        return (Status::Invalid, None);
    };
    let sub = claims.get("sub").and_then(Value::as_str);
    if revoked.is_some_and(|r| sub.is_some_and(|s| r.contains(s))) {
        return (Status::Revoked, Some(claims));
    }
    match err {
        CertError::Expired(_) => (Status::Expired, Some(claims)),
        CertError::Invalid(_) => (Status::Invalid, Some(claims)),
    }
}

/// A directory or revocation list reply (`{"jws": ...}`): its verified, in-date payload.
pub fn check_list(doc: &Value, typ: &str, now: f64) -> Result<Map<String, Value>, String> {
    let jws = doc
        .get("jws")
        .and_then(Value::as_str)
        .ok_or("not a signed document")?;
    let claims = verify(jws, typ)?;
    jose::check_times(&claims, Some(now), LEEWAY_S, true)
        .map_err(|e| format!("out of date: {}", e.0))?;
    Ok(claims)
}

/// Revoked public keys from a stored list, or None when there is none in date (then only
/// certificates are the check, as the API says).
pub fn revoked_set(doc: &Value, now: f64) -> Option<HashSet<String>> {
    let claims = check_list(doc, TYP_REVOCATIONS, now).ok()?;
    Some(
        claims
            .get("revoked")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|r| r.get("sub"))
                    .map(|s| s.as_str().map_or_else(|| s.to_string(), str::to_string))
                    .collect()
            })
            .unwrap_or_default(),
    )
}

// -- admission -----------------------------------------------------------------------------

/// The peer's certificate status, checked against the key it proved in the handshake. A revoked
/// key stays revoked when the peer leaves its certificate out.
pub fn peer_status(
    info: &Map<String, Value>,
    revoked: Option<&HashSet<String>>,
    now: f64,
) -> (Status, Option<Map<String, Value>>) {
    let key = info.get("key").and_then(Value::as_str);
    if revoked.is_some_and(|r| key.is_some_and(|k| r.contains(k))) {
        return (Status::Revoked, None);
    }
    match info.get("mbcert").and_then(Value::as_str) {
        Some(c) if c.len() <= MAX_CERT_CHARS => status(Some(c), key, revoked, now),
        _ => (Status::None, None),
    }
}

/// How a peer arrives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Lan,
    Allowlist,
    Public,
}

/// The table: (admitted, work "full" | "untrusted", flag).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub admit: bool,
    pub work: Option<&'static str>,
    pub flag: Option<&'static str>,
}

pub fn decide(path: Path, status: Status) -> Decision {
    let d = |admit, work, flag| Decision { admit, work, flag };
    match (path, status) {
        (Path::Lan | Path::Allowlist, Status::Revoked) => d(true, Some("full"), Some("revoked")),
        (Path::Lan | Path::Allowlist, _) => d(true, Some("full"), None),
        (Path::Public, Status::Revoked) => d(false, None, Some("revoked")),
        (Path::Public, Status::Certified) => d(true, Some("full"), None),
        (Path::Public, _) => d(true, Some("untrusted"), Some("unverified")),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::auth::jose::sign::{jws, PrivateKey};

    /// A throwaway CA, trusted through BRAHMA_NODE_CA_JWKS (the tests in this crate share it).
    pub(crate) fn ca() -> &'static PrivateKey {
        static CA: std::sync::OnceLock<PrivateKey> = std::sync::OnceLock::new();
        CA.get_or_init(|| {
            let k = PrivateKey::ed25519();
            std::env::set_var(ENV_KEYS, json!([k.jwk()]).to_string());
            k
        })
    }

    pub(crate) fn sign(payload: Value, typ: &str) -> String {
        let k = ca();
        let kid = jose::thumbprint(&k.jwk()).unwrap();
        jws(&payload, k, "EdDSA", &json!({"typ": typ, "kid": kid}))
    }

    pub(crate) fn cert_for(sub: &str, acct: &str, tier: &str, now: f64, life: f64) -> String {
        sign(
            json!({"iss": CA_ISSUER, "sub": sub, "acct": acct, "tier": tier, "nbf": now - 300.0,
                   "iat": now - 300.0, "exp": now + life, "jti": "x"}),
            TYP_CERT,
        )
    }

    pub(crate) fn revocations(subs: &[&str], now: f64) -> Value {
        let revoked: Vec<Value> = subs.iter().map(|s| json!({"sub": s, "at": now})).collect();
        json!({"jws": sign(json!({"iss": CA_ISSUER, "iat": now, "exp": now + 7200.0,
                                  "revoked": revoked}), TYP_REVOCATIONS)})
    }

    // test_mybrahma_node.py::test_admission_follows_the_specs_table
    #[test]
    fn admission_follows_the_specs_table() {
        use Status::*;
        for path in [Path::Lan, Path::Allowlist] {
            for st in [Certified, Expired, Revoked, Invalid, None] {
                let d = decide(path, st);
                assert!(d.admit && d.work == Some("full"));
                assert_eq!(d.flag, (st == Revoked).then_some("revoked"));
            }
        }
        assert_eq!(
            decide(Path::Public, Certified),
            Decision {
                admit: true,
                work: Some("full"),
                flag: Option::None
            }
        );
        assert!(!decide(Path::Public, Revoked).admit);
        for st in [Expired, Invalid, None] {
            assert_eq!(decide(Path::Public, st).work, Some("untrusted"));
        }
    }

    #[test]
    fn certificate_status_covers_each_case() {
        let now = 1_764_000_000.0;
        let (a, b) = ("a".repeat(64), "b".repeat(64));
        let good = cert_for(&a, "acct", "gold", now, 86400.0);
        assert_eq!(
            status(Some(&good), Some(&a), Option::None, now).0,
            Status::Certified
        );
        // a copied certificate is useless on another machine
        assert_eq!(
            status(Some(&good), Some(&b), Option::None, now).0,
            Status::Invalid
        );
        // a clock two minutes slow still accepts it; one a day late does not
        assert_eq!(
            status(Some(&good), Some(&a), Option::None, now - 120.0).0,
            Status::Certified
        );
        let (st, claims) = status(Some(&good), Some(&a), Option::None, now + 2.0 * 86400.0);
        assert!(st == Status::Expired && claims.unwrap()["acct"] == "acct");
        let rev = revoked_set(&revocations(&[&a], now), now).unwrap();
        assert_eq!(
            status(Some(&good), Some(&a), Some(&rev), now).0,
            Status::Revoked
        );
        assert_eq!(
            status(Option::None, Some(&a), Option::None, now).0,
            Status::None
        );
        // a revoked key stays revoked when the peer leaves its certificate out
        let info = json!({"key": a}).as_object().unwrap().clone();
        assert_eq!(peer_status(&info, Some(&rev), now).0, Status::Revoked);
        assert_eq!(peer_status(&info, Option::None, now).0, Status::None);
        // a list out of date counts as none
        assert!(revoked_set(&revocations(&[&a], now), now + 3.0 * 3600.0).is_none());
        // a self-signed certificate does not count
        let other = PrivateKey::ed25519();
        let forged = jws(
            &json!({"iss": CA_ISSUER, "sub": a, "acct": "x", "tier": "gold", "exp": now + 9e4}),
            &other,
            "EdDSA",
            &json!({"typ": TYP_CERT}),
        );
        assert_eq!(
            status(Some(&forged), Some(&a), Option::None, now).0,
            Status::Invalid
        );
    }
}
