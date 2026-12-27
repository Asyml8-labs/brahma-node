// SPDX-License-Identifier: AGPL-3.0-only
//! JWS and JWK: just what sign-in needs to check signed tokens (brahma/auth/jose.py).
//!
//! Compact JWS only. The caller names the algorithms it accepts; "none", and an algorithm that
//! does not fit the key's type, are refused. The signatures are checked by ring (RSA PKCS#1 and
//! PSS, ECDSA P-256 and P-384, Ed25519) and by auth::p521 (ECDSA P-521). Used by OpenID
//! Connect ID tokens and by the enterprise wallet verifier (SD-JWT VC, VC-JWT).

use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use ring::signature::{self, UnparsedPublicKey};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;

pub const ASYMMETRIC: &[&str] = &[
    "RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA",
    "Ed25519",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoseError(pub String);

impl std::fmt::Display for JoseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for JoseError {}

fn err<T>(msg: impl Into<String>) -> Result<T, JoseError> {
    Err(JoseError(msg.into()))
}

/// base64url without padding; '=', '+' and '/' are refused.
pub fn b64d(s: &str) -> Result<Vec<u8>, JoseError> {
    if s.contains(['=', '+', '/']) {
        return err("not base64url");
    }
    URL_SAFE_NO_PAD
        .decode(s)
        .map_err(|_| JoseError("not base64url".into()))
}

pub fn b64e(b: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(b)
}

/// A public key from a JWK. Private parts are ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PublicKey {
    /// Big-endian modulus and exponent, no leading zeros.
    Rsa {
        n: Vec<u8>,
        e: Vec<u8>,
    },
    /// "P-256", "P-384" or "P-521", with fixed-size coordinates.
    Ec {
        crv: &'static str,
        x: Vec<u8>,
        y: Vec<u8>,
    },
    Ed25519(Vec<u8>),
}

fn curve(crv: &str) -> Option<(&'static str, usize, &'static str)> {
    match crv {
        "P-256" => Some(("P-256", 32, "ES256")),
        "P-384" => Some(("P-384", 48, "ES384")),
        "P-521" => Some(("P-521", 66, "ES512")),
        _ => None,
    }
}

fn strip_zeros(b: Vec<u8>) -> Vec<u8> {
    let i = b.iter().position(|&x| x != 0).unwrap_or(b.len());
    b[i..].to_vec()
}

fn bits(b: &[u8]) -> usize {
    match b.iter().position(|&x| x != 0) {
        Some(i) => (b.len() - i) * 8 - b[i].leading_zeros() as usize,
        None => 0,
    }
}

impl PublicKey {
    pub fn from_jwk(jwk: &Value) -> Result<Self, JoseError> {
        let Some(o) = jwk.as_object() else {
            return err("a JWK must be an object");
        };
        let s = |k: &str| -> Result<&str, JoseError> {
            o.get(k)
                .and_then(Value::as_str)
                .ok_or_else(|| JoseError(format!("incomplete JWK: '{k}'")))
        };
        let kty = o.get("kty").and_then(Value::as_str).unwrap_or("");
        let crv = o.get("crv").and_then(Value::as_str).unwrap_or("");
        match kty {
            "RSA" => {
                let n = strip_zeros(b64d(s("n")?).map_err(|e| JoseError(format!("bad JWK: {e}")))?);
                let e = strip_zeros(b64d(s("e")?).map_err(|e| JoseError(format!("bad JWK: {e}")))?);
                if bits(&n) < 2048 {
                    return err("RSA keys under 2048 bits are refused");
                }
                if e.is_empty() {
                    return err("bad JWK: the RSA exponent is zero");
                }
                Ok(PublicKey::Rsa { n, e })
            }
            "EC" => {
                let Some((name, size, _)) = curve(s("crv")?) else {
                    return err(format!("unsupported key type 'EC' {crv}"));
                };
                let (x, y) = (b64d(s("x")?)?, b64d(s("y")?)?);
                if x.len() != size || y.len() != size {
                    return err("EC coordinates have the wrong length");
                }
                let k = PublicKey::Ec { crv: name, x, y };
                k.check_point()?;
                Ok(k)
            }
            "OKP" if crv == "Ed25519" => {
                let x = b64d(s("x")?)?;
                if x.len() != 32 {
                    return err("bad JWK: an Ed25519 key is 32 bytes");
                }
                Ok(PublicKey::Ed25519(x))
            }
            _ => err(format!("unsupported key type '{kty}' {crv}")
                .trim()
                .to_string()),
        }
    }

    /// The point is on the curve (cryptography refuses one that is not when the key is made).
    fn check_point(&self) -> Result<(), JoseError> {
        let PublicKey::Ec { crv, x, y } = self else {
            return Ok(());
        };
        let mut pt = vec![4u8];
        pt.extend_from_slice(x);
        pt.extend_from_slice(y);
        let ok = match *crv {
            "P-521" => super::p521::on_curve(x, y),
            "P-256" => p256::PublicKey::from_sec1_bytes(&pt).is_ok(),
            // P-384: ring checks the point when it verifies, and refuses a signature on a point
            // that is not on the curve.
            _ => true,
        };
        if ok {
            Ok(())
        } else {
            err("bad JWK: the point is not on the curve")
        }
    }

    /// The public JWK.
    pub fn to_jwk(&self) -> Value {
        match self {
            PublicKey::Rsa { n, e } => {
                serde_json::json!({"kty": "RSA", "n": b64e(n), "e": b64e(e)})
            }
            PublicKey::Ec { crv, x, y } => {
                serde_json::json!({"kty": "EC", "crv": crv, "x": b64e(x), "y": b64e(y)})
            }
            PublicKey::Ed25519(x) => {
                serde_json::json!({"kty": "OKP", "crv": "Ed25519", "x": b64e(x)})
            }
        }
    }

    /// Check `sig` over `msg` with algorithm `alg`.
    pub fn verify(&self, alg: &str, msg: &[u8], sig: &[u8]) -> Result<(), JoseError> {
        let bad = || JoseError("the signature does not verify".into());
        match self {
            PublicKey::Rsa { n, e } => {
                let params: &signature::RsaParameters = match alg {
                    "RS256" => &signature::RSA_PKCS1_2048_8192_SHA256,
                    "RS384" => &signature::RSA_PKCS1_2048_8192_SHA384,
                    "RS512" => &signature::RSA_PKCS1_2048_8192_SHA512,
                    "PS256" => &signature::RSA_PSS_2048_8192_SHA256,
                    "PS384" => &signature::RSA_PSS_2048_8192_SHA384,
                    "PS512" => &signature::RSA_PSS_2048_8192_SHA512,
                    _ if alg.starts_with("ES") => return err(format!("{alg} needs an EC key")),
                    _ => return err(format!("{alg} needs an Ed25519 key")),
                };
                signature::RsaPublicKeyComponents { n, e }
                    .verify(params, msg, sig)
                    .map_err(|_| bad())
            }
            PublicKey::Ec { crv, x, y } => {
                if !alg.starts_with("ES") {
                    return err(format!(
                        "{alg} needs an {} key",
                        if alg.starts_with("RS") || alg.starts_with("PS") {
                            "RSA"
                        } else {
                            "Ed25519"
                        }
                    ));
                }
                let (_, size, want) = curve(crv).expect("known curve");
                if want != alg || sig.len() != 2 * size {
                    return err(format!("{alg} does not fit a {crv} key"));
                }
                let mut pt = vec![4u8];
                pt.extend_from_slice(x);
                pt.extend_from_slice(y);
                match *crv {
                    "P-256" => UnparsedPublicKey::new(&signature::ECDSA_P256_SHA256_FIXED, &pt)
                        .verify(msg, sig)
                        .map_err(|_| bad()),
                    "P-384" => UnparsedPublicKey::new(&signature::ECDSA_P384_SHA384_FIXED, &pt)
                        .verify(msg, sig)
                        .map_err(|_| bad()),
                    _ => super::p521::verify(x, y, msg, sig)
                        .then_some(())
                        .ok_or_else(bad),
                }
            }
            PublicKey::Ed25519(x) => {
                if alg != "EdDSA" && alg != "Ed25519" {
                    return err(format!(
                        "{alg} needs an {} key",
                        if alg.starts_with("ES") { "EC" } else { "RSA" }
                    ));
                }
                UnparsedPublicKey::new(&signature::ED25519, x)
                    .verify(msg, sig)
                    .map_err(|_| bad())
            }
        }
    }
}

/// RFC 7638 JWK thumbprint (SHA-256, base64url).
pub fn thumbprint(jwk: &Value) -> Result<String, JoseError> {
    let req: &[&str] = match jwk.get("kty").and_then(Value::as_str) {
        Some("RSA") => &["e", "kty", "n"],
        Some("EC") => &["crv", "kty", "x", "y"],
        Some("OKP") => &["crv", "kty", "x"],
        _ => return err("unsupported key type"),
    };
    let mut parts = Vec::new();
    for k in req {
        let v = jwk
            .get(*k)
            .and_then(Value::as_str)
            .ok_or_else(|| JoseError(format!("incomplete JWK: '{k}'")))?;
        parts.push(format!("{}:{}", Value::from(*k), Value::from(v)));
    }
    Ok(b64e(&Sha256::digest(
        format!("{{{}}}", parts.join(",")).as_bytes(),
    )))
}

/// A compact JWS, split: header, payload, signing input, signature (nothing verified).
pub struct Jws {
    pub header: Map<String, Value>,
    pub payload: Map<String, Value>,
    pub signing_input: Vec<u8>,
    pub sig: Vec<u8>,
}

pub fn split(token: &str) -> Result<Jws, JoseError> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() != 3 {
        return err("not a compact JWS");
    }
    let undecodable = |e: String| JoseError(format!("undecodable JWS: {e}"));
    let obj = |s: &str| -> Result<Value, JoseError> {
        serde_json::from_slice(&b64d(s).map_err(|e| undecodable(e.0))?)
            .map_err(|e| undecodable(e.to_string()))
    };
    let (h, p) = (obj(parts[0])?, obj(parts[1])?);
    let sig = b64d(parts[2]).map_err(|e| undecodable(e.0))?;
    let (Value::Object(header), Value::Object(payload)) = (h, p) else {
        return err("a JWS header and payload must be objects");
    };
    Ok(Jws {
        header,
        payload,
        signing_input: format!("{}.{}", parts[0], parts[1]).into_bytes(),
        sig,
    })
}

/// A JSON object (a JOSE header or claim set).
pub type Object = Map<String, Value>;

/// Finds the JWK for a token's header.
pub type KeyLookup<'a> = &'a dyn Fn(&Object) -> Result<Value, JoseError>;

/// Where the key comes from: a key, or a function of the header (a key looked up by "kid").
pub enum KeySource<'a> {
    Key(&'a PublicKey),
    Jwk(&'a Value),
    Lookup(KeyLookup<'a>),
}

/// Check a compact JWS and return (header, payload).
pub fn verify(
    token: &str,
    key: KeySource<'_>,
    algs: &[&str],
) -> Result<(Object, Object), JoseError> {
    let jws = split(token)?;
    let alg = jws.header.get("alg").and_then(Value::as_str).unwrap_or("");
    if !algs.contains(&alg) || !ASYMMETRIC.contains(&alg) {
        let shown = jws
            .header
            .get("alg")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "None".into());
        return err(format!("algorithm {shown} is not accepted here"));
    }
    if jws
        .header
        .get("crit")
        .is_some_and(|c| !c.is_null() && c != &Value::Array(vec![]) && c != "")
    {
        return err("critical header parameters are not supported");
    }
    let owned;
    let k = match key {
        KeySource::Key(k) => k,
        KeySource::Jwk(j) => {
            owned = PublicKey::from_jwk(j)?;
            &owned
        }
        KeySource::Lookup(f) => {
            owned = PublicKey::from_jwk(&f(&jws.header)?)?;
            &owned
        }
    };
    k.verify(alg, &jws.signing_input, &jws.sig)?;
    Ok((jws.header, jws.payload))
}

/// exp, nbf and iat, with `leeway_s` of clock skew either way.
pub fn check_times(
    payload: &Map<String, Value>,
    now: Option<f64>,
    leeway_s: f64,
    require_exp: bool,
) -> Result<(), JoseError> {
    let now = now.unwrap_or_else(super::now);
    let mut t = HashMap::new();
    for k in ["exp", "nbf", "iat"] {
        if let Some(v) = payload.get(k) {
            match v.as_f64().filter(|x| x.is_finite()) {
                Some(x) => {
                    t.insert(k, x);
                }
                None => return err(format!("{k} is not a number")),
            }
        }
    }
    match t.get("exp") {
        Some(&exp) if now > exp + leeway_s => return err("the token has expired"),
        None if require_exp => return err("the token has no expiry"),
        _ => {}
    }
    if t.get("nbf").is_some_and(|&nbf| now + leeway_s < nbf) {
        return err("the token is not valid yet");
    }
    if t.get("iat").is_some_and(|&iat| now + leeway_s < iat) {
        return err("the token was issued in the future");
    }
    Ok(())
}

/// Fetches a key set document (net::Fetch::get_json in the node, a fake in tests).
pub type FetchJson = std::sync::Arc<
    dyn Fn(&str) -> futures::future::BoxFuture<'static, Result<Value, String>> + Send + Sync,
>;

struct Cached {
    at: f64,
    keys: Vec<Value>,
}

/// Public keys fetched from a jwks_uri, kept an hour, fetched again (at most once a minute) when
/// a token names a key id the cache has not seen.
pub struct JwksCache {
    fetch: FetchJson,
    ttl_s: f64,
    keys: Mutex<HashMap<String, Cached>>,
    tried: Mutex<HashMap<String, f64>>,
}

impl JwksCache {
    pub fn new(fetch: FetchJson) -> Self {
        JwksCache {
            fetch,
            ttl_s: 3600.0,
            keys: Mutex::new(HashMap::new()),
            tried: Mutex::new(HashMap::new()),
        }
    }

    async fn load(&self, uri: &str, force: bool) -> Result<Vec<Value>, JoseError> {
        let now = super::now();
        {
            let keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = keys.get(uri) {
                let tried = self
                    .tried
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(uri)
                    .copied()
                    .unwrap_or(0.0);
                if (!force && now - hit.at < self.ttl_s) || (force && now - tried < 60.0) {
                    return Ok(hit.keys.clone());
                }
            }
        }
        self.tried
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(uri.into(), now);
        let doc = (self.fetch)(uri).await.map_err(JoseError)?;
        let keys: Vec<Value> = doc
            .get("keys")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter(|k| k.is_object()).cloned().collect())
            .unwrap_or_default();
        self.keys.lock().unwrap_or_else(|e| e.into_inner()).insert(
            uri.into(),
            Cached {
                at: now,
                keys: keys.clone(),
            },
        );
        Ok(keys)
    }

    /// The signing key a token's header names.
    pub async fn key_for(
        &self,
        uri: &str,
        header: &Map<String, Value>,
    ) -> Result<Value, JoseError> {
        let kid = header.get("kid").and_then(Value::as_str);
        for force in [false, true] {
            let keys = self.load(uri, force).await?;
            let matched: Vec<&Value> = keys
                .iter()
                .filter(|k| {
                    (kid.is_none() || k.get("kid").and_then(Value::as_str) == kid)
                        && k.get("use").and_then(Value::as_str).unwrap_or("sig") == "sig"
                })
                .collect();
            if matched.len() == 1 || (!matched.is_empty() && kid.is_some()) {
                return Ok(matched[0].clone());
            }
            if kid.is_none() && matched.len() > 1 {
                return err("the token names no key id and the issuer has several keys");
            }
        }
        err(format!("the issuer has no key '{}'", kid.unwrap_or("None")))
    }
}

/// Signing, for tests and for the wallet verifier's request object.
pub mod sign {
    use super::*;
    use ring::rand::SystemRandom;
    use ring::signature::KeyPair as _;

    pub enum PrivateKey {
        Es256(signature::EcdsaKeyPair),
        Es384(signature::EcdsaKeyPair),
        Ed25519(signature::Ed25519KeyPair),
        Rsa(signature::RsaKeyPair, &'static dyn signature::RsaEncoding),
    }

    impl PrivateKey {
        pub fn es256() -> Self {
            let rng = SystemRandom::new();
            let alg = &signature::ECDSA_P256_SHA256_FIXED_SIGNING;
            let pk = signature::EcdsaKeyPair::generate_pkcs8(alg, &rng).expect("keygen");
            PrivateKey::Es256(
                signature::EcdsaKeyPair::from_pkcs8(alg, pk.as_ref(), &rng).expect("key"),
            )
        }

        pub fn es384() -> Self {
            let rng = SystemRandom::new();
            let alg = &signature::ECDSA_P384_SHA384_FIXED_SIGNING;
            let pk = signature::EcdsaKeyPair::generate_pkcs8(alg, &rng).expect("keygen");
            PrivateKey::Es384(
                signature::EcdsaKeyPair::from_pkcs8(alg, pk.as_ref(), &rng).expect("key"),
            )
        }

        pub fn ed25519() -> Self {
            let pk =
                signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("keygen");
            PrivateKey::Ed25519(signature::Ed25519KeyPair::from_pkcs8(pk.as_ref()).expect("key"))
        }

        /// An RSA key from PKCS#8 DER, signing with `alg` ("RS256", "PS256", ...).
        pub fn rsa(pkcs8_der: &[u8], alg: &str) -> Result<Self, JoseError> {
            let enc: &'static dyn signature::RsaEncoding = match alg {
                "RS256" => &signature::RSA_PKCS1_SHA256,
                "RS384" => &signature::RSA_PKCS1_SHA384,
                "RS512" => &signature::RSA_PKCS1_SHA512,
                "PS256" => &signature::RSA_PSS_SHA256,
                "PS384" => &signature::RSA_PSS_SHA384,
                "PS512" => &signature::RSA_PSS_SHA512,
                _ => return err(format!("cannot sign with '{alg}'")),
            };
            let k = signature::RsaKeyPair::from_pkcs8(pkcs8_der)
                .map_err(|e| JoseError(format!("bad RSA key: {e}")))?;
            Ok(PrivateKey::Rsa(k, enc))
        }

        pub fn public(&self) -> PublicKey {
            match self {
                PrivateKey::Es256(k) | PrivateKey::Es384(k) => {
                    let p = k.public_key().as_ref();
                    let size = (p.len() - 1) / 2;
                    let crv = if size == 32 { "P-256" } else { "P-384" };
                    PublicKey::Ec {
                        crv,
                        x: p[1..1 + size].to_vec(),
                        y: p[1 + size..].to_vec(),
                    }
                }
                PrivateKey::Ed25519(k) => PublicKey::Ed25519(k.public_key().as_ref().to_vec()),
                PrivateKey::Rsa(k, _) => {
                    let c = k.public().into();
                    let c: signature::RsaPublicKeyComponents<Vec<u8>> = c;
                    PublicKey::Rsa {
                        n: strip_zeros(c.n),
                        e: strip_zeros(c.e),
                    }
                }
            }
        }

        pub fn jwk(&self) -> Value {
            self.public().to_jwk()
        }

        pub fn alg(&self) -> &'static str {
            match self {
                PrivateKey::Es256(_) => "ES256",
                PrivateKey::Es384(_) => "ES384",
                PrivateKey::Ed25519(_) => "EdDSA",
                PrivateKey::Rsa(..) => "RS256",
            }
        }

        pub fn sign_bytes(&self, data: &[u8]) -> Vec<u8> {
            let rng = SystemRandom::new();
            match self {
                PrivateKey::Es256(k) | PrivateKey::Es384(k) => {
                    k.sign(&rng, data).expect("sign").as_ref().to_vec()
                }
                PrivateKey::Ed25519(k) => k.sign(data).as_ref().to_vec(),
                PrivateKey::Rsa(k, enc) => {
                    let mut sig = vec![0u8; k.public().modulus_len()];
                    k.sign(*enc, &rng, data, &mut sig).expect("sign");
                    sig
                }
            }
        }
    }

    /// A compact JWS of `payload` with header {"alg", ...extra}.
    pub fn jws(payload: &Value, key: &PrivateKey, alg: &str, extra: &Value) -> String {
        let mut h = Map::new();
        h.insert("alg".into(), alg.into());
        if let Some(o) = extra.as_object() {
            h.extend(o.clone());
        }
        let si = format!(
            "{}.{}",
            b64e(Value::Object(h).to_string().as_bytes()),
            b64e(payload.to_string().as_bytes())
        );
        format!("{si}.{}", b64e(&key.sign_bytes(si.as_bytes())))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::sign::{jws, PrivateKey};
    use super::*;
    use serde_json::json;

    /// A 2048-bit RSA test key (PKCS#8 DER), made once with openssl for these tests.
    pub fn rsa_key(alg: &str) -> PrivateKey {
        PrivateKey::rsa(include_bytes!("testdata/rsa2048.pk8"), alg).unwrap()
    }

    // tests/test_auth.py::test_jose_checks_algorithm_key_type_and_signature
    #[test]
    fn jose_checks_algorithm_key_type_and_signature() {
        let k = PrivateKey::es256();
        let t = jws(&json!({"x": 1}), &k, "ES256", &json!({}));
        let (_, p) = verify(&t, KeySource::Jwk(&k.jwk()), &["ES256"]).unwrap();
        assert_eq!(Value::Object(p), json!({"x": 1}));
        assert!(verify(&t, KeySource::Jwk(&k.jwk()), &["RS256"]).is_err()); // not an accepted algorithm
        let ed = PrivateKey::ed25519();
        assert!(verify(&t, KeySource::Jwk(&ed.jwk()), &["ES256"]).is_err()); // wrong key type
        let parts: Vec<&str> = t.split('.').collect();
        let none = format!("{}.{}.", b64e(br#"{"alg":"none"}"#), parts[1]);
        assert!(verify(&none, KeySource::Jwk(&k.jwk()), &["ES256", "none"]).is_err());
        assert!(check_times(
            &json!({"exp": crate::auth::now() - 3600.0})
                .as_object()
                .unwrap()
                .clone(),
            None,
            60.0,
            true
        )
        .is_err());
    }

    #[test]
    fn every_algorithm_verifies_and_refuses_a_tampered_token_or_a_wrong_key() {
        let keys = [
            (PrivateKey::es256(), "ES256"),
            (PrivateKey::es384(), "ES384"),
            (PrivateKey::ed25519(), "EdDSA"),
            (rsa_key("RS256"), "RS256"),
            (rsa_key("PS256"), "PS256"),
            (rsa_key("RS512"), "RS512"),
        ];
        for (k, alg) in &keys {
            let t = jws(&json!({"sub": "a"}), k, alg, &json!({"kid": "1"}));
            verify(&t, KeySource::Jwk(&k.jwk()), &[alg]).unwrap_or_else(|e| panic!("{alg}: {e}"));
            // tampered payload
            let p: Vec<&str> = t.split('.').collect();
            let forged = format!("{}.{}.{}", p[0], b64e(br#"{"sub":"b"}"#), p[2]);
            assert_eq!(
                verify(&forged, KeySource::Jwk(&k.jwk()), &[alg])
                    .unwrap_err()
                    .0,
                "the signature does not verify"
            );
            // a key of the same type that did not sign it
            let other = match *alg {
                "ES256" => PrivateKey::es256(),
                "ES384" => PrivateKey::es384(),
                "EdDSA" => PrivateKey::ed25519(),
                _ => continue,
            };
            assert!(
                verify(&t, KeySource::Jwk(&other.jwk()), &[alg]).is_err(),
                "{alg}"
            );
        }
    }

    #[test]
    fn p521_signatures_verify() {
        // Made with Python cryptography (SECP521R1, SHA-512).
        let jwk = json!({"kty": "EC", "crv": "P-521",
            "x": "AF8jSO2cMzqqYxyw8ZHhKp3N7FQLrjQ5V7HNS72h0SX2cetDmA8vYUF7-EfIfQUQOhBaUlUyzA0kY0LpSmIbarT6",
            "y": "Ad9XdGioyGWODZnhHT4RswsCrxwDWeTl2zaGBzte8e6MpiHSfv8IjN6OYf0etcfj4zY29O6mDxBSXuEFq3-F8ra6"});
        let t = "eyJhbGciOiJFUzUxMiJ9.eyJhIjoxfQ.AKCVtixeZ80SSJX9--gNAOA19v-lEHEvrooLZqvD4Z2jxhrAnGMM4x2PAc50ABymRaUX43q5GIQzic856avpVZMJALSFetuT3ZP4Ce9kqrBf7vbwhYSCVETCMjiFOk1-V7N7gqXI6uTGdEqv17Dae9qZU6K08my7TFwU2JPRJV29hUSQ";
        verify(t, KeySource::Jwk(&jwk), &["ES512"]).unwrap();
        assert!(verify(t, KeySource::Jwk(&jwk), &["ES256"]).is_err());
        let tampered = t.replace(".eyJhIjoxfQ.", ".eyJhIjoyfQ.");
        assert!(verify(&tampered, KeySource::Jwk(&jwk), &["ES512"]).is_err());
        let mut sig = t.rsplit('.').next().unwrap().to_string();
        sig.replace_range(10..11, if &sig[10..11] == "A" { "B" } else { "A" });
        let bent = format!("{}.{sig}", t.rsplit_once('.').unwrap().0);
        assert!(verify(&bent, KeySource::Jwk(&jwk), &["ES512"]).is_err());
        let mut off = jwk.clone();
        off["y"] = json!("Ad9XdGioyGWODZnhHT4RswsCrxwDWeTl2zaGBzte8e6MpiHSfv8IjN6OYf0etcfj4zY29O6mDxBSXuEFq3-F8ra7");
        assert!(PublicKey::from_jwk(&off).is_err());
    }

    #[test]
    fn small_rsa_keys_and_off_curve_points_are_refused() {
        let small = json!({"kty": "RSA", "n": b64e(&[0xc5; 128]), "e": "AQAB"});
        assert_eq!(
            PublicKey::from_jwk(&small).unwrap_err().0,
            "RSA keys under 2048 bits are refused"
        );
        let k = PrivateKey::es256().jwk();
        let mut off = k.clone();
        off["y"] = Value::from(b64e(&[7u8; 32]));
        assert!(PublicKey::from_jwk(&off).is_err());
        assert!(PublicKey::from_jwk(&json!({"kty": "oct", "k": "AAAA"})).is_err());
    }

    // tests/test_auth.py::test_a_token_time_that_is_not_finite_is_refused (serde_json reads no
    // NaN, so a string or a null stands for it: anything not a finite number is refused)
    #[test]
    fn token_times_must_be_finite_numbers() {
        let now = crate::auth::now();
        for claim in ["exp", "nbf", "iat"] {
            for v in [json!("NaN"), json!(null), json!("1e400")] {
                let mut p = json!({"exp": now + 3600.0});
                p[claim] = v;
                let e = check_times(p.as_object().unwrap(), Some(now), 60.0, true).unwrap_err();
                assert_eq!(e.0, format!("{claim} is not a number"));
            }
        }
        let p = |v: Value| v.as_object().unwrap().clone();
        assert!(check_times(&p(json!({"exp": now - 30.0})), Some(now), 60.0, true).is_ok()); // within leeway
        assert!(check_times(&p(json!({})), Some(now), 60.0, true).is_err());
        assert!(check_times(&p(json!({})), Some(now), 60.0, false).is_ok());
        assert!(check_times(&p(json!({"nbf": now + 600.0})), Some(now), 60.0, false).is_err());
        assert!(check_times(&p(json!({"iat": now + 600.0})), Some(now), 60.0, false).is_err());
    }

    #[test]
    fn thumbprint_matches_rfc7638() {
        // RFC 7638 section 3.1
        let jwk = json!({"kty": "RSA", "e": "AQAB", "n": "0vx7agoebGcQSuuPiLJXZptN9nndrQmbXEps2aiAFbWhM78LhWx4cbbfAAtVT86zwu1RK7aPFFxuhDR1L6tSoc_BJECPebWKRXjBZCiFV4n3oknjhMstn64tZ_2W-5JsGY4Hc5n9yBXArwl93lqt7_RN5w6Cf0h4QyQ5v-65YGjQR0_FDW2QvzqY368QQMicAtaSqzs8KJZgnYb9c7d0zgdAZHzu6qMQvRL5hajrn1n91CbOpbISD08qNLyrdkt-bFTWhAI4vMQFh6WeZu0fM4lFd2NcRwr3XPksINHaQ-G_xBniIqbw0Ls1jF44-csFCur-kEgU8awapJzKnqDKgw"});
        assert_eq!(
            thumbprint(&jwk).unwrap(),
            "NzbLsXh8uDCcd-6MNwXF4W_7noWXFZAfHkxZsRGC9Xs"
        );
    }

    #[tokio::test]
    async fn the_key_set_is_fetched_once_a_minute_at_most() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        let mut ja = PrivateKey::es256().jwk();
        ja["kid"] = "a".into();
        let mut jb = PrivateKey::es256().jwk();
        jb["kid"] = "b".into();
        jb["use"] = "enc".into();
        let calls = Arc::new(AtomicUsize::new(0));
        let c = calls.clone();
        let doc = json!({"keys": [ja, jb, "junk"]});
        let cache = JwksCache::new(Arc::new(move |_uri: &str| {
            c.fetch_add(1, Ordering::SeqCst);
            let d = doc.clone();
            Box::pin(async move { Ok(d) })
        }));
        let h = |v: Value| v.as_object().unwrap().clone();
        assert_eq!(
            cache.key_for("u", &h(json!({"kid": "a"}))).await.unwrap()["kid"],
            "a"
        );
        assert_eq!(cache.key_for("u", &h(json!({}))).await.unwrap()["kid"], "a"); // the only signing key
        assert!(cache.key_for("u", &h(json!({"kid": "b"}))).await.is_err()); // an encryption key
        assert!(cache.key_for("u", &h(json!({"kid": "c"}))).await.is_err());
        assert_eq!(calls.load(Ordering::SeqCst), 1); // a miss within a minute does not fetch again
        assert!(cache
            .key_for("other", &h(json!({"kid": "a"})))
            .await
            .is_ok());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
