// SPDX-License-Identifier: AGPL-3.0-only
//! Passkeys (WebAuthn), the checks of py_webauthn's verify_registration_response and
//! verify_authentication_response on ring and RustCrypto.
//!
//! The relying party is the node's public host name (config public_url), so a passkey made for
//! brahma.example.com works only there. Sign-in is usernameless: the browser offers the passkeys
//! it has for that host, and the credential id names the account. User verification (a
//! fingerprint, face or device PIN) is required both when a passkey is made and when it is used.
//!
//! A passkey is added to an account that already exists: by someone signed in (account page), or
//! while accepting an invite (web.rs makes the account, then the passkey). It is never a way to
//! make an account by itself.
//!
//! ```text
//! POST /auth/passkey/options   {"purpose": "signin"|"register"} -> PublicKeyCredential options
//! POST /auth/passkey/signin    {"flow", "credential"} -> {"next"} with a session
//! POST /auth/passkey/register  {"flow", "credential", "name"?} -> {"ok"}
//! ```
//!
//! Attestation: the options ask for none, so browsers send "none". "packed" and "fido-u2f" are
//! checked as py_webauthn checks them with no root certificates configured (the statement's
//! signature, the leaf certificate's key; no chain). Other formats are refused.

use super::cbor::{self, Cbor};
use super::der;
use super::jose::{self, Object, PublicKey};
use super::methods::{
    safe_next, Context, Done, Handled, Identity, Method, Request, Response, SignInError,
};
use super::store::{FileStore, NewPasskey};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// What a check refused, as py_webauthn words it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebAuthnError(pub String);

impl std::fmt::Display for WebAuthnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn bad<T>(msg: impl Into<String>) -> Result<T, WebAuthnError> {
    Err(WebAuthnError(msg.into()))
}

/// The credential algorithms offered and accepted: EdDSA, ES256, RS256 (py_webauthn's default).
pub const SUPPORTED_ALGS: [i64; 3] = [-8, -7, -257];

/// base64url, padded or not (py_webauthn's base64url_to_bytes).
pub fn b64url(s: &str) -> Result<Vec<u8>, WebAuthnError> {
    URL_SAFE_NO_PAD
        .decode(s.trim_end_matches('='))
        .map_err(|_| WebAuthnError("not base64url".into()))
}

fn cose_alg_name(alg: i64) -> Option<&'static str> {
    Some(match alg {
        -7 => "ES256",
        -35 => "ES384",
        -36 => "ES512",
        -8 => "EdDSA",
        -257 => "RS256",
        -258 => "RS384",
        -259 => "RS512",
        -37 => "PS256",
        -38 => "PS384",
        -39 => "PS512",
        _ => return None,
    })
}

// -- keys ------------------------------------------------------------------------------------

/// A credential public key (COSE_Key, RFC 9053): its algorithm and the key as a JWK.
#[derive(Debug, Clone, PartialEq)]
pub struct CoseKey {
    pub alg: i64,
    pub jwk: Value,
}

/// Decode a COSE key (or a raw uncompressed P-256 point, as U2F keys are kept).
pub fn decode_cose_key(key: &[u8]) -> Result<CoseKey, WebAuthnError> {
    let b = |v: &[u8]| jose::b64e(v);
    if key.first() == Some(&0x04) {
        if key.len() != 65 {
            return bad("Credential public key has the wrong length");
        }
        return Ok(CoseKey {
            alg: -7,
            jwk: json!({"kty": "EC", "crv": "P-256", "x": b(&key[1..33]), "y": b(&key[33..65])}),
        });
    }
    let m =
        cbor::decode_all(key).map_err(|e| WebAuthnError(format!("Credential public key: {e}")))?;
    let int = |k| m.int_key(k).and_then(Cbor::as_int);
    let bytes = |k, what: &str| -> Result<Vec<u8>, WebAuthnError> {
        match m.int_key(k).and_then(Cbor::as_bytes) {
            Some(v) if !v.is_empty() => Ok(v.to_vec()),
            _ => bad(format!(
                "{what} credential public key missing {}",
                key_name(k)
            )),
        }
    };
    let (Some(kty), Some(alg)) = (int(1), int(3)) else {
        return bad("Credential public key missing kty or alg");
    };
    let alg = i64::try_from(alg).map_err(|_| WebAuthnError("bad alg".into()))?;
    let jwk = match kty {
        1 => {
            if int(-1) != Some(6) {
                return bad("OKP credential public key is not Ed25519");
            }
            json!({"kty": "OKP", "crv": "Ed25519", "x": b(&bytes(-2, "OKP")?)})
        }
        2 => {
            let crv = match int(-1) {
                Some(1) => "P-256",
                Some(2) => "P-384",
                Some(3) => "P-521",
                _ => return bad("EC2 credential public key has an unsupported curve"),
            };
            json!({"kty": "EC", "crv": crv, "x": b(&bytes(-2, "EC2")?), "y": b(&bytes(-3, "EC2")?)})
        }
        3 => json!({"kty": "RSA", "n": b(&bytes(-1, "RSA")?), "e": b(&bytes(-2, "RSA")?)}),
        k => return bad(format!("Unsupported credential public key type \"{k}\"")),
    };
    Ok(CoseKey { alg, jwk })
}

fn key_name(k: i128) -> &'static str {
    match k {
        -1 => "crv or n",
        -2 => "x or e",
        _ => "y",
    }
}

/// Check `sig` over `data` with a key (as a JWK) and a COSE algorithm.
pub fn verify_signature(
    jwk: &Value,
    alg: i64,
    sig: &[u8],
    data: &[u8],
) -> Result<(), WebAuthnError> {
    let Some(name) = cose_alg_name(alg) else {
        return bad(format!("Unsupported signature algorithm {alg}"));
    };
    let key = PublicKey::from_jwk(jwk).map_err(|e| WebAuthnError(e.to_string()))?;
    let fixed;
    let sig = match &key {
        PublicKey::Ec { crv, .. } => {
            let size = match *crv {
                "P-256" => 32,
                "P-384" => 48,
                _ => 66,
            };
            fixed = der::ecdsa_fixed(sig, size).ok_or_else(|| {
                WebAuthnError("the signature is not a DER ECDSA signature".into())
            })?;
            &fixed[..]
        }
        _ => sig,
    };
    key.verify(name, data, sig)
        .map_err(|e| WebAuthnError(e.to_string()))
}

// -- authenticator data ----------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Default)]
pub struct AuthData {
    pub rp_id_hash: Vec<u8>,
    pub up: bool,
    pub uv: bool,
    pub be: bool,
    pub bs: bool,
    pub sign_count: u32,
    pub aaguid: Option<[u8; 16]>,
    pub credential_id: Vec<u8>,
    /// The COSE key's bytes as the authenticator wrote them.
    pub credential_public_key: Vec<u8>,
}

/// Parse authenticator data (WebAuthn §6.1).
pub fn parse_auth_data(val: &[u8]) -> Result<AuthData, WebAuthnError> {
    if val.len() < 37 {
        return bad(format!(
            "Authenticator data was {} bytes, expected at least 37 bytes",
            val.len()
        ));
    }
    let flags = val[32];
    let mut a = AuthData {
        rp_id_hash: val[..32].to_vec(),
        up: flags & 1 != 0,
        uv: flags & 4 != 0,
        be: flags & 8 != 0,
        bs: flags & 16 != 0,
        sign_count: u32::from_be_bytes(val[33..37].try_into().unwrap()),
        ..Default::default()
    };
    let (at, ed) = (flags & 64 != 0, flags & 128 != 0);
    let mut pos = 37;
    let short = || WebAuthnError("Authenticator data ends early".into());
    if at {
        let aaguid: [u8; 16] = val
            .get(pos..pos + 16)
            .ok_or_else(short)?
            .try_into()
            .unwrap();
        pos += 16;
        let n = u16::from_be_bytes(val.get(pos..pos + 2).ok_or_else(short)?.try_into().unwrap())
            as usize;
        pos += 2;
        a.credential_id = val.get(pos..pos + n).ok_or_else(short)?.to_vec();
        pos += n;
        // Some authenticators write an EdDSA key as a map of 3 items where it has 4: fix the one
        // byte, as py_webauthn does.
        const BAD_EDDSA: &[u8] = b"\xa3\x01\x63OKP\x03\x27\x20\x67Ed25519";
        let mut rest = val[pos..].to_vec();
        if rest.starts_with(BAD_EDDSA) {
            rest[0] = 0xa4;
        }
        let (_, used) = cbor::decode(&rest)
            .map_err(|e| WebAuthnError(format!("credential public key: {e}")))?;
        a.credential_public_key = rest[..used].to_vec();
        a.aaguid = Some(aaguid);
        pos += used;
    }
    if ed {
        let (_, used) =
            cbor::decode(&val[pos..]).map_err(|e| WebAuthnError(format!("extensions: {e}")))?;
        pos += used;
    }
    if val.len() > pos {
        return bad("Leftover bytes detected while parsing authenticator data");
    }
    Ok(a)
}

pub fn aaguid_string(a: &[u8; 16]) -> String {
    let h: String = a.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

// -- the two ceremonies ----------------------------------------------------------------------

/// What both ceremonies expect.
pub struct Expected<'a> {
    pub challenge: &'a [u8],
    pub rp_id: &'a str,
    pub origin: &'a str,
    pub require_user_verification: bool,
}

fn field<'a>(o: &'a Map<String, Value>, k: &str) -> Result<&'a str, WebAuthnError> {
    o.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| WebAuthnError(format!("credential missing \"{k}\"")))
}

/// The credential's id (checked against rawId), its response object and type.
fn credential_parts(
    cred: &Map<String, Value>,
) -> Result<(Vec<u8>, &Map<String, Value>), WebAuthnError> {
    let id = field(cred, "id")?;
    let raw = b64url(field(cred, "rawId")?)?;
    if jose::b64e(&raw) != id {
        return bad("id and raw_id were not equivalent");
    }
    if cred.get("type").and_then(Value::as_str) != Some("public-key") {
        return bad("Unexpected credential type, expected \"public-key\"");
    }
    let Some(resp) = cred.get("response").and_then(Value::as_object) else {
        return bad("credential missing \"response\"");
    };
    Ok((raw, resp))
}

/// clientDataJSON checks shared by both ceremonies.
fn check_client_data(raw: &[u8], kind: &str, want: &Expected<'_>) -> Result<(), WebAuthnError> {
    let cd: Value = serde_json::from_slice(raw)
        .map_err(|_| WebAuthnError("clientDataJSON was malformed".into()))?;
    let Some(cd) = cd.as_object() else {
        return bad("clientDataJSON was malformed");
    };
    let get = |k: &str| {
        cd.get(k).ok_or_else(|| {
            WebAuthnError(format!("clientDataJSON missing required property \"{k}\""))
        })
    };
    let (t, ch, origin) = (get("type")?, get("challenge")?, get("origin")?);
    if t.as_str() != Some(kind) {
        return bad(format!(
            "Unexpected client data type {t}, expected \"{kind}\""
        ));
    }
    let ch = ch.as_str().map(b64url).transpose()?.unwrap_or_default();
    if ch != want.challenge {
        return bad("Client data challenge was not expected challenge");
    }
    if origin.as_str() != Some(want.origin) {
        return bad(format!(
            "Unexpected client data origin {origin}, expected \"{}\"",
            want.origin
        ));
    }
    if let Some(tb) = cd.get("tokenBinding").filter(|v| v.is_object()) {
        let status = tb.get("status").and_then(Value::as_str).unwrap_or("");
        if status != "present" && status != "supported" {
            return bad(format!(
                "Unexpected token_binding status of \"{status}\", expected one of \"supported,present\""
            ));
        }
    }
    Ok(())
}

fn check_flags(a: &AuthData, want: &Expected<'_>, what: &str) -> Result<(), WebAuthnError> {
    if a.rp_id_hash[..] != Sha256::digest(want.rp_id.as_bytes())[..] {
        return bad("Unexpected RP ID hash");
    }
    if !a.up {
        return bad(format!("User was not present during {what}"));
    }
    if want.require_user_verification && !a.uv {
        return bad(format!(
            "User verification is required but user was not verified during {what}"
        ));
    }
    Ok(())
}

/// A passkey that checked out at registration.
#[derive(Debug, Clone, PartialEq)]
pub struct Registered {
    pub credential_id: Vec<u8>,
    pub credential_public_key: Vec<u8>,
    pub sign_count: u32,
    pub aaguid: String,
    pub fmt: String,
}

/// navigator.credentials.create()'s answer (verify_registration_response).
pub fn verify_registration(
    cred: &Map<String, Value>,
    want: &Expected<'_>,
) -> Result<Registered, WebAuthnError> {
    let (_, resp) = credential_parts(cred)?;
    let client_data = b64url(field(resp, "clientDataJSON")?)?;
    let att_raw = b64url(field(resp, "attestationObject")?)?;
    check_client_data(&client_data, "webauthn.create", want)?;
    let att = cbor::decode_all(&att_raw)
        .map_err(|e| WebAuthnError(format!("attestationObject was malformed: {e}")))?;
    let (Some(fmt), Some(auth_raw)) = (
        att.text_key("fmt").and_then(Cbor::as_text),
        att.text_key("authData").and_then(Cbor::as_bytes),
    ) else {
        return bad("attestationObject was malformed");
    };
    let stmt = match att.text_key("attStmt") {
        Some(m @ Cbor::Map(_)) => m.clone(),
        _ => return bad("attestationObject was malformed"),
    };
    let a = parse_auth_data(auth_raw)?;
    check_flags(&a, want, "attestation")?;
    let Some(aaguid) = a.aaguid else {
        return bad("Authenticator did not provide attested credential data");
    };
    if a.credential_id.is_empty() {
        return bad("Authenticator did not provide a credential ID");
    }
    let key = decode_cose_key(&a.credential_public_key)?;
    if !SUPPORTED_ALGS.contains(&key.alg) {
        return bad(format!(
            "Unsupported credential public key alg \"{}\", expected one of: {SUPPORTED_ALGS:?}",
            key.alg
        ));
    }
    // the key itself must be usable (RSA size, a point on the curve)
    PublicKey::from_jwk(&key.jwk).map_err(|e| WebAuthnError(e.to_string()))?;
    let signed = || {
        let mut d = auth_raw.to_vec();
        d.extend_from_slice(&Sha256::digest(&client_data));
        d
    };
    let x5c = |what: &str| -> Result<Vec<Vec<u8>>, WebAuthnError> {
        match stmt.text_key("x5c") {
            None => Ok(Vec::new()),
            Some(Cbor::Array(a)) => a
                .iter()
                .map(|c| c.as_bytes().map(<[u8]>::to_vec))
                .collect::<Option<_>>()
                .ok_or_else(|| WebAuthnError(format!("malformed x5c ({what})"))),
            _ => bad(format!("malformed x5c ({what})")),
        }
    };
    let sig = stmt.text_key("sig").and_then(Cbor::as_bytes);
    match fmt {
        "none" => {
            if stmt != Cbor::Map(Vec::new()) {
                return bad("None attestation had unexpected attestation statement");
            }
        }
        "packed" => {
            let Some(sig) = sig.filter(|s| !s.is_empty()) else {
                return bad("Attestation statement was missing signature (Packed)");
            };
            let Some(alg) = stmt.text_key("alg").and_then(Cbor::as_int) else {
                return bad("Attestation statement was missing algorithm (Packed)");
            };
            let alg = i64::try_from(alg).unwrap_or(0);
            let certs = x5c("Packed")?;
            if let Some(leaf) = certs.first() {
                let jwk = der::cert_jwk(leaf).ok_or_else(|| {
                    WebAuthnError("unreadable attestation certificate (Packed)".into())
                })?;
                verify_signature(&jwk, alg, sig, &signed()).map_err(|_| {
                    WebAuthnError(
                        "Could not verify attestation statement signature (Packed)".into(),
                    )
                })?;
            } else {
                if key.alg != alg {
                    return bad(format!(
                        "Credential public key alg {} did not equal attestation statement alg {alg}",
                        key.alg
                    ));
                }
                verify_signature(&key.jwk, alg, sig, &signed()).map_err(|_| {
                    WebAuthnError(
                        "Could not verify attestation statement signature (Packed|Self)".into(),
                    )
                })?;
            }
        }
        "fido-u2f" => {
            let Some(sig) = sig.filter(|s| !s.is_empty()) else {
                return bad("Attestation statement was missing signature (FIDO-U2F)");
            };
            let certs = x5c("FIDO-U2F")?;
            match certs.len() {
                0 => return bad("Attestation statement was missing certificate (FIDO-U2F)"),
                1 => {}
                _ => {
                    return bad("Attestation statement contained too many certificates (FIDO-U2F)")
                }
            }
            if aaguid != [0; 16] {
                return bad(format!(
                    "AAGUID {} was not expected 00000000-0000-0000-0000-000000000000 (FIDO-U2F)",
                    aaguid_string(&aaguid)
                ));
            }
            let leaf = der::cert_jwk(&certs[0])
                .filter(|j| j["crv"] == "P-256")
                .ok_or_else(|| {
                    WebAuthnError("Leaf cert did not use P-256 curve (FIDO-U2F)".into())
                })?;
            if key.jwk["crv"] != "P-256" {
                return bad("Credential public key was not EC2 (FIDO-U2F)");
            }
            let mut d = vec![0u8];
            d.extend_from_slice(&a.rp_id_hash);
            d.extend_from_slice(&Sha256::digest(&client_data));
            d.extend_from_slice(&a.credential_id);
            d.push(4);
            for c in ["x", "y"] {
                d.extend(b64url(key.jwk[c].as_str().unwrap_or(""))?);
            }
            verify_signature(&leaf, -7, sig, &d).map_err(|_| {
                WebAuthnError("Could not verify attestation statement signature (FIDO-U2F)".into())
            })?;
        }
        other => {
            return bad(format!(
                "Attestation format \"{other}\" is not accepted: this node asks for no attestation"
            ))
        }
    }
    Ok(Registered {
        credential_id: a.credential_id,
        credential_public_key: a.credential_public_key,
        sign_count: a.sign_count,
        aaguid: aaguid_string(&aaguid),
        fmt: fmt.into(),
    })
}

/// navigator.credentials.get()'s answer (verify_authentication_response): the new sign count.
pub fn verify_authentication(
    cred: &Map<String, Value>,
    want: &Expected<'_>,
    public_key: &[u8],
    current_sign_count: u64,
) -> Result<u32, WebAuthnError> {
    let (_, resp) = credential_parts(cred)?;
    let client_data = b64url(field(resp, "clientDataJSON")?)?;
    let auth_raw = b64url(field(resp, "authenticatorData")?)?;
    let sig = b64url(field(resp, "signature")?)?;
    check_client_data(&client_data, "webauthn.get", want)?;
    let a = parse_auth_data(&auth_raw)
        .map_err(|e| WebAuthnError(format!("authenticatorData was malformed: {e}")))?;
    check_flags(&a, want, "authentication")?;
    let count = a.sign_count as u64;
    if (count > 0 || current_sign_count > 0) && count <= current_sign_count {
        return bad(format!(
            "Response sign count of {count} was not greater than current count of {current_sign_count}"
        ));
    }
    let key = decode_cose_key(public_key)?;
    let mut data = auth_raw;
    data.extend_from_slice(&Sha256::digest(&client_data));
    verify_signature(&key.jwk, key.alg, &sig, &data)
        .map_err(|_| WebAuthnError("Could not verify authentication signature".into()))?;
    Ok(a.sign_count)
}

// -- the sign-in method ----------------------------------------------------------------------

/// The relying party: (host name, origin).
fn rp(req: &Request) -> (String, String) {
    let host = super::config::host_of(super::config::netloc(&req.public_url)).unwrap_or_default();
    (host, req.public_url.clone())
}

/// Python's `str(x or default)`: a falsy JSON value gives way to the default.
fn text_or(v: Option<&Value>) -> Option<String> {
    match v? {
        Value::Null | Value::Bool(false) => None,
        Value::String(s) if s.is_empty() => None,
        Value::Array(a) if a.is_empty() => None,
        Value::Object(o) if o.is_empty() => None,
        Value::Number(n) if n.as_f64() == Some(0.0) => None,
        Value::String(s) => Some(s.clone()),
        Value::Bool(true) => Some("True".into()),
        v => Some(v.to_string()),
    }
}

fn first_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

pub struct Passkeys {
    store: Arc<FileStore>,
    node_name: String,
}

impl Passkeys {
    pub fn new(store: Arc<FileStore>, node_name: &str) -> Self {
        Passkeys {
            store,
            node_name: node_name.into(),
        }
    }

    fn options(&self, req: &mut Request, ctx: &Context) -> Result<Response, SignInError> {
        let body = req.json_obj();
        let next = safe_next(body.get("next").and_then(Value::as_str), "/chat");
        let (rp_id, _) = rp(req);
        let challenge = super::random_bytes(64);
        let ch = jose::b64e(&challenge);
        let (flow, public_key) = match body.get("purpose").and_then(Value::as_str) {
            Some("signin") => (
                json!({"purpose": "signin", "challenge": ch, "next": next}),
                json!({"challenge": ch, "timeout": 60000, "rpId": rp_id,
                       "allowCredentials": [], "userVerification": "required"}),
            ),
            Some("register") => {
                let (uid, mode, name, email) = if let Some(me) = &req.user {
                    let u = self.store.user(&me.id)?.unwrap_or_else(|| me.clone());
                    (me.id.clone(), "add", u.name, u.email)
                } else if ctx
                    .intent
                    .as_ref()
                    .and_then(|i| i.get("invite"))
                    .is_some_and(|v| text_or(Some(v)).is_some())
                {
                    (super::token_hex(8), "invite", String::new(), String::new())
                } else {
                    return Err(SignInError::new(
                        "sign in first, or open your invite link, to add a passkey",
                        401,
                    ));
                };
                let exclude: Vec<Value> = if mode == "add" {
                    self.store
                        .passkeys_of(&uid)?
                        .into_iter()
                        .map(|p| json!({"id": p.id, "type": "public-key"}))
                        .collect()
                } else {
                    Vec::new()
                };
                let label = text_or(body.get("label"))
                    .or_else(|| Some(email.clone()).filter(|e| !e.is_empty()))
                    .or_else(|| Some(name.clone()).filter(|n| !n.is_empty()))
                    .unwrap_or_else(|| format!("{} account", self.node_name));
                let label = first_chars(&label, 64);
                let display = if name.is_empty() { label.clone() } else { name };
                let params: Vec<Value> = SUPPORTED_ALGS
                    .iter()
                    .map(|a| json!({"type": "public-key", "alg": a}))
                    .collect();
                (
                    json!({"purpose": "register", "uid": uid, "mode": mode, "challenge": ch, "next": next}),
                    json!({
                        "rp": {"name": self.node_name, "id": rp_id},
                        "user": {"id": jose::b64e(uid.as_bytes()), "name": label, "displayName": display},
                        "challenge": ch,
                        "pubKeyCredParams": params,
                        "timeout": 60000,
                        "excludeCredentials": exclude,
                        "authenticatorSelection": {"residentKey": "required", "requireResidentKey": true,
                                                   "userVerification": "required"},
                        "attestation": "none",
                    }),
                )
            }
            _ => {
                return Err(SignInError::bad(
                    r#"send {"purpose": "signin"} or {"purpose": "register"}"#,
                ))
            }
        };
        let (key, cookies) = ctx.new_flow(req, "passkey", obj(flow), 300.0);
        let mut r = Response::json(json!({"flow": key, "publicKey": public_key}), 200);
        r.headers.extend(cookies);
        Ok(r)
    }

    fn take_flow(
        &self,
        req: &Request,
        ctx: &Context,
        purpose: &str,
    ) -> Result<(Object, Object, Object), SignInError> {
        let body = req.json_obj();
        let key = body.get("flow").and_then(Value::as_str).unwrap_or("");
        let flow = ctx
            .flow(req, "passkey", key, true)
            .filter(|f| f.get("purpose").and_then(Value::as_str) == Some(purpose))
            .ok_or_else(|| {
                SignInError::bad(
                    "This passkey prompt expired or was started in another browser. Try again.",
                )
            })?;
        let Some(cred) = body.get("credential").and_then(Value::as_object).cloned() else {
            return Err(SignInError::bad("no passkey response was sent"));
        };
        Ok((body, flow, cred))
    }

    fn expected<'a>(
        flow: &Map<String, Value>,
        challenge: &'a mut Vec<u8>,
        rp: &'a (String, String),
    ) -> Expected<'a> {
        *challenge =
            b64url(flow.get("challenge").and_then(Value::as_str).unwrap_or("")).unwrap_or_default();
        Expected {
            challenge,
            rp_id: &rp.0,
            origin: &rp.1,
            require_user_verification: true,
        }
    }

    fn signin(&self, req: &mut Request, ctx: &Context) -> Result<Done, SignInError> {
        let (_, flow, cred) = self.take_flow(req, ctx, "signin")?;
        let cid = cred
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let Some(stored) = self.store.passkey(&cid)? else {
            ctx.audit("passkey_failed", json!({"reason": "unknown credential"}));
            return Err(SignInError::new(
                "This passkey isn't registered on this node. Sign in another way, or ask the owner for an invite.",
                401,
            ));
        };
        let rp = rp(req);
        let mut ch = Vec::new();
        let want = Self::expected(&flow, &mut ch, &rp);
        let pk = b64url(&stored.public_key).unwrap_or_default();
        let count = verify_authentication(&cred, &want, &pk, stored.sign_count).map_err(|e| {
            ctx.audit("passkey_failed", json!({"reason": first_chars(&e.0, 200)}));
            SignInError::new(format!("The passkey could not be checked: {e}"), 401)
        })?;
        self.store.touch_passkey(&cid, count as u64)?;
        let u = self.store.user(&stored.uid)?.unwrap_or_default();
        Ok(Done {
            identity: Identity {
                provider: "passkey".into(),
                key: format!("passkey:{cid}"),
                name: u.name,
                email: u.email,
                ..Default::default()
            },
            next: flow_next(&flow),
            flow: Map::new(),
        })
    }

    fn register(
        &self,
        req: &mut Request,
        ctx: &Context,
    ) -> Result<super::methods::Outcome, SignInError> {
        let (body, flow, cred) = self.take_flow(req, ctx, "register")?;
        let uid = flow
            .get("uid")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mode = flow.get("mode").and_then(Value::as_str).unwrap_or("");
        if mode == "add" && req.user.as_ref().map(|u| u.id.as_str()) != Some(uid.as_str()) {
            return Err(SignInError::new(
                "this passkey prompt belongs to another account",
                403,
            ));
        }
        let rp = rp(req);
        let mut ch = Vec::new();
        let want = Self::expected(&flow, &mut ch, &rp);
        let v = verify_registration(&cred, &want).map_err(|e| {
            ctx.audit("passkey_failed", json!({"reason": first_chars(&e.0, 200)}));
            SignInError::bad(format!("The passkey could not be registered: {e}"))
        })?;
        let cid = jose::b64e(&v.credential_id);
        let transports: Vec<String> = cred
            .get("response")
            .and_then(|r| r.get("transports"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_str)
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        let record = NewPasskey {
            id: cid.clone(),
            public_key: jose::b64e(&v.credential_public_key),
            sign_count: v.sign_count as u64,
            transports,
            aaguid: v.aaguid,
            name: text_or(body.get("name")).unwrap_or_else(|| "Passkey".into()),
        };
        if mode == "invite" {
            // web.rs makes the account from the invite, then adds this
            let display = first_chars(&text_or(body.get("display_name")).unwrap_or_default(), 120);
            let mut f = Map::new();
            f.insert(
                "passkey".into(),
                json!({"id": record.id, "public_key": record.public_key, "sign_count": record.sign_count,
                       "aaguid": record.aaguid, "transports": record.transports, "name": record.name}),
            );
            f.insert("uid".into(), Value::String(uid));
            return Ok(Done {
                identity: Identity {
                    provider: "passkey".into(),
                    key: format!("passkey:{cid}"),
                    name: display,
                    ..Default::default()
                },
                next: flow_next(&flow),
                flow: f,
            }
            .into());
        }
        self.store.add_passkey(&uid, &record)?;
        ctx.audit("passkey_added", json!({"uid": uid}));
        Ok(Response::json(json!({"ok": true, "id": cid}), 200).into())
    }
}

fn flow_next(flow: &Map<String, Value>) -> String {
    flow.get("next")
        .and_then(Value::as_str)
        .unwrap_or("/chat")
        .to_string()
}

fn obj(v: Value) -> Map<String, Value> {
    match v {
        Value::Object(m) => m,
        _ => Map::new(),
    }
}

impl Method for Passkeys {
    fn id(&self) -> &str {
        "passkey"
    }

    fn label(&self) -> &str {
        "Sign in with a passkey"
    }

    fn start(&self) -> String {
        String::new()
    }

    fn routes(&self) -> Vec<(&'static str, String)> {
        ["options", "signin", "register"]
            .iter()
            .map(|p| ("POST", format!("/auth/passkey/{p}")))
            .collect()
    }

    fn configured(&self) -> bool {
        true
    }

    fn kind(&self) -> &str {
        "passkey"
    }

    fn handle<'a>(&'a self, req: &'a mut Request, ctx: &'a Context) -> Handled<'a> {
        Box::pin(async move {
            match req.path.as_str() {
                "/auth/passkey/options" => Ok(self.options(req, ctx)?.into()),
                "/auth/passkey/signin" => Ok(self.signin(req, ctx)?.into()),
                _ => self.register(req, ctx),
            }
        })
    }
}

#[cfg(test)]
#[path = "passkeys_tests.rs"]
pub(crate) mod tests;
