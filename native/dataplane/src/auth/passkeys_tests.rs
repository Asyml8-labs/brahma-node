// SPDX-License-Identifier: AGPL-3.0-only
//! Passkey checks against a software authenticator (tests/test_auth.py's Authenticator).

use super::*;
use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, Ed25519KeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};

pub(crate) enum Key {
    P256(EcdsaKeyPair),
    Ed(Ed25519KeyPair),
}

/// A software passkey: P-256 (or Ed25519) key, a credential id and a counter.
pub(crate) struct Authenticator {
    pub key: Key,
    pub cred_id: Vec<u8>,
    pub count: u32,
    /// The attestation it sends: "none", "packed" (self) or "fido-u2f".
    pub fmt: &'static str,
}

fn c_int(i: i128) -> Cbor {
    Cbor::Int(i)
}

impl Authenticator {
    pub fn new() -> Self {
        let rng = SystemRandom::new();
        let pk8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).unwrap();
        let key =
            EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pk8.as_ref(), &rng).unwrap();
        Authenticator {
            key: Key::P256(key),
            cred_id: crate::auth::random_bytes(16),
            count: 0,
            fmt: "none",
        }
    }

    pub fn ed25519() -> Self {
        let pk8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        Authenticator {
            key: Key::Ed(Ed25519KeyPair::from_pkcs8(pk8.as_ref()).unwrap()),
            ..Self::new()
        }
    }

    fn alg(&self) -> i128 {
        match self.key {
            Key::P256(_) => -7,
            Key::Ed(_) => -8,
        }
    }

    pub fn cose(&self) -> Vec<u8> {
        cbor::encode(&match &self.key {
            Key::P256(k) => {
                let p = k.public_key().as_ref();
                Cbor::Map(vec![
                    (c_int(1), c_int(2)),
                    (c_int(3), c_int(-7)),
                    (c_int(-1), c_int(1)),
                    (c_int(-2), Cbor::Bytes(p[1..33].to_vec())),
                    (c_int(-3), Cbor::Bytes(p[33..].to_vec())),
                ])
            }
            Key::Ed(k) => Cbor::Map(vec![
                (c_int(1), c_int(1)),
                (c_int(3), c_int(-8)),
                (c_int(-1), c_int(6)),
                (c_int(-2), Cbor::Bytes(k.public_key().as_ref().to_vec())),
            ]),
        })
    }

    pub fn sign(&self, data: &[u8]) -> Vec<u8> {
        match &self.key {
            Key::P256(k) => k
                .sign(&SystemRandom::new(), data)
                .unwrap()
                .as_ref()
                .to_vec(),
            Key::Ed(k) => k.sign(data).as_ref().to_vec(),
        }
    }

    fn client(kind: &str, challenge: &str, origin: &str) -> Vec<u8> {
        json!({"type": kind, "challenge": challenge, "origin": origin, "crossOrigin": false})
            .to_string()
            .into_bytes()
    }

    /// The authenticator data a registration carries, with these flags.
    pub fn reg_auth_data(&self, rp_id: &str, flags: u8) -> Vec<u8> {
        let mut a = Sha256::digest(rp_id.as_bytes()).to_vec();
        a.push(flags);
        a.extend_from_slice(&self.count.to_be_bytes());
        a.extend_from_slice(&[0u8; 16]);
        a.extend_from_slice(&(self.cred_id.len() as u16).to_be_bytes());
        a.extend_from_slice(&self.cred_id);
        a.extend(self.cose());
        a
    }

    /// navigator.credentials.create().
    pub fn create(&self, opts: &Value, origin: &str) -> Value {
        let rp_id = opts["rp"]["id"].as_str().unwrap();
        let auth = self.reg_auth_data(rp_id, 0x45); // UP | UV | AT
        let cd = Self::client(
            "webauthn.create",
            opts["challenge"].as_str().unwrap(),
            origin,
        );
        self.wrap_create(auth, cd)
    }

    pub fn wrap_create(&self, auth: Vec<u8>, cd: Vec<u8>) -> Value {
        let mut signed = auth.clone();
        signed.extend_from_slice(&Sha256::digest(&cd));
        let stmt = match self.fmt {
            "none" => Cbor::Map(vec![]),
            "packed" => Cbor::Map(vec![
                (Cbor::Text("alg".into()), c_int(self.alg())),
                (Cbor::Text("sig".into()), Cbor::Bytes(self.sign(&signed))),
            ]),
            _ => {
                // fido-u2f: a certificate for a separate attestation key signs the U2F layout
                let att = rcgen::KeyPair::generate_for(&rcgen::PKCS_ECDSA_P256_SHA256).unwrap();
                let cert = rcgen::CertificateParams::new(vec!["u2f.example".into()])
                    .unwrap()
                    .self_signed(&att)
                    .unwrap();
                let rng = SystemRandom::new();
                let k = EcdsaKeyPair::from_pkcs8(
                    &ECDSA_P256_SHA256_ASN1_SIGNING,
                    &att.serialize_der(),
                    &rng,
                )
                .unwrap();
                let Key::P256(me) = &self.key else { panic!() };
                let mut d = vec![0u8];
                d.extend_from_slice(&auth[..32]);
                d.extend_from_slice(&Sha256::digest(&cd));
                d.extend_from_slice(&self.cred_id);
                d.extend_from_slice(me.public_key().as_ref());
                Cbor::Map(vec![
                    (
                        Cbor::Text("sig".into()),
                        Cbor::Bytes(k.sign(&rng, &d).unwrap().as_ref().to_vec()),
                    ),
                    (
                        Cbor::Text("x5c".into()),
                        Cbor::Array(vec![Cbor::Bytes(cert.der().to_vec())]),
                    ),
                ])
            }
        };
        let att = cbor::encode(&Cbor::Map(vec![
            (Cbor::Text("fmt".into()), Cbor::Text(self.fmt.into())),
            (Cbor::Text("attStmt".into()), stmt),
            (Cbor::Text("authData".into()), Cbor::Bytes(auth)),
        ]));
        let cid = jose::b64e(&self.cred_id);
        json!({"id": cid, "rawId": cid, "type": "public-key", "clientExtensionResults": {},
               "response": {"clientDataJSON": jose::b64e(&cd), "attestationObject": jose::b64e(&att),
                            "transports": ["internal"]}})
    }

    /// navigator.credentials.get().
    pub fn get(&mut self, opts: &Value, origin: &str, rp_id: &str) -> Value {
        self.count += 1;
        self.get_with(opts, origin, rp_id, 0x05)
    }

    pub fn get_with(&self, opts: &Value, origin: &str, rp_id: &str, flags: u8) -> Value {
        let mut auth = Sha256::digest(rp_id.as_bytes()).to_vec();
        auth.push(flags);
        auth.extend_from_slice(&self.count.to_be_bytes());
        let cd = Self::client("webauthn.get", opts["challenge"].as_str().unwrap(), origin);
        let mut signed = auth.clone();
        signed.extend_from_slice(&Sha256::digest(&cd));
        let cid = jose::b64e(&self.cred_id);
        json!({"id": cid, "rawId": cid, "type": "public-key", "clientExtensionResults": {},
               "response": {"clientDataJSON": jose::b64e(&cd), "authenticatorData": jose::b64e(&auth),
                            "signature": jose::b64e(&self.sign(&signed)), "userHandle": null}})
    }
}

const RP: &str = "team.localhost";
const ORIGIN: &str = "http://team.localhost:8443";

fn opts(ch: &[u8]) -> Value {
    json!({"rp": {"id": RP}, "challenge": jose::b64e(ch)})
}

fn want(ch: &[u8]) -> Expected<'_> {
    Expected {
        challenge: ch,
        rp_id: RP,
        origin: ORIGIN,
        require_user_verification: true,
    }
}

fn o(v: Value) -> Map<String, Value> {
    v.as_object().unwrap().clone()
}

#[test]
fn register_then_sign_in_with_each_attestation_and_key() {
    for (mut a, fmt) in [
        (Authenticator::new(), "none"),
        (Authenticator::new(), "packed"),
        (Authenticator::new(), "fido-u2f"),
        (Authenticator::ed25519(), "none"),
        (Authenticator::ed25519(), "packed"),
    ] {
        a.fmt = fmt;
        let ch = b"challenge-one".to_vec();
        let reg = verify_registration(&o(a.create(&opts(&ch), ORIGIN)), &want(&ch))
            .unwrap_or_else(|e| panic!("{fmt}: {e}"));
        assert_eq!((reg.fmt.as_str(), reg.sign_count), (fmt, 0));
        assert_eq!(reg.credential_id, a.cred_id);
        assert_eq!(reg.aaguid, "00000000-0000-0000-0000-000000000000");
        let ch2 = b"challenge-two".to_vec();
        let got = a.get(&opts(&ch2), ORIGIN, RP);
        assert_eq!(
            verify_authentication(&o(got.clone()), &want(&ch2), &reg.credential_public_key, 0),
            Ok(1)
        );
        // the same answer again: its counter did not move
        assert!(
            verify_authentication(&o(got), &want(&ch2), &reg.credential_public_key, 1)
                .unwrap_err()
                .0
                .contains("sign count")
        );
    }
}

#[test]
fn registration_refusals() {
    let a = Authenticator::new();
    let ch = b"c".to_vec();
    let good = a.create(&opts(&ch), ORIGIN);
    let check = |v: &Value| {
        verify_registration(&o(v.clone()), &want(&ch))
            .unwrap_err()
            .0
    };
    assert!(check(&a.create(&opts(b"other"), ORIGIN)).contains("challenge"));
    assert!(check(&a.create(&opts(&ch), "https://evil.example")).contains("origin"));
    let mut v = good.clone();
    v["rawId"] = json!(jose::b64e(b"different"));
    assert!(check(&v).contains("raw_id"));
    let mut v = good.clone();
    v["type"] = json!("password");
    assert!(check(&v).contains("type"));
    // another site's RP, no user verification, no presence
    let cd = Authenticator::client("webauthn.create", &jose::b64e(&ch), ORIGIN);
    assert!(
        check(&a.wrap_create(a.reg_auth_data("evil.example", 0x45), cd.clone())).contains("RP ID")
    );
    assert!(check(&a.wrap_create(a.reg_auth_data(RP, 0x41), cd.clone())).contains("verification"));
    assert!(check(&a.wrap_create(a.reg_auth_data(RP, 0x44), cd.clone())).contains("present"));
    // a sign-in answer offered as a registration
    let cd_get = Authenticator::client("webauthn.get", &jose::b64e(&ch), ORIGIN);
    assert!(check(&a.wrap_create(a.reg_auth_data(RP, 0x45), cd_get)).contains("type"));
    // trailing bytes after the key, a forged packed signature, an unknown format
    let mut auth = a.reg_auth_data(RP, 0x45);
    auth.push(0);
    assert!(check(&a.wrap_create(auth, cd.clone())).contains("Leftover"));
    let mut p = Authenticator::new();
    p.fmt = "packed";
    let mut v = p.create(&opts(&ch), ORIGIN);
    let other = Authenticator::new();
    let att =
        cbor::decode_all(&b64url(v["response"]["attestationObject"].as_str().unwrap()).unwrap())
            .unwrap();
    let Cbor::Map(mut m) = att else { panic!() };
    let Cbor::Map(stmt) = &mut m[1].1 else {
        panic!()
    };
    stmt[1].1 = Cbor::Bytes(other.sign(b"x"));
    v["response"]["attestationObject"] = json!(jose::b64e(&cbor::encode(&Cbor::Map(m.clone()))));
    assert!(check(&v).contains("Packed|Self"));
    m[0].1 = Cbor::Text("tpm".into());
    v["response"]["attestationObject"] = json!(jose::b64e(&cbor::encode(&Cbor::Map(m))));
    assert!(check(&v).contains("not accepted"));
}

#[test]
fn sign_in_refusals() {
    let mut a = Authenticator::new();
    let ch = b"c".to_vec();
    let key = a.cose();
    let check = |v: Value, count| {
        verify_authentication(&o(v), &want(&ch), &key, count)
            .unwrap_err()
            .0
    };
    a.count = 1;
    assert!(check(a.get_with(&opts(&ch), ORIGIN, RP, 0x01), 0).contains("verification"));
    assert!(check(a.get_with(&opts(&ch), ORIGIN, RP, 0x04), 0).contains("present"));
    assert!(check(a.get_with(&opts(&ch), ORIGIN, "evil.example", 0x05), 0).contains("RP ID"));
    assert!(check(a.get_with(&opts(b"old"), ORIGIN, RP, 0x05), 0).contains("challenge"));
    assert!(check(a.get_with(&opts(&ch), ORIGIN, RP, 0x05), 5).contains("sign count"));
    let mut forged = Authenticator::new();
    forged.cred_id = a.cred_id.clone();
    forged.count = 1;
    assert!(check(forged.get_with(&opts(&ch), ORIGIN, RP, 0x05), 0).contains("signature"));
    // a counter of zero on both sides is allowed (passkeys that keep no counter)
    a.count = 0;
    assert_eq!(
        verify_authentication(
            &o(a.get_with(&opts(&ch), ORIGIN, RP, 0x05)),
            &want(&ch),
            &key,
            0
        ),
        Ok(0)
    );
}

#[test]
fn keys_and_signatures() {
    // a raw U2F point decodes as ES256
    let a = Authenticator::new();
    let Key::P256(k) = &a.key else { panic!() };
    let raw = decode_cose_key(k.public_key().as_ref()).unwrap();
    assert_eq!(
        (raw.alg, raw.jwk.clone()),
        (-7, decode_cose_key(&a.cose()).unwrap().jwk)
    );
    // a point off the curve is refused when the key is used
    let mut off = k.public_key().as_ref().to_vec();
    off[64] ^= 1;
    let off = decode_cose_key(&off).unwrap();
    assert!(verify_signature(&off.jwk, -7, &a.sign(b"m"), b"m").is_err());
    assert!(verify_signature(&raw.jwk, -7, &a.sign(b"m"), b"m").is_ok());
    assert!(verify_signature(&raw.jwk, -7, &a.sign(b"m"), b"n").is_err());
    assert!(verify_signature(&raw.jwk, -999, &a.sign(b"m"), b"m").is_err());
    // the EdDSA map some authenticators miscount (3 items written, 4 there) is mended
    let e = Authenticator::ed25519();
    let Key::Ed(k) = &e.key else { panic!() };
    let mut bad_count = b"\xa3\x01\x63OKP\x03\x27\x20\x67Ed25519\x21".to_vec();
    bad_count.extend(cbor::encode(&Cbor::Bytes(k.public_key().as_ref().to_vec())));
    let mut auth = e.reg_auth_data(RP, 0x45);
    auth.truncate(auth.len() - e.cose().len());
    auth.extend(&bad_count);
    let parsed = parse_auth_data(&auth).unwrap();
    assert_eq!(parsed.credential_public_key[0], 0xa4);
    assert_eq!(parsed.credential_public_key[1..], bad_count[1..]);
    // DER signatures: padding, a high bit, junk
    assert_eq!(
        der::ecdsa_fixed(&[0x30, 6, 2, 1, 1, 2, 1, 2], 2),
        Some(vec![0, 1, 0, 2])
    );
    assert_eq!(der::ecdsa_fixed(&[0x30, 6, 2, 1, 0x81, 2, 1, 2], 2), None);
    assert_eq!(der::ecdsa_fixed(&[0x30, 7, 2, 1, 1, 2, 1, 2, 0], 2), None);
}

#[test]
fn authenticator_data_bounds() {
    assert!(parse_auth_data(&[0; 36]).is_err());
    let a = Authenticator::new();
    let full = a.reg_auth_data(RP, 0x45);
    for cut in [40, 53, 55, 60, full.len() - 1] {
        assert!(parse_auth_data(&full[..cut]).is_err(), "{cut}");
    }
    assert!(parse_auth_data(&full).is_ok());
    // ED flag: an extensions map after the key
    let mut ext = a.reg_auth_data(RP, 0xc5);
    ext.extend(cbor::encode(&Cbor::Map(vec![(
        Cbor::Text("credProtect".into()),
        c_int(2),
    )])));
    assert!(parse_auth_data(&ext).is_ok());
}
