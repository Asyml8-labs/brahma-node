// SPDX-License-Identifier: AGPL-3.0-only
//! The mesh certificate authority, derived from the mesh key exactly as `brahma/meshtls.py` does.
//!
//! The CA's P-256 private scalar is `int(HKDF-SHA256(mesh_key, salt="brahma-mesh-ca-v1",
//! info="p256-ca", L=48)) mod (n - 1) + 1`. Every node that holds the mesh key derives the same CA
//! key, so a certificate this process signs is accepted by Python peers and the other way round.
//! The CA certificate itself is rebuilt here (ECDSA signatures are randomised, so its bytes differ
//! from Python's), with the same subject name and subject key identifier, which is all chain
//! validation looks at: the issuer name and key of a leaf match either copy.

use std::sync::Arc;

use hkdf::Hkdf;
use num_bigint::BigUint;
use p256::pkcs8::{EncodePrivateKey, EncodePublicKey};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    KeyIdMethod, KeyPair, KeyUsagePurpose, SanType, PKCS_ECDSA_P256_SHA256,
};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use sha1::Sha1;
use sha2::{Digest, Sha256};

pub const CA_SALT: &[u8] = b"brahma-mesh-ca-v1";
pub const CA_INFO: &[u8] = b"p256-ca";
pub const TLS_NAME: &str = "brahma-mesh";
const P256_ORDER_HEX: &str = "FFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551";
const LEAF_DAYS: i64 = 3650;

#[derive(Debug)]
pub struct CaError(pub String);

impl std::fmt::Display for CaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for CaError {}

fn err<E: std::fmt::Display>(e: E) -> CaError {
    CaError(e.to_string())
}

/// The CA's private scalar, 32 bytes big-endian.
pub fn ca_scalar(mesh_key: &str) -> Result<[u8; 32], CaError> {
    if mesh_key.is_empty() {
        return Err(CaError("no mesh key".into()));
    }
    let hk = Hkdf::<Sha256>::new(Some(CA_SALT), mesh_key.as_bytes());
    let mut okm = [0u8; 48];
    hk.expand(CA_INFO, &mut okm).map_err(err)?;
    let n = BigUint::parse_bytes(P256_ORDER_HEX.as_bytes(), 16).expect("order");
    let one = BigUint::from(1u32);
    let d = BigUint::from_bytes_be(&okm) % (&n - &one) + one;
    let be = d.to_bytes_be();
    let mut out = [0u8; 32];
    out[32 - be.len()..].copy_from_slice(&be);
    Ok(out)
}

pub fn ca_secret(mesh_key: &str) -> Result<p256::SecretKey, CaError> {
    p256::SecretKey::from_bytes(&ca_scalar(mesh_key)?.into()).map_err(err)
}

/// `meshtls.fingerprint`: the first 16 hex digits of SHA-256 over the CA's SubjectPublicKeyInfo DER.
pub fn fingerprint(mesh_key: &str) -> Result<String, CaError> {
    let spki = ca_secret(mesh_key)?
        .public_key()
        .to_public_key_der()
        .map_err(err)?;
    Ok(hex::encode(Sha256::digest(spki.as_bytes()))[..16].to_string())
}

/// The subject key identifier `cryptography`'s `SubjectKeyIdentifier.from_public_key` computes:
/// SHA-1 of the public key bit string (the uncompressed point).
fn ski(secret: &p256::SecretKey) -> Vec<u8> {
    use p256::elliptic_curve::sec1::ToEncodedPoint;
    let point = secret.public_key().to_encoded_point(false);
    Sha1::digest(point.as_bytes()).to_vec()
}

/// Everything a process needs to speak mTLS inside the mesh: the CA certificate (trust anchor) and
/// this process's fresh leaf key and certificate, signed by the derived CA.
#[derive(Clone)]
pub struct Material {
    pub ca_der: CertificateDer<'static>,
    pub leaf_der: CertificateDer<'static>,
    pub leaf_key: Arc<PrivateKeyDer<'static>>,
    pub fingerprint: String,
}

impl Material {
    pub fn ca_pem(&self) -> String {
        pem("CERTIFICATE", &self.ca_der)
    }
    pub fn leaf_pem(&self) -> String {
        pem("CERTIFICATE", &self.leaf_der)
    }
}

pub fn pem(tag: &str, der: &[u8]) -> String {
    ::pem::encode(&::pem::Pem::new(tag, der.to_vec()))
}

fn ca_params(fp: &str, secret: &p256::SecretKey) -> Result<CertificateParams, CaError> {
    let mut p = CertificateParams::new(Vec::<String>::new()).map_err(err)?;
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, format!("brahma mesh CA {fp}"));
    p.distinguished_name = dn;
    p.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
    p.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    p.not_before = time::macros::datetime!(2024-01-01 0:00 UTC);
    p.not_after = time::macros::datetime!(2124-01-01 0:00 UTC);
    p.serial_number = Some(1u64.into());
    p.key_identifier_method = KeyIdMethod::PreSpecified(ski(secret));
    Ok(p)
}

/// The CA plus a fresh leaf for this process (`meshtls.material`).
pub fn material(mesh_key: &str) -> Result<Material, CaError> {
    let secret = ca_secret(mesh_key)?;
    let fp = fingerprint(mesh_key)?;
    let ca_pkcs8 = secret.to_pkcs8_der().map_err(err)?;
    let ca_key = KeyPair::try_from(ca_pkcs8.as_bytes()).map_err(err)?;
    let ca_cert = ca_params(&fp, &secret)?.self_signed(&ca_key).map_err(err)?;

    let leaf_key = KeyPair::generate_for(&PKCS_ECDSA_P256_SHA256).map_err(err)?;
    let mut lp = CertificateParams::new(Vec::<String>::new()).map_err(err)?;
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, "brahma mesh node");
    lp.distinguished_name = dn;
    lp.is_ca = IsCa::ExplicitNoCa;
    lp.subject_alt_names = vec![SanType::DnsName(TLS_NAME.try_into().map_err(err)?)];
    lp.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let now = time::OffsetDateTime::now_utc();
    lp.not_before = now - time::Duration::hours(1);
    lp.not_after = now + time::Duration::days(LEAF_DAYS);
    lp.use_authority_key_identifier_extension = true;
    let mut serial = [0u8; 16];
    rand::Rng::fill(&mut rand::thread_rng(), &mut serial);
    serial[0] &= 0x7f;
    lp.serial_number = Some(serial.to_vec().into());
    let leaf = lp.signed_by(&leaf_key, &ca_cert, &ca_key).map_err(err)?;
    Ok(Material {
        ca_der: ca_cert.der().clone(),
        leaf_der: leaf.der().clone(),
        leaf_key: Arc::new(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(
            leaf_key.serialize_der(),
        ))),
        fingerprint: fp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vectors from Python: meshtls.ca_private_key(k).private_numbers().private_value and fingerprint(k).
    // Regenerate with tests/test_dataplane.py::test_ca_vectors (it checks the same values).
    #[test]
    fn same_ca_as_python() {
        for (key, scalar, fp) in VECTORS {
            assert_eq!(
                hex::encode(ca_scalar(key).unwrap()),
                *scalar,
                "scalar for {key:?}"
            );
            assert_eq!(fingerprint(key).unwrap(), *fp, "fingerprint for {key:?}");
        }
    }

    #[test]
    fn empty_key_refused() {
        assert!(ca_scalar("").is_err());
    }

    #[test]
    fn leaf_chains_to_ca() {
        let m = material("unit-test-key").unwrap();
        let anchor = webpki::anchor_from_trusted_cert(&m.ca_der).unwrap();
        let ee = webpki::EndEntityCert::try_from(&m.leaf_der).unwrap();
        let algs = rustls::crypto::ring::default_provider().signature_verification_algorithms;
        ee.verify_for_usage(
            algs.all,
            &[anchor],
            &[],
            rustls_pki_types::UnixTime::now(),
            webpki::KeyUsage::client_auth(),
            None,
            None,
        )
        .unwrap();
    }

    pub const VECTORS: &[(&str, &str, &str)] = &include!("meshca_vectors.in");
}
