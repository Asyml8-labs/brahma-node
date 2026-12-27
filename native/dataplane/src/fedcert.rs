// SPDX-License-Identifier: AGPL-3.0-only
//! The federation port's certificate, bound to the node's Ed25519 key (brahma/identity.py).
//!
//! gRPC's TLS stacks do not offer Ed25519, so the certificate carries a P-256 key and is bound to
//! the identity the way libp2p does it: a non-critical extension (BINDING_OID) holds the Ed25519
//! public key followed by its signature over `BINDING_CONTEXT || SubjectPublicKeyInfo`. A peer that
//! knows only the allowlisted key fetches the certificate (`fetch`), checks the binding
//! (`bound_key`) and pins exactly those bytes (tls::pinned_client). No certificate authority.
//!
//! The Python node makes the certificate (identity.tls_material, kept in the node's home so pins
//! survive restarts); `make` writes one in the same format for tests.

use std::sync::Arc;
use std::time::Duration;

use ring::rand::SystemRandom;
use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls13_signature, CryptoProvider};
use rustls::{ClientConfig, DigitallySignedStruct, SignatureScheme};
use rustls_pki_types::{CertificateDer, ServerName, UnixTime};
use tokio::net::TcpStream;

use crate::lanmesh::{self, Identity};
use crate::tls;

/// The binding extension's OID, 2.25.271940183106373557004305567870431707473, as DER content.
pub const BINDING_OID: [u8; 20] = [
    0x69, 0x83, 0x99, 0x95, 0xe3, 0x8c, 0x85, 0xe2, 0x84, 0xd9, 0x9f, 0x84, 0xe9, 0xbd, 0xe7, 0xf5,
    0xc4, 0xab, 0x82, 0x51,
];
pub const BINDING_CONTEXT: &[u8] = b"brahma-tls-binding-v1|";
/// The certificate's SAN: channels override the target name with it (identity.TLS_NAME).
pub const TLS_NAME: &str = "brahma-mesh";

/// The Ed25519 key (hex) a certificate is bound to, or why the binding does not verify.
pub fn bound_key(der: &[u8]) -> Result<String, String> {
    let (_, cert) =
        x509_parser::parse_x509_certificate(der).map_err(|e| format!("not a certificate: {e}"))?;
    let ext = cert
        .extensions()
        .iter()
        .find(|e| e.oid.as_bytes() == BINDING_OID)
        .ok_or("certificate has no identity binding")?;
    let b = ext.value;
    if b.len() != 96 {
        return Err("certificate identity binding does not verify".into());
    }
    let (key, sig) = (hex::encode(&b[..32]), hex::encode(&b[32..]));
    let mut msg = BINDING_CONTEXT.to_vec();
    msg.extend_from_slice(cert.public_key().raw);
    if !lanmesh::verify(&key, &sig, &msg) {
        return Err("certificate identity binding does not verify".into());
    }
    Ok(key)
}

/// Accepts whatever certificate the peer presents (the caller checks its binding) but still
/// checks the handshake signature: the peer holds that certificate's key.
#[derive(Debug)]
struct AnyCert(Arc<CryptoProvider>);

impl ServerCertVerifier for AnyCert {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is not offered".into()))
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// The certificate a peer's TLS port presents, read without trusting it.
pub async fn fetch(address: &str, timeout: Duration) -> Result<CertificateDer<'static>, String> {
    let p = tls::provider();
    let mut cfg = ClientConfig::builder_with_provider(p.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| e.to_string())?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyCert(p)))
        .with_no_client_auth();
    cfg.alpn_protocols = vec![tls::ALPN_H2.to_vec()];
    let go = async {
        let tcp = TcpStream::connect(address)
            .await
            .map_err(|e| format!("{address}: {e}"))?;
        let name = ServerName::try_from(TLS_NAME).map_err(|e| e.to_string())?;
        let s = tokio_rustls::TlsConnector::from(Arc::new(cfg))
            .connect(name, tcp)
            .await
            .map_err(|e| format!("{address}: TLS: {e}"))?;
        s.get_ref()
            .1
            .peer_certificates()
            .and_then(|c| c.first())
            .map(|c| c.clone().into_owned())
            .ok_or_else(|| format!("{address} presented no certificate"))
    };
    tokio::time::timeout(timeout, go)
        .await
        .map_err(|_| format!("{address}: timed out"))?
}

/// Fetch a peer's certificate and accept it only if it is bound to `key`.
pub async fn pinned(
    address: &str,
    key: &str,
    timeout: Duration,
) -> Result<CertificateDer<'static>, String> {
    let cert = fetch(address, timeout).await?;
    if bound_key(&cert)? != key {
        return Err(format!(
            "{address} presented a certificate bound to another key"
        ));
    }
    Ok(cert)
}

// -- writing one (tests; the node's own comes from identity.tls_material) -----------------------

fn tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    let n = body.len();
    if n < 0x80 {
        out.push(n as u8);
    } else {
        let bytes: Vec<u8> = n
            .to_be_bytes()
            .into_iter()
            .skip_while(|b| *b == 0)
            .collect();
        out.push(0x80 | bytes.len() as u8);
        out.extend(bytes);
    }
    out.extend_from_slice(body);
    out
}

fn seq(parts: &[&[u8]]) -> Vec<u8> {
    tlv(0x30, &parts.concat())
}

const ECDSA_SHA256: [u8; 8] = [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const EC_PUBLIC_KEY: [u8; 7] = [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const P256: [u8; 8] = [0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const COMMON_NAME: [u8; 3] = [0x55, 0x04, 0x03];
const SUBJECT_ALT_NAME: [u8; 3] = [0x55, 0x1d, 0x11];

/// A fresh P-256 key and a self-signed certificate bound to `ident`, both PEM:
/// (certificate, PKCS#8 key). The format of identity.make_tls.
pub fn make(ident: &Identity) -> (Vec<u8>, Vec<u8>) {
    let rng = SystemRandom::new();
    let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng).expect("a key");
    let pair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8.as_ref(), &rng)
        .expect("a key");
    let mut point = vec![0u8];
    point.extend_from_slice(pair.public_key().as_ref());
    let spki = seq(&[
        &seq(&[&tlv(0x06, &EC_PUBLIC_KEY), &tlv(0x06, &P256)]),
        &tlv(0x03, &point),
    ]);
    let mut msg = BINDING_CONTEXT.to_vec();
    msg.extend_from_slice(&spki);
    let mut binding = hex::decode(&ident.key).expect("hex key");
    binding.extend(hex::decode(ident.sign(&msg)).expect("hex signature"));
    let cn = crate::blake2b::key_id(&ident.key).expect("hex key");
    let name = seq(&[&tlv(
        0x31,
        &seq(&[&tlv(0x06, &COMMON_NAME), &tlv(0x0c, cn.as_bytes())]),
    )]);
    let alg = seq(&[&tlv(0x06, &ECDSA_SHA256)]);
    let validity = seq(&[&tlv(0x17, b"200101000000Z"), &tlv(0x17, b"491231235959Z")]);
    let san = seq(&[
        &tlv(0x06, &SUBJECT_ALT_NAME),
        &tlv(0x04, &seq(&[&tlv(0x82, TLS_NAME.as_bytes())])),
    ]);
    let bind = seq(&[&tlv(0x06, &BINDING_OID), &tlv(0x04, &binding)]);
    let serial: [u8; 8] = rand::random();
    let mut serial = serial.to_vec();
    serial[0] &= 0x7f;
    serial[0] |= 0x01;
    let tbs = seq(&[
        &tlv(0xa0, &tlv(0x02, &[2])),
        &tlv(0x02, &serial),
        &alg,
        &name,
        &validity,
        &name,
        &spki,
        &tlv(0xa3, &seq(&[&san, &bind])),
    ]);
    let sig = pair.sign(&rng, &tbs).expect("a signature");
    let mut bits = vec![0u8];
    bits.extend_from_slice(sig.as_ref());
    let der = seq(&[&tbs, &alg, &tlv(0x03, &bits)]);
    (
        pem::encode(&pem::Pem::new("CERTIFICATE", der)).into_bytes(),
        pem::encode(&pem::Pem::new("PRIVATE KEY", pkcs8.as_ref().to_vec())).into_bytes(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_made_certificate_is_bound_to_its_identity() {
        let (a, b) = (Identity::generate(), Identity::generate());
        let (cert, key) = make(&a);
        let der = tls::certs_from_pem(&cert).unwrap().remove(0);
        assert_eq!(bound_key(&der).unwrap(), a.key);
        assert_ne!(bound_key(&der).unwrap(), b.key);
        tls::key_from_pem(&key).unwrap();
        // a tampered binding does not verify
        let mut bad = der.to_vec();
        let at = bad
            .windows(32)
            .position(|w| w == hex::decode(&a.key).unwrap())
            .unwrap();
        bad[at + 40] ^= 1;
        assert!(bound_key(&bad).is_err());
    }
}
