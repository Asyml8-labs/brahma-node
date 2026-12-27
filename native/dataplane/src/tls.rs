// SPDX-License-Identifier: AGPL-3.0-only
//! rustls configurations matching the Python node's channels (`brahma/rpc.py`, `brahma/meshtls.py`):
//!
//! * LAN server: TLS 1.3, a client certificate from the mesh CA is required (`require_client_auth`).
//! * LAN client: trusts only the mesh CA, presents this process's leaf, server name `brahma-mesh`.
//! * Pinned client (federated peers): trusts exactly one certificate, the one the federation
//!   handshake bound to the peer's allowlisted key (`PeerPool.pin`), nothing else.
//!
//! ALPN is `h2` for gRPC (grpc-core refuses a TLS peer that selected no ALPN) and `brahma-q1`
//! for the QUIC transport.

use std::sync::Arc;

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::{verify_tls13_signature, CryptoProvider};
use rustls::server::WebPkiClientVerifier;
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, ServerConfig, SignatureScheme};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};

use crate::meshca::Material;

pub const ALPN_H2: &[u8] = b"h2";
pub const ALPN_QUIC: &[u8] = b"brahma-q1";

pub fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn roots(m: &Material) -> Result<RootCertStore, rustls::Error> {
    let mut r = RootCertStore::empty();
    r.add(m.ca_der.clone())
        .map_err(|e| rustls::Error::General(e.to_string()))?;
    Ok(r)
}

/// The LAN port: mutual TLS with the mesh CA.
pub fn lan_server(m: &Material, alpn: &[u8]) -> Result<ServerConfig, rustls::Error> {
    let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots(m)?), provider())
        .build()
        .map_err(|e| rustls::Error::General(e.to_string()))?;
    let mut cfg = ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(verifier)
        .with_single_cert(vec![m.leaf_der.clone()], m.leaf_key.clone_key())?;
    cfg.alpn_protocols = vec![alpn.to_vec()];
    Ok(cfg)
}

/// A channel to a LAN peer.
pub fn lan_client(m: &Material, alpn: &[u8]) -> Result<ClientConfig, rustls::Error> {
    let mut cfg = ClientConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots(m)?)
        .with_client_auth_cert(vec![m.leaf_der.clone()], m.leaf_key.clone_key())?;
    cfg.alpn_protocols = vec![alpn.to_vec()];
    cfg.enable_early_data = false; // 0-RTT never: dispatches are not replay-safe end to end
    Ok(cfg)
}

/// Accepts exactly one certificate (byte for byte) and checks the handshake signature with its key.
#[derive(Debug)]
pub struct PinnedVerifier {
    pinned: CertificateDer<'static>,
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinnedVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if end_entity.as_ref() != self.pinned.as_ref() {
            return Err(rustls::Error::General(
                "peer certificate is not the pinned one".into(),
            ));
        }
        let _ = now; // like Python's pinned channel (the cert as its own root), identity is the bytes
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        _message: &[u8],
        _cert: &CertificateDer<'_>,
        _dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.2 is not offered".into())) // TLS 1.3 only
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
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// A channel to a federated peer pinned to `cert` (DER). No client certificate: the federation
/// port authenticates callers by the session token the handshake issued.
pub fn pinned_client(
    cert: CertificateDer<'static>,
    alpn: &[u8],
) -> Result<ClientConfig, rustls::Error> {
    let p = provider();
    let mut cfg = ClientConfig::builder_with_provider(p.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PinnedVerifier {
            pinned: cert,
            provider: p,
        }))
        .with_no_client_auth();
    cfg.alpn_protocols = vec![alpn.to_vec()];
    cfg.enable_early_data = false;
    Ok(cfg)
}

/// The federation port: the node's identity-bound certificate, no client certificate asked for.
pub fn federation_server(
    chain: Vec<CertificateDer<'static>>,
    key: PrivateKeyDer<'static>,
    alpn: &[u8],
) -> Result<ServerConfig, rustls::Error> {
    let mut cfg = ServerConfig::builder_with_provider(provider())
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_no_client_auth()
        .with_single_cert(chain, key)?;
    cfg.alpn_protocols = vec![alpn.to_vec()];
    Ok(cfg)
}

pub fn certs_from_pem(pem: &[u8]) -> std::io::Result<Vec<CertificateDer<'static>>> {
    rustls_pemfile::certs(&mut &pem[..]).collect()
}

pub fn key_from_pem(pem: &[u8]) -> std::io::Result<PrivateKeyDer<'static>> {
    rustls_pemfile::private_key(&mut &pem[..])?.ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "no private key in PEM")
    })
}
