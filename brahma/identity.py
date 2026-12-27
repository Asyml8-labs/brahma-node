# SPDX-License-Identifier: AGPL-3.0-only
"""Node identity for federation (P1): an Ed25519 keypair and a TLS certificate bound to it.

The keypair is made once, at `brahma init` (or the first `brahma run` of an older config),
and kept 0600 in the config home. A node is its public key: the key id is a hash of it,
and `ring_id` folds that hash into the integer range the ring already uses.

gRPC's TLS stack does not offer Ed25519 signatures, so the TLS certificate carries a
P-256 key instead and is bound to the identity the way libp2p does it: an extension holds
the Ed25519 public key and its signature over the certificate's public key. A peer that
knows only the allowlisted Ed25519 key can fetch the certificate, check the binding, and
then pin exactly that certificate as the channel's only root. No certificate authority.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import socket
import ssl

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.x509.oid import NameOID

KEY_FILE = "node.key"
TLS_KEY_FILE = "federation-tls.key"
TLS_CERT_FILE = "federation-tls.crt"
TLS_NAME = "brahma-mesh"                       # SAN in every bound cert; channels override the target name
BINDING_OID = x509.ObjectIdentifier("2.25.271940183106373557004305567870431707473")   # UUID-based OID
BINDING_CONTEXT = b"brahma-tls-binding-v1|"


def canonical(obj) -> bytes:
    """The bytes signatures cover: JSON with sorted keys and no spaces. Never change them."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


class Identity:
    def __init__(self, private: ed25519.Ed25519PrivateKey):
        self.private = private
        self.public_raw = private.public_key().public_bytes_raw()
        self.key = self.public_raw.hex()
        self.key_id = key_id(self.key)
        self.ring_id = ring_id(self.key)

    def sign(self, data: bytes) -> str:
        return self.private.sign(data).hex()


def key_id(key: str) -> str:
    """The node id: a hash of the public key."""
    return hashlib.blake2b(bytes.fromhex(key), digest_size=16).hexdigest()


def ring_id(key: str) -> int:
    """Integer form of the node id, in the range machine ids use (never the simulation's 1..64)."""
    return 1000 + int(key_id(key)[:8], 16) % 60000


def valid_key(key: str) -> bool:
    try:
        return len(bytes.fromhex(key)) == 32
    except ValueError:
        return False


def verify(key: str, sig: str, data: bytes) -> bool:
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(sig), data)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def _write_private(path: str, data: bytes) -> None:
    from .privatefile import write_private
    write_private(path, data)


def load_or_create(home: str) -> Identity:
    path = os.path.join(home, KEY_FILE)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return Identity(serialization.load_pem_private_key(f.read(), password=None))
    os.makedirs(home, exist_ok=True)
    private = ed25519.Ed25519PrivateKey.generate()
    _write_private(path, private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                               serialization.NoEncryption()))
    return Identity(private)


# -- TLS certificate bound to the identity ---------------------------------------------

def _spki(cert: x509.Certificate) -> bytes:
    return cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)


def make_tls(identity: Identity) -> tuple[bytes, bytes]:
    """A fresh P-256 key and a self-signed certificate whose extension binds it to `identity`."""
    tls_key = ec.generate_private_key(ec.SECP256R1())
    spki = tls_key.public_key().public_bytes(serialization.Encoding.DER,
                                             serialization.PublicFormat.SubjectPublicKeyInfo)
    binding = identity.public_raw + bytes.fromhex(identity.sign(BINDING_CONTEXT + spki))
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, identity.key_id)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(tls_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(TLS_NAME)]), critical=False)
            .add_extension(x509.UnrecognizedExtension(BINDING_OID, binding), critical=False)
            .sign(tls_key, hashes.SHA256()))
    key_pem = tls_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption())
    return key_pem, cert.public_bytes(serialization.Encoding.PEM)


def bound_key(cert_pem: bytes) -> str:
    """The Ed25519 key a certificate is bound to; ValueError if the binding does not verify."""
    cert = x509.load_pem_x509_certificate(cert_pem)
    try:
        binding = cert.extensions.get_extension_for_oid(BINDING_OID).value.value
    except x509.ExtensionNotFound:
        raise ValueError("certificate has no identity binding") from None
    key, sig = binding[:32].hex(), binding[32:].hex()
    if len(binding) != 96 or not verify(key, sig, BINDING_CONTEXT + _spki(cert)):
        raise ValueError("certificate identity binding does not verify")
    return key


def tls_material(identity: Identity, home: str) -> tuple[bytes, bytes]:
    """This node's TLS key and bound certificate, kept in `home` so peers' pins survive restarts."""
    kp, cp = os.path.join(home, TLS_KEY_FILE), os.path.join(home, TLS_CERT_FILE)
    if os.path.exists(kp) and os.path.exists(cp):
        with open(kp, "rb") as f, open(cp, "rb") as g:
            key_pem, cert_pem = f.read(), g.read()
        try:
            # the certificate is this identity's, and the key file is the certificate's key (a
            # replaced or damaged key file would otherwise fail later, as a port that won't open)
            key = serialization.load_pem_private_key(key_pem, password=None)
            spki = key.public_key().public_bytes(serialization.Encoding.DER,
                                                 serialization.PublicFormat.SubjectPublicKeyInfo)
            if bound_key(cert_pem) == identity.key and spki == _spki(x509.load_pem_x509_certificate(cert_pem)):
                return key_pem, cert_pem
        except (ValueError, TypeError):
            pass
    key_pem, cert_pem = make_tls(identity)
    _write_private(kp, key_pem)
    _write_private(cp, cert_pem)
    return key_pem, cert_pem


def fetch_cert(address: str, timeout: float = 5.0) -> bytes:
    """The certificate a peer presents, read without verification; callers check its binding."""
    host, port = address.rsplit(":", 1)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    ctx.set_alpn_protocols(["h2"])
    with socket.create_connection((host, int(port)), timeout=timeout) as raw, ctx.wrap_socket(raw) as s:
        der = s.getpeercert(binary_form=True)
    return x509.load_der_x509_certificate(der).public_bytes(serialization.Encoding.PEM)


def pinned_cert(address: str, key: str, timeout: float = 5.0) -> bytes:
    """Fetch a peer's certificate and accept it only if it is bound to the allowlisted key."""
    cert = fetch_cert(address, timeout)
    if bound_key(cert) != key:
        raise ValueError(f"{address} presented a certificate bound to another key")
    return cert
