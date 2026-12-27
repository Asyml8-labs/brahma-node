# SPDX-License-Identifier: AGPL-3.0-only
"""LAN port security: mutual TLS keyed by the mesh key.

Every node of one mesh already shares a secret, the mesh key (`brahma init` makes it,
`brahma join KEY` copies it), which signs the discovery beacons. This module turns that key
into a private certificate authority so the LAN gRPC port is encrypted and answers only nodes
that hold the key:

  * The CA's P-256 private key is derived from the mesh key (HKDF-SHA256). Every node derives
    the same CA, so no files are made or copied and nothing new is shared.
  * At start each node makes a fresh P-256 key and a certificate for it signed by that CA. The
    key never leaves the process's memory.
  * The LAN port asks every caller for a certificate signed by the CA (require_client_auth),
    and every channel to a LAN peer checks the peer's certificate the same way.

A caller without the mesh key cannot finish the TLS handshake, so it reaches no RPC at all,
and traffic on the wire is encrypted (TLS 1.3, AES-GCM) so it cannot be read or replayed.
Holding the mesh key is what membership already meant: a key holder can also sign beacons
and join the ring. Changing the mesh key (brahma init --key NEW on every node) changes the CA.

This is the only LAN TLS: the Python port and brahma-expertd (Rust) derive the same CA, so every
node with a mesh key can hand its experts to the Rust data plane.
"""
from __future__ import annotations

import datetime
import functools
import hashlib

import grpc
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from .identity import TLS_NAME

CA_SALT = b"brahma-mesh-ca-v1"
# The order of the P-256 group: the derived scalar must lie in [1, n-1].
P256_ORDER = 0xFFFFFFFF00000000FFFFFFFFFFFFFFFFBCE6FAADA7179E84F3B9CAC2FC632551
CA_NOT_BEFORE = datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
CA_NOT_AFTER = datetime.datetime(2124, 1, 1, tzinfo=datetime.timezone.utc)
LEAF_DAYS = 3650                       # the leaf key lives only as long as the process


# -- custom mesh keys ---------------------------------------------------------------------------
# The CA key is HKDF(mesh key), and HKDF is fast, so a guessable mesh key can be found offline by
# anyone who sees a node's certificate chain on the wire or a beacon. `brahma init` makes a
# 192-bit key; a key someone types in (`brahma init --key`, `brahma join KEY`) is checked here
# first. The derivation itself never changes: that would split every existing mesh.
MIN_KEY_BITS = 96
MIN_KEY_CHARS = 20
_WORDISH = __import__("re").compile(r"[A-Z]?[a-z]+(?:[ ._-][A-Z]?[a-z]+)+")     # words, like a passphrase


def key_bits(key: str) -> float:
    """A conservative estimate of a mesh key's strength in bits (0 for an obviously weak one)."""
    import math
    import re
    if not isinstance(key, str) or not key:
        return 0.0
    if len(set(key)) < 10:
        return 0.0
    steps = sum(1 for x, y in zip(key, key[1:]) if abs(ord(y) - ord(x)) <= 1)
    if steps > len(key) / 3:                       # runs like aaaa, abcd, 1234, 9876
        return 0.0
    if _WORDISH.fullmatch(key):
        return 13.0 * len(re.split(r"[ ._-]", key))  # a passphrase: about a diceware word each
    charset = sum(n for cls, n in ((r"[a-z]", 26), (r"[A-Z]", 26), (r"[0-9]", 10), (r"[-_]", 2),
                                   (r"[^A-Za-z0-9_-]", 33)) if re.search(cls, key))
    bits = len(key) * math.log2(max(charset, 2))
    tail = r"\d{0,6}[^A-Za-z0-9]{0,2}"                 # words, then a year or a "!"
    if re.fullmatch(r"(?:[A-Z]?[a-z]+){2,}" + tail, key) and re.search(r"[a-z][A-Z]", key):
        bits = min(bits, 13.0 * len(re.findall(r"[A-Z]?[a-z]+", key)))     # CamelCaseWords
    elif re.fullmatch(r"[a-z]+" + tail, key):
        bits = min(bits, 2.3 * len(key))               # lower-case text: guessable like English words
    return bits


def check_custom_key(key: str) -> None:
    """Raise ValueError, saying what to do, for a mesh key too weak to stand in for a CA key."""
    if not isinstance(key, str) or len(key) < MIN_KEY_CHARS or key_bits(key) < MIN_KEY_BITS:
        raise ValueError(
            f"That mesh key is too easy to guess (it needs at least {MIN_KEY_CHARS} characters and about "
            f"{MIN_KEY_BITS} bits of randomness). The mesh key is what every node's TLS certificate "
            "authority is derived from, so anyone who guesses it can join the mesh and read its traffic. "
            "Run `brahma init` without --key to have one made, or make one with: "
            "python3 -c 'import secrets; print(secrets.token_hex(32))'. To join an existing mesh "
            "whose key is weak, pass --allow-weak-key (and change that mesh's key on every node soon).")


def new_mesh_key() -> str:
    """A mesh key for `brahma init`: random, and one check_custom_key accepts. A rare draw of
    token_urlsafe(24) is all letters in mixed case, which key_bits rates as CamelCase words, so draw
    again; nearly every draw passes the first time."""
    import secrets
    for _ in range(16):
        key = secrets.token_urlsafe(24)
        try:
            check_custom_key(key)
            return key
        except ValueError:
            continue
    raise RuntimeError("could not make a mesh key that passes the strength check")


def ca_private_key(mesh_key: str) -> ec.EllipticCurvePrivateKey:
    """The mesh CA's key: the same on every node that holds `mesh_key`."""
    if not mesh_key:
        raise ValueError("no mesh key")
    # 48 bytes reduced mod n: the bias toward small scalars is below 2^-128.
    okm = HKDF(algorithm=hashes.SHA256(), length=48, salt=CA_SALT, info=b"p256-ca").derive(mesh_key.encode())
    return ec.derive_private_key(int.from_bytes(okm, "big") % (P256_ORDER - 1) + 1, ec.SECP256R1())


def fingerprint(mesh_key: str) -> str:
    """A short public id of the mesh CA (safe to log: it is a hash of the CA's public key)."""
    pub = ca_private_key(mesh_key).public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return hashlib.sha256(pub).hexdigest()[:16]


def _pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


@functools.lru_cache(maxsize=4)
def material(mesh_key: str) -> tuple[bytes, bytes, bytes]:
    """(ca_cert_pem, node_key_pem, node_cert_pem) for this process. One node key per process and
    mesh key, shared by the LAN server and every LAN channel."""
    ca_key = ca_private_key(mesh_key)
    ca_pub = ca_key.public_key()
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"brahma mesh CA {fingerprint(mesh_key)}")])
    ski = x509.SubjectKeyIdentifier.from_public_key(ca_pub)
    ca_cert = (x509.CertificateBuilder()
               .subject_name(ca_name).issuer_name(ca_name).public_key(ca_pub)
               .serial_number(1).not_valid_before(CA_NOT_BEFORE).not_valid_after(CA_NOT_AFTER)
               .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
               .add_extension(x509.KeyUsage(digital_signature=False, content_commitment=False,
                                            key_encipherment=False, data_encipherment=False,
                                            key_agreement=False, key_cert_sign=True, crl_sign=True,
                                            encipher_only=False, decipher_only=False), critical=True)
               .add_extension(ski, critical=False)
               .sign(ca_key, hashes.SHA256()))

    node_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.datetime.now(datetime.timezone.utc)
    node_cert = (x509.CertificateBuilder()
                 .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "brahma mesh node")]))
                 .issuer_name(ca_name).public_key(node_key.public_key())
                 .serial_number(x509.random_serial_number())
                 .not_valid_before(now - datetime.timedelta(hours=1))
                 .not_valid_after(now + datetime.timedelta(days=LEAF_DAYS))
                 .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
                 .add_extension(x509.SubjectAlternativeName([x509.DNSName(TLS_NAME)]), critical=False)
                 .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH,
                                                       ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
                 .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski), critical=False)
                 .sign(ca_key, hashes.SHA256()))
    key_pem = node_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption())
    return _pem(ca_cert), key_pem, _pem(node_cert)


def channel_credentials(mesh_key: str) -> grpc.ChannelCredentials:
    """A channel to a LAN peer: trusts only the mesh CA and presents this node's certificate."""
    ca, key, cert = material(mesh_key)
    return grpc.ssl_channel_credentials(root_certificates=ca, private_key=key, certificate_chain=cert)
