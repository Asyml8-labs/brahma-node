# SPDX-License-Identifier: AGPL-3.0-only
"""Signed manifest and pack verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from brahma import updater


class ManifestError(RuntimeError):
    """Raised when manifest or file verification fails."""


def canonical(body: dict[str, Any]) -> bytes:
    """Return the canonical JSON encoding of body."""
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode()


def sign_body(body: bytes, private_key) -> str:
    """Sign body with Ed25519 private key and return hex signature."""
    signature = private_key.sign(body)
    return signature.hex()


def verify_manifest(manifest: dict[str, Any], keys=None) -> None:
    """Verify manifest signature against pinned keys."""
    if keys is None:
        keys = updater.SOFTWARE_KEYS
    body = manifest.get("body")
    signature = manifest.get("signature")
    if not isinstance(body, dict):
        raise ManifestError("manifest body must be an object")
    if signature is None:
        raise ManifestError("manifest is not signed")
    if not isinstance(signature, str):
        raise ManifestError("manifest signature must be a string")
    if not signature:
        raise ManifestError("manifest is not signed")
    canonical_bytes = canonical(body)
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        sig_bytes = bytes.fromhex(signature)
    except ValueError:
        raise ManifestError("bad manifest signature")
    if not keys:
        raise ManifestError("no pinned release key")
    for key_hex in keys:
        try:
            key_bytes = bytes.fromhex(key_hex)
            public_key = Ed25519PublicKey.from_public_bytes(key_bytes)
            public_key.verify(sig_bytes, canonical_bytes)
            return
        except (InvalidSignature, ValueError):
            continue
    raise ManifestError("bad manifest signature")


def verify_file(path: str | Path, size: int, sha256: str) -> None:
    """Verify file size and SHA-256 hash."""
    p = Path(path)
    try:
        file_size = p.stat().st_size
    except OSError as e:
        raise ManifestError(f"cannot stat {p.name}: {e}")
    if file_size != size:
        raise ManifestError(f"size mismatch for {p.name}")
    h = hashlib.sha256()
    try:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
    except OSError as e:
        raise ManifestError(f"cannot read {p.name}: {e}")
    if h.hexdigest() != sha256:
        raise ManifestError(f"sha256 mismatch for {p.name}")
