# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for brahma/packs/manifest."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
)

from brahma.packs.manifest import (
    ManifestError,
    canonical,
    sign_body,
    verify_file,
    verify_manifest,
)


class TestCanonical:
    def test_canonical_deterministic(self) -> None:
        body = {"z": 1, "a": 2}
        c1 = canonical(body)
        c2 = canonical({"a": 2, "z": 1})
        assert c1 == c2
        assert c1 == b'{"a":2,"z":1}'


class TestSignBody:
    def test_sign_body_roundtrip(self) -> None:
        private_key = Ed25519PrivateKey.generate()
        public_key = private_key.public_key()
        body = b"hello"
        sig_hex = sign_body(body, private_key)
        sig = bytes.fromhex(sig_hex)
        public_key.verify(sig, body)


class TestVerifyManifest:
    def test_valid_signed_manifest(self) -> None:
        private_key = Ed25519PrivateKey.generate()
        public_key = private_key.public_key()
        body = {"version": "1.0", "files": []}
        canonical_bytes = canonical(body)
        sig_hex = sign_body(canonical_bytes, private_key)
        manifest = {"body": body, "signature": sig_hex}
        verify_manifest(manifest, keys=[public_key.public_bytes_raw().hex()])

    def test_unsigned_manifest_raises(self) -> None:
        manifest = {"body": {"version": "1.0"}, "signature": None}
        with pytest.raises(ManifestError, match="not signed"):
            verify_manifest(manifest)

    def test_empty_signature_raises(self) -> None:
        manifest = {"body": {"version": "1.0"}, "signature": ""}
        with pytest.raises(ManifestError, match="not signed"):
            verify_manifest(manifest)

    def test_non_string_signature_raises(self) -> None:
        manifest = {"body": {"version": "1.0"}, "signature": 123}
        with pytest.raises(ManifestError, match="must be a string"):
            verify_manifest(manifest)

    def test_non_object_body_raises(self) -> None:
        manifest = {"body": "not an object", "signature": "aabb"}
        with pytest.raises(ManifestError, match="must be an object"):
            verify_manifest(manifest)

    def test_bad_signature_hex_raises(self) -> None:
        manifest = {"body": {"version": "1.0"}, "signature": "not-hex"}
        with pytest.raises(ManifestError, match="bad manifest signature"):
            verify_manifest(manifest)

    def test_tampered_body_raises(self) -> None:
        private_key = Ed25519PrivateKey.generate()
        public_key = private_key.public_key()
        body = {"version": "1.0"}
        canonical_bytes = canonical(body)
        sig_hex = sign_body(canonical_bytes, private_key)
        manifest = {"body": {"version": "2.0"}, "signature": sig_hex}
        with pytest.raises(ManifestError, match="bad manifest signature"):
            verify_manifest(manifest, keys=[public_key.public_bytes_raw().hex()])

    def test_swapped_signature_raises(self) -> None:
        priv1 = Ed25519PrivateKey.generate()
        pub1 = priv1.public_key()
        priv2 = Ed25519PrivateKey.generate()
        pub2 = priv2.public_key()
        body = {"version": "1.0"}
        canonical_bytes = canonical(body)
        sig_hex = sign_body(canonical_bytes, priv1)
        manifest = {"body": body, "signature": sig_hex}
        with pytest.raises(ManifestError, match="bad manifest signature"):
            verify_manifest(manifest, keys=[pub2.public_bytes_raw().hex()])

    def test_no_pinned_keys_raises(self) -> None:
        manifest = {"body": {"version": "1.0"}, "signature": "aabbcc"}
        with pytest.raises(ManifestError, match="no pinned release key"):
            verify_manifest(manifest, keys=[])


class TestVerifyFile:
    def test_valid_file_passes(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"hello world")
            tmp_path = Path(tmp.name)
        try:
            sha = hashlib.sha256(b"hello world").hexdigest()
            verify_file(tmp_path, size=11, sha256=sha)
        finally:
            tmp_path.unlink()

    def test_size_mismatch_raises(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"hello")
            tmp_path = Path(tmp.name)
        try:
            sha = hashlib.sha256(b"hello").hexdigest()
            with pytest.raises(ManifestError, match="size mismatch"):
                verify_file(tmp_path, size=100, sha256=sha)
        finally:
            tmp_path.unlink()

    def test_sha256_mismatch_raises(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"hello")
            tmp_path = Path(tmp.name)
        try:
            with pytest.raises(ManifestError, match="sha256 mismatch"):
                verify_file(tmp_path, size=5, sha256="deadbeef" * 8)
        finally:
            tmp_path.unlink()

    def test_missing_file_raises(self) -> None:
        with pytest.raises(ManifestError, match="cannot stat"):
            verify_file(Path("/nonexistent/file-xyz"), size=100, sha256="aabb" * 16)

    def test_resumed_download_verified(self) -> None:
        # Simulate a partial download, verify fails
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"hello")
            tmp_path = Path(tmp.name)
        try:
            sha = hashlib.sha256(b"hello world").hexdigest()
            with pytest.raises(ManifestError, match="size mismatch"):
                verify_file(tmp_path, size=11, sha256=sha)
            # Append missing bytes
            with open(tmp_path, "ab") as f:
                f.write(b" world")
            # Now verify passes
            verify_file(tmp_path, size=11, sha256=sha)
        finally:
            tmp_path.unlink()


class TestKeyMaterialNotLeaked:
    def test_no_key_in_error_messages(self) -> None:
        private_key = Ed25519PrivateKey.generate()
        body = {"version": "1.0"}
        canonical_bytes = canonical(body)
        sig_hex = sign_body(canonical_bytes, private_key)
        manifest = {"body": body, "signature": sig_hex}
        wrong_key = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        try:
            verify_manifest(manifest, keys=[wrong_key])
            pytest.fail("expected ManifestError")
        except ManifestError as e:
            assert private_key.private_bytes_raw().hex() not in str(e)
            assert wrong_key not in str(e)

    def test_no_key_in_file_errors(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(b"test")
            tmp_path = Path(tmp.name)
        try:
            sha = hashlib.sha256(b"test").hexdigest()
            try:
                verify_file(tmp_path, size=100, sha256=sha)
                pytest.fail("expected ManifestError")
            except ManifestError as e:
                assert sha not in str(e)
        finally:
            tmp_path.unlink()