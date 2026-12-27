# SPDX-License-Identifier: AGPL-3.0-only
"""JWS and JWK on the `cryptography` package: just what sign-in needs to check signed tokens.

Compact JWS only. The caller names the algorithms it accepts; "none", and an algorithm that does
not fit the key's type, are refused. Used by OpenID Connect ID tokens, licenses, and the
enterprise wallet verifier (SD-JWT VC, VC-JWT).
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from typing import Any, Callable

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature, encode_dss_signature

ASYMMETRIC = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA", "Ed25519")
_HASH = {"256": hashes.SHA256, "384": hashes.SHA384, "512": hashes.SHA512}
_CURVES = {"P-256": (ec.SECP256R1, 32, "ES256"), "P-384": (ec.SECP384R1, 48, "ES384"),
           "P-521": (ec.SECP521R1, 66, "ES512")}


class JoseError(ValueError):
    pass


def b64d(s: str | bytes) -> bytes:
    if isinstance(s, str):
        s = s.encode("ascii")
    if b"=" in s or b"+" in s or b"/" in s:
        raise JoseError("not base64url")
    return base64.urlsafe_b64decode(s + b"=" * (-len(s) % 4))


def b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode("ascii")


def _int(s: str) -> int:
    return int.from_bytes(b64d(s), "big")


def jwk_to_key(jwk: dict):
    """A public key from a JWK (RSA, EC P-256/384/521, OKP Ed25519). Private parts are ignored."""
    if not isinstance(jwk, dict):
        raise JoseError("a JWK must be an object")
    kty = jwk.get("kty")
    try:
        if kty == "RSA":
            n, e = _int(jwk["n"]), _int(jwk["e"])
            if n.bit_length() < 2048:
                raise JoseError("RSA keys under 2048 bits are refused")
            return rsa.RSAPublicNumbers(e, n).public_key()
        if kty == "EC":
            curve, size, _ = _CURVES[jwk["crv"]]
            x, y = b64d(jwk["x"]), b64d(jwk["y"])
            if len(x) != size or len(y) != size:
                raise JoseError("EC coordinates have the wrong length")
            return ec.EllipticCurvePublicNumbers(int.from_bytes(x, "big"), int.from_bytes(y, "big"),
                                                 curve()).public_key()
        if kty == "OKP" and jwk.get("crv") == "Ed25519":
            return ed25519.Ed25519PublicKey.from_public_bytes(b64d(jwk["x"]))
    except (KeyError, TypeError) as e:
        raise JoseError(f"incomplete JWK: {e}") from None
    except ValueError as e:
        raise JoseError(f"bad JWK: {e}") from None
    raise JoseError(f"unsupported key type {kty!r} {jwk.get('crv', '')}".strip())


def key_to_jwk(key) -> dict:
    """The public JWK of a key (or of a private key's public half)."""
    if hasattr(key, "public_key") and not isinstance(key, (rsa.RSAPublicKey, ec.EllipticCurvePublicKey,
                                                           ed25519.Ed25519PublicKey)):
        key = key.public_key()
    if isinstance(key, rsa.RSAPublicKey):
        n = key.public_numbers()
        return {"kty": "RSA", "n": b64e(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
                "e": b64e(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}
    if isinstance(key, ec.EllipticCurvePublicKey):
        crv = {"secp256r1": "P-256", "secp384r1": "P-384", "secp521r1": "P-521"}[key.curve.name]
        size = _CURVES[crv][1]
        n = key.public_numbers()
        return {"kty": "EC", "crv": crv, "x": b64e(n.x.to_bytes(size, "big")), "y": b64e(n.y.to_bytes(size, "big"))}
    if isinstance(key, ed25519.Ed25519PublicKey):
        from cryptography.hazmat.primitives import serialization
        raw = key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return {"kty": "OKP", "crv": "Ed25519", "x": b64e(raw)}
    raise JoseError("unsupported key")


def thumbprint(jwk: dict) -> str:
    """RFC 7638 JWK thumbprint (SHA-256, base64url)."""
    req = {"RSA": ("e", "kty", "n"), "EC": ("crv", "kty", "x", "y"), "OKP": ("crv", "kty", "x")}[jwk["kty"]]
    canon = json.dumps({k: jwk[k] for k in req}, separators=(",", ":"), sort_keys=True)
    return b64e(hashlib.sha256(canon.encode()).digest())


def _verify(alg: str, key, signing_input: bytes, sig: bytes) -> None:
    try:
        if alg.startswith("RS") or alg.startswith("PS"):
            if not isinstance(key, rsa.RSAPublicKey):
                raise JoseError(f"{alg} needs an RSA key")
            h = _HASH[alg[2:]]()
            pad = padding.PKCS1v15() if alg.startswith("RS") else padding.PSS(padding.MGF1(h), h.digest_size)
            key.verify(sig, signing_input, pad, h)
        elif alg.startswith("ES"):
            if not isinstance(key, ec.EllipticCurvePublicKey):
                raise JoseError(f"{alg} needs an EC key")
            crv = {"secp256r1": "P-256", "secp384r1": "P-384", "secp521r1": "P-521"}[key.curve.name]
            _, size, want = _CURVES[crv]
            if want != alg or len(sig) != 2 * size:
                raise JoseError(f"{alg} does not fit a {crv} key")
            der = encode_dss_signature(int.from_bytes(sig[:size], "big"), int.from_bytes(sig[size:], "big"))
            key.verify(der, signing_input, ec.ECDSA(_HASH[alg[2:]]()))
        elif alg in ("EdDSA", "Ed25519"):
            if not isinstance(key, ed25519.Ed25519PublicKey):
                raise JoseError(f"{alg} needs an Ed25519 key")
            key.verify(sig, signing_input)
        else:
            raise JoseError(f"algorithm {alg!r} is not accepted")
    except InvalidSignature:
        raise JoseError("the signature does not verify") from None


def split(token: str) -> tuple[dict, dict, bytes, bytes]:
    """header, payload, signing input, signature of a compact JWS (nothing verified)."""
    if not isinstance(token, str) or token.count(".") != 2:
        raise JoseError("not a compact JWS")
    h, p, s = token.split(".")
    try:
        header, payload, sig = json.loads(b64d(h)), json.loads(b64d(p)), b64d(s)
    except (ValueError, UnicodeDecodeError) as e:
        raise JoseError(f"undecodable JWS: {e}") from None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise JoseError("a JWS header and payload must be objects")
    return header, payload, f"{h}.{p}".encode("ascii"), sig


def verify(token: str, key: Any, algs: tuple[str, ...] | list[str]) -> tuple[dict, dict]:
    """Check a compact JWS and return (header, payload). `key` is a public key, a JWK, or a
    function of the header that returns one (for a key looked up by "kid")."""
    header, payload, signing_input, sig = split(token)
    alg = header.get("alg")
    if alg not in algs or alg not in ASYMMETRIC:
        raise JoseError(f"algorithm {alg!r} is not accepted here")
    if header.get("crit"):
        raise JoseError("critical header parameters are not supported")
    k = key(header) if callable(key) else key
    if isinstance(k, dict):
        k = jwk_to_key(k)
    _verify(alg, k, signing_input, sig)
    return header, payload


def sign(payload: dict, private_key, alg: str, header: dict | None = None) -> str:
    """A compact JWS (licenses, tests, the wallet verifier's request object)."""
    h = {"alg": alg, **(header or {})}
    si = f"{b64e(json.dumps(h, separators=(',', ':')).encode())}.{b64e(json.dumps(payload, separators=(',', ':')).encode())}"
    data = si.encode("ascii")
    if alg.startswith("RS"):
        sig = private_key.sign(data, padding.PKCS1v15(), _HASH[alg[2:]]())
    elif alg.startswith("PS"):
        hh = _HASH[alg[2:]]()
        sig = private_key.sign(data, padding.PSS(padding.MGF1(hh), hh.digest_size), hh)
    elif alg.startswith("ES"):
        size = (private_key.curve.key_size + 7) // 8
        r, s = decode_dss_signature(private_key.sign(data, ec.ECDSA(_HASH[alg[2:]]())))
        sig = r.to_bytes(size, "big") + s.to_bytes(size, "big")
    elif alg in ("EdDSA", "Ed25519"):
        sig = private_key.sign(data)
    else:
        raise JoseError(f"cannot sign with {alg!r}")
    return f"{si}.{b64e(sig)}"


def check_times(payload: dict, now: float | None = None, leeway_s: int = 60, require_exp: bool = True) -> None:
    """exp, nbf and iat, with a minute of clock skew either way."""
    now = time.time() if now is None else now
    for k in ("exp", "nbf", "iat"):
        if k in payload and not (isinstance(payload[k], (int, float)) and math.isfinite(payload[k])):
            raise JoseError(f"{k} is not a number")     # NaN or Infinity (json.loads takes both) never expire
    if "exp" in payload:
        if now > payload["exp"] + leeway_s:
            raise JoseError("the token has expired")
    elif require_exp:
        raise JoseError("the token has no expiry")
    if "nbf" in payload and now + leeway_s < payload["nbf"]:
        raise JoseError("the token is not valid yet")
    if "iat" in payload and now + leeway_s < payload["iat"]:
        raise JoseError("the token was issued in the future")


class JwksCache:
    """Public keys fetched from a jwks_uri, kept an hour, fetched again (at most once a minute)
    when a token names a key id the cache has not seen."""

    def __init__(self, fetch: Callable[[str], dict], ttl_s: int = 3600):
        self.fetch, self.ttl_s = fetch, ttl_s
        self._keys: dict[str, tuple[float, list[dict]]] = {}
        self._tried: dict[str, float] = {}

    def _load(self, uri: str, force: bool = False) -> list[dict]:
        hit = self._keys.get(uri)
        now = time.time()
        if hit and not force and now - hit[0] < self.ttl_s:
            return hit[1]
        if force and now - self._tried.get(uri, 0) < 60 and hit:
            return hit[1]
        self._tried[uri] = now
        doc = self.fetch(uri)
        keys = [k for k in (doc.get("keys") or []) if isinstance(k, dict)]
        self._keys[uri] = (now, keys)
        return keys

    def key_for(self, uri: str, header: dict) -> dict:
        kid = header.get("kid")
        for force in (False, True):
            keys = self._load(uri, force)
            match = [k for k in keys if (kid is None or k.get("kid") == kid) and k.get("use", "sig") == "sig"]
            if len(match) == 1 or (match and kid is not None):
                return match[0]
            if kid is None and len(match) > 1:
                raise JoseError("the token names no key id and the issuer has several keys")
        raise JoseError(f"the issuer has no key {kid!r}")
