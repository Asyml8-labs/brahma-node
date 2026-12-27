# SPDX-License-Identifier: AGPL-3.0-only
"""Node certificates, and the signed directory and revocation list (docs/mybrahma-api.md).

A peer's certificate counts only when all of these hold (the API's five checks):
1. a CA key this build trusts signed it (the header's `kid` picks the key; several allow a rotation);
2. `typ` is mybrahma-node+jwt and `iss` is mybrahma-node-ca;
3. it is in date (jose.check_times, LEEWAY_S of leeway);
4. `sub` is the identity key the peer proved in the handshake, so a copied certificate is useless on
   another machine;
5. `sub` is not on the current revocation list.

The trusted CA keys are NODE_CA_KEYS below: the production node CA, made with
`scripts/node_ca_tool.py` on 16 Dec 2026 (its private half never leaves the mothership). BRAHMA_NODE_CA_JWKS (a JSON list of public
JWKs) adds keys for a staging mothership and for tests; it is read from the environment of the node's
own process, which anything able to set it could already change.
"""
from __future__ import annotations

import json
import logging
import os
import time

from ..auth import jose
from . import api

# The mothership node CA's public keys (Ed25519 JWKs).
NODE_CA_KEYS: tuple[dict, ...] = (
    {"kty": "OKP", "crv": "Ed25519", "x": "K_p62iBZfZk_A_u7DgocgajrApHEaKmgQ5PiwxK-hSQ",
     "kid": "nofk0xt2hrGVblnCiIsO8jXhpwHiaAhzZzMOqe4zi-k"},
)
ENV_KEYS = "BRAHMA_NODE_CA_JWKS"
LEEWAY_S = 300     # the mothership's signed-request skew: a node it accepts also accepts what it signs
MAX_CERT_CHARS = 2048
log = logging.getLogger("brahma.mybrahma")


class CertError(ValueError):
    pass


def ca_keys() -> list[dict]:
    keys = [dict(k) for k in NODE_CA_KEYS]
    raw = os.environ.get(ENV_KEYS, "").strip()
    if raw:
        try:
            extra = json.loads(raw)
        except ValueError:
            extra = []
        for k in (extra if isinstance(extra, list) else [extra]):
            # a malformed key would raise in jose.thumbprint for every certified peer: skip it instead
            if isinstance(k, dict) and k.get("kty") == "OKP" and isinstance(k.get("crv"), str) \
                    and isinstance(k.get("x"), str):
                keys.append(k)
            else:
                log.warning("mybrahma: a key in %s is not an Ed25519 JWK; skipped", ENV_KEYS)
    return [{k: v for k, v in key.items() if k != "d"} for key in keys]   # never keep a private part


def _verify(jws: str, typ: str) -> tuple[dict, dict]:
    keys = ca_keys()
    if not keys:
        raise CertError("this build trusts no Mybrahma CA key")
    if not isinstance(jws, str) or len(jws) > (1 << 22):
        raise CertError("not a signed document")
    try:
        header, _, _, _ = jose.split(jws)
    except jose.JoseError as e:
        raise CertError(str(e)) from None
    kid = header.get("kid")
    by_kid = [k for k in keys if kid and jose.thumbprint(k) == kid]
    last = None
    for k in by_kid or keys:
        try:
            header, claims = jose.verify(jws, k, ("EdDSA",))
            break
        except jose.JoseError as e:
            last = e
    else:
        raise CertError(f"not signed by the Mybrahma CA ({last})")
    if header.get("typ") != typ:
        raise CertError(f"wrong type {header.get('typ')!r}")
    if claims.get("iss") != api.CA_ISSUER:
        raise CertError("wrong issuer")
    return header, claims


def check_certificate(cert: str, key: str | None = None, revoked: set[str] | None = None,
                      now: float | None = None, check_time: bool = True) -> dict:
    """The certificate's claims if it passes the five checks (key None skips check 4)."""
    if not isinstance(cert, str) or len(cert) > MAX_CERT_CHARS:
        raise CertError("no certificate")
    _, claims = _verify(cert, api.TYP_CERT)
    if claims.get("tier") not in ("gold", "silver", "none") or not isinstance(claims.get("acct"), str):
        raise CertError("malformed certificate")
    if check_time:
        try:
            jose.check_times(claims, now=now, leeway_s=LEEWAY_S)
        except jose.JoseError as e:
            raise CertError(f"expired: {e}") from None
    if key is not None and claims.get("sub") != key:
        raise CertError("issued to another key")
    if revoked and claims.get("sub") in revoked:
        raise CertError("revoked")
    return claims


def status(cert: str | None, key: str | None, revoked: set[str] | None = None,
           now: float | None = None) -> tuple[str, dict | None]:
    """certified | expired | revoked | invalid | none, with the claims when they could be read."""
    if not cert:
        return "none", None
    try:
        return "certified", check_certificate(cert, key, revoked, now)
    except CertError as e:
        msg = str(e)
    try:
        claims = check_certificate(cert, key, None, now, check_time=False)
    except CertError:
        return "invalid", None
    if revoked and claims.get("sub") in revoked:
        return "revoked", claims
    return ("expired" if msg.startswith("expired") else "invalid"), claims


def check_list(doc: dict, typ: str, now: float | None = None) -> dict:
    """A directory or revocation list reply ({"jws": ...}): its verified, in-date payload."""
    jws = doc.get("jws") if isinstance(doc, dict) else None
    _, claims = _verify(jws, typ)
    try:
        jose.check_times(claims, now=now, leeway_s=LEEWAY_S)
    except jose.JoseError as e:
        raise CertError(f"out of date: {e}") from None
    return claims


def revoked_set(doc: dict | None, now: float | None = None) -> set[str] | None:
    """Revoked public keys from a stored list, or None when there is none in date (then only certificates
    are the check, as the API says)."""
    if not doc:
        return None
    try:
        claims = check_list(doc, api.TYP_REVOCATIONS, now)
    except CertError:
        return None
    return {str(r.get("sub")) for r in claims.get("revoked") or [] if isinstance(r, dict)}


def expires_in(claims: dict | None, now: float | None = None) -> float | None:
    if not claims or not isinstance(claims.get("exp"), (int, float)):
        return None
    return claims["exp"] - (now or time.time())
