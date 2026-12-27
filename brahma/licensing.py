# SPDX-License-Identifier: AGPL-3.0-only
"""Commercial licenses: the file that turns on Brahma's enterprise features (brahma/ee).

A license is a compact JWS signed with Ed25519 by the Brahma license authority, kept at
BRAHMA_HOME/license.jws (install it with `brahma license install <file>`):

    {"iss": "brahma-license", "lic": "<license id>", "sub": "<customer>",
     "features": ["saml", "vc"], "seats": 50, "nbf": <unix time>, "exp": <unix time>}

The authority's public keys are in AUTHORITY_KEYS below, plus any the enterprise build wrote into
brahma/edition.py. A build with none (the community edition as published, before the maintainers
add theirs) has no way to accept a license, and says so. scripts/license_tool.py makes the
authority key and signs licenses.

Evaluation keys (scripts/issue_eval_key.py) are the same kind of file for a time-limited trial
of the enterprise build. Their header names the signing key (`kid`, its RFC 7638 thumbprint) and
their claims are

    {"iss": "brahma-license", "kind": "evaluation", "lic": "<key id>", "org": "<organization>",
     "product": "brahma-enterprise", "features": ["saml", "vc"], "seats": 5,
     "iat": <issued>, "nbf": <issued>, "exp": <expires>}

30 days by default (EVAL_DAYS). Only the enterprise build accepts one. An expired key, a bad
signature, a signing key this build does not know or another product leaves the enterprise
features off, with a message saying how to buy a license or switch to the community build; the
core node runs the same either way.

This file has the license of the rest of the core; the code it unlocks (brahma/ee) has its own.
See brahma/ee/LICENSE.md and COMMERCIAL-LICENSE.md.
"""
from __future__ import annotations

import os
import threading
import time

from . import edition
from .auth import jose
from .privatefile import brahma_home

ISSUER = "brahma-license"
FEATURES = ("saml", "vc")
# The license authority's public keys (Ed25519 JWKs). Add the maintainers' key here; keep the
# private half offline. Several keys allow a rotation.
AUTHORITY_KEYS: tuple[dict, ...] = ()

EVAL_KIND = "evaluation"
EVAL_TYP = "brahma-eval-key"
EVAL_PRODUCT = "brahma-enterprise"
EVAL_DAYS = 30                  # evaluation licenses run 30 days
EVAL_MAX_DAYS = 365

_cache: dict = {"mtime": None, "path": None, "lic": None, "err": None}
_lock = threading.Lock()


class LicenseError(Exception):
    pass


def path() -> str:
    return os.path.join(brahma_home(), "license.jws")


def authority_keys() -> tuple[dict, ...]:
    """The authority keys this build trusts: AUTHORITY_KEYS and any the enterprise build added."""
    return tuple(AUTHORITY_KEYS) + tuple(edition.AUTHORITY_KEYS)


def what_now() -> str:
    """How to get enterprise features back: buy a license, or use the community build."""
    from .legal import COMMERCIAL_CONTACT
    return (f"Enterprise features stay off; the rest of Brahma runs as usual. To buy a license, write to "
            f"{COMMERCIAL_CONTACT}. Or install the community build, which needs no key.")


def _check_seats(claims: dict) -> None:
    """A seat count, where there is one, is a whole number of at least 1 (no count: no limit)."""
    seats = claims.get("seats")
    if "seats" in claims and (isinstance(seats, bool) or not isinstance(seats, int) or seats < 1):
        raise LicenseError(f"the license's seat count must be a whole number of at least 1, not {seats!r}")


def _verify_eval(token: str, header: dict, keys: tuple[dict, ...], now: float | None) -> dict:
    """An evaluation key's claims, or LicenseError saying what is wrong with it."""
    if not edition.enterprise():
        raise LicenseError("evaluation keys are for the Brahma enterprise build; this is the community build")
    known = {jose.thumbprint({"kty": "OKP", "crv": "Ed25519", "x": k["x"]}): k for k in keys
             if k.get("kty") == "OKP" and k.get("crv") == "Ed25519" and isinstance(k.get("x"), str)}
    kid = header.get("kid")
    k = known.get(kid) if isinstance(kid, str) else None
    if k is None:
        raise LicenseError("the evaluation key is signed by a key this build does not know")
    try:
        _, claims = jose.verify(token, k, ("EdDSA", "Ed25519"))
    except jose.JoseError as e:
        raise LicenseError(f"the evaluation key's signature does not verify ({e})") from None
    if claims.get("iss") != ISSUER or claims.get("kind") != EVAL_KIND:
        raise LicenseError("not an evaluation key")
    if claims.get("product") != EVAL_PRODUCT:
        raise LicenseError(f"the evaluation key is for {claims.get('product')!r}, not {EVAL_PRODUCT!r}")
    try:
        jose.check_times(claims, now=now, leeway_s=0)
    except jose.JoseError as e:
        raise LicenseError(f"the evaluation key has expired or is not valid yet ({e})") from None
    if not isinstance(claims.get("features"), list) or not isinstance(claims.get("org"), str):
        raise LicenseError("the evaluation key names no organization or features")
    if not claims["features"] or any(f not in FEATURES for f in claims["features"]):
        raise LicenseError(f"an evaluation key's features must be some of {', '.join(FEATURES)}")
    _check_seats(claims)
    claims.setdefault("sub", claims["org"])
    return claims


def verify(token: str, now: float | None = None) -> dict:
    """The license's claims if a known authority signed it and it is in date."""
    keys = authority_keys()
    if not keys:
        raise LicenseError("This build of Brahma has no license authority key, so it cannot accept a "
                           "commercial license. Enterprise builds carry one.")
    token = token.strip()
    try:
        header = jose.split(token)[0]
    except jose.JoseError as e:
        raise LicenseError(f"not a license file ({e})") from None
    if header.get("typ") == EVAL_TYP:
        return _verify_eval(token, header, keys, now)
    last: Exception | None = None
    for k in keys:
        try:
            _, claims = jose.verify(token, k, ("EdDSA", "Ed25519"))
            break
        except jose.JoseError as e:
            last = e
    else:
        raise LicenseError(f"the license is not signed by the Brahma license authority ({last})")
    if claims.get("iss") != ISSUER or claims.get("kind") == EVAL_KIND:
        raise LicenseError("the license has the wrong issuer")
    try:
        jose.check_times(claims, now=now, leeway_s=0)
    except jose.JoseError as e:
        raise LicenseError(f"the license is not in date: {e}") from None
    if not isinstance(claims.get("features"), list):
        raise LicenseError("the license lists no features")
    _check_seats(claims)
    return claims


def current() -> dict | None:
    """The installed license, checked again whenever the file changes, or None."""
    p = path()
    try:
        m = os.stat(p).st_mtime_ns
    except OSError:
        return None
    with _lock:
        if _cache["path"] != p or _cache["mtime"] != m or (_cache["lic"] and time.time() > _cache["lic"]["exp"]):
            try:
                with open(p) as f:
                    _cache.update(lic=verify(f.read()), err=None)
            except (OSError, LicenseError) as e:
                err = f"{str(e).rstrip('.')}. {what_now()}" if edition.enterprise() else str(e)
                _cache.update(lic=None, err=err)
            _cache.update(path=p, mtime=m)
        return _cache["lic"]


def problem() -> str | None:
    """Why the installed license is not in force (None when there is no file or it is fine)."""
    current()
    return _cache["err"] if _cache["path"] == path() else None


def has(feature: str) -> bool:
    lic = current()
    return bool(lic) and feature in lic["features"]


def status() -> dict:
    lic = current()
    return {"licensed": bool(lic), "features": sorted(lic["features"]) if lic else [],
            "customer": lic.get("sub") if lic else None, "expires": lic.get("exp") if lic else None,
            "seats": lic.get("seats") if lic else None, "problem": problem(),
            "kind": lic.get("kind", "commercial") if lic else None,
            "authority": bool(authority_keys())}


def for_sign_in() -> dict:
    """What the team listener's sign-in layer is told about this build (the `team` control op,
    native/dataplane/src/teamfront.rs): whether it is the enterprise build, and the authority keys
    it trusts. It reads BRAHMA_HOME/license.jws itself (auth/license.rs)."""
    return {"enterprise": edition.enterprise(), "authority_keys": list(authority_keys())}


def issue_eval(private_key, org: str, features: list[str], seats: int | None = None,
               days: int = EVAL_DAYS, now: float | None = None) -> str:
    """An evaluation key (compact JWS) signed with `private_key` (Ed25519). For the offline issuing
    tool (scripts/issue_eval_key.py) and tests; a node never holds the private key."""
    import secrets
    if not org.strip():
        raise LicenseError("an evaluation key names an organization")
    bad = [f for f in features if f not in FEATURES]
    if bad or not features:
        raise LicenseError(f"features must be some of {', '.join(FEATURES)}")
    if not 1 <= int(days) <= EVAL_MAX_DAYS:
        raise LicenseError(f"an evaluation runs 1 to {EVAL_MAX_DAYS} days")
    if seats is not None and int(seats) < 1:
        raise LicenseError("an evaluation key's seats must be at least 1 (leave seats out for no limit)")
    t = int(time.time() if now is None else now)
    claims = {"iss": ISSUER, "kind": EVAL_KIND, "lic": secrets.token_hex(8), "org": org.strip(),
              "product": EVAL_PRODUCT, "features": list(features), "iat": t, "nbf": t,
              "exp": t + int(days) * 86400}
    if seats is not None:
        claims["seats"] = int(seats)
    kid = jose.thumbprint(jose.key_to_jwk(private_key))
    return jose.sign(claims, private_key, "EdDSA", {"typ": EVAL_TYP, "kid": kid})


def install(token: str) -> dict:
    claims = verify(token)
    p = path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    from .privatefile import write_private
    write_private(p, token.strip() + "\n")
    return claims
