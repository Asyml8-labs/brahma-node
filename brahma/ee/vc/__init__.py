# SPDX-License-Identifier: LicenseRef-Brahma-Commercial
"""`brahma remote vc ...`: the trusted issuers of Verifiable Credentials sign-in (an enterprise
method: brahma/ee). A person signs in by presenting a credential from a wallet.

The sign-in itself is served by the node's brahma-expertd (native/dataplane/src/auth/ee/vc/, on
the team listener, teamfront.rs); this module only writes its settings, and checks an issuer
entry with the same Rust code that reads it at sign-in (brahma._native).

The node is a verifier. It asks with OpenID for Verifiable Presentations 1.0 (openid4vp.rs), and
trusts a credential only when an issuer listed in the config signed it, it is still valid
and not revoked, and the person presenting it proves they hold it. An organisation that already
issues employee or membership credentials can let those people in without accounts at Google
or Microsoft, and without the node learning more than the claims it asks for.

Standards followed:
    OpenID for Verifiable Presentations 1.0 (final): DCQL, response_type vp_token,
        response_mode direct_post, request_uri (GET or POST), client identifier prefixes
        x509_san_dns and redirect_uri
    SD-JWT (RFC 9901) and SD-JWT VC (draft-ietf-oauth-sd-jwt-vc): format dc+sd-jwt   sdjwt.rs
    W3C VC Data Model 1.1 and 2.0, VC-JWT and VC-JOSE-COSE: format jwt_vc_json          w3c.rs
    W3C VC Data Integrity 1.0 (format ldp_vc): configurable, but this build refuses every
        ldp_vc proof until JSON-LD expansion and RDFC-1.0 are ported (vc/ldp.rs)
    did:key, did:jwk, did:web                                                           dids.rs
    IETF Token Status List (draft-ietf-oauth-status-list-21), W3C Bitstring Status List  status.rs

Not supported: ISO mdoc (mso_mdoc), encrypted responses (direct_post.jwt), Presentation
Exchange (presentation_definition), the Digital Credentials API (dc_api), same-device
redirects after the response, ecdsa-sd-2023 / bbs-2023 selective-disclosure suites, P-384
Data Integrity proofs, and DID methods other than key, jwk and web.

Config, cfg["vc"] in BRAHMA_HOME/auth/config.json (`brahma remote vc ...` writes it):

    "vc": {
      "issuers": [{
        "id": "https://issuer.example.com",     # the credential's iss, or the issuer DID
        "label": "Example Corp employee badge",
        "formats": ["dc+sd-jwt"],               # any of dc+sd-jwt, jwt_vc_json, ldp_vc
        "types": ["https://issuer.example.com/employee"],   # vct values, or W3C types
        "subject": "sub",                       # claim path of the stable subject ("a.b.c")
        "name_claim": "name", "email_claim": "email",       # optional claim paths
        "keys": [{"kty": "EC", ...}],           # optional: pin the issuer's JWKs
        "x5c_roots": ["-----BEGIN CERTIFICATE-----..."],    # optional: or trust an X.509 root
        "auto_join": false                      # true: holders may join as members uninvited
      }],
      "request_claims": ["given_name"],         # optional: more claim paths to ask for
      "contexts": {"https://issuer.example.com/ctx/v1": {"@context": {...}}},  # pinned JSON-LD
                                                # contexts for ldp_vc (never fetched)
      "client_id_prefix": "auto",               # or "x509_san_dns" / "redirect_uri"
      "wallet_scheme": "openid4vp://"           # optional: another wallet invocation scheme
    }

`subject` defaults to "sub" for dc+sd-jwt and "credentialSubject.id" for the W3C formats. For
W3C credentials `types` are compared with the credential's `type` array as written, and sent as
DCQL type_values as given (use full IRIs if a wallet wants them expanded). Without keys or
x5c_roots, an https issuer's keys come from its /.well-known/jwt-vc-issuer metadata and a DID
issuer's from its DID. The identity is "vc:<issuer id>:<subject>", so the same person signs in
to the same account each time; the email a credential carries is never treated as verified.
"""
from __future__ import annotations

import argparse
import json
import sys

from brahma import _native

FORMATS = ("dc+sd-jwt", "jwt_vc_json", "ldp_vc")


# -- brahma remote vc ... --------------------------------------------------------------------

def _read_jwks(path: str) -> list[dict]:
    with open(path) as f:
        doc = json.load(f)
    keys = doc.get("keys") if isinstance(doc, dict) and "keys" in doc else [doc]
    out = []
    for k in keys:
        if not isinstance(k, dict):
            raise ValueError(f"{path} is not a JWK or a JWK set")
        if "d" in k:
            raise ValueError(f"{path} holds a private key; give the issuer's public key")
        out.append(k)
    return out


def _read_pem(path: str) -> str:
    with open(path) as f:
        text = f.read()
    _native.auth_pem_certs(text)
    return text


def cli(argv: list[str] | None = None) -> int:
    from brahma.auth import config
    p = argparse.ArgumentParser(prog="brahma remote vc", description="Trusted issuers for wallet sign-in.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trust", help="trust an issuer (replaces an entry with the same id)")
    t.add_argument("--id", required=True, help="the issuer's iss URL or DID")
    t.add_argument("--label", default="")
    t.add_argument("--format", action="append", choices=FORMATS, required=True, dest="formats")
    t.add_argument("--type", action="append", default=[], dest="types", help="vct value or W3C type (repeatable)")
    t.add_argument("--subject", default="", help="claim path of the stable subject (default sub / credentialSubject.id)")
    t.add_argument("--name-claim", default="")
    t.add_argument("--email-claim", default="")
    t.add_argument("--jwk-file", action="append", default=[], help="the issuer's public JWK or JWKS (repeatable)")
    t.add_argument("--x5c-root", action="append", default=[], help="a PEM root certificate (repeatable)")
    t.add_argument("--auto-join", action="store_true", help="holders may join as members without an invite")
    sub.add_parser("list", help="show trusted issuers")
    u = sub.add_parser("untrust", help="stop trusting an issuer")
    u.add_argument("--id", required=True)
    c = sub.add_parser("context", help="pin a JSON-LD context that ldp_vc credentials use (never fetched)")
    c.add_argument("--url", required=True)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--file", help="a local copy of the context document")
    g.add_argument("--remove", action="store_true")
    a = p.parse_args(argv)

    try:
        cfg = config.load()
    except config.ConfigError as e:
        print(e, file=sys.stderr)
        return 1
    vc = cfg.setdefault("vc", {})
    issuers = vc.setdefault("issuers", [])
    if a.cmd == "list":
        if not issuers:
            print("No trusted issuers. Add one with: brahma remote vc trust --id ... --format ...")
        for i in issuers:
            keys = (f"{len(i.get('keys') or [])} pinned key(s)" if i.get("keys") else
                    f"{len(i.get('x5c_roots') or [])} x5c root(s)" if i.get("x5c_roots") else
                    "keys from its DID" if i["id"].startswith("did:") else "keys from its metadata")
            print(f"{i['id']}\n  {i.get('label') or ''}\n  formats {', '.join(i.get('formats') or FORMATS)}; "
                  f"types {', '.join(i.get('types') or []) or 'any'}; subject {i.get('subject') or 'default'}; "
                  f"{keys}; {'auto-join' if i.get('auto_join') else 'invite only'}")
        return 0
    if a.cmd == "context":
        pinned = vc.setdefault("contexts", {})
        if a.remove:
            if pinned.pop(a.url, None) is None:
                print(f"{a.url} is not pinned", file=sys.stderr)
                return 1
        else:
            try:
                with open(a.file) as f:
                    doc = json.load(f)
            except (OSError, ValueError) as e:
                print(f"Not saved: {e}", file=sys.stderr)
                return 1
            if not isinstance(doc, dict) or "@context" not in doc:
                print(f"Not saved: {a.file} is not a JSON-LD context document", file=sys.stderr)
                return 1
            pinned[a.url] = doc
        config.save(cfg)
        print(f"{'Unpinned' if a.remove else 'Pinned'} {a.url}")
        return 0
    if a.cmd == "untrust":
        kept = [i for i in issuers if i.get("id") != a.id]
        if len(kept) == len(issuers):
            print(f"{a.id} is not a trusted issuer", file=sys.stderr)
            return 1
        vc["issuers"] = kept
        config.save(cfg)
        print(f"No longer trusting {a.id}")
        return 0
    entry = {"id": a.id, "label": a.label or a.id, "formats": list(dict.fromkeys(a.formats)), "types": a.types,
             "subject": a.subject, "name_claim": a.name_claim, "email_claim": a.email_claim,
             "auto_join": a.auto_join}
    try:
        keys = [k for f in a.jwk_file for k in _read_jwks(f)]
        roots = [_read_pem(f) for f in a.x5c_root]
        if keys:
            entry["keys"] = keys
        if roots:
            entry["x5c_roots"] = roots
        _native.ee_vc_check_issuer(json.dumps(entry))
    except (OSError, ValueError) as e:
        print(f"Not saved: {e}", file=sys.stderr)
        return 1
    entry = {k: v for k, v in entry.items() if v not in ("", [], None) or k == "auto_join"}
    vc["issuers"] = [i for i in issuers if i.get("id") != a.id] + [entry]
    config.save(cfg)
    print(f"Trusting {a.id} for {', '.join(entry['formats'])}")
    return 0
