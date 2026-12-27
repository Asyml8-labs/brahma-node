# SPDX-License-Identifier: LicenseRef-Brahma-Commercial
"""`brahma remote saml ...`: the IdPs of SAML 2.0 single sign-on (an enterprise method: brahma/ee).

The sign-in itself is served by the node's brahma-expertd (native/dataplane/src/auth/ee/saml.rs,
on the team listener, teamfront.rs); this module only writes its settings. A team that signs in
through Okta, Entra ID, Google Workspace, OneLogin or ADFS adds its IdP with
`brahma remote saml add`, and the sign-in page gets a "Continue with <IdP>" button. The metadata
and certificates are read by the same Rust code that checks them at sign-in (brahma._native).

Config, in BRAHMA_HOME/auth/config.json:

    "saml": {"idps": [{
        "id": "okta",                       # [a-z0-9_-], used in URLs and the button's method id
        "label": "Okta",                    # the button reads "Continue with Okta"
        "entity_id": "http://www.okta.com/exk...",
        "sso_url": "https://example.okta.com/app/.../sso/saml",   # its HTTP-Redirect endpoint
        "certs": ["-----BEGIN CERTIFICATE-----..."],              # pinned signing certs (two during a rotation)
        "name_id_attr": "",                 # optional: identify people by this attribute instead of NameID
        "email_attr": "", "name_attr": "",  # optional: attribute names; common ones are tried otherwise
        "auto_join": true                   # anyone this IdP signs in may join as a member
    }]}

Brahma's own side, which the IdP admin enters: entity ID `<public_url>/auth/saml/metadata`, ACS
`<public_url>/auth/saml/acs` (HTTP-POST). `brahma remote saml metadata` prints both as metadata.

Not supported: encrypted assertions, IdP-initiated sign-in, signed AuthnRequests and single
logout.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from .. import _native
from ..auth import config as auth_config

ID_RE = re.compile(r"[a-z0-9_-]{1,32}")
METADATA_MAX = 1 << 20                                 # one IdP's metadata; not a whole federation


def sp_entity_id(base: str) -> str:
    return base.rstrip("/") + "/auth/saml/metadata"


def acs_url(base: str) -> str:
    return base.rstrip("/") + "/auth/saml/acs"


def sp_metadata(base: str) -> bytes:
    return _native.ee_saml_sp_metadata(base).encode()


def idps(cfg: dict) -> list[dict]:
    s = cfg.get("saml")
    rows = s.get("idps") if isinstance(s, dict) else None
    return [i for i in rows if isinstance(i, dict)] if isinstance(rows, list) else []


def usable(idp: dict) -> bool:
    return bool(ID_RE.fullmatch(str(idp.get("id") or "")) and idp.get("entity_id")
                and str(idp.get("sso_url") or "").startswith("https://") and idp.get("certs"))


def parse_idp_metadata(raw: bytes, entity_id: str | None = None) -> dict:
    """entityID, HTTP-Redirect SSO location and signing certs from an IdP's metadata."""
    return json.loads(_native.ee_saml_idp_metadata(raw, entity_id))


# ---- brahma remote saml ... ----

def _err(msg: str) -> int:
    print(f"brahma remote saml: {msg}", file=sys.stderr)
    return 2


def _sp_lines(cfg: dict) -> list[str]:
    base = cfg.get("public_url")
    if not base:
        return ["Set the node's public URL first; Brahma's entity ID and ACS are built from it."]
    return [f"Give the IdP:  entity ID (audience)  {sp_entity_id(base)}",
            f"               ACS URL (HTTP-POST)   {acs_url(base)}",
            f"               or the metadata at    {sp_entity_id(base)}"]


def cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="brahma remote saml", description="SAML single sign-on (enterprise)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="add or replace an IdP")
    add.add_argument("--id", required=True, help="short name: a-z, 0-9, _ and -")
    add.add_argument("--label", required=True, help='what the button says after "Continue with"')
    src = add.add_mutually_exclusive_group(required=True)
    src.add_argument("--metadata-url", help="the IdP's metadata URL (https)")
    src.add_argument("--metadata-file", help="the IdP's metadata XML file")
    src.add_argument("--sso-url", help="the IdP's HTTP-Redirect SSO URL (with --entity-id and --cert-file)")
    add.add_argument("--entity-id", help="the IdP's entity ID (also picks one IdP out of federation metadata)")
    add.add_argument("--cert-file", help="PEM file with the IdP's signing certificate(s)")
    add.add_argument("--auto-join", action=argparse.BooleanOptionalAction, default=True,
                     help="let anyone this IdP signs in join as a member (default: yes)")
    add.add_argument("--email-attr", default="")
    add.add_argument("--name-attr", default="")
    add.add_argument("--name-id-attr", default="", help="identify people by this attribute instead of the NameID")
    sub.add_parser("list", help="list the IdPs")
    rm = sub.add_parser("remove", help="remove an IdP")
    rm.add_argument("--id", required=True)
    sub.add_parser("metadata", help="print Brahma's SP metadata for the IdP admin")
    a = ap.parse_args(argv)

    try:
        cfg = auth_config.load()
    except auth_config.ConfigError as e:
        return _err(str(e))

    if a.cmd == "metadata":
        if not cfg.get("public_url"):
            return _err("the node has no public URL yet, so it has no entity ID")
        sys.stdout.write(sp_metadata(cfg["public_url"]).decode())
        return 0

    if a.cmd == "list":
        rows = idps(cfg)
        if not rows:
            print("No SAML IdPs are set up. Add one with: "
                  "brahma remote saml add --id ... --label ... --metadata-url ...")
            return 0
        for i in rows:
            try:
                exp = ", ".join(_native.ee_cert_expiry([str(c) for c in i.get("certs") or []]))
            except ValueError:
                exp = "unreadable"
            print(f"{i.get('id')}  {i.get('label')}  {'' if usable(i) else '(incomplete)  '}"
                  f"auto-join: {'yes' if i.get('auto_join') else 'no'}")
            print(f"    entity ID {i.get('entity_id')}\n    SSO       {i.get('sso_url')}\n"
                  f"    certs expire {exp or 'none'}")
        print("\n".join(_sp_lines(cfg)))
        return 0

    if a.cmd == "remove":
        rows = idps(cfg)
        left = [i for i in rows if i.get("id") != a.id]
        if len(left) == len(rows):
            return _err(f"no IdP called {a.id!r}")
        if left:
            cfg["saml"] = {**cfg.get("saml", {}), "idps": left}
        else:
            cfg.pop("saml", None)
        auth_config.save(cfg)
        print(f"Removed {a.id}. Restart the node for sign-in to pick this up.")
        return 0

    # add
    if not ID_RE.fullmatch(a.id):
        return _err("--id may hold only a-z, 0-9, _ and - (at most 32)")
    try:
        if a.metadata_url or a.metadata_file:
            if a.metadata_url:
                if not a.metadata_url.startswith("https://"):
                    return _err("the metadata URL must be https://")
                raw = _native.ee_saml_fetch_metadata(a.metadata_url)
            else:
                with open(a.metadata_file, "rb") as f:
                    raw = f.read(METADATA_MAX + 1)
            md = parse_idp_metadata(raw, a.entity_id)
        else:
            if not (a.entity_id and a.cert_file):
                return _err("--sso-url needs --entity-id and --cert-file as well")
            if not a.sso_url.startswith("https://"):
                return _err("the SSO URL must be https://")
            with open(a.cert_file) as f:
                certs = _native.ee_certs_from_pem(f.read())
            md = {"entity_id": a.entity_id, "sso_url": a.sso_url, "certs": certs, "wants_signed_requests": False}
    except (OSError, ValueError) as e:
        return _err(str(e))
    if not md["sso_url"].startswith("https://"):
        return _err(f"the IdP's SSO URL is not https: {md['sso_url']}")

    entry = {"id": a.id, "label": a.label, "entity_id": md["entity_id"], "sso_url": md["sso_url"], "certs": md["certs"],
             "auto_join": a.auto_join}
    for k in ("name_id_attr", "email_attr", "name_attr"):
        if getattr(a, k):
            entry[k] = getattr(a, k)
    rows = [i for i in idps(cfg) if i.get("id") != a.id] + [entry]
    cfg["saml"] = {**(cfg.get("saml") if isinstance(cfg.get("saml"), dict) else {}), "idps": rows}
    auth_config.save(cfg)
    print(f"Added {a.id} ({md['entity_id']}), {len(md['certs'])} signing certificate(s). "
          f"Auto-join: {'yes' if a.auto_join else 'no'}.")
    if md.get("wants_signed_requests"):
        print("Note: this IdP asks for signed AuthnRequests. Brahma sends them unsigned; turn that requirement off "
              "for this app at the IdP, or sign-in will be refused there.")
    print("\n".join(_sp_lines(cfg)))
    print("Restart the node for sign-in to pick this up.")
    return 0
