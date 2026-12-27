# SPDX-License-Identifier: AGPL-3.0-only
"""`brahma remote ...` (serve the node to a team) and `brahma license ...` (docs/sign-in.md)."""
from __future__ import annotations

import argparse
import getpass
import sys
import time

from . import config
from .store import FileStore, StoreError

RESTART = "Restart the node to apply it: brahma stop && brahma start"


def _secret(path: str | None, what: str) -> str:
    if path:
        with open(path) as f:
            return f.read().strip()
    if not sys.stdin.isatty():
        return sys.stdin.readline().strip()
    return getpass.getpass(f"{what}: ").strip()


def remote(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="brahma remote", description="Serve this node's chat to a team over HTTPS.")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="what is set up")
    p = sub.add_parser("enable", help="serve the chat at a public address")
    p.add_argument("--public-url", required=True, help="https://brahma.example.com (what people open)")
    p.add_argument("--listen", default="0.0.0.0:8443", help="address:port for the HTTPS listener (default 0.0.0.0:8443)")
    p.add_argument("--tls-cert", help="certificate chain (PEM)")
    p.add_argument("--tls-key", help="private key (PEM)")
    p.add_argument("--behind-proxy", action="store_true", help="TLS ends at a reverse proxy; listen on 127.0.0.1")
    p.add_argument("--name", help="the name people see on the sign-in page")
    sub.add_parser("disable", help="stop serving the chat beyond this machine")
    p = sub.add_parser("invite", help="make a one-time invite link")
    p.add_argument("--role", default="member", choices=["member", "owner"])
    p.add_argument("--days", type=float, default=7)
    p.add_argument("--note", default="")
    sub.add_parser("users", help="list accounts")
    p = sub.add_parser("role", help="make an account an owner or a member")
    p.add_argument("user")
    p.add_argument("role", choices=["owner", "member"])
    p = sub.add_parser("remove", help="remove an account")
    p.add_argument("user")
    p = sub.add_parser("token", help="service tokens: let another server call POST /api/chat")
    p.add_argument("action", choices=["create", "list", "revoke"])
    p.add_argument("name", nargs="?", help="create: what uses it (help-bot); revoke: its name or id")
    p.add_argument("--days", type=float, default=365, help="create: how long it lasts (default 365)")
    for prov in ("google", "microsoft"):
        p = sub.add_parser(prov, help=f"set up {prov.title()} sign-in")
        p.add_argument("--client-id")
        p.add_argument("--client-secret-file", help="read the client secret from this file (else you are asked)")
        p.add_argument("--off", action="store_true", help=f"turn {prov.title()} sign-in off")
        if prov == "google":
            p.add_argument("--domain", action="append", default=None,
                           help="Google Workspace domain whose people may join as members without an invite")
        else:
            p.add_argument("--tenant", default=None, help="organizations (default), common, or a tenant id")
            p.add_argument("--allow-tenant", action="append", default=None,
                           help="tenant id whose people may join as members without an invite")
    for feat in ("saml", "vc"):
        sub.add_parser(feat, help=f"{'SAML single sign-on' if feat == 'saml' else 'Verifiable Credentials'} "
                                  "(enterprise; needs a commercial license)", add_help=False)
    if argv and argv[0] in ("saml", "vc"):
        return _enterprise(argv[0], argv[1:])
    a = ap.parse_args(argv)
    cfg = config.load()
    store = FileStore()
    try:
        if a.cmd in (None, "status"):
            return _status(cfg, store)
        if a.cmd == "enable":
            url = config.check_public_url(a.public_url)
            if url.startswith("https://") and not a.behind_proxy and not (a.tls_cert and a.tls_key):
                sys.exit("HTTPS needs --tls-cert and --tls-key, or --behind-proxy when a reverse proxy holds the certificate")
            if a.tls_cert:
                from .. import _native
                try:                                       # fail now, not when the node starts
                    _native.auth_tls_check(a.tls_cert, a.tls_key or a.tls_cert)
                except ValueError as e:
                    sys.exit(f"The certificate cannot be served: {e}")
            listen = "127.0.0.1:8443" if a.behind_proxy and a.listen == "0.0.0.0:8443" else a.listen
            config.update(public_url=url, listen=listen, tls_cert=a.tls_cert, tls_key=a.tls_key,
                          behind_proxy=True if a.behind_proxy else None, name=a.name)
            print(f"The chat will be served at {url} (listening on {listen}). Everyone there must sign in.")
            if not store.users():
                print("Next, make the first owner's invite: brahma remote invite --role owner")
            print(RESTART)
        elif a.cmd == "disable":
            config.update(listen=None)
            print(f"The node will answer only on this machine. {RESTART}")
        elif a.cmd == "invite":
            if not cfg.get("public_url"):
                sys.exit("Serve the node first: brahma remote enable --public-url https://…")
            token = store.create_invite(a.role, "local", a.days, a.note)
            print(f"Invite ({a.role}, valid {a.days:g} days, works once):\n  {cfg['public_url']}/auth/invite/{token}")
        elif a.cmd == "users":
            for u in store.users():
                seen = time.strftime("%Y-%m-%d %H:%M", time.localtime(u["last_seen"])) if u["last_seen"] else "never"
                print(f"{u['id']}  {u['role']:<6}  {u['name'] or '-':<24} {u['email'] or '-':<28} "
                      f"{','.join(u['methods']) or 'no sign-in':<20} last seen {seen}")
        elif a.cmd == "role":
            store.set_role(a.user, a.role)
            print(f"{a.user} is now {'an owner' if a.role == 'owner' else 'a member'}.")
        elif a.cmd == "remove":
            store.remove_user(a.user)
            print(f"Removed {a.user}; its sessions ended.")
        elif a.cmd == "token":
            return _token(a, cfg, store)
        elif a.cmd in ("google", "microsoft"):
            if a.off:
                config.update(**{a.cmd: None})
                print(f"{a.cmd.title()} sign-in is off. {RESTART}")
                return 0
            sec = dict(cfg.get(a.cmd) or {})
            if a.client_id:
                sec["client_id"] = a.client_id
            if not sec.get("client_id"):
                sys.exit("--client-id is needed")
            if a.client_secret_file or not sec.get("client_secret"):
                sec["client_secret"] = _secret(a.client_secret_file, f"{a.cmd.title()} client secret")
            if a.cmd == "google" and a.domain is not None:
                sec["domains"] = sorted({d.lower().strip() for d in a.domain if d.strip()})
            if a.cmd == "microsoft":
                if a.tenant:
                    sec["tenant"] = a.tenant
                if a.allow_tenant is not None:
                    sec["tenants"] = sorted({t.lower().strip() for t in a.allow_tenant if t.strip()})
            config.update(**{a.cmd: sec})
            redirect = f"{cfg.get('public_url', 'https://<public url>')}/auth/{a.cmd}/callback"
            print(f"{a.cmd.title()} sign-in is set up. The redirect URI to register is {redirect}\n{RESTART}")
    except (StoreError, config.ConfigError) as e:
        sys.exit(str(e))
    return 0


def _token(a, cfg: dict, store) -> int:
    if a.action == "list":
        toks = store.service_tokens()

        def day(x):
            return time.strftime("%Y-%m-%d", time.localtime(x)) if x else "never"
        for t in toks:
            print(f"{t['id']}  {t['name']:<24} {t['scope']:<5} expires {day(t['expires'])}  last used {day(t['last_used'])}")
        if not toks:
            print("No service tokens. Make one: brahma remote token create help-bot")
        return 0
    if not a.name:
        sys.exit(f"brahma remote token {a.action} needs a name")
    if a.action == "revoke":
        store.revoke_service_token(a.name)
        print(f"Revoked {a.name}; the next request with it is refused.")
        return 0
    if not cfg.get("public_url"):
        sys.exit("Serve the node first: brahma remote enable --public-url https://…")
    token, rec = store.create_service_token(a.name, "local", a.days)
    print(f"Service token {rec['name']!r} ({rec['id']}, valid {a.days:g} days). It may call only POST "
          f"{cfg['public_url']}/api/chat, as a member would.\nIt is shown once; keep it in the caller's secrets:\n  {token}")
    return 0


def _status(cfg: dict, store) -> int:
    from .. import licensing
    if config.enabled(cfg):
        how = "behind a reverse proxy" if cfg.get("behind_proxy") else "with its own TLS certificate"
        print(f"Served to a team at {cfg['public_url']} (listening on {cfg['listen']}, {how}).")
    else:
        print("Not served beyond this machine. Set it up with: brahma remote enable --public-url https://…")
    users = store.users()
    owners = sum(1 for u in users if u["role"] == "owner")
    print(f"Accounts: {len(users)} ({owners} owner{'s' if owners != 1 else ''}), open invites: {len(store.invites())}")
    for prov in ("google", "microsoft"):
        sec = cfg.get(prov) or {}
        print(f"{prov.title():<10} {'set up' if sec.get('client_id') and sec.get('client_secret') else 'not set up'}")
    print(f"{'Passkeys':<10} on (bound to {cfg.get('public_url') or 'the public URL'})")
    lic = licensing.status()
    for feat, label in (("saml", "SAML"), ("vc", "Wallets")):
        state = "set up" if cfg.get(feat) else "not set up"
        if not licensing.has(feat):
            state += ", needs a commercial license"
        print(f"{label:<10} {state}")
    if lic["problem"]:
        print(f"License: {lic['problem']}")
    return 0


def _enterprise(feature: str, argv: list[str]) -> int:
    from .. import licensing
    if not licensing.has(feature):
        why = licensing.problem() or ("the installed license does not include it" if licensing.current() else
                                      "no commercial license is installed")
        sys.exit(f"{'SAML single sign-on' if feature == 'saml' else 'Wallet sign-in'} is an enterprise feature: {why}. "
                 "See COMMERCIAL-LICENSE.md, then: brahma license install <file>")
    import importlib
    mod = importlib.import_module(f"brahma.ee.{feature}")
    rc = mod.cli(argv)
    print(RESTART)
    return rc or 0


def license_cmd(argv: list[str]) -> int:
    from .. import licensing
    ap = argparse.ArgumentParser(prog="brahma license", description="The commercial license for enterprise features.")
    ap.add_argument("action", nargs="?", default="status", choices=["status", "install", "remove"])
    ap.add_argument("file", nargs="?")
    a = ap.parse_args(argv)
    if a.action == "install":
        if not a.file:
            sys.exit("brahma license install FILE")
        with open(a.file) as f:
            try:
                c = licensing.install(f.read())
            except licensing.LicenseError as e:
                sys.exit(str(e))
        print(f"Installed: {c.get('sub')}, features {', '.join(c['features'])}, until "
              f"{time.strftime('%Y-%m-%d', time.localtime(c['exp']))}. {RESTART}")
    elif a.action == "remove":
        import os
        try:
            os.remove(licensing.path())
            print(f"Removed the license. {RESTART}")
        except FileNotFoundError:
            print("No license is installed.")
    else:
        s = licensing.status()
        if s["licensed"]:
            print(f"Licensed to {s['customer']}: {', '.join(s['features'])}, until "
                  f"{time.strftime('%Y-%m-%d', time.localtime(s['expires']))}" + (f", {s['seats']} seats" if s["seats"] else ""))
        else:
            print("No commercial license is in force." + (f" {s['problem']}" if s["problem"] else ""))
            if not s["authority"]:
                print("This build carries no license authority key, so it cannot accept one.")
    return 0
