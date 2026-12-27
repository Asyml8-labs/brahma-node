# SPDX-License-Identifier: AGPL-3.0-only
"""The 127.0.0.1 dashboard's launch key: proof that a request comes from the machine's owner and
not from any other process or user that can reach the port.

The dashboard listens on loopback, so before this anything on the machine (another user's
process, a sandboxed app, a container sharing the network namespace) could call it: mint an
owner invite, run a connector tool, read the saved chats. Now each launch makes a random secret
and writes it to BRAHMA_HOME/run/dashboard-<port>.json (0600, in a 0700 directory), and every
request needs one of:

  - the header X-Brahma-Local: <secret>  (the owner's CLI: brahma status, brahma open), or
  - the cookie brahma_local_<port>        (a browser), whose value is derived from the secret.

The dashboard's front, brahma-expertd (native/dataplane/src/dashfront.rs, auth/local.rs), makes the
secret, publishes the file, checks every request and redeems the one-time links. This module is what
the CLI and the node need of it: reading the record, minting the links, and keeping the key across
a self-restart.

A browser gets the cookie from a one-time URL, /auth/local?code=..., that `brahma open` opens
(and `brahma run` prints in a terminal). The code is an HMAC of the secret over a time and a
nonce: it is good once, for two minutes (fifteen for the one `brahma run` prints), so the URL left in a browser's history or a
terminal's scrollback opens nothing later. The cookie is HttpOnly and SameSite=Strict.

What this does not stop: a process running as the owner can read the file, as it can read
everything else the owner has. Cookies are scoped to a host, not a port, so another server
on 127.0.0.1 that the owner's browser visits would be sent the cookie: the cookie holds a value
derived from the secret, never the secret, and it is good only until this dashboard restarts.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time

from . import config

HEADER = "X-Brahma-Local"
CODE_TTL_S = 120.0                      # a one-time code from `brahma open` works for this long
RUN_CODE_TTL_S = 900.0                  # the one `brahma run` prints (a model can take minutes to load)
MAX_CODE_TTL_S = 900.0                  # no code, however minted, is good for longer
ENV_SECRET = "BRAHMA_LOCAL_SECRET"      # passed across models_api.reexec so open pages keep working


def run_dir(home: str | None = None) -> str:
    return os.path.join(home or config.home(), "run")


def path(port: int, home: str | None = None) -> str:
    return os.path.join(run_dir(home), f"dashboard-{int(port)}.json")


def _derive(secret: str, purpose: str) -> str:
    return hmac.new(secret.encode(), purpose.encode(), hashlib.sha256).hexdigest()


def read(port: int, home: str | None = None) -> dict | None:
    """The running dashboard's launch record {port, pid, secret}, or None (not running here, or a
    file another user could have written)."""
    p = path(port, home)
    try:
        st = os.stat(p)
        if hasattr(os, "getuid") and (st.st_uid != os.getuid() or st.st_mode & 0o077):
            return None
        with open(p) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) and isinstance(d.get("secret"), str) and d["secret"] else None


def headers(port: int, home: str | None = None) -> dict:
    """The header the CLI sends to its own node's dashboard ({} when the node is not running)."""
    d = read(port, home)
    return {HEADER: d["secret"]} if d else {}


def mint_code(secret: str, ttl_s: float = CODE_TTL_S, now: float | None = None) -> str:
    """A one-time code for /auth/local: '<expiry, unix ms>.<nonce>.<mac>'."""
    exp = int(((time.time() if now is None else now) + min(ttl_s, MAX_CODE_TTL_S)) * 1000)
    nonce = secrets.token_hex(8)
    return f"{exp}.{nonce}.{_derive(secret, f'open|{exp}|{nonce}')[:32]}"


def open_url(port: int, secret: str, page: str = "chat", ttl_s: float = CODE_TTL_S) -> str:
    from urllib.parse import quote
    page = "/" + (page or "").lstrip("/")
    return (f"http://127.0.0.1:{int(port)}/auth/local?code={mint_code(secret, ttl_s)}"
            f"&next={quote(page, safe='/')}")


def inherited() -> str | None:
    """The launch secret the previous process handed over across a self-restart (LocalKey.hand_over),
    once: it is not passed on to this process's children."""
    secret = os.environ.pop(ENV_SECRET, None)
    return secret if secret and len(secret) >= 32 else None


class LocalKey:
    """One dashboard launch's key, as the dashboard front (brahma-expertd, dashfront.rs) made it: the
    front publishes it, checks it on every request and withdraws it on stop; this process prints
    one-time links from it and hands it over across a self-restart."""

    def __init__(self, port: int, secret: str):
        self.port, self.secret = int(port), secret

    def hand_over(self) -> None:
        """Before this process replaces itself (models_api.reexec): the next one keeps the key."""
        os.environ[ENV_SECRET] = self.secret
