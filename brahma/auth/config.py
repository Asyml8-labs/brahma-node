# SPDX-License-Identifier: AGPL-3.0-only
"""Settings for serving a node to a team: BRAHMA_HOME/auth/config.json (mode 0600; it holds
OAuth client secrets). `brahma remote ...` writes it; the node's brahma-expertd reads it when the
node starts (native/dataplane/src/auth/config.rs, teamfront.rs).

    {
      "public_url": "https://brahma.example.com",   # what people type; passkeys are bound to its host
      "listen": "0.0.0.0:8443",                     # the team listener (teamfront.rs)
      "tls_cert": "/path/fullchain.pem", "tls_key": "/path/privkey.pem",
      "behind_proxy": false,                        # true: plain HTTP on 127.0.0.1, TLS at a reverse proxy
      "session_days": 14, "idle_days": 7,
      "google": {"client_id": "...", "client_secret": "...", "domains": ["example.com"]},
      "microsoft": {"client_id": "...", "client_secret": "...", "tenant": "organizations",
                    "tenants": ["<tenant id>"]},
      "saml": {...},  "vc": {...}                   # enterprise methods (brahma/ee)
    }

`domains` (Google Workspace `hd`) and `tenants` (Microsoft `tid`) let people from those
organisations join as members without an invite. Without them, only invites add people.
"""
from __future__ import annotations

import json
import os
import threading
from urllib.parse import urlparse
from ..privatefile import brahma_home as home

_lock = threading.Lock()


class ConfigError(ValueError):
    pass


def auth_dir() -> str:
    return os.path.join(home(), "auth")


def path() -> str:
    return os.path.join(auth_dir(), "config.json")


def load() -> dict:
    try:
        with open(path()) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ConfigError(f"{path()} cannot be read: {e}") from None


def save(d: dict) -> None:
    with _lock:
        os.makedirs(auth_dir(), mode=0o700, exist_ok=True)
        from ..privatefile import write_private
        write_private(path(), json.dumps(d, indent=2))


def update(**changes) -> dict:
    d = load()
    for k, v in changes.items():
        if v is None:
            d.pop(k, None)
        else:
            d[k] = v
    save(d)
    return d


def check_public_url(url: str) -> str:
    """https://host[:port], or http on a *.localhost name for trying it out on one machine (the
    rule the team listener applies, auth/config.rs)."""
    from .. import _native
    try:
        return _native.auth_check_public_url(url or "")
    except ValueError as e:
        raise ConfigError(str(e)) from None


def secure(cfg: dict) -> bool:
    return urlparse(cfg.get("public_url", "")).scheme == "https"


def enabled(cfg: dict | None = None) -> bool:
    cfg = load() if cfg is None else cfg
    return bool(cfg.get("public_url") and cfg.get("listen"))
