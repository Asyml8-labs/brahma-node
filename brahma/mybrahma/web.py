# SPDX-License-Identifier: AGPL-3.0-only
"""The node's Mybrahma routes (served by brahma/dashboard.py on this machine only).

    GET  /activate                     the activation screen (a key, or a pairing link from another device):
                                       native/dataplane/src/pages/activate.html, behind page_redirect
    GET  /api/mybrahma                 this device: activated, certificate, devices, contribution
                                       (and refreshes the device list, at most once a minute)
    POST /api/mybrahma/activate        {key, name?, contribution?}
    POST /api/mybrahma/get-key         {email, name} emails a code; {email, code} then emails the key
    POST /api/mybrahma/pair            {link, name?, contribution?}
    POST /api/mybrahma/add-device      {sub?}  -> {link, token, expires_at, qr_svg}
    POST /api/mybrahma/remove          {target, mode: "unpair" | "evict"}
    POST /api/mybrahma/contribution    {on}
    POST /api/mybrahma/rename          {name}
    POST /api/mybrahma/reload          {}  -> {restarting}: the CLI replaced the LAN mesh key in config.json;
                                       the node restarts (under `brahma run`) when it runs on another key

The activation gate. In the Mybrahma app (the node runs as its sidecar, BRAHMA_SIDECAR=1, or config.json
has "activation_gate": true) the node's pages send an unactivated device to /activate. Activation is one
time: once activated or paired the screen never comes back, a lapsed certificate included; only an unpair
or evict notice brings it back. A node installed with install.sh has no gate and runs as before.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse

from .. import osplat
from . import agent as mb_agent

GATED = ("/chat", "/viz", "/graph", "/explore", "/network", "/operator", "/connectors", "/marketplace", "/settings")
MAX_BODY = 16384


def gate_on(cfg: dict | None = None) -> bool:
    if os.environ.get("BRAHMA_SIDECAR") == "1":
        return True
    if cfg is None:
        try:
            with open(os.path.join(osplat.home(), "config.json")) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            cfg = {}
    return bool(isinstance(cfg, dict) and cfg.get("activation_gate"))


def agent_for(node) -> mb_agent.Agent:
    a = getattr(node, "mybrahma", None)
    if a is not None:
        return a
    home = getattr(getattr(node, "cfg", None), "identity_home", None)
    return mb_agent.get(home or osplat.home())


def _reply(h, status: int, obj: dict) -> None:
    body = json.dumps(obj, default=str).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def _body(h) -> dict | None:
    try:
        n = int(h.headers.get("Content-Length", 0) or 0)
    except ValueError:
        return None
    if n > MAX_BODY or "json" not in (h.headers.get("Content-Type") or ""):
        h.close_connection = True
        return None
    try:
        d = json.loads(h.rfile.read(n) or b"{}")
    except ValueError:
        return None
    return d if isinstance(d, dict) else None


def page_redirect(path: str, node) -> str | None:
    """The activation gate for a page (brahma/pages.py): where GET `path` goes instead, or None.
    An unactivated device behind the gate goes to /activate; an activated one never sees it."""
    if (path == "/" or path.startswith(GATED)) and gate_on():
        return None if agent_for(node).activated() else "/activate"
    if path == "/activate" and agent_for(node).activated():
        return "/chat"
    return None


def route(h, method: str, node) -> bool:
    """Serve a Mybrahma API route; False when the request is not ours. The activation screen and
    the gate before the pages are brahma/pages.py's (page_redirect)."""
    path = urlparse(h.path).path
    if not path.startswith("/api/mybrahma"):
        return False
    a = agent_for(node)
    if path == "/api/mybrahma" and method == "get":
        a.want_devices()
        _reply(h, 200, a.status())
        return True
    if method != "post":
        _reply(h, 405, {"error": "method"})
        return True
    body = _body(h)
    if body is None:
        _reply(h, 400, {"error": "invalid_request", "message": "send a JSON object (at most 16 KB)"})
        return True
    try:
        if path == "/api/mybrahma/activate":
            out = a.activate(str(body.get("key") or ""), name=str(body.get("name") or "") or None,
                             contribution=body.get("contribution") if isinstance(body.get("contribution"), bool) else None)
            a.wake()
        elif path == "/api/mybrahma/get-key":
            out = a.get_key(*(str(body.get(k) or "") for k in ("email", "name", "code")))
        elif path == "/api/mybrahma/pair":
            out = a.pair(str(body.get("link") or ""), name=str(body.get("name") or "") or None,
                         contribution=body.get("contribution") if isinstance(body.get("contribution"), bool) else None)
            a.wake()
        elif path == "/api/mybrahma/add-device":
            out = a.pairing_link(str(body["sub"]) if body.get("sub") else None)
        elif path == "/api/mybrahma/remove":
            mode = body.get("mode")
            if mode not in ("unpair", "evict"):
                _reply(h, 400, {"error": "invalid_request", "message": 'mode is "unpair" or "evict"'})
                return True
            out = a.unpair(str(body.get("target") or "")) if mode == "unpair" else a.evict(str(body.get("target") or ""))
        elif path == "/api/mybrahma/contribution":
            a.set_contribution(bool(body.get("on")))
            out = {"ok": True}
        elif path == "/api/mybrahma/rename":
            a.rename(str(body.get("name") or ""))
            out = {"ok": True}
        elif path == "/api/mybrahma/reload":
            # the CLI replaced the LAN mesh key in config.json; this node reads it only at start
            from .. import models_api
            key = a.config().get("mesh_key")
            if key and key != getattr(getattr(node, "cfg", None), "cluster_key", None) and a.on_mesh_key:
                a.on_mesh_key("cli")
            out = {"restarting": models_api.restart_pending()}
        else:
            _reply(h, 404, {"error": "not_found"})
            return True
    except mb_agent.AgentError as e:
        _reply(h, 409 if e.code not in ("typo", "invalid_request") else 400,
               {"error": e.code or "refused", "message": str(e)})
        return True
    except ValueError as e:
        _reply(h, 400, {"error": "invalid_request", "message": str(e)})
        return True
    _reply(h, 200, {"ok": True, **(out if isinstance(out, dict) else {}), "status": a.status()})
    return True

