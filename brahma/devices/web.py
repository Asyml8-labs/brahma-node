# SPDX-License-Identifier: AGPL-3.0-only
"""Phones and tablets on the Settings page: pair one with a QR code (docs/devices.md).

    GET  /api/devices            {on, port, host, devices: [{id, name, created, revoked, connected, experts, ...}]}
    POST /api/devices/pair       {name?} -> {id, name, url, secure_url, app_link, qr_svg}
    POST /api/devices/revoke     {id}    -> {ok}

Pairing opens the devices port on the running node when it is not open yet (brahma-expertd serves it: the
control op `devices`), and writes it to config.json so it opens again on the next start (as `brahma device pair`
does). The QR code holds the browser address of the host
page, with the pairing link in its fragment: a phone's camera opens it in the browser, and the page serves from
there (brahma/devices/browser). The same response carries the brahma-attach:// link for the native apps.

The link holds the device's key, so these routes answer the node's owner only, on this machine's dashboard.
"""
from __future__ import annotations

import asyncio
import json
import os
from urllib.parse import urlparse

from ..mybrahma.agent import qr_svg
from ..mybrahma.web import _body, _reply
from ..privatefile import brahma_home, config_lock, write_private
from . import wire
from .registry import DeviceRegistry

DEVICES_PORT = 47180                                  # the CLI's default (brahma/cli.py)
LOCAL_ONLY = ("", "0.0.0.0", "127.0.0.1", "::1", "::")


def _owner(h) -> bool:
    user = getattr(h, "auth_user", None)
    return not user or user.get("role") == "owner"


def _home(node) -> str:
    return getattr(node.cfg, "devices_home", None) or brahma_home()


def _registry(node) -> DeviceRegistry:
    return DeviceRegistry(_home(node), node.cfg.cluster_key)     # the running hub sees its changes


def _save_port(port: int) -> bool:
    """devices_port into config.json (when the node was started from one), so the port opens on every start."""
    path = os.path.join(brahma_home(), "config.json")
    with config_lock:
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            return False
        if cfg.get("devices_port") == port:
            return True
        cfg["devices_port"] = port
        write_private(path, json.dumps(cfg, indent=2))     # holds the mesh key: stays 0600
    return True


def open_port(node, loop) -> dict:
    """Open the node's attach endpoint if it is not open -> the hub's stats. Raises RuntimeError with the
    reason it can't."""
    st = node.devices_stats()
    if st is not None:
        return st
    if node.expertd is None or not node.expertd.ready:
        raise RuntimeError("this node's brahma-expertd is not running, so it has no devices port")
    port = int(getattr(node.cfg, "devices_port", 0) or DEVICES_PORT)
    node.cfg.devices_port = port
    _save_port(port)
    try:
        st = asyncio.run_coroutine_threadsafe(node.expertd.push_devices(), loop).result(timeout=20)
    except (RuntimeError, OSError) as e:
        raise RuntimeError(f"the devices port {port} could not open: {e}") from None
    return st


def pair(node, loop, name: str) -> dict:
    host = getattr(node.cfg, "host", "") or ""
    if host in LOCAL_ONLY:
        raise RuntimeError("this node listens on this machine only, so a phone can't reach it (brahma init --lan)")
    st = open_port(node, loop)
    did, key = _registry(node).pair(name)
    link = wire.Link(host, int(st["port"]), did, key, int(node.node_id or 0), name)
    url = wire.browser_url(link)
    sec = st.get("secure") or {}
    secure = wire.secure_browser_url(link, sec["origin"]) if sec.get("state") == "ok" else None
    return {"id": did, "name": name, "url": url, "secure_url": secure, "app_link": link.url(),
            "qr_svg": qr_svg(secure or url)}


def status(node) -> dict:
    hub = node.devices_stats()
    live = {d["id"]: d for d in (hub["devices"] if hub is not None else [])}
    rows = []
    for d in _registry(node).list():
        s = live.get(d["id"], {})
        rows.append({**d, "connected": bool(s.get("connected")), "experts": s.get("experts", 0),
                     "platform": s.get("platform"), "calls": s.get("calls", 0)})
    return {"on": hub is not None, "port": hub["port"] if hub is not None else None,
            "host": getattr(node.cfg, "host", None), "devices": rows,
            "unusable": hub["unusable"] if hub is not None else {}}   # why -> experts no device can hold


def route(h, method: str, node, loop) -> bool:
    path = urlparse(h.path).path
    if not path.startswith("/api/devices"):
        return False
    if not _owner(h):
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can pair devices"})
        return True
    if path == "/api/devices" and method == "get":
        _reply(h, 200, status(node))
        return True
    if method != "post" or path not in ("/api/devices/pair", "/api/devices/revoke"):
        _reply(h, 404, {"error": "not_found"})
        return True
    body = _body(h)
    if not isinstance(body, dict):
        _reply(h, 400, {"error": "invalid_request", "message": "send a JSON object"})
        return True
    if path == "/api/devices/revoke":
        did = body.get("id")
        _reply(h, 200, {"ok": isinstance(did, str) and _registry(node).revoke(did)})
        return True
    name = " ".join(str(body.get("name") or "").split())[:64]
    try:
        _reply(h, 200, pair(node, loop, name))
    except RuntimeError as e:
        _reply(h, 409, {"error": "unavailable", "message": str(e)})
    return True
