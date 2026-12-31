# SPDX-License-Identifier: AGPL-3.0-only
"""Settings > Updates: whether this computer updates Mybrahma by itself (docs/releases.md, "Automatic updates").

    GET  /api/updates    {on, version, how}: how is "app" (the desktop app replaces itself), "app_offers" (it can
                         only offer a new version in its menu), "node" (updater.py, a node installed by install.sh)
                         or "hand" (nothing here can)
    POST /api/updates    {on}: written to config.json (auto_update), which the app and updater.py both follow at once
    GET  /api/idle       {idle_s, busy}: whether someone uses this node (updater.in_use); the app asks it before it
                         stops the node for an update

Owner only: a signed-in team member can't decide what this computer runs.
"""
from __future__ import annotations

import asyncio
import json
import os
from urllib.parse import urlparse

from . import updater, version
from .lanweb import _owner, config_path
from .mybrahma.web import _body, _reply
from .privatefile import config_lock, write_private

APP = {"self": "app", "offers": "app_offers"}       # BRAHMA_APP_UPDATES, set by the app (desktop/src-tauri/src/updates.rs)


def status(node) -> dict:
    how = APP.get(os.environ.get("BRAHMA_APP_UPDATES", ""))
    if how is None:
        repo, can_install, _ = updater.source()
        how = "node" if repo and can_install and os.environ.get("BRAHMA_RUN") == "1" else "hand"
    return {"on": node.cfg.auto_update == "on", "version": version.__version__, "how": how}


def turn(node, on: bool) -> dict:
    path = config_path()
    with config_lock:
        try:
            with open(path) as f:
                saved = json.load(f)
        except FileNotFoundError:
            saved = None                                    # a node started from flags alone keeps no config
        if saved is not None and saved.get("auto_update", True) is not on:
            saved["auto_update"] = on
            write_private(path, json.dumps(saved, indent=2))        # holds the mesh key: stays 0600
    node.cfg.auto_update = "on" if on else "off"
    return status(node)


def route(h, method: str, node, loop) -> bool:
    path = urlparse(h.path).path
    if path not in ("/api/updates", "/api/idle") or (path == "/api/idle" and method != "get"):
        return False
    if not _owner(h):
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can change how it updates"})
    elif path == "/api/idle":
        _reply(h, 200, asyncio.run_coroutine_threadsafe(updater.in_use(node), loop).result(timeout=10))
    elif method == "get":
        _reply(h, 200, status(node))
    else:
        body = _body(h)
        if not isinstance(body, dict) or not isinstance(body.get("on"), bool):
            _reply(h, 400, {"error": "invalid_request", "message": "send {on: true|false}"})
        else:
            _reply(h, 200, turn(node, body["on"]))
    return True
