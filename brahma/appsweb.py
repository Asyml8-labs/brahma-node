# SPDX-License-Identifier: AGPL-3.0-only
"""Settings > Use Brahma in other apps: the OpenAI- and Ollama-style API (docs/ollama.md), on or off.

    GET  /api/apps    {on, url, model, context, error}: what an app such as OpenCode or Hermes needs to
                      connect; error says why a listener that is on is not serving (its port is taken)
    POST /api/apps    {on}: written to config.json (compat_api) and used by the running node at once

The listener (native/dataplane/src/chatapi/compat.rs) takes connections from this machine only.
Owner only: a signed-in team member can't open this node to other programs.
"""
from __future__ import annotations

import asyncio
import json
import threading
from urllib.parse import urlparse

from .lanweb import _owner, config_path
from .mybrahma.web import _body, _reply
from .privatefile import config_lock, write_private

_turning = threading.Lock()              # one switch at a time: the file, the node and the listener agree


def status(node, loop) -> dict:
    """What the page shows. The models are the ones brahma-expertd serves; none while they load."""
    front = node.expertd
    got = asyncio.run_coroutine_threadsafe(front.control.request({"op": "compat_status"}, timeout=5.0), loop).result(timeout=10)
    first = (got.get("models") or [{}])[0]
    return {"on": node.cfg.compat_api == "on", "url": f"http://127.0.0.1:{node.cfg.compat_port}/v1",
            "model": first.get("id"), "context": first.get("context"), "error": front.compat_error}


def turn(node, on: bool, loop) -> dict:
    """Turn the API on or off now, and keep it that way over restarts."""
    value = "on" if on else "off"
    path = config_path()
    with config_lock:
        try:
            with open(path) as f:
                saved = json.load(f)
        except FileNotFoundError:
            saved = None                                    # a node started from flags alone keeps no config
        if saved is not None and saved.get("compat_api", "off") != value:
            saved["compat_api"] = value
            write_private(path, json.dumps(saved, indent=2))        # holds the mesh key: stays 0600
    node.cfg.compat_api = value
    asyncio.run_coroutine_threadsafe(node.expertd.push_compat(), loop).result(timeout=15)
    return status(node, loop)


def route(h, method: str, node, loop) -> bool:
    if urlparse(h.path).path != "/api/apps":
        return False
    if not _owner(h):
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can let other apps use it"})
    elif method == "get":
        _reply(h, 200, status(node, loop))
    else:
        body = _body(h)
        if not isinstance(body, dict) or not isinstance(body.get("on"), bool):
            _reply(h, 400, {"error": "invalid_request", "message": "send {on: true|false}"})
        else:
            with _turning:
                r = turn(node, body["on"], loop)
            _reply(h, 200, r)
    return True
