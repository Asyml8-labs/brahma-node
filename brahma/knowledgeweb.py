# SPDX-License-Identifier: AGPL-3.0-only
"""Settings > What Brahma learns from your chats: the knowledge store (docs/knowledge.md), on or off.

    GET  /api/knowledge    {on, facts, error}: facts is how many are kept; error says why the store is
                           not in use though it is on, or why it can't be read
    POST /api/knowledge    {on}: written to config.json (knowledge) and used by the running node at once
                           {forget: true}: deletes every fact, on or off

Owner only, and only on this machine: neither a team member nor the team or phone listener reaches it.
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
from urllib.parse import urlparse

from .knowledge import DB_NAME, KnowledgeStore
from .lanweb import _owner, config_path
from .mybrahma.web import _body, _reply
from .privatefile import config_lock, write_private

LOOPBACK = ("127.0.0.1", "localhost", "::1")
_turning = threading.Lock()              # one change at a time: the file, the node and the front agree


def _local(headers) -> bool:
    """Not a page on another site, asking through the user's browser: the Host is a loopback name (no DNS
    rebinding), an Origin is the dashboard's own, and the browser doesn't mark the request cross-site."""
    host = headers.get("Host") or ""
    if urlparse("//" + host).hostname not in LOOPBACK:
        return False
    origin = headers.get("Origin")
    if origin:                                               # browsers send it on cross-site POSTs
        o = urlparse(origin)
        if o.hostname not in LOOPBACK or o.netloc != host:
            return False
    return (headers.get("Sec-Fetch-Site") or "").lower() not in ("cross-site", "same-site")


def status(node, loop) -> dict:
    got = asyncio.run_coroutine_threadsafe(node.expertd.control.request({"op": "knowledge"}, timeout=5.0),
                                           loop).result(timeout=10)
    facts, error, path = 0, got.get("error"), os.path.join(node.dir, DB_NAME)
    if os.path.exists(path):
        try:
            st = KnowledgeStore(path)
            try:
                facts = st.stats()["facts"]
            finally:
                st.close()
        except sqlite3.Error as e:
            facts, error = None, error or str(e)
    return {"on": node.cfg.knowledge == "on", "facts": facts, "error": error}


def turn(node, on: bool, loop) -> None:
    """Read finished chats for facts from now on or stop now, and keep it that way over restarts."""
    value = "on" if on else "off"
    path = config_path()
    with config_lock:
        try:
            with open(path) as f:
                saved = json.load(f)
        except FileNotFoundError:
            saved = None                                    # a node started from flags alone keeps no config
        if saved is not None and saved.get("knowledge", "on") != value:
            saved["knowledge"] = value
            write_private(path, json.dumps(saved, indent=2))        # holds the mesh key: stays 0600
    node.cfg.knowledge = value
    asyncio.run_coroutine_threadsafe(node.expertd.push_knowledge(), loop).result(timeout=35)


def forget(node, loop) -> None:
    asyncio.run_coroutine_threadsafe(node.expertd.push_knowledge(forget=True), loop).result(timeout=35)


def route(h, method: str, node, loop) -> bool:
    if urlparse(h.path).path != "/api/knowledge":
        return False
    if not _owner(h) or not _local(h.headers):
        h.close_connection = True
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can see or change this, on this computer"})
    elif method == "get":
        _reply(h, 200, status(node, loop))
    else:
        body = _body(h) or {}
        if body.get("forget") is not True and not isinstance(body.get("on"), bool):
            _reply(h, 400, {"error": "invalid_request", "message": "send {on: true|false} or {forget: true}"})
        else:
            with _turning:
                if body.get("forget") is True:
                    forget(node, loop)
                else:
                    turn(node, body["on"], loop)
            _reply(h, 200, status(node, loop))
    return True
