# SPDX-License-Identifier: AGPL-3.0-only
"""The dashboard side of meshes that form by themselves (lanmesh.rs in brahma-expertd).

    GET  /api/lan            on or off, this node's mesh, open join requests (with their codes), recent outcomes,
                             the peers it also sends its hello to by unicast, and hellos: sent, the last send error, heard from other nodes, a hint;
                             found: the devices heard lately ({key, name, title (name and node number), host, same_mesh, linked, and tries and why: the calls to it that failed
                             in a row, and how the last one ended}), and hidden
    POST /api/lan/search     {}: say hello now, so the devices being looked for see this one too
    POST /api/lan/link       {key}: ask a found device to link. A request opens on both with one code; it links
                             nothing until both owners approve (lanmesh.rs, docs/network.md)
    POST /api/lan/hidden     {on}: keep this device out of other devices' searches (config.json lan_hidden, and the
                             running node at once)
    POST /api/lan/on         {}: a node kept to this computer (brahma init --local-only, or a config.json from before
                             the search was the default) joins the local network: config.json, then a restart
    POST /api/lan/decide     {id, ok}: approve or deny one join request on this node
    POST /api/lan/peers      {peers: [IP, ...]}: the running node's unicast peers (`brahma lan peer add|remove`
                             writes config.json, then sends the new list here)
    POST /api/lan/peer       {op: add|remove, ip}: the Settings page's form. The same rule as `brahma lan peer
                             add|remove` (membership.edit_peers): config.json gets the new list (beacon_peers) and the
                             running node uses it at once, so a desktop app user needs no terminal

Owner only: a signed-in team member (the team listener, native/dataplane/src/auth/web.rs) cannot let a machine into the mesh.
The Settings page shows the requests (native/dataplane/src/pages/settings.html, "Devices on your Wi-Fi").
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse

from . import membership
from .mybrahma.web import _body, _reply
from .privatefile import brahma_home, config_lock, write_private


FIND = ("/api/lan/search", "/api/lan/link", "/api/lan/hidden")


def _owner(h) -> bool:
    user = getattr(h, "auth_user", None)
    return not user or user.get("role") == "owner"


def status(node) -> dict:
    lm = getattr(node, "lanmesh", None)
    if lm is not None:
        try:
            st = lm.status()
        except (OSError, RuntimeError, TimeoutError) as e:          # the front is restarting
            st = {"on": False, "error": str(e)}
        if st.get("on"):
            mb = getattr(node, "mybrahma", None)
            mine = {d.get("public_key") for d in mb.store.state().get("devices") or []} if mb and mb.can_vouch() else set()
            for f in st.get("found") or []:
                f["linked"] = f["key"] in mine
            return st
    cfg = node.cfg
    alone = cfg.host in ("127.0.0.1", "::1")        # first: such a node is started with lan_auto off as well (cli.py)
    off = getattr(cfg, "lan_auto", "on") != "on"
    why = ("this computer is set to work alone" if alone else "finding machines is turned off here" if off
           else "it could not start; see the node log")
    return {"on": False, "why": why, "can_turn_on": (alone or off) and os.path.exists(config_path()),
            "peers": list(getattr(cfg, "beacon_peers", None) or [])}


def config_path() -> str:
    """The config.json `brahma run` starts this node from (the CLI's CONFIG)."""
    return os.path.join(brahma_home(), "config.json")


def edit_peer(node, op: str, value: str) -> dict:
    """Add or remove one unicast peer, as `brahma lan peer add|remove` does: written to config.json (when the
    node was started from one) and used by the running node at once. Raises membership.PeerError."""
    path, cfg = config_path(), None
    with config_lock:                                       # a LAN join may be writing its new mesh key
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            cfg = None
        current = (cfg or {}).get("beacon_peers")
        if current is None:
            lm = getattr(node, "lanmesh", None)
            current = list(lm.peers) if lm is not None else list(getattr(node.cfg, "beacon_peers", None) or [])
        new, said = membership.edit_peers(current, op, value)
        saved = False
        if cfg is not None and new != current:
            cfg["beacon_peers"] = new
            write_private(path, json.dumps(cfg, indent=2))  # holds the mesh key: stays 0600
            saved = True
    peers = node.set_lan_peers(new)
    host = getattr(node.cfg, "host", "") or ""
    return {"peers": peers, "message": said, "saved": saved,
            "this_host": host if host not in ("", "0.0.0.0", "127.0.0.1", "::1", "::") else None}


def set_hidden(node, on: bool) -> bool:
    """The Settings switch: the running node at once, and config.json for the next start.
    -> whether it was saved (a node started by hand has no config.json)."""
    node.lanmesh.hide(on)
    path = config_path()
    with config_lock:
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError):
            return False
        cfg["lan_hidden"] = on
        write_private(path, json.dumps(cfg, indent=2))
    return True


def turn_on(node) -> bool:
    """Put this node on the local network and let it find others, as `brahma init --lan` does, then restart it.
    -> whether it restarts by itself. Raises RuntimeError with a sentence for the owner."""
    from . import models_api
    from .cli import lan_address_is_public, lan_ip
    host = lan_ip()
    if host in ("127.0.0.1", "::1"):
        raise RuntimeError("This computer isn't connected to a network. Join your Wi-Fi and try again.")
    if lan_address_is_public(host):
        raise RuntimeError("This computer's address is a public internet address, so it stays closed to its network.")
    path = config_path()
    with config_lock:                                       # a LAN join may be writing its new mesh key
        try:
            with open(path) as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            raise RuntimeError("This node has no settings file to change.") from e
        # a public node binds this network's own address, never 0.0.0.0 (cmd_init)
        cfg.update(lan=True, lan_auto="on", host=host, bind_host=host if cfg.get("public") else "0.0.0.0")
        write_private(path, json.dumps(cfg, indent=2))      # holds the mesh key: stays 0600
    restarts = os.environ.get(models_api.RUN_ENV) == "1"
    if restarts:
        models_api.request_restart()
    return restarts


def _find(h, path: str, node) -> None:
    """POST /api/lan/search, link and hidden, on a running automatic LAN mesh."""
    body, lm = _body(h), getattr(node, "lanmesh", None)
    if (not isinstance(body, dict) or path == "/api/lan/link" and not isinstance(body.get("key"), str)
            or path == "/api/lan/hidden" and not isinstance(body.get("on"), bool)):
        _reply(h, 400, {"error": "invalid_request", "message": "send {}, {key} or {on}"})
        return
    try:
        if lm is None:
            raise ConnectionError
        if path == "/api/lan/link":
            why = lm.link(body["key"])
            _reply(h, 409 if why else 200, {"error": "refused", "message": why} if why else {"ok": True})
        elif path == "/api/lan/hidden":
            _reply(h, 200, {"ok": True, "saved": set_hidden(node, body["on"])})
        else:
            lm.search()
            _reply(h, 200, {"ok": True})
    except (ConnectionError, RuntimeError, TimeoutError):
        _reply(h, 409, {"error": "off", "message": "This device can't search right now. Try again in a minute."})


def route(h, method: str, node) -> bool:
    path = urlparse(h.path).path
    if not path.startswith("/api/lan"):
        return False
    if not _owner(h):
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can manage its LAN mesh"})
        return True
    if path == "/api/lan" and method == "get":
        _reply(h, 200, status(node))
        return True
    if path in FIND and method == "post":
        _find(h, path, node)
        return True
    if path == "/api/lan/on" and method == "post":
        try:
            _reply(h, 200, {"ok": True, "restarting": turn_on(node)})
        except RuntimeError as e:
            _reply(h, 409, {"error": "refused", "message": str(e)})
        return True
    if path == "/api/lan/decide" and method == "post":
        body = _body(h)
        lm = getattr(node, "lanmesh", None)
        if not isinstance(body, dict) or not isinstance(body.get("id"), str) or not isinstance(body.get("ok"), bool):
            _reply(h, 400, {"error": "invalid_request", "message": "send {id, ok}"})
        elif lm is None:
            _reply(h, 409, {"error": "off", "message": "the automatic LAN mesh is off on this node"})
        else:
            ok, there = lm.decide(body["id"], body["ok"])   # there: the other node had approved already
            _reply(h, 200, {"ok": ok, "approved_there": there})
        return True
    if path == "/api/lan/peers" and method == "post":
        body = _body(h)
        peers = body.get("peers") if isinstance(body, dict) else None
        if not isinstance(peers, list) or len(peers) > 64 or not all(isinstance(p, str) for p in peers):
            _reply(h, 400, {"error": "invalid_request", "message": "send {peers: [IP, ...]}"})
        else:
            _reply(h, 200, {"peers": node.set_lan_peers(peers)})
        return True
    if path == "/api/lan/peer" and method == "post":
        body = _body(h)
        if not isinstance(body, dict) or body.get("op") not in ("add", "remove") or not isinstance(body.get("ip"), str):
            _reply(h, 400, {"error": "invalid_request", "message": "send {op: add|remove, ip}"})
            return True
        try:
            _reply(h, 200, edit_peer(node, body["op"], body["ip"]))
        except membership.PeerError as e:
            _reply(h, 400, {"error": "refused", "message": str(e)})
        return True
    _reply(h, 405 if path in ("/api/lan", "/api/lan/decide", "/api/lan/peers", "/api/lan/peer", "/api/lan/on", *FIND) else 404,
           {"error": "not_found"})
    return True
