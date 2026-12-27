# SPDX-License-Identifier: AGPL-3.0-only
"""Feature-use counts for the Mybrahma heartbeat (docs/mybrahma-api.md, "Heartbeat").

Every process of this node (the dashboard, the MCP server, the CLI) appends one feature name per use to
<home>/usage.log. The heartbeat takes the counts since the last accepted heartbeat and sends them as
"usage": {"chat": 12, "search": 3}. Only feature names from this code are counted, never text, prompts or
paths. Only an activated node counts. On by default; `brahma telemetry off` (config.json "usage_stats": false) stops it.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from collections import Counter

from . import osplat
from .mybrahma.store import CERT, DIR, shared_lock

LOG = "usage.log"
NAME = re.compile(r"^[a-z0-9_]{1,32}$")

# Page loads and actions on the node's dashboard. Polling APIs (state, netmap, activity) are not uses.
PAGES = {"/chat": "chat_page", "/explore": "explore", "/graph": "graph", "/network": "network", "/viz": "live_view",
         "/operator": "operator", "/settings": "settings", "/connectors": "connectors"}
# The front counts the uses it serves itself: chats and attached files (native/dataplane/src/usage.rs).
ACTIONS = {"/api/generate": "api_generate", "/api/connectors": "connectors_use", "/api/models/switch": "model_switch",
           "/api/models/variant": "model_variant"}


def _home(home: str | None) -> str:
    return home or osplat.home()


def enabled(home: str | None = None) -> bool:
    try:
        with open(os.path.join(_home(home), "config.json")) as f:
            return json.load(f).get("usage_stats", True) is not False
    except FileNotFoundError:
        return True
    except (OSError, ValueError, AttributeError):
        return False                # unreadable: it may say off


def activated(home: str | None = None) -> bool:
    return os.path.exists(os.path.join(_home(home), DIR, CERT))


def _log_lock(home: str | None):
    """Held for one append, read or rewrite of usage.log: by every process of the node."""
    return shared_lock(_home(home), LOG)


def heartbeat_lock(home: str | None):
    """The lock a heartbeat holds from taking the counts until the mothership answers."""
    return shared_lock(os.path.join(_home(home), DIR), "usage")


def bump(feature: str | None, home: str | None = None) -> None:
    """Count one use, on an activated node only. Never raises: counting must not break the feature."""
    if not feature or not NAME.match(feature):
        return
    try:
        if not (activated(home) and enabled(home)):
            return
        with _log_lock(home):
            # again under the lock: telemetry off or an unpair may have finished while this waited
            path = os.path.join(_home(home), LOG)
            if activated(home) and enabled(home) and not (os.path.exists(path) and os.path.getsize(path) > MAX_LOG):
                with open(path, "a") as f:
                    f.write(feature + "\n")
    except OSError:
        pass


def for_request(method: str, path: str) -> str | None:
    """The feature a dashboard request is, or None (static files, polling)."""
    path = path.split("?", 1)[0]
    table = ACTIONS if method == "POST" else PAGES
    for prefix, name in table.items():
        if path == prefix or path.startswith(prefix + "/"):
            return name
    return None


BATCH = b"#batch "             # usage.log's first line while a batch is out: b"#batch <id> <bytes>\n"
MAX_BATCH = 64 * 1024           # bytes of uses in one heartbeat; a backlog goes out over several
MAX_LOG = 4 * 1024 * 1024       # shortcut: uses past this are not counted, until heartbeats drain the log


def _split(data: bytes) -> tuple[str | None, bytes, bytes]:
    """usage.log as (batch id or None, the batch's uses, the uses after it)."""
    if data.startswith(BATCH):
        head, _, rest = data.partition(b"\n")
        try:
            bid, n = head[len(BATCH):].decode().split()
            return bid, rest[:int(n)], rest[int(n):]
        except ValueError:          # a damaged header: its uses count again
            return None, b"", rest
    return None, b"", data


def _counts(data: bytes) -> dict[str, int]:
    lines = (x.strip() for x in data.decode("utf-8", "replace").splitlines())   # damage must not stop the heartbeat
    c = Counter(x for x in lines if NAME.match(x))
    # the mothership keeps 64 names a day and drops a count over 100000: send a capped count instead
    return {k: min(n, 100_000) for k, n in c.most_common(64)}


def take(home: str | None = None) -> tuple[dict[str, int], str | None]:
    """The next batch of counts and its id, or ({}, None). Until done() acknowledges it, every call returns the
    same batch with the same id, so a batch the mothership stored but whose reply was lost is not added twice."""
    from .privatefile import write_private
    path = os.path.join(_home(home), LOG)
    try:
        with _log_lock(home):
            with open(path, "rb") as f:
                data = f.read()
            bid, batch, rest = _split(data)
            if bid is None:
                cut = rest[:MAX_BATCH].rfind(b"\n") + 1 or rest.find(b"\n") + 1 or len(rest)   # whole lines only
                batch = rest[:cut]
                if not batch:
                    return {}, None
                bid = uuid.uuid4().hex
                write_private(path, BATCH + f"{bid} {len(batch)}\n".encode() + rest)   # in one step
            return _counts(batch), bid
    except OSError:
        return {}, None


def done(home: str | None = None, batch_id: str | None = None) -> None:
    """The mothership accepted batch `batch_id`: drop it, keeping every use counted since."""
    from .privatefile import write_private
    path = os.path.join(_home(home), LOG)
    try:
        with _log_lock(home):
            with open(path, "rb") as f:
                bid, _, rest = _split(f.read())
            if bid is None or bid != batch_id:
                return
            if rest:
                write_private(path, rest)           # a new file in one step: never half written
            else:
                os.remove(path)
    except OSError:
        pass                                        # kept: sent again, with the same id


def set_enabled(on: bool, home: str | None = None) -> None:
    """Waits for a heartbeat in flight, so that once this returns off, no count goes out."""
    from .privatefile import write_private
    path = os.path.join(_home(home), "config.json")
    with heartbeat_lock(home):
        try:
            with open(path) as f:
                cfg = json.load(f)
        except FileNotFoundError:       # any other failure raises: config.json holds the mesh key
            cfg = {}
        if not isinstance(cfg, dict):
            raise ValueError("config.json is not an object")
        cfg["usage_stats"] = bool(on)
        write_private(path, json.dumps(cfg, indent=2))      # config.json holds the mesh key: 0600, as cli.save_config
        if not on:
            discard(home)


def discard(home: str | None = None) -> None:
    """Delete counts that were not sent (turned off, or this device left its account), after any heartbeat
    in flight."""
    with heartbeat_lock(home), _log_lock(home):
        try:
            os.remove(os.path.join(_home(home), LOG))
        except OSError:
            pass
