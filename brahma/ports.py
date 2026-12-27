# SPDX-License-Identifier: AGPL-3.0-only
"""The ports a running node actually holds.

A node asks for its configured LAN and dashboard ports first. When another program already
has one, it takes a free port the OS picks instead, says so in its log, and writes what it got to
<data dir>/node_NN/ports.json, so brahma status, brahma open and the launchers reach it there.
The LAN port can move because peers learn it from the node's discovery beacon. The ports other
machines dial by number (federation, relay, paired devices) and the multicast discovery port,
which every node shares on purpose, never move.

The same file stops a second copy of a node that is already running: two processes with one
node id and one data directory would corrupt each other's store.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

FILE = "ports.json"


def node_dir(data_dir: str, node_id: int) -> str:
    return os.path.join(data_dir, f"node_{int(node_id):02d}")


def _alive(pid: int) -> bool:
    """True if pid is a running Brahma process (a stale file's pid may belong to anything by now)."""
    if pid <= 0 or pid == os.getpid():
        return False
    if sys.platform == "win32":             # os.kill(pid, 0) would terminate it there
        from . import osplat
        return osplat.win_brahma_process(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                 # another user's process: not this user's node
        return False
    except OSError:
        return False
    try:
        # -ww: without it, Linux ps cuts the line at 80 columns when not on a terminal, and a long
        # interpreter path pushes "brahma" past the cut.
        cmd = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return True                         # can't tell: assume it is the node, the safe side
    return "brahma" in cmd


def read_dir(d: str) -> dict | None:
    """The ports a live node in directory d holds, or None (no file, or its process is gone)."""
    try:
        with open(os.path.join(d, FILE)) as f:
            got = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(got, dict) or not _alive(int(got.get("pid") or 0)):
        return None
    return got


def read(data_dir: str, node_id: int) -> dict | None:
    return read_dir(node_dir(data_dir, node_id))


def running_pid(d: str) -> int | None:
    """The pid of another live process that already runs the node in directory d."""
    got = read_dir(d)
    return int(got["pid"]) if got else None


def write(d: str, **ports: int) -> None:
    """Record ports this process holds (merged with what it recorded before), atomically."""
    path = os.path.join(d, FILE)
    try:
        with open(path) as f:
            cur = json.load(f)
        if not isinstance(cur, dict) or cur.get("pid") != os.getpid():
            cur = {}
    except (OSError, ValueError):
        cur = {}
    cur.update({k: int(v) for k, v in ports.items()}, pid=os.getpid())
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(cur, f)
    from .osplat import replace
    replace(tmp, path)


def clear(d: str) -> None:
    """Remove the file on a clean stop, if it is still this process's."""
    path = os.path.join(d, FILE)
    try:
        with open(path) as f:
            if json.load(f).get("pid") != os.getpid():
                return
        os.remove(path)
    except (OSError, ValueError, AttributeError):
        pass


def get(data_dir: str, node_id: int, name: str, default: int) -> int:
    """The port a running node holds for `name`, else the configured default."""
    got = read(data_dir, node_id) or {}
    try:
        return int(got.get(name) or default)
    except (TypeError, ValueError):
        return default
