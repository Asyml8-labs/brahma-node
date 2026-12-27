# SPDX-License-Identifier: AGPL-3.0-only
"""The node's real gRPC front (brahma-expertd, brahma/expertd.py) around a stand-in node.

Tests of what the front gates and forwards use it: the stand-in's handlers run behind the bridge
exactly as a ShardNode's do. `federate()` turns on the front's federation (federation.rs) with the
stand-in's allowlist and open ops, as a ShardNode's membership push does; the front then calls the
stand-in's Control with `front_*` ops (its snapshots, `front_admit`). The stand-in needs only the
servicer methods its test calls."""
from __future__ import annotations

import os
import socket
from types import SimpleNamespace

import pytest
import torch

from brahma import config, controlclient, expertd, identity, version


def binary() -> str:
    path = controlclient.find_binary()
    if path is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    return path


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _no_store() -> None:
    """A stand-in node keeps no hexastore (ShardNode.push_store opens the front's)."""


class Front:
    """`await Front(node, home).start()`: the front on 127.0.0.1, its LAN port (plaintext on
    loopback without `cluster_key`) at `.lan`, its federation port (when `federation`, with the
    identity in `identity_home`) at `.federation`."""

    def __init__(self, node, home: str, *, cluster_key: str | None = None, federation: bool = False,
                 identity_home: str | None = None, insecure_lan: bool = False, host: str = "127.0.0.1"):
        self.node = node
        for k, v in {"members": {}, "node_id": 1, "kernel_dtype": torch.float32,
                     "discovery": SimpleNamespace(update_info=lambda **kw: None),
                     "reader_store": SimpleNamespace(fetch=None), "push_store": _no_store,
                     "hosted_mb": lambda: 0.0, "ram_budget_mb": 0.0}.items():
            if not hasattr(node, k):
                setattr(node, k, v)
        if not hasattr(node, "_peer_node_id"):
            from brahma import identity
            node._peer_node_id = identity.ring_id
        self.cfg = SimpleNamespace(node_id=node.node_id, host=host, bind_host=None, port=0, insecure_lan=insecure_lan,
                                   cluster_key=cluster_key, federation_port=free_port() if federation else 0,
                                   federation_bind=None, identity_home=identity_home, emulate=True)
        node.cfg = getattr(node, "cfg", None) or self.cfg
        os.makedirs(home, exist_ok=True)
        self.server = expertd.ExpertServer(self.cfg, home, binary(), quic=False)

    async def start(self) -> "Front":
        await self.server.spawn()
        self.node.expertd = self.server
        await self.server.serve(self.node)
        self.lan = self.server.hello["listen"]
        self.federation = self.server.hello.get("federation")
        return self

    async def federate(self, allowlist: dict | None = None, open_ops=(), trusted=()) -> dict:
        """Federation on in the front, as ShardNode's `membership` push turns it on: this identity,
        `allowlist` (key -> address), `open_ops` taken without a session, `trusted` keys. Discovery
        starts too, on a beacon port of its own (it meets no one)."""
        home = self.cfg.identity_home
        ident = identity.load_or_create(home)
        port = int(self.lan.rsplit(":", 1)[1])
        info = {"node_id": ident.ring_id, "host": "127.0.0.1", "port": port, "board": 1, "capacity": 1.0,
                **version.describe()}
        record = {"node_id": ident.ring_id, "addrs": [self.federation], "capacity": 1.0, "models": [],
                  **version.describe()}
        req = {"op": "membership", "info": info, "unicast": [], "lan": None,
               "config": {"group": config.MCAST_GROUP, "port": free_port(), "interface": "127.0.0.1",
                          "interval_s": 0.5},
               "federation": {"identity": os.path.join(home, identity.KEY_FILE), "allowlist": dict(allowlist or {}),
                              "trusted": list(trusted), "record": record, "open_ops": sorted(open_ops)}}
        r = await self.server.control.request(req, timeout=10.0)
        assert r.get("ok") and r.get("federation") == "on", r
        return r

    async def status(self) -> dict:
        """The front's status: counters, and its federation, public pool and relays."""
        return await self.server.control.request({"op": "status"})

    async def stop(self) -> None:
        await self.server.stop()
