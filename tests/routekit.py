# SPDX-License-Identifier: AGPL-3.0-only
"""A stand-in for the front's coordinator ops (coordinator.rs) for tests of what the node still
decides (the mesh profile, cluster, multimodel): what the routes become, without the move protocol behind
them.

The protocol (copy, confirm, commit, notify, drain), leases, invalidations and the placement
actions (assign, re-home, replicas, rebalance, reconcile, edge enforcement) are cargo tests
(native/dataplane/tests/coordinator.rs, placer.rs) and run for real in
tests/test_coordinator_front.py. Here `coord_cas`, `coord_move` and `coord_retire` only change the
routes the way the front would and answer as it does, and the policy's read-only ops (`coord_homes`,
`coord_exclude`, `coord_plan`, `coord_surplus`) are answered by the front's own policy code in process
(brahma._native.CoordPolicy) over these routes, with the node's inputs pushed before each."""
from __future__ import annotations

import json

from brahma import _native
from brahma.config import PlasticityConfig

POLICY_OPS = ("coord_homes", "coord_exclude", "coord_plan", "coord_anchor", "coord_surplus")


class FakeFront:
    """`FakeFront(coord)` answers `coord._front`; `.calls` lists (op, payload) of every request.
    With `act`, a move or retirement also gives the orders the front would, through
    `coord.node_control` (so a test on real nodes sees the copy made and drained): the copy from a
    member source, or a build from the model files, then the source's release. No checksum, no
    abort: the protocol's own checks are the cargo tests'."""

    def __init__(self, coord, refuse_moves=(), act=False):
        self.coord, self.calls, self.act = coord, [], act
        self.refuse_moves = set(refuse_moves)        # experts whose moves fail (MOVE_FAILED)
        self.policy = None
        coord._front = self
        prime(coord)

    async def _policy(self, op, payload):
        if self.policy is None:
            self.policy = _native.CoordPolicy(int(self.coord.node.node_id))
        await self.coord.push_policy()               # the node's inputs as they are now
        routes = {e: [r.version, r.live_hosts(), r.home] for e in self.coord.registry.routes
                  if (r := self.coord.registry.get(e)) is not None}
        busy = sorted(self.coord.registry.held)
        return json.loads(self.policy.query(op, json.dumps(payload), json.dumps(routes), busy))

    def _route(self, eid):
        r = self.coord.registry.routes.get(eid)
        return [r[0], list(r[1]), r[2]] if r else None

    def _set(self, eid, hosts, home=None):
        cur = self.coord.registry.routes.get(eid)
        version = (cur[0] if cur else 0) + 1
        hosts = sorted({int(h) for h in hosts})
        self.coord.registry.put(eid, [version, hosts, home if home is not None else (cur[2] if cur else None)])
        return self._route(eid)

    async def __call__(self, op, payload, timeout=30.0):
        self.calls.append((op, payload))
        reg = self.coord.registry
        if op == "coord_policy":
            if self.policy is None:
                self.policy = _native.CoordPolicy(int(self.coord.node.node_id))
            self.policy.update(json.dumps(payload))
            return {}
        if op in POLICY_OPS:
            return await self._policy(op, payload)
        if op == "coord_cas":
            eid = payload["expert_id"]
            cur = reg.routes.get(eid)
            if (cur[0] if cur else 0) != payload["version"]:
                return {"committed": False, "route": self._route(eid), "took": 0}
            return {"committed": True, "route": self._set(eid, payload["hosts"], payload.get("home")),
                    "took": len(payload["hosts"])}
        if op == "coord_move":
            eid, src, dst = payload["expert_id"], payload["src"], payload["dst"]
            if src == "anchor":
                src = (await self._policy("coord_anchor", {"expert_id": eid}))["anchor"]
            if eid in self.refuse_moves:
                return {"moved": False, "route": self._route(eid),
                        "events": [{"t": 0, "kind": "MOVE_FAILED", "expert": eid, "error": "refused"}]}
            rec = reg.get(eid)
            hosts = (rec.live_hosts() if rec else []) + [dst]
            if not payload["keep_src"] and src in hosts:
                hosts.remove(src)
            member = src is not None and src in self.coord.node.members
            if self.act and member:
                await self.coord.node_control(dst, "pull_expert", {"expert_id": eid, "src": src})
            elif self.act:
                await self.coord.node_control(dst, "host_experts", {"eids": [eid]})
            route = self._set(eid, hosts, payload.get("home"))
            if self.act and member and not payload["keep_src"]:
                await self.coord.node_control(src, "release_expert", {"expert_id": eid, "grace": 1.0})
            kind = payload["change"]
            if payload.get("quiet"):
                return {"moved": True, "route": route, "counts": {kind: 1}}
            return {"moved": True, "route": route,
                    "events": [{"t": 0, "kind": kind, "expert": eid, "src": src, "dst": dst, "hosts": route[1]}]}
        if op == "coord_retire":
            eid, host = payload["expert_id"], payload["host"]
            rec = reg.get(eid)
            if rec is None or host not in rec.hosts or len(rec.hosts) < 2:
                return {"retired": False, "route": self._route(eid)}
            route = self._set(eid, [h for h in rec.hosts if h != host])
            if self.act:
                await self.coord.node_control(host, "release_expert", {"expert_id": eid, "grace": 1.0})
            return {"retired": True, "route": route,
                    "events": [{"t": 0, "kind": "COOLDOWN", "expert": eid, "host": host, "hosts": route[1]}]}
        if op == "coord_call":                       # this node's own routing and heartbeat
            call, p = payload["call"], payload["payload"]
            if call == "route_get":
                r = reg.routes.get(p["expert_id"])
                return {"result": {"version": r[0], "hosts": list(r[1])} if r else None}
            if call == "routes_all":
                return {"result": {e: {"version": v, "hosts": list(hs)} for e, (v, hs, _) in reg.routes.items()}}
            return {"result": {"drop": []}}
        if op == "coordinator_stop":
            return {}
        raise AssertionError(f"FakeFront: no {op}")

    def moves(self):
        """(expert, src, dst, keep_src, change) of every move asked for."""
        return [(p["expert_id"], p["src"], p["dst"], p["keep_src"], p["change"])
                for op, p in self.calls if op == "coord_move"]


def put(coord, eid, hosts, version=1, home=None):
    """A route the front has: `hosts` live."""
    coord.registry.put(eid, [version, sorted(hosts), home])


def prime(coord):
    """The attributes push_policy reads that a test's `Coordinator.__new__` stand-in may lack."""
    for k, v in {"_policy_sent": {}, "_models_sent": None,
                 "clones": {}, "assigned": True, "placement": "ring", "pending": set(),
                 "pcfg": PlasticityConfig(), "plasticity": False, "homeostasis": False}.items():
        if k not in coord.__dict__:
            setattr(coord, k, v)
    spec = getattr(coord.node, "spec", None)
    if spec is not None and not hasattr(spec, "name"):
        spec.name = "test-moe"


async def move(coord, eid, src, dst, keep_src, change, home=None) -> bool:
    """Ask the front for a move as a test wants it (coord_move; the node's own planners are the
    front's now): True once it committed."""
    r = await coord._front("coord_move", {"expert_id": eid, "src": src, "dst": dst, "keep_src": keep_src,
                                         "change": change, "quiet": False, "home": home}, timeout=120.0)
    coord._took(eid, r)
    return bool(r.get("moved"))


async def cas(coord, eid, version, hosts, change, home=None) -> bool:
    """A route as a test wants it, with no copy to make (coord_cas): True once committed."""
    r = await coord._front("coord_cas", {"expert_id": eid, "version": int(version),
                                        "hosts": [int(h) for h in hosts], "home": home, "change": change},
                           timeout=120.0)
    coord._took(eid, r)
    return bool(r.get("committed"))
