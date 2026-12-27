# SPDX-License-Identifier: AGPL-3.0-only
"""The coordinator node and its real front (brahma-expertd, coordinator.rs), end to end.

A stand-in node runs a real Coordinator: the front's `front_*` calls reach it over the bridge as a
ShardNode's do (Coordinator.front, ShardNode._pull_route for `front_route`), and its peers are fake
gRPC servers that record the orders the front sends them on those routes. What is checked here is
the seam: assign and moves go through the front's registry and the front dials the members itself,
the hosts' renew and route reads are answered on the LAN port without a bridge hop, a lapsed host's
experts are re-homed by the front with the policy the node pushed, and the routes survive the
front's restart in registry.json. The registry, leases, move protocol and placement themselves are cargo tests
(native/dataplane/tests/coordinator.rs, placer.rs)."""
from __future__ import annotations

import asyncio
import json
import os
from collections import Counter, defaultdict, deque
from types import SimpleNamespace

import grpc
import pytest
import routekit
from frontkit import Front

from brahma.config import PlasticityConfig
from brahma.coordinator import Coordinator, Routes
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.node import ShardNode
from brahma.rpc import LISTENER_HEADER

EXPERTS = [f"L0.E{i}" for i in range(4)]


class _Peer(pb_grpc.ClusterMeshServiceServicer):
    """A member: records each order the front sends it, answers pings with its id."""

    def __init__(self, nid: int, orders: list):
        self.nid, self.orders = nid, orders

    async def Control(self, req, ctx):
        payload = json.loads(req.json) if req.json else {}
        if req.op == "ping":
            return pb.ControlResponse(ok=True, json=json.dumps({"node_id": self.nid}))
        if req.op == "refuse":
            return pb.ControlResponse(ok=False, error="not here")
        self.orders.append((self.nid, req.op, payload))
        out = {"checksum": "c0ffee"} if req.op in ("pull_expert", "expert_checksum") else {}
        return pb.ControlResponse(ok=True, json=json.dumps(out))


class _Node(pb_grpc.ClusterMeshServiceServicer):
    """The coordinator node (1): its Control answers only the front's own calls, as ShardNode's.
    Its members are peers 2 and 3 (`start_peers`)."""

    _front = ShardNode._front
    member_call = ShardNode.member_call

    def __init__(self, home: str, ttl: float = 6.0, hold: float = 15.0):
        self.node_id, self.dir, self.view_epoch = 1, home, 1
        self.cfg = SimpleNamespace(emulate=True, lease_ttl_s=ttl, lease_hold_s=hold, expert_replicas=1,
                                   trusted_edge_layers=0, model_graph="off")
        self.members: dict[int, dict] = {}
        self.spec = SimpleNamespace(name="tiny-moe", layers=1, expert_ids=list(EXPERTS))
        self.orders: list[tuple[int, str, dict]] = []
        self.coordinator = None
        self._servers: list = []

    async def start_peers(self) -> None:
        for n in (2, 3):
            server = grpc.aio.server()
            pb_grpc.add_ClusterMeshServiceServicer_to_server(_Peer(n, self.orders), server)
            port = server.add_insecure_port("127.0.0.1:0")
            await server.start()
            self._servers.append(server)
            self.members[n] = {"board": 1, "capacity": 1.0, "host": "127.0.0.1", "port": port}

    async def stop_peers(self) -> None:
        for server in self._servers:
            await server.stop(None)

    def _pull_route(self, nid: int) -> dict:
        m = self.members[nid]
        return {"address": f"{m['host']}:{m['port']}", "via": None, "cert": None, "session": None,
                "trusted": True}

    async def Control(self, req, ctx):
        md = dict(ctx.invocation_metadata() or ())
        payload = json.loads(req.json) if req.json else {}
        try:
            if not req.op.startswith("front_") or md.get(LISTENER_HEADER) != "expertd":
                raise PermissionError(f"{req.op} reached the node")
            out = self._pull_route(int(payload["node"])) if req.op == "front_route" else \
                await self.coordinator.front(req.op, payload)
            return pb.ControlResponse(ok=True, json=json.dumps(out))
        except Exception as e:  # noqa: BLE001 - the reply carries any error, as ShardNode.Control's
            return pb.ControlResponse(ok=False, error=f"{type(e).__name__}: {e}")


def _coordinator(node: _Node) -> Coordinator:
    c = object.__new__(Coordinator)
    c.node, c.registry = node, Routes()
    c.pcfg = PlasticityConfig(tick_s=0.05)
    c.fresh, c.counters, c.events = {}, Counter(), deque(maxlen=200)
    c.pending, c.assigned, c.plasticity, c.homeostasis, c._mgraph_ctx = set(), False, False, False, None
    c.clones, c.last_change, c.affinity_pinned = defaultdict(set), {}, set()
    c._policy_sent, c._models_sent, c.graph_homes, c.placement = {}, None, {}, "ring"
    c._bg, c._tasks = set(), []
    node.trust = SimpleNamespace(trusted=lambda n: True, untrusted_in=lambda ms: frozenset())
    node.coordinator = c
    return c


async def _place(c: Coordinator, homes: dict[str, int]) -> None:
    """Routes as a test wants them: one compare-and-set each, through the front."""
    for e, h in homes.items():
        assert await routekit.cas(c, e, 0, [h], "ASSIGN", home=h)


def _lan_control(addr: str, op: str, payload: dict) -> dict:
    async def go():
        async with grpc.aio.insecure_channel(addr) as ch:
            stub = pb_grpc.ClusterMeshServiceStub(ch)
            r = await stub.Control(pb.ControlRequest(op=op, json=json.dumps(payload)), timeout=5)
            assert r.ok, r.error
            return json.loads(r.json)
    return go()


async def _until(cond, timeout: float = 10.0) -> None:
    for _ in range(int(timeout / 0.05)):
        if cond():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("timed out")


async def test_assign_moves_and_host_ops_run_in_the_front(tmp_path):
    node = _Node(str(tmp_path / "node"))
    os.makedirs(node.dir)
    await node.start_peers()
    front = await Front(node, str(tmp_path / "front")).start()
    try:
        c = _coordinator(node)
        await c.attach()
        assert c.attached
        await c.assign()                             # the front places every expert by the pushed policy
        homes = {r.expert_id: r.home for r in c.registry.all()}
        assert sorted(homes) == EXPERTS and all(c.registry.get(e).live_hosts() == [h] for e, h in homes.items())
        told = {e for n, op, p in node.orders if op == "host_experts" for e in p["eids"]}
        assert told == set(EXPERTS) and c.assigned
        for e, h in homes.items():                   # every expert on 2, from where assign put it
            if h != 2:
                assert await routekit.move(c, e, h, 2, False, "REBALANCE") is True
        node.orders.clear()
        assert all(c.registry.get(e).live_hosts() == [2] for e in EXPERTS)
        version = c.registry.get("L0.E1").version

        # the hosts' heartbeats and route reads, on the LAN port, never cross the bridge
        before = (await front.status())["bridged"]
        assert await _lan_control(front.lan, "renew", {"node_id": 2, "experts": EXPERTS + ["L9.E9"]}) == \
            {"drop": ["L9.E9"]}
        got = await _lan_control(front.lan, "route_get", {"expert_id": "L0.E1"})
        assert got == {"version": version, "hosts": [2]}
        every = await _lan_control(front.lan, "routes_all", {})
        assert sorted(every) == EXPERTS and every["L0.E3"]["hosts"] == [2]
        assert (await front.status())["bridged"] == before

        # a move: the front copies (its own calls to the members), commits, then drains
        v0 = c.registry.get("L0.E0").version
        assert await routekit.move(c, "L0.E0", 2, 3, False, "REBALANCE") is True
        assert c.registry.get("L0.E0").live_hosts() == [3]
        ops = [(n, op) for n, op, _ in node.orders]
        assert ops.index((3, "pull_expert")) < ops.index((2, "expert_checksum")) < ops.index((2, "release_expert"))
        assert "REBALANCE" in [e["kind"] for e in c.events]
        await _until(lambda: any(op == "invalidate_routes" for _, op, _ in node.orders))
        # the node's copy follows the front's pushes too
        await _until(lambda: c.registry.get("L0.E0").version == v0 + 1)
    finally:
        await front.stop()
        await node.stop_peers()


async def test_the_nodes_own_calls_to_a_member_go_out_through_the_front(tmp_path):
    """ShardNode.member_call (the generation service asking a member): the front
    dials the member on the route the node gives it, with no coordinator involved."""
    node = _Node(str(tmp_path / "node"))
    os.makedirs(node.dir)
    await node.start_peers()
    front = await Front(node, str(tmp_path / "front")).start()
    try:
        assert await node.member_call(3, "ping", {}) == {"node_id": 3}
        assert await node.member_call(2, "generate", {"text": "hi"}, timeout=5) == {}
        assert node.orders == [(2, "generate", {"text": "hi"})]
        with pytest.raises(RuntimeError, match="refuse failed: not here"):
            await node.member_call(3, "refuse", {})
        with pytest.raises(RuntimeError, match="no route to node 9"):
            await node.member_call(9, "ping", {})
        with pytest.raises(PermissionError, match="timeout_s must be positive"):
            await node._front({"op": "member_call", "node": 2, "call": "ping", "timeout_s": 0})
        with pytest.raises(PermissionError, match="needs node and call"):
            await node._front({"op": "member_call", "node": 2})
    finally:
        await front.stop()
        await node.stop_peers()


async def test_a_lapsed_hosts_experts_are_rehomed_by_the_node(tmp_path):
    node = _Node(str(tmp_path / "node"), ttl=0.6, hold=0.4)
    os.makedirs(node.dir)
    await node.start_peers()
    front = await Front(node, str(tmp_path / "front")).start()
    try:
        c = _coordinator(node)
        c.graph_homes = {"L0.E0": 3}                 # its home under the pushed policy
        await c.attach()
        await _place(c, {"L0.E0": 2, "L0.E1": 3})
        stop = asyncio.Event()

        async def three_renews():                    # 3 keeps its lease, 2 goes silent
            while not stop.is_set():
                await _lan_control(front.lan, "renew", {"node_id": 3, "experts": sorted(
                    e for e, (_, hs, _) in c.registry.routes.items() if 3 in hs)})
                await asyncio.sleep(0.1)
        beat = asyncio.ensure_future(three_renews())
        try:
            await _until(lambda: c.registry.get("L0.E0").live_hosts() == [3])
        finally:
            stop.set()
            await beat
        kinds = [e["kind"] for e in c.events]
        assert "HOST_SUSPECT" in kinds and "LEASE_EXPIRED" in kinds and "REHOME" in kinds
        assert (3, "host_experts", {"eids": ["L0.E0"]}) in node.orders      # built on its new home
        assert c.registry.get("L0.E1").live_hosts() == [3]
    finally:
        await front.stop()
        await node.stop_peers()


async def test_the_routes_survive_a_restart_of_the_front(tmp_path):
    node = _Node(str(tmp_path / "node"))
    os.makedirs(node.dir)
    await node.start_peers()
    front = await Front(node, str(tmp_path / "front")).start()
    try:
        c = _coordinator(node)
        await c.attach()
        await _place(c, {e: 2 for e in EXPERTS})
        assert await routekit.cas(c, "L0.E2", 1, [2, 3], "REPLICA") is True
        stopped = []

        async def dash_stop():
            stopped.append("dashboard")
        c.dashboard = SimpleNamespace(stop=dash_stop)
        await c.stop()                                   # sends coordinator_stop after the dashboard stops
        assert stopped == ["dashboard"]
    finally:
        await front.stop()
    assert os.path.exists(os.path.join(node.dir, "registry.json"))
    front = await Front(node, str(tmp_path / "front2")).start()
    try:
        c = _coordinator(node)
        await c.attach()
        assert sorted(r.expert_id for r in c.registry.all()) == EXPERTS
        assert c.registry.get("L0.E2").version == 2 and c.registry.get("L0.E2").live_hosts() == [2, 3]
    finally:
        await front.stop()
        await node.stop_peers()
