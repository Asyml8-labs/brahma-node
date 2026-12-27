# SPDX-License-Identifier: AGPL-3.0-only
"""Coordinator role (Pi 1): ingestion, benchmarks, the dashboard and the inputs placement reads.

The routing registry, lease keeping, route invalidations, the two-phase expert move and the
placement policy run in this node's front, brahma-expertd (native/dataplane/src/coordinator.rs,
coordinator/placer.rs, policy.rs, placement.rs): where each expert lives (ring or board plan,
co-activation homes, privacy, several models, Mybrahma certification), the first assignment,
re-homing lapsed hosts' experts, replicas and top-up, the rebalance when members change,
reconcile, edge layers off untrusted nodes, surplus copies, co-activation placement
(coordinator/graph.rs: routing statistics, facts, the plan and its moves, hot experts) and
plasticity (coordinator/plasticity.rs: clones, migration, hibernation). The front answers the
hosts' `renew`, `route_get` and `routes_all` itself. This node:

* pushes what only it knows (`push_policy` -> `coord_policy`): the members with trust,
  certification, the models each serves and its network figures, the configuration, call-latency
  floors and wire encodings per zone; and starts a plasticity tick each control tick
  (`coord_telemetry`) over the members' reports the front keeps (`node_report` reaches the front's
  ports, this node's own report its push: telemetry.rs), which the pages read (`coord_reports`);
* writes the model graph and its placement facts into the hexastore and queries it, through the
  front's store ops (`store_write`, `store_scan`: native/dataplane/src/hexastore.rs);
* takes the front's news over the bridge (`front()`): `front_routes` (its routes, held experts and
  suspects, events and counters).

The front calls the members itself (coordinator/nodelink.rs), on the routes this node gives
(`front_route`, ShardNode._pull_route), and probes suspect hosts itself.

The front watches the zones' links itself (coordinator/links.rs, from the floors pushed here) and
plans again when they change past their margin.

`self.registry` is the front's routing map as it last told this node (Routes): read-only here.
"""
from __future__ import annotations

import asyncio
import logging
import os
import statistics
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from . import multimodel as mm
from .aiotasks import spawn
from .dashboard import Dashboard
from .model_graph import slug
from .rpc import control

if TYPE_CHECKING:
    from .node import ShardNode

log = logging.getLogger("brahma.coordinator")

REHOME_CONCURRENCY = 8
MOVE_TIMEOUT_S = 600.0          # a move's steps (coordinator.rs MOVE_STEP each) and its invalidation
# A node is in the view (its beacon) before every call to it gets through: a restarted node's port
# answers only once its server is up, and this node's channel to that address may still be in gRPC's
# reconnect backoff from when the old process died. The rebalance pings each joined node first and
# retries the moves that still fail, so a node that comes back does not stay empty.
JOIN_READY_S = 30.0             # longest wait for joined nodes to answer before their moves go out
JOIN_RETRIES = 3                # further passes over the moves that failed
JOIN_RETRY_S = 2.0              # pass k waits k x this first




# Orders about an expert or its route: they name the model it belongs to, and a node of another model
# refuses (or, for routes, ignores) them. _deliver stamps invalidate_routes itself, to same-model nodes only.
MODEL_OPS = frozenset({"host_experts", "pull_expert", "drop_expert", "release_expert", "invalidate_routes"})

# Numbers that move with nothing happening. The pages read them at their next look (pages/applive.js).
DRIFT = {"idle_s", "rss_mb", "net_live", "route_rtt_ms", "live_rtt_ms"}


def state_key(snap: dict) -> dict:
    """op_state without its clocks and drift: equal keys mean a page has nothing new to draw."""
    return {**snap, "t": 0, "leases": sorted(snap.get("leases", {}).get("suspect", ())),     # who, not for how long
            "nodes": [{k: v for k, v in n.items() if k not in DRIFT} for n in snap.get("nodes", [])]}



@dataclass
class RouteRecord:
    """A route as the front last told this node: its version, live hosts and home."""
    expert_id: str
    version: int
    hosts: list[int]
    home: int | None = None

    def live_hosts(self, now: float | None = None) -> list[int]:
        return list(self.hosts)


class Routes:
    """The front's routing registry (coordinator.rs) as it last told this node: every route's
    version, live hosts and home, the experts held for suspect hosts (their copies may come back,
    so no replacement is made) and the suspects. Pushes (`front_routes`) and the replies to this
    node's own changes both update it; a route never goes back to an older version."""

    def __init__(self):
        self.routes: dict[str, tuple[int, list[int], int | None]] = {}
        self.held: frozenset[str] = frozenset()
        self.suspect_since: dict[int, float] = {}
        self.hold_s = 0.0
        self._live: dict | None = None

    def put(self, eid: str, route) -> None:
        """One route, [version, live hosts, home], unless this copy has a newer version."""
        if not isinstance(route, (list, tuple)) or len(route) != 3:
            return
        version, hosts, home = int(route[0]), [int(h) for h in route[1]], route[2]
        cur = self.routes.get(eid)
        if cur is None or version >= cur[0]:
            self.routes[eid] = (version, hosts, home)
            self._live = None

    def apply(self, snap: dict) -> None:
        for eid, route in (snap.get("routes") or {}).items():
            self.put(eid, route)
        if "held" in snap:
            self.held = frozenset(snap["held"])
        leases = snap.get("leases")
        if isinstance(leases, dict):
            self.suspect_since = {int(h): float(t) for h, t in (leases.get("suspect_since") or {}).items()}
            self.hold_s = float(leases.get("hold_s") or 0.0)

    def get(self, eid: str) -> RouteRecord | None:
        r = self.routes.get(eid)
        return RouteRecord(eid, r[0], list(r[1]), r[2]) if r else None

    def all(self) -> list[RouteRecord]:
        return [RouteRecord(e, v, list(hs), home) for e, (v, hs, home) in sorted(self.routes.items())]

    def live_routes(self) -> dict[str, tuple[int, list[int]]]:
        """expert -> (version, live hosts), in expert order; the same dict until a route changes."""
        if self._live is None:
            self._live = {e: (v, hs) for e, (v, hs, _) in sorted(self.routes.items())}
        return self._live

    def hosted_counts(self) -> Counter:
        """Live host -> how many routes list it."""
        return Counter(h for _, hs, _ in self.routes.values() for h in hs)

    def lease_status(self, now: float) -> dict:
        return {"suspect": {h: round(now - t, 1) for h, t in sorted(self.suspect_since.items())},
                "hold_s": self.hold_s}


class Coordinator:
    OPS = {"renew", "route_get", "routes_all", "bench", "state",
           "set_plasticity", "reset_all_stats", "assign",
           "graph_state", "graph_plan", "hot_replicas", "graph_status", "graph_query"}
    # the front answers these itself (coordinator.rs); a call that reaches this node (the front's
    # coordinator not started yet, or this node's own heartbeat and routing) goes to it
    FRONT_OPS = frozenset({"renew", "route_get", "routes_all"})
    attached = False                             # the front's coordinator was started (attach)

    def __init__(self, node: ShardNode):
        self.node = node
        self.pcfg = node.cfg.plasticity
        self.registry = Routes()
        self._view: tuple | None = None          # (live_routes() it came from, experts, version sum)
        self.fresh: dict[int, dict] = {}            # the members' fresh reports, as the front last told
        self.events: deque = deque(maxlen=400)
        self.clones: dict[str, list[int]] = {}       # plasticity's clones, as the front last told
        self.counters: Counter = Counter()
        self.plasticity = True
        self.homeostasis = True
        self.assigned = False
        self.bench_results: list[dict] = []
        self.snapshot: dict = {}                    # op_state as of the last control tick; the pages read it
        self.shown: dict = {}                       # its state_key when the pages were last told
        self.kg: dict | None = None
        self.mgraph: dict = {}                      # model decomposed into the graph (model_graph.py)
        self._mgraph_ctx: dict | None = None
        self._placement_facts: set = set()
        self._placement_sync_at = 0.0
        self.dashboard = Dashboard(self, node.cfg.dashboard_port)
        self.placement = node.cfg.placement          # "ring" | "board"
        self._tasks: list[asyncio.Task] = []
        self._policy_sent: dict = {}                    # what the front was last told (push_policy)
        self._models_sent: tuple | None = None
        self._bg: set[asyncio.Future] = set()           # pushes and top-ups started from callbacks

    def _spawn(self, coro, name: str = "coordinator") -> asyncio.Future:
        if not hasattr(self, "_bg"):
            self._bg = set()
        return spawn(coro, self._bg, name)

    # -- several models (multimodel.py) ----------------------------------------------------
    def models(self) -> dict:
        """id namespace -> spec of every model this coordinator places: "" is the primary."""
        out = {"": self.node.spec}
        ms = getattr(self.node, "models", None)
        if ms is not None:
            for s, spec in ms.specs.items():
                if spec is not self.node.spec:
                    out[s] = spec
        return out

    def expert_ids(self) -> list[str]:
        """Every model's experts: the primary's bare ids, then each extra model's "<model>:L.E"."""
        ids = list(self.node.spec.expert_ids)
        for ns, spec in self.models().items():
            if ns:
                ids += [f"{ns}{mm.SEP}{e}" for e in spec.expert_ids]
        return ids

    def _primary_slug(self) -> str:
        ms = getattr(self.node, "models", None)
        return ms.primary if ms is not None else mm.model_slug(self.node.spec.name)

    def same_model(self, members: dict | None = None) -> dict:
        """The members that run this node's primary model."""
        ms, foreign = members or self.node.members, mm.foreign_of(self.node)
        return ms if foreign.isdisjoint(ms) else {n: m for n, m in ms.items() if n not in foreign}

    def _models_input(self) -> dict:
        """Each model's expert ids and edge layers (privacy.edge_layers), "" for the primary."""
        from .privacy import edge_layers
        models = self.models()
        key = tuple((ns, id(spec)) for ns, spec in models.items()) + (self.node.cfg.trusted_edge_layers,)
        if self._models_sent is None or self._models_sent[0] != key:
            out = {}
            for ns, spec in models.items():
                ids = list(spec.expert_ids)
                out[ns] = {"ids": [f"{ns}{mm.SEP}{e}" for e in ids] if ns else ids,
                           "edge": sorted(edge_layers(int(spec.layers), self.node.cfg.trusted_edge_layers))}
            self._models_sent = (key, out)
        return self._models_sent[1]

    def policy_inputs(self) -> dict:
        """What the front's placement policy reads that only this node knows (policy.rs)."""
        from ._native import net_bandwidth_mb_s, net_compact
        from .quant import UNIFORM_POLICIES
        node, cfg = self.node, self.node.cfg
        untrusted = node.trust.untrusted_in(node.members)
        foreign, models, prim = mm.foreign_of(node), self.models(), self._primary_slug()
        members = {}
        for n, m in node.members.items():
            room = m.get("max_experts")
            key = m.get("key")
            members[str(n)] = {
                "board": int(m["board"]), "capacity": float(m["capacity"]),
                "zone": str(m["zone"]) if m.get("zone") else None,
                "rtt_ms": m.get("rtt_ms") if isinstance(m.get("rtt_ms"), (int, float)) else None,
                "bw_mb_s": net_bandwidth_mb_s(m.get("net_claim")),
                "max_experts": int(room) if isinstance(room, (int, float)) and not isinstance(room, bool)
                and room > 0 else None,
                "key": str(key) if key else None, "public": bool(m.get("public")),
                "host": str(m.get("host") or ""), "trusted": n not in untrusted,
                "may_host": m.get("work") != "untrusted", "foreign": n in foreign,
                "models": [ns for ns in models if mm.serves(m, ns, prim)],
                "addr": f"{m['host']}:{m['port']}" if not key and m.get("host") and m.get("port") else None}
        enc = None                                     # the board plan reads it while links are slow
        if getattr(cfg, "wire_policy", "hybrid") not in UNIFORM_POLICIES:
            from .membership import zone_of
            rep: dict = {}
            for n, m in sorted(node.members.items()):
                rep.setdefault(str(zone_of(m)), n)
            if len(rep) > 1:                           # one zone trades with nobody
                enc = {z: int(node.wire_encoding(n)) for z, n in rep.items()}
        return {"members": members, "view": bool(getattr(node, "view_epoch", 1)), "placement": self.placement,
                "model_id": getattr(node, "model_id", None),
                "uniform": getattr(cfg, "wire_policy", "hybrid") in UNIFORM_POLICIES,
                "replica_zones": getattr(cfg, "replica_zones", "same"),
                "replicas": int(getattr(cfg, "expert_replicas", 1) or 1),
                "hot_copies": int(getattr(cfg, "hot_expert_copies", 1) or 1),
                "rebalance_on_join": bool(getattr(self.pcfg, "rebalance_on_join", True)),
                "release": bool(getattr(node, "release", None)), "assigned": self.assigned,
                "own_bw": net_bandwidth_mb_s(net_compact(getattr(node, "network", None))),
                "enc": enc, "models": self._models_input(),
                "floors": self._floors(), "coact_model": slug(getattr(node.spec, "name", None) or "model"),
                "graph": {"placement": getattr(cfg, "graph_placement", "on"),
                          "objective": getattr(cfg, "graph_objective", "hosts"),
                          "link_adapt": getattr(cfg, "link_adapt", "on"),
                          "min_tokens": float(getattr(cfg, "graph_min_tokens", 2000)),
                          "min_gain": float(getattr(cfg, "graph_min_gain", 0.02)),
                          "max_moves": float(getattr(cfg, "graph_max_moves", 0.25)),
                          "moves_per_tick": int(getattr(cfg, "graph_moves_per_tick", 4)),
                          "cross_weight": float(getattr(cfg, "graph_cross_weight", 0.5)),
                          "interval_s": float(getattr(cfg, "graph_interval_s", 120.0)),
                          "cooldown_s": float(self.pcfg.migrate_cooldown_s)},
                "plasticity": {**asdict(self.pcfg), "plasticity": self.plasticity, "homeostasis": self.homeostasis}}

    def _floors(self) -> dict:
        """Each member's call-latency floor as this node sees it (Router.floor), for the
        co-activation plan's slow-link shares."""
        live = getattr(self.node, "routing", None)
        if live is None:
            return {}
        out = {}
        for n in self.node.members:
            f = live.floor(n) if n != self.node.node_id else None
            if f is not None:
                out[str(n)] = round(float(f), 1)
        return out

    async def push_policy(self) -> None:
        """Tell the front what changed of the policy's inputs since the last push. A change of
        members moves the routing view, and of the expert ring's members starts a rebalance there."""
        cur = self.policy_inputs()
        diff = {k: v for k, v in cur.items() if self._policy_sent.get(k) != v}
        if not diff:
            return
        await self._front("coord_policy", diff)
        self._policy_sent.update(diff)

    def on_view(self) -> None:
        """The members changed (ShardNode._on_view): tell the front now, not at the next tick."""
        if self.attached:
            self._spawn(self.push_policy(), "policy push")

    async def plan(self) -> dict | None:
        """The board plan's summary (zones, layers, round trips), None under the ring."""
        return (await self._front("coord_plan", {})).get("plan")

    async def exclude(self, eids) -> dict[str, set[int]]:
        """Nodes that may not take a copy of each expert (privacy, models, certification)."""
        eids = sorted(set(eids))
        if not eids:
            return {}
        r = await self._front("coord_exclude", {"eids": eids})
        return {e: set(ns) for e, ns in r.get("exclude", {}).items()}

    async def homes(self, eids=None, without=(), base: bool = False) -> dict[str, int]:
        """Where the policy puts experts, over the members less `without` (a decommission); `base`:
        by the ring or board plan alone, without the co-activation homes."""
        r = await self._front("coord_homes", {"eids": None if eids is None else list(eids),
                                              "without": sorted(without), "base": bool(base)})
        return {e: int(n) for e, n in r.get("homes", {}).items()}

    async def top_up_replicas(self) -> int:
        """Experts with fewer copies than they want get more (the front's top_up)."""
        await self.push_policy()
        return int((await self._front("coord_top_up", {}, timeout=MOVE_TIMEOUT_S)).get("added", 0))

    async def reconcile(self, passes: int = 3) -> int:
        """Move every single-copy expert whose home changed (the front's reconcile)."""
        await self.push_policy()
        return int((await self._front("coord_reconcile", {"passes": passes}, timeout=MOVE_TIMEOUT_S)).get("moved", 0))

    async def retire_surplus(self, short_only: bool = False) -> tuple[str, int] | None:
        """Retire one copy beyond what its expert wants (node._mesh_retire_one): the front
        picks it and retires it through the clone cool-down's path. -> the copy, once retired."""
        c = (await self._front("coord_retire_surplus", {"short_only": bool(short_only)},
                               timeout=MOVE_TIMEOUT_S)).get("copy")
        return (str(c[0]), int(c[1])) if c else None

    async def op_graph_state(self, p):
        r = await self._front("coord_graph_state", {})
        r.pop("ok", None)
        return {**r, "zones": ((await self.plan() or {}).get("zones") if self.placement == "board" else None)}

    async def op_graph_plan(self, p):
        """Plan now (force=true: even with fewer tokens than graph_min_tokens); with wait=true, also
        make every move before answering; rounds=N (with wait): plan again after each round's moves."""
        p = p if isinstance(p, dict) else {}
        await self.push_policy()
        timeout = float(p.get("timeout", 600)) + 120.0 if p.get("wait") else 120.0
        r = await self._front("coord_graph_plan", p, timeout=timeout)
        r.pop("ok", None)
        return r

    # -- lifecycle ------------------------------------------------------------
    async def start(self) -> None:
        await self.attach()
        await self.dashboard.start()
        self._tasks.append(asyncio.ensure_future(self._loop()))
        t0 = time.time()
        while len(self.node.members) < self.node.cfg.assign_after and time.time() - t0 < 60:
            await asyncio.sleep(0.5)
        await asyncio.sleep(1.0 if self.node.cfg.assign_after > 1 else 0)   # let the view settle
        await self.assign()

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await self.dashboard.stop()
        try:
            await self._front("coordinator_stop", {})     # the last route rows reach the disk
        except Exception as e:
            log.debug("coordinator stop: %s", e)

    # -- the front's registry (coordinator.rs) -------------------------------------------------
    async def _front(self, op: str, payload: dict, timeout: float = 30.0) -> dict:
        return await self.node._front({"op": op, **payload}, timeout=timeout)

    async def attach(self) -> None:
        """Start the front's coordinator (again, after the front restarted): the registry at
        <node dir>/registry.json, lease keeping, invalidations and moves. Its routes come back as
        this node's first copy, and the members go to it at once."""
        cfg = self.node.cfg
        r = await self._front("coordinator", {
            "node_id": self.node.node_id, "path": os.path.join(self.node.dir, "registry.json"),
            "lease_ttl_s": float(getattr(cfg, "lease_ttl_s", 6.0)),
            "hold_s": float(getattr(cfg, "lease_hold_s", 15.0))})
        self.registry = Routes()
        self.registry.apply(r)
        self._policy_sent = {}
        self.attached = True
        await self.push_policy()

    def _record(self, e: dict) -> None:
        """An event the front's coordinator reports."""
        self.events.append(e)
        self.counters[e.get("kind")] += 1
        log.info("%s %s", e.get("kind"), {k: v for k, v in e.items() if k not in ("t", "kind")})

    def _took(self, eid: str, r: dict) -> None:
        """What one of this node's changes did: its events, quiet counts and the route now."""
        for e in r.get("events") or ():
            self._record(e)
        self.counters.update(r.get("counts") or {})
        if r.get("route") is not None:
            self.registry.put(eid, r["route"])

    async def front(self, op: str, p: dict):
        """What the front's coordinator tells this node over the bridge (ShardNode._front_op)."""
        if op == "front_routes":
            self.registry.apply(p)
            for e in p.get("events") or ():
                self._record(e)
            self.counters.update(p.get("counts") or {})
            return {"ok": True}
        raise ValueError(f"unknown op {op}")

    def event(self, kind: str, **kv) -> None:
        e = {"t": round(time.time(), 2), "kind": kind, **kv}
        self.events.append(e)
        self.counters[kind] += 1
        log.info("%s %s", kind, kv)

    async def node_control(self, nid: int, op: str, payload=None, timeout: float = 60.0):
        if op in MODEL_OPS and nid in mm.foreign_of(self.node):     # that id is its own model's expert
            raise ValueError(f"{op}: node {nid} runs another model")
        if op in MODEL_OPS and getattr(self.node, "model_id", None):      # whose experts the order is about
            payload = {**(payload or {}), "model_id": self.node.model_id}
        if nid == self.node.node_id:
            from .node import HOSTING_OPS
            if op in HOSTING_OPS:                                       # brahma-expertd's (hosting.rs)
                return await self.node.hosting_order(op, payload or {}, timeout=timeout)
            return await getattr(self.node, f"op_{op}")(payload or {})
        return await control(self.node.stub_for(nid), op, payload, timeout=timeout)

    # -- placement (the front's: policy.rs, coordinator/placer.rs) -------------------------------
    async def assign(self, payload=None) -> dict:
        """Blank slate: the front places every expert (homes and replicas), then the model goes
        into the hexastore as a graph."""
        if self.assigned:
            return {"assigned": True}
        await self.push_policy()
        r = await self._front("coord_assign", {}, timeout=MOVE_TIMEOUT_S)
        self.registry.apply(r.get("snapshot") or {})
        self.assigned = True
        await self.push_policy()
        if self.node.cfg.model_graph != "off":
            self._tasks.append(asyncio.ensure_future(self.ingest_model_graph()))
        return {"assigned": True}

    async def op_hot_replicas(self, p):
        """--hot-expert-copies: the front marks the experts firing on half their layer's tokens
        hot and gives them their extra copies (coordinator/graph.rs refresh_hot)."""
        await self.push_policy()
        r = await self._front("coord_hot", {"force": bool(isinstance(p, dict) and p.get("force"))},
                              timeout=MOVE_TIMEOUT_S)
        r.pop("ok", None)
        return r

    # -- control loop -----------------------------------------------------------
    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(self.pcfg.tick_s)
            try:
                await self.push_policy()           # the front keeps leases and placement on its own beat
                r = await self._front("coord_reports", {})       # the members' reports (telemetry.rs)
                self.fresh = {int(n): t for n, t in (r.get("reports") or {}).items()}
                if self.assigned:                      # plasticity reads them there (plasticity.rs)
                    r = await self._front("coord_telemetry", {})
                    self.clones = r.get("clones") or {}
                self.snapshot = await self.op_state()
                if self.node.on_changed:
                    was, self.shown = self.shown, state_key(self.snapshot)
                    if was != self.shown:
                        for f in self.node.on_changed:
                            f()
                if self._mgraph_ctx and time.time() - self._placement_sync_at > 5:
                    self._placement_sync_at = time.time()
                    await self.sync_placement_facts()
            except Exception:
                log.exception("control loop")

    def _fresh(self) -> dict[int, dict]:
        return self.fresh

    # -- ops ----------------------------------------------------------------------
    async def handle(self, op: str, p: dict):
        if op in Coordinator.FRONT_OPS:                 # the front's registry answers
            return (await self._front("coord_call", {"call": op, "payload": p}))["result"]
        return await getattr(self, f"op_{op}")(p)

    async def op_assign(self, p):
        return await self.assign()

    async def op_set_plasticity(self, p):
        self.plasticity = bool(p.get("plasticity", self.plasticity))
        self.homeostasis = bool(p.get("homeostasis", self.homeostasis))
        for k, v in p.get("config", {}).items():
            setattr(self.pcfg, k, v)
        await self.push_policy()
        return {"plasticity": self.plasticity, "homeostasis": self.homeostasis}

    async def op_reset_all_stats(self, p):
        await asyncio.gather(*(self.node_control(n, "reset_stats") for n in list(self.node.members)))
        return {"ok": True}

    async def op_bench(self, p):
        """Run `sessions` concurrent generations spread over token nodes: members this node trusts
        only (privacy.Trust). A prompt is interactive work, so it never goes to a public or other
        untrusted member, even when `via` names one; those are listed in `refused_via`."""
        members = sorted(self.node.members)
        via = p.get("via") or members
        via = [n for n in via if n in self.node.members]
        refused = [n for n in via if not self.node.trust.trusted(n)]
        via = [n for n in via if n not in refused]
        if not via:
            raise PermissionError(f"bench: no trusted token node (refused {refused[:8]})")
        prompts = p["prompts"]
        await asyncio.gather(*(self.node_control(n, "warm_routes") for n in via), return_exceptions=True)
        sessions = int(p.get("sessions", 16))
        sem = asyncio.Semaphore(int(p.get("concurrency", sessions)))

        async def one(i):
            async with sem:
                return await self.node_control(via[i % len(via)], "run_session", {
                    "prompt": prompts[i % len(prompts)], "max_new": p.get("max_new", 8), "seed": i}, timeout=600)
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(sessions)), return_exceptions=True)
        wall = time.perf_counter() - t0
        ok = [r for r in results if isinstance(r, dict)]
        errors = [str(r)[:160] for r in results if not isinstance(r, dict)]
        lat = sorted(x for r in ok for x in r["token_latency_s"])
        new = sum(r["new_tokens"] for r in ok)
        proc = sum(r["new_tokens"] + r["prompt_tokens"] for r in ok)
        out = {"label": p.get("label", ""), "nodes": len(members), "token_nodes": len(via), "sessions": sessions,
               "refused_via": refused,
               "ok": len(ok), "errors": errors[:3], "wall_s": round(wall, 3),
               "tokens_per_s": round(new / wall, 2) if wall else 0,
               "processed_tokens_per_s": round(proc / wall, 2) if wall else 0,
               "p50_ms": round(lat[len(lat) // 2] * 1e3, 1) if lat else None,
               "p95_ms": round(lat[int(len(lat) * 0.95)] * 1e3, 1) if lat else None,
               "mean_ms": round(statistics.mean(lat) * 1e3, 1) if lat else None,
               "ttft_ms": round(statistics.mean(r["ttft_s"] for r in ok) * 1e3, 1) if ok else None,
               "sample": ok[0]["text"] if ok else None, "t": time.time()}
        self.bench_results.append(out)
        return out

    # -- the model as a graph ------------------------------------------------------
    async def _chats_quiet(self, quiet_s: float) -> None:
        """Return once no chat has run or waited on this node for `quiet_s` seconds. The first reply
        after a start is the one a person judges the node by: background work waits for it."""
        since = time.monotonic()
        while time.monotonic() - since < quiet_s:
            await asyncio.sleep(min(1.0, quiet_s))
            if (await self.node.expertd.status()).get("chatting"):
                since = time.monotonic()

    async def ingest_model_graph(self) -> None:
        from . import model_graph as mg
        st = self.mgraph
        try:
            st.update(phase="waiting for the view to settle", t0=time.time())
            stable_since, fp = time.time(), None
            while time.time() - stable_since < 4 or len(self.node.members) < self.node.cfg.assign_after:
                cur = (self.node.ring.fingerprint(), tuple(sorted(self.node.members)))
                if cur != fp:
                    fp, stable_since = cur, time.time()
                await asyncio.sleep(0.5)
            tok = await self.node.engine.load()
            st.update(phase="waiting for the chats to go quiet")
            await self._chats_quiet(self.node.cfg.model_graph_quiet_s)
            st.update(phase="loading token-node state")
            from .weights import read_dense
            arch = self.node.spec.arch                       # the token loop is the front's: read the
            dense = await asyncio.to_thread(read_dense, self.node.spec.source_dir, True)  # tensors mapped
            m = mg.slug(arch.name or self.node.spec.name)
            try:                                # speech models and services (docs/voice.md)
                from . import capabilities
                from .senses import graph as sg
                extra = (await asyncio.to_thread(sg.static_facts)
                         if capabilities.enabled("perception.hearing") else [])
            except Exception:
                log.exception("speech graph facts")
                extra = []
            async def write(rows):
                await self.node.store("store_write", add=rows)
            res = await mg.ingest(write, self.node.cfg.replication, arch, dense, tok, m, status=st,
                                  source_dir=self.node.spec.source_dir, extra=extra)
            self._mgraph_ctx = {"m": m, "reasoner": res["reasoner"], "abox": res["abox"], "arch": arch}
            await self.sync_placement_facts()
            self.event("MODEL_GRAPH", model=m, facts=res["facts"], vertices=res["vertices"],
                       seconds=res["seconds"])
            try:                                # the models catalog (brahma/catalog.py) reads it back
                from . import catalog, version
                await asyncio.to_thread(catalog.record_ingest, self.node.spec.source_dir,
                                        {k: v for k, v in res.items() if k not in ("reasoner", "abox")},
                                        len(extra), version.describe().get("software"))
            except Exception:
                log.debug("catalog ingest record", exc_info=True)
        except Exception as e:
            log.exception("model graph ingest")
            st.update(phase="error", error=f"{type(e).__name__}: {e}")

    async def sync_placement_facts(self) -> None:
        """Keep hostedOn / onBoard / kernel facts equal to the registry and telemetry."""
        from .model_graph import placement_facts
        ctx = self._mgraph_ctx
        state = await self.op_state()
        want = placement_facts(state, ctx["m"], self.node.node_id)
        from . import (
            capabilities,  # speech, eyes and any other capability's facts, while on
        )
        want |= capabilities.graph_facts(self.node.node_id, state)
        add, drop = sorted(want - self._placement_facts), sorted(self._placement_facts - want)
        if add or drop:
            await self.node.store("store_write", add=add, drop=drop)
        self._placement_facts = want
        if add or drop:
            self.mgraph["placement_facts"] = len(want)
            self.mgraph["placement_changes"] = self.mgraph.get("placement_changes", 0) + len(add) + len(drop)

    async def op_graph_query(self, p):
        """Pattern match or describe against the sharded hexastore; prove with the reasoner."""
        from .model_graph import pick_index
        limit = int(p.get("limit", 200))
        if p.get("prove"):
            ctx = self._mgraph_ctx
            if not ctx:
                return {"error": "model graph not ingested yet", "status": self.mgraph}
            ind, cls = p["prove"]
            abox = ctx["abox"] + sorted(self._placement_facts)
            return ctx["reasoner"].prove(abox, ind, cls)
        if p.get("describe"):
            e = p["describe"]
            out = (await self.node.store("store_scan", scans=[["spo", e, None]]))["rows"]
            inc = (await self.node.store("store_scan", scans=[["ops", e, None]]))["rows"]
            return {"entity": e, "out": out[:limit], "in": inc[:limit], "out_total": len(out), "in_total": len(inc)}
        s, pr, o = (p.get(k) or None for k in ("s", "p", "o"))
        perm, lead, second = pick_index(s, pr, o)
        rows = (await self.node.store("store_scan", scans=[[perm, lead, second]]))["rows"]
        rows = [t for t in rows if (not s or t[0] == s) and (not pr or t[1] == pr) and (not o or t[2] == o)]
        return {"index": perm, "total": len(rows), "rows": rows[:limit]}

    async def op_graph_status(self, p=None):
        return {k: v for k, v in self.mgraph.items()}

    def _expert_view(self) -> tuple[dict[str, list[int]], int]:
        """op_state's expert -> live hosts map and version sum, rebuilt only when the registry's
        live routes change (they come back as the same object until then)."""
        live = self.registry.live_routes()
        if self._view is None or self._view[0] is not live:
            self._view = (live, {e: hs for e, (_, hs) in live.items()}, sum(v for v, _ in live.values()))
        return self._view[1], self._view[2]

    async def op_state(self, p=None):
        experts, versions = self._expert_view()
        fresh = self._fresh()
        own = self.node.ring.ownership()
        nodes = []
        for nid, m in sorted(self.node.members.items()):
            t = fresh.get(nid, {})
            nodes.append({"node_id": nid, "board": m["board"], "tier": m["tier"], "capacity": m["capacity"],
                          "ring_share": round(own.get(nid, 0), 4),
                          **{k: t.get(k) for k in ("status", "inflight", "busy", "pressure", "idle_s", "served",
                                                   "resident", "max_ram_experts", "kernel", "lru", "tokens_generated",
                                                   "token_p50_ms", "token_p95_ms", "int4_mae",
                                                   "bytes_by_encoding", "bytes_by_link", "handoff", "rejected",
                                                   "label", "ram_gb", "rss_mb", "refused_peers", "net", "net_live", "senses", "generate",
                                                   "geo", "cores", "emulated",
                                                   "devices")},      # paired phones and tablets: counts only
                          # the machine it runs on (profiler.hardware()): the live view and /network show it
                          "hw": (t.get("profile") or {}).get("hw") if isinstance(t.get("profile"), dict) else None,
                          "software": m.get("software") or t.get("software"),     # from beacons / peer records
                          "protocol": m.get("protocol") or t.get("protocol"),
                          "hosted": len(t.get("hosted", [])),
                          # this node's measured round trip to it (federated peers; None: board constants)
                          "route_rtt_ms": self.node._route_rtt(nid),
                          "live_rtt_ms": self.node.routing.estimate(nid) if m.get("key") else None})
        return {"t": time.time(), "epoch": self.node.view_epoch, "ring": self.node.ring.fingerprint(),
                "nodes": nodes, **self.node.version_info(),
                "experts": experts, "versions": versions,
                "leases": self.registry.lease_status(time.time()),
                "clones": self.clones,
                "counters": dict(self.counters), "events": list(self.events)[-60:],
                "bench": self.bench_results[-20:], "plasticity": self.plasticity,
                "homeostasis": self.homeostasis,
                "graph": {k: v for k, v in self.mgraph.items() if k in
                          ("phase", "model", "facts", "facts_written", "vertices", "placement_facts", "seconds")}}
