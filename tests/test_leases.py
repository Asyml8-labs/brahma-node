# SPDX-License-Identifier: AGPL-3.0-only
"""Leases that survive load (AWS round 4, 2026-11-15), the node's side.

At 24 nodes under load chats failed with "experts [...] unavailable after retries": lease state
was one JSON row per (expert, host) in SQLite, renewed, scanned and pruned on the coordinator's
event loop (the coordinator is a token node too), and each expired expert was broadcast serially
inside the control loop. A loop stall let leases lapse, which emptied routes and started full
migrations. Now one soft lease per host, digest renewals, batched invalidations, suspicion before
re-homing and the two-phase moves run in the coordinator's front, brahma-expertd (registry.rs,
leases.rs, coordinator.rs; their tests, the #66 scenarios among them, are
native/dataplane/tests/coordinator.rs). Here: the hosts' heartbeat and route updates, and the
coordinator node's side of the front: its copy of the routes, the news it acts on (re-homes,
top-ups, clones of a dead host), the calls it makes for the front and the policy of its moves."""
import asyncio
import time
from collections import Counter, deque
from types import SimpleNamespace

import pytest

from brahma.config import PlasticityConfig
from brahma import coordinator as coord_mod
from brahma.coordinator import Coordinator, Routes
from brahma.routing import hosted_digest
from routekit import FakeFront, put

TTL = 6.0


# -- the host: heartbeat and route updates ------------------------------------------------------

async def _beats(monkeypatch, replies, n=4, hosted=None):
    from brahma.node import ShardNode
    calls, sleeps, real = [], [], asyncio.sleep
    replies = list(replies)

    async def call_coordinator(op, payload, timeout):
        calls.append((op, dict(payload), timeout))
        r = replies.pop(0) if replies else {"drop": []}
        if isinstance(r, Exception):
            raise r
        return r

    async def fake_sleep(d):
        sleeps.append(d)
        if len(sleeps) > n:
            raise asyncio.CancelledError
        await real(0)
    async def unhost(eids):                       # brahma-expertd forgets the dropped leases (ShardNode._unhost)
        for e in eids:
            node.hosted.pop(e, None)
    node = SimpleNamespace(cfg=SimpleNamespace(lease_ttl_s=TTL), hosted=hosted or {"L0.E1": "active"}, node_id=2,
                           telemetry=lambda: {"t": 1}, call_coordinator=call_coordinator, _unhost=unhost)
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    with pytest.raises(asyncio.CancelledError):
        await ShardNode._heartbeat(node)
    return calls, sleeps


async def test_heartbeat_sends_the_list_once_then_digests(monkeypatch):
    calls, sleeps = await _beats(monkeypatch, [{"drop": []}] * 2 + [{"drop": [], "resend": True}])
    assert "experts" in calls[0][1] and "telemetry" not in calls[1][1]
    assert "experts" not in calls[1][1] and calls[1][1]["digest"] == hosted_digest(["L0.E1"])
    assert sleeps[3] == 0.0 and "experts" in calls[3][1]          # asked for it: the list goes at once
    assert all(t == TTL for *_, t in calls)                      # a whole lease to answer


async def test_heartbeat_retries_a_failed_renewal_quickly_and_keeps_its_cadence(monkeypatch):
    calls, sleeps = await _beats(monkeypatch, [ConnectionError("busy"), {"drop": []}], n=3)
    assert sleeps[0] == TTL / 3 and sleeps[1] <= 0.5 and TTL / 3 - 0.5 < sleeps[2] <= TTL / 3


async def test_invalidate_routes_applies_well_formed_updates_and_skips_the_rest():
    from brahma.node import MAX_INVALIDATIONS, ShardNode
    got = []
    node = SimpleNamespace(routing=SimpleNamespace(invalidate=lambda e, v, h: got.append((e, v, h)) or True))
    r = await ShardNode.op_invalidate_routes(node, {"routes": [
        ["L0.E1", 3, [2, 3], "PRUNE"], ["../etc", 1, [2], "x"], ["L0.E2", True, [2], "x"],
        ["L0.E3", 2, ["2"], "x"], "junk", ["L0.E4", 2, [4], "RECOVER"]]})
    assert r == {"applied": 2, "skipped": 4} and got == [("L0.E1", 3, [2, 3]), ("L0.E4", 2, [4])]
    with pytest.raises(ValueError):
        await ShardNode.op_invalidate_routes(node, {"routes": [[]] * (MAX_INVALIDATIONS + 1)})


def test_federated_sessions_report_only_for_themselves_and_take_routes_only_from_their_coordinator():
    from brahma.node import ShardNode
    node = SimpleNamespace(coordinator=object(), members={5: {}}, _session_caller=lambda md: 5,
                           _followed_coordinator=lambda: 1)
    ShardNode._authorize_federated(node, "renew", {"node_id": 5}, {})
    with pytest.raises(PermissionError):
        ShardNode._authorize_federated(node, "renew", {"node_id": 6}, {})
    # node_report is the front's (server.rs: a member's own id only, tests in native/dataplane)
    with pytest.raises(PermissionError):
        ShardNode._authorize_federated(node, "node_report", {"node_id": 5}, {})
    with pytest.raises(PermissionError):
        ShardNode._authorize_federated(node, "invalidate_routes", {"routes": []}, {})


async def test_heartbeat_sends_the_full_list_after_a_failure(monkeypatch):
    """The coordinator role may have moved: the new one needs the list."""
    ok = {"drop": []}
    calls, _ = await _beats(monkeypatch, [ok, ok, KeyError("experts"), ok], n=4)
    assert "experts" not in calls[1][1] and "experts" in calls[3][1]
    assert all("telemetry" not in p for _, p, _ in calls)



def test_the_hold_is_configurable_and_longer_than_a_lease():
    from brahma.config import NodeConfig
    cfg = NodeConfig(node_id=1)
    assert cfg.lease_hold_s > cfg.lease_ttl_s          # the front's beat (leases.rs LEASE_BEAT_S) is a cargo test's


# -- the coordinator node's copy of the front's routes ------------------------------------------------

def test_a_route_never_goes_back_to_an_older_version():
    r = Routes()
    r.put("L0.E1", [3, [2, 3], 2])
    first = r.live_routes()
    r.put("L0.E1", [2, [9], 9])                       # a late reply to an older change
    assert r.get("L0.E1").hosts == [2, 3] and r.live_routes() is first
    r.put("L0.E1", [3, [2], 2])                       # the same version, as the front's push restates it
    assert r.get("L0.E1").hosts == [2] and r.live_routes() is not first
    r.put("L0.E2", "junk")
    assert r.get("L0.E2") is None
    r.apply({"routes": {"L0.E0": [1, [1], 1]}, "held": ["L0.E0"],
             "leases": {"suspect_since": {"4": time.time() - 2.0}, "hold_s": 15.0}})
    assert [x.expert_id for x in r.all()] == ["L0.E0", "L0.E1"] and r.held == {"L0.E0"}
    assert r.hosted_counts() == Counter({1: 1, 2: 1})
    st = r.lease_status(time.time())
    assert list(st["suspect"]) == [4] and st["suspect"][4] >= 2.0 and st["hold_s"] == 15.0
    r.apply({"routes": {}})                            # a push without these keys keeps them
    assert r.held == {"L0.E0"} and 4 in r.suspect_since


def _coordinator(members=(1, 2, 3), replicas=1):
    c = object.__new__(Coordinator)
    cfg = SimpleNamespace(lease_ttl_s=TTL, lease_hold_s=15.0, expert_replicas=replicas)
    cfg.trusted_edge_layers = 0
    c.node = SimpleNamespace(cfg=cfg, node_id=1, members={n: {"board": 1, "capacity": 1.0} for n in members},
                             telemetry=lambda: {}, view_epoch=1,
                             spec=SimpleNamespace(name="tiny-moe", layers=1, expert_ids=["L0.E1", "L0.E2"]),
                             trust=SimpleNamespace(trusted=lambda n: n != 9,
                                                   untrusted_in=lambda ms: frozenset({9}) & frozenset(ms)))
    c.registry = Routes()
    c.node.on_changed, c.snapshot = (), {}                  # no page is listening
    c.pcfg = PlasticityConfig(tick_s=0.01)
    c.fresh, c.counters, c.events = {}, Counter(), deque(maxlen=50)
    c.pending, c.assigned, c.plasticity, c.homeostasis, c._mgraph_ctx = set(), False, False, False, None
    c.clones = {}
    c._policy_sent, c._models_sent, c.placement = {}, None, "ring"
    c._bg, c._tasks, c.attached = set(), [], True
    return c, FakeFront(c)


async def _settled(c):
    for _ in range(50):
        if not c._bg:
            return
        await asyncio.sleep(0.01)


async def test_the_fronts_news_lands_in_the_copy():
    """The front's pushes: routes, events and counts. (Its re-homing of experts with no live copy
    left, and the top-up after a host died: native/dataplane/tests/placer.rs.)"""
    c, front = _coordinator()
    put(c, "L0.E1", [2, 4])
    put(c, "L0.E2", [4])
    r = await c.front("front_routes", {
        "routes": {"L0.E1": [2, [2], None], "L0.E2": [2, [], None]},
        "events": [{"t": 1, "kind": "LEASE_EXPIRED", "host": 4, "why": "refuses connections"}],
        "counts": {"PRUNE": 2}})
    await _settled(c)
    assert r == {"ok": True}
    assert c.counters["LEASE_EXPIRED"] == 1 and c.counters["PRUNE"] == 2
    assert front.moves() == []                                  # the front re-homes, not the node
    assert c.registry.get("L0.E2").live_hosts() == []
    assert c.registry.get("L0.E1").live_hosts() == [2]


async def test_the_front_tells_the_node_only_its_routes():
    c, _ = _coordinator()
    for op in ("front_call", "front_probe", "front_nonsense"):          # the front dials members itself
        with pytest.raises(ValueError):
            await c.front(op, {})


async def test_the_policy_goes_to_the_front_only_when_it_changes():
    c, front = _coordinator()
    c.node.members[2]["host"], c.node.members[2]["port"] = "10.0.0.2", 7000
    c.node.members[3].update(host="far.example", port=7000, key="ab")      # a federated member: no probe
    await c.push_policy()
    await c.push_policy()
    pushes = [p for op, p in front.calls if op == "coord_policy"]
    assert len(pushes) == 1
    m = pushes[0]["members"]
    assert sorted(m) == ["1", "2", "3"] and m["2"]["addr"] == "10.0.0.2:7000" and m["3"]["addr"] is None
    assert m["3"]["key"] == "ab" and m["1"]["trusted"] and pushes[0]["models"][""]["ids"] == ["L0.E1", "L0.E2"]
    c.node.members[9] = {"board": 1, "capacity": 1.0}
    await c.push_policy()                                       # only what changed goes
    assert len([1 for op, _ in front.calls if op == "coord_policy"]) == 2
    last = front.calls[-1][1]
    assert set(last) == {"members"} and last["members"]["9"]["trusted"] is False


async def test_routing_and_heartbeats_reaching_the_node_go_to_the_front():
    c, front = _coordinator()
    put(c, "L0.E1", [2])
    assert await c.handle("route_get", {"expert_id": "L0.E1"}) == {"version": 1, "hosts": [2]}
    assert front.calls[-1] == ("coord_call", {"call": "route_get", "payload": {"expert_id": "L0.E1"}})
    assert await c.handle("renew", {"node_id": 2, "digest": hosted_digest(["L0.E1"])}) == {"drop": []}


# -- task refs, single-flight rebalance, peer pids ------------------------------------------------------

async def test_spawned_tasks_are_held_and_their_errors_logged(caplog):
    from brahma.aiotasks import spawn
    refs = set()

    async def boom():
        raise RuntimeError("lost")
    t = spawn(boom(), refs, "boom")
    assert t in refs
    await asyncio.sleep(0.01)
    assert refs == set() and "background task boom failed" in caplog.text


# -- load-aware replica choice (routing.py, the token loop) ----------------------------------------------------------------------------

def _rc(trust=None):
    from brahma.routing import RoutingClient
    rc = RoutingClient(1)
    for h, t in (trust or {}).items():
        rc.set_trust(h, t)
    return rc


def test_power_of_two_choices_steers_away_from_a_host_that_reports_a_queue():
    rc = _rc()
    idle = Counter(rc.choose([2, 3]) for _ in range(400))
    assert min(idle.values()) > 120                         # idle: split as the static weights say
    rc.observe(2, 40, 5.0)
    rc.observe(3, 0, 5.0)
    busy = Counter(rc.choose([2, 3]) for _ in range(400))
    assert busy[3] == 400                                    # a reported queue of 40 decides it
    rc._advance(2.5)                                         # an old report is not used
    assert min(Counter(rc.choose([2, 3]) for _ in range(400)).values()) > 120


def test_an_idle_layer_is_chosen_exactly_as_before():
    """No host reports a queue: the old per-expert weighted draw, not the cover (on an idle mesh
    grouping experts made layers slower)."""
    items = [(i, [2 + i, 2 + (i + 1) % 12]) for i in range(12)]
    a, b = _rc(), _rc()                                      # same node id: the same draws
    for h in range(2, 14):
        a.observe(h, 1, 2.0)                                 # replies came back with shallow queues
    assert a.choose_many(items) == {k: b.choose(hs) for k, hs in items}    # b knows of no queue at all
    assert [a.choose(hs) for _, hs in items] == [b.choose(hs) for _, hs in items]


def test_a_busy_layer_is_covered_with_fewer_hosts_but_not_onto_a_busy_one():
    rc = _rc()
    # 12 experts, two copies each on a ring of 12 hosts (2..13): e_i on hosts i and i+1
    items = [(i, [2 + i, 2 + (i + 1) % 12]) for i in range(12)]
    for h in range(2, 13):
        rc.observe(h, 0, 1.0)                                # 1 ms an expert, under the 2 ms round trip
    rc.observe(13, 50, 5.0)                                  # one host has a queue: load-aware from here
    plan = rc.choose_many(items)
    assert all(plan[k] in hs for k, hs in items)
    assert len(set(plan.values())) <= 8 and 13 not in plan.values()   # 6 is the best cover, ~9.5 one by one
    rc.observe(13, 0, 1.0)                                   # 13 is idle again...
    for h in range(2, 14, 2):                                # ...and every even host is swamped
        rc.observe(h, 50, 5.0)
    plan = rc.choose_many(items)
    assert all(plan[k] % 2 == 1 for k, _ in items)           # each expert has an idle copy: it gets it


def test_choose_many_falls_back_when_every_copy_is_refused():
    rc = _rc(trust={9: 0.0})
    plan = rc.choose_many([("a", [9]), ("b", [2, 9])])
    assert plan == {"a": None, "b": 2}


