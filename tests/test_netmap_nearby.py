# SPDX-License-Identifier: AGPL-3.0-only
"""The Nodes and Links tabs on a node that follows another's mesh: the other computers' details, how long each takes
to answer, and which of the owner's computers have not joined, and why (28 Dec 2026: two Macs of three listed, the
other one as "unknown hardware")."""
import asyncio
from types import SimpleNamespace

from test_netmap import fake_node

from brahma import netmap
from brahma.coordinator import Coordinator
from brahma.dashboard import MemberConsole
from brahma.identity import ring_id
from brahma.netmap import nearby

IO, PHOBOS, OTHER = "11" * 32, "22" * 32, "33" * 32
ME = "44" * 32


def device(key, name, **kw):
    return {"public_key": key, "name": name, "platform": "macos", "online": True, "this": False, **kw}


def heard(key, name, **kw):
    return {"key": key, "name": name, "host": "192.168.1.9", "same_mesh": False, "tries": 0, "why": None, **kw}


def test_a_computer_that_did_not_join_is_listed_with_the_reason():
    members = {ring_id(ME): {}, ring_id(IO): {}}
    devices = [device(ME, "Studio", this=True), device(IO, "Io"), device(PHOBOS, "Phobos")]
    lan = {"on": True, "found": [heard(IO, "Io", same_mesh=True),
                                 heard(PHOBOS, "phobos.local", tries=397, why="it closed the connection")]}
    (row,) = nearby.absent(members, devices, lan)
    assert (row["title"], row["host"], row["mine"]) == (f"Phobos ({ring_id(PHOBOS)})", "192.168.1.9", True)
    assert row["why"] == "Tried 397 times to connect. Last time, it closed the connection."


def test_every_absent_computer_has_a_reason():
    def why(d, lan):
        return nearby.absent({}, [d], lan)[0]["why"]
    d, on = device(PHOBOS, "Phobos"), {"on": True, "found": []}
    assert "can't hear it" in why(d, on) and "offline" in why({**d, "online": False}, on)
    assert "finding machines is turned off here" in why(d, {"on": False, "why": "finding machines is turned off here"})
    assert "within a minute" in why(d, {"on": True, "found": [heard(PHOBOS, "p")]})
    assert "belongs to this mesh" in why(d, {"on": True, "found": [heard(PHOBOS, "p", same_mesh=True)]})
    (stranger,) = nearby.absent({}, [], {"on": True, "found": [heard(OTHER, "den")]})
    assert stranger["title"] == f"den ({ring_id(OTHER)})" and stranger["mine"] is False and "link it in Settings" in stranger["why"]


def test_a_members_own_row_and_epoch_need_no_coordinator():
    node = fake_node()
    node.telemetry = lambda: {"status": "ACTIVE", "ram_gb": 64, "hosted": ["L0.E0", "L0.E1"]}
    m = netmap.build(node, {}, None, {2: 1.25})
    by = {n["id"]: n for n in m["nodes"]}
    assert (by["n1"]["status"], by["n1"]["ram_gb"], by["n1"]["hosted"]) == ("ACTIVE", 64, 2)
    link = {x["b"]: x for x in m["links"]}
    assert link["n2"]["rtt_ms"] == 1.25 and link["n2"]["answers"] is True
    link = {x["b"]: x for x in netmap.build(node, {}, None, {2: None})["links"]}
    assert link["n2"]["rtt_ms"] is None and link["n2"]["answers"] is False and link["n3"]["answers"] is True


async def test_a_member_reads_the_coordinators_state_once_for_many_looks():
    calls = []

    class Node:
        async def call_coordinator(self, op, payload, timeout):
            calls.append(op)
            return {"epoch": 7, "nodes": [{"node_id": 2, "ram_gb": 64, "route_rtt_ms": 80.0, "live_rtt_ms": 3.0}]}
    c = MemberConsole(Node())
    await asyncio.gather(*(c.refresh() for _ in range(5)))
    assert calls == ["state"] and "state" in Coordinator.OPS
    # the round trips are the coordinator's own, not this node's
    assert c.snapshot == {"epoch": 7, "nodes": [{"node_id": 2, "ram_gb": 64}]} and c.state_error is None


async def test_a_coordinator_that_does_not_answer_leaves_its_reason():
    class Node:
        async def call_coordinator(self, op, payload, timeout):
            raise ConnectionError("no coordinator in the membership view")
    c = MemberConsole(Node())
    await c.refresh()
    assert c.snapshot == {} and c.state_error == "no coordinator in the membership view"


async def test_round_trips_time_lan_members_only(monkeypatch):
    seen = []

    async def control(stub, op, payload=None, timeout=0):
        seen.append((stub, op))
        if stub == 5:
            raise ConnectionError("asleep")
    monkeypatch.setattr(nearby, "control", control)
    node = SimpleNamespace(node_id=1, members={1: {}, 2: {}, 3: {"key": "k"}, 5: {}}, stub_for=lambda n: n)
    trips = nearby.RoundTrips(node)
    ms = await trips.read()
    assert ms[2] >= 0 and ms[5] is None and set(ms) == {2, 5}
    n = len(seen)
    assert await trips.read() is ms and len(seen) == n                 # not again within PING_S
    del node.members[5]
    assert set(await trips.read()) == {2}                              # a changed mesh is timed at once
