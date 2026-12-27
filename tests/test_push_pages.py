# SPDX-License-Identifier: AGPL-3.0-only
"""The pages hear "something changed" from the node instead of asking on a timer (pages/applive.js)."""
import asyncio
import http.client
import json
import pathlib
import re
import socket
import types

import pytest

from brahma.config import PlasticityConfig
from brahma import coordinator, node as node_mod
from brahma import pages
from brahma.dashboard import Dashboard
from conftest import local_key
from test_media import FakeCoord

APPLIVE = (pathlib.Path(__file__).resolve().parents[1] / "native/dataplane/src/pages/applive.js").read_text().split("\n", 1)[1]


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Stream:
    """One open /api/activity stream."""

    def __init__(self, port, path, headers=None):
        self.c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.c.request("GET", path, headers=local_key(port) if headers is None else headers)
        self.r = self.c.getresponse()
        self.status = self.r.status
        if self.status == 200:
            assert self.r.readline() == b": connected\n" and self.r.readline() == b"\n"

    def event(self):
        line = self.r.readline()
        assert self.r.readline() == b"\n"
        return json.loads(line[6:])


async def _dash():
    coord = FakeCoord()
    port = _port()
    d = Dashboard(coord, port)
    await d.start()
    return coord, d, port


def _fire(node):
    for f in node.on_changed:
        f()


async def test_both_streams_say_changed_and_nothing_else():
    coord, d, port = await _dash()
    try:
        for path in ("/api/activity?only=state", "/api/activity"):
            s = await asyncio.to_thread(Stream, port, path)
            _fire(coord.node)
            assert await asyncio.to_thread(s.event) == {"type": "changed"}, path
            s.c.close()
    finally:
        await d.stop()


async def test_a_state_stream_turns_no_chat_events_on():
    """The front sends the chat's events here (front_activity) only while a full stream listens:
    a state-only stream asks for none, so a chat runs with no probe for it."""
    coord, d, port = await _dash()
    try:
        async def listening():
            await asyncio.sleep(0.3)                    # tell_listening runs on the loop
            return d.front._listening
        s = await asyncio.to_thread(Stream, port, "/api/activity?only=state")
        _fire(coord.node)
        assert await asyncio.to_thread(s.event) == {"type": "changed"} and await listening() is None
        full = await asyncio.to_thread(Stream, port, "/api/activity?lens=3")
        assert await listening() == 3
        full.c.close()
        s.c.close()
    finally:
        await d.stop()


async def test_a_burst_leaves_at_most_one_event_waiting(monkeypatch):
    import queue

    import brahma.dashboard as dm
    made = []

    class Q(queue.Queue):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

        def get(self, *a, **k):              # a page that reads nothing
            import time
            time.sleep(1)
            raise queue.Empty
    coord, d, port = await _dash()
    monkeypatch.setattr(dm.queue, "Queue", Q)
    try:
        s = await asyncio.to_thread(Stream, port, "/api/activity?only=state")
        for _ in range(500):
            _fire(coord.node)
        assert made[-1].qsize() == 1
        s.c.close()
    finally:
        await d.stop()


async def test_the_state_stream_needs_this_machines_key_and_stop_unhooks():
    coord, d, port = await _dash()
    try:
        assert len(coord.node.on_changed) == 1
        s = await asyncio.to_thread(Stream, port, "/api/activity?only=state", {})
        assert s.status == 401
    finally:
        await d.stop()
    assert coord.node.on_changed == ()


def _snap(**node):
    return {"t": 1.0, "epoch": 1, "events": [], "nodes": [{"node_id": 1, "served": 5, "idle_s": 1.0, "rss_mb": 10, **node}]}


def test_the_key_ignores_the_clock_and_drift_only():
    k = coordinator.state_key
    assert k(_snap()) == k({**_snap(idle_s=9.0, rss_mb=99, live_rtt_ms=3.2, route_rtt_ms=4, net_live={"2": {}}), "t": 2.0})
    assert k(_snap()) != k(_snap(served=6)) and k(_snap()) != k(_snap(status="HIBERNATING"))
    assert k(_snap()) != k({**_snap(), "epoch": 2}) and k(_snap()) != k({**_snap(), "events": [{"kind": "MOVE"}]})
    lost = [{**_snap(), "leases": {"suspect": s, "hold_s": 15.0}} for s in ({}, {3: 0.4}, {3: 1.4}, {3: 2.0, 4: 0.1})]
    assert k(lost[1]) == k(lost[2])                             # a suspect host only getting older
    assert k(lost[0]) != k(lost[1]) != k(lost[3])               # one more suspect host


async def test_the_control_tick_pushes_only_when_the_state_changed(monkeypatch):
    states = [_snap(), {**_snap(idle_s=2.0), "t": 2.0}, _snap(served=6), _snap(served=6)]
    calls = []
    c = coordinator.Coordinator.__new__(coordinator.Coordinator)
    c.pcfg = PlasticityConfig(tick_s=0)
    c.node = types.SimpleNamespace(node_id=1, telemetry=dict, on_changed=(lambda: calls.append(c.snapshot),))
    c.fresh, c.snapshot, c.shown = {}, {}, {}
    c.assigned, c._mgraph_ctx, c.placement = False, None, "auto"

    async def push_policy():
        return None
    c.push_policy = push_policy

    async def front(op, p=None):
        return {"reports": {}} if op == "coord_reports" else {}
    c._front = front

    async def op_state(p=None):
        if not states:
            raise asyncio.CancelledError
        return states.pop(0)
    c.op_state = op_state
    with pytest.raises(asyncio.CancelledError):
        await c._loop()
    assert [s["nodes"][0]["served"] for s in calls] == [5, 6]      # and each after the new state is in place


def test_a_new_view_pushes(monkeypatch):
    """A member's own pages have no coordinator tick: they hear of joins and leaves from the view."""
    n = node_mod.ShardNode.__new__(node_mod.ShardNode)
    assert n.on_changed == ()
    seen = []
    n.on_changed = (lambda: seen.append(len(n.members)),)
    n.node_id, n.federated, n.members = 1, {}, {1: {"board": 1, "capacity": 1.0}}
    n.ring = node_mod.HashRing({1: 1.0})
    n._sync_routing = lambda: None                   # the router: test_netplace, test_leases
    n._note_numbers = lambda m: None

    def stop(m):
        raise StopIteration
    n._check_vouched = stop
    with pytest.raises(StopIteration):
        n._on_view({"members": {}, "epoch": 2, "leader": 1})
    assert seen == [1]


def test_no_owner_page_fetches_on_its_own_timer():
    EXPLORE = pages.render("/explore")
    GRAPH = pages.render("/graph")
    NETWORK = pages.render("/network")
    VIZ = pages.render("/viz")
    for name, page in {"/": pages.render("/"), "/viz": VIZ, "/explore": EXPLORE, "/graph": GRAPH, "/network": NETWORK}.items():
        assert page.count(APPLIVE) == 1 and "/*APPLIVE*/" not in page, name
        rest = page.replace(APPLIVE, "")
        assert re.search(r"\blive\(\w+(,true)?\)", rest), name
        assert "setInterval(" not in rest and "setTimeout(status" not in rest, name
        assert ("EventSource(" in rest) == ("live(" in rest and ",true)" in rest), name       # one stream per tab
    assert "loadTopo().catch(()=>{}).then(()=>live(" in VIZ          # its first look finds the layout already read
