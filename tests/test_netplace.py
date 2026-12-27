# SPDX-License-Identifier: AGPL-3.0-only
"""Network calibration feeding routing: synthetic measurements, fallback to today's constants, and
self-reported numbers ignored for routing. The figures themselves are native/dataplane/src/netplace.rs
(its tests); the placement factors and plans they feed are the front's
(native/dataplane/tests/placement.rs)."""
from brahma import _native
from brahma.routing import RoutingClient


def test_the_native_figures_take_python_values():
    """The node passes its own dicts (netprobe.summary, member records): NaN, bools, strings and
    non-dicts are garbage, other keys pass through a light refresh untouched."""
    raw = {"rtt_ms": 12.3456, "jitter_ms": float("nan"), "hops": 7.0, "down_mb_s": -5, "up_mb_s": 1e12,
           "links": True, "gateway_ms": "3", "plan": "hedged", "extra": [1] * 9}
    assert _native.net_compact(raw) == {"rtt_ms": 12.35, "hops": 7}
    assert _native.net_compact(None) == {} and _native.net_compact("junk") == {}
    assert _native.net_sane_ms(120) == 120.0 and _native.net_sane_ms(True) is None
    full = {"rtt_ms": 30.0, "hops": 9, "down_mb_s": 2.0, "up_mb_s": 2.0, "plan": "single", "links": 1}
    light = {"rtt_ms": 31.0, "hops": None, "down_mb_s": 0.0, "up_mb_s": 0.0, "plan": "single", "links": 1}
    assert _native.net_carry_full_probe(full, light) == {**light, "hops": 9, "down_mb_s": 2.0, "up_mb_s": 2.0}
    assert _native.net_carry_full_probe(None, full) == full and _native.net_carry_full_probe(full, "x") == "x"
    assert _native.net_bandwidth_mb_s({"down_mb_s": 5.5, "up_mb_s": 3.333}) == 3.33
    assert _native.net_bandwidth_mb_s({"rtt_ms": 0.5, "down_mb_s": 9e9}) is None


# -- routing ---------------------------------------------------------------------------

def _client(rtt):
    rc = RoutingClient(1)
    rc.set_hosts([(1, 1, 1.0, None, True, None, 0, 1.0, False), (2, 1, 1.0, None, True, None, 0, 1.0, False),
                  (50, 99, 1.0, rtt, False, None, 0, 1.0, False)])
    return rc


def test_link_penalty_uses_measured_rtt_and_falls_back_on_garbage():
    rc = _client(100.0)
    assert rc.link_penalty(50) == 40.0 and rc.link_penalty(2) == 1.0 and rc.link_penalty(1) == 0.8
    for junk in (None, 0.0, -1.0, float("nan"), float("inf"), 1e9):
        assert _client(junk).link_penalty(50) == 4.0       # today's inter-board constant


class _Node:
    """The ShardNode methods routing reads, on a plain object (no sockets)."""
    from brahma.node import ShardNode
    _route_rtt = ShardNode._route_rtt

    def __init__(self, members):
        self.node_id, self.members, self.routing = 1, members, RoutingClient(1)


def test_routing_ignores_self_reported_rtt_and_follows_live_calls():
    claim = {"rtt_ms": 0.1, "down_mb_s": 1e4}
    node = _Node({1: {"board": 1}, 2: {"board": 1, "net_claim": claim},
                  50: {"board": 99, "key": "k", "rtt_ms": 80.0, "net_claim": claim}})
    assert node._route_rtt(2) is None                        # LAN member: board constants
    assert node._route_rtt(50) == 80.0                       # the handshake this node timed, not the claim
    rc = node.routing
    rc.set_hosts([(n, m["board"], 1.0, node._route_rtt(n), not m.get("key"), None, 0, 1.0, False)
                  for n, m in node.members.items()])
    for _ in range(4):
        rc.observe_call(50, 200.0)
    assert rc.estimate(50) is None                           # too few live samples yet
    assert rc.link_penalty(50) == 32.0                       # so the handshake decides
    rc.observe_call(50, 200.0)
    assert rc.estimate(50) == 200.0                          # live calls say it is slower
    assert rc.link_penalty(50, True) == 80.0 and rc.link_penalty(2, True) == 1.0
    rc.observe_call(1, 0.5)                                # calls to itself are not a link
    assert rc.link(1) is None
    for bad in (float("nan"), -4.0, 1e12):
        rc.observe_call(50, bad)
    assert rc.link(50)[2] == 5
    rc._advance(31)                                          # stale: back to the handshake
    assert rc.estimate(50) is None and rc.last_known(50) == 200.0
    assert rc.link_penalty(50) == 32.0 and rc.link_penalty(2) == 1.0


def test_live_stats_list_the_latest_hosts_first():
    rc = RoutingClient(1)
    for h in range(2, 12):
        for _ in range(5):
            rc.observe_call(h, float(h))
        rc._advance(0.5)
    got = rc.live_stats(limit=4)
    assert list(got) == ["11", "10", "9", "8"] and got["11"]["ms"] == 11.0 and got["11"]["used"]


# -- review fixes ------------------------------------------------------------------------

def _rc(live):
    rc = RoutingClient(1)
    rc.set_hosts([(n, 99, 1.0, 20.0, False, None, 0, 1.0, False) for n in (50, 51)])
    for h, ms in live.items():
        for _ in range(5):
            rc.observe_call(h, ms)
    return rc


def test_routing_scores_all_federated_candidates_by_one_measure():
    """Two copies, both 20 ms at the handshake. A has live calls (60 ms), B has none yet: neither
    may look closer just because it has not been measured, so both are scored by the handshake."""
    rc = _rc({50: 60.0})
    assert rc.link_penalty(50) == rc.link_penalty(51) == 8.0
    counts = {50: 0, 51: 0}
    for _ in range(4000):
        counts[rc.choose([50, 51])] += 1
    assert 0.4 < counts[50] / 4000 < 0.6
    rc = _rc({50: 60.0, 51: 200.0})                           # both measured: live latency decides
    assert rc.link_penalty(50, True) == 24.0 and rc.link_penalty(51, True) == 80.0
    counts = {50: 0, 51: 0}
    for _ in range(4000):
        counts[rc.choose([50, 51])] += 1
    assert 0.72 < counts[50] / 4000 < 0.82                    # weights 1/24 : 1/80
    assert _rc({}).link_penalty(50, False) == 8.0 and not _rc({}).alternate("x", 50)


def test_routing_skips_a_far_copy_when_a_near_one_exists():
    rc = RoutingClient(1, far_ms=20.0)
    for _ in range(5):
        rc.observe_call(2, 0.6)
        rc.observe_call(3, 70.0)
    assert {rc.choose([2, 3]) for _ in range(200)} == {2} and rc.far_skips > 0
    assert rc.choose([3]) == 3                       # the only copy is still used
    assert 4 in {rc.choose([2, 4]) for _ in range(200)}   # unmeasured: treated as near until timed
    off = RoutingClient(1, far_ms=0.0)
    for _ in range(5):
        off.observe_call(2, 0.6)
        off.observe_call(3, 70.0)
    assert 3 in {off.choose([2, 3]) for _ in range(200)}


async def test_expired_route_is_served_while_it_refreshes_in_the_background():
    """An expired route must not put a registry round trip into the token step."""
    import asyncio
    calls = []

    async def fetch(eid):
        calls.append(eid)
        await asyncio.sleep(0.05)
        return (2, [3])

    rc = RoutingClient(1, fetch, max_age_s=30.0)
    assert await rc.resolve("L0.E0") == (3, 2) and calls == ["L0.E0"]      # first use: fetched now
    rc._advance(31)
    t0 = asyncio.get_running_loop().time()
    assert await rc.resolve("L0.E0") == (3, 2)                              # stale route, no wait
    assert asyncio.get_running_loop().time() - t0 < 0.02 and rc.stale_served == 1
    await rc.resolve("L0.E0")                                               # one refresh in flight
    await asyncio.sleep(0.1)
    assert calls == ["L0.E0", "L0.E0"] and not rc._refreshing


def test_routing_prefers_a_copy_in_its_own_labelled_zone_before_measuring():
    zones = {1: "use1", 2: "use1", 3: "use2", 4: None}

    def rc(far):
        r = RoutingClient(1, far_ms=far)
        r.set_hosts([(n, 1, 1.0, None, True, z, 0, 1.0, False) for n, z in zones.items()])
        return r
    on = rc(5.0)
    assert {on.choose([2, 3]) for _ in range(100)} == {2}            # no latency known yet
    assert on.choose([3]) == 3                                        # the only copy is still used
    assert 4 in {on.choose([3, 4]) for _ in range(200)}               # no same-zone copy: unchanged
    assert 3 in {rc(0.0).choose([2, 3]) for _ in range(200)}          # far-copy avoidance off: unchanged
