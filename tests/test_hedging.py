# SPDX-License-Identifier: AGPL-3.0-only
"""Hedged expert calls: a late copy is raced by another; first answer wins."""
import asyncio
import time

from brahma.hedging import Hedger
from brahma.routing import RoutingClient


def make_send(delays, results, calls, cancelled):
    async def send(host, items, hedge):
        calls.append((host, [it for it in items], hedge))
        try:
            await asyncio.sleep(delays[host])
        except asyncio.CancelledError:
            cancelled.append(host)
            raise
        for it in items:
            results.setdefault(it, f"out-{it}")      # the same pure result from any copy
    return send


def warm(h, host, ms, n=5):
    for _ in range(n):
        h.observe(host, ms)


def test_late_primary_is_hedged_and_cancelled():
    h = Hedger()
    warm(h, 1, 5.0)
    results, calls, cancelled = {}, [], []
    send = make_send({1: 1.0, 2: 0.005}, results, calls, cancelled)
    t0 = time.perf_counter()
    asyncio.run(h.run_layer({1: ["a", "b"]}, send, lambda it, host: 2, lambda it: it, results))
    assert time.perf_counter() - t0 < 0.2
    assert results == {"a": "out-a", "b": "out-b"}
    assert h.hedges == 1 and cancelled == [1]
    assert calls[1] == (2, ["a", "b"], True)


def test_no_second_copy_means_wait():
    h = Hedger()
    warm(h, 1, 5.0)
    results, calls, cancelled = {}, [], []
    send = make_send({1: 0.05}, results, calls, cancelled)
    asyncio.run(h.run_layer({1: ["a"]}, send, lambda it, host: None, lambda it: it, results))
    assert results == {"a": "out-a"} and h.hedges == 0 and len(calls) == 1


def test_unknown_host_is_not_hedged_until_it_has_a_reply_time():
    h = Hedger()
    results, calls, cancelled = {}, [], []
    send = make_send({1: 0.03, 2: 0.0}, results, calls, cancelled)
    asyncio.run(h.run_layer({1: ["a"]}, send, lambda it, host: 2, lambda it: it, results))
    assert h.hedges == 0 and h.deadline_ms(1) is not None


def test_fast_primary_is_never_hedged():
    h = Hedger()
    warm(h, 1, 20.0)
    results, calls, cancelled = {}, [], []
    send = make_send({1: 0.002, 2: 0.0}, results, calls, cancelled)
    for _ in range(20):
        results.clear()
        asyncio.run(h.run_layer({1: ["a"]}, send, lambda it, host: 2, lambda it: it, results))
    assert h.hedges == 0 and h.batches == 20


def test_hedges_are_capped():
    h = Hedger(share=0.1, burst=1, min_ms=1.0)
    warm(h, 1, 1.0)
    send_results = {}
    calls, cancelled = [], []
    for _ in range(30):
        send_results.clear()
        send = make_send({1: 0.02, 2: 0.0}, send_results, calls, cancelled)
        asyncio.run(h.run_layer({1: ["a"]}, send, lambda it, host: 2, lambda it: it, send_results))
        warm(h, 1, 1.0, 1)                                # keep the deadline short so every batch is "late"
    assert h.hedges <= 0.1 * h.batches + 1


def test_hedge_groups_late_items_by_their_other_copy():
    h = Hedger()
    warm(h, 1, 5.0)
    results, calls, cancelled = {}, [], []
    send = make_send({1: 1.0, 2: 0.002, 3: 0.002}, results, calls, cancelled)
    alt = {"a": 2, "b": 3, "c": None}
    send_c = send

    async def send_mixed(host, items, hedge):     # host 1 eventually answers "c" only after the others
        await send_c(host, items, hedge)
    asyncio.run(asyncio.wait_for(
        h.run_layer({1: ["a", "b"]}, send_mixed, lambda it, host: alt[it], lambda it: it, results), 1))
    hosts = sorted(c[0] for c in calls if c[2])
    assert hosts == [2, 3] and results.keys() == {"a", "b"}


def test_routing_alternate():
    rc = RoutingClient(1)
    rc.put("L0.E1", 1, [1, 4])
    rc.put("L0.E2", 1, [1])
    assert rc.alternate("L0.E1", 1) == 4
    assert rc.alternate("L0.E2", 1) is None and rc.alternate("L9.E9", 1) is None
