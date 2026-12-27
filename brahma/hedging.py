# SPDX-License-Identifier: AGPL-3.0-only
"""Hedged expert calls: when one copy of an expert answers late, ask another copy too.

A layer's experts go out as one batch per host. Each host has a learned reply time (mean +
2 x jitter, smoothed as TCP does, RFC 6298). If a host's batch is still running past that
point, its unanswered experts that have another live copy are re-sent there, grouped by host.
The first answer per expert wins; when every expert of the layer has an answer, the
remaining calls are cancelled.

Hedges are capped at a share of batches (default 10%, plus a small burst) so duplicate work
stays bounded. They only help when a second copy exists: a sprouted clone of a hot expert,
or replicas once more machines join. On a one-node mesh there is nothing to race.

Expert calls are pure functions of their input, so running one twice is safe.

The reply times, deadlines (the path model's prediction before a host has a history) and the
budget are brahma._native.Hedger (native/dataplane/src/hedging.rs), which the Rust fan-out reads
and books every call into. This class adds the Python path's layer: this node's own batch on the
in-process fast path, and every call under link emulation.
"""
from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable

from ._native import Hedger as _Hedger


class Hedger(_Hedger):
    async def run_layer(self, groups: dict[int, list], send: Callable[[int, list, bool], Awaitable[None]],
                        alternate: Callable[[object, int], int | None], key: Callable[[object], object],
                        results: dict, cap: float = 0.0) -> bool:
        """Send each host its batch; hedge late ones; return once every item has a result
        (or every call has finished). `send(host, items, is_hedge)` fills `results[key(item)]` only
        if still absent, and should count `self.wins` when a hedge call supplies one.

        `cap` (with two or more hosts): stop waiting at `cap` x the median host's reply time for
        this layer, so one slow host cannot hold it. -> True when that left items without a result."""
        needed = {key(it) for items in groups.values() for it in items}
        t_layer, replied, stop_at = time.perf_counter(), [], None
        tasks: dict[asyncio.Task, tuple[int, list, float, bool]] = {}

        def start(host: int, items: list, hedge: bool) -> None:
            tasks[asyncio.ensure_future(send(host, items, hedge))] = (host, items, time.perf_counter(), hedge)

        for host, items in groups.items():
            self.batches += 1
            start(host, items, False)
        hedged: set[asyncio.Task] = set()
        try:
            while tasks and not needed <= results.keys():
                now = time.perf_counter()
                waits = []
                for t, (host, _, t0, is_hedge) in tasks.items():
                    d = self.deadline_ms(host)
                    if not is_hedge and t not in hedged and d is not None:
                        waits.append(max(0.0, t0 + d / 1e3 - now))
                if stop_at is not None:
                    waits.append(max(0.0, stop_at - now))
                done, _ = await asyncio.wait(set(tasks), timeout=min(waits) if waits else None,
                                             return_when=asyncio.FIRST_COMPLETED)
                now = time.perf_counter()
                for t in done:
                    host, items, t0, is_hedge = tasks.pop(t)
                    if not t.cancelled() and t.exception() is None:
                        self.observe(host, (now - t0) * 1e3)
                        if not is_hedge and all(key(it) in results for it in items):
                            replied.append(now - t_layer)    # an error reply says nothing of speed
                if cap and stop_at is None and len(groups) > 1 and len(replied) >= (len(groups) + 1) // 2:
                    stop_at = t_layer + max(self.min_ms / 1e3, cap * replied[(len(groups) - 1) // 2])
                if stop_at is not None and now >= stop_at and not needed <= results.keys():
                    return True
                for t, (host, items, t0, is_hedge) in list(tasks.items()):
                    d = self.deadline_ms(host)
                    if is_hedge or t in hedged or d is None or (now - t0) * 1e3 < d:
                        continue
                    hedged.add(t)
                    late = [it for it in items if key(it) not in results]
                    by_alt: dict[int, list] = {}
                    for it in late:
                        alt = alternate(it, host)
                        if alt is not None and alt != host:
                            by_alt.setdefault(alt, []).append(it)
                    for alt, its in by_alt.items():
                        if not self.may_hedge():
                            break
                        self.hedges += 1
                        start(alt, its, True)
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
                    self.cancelled += 1
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        return False
