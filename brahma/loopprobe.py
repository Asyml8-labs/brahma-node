# SPDX-License-Identifier: AGPL-3.0-only
"""How late the event loop runs, and how deep the default thread pool's queue gets (plan step S0).

A node's expert calls through the Rust fan-out, its port's expert math and its prompt passes'
attention all take a thread from the event loop's default executor (asyncio.to_thread). If calls
that wait on other nodes hold those threads while work that would answer them queues behind, the
nodes wait on each other until a deadline breaks the cycle. These counters show whether that
happens: `lag_ms` is how much later than asked a 100 ms sleep wakes (the loop is busy or starved),
and `executor_queue` is the work waiting for one of the default executor's threads.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque


class LoopProbe:
    EVERY_S = 0.1                                # each sample: how late a sleep this long wakes

    def __init__(self):
        self.lag = deque(maxlen=3000)            # ms late, last ~5 minutes at EVERY_S
        self.queue_max = 0
        self.lag_max = 0.0

    @staticmethod
    def _executor():
        try:
            ex = getattr(asyncio.get_running_loop(), "_default_executor", None)
        except RuntimeError:                     # no running loop (a caller outside the node)
            return None
        return ex if ex is not None and hasattr(ex, "_work_queue") else None

    async def run(self) -> None:
        while True:                              # every sleep is timed: a stall at any moment shows
            t0 = time.monotonic()
            await asyncio.sleep(self.EVERY_S)
            ms = max(0.0, (time.monotonic() - t0 - self.EVERY_S) * 1e3)
            self.lag.append(ms)
            self.lag_max = max(self.lag_max, ms)
            ex = self._executor()
            self.queue_max = max(self.queue_max, ex._work_queue.qsize() if ex else 0)

    def stats(self) -> dict:
        xs, ex = sorted(self.lag), self._executor()
        return {"lag_ms_p50": round(xs[len(xs) // 2], 2) if xs else None,
                "lag_ms_p99": round(xs[int(len(xs) * 0.99)], 2) if xs else None,
                "lag_ms_max": round(self.lag_max, 2),
                "executor_queue": ex._work_queue.qsize() if ex else 0, "executor_queue_max": self.queue_max,
                "executor_threads": len(getattr(ex, "_threads", ()) or ()) if ex else 0,
                "executor_max_workers": getattr(ex, "_max_workers", None) if ex else None}

    def reset(self) -> None:
        self.lag.clear()
        self.queue_max, self.lag_max = 0, 0.0
