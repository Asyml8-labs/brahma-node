# SPDX-License-Identifier: AGPL-3.0-only
"""The event-loop probe (brahma/loopprobe.py): lag when the loop is blocked, queue when the
default executor's threads are all taken."""
import asyncio
import concurrent.futures
import threading
import time

from brahma.loopprobe import LoopProbe


def test_a_blocked_loop_shows_lag_and_a_full_executor_shows_its_queue():
    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
        p = LoopProbe()
        p.EVERY_S = 0.01
        task = asyncio.ensure_future(p.run())
        await asyncio.sleep(0.05)
        time.sleep(0.2)                              # the loop blocked for 200 ms
        gate = threading.Event()
        jobs = [asyncio.to_thread(gate.wait) for _ in range(3)]     # one runs, two queue
        futs = [asyncio.ensure_future(j) for j in jobs]
        await asyncio.sleep(0.1)
        st = p.stats()
        gate.set()
        await asyncio.gather(*futs)
        task.cancel()
        return st
    st = asyncio.run(run())
    assert st["lag_ms_max"] >= 150 and st["executor_queue_max"] >= 2
    assert st["executor_max_workers"] == 1 and st["lag_ms_p50"] is not None
