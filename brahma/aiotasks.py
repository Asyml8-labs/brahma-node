# SPDX-License-Identifier: AGPL-3.0-only
"""Fire-and-forget tasks that cannot vanish.

The event loop keeps only weak references to tasks, so a task nobody holds can be garbage-collected
mid-flight, and an exception in one is reported (if at all) only when it is collected. `spawn`
keeps the task in a caller-owned set until it finishes and logs what it raised."""
from __future__ import annotations

import asyncio
import logging

log = logging.getLogger("brahma.tasks")


def spawn(coro, refs: set, name: str) -> asyncio.Future:
    t = asyncio.ensure_future(coro)
    refs.add(t)

    def done(f: asyncio.Future) -> None:
        refs.discard(f)
        if not f.cancelled() and f.exception() is not None:
            log.error("background task %s failed", name, exc_info=f.exception())
    t.add_done_callback(done)
    return t
