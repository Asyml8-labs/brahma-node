# SPDX-License-Identifier: AGPL-3.0-only
"""HFEngine.warm() loads the model in the background: it returns before a slow load ends, and a
failed load is logged with its traceback, never raised."""
import asyncio
import logging

import pytest

from brahma.hfengine import HFEngine


def _engine(load) -> HFEngine:
    eng = HFEngine.__new__(HFEngine)
    eng.load = load
    return eng


@pytest.mark.asyncio
async def test_warm_returns_before_a_slow_load_finishes():
    release = asyncio.Event()
    calls = 0

    async def slow_load():
        nonlocal calls
        calls += 1
        await release.wait()

    eng = _engine(slow_load)
    task = eng.warm()                      # returns at once: no await on the load
    await asyncio.sleep(0)                 # let the task start
    assert calls == 1 and not task.done()
    assert eng.warm() is task              # a second call while loading joins the same load
    release.set()
    assert await task is True
    assert calls == 1


@pytest.mark.asyncio
async def test_a_failed_warm_up_is_logged_with_its_traceback_not_raised(caplog):
    async def failing_load():
        raise RuntimeError("intentional failure")

    eng = _engine(failing_load)
    with caplog.at_level(logging.WARNING, logger="brahma.hfengine"):
        assert await eng.warm() is False
    rec = next(r for r in caplog.records if r.getMessage() == "warm-up failed")
    assert rec.exc_info and "intentional failure" in str(rec.exc_info[1])


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["open", "loading", "never opened"])
async def test_the_model_opens_again_in_a_front_that_was_restarted(when):
    ended = asyncio.Event()                # the front that a load was talking to
    calls = []

    async def load():
        calls.append(1)
        if when == "loading" and len(calls) == 1:
            await ended.wait()
            raise ConnectionError("the front ended")
        eng.loaded = True

    eng = _engine(load)
    eng.loaded = when == "open"
    if when == "loading":
        eng.warm()
        await asyncio.sleep(0)
    eng.front_restarted()
    assert not eng.loaded, "the new front has no model open"
    ended.set()
    await asyncio.sleep(0.05)
    assert eng.loaded == (when != "never opened")
    assert len(calls) == {"open": 1, "loading": 2, "never opened": 0}[when]
