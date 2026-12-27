# SPDX-License-Identifier: AGPL-3.0-only
"""The node's helper process (brahma/helper.py): background jobs run in a child, not under the
node's GIL, and a child that dies is replaced."""
import asyncio
import os
import signal
from types import SimpleNamespace

import pytest

from brahma import helper


def _pid() -> int:
    return os.getpid()


def _busy(t: dict) -> dict:
    return {"busy": t["busy"]}


def _boom() -> None:
    raise ValueError("bad input")


async def _with_helper(body):
    h = helper.Helper()
    h.start()
    try:
        return await body(h)
    finally:
        h.stop()


def test_a_job_runs_in_another_process_and_errors_come_back():
    async def body(h):
        pid = await h.run(_pid)
        assert pid != os.getpid()
        with pytest.raises(helper.HelperError, match="ValueError: bad input"):
            await h.run(_boom)
        assert await h.run(_pid) == pid           # the child survives a failed job
    asyncio.run(_with_helper(body))


def test_a_dead_helper_is_started_again_and_its_calls_fail_cleanly():
    async def body(h):
        pid = await h.run(_pid)
        sig = getattr(signal, 'SIGKILL', signal.SIGTERM)
        os.kill(pid, sig)
        h._proc.join(timeout=5)
        await asyncio.sleep(0.1)                  # the reader thread sees the pipe close
        pid2 = await h.run(_pid)
        assert pid2 != pid and h.restarts == 1
    asyncio.run(_with_helper(body))


def test_concurrent_calls_get_their_own_answers():
    async def body(h):
        ts = [{"status": "up", "busy": i, "experts": {}} for i in range(20)]
        out = await asyncio.gather(*(h.run(_busy, t) for t in ts))
        assert [o["busy"] for o in out] == list(range(20))
    asyncio.run(_with_helper(body))


def test_without_a_helper_jobs_run_on_a_worker_thread():
    assert asyncio.run(helper.run(SimpleNamespace(), _pid)) == os.getpid()
    assert asyncio.run(helper.run(SimpleNamespace(helper=None), _pid)) == os.getpid()


def test_a_stopped_helper_takes_no_more_jobs():
    async def body():
        h = helper.Helper()
        h.start()
        await h.run(_pid)
        h.stop()
        with pytest.raises(helper.HelperError):
            await h.run(_pid)
    asyncio.run(body())
