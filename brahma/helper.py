# SPDX-License-Identifier: AGPL-3.0-only
"""A node's helper process: CPU-heavy background Python runs here, not in the node.

Python runs one thread's bytecode at a time (the GIL), so background work on a worker thread still
stalls the thread computing tokens. Measured on a 2 ms decode step with background Python busy half
the time: 1.3 ms extra per step on the event loop, the same on a worker thread with a worse tail,
and nothing extra in another process. So the jobs that only need a snapshot of node state (the
routing-statistics export and merge, cleaning peer telemetry) run in one long-lived child process.

`call(fn, *args)` pickles a module-level function by name and its arguments, runs it in the child
and returns its result. A reader thread waits on the pipe (blocking in C, without the GIL) and
hands each answer to the event loop. A child that dies is started again on the next call; the calls
it had in flight fail with HelperError. With no helper (started=False, e.g. a node in emulation or a
stub in tests) `run` computes on a worker thread, the way it was done before the helper.
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import multiprocessing as mp
import os
import threading
from typing import Any, Callable

log = logging.getLogger("brahma.helper")


class HelperError(RuntimeError):
    pass


def _serve(conn) -> None:
    """The child: answer (id, fn, args) with (id, ok, result) until the pipe closes."""
    try:
        os.nice(5)                                # never ahead of the node's token threads
    except (AttributeError, OSError):
        pass
    import torch
    torch.set_num_threads(1)                      # one core: the node's matmuls keep the rest
    while True:
        try:
            rid, fn, args = conn.recv()
        except (EOFError, OSError):
            return
        try:
            out = (rid, True, fn(*args))
        except Exception as e:                    # noqa: BLE001 - sent back to the caller
            out = (rid, False, f"{type(e).__name__}: {e}")
        try:
            conn.send(out)
        except (BrokenPipeError, OSError):
            return


class Helper:
    def __init__(self) -> None:
        self._proc = None
        self._conn = None
        self._reader: threading.Thread | None = None
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}
        self._ids = itertools.count(1)
        self._closed = False
        self.started = False
        self.restarts = 0

    def start(self) -> None:
        with self._lock:
            self._spawn()
        self.started = True

    def _spawn(self) -> None:                     # under self._lock
        ctx = mp.get_context("spawn")             # no fork: the node has threads and a torch pool
        here, there = ctx.Pipe()
        proc = ctx.Process(target=_serve, args=(there,), name="brahma-helper", daemon=True)
        proc.start()
        there.close()
        self._proc, self._conn = proc, here
        self._reader = threading.Thread(target=self._read, args=(here,), name="helper-reader", daemon=True)
        self._reader.start()

    def _read(self, conn) -> None:
        while True:
            try:
                rid, ok, val = conn.recv()
            except (EOFError, OSError):
                break
            with self._lock:
                entry = self._pending.pop(rid, None)
            if entry is not None:
                loop, fut = entry
                loop.call_soon_threadsafe(_settle, fut, ok, val)
        with self._lock:                          # the child is gone: fail what it held
            if self._conn is conn:
                self._conn = None
            lost = list(self._pending.values())
            self._pending.clear()
        for loop, fut in lost:
            loop.call_soon_threadsafe(_settle, fut, False, "the helper process exited")

    async def run(self, fn: Callable, *args: Any) -> Any:
        """fn(*args) in the helper process, or on a worker thread when there is no helper."""
        if not self.started:
            return await asyncio.to_thread(fn, *args)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._lock:
            if self._closed:
                raise HelperError("the helper is stopped")
            if self._conn is None or not self._proc.is_alive():
                if self._proc is not None:
                    self.restarts += 1
                    log.warning("helper process exited (code %s); starting it again", self._proc.exitcode)
                self._spawn()
            rid = next(self._ids)
            self._pending[rid] = (loop, fut)
            try:
                self._conn.send((rid, fn, args))
            except (BrokenPipeError, OSError) as e:
                self._pending.pop(rid, None)
                raise HelperError(f"the helper process is gone: {e}") from e
        return await fut

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            conn, proc = self._conn, self._proc
            self._conn = None
        if conn is not None:
            conn.close()
        if proc is not None:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=2)


def _settle(fut: asyncio.Future, ok: bool, val: Any) -> None:
    if fut.done():
        return
    if ok:
        fut.set_result(val)
    else:
        fut.set_exception(HelperError(val))


async def run(owner, fn: Callable, *args: Any) -> Any:
    """fn(*args) on `owner`'s helper (a node, or anything with a `helper`), else on a worker thread."""
    h = getattr(owner, "helper", None)
    if h is None:
        return await asyncio.to_thread(fn, *args)
    return await h.run(fn, *args)
