# SPDX-License-Identifier: AGPL-3.0-only
"""Load fallback: a chat waiting for a busy model runs on a smaller one (docs/architecture.md,
"Load fallback").

A node that serves several models (multimodel.py) admits a fixed number of chats per model at once
(--max-sessions; hfengine.HFEngine.generate). A chat that is still waiting for its model's slot
after --fallback-wait-ms runs on a smaller model the node serves, if that model has a free slot.

  smaller   fewer active parameters per token (active_params): the dense part every token runs
            through plus top_k routed experts per MoE layer. --fallback-model names the target;
            by default it is the smallest model the node serves.
  never     to a model that is not smaller than the one asked for; for knowledge passes
            (knowledge=False); when the request sets "fallback": false; from a chat that is
            already a fallback.
  full      when the target has no free slot, the chat keeps its place in the queue of the model
            it asked for and runs there.
  off       --load-fallback off. A node with one model admits chats exactly as before.

The reply names the model that answered (`model`) and says what happened (`fallback`: the model
asked for, the model that answered, and how long the chat waited). The chat gets a `fallback`
event when it switches. Telemetry: performance.admission.fallbacks, per model.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import math
import os
import struct
import time
from collections import Counter

log = logging.getLogger("brahma.loadfallback")

DEFAULT_WAIT_MS = 2000
# Set while a fallback chat runs: nothing it starts falls back again.
IN_FALLBACK: contextvars.ContextVar[bool] = contextvars.ContextVar("brahma_in_fallback", default=False)
_HEADER_MAX = 16 << 20                 # weights.MAX_HEADER
_NOT_WEIGHTS = ("embed", "inv_freq")   # a lookup and a rotary table: no work per token


def _dense_counts(path: str) -> dict[str, int] | None:
    """{tensor name: element count} from a safetensors header, without reading the tensors."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > _HEADER_MAX:
                return None
            head = json.loads(f.read(n).decode("utf-8"))
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None
    if not isinstance(head, dict):
        return None
    out = {}
    for k, v in head.items():
        if k == "__metadata__" or not isinstance(v, dict) or not isinstance(v.get("shape"), list):
            continue
        out[k] = math.prod(int(d) for d in v["shape"])
    return out


def _arch_dense(a) -> int:
    """The dense part from arch.json alone: attention, router and LM head (no shared expert)."""
    per = a.hidden * (2 * a.heads * a.head_dim + 2 * a.kv_heads * a.head_dim)
    router = a.hidden * a.experts if getattr(a, "router", "") != "dense" else 0
    return a.layers * per + len(a.moe_layers) * router + a.vocab * a.hidden


def active_params(spec) -> int:
    """Parameters one token is computed with: the dense part (attention, router, shared expert,
    dense MLP layers, LM head) plus top_k routed experts in each MoE layer. Embeddings are a
    lookup and do not count. 0 when nothing is known about the model."""
    have = getattr(spec, "active_params", None)
    if isinstance(have, (int, float)) and not isinstance(have, bool):
        return int(have)
    cached = getattr(spec, "_lf_active", None)
    if cached is not None:
        return cached
    a = getattr(spec, "arch", None)
    if a is None:
        return 0
    routed = len(a.moe_layers) * a.top_k * 3 * a.hidden * a.ffn
    from .weights import DENSE_FILE
    counts = _dense_counts(os.path.join(getattr(spec, "source_dir", "") or "", DENSE_FILE))
    if counts:
        dense = sum(n for k, n in counts.items() if k.split("/", 1)[0] not in _NOT_WEIGHTS)
        if not any(k.split("/", 1)[0] == "lm_head" for k in counts):
            dense += a.vocab * a.hidden                     # tied: the embedding is the LM head
    else:
        dense = _arch_dense(a)
    n = int(dense + routed)
    try:
        spec._lf_active = n
    except AttributeError:
        pass
    return n


class LoadFallback:
    """When and where a node's chats fall back to a smaller model."""

    def __init__(self, node):
        self.node = node
        self.fallbacks: Counter = Counter()       # by the slug of the model the chat asked for
        self.answers: Counter = Counter()         # by the slug of the model that answered
        self.kept_waiting: Counter = Counter()    # target full (or none): waited for the model asked for
        self._warned = False

    # -- settings ---------------------------------------------------------------------------
    @property
    def models(self):
        return getattr(self.node, "models", None)

    @property
    def on(self) -> bool:
        ms = self.models
        return getattr(self.node.cfg, "load_fallback", "on") != "off" and ms is not None and len(ms) > 1

    @property
    def wait_s(self) -> float:
        return max(0.0, float(getattr(self.node.cfg, "fallback_wait_ms", DEFAULT_WAIT_MS))) / 1e3

    def named(self) -> str:
        return str(getattr(self.node.cfg, "fallback_model", "") or "")

    # -- rules ------------------------------------------------------------------------------
    def why_not(self, engine, kw: dict) -> str | None:
        """Why this chat never falls back, or None when it may."""
        if not self.on:
            return "off"
        if kw.get("knowledge") is False:
            return "knowledge pass"
        if kw.get("fallback", True) is False:
            return "request"
        if IN_FALLBACK.get():
            return "already a fallback"
        if self._slug(engine) is None:
            return "not a model of this node"
        return None

    def _slug(self, engine) -> str | None:
        ms = self.models
        if ms is None:
            return None
        for s, e in ms.engines.items():
            if e is engine:
                return s
        return None

    def candidate(self, engine):
        """The model this engine's chats fall back to, free or not: the named --fallback-model or
        the smallest model, and only if it is smaller than the asked one. None otherwise."""
        ms = self.models
        asked = self._slug(engine)
        if ms is None or asked is None:
            return None
        size = {s: active_params(sp) for s, sp in ms.specs.items()}
        name = self.named()
        if name:
            try:
                pick = ms.resolve(name)
            except KeyError:
                if not self._warned:
                    log.error("--fallback-model %s: this node does not serve it; no load fallback", name[:80])
                    self._warned = True
                return None
        else:
            pick = min(size, key=lambda s: (size[s], list(ms.specs).index(s)))
        if pick == asked or not size[pick] or not size[asked] or size[pick] >= size[asked]:
            return None
        return ms.engines[pick]

    def target(self, engine):
        """candidate() when it has a free slot now, else None."""
        c = self.candidate(engine)
        return c if c is not None and c.has_free_slot() else None

    # -- admission --------------------------------------------------------------------------
    async def admit(self, engine, kw: dict):
        """Take one admission slot for this chat: (engine holding it, fallback info or None).
        The chat keeps its place in its own model's queue until it switches."""
        sem = engine._slots()
        if not sem.locked() or self.why_not(engine, kw) is not None or self.candidate(engine) is None:
            await sem.acquire()
            return engine, None
        t0 = time.perf_counter()
        acq = asyncio.ensure_future(sem.acquire())
        try:
            while not acq.done():                    # asyncio can fire a timer a clock tick early (15.6 ms on
                left = self.wait_s - (time.perf_counter() - t0)    # Windows): wait out the rest
                if left <= 0:
                    break
                await asyncio.wait({acq}, timeout=left)
        except BaseException:
            _drop(acq, sem)
            raise
        if acq.done():
            acq.result()
            return engine, None
        to = self.target(engine)
        if to is None:                               # the smaller model is full too: keep waiting here
            self.kept_waiting[self._slug(engine)] += 1
            await _finish(acq, sem)
            return engine, None
        await to._slots().acquire()                  # free: returns at once, nothing else runs between
        if not acq.cancel():                         # the own slot came at the same moment: keep it
            to._slots().release()
            acq.result()
            return engine, None
        info = {"asked": getattr(engine.spec, "name", None), "model": getattr(to.spec, "name", None),
                "waited_ms": round((time.perf_counter() - t0) * 1e3)}
        self.fallbacks[self._slug(engine)] += 1
        self.answers[self._slug(to)] += 1
        log.info("load fallback: %s busy for %d ms; %s answers", info["asked"], info["waited_ms"], info["model"])
        return to, info

    async def run(self, to, info: dict, args, kw: dict) -> dict:
        """The fallback chat on `to` (its slot already held), marked as a fallback."""
        tok = IN_FALLBACK.set(True)
        try:
            on_event = kw.get("on_event")
            if on_event is not None:
                await on_event({"type": "fallback", **info})
            r = await to._generate(*args, **kw)
        finally:
            IN_FALLBACK.reset(tok)
        return {**r, "model": info["model"], "fallback": dict(info)}

    def stats(self) -> dict:
        """performance.admission's fallback part (several models only)."""
        ms = self.models
        names = ms.names() if ms is not None else []
        return {"load_fallback": {"on": self.on, "wait_ms": round(self.wait_s * 1e3), "model": self.named() or None},
                "fallbacks": {s: self.fallbacks.get(s, 0) for s in names},
                "fallback_answers": {s: self.answers.get(s, 0) for s in names},
                "kept_waiting": {s: self.kept_waiting.get(s, 0) for s in names}}


def _drop(acq: asyncio.Future, sem: asyncio.Semaphore) -> None:
    """The chat stopped while waiting: give back a slot it may have just been given."""
    if not acq.cancel() and not acq.cancelled() and acq.exception() is None:
        sem.release()


async def _finish(acq: asyncio.Future, sem: asyncio.Semaphore) -> None:
    try:
        await acq
    except asyncio.CancelledError:
        if acq.done() and not acq.cancelled() and acq.exception() is None:
            sem.release()
        raise
