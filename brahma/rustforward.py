# SPDX-License-Identifier: AGPL-3.0-only
"""The token node's forward pass in Rust (brahma._native.Engine, native/engine).

The dense layers (attention with fused QKV, norms, router, shared expert, dense MLP, LM head) sit in
the engine at one precision chosen at load (--dense-precision: fp32, fp16, bf16, q8_0, int8, q6_k,
q5_k, q4_k), each chat's keys and values in an engine session, and a prompt pass, a decode step
for several chats or a speculative check is one engine call with the GIL released: no Python per
layer. Routed experts this node holds run inside the same call; the rest go out through the
executor, one call per layer, from the engine's thread. In a pass whose executor offers it
(`executor.direct`, HFEngine: nothing to record), the engine sends them through the Rust data plane
itself on the hosts the router has cached for those experts, as the executor's items (an expert's
rows per chat, Direct.group), with no Python per layer; a layer it can't route, and items that come
back unanswered, still go to the executor.

Every model the converter takes runs here, hybrid Gated DeltaNet layers and attention output gates
included; there is no Python forward pass. A probe (the chat page's "what fired" view) comes from
the same engine pass, and vertex shards plug into it through the `vertices` hook.

GPU expert cache: with --gpu-experts auto or a size (kernels.set_gpu_experts), held experts are built
on the CPU and the engine keeps GPU copies of the most-routed ones (native/engine/src/hot.rs). Every
REBALANCE_ROWS tokens a background thread moves at most REBALANCE_SWAPS copies toward the experts
with the highest decayed routing counts; a forward pass runs the GPU's experts and the CPU's at once.

Memory: given `source` (the model folder), the engine opens it itself (Engine.open, brahma-engine
folder.rs: the dense weights one layer at a time from the memory-mapped file, the n-gram and engram
tables mapped) and Python keeps none of them; `self.d` is then that mapped file (no anonymous memory).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import math
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch

from . import kernels
from .hfmoe import Arch, HybridCache, KVCache

log = logging.getLogger("brahma.rustforward")

# Engine calls run on threads of their own, one pool for every engine in the process: a call blocks
# its thread on the executor's coroutine, which may itself queue expert work on the loop's default
# pool, so sharing that pool could fill it with waiting engine calls (a deadlock).
_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="brahma-engine")
# GPU expert cache updates, one at a time, off the engine's threads.
_REBALANCE = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brahma-gpu-experts")
REBALANCE_ROWS = 64          # tokens between updates of the GPU expert cache
REBALANCE_SWAPS = 32         # GPU copies one update makes at most (bounds its time)
REBALANCE_DECAY = 0.9        # weight an update gives the routing counts before it

DTYPES = ("fp32", "fp16", "bf16", "q8_0", "int8", "q6_k", "q5_k", "q4_k")


def supported(arch: Arch) -> str | None:
    """Why the Rust engine can't run `arch` (None when it can)."""
    m = kernels.native()
    if m is None or not hasattr(m, "Engine"):
        return f"Brahma's Rust kernels are not loaded ({kernels.NATIVE_STATUS})"
    return None


def _on_loop(ctx, coro, loop):
    """Run `coro` on `loop` from an engine thread and wait for it, inside `ctx` (the calling
    request's context variables: the task created on the loop copies the context current when
    it is scheduled)."""
    if ctx is None:
        return asyncio.run_coroutine_threadsafe(coro, loop).result()
    return ctx.copy().run(asyncio.run_coroutine_threadsafe, coro, loop).result()   # a copy: never entered twice


async def _finish(fut):
    """`fut`'s result. Cancelled while it runs, it still waits for the engine call to end before the
    cancellation goes on: the call can't be stopped, and what follows (booking what it sent, rolling
    a cache back) must not run beside it."""
    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        with contextlib.suppress(BaseException):
            await fut
        raise


class RustCache:
    """A chat's keys and values, held by the engine. Reads of `k`/`v` copy them out (the prefix
    cache's snapshots); every write goes through the engine."""

    def __init__(self, fwd: "RustForward", edit=None):
        self.fwd, self.sid = fwd, fwd.eng.new_session(edit)   # edit: a variant from Engine.open_edit

    def __del__(self):
        try:
            self.fwd.eng.drop_session(self.sid)
        except Exception as e:            # at interpreter exit the engine may already be gone
            log.debug("engine session %s not dropped: %s", self.sid, e)

    @property
    def length(self) -> int:
        return self.fwd.eng.length(self.sid)

    @property
    def used(self) -> list[int]:
        return [self.length] * self.fwd.a.layers

    def truncate(self, n: int) -> None:
        self.fwd.eng.truncate(self.sid, n)

    def _kv(self) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None], int]:
        """Every layer's keys and values (None for a DeltaNet layer) and the length."""
        a = self.fwd.a
        ks, vs, n = self.fwd.eng.export_kv(self.sid)
        shape = (n, a.kv_heads, a.head_dim)
        lin = set(a.linear_layers)

        def conv(l: int, b: bytes) -> torch.Tensor | None:
            if l in lin:
                return None
            if not n:                                            # frombuffer refuses an empty buffer
                return torch.empty(shape)
            return torch.frombuffer(bytearray(b), dtype=torch.float32).view(shape)
        return [conv(l, k) for l, k in enumerate(ks)], [conv(l, v) for l, v in enumerate(vs)], n

    def _states(self) -> tuple[list[torch.Tensor | None], list[torch.Tensor | None]]:
        """A hybrid model's DeltaNet states, hfmoe.HybridCache's layout: per layer the conv inputs
        [channels, K-1] and the recurrent state [v_heads, k_dim, v_dim] (None for attention)."""
        a = self.fwd.a
        ch = 2 * a.lin_k_heads * a.lin_k_dim + a.lin_v_heads * a.lin_v_dim
        conv, state = [], []
        for x in self.fwd.eng.export_state(self.sid):
            if x is None:
                conv.append(None)
                state.append(None)
                continue
            conv.append(torch.frombuffer(bytearray(x[0]), dtype=torch.float32).view(ch, a.conv_kernel - 1))
            state.append(torch.frombuffer(bytearray(x[1]), dtype=torch.float32).view(a.lin_v_heads, a.lin_k_dim,
                                                                                       a.lin_v_dim))
        return conv, state

    @property
    def k(self) -> list[torch.Tensor | None]:
        return self._kv()[0]

    @property
    def v(self) -> list[torch.Tensor | None]:
        return self._kv()[1]

    def freeze(self) -> "EngineSnapshot":
        """A copy of this session held by the engine (prefix_cache snapshots of a Qwen4 session:
        DeltaNet, K/V, indexer keys and n-gram state together)."""
        return EngineSnapshot(self.fwd, self.fwd.eng.snapshot(self.sid), self.length)

    def skip_to(self, n: int) -> None:
        """A sharded session (its keys and values on the owners) moves to length n."""
        self.fwd.eng.skip_to(self.sid, n)

    def to_python(self) -> KVCache:
        """A copy as a Python cache (a HybridCache for a hybrid model)."""
        a = self.fwd.a
        k, v, n = self._kv()
        c = HybridCache(len(k), a.linear_layers) if a.hybrid else KVCache(len(k))
        c.k, c.v, c.length = k, v, n
        c.used = [0 if t is None else n for t in k]
        if a.hybrid:
            c.conv, c.state = self._states()
        return c

    def load(self, cache: KVCache) -> None:
        """This session's cache becomes a copy of a Python cache's (a prefix cache seed)."""
        n = cache.length
        empty = torch.empty(0).numpy()
        ks = [empty if t is None else t[:n].float().contiguous().numpy() for t in cache.k]
        vs = [empty if t is None else t[:n].float().contiguous().numpy() for t in cache.v]
        states = None
        if self.fwd.a.hybrid:
            if not isinstance(cache, HybridCache):
                raise ValueError("a hybrid model's session needs its DeltaNet states")
            states = [None if c is None else (c.float().contiguous().numpy(), s.float().contiguous().numpy())
                      for c, s in zip(cache.conv, cache.state)]
            # a layer the cache never ran has no state yet: zeros, as a new session starts
            for l in self.fwd.a.linear_layers:
                if states[l] is None:
                    a = self.fwd.a
                    ch = 2 * a.lin_k_heads * a.lin_k_dim + a.lin_v_heads * a.lin_v_dim
                    states[l] = (torch.zeros(ch * (a.conv_kernel - 1)).numpy(),
                                 torch.zeros(a.lin_v_heads * a.lin_k_dim * a.lin_v_dim).numpy())
        self.fwd.eng.load_kv(self.sid, ks, vs, n, states)


class EngineSnapshot:
    """An engine session frozen at `length` positions; never written to. `thaw` gives a new
    session starting from it."""

    def __init__(self, fwd: "RustForward", sid: int, length: int):
        self.fwd, self.sid, self.length = fwd, sid, length
        self.nbytes = fwd.eng.kv_bytes(sid)

    def __del__(self):
        try:
            self.fwd.eng.drop_session(self.sid)
        except Exception as e:
            log.debug("engine snapshot %s not dropped: %s", self.sid, e)

    def thaw(self) -> RustCache:
        c = RustCache(self.fwd)
        self.fwd.eng.restore(c.sid, self.sid)
        return c


class RustForward:
    """The token node's forward pass over the Rust engine. `node` (optional) is the token node whose
    resident expert kernels the engine computes in-process; `ns` the model's expert-id namespace."""

    def __init__(self, arch: Arch, dense: dict | None = None, precision: str = "fp32", threads: int = 0, node=None,
                 ns: str = "", source: str | None = None, kv: str = "fp32"):
        if precision not in DTYPES:
            raise ValueError(f"dense precision {precision!r} (one of {', '.join(DTYPES)})")
        why = supported(arch)
        if why:
            raise ValueError(why)
        if (dense is None) == (source is None):
            raise ValueError("RustForward takes the dense weights or the model folder they are in")
        self.a, self.precision, self.source = arch, precision, source
        self._d = dense
        self.threads = threads or os.cpu_count() or 1
        self.node, self.ns = node, ns
        native = kernels.native()
        if source is not None:
            # the engine opens the folder itself (brahma-engine folder.rs): the dense file, n-gram
            # and engram tables memory-mapped, the vision tower, one layer in FP32 at a time
            from . import weights
            self.moe_layers = [l for l, p in enumerate(weights.read_dense(source, mmap=True)["layers"])
                               if "mlp" not in p]
            self.eng = native.Engine.open(source, precision, kv)
            fell = self.eng.fallbacks
        else:
            self.moe_layers = [l for l, p in enumerate(dense["layers"]) if "mlp" not in p]
            self.eng = native.Engine(json.dumps(arch.record()), precision, float(arch.norm_shift), kv)
            if arch.vision:
                self._put_vision(dense["vision"])
            if arch.dsv4.get("engram"):
                self._put_engram(dense)
            self._put_all(dense)
            fell = self.eng.build()
        if self.eng.kv != kv:
            log.info("KV cache %s: heads of %d values aren't whole blocks, keeping %s", kv, arch.head_dim, self.eng.kv)
        if fell:
            log.info("dense precision %s: %d matrices kept at another precision (shape): %s", precision,
                     len(fell), "; ".join(fell[:4]))
        self.expert_calls = 0
        self.local_rows = 0
        self._rows_since, self._rebalancing, self._gpu_budget = 0, None, None

    def _put_vision(self, tensors: dict) -> None:
        """The vision tower's tensors (dense["vision"], given in memory)."""
        for name, t in tensors.items():
            t = t.detach().float().contiguous()
            self.eng.put(f"vision.{name}", t.numpy(), list(t.shape))

    def _put_engram(self, dense: dict) -> None:
        """DeepSeek-V4.1's engram given in memory: its hashing (dense["engram"]) and its FP8 tables,
        dense["engram_table"]'s buffers (a folder's are memory-mapped by Engine.open)."""
        e = dense["engram"]
        layers = self.a.dsv4["engram"]["layers"]
        spec = {"token_map": [int(x) for x in e["token_map"].tolist()], "pad": int(e["pad"]),
                "layers": {str(l): {"mult": [int(x) for x in e["mult"][i]],
                                    "primes": [int(p) for sizes in e["primes"][i] for p in sizes],
                                    "offsets": [int(x) for x in e["offsets"][i]]} for i, l in enumerate(layers)}}
        t = dense["engram_table"]
        self.eng.put_engram(json.dumps(spec), tables={
            l: (t[f"L{l}.weight"].contiguous().numpy(), t[f"L{l}.scale"].contiguous().numpy()) for l in layers})

    def encode_images(self, pixels, grids: list[tuple[int, int, int]]) -> torch.Tensor:
        """The vision tower: patches [n, patch_dim] (Engine.image_patches' layout) and each image's (t, h, w)
        patch grid -> merged-cell embeddings [n / merge^2, hidden], one row per image token."""
        px = torch.as_tensor(pixels, dtype=torch.float32).contiguous()
        out = self.eng.encode_images(px.numpy().tobytes(), [tuple(map(int, g)) for g in grids], self.threads)
        return torch.frombuffer(bytearray(out), dtype=torch.float32).view(-1, self.a.hidden)

    def _put_all(self, d: dict) -> None:
        """Hand every dense tensor of `d` (given in memory) to the engine as FP32, one at a time, and
        have it build each layer as soon as that layer's tensors are in, so the engine holds one layer
        in FP32 at a time."""
        eng = self.eng

        def put(name, t):
            t = t.detach().float().contiguous()
            eng.put(name, t.numpy(), list(t.shape))
        for l, t in (d.get("ngram_table") or {}).items():    # qwen4_exp, given in memory (not mapped)
            put(f"ngram.L{l}", t)
        for l, p in enumerate(d["layers"]):
            for k, v in list(p.items()):
                if v is None:
                    continue
                if isinstance(v, dict):
                    for kk, vv in v.items():
                        if kk != "eps" and isinstance(vv, torch.Tensor):
                            put(f"L{l}.{k}.{kk}", vv)
                elif isinstance(v, torch.Tensor):
                    put(f"L{l}.{k}", v)
            eng.build_layer()                   # this layer's FP32 copies go now, in the engine too
        put("rope_scale", torch.tensor([float(d.get("rope_scale", 1.0))]))
        for k in ("embed", "norm", "lm_head", "inv_freq"):
            if d.get(k) is not None:
                put(k, d[k])
        if self.a.dsv4:            # DeepSeek-V4: main and compressed RoPE, the head folding its streams
            put("inv_freq", d["inv_freq_main"])
            put("rope_scale", torch.tensor([float(d["rope_scale_main"])]))
            put("inv_freq_compress", d["inv_freq_compress"])
            put("rope_scale_compress", torch.tensor([float(d["rope_scale_compress"])]))
            for k, t in (d.get("hc_head") or {}).items():       # V4.1 has none
                put(f"hc_head.{k}", t)
        for k, t in (d.get("mixer") or {}).items():           # qwen4_exp's final mixer
            put(f"mixer.{k}", t)

    @property
    def d(self) -> dict:
        """The dense weights as the Python callers read them: the memory-mapped file when the
        engine was built from `source` (shapes and samples cost no memory), else the dict given."""
        if self._d is None:
            from . import weights
            self._d = weights.read_dense(self.source, mmap=True)
        return self._d

    # -- experts held in-process ---------------------------------------------------------------

    def _eid(self, l: int, e: int) -> str:
        return f"{self.ns}:L{l}.E{e}" if self.ns else f"L{l}.E{e}"

    def hold(self, eid: str, kernel) -> bool:
        """Compute expert `eid` in-process from its native kernel (an ExpertKernel resident on this
        node). False when it has none (the executor keeps computing it)."""
        nk = kernels.native_kernel(kernel) if isinstance(kernel, kernels.ExpertKernel) else None
        if nk is None:
            return False
        l, e = _parse(eid, self.ns)
        if l is None:
            return False
        self.eng.set_expert(l, e, nk)
        return True

    def release(self, eid: str) -> None:
        l, e = _parse(eid, self.ns)
        if l is not None and l in self.moe_layers:
            self.eng.set_expert(l, e, None)

    def local(self, eid: str) -> bool:
        """This node computes `eid` itself: hosted active here, or in its whole-model copy."""
        node = self.node
        return (getattr(node, "hosted", None) or {}).get(eid) == "active" or eid in (getattr(node, "local_copies", None) or ())

    def hold_resident(self) -> int:
        """Hold every expert this node computes itself whose kernel is in RAM now (at load)."""
        cache = getattr(getattr(self.node, "experts", None), "cache", None) or {}
        return sum(self._hold_if_resident(cache, eid, k) for eid, k in list(cache.items()) if self.local(eid))

    def _hold_if_resident(self, cache, eid: str, k) -> bool:
        """Hold `eid`, then let go again if the cache evicted it meanwhile: its eviction hook may
        have run between our read and the hold, and nothing else would release it."""
        if not self.hold(eid, k):
            return False
        if cache.get(eid) is not k:
            self.release(eid)
            return False
        return True

    def _adopt_resident(self, layer: int, experts) -> None:
        """After the executor computed `experts` of `layer`, hold the ones now resident here."""
        cache = getattr(getattr(self.node, "experts", None), "cache", None)
        if cache is None:
            return
        for e in experts:
            eid = self._eid(layer, e)
            k = cache.get(eid)
            if k is not None and self.local(eid):
                self._hold_if_resident(cache, eid, k)

    # -- caches --------------------------------------------------------------------------------

    def new_cache(self, edit=None) -> RustCache:
        return RustCache(self, edit)

    def adopt(self, cache) -> RustCache:
        """A cache for this engine holding `cache`'s positions (a Python KVCache from the prefix
        cache or the LAN prompt reader), or `cache` itself when it is already the engine's."""
        if isinstance(cache, RustCache) and cache.fwd is self:
            return cache
        rc = RustCache(self)
        if cache is not None and cache.length:
            rc.load(cache)
        return rc

    # -- passes --------------------------------------------------------------------------------

    def _remote(self, executor, loop, per_row: bool, direct=None, errors: list | None = None, ctx=None,
                owner: list[int] | None = None):
        """The engine's callback for experts it doesn't hold: the executor's coroutine on the event
        loop, waited for on the engine's thread (one call per layer). The engine always hands over
        (expert, row) pairs, one per routed row. `key()` turns each into the executor's work key: the
        expert alone for a pass of one chat; (expert, item) when several chats share the pass (a
        decode step, a prompt chunk riding in one: `owner[r]` is row r's item, and an item's rows
        for an expert go as one call); (expert, row) for a speculative check (`owner` None: each row
        its own call). With `direct`, what the engine sent directly is booked
        first, so the executor routes around what failed. A failure is kept in `errors`, so the
        caller raises the executor's own exception, not the engine's report of it. The coroutine
        runs in `ctx`, the request's context (EXACT_WIRE, the lease, ...), not the engine thread's."""
        if executor is None:
            return None
        H = self.a.hidden

        async def call(layer: int, work: dict) -> dict:
            if direct is not None:
                direct.book(per_row)
            return await executor(layer, work)

        def key(e: int, r: int):
            if not per_row:
                return e
            return (e, r if owner is None else owner[r])

        def run(layer: int, keys: list, xb: bytes) -> bytes:
            x = torch.frombuffer(bytearray(xb), dtype=torch.float32).view(len(keys), H)
            rows: dict = {}
            for i, (e, r) in enumerate(keys):          # engine pairs: (expert, row)
                rows.setdefault(key(int(e), int(r)), []).append(i)
            work = {k: x[idx] for k, idx in rows.items()}
            try:
                outs = _on_loop(ctx, call(layer, work), loop)
            except BaseException as e:
                if errors is not None:
                    errors.append(e)
                raise
            y = torch.empty_like(x)
            for k, idx in rows.items():
                y[idx] = outs[k].reshape(len(idx), H).float()
            self._adopt_resident(layer, {int(e) for e, _ in keys})
            return y.numpy().tobytes()
        return run

    def _vertices(self, shards, loop, errors: list, ctx=None):
        """The engine's vertex-compute hook (shard_forward.ShardForward): each layer's attention or
        dense FFN on its owners, waited for on the engine's thread. A failure is kept in `errors`,
        so the caller raises it as it was (OwnerUnavailable moves the session to local compute)."""
        H = self.a.hidden

        def run(kind: str, layer: int, xb: bytes, n: int, p0: int) -> bytes:
            x = torch.frombuffer(bytearray(xb), dtype=torch.float32).view(n, H)
            coro = shards.attend(layer, x, p0) if kind == "attn" else shards.ffn(layer, kind, x)
            try:
                y = _on_loop(ctx, coro, loop)
            except BaseException as e:
                errors.append(e)
                raise
            return y.reshape(n, H).float().contiguous().numpy().tobytes()
        return run

    async def _run(self, items: list[tuple[RustCache, list[int]]], executor, all_logits: bool, on_layer,
                   probe: dict | None = None, vertices=None, images: list | None = None):
        loop = asyncio.get_running_loop()
        n = sum(len(t) for _, t in items)
        per_row = n > 1 and (len(items) > 1 or all_logits)
        # the engine may call hosts itself, an item per executor work key (Direct.group)
        mk = getattr(executor, "direct", None)
        direct = mk() if mk is not None else None
        errors: list = []
        ctx = contextvars.copy_context()             # the request's context, for the callbacks
        owner = [i for i, (_, t) in enumerate(items) for _ in t] if len(items) > 1 else None
        if direct is not None:
            direct.plan.group(per_row, owner)
        remote = self._remote(executor, loop, per_row, direct, errors, ctx, owner)
        sids = [c.sid for c, _ in items]
        ids = [list(map(int, t)) for _, t in items]
        # Held experts compute in-process only when the executor says nothing needs recording (it
        # sets engine_local) or takes the rows they computed afterwards (book_local: privacy
        # accounting); an unmarked executor gets every routed row (fail closed).
        book_local = getattr(executor, "book_local", None)
        local = executor is None or bool(getattr(executor, "engine_local", False)) or book_local is not None
        held = [self.eng.held_experts(l) for l in self.moe_layers] if book_local is not None else None
        vx = self._vertices(vertices, loop, errors, ctx) if vertices is not None else None
        try:
            with direct.out(n) if direct is not None else contextlib.nullcontext():
                try:
                    got = await _finish(loop.run_in_executor(
                        _POOL, self.eng.forward, sids, ids, all_logits, self.threads, remote, local,
                        direct.plan if direct is not None else None, probe is not None, vx,
                        [_images(images)] if images else None))
                except ValueError as e:
                    if errors:
                        raise errors[0] from e
                    raise
        finally:
            if direct is not None:
                direct.book(per_row)
        lb, rows, rb = got[:3]
        if probe is not None:
            self._fill_probe(probe, got[3])
        logits = torch.frombuffer(bytearray(lb), dtype=torch.float32).view(rows, -1)
        self.expert_calls += n * self.a.top_k * len(self.moe_layers)
        self._gpu_experts_tick(n)
        if (on_layer is not None or held is not None) and self.moe_layers:
            routes = torch.frombuffer(bytearray(rb), dtype=torch.int32).view(len(self.moe_layers), n, self.a.top_k)
            if held is not None:
                book_local(self._held_rows(routes, held, per_row, owner))
            if on_layer is not None:
                for i, l in enumerate(self.moe_layers):
                    on_layer(l, routes[i].long())
        return logits

    @staticmethod
    def _held_rows(routes: torch.Tensor, held: list[list[bool]], per_row: bool,
                   owner: list[int] | None) -> Counter:
        """Rows the engine computed in-process (experts it held when the pass began), per executor
        work key: the expert alone, or (expert, item) as `_remote` keys them."""
        out: Counter = Counter()
        for i, mask in enumerate(held):
            hm = torch.tensor(mask, dtype=torch.bool)
            r = routes[i].long()
            rows, _ = hm[r].nonzero(as_tuple=True)
            for row, e in zip(rows.tolist(), r[hm[r]].tolist()):
                out[(e, row if owner is None else owner[row]) if per_row else e] += 1
        return out

    # -- GPU expert cache ----------------------------------------------------------------------

    def _gpu_experts_tick(self, rows: int) -> None:
        """Every REBALANCE_ROWS tokens, update the GPU expert cache in the background (one update
        at a time). Nothing to do without a GPU, under --gpu-experts all or none, or a dense model."""
        if kernels.GPU is None or kernels.GPU_EXPERTS in ("all", 0) or not self.moe_layers:
            return
        self._rows_since += rows
        if self._rows_since < REBALANCE_ROWS or (self._rebalancing is not None and not self._rebalancing.done()):
            return
        self._rows_since = 0
        self._rebalancing = _REBALANCE.submit(self.rebalance_gpu_experts)

    def rebalance_gpu_experts(self) -> dict | None:
        """One update of the GPU expert cache. The `auto` budget is measured once, at the first
        update (after the dense layers and the first chats' KV are on the GPU)."""
        if self._gpu_budget is None:
            self._gpu_budget = kernels.gpu_expert_budget()
            log.info("GPU expert cache: %.1f GiB on %s", self._gpu_budget / (1 << 30), kernels.GPU)
        try:
            r = self.eng.rebalance_gpu_experts(self._gpu_budget, REBALANCE_DECAY, REBALANCE_SWAPS)
        except Exception as e:                                   # the CPU kernels still run every expert
            log.warning("GPU expert cache update failed: %s", e)
            return None
        if r["added"] or r["removed"] or r["refused"]:
            log.debug("GPU expert cache: +%d -%d (%d refused), %d experts, %.2f GiB", r["added"],
                      r["removed"], r["refused"], r["experts"], r["bytes"] / (1 << 30))
        return r

    def gpu_expert_stats(self) -> dict:
        """Experts and bytes in the GPU cache, and the share of routed rows they served."""
        s = self.eng.gpu_expert_stats()
        rows = sum(x["rows"] for x in s)
        return {"experts": sum(x["experts"] for x in s), "bytes": sum(x["bytes"] for x in s),
                "gpu_share": sum(x["gpu_rows"] for x in s) / rows if rows else 0.0}

    def _fill_probe(self, probe: dict, layers: list[dict]) -> None:
        """What fired for the last position, from the engine's per-layer probe: per layer the head
        message sizes, chosen experts and gates, neuron-group activations of the dense MLP or shared
        expert, the residual's size, and with probe["lens_stride"] = n the logit-lens top token every
        n layers (the chat page's "what fired" view). probe["resid_vectors"] also keeps each
        layer's residual itself, as "resid_vec"."""
        stride = int(probe.get("lens_stride", 0))
        out = probe.setdefault("layers", {})
        for l, p in enumerate(layers):
            rec = out.setdefault(l, {})
            if p["heads"]:
                rec["heads"] = [round(v, 4) for v in p["heads"]]
            if p["experts"]:
                rec["experts"] = [[int(e), round(g, 4)] for e, g in p["experts"]]
            act = p["shared"] or p["mlp"]
            if act:
                scale = p["shared_gate"] if p["shared"] and p["shared_gate"] is not None else 1.0
                neurons(rec, torch.tensor(act).abs() * scale)
            h = torch.tensor(p["resid"])
            rec["resid"] = round(float(h.norm()), 2)
            if probe.get("resid_vectors"):                # the whole residual (layerdiff.py)
                rec["resid_vec"] = h
            if probe.get("keep_resid"):
                rec["state"] = h
            if stride and (l % stride == stride - 1 or l == self.a.layers - 1):
                z = self._final_norm(h.unsqueeze(0)) @ self._head().float().T
                v, i = z[0].softmax(-1).max(-1)
                rec["lens"] = [int(i), round(float(v), 4)]

    async def forward(self, ids: list[int], cache, executor=None, on_layer=None, probe: dict | None = None,
                      vertices=None, images: list | None = None):
        """New token ids for one chat -> logits for the last position. `vertices`: attention and
        dense FFN on owner shards (shard_forward.ShardForward). `images`: (row, (t, h, w) merged
        grid, embeddings [cells, hidden]) for the image rows among `ids` (vision.Prompt.images)."""
        return (await self._run([(cache, ids)], executor, False, on_layer, probe, vertices, images))[0]

    async def forward_staggered(self, ids: list[int], cache, executor, chunk: int, on_layer=None, probe=None,
                                images: list | None = None):
        """A long prompt in engine calls of about `chunk` tokens, so activation scratch stays bounded
        by the chunk (an image is never split across calls); a failed call leaves the cache where it
        started."""
        if probe is not None or chunk <= 0 or len(ids) <= chunk:
            return await self.forward(ids, cache, executor, on_layer=on_layer, probe=probe, images=images)
        start = cache.length
        # a DeltaNet state can't be rewound across calls: keep a copy of the session in the engine to
        # go back to. It costs one copy of what the cache held before this prompt (the DeltaNet state
        # is fixed size; only the few attention layers' KV grows), not of the prompt being read.
        snap = self.eng.snapshot(cache.sid) if self.a.hybrid else None
        try:
            for a, b, imgs in _chunks(len(ids), chunk, images or []):
                out = await self.forward(ids[a:b], cache, executor, on_layer=on_layer, images=imgs)
        except BaseException:
            if snap is not None:
                self.eng.restore(cache.sid, snap)
            else:
                cache.truncate(start)
            raise
        finally:
            if snap is not None:
                self.eng.drop_session(snap)
        return out

    async def decode_rows(self, ids: list[int], cache, executor=None, on_layer=None) -> torch.Tensor:
        """T tokens of one chat in one pass -> each position's logits [T, vocab] (speculation)."""
        return await self._run([(cache, ids)], executor, True, on_layer)

    async def decode_batch(self, ids: list[int], caches: list, executor=None, on_layer=None, probe=None):
        """One decode step for several chats -> [B, vocab]; row b is what chat b gets alone."""
        if probe is not None and len(caches) != 1:
            raise ValueError("a probe follows one session")
        if len(caches) != len(ids):
            raise ValueError(f"{len(ids)} tokens for {len(caches)} sessions")
        return await self._run([(c, [t]) for c, t in zip(caches, ids)], executor, False, on_layer, probe)

    async def batch(self, items: list[tuple[list[int], RustCache]], executor=None, on_layer=None) -> torch.Tensor:
        """New tokens for several chats in one engine call -> each one's last-position logits
        [B, vocab]: a decode step with prompt chunks riding in it (DecodeBatcher), so they share its
        expert round trips. Each row computes as it does alone, per row: the prompt rows leave
        ggml's 4-row GEMM, which a prompt pass of one chat may take, so their last bits can differ
        from that pass's (not from a decode step's)."""
        return await self._run([(c, list(t)) for t, c in items], executor, False, on_layer)

    def _head(self) -> torch.Tensor:
        w = self.d.get("lm_head")
        return self.d["embed"] if w is None else w

    def _final_norm(self, h: torch.Tensor) -> torch.Tensor:
        if self.a.qwen4:                  # the engine's probe residual is already the final mixer's output
            return h.float()
        a, x = self.a, h.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + a.rms_eps) * (a.norm_shift + self.d["norm"].float())

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """Final-normed rows [n, H] -> logits [n, vocab], in FP32 from the mapped dense file (the
        engine's own head runs at the dense precision)."""
        return (h.float() @ self._head().float().T) / self.a.logits_div


def _images(images: list) -> list:
    """forward's images as the engine takes them: (row, (t, h, w), FP32 bytes)."""
    out = []
    for row, grid, emb in images:
        e = torch.as_tensor(emb, dtype=torch.float32).contiguous()
        out.append((int(row), tuple(int(x) for x in grid), e.numpy().tobytes()))
    return out


def _chunks(n: int, chunk: int, images: list) -> list[tuple[int, int, list]]:
    """[a, b) row ranges of about `chunk` rows covering n, each cut moved past any image it would
    split, with the images inside each range (rows made relative to it)."""
    spans = sorted((int(r), int(r) + math.prod(g)) for r, g, _ in images)
    out, a = [], 0
    while a < n:
        b = min(a + chunk, n)
        for r0, r1 in spans:
            if r0 < b < r1:
                b = r1
        out.append((a, b, [(r - a, g, e) for r, g, e in images if a <= r < b]))
        a = b
    return out


def neurons(rec: dict, act: torch.Tensor, group: int = 128) -> None:
    """Neuron-group activation (the graph's NeuronGroup vertices) and the top neurons of |act|."""
    n = act.shape[0]
    rec["groups"] = [round(float(act[s:s + group].norm()), 4) for s in range(0, n, group)]
    v, i = act.topk(min(12, n))
    rec["top_neurons"] = [[int(a), round(float(b), 4)] for a, b in zip(i.tolist(), v.tolist())]
    rec["fired"] = int((act > act.max() * 0.1).sum())
    rec["neurons"] = n


def _parse(eid: str, ns: str) -> tuple[int | None, int]:
    if ns:
        if not eid.startswith(ns + ":"):
            return None, 0
        eid = eid[len(ns) + 1:]
    elif ":" in eid:
        return None, 0
    try:
        l, e = eid[1:].split(".E")
        return int(l), int(e)
    except ValueError:
        return None, 0
