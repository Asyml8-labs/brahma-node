# SPDX-License-Identifier: AGPL-3.0-only
"""A model's chats on this node, run by the node's front (brahma-expertd).

Every reply runs in the front's token loop (native/dataplane/src/chat/node.rs over brahma-engine's
gen.rs): the prompt pass in chunks, decode steps batched across the node's chats, sampling,
speculation, stop strings and the prefix cache, with routed experts from this node's store and
from the other nodes that host them. HFEngine is how the node's Python features ask for a reply
(read-ahead, the remaining Python routes, benchmarks): `generate` sends the request over the
node's control channel to the front and returns its result dict, passing each event to `on_event`
as it comes. The front also runs what is built on replies: the layer cake and the multiplexer
(`orchestrate`, chat/layers.rs and chat/mux.rs) and the knowledge layer, which compacts attached
documents before a reply and reads the finished chat for facts (chat/knowledge.rs).

What stays here, per model: its files checked against the signed release before the front opens
them (`load`, which then names the node's models to the front: `chat_models`; the front renders
the chat template and tokenizes the prompt itself), the admission slots that --max-sessions and
loadfallback.py read, and the knowledge layer's work around a reply (compacting attached
documents before it, reading the chat after it).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import deque
from typing import TYPE_CHECKING

from . import effort, variants
from .models_api import chats_away

if TYPE_CHECKING:
    from .node import ShardNode

log = logging.getLogger("brahma.hfengine")

EVENTS_WAIT_S = 1.0            # chat_events waits this long for a new event before answering
START_TIMEOUT_S = 30.0         # the front answers chat_start once the reply is queued
LOAD_TIMEOUT_S = 3600.0        # a large model's dense layers can take minutes to open
REPLY_TIMEOUT_S = 24 * 3600.0  # a one-shot reply (`generate` op) as long as it takes
MESH_SYNC_S = 5.0              # how often the front hears where the chats' experts are (chat_mesh)
WIRE_BATCH_BYTES = 90 * 1024 * 1024        # FP32 rows one message to a LAN member may carry
FEDERATION_BATCH_BYTES = 3 * 1024 * 1024   # ... and to an internet peer

# A Control error reads "<exception name>: why" (chatplace.rs, node.py): raised here as that
# exception, so callers that catch ValueError for a bad request still do.
_ERRORS = {"ValueError": ValueError, "KeyError": KeyError, "PermissionError": PermissionError,
           "RuntimeError": RuntimeError, "TimeoutError": TimeoutError}


def _raise(err: str):
    name, sep, why = str(err).partition(": ")
    exc = _ERRORS.get(name) if sep else None
    raise exc(why) if exc is not None else RuntimeError(str(err))


def _pixels(img) -> dict:
    """A PIL image as the front's chat requests carry it (chat/mod.rs): {"width", "height", "rgb":
    base64 of the RGB bytes, row by row}."""
    import base64
    rgb = img.convert("RGB")
    return {"width": rgb.width, "height": rgb.height, "rgb": base64.b64encode(rgb.tobytes()).decode()}


async def _quiet(ev: dict) -> None:
    """An orchestrated reply asked for without events: they are read and dropped."""


class RealSpec:
    """What a node needs to know about a converted model without loading it."""

    def __init__(self, model_dir: str):
        from . import weights
        from .hfmoe import Arch
        self.source_dir = os.path.abspath(model_dir)
        weights.require_current(self.source_dir)
        with open(os.path.join(model_dir, "arch.json")) as f:
            self.arch = Arch(**json.load(f))
        a = self.arch
        self.name = a.name or os.path.basename(self.source_dir)
        self.hidden = a.hidden
        self.layers = a.layers
        self.experts_per_layer = a.experts
        self.top_k = a.top_k
        self.expert_ids = a.expert_ids
        self.expert_mb = (2 if a.model_type == "ergo" else 3) * a.hidden * a.ffn * 2 / 2**20     # FP16, on disk or not


class HFEngine:
    READ_AHEAD_MIN_NEW = 16             # draft tokens a read-ahead needs beyond what the front holds

    def __init__(self, node: "ShardNode", spec: RealSpec | None = None, ns: str = ""):
        """`spec`: the model this engine runs (default: the node's primary); `ns`: its expert-id
        namespace, "" for the primary (multimodel.py)."""
        self.node = node
        self.spec: RealSpec = spec if spec is not None else node.spec
        self.ns = ns
        self.tok = None
        self.loaded = False                  # the front has this model open
        self._lock = asyncio.Lock()
        self.tokens_generated = self.tokens_prefilled = 0
        self.token_latency = deque(maxlen=4000)
        self.active_sessions = 0             # this engine's replies in flight
        self.replies = self.cancelled = 0

    # -- the model ------------------------------------------------------------------------
    def warm(self) -> "asyncio.Task[bool]":
        """Start loading the model in the background and return at once. The returned task ends
        True once the model is loaded, or False if loading failed: the failure is logged with its
        traceback, never raised. Calling it again while a load runs returns the same task."""
        task = getattr(self, "_warm_task", None)
        if task is not None and not task.done():
            return task

        async def _load() -> bool:
            try:
                await self.load()
                return True
            except Exception:
                log.warning("warm-up failed", exc_info=True)
                return False

        self._warm_task = asyncio.get_running_loop().create_task(_load())  # held, so it isn't collected
        return self._warm_task

    def front_restarted(self) -> None:
        """The front crashed and was started again: it has no model open. Has this one opened again
        when it was open, or was being opened, in the front that ended."""
        old = getattr(self, "_warm_task", None)
        loading = old is not None and not old.done()
        if not (self.loaded or loading):
            return
        self.loaded = False

        async def _again() -> bool:
            if loading:
                await asyncio.wait({old})       # it fails with the front it was talking to
                if self.loaded:
                    return True
            self._warm_task = None
            return await self.warm()

        self._warm_task = asyncio.get_running_loop().create_task(_again())

    async def load(self):
        """Check the model's files against the node's release, load its tokenizer and have the
        front open it. Blocks until complete; errors are raised. -> the tokenizer."""
        async with self._lock:
            if not self.loaded:
                node = self.node
                if getattr(node, "release_error", None) or (
                        getattr(node, "release", None) and not await node._dense_ok(self.spec.source_dir)):
                    from .verify import IntegrityError
                    raise IntegrityError("dense.safetensors does not match the signed release, or the release does "
                                         "not list it (its signer must sign it again); not loading it")
                rel = getattr(node, "release", None)
                if rel is not None:                  # arch.json and the tokenizer, when the release lists them
                    bad = [n for n in rel.files if n != "dense.safetensors"
                           and not await asyncio.to_thread(rel.check_file, self.spec.source_dir, n)]
                    bad += await asyncio.to_thread(rel.unlisted, self.spec.source_dir)
                    if bad:
                        from .verify import IntegrityError
                        raise IntegrityError(f"{', '.join(bad[:5])} do not match the signed release, or it does "
                                             "not list them (its signer signs again: brahma release sign); not loading")
                if self.tok is None:
                    from ._native import Tokenizer         # tokenizer and chat template in Rust
                    self.tok = await asyncio.to_thread(Tokenizer, os.path.join(self.spec.source_dir, "tokenizer"))
                await self._open_in_front()
        return self.tok

    async def _open_in_front(self) -> None:
        """Name this node's checked models to the front (`chat_models`), this one included. One
        node-wide lock: the op sets the whole list, so two models loading at once must not each
        send a list without the other."""
        node = self.node
        lock = node.__dict__.setdefault("_chat_models_lock", asyncio.Lock())
        async with lock:
            ms = getattr(node, "models", None)
            engines = list(ms.engines.values()) if ms is not None else [self]
            if self not in engines:
                engines.append(self)
            models = [{"dir": e.spec.source_dir, "name": e.spec.name, "ns": e.ns, "primary": not e.ns,
                       "variants": await asyncio.to_thread(variants.for_front, e.spec.source_dir)}
                      for e in engines if e is self or e.loaded]
            try:
                book_mesh(node, await self._front(await mesh_state(node), START_TIMEOUT_S))
            except Exception as e:                  # the chats still run, on this node's own experts
                log.warning("node %d: the front did not take the mesh's routes: %s", node.node_id, e)
            if chats_away(node):                    # too small for the primary's dense layers (meshswitch.py)
                for m in models:
                    m["away"] = m["primary"]
            r = await self._front({"op": "chat_models", "node_id": int(node.node_id), "models": models},
                                  LOAD_TIMEOUT_S)
            for err in r.get("variant_errors") or []:
                log.warning("node %d: a model variant is off: %s", node.node_id, err)
            self.loaded = True
            if node.__dict__.get("_mesh_sync") is None:
                node._mesh_sync = asyncio.get_running_loop().create_task(_mesh_loop(self))
            log.info("node %d: the front runs chats on %s", node.node_id, ", ".join(r.get("models") or []))

    def sampling(self) -> effort.Sampling:
        """This model's sampling defaults: its generation_config.json over effort.DEFAULTS (the
        front reads the same file; this is for callers that show them)."""
        s = getattr(self, "_sampling", None)
        if s is None:
            s = self._sampling = effort.sampling_for(getattr(self.spec, "source_dir", None))
        return s

    def native_images(self) -> bool:
        """The model reads images itself: its export has a vision tower, which the front's token
        loop runs (chat/node.rs). Other models' chat images go through the captioner."""
        return bool(getattr(getattr(self.spec, "arch", None), "vision", None))

    # -- admission ----------------------------------------------------------------------------
    def max_sessions(self) -> int:
        """Chats this node runs at once (--max-sessions; 0 = auto: 4 per logical core,
        node.host_cores, and at least 8). More wait their turn here and in the front."""
        n = int(getattr(self.node.cfg, "max_sessions", 0) or 0)
        if n <= 0:
            from .node import host_cores
            n = auto_sessions(host_cores())
        return n

    def _slots(self) -> asyncio.Semaphore:
        """This model's admission slots (--max-sessions), made on first use."""
        if getattr(self, "_admission", None) is None:
            self._admission = asyncio.Semaphore(self.max_sessions())
            self.queued = self.admitted_waits = 0
        return self._admission

    def has_free_slot(self) -> bool:
        """A chat sent to this model now would start at once (loadfallback.py)."""
        return not self._slots().locked()

    async def generate(self, *args, **kw) -> dict:
        sem = self._slots()
        if sem.locked():
            self.admitted_waits += 1                     # this chat waited for a slot (telemetry)
        lf = getattr(self.node, "load_fallback", None)   # loadfallback.py: several models only
        self.queued += 1
        try:
            if lf is None:
                await sem.acquire()
                eng, info = self, None
            else:
                eng, info = await lf.admit(self, kw)     # a slot here, or on a smaller model
        finally:
            self.queued -= 1
        try:
            if info is None:
                return await self._generate(*args, **kw)
            return await lf.run(eng, info, args, kw)
        finally:
            eng._slots().release()

    async def _generate(self, prompt: str = "", max_new: int = 128, temperature: float | None = None,
                        seed: int = 0, on_event=None, messages: list | None = None, top_p: float | None = None,
                        resume: bool = False, probe: bool = False, lens: int = 0,
                        privacy_mode: str | None = None, cache_scope: str | None = None, top_k: int | None = None,
                        repetition_penalty: float | None = None, knowledge: bool = True,
                        fallback: bool = True, tools: list | None = None, stop: list | None = None,
                        token_ids: bool = False, images: list | None = None,
                        orchestrate: str | None = None) -> dict:
        """One reply, run by the front. `token_ids=True`: the reply also carries prompt_ids and
        token_ids, the exact tokens (benchmark reference checks). `knowledge=False`: the front
        neither compacts the chat's documents nor reads the reply for facts (chat/knowledge.rs). `fallback=False`: generate() keeps this chat
        on this model however long it waits (loadfallback.py). `cache_scope`: who is asking (an
        account id); the front's prefix cache reuses K/V only within a scope and privacy mode.
        Sampling settings left as None are the model's (its generation_config.json, else
        effort.DEFAULTS). `tools`: function specs rendered by the model's chat template, a call the
        reply writes held to their grammar (both checked by the front: ValueError). `stop`:
        strings that end the reply; the text ends before the first one, and the result's "stop"
        is "stop". `images`: PIL images the model reads before the last user message's text (a
        model with a vision tower, native_images), sent to the front as RGB pixels.
        `orchestrate`: "layers" (the layer cake) or "mux" (the multiplexer) runs the chat over the
        node's models in the front (text only: no images); its own events ({"type": "layers" |
        "mux" | "revise" | "mux_report"}) come to `on_event` with the shown reply's."""
        from . import privacy
        if images and not self.native_images():
            raise ValueError("this model reads no images itself: images go through the captioner")
        effort.check(temperature=temperature, top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty)
        # ValueError on an unknown mode, before any work; None is the node's --privacy-default
        mode = privacy.mode_of(privacy_mode, getattr(self.node.cfg, "privacy_default", privacy.DEFAULT_MODE))
        await self.load()
        req = {"prompt": prompt or "", "messages": messages, "max_new": int(max_new), "temperature": temperature,
               "top_p": top_p, "top_k": top_k, "repetition_penalty": repetition_penalty, "seed": int(seed) & (2**64 - 1),
               "model": self.spec.name, "stop": stop or None, "tools": tools, "resume": bool(resume),
               "privacy_mode": mode, "cache_scope": str(cache_scope or "owner"), "probe": bool(probe),
               "lens": int(lens or 0), "fallback": bool(fallback), "token_ids": bool(token_ids),
               "knowledge": bool(knowledge)}
        if images:
            req["images"] = [_pixels(im) for im in images]
        if orchestrate is not None:
            if orchestrate not in ("layers", "mux"):
                raise ValueError(f"orchestrate must be layers or mux, not {orchestrate!r}")
            if images:
                raise ValueError("orchestrated chats read text only: no images")
            req["orchestrate"] = orchestrate
        self.active_sessions += 1
        try:
            if on_event is None and orchestrate is None:
                r = await self._front({"op": "generate", **req}, REPLY_TIMEOUT_S)
                result = r.get("result") or {}
            else:
                result = await self._stream(req, on_event or _quiet)
        finally:
            self.active_sessions -= 1
        self.replies += 1
        self.tokens_generated += int(result.get("new_tokens") or 0)
        self.tokens_prefilled += max(0, int(result.get("prompt_tokens") or 0) - int(result.get("cached_tokens") or 0))
        self.token_latency.extend(result.get("token_latency_s") or [])
        return result

    async def _front(self, req: dict, timeout: float) -> dict:
        """A control-channel request to the front; its error raised as the exception it names."""
        srv = getattr(self.node, "expertd", None)
        if srv is None or srv.control is None:
            raise ConnectionError("the node's front is not running")
        r = await srv.control.request(req, timeout=timeout)
        if not r.get("ok"):
            _raise(r.get("error") or "the front refused the reply")
        return r

    async def _stream(self, req: dict, on_event) -> dict:
        """chat_start, then chat_events until the reply is done, each event to `on_event`; a
        cancelled caller cancels the reply in the front (chat_cancel)."""
        started = await self._front({"op": "chat_start", **req}, START_TIMEOUT_S)
        cid, after = started["id"], 0
        try:
            while True:
                r = await self._front({"op": "chat_events", "id": cid, "after": after, "wait_s": EVENTS_WAIT_S},
                                      EVENTS_WAIT_S + START_TIMEOUT_S)
                for ev in r.get("events") or []:
                    if ev.get("type") in ("result", "error"):
                        continue
                    await on_event(ev)
                after = int(r.get("next", after))
                if r.get("done"):
                    if r.get("error"):
                        _raise(r["error"])
                    result = r.get("result")
                    if not isinstance(result, dict):
                        raise RuntimeError("the front ended the reply without a result")
                    result.pop("type", None)
                    return result
        except BaseException:
            self.cancelled += 1
            try:
                await asyncio.shield(self._front({"op": "chat_cancel", "id": cid}, START_TIMEOUT_S))
            except Exception as e:                  # the front is gone: so is the reply
                log.debug("chat_cancel %s: %s", cid, e)
            raise

    # -- read-ahead: a draft read into the front's prefix cache while it is written ------------
    def _ra_state(self) -> dict:
        st = self.__dict__.get("_ra")
        if st is None:
            st = self.__dict__["_ra"] = {"task": None, "job": None, "next": None,
                                         "stats": {"runs": 0, "tokens": 0, "queued": 0, "errors": 0}}
        return st

    def _node_busy(self) -> int:
        """Chats running on this node, every model's (multimodel.py): read-ahead waits for all."""
        models = getattr(self.node, "models", None)
        engines = models.engines.values() if models is not None and len(models) > 1 else (self,)
        return sum(int(getattr(e, "active_sessions", 0) or 0) for e in engines)

    def read_ahead_stats(self) -> dict:
        st = self._ra_state()
        return {"on": getattr(self.node.cfg, "read_ahead", "on") != "off",
                "running": st["job"] is not None, **st["stats"]}

    async def read_ahead(self, messages: list, privacy_mode: str | None = None,
                         cache_scope: str | None = None) -> dict:
        """Read the draft `messages` (the latest user message still being written) into the front's
        prefix cache in the background: a reply of one token in the front, whose prompt's K/V the
        prefix cache keeps, so the chat sent later reads only what changed. Only in private mode
        (no untrusted node sees a message the user has not sent) and only while no chat runs on
        this node. -> {"status": "started" | "queued" | "skipped", "reason", "tokens"}."""
        from . import privacy
        st = self._ra_state()
        stats = st["stats"]

        def skip(reason: str) -> dict:
            stats[f"skipped_{reason}"] = stats.get(f"skipped_{reason}", 0) + 1
            return {"status": "skipped", "reason": reason}
        mode = privacy.mode_of(privacy_mode)                  # ValueError on an unknown mode
        if getattr(self.node.cfg, "read_ahead", "on") == "off":
            return skip("off")
        if float(getattr(self.node.cfg, "prefix_cache_mb", 0) or 0) <= 0:
            return skip("cache_off")
        if mode != privacy.PRIVATE:
            return skip("mesh_mode")
        if not self.loaded or self.tok is None:
            return skip("not_loaded")
        if self._node_busy():
            return skip("busy")
        n = await asyncio.to_thread(self._draft_tokens, messages)
        if n < self.READ_AHEAD_MIN_NEW:
            return skip("short")
        job = (str(cache_scope or "owner"), messages, n)
        if st["task"] is not None:
            st["next"] = job                                 # after the one running: the latest draft
            stats["queued"] += 1
            return {"status": "queued", "tokens": n}
        st["job"] = job
        st["task"] = asyncio.ensure_future(self._ra_loop(job))
        return {"status": "started", "tokens": n}

    def _draft_tokens(self, messages: list) -> int:
        """The draft's prompt tokens through the model's chat template (the Rust tokenizer's), or, for
        one the template refuses (a system role it has no place for: the front folds it), the
        messages' text alone: the read-ahead only needs to know the draft is worth reading."""
        try:
            return len(self.tok.apply_chat_template(messages, add_generation_prompt=True))
        except Exception:
            text = "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
            return len(self.tok(text, add_special_tokens=False).input_ids)

    async def _ra_loop(self, job) -> None:
        st = self._ra_state()
        try:
            while job is not None:
                st["job"] = job
                scope, messages, n = job
                await self._generate(messages=messages, max_new=1, temperature=0, privacy_mode="private",
                                     cache_scope=scope, knowledge=False)
                st["stats"]["runs"] += 1
                st["stats"]["tokens"] += n
                job, st["next"] = st["next"], None
                if job is not None and self._node_busy():
                    job = None
        except asyncio.CancelledError:
            raise
        except Exception as e:                               # best effort: the chat itself still works
            st["stats"]["errors"] += 1
            log.warning("read-ahead failed: %s: %s", type(e).__name__, e)
        finally:
            st["job"] = st["next"] = st["task"] = None


# generate() queues for an admission slot and passes everything on to _generate(); its signature is
# _generate's, so callers (and tests/test_engine_api.py) see the real keywords.
HFEngine.generate.__wrapped__ = HFEngine._generate


# -- where the chats' experts are: pushed to the front (chat/mesh.rs) ------------------------
def _host(node, nid: int) -> dict | None:
    """A member as the front's expert client dials it (the channel every other call to it uses), or
    None when this node has no verified channel to it."""
    m = node.members.get(nid)
    if m is None:
        return None
    try:
        addr, via = node.route_of(nid)
    except (ConnectionError, KeyError):
        return None
    federated = getattr(node, "federated_link", None)
    verifier = getattr(node, "verifier", None)
    rate, public = 0.0, False
    if verifier is not None:
        r, _, public = verifier.rate(nid)
        rate = float(r) if verifier.on else 0.0     # spot checks the front draws (verify.py `wants`)
    wan = getattr(node, "crosses_wan", None)
    h = {"id": int(nid), "encoding": int(node.wire_encoding(nid)),
         "max_bytes": FEDERATION_BATCH_BYTES if federated and federated(nid) else WIRE_BATCH_BYTES,
         "trusted": bool(node.trust.trusted(nid)), "trust": float(node.routing.trust(nid)),
         "operator": node.trust.operator(nid), "wan": bool(wan(nid)) if wan else False,
         "public": bool(public), "rate": rate,
         "board": int(m.get("board") or 0), "lan": not m.get("key"), "zone": m.get("zone") or None}
    if via is not None:                                 # a far peer, through its leader's LAN port
        h.update(addr=addr, via=int(via))
    elif m.get("key"):                                  # federated: its pinned certificate and session
        addr = f"{m['host']}:{m['port']}"
        der = getattr(node.peers, "pin_der", {}).get(addr)
        if der is None:
            return None
        import base64
        h.update(addr=addr, cert=base64.b64encode(der).decode())
        session = node.peers.sessions.get(addr)
        if session:
            h["session"] = session
    else:
        h["addr"] = f"{m['host']}:{m['port']}"
        xq = int(m.get("xq") or 0)                      # its front's QUIC port, when it has one
        if xq and getattr(node.cfg, "expert_quic", "off") == "on":
            h["quic"] = f"{m['host']}:{xq}"
    return h


async def mesh_state(node) -> dict:
    """The `chat_mesh` push: the registry's live routes (`routes_all`) and every member they name
    that this node has a channel to. Without a reachable registry the routes are empty and the
    front runs every expert itself (hosted there, or from the model's files)."""
    try:
        live = await node.call_coordinator("routes_all", timeout=10) or {}
    except Exception as e:
        log.debug("routes_all: %s", e)
        live = {}
    routes = [{"expert": eid, "version": int(r.get("version") or 0), "hosts": [int(h) for h in r.get("hosts") or []]}
              for eid, r in live.items() if isinstance(r, dict)]
    ids = sorted({h for r in routes for h in r["hosts"]} - {int(node.node_id)})
    hosts = [h for h in (_host(node, nid) for nid in ids) if h is not None]
    cfg = node.cfg
    return {"op": "chat_mesh", "node_id": int(node.node_id), "board": int(getattr(cfg, "board", 0) or 0),
            "max_share": float(getattr(cfg, "max_operator_share", 0.5)),
            "edge_layers": int(getattr(cfg, "trusted_edge_layers", 1)),
            "decode_wan": getattr(cfg, "decode_wan", "never"), "hosts": hosts, "routes": routes}


def book_mesh(node, r: dict) -> None:
    """What the front's chats left since the last push (its `chat_mesh` answer): the work each host
    computed, into this period's work receipts, and the spot checks' verdicts, into the verifier's
    reputation (which moves routing trust) and, for a match, the receipts' verified rows."""
    receipts = getattr(node, "receipts", None)
    if receipts is not None:
        for m in r.get("meter") or []:
            receipts.record(int(m["host"]), str(m["model"]), "expert", m.get("experts") or [],
                            int(m.get("rows") or 0), calls=int(m.get("calls") or 1))
    verifier = getattr(node, "verifier", None)
    if verifier is not None:
        for c in r.get("checks") or []:
            verifier.checked(int(c["host"]), str(c["expert"]), c.get("event") == "ok", int(c.get("rows") or 1))


async def _mesh_loop(eng: "HFEngine") -> None:
    """Every MESH_SYNC_S, the front hears the mesh as it is now (members come and go, experts
    move), and at once when the coordinator moves a route (node.op_invalidate_routes sets
    `_mesh_kick`): a host placed a moment ago serves the next token, not one 5 s later. One loop
    per node, whichever engine started it."""
    node = eng.node
    kick = node.__dict__.setdefault("_mesh_kick", asyncio.Event())
    while True:
        try:
            await asyncio.wait_for(kick.wait(), MESH_SYNC_S)
        except asyncio.TimeoutError:
            pass
        kick.clear()
        try:
            book_mesh(node, await eng._front(await mesh_state(node), START_TIMEOUT_S))
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.debug("chat_mesh: %s", e)


def auto_sessions(threads: int) -> int:
    """--max-sessions 0: 4 chats per logical core, at least 8."""
    return max(8, 4 * max(1, int(threads)))


def prompt_threads(cfg) -> int:
    """The front's engine threads for this node: --dense-threads, or with 0 (auto) the measured thread
    knee less one above two (node.matmul_threads); 0 (the front's own choice) on emulated nodes, which
    share one machine."""
    n = int(getattr(cfg, "dense_threads", 0) or 0)
    if n > 0:
        return n
    if getattr(cfg, "emulate", False):
        return 0
    from .node import matmul_threads
    return matmul_threads()
