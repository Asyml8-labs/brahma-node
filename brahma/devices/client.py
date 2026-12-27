# SPDX-License-Identifier: AGPL-3.0-only
"""The Python reference device for the attach protocol (docs/attach-protocol.md).

    brahma device run 'brahma-attach://192.168.1.10:47180/?id=d-...&key=...' [--budget-mb 2048]

It connects out to its parent, proves it holds the device key, loads the experts the parent
assigns (checking size and SHA-256), and answers expert calls with a NumPy FP32 kernel. It
reconnects with backoff when the connection drops. Ports to Android, iPhone and iPad behave the
same way; this file is also what Termux runs on Android.

Weights are kept as FP32, ready to multiply, so the client asks for experts whose FP16 payloads add
up to half of --budget-mb. Activations are never logged or stored: they exist only while a call is
computed and go back to the parent in its Result.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import platform
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .. import quant, version
from google.protobuf.message import DecodeError

from ..generated import attach_pb2 as apb
from . import wire

log = logging.getLogger("brahma.device")

TICK_S = 0.5
BACKOFF = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)
ENCODINGS = [apb.FP32, apb.FP16, apb.INT8, apb.INT4]


class Refused(Exception):
    """The parent refused this device (unknown, revoked, wrong version): reconnecting will not help."""


class AuthError(Exception):
    """The other end does not hold the device key: it is not this device's parent."""


class Kernel:
    """One expert, widened to FP32 once: y = (silu(x gateᵀ) * (x upᵀ)) downᵀ."""

    __slots__ = ("gu", "d", "ffn", "hidden")

    def __init__(self, raw: dict[str, np.ndarray]):
        self.ffn, self.hidden = int(raw["gate"].shape[0]), int(raw["gate"].shape[1])
        self.gu = np.ascontiguousarray(np.concatenate([raw["gate"], raw["up"]], 0).astype(np.float32).T)  # [H, 2F]
        self.d = np.ascontiguousarray(raw["down"].astype(np.float32).T)                                   # [F, H]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """[n, H] FP32 -> [n, H] FP32. BLAS runs the products on all cores, accumulating in FP32."""
        f = self.ffn
        h = x @ self.gu
        g, u = h[:, :f], h[:, f:]
        s = np.negative(g)
        with np.errstate(over="ignore"):
            np.exp(s, out=s)                      # e^(-g); inf for very negative g, giving silu = -0
        s += 1.0
        np.divide(g, s, out=s)                    # silu(g) = g / (1 + e^(-g))
        s *= u
        return s @ self.d


def compute_item(k: Kernel, t: apb.Tensor) -> apb.Tensor:
    """One item: decode the rows, run the kernel, encode the answer in the request's encoding and shape."""
    shape = tuple(int(d) for d in t.shape)
    numel = 1
    for d in shape:
        numel *= d
    if not shape or shape[-1] != k.hidden or numel == 0 or t.encoding not in ENCODINGS:
        raise wire.ProtocolError("call rows are not [n, H] in a known encoding")
    if len(t.data) != wire.tensor_bytes(numel, t.encoding):
        raise wire.ProtocolError("call rows have the wrong number of bytes")
    x = quant.decode(t.data, t.encoding, (numel,)).numpy().reshape(-1, k.hidden)
    y = k(x)
    return apb.Tensor(data=quant.encode(torch.from_numpy(y).view(shape), t.encoding, int4_v1=True), encoding=t.encoding, shape=shape)


class _Incoming:
    __slots__ = ("spec", "buf", "got", "error")

    def __init__(self, spec: apb.ExpertSpec, error: str = ""):
        self.spec, self.got, self.error = spec, 0, error
        self.buf = bytearray(spec.size) if not error else None


def _default_budget_mb() -> int:
    try:
        from ..profiler import ram_gb
        return int(min(ram_gb() * 1024 * 0.25, 4096))
    except Exception:
        return 1024


class DeviceClient:
    """One device. `run()` keeps it attached until `stop()`, a refusal or an authentication failure."""

    def __init__(self, link: wire.Link | str, budget_mb: float | None = None, max_inflight: int = 2,
                 platform_name: str = "python", device_model: str | None = None, charging: bool = True,
                 url: str | None = None, connect_kwargs: dict | None = None):
        self.link = wire.parse_link(link) if isinstance(link, str) else link
        self.url = url                                    # e.g. wss://<name>:47181/brahma/attach/v1 (docs/node-https.md)
        self.connect_kwargs = dict(connect_kwargs or {})  # e.g. ssl=, server_hostname=, host= for a mapped name
        ram = (budget_mb if budget_mb is not None else _default_budget_mb()) * 2**20
        self.budget = int(ram // 2)                       # FP16 payload bytes; FP32 in RAM is twice that
        self.max_inflight = max(1, int(max_inflight))
        self.platform, self.charging = platform_name, charging
        self.device_model = device_model or f"{platform.system()} {platform.machine()}"
        self.pool = ThreadPoolExecutor(max_workers=self.max_inflight, thread_name_prefix="device-expert")
        self.experts: dict[str, Kernel] = {}
        self.sizes: dict[str, int] = {}
        self.incoming: dict[str, _Incoming] = {}
        self.calls = self.items = self.overloaded = 0
        self.sessions = 0
        self.connected = asyncio.Event()
        self._stop = asyncio.Event()
        self._ws = None
        self._inflight = 0

    # -- lifecycle --------------------------------------------------------------------------------
    async def run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                await self.session()
            except (Refused, AuthError):
                raise
            except (OSError, asyncio.TimeoutError, wire.ProtocolError, ValueError, DecodeError) as e:
                log.info("device: connection to %s:%d ended: %s", self.link.host, self.link.port, type(e).__name__)
            except Exception as e:
                from websockets.exceptions import WebSocketException
                if not isinstance(e, WebSocketException):
                    raise
                log.info("device: connection ended: %s", type(e).__name__)
            if self._stop.is_set():
                break
            attempt = 0 if time.monotonic() - t0 > 30 else attempt + 1
            delay = BACKOFF[min(attempt, len(BACKOFF) - 1)] * random.uniform(0.8, 1.2)
            try:
                await asyncio.wait_for(self._stop.wait(), delay)
            except asyncio.TimeoutError:
                pass

    async def stop(self, reason: str = "stopping") -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None and getattr(self, "_sealer", None) is not None:
            try:
                await asyncio.wait_for(self._send(apb.Frame(goodbye=apb.Goodbye(reason=reason))), 1.0)
            except Exception:
                pass
            await ws.close()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    # -- one connection ---------------------------------------------------------------------------
    async def session(self) -> None:
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed
        link = self.link
        async with connect(self.url or link.ws_url(), max_size=wire.MAX_MESSAGE, compression=None, ping_interval=None,
                           open_timeout=10, close_timeout=1, proxy=None, user_agent_header=None,
                           **self.connect_kwargs) as ws:
            self._ws, self._sealer = ws, None
            self._send_lock = asyncio.Lock()
            try:
                async with asyncio.timeout(10):
                    await self._handshake(ws)
                self.sessions += 1
                self.connected.set()
                log.info("device %s: attached to %s:%d (node %d)", link.device_id, link.host, link.port, self.parent)
                ticker = asyncio.ensure_future(self._ticker(ws))
                try:
                    await self._receive(ws)
                except ConnectionClosed:
                    pass
                finally:
                    ticker.cancel()
            finally:
                self.connected.clear()
                self._ws = self._sealer = None
                self._drop_all()

    async def _handshake(self, ws) -> None:
        link = self.link
        dn = os.urandom(wire.NONCE_BYTES)
        await ws.send(wire.clear(apb.Frame(hello=apb.Hello(version=wire.VERSION, device_id=link.device_id,
                                                           device_nonce=dn, platform=self.platform,
                                                           app_version=version.__version__))))
        f = wire.open_clear(_binary(await ws.recv()))
        kind = f.WhichOneof("kind")
        if kind == "error":
            raise Refused(f.error.message[:200])
        if kind != "challenge":
            raise wire.ProtocolError(f"expected Challenge, got {kind}")
        c = f.challenge
        want = wire.parent_proof(link.key, link.device_id, dn, c.parent_nonce, c.parent_node_id)
        if len(c.parent_nonce) != wire.NONCE_BYTES or not hmac.compare_digest(c.parent_proof, want):
            raise AuthError("the parent's proof does not match this device's key")
        self.parent = c.parent_node_id
        await ws.send(wire.clear(apb.Frame(proof=apb.Proof(
            device_proof=wire.device_proof(link.key, link.device_id, dn, c.parent_nonce, c.parent_node_id)))))
        k_d2p, k_p2d = wire.session_keys(link.key, dn, c.parent_nonce)
        self._sealer, self._opener = wire.Sealer(k_d2p, wire.D2P), wire.Opener(k_p2d, wire.P2D)
        self._last_rx = self._last_tx = time.monotonic()
        await self._send(apb.Frame(capabilities=self.capabilities()))

    def capabilities(self) -> apb.Capabilities:
        return apb.Capabilities(memory_budget_bytes=self.budget, cores=os.cpu_count() or 1, encodings=ENCODINGS,
                                device_model=self.device_model[:64], charging=self.charging, thermal=0,
                                max_inflight=self.max_inflight)

    async def _send(self, frame: apb.Frame) -> None:
        async with self._send_lock:
            if self._sealer is None:
                raise ConnectionError("not attached")
            msg = self._sealer.seal(frame)
            await self._ws.send(msg)
            self._last_tx = time.monotonic()

    async def _ticker(self, ws) -> None:
        while True:
            await asyncio.sleep(TICK_S)
            now = time.monotonic()
            if now - self._last_rx > wire.IDLE_CLOSE_S:
                log.info("device: parent silent for 10 s, reconnecting")
                await ws.close()
                return
            if now - self._last_tx >= wire.HEARTBEAT_S:
                try:
                    await self._send(apb.Frame(heartbeat=apb.Heartbeat(time_ms=int(time.time() * 1e3),
                                                                       charging=self.charging)))
                except Exception:
                    return

    async def _receive(self, ws) -> None:
        while True:
            f = self._opener.open(_binary(await ws.recv()))
            self._last_rx = time.monotonic()
            kind = f.WhichOneof("kind")
            if kind == "call":
                self._on_call(f.call)
            elif kind == "weight_chunk":
                await self._on_chunk(f.weight_chunk)
            elif kind == "assign":
                await self._on_assign(f.assign)
            elif kind == "release":
                for eid in f.release.expert_ids:
                    self._drop(eid)
            elif kind == "heartbeat":
                pass
            elif kind == "goodbye":
                log.info("device: parent said goodbye: %s", f.goodbye.reason[:80])
                return
            elif kind == "error":
                msg = f.error.message[:200]
                if msg == "revoked":
                    self._stop.set()
                    raise Refused(msg)
                log.info("device: parent closed the session: %s", msg)
                return
            else:
                raise wire.ProtocolError(f"a parent may not send {kind}")

    # -- weights ----------------------------------------------------------------------------------
    def _used(self) -> int:
        return sum(self.sizes.values()) + sum(i.spec.size for i in self.incoming.values() if not i.error)

    async def _on_assign(self, a: apb.Assign) -> None:
        for spec in a.experts:
            eid = spec.expert_id
            if eid in self.incoming:
                raise wire.ProtocolError(f"{eid} assigned twice")
            self._drop(eid)
            h, f = int(spec.hidden), int(spec.ffn)
            error = ""
            if h <= 0 or f <= 0 or spec.size != 6 * h * f:
                error = "size is not 2 x 3 x hidden x ffn"
            elif len(spec.sha256) != 32:
                error = "sha256 must be 32 bytes"
            elif self._used() + spec.size > self.budget:
                error = "over the memory budget"
            self.incoming[eid] = _Incoming(spec, error)

    async def _on_chunk(self, c: apb.WeightChunk) -> None:
        inc = self.incoming.get(c.expert_id)
        if inc is None:
            raise wire.ProtocolError("weights for an expert that was not assigned")
        n = len(c.data)
        if not inc.error:
            if c.offset != inc.got or n > wire.CHUNK or inc.got + n > inc.spec.size:
                inc.error, inc.buf = "chunks out of order or past the expert's size", None
            else:
                inc.buf[inc.got:inc.got + n] = c.data
                inc.got += n
        if not c.last:
            return
        del self.incoming[c.expert_id]
        eid, spec = c.expert_id, inc.spec
        error = inc.error
        if not error and inc.got != spec.size:
            error = "payload shorter than its size"
        if not error and not hmac.compare_digest(hashlib.sha256(inc.buf).digest(), spec.sha256):
            error = "sha256 mismatch"
        if not error:
            payload, inc.buf = inc.buf, None
            k = await asyncio.get_running_loop().run_in_executor(
                self.pool, lambda: Kernel(wire.parse_raw(payload, int(spec.hidden), int(spec.ffn))))
            self.experts[eid], self.sizes[eid] = k, spec.size
        await self._send(apb.Frame(loaded=apb.Loaded(expert_id=eid, ok=not error, error=error)))

    def _drop(self, eid: str) -> None:
        self.experts.pop(eid, None)
        self.sizes.pop(eid, None)
        inc = self.incoming.get(eid)
        if inc is not None and not inc.error:
            inc.error, inc.buf = "released", None

    def _drop_all(self) -> None:
        self.experts.clear()
        self.sizes.clear()
        self.incoming.clear()

    # -- calls ------------------------------------------------------------------------------------
    def _on_call(self, call: apb.Call) -> None:
        self.calls += 1
        if self._inflight >= self.max_inflight:
            self.overloaded += 1
            r = apb.Result(call_id=call.call_id, items=[apb.ItemResult(expert_id=i.expert_id, status=apb.OVERLOADED)
                                                        for i in call.items])
            asyncio.ensure_future(self._reply(r))
            return
        self._inflight += 1
        asyncio.ensure_future(self._serve_call(call))

    async def _serve_call(self, call: apb.Call) -> None:
        try:
            r = await self.answer(call)
            if r is not None:
                await self._reply(r)
        except wire.ProtocolError as e:
            log.info("device: closing: %s", e)
            if self._ws is not None:
                await self._ws.close()
        finally:
            self._inflight -= 1

    async def answer(self, call: apb.Call) -> apb.Result | None:
        """The Result for one Call (tests override this to misbehave)."""
        kernels = [self.experts.get(i.expert_id) for i in call.items]
        return await asyncio.get_running_loop().run_in_executor(self.pool, self._compute, call, kernels)

    def _compute(self, call: apb.Call, kernels: list) -> apb.Result:
        t0 = time.perf_counter()
        out = []
        for item, k in zip(call.items, kernels):
            if k is None:
                out.append(apb.ItemResult(expert_id=item.expert_id, status=apb.NOT_HOSTED))
            else:
                out.append(apb.ItemResult(expert_id=item.expert_id, status=apb.OK, output=compute_item(k, item.tensor)))
                self.items += 1
        return apb.Result(call_id=call.call_id, items=out, compute_ms=(time.perf_counter() - t0) * 1e3)

    async def _reply(self, r: apb.Result) -> None:
        try:
            await self._send(apb.Frame(result=r))
        except Exception:
            pass                                    # the session is gone; the parent computed it


def _binary(msg) -> bytes:
    if not isinstance(msg, (bytes, bytearray)):
        raise wire.ProtocolError("text message")
    return bytes(msg)
