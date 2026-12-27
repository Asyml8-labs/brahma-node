# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma Link Weave: using every internet link a node has, and asking routers to help.

Link bonding (LACP, 802.3ad) needs one switch at both ends of the bonded links, which
links from different providers never share. So a node aggregates at the application layer,
with traffic split into three lanes that want different things:

* **Token lane.** Hidden vectors and expert outputs: small, on the critical path of every
  token. They take the link with the lowest *effective* latency (round trip + 2 x jitter +
  a loss penalty). With a second healthy link they are **hedged**: if no reply arrives within
  the primary's learned p90, the same request goes out on the second link and the first
  reply wins. Hedges are capped at a share of requests, so duplicate traffic stays small.
  Requests must be idempotent (they are: an expert call is a pure function of its input).
* **Bulk lane.** Expert pulls, model sync, KV migration: large and not latency-bound. Payloads
  are cut into chunks and each link takes the next chunk as soon as it is free, unless another
  link would finish it much sooner. At the tail, idle links **race** chunks that are running
  late on a slow link, so one slow link can't hold up the whole transfer.
* **Control lane.** Heartbeats and membership: tiny, and sent on every link, so losing one
  link costs no failover time.

Each lane also carries a **DSCP mark** (RFC 4594 classes, mapped to Wi-Fi access categories
by RFC 8325): the token lane is AF41 (Wi-Fi video queue), control is CS2, and bulk is
Lower Effort (RFC 8622), so Brahma's big transfers yield to the household's own traffic.
"""
from __future__ import annotations

import asyncio
import socket
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable, TypeVar

T = TypeVar("T")

# Lane -> DSCP code point. Shifted left by 2 into the IP TOS / IPv6 traffic-class byte.
DSCP = {"token": 34, "control": 16, "bulk": 1}       # AF41, CS2, LE
LOSS_PENALTY_MS = 200.0                              # a lost packet costs about one TCP RTO


def mark(sock: socket.socket, lane: str) -> bool:
    """Tag a socket's packets for router QoS. Unprivileged on macOS and Linux."""
    tos = DSCP[lane] << 2
    try:
        if sock.family == socket.AF_INET6:
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_TCLASS, tos)
        else:
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, tos)
        return True
    except OSError:
        return False


@dataclass
class LinkState:
    name: str
    rtt_ms: float | None = None
    jitter_ms: float = 0.0
    loss: float = 0.0
    down_mb_s: float = 0.0
    up_mb_s: float = 0.0
    healthy: bool = True
    failures: int = 0
    p90_ms: float | None = None

    @classmethod
    def from_probe(cls, r: dict) -> "LinkState":
        rtt = r.get("rtt") or r.get("gateway_rtt") or {}      # gateway only, when no mothership answered
        return cls(r.get("name", "?"), rtt.get("p50_ms"), rtt.get("jitter_ms", 0.0), rtt.get("loss", 0.0),
                   r.get("down_mb_s", 0.0), r.get("up_mb_s", 0.0),
                   healthy=rtt.get("p50_ms") is not None, p90_ms=rtt.get("p90_ms"))

    @property
    def effective_ms(self) -> float:
        if self.rtt_ms is None or not self.healthy:
            return float("inf")
        return self.rtt_ms + 2 * self.jitter_ms + self.loss * LOSS_PENALTY_MS

    def observe(self, rtt_ms: float, alpha: float = 0.2) -> None:
        """Fold a live round trip in (EWMA), as RFC 6298 does for TCP."""
        if self.rtt_ms is None:
            self.rtt_ms, self.jitter_ms = rtt_ms, rtt_ms / 2
        else:
            self.jitter_ms += alpha * (abs(rtt_ms - self.rtt_ms) - self.jitter_ms)
            self.rtt_ms += alpha * (rtt_ms - self.rtt_ms)
        self.p90_ms = self.rtt_ms + 2 * self.jitter_ms
        self.failures, self.healthy = 0, True

    def fail(self) -> None:
        self.failures += 1
        if self.failures >= 3:
            self.healthy = False


@dataclass
class Plan:
    mode: str                                        # single | hedged | none
    token: str | None
    hedge: str | None
    hedge_after_ms: float | None
    bulk_weights: dict[str, float] = field(default_factory=dict)
    control: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "token": self.token, "hedge": self.hedge,
                "hedge_after_ms": self.hedge_after_ms, "bulk_weights": self.bulk_weights,
                "control": self.control, "dscp": DSCP}


def plan(links: list[LinkState]) -> Plan:
    up = sorted((lk for lk in links if lk.effective_ms < float("inf")), key=lambda lk: lk.effective_ms)
    if not up:
        return Plan("none", None, None, None)
    primary = up[0]
    # A hedge pays when the second link answers before a lost packet on the primary would be
    # retransmitted (about one RTO), so a satellite link never hedges a fiber one.
    second = next((lk for lk in up[1:] if lk.effective_ms < primary.effective_ms + LOSS_PENALTY_MS), None)
    bw = {lk.name: max(lk.down_mb_s, 0.0) for lk in up}
    total = sum(bw.values())
    weights = {n: round(v / total, 3) for n, v in bw.items()} if total else {up[0].name: 1.0}
    after = round(primary.p90_ms or primary.effective_ms, 2)
    return Plan("hedged" if second else "single", primary.name, second.name if second else None,
                after if second else None, weights, [lk.name for lk in up])


class Weave:
    """Runs requests over named links according to the current plan."""

    def __init__(self, links: list[LinkState], hedge_share: float = 0.1):
        self.links = {lk.name: lk for lk in links}
        self.hedge_share = hedge_share
        self.requests = self.hedges = 0
        self.bytes_by_link: dict[str, int] = {n: 0 for n in self.links}

    @property
    def plan(self) -> Plan:
        return plan(list(self.links.values()))

    def _may_hedge(self) -> bool:
        return self.hedges < self.hedge_share * self.requests + 2      # small burst allowance

    async def _timed(self, link: str, send: Callable[[str], Awaitable[T]]) -> T:
        t0 = time.perf_counter()
        try:
            r = await send(link)
        except Exception:
            self.links[link].fail()
            raise
        self.links[link].observe((time.perf_counter() - t0) * 1e3)
        return r

    async def hedged(self, send: Callable[[str], Awaitable[T]]) -> T:
        """Token lane: primary link, hedged on the second when the primary runs late or fails."""
        p = self.plan
        if p.token is None:
            raise ConnectionError("no healthy link")
        self.requests += 1
        first = asyncio.ensure_future(self._timed(p.token, send))
        if p.hedge is None:
            return await first
        done, _ = await asyncio.wait({first}, timeout=(p.hedge_after_ms or 0) / 1e3)
        if done and not first.exception():
            return first.result()
        if not done and not self._may_hedge():
            return await first
        self.hedges += 1
        second = asyncio.ensure_future(self._timed(p.hedge, send))
        pending = {second} if done else {first, second}
        last_error: BaseException | None = first.exception() if done else None
        while pending:
            finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for f in finished:
                if f.exception() is None:
                    for other in pending:
                        other.cancel()
                    return f.result()
                last_error = f.exception()
        raise last_error or ConnectionError("all links failed")

    async def striped(self, total: int, fetch: Callable[[str, int, int], Awaitable[bytes]],
                      chunk: int = 1 << 20, slow_factor: float = 2.0, race_after: float = 1.5) -> bytes:
        """Bulk lane: fetch(link, offset, size) chunks over every healthy link, then reassemble."""
        names = [n for n in self.plan.control]
        if not names:
            raise ConnectionError("no healthy link")
        todo = list(range(0, total, chunk))
        parts: dict[int, bytes] = {}
        running: dict[int, tuple[str, float, float]] = {}   # offset -> (link, start, expected s)
        rate = {n: max(self.links[n].down_mb_s, 0.1) * (1 << 20) for n in names}   # bytes/s estimates
        rtt = {n: (self.links[n].rtt_ms or 1.0) / 1e3 for n in names}
        done_evt = asyncio.Event()

        def expected(n: str, size: int) -> float:
            return rtt[n] + size / rate[n]

        def pick(n: str) -> int | None:
            if todo:
                off = todo[0]
                size = min(chunk, total - off)
                others = [m for m in names if m != n and self.links[m].healthy]
                best_other = min((expected(m, size) for m in others), default=float("inf"))
                if expected(n, size) > slow_factor * best_other and any(
                        all(r[0] != m for r in running.values()) for m in others):
                    return None                     # a faster link is idle: leave this chunk to it
                return todo.pop(0)
            now = time.perf_counter()                # tail: race the chunk that is most overdue
            late = [(now - st - exp, off) for off, (ln, st, exp) in running.items()
                    if ln != n and off not in parts and now - st > race_after * exp]
            return max(late)[1] if late else None

        async def worker(n: str) -> None:
            while not done_evt.is_set() and self.links[n].healthy:
                off = pick(n)
                if off is None:
                    if not todo and not running:
                        return
                    await asyncio.sleep(0.005)
                    continue
                size = min(chunk, total - off)
                running.setdefault(off, (n, time.perf_counter(), expected(n, size)))
                t0 = time.perf_counter()
                try:
                    data = await fetch(n, off, size)
                except Exception:
                    self.links[n].fail()
                    if off not in parts and running.get(off, ("",))[0] == n:
                        running.pop(off, None)
                        todo.insert(0, off)
                    continue
                took = max(time.perf_counter() - t0, 1e-6)
                rate[n] = 0.7 * rate[n] + 0.3 * (size / max(took - rtt[n], took / 2))
                if off not in parts:
                    parts[off] = data
                    self.bytes_by_link[n] = self.bytes_by_link.get(n, 0) + len(data)
                running.pop(off, None)
                if len(parts) * chunk >= total or (not todo and all(o in parts for o in range(0, total, chunk))):
                    done_evt.set()

        await asyncio.gather(*(worker(n) for n in names))
        missing = [o for o in range(0, total, chunk) if o not in parts]
        if missing:
            raise ConnectionError(f"{len(missing)} chunks failed on every link")
        return b"".join(parts[o] for o in sorted(parts))
