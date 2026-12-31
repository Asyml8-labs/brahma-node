# SPDX-License-Identifier: AGPL-3.0-only
"""What the /network page's Nodes and Links tabs say about the computers around this node, beyond its membership:
how long each one on the local network takes to answer, and which of the owner's computers have not joined, and why."""
from __future__ import annotations

import asyncio
import time

from ..identity import ring_id, valid_key
from ..nodename import device_id, title
from ..rpc import control

PING_S = 10.0                       # how long a measured round trip is shown before the next
PING_TIMEOUT_S = 1.5


class RoundTrips:
    """Times this node's LAN members with `ping` while the page is open. Routing never reads these: it keeps its
    board constants for a LAN member (ShardNode._route_rtt)."""

    def __init__(self, node):
        self.node, self._at, self._ms, self._lock = node, 0.0, {}, asyncio.Lock()

    async def read(self) -> dict[int, float | None]:
        """node id -> milliseconds, None for one that did not answer."""
        async with self._lock:
            ids = {n for n, m in self.node.members.items() if n != self.node.node_id and not m.get("key")}
            if ids != set(self._ms) or time.monotonic() - self._at > PING_S:
                self._ms = dict(zip(ids, await asyncio.gather(*map(self._ping, ids))))
                self._at = time.monotonic()
            return self._ms

    async def _ping(self, nid: int) -> float | None:
        best = None
        try:
            for _ in range(2):                              # the first may also open the connection
                t = time.perf_counter()
                await control(self.node.stub_for(nid), "ping", timeout=PING_TIMEOUT_S)
                ms = (time.perf_counter() - t) * 1e3
                best = ms if best is None else min(best, ms)
        except Exception:                                   # a member that left, or one that is asleep
            pass
        return best


def absent(members, devices: list[dict], lan: dict) -> list[dict]:
    """The computers that are not in this mesh: the account's (`devices`, Mybrahma's list) and the others heard on
    this network (`lan`, lanweb.status), each with the reason in plain words."""
    found = {f["key"]: f for f in lan.get("found") or [] if ring_id(f["key"]) not in members}
    out = []
    for d in devices:
        key = d.get("public_key")
        if d.get("this") or not isinstance(key, str) or not valid_key(key) or ring_id(key) in members:
            continue
        f = found.pop(key, None)
        out.append({"title": title(d.get("name") or (f or {}).get("name"), device_id(d)), "platform": d.get("platform"),
                    "host": (f or {}).get("host"), "mine": True,
                    "why": _heard(f) if f else _unheard(d, lan)})
    return out + [{"title": title(f["name"], ring_id(f["key"])), "platform": None, "host": f["host"], "mine": False,
                   "why": "It isn't on your Mybrahma account. If it is yours, link it in Settings, under Devices on "
                          "your Wi-Fi."} for f in found.values()]


def _heard(f: dict) -> str:
    if f.get("same_mesh"):
        return ("It belongs to this mesh, but its messages don't arrive here. If it has just started, give it a "
                "minute. If not, a firewall or the router may be blocking Mybrahma.")
    if f.get("why"):
        n = f.get("tries") or 1
        return f"Tried {'once' if n == 1 else f'{n} times'} to connect. Last time, {f['why']}."
    return "Found on this network. Computers on one account join by themselves, usually within a minute."


def _unheard(d: dict, lan: dict) -> str:
    if not lan.get("on"):
        return f"This computer isn't looking for others: {lan.get('why') or 'its search is restarting'}."
    if d.get("online"):
        return ("It is online, but this computer can't hear it. It may be on another network, or a firewall or the "
                "router may be blocking Mybrahma.")
    return "It is offline: switched off, asleep, or Mybrahma is closed there."
