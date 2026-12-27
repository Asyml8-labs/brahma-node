# SPDX-License-Identifier: AGPL-3.0-only
"""Routing on a token node: where each expert's live copies are, and which copy to call.

The routing registry itself (expert -> hosts, compare-and-set versions, leases, the two-phase
moves) runs in the coordinator's front, brahma-expertd (native/dataplane/src/registry.rs,
leases.rs, coordinator.rs). A host renews its lease there with `hosted_digest` of the experts it
holds (the same function as the registry's), and its full list only when the coordinator asks.

`RoutingClient` runs on every token node: the route cache, invalidation by version, and the host
choice (board and link penalties, far-copy and zone rules, verification trust, kernel precision,
load splitting between copies) are brahma._native.Router (native/dataplane/src/routing.rs). This
class adds only the fetch from the registry, which still goes through the node's coordinator call.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
from typing import Awaitable, Callable, Iterable

from ._native import Refused, Router

__all__ = ["Refused", "RoutingClient", "hosted_digest"]


@functools.lru_cache(maxsize=1 << 16)
def _eid_hash(expert_id: str) -> int:
    return int.from_bytes(hashlib.blake2b(expert_id.encode(), digest_size=8).digest(), "big")


def hosted_digest(expert_ids: Iterable[str]) -> str:
    """Order-free digest of a set of expert ids: XOR of 64-bit BLAKE2b hashes, 16 hex digits.

    The host computes it over the experts it holds; the registry (registry.rs `hosted_digest`)
    keeps the same digest of what it lists for each host, updated per change in O(1). Equal
    digests: the two sets agree."""
    x = 0
    for e in set(expert_ids):
        x ^= _eid_hash(e)
    return f"{x:016x}"


Fetch = Callable[[str], Awaitable[tuple[int, list[int]] | None]]


class RoutingClient(Router):
    """A Router whose routes come from the registry on a miss. The node pushes what it knows about
    each host (`set_hosts` on every membership view, `set_trust`, `set_twin`) and every remote
    call's latency (`observe_call`); choosing a host asks Python nothing."""

    def __new__(cls, node_id: int, fetch_route: Fetch | None = None, far_ms: float = 0.0,
                max_age_s: float = 30.0):
        return super().__new__(cls, node_id, float(far_ms or 0.0), max_age_s)

    def __init__(self, node_id: int, fetch_route: Fetch | None = None, far_ms: float = 0.0,
                 max_age_s: float = 30.0):
        self.fetch_route = fetch_route
        self._refreshing: set[str] = set()

    async def _entry(self, expert_id: str) -> tuple[int, list[int]]:
        """The cached (version, hosts). A missing route is fetched now; an expired one is still
        served while a background refresh replaces it: routes fetched together expire together, and
        refreshing them inline put a layer's worth of registry round trips into one token step."""
        e = self.entry(expert_id)
        if e is None:
            return await self.refresh(expert_id)
        version, hosts, old = e
        if old and expert_id not in self._refreshing:
            self._refreshing.add(expert_id)
            asyncio.ensure_future(self._refresh_later(expert_id))
        return version, hosts

    async def _refresh_later(self, expert_id: str) -> None:
        try:
            await self.refresh(expert_id)
        except LookupError:
            self.forget(expert_id)                   # no live host any more: the next resolve refetches
        except Exception:                            # registry unreachable: keep the old route, retry later
            self.touch(expert_id)
        finally:
            self._refreshing.discard(expert_id)

    async def refresh(self, expert_id: str) -> tuple[int, list[int]]:
        route = await self.fetch_route(expert_id)
        if not route or not route[1]:
            raise LookupError(f"expert {expert_id} has no live host in the registry")
        version, hosts = route
        self.put(expert_id, int(version), [int(h) for h in hosts])
        return self.version(expert_id), self.hosts(expert_id)

    async def copies(self, expert_id: str) -> tuple[list[int], int]:
        """Every live host of an expert and the route version, for a caller that filters them
        before `choose` (privacy.py). LookupError when every one runs another model."""
        version, listed = await self._entry(expert_id)
        hosts = self.usable(listed)
        if listed and not hosts:
            self.forget(expert_id)               # the next call asks the registry again
            raise LookupError(f"expert {expert_id}: every host runs another model")
        return hosts, version

    async def resolve(self, expert_id: str) -> tuple[int, int]:
        """(host, routing version)."""
        hosts, version = await self.copies(expert_id)
        return self.choose(hosts), version

    def choose_many(self, items: list[tuple[object, list[int]]]) -> dict:
        """Hosts for one layer's experts at once: key -> host, or None where verification refuses
        every copy (Router.choose_many)."""
        got = super().choose_many([list(hs) for _, hs in items])
        return {k: h for (k, _), h in zip(items, got)}
