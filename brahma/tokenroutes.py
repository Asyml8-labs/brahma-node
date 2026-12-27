# SPDX-License-Identifier: AGPL-3.0-only
"""Which experts a prompt will need, guessed from its tokens before it runs (roadmap 5b, planner).

MoE routers send the same token to much the same experts from one prompt to the next, most of all
in early layers, so counting where each token id went predicts a new prompt's experts without
running it. The token node keeps those counts and uses them for two things:

  warm      before a prompt pass, the predicted experts that are not in RAM are read in, earliest
            layers first, on this node (a background thread) and on the LAN members that host
            them (the warm_experts op, expert ids only); before each decode step, the next token's
            likely experts in every layer that this node hosts (a full step of lead time). Both
            only matter where hosted experts do not all fit in RAM
  estimate  a prompt's predicted expert work: distinct experts per layer and rows per host

A guess never decides which experts run: the router does, as always, so a wrong guess costs a
wasted read and never changes a reply.

Counts live in a fixed array: token ids hash into `buckets` rows of [layers, experts] int32 counts,
sized to `max_mb`, so memory does not grow with the vocabulary or with use; tokens that share a
bucket blur each other's counts. They are kept in this node's RAM only (never in telemetry, never
on disk) because token ids say what prompts contained. Off by default (--token-routes on): on one
machine the guesses were good (bench/token_routes_eval.py) but warming bought no speed, since a full
cache leaves no free slot to read into (bench/results/token-routes-2026-11-17).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import torch

_HASH = 2654435761                     # Knuth's multiplicative hash: neighbouring ids land apart


class TokenRoutes:
    WARM_MAX = 512                     # expert reads one prompt may queue

    def __init__(self, layers: int, experts: int, top_k: int, max_mb: float = 16.0, enabled: bool = True):
        self.layers, self.experts, self.top_k = int(layers), int(experts), max(1, int(top_k))
        per = self.layers * self.experts * 4
        self.buckets = max(256, int(max(0.0, max_mb) * 2**20) // max(1, per))
        self.enabled = bool(enabled) and max_mb > 0
        self.counts: torch.Tensor | None = None          # [buckets, layers, experts], allocated on first record
        self.tokens = self.passes = self.predictions = 0
        self.warm_local = self.warm_remote = self.warm_skipped = 0
        self._pool: ThreadPoolExecutor | None = None
        self._pending: set[str] = set()
        self.ns = ""                     # the model's expert-id namespace (multimodel.py; "" = primary)

    def _eid(self, l: int, e: int) -> str:
        return f"{self.ns}:L{l}.E{e}" if self.ns else f"L{l}.E{e}"

    @staticmethod
    def _free(cache, pending: int) -> int:
        """Free cache room for warm reads (in primary-model experts, lru.LRUExpertCache.units)."""
        used = cache.units() if hasattr(cache, "units") else len(cache.cache)
        return int(int(getattr(cache, "max_experts", 0) or 0) - used) - pending

    # -- learning ----------------------------------------------------------------------------
    def _bucket(self, ids) -> torch.Tensor:
        t = torch.as_tensor(ids, dtype=torch.int64)
        return (t * _HASH) % self.buckets

    def record(self, ids: list[int], layers: list[int], idx: list[torch.Tensor]) -> None:
        """One forward pass's routing: idx[j] is [len(ids), k] for routed layer layers[j]."""
        if not self.enabled or not ids or not idx or any(x.shape[0] != len(ids) for x in idx):
            return
        if any(not 0 <= l < self.layers for l in layers):
            return
        path = torch.stack([x.to(torch.int64) for x in idx], 1)          # [T, L', k]
        if int(path.min()) < 0 or int(path.max()) >= self.experts:
            return
        if self.counts is None:
            self.counts = torch.zeros(self.buckets, self.layers, self.experts, dtype=torch.int32)
        T, L, k = path.shape
        b = self._bucket(ids).view(T, 1, 1).expand(T, L, k)
        ls = torch.as_tensor(layers, dtype=torch.int64).view(1, L, 1).expand(T, L, k)
        self.counts.index_put_((b.reshape(-1), ls.reshape(-1), path.reshape(-1)),
                               torch.ones(T * L * k, dtype=torch.int32), accumulate=True)
        self.tokens += T
        self.passes += 1
        if self.passes % 64 == 0 and int(self.counts.max()) > (1 << 30):
            self.counts //= 2                                              # keep room; old use fades

    # -- guessing ----------------------------------------------------------------------------
    def expected_distinct(self, tokens: int) -> int:
        """Distinct experts per layer that `tokens` uniformly routed tokens reach."""
        e, k = self.experts, min(self.top_k, self.experts)
        return min(e, max(k, round(e * (1 - (1 - k / e) ** max(1, tokens)))))

    def predict(self, ids: list[int]) -> dict[int, list[int]]:
        """Per layer, the experts these tokens most likely use (best first); {} with nothing learned."""
        if not self.enabled or self.counts is None or not ids:
            return {}
        b = self._bucket(ids)
        uniq, mult = torch.unique(b, return_counts=True)
        score = (self.counts[uniq].to(torch.float32) * mult.view(-1, 1, 1)).sum(0)   # [layers, experts]
        n = self.expected_distinct(len(ids))
        top = score.topk(n, dim=-1)
        self.predictions += 1
        out = {}
        for l in range(self.layers):
            keep = top.indices[l][top.values[l] > 0].tolist()
            if keep:
                out[l] = keep
        return out

    def estimate(self, ids: list[int], hosts_of=None) -> dict:
        """Predicted work for a prompt: distinct experts per layer and, with `hosts_of(eid)`, the
        rows each host would get (its first listed host)."""
        pred = self.predict(ids)
        experts = sum(len(v) for v in pred.values())
        out = {"tokens": len(ids), "layers": len(pred), "experts": experts,
               "per_layer": round(experts / len(pred), 1) if pred else 0.0}
        if hosts_of is not None and pred:
            rows: dict[int, int] = {}
            per = len(ids) * self.top_k
            for l, es in pred.items():
                share = per / max(1, len(es))
                for e in es:
                    hs = hosts_of(self._eid(l, e))
                    if hs:
                        rows[hs[0]] = rows.get(hs[0], 0) + share
            out["rows_by_host"] = {h: round(r) for h, r in sorted(rows.items())}
        return out

    # -- warming ----------------------------------------------------------------------------
    def warm(self, node, ids: list[int]) -> dict:
        """Read in the predicted experts this prompt will need that are not in RAM, on this node and
        (expert ids only) on the LAN members that host them. Returns what was queued."""
        pred = self.predict(ids)
        if not pred:
            return {"local": 0, "remote": 0}
        cache, hosted = node.experts, node.hosted
        routing = getattr(node, "routing", None)
        local, remote = [], {}
        for l in sorted(pred):
            for e in pred[l]:
                eid = self._eid(l, e)
                if hosted.get(eid) == "active":
                    if eid in cache.cache or eid in self._pending:
                        self.warm_skipped += 1
                    else:
                        local.append(eid)
                    continue
                hs = routing.cached(eid) if routing is not None else []
                for h in hs[:1]:
                    m = node.members.get(h) or {}
                    if h != node.node_id and not m.get("key"):              # LAN members only
                        remote.setdefault(h, []).append(eid)
        free = self._free(cache, len(self._pending))
        local = local[:max(0, min(self.WARM_MAX, free))]             # free slots only: a guess never evicts
        if local:
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-routes-warm")
            for eid in local:
                self._pending.add(eid)
                self._pool.submit(self._load, node, eid)
        self.warm_local += len(local)
        sent = 0
        for h, eids in remote.items():
            eids = eids[:self.WARM_MAX]
            node.spawn_warm(h, eids)
            sent += len(eids)
        self.warm_remote += sent
        return {"local": len(local), "remote": sent}

    def warm_token(self, node, token: int, width: int = 1) -> int:
        """A decode step: before `token` runs, read in its likely experts (width x top_k per layer,
        earliest layers first) that this node hosts and does not hold in RAM, into free cache slots
        only. A guess never evicts: with a cache smaller than a token's working set, reads that
        evict throw out experts the step is about to use (measured: 28% slower decode on Granite
        with 200 of 768 experts resident). Returns how many reads were queued."""
        if not self.enabled or self.counts is None:
            return 0
        cache, hosted = node.experts, node.hosted
        free = self._free(cache, len(self._pending))
        if free <= 0:
            return 0                                    # full (or every hosted expert is resident)
        if len(self._pending) >= 64:
            self.warm_skipped += 1
            return 0
        b = int((int(token) * _HASH) % self.buckets)
        top = self.counts[b].topk(min(self.experts, width * self.top_k), dim=-1)
        queued = 0
        for l in range(self.layers):
            for e, c in zip(top.indices[l].tolist(), top.values[l].tolist()):
                if c <= 0:
                    break
                eid = self._eid(l, e)
                if hosted.get(eid) != "active" or eid in cache.cache or eid in self._pending:
                    continue
                if queued >= free:
                    break
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="token-routes-warm")
                self._pending.add(eid)
                self._pool.submit(self._load, node, eid)
                queued += 1
        self.warm_local += queued
        return queued

    def _load(self, node, eid: str) -> None:
        try:
            node.experts.warm(eid)
        except Exception:
            pass                                       # a failed warm is just a later miss
        finally:
            self._pending.discard(eid)

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def stats(self) -> dict:
        return {"on": self.enabled, "buckets": self.buckets,
                "mb": round(self.counts.numel() * 4 / 2**20, 1) if self.counts is not None else 0.0,
                "tokens": self.tokens, "passes": self.passes, "predictions": self.predictions,
                "warm_local": self.warm_local, "warm_remote": self.warm_remote, "warm_skipped": self.warm_skipped}


def recall(pred: dict[int, list[int]], actual: dict[int, set[int]]) -> tuple[float, float]:
    """(recall, precision) of predicted expert sets against the experts a pass really used."""
    hit = want = got = 0
    for l, used in actual.items():
        p = set(pred.get(l, ()))
        hit += len(p & used)
        want += len(used)
        got += len(p)
    return (hit / want if want else math.nan, hit / got if got else math.nan)
