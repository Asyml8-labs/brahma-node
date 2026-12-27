# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4 and V4.1 routed experts computed outside the Rust engine, for test_dsv4_engine.py and
test_dsv41_engine.py: the engine sends every routed row to an executor, which computes it

  executor          hfmoe.local_executor (convert --verify's, router tools');
  python kernels    a node's expert cache: kernels.ExpertKernel built by the cache's `prepare`, its
                    clamp set by node.swiglu_limit (FP16 on the Rust kernels, FP32 on torch);
  brahma-expertd    a running brahma-expertd hosting the converted expert files, called over gRPC as
                    another host's calls reach it (FP32 rows on the wire).

Each takes the clamp to compute with: the model's arch.swiglu_limit, or 0 for the unclamped experts,
which the tests show moves the logits off the reference."""
from __future__ import annotations

import asyncio
import os
import tempfile
from types import SimpleNamespace

import torch

from brahma import kernels, quant, rpc, weights
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.hfmoe import expert_of, local_executor
from brahma.lru import LRUExpertCache
from brahma.node import swiglu_limit
from brahma.rustforward import RustForward

PLACES = ["executor", "python kernels fp16", "python kernels fp32", "brahma-expertd fp16", "brahma-expertd fp32"]


def _cache(limit: float, experts: dict, dtype: torch.dtype, tmp: str) -> LRUExpertCache:
    """The experts as a node's cache holds them: built by `prepare`, clamped as node.py sets it."""
    node = SimpleNamespace(spec=SimpleNamespace(arch=SimpleNamespace(swiglu_limit=limit)))
    cache = LRUExpertCache(tmp, len(experts), prepare=lambda w: kernels.ExpertKernel(w, dtype))
    cache.swiglu_limit = lambda eid: swiglu_limit(node, eid)
    for eid, w in experts.items():
        k = cache.put(eid, w, dirty=False)
        if dtype == torch.float32:
            k.nat = False                                     # torch's FP32 path
        assert k.limit == limit
    return cache


async def _expertd(eids: list[str], limit: float, model_dir: str, precision: str):
    """(executor, stop) over a brahma-expertd child hosting the model's expert files."""
    from test_dataplane import KEY, Proc
    xd = Proc(None)
    entries = [{"id": e, "path": weights.expert_path(os.path.join(model_dir, "experts"), e), "precision": precision,
                **({"swiglu_limit": limit} if limit else {})} for e in eids]
    c = xd.control()
    try:
        r = await c.request({"op": "set", "experts": entries})
    finally:
        c.close()
    assert not r["errors"] and len(r["hosted"]) == len(entries), r["errors"]
    ch = rpc.lan_channel(xd.addr, KEY)
    stub = pb_grpc.ClusterMeshServiceStub(ch)

    async def run(layer: int, work: dict) -> dict:
        keys = list(work)
        items = [pb.ExpertWork(expert_id=f"L{layer}.E{expert_of(k)}", tensor=quant.to_proto(work[k].float(), quant.FP32))
                 for k in keys]
        resp = await stub.DispatchExpertBatch(pb.ExpertBatch(items=items, layer_index=layer), timeout=30)
        assert [r.status for r in resp.items] == [pb.OK] * len(keys)
        return {k: quant.from_proto(r.output).view(work[k].shape) for k, r in zip(keys, resp.items)}

    async def stop():
        await ch.close()
        xd.stop()
    return run, stop


async def _executor(place: str, limit: float, experts: dict, model_dir: str, tmp: str):
    if place == "executor":
        return local_executor(experts, limit), None
    dtype = place.rsplit(" ", 1)[1]
    if place.startswith("python kernels"):
        cache = _cache(limit, experts, kernels.DTYPES[dtype], tmp)

        async def run(layer: int, work: dict) -> dict:
            return {k: cache.get(f"L{layer}.E{expert_of(k)}")(x) for k, x in work.items()}
        return run, None
    return await _expertd(sorted(experts), limit, model_dir, dtype)


def logits(place: str, arch, dense, experts: dict, model_dir: str, pieces: list,
           limit: float) -> list[torch.Tensor]:
    """The engine's logits after each piece of one session, every routed expert computed at `place`
    with SwiGLU clamp `limit` (the engine's shared expert keeps the model's)."""
    async def go():
        with tempfile.TemporaryDirectory() as tmp:
            ex, stop = await _executor(place, limit, experts, model_dir, tmp)
            try:
                fwd = RustForward(arch, dense, "fp32", threads=2)
                c = fwd.new_cache()
                return [await fwd.forward(p, c, ex) for p in pieces]
            finally:
                if stop is not None:
                    await stop()
    with torch.no_grad():
        return asyncio.run(go())
