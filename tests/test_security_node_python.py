# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the Python node security fixes (2026-11 audit): ExpertBatch bounds (S2; the
shared rows it was about were removed in protocol 5), beacons in a keyless mesh (S5), route updates on a
coordinator (S11), malformed beacons (S12), remote chats a member may start (S17)."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from brahma import quant
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.node import BATCH_ITEMS_MAX, ShardNode


# -- S2: ExpertBatch bounds -----------------------------------------------------------------------------

class _Node:
    """Just what DispatchExpertBatch reads; computing echoes the input."""
    DispatchExpertBatch = ShardNode.DispatchExpertBatch
    _admit = ShardNode._admit

    def __init__(self, hosted=("L0.E0", "L0.E1")):
        self.hosted = {e: "active" for e in hosted}
        self.spec = SimpleNamespace(experts_per_layer=8, top_k=2)
        self.inflight, self.max_queue_depth, self.remote_batches = 0, 64, 0
        self.status, self.rejected, self.seen = "ACTIVE", 0, []

    def _reject(self, eid):
        self.rejected += 1

    def _served_kernel(self, eid):
        return 0

    async def _dispatch_work(self, work, board):
        self.seen += [(w.expert_id, quant.from_proto(w.tensor)) for _, w in work]
        return {i: w.tensor for i, w in work}


class _Abort(Exception):
    pass


class _Ctx:
    def __init__(self, md=()):
        self.md, self.aborted = list(md), None

    def invocation_metadata(self):
        return self.md

    async def abort(self, code, msg):
        self.aborted = (code, msg)
        raise _Abort(msg)


def test_too_many_items_are_refused_before_anything_is_computed():
    node = _Node()
    t = quant.to_proto(torch.zeros(1, 16), quant.FP32)
    req = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=t)] * (BATCH_ITEMS_MAX + 1))
    with pytest.raises(ValueError, match="items"):
        asyncio.run(node.DispatchExpertBatch(req, None))
    assert node.seen == []
    ctx = _Ctx()
    with pytest.raises(_Abort):
        asyncio.run(node.DispatchExpertBatch(req, ctx))
    assert ctx.aborted[0].name == "RESOURCE_EXHAUSTED"


def test_a_batch_computes_hosted_items_and_answers_the_rest_not_hosted():
    node = _Node()
    x, y = torch.randn(1, 16), torch.randn(2, 16)
    items = [pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP16)),
             pb.ExpertWork(expert_id="L0.E1", tensor=quant.to_proto(y, quant.FP16)),
             pb.ExpertWork(expert_id="L0.E5", tensor=quant.to_proto(x, quant.FP16))]
    res = asyncio.run(node.DispatchExpertBatch(pb.ExpertBatch(items=items), None))
    assert [r.status for r in res.items] == [pb.OK, pb.OK, pb.NOT_HOSTED]
    assert [e for e, _ in node.seen] == ["L0.E0", "L0.E1"]
    assert res.items[1].output == items[1].tensor


# S12 (malformed beacons) and S5 (keyless meshes) moved with discovery to brahma-expertd:
# native/dataplane/tests/membership.rs.


# S17 (remote chats) moved with chat placement to brahma-expertd: native/dataplane/tests/chatplace.rs.


