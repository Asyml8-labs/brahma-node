# SPDX-License-Identifier: AGPL-3.0-only
"""Performance workstream: local fast path, kernel files, expert replicas, and the compute-slot
deadlock fix."""
import asyncio
import os

import pytest
import torch

from brahma import cli
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.hfmoe import local_executor
from brahma.lru import write_atomic
from test_model_graph import _tiny
from meshkit import _mesh, _model_dir
import hostkit


# -- the node: fast path, slots, engine end to end -------------------------------------------

def _rounded(experts):
    return {k: {n: v.half().float() for n, v in w.items()} for k, w in experts.items()}


def test_local_fast_path_matches_the_wire_path_and_reports_status(tmp_path):
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=1)
        node = nodes[0]
        try:
            await hostkit.place(node, ["L0.E0", "L0.E1"])
            x = torch.randn(3, a.hidden)
            fast = await node.run_local_batch([("L0.E0", x), ("L0.E1", x[:1]), ("L1.E3", x)])
            msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=__import__("brahma.quant").quant
                                                      .to_proto(x, 1))])
            wire = await node.DispatchExpertBatch(msg, None)
            return fast, wire, x, node.served
        finally:
            for s in servers:
                await s.stop(0)
    fast, wire, x, served = asyncio.run(run())
    from brahma import quant
    assert [s for s, _ in fast] == [pb.OK, pb.OK, pb.NOT_HOSTED]
    ref = local_executor(_rounded(experts))
    want = asyncio.run(ref(0, {0: x}))[0]
    assert torch.allclose(fast[0][1], want, atol=1e-5)                     # the node itself is FP32
    assert torch.allclose(quant.from_proto(wire.items[0].output), want, atol=2e-2)
    assert fast[1][1].shape == (1, a.hidden) and served == 3


def test_concurrent_batches_do_not_deadlock_on_compute_slots(tmp_path):
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=1)
        node = nodes[0]
        try:
            node.cores, node.compute_slots = 3, asyncio.Semaphore(3)
            eids = [f"L0.E{e}" for e in range(a.experts)]
            await hostkit.place(node, eids)
            x = torch.randn(1, a.hidden)
            batch = [(e, x) for e in eids[:3]]
            out = await asyncio.wait_for(asyncio.gather(*(node.run_local_batch(batch) for _ in range(8))), 20)
            return out, node.compute_slots._value
        finally:
            for s in servers:
                await s.stop(0)
    out, free = asyncio.run(run())
    assert len(out) == 8 and all(s == pb.OK for r in out for s, _ in r) and free == 3


# -- expert files ------------------------------------------------------------------------------

def test_write_atomic_never_changes_a_hard_linked_source(tmp_path):
    src, link = tmp_path / "source.pt", tmp_path / "node.pt"
    src.write_bytes(b"original")
    os.link(src, link)
    write_atomic(str(link), b"pulled copy")
    assert src.read_bytes() == b"original" and link.read_bytes() == b"pulled copy"
    assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]


# -- expert replicas -------------------------------------------------------------------------


def test_perf_options_reach_the_node_only_when_configured():
    base = {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "/d",
            "dashboard_port": 2, "model_dir": "/m", "cache_mb": 64, "coordinator": False}
    assert "--expert-replicas" not in cli.node_argv(base)
    argv = cli.node_argv({**base, "expert_replicas": 2, "batch_window_ms": 1, "prefetch": "on"})
    assert argv[argv.index("--expert-replicas") + 1] == "2"
    assert "--batch-window-ms" not in argv and "--prefetch" not in argv     # removed options are ignored


def test_perf_config_values_are_normalised_or_rejected():
    import pytest
    base = {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "/d",
            "dashboard_port": 2, "model_dir": "/m", "cache_mb": 64, "coordinator": False}
    argv = cli.node_argv({**base, "kernel_files": True, "local_fast_path": False, "decode_batch": "ON"})
    assert argv[argv.index("--kernel-files") + 1] == "on"
    assert argv[argv.index("--local-fast-path") + 1] == "off" and argv[argv.index("--decode-batch") + 1] == "on"
    for bad in ({"decode_batch": "yes"}, {"expert_replicas": True}, {"expert_replicas": 9},
                {"expert_replicas": "two"}):
        with pytest.raises(SystemExit, match=next(iter(bad))):
            cli.node_argv({**base, **bad})


def test_cancelled_batches_free_their_slots_when_the_thread_ends(tmp_path):
    """A batch holds one slot per item up to the cores; a caller cancelled mid-compute (a hedge
    lost) keeps them until its compute thread ends, not until it gives up."""
    import threading
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=1)
        node = nodes[0]
        try:
            node.cores, node.compute_slots = 4, asyncio.Semaphore(4)
            eids = [f"L0.E{e}" for e in range(a.experts)]
            await hostkit.place(node, eids)
            x = torch.randn(1, a.hidden)
            gate, started = threading.Event(), threading.Event()
            real = node._local_compute

            def slow(*args):
                started.set()
                gate.wait(10)
                return real(*args)
            node._local_compute = slow
            node.cfg.inline_compute = "off"
            task = asyncio.ensure_future(node.run_local_batch([(e, x) for e in eids[:3]]))
            while not started.is_set():
                await asyncio.sleep(0.005)
            held = 4 - node.compute_slots._value
            task.cancel()
            await asyncio.sleep(0.05)
            after_cancel = 4 - node.compute_slots._value
            gate.set()
            for _ in range(200):
                if node.compute_slots._value == 4:
                    break
                await asyncio.sleep(0.01)
            return held, after_cancel, node.compute_slots._value
        finally:
            for s in servers:
                await s.stop(0)
    held, after_cancel, free = asyncio.run(run())
    assert held == 3 and after_cancel == 3 and free == 4    # released when the thread finished


def _split_run(tmp_path, monkeypatch, make_items, budgets):
    """`make_items(a, eids)` dispatched to host 2 once per byte budget (None: the class default);
    returns (a, [replies per budget], [(batches, max ExpertBatch bytes) per budget])."""
    from brahma.hfengine import HFEngine
    from brahma.node import ShardNode
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)
    sizes: list[int] = []
    real = ShardNode.DispatchExpertBatch

    async def spy(self, req, ctx):
        sizes.append(req.ByteSize())
        return await real(self, req, ctx)
    monkeypatch.setattr(ShardNode, "DispatchExpertBatch", spy)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=2)
        token, host = nodes
        try:
            eids = [f"L0.E{e}" for e in range(a.experts)]
            await hostkit.place(host, eids)
            items = make_items(a, eids)
            outs, shapes = [], []
            for b in budgets:
                token.engine.WIRE_BATCH_BYTES = b if b is not None else HFEngine.WIRE_BATCH_BYTES
                sizes.clear()
                outs.append(await token.engine._dispatch(2, 0, items))
                shapes.append((len(sizes), max(sizes)))
            return outs, shapes, token.engine
        finally:
            for s in servers:
                await s.stop(0)
            for nd in nodes:
                await nd.peers.close()
    outs, shapes, eng = asyncio.run(run())
    return a, outs, shapes, eng


def test_row_pieces_join_to_the_uncut_encoding():
    from brahma import quant
    for dim in (32, 96, 100):
        s = quant.row_step(dim)
        x = torch.randn(6 * s + 1, dim)                         # the last piece ends mid group
        cut = [x[:2 * s], x[2 * s:5 * s], x[5 * s:]]
        for enc in (quant.FP32, quant.FP16, quant.INT8, quant.INT4, quant.INT4H):
            whole = quant.to_proto(x, enc)
            joined = quant.concat_rows([quant.to_proto(c, enc) for c in cut])
            assert joined.data == whole.data and list(joined.shape) == list(whole.shape)
    with pytest.raises(ValueError):                             # not at a whole group: refused
        quant.concat_rows([quant.to_proto(torch.randn(1, 100), quant.INT8), quant.to_proto(torch.randn(1, 100), quant.INT8)])


def a_hidden_rows(n: int) -> int:
    """Byte budget of `n` FP32 rows of the tiny model's hidden size."""
    a, _, _ = _tiny()
    return n * a.hidden


def test_admission_is_all_or_nothing_per_batch(tmp_path):
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=1)
        node = nodes[0]
        try:
            eids = [f"L0.E{e}" for e in range(a.experts)]
            await hostkit.place(node, eids)
            x = torch.randn(1, a.hidden)
            node.max_queue_depth, node.inflight = 4, 2          # room for 2 more, not 3
            refused = await node.run_local_batch([(e, x) for e in eids[:3]])
            fits = await node.run_local_batch([(e, x) for e in eids[:2]])
            node.inflight = 0                                   # idle: even an oversized batch runs
            big = await node.run_local_batch([(e, x) for e in eids[:a.experts]] * 2)
            return refused, fits, big
        finally:
            for s in servers:
                await s.stop(0)
    refused, fits, big = asyncio.run(run())
    assert [s for s, _ in refused] == [pb.OVERLOADED] * 3
    assert [s for s, _ in fits] == [pb.OK] * 2 and all(s == pb.OK for s, _ in big)


def test_no_inline_compute_while_a_peer_batch_waits(tmp_path):
    a, dense, experts = _tiny()
    model_dir = _model_dir(tmp_path / "model", a, dense, experts)

    async def run():
        nodes, servers = await _mesh(tmp_path, model_dir, n=1)
        node = nodes[0]
        try:
            eid = "L0.E0"
            await hostkit.place(node, [eid])
            x = torch.randn(1, a.hidden)
            node._compute(eid, x)                               # resident: a decode-sized batch
            alone = node._inline_ok([(eid, x)])
            node.remote_batches = 1
            busy = node._inline_ok([(eid, x)])
            return alone, busy
        finally:
            for s in servers:
                await s.stop(0)
    alone, busy = asyncio.run(run())
    assert alone and not busy


