# SPDX-License-Identifier: AGPL-3.0-only
"""Work receipts from the node's side: what the token loop counts (node.ReceiptWork), the node
feeding its front's receipt book (native/dataplane/src/receipts.rs, where signing, the log,
mirrors and accounting live and are tested), and `brahma receipts`, which runs `brahma-expertd
receipts` for list/verify/export."""
import argparse
import asyncio
import importlib
import json
import os
import shutil
from types import SimpleNamespace

import pytest
import torch

from brahma import identity
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pbg

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "native", "dataplane", "tests", "fixtures", "receipts",
                       "log.jsonl")


def test_the_token_loop_counts_answered_work_only():
    from brahma.node import ReceiptWork
    w = ReceiptWork()
    items = [(0, "L0.E0", torch.zeros(4, 8), 0), (1, "L0.E1", torch.zeros(2, 8), 0)]
    w.record_batch(2, "m", items, [SimpleNamespace(status=pb.OK), SimpleNamespace(status=pb.NOT_HOSTED)], pb.OK)
    w.record_block(2, "m", SimpleNamespace(op="attn", x=None, layer=0, groups=(0,), component=""))   # round 2
    w.record_block(2, "m", SimpleNamespace(op="end", x=None, layer=0, groups=(), component=""))
    w.record_block(3, "m", SimpleNamespace(op="attn", x=torch.zeros(1, 8), layer=3, groups=(0, 1), component=""))
    w.verified(2, "m", "expert", 4)
    p = w.take(lambda n: "k" * 64 if n == 2 else None)
    assert p["work"] == [{"worker": 2, "key": "k" * 64, "model": "m", "kind": "expert", "calls": 1, "rows": 4,
                          "vertices": ["L0.E0"], "more": False},
                         {"worker": 3, "key": None, "model": "m", "kind": "attn", "calls": 1, "rows": 2,
                          "vertices": ["L3/kv0", "L3/kv1"], "more": False}]
    assert p["verified"] == [{"worker": 2, "model": "m", "kind": "expert", "rows": 4}]
    assert w.take(lambda n: None) == {"work": [], "verified": []}


def test_the_vertex_cap_holds_within_one_call():
    from brahma.node import ReceiptWork
    w = ReceiptWork()
    cap = ReceiptWork.MAX_VERTICES
    w.record(2, "m", "expert", [f"L0.E{i}" for i in range(cap - 6)], 1)
    w.record(2, "m", "expert", ["L0.E0"] + [f"L1.E{i}" for i in range(64)], 1)   # 6 fit, then the cap
    p = w.take(lambda n: None)["work"][0]
    assert len(p["vertices"]) == cap and p["more"] is True and "L1.E5" in p["vertices"]
    w.record(2, "m", "expert", [f"L0.E{i}" for i in range(cap)], 1)              # exactly the cap
    assert w.take(lambda n: None)["work"][0]["more"] is False


def test_receipts_are_off_by_default_without_federation(tmp_path):
    from brahma.config import NodeConfig
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    from tinymodel import write_model
    node = ShardNode(NodeConfig(node_id=1, emulate=False, data_dir=str(tmp_path), profile_disk_mb=1),
                     RealSpec(write_model(tmp_path / "model")))
    assert node.receipts is None
    assert asyncio.run(node.receipts_operator())["receipts"] == "off"


class _Node(pbg.ClusterMeshServiceServicer):
    """A ShardNode's receipt methods on a stand-in, behind a real front (frontkit)."""
    from brahma.node import ShardNode as _S
    _front, _feed_receipts, push_receipts = _S._front, _S._feed_receipts, _S.push_receipts
    mirror_receipts, _receipt_peer, receipts_operator = _S.mirror_receipts, _S._receipt_peer, _S.receipts_operator

    def __init__(self, node_id, home, data, publish=False, mirror=()):
        from brahma.node import ReceiptWork
        self.node_id, self.dir, self.receipts, self.home = node_id, data, ReceiptWork(), home
        self.settings = {"receipts_period_s": 3600.0, "receipts_publish": publish, "receipts_mirror": list(mirror)}
        self.spec = SimpleNamespace(name="tiny", arch=SimpleNamespace(hidden=64, head_dim=16, heads=4, kv_heads=2,
                                                                      ffn=32))
        self.peers = SimpleNamespace(pins={}, pin_der={}, sessions={})
        self.members = {}
        identity.load_or_create(home)

    def route_of(self, nid):
        m = self.members[nid]
        return f"{m['host']}:{m['port']}", None


def test_nodes_feed_their_fronts_and_mirror_a_published_log(tmp_path):
    from frontkit import Front

    async def run():
        token = _Node(1, str(tmp_path / "home1"), str(tmp_path / "n1"), publish=True)
        worker = _Node(2, str(tmp_path / "home2"), str(tmp_path / "n2"), mirror=["all"])
        fronts = []
        for n in (token, worker):
            f = Front(n, str(tmp_path / f"front{n.node_id}"), identity_home=n.home)
            vars(n.cfg).update(n.settings)                     # the node's receipt settings
            fronts.append(await f.start())
        try:
            port = int(fronts[0].lan.rsplit(":", 1)[1])
            wkey = identity.load_or_create(worker.home).key
            token.members = {2: {"host": "127.0.0.1", "port": 1, "key": wkey}}
            worker.members = {1: {"host": "127.0.0.1", "port": port}, 2: {}}
            token.receipts.record(2, "tiny", "expert", ["L0.E1"], 12)
            token.receipts.verified(2, "tiny", "expert", 6)
            await token.push_receipts()
            pending = await token.receipts_operator()
            assert [p["worker"] for p in pending["pending_this_period"]] == [2]
            r = await token.push_receipts(flush=True)
            body = r["batch"]["receipts"][0]["body"]
            assert body["worker"] == {"node": 2, "key": wkey} and body["kflop_per_row"] == {"expert": 12}
            st = await worker.mirror_receipts()
            assert st[1]["head"] == 0 and st[1]["added"] == 1
            view = await worker.receipts_operator()
            assert view["receipts"] == "on" and view["mirror_config"] == ["all"]
            assert view["work_i_did_for_others"][0]["verified_rows"] == 6
            mine = await token.receipts_operator()
            assert mine["work_others_did_for_me"][wkey]["receipts"] == 1 and mine["log"]["ok"]
        finally:
            for f in fronts:
                await f.stop()
    asyncio.run(run())


def test_cli_receipts_list_verify_export_and_node_args(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    model = tmp_path / "m"
    model.mkdir()
    (model / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(model), lan=False, key=None, port=47121, dashboard_port=8097,
                                    cache_pct=10, model_graph="off"))
    cfg = cli.load_config()
    assert "--receipts" not in cli.node_argv(cfg)                 # unset: the node's auto
    ns = lambda action, *args, **kw: argparse.Namespace(action=action, args=list(args), limit=20,
                                                        batches=kw.get("batches", False))
    cli.cmd_receipts(ns("on"))
    cli.cmd_receipts(ns("publish", "on"))
    cli.cmd_receipts(ns("mirror", "4242", "all"))
    argv = cli.node_argv(cli.load_config())
    assert argv[argv.index("--receipts") + 1] == "on" and "--receipts-publish" in argv
    assert argv[argv.index("--identity-home") + 1] == cli.HOME and argv.count("--receipts-mirror") == 2
    with pytest.raises(SystemExit):
        cli.cmd_receipts(ns("mirror", "x;rm"))

    d = cli.receipts_dir(cfg)                                     # a log brahma/receipts.py wrote
    os.makedirs(d)
    shutil.copy(FIXTURE, os.path.join(d, "log.jsonl"))
    capfd.readouterr()
    with pytest.raises(SystemExit) as e:
        cli.cmd_receipts(ns("verify"))
    assert e.value.code == 0 and "OK" in capfd.readouterr().out
    cli.cmd_receipts(ns("list"))
    out = capfd.readouterr().out
    assert "#2" in out and "rows {'attn': 4, 'expert': 12}" in out
    cli.cmd_receipts(ns("export"))
    out = json.loads(capfd.readouterr().out)
    assert out["verify"][0]["ok"] and out["accounting"]["total_credits"] > 0 and "batches" not in out
    with open(os.path.join(d, "log.jsonl"), "rb") as f:
        lines = f.read().splitlines(keepends=True)
    with open(os.path.join(d, "log.jsonl"), "wb") as f:
        f.writelines([lines[1], lines[0], lines[2]])
    with pytest.raises(SystemExit) as e:
        cli.cmd_receipts(ns("verify"))
    assert e.value.code == 1 and "FAIL" in capfd.readouterr().out
    cli.cmd_receipts(ns("export"))
    assert json.loads(capfd.readouterr().out)["accounting"]["operators"] == {}     # a bad log earns nothing
