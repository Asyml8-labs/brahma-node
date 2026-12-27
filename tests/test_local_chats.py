# SPDX-License-Identifier: AGPL-3.0-only
"""--local-chats on: a node that holds the whole model computes every expert of its own chats
itself (ShardNode.local_copies; tests/test_local_chats_mesh.py runs the chats), however placement spread the experts.

Without it, a Mac that holds the whole model and joins a mesh sends each token's experts to other
machines layer by layer: 39.5-43.1 tok/s alone, 6.5-7.3 with a phone over Wi-Fi (PR #250).
"""



def test_hosted_units_count_local_copies_once():
    from types import SimpleNamespace

    from brahma.node import ShardNode
    n = SimpleNamespace(models=(), hosted={"L0.E0": "active", "L0.E1": "active"},
                        local_copies=frozenset({"L0.E0", "L0.E1", "L0.E2"}))
    assert ShardNode.hosted_units(n) == 3.0
    n.local_copies = frozenset()
    assert ShardNode.hosted_units(n) == 2.0


def test_extra_models_turn_local_chats_off(tmp_path):
    from test_model_graph import _tiny
    from test_multimodel import _tiny_b, _write

    from brahma.config import NodeConfig
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    a = _tiny()
    a[0].name = "Tiny MoE"
    primary, extra = _write(tmp_path / "a", *a), _write(tmp_path / "b", *_tiny_b())
    cfg = NodeConfig(node_id=1, port=0, emulate=False, data_dir=str(tmp_path / "data"), profile_disk_mb=1,
                     local_chats="on", max_cache_mb=4096, extra_models=[extra])
    node = ShardNode(cfg, RealSpec(primary))
    assert len(node.models) == 2
    assert not node.local_copies and node.local_chats_reason == "extra models share the expert cache"
    alone = ShardNode(NodeConfig(node_id=2, port=0, emulate=False, data_dir=str(tmp_path / "data2"),
                                 profile_disk_mb=1, local_chats="on", max_cache_mb=4096), RealSpec(primary))
    assert alone.local_copies and alone.local_chats_reason == "holds the whole model"


def test_block_files_that_run_in_place_need_the_machines_ram_not_the_cache(tmp_path):
    """A 16 GB Mac runs a 4-bit model over its expert budget from the mapped files. Linked, it still does."""
    from types import SimpleNamespace

    from brahma import node as N
    (tmp_path / "experts").mkdir()
    (tmp_path / "dense.safetensors").write_bytes(b"0" * 1000)
    (tmp_path / "experts" / "a").write_bytes(b"0" * 5000)
    n = SimpleNamespace(spec=SimpleNamespace(source_dir=str(tmp_path), arch=SimpleNamespace(expert_dtype="q4_k")),
                        _source_file=lambda e: str(tmp_path / "experts" / e), profile={"ram_gb": 8000 / 2**30})
    assert N.ShardNode._runs_in_place(n, ["a"])                  # 6,000 of 8,000 bytes: 75%
    n.profile = {"ram_gb": 7900 / 2**30}
    assert not N.ShardNode._runs_in_place(n, ["a"])
    n.profile, n.spec.arch.expert_dtype = {"ram_gb": 64.0}, "fp16"
    assert not N.ShardNode._runs_in_place(n, ["a"])              # those are copied, so the cache decides
