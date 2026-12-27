# SPDX-License-Identifier: AGPL-3.0-only
import os
import json
import tempfile
import torch
from pathlib import Path
from types import SimpleNamespace

import pytest

from brahma import expert_format as EF
from brahma.expertd import ExpertServer


class FakeControl:
    def __init__(self, response=None):
        self._response = response or {"ok": True, "hosted": []}

    async def request(self, req, timeout=None):
        return self._response

    def close(self):
        pass


@pytest.mark.asyncio
async def test_snapshot_round_trip(tmp_path):
    # Setup node with minimal required attributes
    node = SimpleNamespace()
    node.model_id = "test-model"
    node.kernel_dtype = torch.float32
    node.hosted = {"L0.E0": "active"}
    node.hosted_mb = lambda: 0
    node.ram_budget_mb = 0

    # Create a temporary expert file
    expert_dir = tmp_path / "experts"
    expert_dir.mkdir()
    expert_path = expert_dir / "L0.E0.safetensors"
    expert_path.write_bytes(b"dummy")

    # Mock experts.path to return the temp file
    node.experts = SimpleNamespace()
    node.experts.path = lambda eid: str(expert_path)
    node.experts.get_raw = lambda eid: b"dummy"
    node.experts.kernel_path = lambda eid, prec: None
    node._source_kernel = lambda eid, prec: None

    # Mock release
    node.release = None

    # Create server
    cfg = SimpleNamespace(node_id=0, host="127.0.0.1", bind_host=None, port=0, insecure_lan=False,
                          cluster_key=None, federation_port=0, identity_home=None, data_dir=str(tmp_path))
    srv = ExpertServer(cfg, str(tmp_path), "dummy", threads=1, quic=False)
    srv.node = node
    srv.native = True
    srv.control = FakeControl(response={"ok": True, "hosted": ["L0.E0"]})
    srv.dir = str(tmp_path / "expertd")
    os.makedirs(srv.dir, exist_ok=True)

    # Patch files_dtype and swiglu_limit
    from brahma import node as node_mod
    orig_files_dtype = node_mod.files_dtype
    orig_swiglu_limit = node_mod.swiglu_limit
    node_mod.files_dtype = lambda n, eid: torch.float32
    node_mod.swiglu_limit = lambda n, eid: None

    try:
        # Run sync
        await srv.sync()

        # Verify synced is non-empty
        assert srv.synced

        # Check snapshot.json exists
        snapshot_path = os.path.join(srv.dir, 'snapshot.json')
        assert os.path.exists(snapshot_path)

        # Load and verify snapshot contents
        with open(snapshot_path) as f:
            snapshot = json.load(f)

        assert snapshot['version'] == 1
        assert snapshot['model'] == 'test-model'
        assert snapshot['precision'] == 'fp32'
        assert isinstance(snapshot['entries'], list)
        assert len(snapshot['entries']) == 1
        entry = snapshot['entries'][0]
        assert len(entry) == 5
        assert entry[0] == str(expert_path)
        assert entry[1] == 'fp32'
        assert entry[2] is None
        assert entry[3] is None
        assert entry[4] is None

        # Verify _load_snapshot returns the snapshot
        loaded = await srv._load_snapshot()
        assert loaded is not None
        assert loaded['version'] == 1

        # Test: change model_id -> _load_snapshot returns None
        node.model_id = "different-model"
        assert await srv._load_snapshot() is None
        node.model_id = "test-model"  # restore

        # Test: delete expert file -> _load_snapshot returns None
        expert_path.unlink()
        assert await srv._load_snapshot() is None

        # Recreate file for next test
        expert_path.write_bytes(b"dummy")

        # Test: invalid JSON -> _load_snapshot returns None
        with open(snapshot_path, 'w') as f:
            f.write("not json")
        assert await srv._load_snapshot() is None

        # Test: missing file -> _load_snapshot returns None
        os.unlink(snapshot_path)
        assert await srv._load_snapshot() is None

    finally:
        node_mod.files_dtype = orig_files_dtype
        node_mod.swiglu_limit = orig_swiglu_limit