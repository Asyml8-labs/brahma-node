# SPDX-License-Identifier: AGPL-3.0-only
"""Test the expert file cache in ExpertServer._wanted()."""
from __future__ import annotations

import os
import types
from typing import Any

import pytest

import brahma.expertd as expertd
import brahma.node


class CountingExists:
    """Counts calls to os.path.exists and always returns True."""

    def __init__(self) -> None:
        self.count = 0

    def __call__(self, path: str) -> bool:
        self.count += 1
        return True


def make_srv(tmp_path: Any) -> expertd.ExpertServer:
    """Build a minimal ExpertServer for testing."""
    cfg = types.SimpleNamespace(node_id=1)
    srv = expertd.ExpertServer(cfg=cfg, node_dir=str(tmp_path), binary="x")
    srv.native = True
    srv.node = types.SimpleNamespace(
        spec=types.SimpleNamespace(arch=None),
        kernel_dtype=expertd.torch.float32,
        hosted={f"L{i // 100}.E{i % 100}": "active" for i in range(5000)},
        release=None,
        experts=types.SimpleNamespace(
            path=lambda e: f"/x/{e}" + expertd.EF.EXT
        ),
    )
    return srv


def test_wanted_probes_each_expert_once(tmp_path: Any, monkeypatch: Any) -> None:
    """Three _wanted() calls over 5,000 hosted experts call os.path.exists at most 5,000 times."""
    srv = make_srv(tmp_path)
    counter = CountingExists()
    monkeypatch.setattr(expertd.os.path, "exists", counter)
    monkeypatch.setattr(brahma.node, "swiglu_limit", lambda node, eid: 0.0)

    for _ in range(3):
        want = srv._wanted()
        assert len(want) == 5000

    assert counter.count <= 5000


def test_wanted_reprobes_when_the_set_changes(tmp_path: Any, monkeypatch: Any) -> None:
    """After changing the active set, _wanted() re-probes the new set."""
    srv = make_srv(tmp_path)
    counter = CountingExists()
    monkeypatch.setattr(expertd.os.path, "exists", counter)
    monkeypatch.setattr(brahma.node, "swiglu_limit", lambda node, eid: 0.0)

    # First call: 5000 active
    want1 = srv._wanted()
    assert len(want1) == 5000
    first_count = counter.count

    # Change the active set: mark one inactive, add one new
    srv.node.hosted["L0.E0"] = "inactive"
    srv.node.hosted["L50.E0"] = "active"

    # Second call: should re-probe
    want2 = srv._wanted()
    assert len(want2) == 5000
    assert counter.count > first_count


def test_wanted_handles_swiglu_limit_error(tmp_path: Any, monkeypatch: Any) -> None:
    """When swiglu_limit raises for one eid, other experts are still returned and sync_errors is set."""
    srv = make_srv(tmp_path)
    counter = CountingExists()
    monkeypatch.setattr(expertd.os.path, "exists", counter)

    def bad_swiglu_limit(node: Any, eid: str) -> float:
        if eid == "L0.E0":
            raise RuntimeError("bad config")
        return 0.0

    monkeypatch.setattr(brahma.node, "swiglu_limit", bad_swiglu_limit)

    want = srv._wanted()
    assert len(want) == 4999
    assert "L0.E0" not in want
    assert "L0.E0" in srv.sync_errors
    assert "L1.E1" in want
    assert counter.count <= 5000
