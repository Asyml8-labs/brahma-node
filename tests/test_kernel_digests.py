# SPDX-License-Identifier: AGPL-3.0-only
"""Kernel digest list: brahma quantize writes kernels.<fmt>.json with sha256 of each kernel file."""
import hashlib
import json
import os

import pytest
import torch

from brahma import kernels, weights as W
from brahma.kernels import ExpertKernel

try:
    from brahma import _native
except ImportError:
    _native = None

pytestmark = pytest.mark.skipif(_native is None, reason="brahma._native not built")

H, F = 256, 256


@pytest.fixture(autouse=True)
def native_on():
    old = kernels.native_mode()
    kernels.set_native("on")
    yield
    kernels.set_native(old)


def _r2(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "up": (torch.randn(F, H, generator=g) * 0.03).half(),
        "down": (torch.randn(H, F, generator=g) * 0.03).half(),
        "norm": 1 + 0.1 * torch.randn(H, generator=g),
        "eps": torch.tensor([1e-6]),
    }


def _model(tmp_path, n=2):
    d = tmp_path / "model"
    (d / "experts").mkdir(parents=True)
    for i in range(n):
        W.write_expert(W.expert_path(str(d / "experts"), f"L0.E{i}"), _r2(i))
    return str(d)


def test_quantize_lists_each_kernel_file_digest(tmp_path):
    model = _model(tmp_path, n=2)
    r = kernels.quantize_experts(model, "q4_k", threads=2)
    assert r["written"] == 2

    kernel_list_path = os.path.join(model, "experts", "kernels.q4_k.json")
    assert os.path.exists(kernel_list_path)
    with open(kernel_list_path) as f:
        data = json.load(f)
    assert data["version"] == 1
    assert data["format"] == "q4_k"
    assert set(data["experts"].keys()) == {"L0.E0", "L0.E1"}

    for eid, entry in data["experts"].items():
        kernel_path = os.path.join(model, "experts", f"{eid}.q4_k.kernel")
        assert entry["file"] == f"{eid}.q4_k.kernel"
        assert entry["sha256"].startswith("sha256:")
        sha = entry["sha256"][7:]
        with open(kernel_path, "rb") as f:
            computed = hashlib.sha256(f.read()).hexdigest()
        assert sha == computed
        meta = W.read_kernel(kernel_path)[1]
        assert entry["src_digest"] == meta.get("src_digest", "")

    # Re-run: kept files are hashed too
    r2 = kernels.quantize_experts(model, "q4_k")
    assert r2["kept"] == 2
    with open(kernel_list_path) as f:
        data2 = json.load(f)
    assert data2["experts"] == data["experts"]


def test_relu2_kernel_file_holds_norm_and_eps(tmp_path):
    model = _model(tmp_path, n=1)
    kernels.quantize_experts(model, "q4_k")

    kernel_path = os.path.join(model, "experts", "L0.E0.q4_k.kernel")
    t = W.read_kernel(kernel_path)[0]
    assert "norm" in t and "eps" in t
    assert t["norm"].dtype == torch.float32
    assert t["norm"].shape == (H,)
    assert t["eps"].dtype == torch.float32
    assert t["eps"].shape == (1,)

    # Verify values match the expert file
    expert_path = os.path.join(model, "experts", "L0.E0" + W.EXPERT_EXT)
    w = W.read_expert(expert_path)
    assert torch.equal(t["norm"], w["norm"])
    assert torch.equal(t["eps"], w["eps"])
