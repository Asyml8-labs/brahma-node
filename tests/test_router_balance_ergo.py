# SPDX-License-Identifier: AGPL-3.0-only
"""Router rebalancing with Ergo's sigmoid_bias router."""
from __future__ import annotations

import dataclasses

import pytest
import torch

from brahma import router_balance as rb
from test_model_graph import _tiny


def test_sigmoid_bias_picks_by_biased_score_and_gates_by_raw_score():
    # Hand-made Arch with sigmoid_bias router
    a = dataclasses.replace(
        _tiny()[0],
        router="sigmoid_bias",
        top_k=2,
        norm_topk=True,
        routed_scale=2.0,
        experts=3,
    )

    # Logits chosen so raw sigmoids are [0.5, 0.7311, 0.8808] (approx)
    # bias = [0.0, 0.0, -1.0] will flip the top-2 selection
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    bias = torch.tensor([0.0, 0.0, -1.0])

    # Expected biased scores: [0.5, 0.7311, 0.8808-1.0] = [0.5, 0.7311, -0.1192]
    # top-2 indices: [1, 0] (scores 0.7311 and 0.5)
    # Expected gates: raw sigmoids at indices [1,0] = [0.7311, 0.5]
    # Renormalized: [0.7311, 0.5] / 1.2311 = [0.5939, 0.4061]
    # Final gates after routed_scale=2.0: [1.1878, 0.8122]

    idx, gates = rb.select(a, logits, bias)

    assert idx.shape == (1, 2)
    assert torch.equal(idx, torch.tensor([[1, 0]]))

    assert gates.shape == (1, 2)
    raw_sigmoids = torch.tensor([[0.5, 0.7311, 0.8808]])
    expected_gates = raw_sigmoids.gather(-1, idx) / raw_sigmoids.gather(-1, idx).sum(-1, keepdim=True) * a.routed_scale
    torch.testing.assert_close(gates, expected_gates, rtol=1e-3, atol=1e-3)


def test_load_experts_reads_ergo_records(tmp_path):
    arch = _ergo_arch()
    _, experts = _random_ergo(arch)
    experts_dir = tmp_path / "experts"
    experts_dir.mkdir()
    for eid, w in experts.items():
        weights.write_expert(weights.expert_path(str(experts_dir), eid), w)
    loaded = router_balance.load_experts(str(tmp_path), arch)
    assert set(loaded.keys()) == set(experts.keys())
    for eid, w in loaded.items():
        want = experts[eid]
        assert set(w.keys()) == {"up", "down", "norm", "eps"}
        torch.testing.assert_close(w["up"], want["up"].float(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(w["down"], want["down"].float(), rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(w["norm"], want["norm"].float(), rtol=1e-3, atol=1e-3)
        assert abs(w["eps"] - arch.rms_eps) < 1e-6


import asyncio
from test_hfmoe import _ergo_arch, _random_ergo, local_executor
from brahma import router_balance, weights
from brahma.rustforward import RustForward


def _rustforward_supported(arch):
    try:
        RustForward(arch, {}, "fp32", threads=1)
        return None
    except Exception as e:
        return str(e)


@pytest.mark.asyncio
async def test_frozen_forward_matches_the_engine_on_tiny_ergo():
    # Skip if the engine does not support this layout
    arch = _ergo_arch(global_qk_scale=1.7)
    reason = _rustforward_supported(arch)
    if reason:
        pytest.skip(reason)
    dense, experts = _random_ergo(arch)
    ids = [3, 17, 42, 8, 91, 5, 60, 12]
    # Reference: Rust engine
    eng = RustForward(arch, dense, "fp32", threads=2)
    cache = eng.new_cache()
    routes_ref = []

    def on_layer(l, idx):
        routes_ref.append((l, idx.tolist()))

    prod = await eng.forward(ids, cache, local_executor({k: {n: t.float() for n, t in v.items()} for k, v in experts.items()}),
                             on_layer=on_layer)
    # Ours: router_balance.forward
    fwd = rb.Frozen(arch, dense)
    routers = {l: dense["layers"][l]["router"] for l in rb.router_layers(arch, dense)}
    routes_mine = []

    def collect_routes(l, logits, idx):
        routes_mine.append((l, idx.tolist()))

    mine = rb.forward(
        fwd,
        {k: {n: t.float() for n, t in v.items()} for k, v in experts.items()},
        routers,
        torch.tensor([ids]),
        on_route=collect_routes,
    )
    # Last position logits within 1e-4
    torch.testing.assert_close(mine[:, -1], torch.tensor(prod[:, -1]), rtol=1e-4, atol=1e-4)
    # Each MoE layer's picks equal the engine's routes as sets per row
    moe_layers = set(arch.moe_layers)
    for l, idx_mine in routes_mine:
        if l not in moe_layers:
            continue
        idx_ref = None
        for ll, r in routes_ref:
            if ll == l:
                idx_ref = r
                break
        assert idx_ref is not None, f"layer {l} missing in engine routes"
        for i in range(len(ids)):
            assert set(idx_mine[i]) == set(idx_ref[i]), f"layer {l} row {i} route mismatch: mine {idx_mine[i]} vs engine {idx_ref[i]}"
