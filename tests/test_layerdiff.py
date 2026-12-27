# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch

from brahma.rustforward import RustForward
from brahma.layerdiff import first_divergence, layer_diffs, brahma_layer_states
from brahma.rustforward import supported
from test_hfmoe import _ergo_arch, _random_ergo, local_executor


def test_first_divergence_and_layer_diffs():
    t = torch.zeros(4)
    assert (
        first_divergence([t, t, t], [t, t, t + 1]),
        first_divergence([t, t, t], [t.clone(), t.clone(), t.clone()]),
    ) == (2, None)

    assert layer_diffs(
        [torch.zeros(3)], [torch.tensor([0.0, 2.0, -3.0])]
    ) == [3.0]

    with pytest.raises(ValueError):
        layer_diffs([torch.zeros(3)], [])


@pytest.mark.asyncio
async def test_rustforward_layer_residual_capture():
    why = supported(_ergo_arch())
    if why:
        pytest.skip(f"RustForward not available: {why}")

    torch.manual_seed(0)
    arch = _ergo_arch()
    dense, experts = _random_ergo(arch)
    fwd = RustForward(arch, dense)
    ex = local_executor(experts)
    ids = [3, 17, 42, 8]

    # Capture per-layer residuals with keep_resid enabled
    probe = {"keep_resid": True, "resid_vectors": True}
    logits_with_state = await fwd.forward(ids, fwd.new_cache(), ex, probe=probe)

    assert "layers" in probe
    for l in range(arch.layers):
        rec = probe["layers"].get(l)
        assert rec is not None, f"layer {l} missing in probe"
        assert "state" in rec, f"layer {l} missing 'state'"
        state = rec["state"]
        assert state.shape == (arch.hidden,), f"layer {l} state shape mismatch"
        assert torch.isfinite(state).all(), f"layer {l} state has non-finite values"
        assert state.norm() > 0, f"layer {l} state is zero"
        assert torch.equal(state, rec["resid_vec"]), f"layer {l} state != resid_vec"
        assert rec["resid"] == round(float(state.norm()), 2), f"layer {l} resid mismatch"

    # Run without keep_resid and verify no 'state' appears
    probe_empty = {"resid_vectors": True}
    logits_without_state = await fwd.forward(ids, fwd.new_cache(), ex, probe=probe_empty)

    assert torch.equal(logits_with_state, logits_without_state)
    for l in range(arch.layers):
        rec = probe_empty["layers"].get(l)
        assert rec is not None
        assert "state" not in rec, f"layer {l} should not have 'state' when keep_resid=False"


@pytest.mark.asyncio
async def test_brahma_layer_states_from_rustforward():
    why = supported(_ergo_arch())
    if why:
        pytest.skip(f"RustForward not available: {why}")

    torch.manual_seed(0)
    arch = _ergo_arch()
    dense, experts = _random_ergo(arch)
    fwd = RustForward(arch, dense)
    ex = local_executor(experts)

    ids1 = [3, 17, 42, 8]
    ids2 = [5, 19, 44, 12]

    # Capture states for first sequence
    states1 = await brahma_layer_states(fwd, ids1, fwd.new_cache(), ex)

    # Capture states for second sequence
    states2 = await brahma_layer_states(fwd, ids2, fwd.new_cache(), ex)

    # Verify states differ for different inputs
    assert any(not torch.allclose(s1, s2) for s1, s2 in zip(states1, states2)), \
        "states for different inputs should differ"

    # Verify states for second sequence match direct probe
    probe = {"resid_vectors": True}
    await fwd.forward(ids2, fwd.new_cache(), ex, probe=probe)
    direct_states = [probe["layers"][l]["resid_vec"] for l in sorted(probe["layers"])]

    assert len(states2) == len(direct_states), "state count mismatch"
    for i, (s, d) in enumerate(zip(states2, direct_states)):
        assert torch.allclose(s, d), f"layer {i} state mismatch between brahma_layer_states and direct probe"


@pytest.mark.asyncio
async def test_first_divergence_locates_injected_change():
    why = supported(_ergo_arch())
    if why:
        pytest.skip(f"RustForward not available: {why}")

    torch.manual_seed(0)
    arch = _ergo_arch()
    dense, experts = _random_ergo(arch)
    fwd = RustForward(arch, dense)
    ex = local_executor(experts)
    ids = [3, 17, 42, 8]

    # Capture baseline states
    baseline = await brahma_layer_states(fwd, ids, fwd.new_cache(), ex)

    # Clone and inject change at middle layer
    modified = [s.clone() for s in baseline]
    middle_layer = arch.layers // 2
    modified[middle_layer] += 1.0

    # Verify first_divergence finds the injected layer
    assert first_divergence(baseline, modified) == middle_layer

    # Verify first_divergence returns None for identical tensors
    assert first_divergence(baseline, baseline) is None

    # Verify first_divergence returns None when change is within tolerance
    within_tol = [s.clone() for s in baseline]
    within_tol[middle_layer] += 1e-5
    assert first_divergence(baseline, within_tol, atol=1e-4, rtol=1e-4) is None
