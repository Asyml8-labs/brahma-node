# SPDX-License-Identifier: AGPL-3.0-only

import torch
from typing import List


def layer_diffs(ref: List[torch.Tensor], got: List[torch.Tensor]) -> List[float]:
    """Return max absolute difference per layer between two lists of tensors."""
    if len(ref) != len(got):
        raise ValueError("ref and got must have the same length")
    return [
        torch.max(torch.abs(r - g)).item()
        for r, g in zip(ref, got)
    ]


def first_divergence(
    ref: List[torch.Tensor],
    got: List[torch.Tensor],
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> int | None:
    """Return the first layer index where tensors differ beyond tolerances, or None."""
    if len(ref) != len(got):
        raise ValueError("ref and got must have the same length")
    for i, (r, g) in enumerate(zip(ref, got)):
        if not torch.allclose(r, g, atol=atol, rtol=rtol):
            return i
    return None


async def brahma_layer_states(fwd, ids, cache, executor=None) -> List[torch.Tensor]:
    """The residual after every layer at the last position, from one forward pass of the Rust
    engine (rustforward.RustForward) with its probe on: layer 0 first."""
    probe = {"keep_resid": True, "resid_vectors": True}
    await fwd.forward(ids, cache, executor, probe=probe)
    layers = probe["layers"]
    return [layers[l]["state"] for l in sorted(layers)]
