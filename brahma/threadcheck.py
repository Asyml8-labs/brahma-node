# SPDX-License-Identifier: AGPL-3.0-only
"""Refuse to serve when this host's math library gives other numbers on several threads.

On a Galaxy S26 (docs/android-node.md, stage 0) Termux's OpenBLAS, built single-threaded without
locking, made torch's attention give wrong numbers at more than one thread, and nonsense text, with
no error. The Android runtime ships a locked build; this checks it at start, in a fraction of a
second, before the node computes anything for anyone.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def threads_agree(threads: int | None = None, rounds: int = 3) -> bool:
    """True when attention and a matrix product agree on one thread and on `threads`: up to the rounding a
    different split of the sums gives (x86 MKL's matrix product differs in the last bits by thread count),
    far below the wrong numbers an unlocked library gives."""
    n = threads or max(2, torch.get_num_threads())
    saved = torch.get_num_threads()
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(1, 16, 96, 64, generator=g), torch.randn(1, 8, 96, 64, generator=g)
    a, b = torch.randn(64, 1024, generator=g), torch.randn(1024, 1024, generator=g)

    def run():
        return (F.scaled_dot_product_attention(q, k, k, is_causal=True, enable_gqa=True), a @ b)
    try:
        with torch.inference_mode():
            torch.set_num_threads(1)
            want = run()
            torch.set_num_threads(n)
            return all(bool((x - y).abs().max() <= 1e-5 * y.abs().max())     # the sums' rounding, at its scale
                       for _ in range(rounds) for x, y in zip(run(), want))
    finally:
        torch.set_num_threads(saved)
