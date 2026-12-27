# SPDX-License-Identifier: AGPL-3.0-only
"""brahma/threadcheck.py: a sound math library passes; one whose threads disagree fails."""
import torch

from brahma import threadcheck


def test_this_host_agrees():
    assert threadcheck.threads_agree(threads=4)


def test_disagreeing_threads_are_caught(monkeypatch):
    real = threadcheck.F.scaled_dot_product_attention

    def flaky(*a, **k):
        y = real(*a, **k)
        return y + 1e-3 if torch.get_num_threads() > 1 else y
    monkeypatch.setattr(threadcheck.F, "scaled_dot_product_attention", flaky)
    saved = torch.get_num_threads()
    assert not threadcheck.threads_agree(threads=4)
    assert torch.get_num_threads() == saved
