# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for expertd load_order and resident_share helpers."""
import pytest


def test_load_order_follows_profile_and_falls_back() -> None:
    from brahma.expertd import load_order, resident_share

    # Profile with positive total: sort descending by normalized key frequency, ties and unprofiled after original order
    ids = ["L0.E0", "L0.E1", "L0.E2"]
    profile = {"0.0": 1, "0.1": 5, "0.2": 5}
    assert load_order(ids, profile) == ["L0.E1", "L0.E2", "L0.E0"]

    # None profile: return original order
    assert load_order(ids, None) == ids

    # All-zero profile: return original order
    assert load_order(ids, {"0.0": 0, "0.1": 0, "0.2": 0}) == ids

    # resident_share checks
    assert resident_share({"L0.E1"}, {"0.0": 1, "0.1": 3}) == 0.75
    assert resident_share(set(), None) == 0.0
