# Copyright (C) 2024 Asyml8, Inc.
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for federation documentation."""

import pytest


def test_peer_record_id_no_allowlist_binding():
    """A peer's record must carry the id its key derives, not an allowlist binding."""
    import pathlib

    docs_path = pathlib.Path(__file__).parent.parent / "docs" / "federation.md"
    content = docs_path.read_text()

    # The sentence should mention the key-derived id only
    assert "A peer's record must carry the id its key derives" in content

    # The old phrasing with allowlist binding must not appear
    assert "the allowlist binds" not in content
