# SPDX-License-Identifier: AGPL-3.0-only
"""Test that _peer_node_id derives from key only, ignoring peer_ids config."""
from types import SimpleNamespace

import brahma.identity
import brahma.node


def test_peer_node_id_ignores_peer_ids_with_override():
    """Verify _peer_node_id returns identity.ring_id(key) when peer_ids has an entry."""
    key = "11" * 32  # 64-character hex string
    fake = SimpleNamespace(_config=lambda: {"peer_ids": {key: 31337}})
    result = brahma.node.ShardNode._peer_node_id(fake, key)
    expected = brahma.identity.ring_id(key)
    assert result == expected, f"Expected {expected}, got {result}"


def test_peer_node_id_ignores_peer_ids_with_empty_config():
    """Verify _peer_node_id returns identity.ring_id(key) when peer_ids is empty."""
    key = "11" * 32  # 64-character hex string
    fake = SimpleNamespace(_config=lambda: {})
    result = brahma.node.ShardNode._peer_node_id(fake, key)
    expected = brahma.identity.ring_id(key)
    assert result == expected, f"Expected {expected}, got {result}"
