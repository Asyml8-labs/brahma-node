# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the update channel configuration."""
from __future__ import annotations

from unittest.mock import patch

from brahma.config import NodeConfig, node_arg_parser, node_config
from brahma.updater import CheckFailed, remote_tags, STABLE_BRANCH_WARNING


def test_default_channel_stable() -> None:
    """Default update_channel is 'stable' and --update-channel main is accepted."""
    # Default node config has update_channel == 'stable'
    cfg = NodeConfig(node_id=1)
    assert cfg.update_channel == "stable"

    # --update-channel main parses and applies
    parser = node_arg_parser()
    args = parser.parse_args(["--node-id", "1", "--model-dir", "/tmp/model", "--update-channel", "main"])
    cfg_main = node_config(args)
    assert cfg_main.update_channel == "main"


def test_stable_takes_only_tags_on_stable() -> None:
    """When channel is 'stable', only tags reachable from stable branch are returned."""
    # Mock a repo with stable branch containing v1.0.0 and v1.1.0, and another tag v2.0.0 on main
    mock_tags = {
        "v1.0.0": "abc123",
        "v1.1.0": "def456",
        "v2.0.0": "ghi789"
    }
    mock_stable = "def456"  # stable points to v1.1.0
    
    def mock_git(repo, *args, **kwargs):
        if args[0] == "ls-remote":
            if "--tags" in args:
                return "abc123 refs/tags/v1.0.0\ndef456 refs/tags/v1.1.0\nghi789 refs/tags/v2.0.0\n"
            elif "stable" in args:
                return f"{mock_stable} refs/heads/stable\n"
        elif args[0] == "merge-base":
            # Only v1.0.0 and v1.1.0 are ancestors of stable
            if args[1] == "--is-ancestor":
                sha, ancestor = args[2], args[3]
                if sha in ["abc123", "def456"] and ancestor == mock_stable:
                    return ""
                else:
                    raise CheckFailed("not an ancestor")
        return ""
    
    with patch('brahma.updater._git', side_effect=mock_git):
        result = remote_tags("/fake/repo", channel="stable")
    
    # Should only include tags reachable from stable
    assert "v1.0.0" in result
    assert "v1.1.0" in result
    assert "v2.0.0" not in result


def test_no_stable_branch_falls_back_with_warning() -> None:
    """When stable branch doesn't exist, falls back to all tags with one warning."""
    STABLE_BRANCH_WARNING.clear()  # Reset for clean test
    
    mock_tags = {
        "v1.0.0": "abc123",
        "v1.1.0": "def456"
    }
    
    def mock_git(repo, *args, **kwargs):
        if args[0] == "ls-remote":
            if "--tags" in args:
                return "abc123 refs/tags/v1.0.0\ndef456 refs/tags/v1.1.0\n"
            elif "stable" in args:
                return ""  # No stable branch
        return ""
    
    with patch('brahma.updater._git', side_effect=mock_git):
        with patch('brahma.updater.log') as mock_log:
            result1 = remote_tags("/fake/repo1", channel="stable")
            result2 = remote_tags("/fake/repo1", channel="stable")  # Second call should not warn
    
    # Should return all tags when stable branch missing
    assert "v1.0.0" in result1
    assert "v1.1.0" in result1
    
    # Warning should be logged exactly once
    assert mock_log.warning.call_count == 1
    assert "no stable branch" in str(mock_log.warning.call_args[0][0])
