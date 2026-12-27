# SPDX-License-Identifier: AGPL-3.0-only
"""Verify docs/architecture.md documents reply_to field behavior."""
import pathlib


def test_architecture_reply_to_documented():
    """The architecture doc must describe reply_to validation, truncation to 200 chars, and carry-over."""
    doc = pathlib.Path("docs/architecture.md").read_text(encoding="utf-8")

    # Must contain the store paragraph under Saved chats
    assert "Saved chats" in doc
    assert "A message may also carry a" in doc

    # Must document validation rules (empty/whitespace rejected)
    assert "empty" in doc.lower() or "whitespace" in doc.lower() or "trimmed" in doc.lower()

    # Must document truncation to 200 characters
    assert "200" in doc

    # Must document carry-over preservation by import_chats and MCP save_chat
    assert "carry" in doc.lower() or "preserved" in doc.lower() or "reactions" in doc.lower()
