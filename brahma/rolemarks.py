# SPDX-License-Identifier: AGPL-3.0-only
"""Untrusted text that cannot start a chat turn: a web page the bot reads (bot.py), a file the coding
agent opens (code/runner.py). The chat's own blocks are guarded in Rust (chatapi/context.rs guard)."""
from __future__ import annotations

import re

_ROLE_MARK = re.compile(r"<(?=[|\uff5c]|/?s>|/?tool_|(?:start|end)_of_turn>)|\[(?=/?INST\])", re.I)


def break_role_marks(text: str) -> str:
    """The text with chat-template markers broken by a zero-width space, so the tokenizer cannot
    read them as a real turn boundary."""
    return _ROLE_MARK.sub(lambda m: m.group() + "\u200b", text)
