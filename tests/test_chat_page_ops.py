# SPDX-License-Identifier: AGPL-3.0-only
"""The chat page's front_ ops (brahma/node.py `_chat_page_op`, asked by chatapi/senses.rs): the
subsystems that stay in Python answer the front, which frames and orders what they give."""
import asyncio
from types import SimpleNamespace

import pytest

from brahma import capabilities
from brahma.node import CHAT_PAGE_OPS, ShardNode


def ask(op, p):
    """As the front asks: through _front_op."""
    n = SimpleNamespace(node_id=1, coordinator=None)
    n._chat_page_op = lambda op, p: ShardNode._chat_page_op(n, op, p)
    return asyncio.run(ShardNode._front_op(n, op, p))


def test_every_op_is_the_fronts():
    assert all(op.startswith("front_") for op in CHAT_PAGE_OPS)
    assert set(CHAT_PAGE_OPS) == {"front_capabilities", "front_pick_model"}


def test_capabilities_answer_each_ref(monkeypatch):
    monkeypatch.setattr(capabilities, "enabled", lambda r: r == "perception.hearing")
    assert ask("front_capabilities", {"refs": ["perception.hearing", "perception.vision"]}) == \
        {"perception.hearing": True, "perception.vision": False}
    for bad in ({}, {"refs": "perception"}, {"refs": [1]}):
        with pytest.raises(ValueError):
            ask("front_capabilities", bad)


def test_capabilities_are_the_settings_files(monkeypatch):
    on = ask("front_capabilities", {"refs": ["no.such.thing"]})
    assert on == {"no.such.thing": False}


