# SPDX-License-Identifier: AGPL-3.0-only
"""Effort: the chat's one setting in place of temperature and max tokens (brahma/effort.py)."""
import asyncio
import re
import types

import pytest

from brahma import effort
from brahma import pages


def test_medium_adds_nothing():
    s = effort.resolve({})
    assert (s.level, s.max_new, s.temperature, s.hint) == ("medium", None, None, None)
    assert effort.resolve({"effort": ""}).level == "medium"


def test_no_level_limits_the_reply_or_changes_temperature():
    assert {effort.resolve({"effort": lv}).max_new for lv in effort.LEVELS} == {None}
    assert {effort.resolve({"effort": lv}).temperature for lv in effort.LEVELS} == {None}
    assert effort.resolve({"effort": "HIGH"}).level == "high"
    for lv in ("low", "high", "max"):
        assert effort.resolve({"effort": lv}).hint


def test_explicit_settings_win_for_older_callers():
    s = effort.resolve({"effort": "low", "max_new": 900, "temperature": 0.2})
    assert (s.level, s.max_new, s.temperature) == ("low", 900, 0.2)
    assert effort.resolve({"max_new": "64"}).max_new == 64


@pytest.mark.parametrize("body", [{"effort": "turbo"}, {"effort": 3}, {"max_new": "lots"},
                                  {"temperature": []}, {"max_new": 0}])
def test_bad_values_are_refused(body):
    with pytest.raises(ValueError):
        effort.resolve(body)


def test_generate_refuses_sampling_values_out_of_range():
    """top_p 0, below 0 or NaN keeps no token and a penalty of 0 gives NaN logits, so torch.multinomial
    raised mid-reply. A LAN member's chat_start passes them through (the front's chatplace.rs): generate() refuses
    them, and anything else outside the range a model's own file may set, before any work."""
    from brahma.hfengine import HFEngine

    class Stub:                                  # just enough of an engine to reach the model
        node = types.SimpleNamespace(cfg=types.SimpleNamespace(privacy_default="private"))

        def sampling(self):
            return effort.DEFAULTS

        async def load(self):
            raise LookupError("reached the model")

    bad = [{"top_p": 0.0}, {"top_p": -1.0}, {"top_p": float("nan")}, {"top_p": 1.5}, {"top_k": -1},
           {"top_k": 2.5}, {"top_k": 10 ** 400}, {"temperature": float("nan")}, {"temperature": -0.5},
           {"repetition_penalty": 0.0}, {"repetition_penalty": float("inf")}, {"top_p": "0.5"}]
    for kw in bad:
        with pytest.raises(ValueError, match=next(iter(kw))):
            asyncio.run(HFEngine._generate(Stub(), "hi", **kw))
    with pytest.raises(LookupError):             # in range, or the model's own (None): on to the model
        asyncio.run(HFEngine._generate(Stub(), "hi", top_p=1.0, top_k=20, temperature=0, repetition_penalty=1.05))
    with pytest.raises(LookupError):
        asyncio.run(HFEngine._generate(Stub(), "hi"))


def test_apply_ends_the_latest_user_message_without_changing_the_input():
    msgs = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "hi  "}]
    assert effort.apply(msgs, None) is msgs
    out = effort.apply(msgs, "Be brief.")
    assert out[:2] == msgs[:2] and out[2] == {"role": "user", "content": "hi\n\nBe brief."}
    assert msgs[2]["content"] == "hi  "
    resumed = msgs + [{"role": "assistant", "content": "partial"}]   # Continue: same user turn
    assert effort.apply(resumed, "Be brief.")[2]["content"] == "hi\n\nBe brief."
    voice = [{"role": "system", "content": "Spoken reply."}, {"role": "user", "content": "hi"}]
    out = effort.apply(voice, "Be brief.")
    assert out == [voice[0], {"role": "user", "content": "hi\n\nBe brief."}]


def test_apply_without_a_text_user_message_uses_the_system_message():
    img = [{"role": "user", "content": [{"type": "image"}]}]
    assert effort.apply(img, "Be brief.") == [{"role": "system", "content": "Be brief."}] + img
    sysm = [{"role": "system", "content": "Spoken."}] + img
    assert effort.apply(sysm, "Be brief.")[0]["content"] == "Spoken.\n\nBe brief."


def test_chat_page_has_effort_not_temperature_or_max_tokens():
    page = pages.render("/chat")
    sel = re.search(r'<select id="effort"[^>]*>(.*?)</select>', page, re.S).group(1)
    assert re.findall(r'value="(\w+)"', sel) == list(effort.LEVELS)
    assert 'value="medium" data-note="Balanced (default)" selected' in sel
    assert 'id="temp"' not in page and 'id="max"' not in page and "Temperature" not in page
    assert "effort:effortSel.value" in page and "max_new:" not in page
    assert "<!--BRAHMA_EFFORT-->" not in pages.render("/chat")


class _Engine:
    def __init__(self):
        self.calls = []

    async def generate(self, messages=None, on_event=None, **kw):
        self.calls.append({"messages": messages, **kw})
        await on_event({"type": "token", "text": "ok", "id": 1, "step": 0, "ms": 1.0, "calls": []})
        return {"text": "ok", "new_tokens": 1, "prompt_tokens": 3, "ttft_s": 0.01,
                "token_latency_s": [], "node": 1, "stop": "length"}


class _Coord:
    def __init__(self):
        class N:
            pass
        self.node = N()
        self.node.engine = _Engine()
        self.mgraph = {}

