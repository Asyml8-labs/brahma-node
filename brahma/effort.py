# SPDX-License-Identifier: AGPL-3.0-only
"""Effort: one chat setting in place of temperature and max tokens.

A level above or below the default adds a short instruction to the end of the latest user message.
No level limits the reply's length: it ends when the model ends it, or when the context is full
(native/dataplane/src/chat/node.rs). Temperature is the same for every level: the model's own
(sampling_for), unless the request sets one.

The instruction goes in the user's turn, not the system message: on Qwen1.5-MoE-A2.7B a system
instruction barely changed the reply ("answer briefly": 118 tokens; "step by step": 96), while
the same words in the user turn did (63 tokens in half the time; 284 tokens in steps). Every
request prefills the whole conversation, so where it goes costs no cache.

`POST /api/chat` takes `"effort": "low" | "medium" | "high" | "max"`. A request that sets
`max_new` or `temperature` itself keeps that value, so older callers work unchanged.

Sampling defaults have one source, this module: Sampling holds temperature, top-p, top-k and
repetition penalty; sampling_for(model_dir) reads the model's generation_config.json (copied at
conversion) over DEFAULTS, so a model sampled as its authors tuned it (Qwen1.5-MoE: 0.7, top-p
0.8, top-k 20, penalty 1.05) and one without a file gets DEFAULTS. Every engine and node entry
point fills what a request leaves out from here.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace

TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 0                     # 0 = no top-k cut
REPETITION_PENALTY = 1.0      # 1 = off


@dataclass(frozen=True)
class Sampling:
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    top_k: int = TOP_K
    repetition_penalty: float = REPETITION_PENALTY


DEFAULTS = Sampling()

# generation_config.json key -> (field, type, lowest, highest): out-of-range or non-numeric values
# are ignored (the file comes with the model; it may not steer sampling anywhere unreasonable), and
# refused in a request (check).
_KEYS = {"temperature": ("temperature", float, 0.0, 5.0), "top_p": ("top_p", float, 1e-6, 1.0),
         "top_k": ("top_k", int, 0, 1 << 20), "repetition_penalty": ("repetition_penalty", float, 0.5, 2.0)}


def _allowed(key: str, v) -> bool:
    """`v` is a number in _KEYS' range for `key` (whole, for top_k). NaN and infinities are out of range."""
    _, typ, lo, hi = _KEYS[key]
    return (not isinstance(v, bool) and isinstance(v, (int, float)) and lo <= v <= hi
            and (typ is float or v == int(v)))


def check(**values) -> None:
    """ValueError for a request's sampling value (temperature, top_p, top_k, repetition_penalty) out of
    the range a model's file may set: top_p 0 keeps no token and a penalty of 0 gives NaN logits, either
    of which ends the reply in torch.multinomial. None is the model's own value."""
    for key, v in values.items():
        if v is not None and not _allowed(key, v):
            _, _, lo, hi = _KEYS[key]
            raise ValueError(f"{key} must be a number from {lo} to {hi}")


def sampling_for(model_dir: str | None, base: Sampling = DEFAULTS) -> Sampling:
    """`base` with what the model's generation_config.json sets (temperature, top_p, top_k,
    repetition_penalty). A missing or unreadable file gives `base`."""
    if not model_dir:
        return base
    try:
        with open(os.path.join(model_dir, "generation_config.json")) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return base
    if not isinstance(cfg, dict):
        return base
    got = {}
    for key, (name, typ, _, _) in _KEYS.items():
        if _allowed(key, cfg.get(key)):
            got[name] = typ(cfg[key])
    return replace(base, **got)


@dataclass(frozen=True)
class Level:
    id: str
    label: str
    note: str                 # shown in the chat's menu
    hint: str | None          # added to the latest user message; None adds nothing


LEVELS: dict[str, Level] = {lv.id: lv for lv in (
    Level("low", "Low", "Short, quick answers",
          "Answer briefly and directly, in a few sentences."),
    Level("medium", "Medium", "Balanced (default)", None),
    Level("high", "High", "Longer, more careful answers",
          "Think the question through carefully, then give a complete, well-organized answer."),
    Level("max", "Max", "Step by step, the longest answers",
          "Work through the question step by step before answering. Check your reasoning, "
          "then give a thorough final answer."),
)}
DEFAULT = "medium"


@dataclass(frozen=True)
class Settings:
    level: str
    max_new: int | None           # the request's own limit on the reply; None: none
    temperature: float | None      # None: the model's (sampling_for)
    hint: str | None


def resolve(body: dict) -> Settings:
    """The generation settings for a chat request body. ValueError on an unknown level or a
    max_new / temperature that is not a number."""
    name = body.get("effort")
    if name is None or name == "":
        name = DEFAULT
    if not isinstance(name, str) or name.lower() not in LEVELS:
        raise ValueError(f"unknown effort {name!r}: use one of {', '.join(LEVELS)}")
    lv = LEVELS[name.lower()]
    try:
        max_new = int(body["max_new"]) if body.get("max_new") is not None else None
        temperature = float(body["temperature"]) if body.get("temperature") is not None else None
    except (TypeError, ValueError):
        raise ValueError("max_new and temperature must be numbers") from None
    if max_new is not None and max_new < 1:
        raise ValueError("max_new must be at least 1")
    if temperature is not None and not math.isfinite(temperature):
        raise ValueError("temperature must be a finite number")
    return Settings(lv.id, max_new, temperature, lv.hint)


def apply(messages: list[dict], hint: str | None) -> list[dict]:
    """The messages with the level's instruction at the end of the latest user message (the
    one a resumed reply answers, too). Without a text user message it goes in the system
    message. The input list is not changed."""
    if not hint:
        return messages
    msgs = list(messages or [])
    i = next((k for k in range(len(msgs) - 1, -1, -1) if msgs[k].get("role") == "user"), None)
    if i is not None and isinstance(msgs[i].get("content"), str):
        text = msgs[i]["content"].rstrip()
        msgs[i] = {**msgs[i], "content": f"{text}\n\n{hint}" if text else hint}
        return msgs
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        first = msgs[0]["content"].rstrip()
        msgs[0] = {**msgs[0], "content": f"{first}\n\n{hint}" if first else hint}
        return msgs
    return [{"role": "system", "content": hint}] + msgs


def menu() -> list[dict]:
    """The levels for the chat page, in order."""
    return [{"id": lv.id, "label": lv.label, "note": lv.note}
            for lv in LEVELS.values()]
