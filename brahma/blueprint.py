# SPDX-License-Identifier: AGPL-3.0-only
"""Starter blueprints: which experts the chat page's opening ideas use, per model.

`brahma/blueprints/<model>.json` is a routing profile (version 1: `layers`, `experts` and `freq`,
"<layer>.<expert>" -> calls, summed over the ideas) with one entry an idea under `concepts`:

    {"concept": "Improve my finances", "experts": ["<hex>", ...one a layer...]}

Bit e of a layer's number is expert e, and the experts set take `share` of the idea's calls, so
blueprints combine with an OR. native/engine/examples/blueprint.rs writes the file by letting the
model answer the ideas of native/dataplane/src/pages/starters.json: nothing is trained and no reply
is in it. A new node has no routing of its own to go by, so it loads its experts in this order.
"""
from __future__ import annotations

import json
import os

from .model_graph import slug

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blueprints")


def path(arch) -> str | None:
    """The blueprint shipped for the model `arch` describes (its name, layers and experts), or None."""
    p = os.path.join(DIR, slug(str(getattr(arch, "name", "") or "")) + ".json")
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    same = (d.get("layers"), d.get("experts")) == (getattr(arch, "layers", None), getattr(arch, "experts", None))
    return p if same else None


def coding_first(profile: dict[str, float], file: str) -> dict[str, float]:
    """`profile` with the experts of the first idea (take over a coding project) ahead of the rest: what a new
    node is taken to be for until its owner brings chats in (importweb.py)."""
    with open(file, encoding="utf-8") as f:
        masks = [int(m, 16) for m in json.load(f)["concepts"][0]["experts"]]
    ahead = max(profile.values(), default=0.0) + 1
    def coding(key: str) -> bool:
        layer, _, e = key.partition(".")
        return bool(masks[int(layer)] >> int(e) & 1)
    return {k: v + ahead * coding(k) for k, v in profile.items()}
