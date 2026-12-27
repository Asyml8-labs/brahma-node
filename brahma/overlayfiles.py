# SPDX-License-Identifier: AGPL-3.0-only
"""The names of an overlay's files (overlay.py) and what ties it to its base model, for the chat side,
which runs without torch."""
from __future__ import annotations

import hashlib
import os

OVERLAY_FILE, OVERLAY_JSON = "overlay.safetensors", "overlay.json"


def base_digest(model_dir: str) -> str:
    """What an overlay is tied to: the base's release digest, or its manifest.json's when it has none, as
    library models don't (their signed packages are checked as they are downloaded). The converter writes
    that file once per conversion, and whatever changes the weights afterwards (personal.py,
    router_balance.py) rewrites it, so it names the weights without hashing them."""
    if os.path.exists(os.path.join(model_dir, "release.json")):
        from .verify import load_release
        return load_release(model_dir).digest
    with open(os.path.join(model_dir, "manifest.json"), "rb") as f:
        return "manifest:sha256:" + hashlib.sha256(f.read()).hexdigest()
