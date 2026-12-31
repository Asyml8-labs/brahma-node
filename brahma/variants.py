# SPDX-License-Identifier: AGPL-3.0-only
"""Abliterated variants of a library model: the owner's opt-in, the download, and what the front runs.

A variant is a small overlay (overlay.py) on the stock model, which the engine applies while the
stock weights run (native/engine/src/edit.rs). Its author trained refusals out, so it is offered only
under the chat's Experimental switch, on a node that runs its base model, and only once the node's
owner has read and accepted TERMS. Anywhere else the list still names it, with the reason it can't be
used now. The acceptance is kept in BRAHMA_HOME/variants.json with the terms' version and the time. Until then nothing is downloaded, the front does not know the variant,
and a chat that names it is refused. Raising TERMS_VERSION asks everyone again.

    GET  /api/models          "experimental" lists the variants (`listing`), "variant_terms" what to accept
    POST /api/models/variant  {"id", "accept": true, "terms": <version>}  or  {"id", "accept": false}
                              (the owner only: auth/web.rs lets members post to neither)

An accepted variant is for the owner's own chats: members, service tokens, the OpenAI-compatible API
and other nodes don't reach it (chatapi/page.rs, chatplace.rs).

Trust: `files` pins the SHA-256 of both overlay files, so the signed release of this program vouches
for them and the download host is not trusted. A variant is offered only while the library lists it as
live (`live`), so one is published, or withdrawn, without a new program. The host can hide a variant that
way; it can't change one. One already accepted keeps running, offline too. The overlay names the
conversion of the base model it was made for (overlayfiles.base_digest); on any other it is off.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import time

from .osplat import replace
from .overlayfiles import OVERLAY_FILE, OVERLAY_JSON, base_digest
from .privatefile import brahma_home, write_private

log = logging.getLogger("brahma.variants")

# `files`: {file name: sha256} of the overlay served at library_url()/variants/<id>/.
VARIANTS = {
    "qwen4-35b-abliterated-sc117": {
        "name": "Qwen4 35B Abliterated (SC117)", "base": "qwen4-35b", "author": "SC117",
        "source": "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        "license": "Apache-2.0", "files": {
            "overlay.safetensors": "7822ed3a23c40516a6d8ead884a1439cc0ca5c6aa3875d06ee1bf6a760479e50",
            "overlay.json": "d422cd9aebf254e9e89782c518ab19744d0c15c0a3ce3339b451902e6708ea8d"}},
    "qwen4-35b-abliterated-cyber": {
        "name": "Qwen4 35B Abliterated (Cyber)", "base": "qwen4-35b", "author": "sergiogmn",
        "source": "https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF",
        "license": "Apache-2.0", "files": {
            "overlay.safetensors": "85a4644dd0fa980817971acca7b3a8a978594c958b850259597c7f891cee65ee",
            "overlay.json": "258575f85f4c2c6fc00659f176bc7b2d3887c8b116c2fd0faed984a58ac1c5c9"},
        "caution": "Its author made it for authorized security research."},
    "qwen4-35b-abliterated-openuncensored": {
        "name": "Qwen4 35B Abliterated (OpenUncensored)", "base": "qwen4-35b", "author": "OpenUncensored",
        "source": "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored",
        "license": "Apache-2.0", "files": {
            "overlay.safetensors": "6aff8ccc2979b7b4b0279d661b0c8b200556bb5235dfd0ce3087c742394adec9",
            "overlay.json": "49a10c4a4c3903e6dd9b482bf00c4428286da9a6f00a6ee3d44d6a6c597a9009"}},
}

TERMS_VERSION = 1
TERMS = (
    "Its author changed this model so that it refuses far less than the original. It can write things that are "
    "harmful, offensive, false or illegal to act on, and it won't always warn you.",
    "It is for research and testing by adults. You decide what to ask, you check what it says, and you are "
    "responsible for what you do with it and for following the law where you are.",
    "Don't use it to hurt or exploit anyone, to make sexual content about children, or to attack systems you "
    "have no permission to test.",
    "It is for you alone. Don't put it in front of other people without your own safeguards.",
    "Someone other than Asyml8 made this change, and Asyml8 does not endorse it.",
    "It comes as is, without any warranty. As far as the law allows, Asyml8 is not liable for any harm or loss "
    "from using it.",
)
_FILES = (OVERLAY_FILE, OVERLAY_JSON)
OTHER_BASE = "it was made for another version of the base model"
_MAX_FILE = 64 << 20
LIVE_S, RETRY_S = 600.0, 60.0
_live, _live_lock = {"ids": frozenset(), "until": 0.0, "down": False}, threading.Lock()
_lock = threading.RLock()               # held by each read-modify-write of variants.json


def _state_path() -> str:
    return os.path.join(brahma_home(), "variants.json")


def folder(vid: str) -> str:
    return os.path.join(brahma_home(), "variants", vid)


def _state() -> dict:
    """{id: {"terms", "accepted_at"}}. A file that can't be read accepts nothing."""
    try:
        with open(_state_path(), encoding="utf-8") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def accepted(vid: str) -> bool:
    rec = _state().get(vid)
    return isinstance(rec, dict) and rec.get("terms") == TERMS_VERSION


def live() -> frozenset:
    """The ids the library offers now: library_url()/variants/index.json, {"live": [id, ...]}. Asked again
    after LIVE_S, or RETRY_S when it did not answer; the last answer holds meanwhile, none offers none."""
    from . import library
    with _live_lock:
        if time.monotonic() >= _live["until"]:
            wait, _live["down"] = LIVE_S, False
            try:
                ids = json.loads(library._get(f"{library.library_url().rstrip('/')}/variants/index.json", timeout=4.0,
                                              limit=1 << 16))["live"]
                _live["ids"] = frozenset(i for i in ids if isinstance(i, str))
            except library.Offline:
                wait, _live["down"] = RETRY_S, True
            except (library.LibraryError, ValueError, KeyError, TypeError):
                _live["ids"] = frozenset()             # no list there, or not a list
            _live["until"] = time.monotonic() + wait
        return _live["ids"]


def _for_base(model_dir: str | None) -> dict:
    """The variants with pinned files that belong to the model in `model_dir`, by the source its manifest.json
    names: the folder can have any name."""
    from .cli import PRESETS
    try:
        with open(os.path.join(model_dir or "", "manifest.json"), encoding="utf-8") as f:
            source = json.load(f)["source"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {k: v for k, v in VARIANTS.items() if set(v["files"]) == set(_FILES) and PRESETS[v["base"]]["hub"] == source}


def _offered(model_dir: str | None) -> dict:
    return {k: v for k, v in _for_base(model_dir).items() if accepted(k) or k in live()}


def _why(vid: str, model_dir: str | None, base: str, have_base: bool) -> str | None:
    """Why the owner can't use this variant now, for the list to say; None when they can."""
    if vid not in _for_base(model_dir):
        return f"Needs {base}, " + ("which is not the model in use." if have_base else "which is not on this node yet.")
    if accepted(vid):
        why = _problem(vid, model_dir)
        return why and f"Can't run: {why}." + ("" if why == OTHER_BASE else " Remove it, then accept it again.")
    if vid in live():
        return None
    return "The model library can't be reached right now." if _live["down"] else "The model library is not offering it now."


def listing(model_dir: str | None, installed=()) -> list[dict]:
    """Every variant, as the chat's Experimental list shows them. One that can't be used now says so in `why`,
    and names in `switch_to` the installed model (models_api.installed) that would run it."""
    from .cli import PRESETS
    out = []
    for k, v in VARIANTS.items():
        if set(v["files"]) != set(_FILES):
            continue
        on = next((m["id"] for m in installed if k in _for_base(m["path"])), None)
        why = _why(k, model_dir, PRESETS[v["base"]]["hub"].split("/")[-1], on is not None)
        out.append({"id": k, "name": v["name"], "kind": "variant", "author": v["author"], "source": v["source"],
                    "license": v["license"], "accepted": accepted(k),
                    "note": " ".join(x for x in (f"Refuses far less than the original. By {v['author']}.", v.get("caution")) if x),
                    "why": why, "switch_to": on if k not in _for_base(model_dir) else None})
    return out


def terms() -> dict:
    return {"version": TERMS_VERSION, "text": list(TERMS)}


def _problem(vid: str, model_dir: str) -> str | None:
    """Why the downloaded overlay can't run on the model in `model_dir`; None when it can."""
    try:
        for n, want in VARIANTS[vid]["files"].items():
            with open(os.path.join(folder(vid), n), "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != want:
                    return f"{n} is not the published file"
        with open(os.path.join(folder(vid), OVERLAY_JSON), encoding="utf-8") as f:
            base = json.load(f).get("base")
        this = base_digest(model_dir)
    except FileNotFoundError as e:
        return f"{os.path.basename(e.filename)} is missing"
    except (OSError, ValueError) as e:
        return str(e)
    if this != base:
        return OTHER_BASE
    return None


def for_front(model_dir: str | None) -> list[dict]:
    """The variants the front may run on the model in `model_dir`: accepted, intact, made for it."""
    out = []
    for vid in _for_base(model_dir):
        if accepted(vid):
            if why := _problem(vid, model_dir):
                log.warning("%s is off: %s", vid, why)
            else:
                out.append({"id": vid, "dir": folder(vid)})
    return out


def _download(vid: str) -> None:
    from . import library
    d = folder(vid)
    os.makedirs(d, exist_ok=True)
    for n, want in VARIANTS[vid]["files"].items():
        body = library._get(f"{library.library_url().rstrip('/')}/variants/{vid}/{n}", limit=_MAX_FILE)
        if hashlib.sha256(body).hexdigest() != want:
            raise library.LibraryError(f"{n} is not the published file")
        with open(os.path.join(d, n + ".part"), "wb") as f:
            f.write(body)
        replace(os.path.join(d, n + ".part"), os.path.join(d, n))


def choose(vid, accept, version, model_dir: str | None) -> tuple[int, dict]:
    """Accept a variant's terms and download it, or take the acceptance back and remove it.
    -> (status, body); the caller then names the variants to the front again."""
    from . import library
    v = (VARIANTS if accept is False else _offered(model_dir)).get(vid) if isinstance(vid, str) else None   # removed on any model
    if v is None:
        return 404, {"error": "this node has no such variant of the model it runs"}
    if not isinstance(accept, bool):
        return 400, {"error": 'send {"id", "accept": true or false, "terms": <version>}'}
    if accept and version != TERMS_VERSION:
        return 409, {"error": "The terms have changed. Read them again before you accept."}
    with _lock:
        state = _state()
        if accept:
            try:
                if _problem(vid, model_dir):
                    _download(vid)
            except (library.LibraryError, OSError) as e:
                return 502, {"error": f"{v['name']} could not be downloaded: {e}"}
            if why := _problem(vid, model_dir):
                return 409, {"error": f"{v['name']} can't run here: {why}."}
            state[vid] = {"terms": TERMS_VERSION,
                          "accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        else:
            state.pop(vid, None)
        write_private(_state_path(), json.dumps(state, indent=2))
        if not accept:
            shutil.rmtree(folder(vid), ignore_errors=True)
    return 200, {"ok": True, "id": vid, "accepted": accept}
