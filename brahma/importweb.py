# SPDX-License-Identifier: AGPL-3.0-only
"""The app's "Bring your chats" (docs/import.md): a Claude or ChatGPT export into the saved chats and
the knowledge store. The empty chat asks once; Settings has it for later.

    GET  /api/import            {asked, job: {from, state, line, added, updated, full, facts} | null}
                                 (no facts while the knowledge store is off)
    POST /api/import/upload     ?offset=N&total=T, raw bytes: the export, a piece at a time
    POST /api/import            {from: "claude" | "chatgpt"}: read the uploaded export, in the background
    POST /api/import/skip       not now: the chat page stops asking

The export stays on this machine and the uploaded copy is deleted once it is read. The facts in
the chats go in the knowledge store (docs/knowledge.md) unless it is turned off. Until there is an
import, a new node takes coding as its first use (blueprint.py).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import zipfile
from urllib.parse import parse_qs, urlparse

from . import chatgpt_import, claude_import
from .lanweb import _owner
from .mybrahma.web import _body, _reply
from .privatefile import brahma_home, write_private

log = logging.getLogger("brahma.import")

READERS = {"claude": ("Claude", claude_import.read_claude_ai), "chatgpt": ("ChatGPT", chatgpt_import.read_chatgpt)}
PIECE = 16 << 20                       # the most one upload request carries (the page sends 8 MB)
KEEP_FREE = 2 << 30                    # disk left over after the upload

_lock = threading.Lock()
_job: dict | None = None


def _dir() -> str:
    d = os.path.join(brahma_home(), "imports")
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


def _upload() -> str:
    return os.path.join(_dir(), "upload.part")


def _state() -> dict:
    try:
        with open(os.path.join(brahma_home(), "imports", "state.json"), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _remember(**kw) -> None:
    write_private(os.path.join(_dir(), "state.json"), json.dumps(_state() | kw))


def imported() -> bool:
    """Whether the owner has brought chats in (the app or `brahma import`)."""
    return any(os.path.isdir(claude_import.import_dir(k)) for k in READERS)


def status() -> dict:
    return {"asked": bool(_state().get("asked")) or imported(), "job": dict(_job) if _job else None}


def learn(bundle, path: str) -> int:
    """The plain facts in imported conversations, into the knowledge store at `path`. Returns how many are new."""
    from . import _native
    from .knowledge import Fact, KnowledgeStore
    store = KnowledgeStore(path)
    try:
        n = 0
        for c in bundle.conversations:
            facts = [Fact(s, p, o, source, conf) for m in c.messages
                     for source in ("document" if m["role"] == "user" else "reply",)
                     for s, p, o, conf in json.loads(_native.knowledge_facts(m["content"], source))]
            if facts:
                n += store.add("", facts, model=claude_import.origin(c.source))
        return n
    finally:
        store.close()


def _run(job: dict, knowledge_db: str | None) -> None:
    label, read = READERS[job["from"]]
    end = dict(state="failed", line=f"This {label} export could not be read. Download it again and retry.")
    try:
        if not zipfile.is_zipfile(_upload()):
            raise ValueError("This isn't a .zip file. Choose the file you downloaded, without unpacking it.")
        bundle = read(_upload())
        if not bundle.conversations:
            raise ValueError(f"There are no chats in this file. Is it the {label} export?")
        job["line"] = f"Adding {len(bundle.conversations):,} chats"
        r = claude_import.bring_in(bundle, label, into=job["from"])
        job.update({k: r[k] for k in ("added", "updated", "full")})
        if knowledge_db:
            job["line"] = "Reading them for facts"
            job["facts"] = learn(bundle, knowledge_db)
        _remember(asked=True)
        end = dict(state="done")
    except Exception as e:                            # shown on the page: a thread has nowhere else to say it
        log.warning("import from %s failed", label, exc_info=not isinstance(e, ValueError))
        plain = str(e) if isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError) else ""
        if plain:
            end["line"] = plain
    finally:
        try:
            os.unlink(_upload())
        except OSError:
            pass
        job.update(end)                               # last: from here on a new upload may take this one's place


def start(source: str, knowledge_db: str | None) -> dict:
    """`knowledge_db`: the store the facts go in; None keeps none."""
    global _job
    with _lock:
        if _job and _job["state"] == "running":
            raise ValueError("an import is already running")
        if not os.path.isfile(_upload()):
            raise ValueError("send the export first")
        _job = {"from": source, "state": "running", "line": "Reading the export"}
        threading.Thread(target=_run, args=(_job, knowledge_db), name="import", daemon=True).start()
    return status()


def _piece(h) -> tuple[int, dict]:
    """One piece of the export, at its place in the file."""
    q = parse_qs(urlparse(h.path).query)
    try:
        offset, total, n = int(q["offset"][0]), int(q["total"][0]), int(h.headers.get("Content-Length") or 0)
    except (KeyError, ValueError):
        offset = total = n = -1
    if not (0 <= offset < total and 0 < n <= PIECE and offset + n <= total):
        h.close_connection = True
        return 400, {"error": "invalid_request", "message": "send ?offset=N&total=T and at most 16 MB"}
    data = h.rfile.read(n)
    if _job and _job["state"] == "running":
        return 409, {"error": "busy", "message": "an import is already running"}
    p = _upload()
    if offset == 0:
        if shutil.disk_usage(_dir()).free < total + KEEP_FREE:
            return 507, {"error": "no_space", "message": f"There isn't enough free storage to read this file ({total >> 20:,} MB)."}
        os.close(os.open(p, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600))
    if not os.path.isfile(p) or os.path.getsize(p) != offset:
        return 409, {"error": "out_of_order", "message": "The upload was interrupted. Choose the file again."}
    with open(p, "ab") as f:
        f.write(data)
    return 200, {"received": offset + n}


def route(h, method: str, node) -> bool:
    path = urlparse(h.path).path
    if path != "/api/import" and not path.startswith("/api/import/"):
        return False
    if not _owner(h):
        h.close_connection = True
        _reply(h, 403, {"error": "owner_only", "message": "only this node's owner can import chats"})
    elif method == "get" and path == "/api/import":
        _reply(h, 200, status())
    elif method == "post" and path == "/api/import/upload":
        _reply(h, *_piece(h))
    elif method == "post" and path == "/api/import/skip":
        _body(h)
        _remember(asked=True)
        _reply(h, 200, status())
    elif method == "post" and path == "/api/import":
        from .knowledge import DB_NAME
        source = (_body(h) or {}).get("from")
        if source not in READERS:
            _reply(h, 400, {"error": "invalid_request", "message": 'send {from: "claude" | "chatgpt"}'})
        else:
            try:
                db = os.path.join(node.dir, DB_NAME) if node.cfg.knowledge == "on" else None
                _reply(h, 200, start(source, db))
            except ValueError as e:
                _reply(h, 409, {"error": "busy", "message": str(e)})
    else:
        h.send_error(404)
    return True
