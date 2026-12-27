# SPDX-License-Identifier: AGPL-3.0-only
"""The node's web pages are put together in Rust (native/dataplane/src/pages.rs, the HTML, scripts
and styles under native/dataplane/src/pages/). This module gives them what only this process knows.

facts(path, user) is a page's facts: the source offer (legal.py: the commit, the license, the
edition), and for the chat and Settings the Effort levels (effort.py), the capabilities' state and their page
scripts (docs/capabilities.md), who is signed in, and whether a paired phone asks. answer(path, node, user) adds the activation
gate (mybrahma/web.py): {"redirect": "/activate"} or {"facts": {...}}.

brahma-expertd's fronts serve the pages themselves and ask for the answer at GET /api/pagefacts
(dashboard.py): the 127.0.0.1 port's (dashfront.rs), and the team listener's (teamfront.rs), which
asks for the signed-in account (dashboard.signed_in), so a member gets the member's chat. The
listener still in Python, a paired phone's (phone.py), serves them through serve() here, with the
same Rust code (brahma._native.render_page).
"""
from __future__ import annotations

import json
from urllib.parse import urlparse


def facts(path: str, user: dict | None = None, phone: bool = False) -> dict:
    from . import edition, effort, legal
    out = {"source": legal.source_info(), "enterprise": edition.enterprise(), "source_line": edition.SOURCE_LINE}
    if path.startswith("/chat") or path == "/settings":      # one page: Settings is a view of the chat
        from . import capabilities
        out.update({
            "effort": [{"id": lv["id"], "label": lv["label"], "note": lv["note"]} for lv in effort.menu()],
            "effort_default": effort.DEFAULT,
            "caps": [[k, bool(v)] for k, v in capabilities.client_state().items()],
            "scripts": capabilities.page_scripts(),
            "user": {"role": user.get("role")} if user else None,
            "phone": phone,
        })
    return out


def answer(path: str, node, user: dict | None = None, phone: bool = False) -> dict:
    """What GET /api/pagefacts answers for `path`: the activation gate's redirect, or the facts."""
    from .mybrahma import web as mb_web
    to = mb_web.page_redirect(path, node)
    return {"redirect": to} if to else {"facts": facts(path, user, phone)}


def render(path: str, user: dict | None = None) -> str | None:
    """A page's HTML as this node serves it (None when `path` is no page). Tests read pages here."""
    from . import _native
    got = _native.render_page(path, json.dumps({"facts": facts(path, user)}))
    return None if got is None else got[2].decode()


def file(h) -> bool:
    """Answer one of the app's public files (its manifest and icons) on handler `h`; False when
    the path is not one of them. Browsers fetch them without cookies, so no gate asks first."""
    from . import _native
    path = h.path.split("?", 1)[0]
    if _native.page_route(path) != "public":
        return False
    ctype, body = _native.page_file(path)
    h._send(body, ctype)
    return True


def serve(h, node) -> bool:
    """GET of a page or one of the pages' files on a Python listener (handler `h`); False when
    `path` is not one of them."""
    from . import _native
    path = urlparse(h.path).path
    if _native.page_route(path) is None:
        return False
    ans = answer(path, node, getattr(h, "auth_user", None), getattr(h, "on_phone", False))
    status, ctype, body, no_store, location = _native.render_page(path, json.dumps(ans))
    h.send_response(status)
    if location:
        h.send_header("Location", location)
    else:
        h.send_header("Content-Type", ctype)
    if no_store:
        h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)
    return True
