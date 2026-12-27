# SPDX-License-Identifier: AGPL-3.0-only
"""brahma-expertd's dashboard and team fronts (dashfront.rs, teamfront.rs) around a stand-in
dashboard, for tests of sign-in that go through the real listeners.

`TeamNode(home).start()` writes home/auth/config.json serving the node at http://team.localhost:<port>
(a *.localhost name over plain http, which the config accepts for trying it on one machine),
starts a brahma-expertd with no node behind it (ExpertServer.bare), a stand-in for the Python
dashboard behind its bridge, and sends the `dashboard` and `team` control ops as Dashboard.start
does. The stand-in answers a page's facts as the real dashboard does (brahma/pages.py, for the
account the front names; the fronts then serve the page), and every other request it is let
through with who asked and whose chats it would use, after the same bridge-token check and
`signed_in` the real dashboard makes. The fronts run on
a loop of their own in a thread, so the tests can be plain functions."""
from __future__ import annotations

import asyncio
import hmac
import http.client
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from brahma import chats, controlclient, dashboard, expertd, pages
from brahma.auth import config
from brahma.rpc import BRIDGE_HEADER


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def binary() -> str:
    path = controlclient.find_binary()
    if path is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    return path


def stand_in(token: list) -> type:
    """The dashboard's handler, cut down: the bridge-token check, then a page's facts (the real
    brahma/pages.py facts, for the account the front names) or {user, role, chats}."""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _answer(self, code: int, body: dict) -> None:
            b = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _serve(self) -> None:
            given = self.headers.get(BRIDGE_HEADER) or ""
            if not token or not hmac.compare_digest(given.encode(), token[0].encode()):
                return self._answer(403, {"error": "only the node's dashboard front may call this"})
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            u = dashboard.signed_in(self.headers)
            if self.path.split("?", 1)[0] == "/api/pagefacts":   # a page's facts, as dashboard.py answers
                from urllib.parse import parse_qs, urlparse
                path = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
                return self._answer(200, {"facts": pages.facts(path, u)})
            chats.set_scope(u["id"] if u else None)
            try:
                self._answer(200, {"user": (u or {}).get("id"), "role": (u or {}).get("role"),
                                   "name": (u or {}).get("name"), "chats": chats.path()})
            finally:
                chats.set_scope(None)

        do_GET = do_POST = _serve

    return H


class TeamNode:
    def __init__(self, home, **cfg):
        self.home = str(home)
        self.port = free_port()
        self.host = f"team.localhost:{self.port}"
        self.cfg = {"public_url": f"http://{self.host}", "listen": f"127.0.0.1:{self.port}", **cfg}
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.front = self.server = None

    def run(self, coro, timeout: float = 30.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def start(self, *, serve: bool = True) -> "TeamNode":
        """With serve=False the config is left as it is (the team page on 127.0.0.1 only)."""
        if serve:
            config.save(self.cfg)
        self.thread.start()
        token: list = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), stand_in(token))
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.front = self.run(expertd.ExpertServer.bare(binary()))
        token.append(self.front.token)
        r = self.run(self.front.serve_dashboard(f"127.0.0.1:{self.server.server_address[1]}", free_port(), self.home))
        self.dash_port, self.secret = r["port"], r["secret"]
        self.team = self.run(self.front.serve_team(self.home))
        assert self.team.get("serving") is serve, self.team
        return self

    def again(self) -> dict:
        """The team op once more (the config or the license changed), as a restart sends it."""
        self.team = self.run(self.front.serve_team(self.home))
        return self.team

    def browser(self, host: str | None = None) -> "Browser":
        return Browser(self.port, host or self.host)

    def local(self, method: str, path: str, body=None) -> tuple[int, dict, bytes]:
        """A request to the 127.0.0.1 dashboard port with this launch's key, as the CLI makes it."""
        c = http.client.HTTPConnection("127.0.0.1", self.dash_port, timeout=10)
        data = json.dumps(body).encode() if body is not None else None
        h = {"Host": f"127.0.0.1:{self.dash_port}", "X-Brahma-Local": self.secret}
        if data is not None:
            h["Content-Type"] = "application/json"
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        out = r.status, dict(r.getheaders()), r.read()
        c.close()
        return out

    def stop(self) -> None:
        if self.front is not None:
            try:
                self.run(self.front.stop_dashboard(), 10)
            finally:
                self.run(self.front.stop(), 10)
                self.front = None
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread.is_alive():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(5)
        self.loop.close()


class Browser:
    """A cookie jar and plain-http requests with a Host of the browser's choosing. Header names in
    the answer are lower case."""

    def __init__(self, port: int, host: str):
        self.port, self.host, self.jar = port, host, {}

    def req(self, method, path, body=None, headers=None, ctype="application/json", origin=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Host": self.host}
        if self.jar:
            h["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.jar.items())
        data = None
        if body is not None:
            data = json.dumps(body).encode() if ctype == "application/json" else body
            h["Content-Type"] = ctype
        if method == "POST" and origin:
            h["Origin"] = f"http://{self.host}"
        h.update(headers or {})
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        for k, v in r.getheaders():
            if k.lower() == "set-cookie":
                name, _, rest = v.partition("=")
                val = rest.split(";", 1)[0]
                if "Max-Age=0" in v:
                    self.jar.pop(name, None)
                else:
                    self.jar[name] = val
        c.close()
        h = {}
        for k, v in r.getheaders():                   # a header sent twice (two CSPs): both, one per line
            h[k.lower()] = f"{h[k.lower()]}\n{v}" if k.lower() in h else v
        return r.status, h, raw
