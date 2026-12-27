# SPDX-License-Identifier: AGPL-3.0-only
"""The dashboard refuses requests a web page on another site could make through the browser:
DNS rebinding (a non-loopback Host) on any route, and cross-origin POSTs (Origin of another
site, or Sec-Fetch-Site cross-site / same-site). On 127.0.0.1 brahma-expertd's dashboard front
(dashfront.rs) makes these checks; same_machine is the compatible API listener's copy."""
import asyncio
import hashlib
import hmac
import http.client
import json
import socket

import pytest

from brahma.dashboard import Dashboard, same_machine
from test_media import FakeCoord


def test_same_machine_rules():
    ok = {"Host": "127.0.0.1:8077"}
    assert same_machine(ok, post=False) and same_machine(ok, post=True)
    assert same_machine({"Host": "localhost:8077", "Origin": "http://localhost:8077"}, post=True)
    assert same_machine({"Host": "[::1]:8077", "Sec-Fetch-Site": "same-origin"}, post=True)
    assert not same_machine({"Host": "evil.example:8077"}, post=False)              # DNS rebinding
    assert not same_machine({}, post=False)
    assert not same_machine({"Host": "127.0.0.1:8077", "Origin": "https://evil.example"}, post=True)
    assert not same_machine({"Host": "127.0.0.1:8077", "Origin": "null"}, post=True)
    assert not same_machine({"Host": "127.0.0.1:8077", "Origin": "http://127.0.0.1:9999"}, post=True)
    assert not same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": "cross-site"}, post=True)
    assert same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": "cross-site"}, post=False)  # a link
    # an <img> or fetch from another site at an /api/ route (some start processes) is refused
    for site in ("cross-site", "same-site"):
        assert not same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": site}, post=False,
                                path="/api/connectors/resources?id=x")
        assert not same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": site}, post=False,
                                path="/api/senses/voices")
    assert same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": "same-origin"}, post=False, path="/api/state")
    assert not same_machine({"Host": "127.0.0.1:8077", "Referer": "https://evil.example/"}, post=False, path="/api/x")
    assert same_machine({"Host": "127.0.0.1:8077", "Referer": "http://127.0.0.1:8077/chat"}, post=False, path="/api/x")
    assert same_machine({"Host": "127.0.0.1:8077", "Sec-Fetch-Site": "cross-site"}, post=False, path="/chat")


async def test_dashboard_refuses_rebinding_and_cross_site_posts():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    coord = FakeCoord()
    dash = Dashboard(coord, port)
    await dash.start()

    def req_sync(method, path, headers, body=b""):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.putrequest(method, path, skip_host=True)
        for k, v in headers.items():
            c.putheader(k, v)
        c.putheader("Content-Length", str(len(body)))
        c.putheader("X-Brahma-Local", dash.local.secret)        # this launch's key, as the CLI sends it
        c.endheaders(body)
        r = c.getresponse()
        return r.status, r.read()

    async def req(*a):
        return await asyncio.to_thread(req_sync, *a)
    chat = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
    try:
        st, _ = await req("POST", "/api/chat", {"Host": "rebind.example:%d" % port, "Content-Type": "text/plain"}, chat)
        assert st == 403
        st, _ = await req("POST", "/api/chat", {"Host": "127.0.0.1:%d" % port, "Origin": "https://evil.example",
                                          "Content-Type": "text/plain"}, chat)
        assert st == 403
        st, _ = await req("GET", "/api/connectors/installed", {"Host": "rebind.example"})
        assert st == 403
        st, _ = await req("POST", "/api/chat", {"Host": "127.0.0.1:%d" % port, "Origin": "http://127.0.0.1:%d" % port,
                                          "Content-Type": "application/json"}, chat)
        assert st == 200                                         # the front's chat (no model here: an error event)
        local = {"Host": "127.0.0.1:%d" % port, "Content-Type": "application/json"}
        for path, bad in (("/api/chat", b"not json"), ("/api/chat", b"[1]"), ("/api/chat", b"null"),
                          ("/api/chat", b'{"lens": "x"}')):
            st, raw = await req("POST", path, local, bad)            # a 400, not a dropped connection
            assert st == 400 and "error" in json.loads(raw), (path, bad)
        st, _ = await req("GET", "/api/activity?lens=x", local)
        assert st == 400
    finally:
        await dash.stop()


async def test_the_python_side_answers_only_the_front():
    """Only brahma-expertd's dashboard front reaches the Python server: every request there must carry
    the bridge token, even with the launch key and a loopback Host."""
    from brahma.rpc import BRIDGE_HEADER
    coord = FakeCoord()
    dash = Dashboard(coord, 0)
    await dash.start()
    inner = dash.server.server_address[1]
    assert inner != dash.port

    def req_sync(headers):
        c = http.client.HTTPConnection("127.0.0.1", inner, timeout=10)
        c.request("GET", "/api/state", headers={"Host": f"127.0.0.1:{dash.port}",
                                                "X-Brahma-Local": dash.local.secret, **headers})
        r = c.getresponse()
        return r.status, r.read()
    try:
        assert (await asyncio.to_thread(req_sync, {}))[0] == 403
        assert (await asyncio.to_thread(req_sync, {BRIDGE_HEADER: "0" * 64}))[0] == 403
        assert (await asyncio.to_thread(req_sync, {BRIDGE_HEADER: dash.front.token[:-1]}))[0] == 403
        assert (await asyncio.to_thread(req_sync, {BRIDGE_HEADER: dash.front.token}))[0] == 200
    finally:
        await dash.stop()


async def test_voice_routes_answer_through_the_front(monkeypatch, tmp_path):
    """The front serves the voice routes on the port the browser sees, once told how to start the
    senses host (ExpertServer.push_senses). Here there is none to start: 503, not a hung page."""
    from conftest import local_key

    from brahma.senses import client
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    how = {**client.launch(), "exe": None}
    monkeypatch.setattr(client, "launch", lambda: how)
    dash = Dashboard(FakeCoord(), 0)
    await dash.start()

    def ask(method, path, host):
        c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=10)
        body = b"{}" if method == "POST" else None
        c.request(method, path, body, {**local_key(dash.port), "Host": host, "X-Brahma": "1",
                                       "Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read())
    try:
        for name in ("127.0.0.1", "localhost"):
            st, j = await asyncio.to_thread(ask, "GET", "/api/senses/status", f"{name}:{dash.port}")
            assert st == 200 and j["running"] is False and j["available"]["stt"] is False, j
            st, j = await asyncio.to_thread(ask, "POST", "/api/senses/say", f"{name}:{dash.port}")
            assert st == 503 and "run the installer again" in j["message"], j
        assert (await asyncio.to_thread(ask, "GET", "/api/senses/voices", "rebind.example"))[0] == 403
    finally:
        await dash.stop()


async def test_a_restarted_front_keeps_the_port_and_the_launch_key():
    """When brahma-expertd restarts (a crash, a wedge), the node sends the dashboard op again
    (ExpertServer._feed): the same port and launch key, and the Python side takes the new token."""
    from conftest import local_key

    from brahma.auth import local
    dash = Dashboard(FakeCoord(), 0)
    await dash.start()
    port, secret, front = dash.port, dash.local.secret, dash.front
    old_token, old_pid = front.token, front.proc.pid

    def state():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/api/state", headers=local_key(port))
        r = c.getresponse()
        return r.status, r.read()
    try:
        assert (await asyncio.to_thread(state))[0] == 200
        front.proc.kill()
        await front.proc.wait()
        await front._spawn()                                     # as _supervise does, then _feed:
        await front.restore_dashboard()
        assert front.proc.pid != old_pid and front.token != old_token
        assert dash.port == port and local.read(port)["secret"] == secret
        assert (await asyncio.to_thread(state))[0] == 200
    finally:
        await dash.stop()
    assert local.read(port) is None


async def test_local_challenge_hmac():
    """GET /api/local/challenge returns HMAC-SHA256 of the launch secret over 'challenge|'+nonce."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    coord = FakeCoord()
    dash = Dashboard(coord, port)
    await dash.start()

    def req_sync(method, path, headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.putrequest(method, path, skip_host=True)
        for k, v in headers.items():
            c.putheader(k, v)
        c.endheaders()
        r = c.getresponse()
        return r.status, r.read()

    async def req(*a):
        return await asyncio.to_thread(req_sync, *a)

    try:
        # Compute expected HMAC-SHA256 answer
        key = dash.local.secret
        nonce = "a3b7c9d1e5f2a8b4c6d7e9f1a2b3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f9a0b1"
        expected = hmac.new(key.encode(), ("challenge|" + nonce).encode(), hashlib.sha256).hexdigest()

        # Valid request returns 200 with correct answer
        st, raw = await req("GET", f"/api/local/challenge?nonce={nonce}", {"Host": "127.0.0.1:%d" % port})
        assert st == 200
        res = json.loads(raw)
        assert res == {"answer": expected}

        # Missing nonce returns 400
        st, raw = await req("GET", "/api/local/challenge", {"Host": "127.0.0.1:%d" % port})
        assert st == 400

        # Blank nonce returns 400
        st, raw = await req("GET", "/api/local/challenge?nonce=", {"Host": "127.0.0.1:%d" % port})
        assert st == 400

        # Non-hex nonce returns 400
        st, raw = await req("GET", "/api/local/challenge?nonce=not_hex", {"Host": "127.0.0.1:%d" % port})
        assert st == 400

        # Wrong size nonce returns 400
        st, raw = await req("GET", "/api/local/challenge?nonce=abc", {"Host": "127.0.0.1:%d" % port})
        assert st == 400

        # Duplicate nonce param returns 400
        st, raw = await req("GET", f"/api/local/challenge?nonce={nonce}&nonce={nonce}",
                            {"Host": "127.0.0.1:%d" % port})
        assert st == 400

        # Non-loopback Host returns 403
        st, raw = await req("GET", f"/api/local/challenge?nonce={nonce}", {"Host": "evil.example:%d" % port})
        assert st == 403

        # Cross-site browser request returns 403
        st, raw = await req("GET", f"/api/local/challenge?nonce={nonce}",
                            {"Host": "127.0.0.1:%d" % port, "Sec-Fetch-Site": "cross-site"})
        assert st == 403

    finally:
        await dash.stop()


async def test_the_front_serves_the_pages_with_the_facts_python_gives(monkeypatch, tmp_path):
    """The pages come from brahma-expertd (pages.rs): the front asks the Python side for a page's facts
    (GET /api/pagefacts, with the bridge token), which applies the activation gate and counts the view."""
    from brahma import pages, usage
    from brahma.mybrahma import web as mb_web
    seen = []
    monkeypatch.setattr(usage, "bump", lambda feature, home=None: seen.append(feature))
    dash = Dashboard(FakeCoord(), 0)
    await dash.start()

    def get_sync(path, key=True):
        c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=10)
        c.request("GET", path, headers={"Host": f"127.0.0.1:{dash.port}",
                                        **({"X-Brahma-Local": dash.local.secret} if key else {})})
        r = c.getresponse()
        return r.status, r.msg, r.read()

    async def get(*a, **k):
        return await asyncio.to_thread(get_sync, *a, **k)
    try:
        st, h, body = await get("/chat?x=1")
        assert st == 200 and h["Content-Type"] == "text/html; charset=utf-8"
        assert body.decode() == pages.render("/chat")                  # the same page the Python listeners serve
        assert "chat_page" in seen                                     # the view was counted
        for path in ("/", "/viz", "/graph", "/explore", "/network", "/operator", "/connectors", "/marketplace",
                     "/settings"):
            st, _, body = await get(path)
            assert st == 200 and body.decode() == pages.render(path), path
        st, h, body = await get("/netmap/globe.js")
        assert st == 200 and h["Content-Type"].startswith("text/javascript") and b"setTheme" in body
        assert (await get("/viz", key=False))[0] == 401
        # the facts are the front's to ask, not a browser's; a path that is no page is Python's 404
        assert (await get("/api/pagefacts?path=/chat"))[0] == 404
        assert (await get("/nothing-here"))[0] == 404
        # the activation gate, through the front
        monkeypatch.setattr(mb_web, "page_redirect", lambda path, node: "/activate" if path == "/chat" else None)
        st, h, _ = await get("/chat")
        assert st == 303 and h["Location"] == "/activate" and h["Cache-Control"] == "no-store"
    finally:
        await dash.stop()


def test_an_account_header_the_fronts_did_not_write_is_refused_not_served_as_the_owner():
    from brahma import chats
    from brahma.dashboard import signed_in
    ok = {"id": "0123456789abcdef", "role": "member", "name": "Bo"}
    assert signed_in({}) is None                                          # 127.0.0.1: the owner
    assert signed_in({"brahma-user": json.dumps(ok)})["id"] == ok["id"]
    for bad in ("{", "[]", json.dumps({**ok, "id": "abc"}), json.dumps({**ok, "role": "admin"}),
                json.dumps({**ok, "id": ok["id"] + "\n"}), json.dumps({"role": "member"}), ""):
        with pytest.raises(ValueError):
            signed_in({"brahma-user": bad})
    chats.set_scope("0123456789abcdef\n")                                 # no scope from a near-miss id
    try:
        assert getattr(chats._scope, "uid", None) is None
    finally:
        chats.set_scope(None)
