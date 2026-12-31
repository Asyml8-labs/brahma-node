# SPDX-License-Identifier: AGPL-3.0-only
"""Use on your phone (brahma/phone.py): a one-time code from Settings pairs a phone's browser, which then
reaches the chat, and only the chat, over the local network."""
import asyncio
import http.client
import json
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from brahma import controlclient, identity, phone
from brahma.dashboard import Dashboard
from test_media import FakeCoord
from test_node_https import Ca, Mothership, _label


def test_local_network_and_routes():
    for ip in ("192.168.68.73", "10.0.0.5", "172.16.1.2", "169.254.3.4", "fe80::1", "fd00::5", "127.0.0.1",
               "::ffff:192.168.1.9"):
        assert phone.local_network(ip), ip
    for ip in ("8.8.8.8", "2001:4860::8888", "::ffff:1.1.1.1", "nonsense"):
        assert not phone.local_network(ip), ip
    for m, p in (("get", "/chat"), ("get", "/chat?c=1"), ("post", "/api/chat"), ("get", "/api/chats/abc"),
                 ("post", "/api/models/switch"), ("get", "/api/info"), ("get", "/api/plugins"),
                 ("get", "/api/connectors/tools?id=x"), ("post", "/api/agent/run"), ("get", "/api/agent/events?run=r"), ("get", "/api/activity?only=state")):
        assert phone.allowed(m, p), (m, p)
    for m, p in (("get", "/settings"), ("post", "/api/plugins/x"),
                 ("post", "/api/connectors/run"), ("get", "/api/mybrahma"), ("post", "/api/phone/link"),
                 ("get", "/api/phone"), ("get", "/api/agent/run"), ("get", "/api/agent/agents"), ("post", "/api/agent/answer"),
                 ("post", "/api/senses/listen"), ("get", "/api/senses/events"), ("get", "/api/senses/eyes/preview"),
                 ("get", "/operator"), ("get", "/api/chatty"), ("get", "/auth/local")):
        assert not phone.allowed(m, p), (m, p)
    assert phone.device_name("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)") == "iPhone"
    assert phone.device_name("Mozilla/5.0 (Linux; Android 15; Pixel 9)") == "Android phone"


def test_codes_work_once_and_expire(tmp_path):
    ph = phone.Phones(str(tmp_path), port=0)
    code, exp = ph.mint_code(now=1000)
    assert exp == 1000 + phone.CODE_TTL_S
    assert ph.redeem(code, now=exp + 1) is None                       # expired
    assert ph.redeem(code.replace(code[-1], "0" if code[-1] != "0" else "1"), now=1001) is None   # tampered
    tok = ph.redeem(code, "iPad", now=1001)
    assert tok and ph.redeem(code, now=1002) is None                  # once
    assert ph.phone_for(f"x=1; {phone.COOKIE}={tok}")["name"] == "iPad"
    assert ph.phone_for(f"{phone.COOKIE}=wrong") is None
    again = phone.Phones(str(tmp_path), port=0)                       # kept across launches, token hashed
    assert again.phone_for(f"{phone.COOKIE}={tok}") and tok not in open(again.path).read()
    pid = again.listed()[0]["id"]
    assert again.remove(pid) and again.phone_for(f"{phone.COOKIE}={tok}") is None and not again.listed()


def test_a_phone_looks_up_what_the_card_showed_and_starts_no_other_tools():
    def sent(path, d):
        out = phone.look_up(path, json.dumps(d).encode())
        return out and json.loads(out)
    ask = {"messages": [{"role": "user", "content": "weather tomorrow?"}], "connector": "parallel", "backup": "exa",
           "search": "weather tomorrow?", "speak": False, "chat_id": "c1"}
    extra = {"agent": "opencode", "folder": "~/Documents", "eyes": {}, "ambient": True, "model": "m"}
    assert sent("/api/agent/run", {**ask, **extra}) == ask                  # no folder, camera, room or other agent
    for no in ({}, {"search": ""}, {"search": " "}, {"search": 1}, {"connector": ""}, {"connector": None}):
        d = {**ask, **no} if no else {k: v for k, v in ask.items() if k != "search"}
        assert sent("/api/agent/run", d) is None, no
    assert sent("/api/connectors/install", {"catalog_id": "exa", "config": {"a": 1}, "secrets": {"b": "c"}}) == {
        "catalog_id": "exa", "config": {}, "secrets": {}}
    for d in ({"catalog_id": "filesystem"}, {"catalog_id": ["exa"]}, {}, []):
        assert sent("/api/connectors/install", d) is None, d
    assert sent("/api/agent/stop", {"run": "r1", "x": 1}) == {"run": "r1"}
    assert phone.look_up("/api/agent/run", b"no") is None and phone.look_up("/api/agent/run", None) is None
    catalog = json.loads((Path(__file__).parents[1] / "native/dataplane/src/connectors/catalog.json").read_text())
    keyless = {c["id"] for c in catalog["connectors"] if c.get("search") and c["transport"] == "http"
               and not c["endpoint"].get("sign_in") and not c["access"]["writes"] and not any(f.get("required") for f in c.get("config", []))}
    assert keyless == set(phone.SEARCHES)                                    # those chat.html connects with one click


async def test_phone_reaches_the_chat_and_nothing_else(monkeypatch):
    monkeypatch.setattr(phone, "PORT", 0)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    coord = FakeCoord()
    dash = Dashboard(coord, port)
    await dash.start()

    def req_sync(method, p, path, headers=None, body=b"", local=False):
        c = http.client.HTTPConnection("127.0.0.1", p, timeout=10)
        c.putrequest(method, path, skip_host=True)
        hdrs = {"Host": f"127.0.0.1:{p}", **(headers or {})}
        if local:
            hdrs["X-Brahma-Local"] = dash.local.secret
        for k, v in hdrs.items():
            c.putheader(k, v)
        c.putheader("Content-Length", str(len(body)))
        c.endheaders(body)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    async def req(*a, **k):
        return await asyncio.to_thread(req_sync, *a, **k)
    try:
        st, _, raw = await req("GET", port, "/api/phone", local=True)
        assert st == 200 and json.loads(raw) == {"phones": [], "listening": False, "url": None}
        st, _, raw = await req("POST", port, "/api/phone/link", {"Content-Type": "application/json"}, b"{}", local=True)
        assert st == 200
        link = urlparse(json.loads(raw)["link"])
        pport = phone.get().server.server_address[1]
        assert link.path == "/phone" and link.port == pport
        st, _, _ = await req("GET", pport, "/chat")                    # not paired yet
        assert st == 401
        code = f"/phone?{link.query}"
        for _ in range(2):                                             # a link preview uses nothing up
            st, hd, page = await req("GET", pport, code)
            assert st == 200 and "Set-Cookie" not in hd and b'<form method="post">' in page
        assert not phone.get().phones
        st, _, _ = await req("POST", pport, code, {"Origin": "https://evil.example"})
        assert st == 403 and not phone.get().phones
        ua = {"User-Agent": "Mozilla/5.0 (iPhone)", "Origin": f"http://127.0.0.1:{pport}"}
        st, hd, _ = await req("POST", pport, code, ua)
        assert st == 303 and hd["Location"] == "/chat"
        cookie = hd["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in hd["Set-Cookie"] and "SameSite=Strict" in hd["Set-Cookie"]
        st, hd, page = await req("POST", pport, code, ua)              # the code works once
        assert st == 403 and b"no longer works" in page and "Set-Cookie" not in hd
        me = {"Cookie": cookie}
        st, hd, _ = await req("POST", pport, code, {**ua, **me})       # the same phone, scanning again
        assert st == 303 and hd["Location"] == "/chat" and len(phone.get().phones) == 1
        st, hd, page = await req("GET", pport, "/chat", me)
        assert st == 200 and b"<html" in page.lower()
        assert hd["X-Frame-Options"] == "DENY" and "frame-ancestors 'none'" in hd["Content-Security-Policy"]
        chat = json.dumps({"messages": [{"role": "user", "content": "hi from the phone"}]}).encode()
        origin = {**me, "Origin": f"http://127.0.0.1:{pport}", "Content-Type": "application/json"}
        st, _, _ = await req("POST", pport, "/api/chat", origin, chat)
        assert st == 200                                         # the front's chat
        st, _, _ = await req("POST", pport, "/api/chat", {**origin, "Origin": "https://evil.example"}, chat)
        assert st == 403
        st, hd, raw = await req("GET", pport, "/api/plugins", me)     # the front's too, to read only
        assert st == 200 and json.loads(raw)["plugins"][0]["id"] == "ponytail" and "json" in hd["Content-Type"]
        st, _, _ = await req("POST", pport, "/api/plugins/set", origin, b"{}")
        assert st == 403
        st, _, raw = await req("GET", pport, "/api/generate", me)     # pictures, video and sound: the front's as well
        assert st == 200 and "image" in json.loads(raw)["status"]["tasks"]
        st, _, raw = await req("POST", pport, "/api/generate", origin, b'{"modality": "smell", "prompt": "x"}')
        assert st == 400 and json.loads(raw)["kind"] == "generate"
        st, _, _ = await req("POST", pport, "/api/generate", {**origin, "Content-Type": "text/plain"}, b"{}")
        assert st == 415                                         # the phone's own type, for the front to judge
        st, _, raw = await req("GET", pport, "/api/connectors/catalog", me)   # what the look-it-up card is made from
        assert st == 200 and {"parallel", "exa"} <= {c["id"] for c in json.loads(raw)}
        run = {"messages": [{"role": "user", "content": "hi"}], "connector": "parallel", "search": "hi"}
        st, _, raw = await req("POST", pport, "/api/agent/run", origin, json.dumps(run).encode())
        assert st == 200, raw
        r = json.loads(raw)["run"]
        st, _, _ = await req("POST", pport, "/api/agent/stop", origin, json.dumps({"run": r}).encode())
        assert st == 200
        st, _, raw = await req("GET", pport, f"/api/agent/events?run={r}&after=0", me)     # waits for something new
        assert st == 200 and json.loads(raw)["events"]
        for body in ({**run, "search": ""}, {"messages": run["messages"]}):
            st, _, raw = await req("POST", pport, "/api/agent/run", origin, json.dumps(body).encode())
            assert st == 403 and "on the computer" in json.loads(raw)["error"]
        st, _, _ = await req("POST", pport, "/api/connectors/install", origin, b'{"catalog_id": "filesystem"}')
        assert st == 403
        st, _, raw = await req("POST", pport, "/api/senses/say", origin, b"{}")   # spoken replies reach the front
        assert st not in (403, 404), raw
        for path in ("/api/senses/listen", "/api/senses/talk", "/api/senses/play", "/api/senses/audio", "/api/agent/answer",
                     "/api/agent/settings", "/api/agent/undo", "/api/connectors/call"):
            st, _, _ = await req("POST", pport, path, origin, b"{}")
            assert st == 403, path                               # the computer's microphone, speakers and tools
        for path in ("/settings", "/api/mybrahma", "/api/phone", "/api/agent/agents", "/auth/local?code=x"):
            st, _, _ = await req("GET", pport, path, me)
            assert st == 403, path
        st, _, _ = await req("POST", pport, "/api/phone/link", origin, b"{}")
        assert st == 403
        st, _, raw = await req("GET", port, "/api/phone", local=True)
        listed = json.loads(raw)
        assert listed["listening"] and [p["name"] for p in listed["phones"]] == ["iPhone"]
        st, _, raw = await req("POST", port, "/api/phone/remove", {"Content-Type": "application/json"},
                               json.dumps({"id": listed["phones"][0]["id"]}).encode(), local=True)
        assert st == 200 and json.loads(raw)["phones"] == [] and phone.get().server is None   # the last one: stops
    finally:
        await dash.stop()


async def test_a_phone_that_leaves_ends_what_it_asked_for(monkeypatch):
    """The front stops a generation when its caller goes, so the phone listener has to go with the phone."""
    from brahma import dashboard
    front = socket.create_server(("127.0.0.1", 0))
    monkeypatch.setattr(phone, "PORT", 0)
    dash = Dashboard(FakeCoord(), 0)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    dash.port = s.getsockname()[1]
    s.close()
    await dash.start()
    real = dash.port
    try:
        ph = phone.get()
        assert dashboard.GENERATE_WAIT_S > 7200
        ph.start()
        dash.port = front.getsockname()[1]                        # a front that never answers

        def leave():
            tok = ph.redeem(ph.mint_code()[0], "iPhone")
            c = http.client.HTTPConnection("127.0.0.1", ph.server.server_address[1], timeout=10)
            c.request("POST", "/api/generate", b"{}", {
                "Cookie": f"{phone.COOKIE}={tok}", "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{ph.server.server_address[1]}"})
            front.settimeout(10)
            asked, _ = front.accept()
            asked.settimeout(10)
            assert asked.recv(65536).startswith(b"POST /api/generate ")
            c.close()
            while asked.recv(65536):
                pass                                              # ends when the listener hangs up
        await asyncio.to_thread(leave)
    finally:
        dash.port = real
        await dash.stop()
        front.close()


@pytest.mark.skipif(controlclient.find_binary() is None, reason="brahma-expertd not built")
async def test_a_phone_moves_to_the_secure_address(monkeypatch):
    """With an HTTPS name (docs/node-https.md) the listener is there too, and a paired phone's mic button leads to it."""
    monkeypatch.setattr(phone, "PORT", 0)
    name = f"{_label(identity.load_or_create(phone._home()).key)}.node.example"
    ms = Mothership(name)
    monkeypatch.setenv("BRAHMA_NODE_API", ms.url)
    monkeypatch.setenv("BRAHMA_NODE_DOMAIN", "node.example")
    popen = subprocess.Popen                                           # an address to publish, whatever this machine has
    monkeypatch.setattr(phone.subprocess, "Popen", lambda argv, *a, **kw: popen(
        [*argv, "--bind", "192.168.1.30"] if "--keep" in argv else argv, *a, **kw))
    dash = Dashboard(FakeCoord(), 0)
    await dash.start()
    trust = ssl.create_default_context(cadata=ms.ca.pem.decode())

    def ask(method, port, path, headers=None, body=b"", tls=False):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.connect()
        if tls:
            c.sock = trust.wrap_socket(c.sock, server_hostname=name)
        host = f"{name if tls else '127.0.0.1'}:{port}"
        c.request(method, path, body, {"Host": host, "Origin": f"http{'s' * tls}://{host}", **(headers or {})})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    def run():
        ph = phone.get()
        code = urlparse(ph.link()["link"]).query                       # still the plain address: every phone can open it
        plain = ph.server.server_address[1]
        _, hd, _ = ask("POST", plain, f"/phone?{code}")
        cookie = {"Cookie": hd["Set-Cookie"].split(";")[0]}
        for _ in range(100):
            if ph.origin:
                break
            time.sleep(0.1)
        port = ph.secure.server_address[1]
        assert ph.origin == f"https://{name}:{port}"
        page = ask("GET", plain, f"/phone?{urlparse(ph.link()['link']).query}")
        assert f'const secure = "{ph.origin}"'.encode() in page[2]
        assert f"connect-src 'self' {ph.origin};" in page[1]["Content-Security-Policy"]
        assert ask("GET", port, "/phone/ping", tls=True)[0] == 204
        assert ask("POST", plain, "/phone/secure")[0] == 401           # a paired phone only
        link = json.loads(ask("POST", plain, "/phone/secure", cookie)[2])["link"]
        assert link.startswith(ph.origin + "/phone?code=")
        path = link.removeprefix(ph.origin)
        assert b'const secure = ""' in ask("GET", port, path, tls=True)[2]
        st, hd, _ = ask("POST", port, path, tls=True)
        assert st == 303 and "; Secure" in hd["Set-Cookie"]
        there = {"Cookie": hd["Set-Cookie"].split(";")[0]}
        assert len(ph.listed()) == 1                                   # the same phone, still paired at both
        assert ask("GET", plain, "/chat", cookie)[0] == ask("GET", port, "/chat", there, tls=True)[0] == 200
        st, _, raw = ask("POST", port, "/api/senses/transcribe", there, b"\0" * 8000, tls=True)
        assert st == 503 and json.loads(raw)["error"], raw                     # the front's: no voice or host in this test
        st, _, raw = ask("POST", port, "/api/senses/sounds", there, b"\0" * 8000, tls=True)
        assert st == 200 and json.loads(raw) == {"state": "missing"}, raw       # its model isn't here
        assert ask("POST", port, "/api/senses/listen", there, b"{}", tls=True)[0] == 403
        ph.remove(ph.listed()[0]["id"])
        assert not ph.origin and ph.secure is None
    try:
        await asyncio.to_thread(run)
    finally:
        phone.get().stop()
        ms.close()
        await dash.stop()


def test_a_phone_that_hangs_up_is_noticed_over_tls(tmp_path):
    ca, key = Ca(), ec.generate_private_key(ec.SECP256R1())
    (tmp_path / "c.pem").write_bytes(ca.issue(key.public_key(), "x.test"))
    (tmp_path / "k.pem").write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(tmp_path / "c.pem", tmp_path / "k.pem")
    a, b = socket.socketpair()
    server = context.wrap_socket(a, server_side=True, do_handshake_on_connect=False)
    t = threading.Thread(target=server.do_handshake)
    t.start()
    client = ssl.create_default_context(cadata=ca.pem.decode()).wrap_socket(b, server_hostname="x.test")
    t.join()
    assert phone.still_there(server)
    client.close()
    assert not phone.still_there(server)
    server.close()
