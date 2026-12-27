# SPDX-License-Identifier: AGPL-3.0-only
"""Use on your phone (brahma/phone.py): a one-time code from Settings pairs a phone's browser, which then
reaches the chat, and only the chat, over the local network."""
import asyncio
import http.client
import json
import socket
from urllib.parse import urlparse

from brahma import phone
from brahma.dashboard import Dashboard
from test_media import FakeCoord


def test_local_network_and_routes():
    for ip in ("192.168.68.73", "10.0.0.5", "172.16.1.2", "169.254.3.4", "fe80::1", "fd00::5", "127.0.0.1",
               "::ffff:192.168.1.9"):
        assert phone.local_network(ip), ip
    for ip in ("8.8.8.8", "2001:4860::8888", "::ffff:1.1.1.1", "nonsense"):
        assert not phone.local_network(ip), ip
    for m, p in (("get", "/chat"), ("get", "/chat?c=1"), ("post", "/api/chat"), ("get", "/api/chats/abc"),
                 ("post", "/api/models/switch"), ("get", "/api/info"), ("get", "/api/plugins"),
                 ("get", "/api/connectors/tools?id=x"), ("get", "/api/activity?only=state")):
        assert phone.allowed(m, p), (m, p)
    for m, p in (("get", "/settings"), ("post", "/api/plugins/x"),
                 ("post", "/api/connectors/run"), ("get", "/api/mybrahma"), ("post", "/api/phone/link"),
                 ("get", "/api/phone"), ("post", "/api/agent/run"), ("get", "/api/agent/agents"),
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
        st, hd, _ = await req("GET", pport, f"/phone?{link.query}", {"User-Agent": "Mozilla/5.0 (iPhone)"})
        assert st == 303 and hd["Location"] == "/chat"
        cookie = hd["Set-Cookie"].split(";")[0]
        assert "HttpOnly" in hd["Set-Cookie"] and "SameSite=Strict" in hd["Set-Cookie"]
        st, _, _ = await req("GET", pport, f"/phone?{link.query}")     # the code works once
        assert st == 403
        me = {"Cookie": cookie}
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
