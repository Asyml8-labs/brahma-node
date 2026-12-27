# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the 2026-11-15 security review: sign-in redirect injection, the dashboard's
launch key, secret file modes, weak mesh keys, the public
listener's connection cap, per-RPC trust on the federation port and the LAN nonce window."""
import asyncio
import http.client
import json
import os
import socket
import sys
import time
from urllib.parse import quote, urlparse, parse_qs

import pytest

from brahma.auth import local
from osmodes import POSIX_MODES, has_mode, listdir, symlink

_JS_UNSAFE = {"<": "\\u003c", ">": "\\u003e", "&": "\\u0026", "\u2028": "\\u2028", "\u2029": "\\u2029"}


def js_literal(value) -> str:
    """What auth/ui.rs `js_literal` writes for `value`: JSON with <, >, & and the two JS line
    separators escaped, so no string can close a <script> element (the sign-in page's wire(...))."""
    out = json.dumps(value)
    for ch, rep in _JS_UNSAFE.items():
        out = out.replace(ch, rep)
    return out


PAYLOAD = "/x</script><meta http-equiv=refresh content='0;url=https://evil.example/'>"


def _port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# -- 1. the sign-in page's next= ----------------------------------------------------------------

@pytest.fixture
def team(tmp_path, monkeypatch):
    """The team listener (teamfront.rs) on a *.localhost name: sign-in is served there, in Rust."""
    from teamnode import TeamNode
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    n = TeamNode(tmp_path).start()
    yield n
    n.stop()


def test_safe_next_takes_only_plain_paths(team):
    """What the sign-in page goes on to (auth/methods.rs safe_next), through the page itself."""
    b = team.browser()

    def lands(nxt):
        st, _, raw = b.req("GET", "/auth/login?next=" + quote(nxt, safe=""))
        assert st == 200
        return raw
    assert b'wire("/chat");' in lands(PAYLOAD)
    for bad in ('/x"y', "/x'y", "/a b", "/x<y", "/x>y", "/\\evil", "//evil.example", "/%2F%2Fevil.example",
                "/../auth/logout", "/x#frag", "/auth/logout", "https://evil.example", "javascript:alert(1)",
                "/x\n", "/" + "a" * 600):
        assert b'wire("/chat");' in lands(bad), bad
    for ok in ("/chat", "/chat?x=1", "/team", "/api/chats/abc-1", "/account", "/chat?q=a%3Cb&n=2"):
        assert f'wire({js_literal(ok)});'.encode() in lands(ok), ok


def test_sign_in_page_with_the_injection_payload(team):
    b = team.browser()
    st, _, raw = b.req("GET", "/auth/login?next=" + quote(PAYLOAD, safe=""))
    assert st == 200
    assert b"</script><meta" not in raw and b"evil.example" not in raw and b"http-equiv" not in raw
    assert b'wire("/chat");' in raw
    # and a value that is allowed lands in the script as an escaped literal
    st, _, raw = b.req("GET", "/auth/login?next=" + quote("/chat?x=1&y=2", safe=""))
    assert b'wire("/chat?x=1\\u0026y=2");' in raw
    # a page behind sign-in redirects with the same rule
    assert b.req("GET", '/chat"><script>')[0] == 400                 # not a request target at all
    st, h, _ = b.req("GET", "/chat%22%3E%3Cscript%3E")
    assert st == 303 and h["location"] == "/auth/login?next=/chat"
    st, h, _ = b.req("GET", "/chat?x=%22%3E")                         # percent-escapes stay escaped
    assert st == 303 and h["location"] == "/auth/login?next=/chat?x=%2522%253E"


# -- 2. the dashboard's launch key ---------------------------------------------------------------

class _Dash:
    def __init__(self, tmp_path, monkeypatch):
        from brahma.dashboard import Dashboard
        from test_media import FakeCoord
        monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
        self.port = _port()
        self.dash = Dashboard(FakeCoord(), self.port)

    def req(self, method, path, headers=None, body=b""):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.putrequest(method, path, skip_host=True)
        h = {"Host": f"127.0.0.1:{self.port}", "Content-Length": str(len(body)), **(headers or {})}
        if body:
            h.setdefault("Content-Type", "application/json")
        for k, v in h.items():
            c.putheader(k, v)
        c.endheaders(body)
        r = c.getresponse()
        out = r.status, r.headers, r.read()            # case-insensitive: the front sends lower case
        c.close()
        return out


async def test_dashboard_refuses_callers_without_the_launch_key(tmp_path, monkeypatch):
    d = _Dash(tmp_path, monkeypatch)
    await d.dash.start()
    try:
        invite = json.dumps({"op": "invite", "role": "owner", "days": 1}).encode()
        call = json.dumps({"id": "x", "tool": "t", "args": {}, "confirmed": True}).encode()
        for method, path, body in (("GET", "/api/chats", b""), ("GET", "/api/chats/abc", b""),
                                   ("GET", "/api/models", b""), ("POST", "/api/models/switch", b"{}"),
                                   ("POST", "/auth/team", invite), ("GET", "/team", b""),
                                   ("GET", "/api/connectors/installed", b""), ("POST", "/api/connectors/call", call),
                                   ("GET", "/api/state", b""), ("POST", "/api/chat", b'{"messages":[]}'),
                                   ("GET", "/api/activity", b"")):
            st, h, raw = await asyncio.to_thread(d.req, method, path, None, body)
            assert st == 401, (method, path, st)
            assert "brahma open" in json.loads(raw)["error"]
        # a wrong key or a forged cookie is no better
        st, _, _ = await asyncio.to_thread(d.req, "GET", "/api/chats", {"X-Brahma-Local": "x" * 43})
        assert st == 401
        st, _, _ = await asyncio.to_thread(d.req, "GET", "/api/chats", {"Cookie": f"brahma_local_{d.port}=" + "0" * 64})
        assert st == 401
        # a page says how to open the dashboard
        for page in ("/", "/chat", "/settings"):
            st, h, raw = await asyncio.to_thread(d.req, "GET", page)
            assert st == 401 and h["Content-Type"].startswith("text/html") and b"brahma open" in raw
        from brahma.auth.store import FileStore
        assert FileStore().invites() == []                                # no invite was made
        # the CLI's header works
        st, _, raw = await asyncio.to_thread(d.req, "GET", "/api/chats", local.headers(d.port))
        assert st == 200
    finally:
        await d.dash.stop()


async def test_browser_gets_the_cookie_from_a_one_time_link(tmp_path, monkeypatch):
    d = _Dash(tmp_path, monkeypatch)
    await d.dash.start()
    try:
        rec = local.read(d.port)
        assert rec and rec["pid"] == d.dash.front.proc.pid and rec["secret"] == d.dash.local.secret
        link = urlparse(local.open_url(d.port, rec["secret"], "chat"))
        assert link.netloc == f"127.0.0.1:{d.port}" and link.path == "/auth/local"
        st, h, _ = await asyncio.to_thread(d.req, "GET", f"{link.path}?{link.query}")
        assert st == 303 and h["Location"] == "/chat"
        cookie = h["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and rec["secret"] not in cookie
        jar = {"Cookie": cookie.split(";", 1)[0]}
        for path in ("/api/chats", "/chat", "/api/models"):
            st, _, _ = await asyncio.to_thread(d.req, "GET", path, jar)
            assert st == 200, path
        # the same link a second time, an expired one, one from another key: refused
        st, _, raw = await asyncio.to_thread(d.req, "GET", f"{link.path}?{link.query}")
        assert st == 403 and b"brahma open" in raw
        old = local.mint_code(rec["secret"], ttl_s=1, now=time.time() - 10)
        assert (await asyncio.to_thread(d.req, "GET", f"/auth/local?code={old}"))[0] == 403
        other = local.mint_code("another launch's secret, long enough to count")
        assert (await asyncio.to_thread(d.req, "GET", f"/auth/local?code={other}"))[0] == 403
        assert (await asyncio.to_thread(d.req, "GET", "/auth/local?code=1.2.3"))[0] == 403
        # next= goes through safe_next
        code = local.mint_code(rec["secret"])
        st, h, _ = await asyncio.to_thread(d.req, "GET", f"/auth/local?code={code}&next=//evil.example/")
        assert st == 303 and h["Location"] == "/chat"
        # a cross-site page cannot use it either: same_machine still runs first
        code = local.mint_code(rec["secret"])
        st, _, _ = await asyncio.to_thread(d.req, "GET", "/api/chats", {**jar, "Sec-Fetch-Site": "cross-site"})
        assert st == 403
    finally:
        await d.dash.stop()
    assert local.read(d.port) is None                                     # withdrawn on stop


def test_launch_key_file_is_private_and_checked(tmp_path, monkeypatch):
    from conftest import publish_launch_key
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    secret = publish_launch_key(8123)
    p = local.path(8123)
    assert local.read(8123)["secret"] == secret
    if POSIX_MODES:                    # Windows has no mode bits to check: the profile folder's ACL keeps it private
        os.chmod(p, 0o644)                                                # readable by others: not trusted
        assert local.read(8123) is None and local.headers(8123) == {}


def test_a_self_restart_keeps_the_key(monkeypatch):
    monkeypatch.delenv(local.ENV_SECRET, raising=False)
    k = local.LocalKey(9, "s" * 43)
    k.hand_over()
    assert os.environ[local.ENV_SECRET] == k.secret
    assert local.inherited() == k.secret
    assert local.ENV_SECRET not in os.environ                             # not passed on to children
    assert local.inherited() is None
    monkeypatch.setenv(local.ENV_SECRET, "short")                         # not a launch secret
    assert local.inherited() is None


def test_cli_open_and_status_use_the_key(tmp_path, monkeypatch, capsys):
    from brahma import cli
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "HOME", str(tmp_path))
    monkeypatch.setattr(cli, "load_config", lambda: {"dashboard_port": 8124})
    with pytest.raises(SystemExit) as e:
        cli.cmd_open(type("A", (), {"page": "chat", "print": True, "port": None})())
    assert "not running" in str(e.value)
    from conftest import publish_launch_key
    secret = publish_launch_key(8124)
    cli.cmd_open(type("A", (), {"page": "settings", "print": True, "port": None})())
    url = urlparse(capsys.readouterr().out.strip())
    q = parse_qs(url.query)
    assert url.path == "/auth/local" and q["next"] == ["/settings"]
    exp, nonce, mac = q["code"][0].split(".")                            # minted from this launch's secret
    import hmac as _h, hashlib
    assert mac == _h.new(secret.encode(), f"open|{exp}|{nonce}".encode(), hashlib.sha256).hexdigest()[:32]
    seen = {}

    class R:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return b"{}"

    def fake_open(req, timeout):
        seen.update(req.headers)
        return R()
    monkeypatch.setattr(cli.urllib.request, "urlopen", fake_open)
    cli._get(8124, "/api/info")
    assert seen.get("X-brahma-local") == secret


# -- 3. secret files are 0600 from their first byte -----------------------------------------------

def test_write_private_never_exposes_the_file(tmp_path, monkeypatch):
    from brahma import privatefile
    seen = []
    real_open = os.open

    def spy(path, flags, mode=0o777, *a, **kw):
        seen.append((path, flags, mode))
        return real_open(path, flags, mode, *a, **kw)
    monkeypatch.setattr(privatefile.os, "open", spy)
    os.umask(0o022)
    p = str(tmp_path / "config.json")
    privatefile.write_private(p, '{"mesh_key": "k"}')
    (tmp, flags, mode), = seen
    assert flags & os.O_CREAT and flags & os.O_EXCL and mode == 0o600 and tmp != p
    assert has_mode(p, 0o600) and open(p).read() == '{"mesh_key": "k"}'
    assert listdir(tmp_path) == ["config.json"]          # no temporary left behind
    # a planted file or symlink at a temporary name is never written through
    target = tmp_path / "victim"
    target.write_text("keep")
    monkeypatch.setattr(privatefile.secrets, "token_hex", lambda n: "fixed")
    symlink(target, os.path.join(os.path.dirname(tmp), f".config.json.{os.getpid()}.fixed.tmp"))   # in .private on Windows
    with pytest.raises(FileExistsError):
        privatefile.write_private(p, "new")
    assert target.read_text() == "keep" and open(p).read() == '{"mesh_key": "k"}'


def test_save_config_writes_the_mesh_key_with_o_excl(tmp_path, monkeypatch):
    from brahma import cli, privatefile
    calls = []
    monkeypatch.setattr(cli, "HOME", str(tmp_path))
    monkeypatch.setattr(cli, "CONFIG", str(tmp_path / "config.json"))
    real = privatefile.write_private
    monkeypatch.setattr(privatefile, "write_private", lambda p, d, **kw: calls.append(p) or real(p, d, **kw))
    old = os.umask(0o000)                                               # the worst umask
    try:
        cli.save_config({"mesh_key": "secret"})
    finally:
        os.umask(old)
    assert calls == [str(tmp_path / "config.json")]
    assert has_mode(tmp_path / "config.json", 0o600)


def test_secret_writers_use_write_private():
    """Every module that writes a secret goes through privatefile (no open-then-chmod, no O_TRUNC).
    The account store is written by Rust (auth/store.rs; test_auth.test_store_rules checks its mode)."""
    import inspect
    from brahma import cli, identity, licensing, models_api
    from brahma.auth import config as auth_config
    from brahma.devices import registry
    for fn in (cli.save_config, models_api.point_config, licensing.install, auth_config.save, identity._write_private,
               registry.DeviceRegistry._write):
        src = inspect.getsource(fn)
        assert "write_private" in src and "O_TRUNC" not in src and "os.chmod(tmp" not in src, fn.__qualname__


# -- 8. weak custom mesh keys --------------------------------------------------------------------

def test_weak_custom_mesh_keys_are_refused():
    import secrets
    from brahma import meshtls
    for _ in range(2000):
        meshtls.check_custom_key(meshtls.new_mesh_key())                 # what brahma init makes
    meshtls.check_custom_key(secrets.token_hex(32))
    meshtls.check_custom_key("Zq7#mP2!vL9$xK4@wR8^tN3&")
    for weak in ("hunter2", "password1234567890ab", "correct horse battery staple", "abcdefghijklmnopqrstuvwxyz",
                 "a" * 40, "Summer2024!Summer2024!", "brahma-mesh-key-for-home", "MyHomeMeshKeyIsVerySecret",
                 "thisismyverylongmeshkeyforhome2024", "", None):
        with pytest.raises(ValueError, match="too easy to guess"):
            meshtls.check_custom_key(weak)


def test_a_new_mesh_key_is_drawn_again_when_the_strength_check_refuses_it(monkeypatch):
    import secrets
    from brahma import meshtls
    letters_only = "kmhobntosxekzxjDuOiGsTkasIlEvsyh"          # a real token_urlsafe(24) draw, rated 91 bits
    with pytest.raises(ValueError, match="too easy to guess"):
        meshtls.check_custom_key(letters_only)
    draws = iter([letters_only, "Zq7-mP2_vL9xK4wR8tN3aB6c"])
    monkeypatch.setattr(secrets, "token_urlsafe", lambda n: next(draws))
    assert meshtls.new_mesh_key() == "Zq7-mP2_vL9xK4wR8tN3aB6c"
    monkeypatch.setattr(secrets, "token_urlsafe", lambda n: letters_only)
    with pytest.raises(RuntimeError):
        meshtls.new_mesh_key()


def test_init_and_join_refuse_a_weak_key_unless_told(tmp_path, monkeypatch):
    import argparse
    from brahma import cli
    monkeypatch.setattr(cli, "CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setattr(cli, "HOME", str(tmp_path))
    monkeypatch.setattr(cli, "find_model", lambda name: None)            # stops right after the key check
    ns = argparse.Namespace(model="granite", lan=None, key="hunter2hunter2", port=None, dashboard_port=None,
                            cache_pct=None, model_graph=None)
    with pytest.raises(SystemExit) as e:
        cli.cmd_init(ns)
    assert "too easy to guess" in str(e.value) and "--allow-weak-key" in str(e.value)
    ns.allow_weak_key = True
    with pytest.raises(SystemExit) as e:                                  # past the key check: the model
        cli.cmd_init(ns)
    assert "not found" in str(e.value)
    monkeypatch.setattr(cli, "find_model", lambda name: "/models/default" if name == cli.default_model() else None)
    with pytest.raises(SystemExit) as e:                                  # brahma join KEY goes through init
        cli.main(["join", "hunter2hunter2"])
    assert "too easy to guess" in str(e.value)
    with pytest.raises(SystemExit) as e:
        cli.main(["join", "hunter2hunter2", "--allow-weak-key"])
    assert "too easy to guess" not in str(e.value)


# -- 4. attachments are parsed in a killable, limited process: native/dataplane/tests/media.rs -----

# -- 5. the public listener: connection cap, short handshake and read timeouts --------------------

def _self_signed(tmp_path):
    import datetime
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(1).not_valid_before(now).not_valid_after(now + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256()))
    c, k = tmp_path / "c.pem", tmp_path / "k.pem"
    c.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    k.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()))
    return str(c), str(k)


def _closed_soon(sock, within: float) -> bool:
    sock.settimeout(within)
    try:
        return sock.recv(1) == b""
    except (ConnectionResetError, BrokenPipeError):
        return True
    except socket.timeout:
        return False


def test_capped_server_closes_connections_past_the_cap():
    import threading
    from http.server import BaseHTTPRequestHandler
    from brahma.phone import CappedServer

    class Slow(BaseHTTPRequestHandler):
        timeout = 5

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass
    srv = CappedServer(("127.0.0.1", 0), Slow, max_connections=3, max_per_ip=2)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    try:
        held = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]   # idle: they hold a slot
        time.sleep(0.3)
        assert sum(srv.active.values()) == 2
        extra = socket.create_connection(("127.0.0.1", port))                       # a third from the same IP
        assert _closed_soon(extra, 2) and srv.refused == 1
        for s in held:
            s.close()
        deadline = time.time() + 5
        while sum(srv.active.values()) and time.time() < deadline:
            time.sleep(0.05)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)                 # slots come back
        c.request("GET", "/")
        assert c.getresponse().status == 200
        srv.max_per_ip = None                                                       # behind a proxy: only the total
        held = [socket.create_connection(("127.0.0.1", port)) for _ in range(3)]
        time.sleep(0.3)
        assert _closed_soon(socket.create_connection(("127.0.0.1", port)), 2)
        for s in held:
            s.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_stalled_tls_handshake_is_dropped(tmp_path, monkeypatch):
    """The team listener over TLS (teamfront.rs): a connection that never starts its handshake is
    closed after HANDSHAKE_TIMEOUT (10 s) and does not hold up anyone else. The caps and the read
    timeout are covered with short limits in teamfront_tests.rs."""
    import ssl
    from teamnode import TeamNode
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    cert, key = _self_signed(tmp_path)
    n = TeamNode(tmp_path, tls_cert=cert, tls_key=key)
    n.cfg["public_url"] = f"https://localhost:{n.port}"
    n.start()
    try:
        assert n.team["url"] == f"https://localhost:{n.port}"
        idle = socket.create_connection(("127.0.0.1", n.port))                     # TCP, then nothing
        t0 = time.monotonic()
        ctx = ssl.create_default_context()
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
        with ctx.wrap_socket(socket.create_connection(("127.0.0.1", n.port)), server_hostname="localhost") as s:
            s.sendall(f"GET /auth/login HTTP/1.1\r\nHost: localhost:{n.port}\r\nConnection: close\r\n\r\n".encode())
            head = s.recv(4096)
            assert head.startswith(b"HTTP/1.1 200")                                # a real client still works
            assert b"strict-transport-security" in head.lower()
        assert _closed_soon(idle, 15) and 8 < time.monotonic() - t0 < 14
    finally:
        n.stop()


# -- 7. per-RPC trust on the federation port ------------------------------------------------------

# An untrusted session reaches only the expert-serving RPCs, a trusted one every method: the front
# gates them (server.rs), covered by native/dataplane/tests/front.rs
# the_federation_port_takes_sessions_open_ops_and_trusted_keys_only, with the hexastore's Control
# ops: a peer's `delete_rows` only from a trusted session, the others never.


# -- 9. the LAN port: the mesh-key CA alone keeps strangers out ---------------------------------------

async def test_mesh_tls_reaches_no_rpc_without_the_key(tmp_path):
    """A caller without the mesh key cannot get in: the mesh-key CA's mutual TLS is the only gate."""
    import grpc
    from brahma import meshtls
    from brahma.generated import cluster_mesh_pb2 as pb
    from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
    from brahma.rpc import CHANNEL_OPTIONS, TLS_NAME, lan_channel

    class Svc(pb_grpc.ClusterMeshServiceServicer):
        async def Control(self, req, ctx):
            return pb.ControlResponse(ok=True, json='"hello"')
    from frontkit import Front
    key = "Jq3vX9pL2mZk8RtW4nYc7HbE"
    server = await Front(Svc(), str(tmp_path / "front"), cluster_key=key).start()   # the node's front
    addr = server.lan
    try:
        for ch in (lan_channel(addr, "a different mesh key, long enough"),
                   grpc.aio.secure_channel(addr, grpc.ssl_channel_credentials(meshtls.material(key)[0]),
                                           options=CHANNEL_OPTIONS + [("grpc.ssl_target_name_override", TLS_NAME)])):
            with pytest.raises(grpc.aio.AioRpcError):                     # no client certificate from the CA
                await pb_grpc.ClusterMeshServiceStub(ch).Control(pb.ControlRequest(op="state"), timeout=5)
            await ch.close()
        ch = lan_channel(addr, key)
        assert (await pb_grpc.ClusterMeshServiceStub(ch).Control(pb.ControlRequest(op="state"), timeout=5)).ok
        await ch.close()
    finally:
        await server.stop()
