# SPDX-License-Identifier: AGPL-3.0-only
"""Live dashboard (Section 21): tokens/s, latency, per-node load, expert
location map, trunk traffic, INT4 share, plasticity events.

Served by the coordinator on --dashboard-port (default 8077), stdlib only. The port itself belongs to
brahma-expertd (native/dataplane/src/dashfront.rs): it makes every check a request must pass
(same machine, the launch key of auth/local.py, the one-time link, the desktop app's challenge, the
security headers), serves the saved chats and the team page itself, and sends the rest here, to a
server on another loopback port that answers only requests carrying its bridge token. When the node
is served to a team, brahma-expertd also serves the team listener (teamfront.rs): the sign-in gate,
then the same server here, with the signed-in account in the brahma-user header (`signed_in`).
"""
from __future__ import annotations

import asyncio
import hmac
import http.client
import json
import os
import queue
import select
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse

LOOPBACK = ("127.0.0.1", "localhost", "::1")
# The pages are inline HTML+JS; the audio worklet loads from a blob: URL (pages/chat.html). The same
# policy as dashfront.rs CSP, for the listener that does not go through it (phone.py).
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' blob:; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; "
       "font-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def harden(h) -> None:
    """The headers of every response on the team and phone listeners, as dashfront.rs sends them on
    127.0.0.1: no framing (a page on another site could frame /settings and steer one click onto the
    camera toggle), and a CSP that keeps an injected script from sending anything off the machine
    (connect, images, forms stay on this origin). A response that set its own CSP keeps it (the
    sign-in pages' per-page nonce, auth/ui.rs): a second policy would only narrow it."""
    if not any(line.lower().startswith(b"content-security-policy:") for line in getattr(h, "_headers_buffer", ())):
        h.send_header("Content-Security-Policy", getattr(h, "csp", CSP))
    h.send_header("X-Frame-Options", "DENY")
    h.send_header("X-Content-Type-Options", "nosniff")
    h.send_header("Referrer-Policy", "same-origin")
    h.send_header("Cross-Origin-Opener-Policy", "same-origin")


# The account a request on the team listener is for, as brahma-expertd's team front sets it
# (dashfront.rs USER_HEADER: it drops whatever a request itself says there).
MAX_BODY_BYTES = 45 * 2**20          # the largest POST read, as the front's (chatapi/page.rs)
USER_HEADER = "brahma-user"


def signed_in(headers) -> dict | None:
    """The signed-in account {id, name, email, role} a front passed on, or None when there is no
    account (127.0.0.1). A header that is there but not an account the fronts write raises
    ValueError: such a request is refused, never served as the owner. Only call this for a request
    that carried the bridge token."""
    from .chats import ID_RE
    raw = headers.get(USER_HEADER)
    if raw is None:
        return None
    try:
        u = json.loads(raw)
    except ValueError:
        raise ValueError("unreadable account header") from None
    if not (isinstance(u, dict) and isinstance(u.get("id"), str) and ID_RE.fullmatch(u["id"])
            and u.get("role") in ("owner", "member", "service")):
        raise ValueError("not an account")
    return {"id": u["id"], "name": str(u.get("name") or ""), "email": str(u.get("email") or ""), "role": u["role"]}


def same_machine(headers, post: bool, path: str = "") -> bool:
    """The dashboard listens on 127.0.0.1, but a web page on another site can still reach it
    through the user's browser. Every request must name a loopback Host (a DNS-rebinding page's
    Host is its own domain), and a POST, or a GET of an /api/ route (some start processes: a
    connector's server, the senses host), must not come from another origin: a present Origin is
    the dashboard's own, and Sec-Fetch-Site, when the browser sends it, is not cross-site or
    same-site. A plain GET of a page may (a link from elsewhere). Programs without a browser
    (the CLI, tests) send neither header. For 127.0.0.1 the dashboard front (dashfront.rs) makes this
    check; the compatible API's listener (compat/server.py) makes it here."""
    host = headers.get("Host") or ""
    if urlparse("//" + host).hostname not in LOOPBACK:
        return False
    if post or path.startswith("/api/"):
        origin = headers.get("Origin")
        if origin is not None:
            o = urlparse(origin)
            if o.hostname not in LOOPBACK or o.netloc != host:
                return False
        if (headers.get("Sec-Fetch-Site") or "").lower() in ("cross-site", "same-site"):
            return False
        ref = headers.get("Referer")                  # browsers without Sec-Fetch-* still send it
        if ref and urlparse(ref).netloc != host:
            return False
    return True

from . import pages, usage  # noqa: E402
from .nodename import titles  # noqa: E402
from .httpserve import LingeringServer  # noqa: E402


class MemberConsole:
    """What the dashboard needs from a coordinator, on a node that follows another's (--member-ui):
    this node's own chats, and read-only facts about the mesh. Its settings stay with the coordinator."""
    READ_OPS = ("graph_status", "graph_query")
    STATE_S = 4.0                           # nodes report to the coordinator this often (telemetry_interval_s)

    def __init__(self, node):
        self.node, self.mgraph, self.snapshot = node, {}, {}
        self.state_error = None             # why the coordinator's state is missing, for the pages
        self._state_at, self._state_lock = float("-inf"), asyncio.Lock()

    async def refresh(self) -> None:
        """Bring `snapshot` up to date: a coordinator keeps its own, a member asks for it while a page is open."""
        async with self._state_lock:
            if time.monotonic() - self._state_at < self.STATE_S:
                return
            try:
                snap = await self.node.call_coordinator("state", {}, timeout=3.0)
                for n in snap["nodes"]:     # timed from the coordinator, not from this node
                    n.pop("route_rtt_ms", None)
                    n.pop("live_rtt_ms", None)
                self.snapshot, self.state_error = snap, None
            except Exception as e:
                self.snapshot, self.state_error = {}, str(e) or type(e).__name__
            self._state_at = time.monotonic()

    async def handle(self, op: str, payload=None):
        if op not in self.READ_OPS:
            return {"error": "this node is a member: change mesh settings on its coordinator"}
        try:
            return await self.node.call_coordinator(op, payload or {})
        except Exception as e:              # no coordinator found yet, or it refused: the page shows why
            return {"error": f"the mesh's coordinator did not answer: {e}"}


class Dashboard:
    def __init__(self, coordinator, port: int):
        self.coordinator = coordinator
        self.port = port                               # the port wanted; after start(), the one the front got
        self.server: LingeringServer | None = None
        self.local = None                              # this launch's key (auth/local.py), from the front in start()
        self.front = None                              # the brahma-expertd serving the port (expertd.py)
        self._own_front = False                        # started here (no node front): stop() ends it
        self._unhook = lambda: None
        self.publish = lambda ev: None                 # the live view's feed, once started

    async def _front_for(self, node):
        """The node's own brahma-expertd, or, for a coordinator without one (tests, stand-ins), one
        started for the dashboard alone."""
        from . import controlclient, expertd
        srv = getattr(node, "expertd", None)
        if isinstance(srv, expertd.ExpertServer):
            return srv, False
        binary = controlclient.find_binary()
        if binary is None:
            raise RuntimeError("no brahma-expertd binary (cargo build --release -p brahma-dataplane in native/, "
                               "or set BRAHMA_EXPERTD)")
        return await expertd.ExpertServer.bare(binary), True

    async def start(self) -> None:
        coord = self.coordinator
        loop = asyncio.get_running_loop()
        from .auth import local as local_auth
        from .rpc import BRIDGE_HEADER
        from . import chats
        from .netmap.nearby import RoundTrips
        trips = RoundTrips(coord.node) if getattr(coord, "node", None) is not None else None
        dash = self
        subs: dict[int, tuple[queue.Queue, int]] = {}         # live activity listeners: id -> (queue, lens)
        streams = [0]                                         # state streams opened
        watchers: dict[int, queue.Queue] = {}                 # pages that only hear "changed" (pages/applive.js)
        sub_lock = threading.Lock()

        def publish(ev: dict) -> None:
            with sub_lock:
                for qq, _ in subs.values():
                    try:
                        qq.put_nowait(ev)
                    except queue.Full:
                        pass

        dash.publish = publish                                # the Rust chat's events (node: front_activity)

        def tell_listening() -> None:
            """The front sends the Rust chat's events only while anyone listens here."""
            with sub_lock:
                lens = max((lz for _, lz in subs.values()), default=None) if subs else None
            if dash.front is not None:
                asyncio.run_coroutine_threadsafe(dash.front.dashboard_listening(lens), loop)

        def changed() -> None:
            publish({"type": "changed"})
            with sub_lock:
                for qq in watchers.values():
                    if qq.empty():                            # one waiting says it all
                        qq.put_nowait({"type": "changed"})
        node = getattr(coord, "node", None)
        if node is not None:
            node.on_changed = (*getattr(node, "on_changed", ()), changed)
            self._unhook = lambda: setattr(node, "on_changed", tuple(f for f in node.on_changed if f is not changed))

        class H(BaseHTTPRequestHandler):
            on_phone = False                           # the phone listener's subclass (phone.py)

            def log_message(self, *a):
                pass

            def _send(self, body: bytes, ctype: str):
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _coord(self, op, payload=None):
                fut = asyncio.run_coroutine_threadsafe(coord.handle(op, payload or {}), loop)
                return fut.result(timeout=15)

            def _err(self, code: int, msg: str):
                body = json.dumps({"error": msg}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json_obj(self, n: int):
                """The request's n body bytes as a JSON object, or None after answering 400."""
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    body = None
                if not isinstance(body, dict):
                    self._err(400, "Body must be a JSON object.")
                    return None
                return body

            auth_user = None                           # the team listener's signed-in account (signed_in)

            def handle_one_request(self):
                self.auth_user = None
                try:
                    super().handle_one_request()
                finally:
                    chats.set_scope(None)

            def _gate(self, post: bool) -> bool:
                """Only brahma-expertd's fronts reach this server: every request must carry their
                bridge token. On 127.0.0.1 the dashboard front (dashfront.rs) already let the
                request in (same machine, the launch key) and answers the team page itself. On the
                team listener (teamfront.rs) the sign-in gate let it in, and the front says for
                which account (signed_in): a member is kept to the chat by `_member`, and each
                account has its own saved chats. The phone listener overrides this (phone.py)."""
                token = dash.front.token if dash.front is not None else None
                given = self.headers.get(BRIDGE_HEADER) or ""
                if not token or not hmac.compare_digest(given.encode(), token.encode()):
                    self.close_connection = True
                    self._err(403, "only the node's dashboard front may call this")
                    return False
                try:
                    self.auth_user = signed_in(self.headers)
                except ValueError:
                    self.close_connection = True
                    self._err(403, "the front sent no valid account")
                    return False
                if self.auth_user is not None:
                    chats.set_scope(self.auth_user["id"])    # each account has its own saved chats
                return True

            def _member(self) -> bool:
                return bool(self.auth_user) and self.auth_user.get("role") != "owner"

            def _page_facts(self) -> None:
                """GET /api/pagefacts?path=P: what the front (dashfront.rs) needs to serve page P
                (pages.py answer: the activation gate's redirect, or the page's facts, for the
                account the team listener names). The fronts alone ask, with their bridge token,
                which the phone listener never carries; the page view counts here, since the page
                itself never reaches this server."""
                from urllib.parse import parse_qs, urlparse
                token = dash.front.token if dash.front is not None else None
                given = self.headers.get(BRIDGE_HEADER) or ""
                if not token or not hmac.compare_digest(given.encode(), token.encode()):
                    self._err(404, "not found")
                    return
                path = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
                if not path.startswith("/"):
                    self._err(400, "path must be a page's path")
                    return
                usage.bump(usage.for_request("GET", path))
                res = pages.answer(path, coord.node, self.auth_user)
                body = json.dumps(res).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if not self._gate(post=True):
                    return
                usage.bump(usage.for_request("POST", self.path))
                from . import effort                   # the chat's Effort menu (effort.py)
                try:                                   # every POST route reads its body by this length
                    n = int(self.headers.get("Content-Length", 0) or 0)
                except ValueError:
                    n = -1
                if n < 0:                              # rfile.read(-1) would read to EOF, past every cap
                    self.close_connection = True
                    self._err(400, "Content-Length must be a non-negative number.")
                    return
                if n > MAX_BODY_BYTES:
                    self.close_connection = True
                    self._err(413, f"Request is over {MAX_BODY_BYTES >> 20} MB.")
                    return
                from . import phone                          # Use on your phone (the owner's routes)
                if phone.route(self, "post"):
                    return
                from .mybrahma import web as mb_web          # activation, pairing, unpair and evict
                if mb_web.route(self, "post", coord.node):
                    return
                from . import lanweb                          # join requests of the automatic LAN mesh
                if lanweb.route(self, "post", coord.node):
                    return
                from . import appsweb                         # Use Brahma in other apps
                if appsweb.route(self, "post", coord.node, loop):
                    return
                from . import updateweb                       # Settings > Updates
                if updateweb.route(self, "post", coord.node, loop):
                    return
                from . import knowledgeweb                    # What Brahma learns from your chats
                if knowledgeweb.route(self, "post", coord.node, loop):
                    return
                from . import importweb                       # Bring your chats (Claude, ChatGPT)
                if importweb.route(self, "post", coord.node):
                    return
                from .devices import web as devices_web      # phones and tablets: pair with a QR code
                if devices_web.route(self, "post", coord.node, loop):
                    return
                if _chat_ui_route(self, "post", coord, loop):    # chats pane, model picker
                    return
                if _capability_route(self, "post", dash.port):       # capabilities: settings, and their own routes
                    return
                path = self.path.split("?", 1)[0]
                if self.on_phone and path in ("/api/chat", "/api/attach/preview", "/api/read_ahead", *phone.API_POST):
                    self._front("POST", path, n)       # the front answers these (dashfront.rs)
                    return
                if path == "/api/read_ahead":
                    _read_ahead(self, coord, loop, effort)
                    return
                if self.path.split("?", 1)[0] == "/api/generate":   # the same, for pictures, video and sound
                    self._front("POST", "/api/generate", n, timeout=GENERATE_WAIT_S)
                    return
                self.send_error(404)

            def _front(self, method: str, path: str, n: int = 0, timeout: float = 600) -> None:
                """A paired phone's request, answered by the front as the owner's (the phone is the
                owner's own): it goes to the 127.0.0.1 dashboard with this launch's key, and the reply
                (a chat's events) comes back as it is written."""
                body = self.rfile.read(n) if n else None
                from . import phone
                if path in phone.LOOK_UP:
                    body = phone.look_up(path, body)
                    if body is None:
                        self._err(403, "A phone can look things up. Other tools are on the computer.")
                        return
                c = http.client.HTTPConnection("127.0.0.1", dash.port, timeout=timeout)
                try:
                    c.request(method, path, body, {
                        "Host": f"127.0.0.1:{dash.port}",
                        "Content-Type": self.headers.get("Content-Type", "application/json"),
                        "Origin": f"http://127.0.0.1:{dash.port}", "X-Brahma": "1",
                        local_auth.HEADER: dash.local.secret})
                    ready = select.select([c.sock, self.connection], [], [], timeout)[0]
                    if c.sock not in ready and not (ready and phone.still_there(self.connection)):
                        return                         # the phone gone before the answer: the front stops too
                    r = c.getresponse()
                    self.send_response(r.status)
                    for k in ("Content-Type", "Cache-Control"):
                        if r.getheader(k):
                            self.send_header(k, r.getheader(k))
                    self.end_headers()
                    while chunk := r.read1(16384):
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except OSError:                        # the phone gone, or the front
                    pass
                finally:
                    c.close()

            def do_GET(self):
                if not self._gate(post=False):
                    return
                usage.bump(usage.for_request("GET", self.path))
                if (self.path.split("?", 1)[0] in ("/api/plugins", "/api/generate")
                        or self.path.startswith("/api/connectors/")
                        or self.on_phone and self.path.startswith(("/api/agent/", "/api/senses/"))):
                    self._front("GET", self.path)            # here only from the phone listener too
                    return
                from . import phone                          # Use on your phone (the owner's routes)
                if phone.route(self, "get"):
                    return
                if self.path.split("?", 1)[0] == "/api/pagefacts":  # the front's question (pages.py)
                    self._page_facts()
                    return
                if pages.serve(self, coord.node):            # the pages, on the phone listener
                    return
                from .mybrahma import web as mb_web          # this device's activation and devices
                if mb_web.route(self, "get", coord.node):
                    return
                from . import lanweb                          # the automatic LAN mesh's status and requests
                if lanweb.route(self, "get", coord.node):
                    return
                from . import appsweb                         # Use Brahma in other apps
                if appsweb.route(self, "get", coord.node, loop):
                    return
                from . import updateweb                       # Settings > Updates
                if updateweb.route(self, "get", coord.node, loop):
                    return
                from . import knowledgeweb                    # What Brahma learns from your chats
                if knowledgeweb.route(self, "get", coord.node, loop):
                    return
                from . import importweb                       # Bring your chats (Claude, ChatGPT)
                if importweb.route(self, "get", coord.node):
                    return
                from .devices import web as devices_web      # phones and tablets: pair with a QR code
                if devices_web.route(self, "get", coord.node, loop):
                    return
                if _chat_ui_route(self, "get", coord, loop):     # chats pane, model picker
                    return
                if _capability_route(self, "get", dash.port):        # capabilities: settings, and their own routes
                    return
                if self.path.startswith("/api/graph"):
                    from urllib.parse import parse_qs, urlparse
                    q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                    if "status" in q:
                        res = self._coord("graph_status")
                    elif "prove_i" in q:
                        res = self._coord("graph_query", {"prove": [q["prove_i"], q.get("prove_c", "")]})
                    else:
                        try:
                            res = self._coord("graph_query", q)
                        except ValueError as e:
                            res = {"error": str(e)}
                    self._send(json.dumps(res, default=str).encode(), "application/json")
                    return
                if self.path.startswith("/api/activity"):
                    from urllib.parse import parse_qs, urlparse
                    qs = parse_qs(urlparse(self.path).query)
                    try:
                        lens = int(qs.get("lens", ["0"])[0] or 0)
                    except ValueError:
                        self._err(400, "lens must be a number.")
                        return
                    mine: queue.Queue = queue.Queue(maxsize=2000)
                    # only=state is not a listener: an open dashboard must not turn the chat's probe on
                    state_only = qs.get("only") == ["state"]
                    with sub_lock:
                        sid = streams[0] = streams[0] + 1
                        if state_only:
                            watchers[sid] = mine
                        else:
                            subs[sid] = (mine, lens)
                    if not state_only:
                        tell_listening()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        self.wfile.write(b": connected\n\n")
                        self.wfile.flush()
                        while True:
                            try:
                                ev = mine.get(timeout=15)
                                self.wfile.write(f"data: {json.dumps(ev, default=str)}\n\n".encode())
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    finally:
                        with sub_lock:
                            subs.pop(sid, None)
                            watchers.pop(sid, None)
                        if not state_only:
                            tell_listening()
                    return
                if self.path.split("?", 1)[0] == "/source":      # the source offer (legal.py): commit and license
                    from . import legal
                    self._send(json.dumps(legal.source_info()).encode(), "application/json")
                    return
                if self.path.startswith("/api/operator"):          # receipts.py: work record, accounting only
                    fut = asyncio.run_coroutine_threadsafe(coord.node.receipts_operator(), loop)
                    self._send(json.dumps(fut.result(timeout=15), default=str).encode(), "application/json")
                    return
                if self.path.startswith("/api/netmap"):           # netmap/: the /network globe's data
                    from . import lanweb, netmap
                    from .netmap import nearby
                    lan = lanweb.status(coord.node) if lanweb._owner(self) else None     # blocks: not on the loop

                    async def _netmap():
                        pool = await coord.node.op_public_peers({}) if coord.node.public else None
                        ms, _ = await asyncio.gather(trips.read(), _refresh(coord))
                        m = netmap.build(coord.node, getattr(coord, "snapshot", {}), pool, ms)
                        m["state_error"] = getattr(coord, "state_error", None)
                        if lan is not None:
                            m["absent"] = nearby.absent(coord.node.members, (m.get("mybrahma") or {}).get("devices") or [], lan)
                        return m
                    fut = asyncio.run_coroutine_threadsafe(_netmap(), loop)
                    self._send(json.dumps(fut.result(timeout=10), default=str).encode(), "application/json")
                    return
                if self.path == "/api/linked":                    # the chat tray's linked-devices icon
                    self._send(json.dumps({"linked": _linked_now(coord.node)}).encode(), "application/json")
                    return
                if self.path == "/api/machine":                   # Brahma Code's power board (code/tui/power.rs)
                    self._send(json.dumps(_machine(coord.node)).encode(), "application/json")
                    return
                if self.path.startswith("/api/info"):
                    spec = coord.node.spec
                    info = {"model": spec.name, "nodes": len(coord.node.members), "board": coord.node.cfg.board,
                            "token_node": coord.node.node_id, "names": titles(coord.node),
                            "hosts": getattr(coord, "snapshot", {}).get("experts", {})}
                    a = spec.arch
                    info["arch"] = {"layers": a.layers, "experts": a.experts, "top_k": a.top_k, "shared": a.shared,
                                    "router": a.router, "heads": a.heads, "kv_heads": a.kv_heads,
                                    "hidden": a.hidden, "name": a.name}
                    eng = getattr(coord.node, "engine", None)
                    fwd = getattr(eng, "fwd", None)
                    if fwd is not None:
                        info["arch"]["groups"] = [
                            -(-(d.get("shared") or d.get("mlp"))["up"].shape[0] // 128)
                            if (d.get("shared") or d.get("mlp")) else 0 for d in fwd.d["layers"]]
                    info["graph_model"] = coord.mgraph.get("model")
                    # the chat's model picker (models_api.py)
                    info["model_id"] = os.path.basename(spec.source_dir.rstrip("/"))
                    info["loaded"] = fwd is not None if hasattr(eng, "fwd") else True
                    info.update(coord.node.version_info())          # software, protocol, refused_peers
                    # the chat shows its Layers switch only where layer mode can change the answer
                    info["layers"] = not self._member() and _layers_useful(coord.node)
                    self._send(json.dumps(info).encode(), "application/json")
                    return
                if self.path.startswith("/api/state"):
                    asyncio.run_coroutine_threadsafe(_refresh(coord), loop).result(timeout=10)
                    self._send(json.dumps({**getattr(coord, "snapshot", {}), "names": titles(coord.node)}).encode(),
                               "application/json")
                    return
                self._err(404, "not found")

        wanted = self.port
        inherited = local_auth.inherited()             # the key of the process this one replaced, if any
        try:                                           # only the front reaches it: loopback, any port
            server = LingeringServer(("127.0.0.1", 0), H)
        except OSError as e:
            print(f"the chat and dashboard did not start: {e}", flush=True)
            return
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.server = server
        home = os.path.dirname(local_auth.run_dir())   # BRAHMA_HOME: run/dashboard-<port>.json, the chats
        try:
            node = getattr(coord, "node", None)
            self.front, self._own_front = await self._front_for(node)
            r = await self.front.serve_dashboard(f"127.0.0.1:{server.server_address[1]}", wanted, home, inherited,
                                                 members_mesh=node is not None and _members_mesh(node))
        except Exception as e:
            print(f"the chat and dashboard did not start: {e}", flush=True)
            await self.stop()
            return
        self.front.on_dashboard = self._moved
        self.port = r["port"]
        self.local = local_auth.LocalKey(self.port, r["secret"])
        self._write_port()
        moved = f" (port {wanted} is in use by another program)" if self.port != wanted else ""
        print(f"chat: http://127.0.0.1:{self.port}/chat{moved}", flush=True)
        from .startup_sound import play_startup_sound
        play_startup_sound()                           # once per process, terminal runs only
        if os.environ.get("BRAHMA_RUN") and sys.stdout.isatty():    # `brahma run` in a terminal
            print(f"Open the chat (one-time link, this machine only): "
                  f"{local_auth.open_url(self.port, self.local.secret, 'chat', local_auth.RUN_CODE_TTL_S)}",
                  flush=True)
        from . import phone                            # paired phones reach the chat over the LAN
        phone.get().setup(H, getattr(getattr(self.coordinator, "node", None), "cfg", None))
        try:                                           # serving the node to a team (docs/sign-in.md)
            r = await self.front.serve_team(home)
            if r.get("serving"):
                print(f"serving the chat to a team at {r.get('url')} (sign-in required)", flush=True)
        except Exception as e:                         # a bad remote setup must not take the node down
            print(f"the team listener did not start: {e}", flush=True)

    def _write_port(self) -> None:
        node = getattr(self.coordinator, "node", None)
        if isinstance(getattr(node, "dir", None), str):  # brahma status / open / the launchers read it
            from . import ports
            ports.write(node.dir, dashboard=self.port)

    def _moved(self, port: int) -> None:
        """A restarted brahma-expertd could not take the port back and serves another one."""
        from .auth import local as local_auth
        print(f"the dashboard moved to port {port}: http://127.0.0.1:{port}/chat", flush=True)
        self.port = port
        self.local = local_auth.LocalKey(port, self.local.secret)
        self._write_port()

    async def stop(self) -> None:
        self._unhook()
        front, self.front = self.front, None
        if front is not None:
            from . import models_api
            if models_api.restart_pending() and self.local is not None:
                self.local.hand_over()                 # the next process keeps this key: open pages keep working
            else:
                try:                                   # the port closes and the key file is withdrawn
                    await front.stop_dashboard()
                except Exception as e:
                    print(f"the dashboard port did not close cleanly: {e}", flush=True)
            front.on_dashboard = None
            if self._own_front:
                await front.stop()
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
        from . import phone
        phone.get().stop()


# -- read-ahead (hfengine.read_ahead): the chat's draft prefilled while it is written --------------

READ_AHEAD_SKIP_KEYS = ("connectors", "eyes", "ambient", "voice_input", "continue")


def _read_ahead(h, coord, loop, effort) -> None:
    """POST /api/read_ahead: the composer's draft, in /api/chat's body shape (messages ending with
    the draft as the latest user message, effort, privacy_mode). The front has read its attached
    files into that message, exactly as /api/chat does, so the sent message starts with the same
    tokens; `attached` names them [{name, mime}] (chatapi/page.rs `draft`). The effort instruction is left out: it goes after the question.
    Context fetched at send time (connectors, the camera, the room, voice) is not read ahead.
    Answers at once; the prefill runs in the background on the event loop."""
    try:
        body = json.loads(h.rfile.read(int(h.headers.get("Content-Length", 0))) or b"{}")
    except ValueError:
        h._err(400, "Body must be JSON.")
        return
    node = coord.node
    eng = getattr(node, "engine", None)
    if not hasattr(eng, "read_ahead"):
        _json_reply(h, 200, {"status": "skipped", "reason": "unsupported"})
        return
    if any(body.get(k) for k in READ_AHEAD_SKIP_KEYS):
        _json_reply(h, 200, {"status": "skipped", "reason": "context"})
        return
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) for m in msgs):
        h._err(400, "messages: a non-empty list of messages")
        return
    try:
        effort.resolve(body)
    except ValueError as e:
        h._err(400, str(e))
        return
    files = [(str(f.get("name")), b"", f.get("mime")) for f in body.get("attached") or []]
    cache_scope = str((h.auth_user or {}).get("id") or "owner")     # as /api/chat: K/V per account
    try:                     # multimodel.py: the model the draft will go to, picked before it is sent
        model, pick = _chat_model(node, body, files, cache_scope, "read_ahead")
    except KeyError as e:
        h._err(400, str(e).strip("'\""))
        return
    if model:
        eng = node.engine_for(model)

    async def run():
        m = msgs
        from . import _native
        from .privatefile import brahma_home
        modes = _native.plugin_modes(brahma_home(), "chat")   # in front, as /api/chat puts them
        if modes:                                  # (a /command's text goes with the sent message only)
            m = _with_system(m, "\n\n".join(modes))
        r = await eng.read_ahead(m, privacy_mode=body.get("privacy_mode"), cache_scope=cache_scope)
        if model:
            r = {**r, "model": model, **({"model_reason": pick.reason} if pick is not None else {})}
        return r
    try:
        r = asyncio.run_coroutine_threadsafe(run(), loop).result(timeout=60)
    except ValueError as e:                    # an unknown privacy mode
        h._err(400, str(e))
        return
    except Exception as e:                     # best effort: the chat itself still works
        _json_reply(h, 200, {"status": "skipped", "reason": "error", "error": f"{type(e).__name__}: {e}"})
        return
    _json_reply(h, 200, r)


LAYERS_FILE = "layers.json"                    # BRAHMA_HOME/layers.json, the front's layer config


def _members_mesh(node) -> bool:
    """Whether the owner lets member accounts run chats in mesh privacy mode (config.json
    "members_mesh": true). Off by default: a member's prompt then never reaches outside operators."""
    try:
        return bool(node.cfg.identity_home) and node._config().get("members_mesh") is True
    except Exception:
        return False


async def _refresh(coord) -> None:
    if hasattr(coord, "refresh"):                      # a MemberConsole; a coordinator's control loop does it
        await coord.refresh()


def _linked_now(node) -> int:
    """How many other devices are connected to this one now: the nodes of its own mesh (not the public
    pool's) and the phones and tablets attached to it."""
    nodes = sum(nid != node.node_id and not (m or {}).get("public") for nid, m in list(node.members.items()))
    return nodes + len(getattr(getattr(node, "devices", None), "sessions", None) or ())


def _machine(node) -> dict:
    """What this machine is, with the figures Mybrahma scores it by (mybrahma/profile.py): the node's
    own profile and, on a machine that is activated, its last speed test. `pid` is this process, the
    one that starts the node's others."""
    from .mybrahma import profile
    p, mb = node.profile, getattr(node, "mybrahma", None)
    speed = (mb.store.state().get("speed") if mb else None) or {}
    return {"pid": os.getpid(), "threads": p["cpu_threads"],
            **profile.clean({**p, **profile.accelerator(p["hw"], p["ram_gb"]), **speed})}


def _layers_useful(node) -> bool:
    """Whether layer mode (chat/layers.rs `useful`) has more than the primary model to work with
    here: a layers.json with more than one layer or, without one, the reasoner with facts it reads
    (imported ones, scope ""; those from chats are under who asked). A broken layers.json is not
    useful: layer mode fails on it too."""
    from .knowledge import DB_NAME, has_facts
    from .privatefile import brahma_home
    path = os.path.join(brahma_home(), LAYERS_FILE)
    if not os.path.exists(path):
        return (getattr(getattr(node, "cfg", None), "knowledge", "off") == "on"
                and has_facts(os.path.join(node.dir, DB_NAME), ""))
    try:
        with open(path, encoding="utf-8") as f:
            layers = json.load(f)["layers"]
        return isinstance(layers, list) and len(layers) > 1 and all(
            isinstance(x, dict) and x.get("name") and x.get("kind") in ("model", "reasoner", "mesh") for x in layers)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _with_system(messages: list, system: str) -> list:
    """The conversation with `system` in front (merged into a system message already there)."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system":
        msgs[0]["content"] = system + "\n\n" + str(msgs[0].get("content", ""))
        return msgs
    return [{"role": "system", "content": system}] + msgs


def _chat_model(node, body: dict, files, cache_scope: str, phase: str):
    """(model slug or None, orchestrator.Pick or None) for a chat or a draft. None: the node hosts
    one model, and nothing changes. A body that names a model gets it (KeyError
    for one this node does not host); otherwise the orchestrator picks from the prompt."""
    models = getattr(node, "models", None)
    named = body.get("model")
    if models is None or len(models) <= 1:
        if named not in (None, "") and models is not None:
            models.resolve(named)               # KeyError: a model this node does not host
        return None, None
    if named not in (None, ""):
        return models.resolve(named), None
    orch = getattr(node, "orchestrator", None)
    if orch is None:
        return models.primary, None
    p = orch.pick(body.get("messages") or [], files or [], phase=phase, scope=cache_scope)
    return p.model, p


GENERATE_WAIT_S = 7300                         # a phone's picture or video: past the longest generate_timeout_s
MAX_CONNECTOR_SELECTIONS = 8



def _json_reply(h, status: int, res) -> None:
    body = json.dumps(res, default=str).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Cache-Control", "no-store")
    h.send_header("Content-Length", str(len(body)))
    h.end_headers()
    h.wfile.write(body)


def _chat_ui_route(h, method: str, coord, loop) -> bool:
    from urllib.parse import urlparse
    path = urlparse(h.path).path
    if not (path.startswith("/api/chats") or path.startswith("/api/models") or path == "/api/link/fit"):
        return False
    from . import chats, models_api
    body = None
    if method == "post":
        if "json" not in (h.headers.get("Content-Type") or ""):
            _json_reply(h, 415, {"error": "send application/json"})
            return True
        n = int(h.headers.get("Content-Length", 0) or 0)
        if n > chats.MAX_CHAT_BYTES + 65536:
            h.close_connection = True
            _json_reply(h, 413, {"error": "request too large"})
            return True
        try:
            body = json.loads(h.rfile.read(n) or b"{}")
        except ValueError:
            _json_reply(h, 400, {"error": "the body is not JSON"})
            return True
    try:
        if path == "/api/models" and method == "get":
            _json_reply(h, 200, models_api.listing(coord.node))
        elif path == "/api/models/switch" and method == "post":
            status, res = models_api.switch(coord.node, (body or {}).get("id"))
            _json_reply(h, status, res)
            if res.get("restarting"):
                models_api.stop_for_restart()
        elif path == "/api/link/fit" and method == "post":
            status, res = models_api.link_fit(coord.node, body)
            _json_reply(h, status, res)
        elif path == "/api/models/add" and method == "post":
            status, res = models_api.add((body or {}).get("key"), coord.node)
            _json_reply(h, status, res)
        elif path == "/api/models/variant" and method == "post":
            status, res = models_api.variant(coord.node, body)
            eng = getattr(coord.node, "engine", None)
            if status == 200 and getattr(eng, "loaded", False):        # else named to the front when it loads
                asyncio.run_coroutine_threadsafe(eng._open_in_front(), loop).result(timeout=600)
            _json_reply(h, status, res)
        elif path == "/api/models/warm" and method == "post":
            eng = getattr(coord.node, "engine", None)
            t0 = time.perf_counter()
            if hasattr(eng, "load"):
                asyncio.run_coroutine_threadsafe(eng.load(), loop).result(timeout=600)
            _json_reply(h, 200, {"ok": True, "loaded": True, "ms": round((time.perf_counter() - t0) * 1e3)})
        elif path == "/api/chats" and method == "get":
            _json_reply(h, 200, chats.summary())
        elif path.startswith("/api/chats/") and method == "get":
            _json_reply(h, 200, chats.get(path.rsplit("/", 1)[1]))
        elif path == "/api/chats" and method == "post":
            _json_reply(h, 200, chats.apply(body))
        else:
            _json_reply(h, 404, {"error": "not found"})
    except chats.ChatError as e:
        _json_reply(h, e.status, {"error": str(e)})
    return True


# -- capabilities (brahma/capabilities, docs/capabilities.md) ---------------------------------
# Every route a capability owns is refused here while it (or its part) is off, before any of its
# code runs; the settings page and /api/capabilities turn capabilities on and off.

def _capability_route(h, method: str, port: int) -> bool:
    from urllib.parse import urlparse
    from . import capabilities
    path = urlparse(h.path).path
    if path == "/api/capabilities":
        try:
            if method == "post":
                if "json" not in (h.headers.get("Content-Type") or ""):
                    h._err(415, "send application/json")
                    return True
                n = int(h.headers.get("Content-Length", 0) or 0)
                if n > 4096:
                    h.close_connection = True
                body = json.loads(h.rfile.read(n) or b"{}") if n <= 4096 else None
                if not isinstance(body, dict) or not isinstance(body.get("ref"), str) \
                        or not isinstance(body.get("enabled"), bool):
                    h._err(400, 'send {"ref": "perception" or "perception.vision", "enabled": true|false}')
                    return True
                capabilities.set_enabled(body["ref"], body["enabled"])
            h._send(json.dumps({"capabilities": capabilities.state(),
                                "settings": capabilities.settings_path()}).encode(), "application/json")
        except KeyError as e:
            h._err(404, str(e).strip("'\""))
        except ValueError as e:
            h._err(409, str(e))
        return True
    ref = capabilities.route_owner(path)
    if ref is not None and not capabilities.enabled(ref):
        h.close_connection = True
        body = json.dumps({"error": "capability_off", "capability": ref,
                           "message": capabilities.off_message(ref)}).encode()
        h.send_response(403)
        h.send_header("Content-Type", "application/json")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)
        return True
    return capabilities.serve_http(h, method, port)
