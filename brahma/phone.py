# SPDX-License-Identifier: AGPL-3.0-only
"""The owner's phone or tablet uses this node's chat over the home network, with no app to install.

Settings > Use on your phone shows a QR code holding http://<this machine's LAN address>:<port>/phone?code=...
The phone's camera opens it in the browser. The code is good once, for ten minutes; redeeming it gives
that browser a cookie for this node, and the phone is listed in Settings until the owner removes it.

The phone listener is a second HTTP server running the dashboard's own handler behind this gate:
  - only clients on the local network (private, link-local or unique-local addresses) are answered;
  - only the chat is served: /chat and the routes it calls. Settings, connectors' and plugins' setup,
    the mesh and the account stay on the computer, behind its launch key (auth/local.py);
  - a POST, or a GET of an /api/ route, must come from the phone page itself (Origin, Sec-Fetch-Site,
    Referer), as on the 127.0.0.1 dashboard.

It starts the first time the owner asks for a code, and at every launch after that while any phone is
paired. Removing the last phone stops it.

Plain HTTP: someone on the same Wi-Fi who can watch its traffic can read the chat and copy a phone's
cookie. Phone browsers also keep the microphone and camera from plain-http pages, so voice on the phone
waits for the node's own HTTPS name (docs/node-https.md).
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlparse

from .privatefile import brahma_home, write_private


# The phone listener faces the LAN: at most MAX_CONNECTIONS are served at once (MAX_PER_IP from one
# address). Past the cap a connection is closed at once instead of getting a thread.
MAX_CONNECTIONS = 256
MAX_PER_IP = 32


class CappedServer(ThreadingHTTPServer):
    """ThreadingHTTPServer with a cap on concurrent connections, overall and per client address."""

    daemon_threads = True

    def __init__(self, addr, handler, *, max_connections: int | None = None, max_per_ip: int | None = 0):
        super().__init__(addr, handler)
        self.max_connections = max_connections or MAX_CONNECTIONS
        self.max_per_ip = MAX_PER_IP if max_per_ip == 0 else max_per_ip      # None: no per-address cap
        self.active: dict[str, int] = {}
        self.refused = 0
        self._count_lock = threading.Lock()

    def _admit(self, ip: str) -> bool:
        with self._count_lock:
            if sum(self.active.values()) >= self.max_connections or (
                    self.max_per_ip and self.active.get(ip, 0) >= self.max_per_ip):
                self.refused += 1
                return False
            self.active[ip] = self.active.get(ip, 0) + 1
            return True

    def _release(self, ip: str) -> None:
        with self._count_lock:
            n = self.active.get(ip, 0) - 1
            if n > 0:
                self.active[ip] = n
            else:
                self.active.pop(ip, None)

    def process_request(self, request, client_address):
        ip = client_address[0]
        if not self._admit(ip):
            self.shutdown_request(request)             # no thread: just close
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._release(ip)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release(client_address[0])

    def handle_error(self, request, client_address):
        import sys
        if isinstance(sys.exc_info()[1], (OSError, TimeoutError)):   # resets, stalls
            return
        super().handle_error(request, client_address)

PORT = 47190                       # the phone listener (the devices port is 47180)
CODE_TTL_S = 600
COOKIE = "brahma_phone"
COOKIE_DAYS = 400                  # the most a browser keeps a cookie; removing the phone ends it sooner
MAX_PHONES = 16

PAGES = ("/chat",)
API_ANY = ("/api/info", "/api/chat", "/api/chats", "/api/generate", "/api/read_ahead", "/api/models",
           "/api/attach/preview", "/api/senses", "/api/activity",
           "/api/link/fit")
API_GET = ("/api/plugins", "/api/connectors/installed", "/api/connectors/resources", "/api/connectors/tools")


def lan_ip() -> str:
    """This machine's address on the network its default route uses (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def local_network(ip: str) -> bool:
    """A client on this network: private, link-local or unique-local (and loopback, for this machine)."""
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a.is_private or a.is_link_local or a.is_loopback


def allowed(method: str, path: str) -> bool:
    """The chat and the routes its page calls; nothing else."""
    p = urlparse(path).path
    if method == "get" and (p in PAGES or any(p.startswith(x + "/") for x in PAGES)):
        return True
    if any(p == x or p.startswith(x + "/") for x in API_ANY):
        return True
    return method == "get" and any(p == x or p.startswith(x + "/") for x in API_GET)


def device_name(user_agent: str) -> str:
    ua = user_agent or ""
    for needle, name in (("iPad", "iPad"), ("iPhone", "iPhone"), ("Android", "Android phone"),
                         ("Macintosh", "Mac"), ("Windows", "Windows PC"), ("Linux", "Linux computer")):
        if needle in ua:
            return name
    return "Phone"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Phones:
    """The paired phones (BRAHMA_HOME/phones.json, 0600), the one-time codes, and the listener."""

    def __init__(self, home: str | None = None, port: int | None = None):
        self.home = home or brahma_home()
        self.path = os.path.join(self.home, "phones.json")
        self.port = PORT if port is None else int(port)
        self.base = None                            # the dashboard's handler class
        self.server = None
        self._lock = threading.Lock()
        self._used: dict[str, float] = {}          # code nonce -> expiry, for codes already redeemed
        d = self._load()
        self.secret = d.get("secret") or secrets.token_urlsafe(32)
        self.phones: list[dict] = [p for p in d.get("phones") or [] if isinstance(p, dict) and p.get("token_hash")]

    # -- storage ---------------------------------------------------------------------------------
    def _load(self) -> dict:
        try:
            with open(self.path) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        write_private(self.path, json.dumps({"secret": self.secret, "phones": self.phones}, indent=2))

    def listed(self) -> list[dict]:
        with self._lock:
            return [{k: p.get(k) for k in ("id", "name", "added", "last_seen")} for p in self.phones]

    def remove(self, pid: str) -> bool:
        with self._lock:
            n = len(self.phones)
            self.phones = [p for p in self.phones if p.get("id") != pid]
            gone = len(self.phones) != n
            if gone:
                self._save()
            empty = not self.phones
        if gone and empty:
            self.stop()
        return gone

    # -- codes and cookies -----------------------------------------------------------------------
    def mint_code(self, now: float | None = None) -> tuple[str, int]:
        exp = int((time.time() if now is None else now) + CODE_TTL_S)
        nonce = secrets.token_hex(8)
        mac = hmac.new(self.secret.encode(), f"phone|{exp}|{nonce}".encode(), hashlib.sha256).hexdigest()[:32]
        return f"{exp}.{nonce}.{mac}", exp

    def redeem(self, code: str | None, user_agent: str = "", now: float | None = None) -> str | None:
        """A new phone's cookie value for a good, unused code; None otherwise."""
        now = time.time() if now is None else now
        try:
            exp_s, nonce, mac = str(code or "").split(".")
            exp = int(exp_s)
        except ValueError:
            return None
        want = hmac.new(self.secret.encode(), f"phone|{exp}|{nonce}".encode(), hashlib.sha256).hexdigest()[:32]
        if not hmac.compare_digest(mac.encode(), want.encode()) or now > exp or exp > now + CODE_TTL_S + 5:
            return None
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._used = {k: v for k, v in self._used.items() if v >= now}
            if nonce in self._used or len(self.phones) >= MAX_PHONES:
                return None
            self._used[nonce] = exp
            t = int(now)
            self.phones.append({"id": secrets.token_hex(4), "name": device_name(user_agent), "added": t,
                                "last_seen": t, "token_hash": _hash(token)})
            self._save()
        return token

    def phone_for(self, cookie_header: str | None) -> dict | None:
        token = None
        for part in (cookie_header or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == COOKIE:
                token = v
        if not token:
            return None
        h = _hash(token)
        with self._lock:
            for p in self.phones:
                if hmac.compare_digest(p["token_hash"], h):
                    if time.time() - p.get("last_seen", 0) > 3600:    # coarse, so a chat writes no file per request
                        p["last_seen"] = int(time.time())
                        try:
                            self._save()
                        except OSError:
                            pass
                    return p
        return None

    def set_cookie(self, token: str) -> str:
        return f"{COOKIE}={token}; Path=/; Max-Age={COOKIE_DAYS * 86400}; HttpOnly; SameSite=Strict"

    # -- the listener ----------------------------------------------------------------------------
    def url(self) -> str:
        port = self.server.server_address[1] if self.server else self.port
        return f"http://{lan_ip()}:{port}"

    def link(self) -> dict:
        """A one-time link (and its QR code) for a new phone; starts the listener if it is not running."""
        self.start()
        code, exp = self.mint_code()
        link = f"{self.url()}/phone?code={quote(code)}"
        from .mybrahma.agent import qr_svg
        return {"link": link, "expires_at": exp, "qr_svg": qr_svg(link)}

    def setup(self, base_handler) -> None:
        """At the dashboard's start: remember its handler; listen again if a phone is paired."""
        self.base = base_handler
        if self.phones:
            try:
                self.start()
            except OSError as e:
                print(f"the phone listener did not start on port {self.port}: {e}", flush=True)

    def start(self) -> None:
        with self._lock:
            if self.server is not None:
                return
            if self.base is None:
                raise RuntimeError("the chat is not running")
            srv = CappedServer(("0.0.0.0", self.port), handler(self.base, self))
            threading.Thread(target=srv.serve_forever, daemon=True, name="brahma-phone").start()
            self.server = srv
        print(f"phones: the chat is open to paired phones at {self.url()}/chat", flush=True)

    def stop(self) -> None:
        with self._lock:
            srv, self.server = self.server, None
        if srv is not None:
            srv.shutdown()
            srv.server_close()


def same_origin(headers, host: str) -> bool:
    origin = headers.get("Origin")
    if origin is not None and urlparse(origin).netloc != host:
        return False
    if (headers.get("Sec-Fetch-Site") or "").lower() in ("cross-site", "same-site"):
        return False
    ref = headers.get("Referer")
    return not (ref and urlparse(ref).netloc != host)


LOCKED = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mybrahma</title></head><body style="font:16px/1.5 system-ui,sans-serif;max-width:30em;margin:3em auto;padding:0 1em">
<h1 style="font-size:20px">Pair this phone first</h1>
<p>On your computer, open Mybrahma, go to Settings, choose <b>Use on your phone</b>, and scan the code with this
phone's camera. Each code works once, for ten minutes.</p></body></html>"""

ON_COMPUTER = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mybrahma</title></head><body style="font:16px/1.5 system-ui,sans-serif;max-width:30em;margin:3em auto;padding:0 1em">
<h1 style="font-size:20px">This page is on your computer</h1>
<p>On a phone, Mybrahma has the chat. Settings, the network and connectors open on the computer.</p>
<p><a href="/chat">Back to the chat</a></p></body></html>"""


def handler(base, phones: Phones):
    """A subclass of the dashboard's handler that serves only the chat, only to paired phones."""

    from . import pages
    from .dashboard import harden

    class PhoneH(base):
        timeout = 30
        on_phone = True                                # its chats go through the front (dashboard.py _front)

        def end_headers(self):
            harden(self)                               # CSP, no framing (dashboard.py)
            super().end_headers()

        def _deny(self, status: int, msg: str, page: str | None = None) -> bool:
            self.close_connection = True
            if page:
                body = page.encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._err(status, msg)
            return False

        def _gate(self, post: bool) -> bool:
            if not local_network(self.client_address[0]):
                return self._deny(403, "phones on this network only")
            if not post and pages.file(self):          # manifest and icons: public bytes
                return False
            path = urlparse(self.path).path
            host = self.headers.get("Host") or ""
            if not post and path == "/phone":
                self._redeem()
                return False
            if (post or path.startswith("/api/")) and not same_origin(self.headers, host):
                return self._deny(403, "only the chat page itself may call this")
            if phones.phone_for(self.headers.get("Cookie")) is None:
                return self._deny(401, "pair this phone from Settings on the computer",
                                  page=None if post or path.startswith("/api/") else LOCKED)
            if not post and path == "/":
                self._redirect("/chat")
                return False
            if not allowed("post" if post else "get", self.path):
                return self._deny(403, "on a phone, only the chat is available; the rest is on the computer",
                                  page=None if post or path.startswith("/api/") else ON_COMPUTER)
            self.auth_user = None                  # the owner's own phone: the owner's chats
            return True

        def _redirect(self, where: str, cookie: str | None = None) -> None:
            self.send_response(303)
            self.send_header("Location", where)
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _redeem(self) -> None:
            if phones.phone_for(self.headers.get("Cookie")) is not None:   # already paired: a second scan
                self._redirect("/chat")
                return
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            token = phones.redeem(q.get("code"), self.headers.get("User-Agent") or "")
            if token is None:
                self._deny(403, "", page=LOCKED)
                return
            self._redirect("/chat", phones.set_cookie(token))

    return PhoneH


_phones: Phones | None = None
_phones_lock = threading.Lock()


def _home() -> str:
    return brahma_home()


def get() -> Phones:
    """This process's phones, for the current BRAHMA_HOME."""
    global _phones
    with _phones_lock:
        home = _home()
        if _phones is None or _phones.home != home:
            if _phones is not None:
                _phones.stop()
            _phones = Phones(home)
        return _phones


def route(h, method: str) -> bool:
    """The owner's routes on the 127.0.0.1 dashboard: GET /api/phone, POST /api/phone/link, /api/phone/remove."""
    path = urlparse(h.path).path
    if not path.startswith("/api/phone"):
        return False
    ph = get()
    if getattr(h, "auth_user", None) is not None:      # a team's listener (teamfront.rs): the owner's machine only
        h._err(403, "phones are paired on the computer itself")
        return True

    def reply(status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)

    if method == "get" and path == "/api/phone":
        reply(200, {"phones": ph.listed(), "listening": ph.server is not None,
                    "url": ph.url() if ph.server else None})
        return True
    if method != "post":
        reply(405, {"error": "method"})
        return True
    try:
        n = int(h.headers.get("Content-Length", 0) or 0)
        body = json.loads(h.rfile.read(min(max(n, 0), 4096)) or b"{}") if n > 0 else {}
    except ValueError:
        body = None
    if not isinstance(body, dict):
        reply(400, {"error": "send a JSON object"})
        return True
    if path == "/api/phone/link":
        try:
            reply(200, ph.link())
        except (OSError, RuntimeError) as e:
            reply(503, {"error": f"the phone listener could not start on port {ph.port}: {e}"})
        return True
    if path == "/api/phone/remove":
        reply(200 if ph.remove(str(body.get("id") or "")) else 404, {"phones": ph.listed()})
        return True
    reply(404, {"error": "not found"})
    return True
