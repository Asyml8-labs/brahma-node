# SPDX-License-Identifier: AGPL-3.0-only
"""The mothership wire format, in one place (docs/mybrahma-api.md).

Everything the node sends to or reads from the Mybrahma mothership goes through this module: the
function names, the challenge and request signing strings, the signed-request headers, the error
codes and the HTTP calls. If the contract changes, this is the file to change.

The base URL is the Supabase functions address (`https://<project>.supabase.co/functions/v1`) or a
Mybrahma domain that routes to it. It comes from `mybrahma_url` in config.json, `BRAHMA_MYBRAHMA_URL`,
or the command line; there is no built-in default until the production address is fixed. Plain http
is accepted only for this machine (the tests' mock mothership).
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
import urllib.error
import urllib.request
from typing import Callable
from urllib.parse import urlparse

from .. import identity
from ..auth import jose

FUNCTIONS = {"challenge": "activate-challenge", "activate": "activate", "pair": "pair",
             "heartbeat": "node-heartbeat", "unpair": "node-unpair", "speedtest": "node-speedtest",
             "directory": "directory", "revocations": "revocations", "app_key": "app-key"}
PLATFORMS = ("macos", "windows", "linux", "android", "ios", "ipados")
ENV_URL = "BRAHMA_MYBRAHMA_URL"
DEFAULT_URL = "https://objcclsdpubwjwmkltsr.supabase.co/functions/v1"   # the production mothership

TYP_CERT = "mybrahma-node+jwt"
TYP_PAIR = "mybrahma-pair+jwt"
TYP_DIRECTORY = "mybrahma-directory+jwt"
TYP_REVOCATIONS = "mybrahma-revocations+jwt"
CA_ISSUER = "mybrahma-node-ca"
PAIR_AUDIENCE = "mybrahma-pair"
PAIR_LIFETIME_S = 600
PAIR_LINK = "mybrahma://pair?token="

# request body caps the mothership enforces (bytes)
CAPS = {"challenge": 1024, "activate": 16384, "pair": 16384, "heartbeat": 65536, "unpair": 262144, "app_key": 4096}

# error codes the node acts on (docs/mybrahma-api.md, "Errors")
MESSAGES = {
    "invalid_key": "That activation key isn't one the mothership issued. Check the email it came in.",
    "already_used": "That key has already activated a device. Pair this device from one you activated, "
                    "or ask for a new key.",
    "revoked": "That key or this device was revoked.",
    "account_banned": "This account is suspended. Contact Asyml8.",
    "rate_limited": "Too many attempts from this address. Try again in an hour.",
    "invalid_challenge": "The sign-in challenge ran out. Try again.",
    "bad_signature": "This device's signature didn't verify.",
    "node_exists": "This device is already registered under another account.",
    "device_limit": "Your account has as many devices as it may have. Unpair one, or ask Asyml8 for a "
                    "higher limit.",
    "invalid_token": "That pairing code isn't valid. Make a new one on your other device.",
    "expired": "That pairing code ran out (they last 10 minutes). Make a new one.",
    "not_same_account": "That device belongs to another account.",
    "last_device": "This is the only device on your account, and no activation key could be made ready to bring "
                   "it back, so it stays registered. Write to help@asyml8.com for a new key.",
    "unknown_node": "The mothership doesn't know that device.",
    "unpaired": "This device was unpaired from its account.",
    "clock_skew": "This machine's clock is more than five minutes off. Set the time and try again.",
    "replayed": "The mothership saw that request already. Try again.",
    "unreachable": "The mothership can't be reached right now.",
    "not_configured": "The mothership isn't set up yet.",
    "server_error": "The mothership had a problem. Try again later.",
}


# what the app-key function refuses (supabase/functions/waitlist-join/handler.ts)
KEY_MESSAGES = {
    "name": "Enter your name.",
    "email": "That email address doesn't look right. Check it and try again.",
    "email_domain": "That email's domain doesn't accept mail. Use an address you read.",
    "email_disposable": "Throwaway inboxes can't get a key. Use an address you'll keep.",
    "rate_limited": "Too many tries from your network. Try again in an hour.",
    "pin_too_soon": "A code was sent less than 30 seconds ago. Check your inbox and spam folder.",
    "pin_too_many": "Too many codes for this email. Try again later.",
    "pin_wrong": "That code isn't right. Check the email and try again.",
    "pin_expired": "That code has expired. Send a new one.",
    "pin_locked": "Too many wrong codes. Send a new one.",
    "mail": "The email couldn't be sent. Try again in a few minutes.",
    "unreachable": "Can't reach mybrahma.com. Check your internet connection and try again.",
}
KEY_ELSEWHERE = "A key can't be sent from here right now. Get one at mybrahma.com instead."

# how the person's key stands once their code matched (public.mb_app_key in supabase/nodes.sql)
KEY_STATES = {
    "sending": "Your key is on its way to your email. It takes about a minute.",
    "sent": "Your key was emailed a few minutes ago. Check your spam folder too.",
    "used": "Your key has already activated a device. On that device, open Settings > Add a device to link this "
            "computer. If you no longer have it, write to help@asyml8.com.",
    "waiting": "You're on the list. Your key comes by email when your place opens.",
}


class MothershipError(Exception):
    """A refusal with the mothership's error code (or "unreachable"), its HTTP status and body."""

    def __init__(self, code: str, status: int = 0, body: dict | None = None):
        self.code, self.status, self.body = code, status, body or {}
        super().__init__(MESSAGES.get(code, f"the mothership refused: {code}"))


def base_url(cfg: dict | None = None, override: str | None = None) -> str:
    url = (override or os.environ.get(ENV_URL) or (cfg or {}).get("mybrahma_url") or DEFAULT_URL).strip()
    return check_url(url) if url else ""


def check_url(url: str) -> str:
    u = urlparse(url)
    local = u.hostname in ("127.0.0.1", "localhost", "::1")
    if u.scheme != "https" and not (u.scheme == "http" and local):
        raise ValueError(f"the mothership address must be https:// (got {url!r})")
    if not u.hostname or u.query or u.fragment:
        raise ValueError(f"not a mothership address: {url!r}")
    return url.rstrip("/")


# -- signing strings ------------------------------------------------------------------------------

def challenge_text(purpose: str, challenge: str, public_key: str) -> bytes:
    return f"mybrahma-{purpose}-v1\n{challenge}\n{public_key}".encode()


def request_text(function: str, method: str, ts: int, content: bytes) -> bytes:
    return f"mybrahma-request-v1\n{function}\n{method}\n{ts}\n{hashlib.sha256(content).hexdigest()}".encode()


def signed_headers(ident: identity.Identity, function: str, method: str, ts: int, content: bytes) -> dict:
    return {"x-brahma-node": ident.key, "x-brahma-ts": "%010d" % ts,
            "x-brahma-sig": ident.sign(request_text(function, method, ts, content))}


def pairing_token(ident: identity.Identity, sub: str | None = None, lifetime_s: int = PAIR_LIFETIME_S,
                  now: float | None = None) -> str:
    """A pairing token signed by this (activated) node's identity key."""
    now = int(now or time.time())
    payload = {"iss": ident.key, "aud": PAIR_AUDIENCE, "jti": secrets.token_urlsafe(18), "iat": now,
               "exp": now + min(int(lifetime_s), PAIR_LIFETIME_S)}
    if sub:
        if not identity.valid_key(sub):
            raise ValueError("the new device's key must be 64 hex characters")
        payload["sub"] = sub
    return jose.sign(payload, ident.private, "EdDSA", {"typ": TYP_PAIR})


def token_from_link(text: str) -> str:
    """A pairing token from `mybrahma://pair?token=...`, a https link carrying ?token=, or the bare token."""
    from urllib.parse import parse_qs
    text = (text or "").strip()
    if "token=" in text:
        q = parse_qs(urlparse(text).query)
        text = (q.get("token") or [""])[0]
    if text.count(".") != 2 or len(text) > 4096:
        raise ValueError("that isn't a pairing link or code")
    return text


# -- HTTP ------------------------------------------------------------------------------------------

Transport = Callable[[str, str, dict, bytes | None, float], tuple[int, bytes]]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **kw):
        return None                    # never follow (it could go to http): the 3xx comes back as an error


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(method: str, url: str, headers: dict, body: bytes | None, timeout: float) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(16 << 20)
    except urllib.error.HTTPError as e:
        return e.code, e.read(1 << 20)


class Client:
    def __init__(self, base: str, transport: Transport | None = None, timeout: float = 20.0,
                 clock: Callable[[], float] = time.time):
        if not base:
            raise MothershipError("not_configured")
        self.base = check_url(base)
        self.transport = transport or urllib_transport
        self.timeout = timeout
        self.clock = clock

    def _call(self, method: str, name: str, body: dict | None = None, query: str = "",
              headers: dict | None = None, raw: bytes | None = None) -> tuple[int, dict | bytes]:
        fn = FUNCTIONS[name]
        data = raw if raw is not None else (json.dumps(body, separators=(",", ":")).encode() if body is not None else None)
        if data is not None and name in CAPS and len(data) > CAPS[name]:
            raise MothershipError("too_large")
        h = {"Accept": "application/json", **(headers or {})}
        if data is not None:
            h.setdefault("Content-Type", "application/json" if raw is None else "application/octet-stream")
        try:
            status, out = self.transport(method, f"{self.base}/{fn}{'?' + query if query else ''}", h, data,
                                         self.timeout)
        except (OSError, ValueError) as e:             # URLError, timeouts, refused connections
            raise MothershipError("unreachable", 0, {"detail": str(e)[:200]}) from None
        if name == "speedtest" and status == 200 and "mode=down" in query:
            return status, out
        try:
            parsed = json.loads(out or b"{}")
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        if status >= 300 or "error" in parsed:     # the mothership never redirects
            raise MothershipError(str(parsed.get("error") or ("server_error" if status >= 500 else "refused")),
                                  status, parsed)
        return status, parsed

    # open calls
    def challenge(self, purpose: str) -> dict:
        return self._call("POST", "challenge", {"purpose": purpose})[1]

    def activate(self, fields: dict) -> dict:
        return self._call("POST", "activate", fields)[1]

    def pair(self, fields: dict) -> dict:
        return self._call("POST", "pair", fields)[1]

    def request_key(self, email: str, name: str) -> dict:
        """Email a 6-digit code to `email`, the first step to an activation key. The answer is the same for
        every address, on the list or not."""
        return self._key({"email": email, "full_name": name})

    def confirm_key(self, email: str, code: str) -> dict:
        """The code from that email: the key then goes to the address. {"key": a KEY_STATES name, "message"}."""
        state = self._key({"action": "verify", "email": email, "pin": code}).get("key")
        state = state if state in KEY_STATES else "waiting"
        return {"key": state, "message": KEY_STATES[state]}

    def _key(self, body: dict) -> dict:
        try:
            return self._call("POST", "app_key", body)[1]
        except MothershipError as e:
            e.args = (KEY_MESSAGES.get(e.code, KEY_ELSEWHERE),)
            raise

    def directory(self) -> dict:
        return self._call("GET", "directory")[1]

    def revocations(self) -> dict:
        return self._call("GET", "revocations")[1]

    def rtt_ms(self, n: int = 5) -> float:
        best = []
        for _ in range(n):
            t0 = time.perf_counter()
            self._call("GET", "speedtest", query="mode=rtt")
            best.append((time.perf_counter() - t0) * 1000)
        best.sort()
        return round(best[len(best) // 2], 1)

    # signed calls
    def signed(self, ident: identity.Identity, name: str, body: dict, ts: int) -> dict:
        data = json.dumps(body, separators=(",", ":")).encode()
        return self._call("POST", name, raw=data,
                          headers={"Content-Type": "application/json",
                                   **signed_headers(ident, FUNCTIONS[name], "POST", ts, data)})[1]

    def speed_down(self, ident: identity.Identity, nbytes: int, ts: int) -> float:
        q = f"mode=down&bytes={int(nbytes)}"
        t0 = time.perf_counter()
        _, out = self._call("GET", "speedtest", query=q,
                            headers=signed_headers(ident, FUNCTIONS["speedtest"], "GET", ts, q.encode()))
        dt = max(time.perf_counter() - t0, 1e-3)
        return round(len(out) * 8 / dt / 1e6, 1)

    def speed_up(self, ident: identity.Identity, nbytes: int, ts: int) -> float:
        q = "mode=up"
        data = os.urandom(int(nbytes))
        t0 = time.perf_counter()
        self._call("POST", "speedtest", query=q, raw=data,
                   headers={"Content-Type": "application/octet-stream",
                            **signed_headers(ident, FUNCTIONS["speedtest"], "POST", ts, q.encode())})
        dt = max(time.perf_counter() - t0, 1e-3)
        return round(len(data) * 8 / dt / 1e6, 1)
