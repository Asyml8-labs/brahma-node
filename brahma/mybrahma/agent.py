# SPDX-License-Identifier: AGPL-3.0-only
"""The node's side of Mybrahma that stays in Python: activation, pairing, the pairing link, status, and
the settings (name, contribution). One Agent per BRAHMA_HOME; the CLI, the dashboard and the node share
it.

The running node's loop is brahma-expertd's (native/dataplane/src/mybrahma): the heartbeat, which renews
the certificate silently, the revocation list, the speed test, the directory for the globe, unpair and
evict, and LAN mesh keys (sealed to each device, relayed, handed over on the LAN, applied to config.json
and restarting the node). This module reaches it through `_native`: the node's control channel when the
node runs (`front`, node.py), else a one-off `brahma-expertd mybrahma HOME` (the CLI). Both read and
write the same files (store.py).

Nothing here gates the node. A node that was never activated, whose mothership can't be reached, or whose
certificate has lapsed keeps chatting and serving on its LAN and with its allowlisted peers; it only shows
as unverified on other nodes' maps.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Callable

from .. import activation_key, identity, osplat, version
from ..auth import jose
from ..nodename import device_id, title
from . import api, cert, profile
from .store import DIRECTORY, NOTICE, REVOCATIONS, Store


class AgentError(Exception):
    """Something the user should read (plain words), with the mothership's code when there is one."""

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        self.code = code


def _decode(jws: str) -> dict:
    try:
        return jose.split(jws)[1]
    except jose.JoseError:
        return {}


class Agent:
    def __init__(self, home: str | None = None, transport: api.Transport | None = None,
                 clock: Callable[[], float] = time.time, profile_fn: Callable[[], dict] | None = None,
                 benchmarks: bool = True):
        self.home = home or osplat.home()
        self.store = Store(self.home)
        self.transport = transport
        self.clock = clock
        self.profile_fn = profile_fn or (lambda: profile.collect(self.home, benchmarks=benchmarks))
        # heartbeats re-read the cheap fields only (disk free, battery, OS version); benchmarks stay as measured
        self.light_profile_fn = profile_fn or (lambda: profile.collect(self.home, benchmarks=False))
        self.lock = threading.RLock()
        self._ident: identity.Identity | None = None
        # set by a running node (node.py): its agent in brahma-expertd, (request, timeout) -> answer; a
        # timeout of None sends without waiting (safe on the node's event loop)
        self.front: Callable[[dict, float | None], dict] | None = None
        # a LAN mesh key replaced in config.json (why): the node restarts onto it
        self.on_mesh_key: Callable[[str], None] | None = None

    # -- basics ---------------------------------------------------------------------------------
    @property
    def ident(self) -> identity.Identity:
        if self._ident is None:
            self._ident = identity.load_or_create(self.home)
        return self._ident

    def config(self) -> dict:
        try:
            with open(os.path.join(self.home, "config.json")) as f:
                d = json.load(f)
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def client(self, url: str | None = None) -> api.Client:
        base = api.base_url(self.config(), url or self.store.state().get("base_url"))
        if not base:
            raise AgentError("No mothership address is set. Pass --url, or set mybrahma_url in config.json "
                             f"(or {api.ENV_URL}).", "not_configured")
        return api.Client(base, self.transport, clock=self.clock)

    def now(self) -> float:
        return self.clock()

    def activated(self) -> bool:
        return self.store.activated()

    def revoked(self) -> set[str] | None:
        return cert.revoked_set(self.store.signed(REVOCATIONS), self.now())

    def cert_status(self) -> tuple[str, dict | None]:
        return cert.status(self.store.certificate(), self.ident.key, self.revoked(), self.now())

    def contribution(self) -> bool:
        st = self.store.state()
        if "contribution" in st:
            return bool(st["contribution"])
        return bool(self.config().get("contribution", False))

    def status(self) -> dict:
        st = self.store.state()
        cs, claims = self.cert_status() if self.store.certificate() else ("none", None)
        trusted = bool(cert.ca_keys())
        devices = [dict(d, this=d.get("public_key") == self.ident.key, title=title(d.get("name"), device_id(d))) for d in st.get("devices") or []]
        left = cert.expires_in(claims or _decode(self.store.certificate() or ""), self.now())
        base = ""
        try:
            base = api.base_url(self.config(), st.get("base_url"))
        except ValueError:
            pass
        return {"activated": self.activated(), "how": st.get("how"), "certificate": cs if trusted else
                ("unchecked" if self.store.certificate() else "none"),
                "ca_trusted": trusted, "expires_in_s": round(left) if left is not None else None,
                "node": st.get("node"), "devices": devices, "public_key": self.ident.key,
                "contribution": self.contribution(), "last_heartbeat": st.get("last_ok"),
                "last_error": st.get("last_error"), "mothership": bool(base), "notice": self.store.notice() or None,
                "rekey_pending": bool(st.get("rekey")), "lan_key_waiting": bool(st.get("lan_mesh_keys"))}

    # -- activation and pairing -------------------------------------------------------------------
    def activate(self, key: str, url: str | None = None, name: str | None = None,
                 contribution: bool | None = None) -> dict:
        try:
            key = activation_key.parse(key)
        except activation_key.KeyFormatError as e:
            raise AgentError("This key has a typo." if e.kind == "check" else
                             "That doesn't look like an activation key (MB1-XXXXX-XXXXX-XXXXX-XXXXX-C).",
                             "typo") from None
        return self._enrol("activate", {"key": key}, url, name, contribution)

    def get_key(self, email: str, name: str = "", code: str = "", url: str | None = None) -> dict:
        """Ask for an activation key by email: first `name` (a 6-digit code goes to `email`), then `code`."""
        client = self.client(url)
        try:
            if code:
                return client.confirm_key(email.strip(), code.strip())
            client.request_key(email.strip(), name.strip())
        except api.MothershipError as e:
            raise AgentError(str(e), e.code) from None
        return {}

    def can_vouch(self) -> bool:
        """This device can add another: activated, and its certificate has not lapsed."""
        return self.activated() and self.store.state().get("last_error") != "expired"

    def pair(self, link: str, url: str | None = None, name: str | None = None,
             contribution: bool | None = None) -> dict:
        try:
            token = api.token_from_link(link)
        except ValueError as e:
            raise AgentError(str(e).capitalize() + ".", "invalid_token") from None
        if _decode(token).get("iss") == self.ident.key:
            raise AgentError("That pairing code was made on this device. Use it on the new one.", "invalid_token")
        return self._enrol("pair", {"token": token}, url, name, contribution)

    def _enrol(self, purpose: str, secret: dict, url: str | None, name: str | None,
               contribution: bool | None) -> dict:
        with self.lock:
            st = self.store.state()
            if self.can_vouch():   # a lapsed device pairs or activates again
                raise AgentError("This device is already activated.", "activated")
            client = self.client(url)
            prof = dict(self.profile_fn())
            try:
                prof["rtt_ms"] = client.rtt_ms(3)
            except api.MothershipError:
                pass
            contrib = bool(self.config().get("contribution", False)) if contribution is None else bool(contribution)
            try:
                ch = client.challenge(purpose)
                fields = {**secret, "public_key": self.ident.key, "challenge": ch["challenge"],
                          "signature": self.ident.sign(api.challenge_text(purpose, ch["challenge"], self.ident.key)),
                          "platform": profile.platform_name(), "name": (name or prof.get("device") or "")[:64],
                          "app_version": _app_version(),
                          "contribution": contrib, "profile": prof}
                r = client.activate(fields) if purpose == "activate" else client.pair(fields)
            except api.MothershipError as e:
                raise AgentError(str(e), e.code) from None
            except (KeyError, TypeError):
                raise AgentError("The mothership's answer was not understood.", "server_error") from None
            claims = self._accept_certificate(r.get("certificate"))
            # the new certificate and state are written before anything old goes: a crash here strands no key
            old = max((st, self.store.notice()), key=lambda d: int(d.get("mesh_key_ts") or 0))
            self.store.save_certificate(r["certificate"])
            self.store.save_state({"base_url": client.base, "how": purpose, "activated_at": int(self.now()),
                                   "account": claims.get("acct"), "directory": r.get("directory") or {},
                                   "node": r.get("node") or {}, "expires_at": r.get("expires_at"),
                                   "ca_kid": r.get("ca_kid"), "contribution": contrib, "profile": prof,
                                   "devices": [], "last_ts": 0, "mesh_key_ts": int(old.get("mesh_key_ts") or 0),
                                   "mesh_key_from": old.get("mesh_key_from")})
            self.store.clear(names=(REVOCATIONS, DIRECTORY, NOTICE))   # an old unpair notice goes once back
            return {"ok": True, "how": purpose, "node": r.get("node") or {}, "expires_at": r.get("expires_at")}

    def _accept_certificate(self, jws) -> dict:
        if not isinstance(jws, str):
            raise AgentError("The mothership sent no certificate.", "server_error")
        if cert.ca_keys():
            try:
                return cert.check_certificate(jws, self.ident.key, now=self.now())
            except cert.CertError as e:
                if cert.status(jws, self.ident.key, now=self.now())[0] == "expired":    # just issued: only our clock is off
                    raise AgentError(api.MESSAGES["clock_skew"], "clock_skew") from None
                raise AgentError(f"The mothership's certificate didn't verify ({e}).", "bad_certificate") from None
        claims = _decode(jws)                        # this build trusts no CA key yet: keep it, unchecked
        if claims.get("sub") != self.ident.key:
            raise AgentError("The mothership's certificate is for another key.", "bad_certificate")
        return claims

    def pairing_link(self, sub: str | None = None) -> dict:
        """A pairing token for a new device (10 minutes), its link and, when segno is installed, a QR code."""
        if not self.activated():
            raise AgentError("Activate this device first; then it can add others.", "not_activated")
        tok = api.pairing_token(self.ident, sub, now=self.now())
        link = api.PAIR_LINK + tok
        return {"token": tok, "link": link, "expires_at": _decode(tok)["exp"], "qr_svg": qr_svg(link)}

    # -- what brahma-expertd runs (native/dataplane/src/mybrahma) ----------------------------------------
    def _native(self, req: dict, timeout: float = 120.0) -> dict:
        """One action of the agent in brahma-expertd: the running node's (`front`, set by node.py), else a
        one-off `brahma-expertd mybrahma HOME`. A LAN mesh key that one-off saved goes to on_mesh_key."""
        if self.front is not None:
            r = self.front(req, timeout)
        else:
            # torch: only when the CLI needs the binary
            from .. import controlclient
            exe = controlclient.find_binary()
            if not exe:
                raise AgentError("brahma-expertd is not installed, so the mothership can't be reached.",
                                 "unreachable")
            identity.load_or_create(self.home)               # brahma-expertd reads node.key
            try:
                p = subprocess.run([exe, "mybrahma", self.home], capture_output=True, text=True, timeout=timeout, check=False,
                                   input=json.dumps({**req, "app_version": _app_version()}))
                r = json.loads(p.stdout.strip().splitlines()[-1])
            except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as e:
                raise AgentError(f"brahma-expertd mybrahma failed ({e}).", "server_error") from None
            if isinstance(r, dict) and r.get("mesh_key_replaced") and self.on_mesh_key:
                self.on_mesh_key(str(r["mesh_key_replaced"]))
        if not isinstance(r, dict) or not r.get("ok"):
            r = r if isinstance(r, dict) else {}
            raise AgentError(str(r.get("message") or r.get("error") or "refused"), r.get("error"))
        return r

    def heartbeat(self) -> dict:
        """One heartbeat now. Returns the mothership's reply; raises AgentError (with the code) when refused."""
        try:
            prof = self.light_profile_fn()
        except Exception:                                     # a profile probe must never stop the heartbeat
            prof = None
        return self._native({"action": "heartbeat", "profile": prof})["reply"]

    def speed_test(self) -> dict:
        return self._native({"action": "speed_test"})["speed"]

    def devices(self, refresh: bool = False) -> list[dict]:
        if refresh or not self.store.state().get("devices"):
            try:
                self.heartbeat()
            except AgentError as e:
                if e.code in ("unpaired", "not_activated"):
                    raise
        return list(self.store.state().get("devices") or [])

    def unpair(self, target: str) -> dict:
        return self._native({"action": "remove", "target": target, "mode": "unpair"})["reply"]

    def evict(self, target: str) -> dict:
        return self._native({"action": "remove", "target": target, "mode": "evict"})["reply"]

    def want_directory(self) -> None:
        """The Network page wants the directory for the globe: the node fetches it (at most once a minute)."""
        if self.front is not None:
            self.front({"action": "wake", "directory": True}, None)

    def wake(self) -> None:
        """Heartbeat soon (an activation, a rename, a contribution switch), at most once a minute."""
        if self.front is not None:
            self.front({"action": "wake"}, None)

    def want_devices(self) -> None:
        """A page is showing this account's devices: ask the mothership again once the list is over a minute old,
        so a device paired or removed elsewhere shows up now and not at the next 15-minute heartbeat."""
        if self.activated() and self.now() - float(self.store.state().get("last_try") or 0) > 60:
            self.wake()

    def directory(self) -> dict | None:
        doc = self.store.signed(DIRECTORY)
        if not doc:
            return None
        try:
            return cert.check_list(doc, api.TYP_DIRECTORY, self.now())
        except cert.CertError:
            return None

    # -- settings -------------------------------------------------------------------------------------
    def set_contribution(self, on: bool) -> None:
        if self.store.state():
            self.store.update(contribution=bool(on))
        self.wake()

    def rename(self, name: str) -> None:
        name = (name or "").strip()[:64]
        if not name:
            raise AgentError("A device name can't be empty.", "invalid_request")
        self.store.update(name_pending=name)
        self.wake()


def _app_version() -> str:
    try:
        return str(version.__version__)[:32]
    except Exception:
        return "brahma"


def qr_svg(text: str) -> str | None:
    try:
        import segno
    except ImportError:
        return None
    import io
    buf = io.BytesIO()
    segno.make(text, error="m").save(buf, kind="svg", scale=4, border=2, dark="#28261f", light="#ffffff",
                                    xmldecl=False, svgns=True)
    return buf.getvalue().decode()


_agents: dict[str, Agent] = {}
_agents_lock = threading.Lock()


def get(home: str | None = None) -> Agent:
    """The process's Agent for a home (the node and its dashboard share one)."""
    h = os.path.abspath(home or osplat.home())
    with _agents_lock:
        if h not in _agents:
            _agents[h] = Agent(h)
        return _agents[h]
