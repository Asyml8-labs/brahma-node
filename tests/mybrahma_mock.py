# SPDX-License-Identifier: AGPL-3.0-only
"""A mock Mybrahma mothership for the node tests: docs/mybrahma-api.md over real HTTP on 127.0.0.1.

It follows the contract the node relies on (packages 1 and 1b): challenges, activation with a key, pairing
with a node-signed token, signed heartbeats with renewal, devices, sealed mesh keys and rekey requests,
unpair and evict with the last-device rule and exact mesh-key coverage, the speed test, and the signed
directory and revocation list. It is not the Edge Functions (those have their own tests); it keeps its
state in dicts and signs with a throwaway CA key. Nothing here talks to the network beyond 127.0.0.1.

`renew_after_lapse=True` makes heartbeats renew a certificate that has already run out, as the spec says
("keeps working ... until the next renewal"); the default refuses it with `expired`, as the backend does.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from cryptography.hazmat.primitives.asymmetric import ed25519

from brahma import activation_key, identity
from brahma.auth import jose
from brahma.mybrahma import api, profile

DAY = 86400
GOLD, SILVER = 4.0, 1.0


def score(p: dict) -> float:
    """The mothership's capability score (nodes.capability in supabase/nodes.sql; brahma/mybrahma/profile.py)."""
    p = p or {}
    bench = p.get("cpu_bench_s")
    cpu = min(0.15 / bench, 16) if isinstance(bench, (int, float)) and bench > 0 else 0.0
    disk = min((p.get("disk_read_mb_s") or 0) / 500, 4)
    ram = min((p.get("ram_gb") or 0) / 16, 4)
    accel = min((p.get("accel_mem_gb") or 0) / 16, 4) if (p.get("gpu") or p.get("npu")) else 0.0
    net = min((p.get("up_mbps") or 0) / 50, 4)
    return round(0.5 * cpu + 0.15 * disk + 0.15 * ram + 0.1 * accel + 0.1 * net, 2)


def tier(s: float, contribution: bool, plat: str) -> str:
    if not contribution or plat in ("ios", "ipados"):
        return "none"
    return "gold" if s >= GOLD else "silver" if s >= SILVER else "none"


class Mothership:
    def __init__(self, clock=time.time, cert_life_s: int = 7 * DAY, renew_under_s: int = 3 * DAY,
                 renew_after_lapse: bool = False, device_limit: int = 5):
        self.clock = clock
        self.ca = ed25519.Ed25519PrivateKey.generate()
        self.jwk = jose.key_to_jwk(self.ca)
        self.kid = jose.thumbprint(self.jwk)
        self.hkey = secrets.token_bytes(32)
        self.cert_life_s, self.renew_under_s, self.renew_after_lapse = cert_life_s, renew_under_s, renew_after_lapse
        self.default_limit = device_limit
        self.lock = threading.RLock()
        self.accounts: dict[str, dict] = {}
        self.keys: dict[str, dict] = {}
        self.nodes: dict[str, dict] = {}         # public key -> row
        self.challenges: dict[str, dict] = {}
        self.used_jti: set[str] = set()
        self.blobs: dict[str, dict] = {}         # recipient public key -> {id, blob, from, at, reason}
        self.revoked: dict[str, int] = {}
        self.seen_unpair: set[str] = set()
        self.calls: list[tuple[str, str]] = []
        self.next_blob = 1
        self.down = False                        # True: every call fails as if the mothership were unreachable
        self.server: ThreadingHTTPServer | None = None

    # -- set-up --------------------------------------------------------------------------------------
    def issue_key(self, banned: bool = False) -> str:
        acct = secrets.token_hex(8) + "-0000-4000-8000-" + secrets.token_hex(6)
        self.accounts[acct] = {"limit": self.default_limit, "banned": banned, "rekey": None}
        key = activation_key.generate()
        self.keys[key] = {"acct": acct, "status": "issued"}
        return key

    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def start(self) -> "Mothership":
        ms = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _go(self, method):
                u = urlparse(self.path)
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                status, out = ms.handle(method, u.path.strip("/"), u.query, dict(self.headers), raw,
                                        self.client_address[0])
                body = out if isinstance(out, bytes) else json.dumps(out).encode()
                if ms.down:
                    self.close_connection = True
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/octet-stream" if isinstance(out, bytes) else
                                 "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._go("GET")

            def do_POST(self):
                self._go("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    def transport(self, method, url, headers, body, timeout):
        """A transport for api.Client that calls handle() directly (no socket)."""
        if self.down:
            raise OSError("mothership unreachable")
        u = urlparse(url)
        status, out = self.handle(method, u.path.rsplit("/", 1)[-1], u.query, headers, body or b"", "203.0.113.7")
        return status, out if isinstance(out, bytes) else json.dumps(out).encode()

    # -- helpers -------------------------------------------------------------------------------------
    def now(self) -> int:
        return int(self.clock())

    def h(self, kind: str, v: str) -> str:
        return hmac.new(self.hkey, f"{kind}:{v}".encode(), hashlib.sha256).hexdigest()[:32]

    def sign(self, payload: dict, typ: str) -> str:
        return jose.sign(payload, self.ca, "EdDSA", {"typ": typ, "kid": self.kid})

    def cert_for(self, row: dict) -> str:
        now = self.now()
        row["cert_exp"] = now + self.cert_life_s
        return self.sign({"iss": api.CA_ISSUER, "sub": row["pk"], "acct": row["acct"], "tier": row["tier"],
                          "os": row["platform"], "nbf": now - 300, "iat": now - 300, "exp": row["cert_exp"],
                          "jti": secrets.token_hex(8)}, api.TYP_CERT)

    def active(self, acct: str) -> list[dict]:
        return [r for r in self.nodes.values() if r["acct"] == acct and r["status"] == "active"]

    def device_list(self, acct: str) -> list[dict]:
        return [{"k": self.h("k", r["pk"]), "public_key": r["pk"], "name": r["name"], "platform": r["platform"],
                 "tier": r["tier"], "online": self.online(r), "activated_by": r["how"]} for r in self.active(acct)]

    def online(self, r: dict) -> bool:
        return bool(r.get("last_seen")) and self.now() - r["last_seen"] < 35 * 60 and r.get("online", True)

    def score_tier(self, r: dict) -> None:
        r["score"] = score(r["profile"])
        r["tier"] = tier(r["score"], r["contribution"], r["platform"])

    def reply_node(self, r: dict) -> dict:
        return {"name": r["name"], "platform": r["platform"], "score": r["score"], "tier": r["tier"]}

    def check_signed(self, fn: str, method: str, headers: dict, content: bytes):
        hd = {k.lower(): v for k, v in headers.items()}
        pk, ts, sig = hd.get("x-brahma-node", ""), hd.get("x-brahma-ts", ""), hd.get("x-brahma-sig", "")
        if not ts.isdigit() or not identity.valid_key(pk):
            return None, ("bad_signature", 401)
        if abs(int(ts) - self.now()) > 300:
            return None, ("clock_skew", 400)
        if not identity.verify(pk, sig, api.request_text(fn, method, int(ts), content)):
            return None, ("bad_signature", 401)
        return (pk, int(ts)), None

    # -- endpoints -------------------------------------------------------------------------------------
    def handle(self, method, fn, query, headers, raw, ip):
        with self.lock:
            self.calls.append((method, fn))
            try:
                body = json.loads(raw) if raw and fn != "node-speedtest" else {}
            except ValueError:
                return 400, {"error": "invalid_request"}
            f = getattr(self, "fn_" + fn.replace("-", "_"), None)
            if f is None:
                return 404, {"error": "not_found"}
            return f(method, query, headers, raw, body, ip)

    def fn_activate_challenge(self, method, query, headers, raw, body, ip):
        purpose = body.get("purpose", "activate")
        ch = f"{secrets.token_urlsafe(16)[:22]}.{self.now():010d}.{secrets.token_urlsafe(16)[:22]}"
        self.challenges[ch] = {"purpose": purpose, "exp": self.now() + 300}
        return 200, {"challenge": ch, "expires_at": self.now() + 300, "purpose": purpose}

    def _enrol(self, purpose, body, ip):
        ch = self.challenges.pop(str(body.get("challenge")), None)
        if not ch or ch["purpose"] != purpose or ch["exp"] < self.now():
            return None, (400, {"error": "invalid_challenge"})
        pk = str(body.get("public_key", ""))
        if not identity.valid_key(pk) or not identity.verify(pk, str(body.get("signature", "")),
                                                             api.challenge_text(purpose, body["challenge"], pk)):
            return None, (401, {"error": "bad_signature"})
        return pk, None

    def _new_node(self, pk, acct, how, body, ip):
        prof = profile.clean(body.get("profile") or {})
        old = self.nodes.get(pk)
        lapsed = old and old["status"] == "active" and old.get("cert_exp", 0) < self.now()   # as nodes.lapsed()
        if old and (old["acct"] != acct or old["status"] == "active" and not lapsed):
            return 409, {"error": "node_exists"}
        if len([n for n in self.active(acct) if n is not old]) >= self.accounts[acct]["limit"]:
            return 409, {"error": "device_limit"}
        r = {"pk": pk, "acct": acct, "how": how, "status": "active", "platform": body.get("platform", "linux"),
             "name": (body.get("name") or prof.get("device") or "device")[:64], "profile": prof, "ip": ip,
             "contribution": bool(body.get("contribution")), "app_version": body.get("app_version"),
             "first_seen": self.now(), "last_seen": self.now(), "last_ts": 0}
        self.score_tier(r)
        self.nodes[pk] = r
        self.revoked.pop(pk, None)
        c = self.cert_for(r)
        return 200, {"certificate": c, "expires_at": r["cert_exp"], "ca_kid": self.kid, "node": self.reply_node(r),
                     "directory": {"k": self.h("k", pk), "a": self.h("a", acct)}}

    def fn_activate(self, method, query, headers, raw, body, ip):
        pk, err = self._enrol("activate", body, ip)
        if err:
            return err
        try:
            key = activation_key.parse(str(body.get("key", "")))
        except activation_key.KeyFormatError:
            return 404, {"error": "invalid_key"}
        k = self.keys.get(key)
        if not k:
            return 404, {"error": "invalid_key"}
        if self.accounts[k["acct"]]["banned"]:
            return 403, {"error": "account_banned"}
        if k["status"] != "issued":
            return 409, {"error": "already_used" if k["status"] == "used" else "revoked"}
        status, out = self._new_node(pk, k["acct"], "activate", body, ip)
        if status == 200:
            k["status"] = "used"
        return status, out

    def fn_pair(self, method, query, headers, raw, body, ip):
        pk, err = self._enrol("pair", body, ip)
        if err:
            return err
        tok = str(body.get("token", ""))
        try:
            hdr, claims, _, _ = jose.split(tok)
            iss = claims.get("iss", "")
            jose.verify(tok, jose.key_to_jwk(ed25519.Ed25519PublicKey.from_public_bytes(bytes.fromhex(iss))),
                        ("EdDSA",))
        except (jose.JoseError, ValueError):
            return 400, {"error": "invalid_token"}
        if hdr.get("typ") != api.TYP_PAIR or claims.get("aud") != api.PAIR_AUDIENCE or \
                claims.get("exp", 0) - claims.get("iat", 0) > 600 or claims.get("jti") in self.used_jti:
            return 400, {"error": "invalid_token"}
        if claims["exp"] < self.now():
            return 410, {"error": "expired"}
        if claims.get("sub") and claims["sub"] != pk or iss == pk:
            return 400, {"error": "invalid_token"}
        issuer = self.nodes.get(iss)
        if not issuer or issuer["status"] != "active" or issuer.get("cert_exp", 0) < self.now():
            return 400, {"error": "invalid_token"}
        if self.accounts[issuer["acct"]]["banned"]:
            return 403, {"error": "account_banned"}
        status, out = self._new_node(pk, issuer["acct"], "pair", body, ip)
        if status == 200:
            self.used_jti.add(claims["jti"])
        return status, out

    def _caller(self, fn, headers, raw):
        who, err = self.check_signed(fn, "POST", headers, raw)
        if err:
            return None, (err[1], {"error": err[0]})
        pk, ts = who
        r = self.nodes.get(pk)
        if not r:
            return None, (404, {"error": "unknown_node", "about": "caller"})
        if r["status"] in ("unpaired", "evicted"):
            r.setdefault("notified_at", self.now())
            return None, (410, {"error": "unpaired", "notice": r["notice"]})
        if r["status"] == "revoked":
            return None, (410, {"error": "revoked"})
        if self.accounts[r["acct"]]["banned"]:
            return None, (403, {"error": "account_banned"})
        return (r, ts), None

    def fn_node_heartbeat(self, method, query, headers, raw, body, ip):
        who, err = self._caller("node-heartbeat", headers, raw)
        if err:
            return err
        r, ts = who
        if ts <= r["last_ts"]:
            return 409, {"error": "replayed"}
        lapsed = r.get("cert_exp", 0) < self.now()
        if lapsed and not self.renew_after_lapse:
            return 410, {"error": "expired"}
        r["last_ts"], r["last_seen"], r["ip"] = ts, self.now(), ip
        r["online"] = body.get("online", True) is not False
        r["last_body"] = body
        if body.get("name"):
            r["name"] = str(body["name"])[:64]
        r["profile"].update(profile.clean(body.get("profile") or {}))
        act = body.get("activity") or {}
        if "contribution" in act:
            r["contribution"] = bool(act["contribution"])
        r["activity"] = act
        for i in body.get("mesh_keys_ack") or []:
            b = self.blobs.get(r["pk"])
            if b and b["id"] == i:
                del self.blobs[r["pk"]]
        old_tier = r["tier"]
        self.score_tier(r)
        renew = lapsed or r["cert_exp"] - self.now() < self.renew_under_s or r["tier"] != old_tier
        out = {"ok": True, "renew": renew, "expires_at": r["cert_exp"], "next_heartbeat_s": 900,
               "node": self.reply_node(r), "devices": self.device_list(r["acct"]),
               "directory": {"k": self.h("k", r["pk"]), "a": self.h("a", r["acct"])},
               "mesh_keys": [dict(self.blobs[r["pk"]])] if r["pk"] in self.blobs else [],
               "rekey": self.accounts[r["acct"]]["rekey"]}
        if renew:
            out["certificate"] = self.cert_for(r)
            out["expires_at"] = r["cert_exp"]
            out["ca_kid"] = self.kid
        return 200, out

    def fn_node_unpair(self, method, query, headers, raw, body, ip):
        who, err = self._caller("node-unpair", headers, raw)
        if err:
            return err
        r, ts = who
        sig = headers.get("x-brahma-sig") or headers.get("X-Brahma-Sig")
        if sig in self.seen_unpair:
            return 409, {"error": "replayed"}
        self.seen_unpair.add(sig)
        mode, keys = body.get("mode"), body.get("mesh_keys") or {}
        acct = r["acct"]
        if mode == "rekey":
            if not self.accounts[acct]["rekey"]:
                return 409, {"error": "nothing_to_rekey"}
            others = {d["pk"] for d in self.active(acct)} - {r["pk"]}
            if set(keys) != others:
                return 400, {"error": "invalid_request", "missing": sorted(others - set(keys)),
                             "unexpected": sorted(set(keys) - others)}
            self._store_blobs(r, keys, "rekey")
            self.accounts[acct]["rekey"] = None
            return 200, {"ok": True, "mode": "rekey", "target": None, "revoked_at": None,
                         "mesh_keys_stored": len(keys), "devices": self.device_list(acct)}
        t = self.nodes.get(str(body.get("target", "")))
        if not t or t["status"] != "active":
            return 404, {"error": "unknown_node", "about": "target"}
        if t["acct"] != acct:
            return 403, {"error": "not_same_account"}
        if mode not in ("unpair", "evict") or (mode == "evict" and t is r) or (mode == "unpair" and keys):
            return 400, {"error": "invalid_request"}
        if len(self.active(acct)) <= 1:              # the way back: the account's key works again
            spent = [k for k in self.keys.values() if k["acct"] == acct and k["status"] == "used"]
            if not any(k["acct"] == acct and k["status"] == "issued" for k in self.keys.values()):
                if not spent:
                    return 409, {"error": "last_device"}
                spent[-1]["status"] = "issued"
        if mode == "evict":
            others = {d["pk"] for d in self.active(acct)} - {r["pk"], t["pk"]}
            if set(keys) != others:
                return 400, {"error": "invalid_request", "missing": sorted(others - set(keys)),
                             "unexpected": sorted(set(keys) - others)}
        t["status"] = "unpaired" if mode == "unpair" else "evicted"
        t["notice"] = {"mode": mode, "at": self.now(), "by": "self" if t is r else "device",
                       **({} if t is r else {"by_name": r["name"]})}
        self.revoked[t["pk"]] = self.now()
        self.blobs.pop(t["pk"], None)
        if mode == "evict":
            self._store_blobs(r, keys, "evict")
        return 200, {"ok": True, "mode": mode, "target": {"k": self.h("k", t["pk"]), "public_key": t["pk"],
                                                          "name": t["name"], "status": t["status"]},
                     "revoked_at": self.now(), "mesh_keys_stored": len(keys), "devices": self.device_list(acct)}

    def _store_blobs(self, sender, keys, reason):
        for pk, blob in keys.items():
            self.blobs[pk] = {"id": self.next_blob, "reason": reason, "at": self.now(),
                              "from": self.h("k", sender["pk"]), "from_name": sender["name"], "blob": blob}
            self.next_blob += 1

    def admin_evict(self, pk: str) -> None:
        """mb_admin_device(evict): the console can't make a mesh key, so the account gets a rekey request."""
        t = self.nodes[pk]
        t["status"], t["notice"] = "evicted", {"mode": "evict", "at": self.now(), "by": "admin"}
        self.revoked[pk] = self.now()
        if self.active(t["acct"]):
            self.accounts[t["acct"]]["rekey"] = {"at": self.now(), "reason": "evicted"}

    def fn_node_speedtest(self, method, query, headers, raw, body, ip):
        q = {k: v[0] for k, v in parse_qs(query).items()}
        if q.get("mode") == "rtt":
            return 200, {"t": int(self.clock() * 1000)}
        who, err = self.check_signed("node-speedtest", method, headers, query.encode())
        if err:
            return err[1], {"error": err[0]}
        if q.get("mode") == "down":
            return 200, secrets.token_bytes(min(int(q.get("bytes") or 2 << 20), 8 << 20))
        return 200, {"bytes": len(raw), "ms": 1}

    def fn_directory(self, method, query, headers, raw, body, ip):
        from brahma import netmap
        now = self.now()
        nodes = []
        for r in self.nodes.values():
            if r["status"] != "active" or r.get("cert_exp", 0) < now or r["pk"] in self.revoked \
                    or self.accounts[r["acct"]]["banned"]:
                continue
            z = netmap.zones().get(r["profile"].get("tz") or "")
            place = {"tz": r["profile"].get("tz"), "cc": z[2], "country": z[3], "lat": z[0], "lon": z[1]} if z else None
            nodes.append({"k": self.h("k", r["pk"]), "a": self.h("a", r["acct"]), "tier": r["tier"],
                          "platform": r["platform"], "online": self.online(r), "place": place})
        jws = self.sign({"iss": api.CA_ISSUER, "iat": now, "exp": now + 300, "count": len(nodes), "nodes": nodes,
                         "clusters": []}, api.TYP_DIRECTORY)
        return 200, {"jws": jws, "kid": self.kid}

    def fn_revocations(self, method, query, headers, raw, body, ip):
        now = self.now()
        jws = self.sign({"iss": api.CA_ISSUER, "iat": now, "exp": now + 7200,
                         "revoked": [{"sub": k, "at": v} for k, v in self.revoked.items()]}, api.TYP_REVOCATIONS)
        return 200, {"jws": jws, "kid": self.kid}
