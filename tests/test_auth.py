# SPDX-License-Identifier: AGPL-3.0-only
"""Sign-in for a node served to a team (docs/sign-in.md).

Rust serves sign-in (native/dataplane/src/auth, teamfront.rs); these tests go through the real
brahma-expertd listeners (tests/teamnode.py): the team listener on a *.localhost name over plain
http, which the config accepts for trying it out on one machine, and the 127.0.0.1 dashboard port.
Accounts and sessions are made in the account store (brahma/auth/store.py, over the same Rust store)
and a session is sent as the browser would, in its cookie. Passkeys use a small software
authenticator, so the real WebAuthn checks run on real signatures. Google, Microsoft, SAML and
wallet sign-in are tested in Rust against fake identity providers (auth/web_tests.rs,
auth/ee/*_tests.rs): a test here cannot fake an identity provider's HTTPS edge for another process.
"""
import hashlib
import json
import os
import struct
import time

import cbor2
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa

from brahma import chats, licensing
from brahma.auth import config, jose
from brahma.auth.store import FileStore, StoreError
from osmodes import has_mode
from brahma import pages
from teamnode import Browser, TeamNode, free_port

SESSION_COOKIE = "brahma_session"          # auth/web.rs: over http, without the __Host- prefix


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    yield tmp_path


@pytest.fixture
def node(home):
    nodes = []

    def start(**cfg):
        n = TeamNode(home, **cfg)
        nodes.append(n)
        return n.start()
    yield start
    for n in nodes:
        n.stop()


def signed_in(n, role, name="Ada"):
    """A browser with a session for a new account of `role`, and the account."""
    s = FileStore()
    u = s.create_user(role, name)
    b = n.browser()
    b.jar[SESSION_COOKIE] = s.create_session(u["id"], "passkey", "127.0.0.1", "test", days=1)
    return b, u


# -- jose ------------------------------------------------------------------------------------

def test_jose_checks_algorithm_key_type_and_signature():
    k = ec.generate_private_key(ec.SECP256R1())
    t = jose.sign({"x": 1}, k, "ES256")
    assert jose.verify(t, jose.key_to_jwk(k), ("ES256",))[1] == {"x": 1}
    with pytest.raises(jose.JoseError):
        jose.verify(t, jose.key_to_jwk(k), ("RS256",))                       # not an accepted algorithm
    with pytest.raises(jose.JoseError):
        jose.verify(t, jose.key_to_jwk(ed25519.Ed25519PrivateKey.generate()), ("ES256",))   # wrong key type
    h, p, _ = t.split(".")
    none = jose.b64e(json.dumps({"alg": "none"}).encode()) + "." + p + "."
    with pytest.raises(jose.JoseError):
        jose.verify(none, jose.key_to_jwk(k), ("ES256", "none"))
    small = rsa.generate_private_key(65537, 1024)
    with pytest.raises(jose.JoseError):
        jose.jwk_to_key(jose.key_to_jwk(small))
    with pytest.raises(jose.JoseError):
        jose.check_times({"exp": time.time() - 3600})


@pytest.mark.parametrize("claim", ["exp", "nbf", "iat"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_token_time_that_is_not_finite_is_refused(claim, value):
    # json.loads reads NaN and Infinity; {"exp": NaN} or {"exp": Infinity} would never expire
    payload = {"exp": time.time() + 3600, claim: value}
    with pytest.raises(jose.JoseError, match="not a number"):
        jose.check_times(json.loads(json.dumps(payload)))


# -- the account store -----------------------------------------------------------------------

def test_store_rules(home):
    s = FileStore()
    owner = s.create_user("owner", "Ada")
    assert has_mode(s.path, 0o600)
    with pytest.raises(StoreError):
        s.set_role(owner["id"], "member")                                    # a node keeps an owner
    with pytest.raises(StoreError):
        s.remove_user(owner["id"])
    m = s.create_user("member", "Bo")
    s.link("google:1", m["id"])
    with pytest.raises(StoreError):
        s.link("google:1", owner["id"])                                      # one identity, one account
    with pytest.raises(StoreError):
        s.unlink(m["id"], "google:1")                                        # the only way in stays
    tok = s.create_invite("member", owner["id"], days=1)
    assert s.invite(tok)["role"] == "member"
    assert s.use_invite(tok) and s.use_invite(tok) is None                   # single use
    raw = open(s.path).read()
    assert tok not in raw                                                    # only hashes are kept
    st = s.create_session(m["id"], "google", "1.2.3.4", "ua", days=1)
    assert s.session(st, idle_days=1)[1]["id"] == m["id"] and st not in open(s.path).read()
    s.remove_user(m["id"])
    assert s.session(st, idle_days=1) is None and s.user_for_identity("google:1") is None


def test_the_store_sees_a_change_that_left_the_mtime_as_it_was(home):
    """The CLI's write can keep accounts.json's mtime on a filesystem with coarse timestamps."""
    node = FileStore()
    node.create_user("owner", "Ada")
    st = os.stat(node.path)
    tok = FileStore().create_invite("member", "local", 1)                    # brahma auth invite
    os.utime(node.path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert node.invite(tok)["role"] == "member"


def test_idle_sessions_end(home):
    s = FileStore()
    u = s.create_user("owner")
    tok = s.create_session(u["id"], "passkey", "", "", days=30)
    assert s.session(tok, idle_days=7) is not None
    d = json.load(open(s.path))
    for v in d["sessions"].values():
        v["seen"] -= 8 * 86400                                                  # last used 8 days ago
    json.dump(d, open(s.path, "w"))
    assert FileStore().session(tok, idle_days=7) is None


def test_chats_are_kept_per_account(home):
    chats.set_scope("a" * 16)
    chats.apply({"op": "new", "title": "mine"})
    chats.set_scope("b" * 16)
    assert chats.summary()["chats"] == []
    chats.set_scope(None)
    assert chats.summary()["chats"] == []
    assert os.path.exists(home / "users" / ("a" * 16) / "chats" / "index.json")


# -- licensing ---------------------------------------------------------------------------------

def test_license_gates_enterprise_methods(home, monkeypatch, node):
    cfg = {"saml": {"idps": [{"id": "x"}]}, "vc": {"issuers": []}}
    assert licensing.status() == {**licensing.status(), "licensed": False, "authority": False}
    with pytest.raises(licensing.LicenseError, match="no license authority key"):
        licensing.verify("a.b.c")
    n = node(**cfg)
    b, _ = signed_in(n, "owner")
    raw = b.req("GET", "/team")[2]
    assert raw.count(b"held back") == 2 and b"no commercial license is installed" in raw
    k = ed25519.Ed25519PrivateKey.generate()
    monkeypatch.setattr(licensing, "AUTHORITY_KEYS", (jose.key_to_jwk(k),))
    now = time.time()
    good = jose.sign({"iss": "brahma-license", "sub": "Acme", "features": ["saml"], "nbf": now - 10, "exp": now + 86400}, k, "EdDSA")
    licensing.install(good)
    assert licensing.has("saml") and not licensing.has("vc")
    n.again()                                          # what a restart sends: the license as it is now
    raw = b.req("GET", "/team")[2]
    assert b"Commercial license for Acme: saml" in raw and raw.count(b"held back") == 1
    assert b"<td>VC</td><td class=\"small\">held back</td>" in raw and b"does not include vc" in raw
    other = ed25519.Ed25519PrivateKey.generate()
    with pytest.raises(licensing.LicenseError):
        licensing.verify(jose.sign({"iss": "brahma-license", "features": ["saml"], "exp": now + 99}, other, "EdDSA"))
    with pytest.raises(licensing.LicenseError):
        licensing.verify(jose.sign({"iss": "brahma-license", "features": ["saml"], "exp": now - 99}, k, "EdDSA"))


# -- the gate, through the real listeners ----------------------------------------------------

def test_unsigned_requests_are_sent_to_sign_in(node):
    n = node()
    b = n.browser()
    st, h, _ = b.req("GET", "/chat")
    assert st == 303 and h["location"] == "/auth/login?next=/chat"
    assert b.req("GET", "/api/chats")[0] == 401
    assert b.req("POST", "/api/chat", {})[0] == 401
    st, h, raw = b.req("GET", "/auth/login")
    assert st == 200 and b"Sign in with a passkey" in raw
    page_csp, dashboard_csp = h["content-security-policy"].split("\n")     # both apply: the stricter wins
    assert "nonce-" in page_csp and "frame-ancestors 'none'" in dashboard_csp
    assert h["x-frame-options"] == "DENY"
    assert b'content="same-origin"' in raw          # no-referrer makes a browser's form POST send Origin: null
    assert n.browser("evil.example").req("GET", "/auth/login")[0] == 403              # DNS rebinding
    assert b.req("POST", "/auth/logout", b"", ctype="application/x-www-form-urlencoded",
                 headers={"Origin": "https://evil.example"})[0] == 403                    # another site's form


def test_a_member_is_kept_to_the_chat_and_their_own_chats(node, home):
    n = node()
    b, u = signed_in(n, "member", "Bo")
    tok = FileStore().create_invite("member", "local", 1)
    landing = n.browser()
    assert landing.req("GET", f"/auth/invite/{tok}")[0] == 303
    assert b"invited as a member" in landing.req("GET", "/auth/login")[2]
    st, _, raw = b.req("GET", "/api/info")                 # past the gate, to the dashboard as Bo
    me = json.loads(raw)
    assert st == 200 and me["role"] == "member" and me["user"] == u["id"] and me["name"] == "Bo"
    assert me["chats"] == str(home / "users" / u["id"] / "chats" / "index.json")      # their own chats file
    assert b.req("POST", "/api/chat", {})[0] == 200
    st, _, raw = b.req("POST", "/api/chats", {"op": "new", "title": "mine"})            # served by the front itself
    assert st == 200 and os.path.exists(me["chats"])
    assert [c["title"] for c in json.loads(b.req("GET", "/api/chats")[2])["chats"]] == ["mine"]
    assert b.req("GET", "/")[1]["location"] == "/chat"
    for m, p in (("GET", "/settings"), ("GET", "/api/activity"), ("POST", "/api/models/switch"),
                 ("POST", "/api/capabilities"), ("GET", "/api/connectors"), ("GET", "/team")):
        assert b.req(m, p, {} if m == "POST" else None)[0] == 403, p
    # what a request says about its own account never reaches the dashboard
    forged = {"brahma-user": json.dumps({"id": "o" * 16, "role": "owner"})}
    assert json.loads(n.browser().req("GET", "/api/info", headers=forged)[2] or b"{}").get("role") is None
    assert json.loads(b.req("GET", "/api/info", headers=forged)[2])["role"] == "member"
    assert MEMBER_HINT in b.req("GET", "/chat", headers=forged)[2]                    # and the page is a member's
    # signing out ends the session
    assert b.req("POST", "/auth/logout", b"", ctype="application/x-www-form-urlencoded")[0] == 303
    assert b.req("GET", "/chat")[0] == 303


MEMBER_HINT = b"Saved in this browser for this chat page."      # pages.rs MEMBER_THEME_HINT


def test_the_team_listener_serves_each_account_its_chat_page(node):
    """The pages are put together in brahma-expertd (pages.rs), on the team listener as on
    127.0.0.1; their facts come from the dashboard (pages.py) for the signed-in account, so a
    member gets the member's chat: no owner links, no capability scripts."""
    n = node()
    member, _ = signed_in(n, "member", "Bo")
    owner, _ = signed_in(n, "owner", "Olga")
    st, h, m = member.req("GET", "/chat")
    assert st == 200 and h["content-type"] == "text/html; charset=utf-8"
    assert m == pages.render("/chat", {"role": "member"}).encode()
    assert MEMBER_HINT in m and b'href="/account"' in m and b'href="/viz"' not in m and b'href="/team"' not in m
    st, _, o = owner.req("GET", "/chat")
    assert st == 200 and o == pages.render("/chat", {"role": "owner"}).encode()
    assert MEMBER_HINT not in o and b'href="/team"' in o and b'href="/viz"' in o
    # the owner's pages are the owner's; the app's files need no sign-in
    st, _, raw = owner.req("GET", "/settings")
    assert st == 200 and raw == pages.render("/settings", {"role": "owner"}).encode()
    assert member.req("GET", "/settings")[0] == 403
    st, h, raw = n.browser().req("GET", "/app/manifest.webmanifest")
    assert st == 200 and h["content-type"] == "application/manifest+json" and b'"start_url"' in raw
    assert n.browser().req("GET", "/app/icon-192.png")[0] == 200
    # the facts are the fronts' question alone
    assert owner.req("GET", "/api/pagefacts?path=/chat")[0] == 404


def test_the_listener_sets_its_headers_and_answers_only_its_name(node):
    n = node()
    b, _ = signed_in(n, "owner")
    st, h, _ = b.req("GET", "/chat")
    assert st == 200 and h["x-frame-options"] == "DENY" and h["cross-origin-opener-policy"] == "same-origin"
    assert "frame-ancestors 'none'" in h["content-security-policy"]
    assert "strict-transport-security" not in h                                         # plain http: no HSTS
    assert n.browser("other.localhost").req("GET", "/chat")[0] == 403


def test_owner_team_page_and_ops(node):
    n = node()
    b, me = signed_in(n, "owner")
    assert json.loads(b.req("GET", "/api/info")[2])["role"] == "owner" and b.req("GET", "/settings")[0] == 200
    st, _, raw = b.req("GET", "/team")
    assert st == 200 and b"Invite someone" in raw
    link = json.loads(b.req("POST", "/auth/team", {"op": "invite", "role": "member", "days": 1})[2])["link"]
    assert link.startswith(f"http://{n.host}/auth/invite/")
    st, _, raw = b.req("POST", "/auth/team", {"op": "role", "uid": me["id"], "role": "member"})
    assert st == 409 and b"owner" in raw                                                    # the last owner stays
    assert b.req("GET", "/account")[0] == 200


def test_an_invite_cannot_register_a_passkey_id_an_account_already_uses(node):
    n = node()
    origin = f"http://{n.host}"

    def join(auth, name):
        b = n.browser()
        b.req("GET", f"/auth/invite/{FileStore().create_invite('member', 'local', 1)}")
        o = json.loads(b.req("POST", "/auth/passkey/options", {"purpose": "register", "label": name})[2])
        st, _, _ = b.req("POST", "/auth/passkey/register", {"flow": o["flow"], "display_name": name,
                                                            "credential": auth.create(o["publicKey"], origin)})
        return st, b
    victim = Authenticator()
    assert join(victim, "Bo")[0] == 200
    thief = Authenticator()                                  # its own key, the victim's credential id
    thief.cred_id = victim.cred_id
    st, b = join(thief, "Mal")
    assert st == 409 and b.req("GET", "/chat")[0] != 200     # not signed in as Bo
    assert b.req("POST", "/auth/logout", headers={"Content-Length": "x"})[0] == 400      # refused, not a crash


def test_rate_limit(node):
    b = node().browser()
    codes = [b.req("POST", "/auth/passkey/options", {"purpose": "signin"})[0] for _ in range(45)]
    assert codes[0] == 200 and codes[-1] == 429


# -- passkeys, with a software authenticator ---------------------------------------------------

class Authenticator:
    def __init__(self):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.cred_id = os.urandom(16)
        self.count = 0

    def _cose(self):
        n = self.key.public_key().public_numbers()
        return cbor2.dumps({1: 2, 3: -7, -1: 1, -2: n.x.to_bytes(32, "big"), -3: n.y.to_bytes(32, "big")})

    def _client(self, kind, challenge, origin):
        return json.dumps({"type": kind, "challenge": challenge, "origin": origin, "crossOrigin": False}).encode()

    def create(self, opts, origin):
        rp = hashlib.sha256(opts["rp"]["id"].encode()).digest()
        auth = rp + bytes([0x45]) + struct.pack(">I", self.count) + b"\0" * 16 + \
            struct.pack(">H", len(self.cred_id)) + self.cred_id + self._cose()       # UP | UV | AT
        cd = self._client("webauthn.create", opts["challenge"], origin)
        att = cbor2.dumps({"fmt": "none", "attStmt": {}, "authData": auth})
        cid = jose.b64e(self.cred_id)
        return {"id": cid, "rawId": cid, "type": "public-key", "clientExtensionResults": {},
                "response": {"clientDataJSON": jose.b64e(cd), "attestationObject": jose.b64e(att), "transports": ["internal"]}}

    def get(self, opts, origin, rp_id):
        self.count += 1
        auth = hashlib.sha256(rp_id.encode()).digest() + bytes([0x05]) + struct.pack(">I", self.count)
        cd = self._client("webauthn.get", opts["challenge"], origin)
        sig = self.key.sign(auth + hashlib.sha256(cd).digest(), ec.ECDSA(hashes.SHA256()))
        cid = jose.b64e(self.cred_id)
        return {"id": cid, "rawId": cid, "type": "public-key", "clientExtensionResults": {},
                "response": {"clientDataJSON": jose.b64e(cd), "authenticatorData": jose.b64e(auth),
                             "signature": jose.b64e(sig), "userHandle": None}}


def test_passkey_invite_then_sign_in(node):
    n = node()
    origin, rp_id = f"http://{n.host}", "team.localhost"
    tok = FileStore().create_invite("member", "local", 1)
    a = Authenticator()
    b = n.browser()
    st, _, raw = b.req("POST", "/auth/passkey/options", {"purpose": "register"})
    assert st == 401                                                                        # no invite, no account
    b.req("GET", f"/auth/invite/{tok}")
    o = json.loads(b.req("POST", "/auth/passkey/options", {"purpose": "register", "label": "Bo"})[2])
    assert o["publicKey"]["authenticatorSelection"]["userVerification"] == "required"
    st, _, raw = b.req("POST", "/auth/passkey/register", {"flow": o["flow"], "credential": a.create(o["publicKey"], origin),
                                                          "display_name": "Bo"})
    assert st == 200 and json.loads(raw)["next"] == "/chat"
    uid = json.loads(b.req("GET", "/api/info")[2])["user"]
    assert FileStore().user(uid)["name"] == "Bo"
    # a new browser signs in with the passkey alone
    b2 = n.browser()
    o = json.loads(b2.req("POST", "/auth/passkey/options", {"purpose": "signin"})[2])
    st, _, raw = b2.req("POST", "/auth/passkey/signin", {"flow": o["flow"], "credential": a.get(o["publicKey"], origin, rp_id)})
    assert st == 200 and json.loads(b2.req("GET", "/api/info")[2])["user"] == uid
    # a reused challenge (the flow is single use) and a signature from another key are refused
    st, _, _ = b2.req("POST", "/auth/passkey/signin", {"flow": o["flow"], "credential": a.get(o["publicKey"], origin, rp_id)})
    assert st == 400
    o = json.loads(b2.req("POST", "/auth/passkey/options", {"purpose": "signin"})[2])
    forged = Authenticator()
    forged.cred_id = a.cred_id
    st, _, _ = b2.req("POST", "/auth/passkey/signin", {"flow": o["flow"], "credential": forged.get(o["publicKey"], origin, rp_id)})
    assert st == 401
    # a passkey made for another site is refused
    o = json.loads(b2.req("POST", "/auth/passkey/options", {"purpose": "signin"})[2])
    st, _, _ = b2.req("POST", "/auth/passkey/signin", {"flow": o["flow"],
                                                       "credential": a.get(o["publicKey"], "https://evil.example", "evil.example")})
    assert st == 401


def test_the_machine_itself_reaches_the_team_page_without_signing_in(home):
    """On 127.0.0.1 the dashboard port answers the team page with the launch key alone, also before
    the node is served to a team."""
    n = TeamNode(home)
    try:
        n.start(serve=False)
        st, _, raw = n.local("GET", "/team")
        assert st == 200 and b"not served to a team yet" in raw
        assert n.local("POST", "/auth/team", {"op": "invite", "role": "owner", "days": 1})[0] == 409
        config.save({"public_url": "https://brahma.example.com", "listen": f"127.0.0.1:{free_port()}",
                     "behind_proxy": True})
        assert n.again()["serving"]
        st, _, raw = n.local("POST", "/auth/team", {"op": "invite", "role": "owner", "days": 1})
        assert st == 200 and json.loads(raw)["link"].startswith("https://brahma.example.com/auth/invite/")
        assert FileStore().invites()[0]["by"] == "local"
    finally:
        n.stop()


def test_chat_page_for_members_and_owners():
    owner_links = '<div class="links">' + "".join(
        f'<a href="{p}">{n}</a>' for p, n in
        [("/viz", "Live view"), ("/network", "Network"), ("/explore", "Explorer"), ("/graph", "Model graph"),
         ("/marketplace", "Marketplace"), ("/operator", "Operator"),
         ("/", "Mesh dashboard")]) + "</div>"
    assert owner_links in pages.render("/chat"), "the chat page's owner links changed"
    m, o, here = pages.render("/chat", {"role": "member"}), pages.render("/chat", {"role": "owner"}), pages.render("/chat")
    assert 'href="/account"' in m and 'href="/viz"' not in m and 'href="/team"' not in m
    assert 'href="/account"' in o and 'href="/team"' in o and 'href="/viz"' in o
    assert 'href="/account"' not in here


def test_public_url_rules():
    assert config.check_public_url("https://Brahma.Example.com/") == "https://brahma.example.com"
    assert config.check_public_url("http://team.localhost:8443") == "http://team.localhost:8443"
    for bad in ("http://brahma.example.com", "https://x.com/path", "ftp://x", "https://u:p@x.com"):
        with pytest.raises(config.ConfigError):
            config.check_public_url(bad)


def test_a_bad_team_setup_is_refused_and_named(home, node):
    n = node()
    config.save({"public_url": "https://brahma.example.com", "listen": f"127.0.0.1:{free_port()}"})
    with pytest.raises(RuntimeError, match="tls_cert and tls_key"):
        n.again()
    config.save({"public_url": "https://brahma.example.com", "listen": f"0.0.0.0:{free_port()}", "behind_proxy": True})
    with pytest.raises(RuntimeError, match="loopback"):
        n.again()


# -- service tokens (the help bot calling POST /api/chat) ------------------------------------

def test_service_token_store_rules(home):
    s = FileStore()
    tok, rec = s.create_service_token("help-bot", "local", days=30)
    assert tok.startswith("bst_") and rec["scope"] == "chat" and tok not in open(s.path).read()   # hash only
    assert s.service_token(tok)["id"] == rec["id"] and s.service_tokens()[0]["last_used"]
    assert s.service_token(tok[:-1] + ("A" if tok[-1] != "A" else "B")) is None
    assert s.service_token("x" * 47) is None and s.service_token(None) is None
    with pytest.raises(StoreError):
        s.create_service_token("help-bot", "local")                             # one token per name
    with pytest.raises(StoreError):
        s.create_service_token(" ", "local")
    s.revoke_service_token("help-bot")
    assert s.service_token(tok) is None and s.service_tokens() == []
    old, _ = s.create_service_token("old", "local", days=1)
    d = json.load(open(s.path))
    for v in d["service_tokens"].values():
        v["expires"] = time.time() - 1
    json.dump(d, open(s.path, "w"))
    assert FileStore().service_token(old) is None                               # expired


def test_service_token_reaches_the_chat_and_nothing_else(home, node):
    n = node()
    tok, rec = FileStore().create_service_token("help-bot", "local")
    b = n.browser()
    bearer = {"Authorization": f"Bearer {tok}"}
    st, hd, _ = b.req("POST", "/api/chat", {}, headers=bearer, origin=False)   # a server: no Origin, no Referer
    assert st == 200 and hd["content-type"] == "text/event-stream"             # the front's chat, as the token's account
    assert b.req("POST", "/api/chat?x=1", {}, headers=bearer, origin=False)[0] == 200
    for m, p in (("GET", "/chat"), ("GET", "/api/chats"), ("POST", "/api/chats"), ("POST", "/api/attach/preview"),
                 ("GET", "/settings"), ("POST", "/api/models/switch"), ("POST", "/api/capabilities"),
                 ("GET", "/api/connectors"), ("POST", "/auth/team"), ("GET", "/team"),
                 ("GET", "/account"), ("POST", "/auth/logout"), ("GET", "/")):
        assert b.req(m, p, {} if m == "POST" else None, headers=bearer, origin=False)[0] == 403, p
    # a token never borrows a browser's session: a wrong token with an owner's cookie is still refused
    s = FileStore()
    owner = s.create_user("owner", "Ada")
    b.jar[SESSION_COOKIE] = s.create_session(owner["id"], "google", "1.2.3.4", "ua", days=1)
    assert b.req("GET", "/settings", headers={"Authorization": "Bearer bst_" + "x" * 43}, origin=False)[0] == 401
    assert b.req("GET", "/settings", headers=bearer, origin=False)[0] == 403
    assert b.req("GET", "/settings", origin=False)[0] == 200                    # the cookie alone still works
    b.jar.clear()
    assert b.req("POST", "/api/chat", {}, headers={"Authorization": f"Basic {tok}"}, origin=False)[0] == 401
    assert n.browser("evil.example").req("POST", "/api/chat", {}, headers=bearer, origin=False)[0] == 403
    FileStore().revoke_service_token(rec["id"])
    assert b.req("POST", "/api/chat", {}, headers=bearer, origin=False)[0] == 401
    codes = [b.req("POST", "/api/chat", {}, headers={"Authorization": f"Bearer bst_{i:043d}"}, origin=False)[0]
             for i in range(25)]
    assert codes[0] == 401 and codes[-1] == 429                                 # guessing is throttled
    log = open(os.path.join(config.auth_dir(), "signin.log")).read()
    assert "service_token_refused" in log and "service_token_out_of_scope" in log and tok not in log


async def test_service_token_chat_is_the_fronts_and_mesh_needs_the_owner(home):
    """Through the real dashboard: a service token's chat reaches the front's chat, which keeps the
    owner's camera, room microphone, voice, connected accounts and attachments out of it
    (chatapi/page.rs and its tests), and refuses mesh mode the owner did not allow."""
    import asyncio
    from brahma import dashboard
    from test_media import FakeCoord
    rport, dport = free_port(), free_port()
    host = f"team.localhost:{rport}"
    config.save({"public_url": f"http://{host}", "listen": f"127.0.0.1:{rport}"})
    tok, _ = FileStore().create_service_token("help-bot", "local")
    dash = dashboard.Dashboard(FakeCoord(), dport)
    await dash.start()
    try:
        assert dash.front is not None
        msgs = [{"role": "system", "content": "docs"}, {"role": "user", "content": "how do I install?"}]
        body = {"messages": msgs, "eyes": True, "ambient": True, "speak": True, "voice_input": True,
                "connectors": [{"connector_id": "gmail", "uri": "x"}],
                "attachments": [{"name": "a.txt", "data": "aGk="}]}
        st, _, raw = await asyncio.to_thread(Browser(rport, host).req, "POST", "/api/chat", body,
                                             {"Authorization": f"Bearer {tok}"}, "application/json", False)
        assert st == 200 and b"data: " in raw
        body["privacy_mode"] = "mesh"                                           # the owner did not allow it
        st, _, _ = await asyncio.to_thread(Browser(rport, host).req, "POST", "/api/chat", body,
                                           {"Authorization": f"Bearer {tok}"}, "application/json", False)
        assert st == 403
    finally:
        await dash.stop()
    with pytest.raises(OSError):                                                # the team listener closed with it
        Browser(rport, host).req("GET", "/auth/login")


def test_a_write_in_the_same_clock_tick_is_still_seen(home):
    # FileStore._load (brahma/auth/store.py, on main since 3e194a6b) compares the file's bytes, not
    # its mtime, so a write the CLI makes within the filesystem's timestamp granularity is still seen
    # by the running node. os.utime pins the mtime back, so this passes only if the check does not
    # rely on the mtime: with an mtime-only check the node would keep its stale copy.
    node = FileStore()                                   # the running node's copy
    node.create_invite("member", "local", 1)
    t = os.stat(node.path).st_mtime_ns
    token = FileStore().create_invite("owner", "cli", 2)    # the CLI, a moment later
    os.utime(node.path, ns=(t, t))                       # the same file time, as on a coarse clock
    inv = node.invite(token)
    assert inv is not None and inv["role"] == "owner"    # the CLI's invite, not a stale entry


def test_a_revoked_token_is_noticed_within_one_mtime_tick(tmp_path):
    """Another process revokes a token in the same mtime tick the node last read the store in (a
    coarse filesystem clock): the node still sees the revocation."""
    path = str(tmp_path / "accounts.json")
    tok, rec = FileStore(path).create_service_token("help-bot", "local")
    node = FileStore(path)
    assert node.service_token(tok) is not None
    before = os.stat(path).st_mtime_ns
    FileStore(path).revoke_service_token(rec["id"])
    os.utime(path, ns=(before, before))                 # the same tick, as on a coarse clock
    assert node.service_token(tok) is None
