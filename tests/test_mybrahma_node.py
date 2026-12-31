# SPDX-License-Identifier: AGPL-3.0-only
"""WP3, the node side of the Mybrahma app (docs/design/mybrahma-app.md, "Node (3)" acceptance tests).

Everything runs against tests/mybrahma_mock.py, a local mock mothership that follows docs/mybrahma-api.md;
nothing here calls a live endpoint. Activation and pairing run in Python against the mock in process; the
heartbeat, unpair and evict run in brahma-expertd (native/dataplane/src/mybrahma), one
`brahma-expertd mybrahma HOME` per call, over HTTP to the mock on 127.0.0.1. The agent's loop and mesh-key
rules (pacing, LAN hand-over, replays, rekeys, lost replies) are tested in native/dataplane/src/mybrahma/
tests.rs. The startup-sound test is not here: assets/sounds/ is not on the plan/mybrahma-app branch yet, so
package 3 skipped that item (see the PR).
"""
from __future__ import annotations

import io
import json
import os
import time
import types
from contextlib import redirect_stdout

import pytest
from cryptography.hazmat.primitives.asymmetric import ed25519

from brahma import controlclient, identity, netmap
from brahma.auth import jose
from brahma.mybrahma import agent as mb_agent, api, cert, globe, profile, web
from brahma.mybrahma.agent import Agent, AgentError
from brahma.mybrahma.store import DIRECTORY
from mybrahma_mock import Mothership, score, tier
from osmodes import has_mode
from brahma import pages

HERE = os.path.dirname(__file__)
OLD_MESH = "old-mesh-key-" + "ab" * 16
needs_bin = pytest.mark.skipif(controlclient.find_binary() is None,
                               reason="brahma-expertd not built (cargo build in native/; or set BRAHMA_EXPERTD)")


class Clock:
    def __init__(self, t: float | None = None):
        self.t = float(int(time.time())) if t is None else t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def ms(monkeypatch):
    """The mock, served on 127.0.0.1 for brahma-expertd. Its clock stays within the mothership's five
    minutes of the real one: brahma-expertd signs with the real time."""
    clock = Clock()
    m = Mothership(clock=clock)
    m.clock_obj = clock
    m.start()
    monkeypatch.setenv(cert.ENV_KEYS, json.dumps([m.jwk]))
    monkeypatch.setenv(api.ENV_URL, m.url())
    monkeypatch.delenv("BRAHMA_SIDECAR", raising=False)
    yield m
    m.stop()


def fast_profile(name, tz="Europe/Berlin", **kw):
    return lambda: {"os": "Linux", "device": name, "cpu": "Test CPU", "cores": 8, "threads": 16, "ram_gb": 32.0,
                    "cpu_bench_s": 0.02, "disk_read_mb_s": 1500.0, "tz": tz, **kw}


def make(ms, tmp_path, name, tz="Europe/Berlin", **kw) -> Agent:
    home = tmp_path / name
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"mesh_key": OLD_MESH, "node_id": 1}))
    return Agent(str(home), transport=ms.transport, clock=ms.clock_obj, profile_fn=fast_profile(name, tz, **kw))


def mesh_key(a: Agent) -> str:
    return json.load(open(os.path.join(a.home, "config.json")))["mesh_key"]


def account(ms, tmp_path, *names, contribution=False):
    key = ms.issue_key()
    first = make(ms, tmp_path, names[0])
    first.activate(key, url=ms.url(), contribution=contribution)
    out = [first]
    for n in names[1:]:
        a = make(ms, tmp_path, n)
        a.pair(first.pairing_link()["link"], url=ms.url())
        out.append(a)
    for a in out:
        a.heartbeat()
    return out


def fetch_directory(a: Agent) -> None:
    """What the node's loop fetches when the Network page asks (brahma-expertd)."""
    doc = a.client().directory()
    a.store.save_signed(DIRECTORY, {"jws": doc["jws"], "kid": doc.get("kid"), "at": int(a.now())})


# -- wire format and crypto ------------------------------------------------------------------------

def test_signing_strings_and_pairing_token_follow_the_contract(tmp_path):
    ident = identity.load_or_create(str(tmp_path))
    assert api.challenge_text("pair", "c.1.d", ident.key) == f"mybrahma-pair-v1\nc.1.d\n{ident.key}".encode()
    body = b'{"online":true}'
    t = api.request_text("node-heartbeat", "POST", 1764000000, body)
    assert t.decode().split("\n")[:4] == ["mybrahma-request-v1", "node-heartbeat", "POST", "1764000000"]
    h = api.signed_headers(ident, "node-heartbeat", "POST", 1764000000, body)
    assert h["x-brahma-ts"] == "1764000000" and identity.verify(h["x-brahma-node"], h["x-brahma-sig"], t)
    sub = identity.load_or_create(str(tmp_path / "new")).key
    tok = api.pairing_token(ident, sub, lifetime_s=3600, now=1764000000)
    hdr, claims = jose.verify(tok, jose.key_to_jwk(ident.private), ("EdDSA",))
    assert hdr["typ"] == "mybrahma-pair+jwt" and claims["aud"] == "mybrahma-pair" and claims["iss"] == ident.key
    assert claims["exp"] - claims["iat"] == 600 and claims["sub"] == sub and 16 <= len(claims["jti"]) <= 64
    assert api.token_from_link(api.PAIR_LINK + tok) == tok and api.token_from_link(tok) == tok
    with pytest.raises(ValueError):
        api.token_from_link("mybrahma://pair?token=nope")
    with pytest.raises(ValueError):
        api.check_url("http://mothership.example/functions/v1")       # plain http only for this machine


def test_score_and_tier_are_the_specs_formula():
    """The mock mothership's copy of the formula (tests/test_mybrahma_backend.py checks the SQL one)."""
    p = {"cpu_bench_s": 0.15, "disk_read_mb_s": 500, "ram_gb": 16}          # a Pi 5: 0.5 + 0.15 + 0.15
    assert score(p) == 0.8 and tier(0.8, True, "linux") == "none"
    big = {"cpu_bench_s": 0.01, "disk_read_mb_s": 5000, "ram_gb": 128, "gpu": "RTX", "accel_mem_gb": 24,
           "up_mbps": 500}                    # every term capped: 0.5*15 + 0.15*4 + 0.15*4 + 0.1*1.5 + 0.1*4
    assert score(big) == 9.25 and tier(9.25, True, "windows") == "gold"
    assert score({**big, "gpu": None}) == 9.1                         # no accelerator named: accel 0
    assert tier(2.0, True, "macos") == "silver" and tier(4.0, True, "linux") == "gold"
    assert tier(9.0, False, "linux") == "none" and tier(9.0, True, "ipados") == "none"
    assert profile.clean({"ram_gb": 1e9, "cpu": "x" * 200, "junk": 1, "battery": True}) == \
        {"ram_gb": 4096, "cpu": "x" * 80, "battery": True}
    assert profile.changed({"disk_free_gb": 100.0, "os": "Linux"}, {"disk_free_gb": 105.0, "os": "Linux",
                                                                   "tz": "UTC"}) == {"tz": "UTC"}


def test_real_profile_has_the_fields_the_mothership_records(tmp_path):
    p = profile.collect(str(tmp_path), benchmarks=False)
    for k in ("os", "os_version", "arch", "threads", "cores", "ram_gb", "disk_free_gb"):
        assert k in p, k
    assert set(p) <= set(profile.STRINGS) | set(profile.BOUNDS) | {"battery"}
    assert not any("." in str(v) and str(v).count(".") == 3 and str(v)[0].isdigit() for v in p.values()), \
        "no IP addresses in the profile"


def test_location_off_sends_no_timezone(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    monkeypatch.delenv("BRAHMA_GEO", raising=False)
    assert profile.collect(str(tmp_path), benchmarks=False)["tz"] == "Europe/Berlin"
    for off in ("off", " OFF ", "none", "0", "no"):
        monkeypatch.setenv("BRAHMA_GEO", off)
        assert profile.collect(str(tmp_path), benchmarks=False)["tz"] == "off"
        assert netmap.shared_timezone() is None and netmap.locate() is None      # the install report, the mesh


@needs_bin
def test_turning_location_off_takes_the_city_off_the_directory(ms, tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "Europe/Berlin")
    monkeypatch.delenv("BRAHMA_GEO", raising=False)
    a = Agent(str(tmp_path), transport=ms.transport, clock=ms.clock_obj,
              profile_fn=lambda: profile.collect(str(tmp_path), benchmarks=False))
    (tmp_path / "config.json").write_text(json.dumps({"mesh_key": OLD_MESH}))
    a.activate(ms.issue_key(), url=ms.url())
    a.heartbeat()
    assert ms.nodes[a.ident.key]["profile"]["tz"] == "Europe/Berlin"
    monkeypatch.setenv("BRAHMA_GEO", "off")
    a.heartbeat()
    assert ms.nodes[a.ident.key]["profile"]["tz"] == "off" and netmap.locate("", tz="off") is None


# -- activation and pairing ------------------------------------------------------------------------

def test_a_key_with_a_typo_is_refused_without_a_network_call(ms, tmp_path):
    a = make(ms, tmp_path, "A")
    key = ms.issue_key()
    typo = key[:-3] + ("1" if key[-3] != "1" else "2") + key[-2:]
    with pytest.raises(AgentError) as e:
        a.activate(typo, url=ms.url())
    assert e.value.code == "typo" and ms.calls == [] and not a.activated()


def test_activation_stores_an_owner_only_certificate_and_works_once(ms, tmp_path):
    a = make(ms, tmp_path, "A")
    key = ms.issue_key()
    r = a.activate(key, url=ms.url(), contribution=True)
    assert r["ok"] and r["node"]["tier"] == "gold" and a.activated()
    d = os.path.join(a.home, "mybrahma")
    assert has_mode(d, 0o700)
    for f in ("certificate.jws", "state.json"):
        assert has_mode(os.path.join(d, f), 0o600), f
    claims = cert.check_certificate(a.store.certificate(), a.ident.key)
    assert claims["acct"] == a.store.state()["account"] and claims["iss"] == "mybrahma-node-ca"
    assert a.status()["certificate"] == "certified"
    b = make(ms, tmp_path, "B")
    with pytest.raises(AgentError) as e:
        b.activate(key, url=ms.url())
    assert e.value.code == "already_used" and not b.activated()
    with pytest.raises(AgentError) as e:
        a.activate(ms.issue_key(), url=ms.url())
    assert e.value.code == "activated"


@needs_bin
def test_after_activation_the_mothership_has_ip_name_hardware_network_speed_score_tier(ms, tmp_path):
    a = Agent(str(tmp_path), transport=ms.transport, clock=ms.clock_obj,
              profile_fn=lambda: {**profile.collect(str(tmp_path), benchmarks=False),
                                  "cpu_bench_s": 0.03, "disk_read_mb_s": 800.0})
    (tmp_path / "config.json").write_text(json.dumps({"mesh_key": OLD_MESH}))
    a.activate(ms.issue_key(), url=ms.url(), name="Sunil's laptop", contribution=True)
    a.speed_test()
    a.heartbeat()
    row = ms.nodes[a.ident.key]
    assert row["ip"] == "127.0.0.1" and row["name"] == "Sunil's laptop" and row["platform"] == profile.platform_name()
    for k in ("os", "cpu", "threads", "cores", "ram_gb", "disk_free_gb", "cpu_bench_s", "disk_read_mb_s",
              "rtt_ms", "down_mbps", "up_mbps"):
        assert k in row["profile"], k
    assert row["score"] == score(row["profile"]) and row["tier"] in ("gold", "silver", "none")
    assert a.store.state()["node"]["score"] == row["score"]


@needs_bin
def test_a_second_device_pairs_by_qr_and_is_green_on_both_globes(ms, tmp_path):
    a, b = account(ms, tmp_path, "A", "B")
    other = account(ms, tmp_path, "Helper", contribution=True)[0]          # another account's gold helper
    for x in (a, b):
        x.heartbeat()
        fetch_directory(x)
    assert {d["name"] for d in a.store.state()["devices"]} == {"A", "B"}

    def globe_of(x):
        m = {"self": "n1", "nodes": [{"id": "n1", "tier": "self", "member": True}], "counts": {}}
        return globe.decorate(m, x)
    for x, y in ((a, b), (b, a)):
        m = globe_of(x)
        pts = [n for n in m["nodes"] if n.get("directory")]
        mine = [n for n in pts if n["colour"] == "own"]
        assert len(mine) == 1 and mine[0]["title"] == f"{y.store.state()['node']['name']} ({identity.ring_id(y.ident.key)})"
        assert mine[0]["device"]["public_key"] == y.ident.key                 # selectable: Unpair / Evict
        assert [n["colour"] for n in pts if n not in mine] == ["gold"]
        assert m["nodes"][0]["colour"] == "own" and m["mybrahma"]["activated"]
    assert other.status()["node"]["tier"] == "gold"
    # a bound pairing token works only for the device named in it
    c, d = make(ms, tmp_path, "C"), make(ms, tmp_path, "D")
    bound = a.pairing_link(sub=c.ident.key)["link"]
    with pytest.raises(AgentError) as e:
        d.pair(bound, url=ms.url())
    assert e.value.code == "invalid_token"
    c.pair(bound, url=ms.url())
    with pytest.raises(AgentError) as e:
        d.pair(bound, url=ms.url())                                                    # and only once
    assert e.value.code == "invalid_token"


@needs_bin
def test_device_limit_is_reported_plainly(ms, tmp_path):
    xs = account(ms, tmp_path, "A", "B", "C", "D", "E")
    f = make(ms, tmp_path, "F")
    with pytest.raises(AgentError) as e:
        f.pair(xs[0].pairing_link()["link"], url=ms.url())
    assert e.value.code == "device_limit" and "Unpair one" in str(e.value)


@needs_bin
def test_a_copied_certificate_fails_on_another_machine(ms, tmp_path):
    (a,) = account(ms, tmp_path, "A")
    thief = identity.load_or_create(str(tmp_path / "thief"))
    stolen = a.store.certificate()
    assert cert.status(stolen, a.ident.key)[0] == "certified"
    assert cert.status(stolen, thief.key)[0] == "invalid"
    st, _ = cert.status(stolen, thief.key)
    assert st == "invalid"            # a public peer showing it gets untrusted work (native/dataplane/src/mybrahma)
    assert globe.classify({"tier": "www", "member": True, "public": True, "mb_status": st}) == "grey"
    # a copied home without the identity key can't heartbeat as that node either
    bad = Agent(str(tmp_path / "thief"), transport=ms.transport, clock=ms.clock_obj, profile_fn=fast_profile("T"))
    os.makedirs(os.path.join(bad.home, "mybrahma"), exist_ok=True)
    bad.store.save_certificate(stolen)
    bad.store.save_state({**a.store.state()})
    with pytest.raises(AgentError) as e:
        bad.heartbeat()
    assert e.value.code == "unknown_node"


# -- heartbeat, renewal, an unreachable mothership ----------------------------------------------------

def test_a_page_showing_the_devices_asks_again_once_the_list_is_a_minute_old(ms, tmp_path):
    """Desk paired from Laptop, and Laptop's Settings kept saying it was the only device,
    because the list came only with the 15-minute heartbeat. (The heartbeat it wakes: mybrahma/tests.rs.)"""
    a = make(ms, tmp_path, "Laptop")
    a.activate(ms.issue_key(), url=ms.url())
    a.store.update(last_try=int(ms.now()))
    asked = []
    a.front = lambda req, timeout: asked.append(req) or {"ok": True}
    node = types.SimpleNamespace(mybrahma=a)
    for _ in range(12):                                    # Settings asks every 5 seconds
        assert web.route(FakeHandler("/api/mybrahma"), "get", node)
        ms.clock_obj.t += 5
    assert asked == []                                     # and the mothership is left alone for a minute
    ms.clock_obj.t += 1
    assert web.route(FakeHandler("/api/mybrahma"), "get", node)
    assert asked == [{"action": "wake"}]
    globe.decorate({"nodes": []}, a)                       # the Network page's map asks the same way
    assert asked[1:] == [{"action": "wake", "directory": True}, {"action": "wake"}]


@needs_bin
def test_a_heartbeat_refused_as_too_soon_is_not_shown_as_an_error(ms, tmp_path):
    a, _ = account(ms, tmp_path, "Desk", "Laptop")
    ms.fn_node_heartbeat = lambda *x: (429, {"error": "rate_limited"})
    with pytest.raises(AgentError):
        a.heartbeat()
    assert a.status()["last_error"] is None and len(a.status()["devices"]) == 2


@needs_bin
def test_an_unreachable_mothership_never_stops_the_node_and_renewal_brings_it_back(ms, tmp_path):
    """Spec: with the mothership unreachable for longer than the certificate's life the node keeps working;
    it turns grey on others' maps, and back when renewal succeeds."""
    (a,) = account(ms, tmp_path, "A")
    ms.down = True
    with pytest.raises(AgentError) as e:
        a.heartbeat()
    assert e.value.code == "unreachable" and a.activated()
    later = ms.clock_obj.t + 8 * 86400                     # past the 7-day certificate
    seen = {"tier": "www", "member": True, "public": True}
    st, _ = cert.status(a.store.certificate(), a.ident.key, None, later)
    assert st == "expired" and globe.classify({**seen, "mb_status": st}) == "grey"
    # the backend as built refuses to renew a lapsed certificate (Spec issues in the PR) ...
    ms.down = False
    ms.nodes[a.ident.key]["cert_exp"] = ms.now() - 1
    with pytest.raises(AgentError) as e:
        a.heartbeat()
    assert e.value.code == "expired" and a.activated() and a.status()["last_error"] == "expired"
    # ... the spec's behaviour, renewal on the next heartbeat, turns it blue again
    ms.renew_after_lapse = True
    a.heartbeat()
    st, _ = cert.status(a.store.certificate(), a.ident.key, None, ms.now())
    assert st == "certified" and globe.classify({**seen, "mb_status": st, "mb_tier": "none"}) == "blue"


@needs_bin
def test_a_node_clock_two_minutes_slow_accepts_its_certificate_and_the_signed_lists(ms, tmp_path):
    a, = account(ms, tmp_path, "A")
    slow = ms.now() - 120
    assert cert.check_certificate(a.store.certificate(), a.ident.key, now=slow)
    for fn, typ in ((ms.fn_directory, api.TYP_DIRECTORY), (ms.fn_revocations, api.TYP_REVOCATIONS)):
        doc = fn("GET", {}, {}, b"", None, "127.0.0.1")[1]      # iat is the mothership's now, 120 s ahead
        assert cert.check_list(doc, typ, now=slow)["iss"] == api.CA_ISSUER


@needs_bin
def test_a_wifi_link_gives_a_token_only_that_device_can_use_once_and_for_ten_minutes(ms, tmp_path, monkeypatch):
    """The account half of a link both owners approved on the LAN (node.py _lan_link; the session is lanmesh.rs)."""
    from brahma.node import ShardNode
    monkeypatch.setenv(api.ENV_URL, ms.url())
    (a,) = account(ms, tmp_path, "a")
    b, c, d = (make(ms, tmp_path, n) for n in "bcd")

    def ask(agent, op, **p):
        return ShardNode._lan_link(types.SimpleNamespace(mybrahma=agent), op, p)

    assert "Activate this device first" in ask(b, "front_link_token", key=c.ident.key)["why"]
    token = ask(a, "front_link_token", key=b.ident.key)["token"]
    assert "why" in ask(c, "front_pair", token=token) and not c.activated(), "made for b's key, no use to c"
    assert ask(b, "front_pair", token=token) == {"ok": True} and b.activated()
    a.heartbeat()
    assert {x["public_key"] for x in a.devices()} == {a.ident.key, b.ident.key}
    assert "already activated" in ask(b, "front_pair", token=token)["why"]

    late = ask(a, "front_link_token", key=d.ident.key)["token"]
    ms.clock_obj.t += 601
    assert ask(d, "front_pair", token=late) == {
        "why": "The approval ran out before it was used. Link the devices again."}
    assert not d.activated()
    assert ask(None, "front_pair", token=late) == {"why": "Mybrahma is off on this node"}


@needs_bin
def test_a_device_whose_certificate_lapsed_pairs_again_into_its_own_row(ms, tmp_path):
    a, b = account(ms, tmp_path, "A", "B")
    (x,) = account(ms, tmp_path, "X")
    with pytest.raises(AgentError) as e:
        b.pair(a.pairing_link()["link"], url=ms.url())
    assert e.value.code == "activated"                     # a live device doesn't re-enrol
    ms.nodes[b.ident.key]["cert_exp"] = ms.now() - 1
    b.store.update(mesh_key_ts=123)
    with pytest.raises(AgentError) as e:
        b.heartbeat()
    assert e.value.code == "expired"
    with pytest.raises(AgentError) as e:
        b.pair(x.pairing_link()["link"], url=ms.url())
    assert e.value.code == "node_exists"                   # another account can't take it over
    b.pair(a.pairing_link()["link"], url=ms.url())
    b.heartbeat()
    assert b.cert_status()[0] == "certified" and b.store.state()["mesh_key_ts"] == 123
    assert ms.nodes[b.ident.key]["acct"] == ms.nodes[a.ident.key]["acct"]


@needs_bin
def test_a_crash_while_enrolling_keeps_the_new_certificate_and_the_old_state(ms, tmp_path):
    """The new certificate is written before anything old is removed: a failed state write leaves a lapsed
    device activated on the new certificate, not stranded with its pairing used up."""
    a, b = account(ms, tmp_path, "A", "B")
    ms.nodes[b.ident.key]["cert_exp"] = ms.now() - 1
    with pytest.raises(AgentError):
        b.heartbeat()                                      # expired
    old_cert = b.store.certificate()

    def full_disk(d):
        raise OSError("disk full")
    b.store.save_state = full_disk
    with pytest.raises(OSError):
        b.pair(a.pairing_link()["link"], url=ms.url())
    del b.store.save_state
    assert b.store.certificate() != old_cert and b.activated() and b.cert_status()[0] == "certified"


# -- the activation screen -------------------------------------------------------------------------

class FakeHandler:
    def __init__(self, path, body=None):
        self.path = path
        raw = json.dumps(body).encode() if body is not None else b""
        self.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
        self.rfile = io.BytesIO(raw)
        self.wfile = io.BytesIO()
        self.status, self.sent = None, {}
        self.close_connection = False

    def send_response(self, s):
        self.status = s

    def send_header(self, k, v):
        self.sent[k] = v

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue())


@needs_bin
def test_the_app_shows_activation_first_and_never_again_until_unpaired(ms, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_SIDECAR", "1")              # the Mybrahma app runs the node as its sidecar
    a = make(ms, tmp_path, "A")
    node = types.SimpleNamespace(mybrahma=a)
    assert web.page_redirect("/chat", node) == "/activate"       # the pages' gate (brahma/pages.py)
    assert web.page_redirect("/activate", node) is None and "Activation key" in pages.render("/activate")
    h = FakeHandler("/api/mybrahma/activate", {"key": "MB1-not-a-key"})
    a.client = lambda url=None: api.Client(ms.url(), ms.transport, clock=ms.clock_obj)
    assert web.route(h, "post", node) and h.status == 400 and h.json()["error"] == "typo"
    h = FakeHandler("/api/mybrahma/activate", {"key": ms.issue_key(), "contribution": False})
    assert web.route(h, "post", node) and h.status == 200 and h.json()["status"]["activated"]
    for path in ("/chat", "/settings", "/network", "/"):
        assert web.page_redirect(path, node) is None, path    # the pages are served as usual
    assert web.page_redirect("/activate", node) == "/chat"
    ms.clock_obj.t += 30 * 86400                           # a lapsed certificate doesn't bring the screen back
    assert web.page_redirect("/chat", node) is None
    # unpaired from another device: back to the activation screen, with the reason
    b = make(ms, tmp_path, "B")
    ms.clock_obj.t -= 30 * 86400
    b.pair(a.pairing_link()["link"], url=ms.url())
    b.unpair("A")
    with pytest.raises(AgentError):
        a.heartbeat()
    assert web.page_redirect("/chat", node) == "/activate"
    h = FakeHandler("/api/mybrahma")
    web.route(h, "get", node)
    assert h.json()["notice"]["mode"] == "unpair" and h.json()["notice"]["by_name"] == "B"
    assert not os.path.exists(os.path.join(a.home, "mybrahma", "certificate.jws"))
    assert mesh_key(a) != OLD_MESH                          # it left the account's LAN mesh


def test_a_key_by_email_from_the_app_and_the_command_line(ms, tmp_path, monkeypatch):
    from brahma import cli
    asked = []

    def fn_app_key(method, query, headers, raw, body, ip):
        asked.append(body)
        if body.get("action") != "verify":
            return (200, {"ok": True, "step": "verify"}) if body["full_name"] else (400, {"error": "name"})
        return (200, {"ok": True, "key": "used"}) if body["pin"] == "123456" else (400, {"error": "pin_wrong"})
    ms.fn_app_key = fn_app_key
    a = make(ms, tmp_path, "A")
    a.client = lambda url=None: api.Client(ms.url(), ms.transport, clock=ms.clock_obj)
    node = types.SimpleNamespace(mybrahma=a)

    def post(body):
        h = FakeHandler("/api/mybrahma/get-key", body)
        assert web.route(h, "post", node)
        return h.status, h.json()
    assert post({"email": " ada@example.org ", "name": "Ada"})[0] == 200
    assert asked[0] == {"email": "ada@example.org", "full_name": "Ada"}
    assert post({"email": "ada@example.org"}) == (409, {"error": "name", "message": "Enter your name."})
    assert "isn't right" in post({"email": "ada@example.org", "code": "000000"})[1]["message"]
    out = post({"email": "ada@example.org", "code": "123456"})[1]
    assert out["key"] == "used" and "Add a device" in out["message"]
    ms.fn_app_key = lambda *a: (429, {"error": "app_busy"})        # any refusal it doesn't know: the website
    assert "mybrahma.com" in post({"email": "ada@example.org", "name": "Ada"})[1]["message"]
    ms.fn_app_key = fn_app_key

    # the desktop app's way in: one JSON request on stdin, one JSON answer
    monkeypatch.setattr(cli, "_mybrahma_agent", lambda: a)

    def ask(q):
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(q)))
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main(["get-key", "--json"])
        return json.loads(out.getvalue())
    assert ask({"email": "ada@example.org", "name": "Ada", "code": ""}) == {}
    assert ask({"email": "ada@example.org", "code": "1"}) == {"error": "That code isn't right. Check the email and try again."}
    assert ask({"email": "ada@example.org", "code": "123456"})["key"] == "used"
    replies = iter(["Ada", "123456"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(replies))
    out = io.StringIO()
    with redirect_stdout(out):
        cli.main(["get-key", "ada@example.org"])
    assert "Add a device" in out.getvalue()


def test_an_install_sh_node_has_no_activation_gate(ms, tmp_path):
    a = make(ms, tmp_path, "A")
    node = types.SimpleNamespace(mybrahma=a)
    assert not web.gate_on({}) and not web.route(FakeHandler("/chat"), "get", node)
    assert web.gate_on({"activation_gate": True})


# -- unpair, evict, mesh keys -------------------------------------------------------------------------

@needs_bin
def test_evict_replaces_the_mesh_key_on_every_remaining_device_offline_ones_included(ms, tmp_path):
    """The evicting device's LAN hand-over (and why a LAN key waits for a heartbeat) is tested in
    native/dataplane/src/mybrahma/tests.rs; here the relay carries the key, as for an offline device."""
    from brahma import meshtls
    a, b, c, d = account(ms, tmp_path, "A", "B", "C", "D")
    restarted = []
    a.on_mesh_key = restarted.append
    r = a.evict("C")
    assert r["target"]["status"] == "evicted" and r["mesh_keys_stored"] == 2 and restarted == ["evict"]
    new = mesh_key(a)
    assert new != OLD_MESH and len(new) == 48
    meshtls.check_custom_key(new)                           # strong enough to stand in for the LAN CA key
    # B and D were offline: each picks the key up at its next heartbeat, and acknowledges it
    for x in (b, d):
        x.heartbeat()
        assert mesh_key(x) == new and x.ident.key in ms.blobs
        assert x.store.state()["mesh_key_from"] == a.ident.key
        x.heartbeat()
        assert x.ident.key not in ms.blobs                  # acknowledged: the relay dropped it
    # C is out: its certificate is revoked, and its old key no longer passes the LAN
    with pytest.raises(AgentError) as e:
        c.heartbeat()
    assert e.value.code == "unpaired" and not c.activated() and mesh_key(c) not in (OLD_MESH, new)
    assert c.store.notice()["mode"] == "evict"
    assert c.ident.key in cert.revoked_set(a.client().revocations(), ms.now())
    # (beacons signed with the old key fail the new key's HMAC in the front: membership.rs's rogue node)
    assert meshtls.ca_private_key(new).private_numbers() != meshtls.ca_private_key(OLD_MESH).private_numbers()


@needs_bin
def test_two_evictions_in_a_row_both_replace_the_mesh_key(ms, tmp_path):
    """Through the binary, on the real clock. Two evictions in the same second (the second key is
    stamped past the first, not refused as a replay) are tested on a clock that stands still:
    native/dataplane/src/mybrahma/tests.rs two_evictions_in_the_same_second_both_replace_the_mesh_key."""
    a, b, c, d = account(ms, tmp_path, "A", "B", "C", "D")
    restarted = []
    a.on_mesh_key = restarted.append
    a.evict("C")
    k1, ts1 = mesh_key(a), a.store.state()["mesh_key_ts"]
    a.evict("D")
    k2, ts2 = mesh_key(a), a.store.state()["mesh_key_ts"]
    assert k1 != OLD_MESH and k2 != k1 and ts2 > ts1 and restarted == ["evict", "evict"]
    b.heartbeat()                                           # the receiver takes the second key too
    assert mesh_key(b) == k2


@needs_bin
def test_an_evict_whose_new_key_cannot_be_saved_says_so(ms, tmp_path):
    a, b, c = account(ms, tmp_path, "A", "B", "C")
    os.remove(os.path.join(a.home, "config.json"))
    with pytest.raises(AgentError) as e:
        a.evict("C")
    assert e.value.code == "mesh_key_not_saved" and "went through" in str(e.value)


def test_the_node_restarts_for_a_mesh_key_the_cli_replaced(ms, tmp_path, monkeypatch):
    a = make(ms, tmp_path, "A")
    restarted = []
    a.on_mesh_key = restarted.append
    node = types.SimpleNamespace(mybrahma=a, cfg=types.SimpleNamespace(cluster_key=OLD_MESH))
    monkeypatch.setattr("brahma.models_api.restart_pending", lambda: bool(restarted))
    h = FakeHandler("/api/mybrahma/reload", {})
    assert web.route(h, "post", node) and h.status == 200 and h.json()["restarting"] is False
    assert restarted == []                                  # still on the key it started with: nothing to do
    cfg = json.load(open(os.path.join(a.home, "config.json")))
    (tmp_path / "A" / "config.json").write_text(json.dumps({**cfg, "mesh_key": "8" * 48}))
    h = FakeHandler("/api/mybrahma/reload", {})
    assert web.route(h, "post", node) and h.json()["restarting"] is True and restarted == ["cli"]


@needs_bin
def test_unpair_and_unregistering_the_only_device(ms, tmp_path):
    key = ms.issue_key()
    a, b = make(ms, tmp_path, "A"), make(ms, tmp_path, "B")
    a.activate(key, url=ms.url())
    b.pair(a.pairing_link()["link"], url=ms.url())
    with pytest.raises(AgentError) as e:
        a.evict("A")
    assert e.value.code == "invalid_request"
    with pytest.raises(AgentError) as e:
        a.unpair("nobody")
    assert e.value.code == "unknown_node"
    r = a.unpair(b.ident.key[:12])                           # by ID prefix; names work too
    assert r["target"]["status"] == "unpaired" and mesh_key(a) == OLD_MESH     # unpair keeps the mesh key
    # a device can unpair itself while another remains; the key stays spent
    c = make(ms, tmp_path, "C")
    c.pair(a.pairing_link()["link"], url=ms.url())
    c.unpair("self")
    assert not c.activated() and c.store.notice()["by"] == "self"
    with pytest.raises(AgentError) as e:
        c.activate(key, url=ms.url())
    assert e.value.code == "already_used"
    # the only device leaves too, and its key brings it back
    a.unpair("self")
    assert not a.activated() and a.store.notice()["by"] == "self" and mesh_key(a) != OLD_MESH
    a.activate(key, url=ms.url())
    assert a.activated() and [d["public_key"] for d in a.devices(refresh=True)] == [a.ident.key]


@needs_bin
def test_the_only_device_stays_registered_when_the_mothership_has_no_key_for_it(ms, tmp_path):
    a, = account(ms, tmp_path, "A")
    for k in ms.keys.values():
        k["status"] = "revoked"
    with pytest.raises(AgentError) as e:
        a.unpair("self")
    assert e.value.code == "last_device" and "stays registered" in str(e.value)
    assert a.activated() and mesh_key(a) == OLD_MESH


@needs_bin
def test_an_admin_eviction_is_answered_by_one_device_with_a_new_key(ms, tmp_path):
    a, b, c = account(ms, tmp_path, "A", "B", "C")
    ms.admin_evict(c.ident.key)
    first, second = sorted((a, b), key=lambda x: x.ident.key)
    second.heartbeat()                                     # its turn comes 30 minutes later
    assert mesh_key(second) == OLD_MESH and ms.accounts[ms.nodes[a.ident.key]["acct"]]["rekey"]
    first.heartbeat()
    assert mesh_key(first) != OLD_MESH and ms.accounts[ms.nodes[a.ident.key]["acct"]]["rekey"] is None
    second.heartbeat()
    assert mesh_key(second) == mesh_key(first)


def test_the_cli_and_the_node_share_one_state_lock(tmp_path):
    from brahma.mybrahma.store import Store
    import threading
    node, cli = Store(str(tmp_path)), Store(str(tmp_path))      # one per process
    node.save_state({"n": 0})
    held = threading.Event()

    def bump_slowly():
        with node.lock:
            n = node.state()["n"]
            held.set()
            time.sleep(0.3)
            node.update(n=n + 1)
    th = threading.Thread(target=bump_slowly)
    th.start()
    held.wait(5)
    with cli.lock:
        cli.update(n=cli.state()["n"] + 1)
    th.join()
    assert cli.state()["n"] == 2                            # neither change is lost


def test_a_device_name_that_is_not_text_is_read_as_text(ms, tmp_path):
    a = make(ms, tmp_path, "A")
    a.client = lambda url=None: api.Client(ms.url(), ms.transport, clock=ms.clock_obj)
    h = FakeHandler("/api/mybrahma/activate", {"key": ms.issue_key(), "name": 5})
    assert web.route(h, "post", types.SimpleNamespace(mybrahma=a)) and h.status == 200
    assert ms.nodes[a.ident.key]["name"] == "5"


# -- mesh admission ---------------------------------------------------------------------------------

@needs_bin
def test_a_malformed_ca_key_in_the_environment_is_skipped_not_fatal(ms, tmp_path, monkeypatch):
    (a,) = account(ms, tmp_path, "A")
    monkeypatch.setenv(cert.ENV_KEYS, json.dumps([{"kty": "OKP"}, {"kty": "OKP", "crv": "Ed25519"}, ms.jwk]))
    assert len(cert.ca_keys()) == 1 and a.cert_status()[0] == "certified"


def test_an_untrusted_peer_stays_unplaceable_in_the_leaders_view():
    """Once a follower's own lease on a public peer lapses, the leader's view is all it has: the view must
    carry `work`, or the peer would host experts there."""
    from brahma import membership as federation
    # the front's view keeps `work` (views_keep_the_record_fields_routing_reads, membership.rs)
    view = {"1": {"host": "a", "port": 1, "capacity": 1.0}, "2": {"host": "b", "port": 2, "capacity": 1.0,
                                                                "work": "untrusted"}}
    members = {int(k): federation.clean_member(v) for k, v in view.items()}
    assert members[2]["work"] == "untrusted" and "work" not in members[1]      # what ShardNode._on_view reads


def test_mothership_calls_never_follow_a_redirect(ms):
    """A 3xx (to http, say) is a refusal: the signed request is never sent on."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    hits = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()
        do_POST = do_GET

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = api.Client(f"http://127.0.0.1:{srv.server_address[1]}")
        for call in (c.directory, lambda: c.challenge("activate")):
            with pytest.raises(api.MothershipError) as e:
                call()
            assert e.value.status == 302
        assert not any("elsewhere" in h for h in hits) and len(hits) == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_build_trusts_the_production_node_ca_and_knows_the_mothership(monkeypatch):
    monkeypatch.undo()                                     # drop conftest's no_production_mothership
    (k,) = cert.NODE_CA_KEYS
    assert set(k) == {"kty", "crv", "x", "kid"} and (k["kty"], k["crv"]) == ("OKP", "Ed25519")
    ed25519.Ed25519PublicKey.from_public_bytes(jose.b64d(k["x"]))
    assert k["kid"] == jose.thumbprint(k)
    assert "d" not in k                                    # never the private half
    assert api.base_url({}) == api.DEFAULT_URL == "https://objcclsdpubwjwmkltsr.supabase.co/functions/v1"


# -- the globe --------------------------------------------------------------------------------------

def test_globe_colours_cover_every_precedence_case():
    cases = json.load(open(os.path.join(HERE, "fixtures", "mybrahma_globe_cases.json")))["cases"]
    got = {c["name"]: globe.classify(c["row"]) for c in cases}
    assert got == {c["name"]: c["colour"] for c in cases}
    assert {c["colour"] for c in cases} == set(globe.COLOURS)       # every colour is reached


def test_a_device_in_the_mesh_and_the_directory_is_drawn_once():
    """Three Macs were drawn as "Your node 4". The one on the LAN was also drawn from the directory."""
    keys = {n: c * 64 for n, c in (("Studio", "a"), ("Io", "b"), ("Phobos", "c"))}
    devices = [{"k": f"k-{n}", "public_key": pk, "name": n, "this": n == "Studio"} for n, pk in keys.items()]
    directory = {"nodes": [{"k": d["k"], "a": "a-me", "online": True} for d in devices]
                 + [{"k": "k-x", "a": "a-x", "tier": "silver", "online": True, "platform": "windows"}]}
    agent = types.SimpleNamespace(
        store=types.SimpleNamespace(state=lambda: {"directory": {"a": "a-me", "k": "k-Studio"}, "devices": devices}),
        status=lambda: {"devices": devices}, want_directory=lambda: None, want_devices=lambda: None,
        directory=lambda: directory)
    m = globe.decorate({"nodes": [
        {"id": "n1", "node_id": identity.ring_id(keys["Studio"]), "tier": "self", "member": True},
        {"id": "n2", "node_id": identity.ring_id(keys["Io"]), "tier": "lan", "member": True}]}, agent)
    assert m["colours"]["own"] == 3 and m["colours"]["silver"] == 1 and len(m["nodes"]) == 4
    io = next(n for n in m["nodes"] if n["id"] == "n2")
    assert io["device"]["title"] == f"Io ({io['node_id']})"                             # the mesh's node, with the device's name
    assert [n["k"] for n in m["nodes"] if n.get("directory")] == ["k-Phobos", "k-x"]


def test_the_globe_clusters_past_2000_points():
    own = {"k": "k-self", "a": "a-me"}
    nodes = [{"k": "k-self", "a": "a-me", "tier": "gold", "online": True, "place": None}]
    nodes += [{"k": f"k-own{i}", "a": "a-me", "tier": "none", "online": True, "place": None} for i in range(3)]
    zones = ["Europe/Berlin", "Asia/Kolkata", "America/New_York", "Australia/Sydney"]
    nodes += [{"k": f"k{i}", "a": f"a{i}", "tier": ("gold", "silver", "none")[i % 3], "online": i % 2 == 0,
               "place": {"tz": zones[i % 4], "lat": 10.0 + i % 4, "lon": 20.0 + i % 4}} for i in range(4000)]
    rows = globe.directory_points({"nodes": nodes, "clusters": [{"place": {"tz": "Africa/Lagos", "lat": 6.5,
                                                                          "lon": 3.4}, "count": 40, "gold": 2,
                                                                "silver": 9, "online": 31}]},
                                  own, {"k-own0": "Phone"}, room=globe.MAX_POINTS - 5)
    assert len(rows) <= globe.MAX_POINTS - 5
    assert not any(r.get("k") == "k-self" for r in rows)                       # this node is drawn by the mesh
    assert [r["colour"] for r in rows[:3]] == ["own"] * 3 and rows[0]["title"] == "Phone"
    clusters = [r for r in rows if r.get("cluster")]
    singles = [r for r in rows if not r.get("cluster")]
    assert clusters and sum(c["cluster"] for c in clusters) + len(singles) - 3 == 4000 + 40
    assert singles[3]["colour"] == "gold"                                       # helpers drawn first
    assert len(globe.directory_points({"nodes": nodes[:100]}, own, {}, room=2000)) == 99


# -- the CLI ------------------------------------------------------------------------------------------

@needs_bin
def test_cli_activate_pair_list_unpair_evict(ms, tmp_path, monkeypatch):
    """The commands over real HTTP to the mock on 127.0.0.1."""
    from brahma import cli
    ms.clock = time.time                                     # real time: urllib, and requests signed now
    monkeypatch.setattr(profile, "collect", lambda home, benchmarks=True: fast_profile(os.path.basename(home))())
    homes = {}
    for n in ("A", "B", "C", "D"):
        h = tmp_path / n
        h.mkdir()
        (h / "config.json").write_text(json.dumps({"mesh_key": OLD_MESH, "node_id": 1, "mybrahma_url": ms.url()}))
        homes[n] = str(h)

    def run(home, *argv):
        monkeypatch.setattr(cli, "HOME", home)
        monkeypatch.setattr(cli, "CONFIG", os.path.join(home, "config.json"))
        out = io.StringIO()
        with redirect_stdout(out):
            cli.main(list(argv))
        return out.getvalue()
    out = run(homes["A"], "activate", ms.issue_key())
    assert "Activated: A" in out
    link = run(homes["A"], "device", "add").strip().splitlines()[-1]
    assert link.startswith("mybrahma://pair?token=")
    assert "Paired: B" in run(homes["B"], "pair", link)
    assert "Paired: C" in run(homes["C"], "pair", run(homes["A"], "device", "add").strip().splitlines()[-1])
    assert "Paired: D" in run(homes["D"], "pair", run(homes["A"], "device", "add").strip().splitlines()[-1])
    listing = run(homes["A"], "device", "list")
    assert "Your account's devices:" in listing and "(this one)" in listing
    assert all(n in listing for n in ("A", "B", "C", "D")) and "Attached for expert hosting:" in listing
    out = run(homes["A"], "device", "evict", "C")
    assert "Evicted C" in out and "replaced" in out
    assert "No running node took it" in out and "brahma service restart" in out      # no node runs for A
    # with A's node running: the CLI's new key reaches it over its dashboard, and it restarts onto it
    import http.server
    import threading
    from brahma import models_api
    from brahma.auth import local
    restarted = []
    node_agent = Agent(homes["A"])
    node_agent.on_mesh_key = restarted.append
    node = types.SimpleNamespace(mybrahma=node_agent, cfg=types.SimpleNamespace(cluster_key=mesh_key(node_agent)))

    class Dash(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers.get(local.HEADER) == "launch-key" and web.route(self, "post", node)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Dash)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cfg = json.load(open(os.path.join(homes["A"], "config.json")))
        (tmp_path / "A" / "config.json").write_text(json.dumps({**cfg, "dashboard_port": srv.server_port}))
        monkeypatch.setattr(local, "headers", lambda port, home=None: {local.HEADER: "launch-key"})
        monkeypatch.setattr(models_api, "restart_pending", lambda: bool(restarted))
        out = run(homes["A"], "device", "evict", "D")          # the same second as the first one, often
        assert "Evicted D" in out and "the running node restarts to use it" in out
        assert restarted == ["cli"] and mesh_key(node_agent) != node.cfg.cluster_key
    finally:
        srv.shutdown()
    out = run(homes["A"], "device", "unpair", "B")
    assert "Unpaired B" in out
    assert "the key from your activation email works again" in run(homes["A"], "device", "unpair", "A")
    with pytest.raises(SystemExit, match="typo"):
        run(homes["C"], "activate", "MB1-00000-00000-00000-00000-1")


@needs_bin
def test_cli_activate_survives_a_rate_limited_speed_test(ms, tmp_path, monkeypatch):
    from brahma import cli
    ms.clock = time.time
    ms.fn_node_speedtest = lambda *a: (429, {"error": "rate_limited"})
    monkeypatch.setattr(profile, "collect", lambda home, benchmarks=True: fast_profile("A")())
    h = tmp_path / "A"
    h.mkdir()
    (h / "config.json").write_text(json.dumps({"mesh_key": OLD_MESH, "node_id": 1, "mybrahma_url": ms.url()}))
    monkeypatch.setattr(cli, "HOME", str(h))
    monkeypatch.setattr(cli, "CONFIG", str(h / "config.json"))
    out = io.StringIO()
    with redirect_stdout(out):
        cli.main(["activate", ms.issue_key()])
    assert "Activated: A" in out.getvalue() and "certificate is in" in out.getvalue()
    assert ("POST", "node-heartbeat") in ms.calls


def test_settings_and_network_pages_offer_add_unpair_and_evict():
    s = pages.render("/settings")
    for want in ("This device and your account", "Add a device", "api/mybrahma/add-device", 'data-mode="unpair"',
                 'data-mode="evict"', "api/mybrahma/remove", "Help the network", "Unregister this device?"):
        assert want in s, want
    n = pages.render("/network")
    for want in ("devButtons", "/api/mybrahma/remove", 'data-mb="evict"', "Your devices", "COL={own:", "Unregister this device?"):
        assert want in n, want
    assert "<!--MYBRAHMA" not in s


def test_one_agent_per_home():
    assert mb_agent.get("/tmp/x-home") is mb_agent.get("/tmp/x-home/")


@needs_bin
def test_heartbeat_sends_feature_use_once_and_keeps_it_until_accepted(ms, tmp_path):
    from brahma import usage
    (a,) = account(ms, tmp_path, "A")
    for f in ("chat", "chat", "search", "Bad Name!"):
        usage.bump(f, a.home)
    ms.down = True
    with pytest.raises(AgentError):
        a.heartbeat()                                      # not accepted: the batch waits for the next one
    ms.down = False
    usage.bump("explore", a.home)
    a.heartbeat()
    node = next(r for r in ms.nodes.values() if r["pk"] == a.ident.key)
    first = node["last_body"]
    assert first["usage"] == {"chat": 2, "search": 1} and len(first["usage_id"]) == 32   # the same batch again
    a.heartbeat()
    assert node["last_body"]["usage"] == {"explore": 1} and node["last_body"]["usage_id"] != first["usage_id"]
    a.heartbeat()
    assert "usage" not in node["last_body"]                 # each use sent once
    usage.set_enabled(False, a.home)
    usage.bump("chat", a.home)
    a.heartbeat()
    assert "usage" not in node["last_body"] and usage.enabled(a.home) is False
    assert json.load(open(os.path.join(a.home, "config.json")))["usage_stats"] is False


@needs_bin
def test_two_heartbeats_at_once_send_each_count_once(ms, tmp_path):
    """The running node and a CLI command heartbeat in separate processes: two Agents on one home."""
    import threading
    from brahma import usage
    (a,) = account(ms, tmp_path, "A")
    b = Agent(a.home, transport=ms.transport, clock=ms.clock_obj, profile_fn=a.profile_fn)
    usage.bump("chat", a.home)
    sent, inside, go, handle = [], threading.Event(), threading.Event(), ms.handle

    def slow(method, fn, query, headers, raw, ip):
        if fn == "node-heartbeat":
            sent.append(json.loads(raw).get("usage"))
            if len(sent) == 1:
                inside.set()
                assert go.wait(10)
        return handle(method, fn, query, headers, raw, ip)

    ms.handle = slow
    one = threading.Thread(target=a.heartbeat)
    one.start()
    try:
        assert inside.wait(10)
        usage.bump("search", a.home)                        # while the first waits for its reply
        two = threading.Thread(target=b.heartbeat)
        two.start()
        two.join(0.3)
        assert len(sent) == 1                               # the second waits
    finally:
        go.set()                                            # never leave the first heartbeat waiting
    one.join(10), two.join(10)
    assert sent == [{"chat": 1}, {"search": 1}] and usage.take(a.home) == ({}, None)


@needs_bin
def test_no_count_goes_out_once_telemetry_off_returns(ms, tmp_path):
    """Off during a heartbeat waits for it; what that heartbeat took was sent before off returned."""
    import threading
    from brahma import usage
    (a,) = account(ms, tmp_path, "A")
    usage.bump("chat", a.home)
    sent, inside, go, handle = [], threading.Event(), threading.Event(), ms.handle

    def slow(method, fn, query, headers, raw, ip):
        if fn == "node-heartbeat":
            sent.append(json.loads(raw).get("usage"))
            inside.set()
            assert go.wait(10)
        return handle(method, fn, query, headers, raw, ip)

    ms.handle = slow
    beat = threading.Thread(target=a.heartbeat)
    beat.start()
    try:
        assert inside.wait(10)
        usage.bump("search", a.home)
        off = threading.Thread(target=usage.set_enabled, args=(False, a.home))
        off.start()
        off.join(0.3)
        assert off.is_alive()                               # waits for the heartbeat in flight
    finally:
        go.set()
    beat.join(10), off.join(10)
    a.heartbeat()
    assert sent == [{"chat": 1}, None] and usage.take(a.home) == ({}, None)
