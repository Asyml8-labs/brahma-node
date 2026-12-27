# SPDX-License-Identifier: AGPL-3.0-only
"""Federation as the node keeps it: node keys, the allowlist and public-mode CLI, what a federated
session may call, probation and the Sybil caps, network-aware placement, and real node processes that
meet only through the federation port or the public pool. The handshake, records, sessions, the public
pool and the relays run in the node's front: native/dataplane/tests/federation.rs, publicnet.rs and
relay.rs test them."""
import argparse
import asyncio
import importlib
import json
import os
import signal
import socket
import subprocess
import sys
import types

import pytest

from brahma import config, identity
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.routing import RoutingClient
from brahma.membership import FederationFront
from brahma.rpc import LISTENER_HEADER, SESSION_HEADER, SESSION_KEY_HEADER, control, lan_channel
from osmodes import has_mode
from tinymodel import write_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# -- identity ----------------------------------------------------------------------------

def test_key_is_generated_once_private_and_names_the_node(tmp_path):
    a = identity.load_or_create(str(tmp_path))
    b = identity.load_or_create(str(tmp_path))
    assert a.key == b.key and identity.valid_key(a.key)
    assert has_mode(tmp_path / identity.KEY_FILE, 0o600)
    assert a.key_id == identity.key_id(a.key) and len(a.key_id) == 32
    assert 1000 <= a.ring_id < 61000 and a.ring_id == identity.ring_id(a.key)
    assert identity.verify(a.key, a.sign(b"x"), b"x") and not identity.verify(a.key, a.sign(b"x"), b"y")


def test_tls_certificate_is_bound_to_the_identity(tmp_path):
    a = identity.load_or_create(str(tmp_path / "a"))
    b = identity.load_or_create(str(tmp_path / "b"))
    key_pem, cert = identity.tls_material(a, str(tmp_path / "a"))
    assert identity.bound_key(cert) == a.key
    assert identity.tls_material(a, str(tmp_path / "a")) == (key_pem, cert)      # kept, so pins survive restarts
    assert has_mode(tmp_path / "a" / identity.TLS_KEY_FILE, 0o600)
    assert identity.bound_key(identity.make_tls(b)[1]) == b.key != a.key


@pytest.mark.parametrize("bad", ["other key", "garbage"])
def test_tls_material_replaces_a_key_file_that_is_not_the_certificates(tmp_path, bad):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    a = identity.load_or_create(str(tmp_path / "a"))
    identity.tls_material(a, str(tmp_path / "a"))
    with open(tmp_path / "a" / identity.TLS_KEY_FILE, "wb") as f:
        f.write(identity.make_tls(a)[0] if bad == "other key" else b"not a key")
    key_pem, cert2 = identity.tls_material(a, str(tmp_path / "a"))
    key = serialization.load_pem_private_key(key_pem, password=None)
    spki = key.public_key().public_bytes(serialization.Encoding.DER,
                                         serialization.PublicFormat.SubjectPublicKeyInfo)
    assert spki == identity._spki(x509.load_pem_x509_certificate(cert2))      # a pair TLS can serve
    assert identity.bound_key(cert2) == a.key


# -- allowlist CLI -----------------------------------------------------------------------

def _cli(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    return importlib.reload(cli)


def test_peer_allowlist_cli_and_node_args(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(tmp_path / "m"), lan=True, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off", federation_port=0, public_host="mesh.example",
                                    zone="home"))
    cfg = json.load(open(cli.CONFIG))
    ident = identity.load_or_create(cli.HOME)
    assert cfg["key"] == ident.key and cfg["node_id"] == ident.ring_id          # id derived from the key
    assert "--federation-port" not in cli.node_argv(cfg)                        # no peers: LAN only, as before
    capsys.readouterr()
    cli.main(["id"])
    out = capsys.readouterr()
    assert out.out.strip() == ident.key and f"mesh.example:{cli.FEDERATION_PORT}" in out.err

    peer = identity.load_or_create(str(tmp_path / "peer")).key
    cli.main(["peer", "add", "198.51.100.7:47102", peer])
    for bad in (["peer", "add", "198.51.100.7", peer], ["peer", "add", "h:1", "nothex"],
                ["peer", "add", "h:1", ident.key], ["peer", "remove", "f" * 64]):
        with pytest.raises(SystemExit):
            cli.main(bad)
    capsys.readouterr()
    cli.main(["peer", "list"])
    assert capsys.readouterr().out.split() == [peer, "198.51.100.7:47102"]
    cfg = json.load(open(cli.CONFIG))
    assert has_mode(cli.CONFIG, 0o600)
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--identity-home") + 1] == cli.HOME and argv[argv.index("--placement") + 1] == "board"
    assert argv[argv.index("--public-host") + 1] == "mesh.example" and argv[argv.index("--zone") + 1] == "home"
    cli.main(["peer", "remove", peer])
    assert json.load(open(cli.CONFIG))["peers"] == {}
    with pytest.raises(SystemExit):
        cli.main(["peer", "add", "198.51.100.7:47102", peer, "31337"])
    assert "peer_ids" not in json.load(open(cli.CONFIG))


def test_old_config_without_key_gets_one_and_keeps_its_id(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    os.makedirs(cli.HOME)
    cli.save_config({"node_id": 31337, "mesh_key": "k"})
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(tmp_path / "m"), lan=False, key=None, port=47101,
                                    dashboard_port=8077, cache_pct=25, model_graph="off"))
    cfg = json.load(open(cli.CONFIG))
    assert cfg["node_id"] == 31337 and cfg["key"] == identity.load_or_create(cli.HOME).key


# -- handshake between two nodes ---------------------------------------------------------


def test_join_public_cli_and_node_args(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(tmp_path / "m"), lan=False, key=None, port=None, dashboard_port=None,
                                    cache_pct=None, model_graph="off"))           # --local-only
    private = cli.node_argv(json.load(open(cli.CONFIG)))
    assert "--public" not in private and "--federation-port" not in private    # default: private, as before
    with pytest.raises(SystemExit):
        cli.main(["join"])
    seed = identity.load_or_create(str(tmp_path / "seed")).key
    cli.main(["join", "--public", "--seed", f"{seed}@8.8.8.8:47102"])
    cfg = json.load(open(cli.CONFIG))
    assert cfg["public"] and cfg["seeds"] == [f"{seed}@8.8.8.8:47102"] and cfg["coordinator"]
    argv = cli.node_argv(cfg)
    assert "--public" in argv and argv[argv.index("--seed") + 1] == f"{seed}@8.8.8.8:47102"
    assert argv[argv.index("--federation-bind") + 1] == "0.0.0.0"
    assert argv[argv.index("--bind-host") + 1] == "127.0.0.1"                  # the LAN port stays local
    assert "--identity-home" in argv and argv[argv.index("--placement") + 1] == "board"
    cli.main(["init", "--relay-port", "47103"])
    argv = cli.node_argv(json.load(open(cli.CONFIG)))
    assert argv[argv.index("--relay-port") + 1] == "47103" and "--public" in argv     # init keeps other flags
    cli.main(["init", "--private"])
    assert "--public" not in cli.node_argv(json.load(open(cli.CONFIG)))


def test_seed_node_implies_public(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(tmp_path / "m"), lan=None, key=None, port=None, dashboard_port=None,
                                    cache_pct=None, model_graph="off"))
    cli.main(["init", "--seed-node"])
    argv = cli.node_argv(json.load(open(cli.CONFIG)))
    assert "--public" in argv and "--seed-node" in argv
    cli.main(["init", "--private"])
    cfg = json.load(open(cli.CONFIG))
    assert not cfg["public"] and not cfg["seed_node"] and "--seed-node" not in cli.node_argv(cfg)


# -- placement (admission into the view: native/dataplane/tests/membership.rs; zones and Sybil caps:
#    native/dataplane/tests/placement.rs) -------------------------------------------------------


async def test_tokens_prefer_close_vertices():
    async def fetch(eid):
        return (1, [2, 50])
    rc = RoutingClient(1, fetch)
    rc.set_hosts([(1, 1, 1.0, None, True, None, 0, 1.0, False), (2, 1, 1.0, None, True, None, 0, 1.0, False),
                  (50, 99, 1.0, 40.0, False, None, 0, 1.0, False)])
    picks = [(await rc.resolve("e"))[0] for _ in range(400)]
    assert picks.count(2) > 10 * picks.count(50)


# -- probation and Sybil caps ------------------------------------------------------------

def test_probation_reads_the_verifiers_reputation():
    """One reputation: verification events move a public key through probation (P2's hook)."""
    from brahma import verify
    rep = verify.Reputation(probation_checks=3, probation_s=0, probation_weight=0.1)
    assert rep.tier("k") == "probation" and rep.traffic_weight("k") == 0.1
    for _ in range(10):
        rep.record("k", "uptime")                              # being up is not a check
    assert rep.tier("k") == "probation"
    for _ in range(3):
        rep.record("k", "ok")                                  # verified expert calls
    assert rep.tier("k") == "trusted" and rep.traffic_weight("k") == 1.0
    rep.record("k", "integrity_fail")
    assert rep.tier("k") == "barred" and rep.traffic_weight("k") == 0.0
    slow = verify.Reputation(probation_checks=1, probation_s=3600)
    slow.record("n", "ok")
    assert slow.tier("n") == "probation"                       # too new, however good
    v = verify.Verifier(verify.Policy(probation_s=7, probation_weight=0.2), verify.Reputation(),
                        key_of=lambda h: ("k", True))
    assert (v.rep.probation_s, v.rep.probation_weight) == (7, 0.2)   # the policy sets both


def test_probation_scales_a_public_peers_share():
    from brahma.node import ShardNode
    fake = type("N", (), {})()
    from brahma import verify
    fake.reputation = verify.Reputation(probation_weight=0.1)
    info = {"key": "k", "capacity": 4.0, "public": True}
    ShardNode._probation(fake, info)
    assert info["capacity"] == 0.4 and info["claimed_capacity"] == 4.0 and info["reputation"] == "probation"
    for _ in range(3):
        fake.reputation.record("k", "mismatch")               # verification failures bar the key
    with pytest.raises(PermissionError, match="barred"):
        ShardNode._probation(fake, {"key": "k", "capacity": 1.0, "public": True})


def test_the_fronts_public_decision_puts_a_peer_on_probation():
    """Who is in the public pool is decided in the front (mybrahma::admit: the record, the owner's
    `brahma peer add --public`, public mode for an untrusted key); the node scales and caps those."""
    import types
    from brahma import verify
    from brahma.node import ShardNode
    admitted = {}
    fake = types.SimpleNamespace(node_id=1, federated=admitted, discovery=types.SimpleNamespace(peers={}),
                                 trust=types.SimpleNamespace(keys=lambda: frozenset({"friend"})),
                                 reputation=verify.Reputation(probation_weight=0.1), _coord_refused=set(),
                                 verifier=types.SimpleNamespace(check_release=lambda n, r: None,
                                                                refresh=lambda on: None))
    fake._probation = lambda info: ShardNode._probation(fake, info)
    ShardNode._admit_peer(fake, {"node_id": 7, "key": "s", "capacity": 4.0, "public": True})
    assert admitted[7]["capacity"] == 0.4 and admitted[7]["reputation"] == "probation"
    ShardNode._admit_peer(fake, {"node_id": 8, "key": "friend", "capacity": 4.0, "public": False})
    assert admitted[8]["capacity"] == 4.0 and "reputation" not in admitted[8]


# -- two real node processes joined only by federation -----------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_two_node_processes_mesh_over_the_federation_port(tmp_path):
    """Separate multicast ports and keys, so the two nodes can only meet through the handshake."""
    homes = [tmp_path / "a", tmp_path / "b"]
    keys = [identity.load_or_create(str(h)).key for h in homes]
    ids = [identity.ring_id(k) for k in keys]
    lan, fed, dash = [_free_port() for _ in homes], [_free_port() for _ in homes], _free_port()
    for i, h in enumerate(homes):
        # The member (b) follows a far coordinator only if its owner marked that peer trusted.
        (h / "config.json").write_text(json.dumps({"peers": {keys[1 - i]: f"127.0.0.1:{fed[1 - i]}"},
                                                   "trusted": [keys[0]] if i == 1 else []}))
    model = write_model(tmp_path / "model", layers=4, experts=32)      # 4 layers: the zone plan can give each site some
    procs = []

    def spawn(i):
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(ids[i]), "--port", str(lan[i]),
               "--data-dir", str(tmp_path / "data"), "--dashboard-port", str(dash), "--profile-disk-mb", "8",
               "--model-dir", model,
               "--placement", "board", "--identity-home", str(homes[i]), "--federation-port", str(fed[i]),
               "--zone", f"site-{i}"] + (["--coordinator"] if i == 0 else [])
        env = {**os.environ, "BRAHMA_MCAST_PORT": str(46000 + (os.getpid() + 500 * i) % 1000),
               "BRAHMA_CLUSTER_KEY": f"k{i}"}
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(tmp_path / f"n{i}.log", "w"),
                                      stderr=subprocess.STDOUT))

    async def wait(done):
        st = None
        for _ in range(120):
            try:
                st = await control(s, "state", timeout=5)
                if done(st):
                    return st
            except Exception:
                pass
            await asyncio.sleep(0.5)
        pytest.fail(f"no federated mesh; last state nodes={st and st['nodes']}")

    spawn(0)
    ch = lan_channel(f"127.0.0.1:{lan[0]}", "k0")
    s = pb_grpc.ClusterMeshServiceStub(ch)
    try:
        await wait(lambda st: st["experts"] and all(st["experts"].values()))      # coordinator placed everything
        spawn(1)
        st = await wait(lambda st: len(st["nodes"]) == 2 and all(n.get("status") for n in st["nodes"])
                        and {h for hs in st["experts"].values() for h in hs} == set(ids))
        assert {n["node_id"]: n["board"] for n in st["nodes"]}[ids[1]] == config.INTERNET_BOARD
        b = await control(s, "bench", {"prompts": ["def return"], "sessions": 1, "max_new": 2}, timeout=120)
        assert b["ok"] == 1                       # tokens reached experts on the federated node
    finally:
        await ch.close()
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            p.wait(timeout=20)


async def test_node_processes_find_each_other_and_experts_through_the_pool(tmp_path):
    """A seed and two public nodes, each its own private mesh (own mesh key and multicast port).
    They learn of each other through the seed and peer exchange, and find which node hosts an
    expert through the DHT. None of them is in another's mesh."""
    homes = [tmp_path / n for n in ("seed", "a", "b")]
    keys = [identity.load_or_create(str(h)).key for h in homes]
    lan, fed = [_free_port() for _ in homes], [_free_port() for _ in homes]
    model = write_model(tmp_path / "model", name="tiny")
    procs = []
    for i, h in enumerate(homes):
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(identity.ring_id(keys[i])),
               "--port", str(lan[i]), "--data-dir", str(tmp_path / f"data{i}"), "--dashboard-port", str(_free_port()),
               "--profile-disk-mb", "8", "--coordinator", "--identity-home", str(h), "--federation-port", str(fed[i]),
               "--public", "--public-interval", "1", "--model-dir", model] + (["--seed-node"] if i == 0 else [])
        env = {**os.environ, "BRAHMA_MCAST_PORT": str(47500 + (os.getpid() + 300 * i) % 1000),
               "BRAHMA_CLUSTER_KEY": f"pk{i}", "BRAHMA_PUBLIC_ALLOW_PRIVATE": "1",
               "BRAHMA_SEEDS": "" if i == 0 else f"{keys[0]}@127.0.0.1:{fed[0]}"}
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(tmp_path / f"n{i}.log", "w"),
                                      stderr=subprocess.STDOUT))
    chans = [lan_channel(f"127.0.0.1:{p}", f"pk{i}") for i, p in enumerate(lan)]
    stubs = [pb_grpc.ClusterMeshServiceStub(c) for c in chans]
    try:
        last = None
        for _ in range(120):
            try:
                peers = [await control(s, "public_peers", timeout=5) for s in stubs]
                last = [p["verified"] for p in peers]
                if all(p["verified"] == 2 for p in peers):
                    break
            except Exception:
                pass
            await asyncio.sleep(0.5)
        else:
            pytest.fail(f"public nodes did not find each other: verified={last}")
        st = await control(stubs[2], "telemetry", timeout=5)
        hosted = st["hosted"]
        assert hosted
        # One wall-clock budget on every platform. A slow or timed-out lookup is retried, not fatal, and
        # the wait can't stretch to trials x call timeout (240 x 20 s once read as a 2.5 h Windows hang).
        loop, r = asyncio.get_running_loop(), None
        deadline = loop.time() + 120
        rounds = int(os.environ.get("BRAHMA_DHT_DIAG_ROUNDS", "0"))
        if rounds > 0:
            latencies = []
            provider_counts = []
            misses = 0
            for round_num in range(rounds):
                start = loop.time()
                try:
                    r = await control(stubs[1], "public_find", {"item": f"tiny:{hosted[0]}"}, timeout=10)
                except Exception as e:
                    r = e
                elapsed = loop.time() - start
                providers = []
                if isinstance(r, Exception):
                    provider_count = 0
                else:
                    providers = r.get("providers", [])
                    provider_count = len(providers)
                latencies.append(elapsed)
                provider_counts.append(provider_count)
                if keys[2] not in [p["key"] for p in providers]:
                    misses += 1
                print(f"DHT round {round_num + 1}: elapsed={elapsed:.3f}s providers={provider_count}")
            sorted_lat = sorted(latencies)
            median = sorted_lat[len(sorted_lat) // 2] if len(sorted_lat) % 2 == 1 else (sorted_lat[len(sorted_lat)//2-1] + sorted_lat[len(sorted_lat)//2])/2
            print(f"DHT summary: min={min(latencies):.3f}s median={median:.3f}s max={max(latencies):.3f}s misses={misses}")
        while loop.time() < deadline:
            try:
                r = await control(stubs[1], "public_find", {"item": f"tiny:{hosted[0]}"}, timeout=10)
                if keys[2] in [p["key"] for p in r["providers"]]:
                    break
            except Exception as e:
                r = e
            await asyncio.sleep(0.5)
        else:
            pytest.fail(f"DHT did not find node b's expert in 120 s: {r!r}")
        st_a = await control(stubs[1], "state", timeout=5)
        assert {n["node_id"] for n in st_a["nodes"]} == {identity.ring_id(keys[1])}    # pool != mesh
    finally:
        for c in chans:
            await c.close()
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            p.wait(timeout=20)


# -- what a federated session may call (node.FEDERATED_OPS and friends) -----------------------

def _control_node(coordinator: bool):
    from brahma.node import ShardNode
    calls = []

    class Fed:
        open_ops: set = set()
        session_key = staticmethod(FederationFront.session_key)

        def trusted(self, key):
            return key == "KC"

    class Coord:
        OPS = {"renew", "route_get", "routes_all", "assign", "ingest", "set_plasticity",
               "reset_all_stats", "state"}

        async def handle(self, op, p):
            calls.append(op)
            return {"op": op}

    class N:
        public = None
        federation = Fed()
        members = {1: {"coordinator": True, "key": "KC"}, 2: {"key": "KS"}, 9: {}}
        federated = {1: {"key": "KC"}, 2: {"key": "KS"}}
        _authorize_federated = ShardNode._authorize_federated
        _session_caller = ShardNode._session_caller
        _followed_coordinator = ShardNode._followed_coordinator
        telemetry = lambda self, view="full": {"peer": {"reduced": True}, "untrusted": {"untrusted": True}}[view]
        trust = types.SimpleNamespace(trusted=lambda nid: nid == 1)     # the owner marked KC trusted

        async def op_telemetry(self, p):
            return {"pid": 1, "network": {"gateway": "192.168.1.1"}}

        async def op_hibernate(self, p):
            calls.append("hibernate")
            return {}
    n = N()
    n.coordinator = Coord() if coordinator else None
    n.hosted, n.expertd = {}, None
    return n, calls


SESSION_KEYS = {"t-coord": "KC", "t-stranger": "KS"}       # the sessions the front holds


class _Ctx:
    """A bridged call's context: on the federation port, with the session token the caller sent and,
    when the front holds that session, the key it stamps (SESSION_KEY_HEADER)."""

    def __init__(self, token=None, peer="ipv4:203.0.113.9:4000"):
        self.md, self._peer = [], peer
        if token:
            self.md = [(SESSION_HEADER, token), (LISTENER_HEADER, "federation")]
            if token in SESSION_KEYS:
                self.md.append((SESSION_KEY_HEADER, SESSION_KEYS[token]))

    def invocation_metadata(self):
        return self.md

    def peer(self):
        return self._peer


def _ctl(n, op, body, token=None):
    from brahma.generated import cluster_mesh_pb2 as pb
    from brahma.node import ShardNode
    r = asyncio.run(ShardNode.Control(n, pb.ControlRequest(op=op, json=json.dumps(body)), _Ctx(token)))
    return r.ok, (json.loads(r.json) if r.ok else r.error)


def test_federated_sessions_reach_only_the_federated_ops():
    n, calls = _control_node(coordinator=True)
    for op in ("assign", "ingest", "set_plasticity", "reset_all_stats", "state"):
        ok, err = _ctl(n, op, {}, token="t-coord")
        assert not ok and "PermissionError" in err, op
    assert calls == []
    assert not _ctl(n, "renew", {"node_id": 1}, token="t-stranger")[0]       # someone else's id
    assert _ctl(n, "renew", {"node_id": 2}, token="t-stranger") == (True, {"op": "renew"})
    assert _ctl(n, "route_get", {"expert_id": "L0.E0"}, token="t-stranger")[0]
    assert not _ctl(n, "renew", {"node_id": 2}, token="bogus")[0]
    assert _ctl(n, "set_plasticity", {}) == (True, {"op": "set_plasticity"})  # LAN callers are not restricted
    # session ops from anyone but the coordinator this node follows are refused (its placement ops:
    # brahma-expertd's gate, hosting.rs placement_from_a_federated_session_only_from_the_followed_coordinator)
    n, calls = _control_node(coordinator=False)
    for tok in ("t-stranger", "bogus"):
        ok, err = _ctl(n, "hibernate", {}, token=tok)
        assert not ok and "coordinator this node follows" in err
    assert _ctl(n, "hibernate", {}, token="t-coord")[0] and calls == ["hibernate"]
    assert _ctl(n, "telemetry", {}, token="t-stranger") == (True, {"untrusted": True})
    assert _ctl(n, "telemetry", {}, token="t-coord") == (True, {"reduced": True})
    assert "network" in _ctl(n, "telemetry", {})[1]


