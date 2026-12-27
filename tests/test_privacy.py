# SPDX-License-Identifier: AGPL-3.0-only
"""Privacy modes and placement constraints (privacy.py): the trusted set, private routing with
local fallback, the per-operator share cap in mesh mode, and first/last-layer placement."""
import asyncio
import json
import time
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from brahma import privacy, quant
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.coordinator import Routes
from brahma.routing import RoutingClient
from routekit import FakeFront


# -- the trusted set -----------------------------------------------------------------------

def test_mode_is_private_by_default_and_typos_are_refused():
    assert privacy.mode_of(None) == privacy.mode_of("") == "private"
    assert privacy.mode_of(" Mesh ") == "mesh"
    with pytest.raises(ValueError):
        privacy.mode_of("public")


def test_operators_group_by_network_then_key():
    assert privacy.operator_of({"host": "198.51.100.7"}) == privacy.operator_of({"host": "198.51.100.200"})
    assert privacy.operator_of({"host": "198.51.100.7"}) != privacy.operator_of({"host": "198.51.101.7"})
    assert privacy.operator_of({"host": "2001:db8:1:2::5"}) == privacy.operator_of({"host": "2001:db8:1:ffff::9"})
    assert privacy.operator_of({"host": "peer.example", "key": "ab" * 32}) == "key:" + "ab" * 8


def test_layer_and_edge_helpers():
    assert privacy.layer_of("L3.E7") == 3 and privacy.layer_of("tiny:L12/attn/kv0") == 12
    assert privacy.layer_of("tok:5") is None
    assert privacy.edge_layers(24) == {0, 23} and privacy.edge_layers(24, 2) == {0, 1, 22, 23}
    assert privacy.edge_layers(24, 0) == set()


class FakeNode:
    """What privacy.Trust reads from a node: federation on, LAN beacons heard from `lan`, and a
    live handshake lease with every keyed member at the address its view entry gives."""

    def __init__(self, members, lan=(), trusted_keys=(), peers=None, node_id=1):
        self.node_id, self.members = node_id, members
        self.cfg = SimpleNamespace(identity_home="/nonexistent")
        self.conf = {"peers": peers or {k: "h:1" for k in trusted_keys}, "trusted": list(trusted_keys)}
        self.federation = object()
        self.discovery = SimpleNamespace(peers={n: dict(members.get(n, {})) for n in lan})
        self.federated = {n: {**m, "expires": time.time() + 60} for n, m in members.items() if m.get("key")}

    def _config(self):
        return self.conf


def test_trusted_set_is_this_node_its_lan_and_marked_peers():
    k_trusted, k_other = "aa" * 32, "bb" * 32
    members = {1: {}, 2: {}, 3: {}, 50: {"key": k_trusted, "host": "198.51.100.7"},
               51: {"key": k_other, "host": "203.0.113.9"}}
    node = FakeNode(members, lan={2}, trusted_keys=[k_trusted], peers={k_trusted: "a:1", k_other: "b:1"})
    t = privacy.Trust(node)
    # 3 has no key but this node never hears its beacons: another site's LAN member.
    assert t.untrusted() == {3, 51}
    assert t.operator(2) == privacy.OWN and t.operator(51) == "net:203.0.113.0/24"
    node.conf["trusted"] = [k_trusted, "cc" * 32]           # a key that is not allowlisted is ignored
    t._keys_at = 0
    node.members = {**members}                              # a new view is re-evaluated at once
    assert t.untrusted() == {3, 51}
    node.members = {1: {}, 2: {}}
    assert t.all_trusted()


def test_a_public_pool_member_is_never_trusted_even_when_its_key_is_marked():
    k_pub, k_friend = "dd" * 32, "ee" * 32
    members = {1: {}, 2: {}, 60: {"key": k_pub, "host": "198.51.100.8", "public": True},
               61: {"key": k_friend, "host": "198.51.100.9"}}
    node = FakeNode(members, lan={2}, trusted_keys=[k_pub, k_friend])
    t = privacy.Trust(node)
    assert t.untrusted() == {60} and not t.trusted(60) and t.trusted(61)
    # A relayed view that drops the flag does not help: this node's own handshake record says public.
    node.federated[61]["public"] = True
    node.members = {**members, 60: {k: v for k, v in members[60].items() if k != "public"}}
    assert t.untrusted() == {60, 61}


def test_a_public_peer_is_not_followed_as_coordinator_even_when_trusted():
    from brahma.node import ShardNode
    k = "ab" * 32
    node = SimpleNamespace(node_id=1, discovery=SimpleNamespace(peers={}, admit=lambda info, view: None),
                           verifier=SimpleNamespace(check_release=lambda *a: None, refresh=lambda *a: None),
                           federated={}, _coord_refused=set(),
                           trust=SimpleNamespace(keys=lambda: frozenset({k})),
                           _probation=lambda info: None, _bound_capacity=lambda info: None)
    info = {"node_id": 9, "key": k, "coordinator": True, "public": True}
    ShardNode._admit_peer(node, info)
    assert info["coordinator"] is False
    info = {"node_id": 10, "key": k, "coordinator": True}
    ShardNode._admit_peer(node, info)
    assert info["coordinator"] is True


# -- private routing never reaches an untrusted host (property test) ------------------------

class MeshStub:
    """A fake mesh: every host computes experts as x * (1 + layer) and logs what it saw."""

    def __init__(self, hosts, untrusted, node_id=1, hosting=None):
        self.node_id = node_id
        self.members = {h: {"board": 1, "capacity": 1.0, "host": f"10.{h}.0.1",
                            **({"key": f"{h:064x}"} if h in untrusted else {})} for h in hosts}
        self.cfg = SimpleNamespace(board=1, identity_home=None, trusted_edge_layers=1,
                                   local_fast_path="off")            # every call goes through DispatchExpertBatch
        self.trust = privacy.Trust(self)
        self.seen: Counter = Counter()
        self.hosting = hosting or {}
        self.routing = RoutingClient(node_id, self._fetch)
        self.here = 0
        self.verifier = SimpleNamespace(on=False, stats=Counter())   # verify.py: no spot checks here
        self.receipts = None                                        # receipts.py: off

    async def _fetch(self, eid):
        return (1, self.hosting[eid])

    def _on_my_lan(self, nid):
        return True

    def _config(self):
        return {}

    def board_of(self, nid):
        return 1

    def wire_encoding(self, nid):
        return quant.FP32

    async def transit_to(self, nid, nbytes):
        return None

    def _answer(self, host, msg):
        self.seen[host] += len(msg.items)
        layer = msg.layer_index
        return pb.ExpertBatchResult(items=[pb.ExpertResult(
            expert_id=w.expert_id, status=pb.OK,
            output=quant.to_proto(quant.from_proto(w.tensor) * (1 + layer), quant.FP32)) for w in msg.items])

    async def DispatchExpertBatch(self, msg, ctx):
        return self._answer(self.node_id, msg)

    def stub_for(self, host):
        async def dispatch(msg, timeout=None):
            return self._answer(host, msg)
        return SimpleNamespace(DispatchExpertBatch=dispatch)

    async def compute_here(self, items):
        self.here += len(items)
        return [x * (1 + privacy.layer_of(eid)) for eid, x in items]


# -- first and last layers stay on trusted nodes (the plan itself: native/dataplane/tests/placement.rs) --

EXPERTS = [f"L{l}.E{e}" for l in range(12) for e in range(8)]


class _Heard(dict):
    """discovery.peers of a CoordStub: the beacons of every member not marked untrusted."""

    def __init__(self, node):
        super().__init__()
        self.node = node

    def get(self, nid, default=None):
        m = self.node.members.get(nid)
        return dict(m) if m is not None and nid not in self.node.untrusted_ids else default


class CoordStub:
    """Just enough of a ShardNode for Coordinator's placement and plasticity choices."""

    def __init__(self, members, untrusted, placement_mode="ring"):
        self.node_id, self.members = 1, members
        self.spec = SimpleNamespace(layers=12, expert_ids=EXPERTS)
        self.cfg = SimpleNamespace(trusted_edge_layers=1, identity_home=None)
        self.untrusted_ids = set(untrusted)
        self.federation = object()
        self.discovery = SimpleNamespace(peers=_Heard(self))
        self.trust = privacy.Trust(self)
        from brahma._native import HashRing
        self.ring = HashRing({n: float(m["capacity"]) for n, m in members.items()})

    def _on_my_lan(self, nid):
        return nid not in self.untrusted_ids

    def _config(self):
        return {}

    def board_of(self, nid):
        return int(self.members[nid]["board"])


def _coordinator(node, mode):
    from brahma.coordinator import Coordinator
    c = Coordinator.__new__(Coordinator)
    c.node, c.placement = node, mode
    c.pending, c.clones = set(), {}
    c.events, c.counters = [], Counter()
    c.event = lambda kind, **kv: c.events.append((kind, kv))
    return c


@pytest.mark.parametrize("mode", ["ring", "board"])
def test_coordinator_homes_and_copies_respect_the_edge_rule(mode):
    """The policy's homes and exclusions (the front's: native/dataplane/tests/placement.rs, placer.rs
    for moving edge experts off a peer that is untrusted later) reach the node's own choices."""
    members = {n: {"board": 1, "capacity": 1.0} for n in (1, 2)}
    members.update({n: {"board": 1, "capacity": 20.0} for n in (7, 8)})       # big but untrusted
    node = CoordStub(members, untrusted={7, 8})
    c = _coordinator(node, mode)
    c.registry = Routes()
    FakeFront(c)
    homes = asyncio.run(c.homes())
    for eid in EXPERTS:
        if privacy.layer_of(eid) in (0, 11):
            assert homes[eid] in (1, 2), eid
    ex = asyncio.run(c.exclude(["L0.E0", "L0.E1", "L5.E1", "L11.E0"]))
    assert ex["L0.E1"] == {7, 8} and ex["L5.E1"] == set()
    # Sprouting and migration picks under the same rule: native/dataplane/tests/plasticity.rs.


def test_bench_prompts_go_to_trusted_token_nodes_only():
    members = {1: {"board": 1, "capacity": 1.0}, 2: {"board": 1, "capacity": 1.0},
               7: {"board": 1, "capacity": 1.0}, 8: {"board": 1, "capacity": 1.0, "public": True}}
    node = CoordStub(members, untrusted={7})
    c = _coordinator(node, "ring")
    c.bench_results, sent = [], []

    async def node_control(nid, op, payload=None, timeout=None):
        sent.append((nid, op, payload))
        if op == "run_session":
            return {"token_latency_s": [0.01], "new_tokens": 1, "prompt_tokens": 2, "ttft_s": 0.01, "text": "x"}
        return {}
    c.node_control = node_control
    out = asyncio.run(c.op_bench({"prompts": ["canary prompt"], "sessions": 6, "max_new": 1}))
    assert out["ok"] == 6 and sorted(out["refused_via"]) == [7, 8]
    assert {n for n, _, _ in sent} == {1, 2}, sent               # no prompt, no warm_routes to 7 or 8
    with pytest.raises(PermissionError):
        asyncio.run(c.op_bench({"prompts": ["canary prompt"], "sessions": 1, "via": [7, 8]}))
    assert {n for n, _, _ in sent} == {1, 2}


def test_peer_trust_cli(tmp_path, monkeypatch, capsys):
    import importlib
    import os

    from brahma import identity
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    os.makedirs(cli.HOME)
    identity.load_or_create(cli.HOME)
    cli.save_config({"node_id": 1, "mesh_key": "k", "peers": {}})
    a, b = (identity.load_or_create(str(tmp_path / n)).key for n in ("a", "b"))
    cli.main(["peer", "add", "198.51.100.7:47102", a, "--trusted"])
    cli.main(["peer", "add", "203.0.113.9:47102", b])
    assert json.load(open(cli.CONFIG))["trusted"] == [a]
    with pytest.raises(SystemExit):
        cli.main(["peer", "trust", "f" * 64])                  # not allowlisted
    cli.main(["peer", "trust", b])
    cli.main(["peer", "untrust", a])
    assert json.load(open(cli.CONFIG))["trusted"] == [b]
    capsys.readouterr()
    cli.main(["peer", "list"])
    lines = capsys.readouterr().out.splitlines()
    assert any(ln.startswith(b) and ln.endswith("trusted") for ln in lines)
    assert any(ln.startswith(a) and not ln.endswith("trusted") for ln in lines)
    cli.main(["peer", "remove", b])
    cfg = json.load(open(cli.CONFIG))
    assert cfg["trusted"] == []
    cfg.update(trusted_edge_layers=2, host="h", bind_host="h", port=1, data_dir="d", dashboard_port=2,
               model_dir="m", cache_mb=1)
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--trusted-edge-layers") + 1] == "2"


# -- end to end: two in-process nodes, one untrusted ----------------------------------------

# -- cost on a one-owner mesh ---------------------------------------------------------------

# -- review fixes: forged views, failed sends, the fallback cache's RAM --------------------

def test_a_forged_relayed_view_cannot_make_an_attacker_address_trusted():
    from brahma.node import ShardNode
    k = "aa" * 32
    now = time.time()
    node = SimpleNamespace(
        node_id=1, cfg=SimpleNamespace(identity_home="/nonexistent"), federation=object(),
        _config=lambda: {"peers": {k: "198.51.100.7:47102"}, "trusted": [k]},
        federated={77: {"key": k, "host": "198.51.100.7", "port": 47102, "expires": now + 60}},
        discovery=SimpleNamespace(peers={5: {"host": "192.168.1.5", "port": 47101, "last_seen": now}}),
        peers=SimpleNamespace(pins={"203.0.113.9:47101": "attacker-cert"}, stub=lambda a: ("stub", a)))
    genuine = {1: {}, 77: {"key": k, "host": "198.51.100.7", "port": 47102},
               5: {"host": "192.168.1.5", "port": 47101}}
    node.members = genuine
    t = privacy.Trust(node)
    assert t.all_trusted()
    # A federated leader's view: the trusted key and a LAN machine's id, both at the attacker's address.
    node.members = {1: {}, 77: {"key": k, "host": "203.0.113.9", "port": 47101},
                    5: {"host": "203.0.113.9", "port": 47101}, }
    assert t.untrusted() == {77, 5} and not t.trusted(77) and not t.trusted(5)
    # A trusted key this node holds no live lease for is not trusted either.
    node.members = genuine
    node.federated[77]["expires"] = now - 1
    t._at = 0
    assert t.untrusted() == {77}
    # And no channel opens to the forged entries, pinned address or not.
    node.members = {1: {}, 77: {"key": k, "host": "203.0.113.9", "port": 47101},
                    5: {"host": "203.0.113.9", "port": 47102}}
    for nid in (77, 5):
        with pytest.raises(ConnectionError):
            ShardNode.stub_for(node, nid)
    # A keyless entry at the pinned address: it would ride that peer's pinned channel and session,
    # and keyless means "LAN" to the callers that skip privacy.Trust (warm_experts, speech).
    node.members = {1: {}, 5: {"host": "203.0.113.9", "port": 47101}}
    with pytest.raises(ConnectionError):
        ShardNode.stub_for(node, 5)


def test_fallback_experts_stay_inside_the_ram_budget():
    from brahma.node import ShardNode
    loads = []
    fb = privacy.FallbackExperts(lambda eid: loads.append(eid) or eid, limit=lambda: 0)
    assert fb.get("L0.E0") == "L0.E0" and fb.get("L0.E0") == "L0.E0"
    assert not fb.cache and len(loads) == 2                        # no room: load, compute, drop
    room = [2]
    fb = privacy.FallbackExperts(lambda eid: eid, limit=lambda: room[0])
    for e in range(5):
        fb.get(f"L0.E{e}")
    assert list(fb.cache) == ["L0.E3", "L0.E4"]
    room[0] = 1
    fb.get("L0.E9")
    assert list(fb.cache) == ["L0.E9"]
    node = SimpleNamespace(ram_budget_mb=100.0, expert_mb=10.0, kernel_dtype=torch.float16,
                           hosted={f"L0.E{e}": "active" for e in range(8)})
    node.hosted_units = lambda: ShardNode.hosted_units(node)
    assert ShardNode._fallback_limit(node) == 2                    # 10 fit at FP16, 8 hosted
    node.kernel_dtype = torch.float32
    assert ShardNode._fallback_limit(node) == 0                    # 5 fit at FP32, 8 hosted
    node.ram_budget_mb = 0.0
    assert ShardNode._fallback_limit(node) == privacy.FallbackExperts.LIMIT


def test_local_fallback_weights_are_checked_against_the_release():
    """Refused hosts and private-mode fallbacks compute here; those weights pass the release check."""
    from brahma import verify
    from brahma.node import ShardNode

    class Rel:
        def check_expert(self, eid, w, tag=None):
            raise verify.IntegrityError(f"{eid} digest differs")
    fake = SimpleNamespace(_load_source=lambda eid: {"w": torch.zeros(1)}, release=Rel(), release_error=None)
    with pytest.raises(verify.IntegrityError):
        ShardNode._fallback_source(fake, "L0.E0")
    fake.release = None
    assert "w" in ShardNode._fallback_source(fake, "L0.E0")
    fake.release_error = "release manifest refused: bad signature"
    with pytest.raises(verify.IntegrityError):
        ShardNode._fallback_source(fake, "L0.E0")


def test_all_cores_leaves_one_for_the_event_loop(monkeypatch):
    from brahma import node as nodemod
    monkeypatch.setattr(nodemod, "compute_threads", lambda: 4)
    assert nodemod.matmul_threads() == 3
    monkeypatch.setattr(nodemod, "compute_threads", lambda: 2)
    assert nodemod.matmul_threads() == 2


