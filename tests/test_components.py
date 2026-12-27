# SPDX-License-Identifier: AGPL-3.0-only
import asyncio

import pytest
import torch

from brahma import quant
from brahma.lru import LRUExpertCache
from brahma.reasoner import Reasoner, socrates_ontology
from brahma.routing import RoutingClient


def test_int4_size_and_error():
    x = torch.randn(1024)
    for enc, size, tol in ((quant.FP16, 2048, 1e-3), (quant.INT8, 1056, 0.01), (quant.INT4, 544, 0.15)):
        b = quant.encode(x, enc)
        assert len(b) == size == quant.wire_bytes(1024, enc)
        assert (quant.decode(b, enc, (1024,)) - x).abs().mean() < tol
    y = torch.randn(3, 100)
    assert quant.decode(quant.encode(y, quant.INT4), quant.INT4, (3, 100)).shape == (3, 100)
    assert quant.choose_encoding("hybrid", 1, 2) == quant.INT8          # INT4 only under the int4 policy
    assert quant.choose_encoding("int4", 1, 2) == quant.INT4H
    assert quant.choose_encoding("hybrid", 1, 1) == quant.FP16
    assert quant.choose_encoding("hybrid", 1, 0) == quant.FP16


def test_reasoner_entailment_and_proof():
    r, abox = Reasoner.from_triples(socrates_ontology())
    r.tbox.define(":Developer", all_of=[":Human"], some=[(":knowsLanguage", ":ProgrammingLanguage")])
    facts, new = r.materialize(abox)
    for t in [(":Socrates", "rdf:type", ":Animal"), (":Socrates", "rdf:type", ":Developer"),
              (":Sophroniscus", ":ancestorOf", ":Lamprocles"), (":Xanthippe", ":marriedTo", ":Socrates")]:
        assert t in new
    proof = r.prove(abox, ":Socrates", ":Animal")
    assert proof["proven"] and any("Clash" in s for s in proof["steps"])
    assert any(":Human ⊑ :Mammal" in s for s in proof["steps"])
    assert not r.prove(abox, ":Xanthippe", ":Animal")["proven"]
    bad = facts | {(":g", "rdf:type", ":AcyclicGraph"), (":g", "rdf:type", ":CyclicGraph")}
    assert r.clashes(bad)


def test_lru_pinning_and_writeback(tmp_path):
    evicted = []
    def load(e):                                   # SwiGLU weights, as every expert file holds
        return {"gate": torch.ones(2, 4) * len(e), "up": torch.ones(2, 4), "down": torch.ones(4, 2)}
    c = LRUExpertCache(str(tmp_path), 2, on_evict=evicted.append, loader=load)
    a, bb, ccc, dddd = "L0.E1", "L0.E22", "L0.E333", "L0.E4444"
    c.get(a); c.get(bb); c.pin(a)
    c.get(ccc)                                     # a pinned -> bb evicted
    assert evicted == [bb] and c.on_disk(bb)
    c.unpin(a); c.get(dddd)
    assert a in evicted and set(c.resident()) == {ccc, dddd}
    assert torch.equal(c.get(bb)["gate"], torch.ones(2, 4) * len(bb))  # paged back in from NVMe


def test_expert_ids_never_name_a_path(tmp_path):
    """Peers send expert ids; a traversal or odd name is refused before any file is touched."""
    victim = tmp_path / "victim" / "model.pt"
    victim.parent.mkdir()
    victim.write_bytes(b"keep me")
    c = LRUExpertCache(str(tmp_path / "nvme"), 2)
    for bad in ("../victim/model", "/etc/passwd", "L0.E0/../../x", "L0.E0.pt", "", "L0.Ex", None, 7):
        with pytest.raises(ValueError):
            c.path(bad)
        with pytest.raises(ValueError):
            c.drop(bad, delete_file=True)
    assert victim.read_bytes() == b"keep me"
    assert c.path("L12.E7").endswith("L12.E7.safetensors")


async def test_routing_client_invalidation_and_locality():
    async def fetch(eid):
        return (5, [2, 8])
    rc = RoutingClient(1, fetch)
    rc.set_hosts([(n, 1 if n <= 6 else 2, 1.0, None, True, None, 0, 1.0, False) for n in (1, 2, 8)])
    picks = [ (await rc.resolve("e"))[0] for _ in range(400)]
    assert picks.count(2) > picks.count(8) * 2          # same-board host preferred
    assert not rc.invalidate("e", 4, [8])               # older version ignored
    assert rc.invalidate("e", 6, [8])
    assert (await rc.resolve("e"))[0] == 8


def test_precision_costs_are_measured_and_cached():
    from brahma import kernels
    t32, t16, reload = kernels.precision_costs(64, 32)
    assert t32 > 0 and t16 > 0 and reload > 0
    assert kernels.precision_costs(64, 32) == (t32, t16, reload)       # once per shape and process


async def test_node_front_does_not_goaway_its_own_keepalive_pings(tmp_path):
    """A long silent call (a slow host, a phone on another network) must not end in
    UNAVAILABLE "Too many pings" (gRPC's default server policy did that once, seen on the Device
    Farm run): the node's front, and its bridge to this process, take the mesh's keepalive pings."""
    import grpc
    from brahma import rpc
    from brahma.generated import cluster_mesh_pb2 as pbm, cluster_mesh_pb2_grpc as pbg
    from frontkit import Front
    eager = [("grpc.keepalive_time_ms", 1000), ("grpc.keepalive_timeout_ms", 5000),
             ("grpc.http2.max_pings_without_data", 0), ("grpc.http2.min_time_between_pings_ms", 1000),
             ("grpc.keepalive_permit_without_calls", 1)]

    class Slow(pbg.ClusterMeshServiceServicer):
        async def Control(self, req, ctx):
            await asyncio.sleep(float(req.op))
            return pbm.ControlResponse(ok=True, json="{}")

    front = await Front(Slow(), str(tmp_path / "front")).start()
    ch = grpc.aio.insecure_channel(front.lan, options=eager)
    try:
        assert await rpc.control(pbg.ClusterMeshServiceStub(ch), "6", {}, timeout=30) == {}
    finally:
        await ch.close()
        await front.stop()


def test_full_precision_wire_policies():
    from brahma import quant
    assert quant.choose_encoding("fp32", 1, 2) == quant.FP32
    assert quant.choose_encoding("auto", 1, 2, lan=True) == quant.FP32       # LAN link: full precision
    assert quant.choose_encoding("auto", 1, 1, lan=False) == quant.FP16      # internet peer: half the bytes
    assert quant.choose_encoding("hybrid", 1, 2) == quant.INT8               # between boards
    assert quant.choose_encoding("hybrid", 1, 1) == quant.FP16
    x = torch.randn(3, 1024)
    assert torch.equal(quant.from_proto(quant.to_proto(x, quant.FP32)), x)   # FP32 rows cross exactly


def test_small_input_edges_are_refused_or_defaulted():
    import pytest
    from brahma import netprobe
    from brahma.auth import jose
    assert netprobe._addr_tuple("probe.example") == ("probe.example", netprobe.DEFAULT_PORT)   # no port: the default
    assert netprobe._addr_tuple("10.0.0.5:9") == ("10.0.0.5", 9)
    with pytest.raises(jose.JoseError):                      # a signature cut short is a bad token, not a crash
        jose.split("eyJhbGciOiJFZERTQSJ9.e30.A")
