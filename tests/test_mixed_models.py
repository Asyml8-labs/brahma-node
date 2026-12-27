# SPDX-License-Identifier: AGPL-3.0-only
"""One mesh, members on different models (brahma/multimodel.py, "Which model a member runs").

  identity   the same for copies of one model, different for another model, in views and records
  mixed      two one-model nodes on different models, each its own coordinator: each model's experts
             stay on its node, no expert moves across, and each chat's text is what it is alone
  wrong rows a row of another model's width never reaches the math (2048 is two rows of 1024)
  follower   a member whose only coordinator runs another model serves its own model itself
  unstated   a member that states no model hosts and is called for nothing
  same       two nodes on one model: placement, moves and chats as before
"""
import asyncio
import os
import shutil

import hostkit
import pytest
import routekit
import torch
from test_multimodel import QUESTION, _close, _nodes, _write, two_models  # noqa: F401

from brahma import multimodel as mm
from brahma import quant
from brahma.generated import cluster_mesh_pb2 as pb
from brahma._native import HashRing

SLUG_A, SLUG_B = mm.model_slug("Tiny MoE"), mm.model_slug("Tiny Coder MoE")


async def _coordinator(node):
    """A coordinator on a node built by test_multimodel._nodes (no beacons, no control loop), with
    its real front (brahma-expertd: the registry, moves and the placement policy)."""
    from frontkit import Front

    from brahma.coordinator import Coordinator
    node.cfg.coordinator = True
    node.members = {**node.members, node.node_id: {**node.members[node.node_id], "coordinator": True}}
    node.discovery.apply = lambda p: None             # the members are the test's (_mesh), not the front's beacons
    front = await Front(node, os.path.join(node.dir, "front")).start()
    node.coordinator = Coordinator(node)
    node.coordinator.plasticity = node.coordinator.homeostasis = False
    node.coordinator.test_front = front
    await node.coordinator.attach()
    return node.coordinator


async def _stop(coords):
    for c in coords:
        await c.test_front.stop()


def _mesh(nodes, **fields):
    """Every node sees every member, as a leader's view lists them."""
    members = {nd.node_id: {**nd.members[nd.node_id], **fields} for nd in nodes}
    for nd in nodes:
        nd.members = {k: dict(v) for k, v in members.items()}
        nd.ring = HashRing({i: 1.0 for i in members})
        nd._sync_routing()                       # what the node pushes on a view (_on_view)


def _hosts(coord):
    return {h for r in coord.registry.all() for h in r.hosts}


# -- identity --------------------------------------------------------------------------------------

def test_identity_is_the_experts_content(tmp_path, two_models):
    from brahma.hfengine import RealSpec
    a, b = RealSpec(two_models["a"][3]), RealSpec(two_models["b"][3])
    copy = shutil.copytree(two_models["a"][3], tmp_path / "elsewhere")
    assert mm.MODEL_ID.fullmatch(mm.model_identity(a))
    assert mm.model_identity(a) == mm.model_identity(RealSpec(str(copy)))           # wherever it lives
    assert mm.model_identity(a) != mm.model_identity(b)
    # same shapes, another checkpoint: another model
    arch, dense, experts = two_models["a"][:3]
    other = _write(tmp_path / "tuned", arch, dense, {e: {k: t * 1.01 for k, t in w.items()} for e, w in experts.items()})
    assert mm.model_identity(RealSpec(other)) != mm.model_identity(a)
    # one expert that is not first, middle or last, and nothing else, differs: another model too
    ids = sorted(experts)
    odd = next(e for e in ids if e not in (arch.expert_ids[0], arch.expert_ids[len(arch.expert_ids) // 2],
                                            arch.expert_ids[-1]))
    one = _write(tmp_path / "one-expert", arch, dense,
                 {e: ({k: t * 1.01 for k, t in w.items()} if e == odd else w) for e, w in experts.items()})
    assert mm.model_identity(RealSpec(one)) != mm.model_identity(a)


def test_identity_cache_skips_reads_until_a_file_changes(tmp_path, two_models, monkeypatch):
    from brahma import weights
    from brahma.hfengine import RealSpec
    src = shutil.copytree(two_models["a"][3], tmp_path / "m")
    spec, cache = RealSpec(str(src)), str(tmp_path / "model_identity.json")
    ident = mm.model_identity(spec, cache=cache)
    assert ident == mm.model_identity(spec)                          # the cache never changes the answer

    def no_reads(*a, **k):
        raise AssertionError("an expert file was read")
    with monkeypatch.context() as m:
        m.setattr(mm, "_DIGESTS", {})                                # a restart: only the file remembers
        m.setattr(weights, "read_bytes", no_reads)
        assert mm.model_identity(spec, cache=cache) == ident         # a restart stats, never reads
    # one expert rewritten (new file renamed over the old, as every brahma writer does): read again
    p = weights.expert_path(os.path.join(src, "experts"), spec.expert_ids[1])
    blob = bytearray(open(p, "rb").read())
    blob[-1] ^= 1
    weights.write_atomic(p, bytes(blob))
    assert mm.model_identity(spec, cache=cache) != ident


def test_one_byte_anywhere_in_any_expert_is_another_model(tmp_path, two_models):
    """Every byte counts: one flipped in the middle of an inner expert, away from its start and end."""
    from brahma import weights
    from brahma.hfengine import RealSpec
    a = RealSpec(two_models["a"][3])
    src = shutil.copytree(two_models["a"][3], tmp_path / "m")
    p = weights.expert_path(os.path.join(src, "experts"), a.expert_ids[len(a.expert_ids) // 3])
    blob = bytearray(open(p, "rb").read())
    blob[len(blob) // 2 + 3] ^= 1
    weights.write_atomic(p, bytes(blob))
    assert mm.model_identity(RealSpec(str(src))) != mm.model_identity(a)


def test_a_node_states_its_model_in_views_and_records(tmp_path, two_models):
    from brahma.membership import clean_member

    async def run():
        nodes, servers = await _nodes(tmp_path, [(two_models["a"][3], [])])
        n = nodes[0]
        try:
            described = None
            n._reach = lambda: []
            n.cfg.federation_port = 1
            described = n._describe()
            return n.model_id, dict(n.discovery.info), described
        finally:
            await _close(nodes, servers)
    mid, info, rec = asyncio.run(run())
    assert info["model_id"] == rec["model_id"] == mid
    # the front copies it into the view (native/dataplane/tests/membership.rs)
    assert clean_member({"capacity": 1, "model_id": "<b>"})["model_id"] is None
    assert clean_member({"capacity": 1, "model_id": mid})["model_id"] == mid


# -- two models, one mesh --------------------------------------------------------------------------

def test_rows_of_another_width_never_reach_the_math(tmp_path, two_models):
    """The incident's silent case: a 2048-wide row is two 1024-wide rows to an expert of another model."""
    A = two_models["a"]
    hidden = A[0].hidden

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], [])])
        n = nodes[0]
        try:
            await hostkit.place(n, list(A[2]))
            out = []
            for x in (torch.zeros(1, 2 * hidden), torch.zeros(2, hidden), torch.zeros(hidden)):
                msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP32))],
                                     source_shard_id=1)
                out.append((await n.DispatchExpertBatch(msg, None)).items[0].status)
            return out
        finally:
            await _close(nodes, servers)
    assert asyncio.run(run()) == [pb.NOT_HOSTED, pb.OK, pb.OK]


def test_another_models_coordinator_changes_nothing_here(tmp_path, two_models):
    """Route updates for another model: ignored, and this node's own experts stay. (Its placement
    orders are refused by brahma-expertd: hosting.rs, host_makes_the_files_..._refuses_other_models_whole.)"""
    A, B = two_models["a"], two_models["b"]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], []), (B[3], [])])
        n1, n2 = nodes
        try:
            _mesh(nodes)
            await hostkit.place(n2, list(B[2]))
            before = set(n2.hosted)
            r = await n2.op_invalidate_routes({"routes": [["L0.E0", 5, [2], "ASSIGN"]], "model_id": n1.model_id})
            # its files are not handed out under this model's ids either
            import grpc
            with pytest.raises(grpc.aio.AioRpcError) as err:
                async for _ in n1.stub_for(2).FetchExpert(pb.ExpertRef(expert_id="L0.E0"), timeout=5):
                    pass
            return before == set(n2.hosted), r, err.value.code()
        finally:
            await _close(nodes, servers)
    import grpc
    same, r, code = asyncio.run(run())
    assert same and r["applied"] == 0
    assert code == grpc.StatusCode.FAILED_PRECONDITION


def test_a_member_that_states_no_model_is_not_assumed_to_run_ours(tmp_path, two_models):
    """Every node states its model, so an entry without one is nobody's: no experts, no calls either way."""
    A = two_models["a"]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], []), (A[3], [])])
        n1, n2 = nodes
        coords = []
        try:
            c1 = await _coordinator(n1)
            coords.append(c1)
            n1.members = {1: n1.members[1], 2: {k: v for k, v in n1.members[2].items() if k != "model_id"}}
            await c1.assign()
            msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(torch.zeros(1, A[0].hidden), quant.FP32))],
                                 source_shard_id=2)
            r = await n2.stub_for(1).DispatchExpertBatch(msg, timeout=5)
            with pytest.raises(ValueError, match="model"):
                await n1.hosting_order("drop_expert", {"expert_id": "L0.E0"})   # names no model
            return n1.foreign, (await c1.exclude(["L0.E0"]))["L0.E0"], _hosts(c1), r.items[0].status
        finally:
            await _stop(coords)
            await _close(nodes, servers)
    assert asyncio.run(run()) == ({2}, {2}, {1}, pb.NOT_HOSTED)


def test_a_member_whose_model_changes_in_place_is_seen_at_once(tmp_path, two_models):
    """The foreign set follows each entry's model_id, not the members dict's identity."""
    A = two_models["a"]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], []), (A[3], [])])
        n1 = nodes[0]
        try:
            _mesh(nodes)
            before = (n1.foreign, set(n1.expert_ring.nodes))
            n1.members[2]["model_id"] = "f" * 16                     # only that entry, in place
            after = (n1.foreign, set(n1.expert_ring.nodes))
            n1.members[2]["model_id"] = n1.model_id
            return before, after, n1.foreign
        finally:
            await _close(nodes, servers)
    assert asyncio.run(run()) == ((frozenset(), {1, 2}), (frozenset({2}), {1}), frozenset())


def test_local_hosting_and_removal_through_the_coordinator_name_the_model(tmp_path, two_models):
    """Every production order goes through Coordinator.node_control, which names the model; a caller that
    leaves model_id out (as before this change) still hosts and drops on its own node."""
    A = two_models["a"]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], [])])
        n = nodes[0]
        try:
            from frontkit import Front

            from brahma.coordinator import Coordinator
            front = await Front(n, os.path.join(n.dir, "front")).start()   # brahma-expertd carries them out
            c = Coordinator(n)                        # its orders only: no registry
            await c.node_control(n.node_id, "host_experts", {"eids": ["L0.E0", "L0.E1"]})
            hosted = n.hosted.get("L0.E0")
            await c.node_control(n.node_id, "drop_expert", {"expert_id": "L0.E0"})
            return hosted, n.hosted.get("L0.E0"), n.hosted.get("L0.E1")
        finally:
            if "front" in locals():
                await front.stop()
            await _close(nodes, servers)
    hosted, dropped, kept = asyncio.run(run())
    assert hosted == "active" and dropped != "active" and kept == "active"


# -- pulled experts ------------------------------------------------------------------------------------

# -- an existing mixed mesh, after the upgrade ----------------------------------------------------------

def test_the_coordinator_takes_its_experts_off_a_member_of_another_model(tmp_path, two_models):
    """Routes written before the upgrade: the front is told the other model's node is not one of this
    model's hosts (it leaves every route with another copy at once, its sole copies after the hold:
    coordinator.rs, cargo tests s66_*), and re-homes the experts left without a copy on this model's
    node. The front sends the other model's node no order about this model's experts (cargo test
    orders_about_this_models_experts_carry_its_id_and_skip_other_models), nor does the node's own
    Coordinator.node_control."""
    A, B = two_models["a"], two_models["b"]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], []), (B[3], [])])
        n1, n2 = nodes
        coords = []
        try:
            n1.cfg.lease_ttl_s, n1.cfg.lease_hold_s = 0.6, 0.4
            n1.members[2] = {**n1.members[2], "model_id": n1.model_id}       # before the upgrade: one of ours
            c = await _coordinator(n1)
            coords.append(c)
            for e in A[2]:
                assert await routekit.cas(c, e, 0, [2], "ASSIGN", home=2)
            _mesh(nodes)                                         # now it states its own model
            n1.view_epoch = 1
            await c.push_policy()
            pushed = c._policy_sent["members"]
            for _ in range(250):                                 # the hold runs out: each expert re-homes here
                if all(r.live_hosts() == [1] for r in c.registry.all()):
                    break
                await asyncio.sleep(0.02)
            for op in ("release_expert", "drop_expert", "host_experts"):     # it would act on its own L0.E0
                with pytest.raises(ValueError, match="another model"):
                    await c.node_control(2, op, {"expert_id": "L0.E0", "eids": ["L0.E0"]})
            return pushed, {tuple(r.live_hosts()) for r in c.registry.all()}
        finally:
            await _stop(coords)
            await _close(nodes, servers)
    pushed, hosts = asyncio.run(run())
    assert pushed["2"]["foreign"] is True and pushed["1"]["foreign"] is False
    assert hosts == {(1,)}


def test_expert_files_that_are_not_this_models_are_removed_at_every_start(tmp_path, two_models):
    """A move between models wrote another model's expert over this model's file (before nodes checked), or
    the model was converted again under the same name: at every start, a copy of another size, or of the
    same size with another digest, is removed and rebuilt; this model's own copies stay."""
    from brahma import weights
    A, B = two_models["a"], two_models["b"]
    arch, dense, experts = A[:3]
    tuned = _write(tmp_path / "tuned", arch, dense, {e: {k: t * 1.01 for k, t in w.items()} for e, w in experts.items()})
    own = lambda eid: os.path.join(A[3], "experts", f"{eid}{weights.EXPERT_EXT}")   # noqa: E731

    async def restart(nodes, servers):
        await _close(nodes, servers)
        nodes, servers = await _nodes(tmp_path, [(A[3], [])])
        return nodes, servers, nodes[0]

    async def run():
        nodes, servers = await _nodes(tmp_path, [(A[3], [])])
        n = nodes[0]
        await hostkit.place(n, list(experts))
        nodes, servers, n = await restart(nodes, servers)           # the node has started once on this model
        for eid, src in (("L0.E0", os.path.join(tuned, "experts", f"L0.E0{weights.EXPERT_EXT}")),   # same size
                         ("L0.E1", os.path.join(B[3], "experts", f"L0.E1{weights.EXPERT_EXT}")),    # another size
                         ("L0.E2", own("L0.E2"))):                                                  # its own bytes
            n.experts.drop(eid, delete_file=True)
            shutil.copyfile(src, n.experts.path(eid))
        assert os.path.getsize(n.experts.path("L0.E0")) == os.path.getsize(own("L0.E0"))
        moved = os.stat(n.experts.path("L0.E2")).st_ino
        nodes, servers, n = await restart(nodes, servers)
        assert not os.path.exists(n.experts.path("L0.E0")), "a same-size copy of another checkpoint survived"
        assert not os.path.exists(n.experts.path("L0.E1"))
        assert os.stat(n.experts.path("L0.E2")).st_ino == moved, "a copy of this model's bytes was removed"
        await hostkit.place(n, list(experts))
        for eid in ("L0.E0", "L0.E1"):
            assert open(n.experts.path(eid), "rb").read() == open(own(eid), "rb").read()
        # the next start checks the two rebuilt copies once; the one after trusts them by stat and reads none
        nodes, servers, _ = await restart(nodes, servers)
        mm._DIGESTS.clear()                                          # a new process: only the files remember
        real, digested = weights.digest_bytes, []
        weights.digest_bytes = lambda buf: digested.append(1) or real(buf)
        try:
            nodes, servers, _ = await restart(nodes, servers)
        finally:
            weights.digest_bytes = real
        await _close(nodes, servers)
        return digested
    assert asyncio.run(run()) == []


# -- same model: unchanged ------------------------------------------------------------------------------

def test_a_damaged_digest_cache_is_read_again_not_trusted(tmp_path):
    """A cache whose "files" is not a mapping (a bad write, an edit) costs one re-read, never a random
    identity: the digests are the same as with no cache."""
    from brahma import expert_format as EF
    path = tmp_path / "L0.E0.expert"
    path.write_bytes(EF.header(4, 8) + bytes(EF.size(EF.VERSION, 4, 8)))
    want = mm.file_digests({"L0.E0": str(path)})
    mm._DIGESTS.clear()
    cache = tmp_path / "digests.json"
    cache.write_text('{"files": [1, 2]}')
    assert mm.file_digests({"L0.E0": str(path)}, str(cache)) == want


def test_a_node_alone_with_its_model_hosts_every_loaded_model_and_only_those():
    """Every coordinator runs another model: the node hosts its primary's and its extra models' experts
    and names itself for those; an expert it doesn't load gets no route."""
    from types import SimpleNamespace

    from brahma.node import ShardNode

    class Spec:
        def __init__(self, name, eids):
            self.name, self.expert_ids = name, eids

    models = mm.ModelSet(Spec("Model A", ["L0.E0"]), None)
    models.add(Spec("Model X", ["L0.E0"]), None)
    hosted = []

    async def order(op, p):
        assert op == "host_experts"
        hosted.append(p["eids"])
    node = SimpleNamespace(coordinator=False, _followed_coordinator=lambda: None, node_id=3, model_id="a" * 16,
                           members={1: {"coordinator": True}}, models=models, hosted={}, hosting_order=order)
    xid = next(e for e in models.expert_ids() if e != "L0.E0")
    assert asyncio.run(ShardNode._fetch_route(node, xid)) == (0, [3])
    assert hosted == [["L0.E0", xid]]
    assert asyncio.run(ShardNode._fetch_route(node, "other:L0.E0")) is None


def test_both_expert_file_versions_pass_the_startup_size_check():
    """_repair_expert_files keeps a file whose size is one of expert_sizes: a ReLU² (v2) file must be
    one, or a restart would delete a valid model's experts."""
    from brahma import expert_format as EF
    from brahma import weights as W
    swiglu = EF.encode(torch.zeros(16, 4), torch.zeros(4, 8))
    relu2 = b"".join(bytes(b) for b in EF.relu2_parts(torch.zeros(8, 4), torch.zeros(4, 8), torch.ones(4), 1e-6))
    for buf in (swiglu, relu2):
        assert W.expert_shape_of(buf) == (4, 8) and len(buf) in W.expert_sizes(4, 8)
    assert len(W.expert_sizes(4, 8)) == 2
