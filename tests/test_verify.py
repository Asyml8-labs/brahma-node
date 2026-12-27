# SPDX-License-Identifier: AGPL-3.0-only
"""Work verification (verify.py): tolerances, spot checks, redundancy, canaries, capacity
challenges, persisted reputation, routing by trust, and signed release digests. The node tests
run two ShardNode gRPC servers in this process on ephemeral ports (a tiny converted model)."""
import asyncio
import json
import os

import grpc
import pytest
import torch

from brahma import identity, quant, verify
from brahma.kernels import ExpertKernel, expert_forward
from brahma import weights
from brahma.lru import LRUExpertCache
from brahma.routing import Refused, RoutingClient

from tinymodel import expert_weights as _w
import hostkit

HIDDEN = 256


def _kernel(eid="L0.E0", dtype=torch.float32):
    return ExpertKernel(_w(eid), dtype)


def _ref(eid, x):
    with torch.no_grad():
        return expert_forward(_w(eid), x.reshape(-1, HIDDEN).float()).view(x.shape)


def _honest(eid, sent, fp16=True):
    """What an honest peer returns: FP16 kernel on the decoded input, output in the input's encoding."""
    x = quant.from_proto(sent)
    with torch.no_grad():
        y = _kernel(eid, torch.float16 if fp16 else torch.float32)(x.reshape(-1, HIDDEN)).view(x.shape)
    return quant.to_proto(y, sent.encoding)


def _cheat(eid, sent, noise=0.05):
    x = quant.from_proto(sent)
    y = _ref(eid, x)
    y = y + noise * y.std() * torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
    return quant.to_proto(y, sent.encoding)


def _verifier(rep=None, public=lambda h: True, **policy):
    return verify.Verifier(verify.Policy(**policy), rep or verify.Reputation(),
                           key_of=lambda h: (f"peer{h}", public(h)), reference=_ref, seed=3, hidden=HIDDEN)


# -- tolerance ---------------------------------------------------------------------------

@pytest.mark.parametrize("enc", [quant.FP16, quant.INT8, quant.INT4])
def test_honest_noise_is_well_inside_tolerance_and_tampering_is_not(enc):
    torch.manual_seed(0)
    honest, cheat = [], []
    for e in range(4):
        eid = f"L0.E{e}"
        for rows, scale in ((1, 0.3), (4, 1.0), (16, 3.0)):
            sent = quant.to_proto(torch.randn(rows, HIDDEN) * scale, enc)
            ref = _ref(eid, quant.from_proto(sent))
            honest.append(verify.compare(ref, quant.from_proto(_honest(eid, sent)), enc))
            # under INT4 a 3% tamper is inside honest noise (verify.TOLERANCES): only coarser ones show
            cheat.append(verify.compare(ref, quant.from_proto(_cheat(eid, sent, 0.15 if enc == quant.INT4 else 0.03)), enc))
    tol = verify.tolerance(enc, verify.K_FP16)              # _honest runs an FP16 kernel
    assert max(honest) < 0.75 * tol, (max(honest), tol)
    assert min(cheat) > tol, (min(cheat), tol)


def test_compare_rejects_wrong_shape_and_non_finite():
    x = torch.randn(2, 8)
    assert verify.compare(x, torch.randn(3, 8), quant.FP16) == float("inf")
    assert verify.compare(x, torch.full((2, 8), float("nan")), quant.FP16) == float("inf")


# -- spot checks and reputation ----------------------------------------------------------

def test_malicious_peer_is_detected_and_down_weighted_honest_noise_is_not():
    v = _verifier(public_rate=0.5, probation_rate=0.5, canary_rate=0.0)
    v.refresh(True)
    torch.manual_seed(1)
    for i in range(80):
        eid = f"L{i % 2}.E{i % 4}"
        for host, enc in ((7, quant.INT4), (8, quant.INT4), (9, quant.FP16)):
            sent = quant.to_proto(torch.randn(2, HIDDEN), enc)
            # under INT4 only coarse tampering shows (verify.TOLERANCES), so peer 7 adds 15% noise
            v.offer(host, eid, sent, _cheat(eid, sent, 0.15) if host == 7 else _honest(eid, sent), 0, verify.K_FP16)
        asyncio.run(v.drain())
    snap = v.rep.snapshot()
    assert snap["peer7"]["mismatches"] >= 2 and v.trust(7) == 0.0        # caught and refused
    assert snap["peer8"]["mismatches"] == 0 and snap["peer9"]["mismatches"] == 0
    assert v.trust(8) > verify.START and v.trust(9) > verify.START       # honest work raised them
    rc = RoutingClient(1)
    for h in (7, 8, 9):
        rc.set_trust(h, v.trust(h))
    picks = [rc.choose([7, 8, 9]) for _ in range(200)]
    assert 7 not in picks and {8, 9} <= set(picks)


def test_answer_in_a_coarser_encoding_than_sent_is_a_mismatch():
    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0)
    sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    honest_but_int4 = quant.to_proto(quant.from_proto(_honest("L0.E0", sent)), quant.INT4)
    v.offer(7, "L0.E0", sent, honest_but_int4, 0)
    asyncio.run(v.drain())
    assert v.rep.get("peer7")["mismatches"] == 1


def test_off_by_default_on_the_own_mesh_no_draws_no_compute():
    calls = []
    v = verify.Verifier(verify.Policy(), verify.Reputation(), key_of=lambda h: (f"node:{h}", False),
                        reference=lambda e, x: calls.append(e))
    v.refresh(False)
    assert v.on is False                         # the hot path skips offer() entirely
    sent = quant.to_proto(torch.randn(1, HIDDEN), quant.FP16)
    for _ in range(500):                         # even if offered, the own-mesh rate is 0
        v.offer(2, "L0.E0", sent, sent, 0)
    asyncio.run(v.drain())
    assert v.stats["sampled"] == 0 and not calls and v.trust(2) == 1.0


def test_probation_checks_new_peers_more():
    v = _verifier(public_rate=0.02, probation_rate=0.1, probation_checks=3, probation_s=0)
    assert v.rate(5)[0] == 0.1
    for _ in range(3):
        v.rep.record("peer5", "ok")
    assert v.rate(5)[0] == 0.02 and not v.rep.probation("peer5")


def test_reputation_is_persisted(tmp_path):
    path = str(tmp_path / "rep.db")
    r = verify.Reputation(path)
    for _ in range(10):
        r.record("k", "ok")
    r.record("k", "timeout")
    r.record("bad", "mismatch")
    score = r.score("k")
    r.close()
    r2 = verify.Reputation(path)
    assert r2.score("k") == pytest.approx(score) and r2.get("k")["verified"] == 10 and r2.get("k")["timeouts"] == 1
    assert r2.get("bad")["mismatches"] == 1 and r2.score("bad") == pytest.approx(verify.START * 0.25)
    assert r2.score("fresh") == verify.START and r2.probation("fresh")


def test_scores_rise_slowly_and_fall_sharply():
    r = verify.Reputation()
    for _ in range(200):
        r.record("k", "ok")
    high = r.score("k")
    assert high > 0.9
    r.record("k", "mismatch")
    assert r.score("k") < 0.25 * high + 1e-9
    for _ in range(10000):
        r.record("u", "uptime")
    assert r.score("u") <= verify.UPTIME_CAP          # uptime alone never buys full trust
    r.record("x", "integrity_fail")
    assert r.banned("x")


# -- redundancy, canaries, capacity challenges -------------------------------------------

def _dispatcher(bad=(), delay=None, noise=0.05):
    calls = []

    async def dispatch(host, eid, tensor, layer):
        calls.append(host)
        if delay and host in delay:
            await asyncio.sleep(delay[host])
        return _cheat(eid, tensor, noise) if host in bad else _honest(eid, tensor)
    return dispatch, calls


def test_redundancy_sends_to_a_second_copy_and_penalises_the_outlier():
    for referee in ("local", "third copy"):
        dispatch, calls = _dispatcher(bad={7})
        v = _verifier(public_rate=1.0, probation_rate=1.0, redundancy=1.0, canary_rate=0.0)
        v.dispatch, v.copies = dispatch, (lambda eid: [6, 7, 8])
        if referee == "third copy":
            v.reference = None
        sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
        v.offer(6, "L0.E1", sent, _honest("L0.E1", sent), 0)       # peer 6 answered honestly
        v.rng.choice = lambda xs: 7 if 7 in xs else xs[0]          # the second copy is the cheat
        asyncio.run(v.drain())
        snap = v.rep.snapshot()
        assert snap["peer7"]["mismatches"] == 1 and snap["peer6"]["mismatches"] == 0, referee
        assert snap["peer6"]["verified"] == 1 and v.stats["redundant"] == 1
        assert calls[0] == 7 and (referee == "local" or calls[1] == 8)


def test_redundancy_never_sends_a_row_to_a_host_that_may_not_see_it():
    """A private-mode (or edge-layer) call to a trusted copy: the second copy must be trusted too,
    else the check falls back to a local recompute and no untrusted host gets the row."""
    dispatch, calls = _dispatcher()
    v = _verifier(public_rate=1.0, probation_rate=1.0, redundancy=1.0, canary_rate=0.0)
    v.dispatch, v.copies, v.may_see = dispatch, (lambda eid: [6, 7, 8]), (lambda h: h == 6)
    for _ in range(5):
        sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
        v.offer(6, "L0.E1", sent, _honest("L0.E1", sent), 0)
    asyncio.run(v.drain())
    assert calls == [] and v.stats["redundant"] == 0 and v.rep.snapshot()["peer6"]["verified"] == 5
    v.may_see = lambda h: h in (6, 8)                               # a trusted second copy is fine
    sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    v.offer(6, "L0.E1", sent, _honest("L0.E1", sent), 0)
    asyncio.run(v.drain())
    assert calls == [8]


def test_canaries_catch_a_cheat_and_pass_an_honest_peer():
    for host, expect in ((8, True), (7, False)):
        # the canary goes out as INT4, where a 5% tamper can hide in honest noise (see the tolerance
        # test above), and its input is fresh each run: cheat by 15% so the check is not a coin toss
        dispatch, calls = _dispatcher(bad={7}, noise=0.15)
        v = _verifier(public_rate=0.0, probation_rate=0.0, canary_rate=1.0)
        v.dispatch, v.encoding_for = dispatch, (lambda h: quant.INT4)
        seed = quant.to_proto(torch.randn(3, HIDDEN), quant.INT4)
        v.offer(host, "L1.E2", seed, _honest("L1.E2", seed), 1)
        assert v.queue[0][0] == "canary"
        asyncio.run(v.drain())
        assert calls == [host] and v.stats["canaries"] == 1
        assert (v.rep.get(f"peer{host}")["canary_fails"] == 0) == expect


def test_canary_inputs_are_fresh_not_replays():
    seen = []

    async def dispatch(host, eid, tensor, layer):
        seen.append(quant.from_proto(tensor))
        return _honest(eid, tensor)
    v = _verifier(canary_rate=1.0)
    v.dispatch = dispatch
    seed = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    asyncio.run(v.canary(8, "peer8", "L0.E0", seed, 0))
    assert not torch.equal(seen[0], quant.from_proto(seed))


def test_capacity_challenge_flags_an_overstated_claim():
    dispatch, _ = _dispatcher(delay={7: 0.3})
    v = _verifier(challenge_rows=8, challenge_floor_ms=150.0)   # room for a loaded CI runner; 300 ms stays slow
    v.dispatch, v.capacity_of, v.my_capacity = dispatch, (lambda h: 50.0), 1.0
    slow = asyncio.run(v.challenge(7, "L0.E0"))
    fast = asyncio.run(v.challenge(8, "L0.E0"))
    assert slow["fast_enough"] is False and slow["correct"] and v.rep.get("peer7")["capacity_fails"] == 1
    assert fast["fast_enough"] and v.rep.get("peer8")["capacity_fails"] == 0


def test_policy_parsing_is_type_checked():
    assert verify.parse_policy(["public_rate=0.05,own_rate=0.01", "reputation_routing=off"]) == \
        {"public_rate": 0.05, "own_rate": 0.01, "reputation_routing": False}
    with pytest.raises(ValueError):
        verify.parse_policy(["public_rate=2"])
    with pytest.raises(ValueError):
        verify.parse_policy(["nope=1"])


# -- routing -----------------------------------------------------------------------------

def test_routing_refuses_untrusted_hosts_and_falls_back_cleanly():
    v = _verifier()
    v.release = type("R", (), {"digest": "sha256:mine"})()
    v.check_release(7, "sha256:other")
    v.check_release(8, "sha256:mine")
    assert v.trust(7) == 0.0 and v.trust(8) > 0
    rc = RoutingClient(1)
    for h in (7, 8):
        rc.set_trust(h, v.trust(h))
    assert {rc.choose([7, 8]) for _ in range(50)} == {8}
    with pytest.raises(Refused):
        rc.choose([7])
    rc.invalidate("e", 1, [7, 8])
    assert rc.alternate("e", 8) is None                # never hedge to a refused host


# -- model integrity ---------------------------------------------------------------------

def _model_dir(tmp_path, ids=("L0.E0", "L0.E1", "L1.E0")):
    d = tmp_path / "model"
    os.makedirs(d / "experts")
    for eid in ids:
        weights.write_expert(str(d / "experts" / f"{eid}.safetensors"), _w(eid))
    weights.write_dense(str(d / "dense.safetensors"), {"embed": torch.randn(4, 4)})
    (d / "arch.json").write_text(json.dumps({"name": "tiny"}))
    return str(d)


def test_signed_release_detects_changed_experts_files_and_manifests(tmp_path):
    d = _model_dir(tmp_path)
    ident = identity.load_or_create(str(tmp_path / "home"))
    rel = verify.sign_release(d, ident)
    assert set(rel["body"]["experts"]) == {"L0.E0", "L0.E1", "L1.E0"} and rel["body"]["model"] == "tiny"
    r = verify.load_release(d, {ident.key})
    assert r.trusted is True and r.check_file(d, "dense.safetensors") and verify.load_release(d).trusted is None
    r.check_expert("L0.E0", weights.read_bytes(os.path.join(d, "experts", "L0.E0.safetensors")))
    w = _w("L0.E1")
    w["down"][0, 0] += 0.5
    with pytest.raises(verify.IntegrityError):
        r.check_expert("L0.E1", w)
    with pytest.raises(verify.IntegrityError):
        r.check_expert("L9.E9", w)                     # not in the release at all
    with pytest.raises(verify.IntegrityError):         # pinned signers are enforced, not just recorded
        verify.load_release(d, {"0" * 64})
    weights.write_dense(os.path.join(d, "dense.safetensors"), {"embed": torch.zeros(4, 4)})
    assert not r.check_file(d, "dense.safetensors")
    man = json.load(open(os.path.join(d, verify.RELEASE_FILE)))
    man["body"]["experts"]["L0.E1"] = verify.expert_digest(w)       # forge the list
    json.dump(man, open(os.path.join(d, verify.RELEASE_FILE), "w"))
    with pytest.raises(verify.IntegrityError):
        verify.load_release(d)


def test_a_release_covers_the_prediction_head(tmp_path):
    """Qwen4's mtp.safetensors: a changed one, and one added to a release that has none, are caught before a
    model loads (HFEngine.load checks the listed files and refuses the unlisted)."""
    d = _model_dir(tmp_path)
    ident = identity.load_or_create(str(tmp_path / "home"))
    verify.sign_release(d, ident)
    head = os.path.join(d, "mtp.safetensors")
    weights.write_tensors(head, {"mtp.fe": torch.ones(4, 4)}, {"format": "brahma-mtp-v1"})
    assert verify.load_release(d).unlisted(d) == ["mtp.safetensors"]
    r = verify.Release(verify.sign_release(d, ident))
    assert r.unlisted(d) == [] and r.check_file(d, "mtp.safetensors")
    weights.write_tensors(head, {"mtp.fe": torch.zeros(4, 4)}, {"format": "brahma-mtp-v1"})
    assert not r.check_file(d, "mtp.safetensors")


def test_release_cli_signs_verifies_and_trusts(tmp_path, monkeypatch, capsys):
    import importlib
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    d = _model_dir(tmp_path)
    cli.main(["release", "sign", d])
    cli.main(["release", "verify", d])
    assert "3/3 experts match" in capsys.readouterr().out
    weights.write_expert(os.path.join(d, "experts", "L0.E0.safetensors"),
                         {k: v.half() * 2 for k, v in _w("L0.E0").items()})
    with pytest.raises(SystemExit):
        cli.main(["release", "verify", d])
    assert "MISMATCH: L0.E0" in capsys.readouterr().out
    cli.save_config({"node_id": 1})
    key = identity.load_or_create(cli.HOME).key
    cli.main(["release", "trust", key])
    assert json.load(open(cli.CONFIG))["release_keys"] == [key]
    assert cli.node_argv({**_argv_cfg(), "verify": ["public_rate=0.05"]})[-2:] == ["--verify", "public_rate=0.05"]


def _argv_cfg():
    return {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "d",
            "dashboard_port": 2, "model_dir": "m", "cache_mb": 10}


def test_release_facts_put_a_checksum_on_every_expert(tmp_path):
    d = _model_dir(tmp_path)
    verify.sign_release(d, identity.load_or_create(str(tmp_path / "home")))
    facts = verify.release_facts(d, "tiny")
    sums = {s: o for s, p, o in facts if p == "bm:checksum"}
    assert set(sums) == {"tiny:L0.E0", "tiny:L0.E1", "tiny:L1.E0"}
    assert all("sha256:" in o for o in sums.values())
    assert any(p == "bm:signedBy" for _, p, _ in facts)


def test_lru_refuses_weights_the_check_rejects(tmp_path):
    cache = LRUExpertCache(str(tmp_path / "nvme"), 4, loader=lambda e: _w(e))
    good = verify.expert_digest(_w("L0.E0"))
    rel = verify.Release.__new__(verify.Release)
    rel.experts, rel.verified, rel.refused = {"L0.E0": good, "L0.E1": "sha256:00"}, {}, {}
    cache.check = rel.check_expert
    cache.get("L0.E0")
    with pytest.raises(verify.IntegrityError):
        cache.get("L0.E1")
    assert "L0.E1" not in cache.cache


# -- a converted (real-format) model: HFEngine's batch executor and release.json on disk ----

def _real_model(tmp_path):
    from dataclasses import asdict

    from test_model_graph import _tiny
    a, dense, experts = _tiny()
    d = tmp_path / "real"
    os.makedirs(d / "experts")
    weights.write_dense(str(d / "dense.safetensors"), dense)
    for eid, w in experts.items():
        weights.write_expert(str(d / "experts" / f"{eid}.safetensors"), w)
    (d / "arch.json").write_text(json.dumps(asdict(a)))
    return str(d), a


async def _real_nodes(tmp_path, model_dir, **policy):
    from brahma.config import NodeConfig
    from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    nodes, servers = [], []
    for i in (1, 2):
        server = grpc.aio.server()
        port = server.add_insecure_port("127.0.0.1:0")
        cfg = NodeConfig(node_id=i, port=port, emulate=False, data_dir=str(tmp_path / "data"), profile_disk_mb=1,
                         verify=dict(policy))
        node = ShardNode(cfg, RealSpec(model_dir))
        pb_grpc.add_ClusterMeshServiceServicer_to_server(node, server)
        await server.start()
        nodes.append(node)
        servers.append(server)
    members = {nd.node_id: {**nd.members[nd.node_id]} for nd in nodes}
    for nd in nodes:
        nd.members = dict(members)
    return nodes, servers


async def _close(nodes, servers):
    for nd in nodes:
        await nd.peers.close()
        nd.verifier.rep.close()
    for s in servers:
        await s.stop(0)


async def test_real_node_loads_release_json_and_refuses_a_changed_expert_file(tmp_path):
    """A file changed after signing is refused where the node uses it (hosting it is brahma-expertd's
    check: hosting.rs, a_release_refuses_files_that_do_not_match_it)."""
    model_dir, a = _real_model(tmp_path)
    verify.sign_release(model_dir, identity.load_or_create(str(tmp_path / "home")))
    p = os.path.join(model_dir, "experts", "L1.E1.safetensors")
    w = {k: v.clone() for k, v in weights.read_expert(p).items()}
    w["up"][0, 0] += 1.0                                          # one corrupted file after signing
    weights.write_expert(p, w)
    nodes, servers = await _real_nodes(tmp_path, model_dir)
    node = nodes[0]
    try:
        assert node.release is not None and node._describe()["release"] == node.release.digest
        await hostkit.place(node, ["L1.E0", "L1.E1"])
        node.experts.get("L1.E0")
        with pytest.raises(verify.IntegrityError):
            node.experts.get("L1.E1")
        assert "L1.E0" in node.hosted and "L1.E1" not in node.hosted
        facts = verify.release_facts(model_dir, "tiny")
        assert sum(1 for _, p, _ in facts if p == "bm:checksum") == 2 * a.experts
        # A peer whose record carries another release is refused by routing.
        node.verifier.key_of = lambda h: (f"peer{h}", h != 1)
        node.verifier.check_release(2, "sha256:" + "1" * 64)
        assert node.verifier.trust(2) == 0.0
    finally:
        await _close(nodes, servers)


async def test_tampered_release_manifest_fails_closed(tmp_path):
    model_dir, _ = _real_model(tmp_path)
    verify.sign_release(model_dir, identity.load_or_create(str(tmp_path / "home")))
    path = os.path.join(model_dir, verify.RELEASE_FILE)
    man = json.load(open(path))
    man["body"]["model"] = "something else"
    json.dump(man, open(path, "w"))
    nodes, servers = await _real_nodes(tmp_path, model_dir)
    node = nodes[0]
    try:
        assert node.release is None and node.release_error
        assert node.hosting_settings()["release_error"] == node.release_error   # brahma-expertd hosts nothing
        await hostkit.place(node, ["L0.E0"])
        with pytest.raises(verify.IntegrityError):
            node.experts.get("L0.E0")
    finally:
        await _close(nodes, servers)


# -- review fixes: digest failures, re-pulled weights, signer pinning, backpressure, far sites --

class _Rel:
    def __init__(self, experts):
        self.experts, self.digest = experts, "sha256:mine"


def test_a_failed_digest_reply_is_skipped_and_a_wrong_digest_ban_expires():
    want = verify.expert_digest(_w("L0.E0"))
    replies = {7: None, 8: "garbage", 9: "sha256:" + "f" * 64}

    async def digest_of(h, eid):
        return replies[h]
    dispatch, _ = _dispatcher()
    v = _verifier(challenge_rows=4)
    v.dispatch, v.digest_of, v.release = dispatch, digest_of, _Rel({"L0.E0": want})
    for h in (7, 8):                                   # timeout / not hosted / malformed: no ban
        r = asyncio.run(v.challenge(h, "L0.E0"))
        assert "integrity" not in r and r["correct"]
        assert not v.rep.banned(f"peer{h}") and f"peer{h}" not in v.refused and v.trust(h) > 0
    assert asyncio.run(v.challenge(9, "L0.E0")) == {"integrity": False}
    assert v.rep.banned("peer9") and v.trust(9) == 0.0
    replies[9] = want                                  # it now serves the release
    asyncio.run(v.challenge(9, "L0.E0"))
    assert "peer9" not in v.refused
    v.rep.rows["peer9"]["integrity_at"] -= verify.INTEGRITY_BAN_S + 1
    for _ in range(200):
        v.rep.record("peer9", "ok")
    assert not v.rep.banned("peer9")


def test_integrity_ban_time_is_persisted(tmp_path):
    path = str(tmp_path / "rep.db")
    r = verify.Reputation(path)
    r.record("k", "integrity_fail")
    r.close()
    r = verify.Reputation(path)
    assert r.banned("k") and r.rows["k"]["integrity_at"] > 0
    r.close()


def test_release_rehashes_weights_from_a_new_copy():
    w = _w("L0.E0")
    rel = verify.Release.__new__(verify.Release)
    rel.experts, rel.verified, rel.refused = {"L0.E0": verify.expert_digest(w)}, {}, {}
    rel.check_expert("L0.E0", w, tag=("ino", 1))
    rel.check_expert("L0.E0", {k: v * 2 for k, v in w.items()}, tag=("ino", 1))   # same copy: cached
    with pytest.raises(verify.IntegrityError):         # pulled weights (no tag) are always hashed
        rel.check_expert("L0.E0", {k: v * 2 for k, v in w.items()})
    with pytest.raises(verify.IntegrityError):         # a replaced file (new tag) is hashed again
        rel.check_expert("L0.E0", {k: v * 2 for k, v in w.items()}, tag=("ino", 2))
    assert "L0.E0" not in rel.verified


async def test_node_rechecks_an_expert_file_replaced_after_verification(tmp_path):
    model_dir, _ = _real_model(tmp_path)
    verify.sign_release(model_dir, identity.load_or_create(str(tmp_path / "home")))
    nodes, servers = await _real_nodes(tmp_path, model_dir)
    node = nodes[0]
    try:
        os.link(node._source_file("L1.E0"), node.experts.path("L1.E0"))       # brahma-expertd's hard link
        await hostkit.place(node, ["L1.E0"])
        good = node.experts.get_raw("L1.E0")
        assert "L1.E0" in node.hosted and "L1.E0" in node.release.verified
        bad = {k: v.half() * 2 for k, v in good.items()}
        with pytest.raises(verify.IntegrityError):     # the move-in path: fresh weights, always hashed
            node._check_expert("L1.E0", bad, fresh=True)
        node.hosted["L1.E0"] = "active"
        p = node.experts.path("L1.E0")
        os.remove(p)                                   # replace the hosted file (hard link to the source)
        weights.write_expert(p, bad)                   # well formed, wrong weights
        node.experts.drop("L1.E0")
        with pytest.raises(verify.IntegrityError):
            node.experts.get("L1.E0")
        assert "L1.E0" not in node.hosted
    finally:
        await _close(nodes, servers)


def test_pinned_signer_is_enforced_by_the_cli(tmp_path, monkeypatch, capsys):
    import importlib
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    d = _model_dir(tmp_path)
    verify.sign_release(d, identity.load_or_create(str(tmp_path / "someone-else")))
    cli.save_config({"node_id": 1, "release_keys": [identity.load_or_create(cli.HOME).key]})
    with pytest.raises(SystemExit) as e:
        cli.main(["release", "verify", d])
    assert "not a trusted release key" in str(e.value)


def test_backpressure_and_local_errors_are_not_timeouts():
    outcomes = {7: verify.PeerBusy("OVERLOADED"), 8: RuntimeError("our side"), 9: asyncio.TimeoutError()}

    class Deadline(Exception):
        def code(self):
            return grpc.StatusCode.DEADLINE_EXCEEDED
    outcomes[10] = Deadline()

    async def dispatch(host, eid, tensor, layer):
        raise outcomes[host]
    v = _verifier(canary_rate=1.0)
    v.dispatch = dispatch
    seed = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    for h in outcomes:
        asyncio.run(v.canary(h, f"peer{h}", "L0.E0", seed, 0))
    assert [v.rep.get(f"peer{h}")["timeouts"] for h in outcomes] == [0, 0, 1, 1]
    assert v.rep.score("peer7") == verify.START and v.stats["skipped"] == 2


def test_release_refusal_lifts_when_the_peer_advertises_our_release():
    v = _verifier()
    v.release = _Rel({})
    v.check_release(7, "sha256:old")
    assert v.trust(7) == 0.0
    v.check_release(7, "sha256:mine")
    assert v.trust(7) > 0 and "peer7" not in v.refused


def test_far_site_members_are_charged_to_the_leader_that_vouches_for_them():
    lead = "a" * 64
    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0)
    v.key_of = lambda h: (verify.voucher_key(lead, h), True) if h > 100 else (lead, True)
    sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    v.offer(101, "L0.E0", sent, _cheat("L0.E0", sent, noise=0.5), 0)
    asyncio.run(v.drain())
    assert v.rep.get(verify.voucher_key(lead, 101))["mismatches"] == 1
    assert v.rep.get(lead)["mismatches"] == 1              # the leader answers for it
    # A "new" member id under the same leader starts no higher than the leader's own score.
    assert v.trust(102) <= v.rep.score(lead) < verify.START
    assert verify.voucher_of(verify.voucher_key(lead, 5)) == lead and verify.voucher_of(lead) is None


def test_passed_checks_feed_receipts_verified_rows():
    """Verification -> receipts: a call that passes a spot check adds its rows as verified work
    (node.ReceiptWork, signed into receipts by the front); a mismatch adds nothing."""
    from brahma.node import ReceiptWork
    work = ReceiptWork()
    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0)
    v.on_verified = lambda host, eid, rows: work.verified(host, "m", "expert", rows)
    torch.manual_seed(2)
    for host in (7, 8):
        sent = quant.to_proto(torch.randn(3, HIDDEN), quant.FP16)
        work.record(host, "m", "expert", ["L0.E0"], 3)
        v.offer(host, "L0.E0", sent, _cheat("L0.E0", sent) if host == 7 else _honest("L0.E0", sent), 0)
    asyncio.run(v.drain())
    assert work.take(lambda n: None)["verified"] == [{"worker": 8, "model": "m", "kind": "expert", "rows": 3}]


def test_federated_sessions_cannot_read_the_reputation_table():
    from brahma.generated import cluster_mesh_pb2 as pb
    from brahma.node import ShardNode
    from brahma.rpc import SESSION_HEADER

    class Ctx:
        def __init__(self, md):
            self.md = md

        def invocation_metadata(self):
            return self.md

    class N:
        public = None
        coordinator = None
        federation = None
        members, federated = {}, {}
        _authorize_federated = ShardNode._authorize_federated
        _session_caller = ShardNode._session_caller
        _followed_coordinator = ShardNode._followed_coordinator

        async def op_verification(self, p):
            return {"reputation": {"k": 1.0}}
    req = pb.ControlRequest(op="verification", json="{}")
    far = asyncio.run(ShardNode.Control(N(), req, Ctx([(SESSION_HEADER, "t")])))
    assert not far.ok and "federated" in far.error
    here = asyncio.run(ShardNode.Control(N(), req, Ctx([])))
    assert here.ok and json.loads(here.json)["reputation"] == {"k": 1.0}
