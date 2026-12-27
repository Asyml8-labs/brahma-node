# SPDX-License-Identifier: AGPL-3.0-only
"""Verification and precision accuracy: spot-check tolerance by kernel x wire, CSPRNG draws,
poisoning defaults (probation rate, independent redundancy, FP16 to internet peers), accuracy-first
expert precision held for the node's life and preferred by routing, consistent fallback rounding,
INT4/INT4H wire encodings, and the owner's say over member chats in mesh mode."""
import asyncio
import random
import types

import numpy as np
import pytest
import torch

from brahma import quant, verify
from brahma.membership import XPREC
from brahma.kernels import ExpertKernel, expert_forward
from brahma.routing import RoutingClient
from tinymodel import expert_weights as _w
import hostkit

HIDDEN = 256
DT = {verify.K_FP32: torch.float32, verify.K_FP16: torch.float16, verify.K_BF16: torch.bfloat16,
      verify.K_INT8: torch.int8}


def _ref(eid, x):
    with torch.no_grad():
        return expert_forward(_w(eid), x.reshape(-1, HIDDEN).float()).view(x.shape)


def _answer(eid, sent, kernel=verify.K_FP32, noise=0.0, seed=1):
    """A peer's answer: `kernel` on the decoded input, plus optional relative noise, in the input's encoding."""
    x = quant.from_proto(sent)
    with torch.no_grad():
        y = ExpertKernel(_w(eid), DT[kernel])(x.reshape(-1, HIDDEN)).view(x.shape)
    if noise:
        y = y + noise * y.norm() / y.numel() ** 0.5 * torch.randn(y.shape, generator=torch.Generator().manual_seed(seed))
    return quant.to_proto(y, sent.encoding)


def _verifier(**policy):
    return verify.Verifier(verify.Policy(**policy), verify.Reputation(), key_of=lambda h: (f"peer{h}", True),
                           reference=_ref, seed=3, hidden=HIDDEN)


# -- 1. spot-check tolerance by kernel x wire ---------------------------------------------------

WIRES = [quant.FP32, quant.FP16, quant.INT8]


@pytest.mark.parametrize("kernel", [verify.K_FP32, verify.K_FP16, verify.K_BF16, verify.K_INT8])
@pytest.mark.parametrize("enc", WIRES)
def test_honest_kernels_pass_their_row_and_a_2pct_tamper_fails(kernel, enc):
    torch.manual_seed(0)
    tol = verify.tolerance(enc, kernel)
    honest, cheat = [], []
    for e in range(4):
        eid = f"L0.E{e}"
        for rows, scale in ((1, 0.3), (4, 1.0), (16, 3.0)):
            sent = quant.to_proto(torch.randn(rows, HIDDEN) * scale, enc)
            ref = _ref(eid, quant.from_proto(sent))
            honest.append(verify.compare(ref, quant.from_proto(_answer(eid, sent, kernel)), enc))
            # a careful cheat: exact FP32 math plus 2% relative noise, claiming this kernel
            cheat.append(verify.compare(ref, quant.from_proto(_answer(eid, sent, verify.K_FP32, noise=0.02, seed=e)), enc))
    assert max(honest) < 0.8 * tol, (max(honest), tol)
    assert min(cheat) > tol, (min(cheat), tol)


def test_unknown_kernel_gets_the_widest_row_and_the_kernel_matters():
    for enc in WIRES + [quant.INT4, quant.INT4H]:
        assert verify.tolerance(enc) == verify.tolerance(enc, verify.K_INT8) == verify.TOLERANCE[enc]
        assert verify.tolerance(enc, verify.K_FP32) <= verify.tolerance(enc, verify.K_FP16) \
            <= verify.tolerance(enc, verify.K_BF16) <= verify.tolerance(enc, verify.K_INT8)
    # an internet peer's FP16 wire: a cheat must stay under ~1.7% (it was 5% under INT4)
    assert verify.tolerance(quant.FP16) < 0.02 < verify.TOLERANCES[verify.K_INT8][quant.INT4]


def test_honest_bf16_and_int8_peers_are_not_penalised_and_a_false_fp32_claim_is():
    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=0.0)
    torch.manual_seed(2)
    for i in range(12):
        eid = f"L0.E{i % 4}"
        sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
        v.offer(5, eid, sent, _answer(eid, sent, verify.K_BF16), 0, verify.K_BF16)      # says BF16
        v.offer(6, eid, sent, _answer(eid, sent, verify.K_INT8), 0, verify.K_INT8)      # says INT8
        v.offer(7, eid, sent, _answer(eid, sent, verify.K_INT8), 0)                     # an older peer: says nothing
        v.offer(8, eid, sent, _answer(eid, sent, verify.K_INT8), 0, verify.K_FP32)      # INT8 math, claims FP32
        asyncio.run(v.drain())
    snap = v.rep.snapshot()
    for h in (5, 6, 7):
        assert snap[f"peer{h}"]["mismatches"] == 0 and snap[f"peer{h}"]["verified"] == 12, h
    assert snap["peer8"]["mismatches"] >= 10
    assert any(k.startswith("spot:BF16/") for k in v.snapshot()["max_error"])


def _gw(eid):
    return {n: v.half().float() for n, v in _w(eid, ffn=256).items()}   # FP16-held, like an expert file


def _gref(eid, x, precision=None):
    with torch.no_grad():
        return ExpertKernel(_gw(eid), precision or torch.float32)(x.reshape(-1, HIDDEN).float()).view(x.shape)


def _ganswer(eid, sent, precision, noise=0.0):
    y = _gref(eid, quant.from_proto(sent), precision)
    if noise:
        y = y + noise * y.norm() / y.numel() ** 0.5 * torch.randn(y.shape, generator=torch.Generator().manual_seed(9))
    return quant.to_proto(y, sent.encoding)


@pytest.mark.skipif(__import__("brahma.kernels", fromlist=["native"]).native() is None, reason="Rust kernels not built")
def test_ggml_peers_are_checked_at_their_own_format():
    """A Q8_0 or Q4_K host is recomputed at its format, so honest ones pass the BF16-sized row; FP32
    math claiming Q4_K, Q4_K math claiming FP32, and a 2% tamper all fail."""
    v = verify.Verifier(verify.Policy(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=0.0),
                        verify.Reputation(), key_of=lambda h: (f"peer{h}", True), reference=_gref, seed=3,
                        hidden=HIDDEN)
    q8, q4 = verify._KERNEL_OF["q8_0"], verify._KERNEL_OF["q4_k"]
    torch.manual_seed(4)
    for i in range(8):
        eid = f"L0.E{i % 2}"
        sent = quant.to_proto(torch.randn(3, HIDDEN), quant.FP16)
        v.offer(5, eid, sent, _ganswer(eid, sent, "q8_0"), 0, q8)
        v.offer(6, eid, sent, _ganswer(eid, sent, "q4_k"), 0, q4)
        v.offer(7, eid, sent, _ganswer(eid, sent, None), 0, q4)                     # FP32 math, claims Q4_K
        v.offer(8, eid, sent, _ganswer(eid, sent, "q4_k"), 0, verify.K_FP32)        # Q4_K math, claims FP32
        v.offer(9, eid, sent, _ganswer(eid, sent, "q4_k", noise=0.02), 0, q4)       # tampered
        asyncio.run(v.drain())
    snap = v.rep.snapshot()
    for h in (5, 6):
        assert snap[f"peer{h}"]["mismatches"] == 0 and snap[f"peer{h}"]["verified"] == 8, h
    for h in (7, 8, 9):
        assert snap[f"peer{h}"]["mismatches"] >= 6, h
    assert any(k.startswith("spot:Q4_K/") for k in v.snapshot()["max_error"])


@pytest.mark.skipif(__import__("brahma.kernels", fromlist=["native"]).native() is None, reason="Rust kernels not built")
def test_disagreeing_ggml_copy_is_refereed_at_its_own_format():
    """An honest Q4_K host and a tampering second copy disagree: the local referee reruns each answer at
    its own format, so the Q4_K host is cleared and the tamper caught."""
    q4 = verify._KERNEL_OF["q4_k"]

    async def dispatch(host, eid, tensor, layer):
        return _ganswer(eid, tensor, None, noise=0.05), verify.K_FP32         # the second copy tampers

    v = verify.Verifier(verify.Policy(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=1.0),
                        verify.Reputation(), key_of=lambda h: (f"peer{h}", True), reference=_gref, seed=3,
                        hidden=HIDDEN)
    v.dispatch, v.copies = dispatch, (lambda eid: [5, 6])
    sent = quant.to_proto(torch.randn(3, HIDDEN), quant.FP16)
    v.offer(5, "L0.E0", sent, _ganswer("L0.E0", sent, "q4_k"), 0, q4)
    asyncio.run(v.drain())
    snap = v.rep.snapshot()
    assert snap["peer5"]["verified"] == 1 and snap["peer5"]["mismatches"] == 0
    assert snap["peer6"]["mismatches"] == 1


def test_redundant_answers_are_compared_with_both_kernels_bounds():
    calls = []

    async def dispatch(host, eid, tensor, layer):
        calls.append(host)
        return _answer(eid, tensor, verify.K_INT8), verify.K_INT8      # the second copy runs INT8

    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=1.0)
    v.dispatch, v.copies = dispatch, (lambda eid: [5, 6])
    sent = quant.to_proto(torch.randn(3, HIDDEN), quant.FP16)
    v.offer(5, "L0.E1", sent, _answer("L0.E1", sent, verify.K_BF16), 0, verify.K_BF16)
    asyncio.run(v.drain())
    snap = v.rep.snapshot()
    assert calls == [6] and snap["peer5"]["verified"] == 1 and snap["peer6"]["verified"] == 1
    assert snap["peer5"]["mismatches"] == snap["peer6"]["mismatches"] == 0


# -- 2. poisoning resistance -------------------------------------------------------------------

def test_poisoning_defaults():
    p = verify.Policy()
    assert p.probation_rate >= 0.25 and p.public_rate > 0 and p.redundancy > 0 and p.own_rate == 0
    # internet peers get FP16 under every policy but fp32 (exact) and int4 (opted in)
    for policy in ("auto", "hybrid", "fp16"):
        assert quant.choose_encoding(policy, 1, 99, lan=False) == quant.FP16, policy
    assert quant.choose_encoding("fp32", 1, 99, lan=False) == quant.FP32
    assert quant.choose_encoding("int4", 1, 99, lan=False) == quant.INT4H
    import dataclasses

    from brahma.config import NodeConfig
    assert {f.name: f.default for f in dataclasses.fields(NodeConfig)}["wire_policy"] == "auto"


def test_redundancy_only_uses_an_independent_operator():
    calls = []

    async def dispatch(host, eid, tensor, layer):
        calls.append(host)
        return _answer(eid, tensor)

    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=1.0)
    v.dispatch, v.copies = dispatch, (lambda eid: [5, 6, 7])
    v.independent = lambda a, b: {a, b} != {5, 6}            # 6 is 5's operator (same key root or /24)
    v.rng.choice = lambda xs: xs[0]
    sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    v.offer(5, "L0.E2", sent, _answer("L0.E2", sent), 0)
    asyncio.run(v.drain())
    assert calls == [7]
    v.independent = lambda a, b: False                       # no independent copy: recompute here
    v.offer(5, "L0.E2", sent, _answer("L0.E2", sent), 0)
    asyncio.run(v.drain())
    assert calls == [7] and v.rep.snapshot()["peer5"]["verified"] == 2


def test_without_a_local_reference_every_check_goes_to_an_independent_copy():
    calls = []

    async def dispatch(host, eid, tensor, layer):
        calls.append(host)
        return _answer(eid, tensor)

    v = _verifier(public_rate=1.0, probation_rate=1.0, canary_rate=0.0, redundancy=0.0)
    v.dispatch, v.copies, v.reference = dispatch, (lambda eid: [5, 7]), None
    for _ in range(3):
        sent = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
        v.offer(5, "L0.E2", sent, _answer("L0.E2", sent), 0)
    asyncio.run(v.drain())
    assert calls == [7, 7, 7] and v.stats["redundant"] == 3 and v.rep.snapshot()["peer5"]["verified"] == 3


def test_node_independence_is_by_key_root_and_network():
    from brahma import node as nodemod
    fake = types.SimpleNamespace(
        trust=types.SimpleNamespace(trusted=lambda h: h == 1),
        members={2: {"key": "A", "host": "203.0.113.5"}, 3: {"key": "B", "host": "203.0.113.9"},
                 4: {"key": "C", "host": "198.51.100.7"}, 5: {"key": "A", "host": "192.0.2.1"}},
        federated={})
    fake._verify_key = lambda n: (fake.members[n]["key"], True)
    ind = lambda a, b: nodemod.ShardNode._independent(fake, a, b)      # noqa: E731
    assert ind(2, 1) and ind(1, 2)              # an own (trusted) node referees anyone
    assert not ind(2, 3)                        # one /24
    assert not ind(2, 5)                        # one key on two networks
    assert ind(2, 4)


# -- 3. verifier randomness --------------------------------------------------------------------

def test_sampling_uses_the_os_csprng_and_probes_have_their_own_seeds():
    v = verify.Verifier(verify.Policy(), verify.Reputation(), key_of=lambda h: (f"peer{h}", True),
                        reference=_ref, hidden=HIDDEN)
    assert isinstance(v.rng, random.SystemRandom) and v._seeds is None

    class NoBits(random.SystemRandom):
        def getrandbits(self, k):                # probes must not draw their seeds from the sampling stream
            if k > 16:
                raise AssertionError("probe seeded from the sampling RNG")
            return super().getrandbits(k)

    v.rng = NoBits()
    got = []

    async def dispatch(host, eid, tensor, layer):
        got.append(quant.from_proto(tensor))
        return _answer(eid, tensor)

    v.dispatch, v.experts_on = dispatch, (lambda h: ["L0.E0"])
    seed = quant.to_proto(torch.randn(2, HIDDEN), quant.FP16)
    assert asyncio.run(v.canary(5, "peer5", "L0.E0", seed, 0)) is True
    assert asyncio.run(v.canary(5, "peer5", "L0.E0", seed, 0)) is True
    assert asyncio.run(v.challenge(5))["correct"] is True
    assert not torch.equal(got[0], got[1])        # fresh noise per canary
    seeds = {v._fresh_seed() for _ in range(64)}
    assert len(seeds) == 64 and max(seeds) < 2 ** 63


# -- 4. accuracy-first precision, held for the node's life, preferred by routing -----------------

@pytest.fixture(autouse=True)
def _torch_kernels(monkeypatch):
    """These tests plan precision for the torch kernels (exact = FP32); with brahma._native built,
    `auto` takes native FP16 instead (tests/test_native_kernels.py covers that)."""
    from brahma import kernels
    monkeypatch.setattr(kernels, "exact_dtype", lambda: torch.float32)
    monkeypatch.setattr(kernels, "numeric_dtype", lambda dt: dt)


def _fake_node(hosted=10, budget=0.0, mode="auto", served=0):
    """A stand-in node that plans its precision (ShardNode._plan_precision; the plan itself is
    native/dataplane/src/precision.rs, tested there) and records what it advertises."""
    from brahma import node as nodemod
    infos = []
    fake = types.SimpleNamespace(
        spec=types.SimpleNamespace(hidden=1024, ffn=512), hosted={f"e{i}": "active" for i in range(hosted)},
        expert_mb=3.0, ram_budget_mb=budget, kernel_dtype=torch.float32, node_id=1, served=served,
        _precision_locked=False, cfg=types.SimpleNamespace(expert_precision=mode),
        experts=types.SimpleNamespace(resize=lambda n: infos.append(("slots", n)), flush_all=lambda: infos.append("flush"),
                                      set_kernel_dtype=lambda d: None),
        discovery=types.SimpleNamespace(update_info=lambda **kv: infos.append(kv)))
    fake.hosted_units = lambda: float(len(fake.hosted))
    plan = lambda: nodemod.ShardNode._plan_precision(fake)                # noqa: E731
    return fake, plan, infos


def _costs(monkeypatch, t32=0.05e-3, t16=0.15e-3, reload=2e-3, tbf=0.08e-3, int8=(0.03e-3, 3e-3)):
    from brahma import kernels
    monkeypatch.setattr(kernels, "precision_costs", lambda h, f: (t32, t16, reload))
    monkeypatch.setattr(kernels, "bf16_cost", lambda h, f: tbf)
    monkeypatch.setattr(kernels, "int8_cost", lambda h, f: int8)


def test_the_node_applies_and_advertises_its_precision_plan(monkeypatch):
    """The node measures kernel costs only when the plan asks (short of RAM), then applies the plan:
    its kernels, its cache size and its advertised precision; once served, the precision is kept."""
    from brahma import kernels
    timed = []
    _costs(monkeypatch)
    real = kernels.precision_costs
    monkeypatch.setattr(kernels, "precision_costs", lambda h, f: timed.append((h, f)) or real(h, f))
    fake, plan, infos = _fake_node(hosted=100, budget=600.0)       # fits at FP32: 100 x 6 MB
    plan()
    assert fake.kernel_dtype == torch.float32 and ("slots", 100) in infos and {"xprec": "fp32"} in infos
    assert timed == []                                             # no costs needed
    fake, plan, infos = _fake_node(hosted=100, budget=310.0)       # fits only at half precision
    plan()
    assert fake.kernel_dtype == torch.bfloat16 and {"xprec": "bf16"} in infos and "flush" in infos
    assert timed == [(1024, 512)] and fake.precision_reason.startswith("FP32 row 0.050 ms")
    monkeypatch.setattr(kernels, "native", lambda: object())       # a ggml format with the Rust kernels
    fake, plan, infos = _fake_node(hosted=100, budget=130.0)
    plan()
    assert fake.kernel_dtype == "q6_k" and {"xprec": "q6_k"} in infos
    # served: placement then adds experts that no longer fit, and FP32 stays (no flush)
    fake, plan, infos = _fake_node(hosted=10, budget=310.0)
    plan()
    fake.served = 1
    fake.hosted = {f"e{i}": "active" for i in range(100)}
    plan()
    assert fake.kernel_dtype == torch.float32 and "flush" not in infos and fake._precision_locked
    fake.served = 0                                                # a telemetry reset does not unlock it
    plan()
    assert fake.kernel_dtype == torch.float32 and ("slots", 51) in infos


def test_routing_prefers_the_most_exact_copies():
    rc = RoutingClient(1)
    for h, rank in {2: 0, 3: 2, 4: 0}.items():
        rc.set_host(h, precision=rank)
    assert {rc.choose([2, 3, 4]) for _ in range(200)} == {2, 4}
    assert rc.choose([3]) == 3                                  # the only copy is still used
    rc.set_host(2, precision=2)
    rc.set_host(4, precision=2)
    assert {rc.choose([2, 3, 4]) for _ in range(300)} == {2, 3, 4}


def _view_node(xprecs: dict, own="fp32", lan=None):
    """The view path from the front's view on: ShardNode._on_view's clean_member ->
    ShardNode._precision_rank -> RoutingClient. (That the front's view keeps a beacon's xprec is
    native/dataplane/tests/membership.rs.) `lan`: ids heard on this LAN (else all)."""
    from brahma import membership as federation
    from brahma.node import ShardNode
    peers = {n: {"host": "h", "port": n, "capacity": 1.0, "board": 1, "tier": "mid", "xprec": x}
             for n, x in xprecs.items()}
    view = {str(n): p for n, p in sorted(peers.items())}
    node = ShardNode.__new__(ShardNode)
    node.node_id, node.federated = 1, {}
    node.federation = None if lan is None else object()
    node.discovery = types.SimpleNamespace(info={"xprec": own}, peers={n: {} for n in (lan or ())})
    node.members = {int(k): federation.clean_member(m) for k, m in view.items()}
    rc = RoutingClient(1)
    for n in (1, *xprecs):
        rc.set_host(n, board=1, precision=node._precision_rank(n))
    return node, rc


def test_an_int8_host_loses_to_an_fp32_copy_through_a_real_view():
    node, rc = _view_node({2: "fp32", 3: "int8"})
    assert (node._precision_rank(2), node._precision_rank(3)) == (0, XPREC.index("int8"))
    assert {rc.choose([2, 3]) for _ in range(200)} == {2}
    assert rc.choose([3]) == 3                                  # the only copy is still used


def test_a_node_keeps_its_own_exact_copy():
    _, rc = _view_node({2: "fp32"})                             # own FP32 ties with the peer's: both stay
    assert {rc.choose([1, 2]) for _ in range(300)} == {1, 2}
    _, rc = _view_node({2: "fp32"}, own="int8")
    assert {rc.choose([1, 2]) for _ in range(200)} == {2}


@pytest.mark.parametrize("bad", ["FP32", "fp64", "", 1, True, ["fp32"], {"a": 1}, None])
def test_a_relayed_view_cannot_carry_a_bad_precision(bad):
    node, rc = _view_node({2: bad, 3: "bf16"})
    assert node.members[2]["xprec"] is None and node._precision_rank(2) == 1     # unknown, and no crash
    assert {rc.choose([2, 3]) for _ in range(100)} == {2}


def test_a_far_peer_cannot_win_calls_by_claiming_fp32():
    node, rc = _view_node({2: "bf16", 3: "fp32"}, lan=[2])       # 3 is off this LAN and says FP32
    assert (node._precision_rank(2), node._precision_rank(3)) == (2, len(XPREC) - 1)
    assert {rc.choose([2, 3]) for _ in range(200)} == {2}
    node, rc = _view_node({2: "q4_k", 3: "fp32"}, lan=[2])       # at the bottom they tie: latency decides
    assert {rc.choose([2, 3]) for _ in range(300)} == {2, 3}


def test_a_hedge_never_races_a_less_exact_copy():
    _, rc = _view_node({2: "fp32", 3: "int8", 4: "fp32"})
    rc.put("L0.E0", 1, [2, 3])
    assert rc.alternate("L0.E0", 2) is None                     # a late FP32 reply is not raced by INT8
    assert rc.alternate("L0.E0", 3) == 2                        # a late INT8 reply may be
    rc.put("L0.E1", 1, [2, 3, 4])
    assert {rc.alternate("L0.E1", 2) for _ in range(50)} == {4}
    assert rc.as_exact([2, 3, 4], 2) == [2, 4]
    assert rc.choose([3]) == 3                                  # the exact copy failed: retries still reach this one


def test_a_members_precision_change_is_a_new_numbers_generation():
    from brahma.node import ShardNode
    node = ShardNode.__new__(ShardNode)
    node.numbers_gen = 0
    node._note_numbers({2: {"board": 1, "xprec": "fp32"}})
    node._note_numbers({2: {"board": 1, "xprec": "fp32"}})
    assert node.numbers_gen == 0
    node._note_numbers({2: {"board": 1, "xprec": "bf16"}})
    assert node.numbers_gen == 1


# -- 5. the fallback rounds like the fast path -----------------------------------------------------

@pytest.mark.parametrize("enc", [quant.FP16, quant.FP32])
def test_compute_here_rounds_through_the_own_link(enc):
    from brahma import node as nodemod
    k = ExpertKernel(_w("L0.E0"), torch.float32)
    fake = types.SimpleNamespace(fallback_experts={"L0.E0": k}, spec=types.SimpleNamespace(hidden=HIDDEN), node_id=1,
                                 wire_encoding=lambda n: enc)
    x = torch.randn(3, HIDDEN)
    got = nodemod.ShardNode._compute_here(fake, "L0.E0", x)
    if enc == quant.FP32:
        assert torch.equal(got, k(x))
    else:                                                       # what the fast path returns
        assert torch.equal(got, k(x.half().float()).half().float())


# -- 6. wire encodings -------------------------------------------------------------------------------

def _old_int4_decode(data, n):
    """The INT4 decoder of earlier releases: the new encoder must stay readable by it."""
    g = -(-n // 64)
    scale = np.frombuffer(data[: 2 * g], dtype=np.float16).astype(np.float32)
    body = np.frombuffer(data[2 * g:], dtype=np.uint8)
    q = np.empty(body.size * 2, dtype=np.float32)
    q[0::2], q[1::2] = (body & 0x0F).astype(np.int16) - 8, (body >> 4).astype(np.int16) - 8
    return (q.reshape(g, 64) * scale[:, None]).reshape(-1)[:n]


def test_int4_uses_the_full_range_the_plain_decoder_reads_it_and_int4h_fixes_outliers():
    torch.manual_seed(0)
    x = torch.randn(64, 1024)
    out = x.clone()
    out[:, 7] *= 50                                            # one outlier channel
    err = lambda t, e: float((quant.from_proto(quant.to_proto(t, e)) - t).norm() / t.norm())   # noqa: E731
    assert err(x, quant.INT8) < 0.01 and err(out, quant.INT8) < 0.03
    assert err(x, quant.INT4) < 0.1 and err(x, quant.INT4H) < 0.1
    assert err(out, quant.INT4H) < 0.6 * err(out, quant.INT4)
    data = quant.encode(x[:4], quant.INT4)
    q = np.frombuffer(data[2 * 64:], dtype=np.uint8)
    assert ((q & 0x0F) == 0).any() or ((q >> 4) == 0).any()    # -8 is used now
    old = _old_int4_decode(data, x[:4].numel())
    assert np.array_equal(old, quant.decode(data, quant.INT4, (4, 1024)).numpy().reshape(-1))
    assert len(quant.encode(x[:1], quant.INT4H)) == len(quant.encode(x[:1], quant.INT4)) == quant.wire_bytes(1024, quant.INT4H)
    z = torch.zeros(2, 100)                                    # padded, all-zero groups stay exact
    assert torch.equal(quant.from_proto(quant.to_proto(z, quant.INT4H)), z)


def test_choose_encoding_int8_between_boards_and_int4h_under_int4():
    assert quant.choose_encoding("hybrid", 1, 1) == quant.FP16
    assert quant.choose_encoding("hybrid", 1, 2) == quant.INT8
    assert quant.choose_encoding("hybrid", 0, 2) == quant.FP16
    assert quant.choose_encoding("auto", 1, 2) == quant.FP32
    assert quant.choose_encoding("int4", 1, 2) == quant.INT4H
    assert quant.choose_encoding("int4", 1, 1) == quant.FP16
    assert quant.choose_encoding("int4", 1, 1, lan=False) == quant.INT4H


# -- reports and owner permission --------------------------------------------------------------------

def test_expert_results_carry_the_kernel():
    from brahma.generated import cluster_mesh_pb2 as pb
    r = pb.ExpertResult(expert_id="L0.E0", kernel=pb.KERNEL_BF16)
    assert pb.ExpertResult.FromString(r.SerializeToString()).kernel == verify.K_BF16
    assert pb.ExpertResult().kernel == verify.K_UNKNOWN          # an older peer's answer
    assert verify.kernel_of(torch.int8) == verify.K_INT8 and verify.kernel_of(torch.float64) == verify.K_UNKNOWN


def test_members_need_the_owners_permission_for_mesh(tmp_path):
    import json

    from brahma import dashboard
    home = tmp_path / "home"
    home.mkdir()
    cfg = types.SimpleNamespace(identity_home=str(home))
    node = types.SimpleNamespace(cfg=cfg, _config=lambda: json.loads((home / "config.json").read_text()))
    (home / "config.json").write_text("{}")
    assert dashboard._members_mesh(node) is False
    (home / "config.json").write_text(json.dumps({"members_mesh": True}))
    assert dashboard._members_mesh(node) is True
    assert dashboard._members_mesh(types.SimpleNamespace(cfg=types.SimpleNamespace(identity_home=None))) is False


def test_int4_answers_from_older_encoders_are_not_mismatches():
    """An older peer (or a paired device, attach v1) encodes INT4 with absmax/7: the verifier must
    not count the two encoders' disagreement (~14%) against it."""
    torch.manual_seed(4)
    for e in range(4):
        sent = quant.to_proto(torch.randn(4, HIDDEN), quant.INT4)
        ref = _ref(f"L0.E{e}", quant.from_proto(sent))
        old = quant.decode(quant.encode(ref, quant.INT4, int4_v1=True), quant.INT4, tuple(ref.shape))
        new = quant.decode(quant.encode(ref, quant.INT4), quant.INT4, tuple(ref.shape))
        assert verify.compare(ref, old, quant.INT4) < 1e-6 and verify.compare(ref, new, quant.INT4) < 1e-6


async def test_node_reports_its_kernel_and_advertises_its_precision(tmp_path):
    from test_verify import _close, _real_model, _real_nodes

    from brahma import weights
    from brahma.generated import cluster_mesh_pb2 as pb
    model_dir, a = _real_model(tmp_path)
    nodes, servers = await _real_nodes(tmp_path, model_dir)
    node, other = nodes
    w = weights.read_expert(f"{model_dir}/experts/L0.E0.safetensors")

    def ref(x):
        with torch.no_grad():
            return expert_forward({k: v.float() for k, v in w.items()}, x)
    try:
        await hostkit.place(node, ["L0.E0"])
        assert node.discovery.info["xprec"] == "fp32" and "int4h" not in node.discovery.info
        x = torch.randn(2, a.hidden)
        msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP16)),
                                    pb.ExpertWork(expert_id="L1.E1", tensor=quant.to_proto(x, quant.FP16))],
                             source_shard_id=2, source_board_id=1, layer_index=0)
        r = await node.DispatchExpertBatch(msg, None)
        assert r.items[0].status == pb.OK and r.items[0].kernel == verify.K_FP32
        assert r.items[1].status == pb.NOT_HOSTED and r.items[1].kernel == verify.K_UNKNOWN
        out, kernel = await other._verify_dispatch(node.node_id, "L0.E0", quant.to_proto(x, quant.FP16), 0)
        assert kernel == verify.K_FP32 and verify.compare(ref(x.half().float()), quant.from_proto(out),
                                                          quant.FP16) < verify.tolerance(quant.FP16, kernel)
        assert node.served > 0
        node._plan_precision()
        assert node._precision_locked                     # served: the precision is now fixed
        # the default wire on the LAN is FP32, so this node's own fallback does not round
        assert node.wire_encoding(other.node_id) == quant.FP32 == node.wire_encoding(node.node_id)
    finally:
        await _close(nodes, servers)
