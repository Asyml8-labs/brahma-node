# SPDX-License-Identifier: AGPL-3.0-only
"""The GPU expert cache (native/engine/src/hot.rs): a MoE model whose experts don't all fit on the
GPU keeps its most-routed ones there and runs the rest on the CPU kernels, both at once. Skipped
where the build or machine has no GPU (Mesa's software Vulkan runs it: GGML_VK_VISIBLE_DEVICES=0)."""
import pytest

from brahma import kernels
from test_gpu import GPUS, model_for
from test_rust_engine import PROMPTS, build_engine, logits_of

pytestmark = pytest.mark.skipif(not GPUS, reason="no GPU in this build or machine")
TOL = 2e-2


def greedy(eng, ids, steps=8):
    """The prompt's logits, then `steps` greedy steps: (tokens, every step's logits)."""
    s = eng.new_session()
    lg = logits_of(eng, [s], [ids])[0]
    toks, all_lg = [], [lg]
    for _ in range(steps):
        toks.append(int(lg.argmax()))
        lg = logits_of(eng, [s], [[toks[-1]]])[0]
        all_lg.append(lg)
    return toks, all_lg


def close(got, want):
    for g, w in zip(got, want):
        scale = max(1.0, float(w.abs().max()))
        assert float((g - w).abs().max()) <= TOL * scale


@pytest.fixture
def engines():
    """(CPU engine, engine on the GPU with every expert on the CPU kernels, expert bytes)."""
    arch, dense, experts = model_for("qwen3_moe")
    kernels.set_gpu("cpu")
    cpu = build_engine(arch, dense, experts, "fp16")
    try:
        kernels.set_gpu("auto")
        dev = build_engine(arch, dense, experts, "fp16", gpu=False)
        assert dev.gpu == kernels.GPU
        yield cpu, dev, arch
    finally:
        kernels.set_gpu("cpu")


def total_rows(eng):
    return sum(s["rows"] for s in eng.gpu_expert_stats())


def test_a_quarter_of_the_experts_on_the_gpu_gives_the_cpu_tokens(engines):
    cpu, dev, arch = engines
    moe = [s["layer"] for s in dev.gpu_expert_stats()]
    for ids in PROMPTS[:3]:                                   # routing counts to rank by
        greedy(dev, ids, steps=2)
    assert all(s["experts"] == 0 and s["gpu_rows"] == 0 for s in dev.gpu_expert_stats())
    assert sum(sum(dev.expert_hits(l)) for l in moe) == total_rows(dev)
    # a budget for a quarter of the experts (all the same size)
    every = dev.rebalance_gpu_experts(1 << 40)
    per = every["bytes"] // every["experts"]
    n = len(moe) * arch.experts
    assert every["experts"] <= n and every["refused"] == 0
    r = dev.rebalance_gpu_experts(per * (n // 4))
    assert r["experts"] == min(n // 4, every["experts"]) and r["removed"] == every["experts"] - r["experts"]
    assert r["bytes"] <= per * (n // 4)
    before = sum(s["gpu_rows"] for s in dev.gpu_expert_stats())
    for ids in PROMPTS[:3]:
        want_t, want = greedy(cpu, ids)
        got_t, got = greedy(dev, ids)
        close(got, want)
        assert got_t == want_t
    stats = dev.gpu_expert_stats()
    assert sum(s["gpu_rows"] for s in stats) > before          # the hot experts served rows
    assert sum(s["gpu_rows"] for s in stats) < total_rows(dev)  # and the CPU the rest


def test_swaps_follow_the_scores_and_keep_the_tokens(engines):
    cpu, dev, arch = engines
    moe = [s["layer"] for s in dev.gpu_expert_stats()]
    for l in moe:                                             # every expert scored: size one copy
        dev.seed_gpu_experts(l, [1.0] * arch.experts)
    budget = dev.rebalance_gpu_experts(1 << 40)
    per = budget["bytes"] // budget["experts"]
    dev.rebalance_gpu_experts(0)
    # seed: the last 2 experts of every layer are the hot ones
    for l in moe:
        dev.seed_gpu_experts(l, [0.0] * (arch.experts - 2) + [5.0, 5.0])
    r = dev.rebalance_gpu_experts(per * 2 * len(moe), decay=1.0)
    assert r["experts"] == 2 * len(moe) and r["added"] == 2 * len(moe)
    # move the scores to the first 2: one swap a call at most
    for l in moe:
        dev.seed_gpu_experts(l, [9.0, 9.0] + [0.0] * (arch.experts - 2))
    r = dev.rebalance_gpu_experts(per * 2 * len(moe), decay=1.0, max_swaps=1)
    assert r["removed"] == 2 * len(moe) and r["added"] == 1
    r = dev.rebalance_gpu_experts(per * 2 * len(moe), decay=1.0)
    assert r["added"] == 2 * len(moe) - 1 and r["removed"] == 0
    for ids in PROMPTS[:2]:
        want_t, want = greedy(cpu, ids)
        got_t, got = greedy(dev, ids)
        close(got, want)
        assert got_t == want_t
    # an expert replaced on the node loses its GPU copy
    dev.set_expert(moe[0], 0, None)
    assert dev.gpu_expert_stats()[0]["experts"] == 1      # expert 1 of layer 0 stays
    with pytest.raises(ValueError):
        dev.rebalance_gpu_experts(1, decay=2.0)
    with pytest.raises(Exception):
        dev.seed_gpu_experts(moe[0], [1.0])


def test_the_cache_needs_a_gpu():
    arch, dense, experts = model_for("qwen3_moe")
    kernels.set_gpu("cpu")
    eng = build_engine(arch, dense, experts, "fp16")
    with pytest.raises(Exception, match="GPU"):
        eng.rebalance_gpu_experts(1 << 30)
    assert [s["experts"] for s in eng.gpu_expert_stats()] == [0] * len(eng.gpu_expert_stats())


def test_the_token_node_updates_the_cache_as_it_runs(engines, monkeypatch):
    """rustforward's tick: an update every REBALANCE_ROWS tokens, in the background, one at a time."""
    from brahma import rustforward
    cpu, dev, arch = engines
    moe = [s["layer"] for s in dev.gpu_expert_stats()]
    fwd = rustforward.RustForward.__new__(rustforward.RustForward)
    fwd.eng, fwd.moe_layers = dev, moe
    fwd._rows_since, fwd._rebalancing, fwd._gpu_budget = 0, None, None
    monkeypatch.setattr(kernels, "GPU_EXPERTS", 1 << 40)
    for ids in PROMPTS[:3]:
        greedy(dev, ids, steps=2)
    fwd._gpu_experts_tick(rustforward.REBALANCE_ROWS - 1)
    assert fwd._rebalancing is None                                # not yet
    fwd._gpu_experts_tick(1)
    r = fwd._rebalancing.result(timeout=60)
    assert r["added"] > 0 and fwd._gpu_budget == 1 << 40 and fwd._rows_since == 0
    assert fwd.gpu_expert_stats()["experts"] == r["experts"]
    monkeypatch.setattr(kernels, "GPU_EXPERTS", "all")             # every expert built on the GPU
    fwd._rebalancing = None
    fwd._gpu_experts_tick(10 * rustforward.REBALANCE_ROWS)
    assert fwd._rebalancing is None
