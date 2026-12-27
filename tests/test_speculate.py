# SPDX-License-Identifier: AGPL-3.0-only
"""Speculative decoding (brahma._native Drafter and Sampler.judge): a multi-token pass gives each position exactly a one-token
step's logits, the cache rolls back cleanly, greedy text is the text decoded one token at a time,
and a sampled guess keeps every token's distribution."""
import os
import random
import sys

import pytest
import torch


from brahma._native import MAX_DRAFT, Drafter, Sampler
from brahma.hfmoe import MOE_TYPES, local_executor
from brahma.rustforward import RustForward  # noqa: E402

transformers = pytest.importorskip("transformers")
from test_hfmoe import arch_from_config, export_model, tiny, tiny_dense  # noqa: E402


def _model(mt, precision="fp32"):
    model, cfg = tiny(mt) if mt in MOE_TYPES else tiny_dense(mt)
    arch = arch_from_config(cfg, slices=4)
    dense, experts = export_model(model, arch)
    return RustForward(arch, dense, precision), local_executor(experts)


async def _greedy_steps(fwd, ex, prompt, n):
    """Decode n tokens one at a time -> (tokens, logits that chose each next token)."""
    cache = fwd.new_cache()
    lg = await fwd.forward(prompt, cache, ex)
    toks, rows = [], []
    for _ in range(n):
        t = int(lg.argmax())
        toks.append(t)
        lg = await fwd.forward([t], cache, ex)
        rows.append(lg)
    return toks, rows


@pytest.mark.xfail(sys.platform == "win32", strict=False, reason="Windows has no native INT8 kernel yet, and torch's MKL there can differ in the last bit between a batch and a row alone (docs/windows.md)")
@pytest.mark.parametrize("mt", ["granitemoe", "qwen2_moe", "qwen3_moe", "olmoe", "ergo", "llama", "qwen2"])
@pytest.mark.parametrize("precision", ["fp32", "bf16", "int8"])
async def test_decode_rows_is_each_position_decoded_alone(mt, precision):
    fwd, ex = _model(mt, precision)
    prompt = [3, 17, 42, 8, 91]
    toks, rows = await _greedy_steps(fwd, ex, prompt, 7)
    cache = fwd.new_cache()
    await fwd.forward(prompt, cache, ex)
    got = await fwd.decode_rows(toks[:4], cache, ex)              # four steps in one pass
    for t in range(4):
        assert torch.equal(got[t], rows[t]), f"position {t}: max diff {(got[t] - rows[t]).abs().max()}"
    # Drop the last two rows as a rejected guess would, then go on one token at a time.
    cache.truncate(cache.length - 2)
    assert cache.length == len(prompt) + 2
    for t in range(2, 7):
        lg = await fwd.forward([toks[t]], cache, ex)
        assert torch.equal(lg, rows[t]), f"after rollback, step {t}"


async def test_decode_rows_sends_each_position_as_its_own_row():
    fwd, ex = _model("granitemoe")
    calls = []

    async def spy(layer, work):
        calls.append(list(work))
        return await ex(layer, work)
    cache = fwd.new_cache()
    await fwd.forward([5, 6, 7], cache, ex)
    await fwd.decode_rows([1, 2, 3], cache, spy)
    assert len(calls) == sum(1 for p in fwd.d["layers"] if "mlp" not in p)    # one call per routed layer
    for keys in calls:
        assert {k[1] for k in keys} == {0, 1, 2} and len(keys) == 3 * fwd.a.top_k


def test_ngram_drafter_finds_the_latest_earlier_match():
    d = Drafter([1, 2, 3, 4, 9, 1, 2, 3, 5, 7, 1, 2])
    assert d.propose(3) == [3, 5, 7]                    # the later "1 2" was followed by 3 5 7
    d.extend([3])
    assert d.propose(2) == [5, 7]                       # "1 2 3" (3-gram) most recently led to 5 7
    assert Drafter([1, 2, 3]).propose(4) == []     # nothing repeats
    assert Drafter([4, 4, 4, 4]).propose(3) == [4] # overlapping match: one token known to follow
    assert d.propose(0) == []


def test_ngram_drafter_index_matches_a_brute_force_search():
    rnd = random.Random(7)
    ctx = [rnd.randrange(6) for _ in range(40)]
    d = Drafter(ctx[:5])
    for i in range(5, 40):
        L = i
        want = []
        for n in (3, 2):
            if L < n:
                continue
            suffix = ctx[L - n:L]
            hits = [c for c in range(n, L) if ctx[c - n:c] == suffix]
            if hits:
                want = ctx[hits[-1]:min(L, hits[-1] + 4)]
                break
        assert d.propose(4) == want, i
        d.extend([ctx[i]])


def test_window_grows_on_full_accepts_and_shrinks_on_misses():
    d = Drafter([])
    assert d.k == 3
    for n in range(3, 3 + MAX_DRAFT):
        d.update(n, n)
    assert d.k == MAX_DRAFT                             # capped
    for _ in range(9):
        d.update(5, 0)
    assert d.k == 1
    d.update(1, 0)
    d.update(0, 0)                                      # nothing guessed: no change
    assert d.k == 1


def test_judge_greedy_keeps_only_the_argmax():
    lg = torch.tensor([0.1, 2.0, 0.3]).numpy()
    smp = Sampler(3, 0.0)
    assert smp.judge(lg, 1) == (True, 1)
    assert smp.judge(lg, 2) == (False, 1)


@pytest.mark.parametrize("cut", [(1.0, 0, 1.0), (0.8, 0, 1.0), (1.0, 3, 1.0), (0.9, 4, 1.3)])
def test_judge_keeps_the_sampling_distribution(cut):
    """P(emit t) = p(guess)[t == guess] + (1 - p(guess)) rest(t) = p(t): checked by drawing."""
    top_p, top_k, penalty = cut
    lg = torch.tensor([1.2, 0.4, -0.3, 2.1, 0.0, -1.0]).numpy()
    smp = Sampler(6, 0.8, top_p, top_k, penalty, 11, [0, 3])
    p = torch.tensor(smp.distribution(lg))
    for guess in (3, 1, 5):
        n, counts = 30000, torch.zeros(6)
        for _ in range(n):
            counts[smp.judge(lg, guess)[1]] += 1
        assert torch.allclose(counts / n, p, atol=0.012), (guess, counts / n, p)


def test_sampled_tokens_follow_the_distribution():
    torch.manual_seed(2)
    lg = torch.randn(40).numpy()
    smp = Sampler(40, 0.7, 0.9, 0, 1.0, 5)
    p = torch.tensor(smp.distribution(lg))
    n, counts = 30000, torch.zeros(40)
    for _ in range(n):
        counts[smp.sample(lg)] += 1
    assert torch.allclose(counts / n, p, atol=0.012)
    assert Sampler(40, 0.0).distribution(lg)[int(lg.argmax())] == 1.0


def test_module_constants():
    assert MAX_DRAFT >= 2


GRANITE_CONVERTED = os.path.expanduser("~/.brahma/models/granite-1b")


def _granite_readable() -> bool:
    from brahma import weights
    try:
        weights.require_current(GRANITE_CONVERTED)
    except weights.WeightsError:
        return False
    return os.path.isfile(os.path.join(GRANITE_CONVERTED, "arch.json"))


@pytest.mark.skipif(not _granite_readable(), reason="converted Granite in safetensors not installed")
async def test_real_granite_decode_rows_matches_one_token_steps():
    """The converted Granite through the node's FP32 expert kernels (FP16-rounded as the fast path
    is): a 5-token pass, and a pass after a rollback, give each position the one-token step's bits."""
    import os
    from brahma import weights
    from brahma.hfmoe import expert_of, load
    from brahma.kernels import ExpertKernel
    arch, dense = load(GRANITE_CONVERTED)
    kern = {}

    def k(eid):
        if eid not in kern:
            kern[eid] = ExpertKernel(weights.read_expert(
                weights.expert_path(os.path.join(GRANITE_CONVERTED, "experts"), eid)), torch.float32)
        return kern[eid]

    def r16(t):
        return t.half().float()

    async def ex(layer, work):
        with torch.no_grad():
            return {e: r16(k(f"L{layer}.E{expert_of(e)}")(r16(x))) for e, x in work.items()}
    fwd = RustForward(arch, dense)
    prompt = [49152, 2946, 1945, 438, 322, 32945, 4171, 47, 49153]
    with torch.no_grad():
        toks, rows = await _greedy_steps(fwd, ex, prompt, 10)
        cache = fwd.new_cache()
        await fwd.forward(prompt, cache, ex)
        got = await fwd.decode_rows(toks[:5], cache, ex)
        cache.truncate(cache.length - 2)
        got2 = await fwd.decode_rows(toks[3:8], cache, ex)
    for t in range(5):
        assert torch.equal(got[t], rows[t]), t
    for t in range(5):
        assert torch.equal(got2[t], rows[3 + t]), t
