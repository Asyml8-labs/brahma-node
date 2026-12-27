# SPDX-License-Identifier: AGPL-3.0-only
"""The Rust engine on Qwen3.5 / Qwen3-Next hybrids: Gated DeltaNet layers (conv and recurrent
state in the engine session) and gated full attention, checked against transformers on the tiny
random-weight model of test_qwen3_5_moe. No download, no AWS."""
import asyncio

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5MoeTextConfig"):
    pytest.skip("this transformers has no qwen3_5_moe", allow_module_level=True)

from brahma import kernels  # noqa: E402
from brahma.hfmoe import HybridCache, local_executor  # noqa: E402
from test_hfmoe import arch_from_config, export_model  # noqa: E402
from test_qwen3_5_moe import LONG, PROMPT, STEPS, _ref_steps, tiny_hybrid  # noqa: E402

if kernels.native() is None or not hasattr(kernels.native(), "Engine"):
    pytest.skip("Brahma's Rust kernels are not built", allow_module_level=True)

from brahma.rustforward import DTYPES, RustForward  # noqa: E402


@pytest.fixture(scope="module")
def hybrid():
    model, cfg = tiny_hybrid()
    arch = arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    return model, arch, dense, experts


def engine(hybrid, precision="fp32"):
    _, arch, dense, experts = hybrid
    return RustForward(arch, dense, precision, threads=2), local_executor(experts)


@pytest.mark.parametrize("prompt", [PROMPT, LONG])
async def test_prompt_and_decode_match_transformers(hybrid, prompt):
    model = hybrid[0]
    fwd, ex = engine(hybrid)
    ref = _ref_steps(model, prompt, STEPS)
    c = fwd.new_cache()
    got = [await fwd.forward(prompt, c, ex)]
    for t in STEPS:
        got.append(await fwd.forward([t], c, ex))
    for g, r in zip(got, ref):
        assert torch.allclose(g, r, atol=2e-5, rtol=1e-4), float((g - r).abs().max())
    assert c.length == len(prompt) + len(STEPS)


def close(a, b, tol=1e-5):
    assert torch.allclose(a, b, atol=tol, rtol=tol), float((a - b).abs().max())


async def test_a_prompt_pass_is_one_token_at_a_time(hybrid):
    fwd, ex = engine(hybrid)
    one, many = fwd.new_cache(), fwd.new_cache()
    want = await fwd.decode_rows(PROMPT, one, ex)
    for t, tok in enumerate(PROMPT):
        close(await fwd.forward([tok], many, ex), want[t])


@pytest.mark.parametrize("precision", DTYPES)
async def test_decode_batch_is_each_session_alone(hybrid, precision):
    fwd, ex = engine(hybrid, precision)
    prompts = [PROMPT, LONG[:20], [5, 9]]
    solo = []
    for p in prompts:
        c = fwd.new_cache()
        await fwd.forward(p, c, ex)
        solo.append(await fwd.decode_batch([7], [c], ex))
    caches = [fwd.new_cache() for _ in prompts]
    for p, c in zip(prompts, caches):
        await fwd.forward(p, c, ex)
    got = await fwd.decode_batch([7, 7, 7], caches, ex)
    for b in range(len(prompts)):
        assert torch.equal(got[b], solo[b][0]), f"{precision} session {b}"
    assert torch.isfinite(got).all()


async def test_decode_rows_and_truncate_rewind_the_recurrent_state(hybrid):
    fwd, ex = engine(hybrid)
    guess = [33, 70, 2, 18]
    a, b = fwd.new_cache(), fwd.new_cache()
    await fwd.forward(PROMPT, a, ex)
    await fwd.forward(PROMPT, b, ex)
    rows = await fwd.decode_rows(guess, a, ex)
    assert rows.shape[0] == len(guess)
    a.truncate(len(PROMPT) + 2)                       # keep the first two guesses
    for t in guess[:2]:
        want_row = await fwd.forward([t], b, ex)
    close(rows[1], want_row)
    close(await fwd.forward([44], a, ex), await fwd.forward([44], b, ex))
    with pytest.raises(ValueError, match="recurrent state"):
        a.truncate(3)                                 # an ordinary pass keeps nothing to rewind into


async def test_a_failed_pass_leaves_the_states_as_they_were(hybrid):
    _, arch, dense, experts = hybrid
    fwd = RustForward(arch, dense, "fp32", threads=2)
    ex = local_executor(experts)
    a, b = fwd.new_cache(), fwd.new_cache()
    await fwd.forward(PROMPT, a, ex)
    await fwd.forward(PROMPT, b, ex)

    async def broken(layer, work):
        raise RuntimeError("host gone")
    with pytest.raises(RuntimeError, match="host gone"):
        await fwd.forward([9, 4], a, broken)
    assert a.length == len(PROMPT)
    assert torch.equal(await fwd.forward([9], a, ex), await fwd.forward([9], b, ex))


async def test_a_session_copied_out_and_back_continues_the_same(hybrid):
    fwd, ex = engine(hybrid)
    a = fwd.new_cache()
    await fwd.forward(PROMPT, a, ex)
    py = a.to_python()
    assert isinstance(py, HybridCache) and py.length == len(PROMPT)
    assert all(py.k[l] is None for l in hybrid[1].linear_layers)
    assert all(py.state[l] is not None for l in hybrid[1].linear_layers)
    b = fwd.adopt(py)
    assert torch.equal(await fwd.forward([7], b, ex), await fwd.forward([7], a, ex))


async def test_a_failed_staggered_prompt_goes_back_to_where_it_started(hybrid):
    fwd, ex = engine(hybrid)
    a, b = fwd.new_cache(), fwd.new_cache()
    await fwd.forward(PROMPT, a, ex)
    await fwd.forward(PROMPT, b, ex)
    calls = {"n": 0}

    async def fails_later(layer, work):
        calls["n"] += 1
        if calls["n"] > 8:                                # past the first chunk
            raise RuntimeError("host gone")
        return await ex(layer, work)
    with pytest.raises(RuntimeError, match="host gone"):
        await fwd.forward_staggered(LONG[:40], a, fails_later, chunk=10)
    assert a.length == len(PROMPT)
    assert torch.equal(await fwd.forward([9], a, ex), await fwd.forward([9], b, ex))


def test_staggered_chunks_give_the_one_pass_answer(hybrid):
    fwd, ex = engine(hybrid)

    async def go():
        a, b = fwd.new_cache(), fwd.new_cache()
        one = await fwd.forward(LONG, a, ex)
        parts = await fwd.forward_staggered(LONG, b, ex, chunk=32)
        return one, parts
    one, parts = asyncio.run(go())
    close(one, parts)


async def test_a_probe_reports_what_fired_in_every_layer(hybrid):
    """The chat page's "what fired" view, from the engine: heads on the attention layers, chosen
    experts and the shared expert's neuron groups everywhere, the residual's size, and a logit
    lens whose last layer names the token the logits pick."""
    fwd, ex = engine(hybrid)
    arch = hybrid[1]
    probe = {"lens_stride": 2}
    logits = await fwd.forward(PROMPT, fwd.new_cache(), ex, probe=probe)
    layers = probe["layers"]
    assert sorted(layers) == list(range(arch.layers))
    for l, rec in layers.items():
        assert ("heads" in rec) == (l in arch.attn_layers)
        if "heads" in rec:
            assert len(rec["heads"]) == arch.heads and all(v >= 0 for v in rec["heads"])
        assert len(rec["experts"]) == arch.top_k and abs(sum(g for _, g in rec["experts"]) - 1) < 1e-3
        assert rec["neurons"] > 0 and rec["resid"] > 0 and len(rec["top_neurons"]) > 0
    assert layers[arch.layers - 1]["lens"][0] == int(logits.argmax())
    plain = await fwd.forward(PROMPT, fwd.new_cache(), ex)
    assert torch.equal(plain, logits)                    # probing changes nothing


@pytest.mark.parametrize("kv", ["fp16", "q8_0"])
async def test_a_quantized_kv_cache_holds_the_attention_layers_beside_the_recurrent_state(hybrid, kv):
    _, arch, dense, experts = hybrid
    ex = local_executor(experts)
    full, small = RustForward(arch, dense, "fp32", threads=2), RustForward(arch, dense, "fp32", threads=2, kv=kv)
    a, b = full.new_cache(), small.new_cache()
    want, got = [await full.forward(PROMPT, a, ex)], [await small.forward(PROMPT, b, ex)]
    for t in STEPS:
        want.append(await full.forward([t], a, ex))
        got.append(await small.forward([t], b, ex))
    for g, w in zip(got, want):
        close(g, w, tol=3e-2)
    c = small.adopt(b.to_python())                      # attention keys out as fp32, back in as `kv`
    assert torch.equal(await small.forward([7], c, ex), await small.forward([7], b, ex))
