# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4 (deepseek_v4) in the Rust engine: it must give dsv4.Reference's logits.

The tiny random V4 of tests/test_dsv4.py (transformers 5.23), converted through convert.convert, run
in the engine with its routed experts held there. The prompts are longer than the window (8) and than
both compress ratios (4 and 8), and long enough that the indexer keeps 3 of up to 12 entries, so the
window, both compressors, the indexer's top k, hash and bias-corrected routing, the hyper-connections
and the SwiGLU clamp all act. The routed experts also run outside the engine, as the executor, a node's
Python kernels and brahma-expertd compute them (dsv4_outside.py). No download, no AWS.

Tolerance: FP32 on both sides, so the logits differ only by rounding order (torch's BLAS against the
engine's kernels, libm's cos/sin against torch's). Over 5 layers of 4 hyper-connection streams that
stays near 1e-6 of logits of size ~1; TOL = 2e-5 leaves room for that and nothing more: dropping any
part of the model (the clamp, a compressor entry, one indexer pick) moves them by 1e-3 or more.
"""
import asyncio

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "DeepseekV4Config"):
    pytest.skip("this transformers has no deepseek_v4", allow_module_level=True)

from brahma import kernels  # noqa: E402
from brahma.dsv4 import Reference  # noqa: E402
from brahma.rustforward import RustForward, supported  # noqa: E402

if kernels.native() is None or not hasattr(kernels.native(), "Engine"):
    pytest.skip(f"Brahma's Rust engine is not built ({kernels.NATIVE_STATUS})", allow_module_level=True)

import dsv4_outside as outside  # noqa: E402
from brahma.controlclient import find_binary as outside_bin  # noqa: E402
from test_dsv4 import _quantized_checkpoints, _tokenizer, tiny  # noqa: E402
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models

TOL = 2e-5
PROMPT = [(11 * i + 5) % 97 for i in range(50)]            # 50 > window 8; 12 csa and 6 hca entries
STEPS = [(7 * i + 3) % 97 for i in range(20)]               # 20 decode steps, entries made as they go


@pytest.fixture(scope="module")
def v4(tmp_path_factory):
    """The tiny V4 quantized into the Hub layout and converted: (arch, dense, experts)."""
    from brahma import weights
    from brahma_convert import convert
    from brahma.hfmoe import load
    tmp = tmp_path_factory.mktemp("dsv4")
    model, cfg = tiny()
    qdir, _ = _quantized_checkpoints(tmp, model, cfg)
    _tokenizer(qdir, cfg.vocab_size)
    convert.convert(str(qdir), str(tmp / "out"), nodes=2)
    arch, dense = load(str(tmp / "out"))
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(tmp / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    return arch, dense, experts, str(tmp / "out")


def engine(arch, dense, experts, **kw):
    """A RustForward holding every routed expert: the engine computes them. FP16 native kernels hold
    the converted experts exactly (the converter writes them as FP16) and compute in FP32."""
    fwd = RustForward(arch, dense, "fp32", threads=2, **kw)
    for eid, w in experts.items():
        assert fwd.hold(eid, kernels.ExpertKernel(w, torch.float16)), eid
    return fwd


def reference(arch, dense, experts, pieces):
    """The reference's logits after each piece (a list of token lists) of one session."""
    ref = Reference(arch, dense, experts)
    c = ref.new_cache()
    with torch.no_grad():
        return [ref.forward(p, c) for p in pieces]


def ours(fwd, pieces):
    async def run():
        c = fwd.new_cache()
        return [await fwd.forward(p, c) for p in pieces], c
    return asyncio.run(run())


def close(got, want, what):
    err = max(float((g - w).abs().max()) for g, w in zip(got, want))
    assert err < TOL, (what, err)
    return err


def test_the_engine_takes_v4(v4):
    assert supported(v4[0]) is None


def test_prompt_and_decode_match_the_reference(v4):
    arch, dense, experts, _ = v4
    v = arch.dsv4
    assert v["kinds"] == ["sliding", "csa", "hca", "csa", "hca"] and v["window"] == 8
    assert len(PROMPT) // v["csa_ratio"] > v["index_topk"]            # the indexer drops entries
    pieces = [PROMPT] + [[t] for t in STEPS]
    want = reference(arch, dense, experts, pieces)
    got, c = ours(engine(arch, dense, experts), pieces)
    err = close(got, want, "prompt and 20 decode steps")
    assert c.length == len(PROMPT) + len(STEPS)
    print(f"max |logit error| {err:.2e}")


def test_prompt_in_chunks_matches_the_reference(v4):
    arch, dense, experts, _ = v4
    pieces = [PROMPT[:3], PROMPT[3:13], PROMPT[13:14], PROMPT[14:31], PROMPT[31:]] + [[t] for t in STEPS[:16]]
    want = reference(arch, dense, experts, pieces)
    got, _ = ours(engine(arch, dense, experts), pieces)
    close(got, want, "chunks then 16 decode steps")
    whole = reference(arch, dense, experts, [PROMPT])[0]
    close(got[4:5], [whole], "chunks against one pass")


def test_batched_decode_is_each_session_alone(v4):
    """Two sessions at other lengths share each decode pass (one engine call)."""
    arch, dense, experts, _ = v4
    fwd = engine(arch, dense, experts)
    a, b = PROMPT[:37], PROMPT[5:22]

    async def run():
        ca, cb = fwd.new_cache(), fwd.new_cache()
        await fwd.forward(a, ca)
        await fwd.forward(b, cb)
        rows = []
        for t in STEPS[:6]:
            rows.append(await fwd.decode_batch([t, t + 1], [ca, cb]))
        return rows
    rows = asyncio.run(run())
    want_a = reference(arch, dense, experts, [a] + [[t] for t in STEPS[:6]])[1:]
    want_b = reference(arch, dense, experts, [b] + [[t + 1] for t in STEPS[:6]])[1:]
    close([r[0] for r in rows], want_a, "batched session a")
    close([r[1] for r in rows], want_b, "batched session b")


@pytest.mark.parametrize("place", outside.PLACES)
def test_routed_experts_outside_the_engine_match_the_reference(v4, place):
    """Experts the engine doesn't hold go to the executor: computed in Python (hfmoe, a node's expert
    kernels) or by brahma-expertd, each clamped as the engine clamps them. Without the clamp they give
    the reference without it, far from the model's logits."""
    if place.startswith("brahma-expertd") and outside_bin() is None:
        pytest.skip("brahma-expertd not built (cargo build --release in native/)")
    arch, dense, experts, out = v4
    pieces = [PROMPT] + [[t] for t in STEPS[:4]]
    want = reference(arch, dense, experts, pieces)
    close(outside.logits(place, arch, dense, experts, out, pieces, arch.swiglu_limit), want, place)
    plain = outside.logits(place, arch, dense, experts, out, pieces, 0.0)
    ref = Reference(arch, dense, experts, clamp=False)
    c = ref.new_cache()
    with torch.no_grad():
        close(plain, [ref.forward(p, c) for p in pieces], f"{place} unclamped")
    assert max(float((g - w).abs().max()) for g, w in zip(plain, want)) > 0.1


def test_snapshots_work_and_rewinds_are_refused(v4):
    arch, dense, experts, _ = v4
    fwd = engine(arch, dense, experts)

    async def run():
        c = fwd.new_cache()
        await fwd.forward(PROMPT[:30], c)
        snap = c.freeze()
        first = await fwd.forward(PROMPT[30:], c)
        again = await fwd.forward(PROMPT[30:], snap.thaw())
        return c, first, again
    c, first, again = asyncio.run(run())
    assert torch.equal(first, again)
    with pytest.raises(ValueError, match="DeepSeek-V4"):
        c.truncate(c.length - 1)
    with pytest.raises(ValueError, match="DeepSeek-V4"):
        c._kv()                                         # the K/V export (c.k, c.v) refuses V4's cache


def test_mapped_model_folder_loads_the_same(v4):
    arch, dense, experts, out = v4
    fwd = engine(arch, None, experts, source=out)
    got, _ = ours(fwd, [PROMPT[:20], [3], [4]])
    close(got, reference(arch, dense, experts, [PROMPT[:20], [3], [4]]), "from the model folder")
