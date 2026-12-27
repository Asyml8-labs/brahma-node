# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4.1 (deepseek_v41) in the Rust engine: it must give dsv4.Reference41's logits.

The tiny random V4.1 of tests/test_dsv41.py (7 layers: ratios 0, 2, 2, 1, 1, 1, 0; KV sources 1 and 3,
read by layers 2 and 4-5; index sources 1, 3 and 5; the candidate source 3, keeping 2 blocks of 4; engram
layers 1 and 4), quantized into the Hub layout, converted through convert.convert and run in the engine
with its routed experts held there. The prompts are longer than the window (8), than the ratio-2 entries
the indexer keeps (5) and than the candidate blocks (8 entries), so the window, both compressors, KV and
indexer sharing, both indexer levels, the engram (hashing and FP8 table rows), the delayed hyper-
connection reads, score-plus-bias routing and the SwiGLU clamp all act. The routed experts also run
outside the engine, as the executor, a node's Python kernels and brahma-expertd compute them
(dsv4_outside.py). No download, no AWS.

Tolerance: FP32 on both sides. This model's logits are more sensitive to rounding than V4's tiny one
(weights scaled up so every part acts, rms eps 1e-20): an FP64 run of the reference puts the FP32
reference up to 3.1e-5 and the engine up to 4.6e-5 from it. TOL = 1.5e-4 is three times that, and
breaking any one V4.1 part moves the logits by 0.1 or more (test_each_part_matters).
"""
import asyncio
import copy
import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("sympy")

from brahma import dsv4, kernels  # noqa: E402
from brahma.dsv4 import Reference41  # noqa: E402
from brahma.hfmoe import Arch  # noqa: E402
from brahma.rustforward import RustForward, supported  # noqa: E402

if kernels.native() is None or not hasattr(kernels.native(), "Engine"):
    pytest.skip(f"Brahma's Rust engine is not built ({kernels.NATIVE_STATUS})", allow_module_level=True)

import dsv4_outside as outside  # noqa: E402
from brahma.controlclient import find_binary as outside_bin  # noqa: E402
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert import dsv4_export, hfexport  # noqa: E402
from test_dsv41 import FLASH41, TINY_RATIOS, V, _cfg, tiny  # noqa: E402, F401

TOL = 1.5e-4
PROMPT = [(11 * i + 5) % V for i in range(40)]           # 40 > window 8; 20 ratio-2 and 40 ratio-1 entries
STEPS = [(7 * i + 3) % V for i in range(20)]              # 20 decode steps, entries made as they go


@pytest.fixture(scope="module")
def v41(tiny):
    _, _, arch, dense, experts, root = tiny
    return arch, dense, experts, str(root / "out")


def engine(arch, dense, experts, **kw):
    """A RustForward holding every routed expert: the engine computes them (FP16 kernels hold the
    converted FP16 experts exactly and compute in FP32)."""
    fwd = RustForward(arch, dense, "fp32", threads=2, **kw)
    for eid, w in experts.items():
        assert fwd.hold(eid, kernels.ExpertKernel(w, torch.float16)), eid
    return fwd


def reference(ref, pieces):
    c = ref.new_cache()
    with torch.no_grad():
        return [ref.forward(p, c) for p in pieces]


def ours(fwd, pieces):
    async def run():
        c = fwd.new_cache()
        return [await fwd.forward(p, c) for p in pieces], c
    return asyncio.run(run())


def gap(got, want) -> float:
    return max(float((g - w).abs().max()) for g, w in zip(got, want))


def close(got, want, what):
    err = gap(got, want)
    assert err < TOL, (what, err)
    return err


PIECES = [PROMPT] + [[t] for t in STEPS]


@pytest.fixture(scope="module")
def run(v41):
    """The engine's logits for PIECES (computed once, compared by several tests)."""
    arch, dense, experts, _ = v41
    got, c = ours(engine(arch, dense, experts), PIECES)
    assert c.length == len(PROMPT) + len(STEPS)
    return got


def test_the_engine_takes_v41(v41):
    assert supported(v41[0]) is None
    # the real DeepSeek-V4.1-Flash layout reads (sources, candidates and engram checked as it loads)
    real = hfexport.arch_from_config(_cfg(FLASH41))
    assert supported(real) is None
    kernels.native().Engine(json.dumps(real.record()), "fp32", 0.0, "fp32")


def test_prompt_and_decode_match_the_reference(v41, run):
    arch, dense, experts, _ = v41
    v = arch.dsv4
    assert v["ratios"] == TINY_RATIOS and v["window"] == 8
    assert len(PROMPT) // 2 > v["index_topk"]                                   # the indexer drops entries
    assert len(PROMPT) > v["candidate"]["blocks"] * v["candidate"]["block_size"]  # the candidates drop blocks
    err = close(run, reference(Reference41(arch, dense, experts), PIECES), "prompt and 20 decode steps")
    print(f"max |logit error| {err:.2e}")


def test_prompt_in_chunks_matches_the_reference(v41):
    arch, dense, experts, _ = v41
    pieces = [PROMPT[:1], PROMPT[1:3], PROMPT[3:13], PROMPT[13:14], PROMPT[14:31], PROMPT[31:]] + \
        [[t] for t in STEPS[:16]]
    ref = Reference41(arch, dense, experts)
    got, _ = ours(engine(arch, dense, experts), pieces)
    close(got, reference(ref, pieces), "chunks then 16 decode steps")
    close(got[5:6], reference(ref, [PROMPT]), "chunks against one pass")


def test_batched_decode_is_each_session_alone(v41):
    """Two sessions at other lengths share each decode pass (one engine call)."""
    arch, dense, experts, _ = v41
    fwd = engine(arch, dense, experts)
    a, b = PROMPT[:37], PROMPT[5:22]

    async def go():
        ca, cb = fwd.new_cache(), fwd.new_cache()
        await fwd.forward(a, ca)
        await fwd.forward(b, cb)
        return [await fwd.decode_batch([t, t + 1], [ca, cb]) for t in STEPS[:6]]
    rows = asyncio.run(go())
    ref = Reference41(arch, dense, experts)
    close([r[0] for r in rows], reference(ref, [a] + [[t] for t in STEPS[:6]])[1:], "batched session a")
    close([r[1] for r in rows], reference(ref, [b] + [[t + 1] for t in STEPS[:6]])[1:], "batched session b")


def test_snapshots_work_and_rewinds_are_refused(v41):
    arch, dense, experts, _ = v41
    fwd = engine(arch, dense, experts)

    async def go():
        c = fwd.new_cache()
        await fwd.forward(PROMPT[:30], c)
        snap = c.freeze()
        first = await fwd.forward(PROMPT[30:], c)
        again = await fwd.forward(PROMPT[30:], snap.thaw())
        return c, first, again
    c, first, again = asyncio.run(go())
    assert torch.equal(first, again)                    # the engram's last token ids came back too
    with pytest.raises(ValueError, match="DeepSeek-V4"):
        c.truncate(c.length - 1)


@pytest.mark.parametrize("place", outside.PLACES)
def test_routed_experts_outside_the_engine_match_the_reference(v41, place):
    """Experts the engine doesn't hold, computed by the executor, a node's Python kernels or
    brahma-expertd, clamped as the engine clamps them; unclamped, they give Reference41 without the
    clamp, far from the model's logits."""
    if place.startswith("brahma-expertd") and outside_bin() is None:
        pytest.skip("brahma-expertd not built (cargo build --release in native/)")
    arch, dense, experts, out = v41
    pieces = PIECES[:5]
    want = reference(Reference41(arch, dense, experts), pieces)
    close(outside.logits(place, arch, dense, experts, out, pieces, arch.swiglu_limit), want, place)
    plain = outside.logits(place, arch, dense, experts, out, pieces, 0.0)
    close(plain, reference(Reference41(arch, dense, experts, clamp=False), pieces), f"{place} unclamped")
    assert gap(plain, want) > 0.1


def test_model_folder_maps_the_engram_tables(v41):
    """From the model folder the engine maps engram.safetensors itself (only the rows a chat reads
    are ever paged in)."""
    arch, dense, experts, out = v41
    got, _ = ours(engine(arch, None, experts, source=out), PIECES[:6])
    close(got, reference(Reference41(arch, dense, experts), PIECES[:6]), "from the model folder")


# -- the tolerance catches each V4.1 part -------------------------------------------------------------

class _NoEngram(Reference41):
    def _engram(self, l, h, rows):
        return h


class _NoSharedKV(Reference41):
    """Layers that read another layer's compressed entries see none."""

    def _attention41(self, l, x, cache, shared):
        v = self.v
        if v["ratios"][l] and l not in v["kv_sources"]:
            cache = copy.copy(cache)
            cache.comp = [dsv4._Comp(1, False) for _ in cache.comp]
        return super()._attention41(l, x, cache, shared)


class _NoPin(Reference41):
    """The candidate source without its pin: the query's newest block competes like the others."""

    def _pick(self, l, x, qr, pos, st, shared):
        cand = self.v["candidate"]
        if l != cand["source"] or not st.count:
            return super()._pick(l, x, qr, pos, st, shared)
        orig = torch.Tensor.masked_fill

        def no_inf(t, mask, value):
            return t if value == float("inf") else orig(t, mask, value)
        torch.Tensor.masked_fill = no_inf
        try:
            return super()._pick(l, x, qr, pos, st, shared)
        finally:
            torch.Tensor.masked_fill = orig


class _OwnMixReads(Reference41):
    """V4's hyper-connection reads: each branch with its own mix, not the one before."""

    def forward(self, ids, cache):
        a, v = self.a, self.v
        T, hc = len(ids), v["hc_mult"]
        cache.ids += list(ids)
        tid = torch.tensor(ids)
        e = v["engram"]
        rows = self._engram_ids(cache, T)
        h = self.d["embed"][tid].unsqueeze(1).expand(-1, hc, -1).contiguous()
        shared: dict = {}
        for l in range(a.layers):
            p = self.d["layers"][l]
            if l in e["layers"]:
                h = self._engram(l, h, rows[:, e["layers"].index(l)])
            pre, post, comb = self._mixes(p["hc_attn"], h)
            h = self._hc_write(post, comb, self._attention41(
                l, dsv4.rms(self._hc_read(pre, h), p["n1"], a.rms_eps), cache, shared), h)
            pre, post, comb = self._mixes(p["hc_ffn"], h)
            h = self._hc_write(post, comb, self._moe(l, dsv4.rms(self._hc_read(pre, h), p["n2"], a.rms_eps), tid), h)
        cache.length += T
        return self._head(pre[-1:], h[-1:])


def _variant(arch, dense, experts, part):
    """dsv4.Reference41 with one part broken."""
    v = arch.dsv4

    def a2(**kw):
        return Arch(**{**arch.record(), **kw})
    if part == "engram":
        return _NoEngram(arch, dense, experts)
    if part == "shared KV":
        return _NoSharedKV(arch, dense, experts)
    if part == "candidate blocks":
        return Reference41(a2(dsv4={**v, "candidate": {}}), dense, experts)
    if part == "newest block pinned":
        return _NoPin(arch, dense, experts)
    if part == "index source 5's own picks":
        return Reference41(a2(dsv4={**v, "index_sources": [1, 3]}), dense, experts)
    if part == "delayed hc reads":
        return _OwnMixReads(arch, dense, experts)
    if part == "ratio-2 gate":
        layers = [dict(p) for p in dense["layers"]]
        layers[1]["comp"] = {**layers[1]["comp"], "wgate": torch.zeros_like(layers[1]["comp"]["wgate"])}
        return Reference41(arch, {**dense, "layers": layers}, experts)
    if part == "YaRN":
        plain = dsv4_export.yarn_inv_freq(v["rope_dim"], 160000, 1, 0, 0, 0)
        return Reference41(arch, {**dense, "inv_freq_compress": plain}, experts)
    if part == "routed scale":
        return Reference41(a2(routed_scale=1.0), dense, experts)
    if part == "SwiGLU clamp":
        return Reference41(arch, dense, experts, clamp=False)
    raise ValueError(part)


PARTS = ["engram", "shared KV", "candidate blocks", "newest block pinned", "index source 5's own picks", "delayed hc reads",
         "ratio-2 gate", "YaRN", "routed scale", "SwiGLU clamp"]


@pytest.mark.parametrize("part", PARTS)
def test_each_part_matters(v41, run, part):
    """The engine's logits are far, against TOL, from the reference with any one part broken."""
    arch, dense, experts, _ = v41
    shift = gap(run, reference(_variant(arch, dense, experts, part), PIECES))
    print(f"{part}: {shift:.2f}")
    assert shift > 300 * TOL, (part, shift)
