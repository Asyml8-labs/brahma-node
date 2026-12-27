# SPDX-License-Identifier: AGPL-3.0-only
"""Model variants in the Rust engine (native/engine/src/edit.rs): the stock model with a projection
overlay applied to each layer's output must compute what a model with every edited matrix does, while
other chats on the same engine keep the stock model."""
import json

import numpy as np
import pytest
import torch
from test_lora_delta import _basis, write_edit

from brahma import overlay as OV

qwen4 = pytest.importorskip("test_qwen4_exp")              # tiny Qwen4 models; skips without its needs

from brahma.hfmoe import local_executor  # noqa: E402
from brahma_convert.hfexport import export_model  # noqa: E402

PROMPT, STEPS = qwen4.PROMPT, qwen4.STEPS
N = "model.language_model.layers."


def _writers(l):
    """The checkpoint names of the matrices that write layer l's output: its mixer's, its FFN's."""
    mixer = "self_attn.o_proj" if qwen4.TYPES[l] == "full_attention" else "linear_attn.out_proj"
    return f"{N}{l}.{mixer}.weight", (f"{N}{l}.mlp.shared_expert.down_proj.weight", f"{N}{l}.mlp.experts.down_proj")


def _overlay(path, edits):
    write_edit(str(path) + ".safetensors", edits)
    OV.write(str(path) + ".safetensors", str(path), name=path.name)
    return str(path)


def _whole(rng, h):
    """An abliteration's shape: in each layer one projection for the mixer and one for the whole FFN."""
    out = {}
    for l in range(4):
        mixer, ffn = _writers(l)
        out[mixer] = (_basis(rng, h), [1.5, 1.75])
        shared = (_basis(rng, h), [1.5] if l % 2 else [1.75, 1.5])
        out.update(dict.fromkeys(ffn, shared))
    return out


@pytest.fixture
def stock():
    model, cfg = qwen4.tiny(kind="moe")
    arch = qwen4.hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    return arch, dense, experts


async def _logits(fwd, cache, ex):
    rows = [await fwd.forward(PROMPT, cache, ex)]
    for t in STEPS:
        rows.append(await fwd.forward([t], cache, ex))
    return torch.stack([r.reshape(-1) for r in rows])


async def test_a_variant_is_the_model_with_every_matrix_edited(stock, tmp_path):
    arch, dense, experts = stock
    path = _overlay(tmp_path / "ov", _whole(np.random.default_rng(3), arch.hidden))
    fwd, ex = qwen4.make_forward(arch, dense), local_executor(experts)
    before = await _logits(fwd, fwd.new_cache(), ex)
    edit = fwd.eng.open_edit(path)
    assert edit.name == "ov" and edit.base is None
    cache = fwd.new_cache(edit)
    got = await _logits(fwd, cache, ex)

    ov = OV.load(path)                                     # the reference math: every matrix edited
    d2, e2 = export_model(qwen4.tiny(kind="moe")[0], arch)
    d2 = ov.merge_dense(d2)
    e2 = {k: ov.merge_expert(k, {p: w.float() for p, w in v.items()}) for k, v in e2.items()}
    merged = qwen4.make_forward(arch, d2)
    want = await _logits(merged, merged.new_cache(), local_executor(e2))
    assert torch.allclose(got, want, **qwen4.TOL)
    assert (got - before).abs().max() > 1e-3               # and the edit did something

    # chats of both kinds in one pass, and a copy of a variant's session, stay what they are
    a, b = fwd.new_cache(), fwd.new_cache(edit)
    for c in (a, b):
        await fwd.forward(PROMPT, c, ex)
    c = b.freeze().thaw()
    both = await fwd.decode_batch([STEPS[0]] * 3, [a, b, c], ex)
    assert torch.allclose(both[0], before[1], **qwen4.TOL)
    assert torch.allclose(both[1:], got[1].expand(2, -1), **qwen4.TOL)


def test_an_overlay_the_engine_could_only_half_apply_is_refused(stock, tmp_path):
    arch, dense, _ = stock
    eng = qwen4.make_forward(arch, dense).eng
    rng = np.random.default_rng(4)
    b, s = _basis(rng, arch.hidden), [1.5]
    mixer, (shared, routed) = _writers(0)
    for name, edits, why in [("shared-only", {shared: (b, s)}, "only part"), ("routed-only", {routed: (b, s)}, "only part"),
                             ("differ", {shared: (b, s), routed: (_basis(rng, arch.hidden), s)}, "differently"),
                             ("size", {mixer: (_basis(rng, arch.hidden // 2), s)}, "hidden size"),
                             ("layer", {mixer.replace(".0.", ".9."): (b, s)}, "4 layers"),
                             ("kind", {f"{N}0.self_attn.o_proj.weight": (b, s)}, "no such matrix"),
                             ("gate", {f"{N}0.mlp.shared_expert.gate_proj.weight": (b, s)}, "not a matrix")]:
        with pytest.raises(ValueError, match=why):
            eng.open_edit(_overlay(tmp_path / name, edits))
    good = tmp_path / "good"
    _overlay(good, {mixer: (b, s)})
    eng.open_edit(str(good))
    meta = json.loads((good / OV.OVERLAY_JSON).read_text())
    meta["targets"]["layers/0/wout"]["op"] = "lowrank"
    (good / OV.OVERLAY_JSON).write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="only projections"):
        eng.open_edit(str(good))
