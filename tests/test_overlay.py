# SPDX-License-Identifier: AGPL-3.0-only
"""Variants as run-time overlays on one base (brahma.overlay): the stock model plus an overlay must
equal the copy `convert --lora` merges, for both edit kinds, and a signed overlay is tied to its base."""
import json
import shutil

import numpy as np
import pytest
import torch
from test_lora_delta import _ab, _basis, write_edit, write_lora

from brahma import overlay as OV
from brahma import verify, weights
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models


@pytest.fixture(scope="module")
def tiny_qwen4(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen4MoeTextConfig"):
        pytest.skip("this transformers has no qwen4_moe (5.27 or later)")
    from test_qwen4_exp import _hub_layout, tiny

    from brahma_convert import convert
    d = tmp_path_factory.mktemp("q4")
    model, cfg = tiny(kind="moe", split_ngram_parts=12)
    model.save_pretrained(d / "src")
    _hub_layout(str(d / "src"))
    cfg.save_pretrained(d / "src")
    convert.convert(str(d / "src"), str(d / "base"), mode="stream")
    return d, cfg


def _edits(d, cfg, kind):
    rng = np.random.default_rng(5)
    h, sh, f, e = cfg.hidden_size, cfg.shared_expert_intermediate_size, cfg.moe_intermediate_size, cfg.num_experts
    lin_out = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    attn_out = cfg.num_attention_heads * cfg.head_dim
    if kind == "lora":
        ab = {(0, "ssm_out"): _ab(rng, h, lin_out), (3, "attn_output"): _ab(rng, h, attn_out),
              (1, "ffn_down_shexp"): _ab(rng, h, sh), (2, "ffn_down_exps"): _ab(rng, h, f, experts=e)}
        path = d / "edit.gguf"
        write_lora(path, {f"blk.{l}.{k}.weight.lora_{x}": t for (l, k), p in ab.items() for x, t in zip("ab", p)},
                   alpha=3.0)                             # scale 1.5, folded into b
    else:
        names = ["layers.0.linear_attn.out_proj.weight", "layers.3.self_attn.o_proj.weight",
                 "layers.1.mlp.shared_expert.down_proj.weight", "layers.2.mlp.experts.down_proj"]
        path = d / "edit.safetensors"
        write_edit(path, {"model.language_model." + n: (_basis(rng, h), 1.5) for n in names})
    return path


def _flat(tree, prefix=""):
    if isinstance(tree, torch.Tensor):
        return {prefix: tree}
    items = enumerate(tree) if isinstance(tree, list) else tree.items() if isinstance(tree, dict) else ()
    out = {}
    for k, v in items:
        out.update(_flat(v, f"{prefix}/{k}" if prefix else str(k)))
    return out


@pytest.mark.parametrize("kind", ["lora", "projection"])
def test_base_plus_overlay_equals_the_merged_copy(tiny_qwen4, kind):
    from brahma_convert import convert
    d, cfg = tiny_qwen4
    edit = _edits(d, cfg, kind)
    merged = d / f"merged-{kind}"
    convert.convert(str(d / "src"), str(merged), mode="stream", lora=str(edit))
    meta = OV.write(str(edit), str(d / f"ov-{kind}"), base=str(d / "base"))
    assert set(meta["targets"]) == {"layers/0/wout", "layers/3/wo", "layers/1/shared/down", "experts/2/down"}
    assert meta["targets"]["experts/2/down"]["experts"] and meta["base"].startswith("manifest:sha256:")
    ov = OV.load(str(d / f"ov-{kind}"), base=str(d / "base"))

    base_dense = weights.read_dense(str(d / "base"))
    want = _flat(weights.read_dense(str(merged)))
    got = _flat(ov.merge_dense(base_dense))
    assert got.keys() == want.keys()
    changed = 0
    for k, w in want.items():
        g = got[k].float()
        assert torch.allclose(g, w.float(), rtol=2e-3, atol=2e-3), k
        changed += not torch.equal(_flat(weights.read_dense(str(d / "base")))[k], w)
    assert changed == 3                                       # the three dense targets, nothing else

    arch = json.loads((d / "base" / "arch.json").read_text())
    for eid in (f"L{l}.E{e}" for l in arch["moe_layers"] for e in (0, cfg.num_experts - 1)):
        base_w = dict(weights.read_expert(weights.expert_path(str(d / "base" / "experts"), eid)).items())
        want_w = dict(weights.read_expert(weights.expert_path(str(merged / "experts"), eid)).items())
        got_w = ov.merge_expert(eid, base_w)
        for part in ("gate", "up", "down"):
            assert torch.allclose(got_w[part].float(), want_w[part].float(), rtol=2e-3, atol=2e-3), (eid, part)
            assert torch.equal(got_w[part], base_w[part]) == (not (eid.startswith("L2.") and part == "down"))


def test_signed_overlay_is_tied_to_its_base(tiny_qwen4, tmp_path):
    from brahma import identity
    d, cfg = tiny_qwen4
    edit = _edits(d, cfg, "lora")
    base = tmp_path / "base"
    shutil.copytree(d / "base", base)
    ident = identity.load_or_create(str(tmp_path / "key"))
    OV.write(str(edit), str(tmp_path / "unsigned"), base=str(base))
    verify.sign_release(str(base), ident)                 # the base is now signed: its digest changes
    with pytest.raises(verify.IntegrityError, match="must be too"):
        OV.load(str(tmp_path / "unsigned"), base=str(base))
    ov_dir = tmp_path / "ov"
    meta = OV.write(str(edit), str(ov_dir), base=str(base), name="sc117")
    assert meta["base"] == verify.load_release(str(base)).digest
    rel = verify.sign_overlay(str(ov_dir), ident)
    assert rel["body"]["experts"] == {} and set(rel["body"]["files"]) == {OV.OVERLAY_FILE, OV.OVERLAY_JSON}
    assert OV.load(str(ov_dir), base=str(base), trusted_keys={ident.key}).name == "sc117"
    other = identity.load_or_create(str(tmp_path / "other"))
    with pytest.raises(verify.IntegrityError, match="trusted"):
        OV.load(str(ov_dir), trusted_keys={other.key})
    with pytest.raises(verify.IntegrityError, match="not"):   # another base
        OV.load(str(ov_dir), base=str(d / "base"))
    with open(ov_dir / OV.OVERLAY_FILE, "r+b") as f:          # one flipped byte in the factors
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))
    with pytest.raises(verify.IntegrityError, match="does not match"):
        OV.load(str(ov_dir), base=str(base))


def test_targets_and_shape_refusals(tiny_qwen4, tmp_path):
    d, cfg = tiny_qwen4
    assert OV.target_of("model.layers.7.mlp.experts.down_proj") == "experts/7/down"
    assert OV.target_of("model.layers.4.mlp.shared_expert.gate_proj.weight") == "layers/4/shared/gate"
    with pytest.raises(ValueError, match="no overlay target"):
        OV.target_of("model.layers.4.self_attn.q_proj.weight")
    rng = np.random.default_rng(9)
    h = cfg.hidden_size
    path = tmp_path / "wrong.gguf"                          # the shared down projection, but one too wide
    write_lora(path, dict(zip(("blk.1.ffn_down_shexp.weight.lora_a", "blk.1.ffn_down_shexp.weight.lora_b"),
                              _ab(rng, h, cfg.shared_expert_intermediate_size + 1))))
    with pytest.raises(ValueError, match="the base stores"):
        OV.write(str(path), str(tmp_path / "ov"), base=str(d / "base"))
