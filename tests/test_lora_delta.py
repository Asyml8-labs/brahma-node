# SPDX-License-Identifier: AGPL-3.0-only
"""Reading llama.cpp LoRA adapters (GGUF) and projection edits for merging (brahma.lora_delta). The
adapters here are written in llama.cpp's layout by write_lora below; the converter's tests merge them
into a converted model. No download, no AWS."""
import struct

import numpy as np
import pytest
import torch

from brahma.lora_delta import LoraDelta, ProjectionEdit, load_edit, read_gguf


def _kv(key: str, value) -> bytes:
    b = key.encode()
    head = struct.pack("<Q", len(b)) + b
    if isinstance(value, str):
        s = value.encode()
        return head + struct.pack("<I", 8) + struct.pack("<Q", len(s)) + s
    return head + struct.pack("<I", 6) + struct.pack("<f", value)


def write_lora(path, tensors: dict, alpha: float | None = None, dtype=np.float16) -> None:
    """A GGUF v3 LoRA adapter: tensors in numpy order, stored as llama.cpp does (ne reversed)."""
    meta = {"general.type": "adapter", "adapter.type": "lora"}
    if alpha is not None:
        meta["adapter.lora.alpha"] = alpha
    kind = {np.float16: 1, np.float32: 0}[dtype]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(_kv(k, v) for k, v in meta.items())
    blobs, off = [], 0
    for name, t in tensors.items():
        nb = name.encode()
        head += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", t.ndim)
        head += b"".join(struct.pack("<Q", n) for n in reversed(t.shape)) + struct.pack("<IQ", kind, off)
        raw = np.ascontiguousarray(t, dtype=dtype).tobytes()
        raw += b"\0" * (-len(raw) % 32)
        blobs.append(raw)
        off += len(raw)
    head += b"\0" * (-len(head) % 32)
    with open(path, "wb") as f:
        f.write(head + b"".join(blobs))


def _ab(rng, out, inp, r=2, experts=None):
    lead = () if experts is None else (experts,)
    return (rng.standard_normal(lead + (r, inp)).astype(np.float32) * 0.3,
            rng.standard_normal(lead + (out, r)).astype(np.float32) * 0.3)


def test_reader_round_trip_and_alpha_scale(tmp_path):
    rng = np.random.default_rng(0)
    a, b = _ab(rng, 6, 10)
    write_lora(tmp_path / "x.gguf", {"blk.3.attn_output.weight.lora_a": a, "blk.3.attn_output.weight.lora_b": b},
               alpha=4.0, dtype=np.float32)
    meta, t = read_gguf(str(tmp_path / "x.gguf"))
    assert meta["adapter.lora.alpha"] == 4.0 and np.array_equal(t["blk.3.attn_output.weight.lora_a"], a)
    d = LoraDelta(str(tmp_path / "x.gguf"))
    w = torch.randn(6, 10)
    got = d.apply("model.layers.3.self_attn.o_proj.weight", w)
    assert torch.allclose(got, w + 2.0 * torch.from_numpy(b @ a), atol=1e-6)      # alpha 4 / rank 2
    d.check_done(8)
    assert d.record()["tensors"] == 1 and len(d.record()["sha256"]) == 64


def test_transposed_checkpoint_and_per_expert_layout(tmp_path):
    rng = np.random.default_rng(1)
    a, b = _ab(rng, 6, 4, experts=3)
    write_lora(tmp_path / "x.gguf", {"blk.0.ffn_down_exps.weight.lora_a": a, "blk.0.ffn_down_exps.weight.lora_b": b})
    a, b = (torch.from_numpy(x.astype(np.float16).astype(np.float32)) for x in (a, b))
    d = LoraDelta(str(tmp_path / "x.gguf"))
    fused = torch.randn(3, 4, 6, dtype=torch.bfloat16)                            # stored [E, in, out]
    got = d.apply("model.layers.0.mlp.experts.down_proj", fused)
    assert got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), (fused.float() + torch.bmm(b, a).transpose(1, 2)).bfloat16().float())
    d.check_done(3)
    d = LoraDelta(str(tmp_path / "x.gguf"))
    for e in range(3):
        w = torch.randn(6, 4)
        assert torch.allclose(d.apply(f"model.layers.0.mlp.experts.{e}.down_proj.weight", w), w + b[e] @ a[e])
        if e < 2:
            with pytest.raises(ValueError, match="every expert"):
                d.check_done(3)
    d.check_done(3)


def test_refuses_what_it_cannot_merge(tmp_path):
    rng = np.random.default_rng(2)
    a, b = _ab(rng, 6, 10)
    write_lora(tmp_path / "u.gguf", {"blk.0.attn_q.weight.lora_a": a, "blk.0.attn_q.weight.lora_b": b})
    with pytest.raises(ValueError, match="no checkpoint mapping"):
        LoraDelta(str(tmp_path / "u.gguf"))
    write_lora(tmp_path / "h.gguf", {"blk.0.ssm_out.weight.lora_a": a})
    with pytest.raises(ValueError, match="lora_a only"):
        LoraDelta(str(tmp_path / "h.gguf"))
    write_lora(tmp_path / "s.gguf", {"blk.0.ssm_out.weight.lora_a": a, "blk.0.ssm_out.weight.lora_b": b})
    with pytest.raises(ValueError, match="head counts"):
        LoraDelta(str(tmp_path / "s.gguf"))
    with pytest.raises(ValueError, match="don't split"):
        LoraDelta(str(tmp_path / "s.gguf"), v_heads=(2, 4))
    d = LoraDelta(str(tmp_path / "s.gguf"), v_heads=(1, 1))
    with pytest.raises(ValueError, match="checkpoint"):
        d.apply("model.layers.0.linear_attn.out_proj.weight", torch.randn(6, 9))
    with pytest.raises(ValueError, match="never appeared"):
        d.check_done(8)


def test_deltanet_value_heads_return_to_the_checkpoints_order(tmp_path):
    """llama.cpp tiles the value heads over the key heads (k0.0 k1.0 k0.1 k1.1); the checkpoint groups
    them by key head (k0.0 k0.1 k1.0 k1.1). An abliteration of the reordered matrix must land as the
    same abliteration of the checkpoint's."""
    rng = np.random.default_rng(6)
    nk, nv, dv, h = 2, 4, 3, 8
    w = rng.standard_normal((h, nv * dv)).astype(np.float32)
    tiled = w.reshape(h, nk, nv // nk, dv).transpose(0, 2, 1, 3).reshape(w.shape)
    u = np.linalg.qr(rng.standard_normal((h, 2)))[0].astype(np.float32)
    write_lora(tmp_path / "x.gguf", {"blk.0.ssm_out.weight.lora_a": u.T @ tiled,
                                     "blk.0.ssm_out.weight.lora_b": -1.5 * u}, dtype=np.float32)
    d = load_edit(str(tmp_path / "x.gguf"), v_heads=(nk, nv))
    got = d.apply("model.layers.0.linear_attn.out_proj.weight", torch.from_numpy(w))
    assert torch.allclose(got, torch.from_numpy(w - 1.5 * u @ (u.T @ w)), atol=1e-5)


def _basis(rng, h, k=2):
    q, _ = np.linalg.qr(rng.standard_normal((h, k)))
    return q.astype(np.float32)


def write_edit(path, edits: dict) -> None:
    """OpenUncensored's edit.safetensors: <name>.B [hidden, k] and <name>.s [1] per edited tensor."""
    from safetensors.torch import save_file
    t = {}
    for name, (b, s) in edits.items():
        t[name + ".B"], t[name + ".s"] = torch.from_numpy(b.copy()), torch.atleast_1d(torch.tensor(s))
    save_file(t, str(path), metadata={"format": "pt"})


def test_projection_edit_dense_fused_and_per_expert(tmp_path):
    rng = np.random.default_rng(4)
    bd, be = _basis(rng, 6), _basis(rng, 6)
    write_edit(tmp_path / "edit.safetensors", {
        "model.language_model.layers.2.self_attn.o_proj.weight": (bd, 1.5),
        "model.language_model.layers.2.mlp.experts.down_proj": (be, 1.0)})
    d = load_edit(str(tmp_path / "edit.safetensors"))
    assert isinstance(d, ProjectionEdit) and d.tensors == 2
    bd, be = torch.from_numpy(bd), torch.from_numpy(be)
    w = torch.randn(6, 10)
    got = d.apply("model.layers.2.self_attn.o_proj.weight", w)
    assert torch.allclose(got, w - 1.5 * bd @ bd.T @ w, atol=1e-6)
    stack = torch.randn(3, 6, 4)                                                   # [E, hidden, in]
    got = d.apply("model.layers.2.mlp.experts.down_proj", stack)
    assert torch.allclose(be.T @ got, torch.zeros(3, 2, 4), atol=1e-5)          # the directions are gone
    d.check_done(3)
    d = load_edit(str(tmp_path / "edit.safetensors"))
    d.apply("model.layers.2.self_attn.o_proj.weight", torch.randn(10, 6))        # stored [in, out]
    for e in range(3):
        d.apply(f"model.layers.2.mlp.experts.{e}.down_proj.weight", torch.randn(6, 4))
    d.check_done(3)
    with pytest.raises(ValueError, match="hidden dimension"):
        load_edit(str(tmp_path / "edit.safetensors")).apply("model.layers.2.self_attn.o_proj.weight",
                                                           torch.randn(5, 7))
    with pytest.raises(ValueError, match="expected"):
        load_edit(str(tmp_path / "x.bin"))
    write_edit(tmp_path / "bad.safetensors", {"model.layers.2.self_attn.o_proj.weight": (2 * bd.numpy(), 1.0)})
    with pytest.raises(ValueError, match="not orthonormal"):
        load_edit(str(tmp_path / "bad.safetensors"))
