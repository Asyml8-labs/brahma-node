# SPDX-License-Identifier: AGPL-3.0-only
"""ggml kernel files: a node keeps the 4-bit (or 5, 6, 8-bit) blocks it built, and a model can ship
them (brahma quantize), so no node quantizes an expert on its miss path."""
import os

import pytest
import torch

from brahma import identity, kernels, verify
from brahma import weights as W
from brahma.kernels import ExpertKernel
from brahma.lru import LRUExpertCache

try:
    from brahma import _native
except ImportError:
    _native = None

pytestmark = pytest.mark.skipif(_native is None, reason="brahma._native not built")

H, F = 512, 256


@pytest.fixture(autouse=True)
def native_on():
    old = kernels.native_mode()
    kernels.set_native("on")
    yield
    kernels.set_native(old)


def _w(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: (torch.randn(*s, generator=g) * 0.03).half()
            for n, s in (("gate", (F, H)), ("up", (F, H)), ("down", (H, F)))}


def _model(tmp_path, n=3):
    d = tmp_path / "model"
    (d / "experts").mkdir(parents=True)
    for i in range(n):
        W.write_expert(W.expert_path(str(d / "experts"), f"L0.E{i}"), _w(i))
    return str(d)


def _cache(tmp_path, fmt="q4_k", source=None):
    c = LRUExpertCache(str(tmp_path / "node" / "experts"), 4, keep_fp16=True,
                       prepare=lambda w: ExpertKernel(w, fmt))
    c.set_kernel_dtype(fmt)
    if source:
        c.source_kernel = lambda eid, dt: os.path.join(source, "experts", f"{eid}.{dt}{W.KERNEL_EXT}")
    return c


def _host(c, model, eid="L0.E0"):
    os.link(W.expert_path(os.path.join(model, "experts"), eid), c.path(eid))


def _miss(c, eid="L0.E0"):
    c.drop(eid)
    k = c.get(eid)
    c.flush_kernel_files()
    return k


@pytest.mark.parametrize("fmt", kernels.GGML_DTYPES)
def test_ggml_kernel_round_trips_bit_for_bit(fmt):
    k = ExpertKernel(_w(), fmt)
    t = k.tensors()
    assert t["gu"].dtype == torch.uint8 and tuple(t["gu"].shape)[0] == 2 * F and t["d"].shape[0] == H
    back = ExpertKernel.from_tensors(W.decode(bytearray(W.encode(t)))[0], fmt, F)
    x = torch.randn(5, H)
    assert back.hidden == H and back.nbytes == k.nbytes and torch.equal(back(x), k(x))


def test_ggml_kernel_file_refuses_bad_blocks():
    t = ExpertKernel(_w(), "q4_k").tensors()
    with pytest.raises(W.WeightsError):                       # a row short
        ExpertKernel.from_tensors({"gu": t["gu"][:-1], "d": t["d"]}, "q4_k", F)
    bad = t["gu"].clone()
    bad[0, 0:2] = torch.tensor([0x00, 0x7E], dtype=torch.uint8)  # the first block's FP16 scale is NaN
    with pytest.raises(W.WeightsError):
        ExpertKernel.from_tensors({"gu": bad, "d": t["d"]}, "q4_k", F)


def test_node_keeps_ggml_kernel_files_from_the_first_build(tmp_path):
    model = _model(tmp_path)
    c = _cache(tmp_path)
    _host(c, model)
    x = torch.randn(3, H)
    want = _miss(c)(x)
    assert c.kernel_writes == 1 and os.path.exists(c.kernel_path("L0.E0", "q4_k"))
    assert torch.equal(_miss(c)(x), want) and c.kernel_reads == 1


def test_shipped_kernel_files_are_read_instead_of_quantizing(tmp_path, monkeypatch):
    model = _model(tmp_path)
    r = kernels.quantize_experts(model, "q4_k", threads=2)
    assert r["written"] == 3 and r["kept"] == 0
    assert kernels.quantize_experts(model, "q4_k")["kept"] == 3          # current files are kept
    c = _cache(tmp_path, source=model)
    _host(c, model)
    x = torch.randn(2, H)
    want = ExpertKernel(_w(0), "q4_k")(x)
    monkeypatch.setattr(ExpertKernel, "_build_ggml", lambda *a: pytest.fail("quantized on the miss path"))
    assert torch.equal(_miss(c)(x), want) and c.kernel_reads == 1 and c.kernel_writes == 0


def test_shipped_kernel_file_of_another_expert_file_is_not_used(tmp_path):
    model = _model(tmp_path)
    kernels.quantize_experts(model, "q4_k")
    c = _cache(tmp_path, source=model)
    g = torch.Generator().manual_seed(5)                    # this node's L0.E0 is another (wider) expert
    W.write_expert(c.path("L0.E0"), {n: (torch.randn(*s, generator=g) * 0.03).half()
                                     for n, s in (("gate", (2 * F, H)), ("up", (2 * F, H)), ("down", (H, 2 * F)))})
    k = _miss(c)
    assert c.kernel_reads == 0 and c.kernel_writes == 1 and k.ffn == 2 * F


def test_with_release_checks_a_shipped_kernel_file_must_be_signed(tmp_path):
    model = _model(tmp_path)
    kernels.quantize_experts(model, "q4_k")
    rel = verify.Release(verify.sign_release(model, identity.load_or_create(str(tmp_path / "home"))))
    assert len(rel.kernels) == 3
    c = _cache(tmp_path, source=model)
    _host(c, model)
    c.check = lambda eid, w: rel.check_expert(eid, w)
    c.check_kernel = rel.check_kernel
    x = torch.randn(2, H)
    assert torch.equal(_miss(c)(x), ExpertKernel(_w(0), "q4_k")(x)) and c.kernel_reads == 1

    # Not in the release (quantized after signing): built from the checked expert file instead.
    rel.kernels.pop("L0.E0.q4_k.kernel")
    c2 = _cache(tmp_path / "b", source=model)
    _host(c2, model)
    c2.check, c2.check_kernel = c.check, rel.check_kernel
    assert torch.equal(_miss(c2)(x), ExpertKernel(_w(0), "q4_k")(x)) and c2.kernel_reads == 0
    assert os.path.exists(os.path.join(model, "experts", "L0.E0.q4_k.kernel"))   # a shipped file is never removed

    # No way to check one at all: not used.
    c3 = _cache(tmp_path / "c", source=model)
    _host(c3, model, "L0.E1")
    c3.check = c.check
    _miss(c3, "L0.E1")
    assert c3.kernel_reads == 0


def test_release_check_kernel_refuses_another_source_or_tampered_bytes(tmp_path):
    model = _model(tmp_path)
    kernels.quantize_experts(model, "q4_k")
    rel = verify.Release(verify.sign_release(model, identity.load_or_create(str(tmp_path / "home"))))
    kp = os.path.join(model, "experts", "L0.E0.q4_k.kernel")
    buf = W.read_bytes(kp)
    meta = W.read_kernel(kp)[1]
    rel.check_kernel("L0.E0", buf, meta)
    with pytest.raises(verify.IntegrityError):
        rel.check_kernel("L0.E0", buf, {**meta, "src_digest": rel.experts["L0.E1"]})
    with pytest.raises(verify.IntegrityError):
        rel.check_kernel("L0.E1", buf, meta)
    flipped = bytearray(buf)
    flipped[-1] ^= 1
    with pytest.raises(verify.IntegrityError):
        rel.check_kernel("L0.E0", flipped, meta)


# -- ReLU² experts (Amazon Ergo: expert file version 2) ---------------------------------------

def _r2(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"up": (torch.randn(F, H, generator=g) * 0.03).half(), "down": (torch.randn(H, F, generator=g) * 0.03).half(),
            "norm": 1 + 0.1 * torch.randn(H, generator=g), "eps": torch.tensor([1e-6])}


@pytest.mark.parametrize("fmt,tol", [("q8_0", 0.03), ("q4_k", 0.2)])
def test_relu2_ggml_kernel_is_close_to_the_definition_and_rows_exact(fmt, tol):
    from brahma.kernels import expert_forward
    w = _r2()
    x = torch.randn(6, H)
    want = expert_forward({k: v.float() for k, v in w.items()}, x)
    k = ExpertKernel(w, fmt)
    assert k.hidden == H and k.ffn == F and not k.exact
    y = k(x)
    assert float((y - want).norm() / want.norm()) < tol
    assert torch.equal(k.rows(x), y) and torch.equal(torch.cat([k(x[i:i + 1]) for i in range(6)]), y)
    assert torch.equal(torch.cat(kernels.run_layer([(k, x[:2]), (k, x[2:])])), y)
    assert k.nbytes == pytest.approx(2 * H * F * kernels.GGML_BYTES[fmt])
    back = ExpertKernel.from_tensors(W.decode(bytearray(W.encode(k.tensors())))[0], fmt, F)
    assert torch.equal(back(x), y)


def test_relu2_needs_a_ggml_format():
    with pytest.raises(ValueError):
        ExpertKernel(_r2(), torch.float32)


def test_relu2_model_quantizes_and_ships(tmp_path, monkeypatch):
    d = tmp_path / "model"
    (d / "experts").mkdir(parents=True)
    for i in range(2):
        W.write_expert(W.expert_path(str(d / "experts"), f"L0.E{i}"), _r2(i))
    r = kernels.quantize_experts(str(d), "q4_k")
    assert r["written"] == 2
    c = _cache(tmp_path, source=str(d))
    _host(c, str(d))
    x = torch.randn(2, H)
    want = ExpertKernel(W.read_expert(c.path("L0.E0")), "q4_k")(x)
    monkeypatch.setattr(ExpertKernel, "_build_relu2", lambda *a: pytest.fail("quantized on the miss path"))
    assert torch.equal(_miss(c)(x), want) and c.kernel_reads == 1
