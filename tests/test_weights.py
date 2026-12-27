# SPDX-License-Identifier: AGPL-3.0-only
"""Weight files without pickle (brahma/weights.py): the expert and dense safetensors formats,
checks on raw bytes before any parse, kernel files, and refusing torch.save models."""
from __future__ import annotations

import asyncio
import json
import os
import struct
import time
from types import SimpleNamespace

import pytest
import torch

from brahma import identity, verify
from brahma import weights as W
from brahma.kernels import ExpertKernel
from brahma.lru import LRUExpertCache
from tinymodel import expert_weights

HIDDEN = 64


def _w(eid="L0.E0"):
    return {k: v.half() for k, v in expert_weights(eid, HIDDEN, 32).items()}


class _Boom:
    """Unpickling this writes a file: proof that code ran."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


# -- the expert format -----------------------------------------------------------------------

def test_expert_file_round_trip_digest_and_reference_reader():
    from safetensors.torch import load
    w = _w()
    blob = W.expert_bytes(w)
    assert W.digest_bytes(blob) == verify.expert_digest(w)            # same digest as the tensors
    back = W.parse_expert(bytearray(blob))
    assert all(torch.equal(back[k], w[k]) for k in w)
    assert back.gu.data_ptr() == back["gate"].data_ptr()             # gate and up are views of gu
    ref = load(blob)                                                  # the reference implementation reads it
    assert set(ref) == {"gate_up", "down"} and torch.equal(ref["gate_up"], torch.cat([w["gate"], w["up"]]))
    assert W.expert_bytes(back) == blob                               # canonical: same tensors, same bytes
    k = ExpertKernel(back, torch.float16)
    assert k.gu.data_ptr() == back.gu.data_ptr()                      # FP16 kernel: the file's memory, no copy


def test_expert_file_matches_the_written_spec():
    """The byte layout expert_format.py specifies, checked by hand (the Rust reader relies on it)."""
    from brahma import expert_format as EF
    w = _w()
    f, h = w["gate"].shape
    blob = W.expert_bytes(w)
    n = struct.unpack("<Q", blob[:8])[0]
    assert (8 + n) % 64 == 0 and len(blob) == 8 + n + 6 * f * h
    head = json.loads(blob[8:8 + n])
    assert head["__metadata__"] == {"format": "brahma-expert", "version": "1"}
    assert head["gate_up"] == {"dtype": "F16", "shape": [2 * f, h], "data_offsets": [0, 4 * f * h]}
    assert head["down"] == {"dtype": "F16", "shape": [h, f], "data_offsets": [4 * f * h, 6 * f * h]}
    data = blob[8 + n:]
    assert data[:4 * f * h] == torch.cat([w["gate"], w["up"]]).contiguous().view(torch.uint8).numpy().tobytes()
    assert data[4 * f * h:] == w["down"].contiguous().view(torch.uint8).numpy().tobytes()
    import hashlib
    s = hashlib.sha256()
    for name, t in (("down", w["down"]), ("gate", w["gate"]), ("up", w["up"])):
        s.update(f"{name}|{t.shape[0]}x{t.shape[1]}|".encode() + t.contiguous().view(torch.uint8).numpy().tobytes())
    assert EF.digest(blob) == "sha256:" + s.hexdigest()
    gu, down = EF.tensors(bytearray(blob))
    assert torch.equal(gu, torch.cat([w["gate"], w["up"]])) and torch.equal(down, w["down"])


def _relu2(h=64, f=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"up": (torch.randn(f, h, generator=g) * 0.1).half(), "down": (torch.randn(h, f, generator=g) * 0.1).half(),
            "norm": torch.randn(h, generator=g), "eps": torch.tensor([1e-5])}


def test_relu2_expert_file_matches_the_spec_and_round_trips():
    """Version 2 (Ergo's ReLU² experts): the layout and digest expert_format.py specifies, by hand."""
    import hashlib
    from safetensors.torch import load
    from brahma import expert_format as EF, hfmoe
    from brahma.kernels import expert_forward
    w = _relu2()
    f, h = w["up"].shape
    blob = W.expert_bytes(w)
    n = struct.unpack("<Q", blob[:8])[0]
    assert (8 + n) % 64 == 0 and len(blob) - 8 - n == 4 * f * h + 4 * h + 4 == EF.size("2", h, f)
    head = json.loads(blob[8:8 + n])
    assert head["__metadata__"] == {"activation": "relu2-norm", "format": "brahma-expert", "version": "2"}
    assert head["up"] == {"dtype": "F16", "shape": [f, h], "data_offsets": [0, 2 * f * h]}
    assert head["down"] == {"dtype": "F16", "shape": [h, f], "data_offsets": [2 * f * h, 4 * f * h]}
    assert head["norm"] == {"dtype": "F32", "shape": [h], "data_offsets": [4 * f * h, 4 * f * h + 4 * h]}
    assert head["eps"] == {"dtype": "F32", "shape": [1], "data_offsets": [4 * f * h + 4 * h, 4 * f * h + 4 * h + 4]}
    s = hashlib.sha256(b"relu2|")
    for name, t in (("down", w["down"]), ("eps", w["eps"]), ("norm", w["norm"]), ("up", w["up"])):
        s.update(f"{name}|{'x'.join(map(str, t.shape))}|".encode() + t.contiguous().view(torch.uint8).numpy().tobytes())
    assert W.digest_bytes(blob) == verify.expert_digest(w) == "sha256:" + s.hexdigest()
    ref = load(blob)                                                  # the reference implementation reads it
    assert set(ref) == set(w) and all(torch.equal(ref[k], w[k]) for k in w)
    back = W.parse_expert(bytearray(blob))
    assert W.is_relu2(back) and all(torch.equal(back[k], w[k]) for k in w)
    assert W.expert_bytes(back) == blob                               # canonical: same tensors, same bytes
    assert verify.expert_digest({k: v.float() for k, v in back.items()}) == W.digest_bytes(blob)   # a widened cache copy
    with pytest.raises(EF.FormatError):
        EF.layout(blob)                                               # a version 1 reader refuses it at the header
    x = torch.randn(3, h)
    want = hfmoe.ffn({k: v.float() for k, v in w.items()}, x)
    assert torch.allclose(expert_forward(back, x), want, atol=1e-5)


def test_malformed_relu2_files_are_refused():
    from brahma import expert_format as EF
    w = _relu2(8, 4)
    blob = W.expert_bytes(w)
    n = 8 + struct.unpack("<Q", blob[:8])[0]
    bad = {"trailing": blob + b"\0", "short": blob[:-1],
           "eps": blob[:-4] + struct.pack("<f", 1.5),
           "version": blob.replace(b'"version":"2"', b'"version":"9"'),
           "activation": blob.replace(b'"relu2-norm"', b'"relu3-norm"')}
    for name, b in bad.items():
        with pytest.raises((W.WeightsError, EF.FormatError)):
            W.parse_expert(bytearray(W.digest_bytes(b) and b))
    for eps in (0.0, 1.0, float("nan")):
        with pytest.raises(EF.FormatError):
            W.expert_bytes({**w, "eps": torch.tensor([eps])})
    assert n == len(EF.header_relu2(8, 4))


def _mx(h, f, relu2, seed=0):
    """Random MXFP4 weights as a checkpoint stores them: {name: (codes, scales)}, and the file's tensors."""
    from brahma import expert_format as EF
    g = torch.Generator().manual_seed(seed)
    src = {n: (torch.randint(0, 256, (r, k // 2), generator=g, dtype=torch.uint8),
               torch.randint(118, 124, (r, k // 32), generator=g, dtype=torch.uint8))
           for n, r, k in (("up" if relu2 else "gate_up", f if relu2 else 2 * f, h), ("down", h, f))}
    w = {n: EF.mxfp4_rows(*cs) for n, cs in src.items()}
    if relu2:
        w.update(norm=1 + 0.1 * torch.randn(h, generator=g), eps=torch.tensor([1e-5]))
    return src, w


def _mx_float(codes, scales):
    """The values by the OCP MX definition: 2^(scale - 127) times each E2M1 code, low nibble first."""
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
    c = torch.stack((codes & 15, codes >> 4), -1).flatten(1)
    return lut[c.long()] * torch.exp2(scales.float() - 127).repeat_interleave(32, 1)


@pytest.mark.parametrize("relu2", [False, True])
def test_mxfp4_expert_file_matches_the_spec_and_computes_its_weights(relu2):
    """Version 3: the layout and digest expert_format.py specifies, by hand, and the kernel's answer
    against the definition computed from the checkpoint's own codes and scales."""
    import hashlib
    from brahma import expert_format as EF, hfmoe
    from brahma.kernels import ExpertKernel, native
    h, f = 64, 96
    src, w = _mx(h, f, relu2)
    first = "up" if relu2 else "gate_up"
    blob = W.expert_bytes(w)
    n = struct.unpack("<Q", blob[:8])[0]
    head, data = json.loads(blob[8:8 + n]), blob[8 + n:]
    act = "relu2-norm" if relu2 else "swiglu"
    assert head["__metadata__"] == {"activation": act, "format": "brahma-expert", "version": "3"}
    assert head["down"]["shape"] == [h, f * 17 // 32] and (8 + n) % 64 == 0 and len(blob) in W.expert_sizes(h, f)
    codes, scales = src[first]
    assert data[0] == int(scales[0, 0])                       # block 0: its scale, then weights 0 and 16
    assert data[1] == (int(codes[0, 0]) & 15) | (int(codes[0, 8]) & 15) << 4
    s = hashlib.sha256(f"mxfp4|{act}|".encode())
    for k in sorted(w):
        s.update(f"{k}|{'x'.join(map(str, w[k].shape))}|".encode() + w[k].contiguous().view(torch.uint8).numpy().tobytes())
    assert W.digest_bytes(blob) == verify.expert_digest(w) == "sha256:" + s.hexdigest()
    back = W.parse_expert(bytearray(blob))
    assert W.stored_format(back) == "mxfp4" and not W.is_relu2(back) and W.expert_bytes(back) == blob
    if native() is None:
        pytest.skip("brahma._native kernels not available")
    m = {k: _mx_float(*cs) for k, cs in src.items()}
    ref = {**{k: w[k] for k in ("norm", "eps") if relu2}, "down": m["down"],
           **({"up": m["up"]} if relu2 else {"gate": m["gate_up"][:f], "up": m["gate_up"][f:]})}
    x = torch.randn(3, h)
    want, got = hfmoe.ffn(ref, x), ExpertKernel(back, "mxfp4")(x)
    assert (got - want).norm() / want.norm() < 2e-2           # the activations' 8-bit rounding, no more
    with pytest.raises(ValueError):
        ExpertKernel(back, "q4_k")


def _stored(fmt, h, f, relu2):
    """An FP16 expert quantized to a ggml format: its kernel, and the rows an expert file stores for it."""
    from brahma.kernels import ExpertKernel
    g = torch.Generator().manual_seed(0)
    m = {n: (torch.randn(r, c, generator=g) * 0.02).half() for n, r, c in (("up", f, h), ("gate", f, h), ("down", h, f))}
    fp16 = {"up": m["up"], "down": m["down"], "norm": torch.ones(h), "eps": torch.tensor([1e-6])} if relu2 else m
    k = ExpertKernel(fp16, fmt)
    t = k.tensors()
    w = {**t, ("up" if relu2 else "gate_up"): t["gu"], "down": t["d"]}
    del w["gu"], w["d"]
    return k, w


@pytest.mark.parametrize("fmt,version", [("q8_0", "4"), ("q4_k", "5")])
@pytest.mark.parametrize("relu2", [False, True])
def test_experts_stored_at_a_ggml_format_answer_as_ones_quantized_to_it(fmt, version, relu2):
    """Versions 4 and 5: the file holds the blocks a node quantizes the FP16 expert to, under a digest of
    its own format, and runs at that format only."""
    from brahma.kernels import ExpertKernel, native
    if native() is None:
        pytest.skip("brahma._native kernels not available")
    h, f = 512, 256
    k, w = _stored(fmt, h, f, relu2)
    blob = W.expert_bytes(w)
    n = struct.unpack("<Q", blob[:8])[0]
    assert json.loads(blob[8:8 + n])["__metadata__"]["version"] == version
    assert W.expert_shape_of(blob) == (h, f) and len(blob) in W.expert_sizes(h, f)
    assert verify.expert_digest(w) == W.digest_bytes(blob)
    back = W.parse_expert(bytearray(blob))
    assert W.stored_format(back) == fmt and W.expert_bytes(back) == blob
    x = torch.randn(3, h)
    assert torch.equal(ExpertKernel(back, fmt)(x), k(x))
    with pytest.raises(ValueError):
        ExpertKernel(back, "mxfp4")
    bad = back["down"].clone()
    bad[0, 1] = 0x7C                                             # the first block's scale: infinity
    bad[0, 0] = 0
    with pytest.raises(ValueError):
        W.expert_bytes({**back, "down": bad})


def test_malformed_mxfp4_files_are_refused():
    from brahma import expert_format as EF
    _, w = _mx(64, 32, True)
    blob = W.expert_bytes(w)
    for b in (blob + b"\0", blob[:-1], blob[:-4] + struct.pack("<f", 1.5),
              blob.replace(b'"relu2-norm"', b'"relu3-norm"'), blob.replace(b'"version":"3"', b'"version":"4"')):
        with pytest.raises(EF.FormatError):
            W.parse_expert(bytearray(b))
    nan = w["up"].clone()
    nan[0, 0] = 255
    with pytest.raises(EF.FormatError):
        W.expert_bytes({**w, "up": nan})
    with pytest.raises(EF.FormatError):
        EF.header_blocks("mxfp4", 64, 40, False)


def test_old_release_digests_still_hold_for_the_new_files():
    """verify.ALGO is unchanged: a digest signed over torch.save tensors matches the safetensors file."""
    w = _w("L3.E7")
    assert verify.ALGO == "sha256-fp16-tensors-v1"
    assert W.digest_bytes(W.expert_bytes(w)) == verify.expert_digest({k: v.float() for k, v in w.items()})


def _bad_blobs(blob: bytes, w: dict) -> dict[str, bytes]:
    hlen = struct.unpack("<Q", blob[:8])[0]
    head = json.loads(blob[8:8 + hlen])
    bad = {}
    bad["trailing byte"] = blob + b"\0"
    bad["truncated"] = blob[:-2]
    bad["huge header length"] = struct.pack("<Q", 1 << 40) + blob[8:]
    bad["empty"] = b""
    bad["nested header"] = struct.pack("<Q", 3000) + b"[" * 3000 + blob[8 + hlen:]   # RecursionError
    h2 = dict(head)
    h2["__metadata__"] = {"format": "brahma-expert", "version": "1", "x": "1"}
    bad["extra metadata"] = _with_header(h2, blob[8 + hlen:])
    h3 = json.loads(json.dumps(head))
    h3["down"]["shape"] = [head["down"]["shape"][1], head["down"]["shape"][0]]   # transposed claim
    bad["wrong shape"] = _with_header(h3, blob[8 + hlen:])
    bad["spaced header"] = _with_header(head, blob[8 + hlen:], sep=(", ", ": "))
    from safetensors.torch import save
    bad["foreign safetensors"] = save({"gate_up": torch.cat([w["gate"], w["up"]]), "down": w["down"]},
                                      metadata={"format": "brahma-expert", "version": "1"})
    h4 = json.loads(json.dumps(head))
    h4["__metadata__"]["version"] = "2"
    bad["other version"] = _with_header(h4, blob[8 + hlen:])
    import io
    buf = io.BytesIO()
    torch.save(w, buf)
    bad["torch.save pickle"] = buf.getvalue()
    return bad


def _with_header(head: dict, data: bytes, sep=(",", ":")) -> bytes:
    h = json.dumps(head, sort_keys=True, separators=sep).encode()
    h += b" " * (-(8 + len(h)) % 64)
    return struct.pack("<Q", len(h)) + h + data


def test_malformed_and_foreign_expert_files_are_refused_before_any_tensor():
    w = _w()
    blob = W.expert_bytes(w)
    for name, b in _bad_blobs(blob, w).items():
        with pytest.raises(W.WeightsError):
            W.digest_bytes(b)
        with pytest.raises(W.WeightsError):
            W.parse_expert(bytearray(b))
        assert name                                                   # (named for the failure message)


def test_a_pickle_with_a_payload_is_never_unpickled(tmp_path):
    marker = tmp_path / "pwned"
    import io
    buf = io.BytesIO()
    torch.save({"gate": torch.zeros(2, 2), "evil": _Boom(str(marker))}, buf, pickle_protocol=2)
    blob = buf.getvalue()
    with pytest.raises(W.WeightsError):
        W.digest_bytes(blob)
    with pytest.raises(W.WeightsError):
        W.parse_expert(bytearray(blob))
    c = LRUExpertCache(str(tmp_path / "experts"), 4)
    with open(c.path("L0.E0"), "wb") as f:                            # a hosted file swapped for a pickle
        f.write(blob)
    with pytest.raises(W.WeightsError):
        c.get("L0.E0")
    assert not marker.exists()


# -- kernel files ---------------------------------------------------------------------------

def _cache(tmp_path, dtype=torch.float32, name="fp32"):
    c = LRUExpertCache(str(tmp_path / "experts"), 1, keep_fp16=True, prepare=lambda w: ExpertKernel(w, dtype))
    c.set_kernel_dtype(name)
    return c


def _miss(c, eid="L0.E0"):
    c.drop(eid)
    k = c.get(eid)
    c.flush_kernel_files()
    return k


@pytest.mark.parametrize("dtype,name", [(torch.float32, "fp32"), (torch.int8, "int8")])
def test_kernel_file_written_on_second_miss_and_read_after(tmp_path, dtype, name):
    c = _cache(tmp_path, dtype, name)
    W.write_expert(c.path("L0.E0"), _w())
    x = torch.randn(3, HIDDEN)
    want = ExpertKernel(W.read_expert(c.path("L0.E0")), dtype)(x)
    _miss(c)
    assert c.kernel_writes == 0 and not os.path.exists(c.kernel_path("L0.E0", name))   # once: no file
    _miss(c)
    assert c.kernel_writes == 1 and os.path.exists(c.kernel_path("L0.E0", name))
    k = _miss(c)
    assert c.kernel_reads == 1 and torch.equal(k(x), want)           # bit for bit the built kernel
    assert torch.equal(_miss(c)(x), want) and c.kernel_reads == 2


def test_kernel_file_is_stale_once_the_expert_file_changes(tmp_path):
    c = _cache(tmp_path)
    W.write_expert(c.path("L0.E0"), _w())
    for _ in range(3):
        _miss(c)
    assert c.kernel_reads == 1
    time.sleep(0.01)
    W.write_expert(c.path("L0.E0"), _w("L5.E5"))                     # a move replaced the expert
    x = torch.randn(2, HIDDEN)
    k = _miss(c)
    assert c.kernel_reads == 1 and torch.equal(k(x), ExpertKernel(_w("L5.E5"), torch.float32)(x))
    assert not os.path.exists(c.kernel_path("L0.E0", "fp32")) or \
        W.read_kernel(c.kernel_path("L0.E0", "fp32"))[1]["source"] != ""


def test_corrupt_kernel_file_is_removed_and_rebuilt(tmp_path):
    c = _cache(tmp_path)
    W.write_expert(c.path("L0.E0"), _w())
    for _ in range(2):
        _miss(c)
    kp = c.kernel_path("L0.E0", "fp32")
    raw = bytearray(open(kp, "rb").read())
    raw[10:14] = b"XXXX"                                               # header no longer JSON
    with open(kp, "wb") as f:
        f.write(raw)
    x = torch.randn(2, HIDDEN)
    assert torch.equal(_miss(c)(x), ExpertKernel(_w(), torch.float32)(x))
    assert c.kernel_reads == 0


def test_kernel_file_waits_for_the_release_check(tmp_path):
    """With checks on, a kernel file is used only after this process checked its expert file."""
    c = _cache(tmp_path)
    W.write_expert(c.path("L0.E0"), _w())
    for _ in range(2):
        _miss(c)
    seen = []
    c2 = _cache(tmp_path)                                              # a restarted node: nothing checked yet
    c2.check = lambda eid, buf: seen.append((eid, W.digest_bytes(buf)))
    _miss(c2)
    assert seen == [("L0.E0", verify.expert_digest(_w()))] and c2.kernel_reads == 1
    _miss(c2)
    assert len(seen) == 1 and c2.kernel_reads == 2                     # same file: not hashed again


def test_precision_change_and_drop_remove_kernel_files(tmp_path):
    c = _cache(tmp_path)
    W.write_expert(c.path("L0.E0"), _w())
    for _ in range(2):
        _miss(c)
    assert os.path.exists(c.kernel_path("L0.E0", "fp32"))
    c.set_kernel_dtype("fp16")                                         # FP16 kernels are the file itself
    assert not os.path.exists(c.kernel_path("L0.E0", "fp32"))
    c.set_kernel_dtype("fp32")
    for _ in range(2):
        _miss(c)
    c.drop("L0.E0", delete_file=True)
    assert os.listdir(c.nvme_dir) == []


def test_legacy_hosted_pickles_are_left_alone(tmp_path):
    """An older install may share the node data directory: its .pt copies are never read or deleted."""
    d = tmp_path / "experts"
    d.mkdir()
    torch.save(_w(), d / "L0.E0.pt")
    c = LRUExpertCache(str(d), 2)
    assert [p.name for p in d.iterdir()] == ["L0.E0.pt"] and not c.on_disk("L0.E0")


# -- dense --------------------------------------------------------------------------------

def test_dense_tree_round_trip_and_mmap(tmp_path):
    dense = {"embed": torch.randn(5, 4).half(), "norm": torch.ones(4), "lm_head": None, "rope_scale": 1.25,
             "inv_freq": torch.arange(3.0),
             "layers": [{"wq": torch.randn(4, 4).half(), "bq": None, "mlp": {"gate": torch.randn(2, 4)}},
                        {"wq": torch.randn(4, 4).half(), "bq": torch.zeros(4), "shared": {}}]}
    p = str(tmp_path / W.DENSE_FILE)
    W.write_dense(p, dense)
    for mm in (False, True):
        back = W.parse_dense(W.read_bytes(p, mmap=mm))
        assert back["lm_head"] is None and back["rope_scale"] == 1.25 and back["layers"][0]["bq"] is None
        assert torch.equal(back["layers"][1]["wq"], dense["layers"][1]["wq"]) and back["layers"][1]["shared"] == {}
        assert back["embed"].dtype == torch.float16


def test_malformed_dense_files_are_refused(tmp_path):
    p = tmp_path / W.DENSE_FILE
    W.write_dense(str(p), {"a": torch.ones(2), "b": [torch.zeros(1)]})
    tensors, meta = W.decode(bytearray(p.read_bytes()))
    for tree in ('{"d":{"a":{"t":"a"}}}',                                  # a tensor the tree leaves out
                 '{"d":{"a":{"t":"a"},"b":{"l":[{"t":"a"}]}}}',            # one tensor named twice
                 '{"d":{"a":{"t":"zz"},"b":{"l":[{"t":"b/0"}]}}}',         # a tensor that is not there
                 '{"x":1}', "[]", "not json"):
        bad = W.encode(tensors, {**meta, "brahma.tree": tree})
        with pytest.raises(W.WeightsError):
            W.parse_dense(bytearray(bad))
    with pytest.raises(W.WeightsError):
        W.parse_dense(bytearray(W.encode(tensors, {"format": "something-else"})))


# -- torch.save models are refused --------------------------------------------------------------------

def _model(tmp_path, safetensors=("dense", "L0.E0"), pt=(), fmt=W.MODEL_FORMAT, name="model"):
    """A model directory with the named weights as safetensors and as (hostile) torch.save files."""
    d, marker = tmp_path / name, tmp_path / "pwned"
    os.makedirs(d / "experts")
    for n in safetensors:
        if n == "dense":
            W.write_dense(str(d / W.DENSE_FILE), {"embed": torch.zeros(4, 4).half(), "rope_scale": 1.0})
        else:
            W.write_expert(W.expert_path(str(d / "experts"), n), _w(n))
    for n in pt:
        torch.save({"x": torch.zeros(1), "evil": _Boom(str(marker))},
                   d / "dense.pt" if n == "dense" else d / "experts" / f"{n}.pt", pickle_protocol=2)
    arch = {"name": "tiny", "model_type": "qwen2_moe", "hidden": 64, "layers": 1, "heads": 1, "kv_heads": 1,
            "head_dim": 64, "vocab": 10, "experts": 2, "top_k": 1, "ffn": 32, "rms_eps": 1e-6,
            "router": "softmax_topk", "moe_layers": [0]}
    (d / "arch.json").write_text(json.dumps(arch))
    if fmt is not None:
        (d / "manifest.json").write_text(json.dumps({"brahma_format": fmt}))
    return str(d), marker


def _snapshot(d) -> dict:
    """Every file under `d` with its size and mtime: proof that nothing was written."""
    out = {}
    for root, _, files in os.walk(d):
        for n in files:
            st = os.stat(os.path.join(root, n))
            out[os.path.relpath(os.path.join(root, n), d)] = (st.st_size, st.st_mtime_ns)
    return out


@pytest.mark.parametrize("kw", [
    {"safetensors": (), "pt": ("dense", "L0.E0"), "fmt": 1},                    # converted before safetensors
    {"safetensors": ("L0.E0",), "pt": ("dense",)},                              # no dense twin
    {"safetensors": ("dense", "L0.E0"), "pt": ("L0.E1",)},                      # an expert without a twin
    {"pt": ("dense", "L0.E0"), "fmt": 1}, {"pt": ("L0.E0",), "fmt": None}])     # a migration that did not finish
def test_a_torch_save_model_is_refused_before_anything_is_read(tmp_path, monkeypatch, kw):
    from graph_forward import disk_executor
    from brahma import cli
    from brahma.hfengine import RealSpec
    from brahma.hfmoe import load
    d, marker = _model(tmp_path, **kw)
    before, read = _snapshot(d), []

    def no_load(*a, **k):
        raise AssertionError("torch.load was called")
    monkeypatch.setattr(torch, "load", no_load)
    monkeypatch.setattr(W, "read_bytes", lambda p, mmap=False: read.append(p))
    for open_it in (lambda: RealSpec(d), lambda: W.read_dense(d), lambda: load(d), lambda: disk_executor(d),
                    lambda: verify.sign_release(d, identity.load_or_create(str(tmp_path / "k")))):
        with pytest.raises(W.WeightsError, match="convert it again from the original checkpoint.*0.5.946b"):
            open_it()
    monkeypatch.setattr(cli, "HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cli, "CONFIG", str(tmp_path / "home" / "config.json"))
    cli.save_config({"node_id": 1, "model_dir": d})
    for argv in (["release", "sign", d], ["release", "verify", d], ["run"], ["models", "add", "qwen3", "--from", d]):
        with pytest.raises(SystemExit, match="holds torch.save weights"):
            cli.main(argv)
    assert not (tmp_path / "home" / "models" / cli.PRESETS["qwen3"]["dir"]).exists()      # nothing was copied
    with pytest.raises(SystemExit):
        cli.main(["models", "migrate", d])                                      # the action is gone
    assert not marker.exists() and read == [] and _snapshot(d) == before


def _s3(monkeypatch, cli, source):
    """`aws s3 sync` from `source`; a None source is a fetch cut off after one file."""
    import shutil
    import subprocess
    monkeypatch.setattr(cli.shutil, "which", lambda n: "/bin/aws")

    def run(argv, check):
        dst = argv[-1]
        assert argv[1:3] == ["s3", "sync"] and "--delete" in argv and argv[-2] == "s3://b/p/"
        if source is None:
            with open(os.path.join(dst, "arch.json"), "w") as f:
                f.write("half")
            raise subprocess.CalledProcessError(1, argv)
        shutil.rmtree(dst)                                                      # --delete
        shutil.copytree(source, dst)
    monkeypatch.setattr(cli.subprocess, "run", run)


def test_a_fetched_export_is_checked_before_it_replaces_a_model_that_works(tmp_path, monkeypatch):
    from brahma import cli
    out, _ = _model(tmp_path, name="out")
    old, _ = _model(tmp_path, name="old", safetensors=(), pt=("dense", "L0.E0"), fmt=1)
    part, _ = _model(tmp_path, name="part", safetensors=("dense",))
    os.remove(os.path.join(part, "arch.json"))
    new, _ = _model(tmp_path, name="new", safetensors=("dense", "L0.E0", "L0.E1"))
    before = _snapshot(out)
    for source, why in ((old, "s3://b/p holds torch.save weights"), (part, "missing arch.json.*unchanged")):
        _s3(monkeypatch, cli, source)
        with pytest.raises(SystemExit, match=why):
            cli.fetch_export("s3://b/p", out)
        assert _snapshot(out) == before                                         # and nothing left behind
    with pytest.raises(SystemExit, match="missing arch.json"):
        cli.fetch_export(part, out)                                             # a local one the same
    assert _snapshot(out) == before
    _s3(monkeypatch, cli, None)
    with pytest.raises(Exception, match="non-zero"):
        cli.fetch_export("s3://b/p", out)
    kept = _snapshot(out)
    assert kept.pop(os.path.join(".fetch", "arch.json")) and kept == before     # resumed by the next fetch
    _s3(monkeypatch, cli, new)
    assert cli.fetch_export("s3://b/p", out) == out
    assert _snapshot(out).keys() == _snapshot(new).keys() and os.path.join("experts", "L0.E1.safetensors") in _snapshot(out)
    fresh = str(tmp_path / "fresh")
    assert _snapshot(cli.fetch_export("s3://b/p/", fresh)).keys() == _snapshot(new).keys()


def test_torch_save_files_left_next_to_their_twins_are_ignored(tmp_path, monkeypatch):
    """A model an earlier release migrated keeps its old files: they are never read."""
    from brahma.hfengine import RealSpec
    d, marker = _model(tmp_path, pt=("dense", "L0.E0"))

    def no_load(*a, **k):
        raise AssertionError("torch.load was called")
    monkeypatch.setattr(torch, "load", no_load)
    assert RealSpec(d).layers == 1 and W.read_dense(d)["rope_scale"] == 1.0 and not marker.exists()


def test_signing_and_the_unlisted_check_cover_the_same_files(tmp_path):
    d, _ = _model(tmp_path)
    os.makedirs(os.path.join(d, "tokenizer", "sub"))
    for n in ("tokenizer/tokenizer.json", "tokenizer/sub/vocab.txt", "generation_config.json", "README.md"):
        open(os.path.join(d, n), "w").close()
    body = verify.sign_release(d, identity.load_or_create(str(tmp_path / "k")))["body"]
    covered = {W.DENSE_FILE, "arch.json", "tokenizer/tokenizer.json", "tokenizer/sub/vocab.txt"}
    assert set(body["files"]) == covered | {"generation_config.json"}
    assert verify.Release.unlisted(SimpleNamespace(files={}), d) == sorted(covered)


def test_a_safetensors_model_needs_no_manifest_format(tmp_path):
    d, _ = _model(tmp_path, fmt=1)                       # scripts once stamped 1 on safetensors
    assert W.read_dense(d)["rope_scale"] == 1.0


def test_nothing_in_brahma_unpickles_a_file():
    """No torch.load, pickle or numpy allow_pickle=True anywhere in the package."""
    import ast
    import pathlib
    import brahma
    bad = []
    for path in pathlib.Path(brahma.__file__).parent.rglob("*.py"):
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Attribute) and n.attr == "load" and getattr(n.value, "id", "") in ("torch", "joblib", "dill"):
                bad.append((path.name, n.lineno))
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
                bad += [(path.name, n.lineno) for m in mods if m.split(".")[0] in ("pickle", "dill", "joblib", "shelve")]
            if isinstance(n, ast.keyword) and n.arg == "allow_pickle" and getattr(n.value, "value", None) is not False:
                bad.append((path.name, n.value.lineno))
    assert bad == []


def _sign_files(d, ident, files):
    body = {"model": "tiny", "algo": verify.ALGO, "experts": {"L0.E0": verify.expert_digest(_w())}, "files": files,
            "signer": ident.key, "created": 1.0}
    rel = {"body": body, "sig": ident.sign(verify.RELEASE_CONTEXT + verify.canonical(body))}
    with open(os.path.join(d, verify.RELEASE_FILE), "w") as f:
        json.dump(rel, f)


@pytest.mark.parametrize("case", ["dense.pt only", "both", "both, dense.safetensors swapped"])
async def test_a_release_that_lists_dense_pt_needs_a_matching_dense_safetensors(tmp_path, monkeypatch, case):
    from brahma import _native, cli, hfengine
    d, _ = _model(tmp_path)
    ident = identity.load_or_create(str(tmp_path / "key"))
    files = {"dense.pt": "sha256:" + "0" * 64, "arch.json": verify.file_digest(os.path.join(d, "arch.json"))}
    if case != "dense.pt only":                                                  # the dense.pt itself is not there
        files[W.DENSE_FILE] = verify.file_digest(os.path.join(d, W.DENSE_FILE))
    _sign_files(d, ident, files)
    if case.endswith("swapped"):
        W.write_dense(os.path.join(d, W.DENSE_FILE), {"embed": torch.ones(4, 4).half(), "rope_scale": 1.0})
    ok = case == "both"
    rel = verify.load_release(d, {ident.key})
    assert rel.check_file(d, W.DENSE_FILE) is ok and "dense.pt" in rel.body["files"]
    eng = hfengine.HFEngine.__new__(hfengine.HFEngine)
    eng._lock, eng.loaded, eng.tok, eng.spec = asyncio.Lock(), False, None, SimpleNamespace(source_dir=d)

    async def dense_ok(src):
        return rel.check_file(src, W.DENSE_FILE)
    eng.node = SimpleNamespace(release=rel, _dense_ok=dense_ok, cfg=SimpleNamespace(emulate=True, inline_compute="off"))
    loaded = []

    async def opened(self):                              # the front would open the folder here
        loaded.append(self.spec.source_dir)
    monkeypatch.setattr(hfengine.HFEngine, "_open_in_front", opened)
    monkeypatch.setattr(_native, "Tokenizer", lambda p: object())
    if ok:
        await eng.load()
        assert loaded == [d]
    else:
        with pytest.raises(verify.IntegrityError, match="dense.safetensors"):
            await eng.load()
        assert loaded == []
    monkeypatch.setattr(cli, "CONFIG", str(tmp_path / "none.json"))
    try:
        cli.main(["release", "verify", d])
        code = 0
    except SystemExit as e:
        code = e.code
    assert code == (0 if ok else 1)


def test_a_release_whose_file_list_is_not_a_map_is_malformed(tmp_path):
    d, _ = _model(tmp_path)
    _sign_files(d, identity.load_or_create(str(tmp_path / "key")), ["dense.pt"])
    with pytest.raises(verify.IntegrityError, match="malformed"):
        verify.load_release(d)


def test_the_real_models_guard_sees_a_change(tmp_path):
    """conftest.real_models_untouched compares models_snapshot before and after the run; it must see
    a file written into a model directory."""
    from conftest import models_snapshot
    root = tmp_path / "models"
    root.mkdir()
    d, _ = _model(root)
    before = models_snapshot(str(root))
    assert before and models_snapshot(str(root)) == before
    time.sleep(0.01)
    W.write_expert(W.expert_path(os.path.join(d, "experts"), "L0.E1"), _w("L0.E1"))
    assert models_snapshot(str(root)) != before


def test_a_deeply_nested_header_is_a_weights_error_not_a_recursion_error():
    """json.loads of 3,000 '[' fits in either header cap and raises RecursionError, which callers
    that catch WeightsError (a peer's FetchExpert bytes, verify) would miss."""
    nested = struct.pack("<Q", 3000) + b"[" * 3000
    with pytest.raises(W.WeightsError):
        W.decode(nested)
