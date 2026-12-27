# SPDX-License-Identifier: AGPL-3.0-only
"""Attach protocol v1 (docs/attach-protocol.md): fixtures are current, crypto and framing hold."""
import hashlib
import json
import pathlib

import numpy as np
import pytest
import torch

from brahma import quant
from brahma.kernels import ExpertKernel
from brahma.devices import fixtures, wire
from brahma.generated import attach_pb2 as apb

FIX = pathlib.Path(__file__).resolve().parents[1] / "devices" / "fixtures" / "v1"


def _f32(hexstr):
    return np.frombuffer(bytes.fromhex(hexstr), "<f4")


def test_fixtures_are_current(tmp_path):
    fixtures.write(tmp_path)
    for name in ("encodings.json", "crypto.json", "frames.json"):
        assert (tmp_path / name).read_bytes() == (FIX / name).read_bytes(), f"{name} is stale: rerun the fixtures"
    # kernel.raw and kernel.json start from torch.randn, whose draws differ between CPUs (ARM and x86
    # vectorize it differently), and hold float kernel output, whose last bits depend on the BLAS.
    # So check the committed pair against today's code rather than regenerating it byte for byte.
    k = json.loads((FIX / "kernel.json").read_text())
    payload = (FIX / "kernel.raw").read_bytes()
    assert k["size"] == len(payload) and k["sha256"] == hashlib.sha256(payload).hexdigest()
    w = {n: torch.from_numpy(v.astype(np.float32)) for n, v in wire.parse_raw(payload, k["hidden"], k["ffn"]).items()}
    shape = (k["rows"], k["hidden"])
    x = torch.from_numpy(_f32(k["input_f32"]).copy()).view(*shape)
    kern = ExpertKernel(w, torch.float32)
    kern.nat = False
    tol = k["tolerance"]
    for n, e in fixtures.ENCODINGS.items():
        c = k["calls"][n]
        req = quant.encode(x, e, int4_v1=True)
        assert req.hex() == c["request"], f"kernel.json {n} request is stale: rerun the fixtures"
        y = kern(quant.decode(req, e, shape))
        assert np.allclose(y.numpy().ravel(), _f32(c["reference_f32"]), **tol["fp32_kernel"]), n
        got = quant.decode(quant.encode(y, e, int4_v1=True), e, shape).float()
        want = quant.decode(bytes.fromhex(c["response"]), e, shape).float()
        assert float((got - want).norm() / want.norm()) < tol["rel_l2_decoded"][n], n
    fresh = json.loads((tmp_path / "kernel.json").read_text())
    assert {kk: v for kk, v in fresh.items() if kk not in ("calls", "sha256", "input_f32")} == \
        {kk: v for kk, v in k.items() if kk not in ("calls", "sha256", "input_f32")}, "kernel.json is stale"
    assert fresh["calls"].keys() == k["calls"].keys()


def test_known_golden_bytes():
    cases = {c["name"]: c for c in json.loads((FIX / "encodings.json").read_text())["cases"]}
    assert cases["one-two-three"]["encodings"]["INT4"]["bytes"] == "db36da8f" + "88" * 30
    assert cases["one-two-three"]["encodings"]["INT8"]["bytes"] == "0c262a557f" + "00" * 61
    assert cases["zeros"]["encodings"]["INT4"]["bytes"] == "0000" + "88" * 32
    assert cases["tiny-scale"]["encodings"]["INT4"]["bytes"] == "0000" + "88" * 32


def test_zero_scale_group_is_defined():
    with np.errstate(invalid="raise"):          # no NaN-to-int casts left in the encoder
        for e in (quant.INT8, quant.INT4):
            b = quant.encode(torch.tensor([1e-9, -1e-9] + [0.0] * 62), e)
            assert quant.decode(b, e, (64,)).abs().max() == 0


def test_handshake_and_sealing():
    c = json.loads((FIX / "crypto.json").read_text())
    key = wire.device_key(c["mesh_key"], c["device_id"])
    assert key.hex() == c["device_key"]
    dn, pn = bytes.fromhex(c["device_nonce"]), bytes.fromhex(c["parent_nonce"])
    pp = wire.parent_proof(key, c["device_id"], dn, pn, c["parent_node_id"])
    dp = wire.device_proof(key, c["device_id"], dn, pn, c["parent_node_id"])
    assert pp != dp and pp.hex() == c["parent_proof"] and dp.hex() == c["device_proof"]
    k_d2p, k_p2d = wire.session_keys(key, dn, pn)
    o_d, o_p = wire.Opener(k_d2p, wire.D2P), wire.Opener(k_p2d, wire.P2D)
    for f in c["sealed"]:
        frame = (o_d if f["direction"] == "d2p" else o_p).open(bytes.fromhex(f["wire"]))
        assert frame.SerializeToString().hex() == f["frame"]


def test_opener_rejects_replay_reorder_tamper_and_wrong_direction():
    k_d2p, k_p2d = wire.session_keys(b"k" * 32, b"a" * 32, b"b" * 32)
    s = wire.Sealer(k_d2p, wire.D2P)
    m1, m2, m3 = (s.seal(apb.Frame(heartbeat=apb.Heartbeat(time_ms=i))) for i in range(3))
    o = wire.Opener(k_d2p, wire.D2P)
    with pytest.raises(wire.ProtocolError):
        o.open(m2)                                       # skipped m1
    o.open(m1)
    with pytest.raises(wire.ProtocolError):
        o.open(m1)                                       # replay
    bad = bytearray(m2)
    bad[-1] ^= 1
    with pytest.raises(wire.ProtocolError):
        o.open(bytes(bad))                               # tampered tag
    o.open(m2)
    with pytest.raises(wire.ProtocolError):
        wire.Opener(k_p2d, wire.P2D).open(m1)            # reflected into the other direction
    with pytest.raises(wire.ProtocolError):
        wire.clear(apb.Frame(call=apb.Call(call_id=1)))  # session frames are never sent in the clear
    with pytest.raises(wire.ProtocolError):
        wire.open_clear(m3)


def test_link_round_trip():
    c = json.loads((FIX / "crypto.json").read_text())
    link = wire.parse_link(c["link"])
    assert (link.device_id, link.key.hex(), link.node_id, link.port) == (c["device_id"], c["device_key"], 3, 47180)
    assert link.name == "Fixture tablet" and wire.parse_link(link.url()) == link
    assert link.ws_url() == c["ws_url"]
    with pytest.raises(ValueError):
        wire.parse_link("https://example.com/?id=x&key=y")


def test_raw_weights_and_frames():
    k = json.loads((FIX / "kernel.json").read_text())
    payload = (FIX / "kernel.raw").read_bytes()
    w = wire.parse_raw(payload, k["hidden"], k["ffn"])
    assert w["gate"].shape == (k["ffn"], k["hidden"]) and w["down"].shape == (k["hidden"], k["ffn"])
    again, h, f = wire.raw_expert({n: torch.from_numpy(v.astype(np.float16)) for n, v in w.items()})
    assert again == payload and (h, f) == (k["hidden"], k["ffn"])
    assert wire.spec_for("L3.E7", payload, h, f).sha256.hex() == k["sha256"]
    for fr in json.loads((FIX / "frames.json").read_text())["frames"]:
        m = apb.Frame()
        m.ParseFromString(bytes.fromhex(fr["hex"]))
        assert m.WhichOneof("kind") == fr["name"] and m.SerializeToString().hex() == fr["hex"]
