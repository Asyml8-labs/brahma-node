# SPDX-License-Identifier: AGPL-3.0-only
"""Golden vectors for attach-protocol ports: `python -m brahma.devices.fixtures [outdir]`.

Writes devices/fixtures/v1/: encodings.json (wire encoders, byte-exact), kernel.json + kernel.raw
(one expert and its FP32 reference outputs), crypto.json (keys, proofs, sealed frames) and
frames.json (one protobuf of every message). Deterministic: rerunning gives identical files.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys

import numpy as np
import torch
from google.protobuf.json_format import MessageToDict

from .. import quant
from ..generated import attach_pb2 as apb
from ..kernels import ExpertKernel
from . import wire

OUT = pathlib.Path(__file__).resolve().parents[2] / "devices" / "fixtures" / "v1"
ENCODINGS = {"FP32": quant.FP32, "FP16": quant.FP16, "INT8": quant.INT8, "INT4": quant.INT4}


def _f32hex(a) -> str:
    return np.asarray(a, dtype="<f4").tobytes().hex()


def _enc_case(name: str, x: np.ndarray, shape: list[int]) -> dict:
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(*shape)
    out = {"name": name, "shape": shape, "input_f32": _f32hex(x), "encodings": {}}
    for n, e in ENCODINGS.items():
        b = quant.encode(t, e, int4_v1=True)
        out["encodings"][n] = {"bytes": b.hex(), "decoded_f32": _f32hex(quant.decode(b, e, tuple(shape)).numpy())}
    return out


def encodings() -> dict:
    rng = np.random.default_rng(1)
    cases = [
        _enc_case("one-two-three", np.array([1, 2, 3], np.float32), [3]),
        _enc_case("nibble-order", np.array([7, -7, 3.5, 2.5, 1] + [0] * 59, np.float32), [64]),
        _enc_case("zeros", np.zeros(64, np.float32), [64]),
        _enc_case("tiny-scale", np.array([1e-9, -2e-9] + [0] * 62, np.float32), [64]),
        _enc_case("ties", np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 7.0] + [0] * 57, np.float32), [64]),
        _enc_case("padded-100", rng.standard_normal(100).astype(np.float32), [100]),
        _enc_case("rows-3x256", rng.standard_normal((3, 256)).astype(np.float32).ravel(), [3, 256]),
        _enc_case("wide-range", (rng.standard_normal(128) * np.logspace(-3, 3, 128)).astype(np.float32), [2, 64]),
    ]
    return {"group": quant.GROUP, "cases": cases}


def kernel(outdir: pathlib.Path) -> dict:
    h, f, rows = 256, 192, 3
    g = torch.Generator().manual_seed(7)
    w = {"gate": (torch.randn(f, h, generator=g) * 0.06).half(), "up": (torch.randn(f, h, generator=g) * 0.06).half(),
         "down": (torch.randn(h, f, generator=g) * 0.06).half()}
    payload, hh, ff = wire.raw_expert(w)
    (outdir / "kernel.raw").write_bytes(payload)
    x = torch.randn(rows, h, generator=g)
    k = ExpertKernel({n: v.float() for n, v in w.items()}, torch.float32)
    k.nat = False                   # golden bytes: the torch kernel, whether or not brahma._native is built
    calls = {}
    for n, e in ENCODINGS.items():
        req = quant.encode(x, e, int4_v1=True)
        xin = quant.decode(req, e, (rows, h))
        y = k(xin)
        calls[n] = {"request": req.hex(), "reference_f32": _f32hex(y.numpy()),
                    "response": quant.encode(y, e, int4_v1=True).hex()}
    return {"expert_id": "L3.E7", "hidden": hh, "ffn": ff, "rows": rows, "raw_file": "kernel.raw",
            "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "input_f32": _f32hex(x.numpy()),
            "calls": calls,
            "tolerance": {"fp32_kernel": {"atol": 1e-5, "rtol": 1e-4},
                          "fp16_output": "max|d| < 2e-3*max|ref| + 1e-3 (decoded)",
                          "rel_l2_decoded": {"FP32": 5e-3, "FP16": 5e-3, "INT8": 1.2e-2, "INT4": 0.05},
                          "rel_l2_against": "reference_f32 encoded then decoded in the same encoding"}}


def crypto() -> dict:
    mesh, did, node = "fixture-mesh-key", "d-0123456789ab", 3
    key = wire.device_key(mesh, did)
    dn, pn = bytes(range(32)), bytes(range(32, 64))
    k_d2p, k_p2d = wire.session_keys(key, dn, pn)
    frames = []
    s_d, s_p = wire.Sealer(k_d2p, wire.D2P), wire.Sealer(k_p2d, wire.P2D)
    samples = [("d2p", apb.Frame(capabilities=apb.Capabilities(memory_budget_bytes=1 << 30, cores=4,
                                                               encodings=[0, 1, 2, 3], device_model="fixture", charging=True))),
               ("p2d", apb.Frame(heartbeat=apb.Heartbeat(time_ms=1234))),
               ("p2d", apb.Frame(release=apb.Release(expert_ids=["L0.E1"]))),
               ("d2p", apb.Frame(goodbye=apb.Goodbye(reason="bye")))]
    for d, fr in samples:
        msg = (s_d if d == "d2p" else s_p).seal(fr)
        frames.append({"direction": d, "seq": struct.unpack("<Q", msg[:8])[0],
                       "frame": fr.SerializeToString().hex(), "wire": msg.hex()})
    hello = apb.Frame(hello=apb.Hello(version=1, device_id=did, device_nonce=dn, platform="fixture", app_version="0"))
    link = wire.Link("192.168.1.10", 47180, did, key, node, "Fixture tablet")
    return {"mesh_key": mesh, "device_id": did, "parent_node_id": node, "device_key": key.hex(),
            "device_nonce": dn.hex(), "parent_nonce": pn.hex(),
            "parent_proof": wire.parent_proof(key, did, dn, pn, node).hex(),
            "device_proof": wire.device_proof(key, did, dn, pn, node).hex(),
            "k_d2p": k_d2p.hex(), "k_p2d": k_p2d.hex(), "clear_hello_wire": wire.clear(hello).hex(),
            "sealed": frames, "link": link.url(), "ws_url": link.ws_url()}


def frames() -> dict:
    t = apb.Tensor(data=bytes([1, 2, 3, 4]), encoding=apb.FP16, shape=[1, 2])
    ex = {
        "hello": apb.Frame(hello=apb.Hello(version=1, device_id="d-1", device_nonce=b"\x01" * 32, platform="android", app_version="1.0")),
        "challenge": apb.Frame(challenge=apb.Challenge(parent_nonce=b"\x02" * 32, parent_proof=b"\x03" * 32, parent_node_id=300)),
        "proof": apb.Frame(proof=apb.Proof(device_proof=b"\x04" * 32)),
        "capabilities": apb.Frame(capabilities=apb.Capabilities(memory_budget_bytes=5_000_000_000, cores=8, encodings=[0, 1, 2, 3],
                                                                device_model="SM-X930", charging=True, thermal=1, max_inflight=4)),
        "assign": apb.Frame(assign=apb.Assign(experts=[apb.ExpertSpec(expert_id="L3.E7", hidden=1024, ffn=512, size=3145728, sha256=b"\x05" * 32)])),
        "weight_chunk": apb.Frame(weight_chunk=apb.WeightChunk(expert_id="L3.E7", offset=1048576, data=b"\x00\x3c" * 4, last=True)),
        "loaded": apb.Frame(loaded=apb.Loaded(expert_id="L3.E7", ok=False, error="sha256 mismatch")),
        "release": apb.Frame(release=apb.Release(expert_ids=["L3.E7", "L4.E0"])),
        "call": apb.Frame(call=apb.Call(call_id=2**40 + 5, items=[apb.Item(expert_id="L3.E7", tensor=t)])),
        "result": apb.Frame(result=apb.Result(call_id=2**40 + 5, compute_ms=1.5, items=[
            apb.ItemResult(expert_id="L3.E7", status=apb.OK, output=t), apb.ItemResult(expert_id="L9.E9", status=apb.NOT_HOSTED)])),
        "heartbeat": apb.Frame(heartbeat=apb.Heartbeat(time_ms=1_700_000_000_000, charging=False, thermal=2)),
        "goodbye": apb.Frame(goodbye=apb.Goodbye(reason="app left the screen")),
        "error": apb.Frame(error=apb.Error(message="revoked")),
    }
    return {"frames": [{"name": n, "fields": MessageToDict(f, preserving_proto_field_name=True),
                        "hex": f.SerializeToString().hex()} for n, f in ex.items()]}


def write(outdir: pathlib.Path = OUT) -> pathlib.Path:
    outdir.mkdir(parents=True, exist_ok=True)
    docs = {"encodings.json": encodings(), "kernel.json": kernel(outdir), "crypto.json": crypto(), "frames.json": frames()}
    for name, d in docs.items():
        (outdir / name).write_text(json.dumps(d, indent=1, sort_keys=True) + "\n", newline="\n")
    return outdir


if __name__ == "__main__":
    print(write(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else OUT))
