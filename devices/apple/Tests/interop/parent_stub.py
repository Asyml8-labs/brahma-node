# SPDX-License-Identifier: AGPL-3.0-only
"""Interop check: the Swift `brahma-device` CLI against a parent stub built on the Python reference
(brahma/devices/wire.py, brahma/quant.py). It is not the real parent (that is built elsewhere); it
checks that the two implementations agree on the wire: handshake, keys, sealing, weights, calls.

    cd devices/apple && swift build -c release
    <venv>/bin/python Tests/interop/parent_stub.py .build/release/brahma-device

Listens on 127.0.0.1 on a port in 48100-48999, with its own random mesh key. Exits 0 on success.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import pathlib
import random
import signal
import sys
import time

import numpy as np
import torch
import websockets

ROOT = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from brahma import quant  # noqa: E402
from brahma.devices import wire  # noqa: E402
from brahma.generated import attach_pb2 as apb  # noqa: E402

FIX = ROOT / "devices" / "fixtures" / "v1"
ENC = {"FP32": quant.FP32, "FP16": quant.FP16, "INT8": quant.INT8, "INT4": quant.INT4}
BOUND = {"FP32": 5e-3, "FP16": 5e-3, "INT8": 1.2e-2, "INT4": 0.05}


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


async def run(binary: str) -> int:
    mesh = os.urandom(24).hex()
    did, node = "d-" + os.urandom(6).hex(), 7
    key = wire.device_key(mesh, did)
    k = json.loads((FIX / "kernel.json").read_text())
    raw = (FIX / "kernel.raw").read_bytes()
    done: asyncio.Future = asyncio.get_running_loop().create_future()
    report: dict = {}

    async def handler(ws):
        try:
            hello = wire.open_clear(await ws.recv()).hello
            assert hello.version == 1 and hello.device_id == did and len(hello.device_nonce) == 32, hello
            pn = os.urandom(32)
            await ws.send(wire.clear(apb.Frame(challenge=apb.Challenge(
                parent_nonce=pn, parent_proof=wire.parent_proof(key, did, hello.device_nonce, pn, node), parent_node_id=node))))
            proof = wire.open_clear(await ws.recv()).proof
            assert hmac.compare_digest(proof.device_proof, wire.device_proof(key, did, hello.device_nonce, pn, node)), "device proof"
            k_d2p, k_p2d = wire.session_keys(key, hello.device_nonce, pn)
            seal, opener = wire.Sealer(k_p2d, wire.P2D), wire.Opener(k_d2p, wire.D2P)

            async def frame(skip_heartbeats=True):
                while True:
                    f = opener.open(await ws.recv())
                    if f.WhichOneof("kind") != "heartbeat" or not skip_heartbeats:
                        return f

            caps = (await frame()).capabilities
            assert list(caps.encodings) == [0, 1, 2, 3] and caps.memory_budget_bytes == 64 << 20, caps
            report["capabilities"] = {"budget": caps.memory_budget_bytes, "cores": caps.cores, "model": caps.device_model,
                                      "max_inflight": caps.max_inflight, "charging": caps.charging}

            spec = wire.spec_for(k["expert_id"], raw, k["hidden"], k["ffn"])
            await ws.send(seal.seal(apb.Frame(assign=apb.Assign(experts=[spec]))))
            step = 64 << 10
            for off in range(0, len(raw), step):
                await ws.send(seal.seal(apb.Frame(weight_chunk=apb.WeightChunk(
                    expert_id=spec.expert_id, offset=off, data=raw[off:off + step], last=off + step >= len(raw)))))
            loaded = (await frame()).loaded
            assert loaded.ok and loaded.expert_id == spec.expert_id, loaded

            items = [apb.Item(expert_id=spec.expert_id, tensor=apb.Tensor(data=bytes.fromhex(k["calls"][n]["request"]),
                                                                          encoding=e, shape=[k["rows"], k["hidden"]]))
                     for n, e in ENC.items()]
            items.append(apb.Item(expert_id="L9.E9", tensor=items[1].tensor))
            await ws.send(seal.seal(apb.Frame(call=apb.Call(call_id=2**40 + 5, items=items))))
            res = (await frame()).result
            assert res.call_id == 2**40 + 5 and len(res.items) == 5, res
            errs = {}
            for i, (n, e) in enumerate(ENC.items()):
                it = res.items[i]
                assert it.status == apb.OK and it.output.encoding == e and list(it.output.shape) == [k["rows"], k["hidden"]]
                y = quant.decode(it.output.data, e, (k["rows"], k["hidden"])).numpy().ravel()
                ref = np.frombuffer(bytes.fromhex(k["calls"][n]["reference_f32"]), "<f4")
                theirs = quant.decode(bytes.fromhex(k["calls"][n]["response"]), e, (k["rows"], k["hidden"])).numpy().ravel()
                errs[n] = rel_l2(y, ref)
                if n == "FP32":
                    assert np.allclose(y, ref, atol=1e-5, rtol=1e-4), "FP32 kernel"
                else:
                    assert errs[n] <= max(BOUND[n], 1.01 * rel_l2(theirs, ref)), (n, errs[n])
            assert res.items[4].status == apb.NOT_HOSTED
            report["rel_l2"] = errs
            report["compute_ms_fixture_call"] = res.compute_ms

            # A bigger batch, timed on the device (compute_ms) and end to end here.
            x = torch.randn(64, k["hidden"])
            t0 = time.perf_counter()
            await ws.send(seal.seal(apb.Frame(call=apb.Call(call_id=9, items=[
                apb.Item(expert_id=spec.expert_id, tensor=apb.Tensor(data=quant.encode(x, quant.FP16), encoding=quant.FP16, shape=[64, k["hidden"]]))]))))
            res = (await frame()).result
            report["batch64_fp16"] = {"compute_ms": res.compute_ms, "round_trip_ms": (time.perf_counter() - t0) * 1e3}
            assert res.items[0].status == apb.OK

            await ws.send(seal.seal(apb.Frame(release=apb.Release(expert_ids=[spec.expert_id]))))
            await ws.send(seal.seal(apb.Frame(call=apb.Call(call_id=10, items=items[:1]))))
            assert (await frame()).result.items[0].status == apb.NOT_HOSTED

            hb = (await frame(skip_heartbeats=False))
            while hb.WhichOneof("kind") != "heartbeat":
                hb = await frame(skip_heartbeats=False)
            report["heartbeat"] = True

            # Ctrl-C on the device: it must say Goodbye before it closes.
            proc.send_signal(signal.SIGINT)
            bye = await frame()
            assert bye.WhichOneof("kind") == "goodbye", bye
            report["goodbye"] = bye.goodbye.reason
            done.set_result(True)
        except Exception as e:  # noqa: BLE001
            if not done.done():
                done.set_exception(e)

    server = None
    for _ in range(40):
        port = random.randint(48100, 48999)
        try:
            server = await websockets.serve(handler, "127.0.0.1", port, max_size=wire.MAX_MESSAGE)
            break
        except OSError:
            continue
    assert server, "no free port"
    link = wire.Link("127.0.0.1", port, did, key, node, "interop").url()
    proc = await asyncio.create_subprocess_exec(binary, "-", "--budget-mb", "64", "--stats-every", "1",
                                                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.STDOUT)
    proc.stdin.write((link + "\n").encode())
    await proc.stdin.drain()
    proc.stdin.close()
    try:
        await asyncio.wait_for(done, 30)
        out, _ = await asyncio.wait_for(proc.communicate(), 10)
    finally:
        if proc.returncode is None:
            proc.kill()
        server.close()
    log = out.decode()
    assert proc.returncode == 0, (proc.returncode, log)
    assert "key=" not in log and wire._b64(key) not in log, "the key reached the log"
    print(log, end="")
    print(json.dumps(report, indent=1))
    print("interop OK")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run(sys.argv[1] if len(sys.argv) > 1 else str(pathlib.Path(__file__).parents[2] / ".build/release/brahma-device"))))
