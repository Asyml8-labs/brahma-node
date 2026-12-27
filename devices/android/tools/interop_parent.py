# SPDX-License-Identifier: AGPL-3.0-only
"""Throwaway parent for interop checks of the Kotlin device code (the CLI or the app).

NOT the real parent (that is `brahma node --devices-port`); this follows docs/attach-protocol.md
with the repo's own Python pieces (brahma.devices.wire, attach_pb2, quant, ExpertKernel,
verify.compare), so a pass means the Kotlin port interoperates with the Python implementation.

    python devices/android/tools/interop_parent.py --port 48731 --link-file /tmp/bd-an/link
    devices/android/cli/build/install/cli/bin/cli --link-file /tmp/bd-an/link

Serves one session: handshake, two experts (the fixture expert and a Granite-sized one, sent in
1 MiB chunks), calls in all four encodings checked with brahma.verify.compare, NOT_HOSTED, a
Release, a latency run, then Goodbye. Prints one JSON summary line and exits 0 on success.
"""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import pathlib
import secrets
import statistics
import sys
import time

import torch
import websockets

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from brahma import quant, verify  # noqa: E402
from brahma.devices import wire  # noqa: E402
from brahma.generated import attach_pb2 as apb  # noqa: E402
from brahma.kernels import ExpertKernel  # noqa: E402

FIX = ROOT / "devices" / "fixtures" / "v1"
ENC = {"FP32": quant.FP32, "FP16": quant.FP16, "INT8": quant.INT8, "INT4": quant.INT4}


def fp16(x: torch.Tensor) -> apb.Tensor:
    return apb.Tensor(data=quant.encode(x, quant.FP16), encoding=quant.FP16, shape=list(x.shape))


def granite_expert(seed: int = 11, h: int = 1024, f: int = 512):
    g = torch.Generator().manual_seed(seed)
    w = {"gate": (torch.randn(f, h, generator=g) * 0.03).half(), "up": (torch.randn(f, h, generator=g) * 0.03).half(),
         "down": (torch.randn(h, f, generator=g) * 0.03).half()}
    payload, hh, ff = wire.raw_expert(w)
    return payload, hh, ff, w


def fixture_expert():
    k = json.loads((FIX / "kernel.json").read_text())
    payload = (FIX / "kernel.raw").read_bytes()
    a = wire.parse_raw(payload, k["hidden"], k["ffn"])
    w = {n: torch.from_numpy(a[n].copy()) for n in ("gate", "up", "down")}
    return payload, k["hidden"], k["ffn"], w


async def run(args) -> dict:
    did = "d-" + secrets.token_hex(6)
    mesh = "interop-" + secrets.token_hex(8)
    key = wire.device_key(mesh, did)
    link = wire.Link("127.0.0.1", args.port, did, key, 7, "Interop parent")
    p = pathlib.Path(args.link_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.write(fd, link.url().encode())
    os.close(fd)
    done: asyncio.Future = asyncio.get_running_loop().create_future()
    summary: dict = {"ok": False}

    async def session(ws):
        if done.done():
            await ws.close(); return
        try:
            summary.update(await serve(ws, did, key))
            summary["ok"] = True
        except Exception as e:  # report, then stop
            summary["error"] = f"{type(e).__name__}: {e}"
        finally:
            if not done.done():
                done.set_result(None)

    async with websockets.serve(session, "127.0.0.1", args.port, max_size=wire.MAX_MESSAGE):
        print(f"interop parent on 127.0.0.1:{args.port}, link in {p}", file=sys.stderr, flush=True)
        await asyncio.wait_for(done, args.timeout)
    return summary


async def serve(ws, did: str, key: bytes) -> dict:
    assert ws.request.path == wire.PATH, ws.request.path
    hello = wire.open_clear(await ws.recv()).hello
    assert hello.version == 1 and hello.device_id == did and len(hello.device_nonce) == 32
    pn = secrets.token_bytes(32)
    node = 7
    await ws.send(wire.clear(apb.Frame(challenge=apb.Challenge(
        parent_nonce=pn, parent_proof=wire.parent_proof(key, did, hello.device_nonce, pn, node), parent_node_id=node))))
    proof = wire.open_clear(await ws.recv()).proof
    if not hmac.compare_digest(proof.device_proof, wire.device_proof(key, did, hello.device_nonce, pn, node)):
        raise RuntimeError("device proof does not verify")
    k_d2p, k_p2d = wire.session_keys(key, hello.device_nonce, pn)
    seal, opener = wire.Sealer(k_p2d, wire.P2D), wire.Opener(k_d2p, wire.D2P)
    inbox: asyncio.Queue = asyncio.Queue()
    heartbeats = 0

    async def reader():
        nonlocal heartbeats
        async for msg in ws:
            f = opener.open(msg)
            if f.WhichOneof("kind") == "heartbeat":
                heartbeats += 1
                continue
            await inbox.put(f)

    async def beat():
        while True:
            await asyncio.sleep(wire.HEARTBEAT_S)
            await ws.send(seal.seal(apb.Frame(heartbeat=apb.Heartbeat(time_ms=int(time.time() * 1000)))))

    rt = asyncio.create_task(reader())
    bt = asyncio.create_task(beat())

    async def nxt(kind: str, timeout: float = 30.0):
        f = await asyncio.wait_for(inbox.get(), timeout)
        if f.WhichOneof("kind") != kind:
            raise RuntimeError(f"expected {kind}, got {f.WhichOneof('kind')}: {f}")
        return getattr(f, kind)

    async def send(**kw):
        await ws.send(seal.seal(apb.Frame(**kw)))

    caps = await nxt("capabilities")
    assert sorted(caps.encodings) == [0, 1, 2, 3], caps
    out = {"platform": hello.platform, "device_model": caps.device_model, "budget_mb": caps.memory_budget_bytes >> 20,
           "cores": caps.cores, "max_inflight": caps.max_inflight}

    experts = {"L3.E7": fixture_expert(), "L5.E2": granite_expert()}
    t0 = time.perf_counter()
    for eid, (payload, h, f, _) in experts.items():
        await send(assign=apb.Assign(experts=[wire.spec_for(eid, payload, h, f)]))
        for off in range(0, len(payload), wire.CHUNK):
            piece = payload[off:off + wire.CHUNK]
            await send(weight_chunk=apb.WeightChunk(expert_id=eid, offset=off, data=piece, last=off + len(piece) == len(payload)))
    for _ in experts:
        ld = await nxt("loaded")
        assert ld.ok, ld
    out["load_s"] = round(time.perf_counter() - t0, 3)

    # Correctness: every encoding, two experts, several row counts, checked as the verifier does.
    kernels = {eid: ExpertKernel({n: v.float() for n, v in w.items()}, torch.float32) for eid, (_, _, _, w) in experts.items()}
    g = torch.Generator().manual_seed(3)
    worst = {}
    call_id = 1 << 40
    for name, enc in ENC.items():
        for eid, (_, h, _, _) in experts.items():
            for rows in (1, 3, 9):
                x = torch.randn(rows, h, generator=g)
                req = quant.encode(x, enc)
                call_id += 1
                await send(call=apb.Call(call_id=call_id, items=[
                    apb.Item(expert_id=eid, tensor=apb.Tensor(data=req, encoding=enc, shape=[rows, h])),
                    apb.Item(expert_id="L99.E0", tensor=apb.Tensor(data=req, encoding=enc, shape=[rows, h]))]))
                r = await nxt("result")
                assert r.call_id == call_id and len(r.items) == 2
                assert r.items[0].status == apb.OK and r.items[1].status == apb.NOT_HOSTED, r
                expected = kernels[eid](quant.decode(req, enc, (rows, h)))
                err = verify.answer_error(expected, r.items[0].output, enc)
                worst[name] = max(worst.get(name, 0.0), err)
                if err > verify.TOLERANCE[enc]:
                    raise RuntimeError(f"{name} {eid} rows={rows}: rel L2 {err} over {verify.TOLERANCE[enc]}")
    out["worst_rel_l2"] = {k: float(f"{v:.3g}") for k, v in worst.items()}

    # Latency: one FP16 row on the Granite-sized expert, round trip over the local WebSocket.
    h = experts["L5.E2"][1]
    lat = []
    device_ms = []
    for i in range(300):
        x = torch.randn(1, h, generator=g)
        call_id += 1
        t = time.perf_counter()
        await send(call=apb.Call(call_id=call_id, items=[apb.Item(expert_id="L5.E2", tensor=fp16(x))]))
        r = await nxt("result")
        lat.append((time.perf_counter() - t) * 1e3)
        device_ms.append(r.compute_ms)
    lat = lat[50:]
    device_ms = device_ms[50:]
    out["granite_fp16_1row_roundtrip_ms"] = {"p50": round(statistics.median(lat), 3), "p90": round(sorted(lat)[int(0.9 * len(lat))], 3)}
    out["granite_fp16_1row_device_compute_ms_p50"] = round(statistics.median(device_ms), 3)

    # Release: the next call is NOT_HOSTED.
    await send(release=apb.Release(expert_ids=["L5.E2"]))
    call_id += 1
    await send(call=apb.Call(call_id=call_id, items=[apb.Item(expert_id="L5.E2", tensor=fp16(torch.zeros(1, h)))]))
    assert (await nxt("result")).items[0].status == apb.NOT_HOSTED

    # Idle for a few seconds: the device must keep the session alive with heartbeats.
    await asyncio.sleep(4.5)
    out["device_heartbeats"] = heartbeats
    assert heartbeats >= 1, "no heartbeat from an idle device"

    await send(goodbye=apb.Goodbye(reason="interop done"))
    bt.cancel()
    await ws.close()
    rt.cancel()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=48731)
    ap.add_argument("--link-file", required=True)
    ap.add_argument("--timeout", type=float, default=180)
    s = asyncio.run(run(ap.parse_args()))
    print(json.dumps(s, sort_keys=True))
    sys.exit(0 if s.get("ok") else 1)


if __name__ == "__main__":
    main()
