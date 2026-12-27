# SPDX-License-Identifier: AGPL-3.0-only
"""The Rust data plane (native/dataplane) against the Python node, both directions.

* brahma-expertd's mesh CA is the one meshtls derives (scalar and fingerprint, several keys).
* A Python gRPC channel exactly as a node opens one (rpc.lan_channel: mesh-CA mTLS) calls
  brahma-expertd: every wire encoding, NOT_HOSTED, the answers equal Python's
  ExpertKernel within FP32 rounding, FetchExpert bytes and digest.
* A channel from another mesh, or without a client certificate, is refused.
* brahma._native.DataPlane (the Rust fan-out) calls a node that computes in Python (through its
  front's bridge) and brahma-expertd in one layer, and its rows/encodings are the bytes quant.py makes.
* The control channel (loopback TCP): a connection without the per-start secret is refused before
  any request is read.
* The supervisor (expertd.ExpertServer): sync, restart after a crash with the hosted set pushed
  again, beacon keys withdrawn while down, the node stopped after too many crashes, the child gone
  when the node's end of its stdin closes.

Needs the binary (cargo build --release in native/) and, for the fan-out tests, brahma/_native
(maturin build -m native/py/Cargo.toml); each test skips without what it needs.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import grpc
import numpy as np
import pytest
import torch
from cryptography import x509
from cryptography.hazmat.primitives import serialization

from brahma import expert_format as EF
from brahma import controlclient, expertd, meshtls, quant, rpc, weights
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.kernels import ExpertKernel
from frontkit import Front

BIN = controlclient.find_binary()
needs_bin = pytest.mark.skipif(BIN is None, reason="brahma-expertd not built (cargo build --release in native/)")
try:
    from brahma import _native
except ImportError:                                  # pragma: no cover - depends on the build
    _native = None
needs_native = pytest.mark.skipif(_native is None, reason="brahma._native not built")

KEY = "dataplane-test-mesh-key"
H, F = 64, 32


def _expert(seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {k: (torch.randn(*s, generator=g) * 0.2).half().float()
            for k, s in (("gate", (F, H)), ("up", (F, H)), ("down", (H, F)))}


def _digest(w: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(w):
        t = w[k].to(torch.float16).contiguous()
        h.update(k.encode() + b"|" + "x".join(map(str, t.shape)).encode() + b"|")
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def test_ca_vectors_match_python():
    """The scalar and fingerprint the Rust unit test pins (meshca_vectors.in) are meshtls's."""
    path = os.path.join(controlclient.REPO, "native", "dataplane", "src", "meshca_vectors.in")
    vectors = json.loads(open(path).read().replace("(", "[").replace(")", "]"))
    assert len(vectors) >= 5
    for key, scalar, fp in vectors:
        assert meshtls.ca_private_key(key).private_numbers().private_value == int(scalar, 16)
        assert meshtls.fingerprint(key) == fp


@needs_bin
def test_binary_fingerprint_is_meshtls():
    for key in ("k", "another key", "ünïcødé"):
        out = subprocess.run([BIN, "fingerprint"], env={**os.environ, "BRAHMA_CLUSTER_KEY": key},
                             capture_output=True, text=True, check=True).stdout.strip()
        assert out == meshtls.fingerprint(key)


@needs_native
def test_quant_bytes_match_numpy():
    rng = np.random.default_rng(0)
    cases = [rng.standard_normal(n).astype(np.float32) * s for n, s in ((1, 1.0), (63, 3.0), (64, 0.01),
                                                                        (130, 100.0), (1024, 1.0))]
    cases += [np.zeros(70, np.float32), np.full(64, 1e-12, np.float32),
              np.array([0.5, 1.5, 2.5, -0.5, -1.5] * 13, np.float32)]          # ties: round half to even
    for i in range(120):                                  # INT4's clip-ratio search: outliers, ties, zeros
        x = rng.standard_normal(int(rng.integers(1, 700))).astype(np.float32) * float(rng.choice([0.01, 1, 30]))
        if i % 3 == 0:
            x[rng.integers(0, len(x), 2)] *= 40
        elif i % 3 == 1:
            x = np.round(x * 4) / 4
        cases.append(x)
    for x in cases:
        t = torch.from_numpy(x)
        for enc in (quant.FP32, quant.FP16, quant.INT8, quant.INT4, quant.INT4H, quant.FP8):
            want = quant.encode(t, enc)
            got = _native.quant_encode(x.tobytes(), enc)
            mine = np.frombuffer(_native.quant_decode(got, enc, len(x)), np.float32)
            back = np.frombuffer(_native.quant_decode(want, enc, len(x)), np.float32)
            if enc == quant.INT4H:
                # numpy rotates through BLAS, whose summation order is unspecified, so the bytes may
                # differ where a rotated value sits on a rounding boundary. What must hold: Rust reads
                # Python's payload as Python does, and its own encoding is as accurate as Python's.
                py = quant.decode(want, enc, (len(x),)).numpy()
                scale = max(float(np.abs(x).max()), 1e-12)
                assert np.abs(back - py).max() <= 1e-5 * scale, len(x)
                assert np.linalg.norm(mine - x) <= 1.05 * np.linalg.norm(py - x) + 1e-6 * scale, len(x)
                continue
            assert got == want, (enc, len(x))
            assert np.array_equal(back, quant.decode(want, enc, (len(x),)).numpy()), (enc, len(x))


# -- a running brahma-expertd -----------------------------------------------------------

class Proc:
    def __init__(self, tmp, key: str | None = KEY, quic: bool = True):
        argv = [BIN, "--listen", "127.0.0.1:0", "--control", controlclient.CONTROL_ADDR, "--threads", "2"]
        if quic and key:
            argv += ["--quic", "127.0.0.1:0"]
        env = {k: v for k, v in os.environ.items() if k != "BRAHMA_CLUSTER_KEY"}
        if key:
            env["BRAHMA_CLUSTER_KEY"] = key
        self.secret = os.urandom(controlclient.SECRET_BYTES)
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.p.stdin.write(self.secret.hex().encode() + b"\n")
        self.p.stdin.flush()
        self.ready = json.loads(self.p.stdout.readline())
        self.addr = self.ready["listen"]
        self.ctl = self.ready["control"]

    def control(self) -> controlclient.Control:
        return controlclient.Control(self.ctl, self.secret)

    def stop(self):
        self.p.terminate()
        self.p.wait(10)
        self.p.stdin.close()


@pytest.fixture
def xd(tmp_path):
    p = Proc(tmp_path)
    yield p
    p.stop()


async def _host(xd: Proc, entries: list[dict]) -> dict:
    c = xd.control()
    try:
        return await c.request({"op": "set", "experts": entries})
    finally:
        c.close()


def _files(tmp, n=2):
    ws, entries = {}, []
    for i in range(n):
        eid = f"L0.E{i}"
        ws[eid] = _expert(i + 1)
        path = str(tmp / f"{eid}.safetensors")
        weights.write_expert(path, ws[eid])
        entries.append({"id": eid, "path": path, "precision": "fp32", "digest": _digest(ws[eid])})
    return ws, entries


@needs_bin
async def test_control_channel_refuses_a_connection_without_the_secret(tmp_path, xd):
    """Any local process can reach a loopback port: one that cannot answer the challenge with the
    per-start secret is refused, and nothing it sends is read (the hosted set stays as it was)."""
    _, entries = _files(tmp_path, 1)
    assert (await _host(xd, entries))["hosted"] == ["L0.E0"]
    host, port = xd.ctl.rsplit(":", 1)
    assert host == "127.0.0.1"
    # the wrong secret
    with pytest.raises(ConnectionError, match="refused"):
        await controlclient.open_control(xd.ctl, os.urandom(controlclient.SECRET_BYTES))
    # no answer at all: a request in its place is not read, and the connection is closed
    r, w = await asyncio.open_connection(host, int(port))
    assert "challenge" in json.loads(await r.readline())
    w.write(json.dumps({"op": "set", "experts": []}).encode() + b"\n")
    await w.drain()
    assert json.loads(await r.readline()) == {"ok": False, "error": "auth"}
    assert await r.read() == b""
    w.close()
    # the answer for another challenge (a replay) fails too
    r, w = await asyncio.open_connection(host, int(port))
    json.loads(await r.readline())
    w.write(json.dumps({"auth": controlclient.answer(xd.secret, b"\0" * 32)}).encode() + b"\n")
    await w.drain()
    assert json.loads(await r.readline())["ok"] is False
    w.close()
    c = xd.control()
    try:
        st = await c.request({"op": "status"})
    finally:
        c.close()
    assert st["hosted"] == 1


@needs_bin
def test_expertd_exits_when_its_stdin_closes(tmp_path):
    """The node supervises the child through its stdin: when the node's end closes (the node died,
    however it ended), the child exits, on every platform."""
    xd = Proc(tmp_path, quic=False)
    xd.p.stdin.close()
    assert xd.p.wait(10) == 0


@needs_bin
def test_expertd_needs_a_secret_on_stdin(tmp_path):
    for given in (b"", b"short\n", b"not hex at all, not hex at all, not hex\n"):
        p = subprocess.run([BIN, "--listen", "127.0.0.1:0", "--control", controlclient.CONTROL_ADDR], input=given,
                           capture_output=True, timeout=10, check=False)
        assert p.returncode == 2 and b"secret" in p.stderr, given
    p = subprocess.run([BIN, "--listen", "127.0.0.1:0", "--control", "0.0.0.0:0"],
                       input=os.urandom(32).hex().encode() + b"\n", capture_output=True, timeout=10, check=False)
    assert p.returncode == 1 and b"loopback" in p.stderr


@needs_bin
async def test_python_channel_calls_expertd(tmp_path, xd):
    ws, entries = _files(tmp_path)
    r = await _host(xd, entries)
    assert r["hosted"] == ["L0.E0", "L0.E1"] and not r["errors"]
    ch = rpc.lan_channel(xd.addr, KEY)
    stub = pb_grpc.ClusterMeshServiceStub(ch)
    try:
        x = torch.randn(3, H, generator=torch.Generator().manual_seed(9))
        for enc in (quant.FP32, quant.FP16, quant.INT8, quant.INT4, quant.INT4H, quant.FP8):
            items = [pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, enc)),
                     pb.ExpertWork(expert_id="L0.E1", tensor=quant.to_proto(x[1], enc)),
                     pb.ExpertWork(expert_id="L0.E7", tensor=quant.to_proto(x[0], enc))]
            resp = await stub.DispatchExpertBatch(pb.ExpertBatch(items=items, layer_index=0), timeout=10)
            st = [r.status for r in resp.items]
            assert st == [pb.OK, pb.OK, pb.NOT_HOSTED]
            # what computed it, as the Python node's _served_kernel reports (unset when not computed)
            assert [r.kernel for r in resp.items] == [pb.KERNEL_FP32, pb.KERNEL_FP32, pb.KERNEL_UNKNOWN]
            for r, eid, xin in zip(resp.items, ("L0.E0", "L0.E1"), (x, x[1])):
                assert r.output.encoding == enc and list(r.output.shape) == list(xin.shape)
                xq = quant.from_proto(quant.to_proto(xin, enc))               # what the host received
                want = ExpertKernel(ws[eid])(xq.view(-1, H)).view(xin.shape)
                got = quant.from_proto(r.output)
                ref = quant.from_proto(quant.to_proto(want, enc))             # rounded as the reply is
                if sys.platform == "darwin" and enc == quant.FP32:
                    # Accelerate sgemm (torch's BLAS here) and Sleef's exp: torch's bits exactly
                    assert torch.equal(got, want), eid
                tol = {quant.FP32: 1e-5, quant.FP16: 2e-3}.get(enc, 0.2)
                assert torch.allclose(got, ref, atol=tol * float(want.abs().max()), rtol=0), (enc, eid)
        # FetchExpert: the canonical file, the release digest on the last chunk
        blob, ck = b"", ""
        async for c in stub.FetchExpert(pb.ExpertRef(expert_id="L0.E1"), timeout=10):
            blob += c.data
            ck = c.checksum if c.last else ck
        assert blob == open(entries[1]["path"], "rb").read() and ck == _digest(ws["L0.E1"])
        # node ops go to the node's Python side, which this bare child has none of yet; the
        # hexastore's rows are the front's own, once the node opens it (`store`)
        for call, why in ((lambda: stub.InsertTriples(pb.TripleBatch(), timeout=5), "not open yet"),
                          (lambda: stub.Control(pb.ControlRequest(op="hibernate", json="{}"), timeout=5),
                           "starting")):
            with pytest.raises(grpc.aio.AioRpcError, match=why) as e:
                await call()
            assert e.value.code() == grpc.StatusCode.UNAVAILABLE
        # the hosting ops are the child's own (hosting.rs): before the node's settings, it says so
        r = await stub.Control(pb.ControlRequest(op="host_experts", json="{}"), timeout=5)
        assert not r.ok and "starting" in r.error
    finally:
        await ch.close()


@needs_bin
async def test_wrong_ca_or_no_client_cert_is_refused(tmp_path, xd):
    _, entries = _files(tmp_path, 1)
    await _host(xd, entries)
    x = quant.to_proto(torch.ones(H), quant.FP32)
    msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=x)])
    # another mesh's key: another CA
    ch = rpc.lan_channel(xd.addr, "a different mesh")
    with pytest.raises(grpc.aio.AioRpcError) as e:
        await pb_grpc.ClusterMeshServiceStub(ch).DispatchExpertBatch(msg, timeout=5)
    assert e.value.code() == grpc.StatusCode.UNAVAILABLE
    await ch.close()
    # the right CA, but no client certificate
    ca, _, _ = meshtls.material(KEY)
    creds = grpc.ssl_channel_credentials(root_certificates=ca)
    ch = grpc.aio.secure_channel(xd.addr, creds, options=[("grpc.ssl_target_name_override", rpc.TLS_NAME)])
    with pytest.raises(grpc.aio.AioRpcError) as e:
        await pb_grpc.ClusterMeshServiceStub(ch).DispatchExpertBatch(msg, timeout=5)
    assert e.value.code() == grpc.StatusCode.UNAVAILABLE
    await ch.close()
    # plaintext
    ch = grpc.aio.insecure_channel(xd.addr)
    with pytest.raises(grpc.aio.AioRpcError):
        await pb_grpc.ClusterMeshServiceStub(ch).DispatchExpertBatch(msg, timeout=5)
    await ch.close()
    c = xd.control()
    st = await c.request({"op": "status"})
    c.close()
    assert st["served"] == 0


class _PyHost(pb_grpc.ClusterMeshServiceServicer):
    """A Python host as the node serves one: ExpertKernel on the decoded rows, reply in the
    request's encoding."""

    def __init__(self, ws):
        self.ws, self.calls = ws, 0

    async def DispatchExpertBatch(self, req, ctx):
        self.calls += 1
        out = []
        for w in req.items:
            if w.expert_id not in self.ws:
                out.append(pb.ExpertResult(expert_id=w.expert_id, status=pb.NOT_HOSTED))
                continue
            x = quant.from_proto(w.tensor)
            y = ExpertKernel(self.ws[w.expert_id])(x.view(-1, H)).view(x.shape)
            out.append(pb.ExpertResult(expert_id=w.expert_id, status=pb.OK, output=quant.to_proto(y, w.tensor.encoding)))
        return pb.ExpertBatchResult(items=out)


async def _python_host(ws, home):
    """A node that computes in Python (hosts nothing in its front): every item crosses its bridge."""
    host = _PyHost(ws)
    front = await Front(host, str(home), cluster_key=KEY).start()
    return front, host, front.lan


@needs_bin
@needs_native
async def test_rust_fanout_calls_python_and_expertd(tmp_path, xd):
    ws, entries = _files(tmp_path)
    await _host(xd, entries)
    server, pyhost, paddr = await _python_host(ws, tmp_path / "pyhost")
    try:
        dp = _native.DataPlane(KEY)
        x = torch.randn(4, H, generator=torch.Generator().manual_seed(4))
        items = [("L0.E0", 0, 2, 1, 1, [], False), ("L0.E1", 2, 1, 1, 2, [], False), ("L0.E1", 3, 1, 1, 1, [], True)]
        router = _native.Router(0)
        hedger = _native.Hedger(router=router)
        for enc in (quant.FP32, quant.FP16):
            hosts = [(1, xd.addr, xd.ready["quic"], enc, None, None, 90 << 20, None), (2, paddr, None, enc, None, None, 24 << 20, None)]
            out, res, calls, _ = await asyncio.to_thread(dp.dispatch_layer, 0, H, x.numpy().tobytes(), items, hosts,
                                                         20.0, 0, 0, 0.0, router, hedger)
            y = torch.frombuffer(bytearray(out), dtype=torch.float32).view(4, H)
            assert [r[0] for r in res] == [0, 0, 0], calls
            assert {c[0]: c[6] for c in calls} == {1: True, 2: False}        # QUIC to expertd, HTTP/2 to Python
            assert {c[0]: (sorted(c[8]), sorted(c[9])) for c in calls} == {1: ([0, 2], [0, 2]), 2: ([1], [1])}
            assert res[0][5] is None and res[1][5] is None                 # only a kept item brings its reply
            data, got_enc = res[2][5]
            got = quant.from_proto(pb.Tensor(data=data, encoding=got_enc, shape=[1, H]))
            assert got_enc == enc and torch.equal(got, y[3:4])              # the wire reply, as decoded into out
            assert res[2][4] != pb.KERNEL_UNKNOWN                            # the kernel that computed it
            for eid, row, n, *_ in items:
                xq = quant.from_proto(quant.to_proto(x[row:row + n], enc))
                want = quant.from_proto(quant.to_proto(ExpertKernel(ws[eid])(xq), enc))
                assert torch.allclose(y[row:row + n], want, atol=2e-3 * float(want.abs().max()), rtol=0), (enc, eid)
        assert pyhost.calls == 2                       # the Python host accepted the Rust channel
        # the fan-out booked its calls where it made them: in flight while out, latency, reply times
        assert {h: router.link(h)[2] for h in (1, 2)} == {1: 2, 2: 2} and router.inflight(1) == 0
        assert hedger.batches == 4 and hedger.hedges == 0 and None not in (hedger.reply(1), hedger.reply(2))
        # federated hosts are only reached pinned: a pin that is not the host's certificate fails
        ca, _, _ = meshtls.material(KEY)
        der = x509.load_pem_x509_certificate(ca).public_bytes(serialization.Encoding.DER)
        out, res, calls, _ = await asyncio.to_thread(
            dp.dispatch_layer, 0, H, x[:1].numpy().tobytes(), [("L0.E0", 0, 1, 1, 2, [], False)],
            [(2, paddr, None, quant.FP32, der, "token", 3 << 20, None)])
        assert res[0][0] == _native.STATUS_RPC_ERROR and "pinned" in (calls[0][5] or "")
    finally:
        await server.stop()


@needs_bin
async def test_every_precision_gives_the_python_kernels_bits(tmp_path, xd):
    """FP32 (Accelerate on macOS), FP16, BF16 and INT8 (brahma-kernels) answer exactly what the
    node's own ExpertKernel computes at that precision, when the node runs the native kernels too
    (kernels.native(); on macOS FP32 stays on torch in both)."""
    from brahma import kernels
    if kernels.native() is None:
        pytest.skip("brahma._native kernels not available: the node's FP16/BF16/INT8 are torch's")
    if sys.platform != "darwin":
        pytest.skip("FP32 bit-identity is checked where expertd uses Accelerate (macOS)")
    ws, entries = {}, []
    for i in range(3):
        eid = f"L1.E{i}"
        ws[eid] = _expert(40 + i)                    # H=64, F=32: whole INT8 blocks
        path = str(tmp_path / f"{eid}.safetensors")
        weights.write_expert(path, ws[eid])
        entries.append({"id": eid, "path": path})
    ch = rpc.lan_channel(xd.addr, KEY)
    stub = pb_grpc.ClusterMeshServiceStub(ch)
    g = torch.Generator().manual_seed(5)
    try:
        for prec, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16),
                         ("int8", torch.int8)):
            r = await _host(xd, [{**e, "precision": prec} for e in entries])
            assert not r["errors"], r["errors"]
            for n in (1, 1, 4, 9):
                x = torch.randn(n, H, generator=g) * 3
                items = [pb.ExpertWork(expert_id=e, tensor=quant.to_proto(x, quant.FP32)) for e in ws]
                resp = await stub.DispatchExpertBatch(pb.ExpertBatch(items=items), timeout=10)
                for e, it in zip(ws, resp.items):
                    with torch.no_grad():
                        want = ExpertKernel(ws[e], dt)(x)
                    assert torch.equal(quant.from_proto(it.output), want), (prec, e, n)
    finally:
        await ch.close()


@needs_bin
@needs_native
async def test_relu2_experts_are_served_at_16_8_and_4_bit(tmp_path, xd):
    """Ergo's ReLU² experts at FP16, Q8_0 and Q4_K: each answer is what the node's own
    ExpertKernel computes at that format (bit for bit for the ggml formats, which run the same
    Rust kernels), stays close to FP32, and reports its precision. A Q4_K kernel file bound to the
    expert file (brahma quantize) is read instead of quantizing: the shipped file here holds other
    weights, so only a served kernel file gives its answer."""
    from brahma import kernels
    if kernels.native() is None:
        pytest.skip("brahma._native kernels not available")
    h = f = 256                                         # whole K-quant blocks
    g = torch.Generator().manual_seed(11)
    w = {"up": (torch.randn(f, h, generator=g) * 0.1).half().float(),
         "down": (torch.randn(h, f, generator=g) * 0.1).half().float(),
         "norm": 1 + 0.1 * torch.randn(h, generator=g), "eps": 1e-6}
    path = str(tmp_path / "L0.E0.safetensors")
    weights.write_expert(path, w)
    digest = weights.digest_bytes(weights.read_bytes(path))
    kfile = str(tmp_path / "shipped" / "L0.E0.q4_k.kernel")
    os.makedirs(os.path.dirname(kfile))
    other = str(tmp_path / "other.safetensors")         # different weights, same shapes and norm
    weights.write_expert(other, {**w, "up": -w["up"], "down": w["down"].flip(0)})
    k4 = ExpertKernel(weights.parse_expert(weights.read_bytes(other)), "q4_k")
    weights.write_kernel(kfile, k4.tensors(), {"dtype": "q4_k", "ffn": str(f), "src_digest": digest,
                                               "src_size": str(os.path.getsize(path))})
    x = torch.randn(3, h, generator=g)
    ch = rpc.lan_channel(xd.addr, KEY)
    stub = pb_grpc.ClusterMeshServiceStub(ch)
    parsed = weights.parse_expert(weights.read_bytes(path))
    try:
        r = await _host(xd, [{"id": "L0.E0", "path": path, "precision": "fp32", "digest": digest}])
        assert not r["errors"], r["errors"]
        item = pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP32))
        ref = quant.from_proto((await stub.DispatchExpertBatch(pb.ExpertBatch(items=[item]), timeout=10))
                               .items[0].output)
        for prec, kernel, tol, exact in (("fp16", None, 1e-3, False), ("q8_0", None, 3e-2, True),
                                         ("q4_k", None, 0.2, True), ("q4_k", kfile, 0.2, True)):
            e = {"id": "L0.E0", "path": path, "precision": prec, "digest": digest}
            r = await _host(xd, [{**e, "kernel": kernel} if kernel else e])
            assert not r["errors"], r["errors"]
            resp = await stub.DispatchExpertBatch(pb.ExpertBatch(items=[item]), timeout=10)
            got = quant.from_proto(resp.items[0].output)
            assert resp.items[0].kernel == getattr(pb, "KERNEL_" + prec.upper()), prec
            with torch.no_grad():
                own = ExpertKernel(parsed, prec)(x) if exact else None
                if kernel:                              # the shipped file's answer, not ours
                    assert torch.equal(got, k4(x)), kernel
                    assert not torch.equal(got, own)
                    continue
            err = float((got - ref).norm() / ref.norm())
            assert 0 < err < tol, (prec, err)
            if exact:
                assert torch.equal(got, own), prec
    finally:
        await ch.close()


@needs_bin
@needs_native
@pytest.mark.parametrize("relu2", [False, True])
@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("fmt,other", [("mxfp4", "q4_k"), ("q8_0", "mxfp4"), ("q4_k", "q8_0")])
async def test_stored_experts_are_served_from_their_own_blocks(tmp_path, xd, fmt, other, in_place, relu2):
    """Expert file versions 3 to 5: the server's digest is Python's, its answers are the node's own kernel's
    bit for bit (one computed by the same kernel) and reported at the stored format, and it runs them at no other precision."""
    from test_weights import _mx, _stored
    h, f = 512, 256
    _, w = _mx(h, f, relu2) if fmt == "mxfp4" else _stored(fmt, h, f, relu2)
    path = str(tmp_path / "L0.E0.safetensors")
    weights.write_expert(path, w)
    digest = weights.digest_bytes(weights.read_bytes(path))
    e = {"id": "L0.E0", "path": path, "precision": fmt, "digest": digest, "in_place": in_place}
    # fixed: about one random row in 1,500 has a value on a rounding tie, which the interleaved kernel's
    # 8-bit rounding takes the other way (one step, 0.2% of the row)
    x = torch.randn(5, h, generator=torch.Generator().manual_seed(0))
    ch = rpc.lan_channel(xd.addr, KEY)
    try:
        r = await _host(xd, [{**e, "precision": other}])
        assert f"stored at {fmt}" in r["errors"]["L0.E0"]
        r = await _host(xd, [{**e, "digest": "sha256:" + "0" * 64}])
        assert "does not match" in r["errors"]["L0.E0"]
        r = await _host(xd, [e])
        assert not r["errors"], r["errors"]
        item = pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP32))
        it = (await pb_grpc.ClusterMeshServiceStub(ch).DispatchExpertBatch(pb.ExpertBatch(items=[item]), timeout=10)).items[0]
        assert it.kernel == getattr(pb, f"KERNEL_{fmt.upper()}")
        with torch.no_grad():
            got, own = quant.from_proto(it.output), ExpertKernel(weights.read_expert(path), fmt)(x)
            if fmt == "q4_k" and in_place:              # the node's own kernel interleaves Q4_K where the CPU can
                assert float((got - own).norm() / own.norm()) < 1e-5
            else:
                assert torch.equal(got, own)
    finally:
        await ch.close()


# -- the supervisor ----------------------------------------------------------------------

class _Disc:
    def __init__(self):
        self.info = {}

    def update_info(self, **kv):
        self.info.update(kv)


class _Cfg:
    node_id, host, bind_host, port, cluster_key, emulate, insecure_lan = 1, "127.0.0.1", None, 0, KEY, False, False
    identity_home = federation_bind = None
    federation_port = 0


class _Experts:
    def __init__(self, d):
        self.d = d

    def path(self, eid):                                # an extra model's experts live in <slug>/, as in lru
        ns, _, e = eid.rpartition(":")
        d = os.path.join(self.d, ns) if ns else self.d
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{e}{EF.EXT}")


class _Node(pb_grpc.ClusterMeshServiceServicer):
    reader_store = SimpleNamespace(fetch=None)

    def __init__(self, tmp, ws):
        self.node_id, self.cfg, self.dir = 1, _Cfg(), str(tmp / "node")
        os.makedirs(self.dir, exist_ok=True)
        self.experts = _Experts(str(tmp))
        for eid, w in ws.items():
            weights.write_expert(self.experts.path(eid), w)
        self.hosted = {eid: "active" for eid in ws}
        self.kernel_dtype = torch.float32
        self.members = {1: {}}
        self.discovery = _Disc()
        self.release = None
        self.spec, self.ram_budget_mb = SimpleNamespace(arch=None), 0.0

    async def push_store(self):                     # a stand-in node keeps no hexastore
        pass

    def hosted_mb(self):
        return 0.0


async def _front(node, **kw) -> expertd.ExpertServer:
    """The node's front as run_node starts it: spawned on the node's config, then serving the node."""
    srv = expertd.ExpertServer(node.cfg, node.dir, BIN, **kw)
    await srv.spawn()
    node.expertd = srv
    await srv.serve(node)
    return srv


async def _wait(cond, timeout=10.0):
    t0 = time.monotonic()
    while not cond():
        if time.monotonic() - t0 > timeout:
            raise TimeoutError
        await asyncio.sleep(0.05)


@needs_bin
async def test_supervisor_syncs_restarts_and_falls_back(tmp_path):
    ws = {f"L3.E{i}": _expert(10 + i) for i in range(3)}
    node = _Node(tmp_path, ws)
    assert expertd.native_ok(node) is None
    files = {e: node.experts.path(e) for e in ws}
    before = {e: (os.stat(p).st_size, os.stat(p).st_mtime_ns, open(p, "rb").read()) for e, p in files.items()}
    srv = await _front(node, threads=1)
    fatal = []
    srv.on_fatal = lambda: fatal.append(1)
    try:
        assert srv.ready and node.discovery.info["xq"] > 0
        assert srv.control.addr.startswith("127.0.0.1:")
        assert srv.serving == set(ws)
        # the child maps the node's own files read-only: no copy, nothing rewritten or migrated
        assert not any(f.endswith(".safetensors") for f in os.listdir(srv.dir))
        assert {e: (os.stat(p).st_size, os.stat(p).st_mtime_ns, open(p, "rb").read()) for e, p in files.items()} == before
        # the hosted set follows the node's
        node.hosted.pop("L3.E2")
        node.hosted["L3.E1"] = "draining"
        srv.kick.set()
        await _wait(lambda: srv.serving == {"L3.E0"})
        assert not os.path.exists(os.path.join(srv.dir, "L3.E2.safetensors"))
        # a crash: withdrawn from the beacon, restarted, the hosted set pushed again
        old = srv.proc.pid
        srv.proc.kill()
        await _wait(lambda: not srv.ready)
        assert node.discovery.info["xq"] == 0
        await _wait(lambda: srv.ready and srv.proc.pid != old)
        assert srv.restarts == 1 and srv.serving == {"L3.E0"} and node.discovery.info["xq"] > 0
        st = await srv.status()
        assert st["hosted"] == 1
        # repeated crashes: the node gives up, and stops (it has no ports without its front)
        for _ in range(expertd.RESTART_LIMIT):
            if srv.gave_up:
                break
            pid = srv.proc.pid
            srv.proc.kill()
            await _wait(lambda: srv.gave_up or (srv.ready and srv.proc.pid != pid), timeout=30)
        assert srv.gave_up and not srv.ready and node.discovery.info["xq"] == 0 and fatal == [1]
    finally:
        await srv.stop()


@needs_bin
@needs_native
async def test_an_extra_models_experts_are_served_by_brahma_expertd(tmp_path):
    """An extra model's "<slug>:L.E" experts sync to the child like the primary's and answer the
    Rust fan-out, each with its own weights."""
    ws = {"L3.E0": _expert(30), "qwen3-30b:L3.E0": _expert(31)}
    node = _Node(tmp_path, ws)
    srv = await _front(node, threads=1, quic=False)
    try:
        assert srv.serving == set(ws)
        dp = _native.DataPlane(KEY)
        x = torch.randn(2, H, generator=torch.Generator().manual_seed(5))
        items = [("L3.E0", 0, 1, 1, 1, [], False), ("qwen3-30b:L3.E0", 1, 1, 1, 1, [], False)]
        hosts = [(1, f"127.0.0.1:{srv._port_of(srv.hello['listen'])}", None, quant.FP32, None, None, 90 << 20, None)]
        out, res, calls, _ = await asyncio.to_thread(dp.dispatch_layer, 3, H, x.numpy().tobytes(), items, hosts)
        assert [r[0] for r in res] == [0, 0], calls
        y = torch.frombuffer(bytearray(out), dtype=torch.float32).view(2, H)
        for eid, row, *_ in items:
            want = ExpertKernel(ws[eid])(x[row:row + 1])
            assert torch.allclose(y[row:row + 1], want, atol=2e-3 * float(want.abs().max()), rtol=0), eid
        assert not torch.allclose(y[0], y[1])
    finally:
        await srv.stop()


@needs_bin
async def test_each_models_swiglu_clamp_reaches_brahma_expertd(tmp_path):
    """A model that clamps its SwiGLU (arch.swiglu_limit, DeepSeek-V4): the node's set tells the child
    each expert's clamp, and its answers are the clamped expert's; an extra model's stay unclamped."""
    ws = {"L3.E0": _expert(40), "qwen3-30b:L3.E0": _expert(40)}
    node = _Node(tmp_path, ws)
    node.spec = SimpleNamespace(arch=SimpleNamespace(swiglu_limit=0.5))
    node.models = SimpleNamespace(specs={"qwen3-30b": SimpleNamespace(arch=SimpleNamespace(swiglu_limit=0.0))})
    srv = await _front(node, threads=1, quic=False)
    try:
        assert srv.serving == set(ws)
        assert {e: v[4] for e, v in srv.synced.items()} == {"L3.E0": 0.5, "qwen3-30b:L3.E0": 0.0}
        ch = rpc.lan_channel(f"127.0.0.1:{srv._port_of(srv.hello['listen'])}", KEY)
        x = torch.randn(3, H, generator=torch.Generator().manual_seed(6)) * 4
        items = [pb.ExpertWork(expert_id=e, tensor=quant.to_proto(x, quant.FP32)) for e in ws]
        resp = await pb_grpc.ClusterMeshServiceStub(ch).DispatchExpertBatch(
            pb.ExpertBatch(items=items, layer_index=3), timeout=10)
        await ch.close()
        assert [r.status for r in resp.items] == [pb.OK, pb.OK]
        got = [quant.from_proto(r.output) for r in resp.items]
        for y, lim in zip(got, (0.5, 0.0)):
            want = ExpertKernel(ws["L3.E0"], limit=lim)(x)
            assert torch.allclose(y, want, atol=1e-5 * float(want.abs().max()), rtol=0), lim
        assert (got[0] - got[1]).abs().max() > 0.1 * got[1].abs().max()        # the clamp binds
    finally:
        await srv.stop()


@needs_bin
async def test_supervisor_restarts_a_wedged_child(tmp_path):
    # a child that is running but whose status fails round after round (a stuck runtime) is
    # killed and restarted as after a crash; so is one that reports no compute thread left
    node = _Node(tmp_path, {"L3.E0": _expert(10)})
    srv = await _front(node, threads=1)
    try:
        for fault in ({"raise": True}, {"threads_alive": 0}):
            old, ctl = srv.proc.pid, srv.control
            real = ctl.request

            async def broken(msg, timeout=30.0, real=real, fault=fault):
                if msg.get("op") != "status":
                    return await real(msg, timeout)
                if fault.get("raise"):
                    raise ConnectionError("stuck")
                return {**await real(msg, timeout), **fault}

            ctl.request = broken
            await _wait(lambda: srv.ready and srv.proc.pid != old, timeout=20)
            assert srv.serving == {"L3.E0"} and node.discovery.info["xq"] > 0
        await _wait(lambda: srv.restarts == 2)          # counted once the new child is up
        assert not srv.gave_up
        st = await srv.status()
        assert st["threads_alive"] == 1 and st["panics"] == 0
    finally:
        await srv.stop()


def test_native_ok_reasons(tmp_path):
    node = _Node(tmp_path, {})
    node.kernel_dtype = torch.float64
    assert "precision" in expertd.native_ok(node)
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.int8):
        node.kernel_dtype = dt
        assert expertd.native_ok(node) is None
    node.cfg.emulate = True
    assert "emulated" in expertd.native_ok(node)


@needs_bin
async def test_expertd_reads_exactly_what_expert_format_accepts(tmp_path, xd):
    """brahma/expert_format.py is the spec: a file it writes is hosted with its digest, and a file
    with one header byte changed (still valid JSON) is refused by both readers."""
    w = _expert(3)
    good = str(tmp_path / "L0.E0.safetensors")
    weights.write_expert(good, w)
    blob = open(good, "rb").read()
    assert (8 + int.from_bytes(blob[:8], "little")) % EF.ALIGN == 0
    bad = bytearray(blob)
    n = int.from_bytes(bad[:8], "little")
    bad[8 + n - 1:8 + n] = b"\t"                 # padding: a tab instead of a space
    badp = str(tmp_path / "L0.E1.safetensors")
    open(badp, "wb").write(bytes(bad))
    with pytest.raises(EF.FormatError):
        EF.layout(bytes(bad))
    r = await _host(xd, [{"id": "L0.E0", "path": good, "digest": EF.digest(blob)},
                              {"id": "L0.E1", "path": badp},
                              {"id": "L0.E2", "path": good, "digest": "sha256:" + "0" * 64}])
    assert r["hosted"] == ["L0.E0"] and set(r["errors"]) == {"L0.E1", "L0.E2"}
    assert EF.digest(blob) == _digest(w)


# The federation port's pinning and session gate: the front issues the sessions itself (federation.rs)
# and gates calls on them (native/dataplane/tests/front.rs and federation.rs); the pinned dial end to
# end is tests/test_federation_node.py test_two_node_processes_mesh_over_the_federation_port.


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in brahma-expertd is a #!/bin/sh script, which "
                    "Windows can't run (and Windows reports no death by signal)")
async def test_supervisor_says_how_the_child_died(tmp_path):
    """A child that dies before its ready line is reported by signal or exit code, not as b''."""
    node = _Node(tmp_path, {})
    for body, want in (("kill -9 $$", "killed by SIGKILL"), ("exit 3", "exited with code 3")):
        fake = tmp_path / "fake-expertd"
        fake.write_text(f"#!/bin/sh\n{body}\n")
        fake.chmod(0o755)
        srv = expertd.ExpertServer(node.cfg, node.dir, str(fake), threads=1, quic=False)
        with pytest.raises(SystemExit, match=want):
            await srv.spawn()


# -- auto (the default): brahma-expertd and the fan-out where they help ------------------------

def test_a_node_without_its_front_does_not_start(tmp_path, monkeypatch):
    """brahma-expertd owns the node's gRPC ports: without the binary the node says how to build it."""
    from brahma.config import NodeConfig
    from brahma.node import run_node
    monkeypatch.setattr(controlclient, "find_binary", lambda: None)
    cfg = NodeConfig(node_id=5, host="127.0.0.1", port=0, data_dir=str(tmp_path))
    with pytest.raises(SystemExit, match="no brahma-expertd binary"):
        asyncio.run(run_node(cfg, None))


def test_calls_served_by_expertd_count_as_node_activity(monkeypatch):
    """With --expert-server auto other hosts' calls go to brahma-expertd, so the node's own counters
    stayed still under load and the coordinator hibernated busy nodes (AWS round 8: 20-40 hibernations
    per 4-minute run). Each sync round that sees `served` grow marks the node active."""
    import asyncio
    from types import SimpleNamespace
    from brahma import expertd
    monkeypatch.setattr(expertd, "SYNC_INTERVAL_S", 0.01)
    served = iter([5, 5, 9])

    class Ctl:
        async def request(self, msg, timeout=None):
            return {"served": next(served, 9)}
    x = expertd.ExpertServer.__new__(expertd.ExpertServer)
    x.kick, x.ready, x.control, x.last_status = asyncio.Event(), True, Ctl(), None
    x.node = SimpleNamespace(last_active=0.0)
    stamps = []

    async def sync():                                      # each round's start: the stamp the last round left
        stamps.append(x.node.last_active)
        x.node.last_active = 0.0                           # so a round that stamps is seen even when the clock
                                                           # has not moved (Windows: 15.6 ms ticks)

    async def nothing():
        return None
    x.sync = sync

    async def go():
        t = asyncio.create_task(x._sync_loop())
        while len(stamps) < 5:
            await asyncio.sleep(0.005)
        t.cancel()
    asyncio.run(go())
    assert stamps[0] == 0.0 and stamps[1] > 0.0            # 0 -> 5 served: active
    assert stamps[2] == 0.0                                # 5 -> 5: no new calls, no new stamp
    assert stamps[3] > 0.0                                 # 5 -> 9: active again


# -- the Rust engine's direct path (Engine.forward(direct=...), HFEngine._direct_pass) ---------

def _far_model(tmp):
    """A tiny MoE model, its odd experts written for brahma-expertd -> (arch, dense, experts, far
    expert ids, expertd entries)."""
    tre = pytest.importorskip("test_rust_engine")
    arch, dense, experts = tre.model_for("qwen3_moe")
    far = sorted(e for e in experts if int(e.split(".E")[1]) % 2)
    entries = []
    for eid in far:
        w = {k: experts[eid][k] for k in ("gate", "up", "down")}
        path = str(tmp / f"{eid}.safetensors")
        weights.write_expert(path, w)
        entries.append({"id": eid, "path": path, "precision": "fp32", "digest": _digest(w)})
    return tre, arch, dense, experts, far, entries


def _logits(out):
    lb, rows, _ = out
    return torch.frombuffer(bytearray(lb), dtype=torch.float32).view(rows, -1)


@needs_bin
@needs_native
async def test_engine_sends_decode_experts_through_the_data_plane_itself(tmp_path, xd):
    """With a Direct, a decode step's remote experts go from the engine to brahma-expertd with no
    Python callback, and the logits are the callback path's (the same items through
    dispatch_layer), bit for bit. The router chooses the hosts among its cached routes. A layer with
    an expert it has no route for goes to the callback whole; items a host doesn't answer go to the
    callback, alone."""
    tre, arch, dense, experts, far, entries = _far_model(tmp_path)
    await _host(xd, entries)
    eng = tre.build_engine(arch, dense, experts, skip=set(far))
    dp = _native.DataPlane(KEY)
    hidden = arch.hidden
    chan = {2: (2, xd.addr, None, quant.FP16, None, None, 90 << 20, None),
            3: (3, "127.0.0.1:1", None, quant.FP16, None, None, 90 << 20, None)}   # nobody there
    asked = []

    def remote(layer, keys, xb):                   # the executor's path: dispatch_layer to host 2
        asked.append((layer, list(keys)))
        items = [(f"L{layer}.E{e}", i, 1, 1, 2, [], False) for i, (e, _) in enumerate(keys)]
        out, res, _, _ = dp.dispatch_layer(layer, hidden, xb, items, [chan[2]])
        assert all(r[0] == pb.OK for r in res)
        return out

    router = _native.Router(1)
    hedger = _native.Hedger(router=router)

    def plan(hosts=(2,)):
        return dp.plan([(chan[h], 0.0, 5.0, 0) for h in hosts], 0.01, 1, 1, router, hedger)

    prompts = [[3, 17, 42, 8], [5, 60, 2], [12, 30, 4, 77, 81]]
    a = [eng.new_session() for _ in prompts]       # the callback path
    b = [eng.new_session() for _ in prompts]       # the direct path
    for s, t in zip(a + b, prompts + prompts):
        eng.forward([s], [t], threads=2, remote=remote)
    for eid in far:
        router.put(eid, 1, [2])
    ids = [[t[-1]] for t in prompts]
    for _ in range(4):
        want = _logits(eng.forward(a, ids, threads=2, remote=remote))
        asked.clear()
        d = plan()
        got = _logits(eng.forward(b, ids, threads=2, remote=remote, direct=d))
        assert torch.equal(got, want) and not asked                     # no layer through Python
        log = d.drain()
        assert log and all(r[0] == pb.OK for l in log for r in l[5])
        assert {it[0] for l in log for it in l[1]} <= set(far) and not d.drain()
        ids = [[int(r.argmax())] for r in want]
    # every direct call was booked where it was made: routing's latency, the hedger's reply time
    assert router.link(2)[2] == hedger.stats()["batches"] > 0 and hedger.reply(2) is not None
    assert router.inflight(2) == 0 and hedger.hedges == 0             # no hedges on the direct path
    # one expert without a route: its layer goes to the callback whole, the others' don't
    lost = far[0]
    l0 = int(lost[1:].split(".E")[0])
    router.forget(lost)
    want = _logits(eng.forward(a, ids, threads=2, remote=remote))
    asked.clear()
    d = plan()
    got = _logits(eng.forward(b, ids, threads=2, remote=remote, direct=d))
    assert torch.equal(got, want)
    assert all(layer == l0 for layer, _ in asked) and l0 not in {l[0] for l in d.drain()}
    ids = [[int(r.argmax())] for r in want]
    # experts routed to a host that isn't there: only their items go to the callback
    dead = {eid for eid in far if int(eid.split(".E")[1]) % 4 == 1}
    for eid in far:
        router.put(eid, 2, [3] if eid in dead else [2])
    want = _logits(eng.forward(a, ids, threads=2, remote=remote))
    asked.clear()
    d = plan((2, 3))
    got = _logits(eng.forward(b, ids, threads=2, remote=remote, direct=d))
    assert torch.equal(got, want) and asked
    log = d.drain()
    by_host = {(it[4], r[0]) for l in log for it, r in zip(l[1], l[5])}
    assert (3, _native.STATUS_RPC_ERROR) in by_host and (2, pb.OK) in by_host
    assert any(c[0] == 3 and c[5] for l in log for c in l[6])            # the failed call, for booking
    # host 3 failed once: the pass sends it nothing more, later layers with a route there go to Python
    assert sum(1 for l in log for c in l[6] if c[0] == 3) == 1
    assert router.link(3) is None and hedger.reply(3) is None       # a failed call times nothing
    first = log[0][0]
    assert all(f"L{layer}.E{e}" in dead for layer, keys in asked if layer == first for e, _ in keys)
    assert all(layer >= first for layer, _ in asked)


@needs_bin
@needs_native
@pytest.mark.parametrize("per_row", [False, True])
async def test_engine_sends_prompt_rows_through_the_data_plane_as_the_executors_items(tmp_path, xd, per_row):
    """A prompt pass on the direct path: each expert's rows go as one item per executor work key
    (Direct.group: the expert alone for one chat, (expert, chat) when chats share the pass), and
    the logits are the callback path's sending those same items, bit for bit."""
    tre, arch, dense, experts, far, entries = _far_model(tmp_path)
    await _host(xd, entries)
    eng = tre.build_engine(arch, dense, experts, skip=set(far))
    dp = _native.DataPlane(KEY)
    hidden = arch.hidden
    chan = (2, xd.addr, None, quant.FP16, None, None, 90 << 20, None)
    prompts = [[3, 17, 42, 8], [5, 60, 2], [12, 30, 4, 77, 81]] if per_row else [[3, 17, 42, 8, 5, 60, 2]]
    owner = [i for i, t in enumerate(prompts) for _ in t] if per_row else None
    key = (lambda e, r: (e, owner[r])) if per_row else (lambda e, r: e)

    def remote(layer, keys, xb):                   # the executor's items: one per work key
        x = torch.frombuffer(bytearray(xb), dtype=torch.float32).view(len(keys), hidden)
        groups: dict = {}
        for i, (e, r) in enumerate(keys):
            groups.setdefault(key(e, r), []).append(i)
        rows, items = [], []
        for k, idx in groups.items():
            e = k[0] if per_row else k
            items.append((f"L{layer}.E{e}", len(rows), len(idx), 1, 2, [], False))
            rows += idx
        out, res, _, _ = dp.dispatch_layer(layer, hidden, x[rows].numpy().tobytes(), items, [chan])
        assert all(r[0] == pb.OK for r in res)
        y = torch.frombuffer(bytearray(out), dtype=torch.float32).view(len(keys), hidden)
        z = torch.empty_like(y)
        z[rows] = y
        return z.numpy().tobytes()

    router = _native.Router(1)
    for eid in far:
        router.put(eid, 1, [2])
    a = [eng.new_session() for _ in prompts]
    b = [eng.new_session() for _ in prompts]
    want = _logits(eng.forward(a, prompts, all_logits=True, threads=2, remote=remote))
    d = dp.plan([(chan, 0.0, 5.0, 0)], 0.01, 1, 1, router)
    d.group(per_row, owner)
    asked = []
    got = _logits(eng.forward(b, prompts, all_logits=True, threads=2,
                              remote=lambda *a: asked.append(a) or remote(*a), direct=d))
    assert torch.equal(got, want) and not asked
    log = d.drain()
    for _, items, keys, _, _, res, _, _ in log:
        assert all(r[0] == pb.OK for r in res)
        assert len(set(keys)) == len(keys)                          # one item per work key
        assert {g for _, g in keys} <= (set(owner) if per_row else {0})
    assert any(it[2] > 1 for l in log for it in l[1])               # rows went as multi-row items


