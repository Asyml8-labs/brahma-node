# SPDX-License-Identifier: AGPL-3.0-only
"""Phones and tablets as light expert hosts (docs/attach-protocol.md): the registry, the devices hub
inside a real brahma-expertd (native/dataplane/src/devices), and the Python reference device
attached to it over loopback."""
import asyncio
import os
import socket
import struct
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("websockets")

from brahma import quant, rpc, verify  # noqa: E402
from brahma.devices import wire  # noqa: E402
from brahma.devices.client import AuthError, DeviceClient, Kernel, Refused  # noqa: E402
from brahma.devices.registry import DeviceRegistry  # noqa: E402
from brahma.generated import attach_pb2 as apb  # noqa: E402
from brahma.generated import cluster_mesh_pb2 as pb  # noqa: E402
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc  # noqa: E402
from brahma.kernels import ExpertKernel  # noqa: E402
from brahma.node import ShardNode  # noqa: E402
from osmodes import has_mode  # noqa: E402
from test_dataplane import F, H, KEY, _expert, _front, _Node, needs_bin  # noqa: E402

PAYLOAD = 6 * H * F                          # one expert at FP16
EIDS = [f"L{l}.E{e}" for l in range(2) for e in range(4)]
REL_L2 = {quant.FP32: 5e-3, quant.FP16: 5e-3, quant.INT8: 1.2e-2, quant.INT4: 0.05}


# -- helpers ---------------------------------------------------------------------------------------

async def until(cond, timeout=5.0):
    """Wait for cond(), a function or a coroutine function."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while True:
        got = cond()
        if asyncio.iscoroutine(got):
            got = await got
        if got:
            return
        if loop.time() > end:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Parent:
    """A node's brahma-expertd hosting EIDS natively, its devices port open on `bind` (`open`: from
    the start, as with --devices-port). `https`: {api, domain, tls_port} for the secure name, its
    node.key and certificate in `home` (docs/node-https.md)."""

    def __init__(self, tmp, clamp=0.0, open=True, bind="127.0.0.1", https=None, home=None, ws=None, stored=None):
        self.given, self.stored = ws, stored
        self.tmp, self.clamp, self.open, self.bind, self.https = tmp, clamp, open, bind, https
        self.home = str(home or tmp / "home")

    async def __aenter__(self):
        self.ws = self.given or {e: _expert(i + 1) for i, e in enumerate(EIDS)}
        self.node = _Node(self.tmp, self.ws)
        if self.stored:
            self.node.spec = SimpleNamespace(arch=SimpleNamespace(expert_dtype=self.stored, swiglu_limit=0.0))
        if self.clamp:
            self.node.spec = SimpleNamespace(arch=SimpleNamespace(swiglu_limit=self.clamp))
        self.node.devices_stats = types.MethodType(ShardNode.devices_stats, self.node)
        c = self.node.cfg
        c.devices_port, c.devices_bind, c.devices_home = _free_port(), self.bind, self.home
        h = self.https or {}
        c.devices_tls_port, c.node_api, c.node_domain = h.get("tls_port", 0), h.get("api"), h.get("domain")
        self.port = c.devices_port
        if not self.open:
            c.devices_port = 0
        self.reg = DeviceRegistry(c.devices_home, KEY)               # the mesh key, as the child gets it
        self.srv = await _front(self.node, threads=1, quic=False)
        self.ch = rpc.lan_channel(f"127.0.0.1:{self.srv._port_of(self.srv.hello['listen'])}", KEY)
        self.stub = pb_grpc.ClusterMeshServiceStub(self.ch)
        self.clients = []
        assert (await self.stats())["on"] is self.open
        return self

    async def __aexit__(self, *exc):
        for c, t in self.clients:
            await c.stop()
            t.cancel()
            try:
                await t
            except BaseException:
                pass
            c.close()
        await self.ch.close()
        await self.srv.stop()

    async def stats(self) -> dict:
        return (await self.srv.control.request({"op": "status"}))["devices"]

    async def device(self, did) -> dict | None:
        return next((d for d in (await self.stats())["devices"] if d["id"] == did and d["connected"]), None)

    def link(self, name="tablet", key=None):
        did, k = self.reg.pair(name)
        return wire.Link(self.bind, self.port, did, key or k, 1, name)

    async def attach(self, cls=DeviceClient, experts=None, budget_mb=1.0, **kw):
        """A running device; waits until the hub routes `experts` to it (default: every hosted one)."""
        c = cls(self.link(), budget_mb=budget_mb, **kw)
        t = asyncio.ensure_future(c.run())
        self.clients.append((c, t))
        want = len(EIDS) if experts is None else experts

        async def loaded():
            d = await self.device(c.link.device_id)
            return d is not None and d["experts"] >= want and len(c.experts) >= want
        await until(loaded)
        return c

    def batch(self, eids, enc, rows=3, seed=0):
        g = torch.Generator().manual_seed(seed)
        xs = [torch.randn(rows, H, generator=g) for _ in eids]
        msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id=e, tensor=quant.to_proto(x, enc)) for e, x in zip(eids, xs)],
                             source_shard_id=1, source_board_id=1, layer_index=0)
        return msg, xs

    async def call(self, msg):
        return await self.stub.DispatchExpertBatch(msg, timeout=20)

    async def call_on_device(self, msg, tries=5):
        """`msg` answered by the device. For answer checks, not speed: a first call in an encoding
        on a slow runner can outrun the learned timeout and be computed here; its late reply
        lengthens the timeout, so the call is sent again. Timeouts are tested on their own."""
        for _ in range(tries):
            got = await self.call(msg)
            if all(r.on_device for r in got.items):
                return got
        raise AssertionError(f"not answered on the device in {tries} tries")

    def reference(self, eid, x):
        """FP32 math on the FP16 weights the device receives (the files hold FP16 values)."""
        return ExpertKernel(self.ws[eid])(x)


async def raw_handshake(port, did, key, node_id=1, version=1, proof=None):
    """A hand-driven device: -> (ws, sealer, opener) after a full handshake and Capabilities."""
    from websockets.asyncio.client import connect
    ws = await connect(f"ws://127.0.0.1:{port}{wire.PATH}", compression=None, ping_interval=None,
                       max_size=wire.MAX_MESSAGE, proxy=None)
    dn = os.urandom(32)
    await ws.send(wire.clear(apb.Frame(hello=apb.Hello(version=version, device_id=did, device_nonce=dn,
                                                       platform="test", app_version="0"))))
    f = wire.open_clear(await ws.recv())
    if f.WhichOneof("kind") == "error":
        return ws, f, None
    c = f.challenge
    assert c.parent_proof == wire.parent_proof(key, did, dn, c.parent_nonce, node_id)
    await ws.send(wire.clear(apb.Frame(proof=apb.Proof(
        device_proof=proof or wire.device_proof(key, did, dn, c.parent_nonce, node_id)))))
    k_d2p, k_p2d = wire.session_keys(key, dn, c.parent_nonce)
    s, o = wire.Sealer(k_d2p, wire.D2P), wire.Opener(k_p2d, wire.P2D)
    await ws.send(s.seal(apb.Frame(capabilities=apb.Capabilities(memory_budget_bytes=0, cores=1,
                                                                 encodings=[0, 1, 2, 3], max_inflight=1))))
    return ws, s, o


async def closed(ws, timeout=3.0):
    from websockets.exceptions import ConnectionClosed
    try:
        async with asyncio.timeout(timeout):
            while True:
                await ws.recv()
    except ConnectionClosed:
        return True
    return False


# -- handshake -------------------------------------------------------------------------------------

@needs_bin
def test_handshake_ok_and_stats(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach()
            st = await p.stats()
            d = st["devices"][0]
            assert st["connected"] == 1 and d["connected"] and d["platform"] == "python"
            assert d["experts"] == len(EIDS) and d["id"] == c.link.device_id and st["paired"] == 1
            assert st["summary"]["connected"] == 1 and st["summary"]["experts"] == len(EIDS)
            assert "id" not in st["summary"] and "devices" not in st["summary"]   # counts only leave this machine
    asyncio.run(run())


@needs_bin
def test_wrong_key_unknown_revoked_and_bad_version_are_refused(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            link = p.link(key=b"\x07" * 32)                              # parent cannot prove this key
            with pytest.raises(AuthError):
                await DeviceClient(link, budget_mb=1).session()
            unknown = wire.Link("127.0.0.1", p.port, "d-0123456789ab", b"\x01" * 32, 1)
            with pytest.raises(Refused, match="unknown or revoked"):
                await DeviceClient(unknown, budget_mb=1).session()
            gone = p.link()
            p.reg.revoke(gone.device_id)
            with pytest.raises(Refused, match="unknown or revoked"):
                await DeviceClient(gone, budget_mb=1).session()
            ok = p.link()
            ws, err, _ = await raw_handshake(p.port, ok.device_id, ok.key, version=2)
            assert err.WhichOneof("kind") == "error" and "version" in err.error.message
            assert await closed(ws)
            # a device that does not hold the key: wrong proof, closed before any sealed frame
            from websockets.asyncio.client import connect
            ws = await connect(f"ws://127.0.0.1:{p.port}{wire.PATH}", proxy=None)
            await ws.send(wire.clear(apb.Frame(hello=apb.Hello(version=1, device_id=ok.device_id,
                                                               device_nonce=os.urandom(32)))))
            wire.open_clear(await ws.recv())
            await ws.send(wire.clear(apb.Frame(proof=apb.Proof(device_proof=b"\x00" * 32))))
            assert await closed(ws)
            ws = await connect(f"ws://127.0.0.1:{p.port}{wire.PATH}", proxy=None)
            await ws.send(b"\x00" * 8 + b"\xff\xff\xff")                   # not a protobuf
            assert await closed(ws)
            ws = await connect(f"ws://127.0.0.1:{p.port}{wire.PATH}", proxy=None, max_size=None)
            await ws.send(b"\x00" * 8 + b"\x0a" * (128 << 10))             # over the pre-proof size limit
            assert await closed(ws)
            ws = await connect(f"ws://127.0.0.1:{p.port}{wire.PATH}", proxy=None)
            await ws.send("hello")                                         # text messages close
            assert await closed(ws)
            st = await p.stats()
            assert st["connected"] == 0 and st["refused_handshakes"] >= 5
    asyncio.run(run())


@needs_bin
def test_handshake_deadline(tmp_path):
    async def run():
        from websockets.asyncio.client import connect
        async with Parent(tmp_path) as p:
            ws = await connect(f"ws://127.0.0.1:{p.port}{wire.PATH}", proxy=None)
            assert await closed(ws, 8.0)                                   # said nothing: closed
    asyncio.run(run())


@needs_bin
def test_tampered_and_replayed_frames_close_the_session(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            for attack in ("tamper", "replay", "skip", "clear"):
                link = p.link()
                ws, s, o = await raw_handshake(p.port, link.device_id, link.key)
                await until(lambda: p.device(link.device_id))
                hb = s.seal(apb.Frame(heartbeat=apb.Heartbeat(time_ms=1)))
                if attack == "tamper":
                    bad = bytearray(hb)
                    bad[12] ^= 1
                    await ws.send(bytes(bad))
                elif attack == "replay":
                    await ws.send(hb)
                    await ws.send(hb)
                elif attack == "skip":
                    s.seal(apb.Frame(heartbeat=apb.Heartbeat()))                # seq 3 never sent
                    await ws.send(s.seal(apb.Frame(heartbeat=apb.Heartbeat())))
                else:
                    await ws.send(struct.pack("<Q", 0) + apb.Frame(heartbeat=apb.Heartbeat()).SerializeToString())
                assert await closed(ws), attack

                async def gone():
                    return await p.device(link.device_id) is None
                await until(gone)
    asyncio.run(run())


# -- weights ---------------------------------------------------------------------------------------

@needs_bin
def test_weights_stream_in_layer_order_and_fill_the_budget(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            three = 2 * 3 * PAYLOAD / 2**20                               # RAM for 3 experts at FP32
            a = await p.attach(experts=3, budget_mb=three)
            b = await p.attach(experts=3, budget_mb=three)
            assert sorted(a.experts) == ["L0.E0", "L0.E1", "L0.E2"]       # layer order, budget full
            assert sorted(b.experts) == ["L0.E3", "L1.E0", "L1.E1"]       # not what another device holds
            for c in (a, b):
                for eid, k in c.experts.items():
                    w = p.ws[eid]                                          # the node's own file
                    assert np.array_equal(k.gu.T[:F], w["gate"].numpy())
                    assert np.array_equal(k.d.T, w["down"].numpy())
            # the node stops hosting an expert: the device drops it
            p.node.hosted.pop("L0.E1")
            p.srv.kick.set()
            await until(lambda: "L0.E1" not in a.experts)
    asyncio.run(run())


@needs_bin
def test_a_clamped_models_experts_stay_on_the_node(tmp_path):
    """The attach protocol's kernels have no SwiGLU clamp: a model that clamps (arch.swiglu_limit,
    DeepSeek-V4) offers devices nothing, and the node computes its experts clamped itself."""
    async def run():
        async with Parent(tmp_path, clamp=0.05) as p:
            c = await p.attach(experts=0, budget_mb=1.0)
            await asyncio.sleep(0.5)
            d = await p.device(c.link.device_id)
            assert d["experts"] == 0 and not c.experts and (await p.stats())["experts"] == 0
            (why, n), = (await p.stats())["unusable"].items()               # and says why
            assert "limit their values" in why and n == len(EIDS)
            msg, xs = p.batch(["L0.E0"], quant.FP32)
            r = (await p.call(msg)).items[0]
            want = ExpertKernel(p.ws["L0.E0"], limit=0.05)(xs[0])
            assert r.status == pb.OK and not r.on_device
            assert torch.allclose(quant.from_proto(r.output), want, atol=1e-4 * float(want.abs().max()))
    asyncio.run(run())


@needs_bin
@pytest.mark.parametrize("fmt,tol", [("q8_0", 0.03), ("q4_k", 0.06)])
def test_experts_stored_in_blocks_are_unpacked_for_a_device(tmp_path, fmt, tol):
    """An expert file of version 4 or 5 (MiniCPM5, the starter model) goes to a device as FP16: the values
    its blocks hold, counted against the budget at that size. The device's answer is the node's own
    within what the node's 8-bit activations cost."""
    from test_weights import _stored
    h, f = 512, 256
    w = _stored(fmt, h, f, False)[1]
    size = 6 * h * f

    async def run():
        async with Parent(tmp_path, ws={"L0.E0": w, "L0.E1": w}, stored=fmt) as p:
            x = torch.randn(5, h, generator=torch.Generator().manual_seed(0))
            msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id="L0.E0", tensor=quant.to_proto(x, quant.FP32))],
                                 source_shard_id=1, source_board_id=1, layer_index=0)
            own = (await p.call(msg)).items[0]
            assert own.status == pb.OK and not own.on_device
            c = await p.attach(experts=1, budget_mb=2 * 1.5 * size / 2**20)      # RAM for one, not two, at FP32
            await asyncio.sleep(0.3)
            assert list(c.experts) == ["L0.E0"] and (await p.stats())["unusable"] == {}
            assert (await p.device(c.link.device_id))["used_mb"] == round(size / 2**20, 1)
            got = (await p.call_on_device(msg)).items[0]
            a, b = quant.from_proto(own.output), quant.from_proto(got.output)
            assert float((a - b).norm() / a.norm()) < tol
    asyncio.run(run())


@needs_bin
def test_relu2_experts_stay_on_the_node_and_the_reason_is_given(tmp_path):
    from test_weights import _stored

    async def run():
        async with Parent(tmp_path, ws={"L0.E0": _stored("q4_k", 512, 256, True)[1]}, stored="q4_k") as p:
            c = await p.attach(experts=0, budget_mb=8.0)

            async def said():
                return (await p.stats())["unusable"]
            await until(said)
            (why, n), = (await said()).items()
            assert "ReLU²" in why and n == 1 and not c.experts
    asyncio.run(run())


# -- calls -----------------------------------------------------------------------------------------

@needs_bin
@pytest.mark.parametrize("enc", [quant.FP32, quant.FP16, quant.INT8, quant.INT4])
def test_offloaded_batch_matches_local_compute(tmp_path, enc):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach()
            eids = ["L0.E0", "L0.E3", "L1.E2"]
            msg, xs = p.batch(eids, enc)
            got = await p.call(msg)
            assert c.items == 3 and all(r.on_device for r in got.items)
            for eid, x, r in zip(eids, xs, got.items):
                assert r.status == pb.OK and r.output.encoding == enc and list(r.output.shape) == [3, H]
                y = quant.from_proto(r.output)
                ref = p.reference(eid, quant.decode(quant.encode(x, enc), enc, tuple(x.shape)))
                assert verify.compare(ref, y, enc) < REL_L2[enc]
                if enc == quant.FP32:
                    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-4)
                if enc == quant.FP16:
                    assert (y - ref).abs().max() < 2e-3 * ref.abs().max() + 1e-3
            st = (await p.stats())["devices"][0]
            assert st["ok"] == 3 and st["fallbacks"] == 0 and st["p50_ms"] is not None
    asyncio.run(run())


@needs_bin
def test_rows_a_device_cannot_read_are_computed_here(tmp_path):
    """INT4H (what the int4 policy sends) is not an attach encoding: those rows stay on the node,
    and the device is neither sent them nor disconnected."""
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach()
            msg, _ = p.batch(["L0.E0", "L0.E3"], quant.INT4H)
            got = await p.call(msg)
            assert all(r.status == pb.OK and not r.on_device for r in got.items)
            st = await p.stats()
            assert c.items == 0 and st["connected"] == 1 and st["devices"][0]["calls"] == 0
    asyncio.run(run())


class Silent(DeviceClient):
    async def answer(self, call):
        await asyncio.sleep(30)


class Dropper(DeviceClient):
    async def answer(self, call):
        await self._ws.close()


class NotHosted(DeviceClient):
    async def answer(self, call):
        return apb.Result(call_id=call.call_id, items=[apb.ItemResult(expert_id=i.expert_id, status=apb.NOT_HOSTED)
                                                       for i in call.items])


class Overloaded(DeviceClient):
    async def answer(self, call):
        return apb.Result(call_id=call.call_id, items=[apb.ItemResult(expert_id=i.expert_id, status=apb.OVERLOADED)
                                                       for i in call.items])


@needs_bin
@pytest.mark.parametrize("cls,counter", [(Silent, "timeouts"), (Dropper, None), (NotHosted, "not_ok"),
                                         (Overloaded, "not_ok")])
def test_failing_devices_fall_back_to_local_compute(tmp_path, cls, counter):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach(cls)
            msg, xs = p.batch(["L0.E1", "L1.E0"], quant.FP16)
            got = await p.call(msg)
            assert [r.status for r in got.items] == [pb.OK, pb.OK]
            assert not any(r.on_device for r in got.items)                 # fallbacks are not marked
            for eid, x, r in zip(["L0.E1", "L1.E0"], xs, got.items):       # computed here
                ref = p.reference(eid, quant.decode(quant.encode(x, quant.FP16), quant.FP16, tuple(x.shape)))
                assert verify.compare(ref, quant.from_proto(r.output), quant.FP16) < REL_L2[quant.FP16]
            if cls is Dropper:                                             # its session ended
                assert await p.device(c.link.device_id) is None
                return
            st = await p.device(c.link.device_id)
            assert st["ok"] == 0 and st["fallbacks"] >= 2
            if counter:
                assert st[counter] >= 1
            if cls is NotHosted:                                           # it said it does not hold it
                await until(lambda: _fewer(p))
    asyncio.run(run())


async def _fewer(p) -> bool:
    return (await p.stats())["experts"] < len(EIDS)


@needs_bin
def test_max_inflight_is_respected(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach(Silent, max_inflight=1)
            msg, _ = p.batch(["L0.E0"], quant.FP16)
            await asyncio.gather(*(p.call(msg) for _ in range(3)))
            st = await p.device(c.link.device_id)
            assert st["calls"] == 1 and st["busy"] == 2 and st["inflight"] == 1
    asyncio.run(run())


@needs_bin
def test_timeout_learns_from_replies(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach()
            assert (await p.device(c.link.device_id))["timeout_ms"] == 500.0
            msg, _ = p.batch(["L0.E0"], quant.FP16)
            for _ in range(5):
                await p.call(msg)
            st = await p.device(c.link.device_id)
            assert st["timeout_ms"] < 500.0 and st["ewma_ms"] is not None
    asyncio.run(run())


@needs_bin
def test_revoke_closes_a_live_session(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            c = await p.attach()
            task = p.clients[-1][1]
            p.reg.revoke(c.link.device_id)
            with pytest.raises(Refused, match="revoked"):
                await asyncio.wait_for(task, 10)
            st = await p.stats()
            assert st["connected"] == 0 and st["experts"] == 0
            msg, _ = p.batch(["L0.E0"], quant.FP16)
            r = (await p.call(msg)).items[0]
            assert r.status == pb.OK and not r.on_device
    asyncio.run(run())


# -- registry --------------------------------------------------------------------------------------

def test_registry_pairs_lists_revokes_and_derives_keys(tmp_path):
    reg = DeviceRegistry(str(tmp_path / "home"))
    did, key = reg.pair("Galaxy  Tab\nS11")
    assert len(did) == 14 and did.startswith("d-") and all(c in "0123456789abcdef" for c in did[2:])
    path = tmp_path / "home" / "devices.json"
    assert has_mode(path, 0o600)
    secret = reg.load()["secret"]
    assert len(bytes.fromhex(secret)) == 32 and "key" not in path.read_text()
    assert key == wire.device_key(secret, did)                        # local secret, hex text as the ikm
    assert reg.lookup(did)[0] == key and reg.list()[0]["name"] == "Galaxy Tab S11"
    with_mesh = DeviceRegistry(str(tmp_path / "home"), "mesh-key")
    assert with_mesh.lookup(did)[0] == wire.device_key("mesh-key", did)  # the mesh key wins when there is one
    other = DeviceRegistry(str(tmp_path / "home"))                     # a second reader (the running node)
    assert other.lookup(did) is not None
    assert reg.revoke(did) and not reg.revoke(did) and not reg.revoke("d-000000000000")
    assert other.changed() and other.lookup(did) is None and other.list()[0]["revoked"]
    assert reg.lookup("d-../../etc") is None and reg.lookup("nope") is None
    assert not [p for p in os.listdir(tmp_path / "home") if p.endswith(".tmp")]


def test_registry_sees_a_write_that_kept_the_mtime(tmp_path):
    """Another process's write within the filesystem's timestamp granularity keeps the mtime the
    running node last saw; the node must still see it (the bytes are compared)."""
    reg = DeviceRegistry(str(tmp_path / "home"))
    did, _ = reg.pair("phone")
    path = tmp_path / "home" / "devices.json"
    other = DeviceRegistry(str(tmp_path / "home"))
    assert other.lookup(did) is not None and not other.changed()
    st = os.stat(path)
    assert reg.revoke(did)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))                 # pin the mtime back
    assert other.changed() and other.lookup(did) is None and other.list()[0]["revoked"]
    assert not other.changed()



def test_reference_kernel_matches_the_fixture():
    """The reference device against devices/fixtures/v1/kernel.json, as every port is checked."""
    import json
    import pathlib
    from brahma.devices.client import compute_item
    fix = pathlib.Path(__file__).resolve().parents[1] / "devices" / "fixtures" / "v1"
    k = json.loads((fix / "kernel.json").read_text())
    shape = (k["rows"], k["hidden"])
    kern = Kernel(wire.parse_raw((fix / "kernel.raw").read_bytes(), k["hidden"], k["ffn"]))
    for name, enc in (("FP32", 0), ("FP16", 1), ("INT8", 2), ("INT4", 3)):
        call = k["calls"][name]
        ref = np.frombuffer(bytes.fromhex(call["reference_f32"]), "<f4").reshape(shape)
        x = quant.decode(bytes.fromhex(call["request"]), enc, shape).numpy()
        assert np.allclose(kern(x), ref, atol=1e-5, rtol=1e-4)
        out = compute_item(kern, apb.Tensor(data=bytes.fromhex(call["request"]), encoding=enc, shape=list(shape)))
        assert out.encoding == enc and tuple(out.shape) == shape
        y = quant.decode(out.data, enc, shape).numpy()
        wired = quant.decode(bytes.fromhex(call["response"]), enc, shape).numpy()   # the fixture's own answer
        assert np.linalg.norm(y - wired) / np.linalg.norm(wired) < REL_L2[enc]
        if enc == quant.FP16:
            assert np.abs(y - ref).max() < 2e-3 * np.abs(ref).max() + 1e-3


def test_cli_pair_list_revoke(tmp_path, monkeypatch, capsys):
    import importlib
    import json
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    os.makedirs(tmp_path / "home")
    cli.save_config({"node_id": 4242, "mesh_key": "m-key", "host": "192.168.1.30", "lan": True})
    cli.main(["device", "pair", "--name", "Galaxy Tab"])
    out = capsys.readouterr().out
    link = wire.parse_link(next(line for line in out.splitlines() if line.startswith("brahma-attach://")))
    assert (link.host, link.port, link.node_id, link.name) == ("192.168.1.30", cli.DEVICES_PORT, 4242, "Galaxy Tab")
    assert link.key == wire.device_key("m-key", link.device_id)
    cfg = json.load(open(cli.CONFIG))
    assert cfg["devices_port"] == cli.DEVICES_PORT
    assert cli.node_argv({**cfg, "bind_host": "0.0.0.0", "port": 1, "data_dir": "d", "dashboard_port": 2,
                          "model_dir": "m", "cache_mb": 1})[-2:] == ["--devices-port", str(cli.DEVICES_PORT)]
    cli.main(["device", "list"])
    listed = capsys.readouterr().out
    assert link.device_id in listed and "Galaxy Tab" in listed and "paired" in listed and "key" not in listed
    cli.main(["device", "revoke", link.device_id])
    cli.main(["device", "list"])
    assert "revoked" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["device", "revoke", link.device_id])
