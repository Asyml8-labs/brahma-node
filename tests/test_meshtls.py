# SPDX-License-Identifier: AGPL-3.0-only
"""The LAN port: mutual TLS keyed by the mesh key (brahma/meshtls.py; the node's front serves it,
native/dataplane/src/meshca.rs, from the same derivation)."""
from __future__ import annotations

import asyncio
import json

import grpc
import pytest

from brahma import meshtls, version
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.identity import TLS_NAME
from brahma.rpc import PeerPool, control, lan_channel
from frontkit import Front

KEY = "test-mesh-key-0123456789abcdef"


class Echo(pb_grpc.ClusterMeshServiceServicer):
    async def Control(self, request, context):
        return pb.ControlResponse(ok=True, json=json.dumps({"op": request.op}))


async def _server(mesh_key: str, home) -> tuple[Front, str]:
    """A node's front with this mesh key, Echo behind it."""
    front = await Front(Echo(), str(home), cluster_key=mesh_key).start()
    return front, front.lan


def test_every_node_derives_the_same_ca_and_another_key_another_ca():
    a, b = meshtls.ca_private_key(KEY), meshtls.ca_private_key(KEY)
    assert a.private_numbers().private_value == b.private_numbers().private_value
    assert meshtls.fingerprint(KEY) != meshtls.fingerprint(KEY + "x")
    with pytest.raises(ValueError):
        meshtls.ca_private_key("")


def test_the_node_key_is_made_per_process_and_never_derived():
    ca, key, cert = meshtls.material(KEY)
    assert b"PRIVATE KEY" in key and meshtls.material(KEY)[1] == key      # one per process, cached
    from cryptography.hazmat.primitives import serialization
    derived = meshtls.ca_private_key(KEY).private_bytes(serialization.Encoding.PEM,
                                                       serialization.PrivateFormat.PKCS8,
                                                       serialization.NoEncryption())
    assert key != derived                    # the CA key signs; it is never the key a node presents


def test_a_peer_with_the_mesh_key_gets_through(tmp_path):
    async def go():
        server, addr = await _server(KEY, tmp_path)
        pool = PeerPool(1, mesh_key=KEY)
        try:
            assert await control(pool.stub(addr), "ping", timeout=5) == {"op": "ping"}
            ch = lan_channel(addr, KEY)                            # the tools' helper, too
            assert await control(pb_grpc.ClusterMeshServiceStub(ch), "ping", timeout=5) == {"op": "ping"}
            await ch.close()
        finally:
            await pool.close()
            await server.stop()
    asyncio.run(go())


@pytest.mark.parametrize("how", ["plaintext", "other mesh key", "tls without a client certificate"])
def test_a_caller_without_the_mesh_key_reaches_no_rpc(how, tmp_path):
    async def go():
        server, addr = await _server(KEY, tmp_path)
        if how == "plaintext":
            ch = grpc.aio.insecure_channel(addr)
        elif how == "other mesh key":
            ch = lan_channel(addr, "some-other-mesh-key-0123456789")
        else:                                 # trusts the right CA but has no certificate of its own
            ch = grpc.aio.secure_channel(addr, grpc.ssl_channel_credentials(root_certificates=meshtls.material(KEY)[0]),
                                         options=[("grpc.ssl_target_name_override", TLS_NAME)])
        try:
            with pytest.raises(grpc.aio.AioRpcError) as e:
                await control(pb_grpc.ClusterMeshServiceStub(ch), "ping", timeout=3)
            assert e.value.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED)
        finally:
            await ch.close()
            await server.stop()
    asyncio.run(go())


def test_a_node_does_not_trust_a_lan_server_from_another_mesh(tmp_path):
    async def go():
        server, addr = await _server("some-other-mesh-key-0123456789", tmp_path)
        pool = PeerPool(1, mesh_key=KEY)
        try:
            with pytest.raises(grpc.aio.AioRpcError):
                await control(pool.stub(addr), "ping", timeout=3)
        finally:
            await pool.close()
            await server.stop()
    asyncio.run(go())


def test_the_lan_port_is_plaintext_only_on_loopback_or_when_asked(tmp_path):
    async def security(n, host="127.0.0.1", bind_host=None, **kw):
        front = Front(Echo(), str(tmp_path / str(n)), host=host, **kw)
        front.cfg.bind_host = bind_host
        await front.start()
        try:
            return front.server.hello["security"]
        finally:
            await front.stop()

    async def go():
        assert await security(1, cluster_key=KEY) == "mesh-key"
        assert await security(2) == "none"
        with pytest.raises(SystemExit, match="refusing to open the LAN port"):
            await security(3, host="192.0.2.10")
        with pytest.raises(SystemExit, match="refusing to open the LAN port"):
            await security(4, bind_host="0.0.0.0")
        assert await security(5, bind_host="0.0.0.0", insecure_lan=True) == "none"
    asyncio.run(go())


def test_nodes_from_before_lan_tls_are_refused_as_another_protocol_major():
    assert version.PROTOCOL_MAJOR >= 2
    assert version.check("1.0")[0] == "major"
    assert version.check(None)[0] == "invalid"        # a node too old to send a protocol at all
