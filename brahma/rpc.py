# SPDX-License-Identifier: AGPL-3.0-only
"""gRPC plumbing: peer channel pool (mesh-key mutual TLS, pinned federation TLS), retries, link emulation."""
from __future__ import annotations

import asyncio
import ipaddress
import json
from typing import Any

import grpc

from . import config, identity, meshtls
from .generated import cluster_mesh_pb2 as pb
from .generated import cluster_mesh_pb2_grpc as pb_grpc

CHANNEL_OPTIONS = [
    ("grpc.max_send_message_length", 100 * 1024 * 1024),
    ("grpc.max_receive_message_length", 100 * 1024 * 1024),
    ("grpc.keepalive_time_ms", 10_000),
    # gRPC's default reconnect backoff grows to 120 s: a channel to a host that was down for a minute
    # then fails every call for tens of seconds after the host is back. 5 s bounds that.
    ("grpc.max_reconnect_backoff_ms", 5_000),
]
# The federation port's receive limit (brahma-expertd's FEDERATION_MAX_MESSAGE): no message to it may be
# larger, so senders cut big expert batches into several (hfengine.FEDERATION_BATCH_BYTES).
FEDERATION_MAX_RECEIVE = 4 * 1024 * 1024 + 64 * 1024     # a 4 MiB Control body (node.SESSION_MAX_BYTES) fits
TLS_NAME = identity.TLS_NAME
SESSION_HEADER = "brahma-session"         # token a federated peer issues at the handshake
SESSION_KEY_HEADER = "brahma-session-key" # the front's word: the key of a federation caller's live session
VIA_HEADER = "brahma-via"                 # LAN call for a far peer, forwarded by the leader (gateway.rs)
# Set by the node's gRPC front (brahma-expertd) on every call it bridges to this process (expertd.py;
# temporary, see native/dataplane/src/bridge.rs). A caller can never set them: the front drops them.
BRIDGE_HEADER = "brahma-bridge"           # this start's bridge token: the call came from the front
PEER_HEADER = "brahma-peer"               # the caller's address, as context.peer() writes it
LISTENER_HEADER = "brahma-listener"       # "lan" or "federation": the port the caller used


def peer_of(ctx) -> str:
    """The caller's address of a bridged call ("ipv4:1.2.3.4:5678"), as context.peer() wrote it when
    this process served the ports itself."""
    md = dict(ctx.invocation_metadata() or ())
    return str(md.get(PEER_HEADER) or ctx.peer() or "")


def rate_key(src: str) -> str:
    """The rate-limit bucket of a caller: its IPv4 address, or its IPv6 /64 (one host usually
    holds a whole /64, so per-address buckets would let it rotate past the limit)."""
    try:
        ip = ipaddress.ip_address(src)
    except ValueError:
        return src
    if ip.version == 6:
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def refuse_handler(handler: grpc.RpcMethodHandler, code: grpc.StatusCode, msg: str) -> grpc.RpcMethodHandler:
    """A handler of `handler`'s shape that refuses without reading the request (for interceptors)."""
    if handler.response_streaming:
        async def deny(req, ctx):
            await ctx.abort(code, msg)
            yield                                          # pragma: no cover (abort raises)
    else:
        async def deny(req, ctx):
            await ctx.abort(code, msg)
    make = {(False, False): grpc.unary_unary_rpc_method_handler, (False, True): grpc.unary_stream_rpc_method_handler,
            (True, False): grpc.stream_unary_rpc_method_handler, (True, True): grpc.stream_stream_rpc_method_handler}
    return make[(handler.request_streaming, handler.response_streaming)](deny)
class _Session:
    """Adds the session token a federated peer issued to every call on its channel."""

    def __init__(self, pool: "PeerPool", address: str):
        self.pool, self.address = pool, address

    def _details(self, d: grpc.aio.ClientCallDetails) -> grpc.aio.ClientCallDetails:
        md = grpc.aio.Metadata(*(d.metadata or ()))
        token = self.pool.sessions.get(self.address)
        if token:
            md.add(SESSION_HEADER, token)
        return grpc.aio.ClientCallDetails(d.method, d.timeout, md, d.credentials, d.wait_for_ready)


class _Via:
    """Names the far peer a LAN call is meant for, so the gateway it is sent to forwards it."""

    def __init__(self, nid: int):
        self.nid = str(int(nid))

    def _details(self, d: grpc.aio.ClientCallDetails) -> grpc.aio.ClientCallDetails:
        md = grpc.aio.Metadata(*(d.metadata or ()))
        md.add(VIA_HEADER, self.nid)
        return grpc.aio.ClientCallDetails(d.method, d.timeout, md, d.credentials, d.wait_for_ready)


class _UnaryVia(_Via, grpc.aio.UnaryUnaryClientInterceptor):
    async def intercept_unary_unary(self, continuation, details, request):
        return await continuation(self._details(details), request)


class _StreamVia(_Via, grpc.aio.UnaryStreamClientInterceptor):
    async def intercept_unary_stream(self, continuation, details, request):
        return await continuation(self._details(details), request)


class _StreamStreamVia(_Via, grpc.aio.StreamStreamClientInterceptor):
    async def intercept_stream_stream(self, continuation, details, request_iterator):
        return await continuation(self._details(details), request_iterator)


class _UnarySession(_Session, grpc.aio.UnaryUnaryClientInterceptor):
    async def intercept_unary_unary(self, continuation, details, request):
        return await continuation(self._details(details), request)


class _StreamSession(_Session, grpc.aio.UnaryStreamClientInterceptor):
    async def intercept_unary_stream(self, continuation, details, request):
        return await continuation(self._details(details), request)


class _StreamStreamSession(_Session, grpc.aio.StreamStreamClientInterceptor):
    async def intercept_stream_stream(self, continuation, details, request_iterator):
        return await continuation(self._details(details), request_iterator)


def _der(cert_pem: bytes) -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    return x509.load_pem_x509_certificate(cert_pem).public_bytes(serialization.Encoding.DER)


class PeerPool:
    """Several channels per peer so LACP / multi-path links spread flows (fix #18).

    Federated peers are pinned: their channel trusts only the certificate bound to the
    allowlisted key (see identity.py) and carries the session token from the handshake.
    """

    def __init__(self, node_id: int, channels_per_peer: int = 2, mesh_key: str | None = None):
        self.node_id = node_id
        # LAN channels: mutual TLS with the CA the mesh key derives (meshtls). Plaintext without a
        # mesh key, which a node's front allows only on a loopback port (or --insecure-lan).
        self.creds = meshtls.channel_credentials(mesh_key) if mesh_key else None
        self.per_peer = channels_per_peer
        self._channels: dict[str, list[grpc.aio.Channel]] = {}
        self._rr: dict[str, int] = {}
        self.pins: dict[str, grpc.ChannelCredentials] = {}
        self.pin_der: dict[str, bytes] = {}          # pinned certificate (DER) per address
        self.sessions: dict[str, str] = {}
        self._via: dict[tuple[str, int], grpc.aio.Channel] = {}   # (gateway LAN address, far node id)

    async def pin(self, address: str, key: str, cert: bytes | None = None) -> None:
        """Pin `address` to `key`. A caller that fetched (and checked) the certificate itself,
        e.g. on its own bounded executor, passes it as `cert`; it must already be bound to `key`."""
        if cert is None:
            cert = await asyncio.to_thread(identity.pinned_cert, address, key)
        elif identity.bound_key(cert) != key:
            raise ValueError(f"{address}: certificate is bound to another key")
        await self.unpin(address)
        self.pins[address] = grpc.ssl_channel_credentials(root_certificates=cert)
        self.pin_der[address] = _der(cert)          # the same pin for the native data plane

    async def unpin(self, address: str) -> None:
        self.pins.pop(address, None)
        self.pin_der.pop(address, None)
        self.sessions.pop(address, None)
        for c in self._channels.pop(address, []):
            await c.close()

    def stub(self, address: str) -> pb_grpc.ClusterMeshServiceStub:
        return pb_grpc.ClusterMeshServiceStub(self._channel(address))

    def via_channel(self, address: str, nid: int) -> grpc.aio.Channel:
        """A LAN channel to the gateway at `address` whose every call names far node `nid`
        (VIA_HEADER): the gateway forwards it over its own pinned session (gateway.rs). One per
        pair: gRPC multiplexes every call over it, and a far peer has one gateway."""
        ch = self._via.get((address, nid))
        if ch is None:
            if address in self.pins:
                raise ConnectionError(f"{address} is a federated address, not a LAN gateway")
            via = [_UnaryVia(nid), _StreamVia(nid), _StreamStreamVia(nid)]
            if self.creds:
                opts = CHANNEL_OPTIONS + [("grpc.ssl_target_name_override", TLS_NAME)]
                ch = grpc.aio.secure_channel(address, self.creds, options=opts, interceptors=via)
            else:
                ch = grpc.aio.insecure_channel(address, options=CHANNEL_OPTIONS, interceptors=via)
            if len(self._via) >= 256:                  # bounded: the oldest pair is closed
                old = self._via.pop(next(iter(self._via)))
                asyncio.ensure_future(old.close())
            self._via[(address, nid)] = ch
        return ch

    def _channel(self, address: str) -> grpc.aio.Channel:
        chans = self._channels.get(address)
        if chans is None:
            if address in self.pins:
                opts = CHANNEL_OPTIONS + [("grpc.ssl_target_name_override", TLS_NAME)]
                chans = [grpc.aio.secure_channel(address, self.pins[address], options=opts + [("grpc.channel_id", i)],
                                                 interceptors=[_UnarySession(self, address),
                                                               _StreamSession(self, address),
                                                               _StreamStreamSession(self, address)])
                         for i in range(self.per_peer)]
            elif self.creds:
                opts = CHANNEL_OPTIONS + [("grpc.ssl_target_name_override", TLS_NAME)]
                chans = [grpc.aio.secure_channel(address, self.creds, options=opts + [("grpc.channel_id", i)])
                         for i in range(self.per_peer)]
            else:
                chans = [grpc.aio.insecure_channel(address, options=CHANNEL_OPTIONS + [("grpc.channel_id", i)])
                         for i in range(self.per_peer)]
            self._channels[address] = chans
        i = self._rr.get(address, 0)
        self._rr[address] = (i + 1) % len(chans)
        return chans[i]

    async def close(self) -> None:
        for chans in self._channels.values():
            for c in chans:
                await c.close()
        self._channels.clear()
        for c in self._via.values():
            await c.close()
        self._via.clear()


def lan_channel(address: str, mesh_key: str | None = None, options=None) -> grpc.aio.Channel:
    """A channel to one node's LAN port from a tool (demo, benchmark, test): mutual TLS with the
    mesh CA when the node runs with a mesh key, plaintext (loopback only) otherwise."""
    opts = list(options or CHANNEL_OPTIONS)
    if mesh_key:
        return grpc.aio.secure_channel(address, meshtls.channel_credentials(mesh_key),
                                       options=opts + [("grpc.ssl_target_name_override", TLS_NAME)])
    return grpc.aio.insecure_channel(address, options=opts)


def is_loopback(host: str | None) -> bool:
    """A loopback address or "localhost". A name that only starts with "127." can resolve anywhere."""
    h = (host or "").strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


_MARKUP = str.maketrans("", "", "<>&\"'`")


def plain(v, keep: tuple[str, ...] = ("text",)):
    """A peer's JSON for a page to show: strings and keys lose the characters HTML gives meaning to,
    except under the keys in `keep` (model text, which pages escape)."""
    if isinstance(v, str):
        return v.translate(_MARKUP)
    if isinstance(v, dict):
        return {str(k).translate(_MARKUP): (x if k in keep and isinstance(x, str) else plain(x, keep))
                for k, x in v.items()}
    return [plain(x, keep) for x in v] if isinstance(v, list) else v


async def control(stub: pb_grpc.ClusterMeshServiceStub, op: str, payload: Any = None,
                  timeout: float = 30.0) -> Any:
    resp = await stub.Control(pb.ControlRequest(op=op, json=json.dumps(payload or {})), timeout=timeout)
    if not resp.ok:
        raise RuntimeError(f"{op} failed: {resp.error}")
    return json.loads(resp.json) if resp.json else None


class LinkEmulator:
    """Adds the latency and bandwidth of the physical links when the whole mesh
    runs on one machine. Disabled on real hardware (--no-emulate).

    The inter-board trunk is shared: each sender on a board gets an equal share
    of 125 MB/s. That models fair sharing under load, not burst contention.
    """

    def __init__(self, enabled: bool, board: int):
        self.enabled = enabled
        self.board = board
        self.senders_on_board = 1
        self.bytes_by_link = {"local": 0, "intra": 0, "inter": 0, "server": 0}

    def link(self, dst_board: int, same_node: bool) -> str:
        if same_node:
            return "local"
        if dst_board == self.board:
            return "intra"
        if config.SERVER_BOARD in (dst_board, self.board):
            return "server"
        return "inter"

    async def transit(self, dst_board: int, nbytes: int, same_node: bool = False) -> None:
        kind = self.link(dst_board, same_node)
        self.bytes_by_link[kind] += nbytes
        if not self.enabled or kind == "local":
            return
        if kind == "intra":
            delay = config.INTRA_BOARD_LATENCY_S + nbytes / config.LINK_BYTES_PER_S
        elif kind == "server":
            delay = config.SERVER_UPLINK_LATENCY_S + nbytes / config.LINK_BYTES_PER_S
        else:
            share = config.LINK_BYTES_PER_S / max(1, self.senders_on_board)
            delay = config.INTER_BOARD_LATENCY_S + nbytes / share
        await asyncio.sleep(delay)
