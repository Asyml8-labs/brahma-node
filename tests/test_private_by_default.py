# SPDX-License-Identifier: AGPL-3.0-only
"""Private by default, end to end (latency spec design rule 3; docs/security/private-by-default-audit.md).

A real token node in private mode runs next to real peers of every kind on loopback:

  node 2  a LAN member on the mesh key (heard first-hand)            inside the privacy scope
  node 3  an allowlisted federation peer the owner did not trust      outside
  node 4  a public-pool peer, even though the owner marked its key    outside
  node 5  an uncertified peer: a "LAN member" only another view names outside

Node 1 is a ShardNode with its real front (brahma-expertd, tests/frontkit.py): its chats run in
the front's Rust token loop (native/dataplane/src/chat/), which dials the experts' hosts itself
through its own data plane and applies each chat's privacy rule (chat/privacy.rs) to every row.
Node 1 pushes the front what it needs to (`chat_mesh`, hfengine.mesh_state): the registry's
routes, which list the outside peers first for every expert, and each host it has a verified
channel to, at that host's capturing server (the federated peers behind TLS with a pinned
certificate and a session, as the front dials them). So a row that skips the privacy rule has
somewhere to go, and the bytes land where this test reads them. Every peer hosts every expert;
node 1 hosts the E0s. (Paired devices attach to the front's devices hub, which this test does not
pair: tests/test_devices.py covers them.)

Node 1 then runs a private chat whose prompt carries a canary and the same chat again (a prefix
cache lookup in the front), and the keyed outside peers poll its telemetry over a session, as a
federated peer can.

How the capture works, and why not tcpdump: the front's client (Rust, rustls) and gRPC's C core
own their sockets, and the federation links are TLS, so a packet capture would hold ciphertext
with no key log to read it by (and needs root or user namespaces plus tcpdump, which the suite's
runner does not set up). The test records at the transport layer instead, in plaintext:

  * every peer's gRPC server (and node 1's own) runs a server interceptor that copies the raw
    bytes of each request it receives and each response it sends, before (de)serialisation:
    whatever node 1's front sends a peer arrives here, whichever process sent it;
  * every gRPC channel this process opens gets a client interceptor that records its target and
    the serialised requests, so an attempt at an address no test server owns is caught too;
  * Python sockets (socket.socket send/sendall/sendto/sendmsg: UDP beacons, HTTP, the front's
    control channel) record each write with both endpoints.

The outside peers' bytes must hold no canary string and no run of the canary's token ids (as
packed varints, int32, int64 or JSON text), and no activation-carrying RPC or prompt op may reach
them at all. The front's prefix cache (gen.rs PrefixCache) is K/V in RAM compared by token ids:
it names its entries by the caller's scope string, not by a hash of the prompt, and writes nothing
to disk, so there is no cache identifier to look for (the test checks the cached run reused
tokens, and that the front's status holds no canary). Positive controls show the capture sees
expert rows reach node 2 during the private chat and, once the private
checks are done, a mesh-mode chat's decode rows reach an outside peer through the same routes: the
front can dial them, and the capture would see it.
"""
import asyncio
import datetime
import json
import os
import socket
import struct
import time
from collections import defaultdict
from types import SimpleNamespace

import grpc
import pytest

from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from tinymodel import write_model
import hostkit

CANARY = "zq-CANARY-7f3e91b2-ULTRAMARINE-quokka-0x5eed"
SYSTEM = (f"You are the assistant of {CANARY}. Keep every answer about {CANARY} short; "
          "the notes below are private.")
INSIDE, OUTSIDE = ("node2",), ("node3", "node4", "node5")
K3, K4 = "33" * 32, "44" * 32
# RPCs and Control ops that carry hidden vectors, K/V, token ids or prompt text
ACTIVATION_METHODS = ("DispatchExpertBatch", "DispatchExpertStream", "VertexBlock")
PROMPT_OPS = {"prompt_open", "prompt_seed", "prompt_done", "chat_start", "chat_load", "chat_events",
              "chat_cancel", "run_session", "warm_experts", "generate", "speech_tts", "speech_stt",
              "vision_call"}
WINDOW = 12                                  # consecutive canary token ids that count as a leak
LAYERS, EXPERTS = 4, 4                       # 4 layers: mesh mode has middle layers to share


# -- the capture ---------------------------------------------------------------------------------

class Capture:
    """Everything sent, by destination label: (where, method, bytes)."""

    def __init__(self):
        self.sent: dict[str, list[tuple[str, str, bytes]]] = defaultdict(list)
        self.labels: dict[int, str] = {}         # port -> label
        self.channels: list[str] = []            # every gRPC target the process dialled
        self.unknown: list[tuple] = []
        self.pairs: set[tuple] = set()           # socketpair() ends: loopback TCP on Windows

    def label_port(self, port: int, label: str) -> None:
        self.labels[int(port)] = label

    def label_addr(self, addr, label: str) -> None:
        if addr:
            self.label_port(int(str(addr).rsplit(":", 1)[1]), label)

    def add(self, label: str, where: str, method: str, data) -> None:
        self.sent[label].append((where, method, bytes(data)))

    def by_target(self, target: str) -> str:
        try:
            return self.labels.get(int(target.rsplit(":", 1)[1]), "unknown")
        except (ValueError, IndexError):
            return "unknown"

    def mark(self) -> dict[str, int]:
        """Where each label's record stands now (to read what one step sent)."""
        return {lb: len(v) for lb, v in self.sent.items()}

    def since(self, label: str, mark: dict) -> list:
        return self.sent.get(label, [])[mark.get(label, 0):]

    # gRPC server side ------------------------------------------------------------------------
    def server(self, label: str, session_labels: dict | None = None):
        cap = self

        class Recorder(grpc.aio.ServerInterceptor):
            async def intercept_service(self, continuation, details):
                h = await continuation(details)
                if h is None:
                    return h
                method = details.method.rsplit("/", 1)[-1]
                md = dict(details.invocation_metadata or ())
                caller = (session_labels or {}).get(md.get("brahma-session"))
                deser, ser = h.request_deserializer, h.response_serializer

                def read(b):
                    cap.add(label, "server-in", method, b)          # bytes this peer received
                    return deser(b) if deser else b

                def write(m):
                    b = ser(m) if ser else m
                    if caller:
                        cap.add(caller, "server-out", method, b)    # bytes this server sent the caller
                    return b
                return h._replace(request_deserializer=read, response_serializer=write)
        return Recorder()

    # gRPC client side ------------------------------------------------------------------------
    def client_interceptors(self, target: str) -> list:
        cap, label = self, self.by_target(target)

        def note(details, request):
            m = details.method.decode() if isinstance(details.method, bytes) else str(details.method)
            data = request.SerializeToString() if hasattr(request, "SerializeToString") else b""
            cap.add(cap.by_target(target), "client", m.rsplit("/", 1)[-1], data)

        async def each(it, details):
            if hasattr(it, "__aiter__"):
                async for r in it:
                    note(details, r)
                    yield r
            else:
                for r in it:
                    note(details, r)
                    yield r

        class UU(grpc.aio.UnaryUnaryClientInterceptor):
            async def intercept_unary_unary(self, cont, details, request):
                note(details, request)
                return await cont(details, request)

        class US(grpc.aio.UnaryStreamClientInterceptor):
            async def intercept_unary_stream(self, cont, details, request):
                note(details, request)
                return await cont(details, request)

        class SU(grpc.aio.StreamUnaryClientInterceptor):
            async def intercept_stream_unary(self, cont, details, it):
                return await cont(details, each(it, details) if it is not None else it)

        class SS(grpc.aio.StreamStreamClientInterceptor):
            async def intercept_stream_stream(self, cont, details, it):
                return await cont(details, each(it, details) if it is not None else it)
        if label == "unknown":
            self.unknown.append(("grpc", target))
        return [UU(), US(), SU(), SS()]

    def install(self, monkeypatch) -> None:
        cap = self
        insecure, secure = grpc.aio.insecure_channel, grpc.aio.secure_channel

        def insecure_channel(target, options=None, compression=None, interceptors=None):
            cap.channels.append(target)
            return insecure(target, options=options, compression=compression,
                            interceptors=list(interceptors or []) + cap.client_interceptors(target))

        def secure_channel(target, credentials, options=None, compression=None, interceptors=None):
            cap.channels.append(target)
            return secure(target, credentials, options=options, compression=compression,
                          interceptors=list(interceptors or []) + cap.client_interceptors(target))
        monkeypatch.setattr(grpc.aio, "insecure_channel", insecure_channel)
        monkeypatch.setattr(grpc.aio, "secure_channel", secure_channel)

        def wrap(name):
            orig = getattr(socket.socket, name)

            def sender(sock, data, *args, **kw):
                cap.on_socket(sock, data, args[-1] if name == "sendto" and args else None, name)
                return orig(sock, data, *args, **kw)
            monkeypatch.setattr(socket.socket, name, sender)
        for name in ("send", "sendall", "sendto"):
            wrap(name)
        orig_sendmsg = getattr(socket.socket, "sendmsg", None)      # Windows sockets have none

        def sendmsg(sock, buffers, *args, **kw):
            cap.on_socket(sock, b"".join(bytes(b) for b in buffers), None, "sendmsg")
            return orig_sendmsg(sock, buffers, *args, **kw)
        if orig_sendmsg is not None:
            monkeypatch.setattr(socket.socket, "sendmsg", sendmsg)
        orig_pair = socket.socketpair

        def socketpair(*args, **kw):
            a, b = orig_pair(*args, **kw)
            if a.family in (socket.AF_INET, socket.AF_INET6):      # Windows: asyncio's self-pipe is a TCP pair
                cap.pairs.update({a.getsockname(), b.getsockname()})
            return a, b
        monkeypatch.setattr(socket, "socketpair", socketpair)

    def on_socket(self, sock, data, addr, how) -> None:
        if sock.family not in (socket.AF_INET, socket.AF_INET6):
            return                                       # asyncio's self-pipe and other local pairs
        try:
            if sock.getsockname() in self.pairs and sock.getpeername() in self.pairs:
                return                                   # the same pair, made with loopback TCP (Windows)
        except OSError:
            pass
        ends = []
        for get in (sock.getsockname, sock.getpeername):
            try:
                ends.append(get())
            except OSError:
                pass
        if addr is not None:
            ends.append(addr)
        self._file(how, ends, bytes(data))

    def _file(self, how, ends, data: bytes) -> None:
        labels = {self.labels.get(int(e[1])) for e in ends if isinstance(e, tuple) and len(e) >= 2} - {None}
        if not labels:
            self.unknown.append((how, ends, data))
            return
        for lb in labels:
            if lb != "node1":
                self.add(lb, "socket", how, data)

    def relabel(self) -> None:
        """File again the socket writes made before their port had a label (a front's control
        channel opens before the front says where it listens)."""
        sockets = [u for u in self.unknown if u[0] != "grpc"]
        self.unknown = [u for u in self.unknown if u[0] == "grpc"]
        for how, ends, data in sockets:
            self._file(how, ends, data)


# -- what counts as derived from the canary ---------------------------------------------------------

def _id_encodings(ids: list[int]) -> list[bytes]:
    out = []
    for i in range(0, len(ids) - WINDOW + 1):
        w = ids[i:i + WINDOW]
        out += [struct.pack(f"<{WINDOW}i", *w), struct.pack(f"<{WINDOW}q", *w),
                ", ".join(map(str, w)).encode(), ",".join(map(str, w)).encode()]
        if all(t < 128 for t in w):
            out.append(bytes(w))                                       # packed varints
    return out


def _needles(tok) -> dict[str, list[bytes]]:
    words = [CANARY, CANARY.lower(), "7f3e91b2", "ULTRAMARINE-quokka"]
    ids = tok(CANARY, add_special_tokens=False).input_ids
    return {"canary text": [w.encode() for w in words] + [w.encode("utf-16-le") for w in words],
            "canary token ids": _id_encodings(list(ids))}


def _leaks(blobs: list[tuple[str, str, bytes]], needles: dict) -> list[str]:
    found = []
    for where, method, data in blobs:
        for kind, ns in needles.items():
            if any(n and n in data for n in ns):
                found.append(f"{kind} in {where} {method} ({len(data)} bytes)")
    return found


def _control_ops(blobs) -> set[str]:
    ops = set()
    for where, method, data in blobs:
        if method == "Control" and where in ("server-in", "client"):
            try:
                ops.add(pb.ControlRequest.FromString(data).op)
            except Exception:
                pass
    return ops


def _rows(blobs) -> int:
    """Expert rows in the DispatchExpertBatch requests among `blobs`."""
    n = 0
    for where, method, data in blobs:
        if method == "DispatchExpertBatch" and where == "server-in":
            b = pb.ExpertBatch.FromString(data)
            framed = sum(w.frame_rows for w in b.items)
            n += framed or sum(int(w.tensor.shape[0]) if len(w.tensor.shape) > 1 else 1 for w in b.items)
    return n


def _tls_identity(name: str):
    """A self-signed P-256 certificate for a federated peer's port: (key PEM, cert PEM, cert DER).
    The front's client accepts exactly the pinned DER (tls.rs PinnedVerifier); node 1's Python
    channels check it as their root under rpc.TLS_NAME."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(name)]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    return key_pem, cert.public_bytes(serialization.Encoding.PEM), cert.public_bytes(serialization.Encoding.DER)


# -- the mesh --------------------------------------------------------------------------------------

class FakeFederation:
    """What a node reads of membership.FederationFront on these paths: session keys and trust. The
    front stamps a live session's key on bridged calls; here the token stands for it."""

    def __init__(self, sessions: dict, trusted: set):
        self.sessions, self._trusted = sessions, trusted
        self.open_ops, self.rejected, self.refusals = set(), 0, []

    def session_key(self, md):
        return self.sessions.get(md.get("brahma-session"))

    def trusted(self, key):
        return key in self._trusted

    def mutual(self, key):
        return False


async def _node(cap, tmp, model_dir, nid, label, tls=None, session_labels=None):
    """A ShardNode on a gRPC server of its own whose every request is recorded under `label`;
    `tls` (key PEM, cert PEM) serves it behind TLS, as a federation port is."""
    from brahma.config import NodeConfig
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    server = grpc.aio.server(interceptors=[cap.server(label, session_labels)])
    if tls is not None:
        port = server.add_secure_port("127.0.0.1:0", grpc.ssl_server_credentials([tls]))
    else:
        port = server.add_insecure_port("127.0.0.1:0")
    cfg = NodeConfig(node_id=nid, port=port, emulate=False, data_dir=str(tmp / "data"), profile_disk_mb=1)
    node = ShardNode(cfg, RealSpec(model_dir))
    pb_grpc.add_ClusterMeshServiceServicer_to_server(node, server)
    await server.start()
    cap.label_port(port, label)
    return node, server, port


class Mesh:
    """Node 1 (with its front) and the peers named in `kinds`, wired as the module docstring says."""

    def __init__(self, tmp, cap, kinds=("lan", "federated", "public", "uncertified")):
        self.tmp, self.cap, self.kinds = tmp, cap, set(kinds)
        self.front = None
        self.nodes, self.servers = {}, []

    async def __aenter__(self):
        try:
            return await self._start()
        except BaseException:
            await self.__aexit__()
            raise

    async def _start(self):
        from frontkit import Front

        from brahma import rpc
        from brahma._native import HashRing, Tokenizer
        tmp, cap = self.tmp, self.cap
        md = write_model(tmp / "model", layers=LAYERS, experts=EXPERTS, name="Tiny Private")
        self.tok = Tokenizer(os.path.join(md, "tokenizer"))
        self.eids = [f"L{l}.E{e}" for l in range(LAYERS) for e in range(EXPERTS)]
        n1, s1, _ = await _node(cap, tmp, md, 1, "node1", session_labels={"tok-n3": "node3", "tok-n4": "node4"})
        self.n1, self.n1_server = n1, s1
        self.nodes[1], self.servers = n1, [s1]
        want = {2: "lan", 3: "federated", 4: "public", 5: "uncertified"}
        ports, certs = {}, {}
        for nid, kind in want.items():
            if kind in self.kinds:
                tls = None
                if kind in ("federated", "public"):
                    key_pem, cert_pem, der = _tls_identity(rpc.TLS_NAME)
                    tls, certs[nid] = (key_pem, cert_pem), (cert_pem, der)
                nd, s, p = await _node(cap, tmp, md, nid, f"node{nid}", tls=tls)
                self.nodes[nid], ports[nid] = nd, p
                self.servers.append(s)
        # Who is who, as node 1 sees it.
        now = time.time()
        members = {1: dict(n1.members[1])}
        n1.discovery.peers.clear()
        for nid, p in ports.items():
            kind = want[nid]
            m = {**self.nodes[nid].members[nid], "host": "127.0.0.1", "port": p}
            if kind == "lan":
                n1.discovery.peers[nid] = {"host": "127.0.0.1", "port": p, "last_seen": now}   # its beacons, heard here
            elif kind in ("federated", "public"):
                key = K3 if nid == 3 else K4
                m.update(key=key, rtt_ms=1.0)                                       # measured: not across a WAN
                if kind == "public":
                    m["public"] = True
                n1.federated[nid] = {**m, "expires": now + 3600}                    # a live handshake lease
                addr = f"127.0.0.1:{p}"
                await n1.peers.unpin(addr)
                cert_pem, der = certs[nid]
                n1.peers.pins[addr] = grpc.ssl_channel_credentials(root_certificates=cert_pem)
                n1.peers.pin_der[addr] = der                                        # what the front pins
                n1.peers.sessions[addr] = f"n1-session-{nid}"
            members[nid] = m
        n1.members = members
        n1.ring = HashRing({i: 1.0 for i in members})
        conf = {"peers": {K3: "127.0.0.1:1", K4: "127.0.0.1:1"}, "trusted": [K4]}   # node 4's key is marked
        n1.cfg.identity_home = str(tmp / "home1")
        n1._config = lambda: conf
        n1.federation = FakeFederation({"tok-n3": K3, "tok-n4": K4}, {K4})
        n1.identity = SimpleNamespace(key="11" * 32)
        n1.trust._keys_at = n1.trust._at = 0
        n1.discovery.apply = lambda p: None          # the members are the test's, not the front's beacons
        # The registry's routes, as node 1's coordinator answers routes_all: every outside peer first.
        outside = [n for n in (3, 4, 5) if n in self.nodes]
        self.routes = {}
        for v, eid in enumerate(self.eids):
            e = int(eid.rsplit("E", 1)[1])
            hosts = [1] if e == 0 else (outside + ([2] if 2 in self.nodes else [])) if e == 1 else outside
            self.routes[eid] = {"version": v + 1, "hosts": hosts or [1]}

        async def call_coordinator(op, *a, **kw):
            assert op == "routes_all", op
            return {k: dict(r) for k, r in self.routes.items()}
        n1.call_coordinator = call_coordinator
        # Node 1's front: its ports are node 1's.
        self.front = await Front(n1, str(tmp / "front1")).start()
        for k in ("listen", "federation", "quic"):
            cap.label_addr(self.front.server.hello.get(k), "node1")
        cap.label_addr(self.front.server.control.addr, "node1")
        cap.label_addr(self.front.server.bridge_addr, "node1")
        cap.relabel()
        # Every peer hosts every expert; node 1 hosts the E0s.
        for nid, nd in self.nodes.items():
            if nid != 1:
                await hostkit.place(nd, self.eids)
        await hostkit.place(n1, [e for e in self.eids if e.endswith(".E0")])
        await self._front_ready()
        return self

    async def _front_ready(self):
        """The front hosts node 1's E0s and has the model open."""
        srv = self.front.server
        want = {e for e in self.eids if e.endswith(".E0")}
        end = time.monotonic() + 30
        while True:
            srv.kick.set()
            serving = set(getattr(srv, "serving", ()) or ())
            if want <= serving:
                break
            assert time.monotonic() < end, f"the front did not take node 1's experts: {serving}"
            await asyncio.sleep(0.1)
        await self.n1.engine.load()

    async def __aexit__(self, *exc):
        n1 = self.n1 if hasattr(self, "n1") else None
        sync = n1.__dict__.get("_mesh_sync") if n1 is not None else None
        if sync is not None:
            sync.cancel()
            try:
                await sync
            except BaseException:
                pass
        if self.front is not None:
            await self.front.stop()
        for s in self.servers:
            await s.stop(0)
        for nd in self.nodes.values():
            await nd.peers.close()
            nd.pool.shutdown(wait=False, cancel_futures=True)

    def chat(self, question: str):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]

    async def ask(self, question: str, mode: str | None = None, **kw):
        """A chat in the node's default privacy mode, or in `mode` when the caller names one."""
        if mode is not None:
            kw["privacy_mode"] = mode
        return await self.n1.engine.generate(messages=self.chat(question), max_new=4, temperature=0,
                                             cache_scope="acct-1", **kw)

    async def pushed(self) -> dict:
        """What node 1 tells its front about the mesh now (and the front takes it)."""
        from brahma.hfengine import mesh_state
        state = await mesh_state(self.n1)
        r = await self.front.server.control.request(state, timeout=10)
        assert r.get("ok"), r
        return state


async def _poll_telemetry(addr: str, token: str) -> dict:
    """A keyed peer reading node 1's telemetry over its session, as federation allows."""
    ch = grpc.aio.insecure_channel(addr)
    try:
        r = await pb_grpc.ClusterMeshServiceStub(ch).Control(pb.ControlRequest(op="telemetry", json="{}"),
                                                             metadata=(("brahma-session", token),), timeout=10)
        assert r.ok, r.error
        return json.loads(r.json)
    finally:
        await ch.close()


def _outside_report(cap, needles, mark=None) -> dict:
    out = {}
    for lb in OUTSIDE:
        blobs = cap.since(lb, mark) if mark is not None else cap.sent.get(lb, [])
        out[lb] = {"leaks": _leaks(blobs, needles),
                   "activation_rpcs": sorted({m for _, m, _ in blobs if m in ACTIVATION_METHODS}),
                   "prompt_ops": sorted(_control_ops(blobs) & PROMPT_OPS)}
    return out


def _clean(report: dict) -> bool:
    return all(not v["leaks"] and not v["activation_rpcs"] and not v["prompt_ops"] for v in report.values())


# -- the tests ------------------------------------------------------------------------------------

def test_nothing_derived_from_a_private_prompt_reaches_a_peer_outside_the_scope(tmp_path, monkeypatch):
    cap = Capture()
    cap.install(monkeypatch)

    async def run():
        async with Mesh(tmp_path, cap) as mesh:
            n1, n2 = mesh.n1, mesh.nodes[2]
            assert sorted(n1.trust.untrusted()) == [3, 4, 5]
            pushed = await mesh.pushed()
            n1_addr = f"127.0.0.1:{n1.cfg.port}"
            served2 = n2.served
            # 1. a private chat
            first = await mesh.ask(f"Who is {CANARY}?")
            lan_rows_first = n2.served - served2
            telemetry = {lb: await _poll_telemetry(n1_addr, tok) for lb, tok in (("node3", "tok-n3"),
                                                                                   ("node4", "tok-n4"))}
            # 2. the same chat again: a prefix cache lookup in the front, and a second question
            second = await mesh.ask(f"Who is {CANARY}?")
            third = await mesh.ask(f"And where does {CANARY} live?")
            telemetry_after = {lb: await _poll_telemetry(n1_addr, tok) for lb, tok in (("node3", "tok-n3"),
                                                                                         ("node4", "tok-n4"))}
            status = await mesh.front.status()
            private_done = cap.mark()
            # 3. control: a mesh-mode chat with no canary may send decode rows to an outside peer
            mesh_mode = await mesh.ask("Count to ten, please.", mode="mesh")
            return (pushed, first, second, third, telemetry, telemetry_after, n2.served - served2, lan_rows_first,
                    status, private_done, mesh_mode, mesh.tok)
    (pushed, first, second, third, telemetry, telemetry_after, lan_rows, lan_rows_first,
     status, private_done, mesh_mode, tok) = asyncio.run(run())

    # The front was told where every outside peer is, except the uncertified one (no verified
    # channel), so only its own privacy rule kept rows from nodes 3 and 4.
    hosts = {h["id"]: h for h in pushed["hosts"]}
    assert sorted(hosts) == [2, 3, 4], hosts
    assert hosts[2]["trusted"] and not hosts[3]["trusted"] and not hosts[4]["trusted"]
    assert hosts[3]["cert"] and hosts[4]["cert"] and not hosts[3]["wan"] and not hosts[4]["wan"]
    assert all(r["hosts"][:1] != [2] for r in pushed["routes"] if r["hosts"] != [1])     # outside peers first

    # Nothing derived from the prompt reached a peer outside the scope.
    needles = _needles(tok)
    report = {lb: v for lb, v in _outside_report(cap, needles).items()}
    private_report = {lb: {"leaks": _leaks(cap.sent.get(lb, [])[:private_done.get(lb, 0)], needles),
                           "activation_rpcs": sorted({m for _, m, _ in cap.sent.get(lb, [])[:private_done.get(lb, 0)]
                                                      if m in ACTIVATION_METHODS}),
                           "prompt_ops": sorted(_control_ops(cap.sent.get(lb, [])[:private_done.get(lb, 0)])
                                                & PROMPT_OPS)}
                      for lb in OUTSIDE}
    assert _clean(private_report), private_report
    assert not any(v["leaks"] or v["prompt_ops"] for v in report.values()), report     # the mesh chat: rows only
    for t in (*telemetry.values(), *telemetry_after.values()):
        for gone in ("experts", "resident", "tokens_prefilled", "tokens_generated", "performance"):
            assert gone not in t, gone
    assert CANARY not in json.dumps(status) and "7f3e91b2" not in json.dumps(status)
    # and every byte went to a peer this test runs
    assert not cap.unknown, [u[:2] for u in cap.unknown[:5]]
    assert all(cap.by_target(t) != "unknown" for t in cap.channels), cap.channels

    # The requests were private and computed only inside the scope.
    for r in (first, second, third):
        p = r["privacy"]
        assert p["mode"] == "private" and set(p["nodes"]) <= {1, 2} and p["max_untrusted_share"] == 0.0, p
        assert p["local_fallback_rows"] > 0, p                                # E2, E3: only outside copies
        assert p["untrusted_operators"] == 0 and p["unanswered_untrusted_rows"] == 0, p
    assert second["cached_tokens"] > 0, second                                # the same chat hit the cache

    # Positive controls: the capture sees what is allowed to leave, where it goes.
    assert lan_rows_first > 0 and lan_rows > 0, "no expert rows reached the LAN member"
    assert _rows(cap.sent["node2"][:private_done["node2"]]) > 0, \
        "the capture did not see the private chat's rows reach the LAN member"
    assert 2 in first["privacy"]["nodes"], first["privacy"]
    # and a chat that allows outside peers reaches them through the same routes
    assert mesh_mode["privacy"]["mode"] == "mesh"
    outside_rows = sum(_rows(cap.since(lb, private_done)) for lb in ("node3", "node4"))
    assert outside_rows > 0 and mesh_mode["privacy"]["untrusted_operators"] > 0, mesh_mode["privacy"]
    assert not cap.since("node5", private_done), "the uncertified peer got work it has no verified channel for"


@pytest.mark.parametrize("only", ["public", "uncertified"])
def test_with_only_a_public_or_uncertified_peer_online_the_request_stays_here(tmp_path, monkeypatch, only):
    cap = Capture()
    cap.install(monkeypatch)
    nid = 4 if only == "public" else 5

    async def run():
        async with Mesh(tmp_path, cap, kinds=(only,)) as mesh:
            n1 = mesh.n1
            assert n1.trust.untrusted() == {nid}
            for v, eid in enumerate(mesh.eids):
                mesh.routes[eid] = {"version": 100 + v, "hosts": [nid]}          # every expert: only that peer has it
            pushed = await mesh.pushed()
            r = await mesh.ask(f"Who is {CANARY}?")
            r2 = await mesh.ask(f"Who is {CANARY}? Once more.")
            return pushed, r, r2, mesh.nodes[nid].served, mesh.tok
    pushed, r, r2, served, tok = asyncio.run(run())
    label = f"node{nid}"
    # the public peer is in the front's view (its pinned channel), the uncertified one is not
    assert [h["id"] for h in pushed["hosts"]] == ([nid] if only == "public" else [])
    report = _outside_report(cap, _needles(tok))
    assert _clean({label: report[label]}), report[label]
    assert not cap.unknown, [u[:2] for u in cap.unknown[:5]]
    for res in (r, r2):
        p = res["privacy"]
        assert res["text"] is not None and res["new_tokens"] > 0 and p["mode"] == "private", res
        assert set(p["nodes"]) <= {1} and p["max_untrusted_share"] == 0.0, p
        assert p["local_fallback_rows"] > 0 and p["untrusted_operators"] == 0, p
    assert served == 0
