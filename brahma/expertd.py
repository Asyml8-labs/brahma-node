# SPDX-License-Identifier: AGPL-3.0-only
"""brahma-expertd: the node's gRPC front (native/dataplane, Rust), one child process per node.

The Rust node runtime, phase 1 (gRPC server and Control dispatch): the child owns the node's gRPC
ports, the LAN port (mesh-CA mutual TLS, or plaintext on loopback / --insecure-lan without a mesh
key) and the federation port (the identity-bound certificate federated peers pin). It serves the
expert data plane natively, from memory-mapped expert files on a pool of compute threads that never
wait on this interpreter's GIL, and enforces the trust gate: which callers may call which methods
and ops (server.rs). Everything it does not serve yet (Control ops, VertexBlock, the store RPCs,
expert items it does not host) it sends back to this process over the BRIDGE: one
loopback gRPC port (127.0.0.1, any port) that only the child can call, since every call must carry
the HMAC of this start's control secret (BridgeGate). The bridge is temporary: it shrinks with each
phase of the port and is deleted in phase 6.

The child owns the hosted set and the expert files (hosting.rs): it serves host_experts, pull_expert,
drop_expert, release_expert, expert_checksum and expert_digest itself, checks files against the
release, and tells this node each change (bridge op `front_hosted`; status `hosting_gen` catches a
lost one), which keeps a copy for its own compute. The node pushes its hosting settings (op
`hosting`; the first push after a start also hands over its hosted set). What stays in Python for
now: placement policy and every bridged handler (the expert precision `set` carries is planned by
native/dataplane/src/precision.rs, in process). On a coordinator the child also runs the routing registry, lease keeping and the
two-phase expert moves (coordinator.rs; Coordinator.attach starts it, op `coordinator`). The node tells the child which experts to serve, from which file and at which
precision (and, for a model that clamps its SwiGLU such as DeepSeek-V4, its arch.swiglu_limit), over the
child's control channel (`set`), its membership and federation settings
(`membership`, membership.py: the child runs discovery, the LAN mesh, the federation handshake and
its sessions, the public pool and the relays) and where the bridge listens (`bridge`), and pushes all
of it again after a restart. The channel is loopback TCP on every platform, on a port the child picks and
reports in its ready line. A fresh random secret per start reaches the child on its stdin (never
argv, which other local users can read), and every connection must answer the child's challenge
with an HMAC of it before any request is read. The node keeps the child's stdin open: when the node
dies, however it ends, the child sees EOF and exits.

The child is started before the node object (run_node, `ExpertServer.spawn`): the LAN port is taken
first, so a refused port leaves nothing half started, and the beacon carries the port it got. When
the child crashes it is restarted with backoff on the same ports (the node's ports are closed
meanwhile); after RESTART_LIMIT crashes in RESTART_WINDOW_S the node stops.

`auto` and `native` differ only in this node's own experts: under `auto` its token engine computes
them in-process (the fast path, no hop; AWS round 5 measured native 4-34% slower on a node that
hosts the whole model), under `native` they go to its own port like any host's. A node whose expert
precision the child cannot serve (native_ok) hosts nothing there: every expert item crosses the
bridge and this process computes it.

Expert files are the `brahma-expert` v1 format of brahma/expert_format.py (the one specification;
the Rust reader follows its checks). The child maps the node's own hosted copy
(`experts.path(eid)`, often a hard link to the model's file). Only when the node holds an expert
without that file (weights that came from elsewhere) does it write one under `<node dir>/expertd/`
from the exact weights.
"""
from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import os
import secrets
import socket
import sys
import time
import types

import grpc
import torch

from . import blueprint, importweb
from . import kernels, version
from . import expert_format as EF
from . import weights
from .osplat import available_gb
from .generated import cluster_mesh_pb2_grpc as pb_grpc
from .controlclient import CONTROL_ADDR, SECRET_BYTES, Control, bridge_token, child_env
from .config import node_names
from .privatefile import brahma_home
from .rpc import (BRIDGE_HEADER, CHANNEL_OPTIONS, LISTENER_HEADER, SESSION_HEADER, SESSION_KEY_HEADER,
                  refuse_handler)

log = logging.getLogger("brahma.expertd")

NATIVE_PRECISIONS = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16", torch.int8: "int8",
                     **{g: g for g in kernels.GGML_DTYPES}}


def _normalize_expert_key_for_profile_key(eid: str) -> str:
    """Normalize an expert id to its profile key for lookup: strip any '<slug>:' prefix and convert 'L3.E7' -> '3.7'."""
    # Strip prefix if present (e.g., 'L3.E7' stays 'L3.E7', 'slug:L3.E7' becomes 'L3.E7')
    if ':' in eid:
        eid = eid.rsplit(':', 1)[1]
    # Convert 'L3.E7' -> '3.7'
    if eid.startswith('L') and '.' in eid:
        rest = eid[1:]  # remove leading 'L'
        parts = rest.split('.')
        if len(parts) == 2 and parts[0].isdigit():
            # Handle both "L0.0" and "L0.E0" formats
            second_part = parts[1]
            if second_part.startswith('E') and second_part[1:].isdigit():
                return f"{parts[0]}.{second_part[1:]}"
            elif second_part.isdigit():
                return f"{parts[0]}.{second_part}"
    return eid


def _build_freq_map(profile: dict[str, float]) -> dict[str, float]:
    """Build a frequency map with normalized keys from the profile."""
    freq_map = {}
    for k, v in profile.items():
        norm_k = _normalize_expert_key_for_profile_key(k)
        freq_map[norm_k] = v
    return freq_map


def load_order(ids: list[str], profile: dict[str, float] | None) -> list[str]:
    """Return ids sorted by descending profile frequency, ties and unprofiled after original order.

    With None or an all-zero profile, return a copy of ids unchanged.
    """
    if profile is None:
        return list(ids)
    total = sum(profile.values())
    if total <= 0:
        return list(ids)

    freq_map = _build_freq_map(profile)

    # Compute scores for sorting: (-frequency, original_index)
    indexed = []
    for i, eid in enumerate(ids):
        key = _normalize_expert_key_for_profile_key(eid)
        freq = freq_map.get(key, 0.0)
        indexed.append((eid, -freq, i))

    # Stable sort by (-frequency, original_index)
    indexed.sort(key=lambda x: (x[1], x[2]))
    return [eid for eid, _, _ in indexed]


def resident_share(serving: set[str], profile: dict[str, float] | None) -> float:
    """Return sum of profile frequency over serving experts / total, 0.0 without a profile."""
    if profile is None:
        return 0.0
    total = sum(profile.values())
    if total <= 0:
        return 0.0

    freq_map = _build_freq_map(profile)

    served_sum = 0.0
    for eid in serving:
        key = _normalize_expert_key_for_profile_key(eid)
        served_sum += freq_map.get(key, 0.0)
    return served_sum / total
RESTART_LIMIT = 5                 # crashes within RESTART_WINDOW_S before the node gives up on it
RESTART_WINDOW_S = 120.0
READY_TIMEOUT_S = 15.0
SYNC_INTERVAL_S = 1.0
# A set loads the node's whole hosted set: reading (and quantizing) a large host's quarter of a
# 1T model takes minutes. The client waits for it; brahma-expertd runs one load at a time, so a
# repeat after a timeout would only queue behind it.
SET_TIMEOUT_S = 3600.0
WARM_SHARE = 0.8                  # of the memory free at load: experts that run from their files are read into it
WEDGED_STRIKES = 3                # status rounds in a row that fail before a live child is restarted


class BridgeGate(grpc.aio.ServerInterceptor):
    """The bridge port's only check: a call must carry this start's bridge token (bridge_token),
    which only the child knows. The trust gate itself ran in the child, which issues and checks
    federated sessions too: a federation call that names a session the child does not hold (it
    stamps a live one's key, SESSION_KEY_HEADER) is refused here as well."""

    def __init__(self, server: "ExpertServer"):
        self.server = server

    async def intercept_service(self, continuation, details):
        handler = await continuation(details)
        if handler is None:
            return handler
        md = dict(details.invocation_metadata or ())
        token = self.server.token
        if not token or not hmac.compare_digest(str(md.get(BRIDGE_HEADER, "")), token):
            return refuse_handler(handler, grpc.StatusCode.UNAUTHENTICATED, "not the node's front")
        if md.get(LISTENER_HEADER) == "federation" and SESSION_HEADER in md and SESSION_KEY_HEADER not in md:
            return refuse_handler(handler, grpc.StatusCode.PERMISSION_DENIED,
                                  "federation: no session, say peer_hello first")
        return handler


def listen_address(host: str) -> str:
    """`host` as the child takes it (an IP literal; IPv6 in brackets): a name is resolved here."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            ip = ipaddress.ip_address(socket.getaddrinfo(host, None)[0][4][0])
        except (OSError, IndexError, ValueError) as e:
            raise SystemExit(f"cannot listen on {host!r}: {e}")
    return f"[{ip}]" if ip.version == 6 else str(ip)


class ExpertServer:
    """Spawns, feeds and supervises one node's brahma-expertd, and serves its bridge."""

    def __init__(self, cfg, node_dir: str | None, binary: str, threads: int = 0, quic: bool = True):
        self.cfg, self.binary = cfg, binary
        self.threads, self.quic = threads, quic
        self.dir = os.path.join(node_dir, "expertd") if node_dir else None    # None: no node (bare)
        if self.dir:
            os.makedirs(self.dir, mode=0o700, exist_ok=True)
            os.chmod(self.dir, 0o700)
        self.node = None                             # the ShardNode, once built (serve)
        self.native = False                          # it hosts this node's experts (native_ok)
        self.proc: asyncio.subprocess.Process | None = None
        self.control: Control | None = None
        self.token: str | None = None                # what bridged calls carry (this start's)
        self.bridge: grpc.aio.Server | None = None
        self.bridge_addr: str | None = None
        self.on_fatal = None                         # () -> None: it crashed too often (run_node stops)
        self.hello: dict = {}
        self.compat_error: str | None = None               # why other apps can't connect while that is on (push_compat)
        self.ready = False
        self.gave_up = False
        self.crashes: list[float] = []
        self.restarts = 0
        self.synced: dict[str, tuple] = {}
        self.serving: set[str] = set()
        self._sent_membership: dict | None = None
        self._sent_hosting: dict | None = None
        self._last_profile: dict[str, float] | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.sync_errors: dict[str, str] = {}
        self.kick = asyncio.Event()
        self.last_status: dict | None = None         # the child's counters, refreshed each sync round
        self._tasks: list[asyncio.Task] = []
        self._stopping = False
        self._strikes = 0                            # status rounds in a row that failed (wedged())
        self._lookup_key: frozenset | None = None
        self._lookup: dict[str, tuple[str, str | None]] = {}
        self._dashboard: dict | None = None          # the dashboard op as last answered: sent again after a restart
        self._listening: int | None = None           # the dashboard's live view listeners (dashboard_listening)
        self.on_dashboard = None                     # (port) -> None: a restarted child serves it on another port
        self._team: dict | None = None               # the team op as last sent: sent again after a restart

    @classmethod
    async def bare(cls, binary: str) -> ExpertServer:
        """A brahma-expertd with no node behind it (a loopback port nothing calls, and its control
        channel): the dashboard's front for a coordinator whose node has none (tests, stand-ins).
        Not supervised; stop() ends it."""
        cfg = types.SimpleNamespace(node_id=0, host="127.0.0.1", bind_host=None, port=0, insecure_lan=False,
                                    cluster_key=None, federation_port=0, identity_home=None)
        srv = cls(cfg, None, binary, threads=1, quic=False)
        try:
            await srv._spawn()
        except BaseException:
            await srv.stop()
            raise
        return srv

    # -- process -------------------------------------------------------------------
    def _argv(self) -> list[str]:
        cfg = self.cfg
        host = listen_address(cfg.bind_host or cfg.host)
        argv = [self.binary, "--listen", f"{host}:{cfg.port}", "--control", CONTROL_ADDR]
        if cfg.insecure_lan:
            argv.append("--insecure-lan")
        if self.threads:
            argv += ["--threads", str(self.threads)]
        if self.quic and cfg.cluster_key:
            argv += ["--quic", f"{host}:0"]
        fed = self._federation_files()
        if fed:
            bind = listen_address(cfg.federation_bind or cfg.bind_host or cfg.host)
            argv += ["--federation", f"{bind}:{cfg.federation_port}", "--fed-cert", fed[0], "--fed-key", fed[1]]
        if getattr(cfg, "chat_placement", "on") == "off":       # the front places chats (chatplace.rs)
            argv += ["--chat-placement", "off"]
        return argv + chat_args(cfg)

    def _federation_files(self) -> tuple[str, str] | None:
        """The node's identity-bound TLS files, which federated peers pin, when it federates."""
        cfg = self.cfg
        home = getattr(cfg, "identity_home", None)
        if not home or not cfg.federation_port:
            return None
        from . import identity
        identity.tls_material(identity.load_or_create(home), home)       # made once, kept
        return os.path.join(home, identity.TLS_CERT_FILE), os.path.join(home, identity.TLS_KEY_FILE)

    def _membership(self):
        """The node's Membership (membership.py); None for a stand-in node."""
        from .membership import Membership
        m = getattr(self.node, "discovery", None)
        return m if isinstance(m, Membership) else None

    async def push_membership(self) -> None:
        """The node's record, unicast peers, LAN mesh and federation settings (op `membership`): the
        first push starts the child's discovery, LAN mesh and federation, later ones update them."""
        m = self._membership()
        if self.control is None or m is None:
            return
        req = m.request()
        if req == self._sent_membership:
            return
        r = await self.control.request(req, timeout=10.0)
        if not r.get("ok"):
            raise RuntimeError(f"brahma-expertd refused the membership: {r.get('error')}")
        self._sent_membership = req
        lan = r.get("lan")
        if m.lan and lan != "on" and getattr(self.node, "lanmesh", None) is not None:
            self.node.lanmesh = None                 # a port taken, multicast refused: the node runs on without it

    async def push_compat(self) -> str | None:
        """Turn the OpenAI- and Ollama-style API on or off, as the config says (op `compat`,
        chatapi/compat.rs): on 127.0.0.1 only. -> why it is not serving, or None. The node runs on
        without it when another program holds the port."""
        from .version import __version__
        on = getattr(self.cfg, "compat_api", "off") == "on"
        r = await self.control.request({"op": "compat", "version": __version__,
                                        "addr": f"127.0.0.1:{self.cfg.compat_port}" if on else None}, timeout=10.0)
        self.compat_error = None if r.get("ok") else str(r.get("error"))
        if self.compat_error:
            log.warning("other apps can't reach this node: %s", self.compat_error)
        return self.compat_error

    async def push_knowledge(self, forget: bool = False) -> None:
        """Read finished chats for facts or stop now, as the config says (op `knowledge`,
        chat/knowledge.rs); `forget` empties the store first. A restarted child has it from its flags."""
        r = await self.control.request({"op": "knowledge", "on": self.cfg.knowledge == "on", "forget": forget},
                                       timeout=30.0)
        if not r.get("ok"):
            raise RuntimeError(f"brahma-expertd refused the knowledge settings: {r.get('error')}")

    async def push_hosting(self) -> None:
        """The node's hosting settings (op `hosting`, hosting.rs). The first push after a start also
        carries the node's hosted set, which the child takes as its own; its answer is the set."""
        hs = getattr(self.node, "hosting_settings", None)
        if self.control is None or hs is None:
            return
        req = {"op": "hosting", **hs()}
        if req == self._sent_hosting:
            return
        first = self._sent_hosting is None
        r = await self.control.request({**req, "hosted": dict(self.node.hosted)}, timeout=10.0)
        if not r.get("ok"):
            raise RuntimeError(f"brahma-expertd refused the hosting settings: {r.get('error')}")
        self._sent_hosting = req
        if first:
            self.node.hosting_gen = 0                       # a new child counts its generations from 0
        await self.node._hosting_changed(r)

    async def resync_hosted(self, gen) -> None:
        """The child's hosted set moved on (its status `hosting_gen`) without this node hearing of it
        (a lost front_hosted): read it again."""
        if self.control is None or self.node is None or gen is None or gen == getattr(self.node, "hosting_gen", 0):
            return
        r = await self.control.request({"op": "hosted"}, timeout=5.0)
        if r.get("ok"):
            await self.node._hosting_changed(r)

    def _devices(self) -> dict | None:
        """The child's devices hub settings (docs/devices.md, docs/node-https.md); None while the
        devices port is off."""
        c = self.node.cfg
        if not getattr(c, "devices_port", 0):
            return None
        home = c.devices_home or brahma_home()
        d = {"port": int(c.devices_port), "bind": c.devices_bind or c.bind_host or c.host or "", "home": home,
             "node_id": int(self.node.node_id or 0), "version": version.__version__,
             "browser_dir": os.path.join(os.path.dirname(__file__), "devices", "browser")}
        names = node_names(c.node_api, c.node_domain)
        if names:
            d["https"] = {"api": names[0], "domain": names[1], "tls_port": int(c.devices_tls_port or 0),
                          "identity_home": c.identity_home or home}
        return d

    async def push_devices(self) -> dict | None:
        """Open the child's devices port (paired phones and tablets; it stays open for the child's
        life) -> the hub's stats, or None while the port is off. RuntimeError with the child's reason
        when it cannot open."""
        if self.control is None or self.node is None:
            return None
        d = self._devices()
        if d is None:
            return None
        r = await self.control.request({"op": "devices", **d}, timeout=15.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or "the devices port could not open")
        return r

    async def spawn(self) -> None:
        """The first start, before the node is built: takes the node's ports. SystemExit with the
        child's reason when it cannot (a taken federation port, no mesh key off loopback)."""
        try:
            await self._spawn()
        except RuntimeError as e:
            await self.stop()
            raise SystemExit(f"node {self.cfg.node_id}: {e}")

    async def _spawn(self) -> None:
        env = child_env()
        if self.cfg.cluster_key:
            env["BRAHMA_CLUSTER_KEY"] = self.cfg.cluster_key
        else:
            env.pop("BRAHMA_CLUSTER_KEY", None)
        self._close_stdin()
        secret = secrets.token_bytes(SECRET_BYTES)          # a new one each start
        self.proc = await asyncio.create_subprocess_exec(*self._argv(), stdin=asyncio.subprocess.PIPE,
                                                         stdout=asyncio.subprocess.PIPE, stderr=None, env=env)
        # the secret, then stdin stays open: its EOF tells the child this node is gone
        try:
            self.proc.stdin.write(secret.hex().encode() + b"\n")
            await self.proc.stdin.drain()
        except OSError:
            pass                                            # it died at once: the ready line says how
        line = await asyncio.wait_for(self.proc.stdout.readline(), READY_TIMEOUT_S)
        try:
            info = json.loads(line or b"{}")
        except ValueError:
            info = {}
        if not info.get("ready") or not info.get("control"):
            why = info.get("error") if isinstance(info.get("error"), str) else await self._why_exited(line)
            raise RuntimeError(f"brahma-expertd did not start: {why}")
        self.token = bridge_token(secret)
        self.control = Control(info["control"], secret)
        self.hello = await self.control.request({"op": "hello"})
        port = self._port_of(self.hello.get("listen"))
        if port != self.cfg.port:
            if self.cfg.port:
                log.warning("node %d: LAN port %d is taken; listening on %d (peers learn it from the beacon)",
                            self.cfg.node_id, self.cfg.port, port)
            self.cfg.port = port
            if self.node is not None:
                self.node.discovery.update_info(port=port)
                me = self.node.members.get(self.node.node_id)
                if me is not None:
                    me["port"] = port
        self.synced = {}
        self._sent_membership = self._sent_hosting = None
        if self.node is not None:
            await self._feed()
        log.info("node %d: brahma-expertd pid %d on %s (federation %s, quic %s, %s threads, compute %s)",
                 self.cfg.node_id, self.proc.pid, self.hello.get("listen"), self.hello.get("federation"),
                 self.hello.get("quic"), self.hello.get("threads"), self.hello.get("compute"))

    async def _feed(self) -> None:
        """Everything the child needs from the node, after a start: the bridge, the dashboard port,
        the membership, the hosted set and the paired devices."""
        if self.bridge_addr:
            r = await self.control.request({"op": "bridge", "addr": self.bridge_addr})
            if not r.get("ok"):
                raise RuntimeError(f"brahma-expertd refused the bridge: {r.get('error')}")
        await self.push_senses()                            # before the chat page can ask for a voice
        await self.restore_dashboard()
        await self.push_compat()                            # other apps on this machine, when turned on
        await self.push_membership()                        # after the bridge: the child tells the node
        feed_receipts = getattr(self.node, "_feed_receipts", None)
        if feed_receipts is not None:
            await feed_receipts()                           # the signed work log (receipts.rs)
        await self.node.push_store()                        # its hexastore slice, the ring, the members
        coord = getattr(self.node, "coordinator", None)
        if coord is not None and coord.attached:
            await coord.attach()                            # a restarted child: its registry from disk
        await self.push_hosting()                           # before `set`: the child owns the hosted set
        await self.sync()
        self.ready = True
        self._advertise()                                   # with ready: never ready with no QUIC port shown
        try:
            await self.push_devices()
        except RuntimeError as e:
            log.error("devices: %s", e)                     # the node runs on without its devices port

    async def serve(self, node) -> None:
        """Attach the built node: open the bridge, feed the child, start supervising it."""
        self.node = node
        self.loop = asyncio.get_running_loop()
        self.native = native_ok(node) is None
        m = self._membership()
        if m is not None:
            m.kick = self.kick.set                          # a record or peer change goes out at once
        server = grpc.aio.server(options=CHANNEL_OPTIONS, interceptors=[BridgeGate(self)])
        pb_grpc.add_ClusterMeshServiceServicer_to_server(node, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        self.bridge, self.bridge_addr = server, f"127.0.0.1:{port}"
        await self._feed()
        self._tasks = [asyncio.ensure_future(self._supervise()), asyncio.ensure_future(self._sync_loop())]

    # -- the dashboard port (native/dataplane/src/dashfront.rs) --------------------------
    async def serve_dashboard(self, addr: str, port: int, home: str, secret: str | None = None,
                              members_mesh: bool = False) -> dict:
        """Control op `dashboard`: the child serves the 127.0.0.1 dashboard on `port` (any free one
        when it is taken) in front of the Python dashboard at `addr`, with the launch key `secret`
        (a new one when None), published under `home`/run. The chat (POST /api/chat) runs there
        on the node's token loop; `members_mesh`: the owner lets member accounts chat in mesh
        privacy mode. -> {port, secret}."""
        req = {"op": "dashboard", "addr": addr, "port": int(port), "home": home,
               "members_mesh": bool(members_mesh)}
        if secret:
            req["secret"] = secret
        if self.node is None:                                # `bare`: nothing has fed it
            await self.push_senses()
        return await self._send_dashboard(req)

    async def dashboard_listening(self, lens: int | None) -> None:
        """Control op `dashboard_listening`: who listens on the dashboard's live view now (None:
        nobody; else the deepest logit lens asked for). While anyone does, the Rust chat's events
        come back over the bridge (`front_activity`). Sent again after a restart."""
        self._listening = lens
        if self.control is not None and self._dashboard is not None:
            await self.control.request({"op": "dashboard_listening", "lens": lens}, timeout=5.0)

    async def restore_dashboard(self) -> None:
        """After a restart: the dashboard port again, on the same port with the same launch key, so
        open pages and the CLI keep working (a moved port goes to on_dashboard)."""
        if self._dashboard is None:
            return
        try:
            await self._send_dashboard(self._dashboard)
            if self._listening is not None:
                await self.dashboard_listening(self._listening)
        except Exception as e:
            log.warning("node %d: brahma-expertd did not take the dashboard port back: %s", self.cfg.node_id, e)
            return
        if self._team is not None:                    # the license as it is now
            try:
                await self.serve_team(self._team["home"])
            except Exception as e:
                log.warning("node %d: the team listener did not start again: %s", self.cfg.node_id, e)

    async def push_senses(self) -> None:
        """Control op `senses`: how the child starts the senses host, and whether LAN members may ask this
        node for speech (NodeConfig.speech_service)."""
        from .senses.client import launch                   # its package looks for the speech libraries
        r = await self.control.request({"op": "senses", **launch(),
                                        "service": getattr(self.cfg, "speech_service", "private")})
        if not r.get("ok"):
            log.warning("node %d: brahma-expertd did not take the senses host: %s", self.cfg.node_id, r.get("error"))

    async def _send_dashboard(self, req: dict) -> dict:
        r = await self.control.request(req, timeout=10.0)
        if not r.get("ok"):
            raise RuntimeError(f"brahma-expertd refused the dashboard: {r.get('error')}")
        moved = self._dashboard is not None and r["port"] != self._dashboard["port"]
        self._dashboard = {**req, "port": r["port"], "secret": r["secret"]}
        if moved and self.on_dashboard is not None:
            self.on_dashboard(r["port"])
        return {"port": r["port"], "secret": r["secret"]}

    async def serve_team(self, home: str) -> dict:
        """Control op `team` (native/dataplane/src/teamfront.rs), after serve_dashboard: the sign-in
        layer for `home` answers the 127.0.0.1 team page, and when BRAHMA_HOME/auth/config.json
        serves the node to a team, the child serves the team listener. The enterprise sign-in
        methods load for the features the installed license covers (licensing.py).
        -> {serving, url?, listen?}; RuntimeError with the reason when the setup is bad."""
        from . import licensing
        req = {"op": "team", "home": home, **licensing.for_sign_in()}
        self._team = req
        r = await self.control.request(req, timeout=10.0)
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or "brahma-expertd refused it")
        return r

    async def stop_dashboard(self) -> None:
        """Control op `dashboard_stop`: the port closes (the team listener with it) and its launch
        key file is withdrawn."""
        if self._dashboard is None:
            return
        if self.control is not None and self.proc is not None and self.proc.returncode is None:
            r = await self.control.request({"op": "dashboard_stop"}, timeout=8.0)     # the agents have 3 s to stop
            if not r.get("ok"):                     # still open: keep what a retry or a restart needs
                raise RuntimeError(f"brahma-expertd did not close the dashboard: {r.get('error', r)}")
        self._dashboard = None
        self._team = None

    def _close_stdin(self) -> None:
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.close()                         # a no-op once closed

    async def _why_exited(self, line: bytes) -> str:
        """What the child said, or how it ended when it said nothing."""
        if line.strip():
            return repr(line[:200])
        try:
            rc = await asyncio.wait_for(self.proc.wait(), 2.0)
        except asyncio.TimeoutError:
            return "no ready line"
        if rc is not None and rc < 0:
            import signal
            name = signal.Signals(-rc).name if -rc in signal.Signals._value2member_map_ else str(-rc)
            hint = (" (macOS kills a signed binary that was overwritten in place: remove it before copying "
                    "a new build over it)") if -rc == signal.SIGKILL and sys.platform == "darwin" else ""
            return f"killed by {name}{hint}"
        return f"exited with code {rc}"

    def _port_of(self, addr) -> int:
        return int(str(addr).rsplit(":", 1)[1]) if addr else 0

    def _advertise(self) -> None:
        """Additive member-record key xq: the child's QUIC port (0 = none)."""
        if self.node is None:
            return
        xq = self._port_of(self.hello.get("quic")) if self.ready else 0
        me = self.node.members.get(self.node.node_id)
        if me is not None:
            me["xq"] = xq
        self.node.discovery.update_info(xq=xq)

    async def _supervise(self) -> None:
        while not self._stopping:
            rc = await self.proc.wait()
            if self._stopping:
                return
            self.ready = False
            self._advertise()
            if self.control:
                self.control.close()
            now = time.monotonic()
            self.crashes = [t for t in self.crashes if now - t < RESTART_WINDOW_S] + [now]
            if len(self.crashes) >= RESTART_LIMIT:
                self.gave_up = True
                log.error("node %d: brahma-expertd exited %d times in %.0f s (last code %s); the node has no "
                          "gRPC ports without it and stops", self.cfg.node_id, len(self.crashes), RESTART_WINDOW_S, rc)
                if self.on_fatal is not None:
                    self.on_fatal()
                return
            delay = min(8.0, 0.25 * 2 ** (len(self.crashes) - 1))
            log.warning("node %d: brahma-expertd exited (code %s); the node's ports are closed until it "
                        "restarts in %.2f s", self.cfg.node_id, rc, delay)
            await asyncio.sleep(delay)
            try:
                await self._spawn()
                self.restarts += 1
                ms = getattr(self.node, "models", None)
                engine = getattr(self.node, "engine", None)
                for e in list(ms.engines.values()) if ms is not None else [engine] if engine else []:
                    e.front_restarted()                     # or every chat finds no model
            except Exception as e:
                log.warning("node %d: brahma-expertd restart failed: %s", self.cfg.node_id, e)
                if self.proc is None or self.proc.returncode is None:
                    try:
                        self.proc.kill()
                    except (ProcessLookupError, AttributeError):
                        pass

    async def stop(self) -> None:
        self._stopping = True
        for t in self._tasks:
            t.cancel()
        self.ready = False
        if self.proc and self.proc.returncode is None:
            try:
                if self.control:
                    await asyncio.wait_for(self.control.request({"op": "shutdown"}), 2.0)
            except Exception:
                pass
            self._close_stdin()                     # and if the shutdown op did not reach it, EOF
            try:
                await asyncio.wait_for(self.proc.wait(), 8.0)     # it gives the chat's agents 3 s to end what they run
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self._close_stdin()
        if self.control:
            self.control.close()
        if self.bridge is not None:
            await self.bridge.stop(1)
            self.bridge = None

    # -- what to serve --------------------------------------------------------------
    def precision(self) -> str | None:
        return NATIVE_PRECISIONS.get(self.node.kernel_dtype) if self.native else None

    async def _load_snapshot(self) -> dict | None:
        if self.dir is None:
            return None
        path = os.path.join(self.dir, 'snapshot.json')
        try:
            with open(path, 'r') as f:
                data = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get('version') != 1:
            return None
        if self.node is None or data.get('model') != getattr(self.node, 'model_id', None):
            return None
        if data.get('precision') != self.precision():
            return None
        entries = data.get('entries')
        if not isinstance(entries, list):
            return None
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 5:
                return None
            if not os.path.exists(entry[0]):
                return None
        return data

    @staticmethod
    def _stem(eid: str) -> str:
        """A file name for an expert id: an extra model's "<slug>:L.E" becomes "<slug>__L.E", since
        Windows refuses ":" in names and a slug never holds "_"."""
        return eid.replace(":", "__")

    def _file_for(self, eid: str) -> str:
        """The expert file (expert_format) the child maps for `eid`: the node's own hosted copy, the
        model source's for one it only keeps for its own chats (--local-chats), or one written from
        the node's exact weights when it has none on disk."""
        node = self.node
        own = node.experts.path(eid)
        if own.endswith(EF.EXT) and os.path.exists(own):
            return own
        if eid not in node.hosted and eid in (getattr(node, "local_copies", None) or ()):
            return node._source_file(eid)
        path = os.path.join(self.dir, f"{self._stem(eid)}{EF.EXT}")
        if not os.path.exists(path):
            weights.write_expert(path, node.experts.get_raw(eid))
        return path

    def _kernel_for(self, eid: str, prec: str) -> str | None:
        """The kernel file (brahma quantize) the child may read for a ggml precision: the model's
        shipped one, else the node's own. The child uses it only if its src_digest is the digest of
        the expert file it just checked, and quantizes at load otherwise."""
        if not kernels.is_ggml(prec):
            return None
        node = self.node
        for find in (lambda: node._source_kernel(eid, prec), lambda: node.experts.kernel_path(eid, prec)):
            try:
                p = find()
            except (KeyError, ValueError):              # extra model not hosted, malformed id
                continue
            if p and os.path.exists(p):
                return p
        return None

    def _wanted(self) -> dict[str, tuple]:
        from .node import files_dtype, swiglu_limit
        node = self.node
        prec = self.precision()
        if prec is None:
            return {}
        release = getattr(node, "release", None)
        digests = (getattr(release, "experts", None) or {}) if release is not None else {}

        # Build lookup key from active expert ids and precision. A whole-model copy (--local-chats) is
        # the child's too: its chats compute an expert here when the child holds it (chat/mesh.rs
        # `place`). No route names a copy, so no other node asks for it.
        active_ids = frozenset(eid for eid, state in node.hosted.items() if state == "active")
        active_ids |= frozenset(getattr(node, "local_copies", None) or ())
        key = (active_ids, prec)
        if key != self._lookup_key:
            self._lookup = {}
            self._lookup_key = key

        out = {}
        for eid in active_ids:
            if eid in self._lookup:
                file, kernel = self._lookup[eid]
            else:
                try:
                    file = self._file_for(eid)
                    kernel = self._kernel_for(eid, prec)
                    self._lookup[eid] = (file, kernel)
                except Exception as e:
                    self.sync_errors[eid] = str(e)
                    continue

            try:
                lim = swiglu_limit(node, eid)
            except Exception as e:
                self.sync_errors[eid] = str(e)
                continue

            out[eid] = (file, NATIVE_PRECISIONS[files_dtype(node, eid)], digests.get(eid), kernel, lim)
        return out

    async def sync(self) -> None:
        """Tell the child the hosted set (when it changed). Drop files of experts no longer hosted."""
        if self.control is None or self.node is None:
            return
        # Read routing profile once per sync in the worker thread
        profile = None
        try:
            from ._native import load_routing_profile
            profile_path = os.path.join(self.node.dir, 'routing_profile.json')
            profile = await asyncio.to_thread(load_routing_profile, profile_path)
            if profile is None:                       # a new node: what the opening ideas use
                shipped = blueprint.path(getattr(self.node.spec, "arch", None))
                profile = await asyncio.to_thread(load_routing_profile, shipped) if shipped else None
                if profile and not importweb.imported():
                    profile = blueprint.coding_first(profile, shipped)
        except Exception:
            profile = None
        self._last_profile = profile

        want = await asyncio.to_thread(self._wanted)
        if want == self.synced and time.monotonic() < getattr(self, "_retry_at", 0.0):
            return
        # Build entries in load_order instead of sorted(want.items())
        order = load_order(list(want), profile)
        # over the RAM budget, experts stored in blocks run from their mapped files, never from copies
        over = self.node.hosted_mb() > self.node.ram_budget_mb > 0
        entries = [{"id": e, "path": p, "precision": pr, **({"digest": d} if d else {}), **({"kernel": k} if k else {}),
                    **({"swiglu_limit": lim} if lim else {}), **({"in_place": True} if over else {})}
                   for e in order for (p, pr, d, k, lim) in [want[e]]]
        # those files are read into the memory that is free now, in the same order
        warm = {"warm_mb": round(WARM_SHARE * await asyncio.to_thread(available_gb) * 1024)} if over else {}
        r = await self.control.request({"op": "set", "experts": entries, **warm,
                                        "model": getattr(self.node, "model_id", None)},
                                       timeout=SET_TIMEOUT_S)
        self.sync_errors = dict(r.get("errors") or {})
        if self.sync_errors:
            log.warning("node %d: brahma-expertd refused %d experts: %s", self.cfg.node_id, len(self.sync_errors),
                        dict(list(self.sync_errors.items())[:3]))
        # refused files are sent again every 30 s (a re-pull may have replaced one), not every round
        self.synced, self._retry_at = want, time.monotonic() + (30.0 if self.sync_errors else float("inf"))
        self.serving = set(r.get("hosted") or [])
        if self.dir is not None:
            try:
                entries = []
                for eid in order:
                    p, pr, d, k, lim = want[eid]
                    entries.append([p, pr, d, k, lim])
                snapshot = {'version': 1, 'model': getattr(self.node, 'model_id', None), 'precision': self.precision(), 'entries': entries}
                tmp_path = os.path.join(self.dir, 'snapshot.json.tmp')
                with open(tmp_path, 'w') as f:
                    json.dump(snapshot, f)
                os.replace(tmp_path, os.path.join(self.dir, 'snapshot.json'))
            except OSError:
                pass
        keep = {self._stem(e) for e in want}
        for f in os.listdir(self.dir):
            if f.endswith(EF.EXT) and f[:-len(EF.EXT)] not in keep:
                try:
                    os.unlink(os.path.join(self.dir, f))
                except OSError:
                    pass

    async def _sync_loop(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self.kick.wait(), SYNC_INTERVAL_S)
            except asyncio.TimeoutError:
                pass
            self.kick.clear()
            if not self.ready:
                continue
            try:
                await self.push_membership()
                await self.push_hosting()
                await self.sync()
            except Exception as e:
                log.debug("expertd sync: %s", e)
            try:
                st = await self.control.request({"op": "status"}, timeout=5.0)
                if (st.get("served") or 0) > ((self.last_status or {}).get("served") or 0):
                    # calls served here count as activity: otherwise a node whose remote calls all
                    # go to brahma-expertd looks idle to the coordinator and is hibernated under load
                    self.node.last_active = time.time()
                await self.resync_hosted(st.get("hosting_gen"))
                self.last_status = {k: st.get(k) for k in ("hosted", "served", "not_hosted", "overloaded",
                                                          "refused", "bridged", "threads", "busy_s", "compute", "resident_mb",
                                                          "threads_alive", "panics", "federation", "public",
                                                          "relay", "knowledge", "generate", "gateway", "seeding", "devices", "store")}
                if st.get("threads_alive", 1) == 0:
                    self.wedged("it has no compute thread left", at_once=True)
                else:
                    self._strikes = 0
            except Exception as e:
                log.debug("expertd status: %s", e)
                self.wedged(f"its status failed {WEDGED_STRIKES} times in a row ({e or type(e).__name__})")

    def wedged(self, why: str, at_once: bool = False) -> bool:
        """A failed status round. A child that is running but cannot serve (its status fails
        WEDGED_STRIKES rounds in a row, or, `at_once`, it has no compute thread) is killed, and
        _supervise restarts it as after a crash. -> whether it was killed."""
        self._strikes += 1
        if self._strikes < WEDGED_STRIKES and not at_once:
            return False
        self._strikes = 0
        if self.proc is None or self.proc.returncode is not None:
            return False
        log.warning("node %d: brahma-expertd pid %d is wedged (%s); restarting it", self.cfg.node_id,
                    self.proc.pid, why)
        self.ready = False
        self._advertise()
        try:
            self.proc.kill()
        except ProcessLookupError:
            pass
        return True

    def serves(self, eid: str) -> bool:
        return self.ready and eid in getattr(self, "serving", ())

    async def status(self) -> dict:
        if not self.ready or self.control is None:
            return {"ready": False, "gave_up": self.gave_up, "restarts": self.restarts, "resident_mass": 0.0}
        st = await self.control.request({"op": "status"}, timeout=5.0)
        profile = getattr(self, "_last_profile", None)
        resident_mass = resident_share(self.serving, profile)
        return {"ready": True, "pid": self.proc.pid if self.proc else None, "restarts": self.restarts,
                "native": self.native, "listen": self.hello.get("listen"), "federation": self.hello.get("federation"),
                "quic": self.hello.get("quic"), "bridge": self.bridge_addr, "resident_mass": resident_mass, **st}


def chat_args(cfg) -> list[str]:
    """The node's chats run in the child's token loop (native/dataplane/src/chat/node.rs): the options
    a model runs with there, the node's own. The models come later, once checked (chat_models)."""
    from .hfengine import prompt_threads
    g = lambda k, d: getattr(cfg, k, d)        # noqa: E731
    return ["--chats", "--dense-precision", str(g("dense_precision", "auto")), "--kv-cache", str(g("kv_cache", "fp16")),
            "--dense-threads", str(prompt_threads(cfg)), "--max-sessions", str(int(g("max_sessions", 0) or 0)),
            "--prompt-chunk-ms", repr(float(g("prompt_chunk_ms", 250.0))),
            "--prefix-cache-mb", repr(float(g("prefix_cache_mb", 512.0))),
            "--context-mb", repr(float(g("context_mb", 0.0))),
            "--speculate", "off" if g("speculate", "on") == "off" else "on",
             "--mtp", str(g("mtp", "auto"))] + knowledge_args(cfg) + generate_args(cfg)


def knowledge_args(cfg) -> list[str]:
    """BRAHMA_HOME (the layer cake's layers.json, chat/layers.rs) and the knowledge layer
    the front runs (chat/knowledge.rs): its store in the node's data dir (the file `brahma knowledge`
    reads), whether it reads chats, the extractor, the mesh's schema folder and compact context."""
    from .knowledge import DB_NAME
    from .privatefile import brahma_home
    g = lambda k, d: getattr(cfg, k, d)        # noqa: E731
    if not g("data_dir", ""):                  # a front without a node (ExpertServer.bare) keeps no store
        return ["--home", brahma_home()]
    node_dir = os.path.join(cfg.data_dir, f"node_{int(cfg.node_id):02d}")
    return ["--home", brahma_home(), "--knowledge-db", os.path.join(node_dir, DB_NAME),
            "--knowledge", "on" if g("knowledge", "off") == "on" else "off",
            "--knowledge-extractor", str(g("knowledge_extractor", "patterns")),
            "--knowledge-schema", g("knowledge_schema", "") or os.path.join(brahma_home(), "knowledge"),
            "--knowledge-inject", "on" if g("knowledge_inject", "off") == "on" else "off"]


def generate_args(cfg) -> list[str]:
    """The settings of the generation service, which runs in the child
    (native/dataplane/src/generate/service.rs; docs/generation.md)."""
    keys = {k: "generate_" + k for k in ("service", "device", "concurrency", "timeout_s", "idle_unload_s", "threads")}
    keys |= {k: k for k in ("image_max_px", "image_max_steps", "video_max_px", "video_max_frames", "video_max_steps",
                            "audio_max_s")}
    return ["--generate", json.dumps({k: getattr(cfg, name) for k, name in keys.items() if hasattr(cfg, name)})]


def native_ok(node) -> str | None:
    """Why brahma-expertd can't host this node's experts (they then cross the bridge and compute in
    Python), or None if it can."""
    if node.cfg.emulate:
        return "emulated tiers stretch compute time in Python (--no-emulate for brahma-expertd)"
    if node.kernel_dtype not in NATIVE_PRECISIONS:
        return f"expert precision {node.kernel_dtype} is not served natively (fp32, fp16, bf16, int8 and the ggml formats are)"
    return None
