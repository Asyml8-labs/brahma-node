# SPDX-License-Identifier: AGPL-3.0-only
"""Mesh node: one compute module (shard) of the graph-native mesh.

Every node stores its slice of the hexastore, hosts experts (LRU-paged from
its NVMe directory), can act as a token/attention node, answers routing
invalidations, and hands data off when the ring changes. The node started
with --coordinator also runs placement, the plasticity controller and the dashboard (its routing
registry and moves run in its front, brahma-expertd).

ShardNode's parts in their own modules: its expert kernel precision plan is
native/dataplane/src/precision.rs (brahma._native.plan_precision); what it reports is assembled
by _native.telemetry_report (native/dataplane/src/telemetry.rs); config.py holds its options
(NodeConfig, node_arg_parser) and sizing (node_sizing). Its hexastore slice (store RPCs,
handoff, idle compaction) is its front's (native/dataplane/src/hexastore.rs): the node pushes
the ring and the members' addresses (`store`).
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import glob
import json
import ipaddress
import logging
import os
import sys
import threading
import time
from collections import defaultdict, deque

import grpc
import torch

from . import (capabilities, config, identity, netprobe, ports, privacy, profiler,
               quant, verify, version)
from . import weights as W
from . import helper
from . import multimodel as mm
from .tokenroutes import TokenRoutes
from .config import NodeConfig
from .loopprobe import LoopProbe
from .membership import HELLO_PORT, PAIR_PORT, XPREC, FederationFront, LanFront, Membership, clean_member
from .generated import cluster_mesh_pb2 as pb
from .generated import cluster_mesh_pb2_grpc as pb_grpc
from ._native import HashRing
from .hfengine import HFEngine, RealSpec
from .lru import LRUExpertCache, check_expert_id
from . import _native, hwprobe, kernels, qkern
from .kernels import DTYPES, ExpertKernel, expert_forward, is_ggml, is_relu2, is_swiglu, ram_factor

from .aiotasks import spawn
from ._native import (RoutingStats, net_carry_full_probe, net_compact, net_sane_ms, telemetry_report,
                      telemetry_view)
from .routing import RoutingClient, hosted_digest
from .rpc import LISTENER_HEADER, SESSION_HEADER, LinkEmulator, PeerPool, control, is_loopback, peer_of
from . import osplat
from .privatefile import brahma_home

# What a federated session (an allowlisted or public peer, over the federation port) may call.
# Everything else, including every coordinator op not listed here, is refused: a session proves
# who the caller is, not that it may reconfigure this node. LAN callers are not restricted.
# expert_digest and expert_checksum (hosting.rs) and receipts_log (receipts.rs) are served by brahma-expertd
# and never reach here.
FEDERATED_OPS = {"ping", "telemetry"}
# Placement and session ops: only from the coordinator this node follows (call_coordinator's choice).
# host_experts, pull_expert, drop_expert and release_expert are gated the same way in hosting.rs.
FOLLOWED_COORDINATOR_OPS = {"hibernate",
                            "warm_routes", "reset_stats", "run_session",
                            "invalidate_routes"}  # route updates tell this node where to send vectors
# The hosted set's ops: brahma-expertd serves them (hosting.rs), for peers and for this node's own orders.
HOSTING_OPS = frozenset({"host_experts", "pull_expert", "drop_expert", "release_expert", "expert_checksum",
                         "expert_digest"})
_HOSTING_ERRORS = {"ValueError": ValueError, "KeyError": KeyError, "PermissionError": PermissionError,
                   "IntegrityError": verify.IntegrityError, "ConnectionError": ConnectionError,
                   "TimeoutError": TimeoutError}
# Coordinator ops a federated member of this node's mesh uses; renew only for its own node id. The front
# answers them itself, and `node_report` too (server.rs, telemetry.rs).
FEDERATED_COORDINATOR_OPS = {"renew", "route_get", "routes_all"}
OWN_ID_OPS = {"renew"}
STEP_DOWN_S = 30.0          # how long a second coordinator of one model sees the first before it steps down
TELEMETRY_PUSH_S = 1.0                    # the node's report to its front (peers' telemetry op reads it)
MAX_INVALIDATIONS = 1 << 15               # routes in one invalidate_routes call (the coordinator sends 2048)
SESSION_MAX_BYTES = 4 * 1024 * 1024       # any other Control body from a federated session
# A batch is one layer's work for this host: its items at most every expert it hosts times its
# rows' sequences, far under BATCH_ITEMS_MAX.
BATCH_ITEMS_MAX = 1 << 16

log = logging.getLogger("brahma.node")


# -- several models (multimodel.py): module functions, so they also serve the stand-in nodes tests
# build (types.SimpleNamespace) and call ShardNode's methods on ------------------------------------

def _spec_of(node, eid: str):
    """The spec of an expert id's model (the primary's for a bare id); KeyError for a model the node
    does not host."""
    ns = mm.ns_of(eid)
    if not ns:
        return getattr(node, "spec", None)
    models = getattr(node, "models", None)
    spec = models.specs.get(ns) if models is not None else None
    if spec is None or spec is getattr(node, "spec", None):
        raise KeyError(f"this node does not host the model of {eid[:80]!r}")
    return spec


def swiglu_limit(node, eid: str) -> float:
    """The SwiGLU clamp of an expert's model (arch.swiglu_limit, DeepSeek-V4; 0: none, or a model the
    node does not host)."""
    try:
        spec = _spec_of(node, eid)
    except KeyError:
        return 0.0
    return float(getattr(getattr(spec, "arch", None), "swiglu_limit", 0.0) or 0.0)


def _hidden_of(node, eid: str) -> int:
    """Hidden size of an expert's rows: its model's."""
    return node.spec.hidden if not mm.ns_of(eid) else _spec_of(node, eid).hidden


MODEL_HEADER = "x-brahma-model"              # FetchExpert metadata: the model whose expert the caller wants


def _check_model(node, model_id) -> None:
    """ValueError unless a placement order or fetch names this node's model."""
    own = getattr(node, "model_id", None)
    if own is not None and model_id != own:
        raise ValueError(f"for model {str(model_id)[:32]}; this node runs model {own}")


def _other_models_call(node, req, ctx) -> bool:
    """An expert call from a member of another model: never computed here. The caller checks first; this
    check holds while its view is behind."""
    if ctx is None:                                  # this process
        return False
    src = int(req.source_shard_id)
    if getattr(node, "federation", None):
        md = dict(ctx.invocation_metadata() or ())
        if SESSION_HEADER in md:                     # the session says who calls, not the message
            src = node._session_caller(md)
    return src in mm.foreign_of(node)


def _fits(node, eid: str, t) -> bool:
    """A call's tensor holds rows of this expert's width. An expert of another model would take a row
    twice as wide as two rows, and answer wrong numbers in the shape the caller expects."""
    spec = getattr(node, "spec", None)
    if not hasattr(spec, "hidden") or not t.shape:
        return True
    return t.shape[-1] == _hidden_of(node, eid)


def _engine_for(node, model=None):
    """The token engine for the model a request names (None: the primary). KeyError otherwise."""
    models = getattr(node, "models", None)
    if model is None or model == "":
        return node.engine
    if models is None:
        if mm.model_slug(model) != mm.model_slug(getattr(node.spec, "name", "") or ""):
            raise KeyError(f"this node does not host model {str(model)[:80]!r}")
        return node.engine
    return models.engine_for(model)


DTYPE_NAMES = {v: k for k, v in DTYPES.items()}       # torch dtype (or ggml name) -> "fp32", "q4_k", ...


def dtype_name(dt) -> str:
    """The precision name of a kernel dtype (xprec, brahma-expertd's `set`, the precision plan)."""
    return DTYPE_NAMES.get(dt, str(dt))


IN_PLACE_SHARE = 0.75        # of the RAM: the most a whole model's mapped files take (_runs_in_place)


def stored_dtype(spec) -> str | None:
    """The ggml format the model's expert files hold (expert_format.BLOCKS); None for FP16 files."""
    dt = getattr(getattr(spec, "arch", None), "expert_dtype", "fp16")
    return None if dt == "fp16" else dt


def spec_dtype(node, spec):
    """The kernel dtype a model runs at from its files on this node: the format they are stored in, or for
    FP16 files the node's planned one. Beside a primary stored in blocks nothing was planned for FP16
    files, so they run as they are."""
    return stored_dtype(spec) or (torch.float16 if stored_dtype(node.spec) else node.kernel_dtype)


def files_dtype(node, eid: str):
    """`spec_dtype` of the model `eid` belongs to (the primary's for a model the node does not host)."""
    try:
        return spec_dtype(node, _spec_of(node, eid))
    except KeyError:
        return spec_dtype(node, node.spec)


def kernel_costs(hidden: int, ffn: int, need: list) -> tuple:
    """The kernel costs the precision plan asks for, measured on this host by this node's own kernels
    (kernels.precision_costs, bf16_cost, int8_cost): (fp32 row, fp16 row, reload, bf16 row, int8)."""
    t32, t16, reload = kernels.precision_costs(hidden, ffn)
    tbf = kernels.bf16_cost(hidden, ffn)
    return t32, t16, reload, tbf, (tuple(kernels.int8_cost(hidden, ffn)) if "int8" in need else None)


def _checked_address(node, nid: int) -> str:
    """`nid`'s LAN or pinned federation address, after the checks every stub to it needs."""
    m = node.members[nid]
    address = f"{m['host']}:{m['port']}"
    if address not in node.peers.pins and (m.get("key") or not privacy.first_hand(node, nid, m)):
        # never reach a federated peer unpinned, nor a LAN member at an address
        # other than the one its own signed beacons give
        raise ConnectionError(f"node {nid} has no pinned channel from this node")
    if nid != node.node_id and not privacy.first_hand(node, nid, m):
        # a pin belongs to the address this node's handshake verified for that key, not to
        # whatever key (or no key: a "LAN member") a relayed view entry puts at that address
        raise ConnectionError(f"node {nid}: key and address not verified by this node")
    return address


def _gateway(node, nid: int, m: dict) -> str | None:
    """The LAN address of the node `nid` is reached through (gateway.rs), or None. Only for a keyed
    (federated) entry the view's leader marked with itself as `gw`, and only when that leader is a
    LAN member this node verified itself at the address it calls."""
    gw = m.get("gw")
    if not m.get("key") or type(gw) is not int or gw in (nid, node.node_id) \
            or gw != getattr(node, "view_leader", None):
        return None
    g = node.members.get(gw)
    if not g or g.get("key") or not privacy.first_hand(node, gw, g):
        return None
    address = f"{g['host']}:{g['port']}"
    return None if address in node.peers.pins else address


RECEIPTS_PUSH_S = 1.0                     # how often the token loop's work counts go to the front


class ReceiptWork:
    """Work other nodes did for this one, counted on the token loop's hot path: a few dict updates
    per call, nothing signed, hashed or written. The node hands the counts to its front every
    RECEIPTS_PUSH_S (control op `receipts_work`), which signs them into the work log once a
    period (native/dataplane/src/receipts.rs)."""
    MAX_VERTICES = 4096                    # ids kept per (worker, model, kind) between pushes

    def __init__(self):
        self.work: dict[tuple[int, str, str], list] = {}      # -> [calls, rows, vertex ids, more]
        self.checked: dict[tuple[int, str, str], int] = {}    # -> verified rows

    def record(self, worker: int, model: str, kind: str, vertices, rows: int, calls: int = 1) -> None:
        w = self.work.get((worker, model, kind))
        if w is None:
            w = self.work[(worker, model, kind)] = [0, 0, set(), False]
        w[0] += int(calls)
        w[1] += int(rows)
        ids = w[2]
        for v in vertices:
            if v in ids:
                continue
            if len(ids) >= self.MAX_VERTICES:
                w[3] = True
                break
            ids.add(v)

    def verified(self, worker: int, model: str, kind: str, rows: int) -> None:
        """Rows of a call that a spot check recomputed and matched."""
        k = (worker, model, kind)
        self.checked[k] = self.checked.get(k, 0) + int(rows)

    def record_batch(self, host: int, model: str, items, results, ok_status: int) -> None:
        """One DispatchExpertBatch reply: rows of every expert the host answered."""
        rows, ids = 0, []
        for it, r in zip(items, results):
            if r.status == ok_status:
                rows += int(it[2].shape[0])
                ids.append(it[1])
        if ids:
            self.record(host, model, "expert", ids, rows)

    def record_block(self, owner: int, model: str, b) -> None:
        """One VertexBlock reply. Rows count once per token step: round 2 of a two-round
        attention (x is None) reuses round 1's q/k/v, and `end` carries no work."""
        if b.x is None or b.op == "end":
            return
        kind = "attn" if b.op in ("attn", "attn_stats") else "neurons"
        tag = "kv" if kind == "attn" else (b.component or "n") + "/n"
        self.record(owner, model, kind, (f"L{b.layer}/{tag}{g}" for g in b.groups), int(b.x.shape[0]) * len(b.groups))

    def take(self, key_of) -> dict:
        """The counts since the last take, as `receipts_work` carries them; `key_of(worker)` is the
        worker's node key when the node knows it."""
        work, self.work = self.work, {}
        checked, self.checked = self.checked, {}
        return {"work": [{"worker": w, "key": key_of(w), "model": m, "kind": k, "calls": c, "rows": n,
                          "vertices": sorted(ids), "more": more}
                         for (w, m, k), (c, n, ids, more) in work.items()],
                "verified": [{"worker": w, "model": m, "kind": k, "rows": n} for (w, m, k), n in checked.items()]}


def _route(node, nid: int) -> tuple[str, int | None]:
    """(address, None) for a member this node calls itself, (gateway address, nid) for a far peer
    it calls through its leader. ConnectionError when neither is allowed."""
    try:
        return _checked_address(node, nid), None
    except ConnectionError:
        gw = _gateway(node, nid, node.members[nid])
        if gw is None:
            raise
        return gw, nid


# The chat page's front_ ops (chatapi/senses.rs; Node._chat_page_op).
CHAT_PAGE_OPS = ("front_capabilities", "front_pick_model")


class ShardNode(pb_grpc.ClusterMeshServiceServicer):
    def __init__(self, cfg: NodeConfig, spec: RealSpec):
        self.cfg, self.spec, self.node_id = cfg, spec, cfg.node_id
        self.loop_probe = LoopProbe()                # event-loop lag, started with the node (loopprobe.py)
        self.dir = os.path.join(cfg.data_dir, f"node_{cfg.node_id:02d}")
        os.makedirs(self.dir, exist_ok=True)

        self.profile = profiler.profile(self.dir, cfg.profile_disk_mb)      # self-profiling (Section 15)
        sz = config.node_sizing(cfg, spec, self.profile, host_cores)
        self.tier, self.capacity, self.emul_factor = sz["tier"], sz["capacity"], sz["emul_factor"]
        self.expert_mb, self.ram_budget_mb = sz["expert_mb"], sz["ram_budget_mb"]
        self.kernel_dtype = DTYPES.get(cfg.expert_precision, torch.float32)       # auto, auto-int8: FP32 first
        self._precision_locked = False
        self.max_queue_depth, self.cores = sz["max_queue_depth"], sz["cores"]
        self.compute_slots = asyncio.Semaphore(self.cores)
        self._slot_lock = asyncio.Lock()             # batches take their slots one batch at a time
        self.remote_batches = 0                      # DispatchExpertBatch calls admitted and not yet answered
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=max(1, min(self.cores, 8)), thread_name_prefix="expert")

        self.experts = LRUExpertCache(os.path.join(self.dir, "experts"), sz["max_ram_experts"],
                                      on_evict=self._on_evict, loader=self._load_source,
                                      keep_fp16=True,
                                      prepare=self._prepare)
        self.experts.swiglu_limit = lambda eid: swiglu_limit(self, eid)
        self.experts.kernel_files = getattr(cfg, "kernel_files", "on") != "off"
        self.experts.source_kernel = self._source_kernel
        self.hosted: dict[str, str] = {}             # expert -> active | draining
        self._plan_local_copies()                    # --local-chats on: the whole model, for own chats
        self.expert_inflight: dict[str, int] = defaultdict(int)
        self.inflight = 0
        self.calls: deque = deque()                  # (t, expert, caller_board, service_s)
        self.served = 0
        self.rejected = 0
        self.reject_log: deque = deque()             # (t, expert) backpressure rejections
        self.status = "ACTIVE"
        self.last_active = time.time()
        self.hibernations = 0

        info = {"node_id": cfg.node_id, "host": cfg.host, "port": cfg.port, "board": cfg.board,
                "tier": self.tier, "capacity": self.capacity, "coordinator": cfg.coordinator,
                "max_experts": self.experts.max_experts, **version.describe()}
        from .models_api import device_hw
        info["hw"] = device_hw(self.experts.nvme_dir)    # memory and free storage: model fit across the mesh
        if getattr(cfg, "zone", None):
            info["zone"] = cfg.zone          # LAN members carry --zone too (replica zones, placement)
        # The models this node hosts, primary first (multimodel.py: the coordinator places a model's
        # experts only on members that list it). Extra models are named here before they load:
        # a refused one is taken off again (_load_extra_models).
        self.model_id = info["model_id"] = self._identify_model()     # which model its bare ids name
        self._repair_expert_files()
        # Slugs (short: beacons and views carry them); only with several models, so a one-model node's
        # beacons are what they were.
        self._extra_specs = self._read_extra_specs()
        if self._extra_specs:
            info["models"] = [mm.model_slug(spec.name)] + [mm.model_slug(x.name) for x in self._extra_specs]
        self.members: dict[int, dict] = {cfg.node_id: info}
        self.ring = HashRing({cfg.node_id: self.capacity})
        self.view_epoch = 0
        # Bumped whenever experts' numbers may change: this node's kernel precision, or which nodes
        # (and boards, hence wire encodings) are in the mesh. Prefix-cache K/V from an older
        # generation are never reused (prefix_cache.py).
        self.numbers_gen = 0
        self._numbers_sig: tuple | None = None

        self.peers = PeerPool(cfg.node_id, mesh_key=cfg.cluster_key)
        self.netem = LinkEmulator(cfg.emulate, cfg.board)
        # route cache, host choice and the expert-call latencies this node times (brahma._native.Router)
        self.routing = RoutingClient(cfg.node_id, self._fetch_route, far_ms=getattr(cfg, "far_ms", 0.0))
        self._route_trust = False                     # verification's trust feeds routing (federation on)
        # learned path latency (native/dataplane/src/nettwin.rs), trained only on this node's own call
        # latencies; used by routing and hedging
        self.twin = _native.NetTwin(getattr(cfg, "latency_model", "auto"), int(cfg.node_id))
        self.engine = HFEngine(self)
        self.models = mm.ModelSet(spec, self.engine)   # more after verification (_load_extra_models)
        self.routestats = make_routestats(spec, cfg)   # which experts fire together (expert ids only)
        # LAN membership runs in the node's front, brahma-expertd (membership.py): this is what the node
        # tells it, and the view, peer table and refused peers it tells the node back.
        self.discovery = Membership(info, group=config.MCAST_GROUP, port=getattr(cfg, "mcast_port", None) or config.MCAST_PORT,
                                    interface=cfg.mcast_if or cfg.host, interval_s=cfg.beacon_interval_s,
                                    miss_limit=cfg.beacon_miss_limit, suspect_s=getattr(cfg, "beacon_suspect_s", None),
                                    unicast_peers=cfg.beacon_peers, insecure=bool(getattr(cfg, "insecure_lan", False)),
                                    on_view=self._on_view)
        self.federated: dict[int, dict] = {}        # internet peers admitted by the handshake
        self._config_cache: tuple = (None, {})
        self.federation = self._make_federation() if cfg.identity_home and cfg.federation_port else None
        self._init_verification()                  # before P2: probation reads the verifier's reputation
        self._load_extra_models()
        from .loadfallback import LoadFallback
        self.load_fallback = LoadFallback(self)    # busy model: a smaller one answers (several models only)
        from .orchestrator import Orchestrator
        self.orchestrator = Orchestrator(self)     # picks a model per chat when there are several
        self.public = False                                    # public mode on (federation P2, see _make_p2)
        self.mybrahma = self._make_mybrahma() if cfg.identity_home and not cfg.emulate else None
        self.discovery.lan = self._lan_settings()
        self.lanmesh = LanFront(self) if self.discovery.lan else None
        if self.federation:
            self._make_p2()
        elif cfg.public or cfg.relay_port or cfg.relay_via or cfg.seeding == "on":
            log.warning("public mode, relays and seeding need federation: --identity-home and --federation-port")
        self.trust = privacy.Trust(self)             # who may see this node's hidden vectors (privacy.py)
        self._coord_refused: set[str] = set()        # federated keys whose coordinator claim was ignored
        self.fallback_experts = privacy.FallbackExperts(self._fallback_kernel, limit=self._fallback_limit)
        self.coordinator = None
        if cfg.coordinator:
            from .coordinator import Coordinator
            self.coordinator = Coordinator(self)
        self.member_ui = None                        # --member-ui: this member's own chat and dashboard
        self._tasks: list[asyncio.Task] = []
        self._bg: set = set()                       # drains and other fire-and-forget work (aiotasks.spawn)
        self.started_at = time.time()
        # coarse place for the /network globe: BRAHMA_GEO or the system timezone, looked up offline
        # (netmap/geo.json); display only, never read by routing or placement
        from . import netmap
        try:
            self.geo = netmap.locate()
        except Exception:
            self.geo = None
        self.receipts = self._make_receipts()
        self.expertd = None                          # brahma-expertd, the node's gRPC front (expertd.py; run_node)
        # settings for the mesh as it is now (native/dataplane/src/meshprofile.rs), applied here
        self.mesh_profile = _native.MeshProfile(vars(cfg), self._mesh_view(), time.monotonic())
        self._mesh_settings(self.mesh_profile.settings())
        self._mesh_retiring: asyncio.Future | None = None

    # -- membership -----------------------------------------------------------
    def board_of(self, nid: int) -> int:
        return int(self.members[nid]["board"])

    def capacity_of(self, nid: int) -> float:
        m = self.members.get(nid)
        return float(m["capacity"]) if m else 1.0

    def stub_for(self, nid: int) -> pb_grpc.ClusterMeshServiceStub:
        address, via = _route(self, nid)
        return self.peers.stub(address) if via is None else \
            pb_grpc.ClusterMeshServiceStub(self.peers.via_channel(address, via))

    def channel_for(self, nid: int) -> grpc.aio.Channel:
        """A channel to `nid`, on the address _checked_address() allows, or through the gateway
        that leads this node's view when `nid` is a far peer only the gateway reaches (_route)."""
        address, via = _route(self, nid)
        return self.peers._channel(address) if via is None else self.peers.via_channel(address, via)

    def route_of(self, nid: int) -> tuple[str, int | None]:
        """(address, None) for a member this node calls itself, (its leader's LAN address, nid) for a
        far peer reached through the gateway (_route). ConnectionError when neither is allowed."""
        return _route(self, nid)

    def via_gateway(self, nid: int) -> bool:
        """`nid` is a far peer this node reaches only through its leader (gateway.rs). _route decides,
        as for every other call: a pinned peer whose own session lapsed goes through the gateway too."""
        if nid == self.node_id or nid not in self.members:
            return False
        try:
            return _route(self, nid)[1] is not None
        except (ConnectionError, KeyError):
            return False

    def federated_link(self, nid: int) -> bool:
        """`nid` is reached over a federation port (a pinned internet peer, directly or through the
        gateway), not the LAN port: its messages must fit that port's receive limit."""
        m = self.members.get(nid)
        return bool(m) and nid != self.node_id and (f"{m['host']}:{m['port']}" in self.peers.pins
                                                   or self.via_gateway(nid))

    def _on_my_lan(self, nid: int) -> bool:
        if not self.federation:
            # LAN only: every member is on our LAN, apart from a far peer (keyed) the leader's view lists
            return not (self.members.get(nid) or {}).get("key")
        p = self.discovery.peers.get(nid)
        return p is not None and "expires" not in p   # we hear its beacons ourselves

    async def transit_to(self, nid: int, nbytes: int) -> None:
        await self.netem.transit(self.members[nid]["board"] if nid in self.members else 1,
                                 nbytes, nid == self.node_id)

    # -- network measurements for routing (netplace.rs) --------------------------------
    def _route_rtt(self, nid: int) -> float | None:
        """The handshake round trip this node timed to a federated peer. LAN members return None,
        so routing keeps its board constants. The peer's own claim (`net_claim`) is never read."""
        m = self.members.get(nid)
        if not m or not m.get("key"):
            return None
        return net_sane_ms(m.get("rtt_ms"))

    def crosses_wan(self, nid: int) -> bool:
        """Whether a call to `nid` crosses a WAN link: a federated peer whose handshake round trip
        is over --zone-rtt-ms, or was never measured. This node and LAN members never do. A decode
        step does not reach such a host per layer (--decode-wan never, hfengine.executor)."""
        if nid == self.node_id:
            return False
        m = self.members.get(nid)
        if not m or not m.get("key"):
            return False
        rtt = net_sane_ms(m.get("rtt_ms"))
        return rtt is None or rtt > float(getattr(self.cfg, "zone_rtt_ms", 5.0))

    async def _train_twin(self) -> None:
        """The path model's training rounds, off the event loop. In auto mode a mesh of
        NETTWIN_MIN_NODES members or fewer trains nothing and routes exactly as before."""
        while True:
            await asyncio.sleep(_native.NETTWIN_TRAIN_EVERY_S)
            members = {n: dict(m) for n, m in self.members.items() if isinstance(m, dict)}
            try:
                if not await asyncio.to_thread(self.twin.train, self.node_id, members, self.routing):
                    continue
            except Exception as e:                    # a failed round leaves the last predictions
                log.warning("latency model: training round failed: %s", e)
            self._sync_twin()

    def _sync_twin(self) -> None:
        """The path model's (ms, jitter ms) to each member, for routing (LAN members' latency until
        measured) and hedging (a host's deadline until it has a reply history): Router.set_twin."""
        self.twin.sync(self.routing, [n for n in list(self.members) if n != self.node_id])

    def _sync_routing(self) -> None:
        """What routing reads about each member, pushed into the router (Router.set_hosts): board,
        capacity, the handshake round trip of a federated peer, zone, kernel precision,
        verification's trust and whether it runs another model."""
        foreign, trust = self.foreign, (self.verifier.trust if self._route_trust else None)
        rows = []
        for nid, m in list(self.members.items()):
            fed = bool(m.get("key"))
            rows.append((nid, int(m.get("board", 0)), float(m.get("capacity", 1.0)),
                         self._route_rtt(nid) if fed else None, not fed, self._zone_label(nid),
                         self._precision_rank(nid), float(trust(nid)) if trust else 1.0, nid in foreign))
        self.routing.set_hosts(rows)

    def _sync_trust(self) -> None:
        """Verification's trust for each member, pushed at once when it moves (Verifier.on_trust)."""
        if self._route_trust:
            for nid in list(self.members):
                self.routing.set_trust(nid, float(self.verifier.trust(nid)))

    async def _sync_routing_loop(self) -> None:
        """Member entries change in place (xprec, zone) and verification's trust moves between
        views: push them every second as well as on each view."""
        while True:
            await asyncio.sleep(1.0)
            try:
                self._sync_routing()
            except Exception as e:                    # never stops: the next round tries again
                log.warning("routing facts: %s", e)

    def _zone_label(self, nid: int) -> str | None:
        """A member's --zone label, or None (routing prefers same-zone copies only between labels)."""
        m = self.members.get(nid)
        z = m.get("zone") if m else None
        return z if isinstance(z, str) and z else None

    def wire_encoding(self, nid: int) -> int:
        m = self.members.get(nid)
        dst = m["board"] if m else self.cfg.board
        return quant.choose_encoding(self.cfg.wire_policy, self.cfg.board, dst, lan=not (m or {}).get("key"))

    _RANK = {x: r for r, x in enumerate(XPREC)}
    _FAR_RANK = len(XPREC) - 1

    def _precision_rank(self, nid: int) -> int:
        """How exact a host's expert kernels are (0 = FP32), from its `xprec`; routing sends an expert
        to its most exact live copies, so copies at different precisions (one host short of RAM) never
        make the rows depend on which copy answered. Unknown on this LAN: 1. A host off this LAN ranks
        last whatever it or a relayed view claims: nothing here checks the claim, and a better rank
        would take every call from the honest copies."""
        if nid == self.node_id:
            x = self.discovery.info.get("xprec")     # self.members holds the dict from before Discovery copied it
        elif self._on_my_lan(nid):
            x = (self.members.get(nid) or {}).get("xprec")
        else:
            return self._FAR_RANK
        return self._RANK.get(x, 1)

    # -- which model a member runs (multimodel.py) ------------------------------------------
    def _identify_model(self) -> str:
        try:
            return mm.model_identity(self.spec, cache=os.path.join(self.dir, "model_digests.json"))
        except Exception as e:
            # unreadable expert files: an identity no other node has, so this node shares experts with none
            log.error("node %d: the model's expert files are not readable (%s: %s); this node shares experts "
                      "with no other", self.node_id, type(e).__name__, e)
            return os.urandom(8).hex()

    def _repair_expert_files(self) -> None:
        """Expert files in this node's directory that are not this model's are removed, at every start,
        and rebuilt from the model directory when hosted again: one whose size is not this model's
        expert, and one that is not a link to the model's own file and whose digest is not its digest
        (another model's file of the same size, or another checkpoint). Digests are kept in
        `experts.digests` by stat (multimodel.file_digests), so a start reads only files that changed."""
        shape, src = mm.expert_shape(self.spec), self.spec.source_dir
        sizes, gone, check = W.expert_sizes(*shape), 0, {}
        for path in glob.glob(os.path.join(self.experts.nvme_dir, f"*{W.EXPERT_EXT}")):
            own = os.path.join(src, "experts", os.path.basename(path))
            if os.path.getsize(path) not in sizes:
                os.remove(path)
                gone += 1
            elif os.path.exists(own) and not os.path.samefile(own, path):
                check[os.path.basename(path)[:-len(W.EXPERT_EXT)]] = path
        # shortcut: a same-size file whose expert the model directory lacks is kept; a signed release checks it
        if check:
            try:
                want = mm.expert_digests(self.spec, os.path.join(self.dir, "model_digests.json"))
            except Exception as e:                    # _identify_model logged it; this node shares experts with none
                log.warning("node %d: expert copies not checked, the model's files are not readable (%s)",
                            self.node_id, e)
                check = {}
            try:
                got = mm.file_digests(check, os.path.join(self.dir, "experts.digests")) if check else {}
            except Exception:                         # one is not a readable expert file: check them one by one
                got = {}
                for eid, path in check.items():
                    try:
                        got[eid] = mm.file_digests({eid: path})[eid]
                    except Exception:
                        got[eid] = None
            for eid, path in check.items():
                if got[eid] != want.get(eid):
                    os.remove(path)
                    gone += 1
        if gone:
            log.warning("node %d: removed %d expert files that are not this model's; they are rebuilt from %s",
                        self.node_id, gone, src)

    @property
    def foreign(self) -> frozenset:
        """Members that run another model than this node."""
        key = tuple((n, m.get("model_id")) for n, m in self.members.items())   # entries may be updated in place
        c = self.__dict__.get("_foreign")
        if c is None or c[0] != key:
            c = self._foreign = (key, frozenset(n for n, mid in key if n != self.node_id and mid != self.model_id))
        return c[1]

    @property
    def expert_ring(self) -> HashRing:
        """The ring of members that run this node's model: where its experts live. `ring` (every
        member) places the graph store's rows, whatever model a member runs."""
        ring, f = self.ring, self.foreign
        if not f & set(ring.nodes):
            return ring
        c = self.__dict__.get("_expert_ring")
        if c is None or c[0] is not ring or c[1] != f:
            c = self._expert_ring = (ring, f, HashRing({n: w for n, w in ring.nodes.items() if n not in f}))
        return c[2]

    def rows_exact(self, nid: int) -> bool:
        """`nid` advertises kernels whose rows may be cut across hosts (kernels.rows_exact)."""
        return (self.members.get(nid) or {}).get("xrows") is True

    on_changed: tuple = ()                           # called on the loop when what the pages show changed

    def _on_view(self, view: dict) -> None:
        # Members come from a leader's view, which repeats what each peer's beacon or record said:
        # clean every field the ring, routing and the pages read (a record without a usable capacity is dropped).
        members = {int(k): c for k, v in view["members"].items()
                   if (c := clean_member(v)) is not None}
        now = time.time()
        for nid, f in self.federated.items():       # our own handshake's address, zone and round trip
            if nid in members and f["expires"] > now:
                members[nid] = f
        members[self.node_id] = self.members[self.node_id]     # a remote leader sees us as far away
        old_experts = self.expert_ring
        self.members = members
        self._note_foreign()
        self._sync_routing()
        self.view_epoch = int(view["epoch"])
        self._note_numbers(members)
        if getattr(self, "mesh_profile", None) is not None:
            try:
                self._mesh_profile_update()
            except Exception as e:                    # never stops the view (ring, rebalance) below
                log.warning("mesh profile: %s", e)
        self.view_leader = int(view.get("leader", self.node_id))
        for f in self.on_changed:
            f()
        self._check_vouched(members)
        self.netem.senders_on_board = sum(1 for m in members.values() if m["board"] == self.cfg.board)
        self.verifier.refresh(bool(self.federation) and any(self._verify_key(n)[1] for n in members))
        # uncertified public peers host no experts (`work`: the front's Mybrahma admission, mybrahma/mod.rs)
        placeable = {n: m for n, m in members.items() if m.get("work") != "untrusted"} or members
        new = HashRing({n: float(m["capacity"]) for n, m in placeable.items()})
        if new.fingerprint() != self.ring.fingerprint():
            self._new_ring(new, members)
        self._push_store_soon()                      # the ring, and the members' addresses and sessions
        experts = self.expert_ring                   # placement follows the members of this node's model
        if self.coordinator and experts.fingerprint() != old_experts.fingerprint():
            self.coordinator.on_view()          # the front rebalances (coordinator/placer.rs)

    def _new_ring(self, new: HashRing, members: dict) -> None:
        self.ring = new
        log.info("view epoch %s: %d members, ring %s", self.view_epoch, len(members), new.fingerprint())

    # -- the hexastore: this node's slice and the mesh's view of it are the front's (hexastore.rs) --
    def _store_peers(self) -> dict[str, dict]:
        """The members on the ring this node calls itself, by the checks of every other call
        (route_of): their address and whether the certificate is pinned (a federated peer). A far
        peer only the gateway reaches is left out: the gateway forwards no store calls."""
        out = {}
        for nid in self.ring.nodes:
            if nid == self.node_id or nid not in self.members:
                continue
            try:
                addr, via = self.route_of(nid)
            except (ConnectionError, KeyError):
                continue
            if via is None:
                out[str(nid)] = {"addr": addr, "pinned": bool(self.members[nid].get("key"))}
        return out

    async def push_store(self) -> None:
        """Open the front's hexastore (data in <node dir>/hexastore) and tell it the ring and how to
        reach each member; a new ring starts its handoff there."""
        await self._front({"op": "store", "path": os.path.join(self.dir, "hexastore"), "node_id": self.node_id,
                           "replication": int(getattr(self.cfg, "replication", 2)),
                           "compact_idle_s": float(getattr(self.cfg, "compact_idle_s", 0.0)),
                           "nodes": {str(n): c for n, c in self.ring.nodes.items()},
                           "peers": self._store_peers()})

    def _push_store_soon(self) -> None:
        """push_store in the background, one push at a time: a view during a push sends again."""
        if getattr(self, "expertd", None) is None:
            return
        self._store_again = True
        t = getattr(self, "_store_push", None)
        if t is not None and not t.done():
            return

        async def push():
            while self._store_again:
                self._store_again = False
                try:
                    await self.push_store()
                except Exception as e:                # the next view sends it again
                    log.warning("hexastore: the front did not take the ring: %s", e)
        self._store_push = asyncio.ensure_future(push())

    async def store(self, op: str, timeout: float = 120.0, **payload) -> dict:
        """A hexastore op of the front: `store_write` (add, drop), `store_scan` (scans, max_rows),
        `store_counts`."""
        return await self._front({"op": op, **payload}, timeout=timeout)

    def _idle_for(self) -> float:
        """Seconds since this node last did model work; 0 while it does, or while its store hands rows to another
        node. Reads of the store don't count: the coordinator makes some every graph_interval_s with nobody there."""
        if self.inflight or (self._front_status("store") or {}).get("handing_off"):
            return 0.0
        return time.time() - self.last_active

    def _note_foreign(self) -> None:
        before, now = self.__dict__.get("_noted", frozenset()), self.foreign
        self._noted = now
        if now - before:
            log.warning("members that run another model: %s. They share no experts with this node (model %s)",
                        sorted(now - before), self.model_id)

    def _note_numbers(self, members: dict) -> None:
        """A node joined, left, changed board or changed kernel precision (so experts may run
        elsewhere, or cross another wire encoding): a new numbers generation (numbers_gen)."""
        sig = tuple(sorted((n, m.get("board"), m.get("xprec")) for n, m in members.items()))
        if sig != getattr(self, "_numbers_sig", None):
            if getattr(self, "_numbers_sig", None) is not None:
                self.numbers_gen = getattr(self, "numbers_gen", 0) + 1
            self._numbers_sig = sig

    # -- federation (P1): allowlisted internet peers, the handshake in the front (federation.rs) --
    def _make_federation(self):
        self.identity = identity.load_or_create(self.cfg.identity_home)
        fed = FederationFront(self, self.identity, key_path=os.path.join(self.cfg.identity_home, identity.KEY_FILE))
        self.discovery.federation = fed
        return fed

    def _config(self) -> dict:
        """config.json, re-read when it changes so `brahma peer add/remove` applies without a restart."""
        if not self.cfg.identity_home:                      # started by hand, without a home
            return {}
        path = os.path.join(self.cfg.identity_home, "config.json")
        try:
            mtime = os.stat(path).st_mtime_ns
            if self._config_cache[0] != mtime:
                with open(path) as f:
                    self._config_cache = (mtime, json.load(f))
        except (OSError, ValueError):
            self._config_cache = (None, {})
        return self._config_cache[1]

    def _peer_node_id(self, key: str) -> int:
        """The node id a key may use: the one the key derives (identity.ring_id)."""
        return identity.ring_id(key)

    def _describe(self) -> dict:
        host = self.cfg.public_host or self.cfg.host
        return {"node_id": self.node_id, "addrs": [f"{host}:{self.cfg.federation_port}"],
                "capacity": self.capacity, "models": self._model_names(), "model_id": self.model_id,
                "tier": self.tier, "coordinator": self.cfg.coordinator,
                "max_experts": self.experts.max_experts, "zone": self.cfg.zone,
                "release": self.release.digest if self.release else None,
                "net": net_compact(getattr(self, "network", None)),     # bounded calibration summary
                **({"mbcert": c} if (c := self._own_certificate()) else {}),
                **({"public": True} if self.cfg.public else {})}

    def _own_certificate(self) -> str | None:
        """This node's Mybrahma certificate, for peers to check (mesh admission, globe colours)."""
        mb = getattr(self, "mybrahma", None)
        return mb.store.certificate() if mb is not None and mb.activated() else None

    def _model_names(self) -> list[str]:
        models = getattr(self, "models", None)
        if models is None or len(models) <= 1:
            return [self.spec.name]
        return [getattr(s, "name", k) for k, s in models.specs.items()]

    def _admit_peer(self, info: dict) -> dict:
        """The admission policy for a federated peer whose handshake verified (the front asks:
        `front_admit`): the entry to admit, after this node's rules; raises to refuse it."""
        nid = int(info["node_id"])
        info["net_claim"] = net_compact(info.get("net_claim"))     # the peer's word, bounded
        known = self.discovery.peers.get(nid)
        if nid == self.node_id or (known and known.get("key") != info["key"]):
            raise PermissionError(f"node id {nid} is already taken by another node")
        if info.get("public"):                     # the front's decision (mybrahma::admit), with `work` and mb_*
            self._probation(info)
        elif info["key"] not in self.trust.keys():
            self._bound_capacity(info)
        if info.get("coordinator") and (info.get("key") not in self.trust.keys() or info.get("public")):
            # The coordinator places experts on this node, starts sessions and answers its routes, and
            # a peer's claim to be one is its own word (and ids are cheap to grind low). Only a peer the
            # owner marked trusted may coordinate this node, and never one in the public pool (its route
            # lookups and node reports describe private requests).
            info["coordinator"] = False
            if info["key"] not in self._coord_refused:
                self._coord_refused.add(info["key"])
                log.warning("peer %s (node %d) claims to be a coordinator; follow it only after "
                            "brahma peer trust %s", info["key"][:16], nid, info["key"])
        self.federated[nid] = info
        self.verifier.check_release(nid, info.get("release"))
        self.verifier.refresh(True)
        return info

    def _make_mybrahma(self):
        """The Mybrahma agent's Python side (activation, pairing, status), sharing this home's state with
        the CLI; its loop runs in the front once _bind_mybrahma starts it."""
        from .mybrahma import agent as mb_agent
        a = mb_agent.get(self.cfg.identity_home)
        a.on_mesh_key = self._mesh_key_replaced
        return a

    def _bind_mybrahma(self) -> None:
        """Start the agent's loop in the front (heartbeat, renewal, mesh keys: native/dataplane/src/mybrahma)
        and route the dashboard's and the CLI's actions there."""
        mb = self.mybrahma
        if mb is None or self.expertd is None:
            return
        loop = asyncio.get_running_loop()

        def front(req: dict, timeout: float | None) -> dict:
            fut = asyncio.run_coroutine_threadsafe(
                self.expertd.control.request({"op": "mybrahma", **req}, timeout=timeout or 5.0), loop)
            return fut.result(timeout + 5) if timeout is not None else {"ok": True}
        mb.front = front
        self._tasks.append(asyncio.ensure_future(self._start_mybrahma()))

    async def _start_mybrahma(self) -> None:
        from .mybrahma import agent as mb_agent, profile
        home = self.mybrahma.home
        prof = await asyncio.to_thread(profile.collect, home, benchmarks=False)
        r = await self.expertd.control.request({"op": "mybrahma", "action": "start", "home": home,
                                                "app_version": mb_agent._app_version(), "profile": prof})
        if not r.get("ok"):
            log.warning("mybrahma: the agent did not start: %s", r.get("message") or r.get("error"))

    def _lan_settings(self) -> dict | None:
        """Meshes that form by themselves (lanmesh.rs, in the front): on when the node listens on its LAN
        address, has a mesh key and a node key, and --lan-auto is on. -> the front's settings for it."""
        cfg = self.cfg
        if (getattr(cfg, "lan_auto", "off") != "on" or cfg.emulate or not cfg.cluster_key or not cfg.identity_home):
            return None
        from .membership import lan_address
        if cfg.bind_host == "127.0.0.1":
            return None                              # a node kept local (no --lan, or a public address) stays out
        try:
            ip = ipaddress.ip_address(cfg.host)
        except ValueError:
            return None
        if ip.is_loopback or not lan_address(ip):
            return None
        if getattr(self, "identity", None) is None:
            identity.load_or_create(cfg.identity_home)                   # the front reads node.key
        return {"identity": os.path.join(cfg.identity_home, identity.KEY_FILE), "host": cfg.host,
                "interface": cfg.mcast_if or cfg.host, "bind_host": cfg.bind_host or cfg.host,
                "name": self._lan_name(), "hidden": getattr(cfg, "lan_hidden", "off") == "on", "model": {"id": self.model_id, "name": self.spec.name},
                "group": config.MCAST_GROUP, "hello_port": HELLO_PORT,
                "pair_port": int(getattr(cfg, "lan_pair_port", PAIR_PORT) or PAIR_PORT)}

    def set_lan_peers(self, peers: list[str]) -> list[str]:
        """`brahma lan peer add|remove` on a running node: the new peer list for the hellos and the beacons
        at once (config.json, which the CLI has written, has it for the next start)."""
        from .membership import lan_peer
        ips = [a for a in (lan_peer(p) for p in peers) if a and ":" not in a]
        self.discovery.set_unicast_peers(ips)
        return ips

    def _lan_name(self) -> str:
        from .membership import default_name
        node = ((self.mybrahma.status().get("node") or {}) if self.mybrahma and self.mybrahma.activated() else {})
        return node.get("name") or default_name()

    async def _front_op(self, op: str, p: dict):
        """What the front (brahma-expertd) tells or asks this node: its membership (membership.rs),
        and on a coordinator its routing registry's news and calls (coordinator.rs, Coordinator.front)."""
        if op == "front_routes":
            if not self.coordinator:
                raise PermissionError(f"{op}: this node is not a coordinator")
            return await self.coordinator.front(op, p)
        if op in CHAT_PAGE_OPS:
            # what the chat page (chatapi/page.rs) reads from this node's own subsystems
            return await self._chat_page_op(op, p)
        if op == "front_mesh_ask":
            # the layer cake's mesh layer (chat/layers.rs) asks a partner mesh through this node's link
            return await asyncio.to_thread(self._mesh_ask, str(p.get("peer") or ""), str(p.get("text") or ""),
                                           str(p.get("layer") or "mesh"))
        if op == "front_activity":
            # a chat the front runs (dashfront.rs BridgeLive), for the dashboard's live view
            ev = p.get("event")
            if isinstance(ev, dict):
                for ui in (getattr(self.coordinator, "dashboard", None), getattr(self, "member_ui", None)):
                    if ui is not None:
                        ui.publish(ev)
            return {}
        if op == "front_membership":
            self.discovery.apply(p)
            if self.federation is not None and "federation" in p:
                await self.federation.apply(p["federation"], self.peers)
            return {"ok": True}
        if op == "front_hosted":
            return await self._hosting_changed(p)
        if op == "front_route":
            return self._pull_route(int(p["node"]))
        if op == "front_admit":
            if self.federation is None or not isinstance(p.get("info"), dict):
                raise PermissionError("federation is off on this node")
            return {"info": self._admit_peer(dict(p["info"]))}
        if op in ("front_link_token", "front_pair"):
            return await asyncio.to_thread(self._lan_link, op, p)
        if op == "front_restart":                  # the front's Mybrahma agent replaced the LAN mesh key
            self._mesh_key_replaced(str(p.get("reason") or "mybrahma"))
            return {"ok": True}
        if op == "front_seed_bad":
            # a seeding peer served a chunk with the wrong hash: a mismatch, not a ban
            self.reputation.record(str(p.get("key") or ""), "mismatch")
            return {"ok": True}
        if op == "front_adopt_key":                # a LAN join on a node without Mybrahma (mybrahma::adopt_key)
            key = p.get("mesh_key")
            if not isinstance(key, str) or not 16 <= len(key) <= 256:
                raise ValueError("expected the mesh key")
            self._adopt_mesh_key(key, p.get("coordinated") is True)
            return {"ok": True}
        raise ValueError(f"unknown op {op}")

    async def _chat_page_op(self, op: str, p: dict):
        """The chat page's front_ ops (chatapi/senses.rs): the subsystems that stay here for now
        (capabilities, the model pick) answer the front (chatapi/context.rs)."""
        if op == "front_capabilities":
            refs = p.get("refs")
            if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
                raise ValueError("refs: a list of capability names")
            return {r: capabilities.enabled(r) for r in refs}
        if op == "front_pick_model":                         # orchestrator.py, for a chat naming no model
            msgs, files = p.get("messages"), p.get("files")
            if not isinstance(msgs, list) or not isinstance(files, list) or \
                    not all(isinstance(f, dict) for f in files):
                raise ValueError("messages and files: lists")
            pick = self.orchestrator.pick(msgs, [(str(f.get("name") or ""), b"", f.get("mime")) for f in files],
                                          phase="send", scope=str(p.get("scope") or ""))
            return {"model": pick.model, "reason": pick.reason}

    def _mesh_ask(self, peer: str, text: str, layer: str) -> dict:
        """meshlink.ask over this node's knowledge store (the file the front keeps, knowledge.db):
        the facts with their lineage, and what was sent."""
        from . import meshlink
        from .knowledge import DB_NAME, KnowledgeStore
        store = KnowledgeStore(os.path.join(self.dir, DB_NAME))
        try:
            facts, sent = meshlink.ask(meshlink.load(brahma_home()), peer, store, text, layer)
        finally:
            store.close()
        return {"facts": [f.to_json() for f in facts], "sent": sent}

    def _lan_link(self, op: str, p: dict) -> dict:
        """Both owners approved a link in the LAN handshake (lanmesh.rs): the activated node makes a pairing
        token only that key can use, the new one pairs with it. -> {token}, {ok} or {why}, for the owner."""
        from .mybrahma.agent import AgentError
        if self.mybrahma is None:
            return {"why": "Mybrahma is off on this node"}
        try:
            if op == "front_link_token":
                return {"token": self.mybrahma.pairing_link(str(p.get("key") or ""))["token"]}
            self.mybrahma.pair(str(p.get("token") or ""))
        except AgentError as e:
            if e.code in ("expired", "invalid_token"):         # nobody typed a code: say what to do instead
                return {"why": "The approval ran out before it was used. Link the devices again."}
            return {"why": str(e)}
        self.mybrahma.wake()
        return {"ok": True}

    def _adopt_mesh_key(self, new_key: str, coordinated: bool) -> None:
        """Join another LAN mesh: its key into config.json, then the restart a new mesh key needs. When the
        keeper says its mesh already coordinates this node's model, this node stops being a coordinator, as
        `brahma join KEY` makes it, so each model has one. Otherwise it is one, even if an earlier join made it a
        member: nobody else coordinates its model (docs/network.md, Mixed models). With Mybrahma on, the
        front's agent does this (mybrahma::adopt_key), as the account's key is its to keep."""
        if self.mybrahma is not None:
            raise RuntimeError("Mybrahma is still starting on this node; the LAN join can try again")
        path = os.path.join(self.cfg.identity_home, "config.json")
        from .privatefile import config_lock, write_private
        with config_lock:                                   # a peer edit (lanweb) can't write an old copy back
            try:
                with open(path) as f:
                    before = f.read()
                cfg = json.loads(before)
            except (OSError, ValueError) as e:             # the LAN handshake then tells the keeper it failed
                raise OSError(f"no readable config.json to write the new mesh key into ({e})") from e
            if coordinated and cfg.get("coordinator", True):
                log.warning("lan: joining another mesh as a member: this node stops being a coordinator")
            elif not coordinated and not cfg.get("coordinator", True):
                log.warning("lan: the mesh it joins has no coordinator for this model: this node becomes one")
            cfg["coordinator"] = not coordinated
            cfg["mesh_key"] = new_key
            write_private(path, json.dumps(cfg, indent=2))
            try:
                self._mesh_key_replaced("lan")
            except Exception:
                write_private(path, before)                     # not joined: stay the node it was
                raise

    def _step_down(self, now: float) -> bool:
        """One coordinator per model on a LAN. The merge settles it at a join, but a node that joins with
        another model stays a coordinator, and may then restart on the keeper's model; or two nodes join at
        once. Each then places the same experts and neither hears the other's hosts. The lowest id stays, the
        one members already follow (call_coordinator); any other becomes a member, after STEP_DOWN_S of seeing
        it, and restarts. True when it does."""
        from . import models_api
        if not self.coordinator or os.environ.get(models_api.RUN_ENV) != "1":
            return False                                   # a node started by hand keeps the role it was given
        foreign = self.foreign
        above = [n for n, m in self.members.items() if n < self.node_id and m.get("coordinator")
                 and not m.get("key") and n not in foreign]
        if not above:
            self._rival_since = None
            return False
        since = self.__dict__.get("_rival_since")
        if since is None:
            self._rival_since = since = now
        if now - since < STEP_DOWN_S or self.inflight:
            return False
        from .privatefile import config_lock, write_private
        path = os.path.join(self.cfg.identity_home, "config.json")
        with config_lock:
            with open(path) as f:
                cfg = json.load(f)
            cfg["coordinator"] = False
            write_private(path, json.dumps(cfg, indent=2))
        log.warning("lan: node %d already coordinates this node's model: this node stops being a coordinator "
                    "and restarts as a member", min(above))
        self._rival_since = float("inf")                   # once: the restart is on its way
        models_api.request_restart()
        return True

    def _mesh_key_replaced(self, reason: str) -> None:
        """The account's LAN mesh key changed (an eviction, or this device left the account). The key is in
        config.json already; the beacons, the LAN port's TLS and the device registry read it at start, so
        the node restarts when `brahma run` started it."""
        from . import models_api
        if os.environ.get(models_api.RUN_ENV) == "1":
            log.warning("mybrahma: restarting to use the new LAN mesh key (%s)", reason)
            models_api.request_restart()
        else:
            log.warning("mybrahma: the LAN mesh key changed (%s); restart this node to use it", reason)

    # -- federation P2: public pool, DHT, relays (in the front: publicnet.rs, relay.rs), probation --
    def _make_p2(self) -> None:
        """The public pool's and the relays' settings, pushed to the front with the federation's."""
        cfg, fed = self.cfg, self.federation
        if cfg.public:
            fed.public = {"seeds": list(cfg.seeds or []), "seed_node": bool(cfg.seed_node),
                          "relays": list(cfg.relay_via or []), "allow_private": bool(cfg.public_allow_private),
                          **({"interval_s": cfg.public_interval_s} if cfg.public_interval_s else {})}
            self.public = True                       # the pool runs in the front; op_public_* ask it
        if cfg.relay_port or cfg.relay_via:
            bind = cfg.federation_bind or cfg.bind_host or cfg.host
            fed.relay = {"port": int(cfg.relay_port or 0), "bind": bind, "via": list(cfg.relay_via or []),
                         "local": f"{'127.0.0.1' if bind in ('0.0.0.0', '::') else bind}:{cfg.federation_port}"}
        if cfg.seeding == "on" or (cfg.seeding == "auto" and cfg.public):
            # hash-verified package seeding runs in the front (native/dataplane/src/seeding)
            mbps = float(cfg.seed_max_mbps or 0)
            fed.seeding = {"dir": self.dir, "release_keys": list(cfg.seed_release_keys or []),
                           "origins": list(cfg.seed_origins or []), "max_mbps": mbps}

    def _public_items(self) -> list[str]:
        """What this node tells the DHT it hosts: model:expert for each active expert."""
        model = self.spec.name
        return [f"{model}:{e}" for e, st in sorted(self.hosted.items()) if st == "active"]

    def _bound_capacity(self, info: dict) -> None:
        """An allowlisted peer the owner has not marked trusted weighs at most as much as the largest
        machine the owner runs (this node, its LAN members, trusted peers). Its capacity is its own word,
        and the ring gives it a share in proportion: an unbounded claim would take most experts."""
        trusted = self.trust.keys()
        own = [self.capacity] + [float(m["capacity"]) for n, m in self.members.items()
                                 if m.get("board") != config.INTERNET_BOARD and n not in self.federated]
        own += [float(f["capacity"]) for f in self.federated.values() if f.get("key") in trusted]
        ceiling = max(own)
        if info["capacity"] > ceiling:
            info["claimed_capacity"] = info["capacity"]
            info["capacity"] = round(ceiling, 4)

    def _probation(self, info: dict) -> None:
        """A public peer gets capacity (so ring share, placement weight and routing) scaled by its
        tier in the verifier's reputation (verify.Reputation, the node's only one): little traffic
        on probation, refused when barred. Verified work moves it out of probation."""
        tier = self.reputation.tier(info["key"])
        if tier == "barred":
            raise PermissionError("peer is barred by its reputation")
        info["claimed_capacity"] = info["capacity"]
        info["capacity"] = round(info["capacity"] * self.reputation.traffic_weight(info["key"]), 4)
        info["reputation"] = tier

    async def _front(self, req: dict, timeout: float = 15.0) -> dict:
        """A control-channel request to the front (brahma-expertd): its answer, or the reason it refused."""
        srv = getattr(self, "expertd", None)
        if srv is None or srv.control is None:
            raise ConnectionError("the node's front is not running")
        r = await srv.control.request(req, timeout=timeout)
        if not r.get("ok"):
            raise PermissionError(str(r.get("error") or "refused"))
        r.pop("ok", None)
        return r

    async def member_call(self, nid: int, op: str, payload: dict, timeout: float = 30.0):
        """Control op `op` on member `nid`, dialled by the front on the route this node gives it
        (front_route: LAN address, a federated peer's pinned certificate and session, or the
        gateway). Raises RuntimeError when the member refuses or does not answer."""
        try:
            r = await self._front({"op": "member_call", "node": int(nid), "call": op, "payload": payload,
                                   "timeout_s": float(timeout)}, timeout=timeout + 5.0)
        except PermissionError as e:
            raise RuntimeError(str(e)) from None
        return r.get("result")

    async def op_public_find(self, p):
        """Who hosts an item (model:expert), from the DHT, without the coordinator."""
        if not self.public:
            raise PermissionError("public mode is off on this node")
        return await self._front({"op": "public_find", "item": str(p.get("item", ""))})

    async def op_public_peers(self, p):
        if not self.public:
            raise PermissionError("public mode is off on this node")
        return await self._front({"op": "public_peers"})

    # -- work receipts (native/dataplane/src/receipts.rs) ---------------------------------------
    def _make_receipts(self) -> ReceiptWork | None:
        """Signed receipts for work other nodes do for this one: the front keeps the log and signs
        with the node key; this node counts the work. Needs the node key."""
        mode = self.cfg.receipts
        if mode == "off" or (mode == "auto" and not self.federation):
            return None
        if not self.cfg.identity_home:
            log.warning("receipts: no node key (--identity-home); receipts are off")
            return None
        identity.load_or_create(self.cfg.identity_home)        # the key the front signs with
        return ReceiptWork()

    async def _feed_receipts(self) -> None:
        """Turn the front's receipt book on (expertd.ExpertServer._feed: after every start)."""
        if self.receipts is None:
            return
        a = getattr(self.spec, "arch", None)
        from .model_graph import NEURON_GROUP
        arch = None if a is None else {"hidden": int(a.hidden), "head_dim": int(a.head_dim), "heads": int(a.heads),
                                       "kv_heads": int(a.kv_heads), "ffn": int(a.ffn), "neuron_group": NEURON_GROUP}
        await self._front({"op": "receipts", "identity": os.path.join(self.cfg.identity_home, identity.KEY_FILE),
                           "node_id": self.node_id, "dir": self.dir, "arch": arch,
                           "period_s": self.cfg.receipts_period_s, "publish": bool(self.cfg.receipts_publish),
                           "mesh_key": self.cfg.cluster_key or None})

    async def push_receipts(self, flush: bool = False) -> dict:
        """Hand the counted work to the front; `flush` signs it at once (stop)."""
        p = self.receipts.take(lambda n: self.members.get(n, {}).get("key"))
        if not flush and not p["work"] and not p["verified"]:
            return {}
        return await self._front({"op": "receipts_work", "flush": flush, **p})

    async def _push_receipts_loop(self) -> None:
        while True:
            await asyncio.sleep(RECEIPTS_PUSH_S)
            try:
                await self.push_receipts()
            except (ConnectionError, asyncio.TimeoutError) as e:
                log.debug("receipts: push failed (%s); those counts are dropped", e)
            except Exception as e:                     # the loop outlives any one refused push
                log.warning("receipts: push failed (%s); those counts are dropped", e)

    def _receipt_verified(self, host: int, eid: str, rows: int) -> None:
        """A spot check passed for a call `host` served: receipts count those rows as verified."""
        if getattr(self, "receipts", None) is not None:
            self.receipts.verified(host, self.spec.name, "expert", rows)

    def _receipt_peer(self, nid: int) -> dict:
        """How the front reaches member `nid` for its log: this node's route to it (as for any call)."""
        m = self.members[nid]
        try:
            addr, via = self.route_of(nid)
        except (ConnectionError, KeyError) as e:
            return {"node": nid, "error": f"no route to node {nid}: {e}"}
        p = {"node": nid, "key": m.get("key"), "addr": addr}
        if via is not None:
            p["via"] = via
        elif f"{m['host']}:{m['port']}" in self.peers.pins:     # federated: pinned, our session
            addr = f"{m['host']}:{m['port']}"
            der = self.peers.pin_der.get(addr)
            if der is None:
                return {"node": nid, "error": f"no pinned certificate for node {nid}"}
            p.update(addr=addr, cert=der.hex(), session=self.peers.sessions.get(addr))
        return p

    async def mirror_receipts(self) -> dict:
        """Pull the work logs of the configured nodes (receipts_mirror), verified page by page, in the front."""
        want = [str(n) for n in self.cfg.receipts_mirror]
        ids = sorted(n for n in self.members if n != self.node_id) if "all" in want else \
            [int(n) for n in want if n.isdigit()]
        peers = [self._receipt_peer(n) for n in ids if n in self.members and n != self.node_id]
        r = await self._front({"op": "receipts_mirror", "peers": peers}, timeout=1800)
        return {int(k): v for k, v in r["mirrors"].items()}

    async def _mirror_receipts_loop(self) -> None:
        await asyncio.sleep(30)
        while True:
            try:
                await self.mirror_receipts()
            except Exception as e:                     # the loop outlives any one failed pass
                log.warning("receipts: mirror pass failed: %s", e)
            await asyncio.sleep(300)

    async def receipts_operator(self) -> dict:
        """The /operator page's data, from the front. Not a remote op: the dashboard reads it in process."""
        if not self.receipts:
            return {"receipts": "off", "uptime_s": int(time.time() - self.started_at),
                    "node": {"node_id": self.node_id}}
        rep = getattr(self, "reputation", None)
        req = {"op": "receipts_operator"}
        if rep is not None:                    # this node's score for each key it checked
            req["reputation"] = {k: round(r["score"], 4) for k, r in rep.rows.items()}
        view = await self._front(req, timeout=60)
        view.update(receipts="on", mirror_config=list(self.cfg.receipts_mirror))
        return view
    # -- privacy modes (privacy.py) ------------------------------------------------
    # -- several models (multimodel.py) ----------------------------------------------------
    def _read_extra_specs(self) -> list:
        """--extra-model directories as specs (arch.json only; nothing loads yet). A directory that
        is not a converted model, or a second copy of a model, is skipped with an error: the node
        still serves the rest."""
        dirs = list(getattr(self.cfg, "extra_models", None) or [])
        if not dirs:
            return []
        out, seen = [], {mm.model_slug(self.spec.name)}
        for d in dirs:
            try:
                x = RealSpec(d)
            except Exception as e:
                log.error("node %d: extra model %s not loaded: %s: %s", self.node_id, d, type(e).__name__, e)
                continue
            s = mm.model_slug(x.name)
            if s in seen:
                log.error("node %d: extra model %s is already loaded (%s); skipped", self.node_id, d, s)
                continue
            seen.add(s)
            out.append(x)
        return out

    def _load_extra_models(self) -> None:
        """One token engine per extra model, all sharing this node's expert cache and RAM budget.
        Refused while this node checks signed releases: those checks (and the spot checks that use
        them) cover the primary model's experts only, so an extra model is served only unchecked,
        and never next to a release policy that promises otherwise."""
        extras, self._extra_specs = self._extra_specs, []
        if not extras:
            return
        if self.release or self.release_error or self.cfg.release_keys:
            log.error("node %d: extra models %s not served: this node checks signed releases, which "
                      "cover the primary model only", self.node_id, ", ".join(x.name for x in extras))
            self.discovery.update_info(models=[mm.model_slug(self.spec.name)])
            return
        for x in extras:
            eng = HFEngine(self, spec=x, ns=mm.model_slug(x.name))
            self.models.add(x, eng)
        n = len(self.models)
        self.experts.set_weigh(self._expert_weight)
        self.discovery.update_info(models=self.models.names())
        if self.local_copies:                      # --local-chats: the cache is no longer the primary's alone
            self.local_copies = frozenset()
            self.local_chats_reason = "extra models share the expert cache"
            log.warning("node %d: --local-chats on, but %s: own chats use the mesh", self.node_id,
                        self.local_chats_reason)
        self._plan_precision()
        log.info("node %d: serving %d models: %s", self.node_id, n, ", ".join(self.models.names()))

    # -- expert kernel precision: the plan is native/dataplane/src/precision.rs (brahma._native) -------
    def _prepare(self, w: dict):
        """A cache entry's compute-ready kernel at this node's kernel dtype."""
        stored = W.stored_format(w)
        dt = stored or (torch.float16 if stored_dtype(self.spec) else self.kernel_dtype)
        if stored or (is_relu2(w) and is_ggml(dt)):            # stored blocks; Amazon Ergo's at a ggml format
            return ExpertKernel(w, dt)
        if not is_swiglu(w):
            return w
        try:
            return ExpertKernel(w, dt)
        except ValueError:                       # INT8 needs whole 32-blocks; this model's shape has none
            if not getattr(self, "_int8_shape_warned", False):
                log.warning("node %d: expert shape %s can't use INT8 kernels; FP32 instead", self.node_id,
                            tuple(w["gate"].shape))
                self._int8_shape_warned = True
            return ExpertKernel(w, torch.float32)

    def _plan_precision(self) -> None:
        """Plan the expert kernel precision (brahma._native.plan_precision; accuracy first, chosen
        before this node serves and then kept) from what only this node knows: the hosted set's RAM
        (local copies included), the kernel costs measured here, whether it has served. Then apply it:
        this node's kernels and cache size, the precision brahma-expertd serves at (its next `set`),
        and the precision the node advertises (`xprec`; routing prefers the most exact copies)."""
        if getattr(self, "served", 0) > 0:
            self._precision_locked = True
        spec = self.spec
        hidden = int(getattr(spec, "hidden", 0) or 0)
        ffn = int(getattr(getattr(spec, "arch", None), "ffn", 0) or getattr(spec, "ffn", 0) or 0)
        mode = stored_dtype(spec) or self.cfg.expert_precision     # files stored in blocks run as they are
        args = (mode, bool(getattr(self, "_precision_locked", False)),
                dtype_name(self.kernel_dtype), float(self.ram_budget_mb or 0.0), float(self.hosted_units()),
                float(self.expert_mb), dtype_name(kernels.exact_dtype()), hidden, ffn, kernels.native() is not None)
        plan = _native.plan_precision(*args)
        if "need" in plan:                                   # short of RAM: time the kernels (once per shape)
            plan = _native.plan_precision(*args, costs=kernel_costs(hidden, ffn, plan["need"]))
        dt = DTYPES[plan["precision"]]
        if plan["reason"] and plan["reason"] != getattr(self, "precision_reason", None):
            log.info("node %d: %.0f experts don't fit %.0f MB at %s; %s (%s)", self.node_id, self.hosted_units(),
                     self.ram_budget_mb, dtype_name(kernels.exact_dtype()).upper(), plan["precision"].upper(),
                     plan["reason"])
        if plan["reason"]:
            self.precision_reason = plan["reason"]
        if plan["ggml"]:
            log.info("node %d: %s", self.node_id, plan["ggml"])
        changed = dt != self.kernel_dtype
        self.kernel_dtype = dt
        # expert files stored in blocks are kernel files already: none is kept beside them
        self.experts.set_kernel_dtype(None if stored_dtype(spec) else dt if is_ggml(dt) else
                                      {torch.float32: "fp32", torch.int8: "int8"}.get(dt))
        if changed:
            self.numbers_gen = getattr(self, "numbers_gen", 0) + 1
        if plan["slots"] is not None:
            self.experts.resize(plan["slots"])
        if changed:
            log.info("node %d: expert kernels now %s (%d hosted, budget %.0f MB)", self.node_id,
                     plan["precision"], len(self.hosted), self.ram_budget_mb)
            self.experts.flush_all()                         # re-prepare at the new precision (before serving)
        disc = getattr(self, "discovery", None)
        if disc is not None:
            disc.update_info(xprec=dtype_name(kernels.numeric_dtype(dt)))
            if int(getattr(self.cfg, "hot_expert_copies", 1) or 1) > 1:
                disc.update_info(xrows=kernels.rows_exact(dt))

    def _spec_of(self, eid: str):
        """The spec of an expert id's model (the primary's for a bare id); KeyError for a model this
        node does not host."""
        return _spec_of(self, eid)

    def _expert_weight(self, eid: str) -> float:
        """An expert's RAM in primary-model experts (lru.LRUExpertCache.weigh)."""
        if not mm.ns_of(eid):
            return 1.0
        try:
            spec = self._spec_of(eid)
            at = ram_factor(spec_dtype(self, spec)) / ram_factor(self.kernel_dtype)
            return at * float(spec.expert_mb) / max(1e-9, float(self.expert_mb))
        except KeyError:
            return 1.0

    def hosted_units(self) -> float:
        """RAM of the hosted set in primary-model experts: its count, with one model. Local copies
        (--local-chats, one-model nodes only) that placement did not give this node count too."""
        if len(getattr(self, "models", ()) or ()) <= 1:
            extra = len(set(getattr(self, "local_copies", ())) - set(self.hosted))
            return float(len(self.hosted) + extra)
        return sum(self._expert_weight(e) for e in list(self.hosted))

    def _plan_local_copies(self) -> None:
        """Sets `local_copies` and plans kernel precision (_plan_precision). --local-chats on: every
        expert of the primary model, when this node holds the whole model: a file for each expert
        in the model source, and room for all of them in the expert cache at the precision the plan
        picks, or, for files stored in blocks, in this machine's RAM (_runs_in_place).
        brahma-expertd then holds them beside the hosted set (expertd.py `_wanted`), so this node's
        own chats compute every layer here. No route names a copy, so no other node asks for one;
        placement still gives this node its share of the mesh's experts as before. Empty otherwise,
        with the reason in `local_chats_reason` (telemetry)."""
        self.local_copies = frozenset()
        if getattr(self.cfg, "local_chats", "off") != "on":
            self.local_chats_reason = "off"
            self._plan_precision()
            return
        eids = list(getattr(self.spec, "expert_ids", ()) or ())
        why = ""
        cfg = self.cfg
        if getattr(cfg, "local_fast_path", "on") == "off" or getattr(cfg, "expert_server", "auto") == "native":
            why = "it needs the in-process fast path (--local-fast-path on, not --expert-server native)"
        elif not eids:
            why = "the model has no experts"
        else:
            missing = sum(1 for e in eids if not os.path.exists(self._source_file(e)))
            if missing:
                why = f"{missing} of {len(eids)} expert files are not on this node"
        if not why:
            self.local_copies = frozenset(eids)
            self._plan_precision()                    # sizes the cache for the whole model
            if len(eids) > self.experts.max_experts and not self._runs_in_place(eids):
                why = f"{len(eids)} experts, over the expert cache's {self.experts.max_experts}"
                self.local_copies = frozenset()
        if why:
            log.info("node %d: --local-chats on, but %s: own chats use the mesh", self.node_id, why)
            self.local_chats_reason = why
            self._plan_precision()
            return
        self.local_chats_reason = "holds the whole model"
        log.info("node %d: own chats compute all %d experts here (--local-chats on)", self.node_id, len(eids))

    def _runs_in_place(self, eids: list[str]) -> bool:
        """The whole model fits this machine's RAM as its files are. Expert files stored in blocks run
        mapped, with no copy (expertd.py `sync`, "in_place"), so a node alone runs a model larger than
        its expert budget; it must not start asking other machines for experts because one joined."""
        if stored_dtype(self.spec) is None:
            return False
        dense = os.path.join(self.spec.source_dir, "dense.safetensors")
        size = sum(os.path.getsize(self._source_file(e)) for e in eids) + os.path.getsize(dense)
        return size <= IN_PLACE_SHARE * float(self.profile["ram_gb"]) * 2**30

    def _uncache(self, eid: str, delete_file: bool) -> None:
        """An expert placement took away: out of the cache (and its file, with delete_file), unless
        it is a local copy this node keeps for its own chats (--local-chats)."""
        if eid not in getattr(self, "local_copies", ()):
            self.experts.drop(eid, delete_file=delete_file)

    def engine_for(self, model=None):
        """The token engine for the model a request names (None: the primary). KeyError otherwise."""
        return _engine_for(self, model)

    def hosted_mb(self) -> float:
        """RAM of the hosted set at the precision it runs at."""
        return self.hosted_units() * self.expert_mb * ram_factor(self.kernel_dtype)

    def _fallback_limit(self) -> int:
        """How many fallback experts fit beside the hosted set in the RAM budget (no budget: 32).
        0 means load, compute and drop: slower, but never over the budget the node planned."""
        if not self.ram_budget_mb:
            return privacy.FallbackExperts.LIMIT
        per = self.expert_mb * ram_factor(self.kernel_dtype)
        room = int(self.ram_budget_mb / per - self.hosted_units())
        return max(0, min(privacy.FallbackExperts.LIMIT, room))

    def _fallback_source(self, eid: str):
        """Weights for an expert computed on this node (privacy fallback, refused hosts): checked
        against the signed release when there is one, like hosted and reference copies."""
        w = self._load_source(eid)
        if self.release_error:
            raise verify.IntegrityError(self.release_error)
        if self.release:
            self.release.check_expert(eid, w)
        return w

    def _fallback_kernel(self, eid: str):
        """An expert from the model files, ready to compute (FallbackExperts), clamped as its model is."""
        k = self._prepare(self._fallback_source(eid))
        if isinstance(k, ExpertKernel):
            k.limit = swiglu_limit(self, eid)
        return k

    def _compute_here(self, eid: str, x: torch.Tensor) -> torch.Tensor:
        """An expert run on this node from the model files (privacy fallback, refused hosts). Rows
        are rounded both ways through this node's own link encoding, as the local fast path and the
        wire do, so a row's numbers don't depend on whether a copy or the fallback served it."""
        k = self.fallback_experts.get(eid)
        enc = self.wire_encoding(self.node_id)
        rnd = (lambda t: t) if enc == quant.FP32 else (lambda t: quant.decode(quant.encode(t, enc), enc, tuple(t.shape)))
        x = rnd(x)
        with torch.no_grad():
            if isinstance(k, ExpertKernel):
                y = k(x.reshape(-1, _hidden_of(self, eid))).view(x.shape)
            else:
                y = expert_forward(k, x.reshape(-1, _hidden_of(self, eid)).float()).view(x.shape)
        return rnd(y)

    async def compute_here(self, items: list[tuple[str, torch.Tensor]]) -> list[torch.Tensor]:
        """Experts with no allowed host, computed on this node from the model files: private mode
        never sends a vector to an untrusted node, and does not fail for want of one."""
        return await asyncio.to_thread(lambda: [self._compute_here(eid, x) for eid, x in items])

    async def call_coordinator(self, op: str, payload=None, timeout: float = 30.0):
        if self.coordinator:
            return await self.coordinator.handle(op, payload or {})
        coords = [n for n, m in self.members.items() if m.get("coordinator")]
        if not coords:
            raise ConnectionError("no coordinator in the membership view")
        coords = [n for n in coords if n not in mm.foreign_of(self)]
        if not coords:
            raise ConnectionError("no coordinator in the membership view runs this node's model")
        lan = [n for n in coords if not self.members[n].get("key")]      # a LAN coordinator outranks a far one
        target = min(lan or coords)
        if op == "node_report" and self.members[target].get("key") and isinstance(payload, dict) \
                and "telemetry" in payload:          # a far coordinator gets the peer view (telemetry.rs)
            payload = {**payload, "telemetry": telemetry_view(json.dumps(payload["telemetry"]), "peer")}
        return await control(self.stub_for(target), op, payload, timeout=timeout)

    async def _fetch_route(self, eid: str):
        if not self.coordinator and self._followed_coordinator() is None \
                and any(m.get("coordinator") for m in self.members.values()):
            # Every coordinator here runs another model: this node hosts its own experts, all of them and
            # its extra models' too, until one of its model joins (whose first renewal answer drops what it
            # placed elsewhere). An expert it doesn't load is nobody's here.
            mine = self.models.expert_ids()
            if eid not in mine:
                return None
            async with self.__dict__.setdefault("_alone_lock", asyncio.Lock()):
                if self.hosted.get(eid) != "active":
                    await self.hosting_order("host_experts", {"eids": mine, "model_id": self.model_id})
            return 0, [self.node_id]
        r = await self.call_coordinator("route_get", {"expert_id": eid}, timeout=5)
        return (r["version"], r["hosts"]) if r else None

    # -- work verification, reputation and model integrity (verify.py) ---------------------
    def _init_verification(self) -> None:
        self.release_error = None
        # Pinned signers come from the command line (brahma passes config.json's release_keys to every
        # node, federated or not) and, on a federated node, from config.json as it is now.
        trusted = set(self.cfg.release_keys or [])
        if self.cfg.identity_home:
            trusted |= set(self._config().get("release_keys") or [])
        src = self.spec.source_dir
        try:
            self.release = verify.load_release(src, trusted or None)
            if self.release is None and trusted and src:
                # with signers pinned, a missing manifest is not "no checks": deleting it must not turn them off
                raise verify.IntegrityError(f"release signers are pinned but {src} has no {verify.RELEASE_FILE}")
        except (verify.IntegrityError, OSError, ValueError) as e:
            self.release, self.release_error = None, f"release manifest refused: {e}"
            log.error("node %d: %s; refusing to serve experts", self.node_id, self.release_error)
        if self.release or self.release_error:
            self.experts.check = self._check_expert
            self.experts.check_kernel = self._check_kernel
        self._dense_check: asyncio.Future | None = None
        self._ref_cache: dict = {}                # eid, or (eid, ggml format) -> kernel
        self._ref_lock = threading.Lock()
        policy = verify.Policy(**self.cfg.verify)
        rep = verify.Reputation(os.path.join(self.dir, "reputation.db"), policy.probation_checks)
        self.reputation = rep                     # the one reputation: verification feeds it, P2 probation reads it
        self.verifier = verify.Verifier(
            policy, rep, key_of=self._verify_key, reference=self.reference_compute, dispatch=self._verify_dispatch,
            copies=self.routing.hosts,
            experts_on=lambda h: [e for e in self.routing.experts_on(h) if not mm.ns_of(e)],
            public_hosts=lambda: [n for n in list(self.members) if self._verify_key(n)[1] and n not in self.foreign],
            # what the peer claims, not the probation share _probation scales it to
            capacity_of=lambda n: (self.members.get(n) or {}).get("claimed_capacity") or self.capacity_of(n),
            my_capacity=self.capacity,
            rtt_of=lambda n: self.members.get(n, {}).get("rtt_ms"), encoding_for=self.wire_encoding,
            digest_of=self._peer_digest, release=self.release, self_id=self.node_id, hidden=self.spec.hidden,
            on_verified=self._receipt_verified, may_see=lambda h: self.trust.trusted(h),
            independent=self._independent)
        # xprec: this node's expert kernels (routing prefers exact copies)
        self.discovery.update_info(xprec=dtype_name(kernels.numeric_dtype(self.kernel_dtype)))
        if int(getattr(self.cfg, "hot_expert_copies", 1) or 1) > 1:
            self.discovery.update_info(xrows=kernels.rows_exact(self.kernel_dtype))
        if self.release:                          # beacons and views carry it, for far-site members
            self.discovery.update_info(release=self.release.digest)
        if self.federation:                       # LAN-only meshes keep routing exactly as before
            self._route_trust = True
            self.verifier.on_trust = self._sync_trust
            self._sync_routing()

    def _independent(self, a: int, b: int) -> bool:
        """May copy `b` referee copy `a`'s answer? A trusted (own) node may referee anyone; two
        untrusted copies only when another operator runs them: another key (a far site's members
        count as their leader's) and another /24 or /48 (privacy.operator_of)."""
        if self.trust.trusted(b) or self.trust.trusted(a):
            return True
        ka, kb = self._verify_key(a)[0], self._verify_key(b)[0]
        if (verify.voucher_of(ka) or ka) == (verify.voucher_of(kb) or kb):
            return False
        ma = self.members.get(a) or self.federated.get(a) or {}
        mb = self.members.get(b) or self.federated.get(b) or {}
        return privacy.operator_of(ma) != privacy.operator_of(mb)

    def _verify_key(self, nid: int) -> tuple[str, bool]:
        """(reputation key, is public): federated peers by their key; LAN members are the own mesh."""
        m = self.members.get(nid) or self.federated.get(nid) or {}
        if m.get("key"):
            return m["key"], True
        if self.federation and nid in self.members and nid != self.node_id and not self._on_my_lan(nid):
            # A far site's LAN member, reached through its leader: keyed under the leader's key (which
            # vouches for it and shares its failures), so a new node id does not start a clean history.
            lead = getattr(self, "view_leader", None)
            lk = (self.members.get(lead) or self.federated.get(lead) or {}).get("key") if lead != nid else None
            return (verify.voucher_key(lk, nid) if lk else f"unvouched:{nid}"), True
        return f"node:{nid}", False

    def _check_vouched(self, members: dict) -> None:
        """Release check for far-site members a leader vouches for: their view entry must carry our
        release digest (a federated peer's own signed record is checked at the handshake)."""
        if not self.federation or self.release is None:
            return
        for nid, m in members.items():
            if nid != self.node_id and not m.get("key") and nid not in self.federated and not self._on_my_lan(nid):
                self.verifier.check_release(nid, m.get("release"))

    def _file_tag(self, eid: str):
        try:
            st = os.stat(self.experts.path(eid))
            return (st.st_ino, st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _check_expert(self, eid: str, w, fresh: bool = False) -> None:
        """`w`: a hosted expert file's raw bytes (before anything is built from them) or weights.
        The hosted file is checked once per copy of that file (inode, size, mtime); `fresh` weights
        (pulled from a peer, or from the model source) are always hashed."""
        if self.release_error:
            raise verify.IntegrityError(self.release_error)
        try:
            self.release.check_expert(eid, w, None if fresh else self._file_tag(eid))
        except verify.IntegrityError:
            self.hosted.pop(eid, None)           # stop advertising it: the lease lapses, routes move
            self._unhost_soon(eid)
            raise

    def _check_kernel(self, eid: str, buf, meta: dict) -> None:
        """A kernel file shipped with the model (`brahma quantize`) is used only when the release lists
        it and it was built from the release's expert file."""
        if self.release_error:
            raise verify.IntegrityError(self.release_error)
        if mm.ns_of(eid):
            raise verify.IntegrityError(f"{eid}: kernel files of an extra model are not checked")
        self.release.check_kernel(eid, buf, meta)

    async def _dense_ok(self, src: str) -> bool:
        if self._dense_check is None:
            self._dense_check = asyncio.ensure_future(asyncio.to_thread(self.release.check_file, src, W.DENSE_FILE))
        return await self._dense_check

    def reference_compute(self, eid: str, x: torch.Tensor, precision: str | None = None) -> torch.Tensor:
        """Our own FP32 output for an expert, from the model source (checked against the release
        when there is one), or with `precision` a ggml format (kernels.GGML_DTYPES) the output a
        host running that format must give: the same quantization of the same FP16 weights. Used by
        spot checks, canaries, challenges and the refused-host fallback; a separate small cache, so
        checks never evict served experts."""
        key = eid if precision is None else (eid, precision)
        with self._ref_lock:
            k = self._ref_cache.pop(key, None)
            if k is None:
                w = self._load_source(eid)
                if self.release:
                    self.release.check_expert(eid, w)
                if W.stored_format(w):
                    k = ExpertKernel(w, W.stored_format(w), limit=swiglu_limit(self, eid))
                else:
                    w = {n: v.float() for n, v in w.items()}
                    k = ExpertKernel(w, precision or torch.float32, limit=swiglu_limit(self, eid)) \
                        if is_swiglu(w) or (precision and W.is_relu2(w)) else w
            self._ref_cache[key] = k
            while len(self._ref_cache) > 8:
                self._ref_cache.pop(next(iter(self._ref_cache)))
        with torch.no_grad():
            if isinstance(k, ExpertKernel):
                return k(x.reshape(-1, _hidden_of(self, eid)).float()).view(x.shape)
            return expert_forward(k, x.reshape(-1, _hidden_of(self, eid)).float()).view(x.shape)

    async def _verify_dispatch(self, host: int, eid: str, tensor, layer: int):
        """One expert call in the normal batch format (spot-check redundancy, canaries, challenges)."""
        msg = pb.ExpertBatch(items=[pb.ExpertWork(expert_id=eid, tensor=tensor,
                                                  routing_version=self.routing.version(eid) or 0)],
                             source_shard_id=self.node_id, source_board_id=self.cfg.board, layer_index=layer)
        if host == self.node_id:
            resp = await self.DispatchExpertBatch(msg, None)
        else:
            resp = await self.stub_for(host).DispatchExpertBatch(msg, timeout=20)
        r = resp.items[0]
        if r.status != pb.OK:                   # backpressure or a stale route: not the peer's fault
            raise verify.PeerBusy(f"{eid} on {host}: status {r.status}")
        return r.output, r.kernel

    async def _peer_digest(self, host: int, eid: str) -> str | None:
        try:
            return (await control(self.stub_for(host), "expert_digest", {"expert_id": eid}, timeout=10))["digest"]
        except Exception:
            return None

    # -- data plane -----------------------------------------------------------
    def _compute_one(self, w) -> tuple[pb.Tensor, float, float]:
        """-> (output, wall seconds, math seconds to emulate)."""
        t0 = time.perf_counter()
        self.experts.pin(w.expert_id)
        try:
            x = quant.from_proto(w.tensor)
            y = self._compute(w.expert_id, x)
            math_s = self._math_cost(w.expert_id, x)
        finally:
            self.experts.unpin(w.expert_id)
        wall = time.perf_counter() - t0
        return quant.to_proto(y, w.tensor.encoding), wall, (wall if math_s is None else math_s)

    def _math_cost(self, eid: str, x: torch.Tensor) -> float | None:
        k = self.experts.cache.get(eid)
        if isinstance(k, ExpertKernel):
            return k.cost() * max(1, x.numel() // _hidden_of(self, eid))
        return None

    @staticmethod
    def _row_runs(keys: list[tuple[str, int]]) -> list[range]:
        """Index runs over (expert, rows) items: consecutive one-row items for the same expert (a batched
        decode step's chats, ExpertKernel.rows) form one run; every other item is a run of its own."""
        runs, i = [], 0
        while i < len(keys):
            j = i + 1
            if keys[i][1] == 1:
                while j < len(keys) and keys[j] == keys[i]:
                    j += 1
            runs.append(range(i, j))
            i = j
        return runs

    def _rows_of_expert(self, eid: str, X: torch.Tensor) -> torch.Tensor:
        """[n, H] one-row inputs for one expert -> [n, H], each row as its own call computes it."""
        k = self.experts.get(eid)
        with torch.no_grad():
            if isinstance(k, ExpertKernel):
                return k.rows(X)
            return torch.cat([expert_forward(k, X[i:i + 1]) for i in range(X.shape[0])])

    def _compute_run(self, run: list) -> list[tuple[pb.Tensor, float, float]]:
        """_compute_one over a run of one-row items for one expert, its weights read once for the run."""
        if len(run) == 1:
            return [self._compute_one(run[0])]
        eid = run[0].expert_id
        t0 = time.perf_counter()
        self.experts.pin(eid)
        try:
            xs = [quant.from_proto(w.tensor) for w in run]
            Y = self._rows_of_expert(eid, torch.cat([x.reshape(1, -1) for x in xs]))
            math_s = self._math_cost(eid, xs[0])
        finally:
            self.experts.unpin(eid)
        wall = (time.perf_counter() - t0) / len(run)
        return [(quant.to_proto(Y[i:i + 1].view(x.shape), w.tensor.encoding), wall, wall if math_s is None else math_s)
                for i, (w, x) in enumerate(zip(run, xs))]

    def _compute_batch(self, work: list) -> list[tuple[pb.Tensor, float, float]]:
        """All of one layer's experts for this host in one native call where it can (on the GPU for
        experts the Rust kernels put there), else in parallel on the node's cores."""
        if self._native_ok([w.expert_id for w in work]):
            res = self._native_layer([(w.expert_id, quant.from_proto(w.tensor)) for w in work])
            if res is not None:
                return [(quant.to_proto(y, w.tensor.encoding), wall, m) for w, (y, wall, m) in zip(work, res)]
        keys = [(w.expert_id, w.tensor.shape[0] if len(w.tensor.shape) > 1 else 1) for w in work]
        runs = [[work[i] for i in r] for r in self._row_runs(keys)]
        if len(work) == 1 or self._serial_ok(keys) or self._batched_decode(keys, runs):
            return [r for run in runs for r in self._compute_run(run)]
        return [r for rs in self.pool.map(self._compute_run, runs) for r in rs]

    async def DispatchExpertBatch(self, req, ctx):
        """One round trip, one hand-off to the worker pool for every expert a layer needs here
        (instead of an event-loop hop, thread hop and encode per expert)."""
        t0 = time.perf_counter()
        status: dict[int, int] = {}
        work = []
        framed = req.HasField("frame")
        if framed:
            await self._read_frame(req, ctx)
        if len(req.items) > BATCH_ITEMS_MAX:
            msg = f"ExpertBatch: {len(req.items)} items, more than {BATCH_ITEMS_MAX}"
            if ctx is not None:
                await ctx.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, msg)
            raise ValueError(msg)
        other = _other_models_call(self, req, ctx)
        for i, w in enumerate(req.items):
            if other or w.expert_id not in self.hosted or not _fits(self, w.expert_id, w.tensor):
                status[i] = pb.NOT_HOSTED
            else:
                work.append((i, w))
        if work and not self._admit(len(work)):
            for i, w in work:
                self._reject(w.expert_id)
                status[i] = pb.OVERLOADED
            work = []
        outs: dict[int, pb.Tensor] = {}
        if work:
            if self.status == "HIBERNATING":
                self.status = "ACTIVE"
            self.remote_batches += 1                 # queued or computing: no inline work meanwhile
            try:
                outs = await self._dispatch_work(work, int(req.source_board_id))
            finally:
                self.remote_batches -= 1
            for i in outs:
                status[i] = pb.OK
        res = pb.ExpertBatchResult(
            items=[pb.ExpertResult(expert_id=w.expert_id, output=outs.get(i), status=status[i],
                                   kernel=self._served_kernel(w.expert_id) if i in outs else verify.K_UNKNOWN)
                   for i, w in enumerate(req.items)],
            compute_ms=(time.perf_counter() - t0) * 1e3, queue_depth=self.inflight)
        if framed:
            quant.frame_results(res)
        return res

    async def _read_frame(self, batch, ctx) -> None:
        """ExpertBatch.frame into per-item tensors, or refuse the call. Each item takes its own
        slice, so a frame never expands past the bytes it arrived in."""
        try:
            if len(batch.items) > BATCH_ITEMS_MAX:
                raise quant.FrameError(f"ExpertBatch: {len(batch.items)} items, more than {BATCH_ITEMS_MAX}")
            quant.expand_frame(batch)
        except quant.FrameError as e:
            if ctx is not None:
                await ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
            raise

    def _admit(self, n: int) -> bool:
        """A batch's hosted items are admitted together or not at all: one refused item made the
        sender re-send it alone, a second round trip for the layer. A batch larger than the queue
        limit is still admitted on an idle node, so it can never be refused forever."""
        return self.inflight == 0 or self.inflight + n <= self.max_queue_depth

    def _reject(self, eid: str) -> None:
        self.rejected += 1
        self.reject_log.append((time.time(), eid))

    def _served_kernel(self, eid: str) -> int:
        """ExpertResult.kernel: the precision of the kernel that computed `eid` here (its cache entry;
        a non-SwiGLU expert runs at FP32 from its weights; evicted already: the node's precision)."""
        k = self.experts.cache.get(eid)
        if isinstance(k, ExpertKernel):
            return verify.kernel_of(kernels.numeric_dtype(k.dtype))
        return verify.K_FP32 if k is not None else verify.kernel_of(kernels.numeric_dtype(self.kernel_dtype))

    async def _dispatch_work(self, work: list, board: int) -> dict[int, pb.Tensor]:
        """Admitted (index, ExpertWork) items computed on this node's cores. -> {index: output}."""
        outs: dict[int, pb.Tensor] = {}
        slots = min(len(work), self.cores)
        await self._acquire_slots(slots)
        held = [slots]                               # _in_thread hands these to the thread on a cancel
        self.inflight += len(work)
        for _, w in work:
            self.expert_inflight[w.expert_id] += 1
        try:
            t1 = time.perf_counter()
            res = await self._in_thread(held, self._compute_batch, [w for _, w in work])
            wall = time.perf_counter() - t1
            if self.cfg.emulate:
                # Emulated hardware runs experts on independent cores, one round of `cores`
                # at a time; each round lasts as long as its slowest expert's math.
                costs = sorted((m for _, _, m in res), reverse=True)
                target = sum(costs[i] for i in range(0, len(costs), self.cores)) * self.emul_factor
                extra = target - wall
                if extra > 0:
                    await asyncio.sleep(extra)
            now = time.time()
            for (i, w), (t, svc, m) in zip(work, res):
                outs[i] = t
                self.calls.append((now, w.expert_id, board,
                                   max(svc, m * self.emul_factor) if self.cfg.emulate else svc))
                self.served += 1
        finally:
            for _ in range(held[0]):
                self.compute_slots.release()
            self.inflight -= len(work)
            for _, w in work:
                self.expert_inflight[w.expert_id] -= 1
            self.last_active = time.time()
        return outs

    # -- paired devices (brahma-expertd's devices hub: native/dataplane/src/devices) ------------
    def devices_stats(self) -> dict | None:
        """The devices hub's stats from brahma-expertd's last status, or None while it is off."""
        st = self.expertd.last_status if self.expertd is not None else None
        d = (st or {}).get("devices")
        return d if isinstance(d, dict) and d.get("on") else None

    def devices_serving(self) -> bool:
        """A paired device holds one of this node's experts: its items go through brahma-expertd,
        which sends them to the device."""
        d = self.devices_stats()
        return bool(d and d.get("experts"))

    async def _in_thread(self, held: list, fn, *args):
        """fn(*args) in a worker thread. If the caller is cancelled first (a hedge lost), the thread
        runs on, and the held[0] slots go back when it finishes, not when the caller gives up (the
        caller's finally then releases none)."""
        fut = asyncio.get_running_loop().run_in_executor(
            None, functools.partial(contextvars.copy_context().run, fn, *args))
        try:
            return await asyncio.shield(fut)
        except asyncio.CancelledError:
            if not fut.done():
                n, held[0] = held[0], 0

                def done(f) -> None:
                    f.cancelled() or f.exception()      # retrieved: no "exception never retrieved" log
                    for _ in range(n):
                        self.compute_slots.release()
                fut.add_done_callback(done)
            raise

    async def _acquire_slots(self, n: int) -> None:
        """Take `n` compute slots as one unit. Taking them one by one let concurrent batches each
        hold part of the slots and wait forever for the rest (4 concurrent chats x 8 experts on
        12 cores deadlocked); with the lock, only one batch is ever partway through acquiring."""
        got = 0
        try:
            async with self._slot_lock:
                for _ in range(n):
                    await self.compute_slots.acquire()
                    got += 1
        except BaseException:                       # cancelled midway (a hedge lost): give them back
            for _ in range(got):
                self.compute_slots.release()
            raise

    # -- local fast path (performance workstream) -----------------------------
    async def run_local_batch(self, items: list[tuple[str, torch.Tensor]],
                              source_board: int | None = None) -> list[tuple[int, torch.Tensor | None]]:
        """The token node's own experts, without protobuf or wire quantization: FP32 rows in,
        FP32 rows out, same admission and accounting as DispatchExpertBatch. -> [(status, y)]."""
        out: list[tuple[int, torch.Tensor | None]] = []
        work = []
        local = getattr(self, "local_copies", ())   # --local-chats: this node's own chats only
        for i, (eid, x) in enumerate(items):
            if eid not in self.hosted and eid not in local:
                out.append((pb.NOT_HOSTED, None))
            else:
                out.append((pb.OK, None))
                work.append((i, eid, x))
        if work and not self._admit(len(work)):
            for i, eid, _ in work:
                self._reject(eid)
                out[i] = (pb.OVERLOADED, None)
            work = []
        if not work:
            return out
        if self.status == "HIBERNATING":
            self.status = "ACTIVE"
        board = int(self.cfg.board if source_board is None else source_board)
        await self._local_work(work, board, out)
        return out

    async def _local_work(self, work: list, board: int, out: list) -> None:
        """Admitted (index, expert, rows) items computed on this node's cores, into out[index]."""
        slots = min(len(work), self.cores)
        await self._acquire_slots(slots)
        held = [slots]                               # _in_thread hands these to the thread on a cancel
        self.inflight += len(work)
        for _, eid, _ in work:
            self.expert_inflight[eid] += 1
        try:
            items = [(eid, x) for _, eid, x in work]
            if self._inline_ok(items):
                res = self._local_compute(items)            # a small decode step: no thread hand-off
            else:
                res = await self._in_thread(held, self._local_compute, items)
            if self.cfg.emulate:
                costs = sorted((m for _, _, m in res), reverse=True)
                extra = sum(costs[i] for i in range(0, len(costs), self.cores)) * self.emul_factor \
                    - sum(w for _, w, _ in res)
                if extra > 0:
                    await asyncio.sleep(extra)
            now = time.time()
            for (i, eid, _), (y, svc, m) in zip(work, res):
                out[i] = (pb.OK, y)
                self.calls.append((now, eid, board, max(svc, m * self.emul_factor) if self.cfg.emulate else svc))
                self.served += 1
        finally:
            for _ in range(held[0]):
                self.compute_slots.release()
            self.inflight -= len(work)
            for _, eid, _ in work:
                self.expert_inflight[eid] -= 1
            self.last_active = time.time()

    def _local_one(self, item: tuple[str, torch.Tensor]) -> tuple[torch.Tensor, float, float]:
        eid, x = item
        t0 = time.perf_counter()
        self.experts.pin(eid)
        try:
            y = self._compute(eid, x)
            m = self._math_cost(eid, x)
        finally:
            self.experts.unpin(eid)
        wall = time.perf_counter() - t0
        return y, wall, (wall if m is None else m)

    def _local_run(self, run: list) -> list[tuple[torch.Tensor, float, float]]:
        """_local_one over a run of one-row items for one expert, its weights read once for the run."""
        if len(run) == 1:
            return [self._local_one(run[0])]
        eid = run[0][0]
        t0 = time.perf_counter()
        self.experts.pin(eid)
        try:
            Y = self._rows_of_expert(eid, torch.cat([x.reshape(1, -1) for _, x in run]))
            m = self._math_cost(eid, run[0][1])
        finally:
            self.experts.unpin(eid)
        wall = (time.perf_counter() - t0) / len(run)
        return [(Y[i:i + 1].view(x.shape), wall, wall if m is None else m) for i, (_, x) in enumerate(run)]

    def _native_ok(self, eids) -> bool:
        """Native kernels are on and every one of these experts is a resident kernel. A node whose
        _compute was replaced on the instance (instrumented or tampered with in tests) keeps the
        per-expert path, so the replacement sees every call."""
        if "_compute" in self.__dict__:
            return False
        return kernels.native() is not None and all(isinstance(self.experts.cache.get(e), ExpertKernel) for e in eids)

    def _native_layer(self, items: list) -> list[tuple[torch.Tensor, float, float]] | None:
        """[(expert, x)] -> [(y, wall, math)]: every item in one native call (kernels.run_layer: one
        persistent pool, the GIL released), or None when native kernels can't take them all."""
        if not self._native_ok(eid for eid, _ in items):
            return None
        eids = [eid for eid, _ in items]
        for eid in eids:
            self.experts.pin(eid)
        try:
            ks = [self.experts.get(eid) for eid in eids]
            threads = max(1, min(self.cores, max(len(items), torch.get_num_threads())))
            t0 = time.perf_counter()
            with torch.no_grad():
                ys = kernels.run_layer([(k, x.view(-1, _hidden_of(self, e))) for k, (e, x) in zip(ks, items)], threads)
            if ys is None:
                return None
            wall = (time.perf_counter() - t0) / len(items)
            out = []
            for (eid, x), y in zip(items, ys):
                m = self._math_cost(eid, x)
                out.append((y.view(x.shape), wall, wall if m is None else m))
            return out
        finally:
            for eid in eids:
                self.experts.unpin(eid)

    def _cpu_layer(self, pairs: list) -> list[torch.Tensor]:
        """[(ExpertKernel, x)] -> [y] on all of this node's cores: one native call, else back to back
        at several torch threads, else on the expert pool."""
        threads = max(1, min(self.cores, max(len(pairs), torch.get_num_threads())))
        ys = kernels.run_layer(pairs, threads)
        if ys is not None:
            return ys
        if len(pairs) == 1 or torch.get_num_threads() > 1:
            return [k(x) for k, x in pairs]
        return list(self.pool.map(lambda p: p[0](p[1]), pairs))

    def _local_compute(self, items: list) -> list[tuple[torch.Tensor, float, float]]:
        res = self._native_layer(items)
        if res is not None:
            return res
        mode = getattr(self.cfg, "expert_parallel", "auto")
        keys = [(eid, x.shape[0] if x.dim() > 1 else 1) for eid, x in items]
        runs = [[items[i] for i in r] for r in self._row_runs(keys)]
        # With several intra-op threads every matmul already uses the cores; fanning the experts out
        # to the pool as well put pool workers x threads on the CPU (64 on an 8-vCPU host) and made
        # experts above the serial threshold (Granite 3B, Qwen3) several times slower.
        if mode == "serial" or (mode == "auto" and (len(items) == 1 or torch.get_num_threads() > 1)) \
                or (mode == "auto" and (self._serial_ok(keys) or self._batched_decode(keys, runs))):
            return [r for run in runs for r in self._local_run(run)]
        return [r for rs in self.pool.map(self._local_run, runs) for r in rs]

    # Below this many multiply-adds per batch, one thread beats a fan-out to the pool. Measured on
    # an M-series Mac: a Granite decode step (8 experts x 1 row, 12.6M) runs ~25% faster serially.
    SERIAL_MAX_MACS = 16e6

    def _inline_ok(self, items: list) -> bool:
        """Compute on the event loop itself: --inline-compute on (or auto), not emulating, and the
        batch is one the serial path would run anyway (resident experts, a decode step's math)."""
        if getattr(self.cfg, "inline_compute", "auto") == "off" or self.cfg.emulate:
            return False
        if getattr(self.cfg, "expert_parallel", "auto") == "pool":
            return False
        if getattr(self, "remote_batches", 0):
            return False          # a peer's batch is queued or computing: its reply needs the loop
        return self._serial_ok((eid, x.shape[0] if x.dim() > 1 else 1) for eid, x in items)

    def _batched_decode(self, keys: list[tuple[str, int]], runs: list[range]) -> bool:
        """A batched decode step's items (one row each, some expert asked for by several chats), every
        expert resident. They run back to back on one thread, each expert's run while its weights are
        cached: on the pool the many small calls contended for the GIL (an M4 Max node, 4 chats: 28.9
        tokens/s on the pool against 47.6 serial)."""
        if len(runs) == len(keys) or any(rows != 1 for _, rows in keys):
            return False
        return all(isinstance(self.experts.cache.get(eid), ExpertKernel) for eid, _ in keys)

    def _serial_ok(self, items) -> bool:
        """True when every expert is resident and their math is small (a decode step): handing
        each one to a pool thread costs more than running them back to back. Counted in
        multiply-adds, not timed, so it doesn't depend on how busy the machine was."""
        total = 0
        for eid, rows in items:
            k = self.experts.cache.get(eid)
            if not isinstance(k, ExpertKernel):
                return False                               # a miss: load in parallel on the pool
            total += 3 * k.hidden * k.ffn * max(1, int(rows))
            if total > self.SERIAL_MAX_MACS:
                return False
        return True

    def _compute(self, eid: str, x: torch.Tensor) -> torch.Tensor:
        k = self.experts.get(eid)
        with torch.no_grad():
            if isinstance(k, ExpertKernel):
                return k(x.view(-1, _hidden_of(self, eid))).view(x.shape)
            return expert_forward(k, x.view(-1, _hidden_of(self, eid))).view(x.shape)

    async def op_invalidate_routes(self, p):
        """A batch of route updates from the coordinator: [[expert_id, version, hosts, change], ...].
        Each one goes through RoutingClient.invalidate (older versions and implausible jumps are
        dropped); malformed entries are skipped."""
        routes = p.get("routes") if isinstance(p, dict) else None
        if not isinstance(routes, list) or len(routes) > MAX_INVALIDATIONS:
            raise ValueError("invalidate_routes: routes must be a list of at most %d" % MAX_INVALIDATIONS)
        applied = skipped = 0
        try:
            _check_model(self, p.get("model_id"))
        except ValueError as e:                      # another model's routes: not this node's
            log.debug("invalidate_routes: %s", e)
            return {"applied": 0, "skipped": len(routes)}
        for it in routes:
            try:
                eid, version, hosts, _change = it
                check_expert_id(eid)
                if isinstance(version, bool) or not isinstance(version, int) or not isinstance(hosts, list) \
                        or len(hosts) > 4096 or any(isinstance(h, bool) or not isinstance(h, int) for h in hosts):
                    raise ValueError
            except (TypeError, ValueError):
                skipped += 1
                continue
            applied += bool(self.routing.invalidate(eid, version, hosts))
        kick = self.__dict__.get("_mesh_kick")       # hfengine._mesh_loop: the front hears it now
        if applied and kick is not None:
            kick.set()
        return {"applied": applied, "skipped": skipped}

    async def FetchExpert(self, req, ctx):
        eid = req.expert_id
        try:
            check_expert_id(eid)
        except ValueError as e:
            await ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))
        try:
            _check_model(self, dict(ctx.invocation_metadata() or ()).get(MODEL_HEADER))
        except ValueError as e:
            await ctx.abort(grpc.StatusCode.FAILED_PRECONDITION, str(e))
        if eid not in self.hosted and not self.experts.on_disk(eid):
            await ctx.abort(grpc.StatusCode.NOT_FOUND, f"{eid} not on this node")
        blob = await asyncio.to_thread(self.experts.blob, eid)       # the canonical expert file's bytes
        ck = await asyncio.to_thread(W.digest_bytes, blob)
        step = 1 << 20
        for i in range(0, len(blob), step):
            last = i + step >= len(blob)
            yield pb.ExpertChunk(data=blob[i:i + step], checksum=ck if last else "", last=last)

    # -- control plane --------------------------------------------------------
    def _session_caller(self, md: dict) -> int | None:
        """The member id behind a federated session token (None if unknown or expired)."""
        key = self.federation.session_key(md) if self.federation else None
        if not key:
            return None
        for nid, m in list(self.federated.items()):
            if m.get("key") == key:
                return nid
        return None

    def _followed_coordinator(self) -> int | None:
        """The coordinator call_coordinator() would use: None when this node is one itself."""
        if self.coordinator:
            return None
        coords = [n for n, m in self.members.items() if m.get("coordinator") and n not in mm.foreign_of(self)]
        lan = [n for n in coords if not self.members[n].get("key")]
        return min(lan or coords) if coords else None

    def _authorize_federated(self, op: str, payload, md: dict) -> None:
        """Raise PermissionError unless a federated session may call `op` (see FEDERATED_OPS)."""
        if op in FEDERATED_OPS:
            return
        caller = self._session_caller(md)
        if op in FOLLOWED_COORDINATOR_OPS:
            if caller is not None and caller == self._followed_coordinator():
                return
            raise PermissionError(f"{op} is accepted only from the coordinator this node follows")
        if op in FEDERATED_COORDINATOR_OPS and self.coordinator:
            if caller is None or caller not in self.members:
                raise PermissionError(f"{op}: not a member of this mesh")
            if op in OWN_ID_OPS and (not isinstance(payload, dict) or payload.get("node_id") != caller):
                raise PermissionError(f"{op} is accepted only for the caller's own node id")
            return
        raise PermissionError(f"{op} is not offered to federated peers")

    async def Control(self, req, ctx):
        try:
            md = {k: v for k, v in (ctx.invocation_metadata() or ())}
            if req.op.startswith("front_"):
                # the front's own calls (Bridge::own): it alone sets this listener, and its ports refuse these ops
                if md.get(LISTENER_HEADER) != "expertd":
                    raise PermissionError(f"{req.op} is the front's")
                payload = json.loads(req.json) if req.json else {}
                return pb.ControlResponse(ok=True, json=json.dumps(await self._front_op(req.op, payload)))
            # a call on the federation port (the front passes on only a live session's, or an open op)
            federated = SESSION_HEADER in md or md.get(LISTENER_HEADER) == "federation"
            if federated and len(req.json) > SESSION_MAX_BYTES:
                # sized before parsing: json.loads of a large body would hold the event loop
                raise PermissionError(f"{req.op}: request too large")
            payload = json.loads(req.json) if req.json else {}
            capabilities.require_op(req.op)              # an op whose capability is off (docs/capabilities.md)
            if federated:
                self._authorize_federated(req.op, payload, md)
            if self.coordinator and req.op in self.coordinator.OPS:
                out = await self.coordinator.handle(req.op, payload)
            elif req.op == "telemetry" and federated:
                caller = self._session_caller(md)
                trust = getattr(self, "trust", None)
                out = self.telemetry("peer" if caller is not None and trust is not None and trust.trusted(caller)
                                     else "untrusted")
            else:
                handler = getattr(self, f"op_{req.op}", None)
                if handler is None:
                    return pb.ControlResponse(ok=False, error=f"unknown op {req.op}")
                out = await handler(payload)
            return pb.ControlResponse(ok=True, json=json.dumps(out))
        except (PermissionError, ValueError, KeyError) as e:
            # refusals and bad input from callers: no traceback (a flood would fill the log)
            self.control_refusals = getattr(self, "control_refusals", 0) + 1
            log.debug("control %s refused: %s: %s", req.op, type(e).__name__, str(e)[:200])
            return pb.ControlResponse(ok=False, error=f"{type(e).__name__}: {str(e)[:500]}")
        except Exception as e:
            log.exception("control %s failed", req.op)
            return pb.ControlResponse(ok=False, error=f"{type(e).__name__}: {e}")

    async def op_view(self, p):
        """This node's membership view. The front answers LAN callers itself (a follower fetches the
        leader's when its beacon digest changes); a federated session's call comes here."""
        return self.discovery.view

    # -- what this node reports about itself (brahma._native.telemetry_report, telemetry.rs) -----------
    # The report is assembled and trimmed in Rust; what only this process knows goes in as plain parts.
    async def op_telemetry(self, p):
        return self.telemetry()

    def telemetry(self, view: str = "full") -> dict:
        """This node's report in `view`: "full", "peer" (a federated peer, or a far coordinator) or
        "untrusted" (a session peer outside privacy.Trust). See telemetry.rs for what each leaves out."""
        return telemetry_report(json.dumps(self._telemetry_parts()), view)

    def version_info(self) -> dict:
        """This node's software and protocol versions, and peers refused for another protocol major."""
        # /api/info calls this from the dashboard's HTTP thread while the event loop edits both
        # collections; list() copies them in one C call under the GIL, so iteration cannot race.
        refused = [{k: r.get(k) for k in ("node_id", "host", "protocol", "software", "reason")}
                   for r in list(self.discovery.refused.values())]
        if self.federation:
            refused += [{"peer": r["peer"], "reason": r["reason"]} for r in list(self.federation.refusals)]
        return {**version.describe(), "refused_peers": refused}

    def _front_status(self, part: str):
        """A part of the front's last status (expertd.ExpertServer.last_status), or None."""
        st = getattr(getattr(self, "expertd", None), "last_status", None) or {}
        v = st.get(part)
        return v if isinstance(v, dict) else None

    def _telemetry_parts(self) -> dict:
        """What only this process knows, for telemetry_report: the calls and rejections in the
        plasticity window (raw, aggregated in Rust), the engine's samples and counters, and the
        node's own figures."""
        now, window = time.time(), self.cfg.plasticity.window_s
        while self.calls and now - self.calls[0][0] > window:
            self.calls.popleft()
        while self.reject_log and now - self.reject_log[0][0] > window:
            self.reject_log.popleft()
        e = self.engine
        return {
            "calls": list(self.calls), "rejects": list(self.reject_log), "window_s": window,
            "last_active": self.last_active, "token_latency": list(e.token_latency), "int4_errors": list(getattr(e, "int4_mae", ())),
            "node_id": self.node_id, "board": self.cfg.board, "tier": self.tier, "capacity": self.capacity,
            "emul_factor": round(self.emul_factor, 2), "emulated": bool(self.cfg.emulate),
            "ram_gb": config.TIERS.get(self.tier, {}).get("ram_gb") if self.cfg.emulate else self.profile["ram_gb"],
            "label": config.TIERS.get(self.tier, {}).get("label"),
            "status": self.status, "inflight": self.inflight, "cores": self.cores,
            "max_queue_depth": self.max_queue_depth, "compaction": (self._front_status("store") or {}).get("compaction") or {},
            "hosted": sorted(k for k, v in self.hosted.items() if v == "active"),
            "resident": self.experts.resident(), "max_ram_experts": self.experts.max_experts,
            "kernel": str(self.kernel_dtype).split(".")[-1].replace("float", "fp"),
            "lru": {"hits": self.experts.hits, "misses": self.experts.misses, "evictions": self.experts.evictions},
            "served": self.served, "rejected": self.rejected, "hibernations": self.hibernations,
            "tokens_generated": e.tokens_generated, "tokens_prefilled": e.tokens_prefilled,
            "expert_calls": getattr(e, "expert_calls", 0), "retries": getattr(e, "retries", 0),
            "bytes_by_encoding": dict(getattr(e, "bytes_by_encoding", {})), "bytes_by_link": dict(self.netem.bytes_by_link),
            "routing": {"cached": len(self.routing), "misses": self.routing.misses,
                        "invalidations": self.routing.invalidations},
            "store": {k: (self._front_status("store") or {}).get(k, 0) for k in ("local_reads", "remote_reads")},
            "handoff": (self._front_status("store") or {}).get("handoff") or {}, "epoch": self.view_epoch, "profile": self.profile,
            "embedding_source": getattr(e, "embedding_source", None), "network": getattr(self, "network", None),
            "net": net_compact(getattr(self, "network", None)), "net_live": self.routing.live_stats(),
            "federation": {"key": self.identity.key, "peers": sorted(self.federated),
                           "rejected": self.federation.rejected} if self.federation else None,
            # the public pool and the relays run in the front (brahma-expertd): its last status
            "public": self._front_status("public") if self.public else None,
            # counts only: LAN members' calls the front forwarded to far peers, and its relay's circuits
            "gateway": self._front_status("gateway"),
            "relay": self._front_status("relay"),
            "seeding": self._front_status("seeding"),
            "hedging": e.hedger.stats() if hasattr(e, "hedger") else None,
            "latency_model": self.twin.stats(),
            **self.version_info(),
            "performance": self._perf_parts(),
            "verification": {"on": self.verifier.on, **self.verifier.stats,
                             "release": self.release.digest if self.release else self.release_error,
                             "refused": len(self.verifier.refused)},
            "senses": getattr(self, "senses", None),     # speech models and audio devices (docs/voice.md)
            "generate": self._front_status("generate"),   # generation tasks offered to trusted members
            "geo": getattr(self, "geo", None),           # coarse place for /network (netmap.locate)
            "devices": (self.devices_stats() or {}).get("summary"),   # paired phones and tablets (counts)
        }

    def _perf_parts(self) -> dict | None:
        e = self.engine
        if not hasattr(e, "active_sessions"):            # a stand-in engine has none of these
            return None
        m = kernels._native_mod                          # where INT8 experts run: the Rust kernels, or qkern
        int8 = f"rust ({m.features()['paths']['int8']})" if m is not None and "int8" in kernels.NATIVE_DTYPES \
            else f"qkern ({qkern.STATUS})"
        rs = self.routestats
        return {"local_fast_path": self.cfg.local_fast_path, "local_fast_calls": getattr(e, "local_fast_calls", 0),
                "local_fast_bytes": getattr(e, "local_fast_bytes", 0),
                "kernel_files": {"on": self.experts.kernel_files, "precision": self.experts.kernel_dtype,
                                 "reads": self.experts.kernel_reads, "writes": self.experts.kernel_writes},
                "read_ahead": e.read_ahead_stats() if hasattr(e, "read_ahead_stats") else None,
                "expert_replicas": self.cfg.expert_replicas,
                "mesh_profile": self.mesh_profile.stats(time.monotonic()) if getattr(self, "mesh_profile", None) else None,
                "routing": {"far_ms": getattr(self.cfg, "far_ms", 0.0), "far_skips": self.routing.far_skips,
                            "route_misses": self.routing.misses, "invalidations": self.routing.invalidations,
                            "stale_served": self.routing.stale_served, "zone_skips": self.routing.zone_skips,
                            "live": self.routing.live_stats(512),       # calls this node timed, by host
                            "rows_by_host": dict(e.__dict__.get("rows_by_host", {})),
                            "routes": self.routing.route_shape(),
                            "retries": getattr(e, "retries", 0), "retry_sleeps": getattr(e, "retry_sleeps", 0),
                            # calls past their deadline, and experts computed here for a benched host
                            "deadline_misses": getattr(e, "deadline_misses", 0),
                            "stall_fallbacks": getattr(e, "stall_fallbacks", 0),
                            # prompt rounds that waited for a turn at a host (hfengine._host_gates)
                            "gate_waits": getattr(e, "gate_waits", 0),
                            "gate_wait_s": round(getattr(e, "gate_wait_s", 0.0), 3),
                            # experts this node computed itself after the mesh failed them (no live host,
                            # or failed twice in a layer): hfengine.LOCAL_AFTER_FAILURES
                            "local_rescues": getattr(e, "local_rescues", 0),
                            # the front's knowledge layer (chat/knowledge.rs): counts only (no facts, no
                            # text: those never leave this machine)
                            "knowledge": self._front_status("knowledge") or {"on": False},
                            "reply_status": dict(getattr(e, "reply_status", {})),
                            # expert batches over a link's message size, sent as several messages
                            "split_batches": getattr(e, "split_batches", 0),
                            "split_parts": getattr(e, "split_parts", 0)},
                "local_layers": getattr(e, "local_layers", 0),
                # --local-chats: layers of this node's own chats computed from its whole-model copy
                "local_chats": {"on": bool(getattr(self, "local_copies", ())),
                                "experts": len(getattr(self, "local_copies", ()) or ()),
                                "reason": getattr(self, "local_chats_reason", "off"),
                                "layers": getattr(e, "local_copy_layers", 0)},
                "admission": {"max_sessions": e.max_sessions() if hasattr(e, "max_sessions") else None,
                              "queued": getattr(e, "queued", 0), "waited": getattr(e, "admitted_waits", 0),
                              **self._fallback_stats()},
                # the front's token loop (chat/node.rs) batches decode steps and speculates itself
                "speculate": {"on": getattr(self.cfg, "speculate", "on") != "off"},
                "fanout": e.fanout_stats() if hasattr(e, "fanout_stats") else None,
                "routing_stats": rs.summary() if rs is not None else {"on": False},
                "kernel_dtype": str(self.kernel_dtype).split(".")[-1], "torch_threads": torch.get_num_threads(),
                "int8_kernel": int8, "native_kernels": kernels.NATIVE_STATUS, "gpu": kernels.GPU_STATUS,
                "precision_reason": getattr(self, "precision_reason", None),
                "data_plane": self._data_plane_parts(),
                # event-loop lag and the default thread pool's queue (loopprobe.py)
                "loop": self.loop_probe.stats(),
                **self._model_stats()}

    def _fallback_stats(self) -> dict:
        """Load fallback (loadfallback.py), per model: only on a node that serves several models."""
        lf = getattr(self, "load_fallback", None)
        ms = getattr(self, "models", None)
        if lf is None or ms is None or len(ms) <= 1:
            return {}
        return lf.stats()

    def _model_stats(self) -> dict:
        """Several models (multimodel.py): each one's engine counters, and the orchestrator's picks
        (models, kinds and reasons only: no prompt text). Nothing with one model."""
        ms = getattr(self, "models", None)
        if ms is None or len(ms) <= 1:
            return {}
        per = {}
        for s, e in ms.engines.items():
            per[s] = {"name": getattr(e.spec, "name", s), "primary": s == ms.primary, "loaded": bool(getattr(e, "loaded", False)),
                      "tokens_generated": e.tokens_generated, "tokens_prefilled": e.tokens_prefilled,
                      "active": e.active_sessions, "expert_calls": getattr(e, "expert_calls", 0),
                      "hosted": sum(1 for k, v in self.hosted.items() if v == "active" and mm.ns_of(k) == ("" if s == ms.primary else s)),
                      "read_ahead": e.read_ahead_stats() if hasattr(e, "read_ahead_stats") else None}
        orch = getattr(self, "orchestrator", None)
        return {"models": per, "orchestrator": orch.stats() if orch is not None else None,
                "expert_cache_units": round(self.experts.units(), 2)}

    def _data_plane_parts(self) -> dict:
        """brahma-expertd (this node's expert server) and the native fan-out (this token node's calls)."""
        e, x = self.engine, self.expertd
        dp = getattr(e, "_dataplane", None)
        return {"expert_server": "native" if x is not None and x.ready and x.native else "python",
                "expert_server_mode": getattr(self.cfg, "expert_server", "auto"),
                "expertd": None if x is None else {"ready": x.ready, "gave_up": x.gave_up, "restarts": x.restarts,
                                                   "native": x.native, "serving": len(getattr(x, "serving", ())),
                                                   "refused": len(x.sync_errors), **(x.last_status or {})},
                "native_layers": getattr(e, "native_layers", 0),
                "native_quic_calls": getattr(e, "native_quic_calls", 0),
                "native": dp.stats() if dp else None}

    async def _report(self) -> None:
        """The report to the front each TELEMETRY_PUSH_S (peers' telemetry op and the coordinator
        running there read it), and to the coordinator each telemetry_interval_s, off the lease path."""
        every = getattr(self.cfg, "telemetry_interval_s", 4.0) or 4.0
        sent = 0.0
        while True:
            await asyncio.sleep(min(TELEMETRY_PUSH_S, every))
            front = getattr(self, "expertd", None) is not None and self.expertd.control is not None
            # a coordinator here reads the push (coordinator.rs): no node_report to itself
            report = not self.coordinator and time.time() - sent >= every
            if not (front or report):
                continue
            try:
                t = self.telemetry()
                if front:
                    trusted = sorted(n for n in self.members if self.trust.trusted(n))
                    await self._front({"op": "telemetry_push", "report": t, "trusted": trusted})
                if report:
                    sent = time.time()
                    await self.call_coordinator("node_report", {"node_id": self.node_id, "telemetry": t},
                                                timeout=self.cfg.lease_ttl_s)
            except Exception as e:
                log.debug("telemetry: %s", e)

    async def op_ping(self, p):
        return {"node_id": self.node_id, "epoch": self.view_epoch, "members": sorted(self.members)}

    # -- the hosted set: brahma-expertd owns it and the expert files (native/dataplane/src/hosting.rs);
    # this node keeps a copy for its own compute and is told every change (front_hosted) ----------
    def hosting_settings(self) -> dict:
        """What brahma-expertd's hosting needs from this node (control op `hosting`)."""
        models = {}
        ms = getattr(self, "models", None)
        specs = ms.specs.items() if ms is not None else [("", self.spec)]
        for slug, spec in specs:
            ns = "" if ms is None or slug == ms.primary else slug
            src = getattr(spec, "source_dir", None)
            if not src:
                continue
            ids = getattr(spec, "expert_ids", None)
            hidden, ffn = mm.expert_shape(spec) or (0, 0)
            models[ns] = {"source": os.path.join(src, "experts"), "ids": list(ids) if ids is not None else None,
                          "name": getattr(spec, "name", "") or "", "layers": getattr(spec, "layers", None),
                          "experts_per_layer": getattr(spec, "experts_per_layer", None), "hidden": hidden, "ffn": ffn}
        release = getattr(self, "release", None)
        return {"dir": self.experts.nvme_dir, "model_id": getattr(self, "model_id", None), "models": models,
                "release": dict(release.experts) if release is not None else None,
                "release_error": getattr(self, "release_error", None),
                "fetch_limit": int(4 * self.expert_mb * 2**20) + (1 << 20),   # expert_mb is FP16; FP32 twice it
                "followed": self._followed_coordinator(), "keep": sorted(getattr(self, "local_copies", ()))}

    async def _hosting_changed(self, p: dict) -> dict:
        """brahma-expertd changed the hosted set (front_hosted, or its `hosted` answer): take its copy,
        drop what it dropped or replaced from this node's own kernel cache (the files are already
        gone or new), note the files it checked against the release, then plan precision and push
        `set` again."""
        hosted = p.get("hosted")
        if not isinstance(hosted, dict):
            raise ValueError("expected the hosted set")
        gen = int(p.get("gen") or 0)
        if gen < getattr(self, "hosting_gen", 0):
            return {"ok": True}                              # older news than the copy we hold
        self.hosting_gen = gen
        for eid in list(p.get("dropped") or []) + list(p.get("fresh") or []):
            self._uncache(str(eid), delete_file=False)
        for eid in p.get("checked") or []:
            tag = self.experts.mark_checked(str(eid))       # these exact bytes passed; no re-hash on the first miss
            if getattr(self, "release", None) is not None and tag is not None:
                self.release.verified[str(eid)] = tag
        self.hosted.clear()
        self.hosted.update({str(e): str(s) for e, s in hosted.items()})
        pulled = p.get("pulled")
        if isinstance(pulled, dict):
            await self.transit_to(int(pulled.get("src", 0)), int(pulled.get("bytes", 0)))
        self._plan_precision()
        self._expertd_kick()
        return {"ok": True}

    def _pull_route(self, nid: int) -> dict:
        """How brahma-expertd reaches member `nid` (front_route: a pull's source, the coordinator's
        calls and probes): its address (or the gateway's for a far peer), the pinned certificate and
        session of a federated one, and whether this node trusts it (privacy.Trust). ConnectionError
        when this node has no channel to it, KeyError when it is not a member."""
        address, via = _route(self, nid)
        der = self.peers.pin_der.get(address)
        return {"address": address, "via": via, "cert": der.hex() if der else None,
                "session": self.peers.sessions.get(address) if der else None,
                "trusted": bool(self.trust.trusted(nid))}

    async def hosting_order(self, op: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
        """One of HOSTING_OPS on this node's own hosted set: brahma-expertd carries it out and tells
        this node the change (front_hosted) before it answers. Its refusals raise as the type it names."""
        xd = self.expertd
        if xd is None or xd.control is None:
            raise RuntimeError(f"{op}: brahma-expertd is not running")
        r = await xd.control.request({**(payload or {}), "op": op}, timeout=timeout)
        if not r.get("ok"):
            why = str(r.get("error") or f"{op} failed")
            kind, _, msg = why.partition(": ")
            raise _HOSTING_ERRORS.get(kind, RuntimeError)(msg if kind in _HOSTING_ERRORS else why)
        r.pop("ok", None)
        return r

    async def _unhost(self, eids: list[str]) -> None:
        """Experts this node gave up itself (a lease the coordinator dropped, a file its own checks
        refused): brahma-expertd forgets them too (their files stay), and its answer is the set."""
        xd = self.expertd
        if xd is None or xd.control is None or not eids:
            return
        r = await xd.control.request({"op": "unhost", "experts": list(eids), "delete": False}, timeout=10.0)
        if r.get("ok"):
            await self._hosting_changed(r)

    def _unhost_soon(self, eid: str) -> None:
        """_unhost from any thread (a cache miss's check runs on a worker)."""
        loop = getattr(self, "_loop", None)
        if loop is not None and self.expertd is not None:
            loop.call_soon_threadsafe(lambda: spawn(self._unhost([eid]), self._bg, f"unhost {eid}"))

    def _source_file(self, eid: str) -> str:
        """The model source's file for an expert (its model's converted checkpoint: the primary's for
        a bare id, an extra model's for "<model>:L.E"). KeyError for an extra model this node does
        not host."""
        spec = self._spec_of(check_expert_id(eid))
        return W.expert_path(os.path.join(spec.source_dir, "experts"), mm.bare(eid))

    def _source_kernel(self, eid: str, dtype: str) -> str:
        """The kernel file the model ships for an expert at `dtype` (brahma quantize), if any."""
        return self._source_file(eid)[:-len(W.EXPERT_EXT)] + f".{dtype}{W.KERNEL_EXT}"

    def _load_source(self, eid: str) -> dict:
        """Weights from the model source's converted checkpoint files."""
        return W.read_expert(self._source_file(eid))

    def _source_blob(self, eid: str):
        """The model source's expert file bytes (to check before parsing)."""
        return W.read_bytes(self._source_file(eid))

    async def op_verification(self, p):
        return self.verifier.snapshot()

    async def op_hibernate(self, p):
        n = await asyncio.to_thread(self.experts.flush_all)
        self.status = "HIBERNATING"
        self.hibernations += 1
        return {"flushed": n}

    async def op_switch_model(self, p):
        """Point this node's config at an installed chat model and restart into it: a computer of the same owner
        shares a model with this one (meshswitch.py). LAN only: not in FEDERATED_OPS."""
        model_id = p.get("id") if isinstance(p, dict) else None
        if not isinstance(model_id, str):
            raise ValueError("send {\"id\": \"<model id from /api/models>\"}")
        from . import models_api
        if models_api.restart_pending():
            raise RuntimeError("a restart is already under way")
        lead = p.get("coordinator")                    # a model shared by the owner's computers (meshswitch.py)
        shared = {"coordinator": lead} if isinstance(lead, bool) else {}
        await asyncio.to_thread(models_api.write_model_config, model_id, **shared)
        await asyncio.to_thread(models_api.request_restart)
        return {"ok": True, "restarting": True, "id": model_id}

    async def op_model_check(self, p):
        """Whether this node can switch to the model the caller is about to share with it (meshswitch.py)."""
        from . import meshswitch
        return await asyncio.to_thread(meshswitch.check, self, p.get("base") if isinstance(p, dict) else None)

    # -- token-route warming (tokenroutes.py): expert ids a token node expects to need; LAN only ---
    WARM_MAX = 512

    def spawn_warm(self, host: int, eids: list[str]) -> None:
        """Ask LAN member `host` to read these experts into RAM (fire and forget)."""
        async def go():
            try:
                await control(self.stub_for(host), "warm_experts", {"experts": eids[:self.WARM_MAX]}, timeout=2.0)
            except Exception:
                pass                                      # a hint: a miss later costs what it did before
        asyncio.ensure_future(go())

    async def op_warm_experts(self, p):
        eids = [str(e) for e in (p.get("experts") or [])[:self.WARM_MAX]]
        queued = getattr(self, "_warm_queued", None)
        if queued is None:
            queued = self._warm_queued = set()
        todo = [e for e in eids if self.hosted.get(e) == "active" and e not in self.experts.cache
                and e not in queued]
        # free slots only, counting guesses already queued: a guess never evicts an expert this node
        # may be about to use, and waits while a miss reads from disk (lru.warm, tokenroutes.py)
        free = TokenRoutes._free(self.experts, len(queued))
        todo = todo[:max(0, free)]
        if todo:
            queued.update(todo)
            if getattr(self, "_warm_pool", None) is None:
                from concurrent.futures import ThreadPoolExecutor
                self._warm_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="warm-experts")

            def load(e):
                try:
                    self.experts.warm(e)
                except Exception:
                    pass
                finally:
                    queued.discard(e)
            for e in todo:
                self._warm_pool.submit(load, e)
        return {"queued": len(todo)}


    async def op_run_session(self, p):
        kw = {}
        if "privacy_mode" in p:
            kw["privacy_mode"] = privacy.mode_of(p["privacy_mode"])
        if p.get("fallback") is False:        # loadfallback.py: stay on the named model
            kw["fallback"] = False
        if p.get("token_ids"):                # the exact prompt and reply tokens (perf_benchmark.py)
            kw["token_ids"] = True
        t = p.get("temperature")              # None: the model's default (effort.sampling_for)
        eng = _engine_for(self, p.get("model"))  # multimodel.py: the model the session names (KeyError if not here)
        return await eng.generate(p.get("prompt", ""), int(p.get("max_new", 8)),
                                          None if t is None else float(t), int(p.get("seed", 0)),
                                          messages=p.get("messages"), **kw)

    async def op_warm_routes(self, p):
        routes = await self.call_coordinator("routes_all")
        for eid, r in routes.items():
            if r["hosts"]:
                self.routing.invalidate(eid, r["version"], r["hosts"])
        return {"routes": len(routes)}

    # -- routing statistics (_native.RoutingStats, routestats.rs; co-activation placement, coordinator/graph.rs)
    async def op_routing_stats(self, p):
        """This node's routing counts (expert ids only, no text), or just their size with summary=true."""
        rs = self.routestats
        if rs is None:
            return {"on": False}
        if isinstance(p, dict) and p.get("summary"):
            return rs.summary()
        return await asyncio.to_thread(rs.export)

    async def op_routing_reset(self, p):
        if self.routestats is not None:
            self.routestats.reset()
        return {"ok": True}

    async def op_routing_calibrate(self, p):
        """Route a small prompt set through the mesh to fill the routing statistics: greedy, a few
        tokens each. The text is discarded; only which experts fired is kept."""
        from ._native import CALIBRATION_PROMPTS
        rs = self.routestats
        if rs is None:
            return {"on": False}
        p = p if isinstance(p, dict) else {}
        prompts = p.get("prompts") or CALIBRATION_PROMPTS
        if not isinstance(prompts, list) or not all(isinstance(x, str) for x in prompts):
            raise ValueError("prompts must be a list of strings")
        prompts = [x[:4000] for x in prompts[:64]]
        max_new = max(1, min(int(p.get("max_new", 16)), 128))
        before = rs.seen
        for x in prompts:
            await self.engine.generate(messages=[{"role": "user", "content": x}], max_new=max_new, temperature=0,
                                       fallback=False)      # the primary's own routing, never another model's
        rs.flush()
        return {"prompts": len(prompts), "tokens": rs.seen - before, **rs.summary()}

    async def op_reset_stats(self, p):
        models = getattr(self, "models", None)
        for e in (list(models.engines.values())[1:] if models is not None else []):
            self._reset_engine_stats(e)
        self._reset_engine_stats(self.engine)
        self.calls.clear(); self.served = self.rejected = 0
        self.loop_probe.reset()
        for k in self.netem.bytes_by_link:
            self.netem.bytes_by_link[k] = 0
        return {"ok": True}

    @staticmethod
    def _reset_engine_stats(e) -> None:
        e.token_latency.clear()
        e.tokens_generated = e.tokens_prefilled = e.replies = e.cancelled = 0

    def _on_evict(self, eid: str) -> None:
        pass   # counted in LRU stats; routes stay valid because weights are still on NVMe

    # -- lifecycle ------------------------------------------------------------
    async def _heartbeat(self) -> None:
        """Renew this host's lease every lease_ttl_s/3, counted from each send (a slow reply must
        not push the next renewal out); a failed renewal is retried within half a second.

        The coordinator takes a digest of the hosted set: the full list goes only when the set
        changed, the coordinator asks, or the last renewal failed. Telemetry goes separately
        (_report). The deadline is a whole lease: a renewal read late still counts."""
        every = self.cfg.lease_ttl_s / 3
        delay, sent_digest, resend = every, None, True
        while True:
            await asyncio.sleep(delay)
            sent = time.monotonic()
            try:
                active = sorted(k for k, v in self.hosted.items() if v == "active")
                digest = hosted_digest(active)
                payload = {"node_id": self.node_id, "digest": digest}
                if resend or digest != sent_digest:
                    payload["experts"] = active
                r = await self.call_coordinator("renew", payload, timeout=self.cfg.lease_ttl_s)
                if "experts" in payload:
                    sent_digest = digest
                resend = bool(r.get("resend"))
                self.renewals = getattr(self, "renewals", 0) + 1
                await self._unhost([e for e in r.get("drop", []) if self.hosted.get(e) == "active"])
                delay = 0.0 if resend else max(0.0, every - (time.monotonic() - sent))
            except Exception as e:
                delay, resend = min(0.5, every), True     # the coordinator may have changed: send the list
                log.debug("heartbeat: %s", e)

    # -- the mesh profile (native/dataplane/src/meshprofile.rs decides; this applies) -------------
    def _mesh_view(self) -> dict:
        """What the profile decides from: the members as this node sees them and its settings."""
        return {"me": self.node_id, "members": self.members,
                "zone_rtt_ms": float(getattr(self.cfg, "zone_rtt_ms", 5.0)),
                "wire_policy": getattr(self.cfg, "wire_policy", "auto"), "other": mm.foreign_of(self)}

    def _mesh_settings(self, settings: dict) -> None:
        for k, v in settings.items():                 # only the settings left on auto
            setattr(self.cfg, k, v)

    def _mesh_profile_update(self, now: float | None = None) -> bool:
        """Decide again; apply a profile that held long enough (settings, the coordinator's top-up
        when it wants more copies) and retire a surplus copy when one is due. True when applied."""
        now = time.monotonic() if now is None else now
        ch = self.mesh_profile.update(self._mesh_view(), now)
        coord = getattr(self, "coordinator", None)
        if ch is not None:
            self._mesh_settings(ch["settings"])
            log.info("mesh profile: %s -> %s %s", ch["old"], ch["kind"], self.mesh_profile.stats(now))
            # When far peers go, the extra copies stay until a retire takes them back. A node that
            # joins meanwhile still gets its share: the rebalance moves one of an expert's copies.
            if ch["top_up"] and coord is not None and getattr(coord, "assigned", False):
                coord._spawn(coord.top_up_replicas(), "mesh-profile top-up")
        try:
            self._mesh_retire(coord, now)
        except Exception as e:                        # a retire problem never stops the profile
            log.warning("mesh profile: retiring a copy: %s", e)
        return ch is not None

    def _mesh_retire(self, coord, now: float) -> bool:
        """Start one retire when the profile says one is due: the front picks the copy
        (coord_retire_surplus; routes switch first, the copy drains after its in-flight calls)."""
        ready = getattr(coord, "retire_surplus", None) is not None and getattr(coord, "assigned", False)
        task = getattr(self, "_mesh_retiring", None)
        settled = self.mesh_profile.retire_due(now, bool(ready), task is not None and not task.done())
        if settled is None:
            return False
        self._mesh_retiring = coord._spawn(self._mesh_retire_one(coord, settled), "mesh-profile retire")
        return True

    async def _mesh_retire_one(self, coord, settled: bool) -> bool:
        """Counted once the front retired a copy; None (none left, or it moved meanwhile) and a
        raise (logged by Coordinator._spawn) are not."""
        done = await coord.retire_surplus(short_only=not settled)
        if done is None:
            return False
        self.mesh_profile.retired_one()
        log.info("mesh profile: retired the surplus copy of %s on node %d%s", done[0], done[1],
                 "" if settled else " (its host is over its room)")
        return True

    async def _mesh_profile_loop(self) -> None:
        """Applies a held profile change and follows round trips between view changes."""
        while True:
            await asyncio.sleep(_native.MESH_TICK_S)
            try:
                self._mesh_profile_update()
            except Exception as e:                    # a bad view entry must not stop the loop
                log.warning("mesh profile: %s", e)
            try:
                self._step_down(time.monotonic())
            except Exception as e:
                log.warning("lan: could not stop being a second coordinator: %s", e)

    async def _probe_network(self) -> None:
        """Network calibration, off the startup path: tokens never wait for it.

        Full probe (latency, hops, bandwidth) once at boot, then a light latency refresh."""
        await asyncio.sleep(2)
        full = True
        while True:
            try:
                report = await asyncio.to_thread(
                    netprobe.probe_network, self.cfg.motherships, self.cfg.cluster_key,
                    8.0 if full else 2.0, full, full)
                # a light refresh has no bandwidth/hops: keep the boot probe's (netplace.rs carry_full_probe)
                self.network = net_carry_full_probe(None if full else self.network, netprobe.summary(report))
                log.info("network: %s", self.network)
            except Exception as e:                    # never let a probe failure touch serving
                self.network = {**net_compact(getattr(self, "network", None)), "error": str(e)}
            full = False
            await asyncio.sleep(600)

    async def _probe_senses(self) -> None:
        """Which speech models are installed and the default mic and speaker, for telemetry and the
        graph (file checks, plus system_profiler on macOS via posix_spawn). Refreshed every 10 min.
        Nothing is probed or reported while Brahma Perception's hearing is off; turning it on or off
        shows within 30 s."""
        from .senses import models as speech_models
        last = 0.0
        while True:
            if not capabilities.enabled("perception.hearing"):
                self.senses, last = None, 0.0
            elif time.time() - last >= 600:
                try:
                    devices = await asyncio.to_thread(speech_models.audio_devices)
                    self.senses = {**speech_models.available(), "devices": devices}
                except Exception as e:
                    log.debug("senses probe: %s", e)
                last = time.time()
            await asyncio.sleep(30)

    # -- brahma-expertd, the node's gRPC front (expertd.py) -------------------------------
    def _expertd_kick(self) -> None:
        if self.expertd is not None:
            self.expertd.kick.set()

    def expertd_serving(self) -> bool:
        """The front hosts this node's experts natively (and is up)."""
        return self.expertd is not None and self.expertd.ready and self.expertd.native

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        if not self.cfg.emulate:                  # one process per real node; emulated nodes share one
            self.helper = helper.Helper()
            self.helper.start()
        self._tasks.append(asyncio.ensure_future(self.loop_probe.run()))
        self._tasks.append(asyncio.ensure_future(self._heartbeat()))
        self._tasks.append(asyncio.ensure_future(self._report()))
        self._tasks.append(asyncio.ensure_future(self.verifier.run()))
        self._tasks.append(asyncio.ensure_future(self._mesh_profile_loop()))
        self._sync_routing()
        self._tasks.append(asyncio.ensure_future(self._sync_routing_loop()))
        if self.twin.mode != "off":
            self._tasks.append(asyncio.ensure_future(self._train_twin()))
        if os.environ.get("BRAHMA_RUN") == "1":    # a node `brahma run` started
            from . import updater
            self._tasks.append(spawn(updater.run(self), self._bg, "software updates"))
        if self.receipts:
            self._tasks.append(asyncio.ensure_future(self._push_receipts_loop()))
            if self.cfg.receipts_mirror:
                self._tasks.append(asyncio.ensure_future(self._mirror_receipts_loop()))
        net = self.cfg.net_probe
        if net == "on" or (net == "auto" and not self.cfg.emulate):
            self.network = {"status": "probing"}
            self._tasks.append(asyncio.ensure_future(self._probe_network()))
        if not self.cfg.emulate and self.cfg.speech_service != "off":
            self._tasks.append(asyncio.ensure_future(self._probe_senses()))
        if self.cfg.probe_port:
            self.probe_server = netprobe.ProbeServer(self.cfg.cluster_key)
            await self.probe_server.start(self.cfg.bind_host or self.cfg.host, self.cfg.probe_port)
        self._bind_mybrahma()
        if self.coordinator:
            await self.coordinator.start()
        elif self.cfg.member_ui:
            from .dashboard import Dashboard, MemberConsole
            self.member_ui = Dashboard(MemberConsole(self), self.cfg.dashboard_port)
            await self.member_ui.start()

    async def stop(self) -> None:
        for t in self._tasks + [getattr(self, "_store_push", None)]:
            if t is not None:
                t.cancel()
        if self.__dict__.get("_mesh_sync") is not None:   # hfengine's chat_mesh pushes
            self._mesh_sync.cancel()
        if getattr(self, "helper", None) is not None:
            self.helper.stop()
        if getattr(self, "_warm_pool", None) is not None:
            self._warm_pool.shutdown(wait=False, cancel_futures=True)
        for part, name in ((self.coordinator, "coordinator"), (self.member_ui, "dashboard")):
            if part:                                   # before the front: its registry and dashboard port live there
                try:
                    await part.stop()
                except Exception:                      # the front and the rest still stop
                    log.exception("%s: stop failed", name)
        if self.receipts and self.expertd:
            try:
                await self.push_receipts(flush=True)   # the last period's work is not lost
            except Exception:
                log.exception("receipts: final flush failed")
        if self.expertd:
            await self.expertd.stop()
        if getattr(self, "probe_server", None):
            await self.probe_server.stop()
        await asyncio.to_thread(self.experts.flush_all)
        await self.peers.close()
        self.verifier.rep.close()


def compute_threads() -> int:
    """Threads one matmul uses: the measured thread knee (hwprobe.thread_knee: past it one matmul
    gets no faster; about the performance cores on a CPU that has efficiency cores too, the
    physical cores with SMT). Timed once per machine; the auto values of --torch-threads and
    --dense-threads follow it."""
    return hwprobe.thread_knee()


def prime_thread_knee(cfg) -> None:
    """Time the thread knee at start, before the node serves anything (run_node). Later readers
    (prompt_threads when a model loads, matmul_threads) then get the kept value at no cost, instead
    of timing on the event loop while the node is busy. Emulated nodes never read the knee."""
    if not getattr(cfg, "emulate", False):
        compute_threads()


def host_cores() -> int:
    """Independent work one node runs at once: this machine's logical cores. Compute slots, the
    expert pool, the queue limit and --max-sessions 0 follow it, not the knee: experts in parallel
    keep scaling past the point where one matmul stops."""
    return max(1, os.cpu_count() or 1)


def matmul_threads() -> int:
    """--torch-threads 0: the measured thread knee (compute_threads), less one above two, so the
    event loop (the gRPC server, beacons and expert replies) keeps a core while the kernels are
    busy. With every core on matmuls, 4-core hosts in a 24-node mesh answered too late and peers
    gave up."""
    n = compute_threads()
    return n - 1 if n > 2 else n


def make_routestats(spec, cfg):
    """Routing statistics for this node's model, or None: off, a dense router (every slice fires),
    or a model whose router picks all its experts."""
    if getattr(cfg, "routing_stats", "on") == "off":
        return None
    if getattr(getattr(spec, "arch", None), "router", "") == "dense":
        return None
    experts, k = int(getattr(spec, "experts_per_layer", 0) or 0), int(getattr(spec, "top_k", 0) or 0)
    if experts < 2 or not 0 < k < experts:
        return None
    return RoutingStats(int(spec.layers), experts, max_mb=float(getattr(cfg, "routing_stats_mb", 32.0)))


async def run_node(cfg: NodeConfig, spec: RealSpec) -> None:
    # One intra-op thread: the blocks a node multiplies are small (one vertex, one expert), and
    # thread fan-out costs more than it saves (Granite decode: 23 ms/token at 1 thread, 67 at 12).
    # A real node uses its cores through the expert pool, which runs a layer's experts in parallel.
    # --torch-threads raises it where one core's memory bandwidth, not its math, is the limit.
    threads = int(getattr(cfg, "torch_threads", 1))
    prime_thread_knee(cfg)                     # before any port opens: the timing must not stall replies
    torch.set_num_threads(max(1, threads if threads > 0 else matmul_threads()))
    qkern.CUT_THREADS = torch.get_num_threads()   # every thread's kernels pick by this count, not their own
    here = ports.node_dir(cfg.data_dir, cfg.node_id)
    other = ports.running_pid(here)
    if other:                                  # before a port is taken: the running copy keeps its own
        raise SystemExit(f"node {cfg.node_id} is already running (pid {other}) with data in {here}. "
                         "Stop it first (brahma stop, or end that process); two copies of one node would "
                         "corrupt its store.")
    # Claim the directory now, not once the port is up: the store and the profile below take a
    # second or more, and a copy started in that time would pass the check above.
    ports.write(here)
    # Before the node measures its kernel costs (precision planning): they then time what will run.
    log.info("native kernels: %s", kernels.set_native(getattr(cfg, "native_kernels", "auto")))
    log.info("gpu: %s", kernels.set_gpu(getattr(cfg, "gpu", "auto")))
    kernels.set_gpu_experts(getattr(cfg, "gpu_experts", "all"))
    # The node's gRPC ports belong to its front, brahma-expertd (expertd.py), started before the node
    # object: a refused port leaves nothing half started, and the beacon carries the port it got.
    # LAN port: mesh members only, which the mesh-key CA's mutual TLS proves. A LAN member's call
    # for a far peer this node holds a session with is forwarded by the front over that session
    # (native/dataplane/src/gateway.rs); a call that names a far peer is never answered here.
    # Federation port: the identity-bound certificate, and the session gate.
    from . import controlclient, expertd
    binary = controlclient.find_binary()
    if binary is None:
        raise SystemExit(f"node {cfg.node_id}: no brahma-expertd binary, the node's gRPC front (cargo build "
                         "--release -p brahma-dataplane in native/, or set BRAHMA_EXPERTD)")
    front = expertd.ExpertServer(cfg, here, binary, quic=getattr(cfg, "expert_quic", "off") == "on")
    await front.spawn()
    _log_lan_security(cfg, front.hello)
    node = ShardNode(cfg, spec)
    node.expertd = front
    stop = asyncio.Event()
    front.on_fatal = stop.set
    try:
        await front.serve(node)
    except Exception:
        await front.stop()
        raise
    if getattr(cfg, "expert_server", "auto") == "auto" and front.native:
        log.info("node %d: brahma-expertd serves other hosts' calls; this node's own experts stay in-process",
                 cfg.node_id)
    elif not front.native:
        log.info("node %d: brahma-expertd hosts none of this node's experts (%s): they compute in Python",
                 cfg.node_id, expertd.native_ok(node))
    bind = f"{cfg.bind_host or cfg.host}:{cfg.port}"
    ports.write(node.dir, lan=cfg.port)
    if node.federation:
        log.info("federation: key %s, TLS port %d", node.identity.key, cfg.federation_port)
    log.info("node %d (%s tier, C=%.2f, board %d) listening on %s; profile %s",
             cfg.node_id, node.tier, node.capacity, cfg.board, bind, node.profile)
    await node.start()
    node.engine.warm()       # the model opens in the front now, so the first chat doesn't wait for it
    osplat.on_stop(asyncio.get_running_loop(), stop.set)
    await stop.wait()
    log.info("node %d leaving the mesh", cfg.node_id)
    await node.stop()
    ports.clear(node.dir)


def _log_lan_security(cfg: NodeConfig, hello: dict) -> None:
    bind = hello.get("listen")
    if hello.get("security") == "mesh-key":
        from . import meshtls
        log.info("LAN port %s: mutual TLS, mesh CA %s", bind, meshtls.fingerprint(cfg.cluster_key))
    elif is_loopback(cfg.bind_host or cfg.host):
        log.warning("LAN port %s: plaintext, no authentication. Any program or user on this machine can "
                    "call every op on it (send work, place or drop experts, read routes); on a shared "
                    "host set BRAHMA_CLUSTER_KEY (brahma run does).", bind)
    else:
        log.warning("LAN port %s: plaintext, no authentication (--insecure-lan): anyone who can reach "
                    "this address can call every op on it. Use only on a throwaway test network.", bind)


def main(argv=None) -> None:
    a = config.node_arg_parser().parse_args(argv)       # options and defaults: config.NodeConfig
    logging.basicConfig(level=a.log_level, format=f"%(asctime)s [node {a.node_id}] %(levelname)s %(message)s")
    if sys.platform == "android":
        from .threadcheck import threads_agree
        if not threads_agree():
            sys.exit("this runtime's math library gives other numbers on several threads: not serving "
                     "(docs/android-node.md, stage 0)")
    asyncio.run(run_node(config.node_config(a), RealSpec(a.model_dir)))


if __name__ == "__main__":
    main()
