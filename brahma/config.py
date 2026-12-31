# SPDX-License-Identifier: AGPL-3.0-only
"""Shared constants: hardware tiers, link model, discovery, thresholds.

Values marked "planning" come from the design doc and should be replaced with
measurements from the real cluster (design review fix #12).
"""
from __future__ import annotations

import os
import re
from dataclasses import MISSING, dataclass, field, fields

from . import hwprobe

# --- Hardware tiers (Section 15) -------------------------------------------------
# `slowdown` is only used when a node *emulates* a tier on faster hardware
# (local demo on one laptop). On real hardware, run with --tier auto and the
# profiler sets the capacity coefficient from measurements.
TIERS: dict[str, dict] = {
    "super": {"capacity": 24.5, "slowdown": 0.13, "ram_gb": 256},
    # AMD Ryzen Threadripper PRO 7995WX workstation: 96 Zen 4 cores / 192 threads, 1 TB DDR5.
    # Capacity from the profiler formula 0.6*cpu + 0.2*disk + 0.2*ram vs a Pi 5:
    #   cpu ~45x (multi-thread, planning estimate), disk capped at 4x, ram 1024/16 = 64x -> 40.6.
    # slowdown: ~5x faster per expert call than a Cortex-A76 core (clock, IPC, AVX-512).
    "threadripper": {"capacity": 40.6, "slowdown": 0.2, "ram_gb": 1024,
                     "label": "AMD Ryzen Threadripper PRO 7995WX · 96C/192T · 1 TB"},
    "high": {"capacity": 4.0, "slowdown": 0.25, "ram_gb": 64},
    "mid": {"capacity": 1.0, "slowdown": 1.0, "ram_gb": 16},
    "low": {"capacity": 0.22, "slowdown": 3.7, "ram_gb": 2},
}

# Board ids: 1 and 2 are the two DeskPi Super6C boards; 0 is the external
# super-compute tier on the Board 1 uplink.
SERVER_BOARD = 0

# --- Node HTTPS names (docs/node-https.md) ---------------------------------------
NODE_API = "https://objcclsdpubwjwmkltsr.supabase.co/functions/v1"
NODE_DOMAIN = "node.mybrahma.app"


def node_names(api: str | None = None, domain: str | None = None) -> tuple[str, str] | None:
    """(Edge Functions URL, domain) for this node's HTTPS name: the setting, else the environment, else
    Mybrahma's. None when the URL is set to nothing, which turns the name off."""
    if api is None:
        api = os.environ.get("BRAHMA_NODE_API", NODE_API)
    return (api, domain or os.environ.get("BRAHMA_NODE_DOMAIN") or NODE_DOMAIN) if api else None


# --- Link model (Section 18, planning values) ------------------------------------
INTRA_BOARD_LATENCY_S = 0.001
INTER_BOARD_LATENCY_S = 0.005
SERVER_UPLINK_LATENCY_S = 0.002
LINK_BYTES_PER_S = 125 * 1024 * 1024          # 1 Gbps

# --- Federation (federation.md, P1) ------------------------------------------------
# Peers met through the internet handshake sit on this board id: never a LAN board, so routing
# sees a far link (the wire sends them FP16 under every policy but fp32 and int4). Placement zones them by their
# declared zone and the round trip measured at the handshake.
INTERNET_BOARD = 99
INTERNET_RTT_MS = 50.0                        # planning value when no round trip is measured

# --- Federation P2 (federation.md): public pool, seeds, relays ------------------------
# No public seeds are run yet, so releases ship none: give --seed / BRAHMA_SEEDS (KEY@IP:port).
PUBLIC_SEEDS: list[str] = []

# --- Discovery (Section 20, with fixes #3/#4/#16) --------------------------------
# 224.1.1.1 from the draft sits in a globally assigned block; use an
# administratively scoped (site-local) group instead.
MCAST_GROUP = os.environ.get("BRAHMA_MCAST_GROUP", "239.255.10.1")
MCAST_PORT = int(os.environ.get("BRAHMA_MCAST_PORT", "45007"))



def derived_limits(capacity: float) -> dict:
    """Section 15.1 limits derived from the capacity coefficient."""
    return {
        "max_ram_experts": max(1, int(4 * capacity)),
        "max_queue_depth": max(20, int(100 * capacity)),
    }


# --- Node options -----------------------------------------------------------------
# Each NodeConfig field a node takes on its command line carries its flag, help and checks in its
# field metadata (opt), so the default is defined once: node_arg_parser builds node.py's argparse
# options from it, node_config turns parsed options into a NodeConfig, and cli.py's PERF_FLAGS and
# PERF_CHOICES (the performance options config.json may set) come from it too.

NATIVE_MODES = ("auto", "on", "off")          # --native-kernels (kernels.py)
# Defaults come from measured hardware, never from the OS's name (hwprobe.py): the prefix cache gets
# 2% of this machine's RAM, 256 to 2048 MB, kept in FP32 everywhere
PREFIX_CACHE_MB = hwprobe.prefix_cache_default_mb()
CONTEXT_MB = hwprobe.context_default_mb()


_UNITS = {"": 1, "k": 1 << 10, "m": 1 << 20, "g": 1 << 30, "t": 1 << 40}


def parse_gpu_experts(spec) -> str | int:
    """--gpu-experts: "all" (every native expert built on the GPU), "auto" (the token node's engine
    keeps its most-routed experts in the GPU memory free after it loaded, less kernels.GPU_RESERVE,
    and the CPU kernels run the rest), a size such as "6G" or "512M" for that budget in bytes, or
    "none" / "0"."""
    v = str(spec).strip().lower()
    if v in ("all", "auto"):
        return v
    if v == "none":
        return 0
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?", v)
    if m is None or isinstance(spec, bool):
        raise ValueError(f"--gpu-experts {spec!r}: all, auto, none or a size such as 6G")
    return int(float(m[1]) * _UNITS[m[2]])


def opt(default=MISSING, flag: str | None = None, help: str | None = None, *, factory=None, choices=None,
        type=None, action: str | None = None, metavar: str | None = None, required: bool = False,
        perf: bool = False, lo=None, hi=None, env: str | None = None):
    """A NodeConfig field with its command-line option. `choices`: a sequence, or a callable giving
    one (for lists that live in modules config must not import); `lo`/`hi`: the node clamps a
    parsed value into range; `perf`: a performance option config.json may set (cli.PERF_FLAGS);
    `env`: the environment variable whose value, when set, is the option's default."""
    meta = {"cli": {"flag": flag, "help": help, "choices": choices, "type": type, "action": action,
                    "metavar": metavar, "required": required, "perf": perf, "lo": lo, "hi": hi, "env": env}}
    if factory is not None:
        return field(default_factory=factory, metadata=meta)
    if default is MISSING:
        return field(metadata=meta)
    return field(default=default, metadata=meta)


def _lazy(module: str, name: str):
    def get():
        import importlib
        return getattr(importlib.import_module(f"brahma.{module}"), name)
    return get


@dataclass
class PlasticityConfig:
    """Control-loop thresholds. Separate up/down thresholds + cool-downs (fix #7)."""

    tick_s: float = 1.0
    window_s: float = 6.0                 # sliding window for call-rate stats
    # Migration toward the board that calls an expert most.
    migrate_min_calls: int = 40           # calls in window before a move is considered
    migrate_affinity: float = 0.70        # share of calls from one remote board
    migrate_cooldown_s: float = 15.0      # per-expert, after any structural change
    max_moves_per_tick: int = 4
    # Sprouting / spanning.
    sprout_queue_depth: float = 3.0       # mean in-flight calls on the expert's host
    sprout_min_rate: float = 25.0         # calls/s on the expert before cloning
    max_clones: int = 3
    # Cool-down of clones (hysteresis: well below the sprouting rate).
    clone_idle_rate: float = 2.0          # calls/s on the clone below which it retires
    clone_retire_after_s: float = 10.0
    # Hibernation.
    hibernate_idle_s: float = 8.0         # node-wide idle time before flushing RAM
    rebalance_on_join: bool = True


@dataclass
class NodeConfig:
    node_id: int = opt(flag="--node-id", type=int, required=True)
    host: str = opt("127.0.0.1", "--host", help="address peers use to reach this node")
    port: int = opt(50051, "--port", type=int)
    board: int = opt(1, "--board", type=int, help="1 or 2 = DeskPi board, 0 = super-compute uplink")
    tier: str = opt("mid", "--tier", choices=("auto", *TIERS))          # super|high|mid|low|auto
    emulate: bool = opt(True, "--no-emulate", action="store_false", help="real hardware: no tier/link emulation")
    coordinator: bool = opt(False, "--coordinator", action="store_true")
    data_dir: str = opt("runs/local", "--data-dir")
    replication: int = opt(2, "--replication", type=int)                # hexastore RF (fix #17: RF=2 default)
    beacon_interval_s: float = opt(0.5, "--beacon-interval", type=float)
    beacon_miss_limit: int = 3            # expire after 3 missed beacons (fix #3)
    lease_ttl_s: float = opt(6.0, "--lease-ttl", type=float)
    lease_hold_s: float = opt(15.0, "--lease-hold", type=float,
                              help="seconds a coordinator keeps a suspect host's sole copies before re-homing "
                                   "them")
    telemetry_interval_s: float = 4.0     # node_report cadence (telemetry is off the lease path)
    beacon_suspect_s: float | None = opt(None, "--beacon-suspect", type=float,
                                         help="seconds a silent LAN peer stays in the view as suspect "
                                              "(default: 2 x beacon window)")
    wire_policy: str = opt("auto", "--wire-policy", choices=("hybrid", "fp16", "int4", "fp32", "auto"), perf=True,
                           help="activation encoding between nodes: auto (default: FP32 on the LAN, the same "
                                "text as one FP32 node; FP16 to internet peers, so a federated mesh's text "
                                "can differ), hybrid (FP16 on a board, INT8 "
                                "between boards), fp16, int4 (INT4 between boards) or fp32 (full precision "
                                "everywhere)")
    expert_frames: str = opt("off", "--expert-frames", choices=("off", "on"), perf=True,
                             help="send a host's rows for a layer as one tensor, to hosts that read it; the same "
                                  "outputs (default off: slower to first token where measured, with no real byte saving)")
    prefill_compress: str = opt("off", "--prefill-compress", choices=("off", "int8", "fp8"), perf=True,
                                help="lossy encoding for long prompts' rows to LAN members on another board: FP16 "
                                     "on the first and last two layers, this encoding between them (default off; "
                                     "changes outputs; never with full precision or to internet peers)")
    prefill_compress_links: str = opt("board", "--prefill-compress-links", choices=("board", "lan"), perf=True,
                                      help="the links --prefill-compress acts on: board = only to LAN members on "
                                           "another board (the default); lan = to every LAN member, as between "
                                           "separate machines that all keep --board 1")
    cluster_key: str | None = None        # the mesh key: signs beacons and derives the LAN port's CA (meshtls)
    insecure_lan: bool = opt(False, "--insecure-lan", action="store_true",
                             help="allow a plaintext, unauthenticated LAN port on a non-loopback address "
                                  "(tests only)")
    dashboard_port: int = opt(8080, "--dashboard-port", type=int)
    compat_api: str = opt("off", "--compat-api", choices=("on", "off"), perf=True,
                          help="serve the compatible (OpenAI- and Ollama-style) API on 127.0.0.1 "
                               "from brahma-expertd (default off)")
    compat_port: int = opt(11435, "--compat-port", type=int, lo=1, hi=65535,
                           help="port of the compatible API (Ollama's own is 11434)")
    member_ui: bool = opt(False, "--member-ui", action="store_true",
                          help="a node that is not the coordinator also serves its own chat and dashboard on "
                               "127.0.0.1 (a phone in a mesh); mesh settings stay on the coordinator")
    profile_disk_mb: int = opt(64, "--profile-disk-mb", type=int)       # ≥1024 on real hardware (fix #10)
    assign_after: int = opt(1, "--assign-after", type=int, help="coordinator: members to wait for before placement")
    placement: str = opt("ring", "--placement", choices=("ring", "board"), help="coordinator: expert placement")
    # Co-activation placement (_native.RoutingStats records, the front plans: coordinator/graph.rs): experts that fire together share a node.
    routing_stats: str = opt("on", "--routing-stats", choices=("on", "off"),
                             help="record which experts each token picks (expert ids only, bounded memory)")
    routing_stats_mb: float = 32.0        # memory cap of those counts
    graph_placement: str = opt("on", "--graph-placement", choices=("on", "off"),
                               help="coordinator: keep experts that fire together on the same node, from "
                                    "routing statistics")
    graph_interval_s: float = 120.0       # seconds between plans
    graph_min_tokens: int = 2000          # routed tokens recorded before a plan (else: today's hash)
    graph_min_gain: float = 0.02          # plan only when this share of the graph's weight moves inside nodes
    graph_max_moves: float = 0.25         # most experts one plan may move (share of all experts)
    graph_moves_per_tick: int = opt(4, "--graph-moves-per-tick", type=int, lo=1, hi=64,
                                    help="coordinator: co-activation placement migrations started per "
                                         "control-loop tick")
    graph_cross_weight: float = 0.5       # cross-layer edges relative to per-layer co-activation
    # hosts: fewest nodes per top-k set (hyperplace.rs) | pairs: edge cut (graphplace.rs)
    graph_objective: str = opt("hosts", "--graph-objective", choices=("hosts", "pairs"),
                               help="coordinator: co-activation placement minimises the nodes each token's "
                                    "top-k set touches per layer (hosts) or the co-activation pairs split "
                                    "across nodes (pairs)")
    link_adapt: str = opt("on", "--link-adapt", choices=("on", "off"),
                          help="coordinator, board placement: move layers away from zones whose links degrade "
                               "(and back as they recover)")
    model_graph: str = opt("facts", "--model-graph", choices=("facts", "off"),
                           help="coordinator: write the model into the graph as facts")
    model_graph_quiet_s: float = opt(0.0, "--model-graph-quiet", type=float,
                                     help="coordinator: write the model's graph once no chat has run on this node "
                                          "for this many seconds (0: at once). Building it takes a core or two for "
                                          "about ten seconds, which slows the first reply on a small machine")
    max_cache_mb: int = opt(0, "--max-cache-mb", type=int, help="physical expert-cache cap on this host")
    extra_models: list = opt(flag="--extra-model", factory=list, action="append",
                             help="real models: another converted model this node serves beside --model-dir "
                                  "(repeatable; its own token engine, the same expert cache and RAM budget; "
                                  "multimodel.py). Chats name it with \"model\"; --orchestrator picks one per chat")
    orchestrator: str = opt("on", "--orchestrator", choices=("on", "off"),
                            help="real models, several models: pick a model per chat from its prompt when the "
                                 "chat names none, while the message is written (orchestrator.py); off: the "
                                 "primary model unless the chat names another")
    load_fallback: str = opt("on", "--load-fallback", choices=("on", "off"), perf=True,
                             help="several models: a chat still waiting for a busy model's slot after "
                                  "--fallback-wait-ms runs on a smaller model this node serves, if that model "
                                  "has a free slot (loadfallback.py)")
    fallback_wait_ms: int = opt(2000, "--fallback-wait-ms", type=int, perf=True, lo=0, hi=600_000,
                                help="load fallback: how long a chat waits for its own model's slot before it "
                                     "may run on a smaller model")
    fallback_model: str = opt("", "--fallback-model", metavar="NAME",
                              help="load fallback: the model busy chats fall back to (a name, slug or "
                                   "directory basename); default: the smallest model this node serves")
    expert_precision: str = opt("auto", "--expert-precision",
                                choices=("auto", "auto-int8", "fp32", "fp16", "bf16", "int8",
                                         "q8_0", "q6_k", "q5_k", "q4_k"), perf=True,
                                help="expert kernel precision; auto = FP32 when the hosted set fits the RAM "
                                     "budget, else a half-precision kernel (or FP32 with a partial cache when "
                                     "that is no slower), else the most exact ggml block format it fits at "
                                     "(q8_0, q6_k, q5_k, q4_k: Rust kernels, lossy); chosen before the node "
                                     "serves and kept; auto-int8 also allows INT8 when 1.5x faster (lossy)")
    # 0 = doc's CPU-score cap (4 at C=1.0)
    expert_ram_mb: int = opt(0, "--expert-ram-mb", type=int, help="RAM budget for the expert cache at C=1.0")
    hedge: str = opt("on", "--hedge", choices=("on", "off"),
                     help="re-send a late expert batch to the experts' other copies (first answer wins)")
    # Performance workstream (docs/roadmap.md "Next"); see docs/architecture.md §7.
    local_fast_path: str = opt("on", "--local-fast-path", choices=("on", "off"), perf=True,
                               help="this node's own experts skip protobuf (rows still rounded to FP16 like "
                                    "the wire)")
    expert_replicas: int = opt(0, "--expert-replicas", type=int, perf=True, lo=0, hi=8,
                               help="coordinator: copies of each expert on distinct hosts, where their RAM has"
                                    " room (0 = auto, the default: 1, or one per zone while members are far; "
                                    "meshprofile.rs)")
    hot_expert_copies: int = opt(1, "--hot-expert-copies", type=int, perf=True, lo=1, hi=8,
                                 help="copies of the busiest experts, for very long prompts or large meshes with "
                                      "chats on every node; answers do not change (1 = off)")
    compact_idle_s: float = opt(300.0, "--compact-idle-s", type=float, perf=True, lo=0.0,
                                help="give the hexastore's free space back to the disk after this many idle "
                                     "seconds (0 = never)")
    auto_update: str = opt("on", "--auto-update", choices=("on", "off"),
                           help="check for a newer release morning and night while idle, install it and "
                                "restart (updater.py; Settings > Updates); off: the owner updates by hand (brahma update)")
    update_channel: str = opt("stable", "--update-channel", choices=("stable", "main"),
                              help="update channel: stable (default, recommended), main (opt-in, bleeding-edge)")
    kernel_files: str = opt("on", "--kernel-files", choices=("on", "off"), perf=True,
                            help="keep built FP32/INT8 expert kernels on disk so a cache miss is one read")
    # auto | native: brahma-expertd, the node's gRPC front (expertd.py), serves other hosts' calls to
    # this node's experts either way. auto: this node's own experts stay in-process; native: they go
    # to its front too
    expert_server: str = opt("auto", "--expert-server", choices=("auto", "native"),
                             help="this node's own experts: auto (computed in-process) or native (sent to its "
                                  "brahma-expertd front like any host's)")
    # on | off: brahma-expertd also listens on QUIC (`xq`); off by default: slower than HTTP/2 on
    # loopback (bench/dataplane_rtt.py)
    expert_quic: str = opt("off", "--expert-quic", choices=("on", "off"),
                           help="native: brahma-expertd also listens on QUIC, and the Rust fan-out uses QUIC "
                                "to hosts that do (falls back to HTTP/2 when UDP is blocked); off: HTTP/2 only")
    max_sessions: int = opt(0, "--max-sessions", type=int, perf=True, lo=0, hi=1024,
                            help="chats this node runs at once; more wait their turn (0 = auto: 4 per logical "
                                 "core, at least 8)")
    decode_batch: str = opt("on", "--decode-batch", choices=("on", "off"), perf=True,
                            help="step this node's concurrent chats through each layer together, sharing "
                                 "weight reads; each chat's numbers and greedy text are what it gets alone")
    speculate: str = opt("on", "--speculate", choices=("on", "off"), perf=True,
                         help="a chat decoding alone guesses its next tokens from its own context and checks "
                              "them several per pass through the mesh; greedy text is unchanged, sampled "
                              "tokens keep their distribution")
    mtp: str = opt("auto", "--mtp", choices=("auto", "on", "off"), perf=True,
                   help="with --speculate on, a model with a multi-token prediction head (Qwen4) guesses with it "
                        "where the chat's own text suggests nothing; auto: while that measures faster on this "
                        "machine")
    speculate_chats: int = opt(1, "--speculate-chats", type=int, perf=True, lo=1, hi=64,
                               help="speculate while at most this many chats run on this node (more are batched)")
    replica_zones: str = opt("auto", "--replica-zones", choices=("auto", "same", "spread"), perf=True,
                             help="coordinator: replicas in the primary's zone (same) or one per zone first "
                                  "(spread; not under the hybrid or int4 wire policies). auto (default): spread "
                                  "while members are far and the wire is exact on the LAN (auto, fp32), else "
                                  "same (meshprofile.rs)")
    far_ms: float = opt(20.0, "--far-ms", type=float, perf=True, lo=0.0,
                        help="routing: skip an expert copy whose live call latency is over this (and 4x the "
                             "nearest) when a nearer copy exists; 0 = off")
    # Latency spec rule 1: a decode step's forward pass stays in one zone (hfengine.executor).
    decode_wan: str = opt("never", "--decode-wan", choices=("never", "allow"), perf=True,
                          help="decode steps: never send a token's experts across a WAN link, layer by layer "
                               "(a federated peer past --zone-rtt-ms, or not measured); those experts run on "
                               "this node. allow is for latency benchmarks only")
    # The same rule for a node that holds the whole model: its own chats never wait on another
    # machine for an expert (ShardNode.local_copies, which brahma-expertd holds beside the hosted set).
    local_chats: str = opt("on", "--local-chats", choices=("off", "on"), perf=True,
                           help="this node's own chats compute every expert here when this node holds the whole "
                                "model (a file for every expert, and the RAM to run them all); "
                                "other nodes still use the experts placement gives it")
    zone_rtt_ms: float = opt(5.0, "--zone-rtt-ms", type=float, perf=True, lo=0.0,
                             help="largest handshake round trip to a federated peer that still counts as this "
                                  "node's zone (decode steps may reach it per layer)")
    latency_model: str = opt("auto", "--latency-model", choices=("auto", "on", "off"), perf=True,
                             help="LAN routing and hedging: learned path latency from round trips this node "
                                  "timed itself (nettwin.rs); auto = meshes of more than 24 members")
    inline_compute: str = opt("auto", "--inline-compute", choices=("auto", "off"), perf=True,
                              help="compute a decode step's local experts on the event loop instead of a worker "
                                   "thread")
    dense_precision: str = opt("auto", "--dense-precision",
                               choices=("auto", "fp32", "fp16", "bf16", "q8_0", "int8", "q6_k", "q5_k", "q4_k"), perf=True,
                               help="real models: the token node's dense layers (attention, shared expert, dense "
                                    "MLP, LM head, and DeltaNet layers' projections) at this precision in the "
                                    "Rust engine; auto = q8_0 for MiniCPM5, fp32 for every other model")
    kv_cache: str = opt("fp16", "--kv-cache", choices=("fp32", "fp16", "q8_0", "q4_0"), perf=True,
                        help="real models: how the Rust engine stores each chat's keys and values: fp32, fp16, "
                             "or ggml's q8_0 / q4_0 blocks (1/2, about 1/4 and 1/7 of fp32's memory per chat)")
    # the context window is the model's own, or what this holds if that is less (chat/node.rs)
    context_mb: float = opt(CONTEXT_MB, "--context-mb", type=float, perf=True, lo=0.0,
                            help="real models: the most RAM one chat's keys and values may take, which limits "
                                 "the context window of a model with a longer one (0 = the model's own window; "
                                 "default a quarter of this machine's RAM)")
    # K/V kept for chats' fixed prompt prefixes (the front's token loop, engine gen.rs); 0 = off
    prefix_cache_mb: float = opt(PREFIX_CACHE_MB, "--prefix-cache-mb", type=float, perf=True,
                                 lo=0.0,
                                 help="real models: RAM for K/V of chats' fixed prompt prefixes (instructions,"
                                      " knowledge, earlier turns), so the next question prefills only its own "
                                      "tokens (0 = off; default 2%% of this machine's RAM, 256 to 2048)")
    # shared knowledge graph, phase A (knowledge.py): facts read out of finished chats, kept on this machine
    knowledge: str = opt("on", "--knowledge", choices=("on", "off"), perf=True,
                         help="real models: after each reply, read facts (subject, predicate, object) out of it "
                              "and out of the prompt's documents into a local store with provenance "
                              "(brahma knowledge, and Settings); runs only while no chat runs")
    knowledge_schema: str = opt("", "--knowledge-schema", metavar="DIR",
                                help="the mesh's own ontology.tsv and *.rules (Datalog/SWRL rules, OWL 2 "
                                     "property chains) added to the built-in schema; default BRAHMA_HOME/knowledge")
    knowledge_extractor: str = opt("patterns", "--knowledge-extractor", choices=("patterns", "model"), perf=True,
                                   help="patterns: plain 'X is a Y' statements, no model pass (default; 5 of 5 "
                                        "correct where Granite's own triples were 0 of 8); model: this node's model "
                                        "reads the facts (measure it on your model first)")
    knowledge_inject: str = opt("off", "--knowledge-inject", choices=("on", "off"), perf=True,
                                help="with --knowledge on: when a question is fully covered by facts already read "
                                     "from an attached document, send those facts instead of the document. This "
                                     "changes answers and can lose what the facts do not hold (docs/knowledge.md)")
    # roadmap 5b: prompts that share the mesh with decoding chats (docs/architecture.md)
    read_ahead: str = opt("on", "--read-ahead", choices=("on", "off"), perf=True,
                          help="real models, private mode: prefill a chat's message while it is written (the "
                               "chat page sends its draft on typing pauses and attachments) into the prefix "
                               "cache")
    chat_placement: str = opt("on", "--chat-placement", choices=("on", "off"), perf=True,
                              help="real models: a chat that arrives while this node is busy runs on a clearly "
                                   "less busy member of the owner's own LAN (never a federated peer), and this "
                                   "node takes such chats (brahma-expertd: native/dataplane/src/chatplace.rs)")
    token_routes: str = opt("off", "--token-routes", choices=("on", "off"), perf=True,
                            help="real models: count which experts each token id is routed to (this node's RAM "
                                 "only) and read the experts a new prompt will likely need into RAM before its "
                                 "prompt pass (tokenroutes.py)")
    token_routes_mb: float = opt(16.0, "--token-routes-mb", type=float, perf=True, lo=0.0, hi=4096.0,
                                 help="RAM for those counts, MB")
    prompt_chunk_ms: float = opt(250.0, "--prompt-chunk-ms", type=float, perf=True, lo=0.0, hi=60_000.0,
                                 help="real models: while other chats are replying, prompt passes run about this "
                                      "many ms of work at a time and the replying chats step between chunks, so "
                                      "this bounds how long their words pause (0 = never split). With nobody "
                                      "replying, waiting prompts share whole passes")
    torch_threads: int = opt(1, "--torch-threads", type=int, perf=True, lo=0, hi=64,
                             help="intra-op threads per matmul (0 = the measured thread knee, less one above two); 1 "
                                  "suits small blocks on a fast core, more can help a core whose memory "
                                  "bandwidth is the limit")
    dense_threads: int = opt(0, "--dense-threads", type=int, perf=True, lo=0, hi=64,
                             help="threads of the token node's Rust engine (dense layers of prompt passes and "
                                  "decode steps; 0 = auto: the measured thread knee, less one above two)")
    expert_parallel: str = opt("auto", "--expert-parallel", choices=("auto", "serial", "pool"), perf=True,
                               help="a batch's local experts: auto = in a row when small (a decode step), "
                                    "serial, or always spread over the expert pool")
    native_kernels: str = opt("auto", "--native-kernels", choices=NATIVE_MODES, perf=True, env="BRAHMA_RUST_KERNELS",
                              help="Brahma's Rust expert kernels (brahma._native): auto = when built and they "
                                   "pass their self-check at startup, else the torch/qkern kernels; on = "
                                   "refuse to start without them")
    gpu: str = opt("auto", "--gpu", perf=True, env="BRAHMA_GPU",
                   help="GPU for the Rust engine's dense layers and this node's experts (ggml's Metal, "
                        "Vulkan, CUDA or ROCm backend, whichever the build has): auto = the best one "
                        "found, else the CPU; cpu = never; metal, vulkan, cuda, rocm, or <api>:<index> "
                        "for one device (refuse to start without it). INT8 runs as Q8_0 on a GPU")
    gpu_experts: str = opt("all", "--gpu-experts", perf=True, env="BRAHMA_GPU_EXPERTS",
                           help="routed experts on the GPU: all = every one (when they fit); auto = the "
                                "most-routed ones in the GPU memory left after loading, the rest on the "
                                "CPU kernels at the same time (8-16 GB cards); a size such as 6G for that "
                                "budget; none = all on the CPU")
    speech_service: str = opt("private", "--speech-service", choices=("private", "off"),
                              help="speech service vertices: private = this LAN mesh only, never federated "
                                   "peers")
    # generation: image, video, audio (native/dataplane/src/generate, docs/generation.md); config.json may set each
    generate_service: str = opt("local", "--generate-service", choices=("local", "trusted", "off"),
                                help="generation: local = only this machine's dashboard (prompts and what is "
                                     "made never leave it); trusted = also answer, and ask, members privacy.py "
                                     "trusts; off = refuse")
    generate_device: str = opt("auto", "--generate-device", choices=("auto", "cpu", "gpu"),
                               help="where generation runs: auto = a GPU when there is one (Metal, CUDA, "
                                    "ROCm), else the CPU; gpu = also one that only Vulkan reaches; cpu = always "
                                    "the CPU; a GPU is never required")
    generate_concurrency: int = opt(1, "--generate-concurrency", type=int, lo=1, hi=8,
                                    help="generation requests admitted at once (they run one after another); "
                                         "more are refused as busy")
    generate_timeout_s: float = opt(3600.0, "--generate-timeout-s", type=float, lo=5.0, hi=7200.0,
                                    help="a generation stops (and is refused) after this long")
    generate_idle_unload_s: float = opt(600.0, "--generate-idle-unload-s", type=float, lo=0.0, hi=86_400.0,
                                        help="free a generation model's memory after this long unused (0 = keep)")
    generate_threads: int = opt(0, "--generate-threads", type=int, lo=0, hi=256,
                                help="CPU threads a generation on the CPU uses (0 = this host's cores, less one)")
    image_max_px: int = opt(1024, "--image-max-px", type=int, lo=256, hi=2048,
                            help="largest picture side this node makes, in pixels")
    image_max_steps: int = opt(8, "--image-max-steps", type=int, lo=1, hi=50,
                               help="most denoising steps one picture may ask for")
    video_max_px: int = opt(832, "--video-max-px", type=int, lo=128, hi=1280,
                            help="largest video side, in pixels")
    video_max_frames: int = opt(81, "--video-max-frames", type=int, lo=5, hi=241,
                                help="most frames in one clip")
    video_max_steps: int = opt(50, "--video-max-steps", type=int, lo=1, hi=100,
                               help="most denoising steps one clip may ask for")
    audio_max_s: float = opt(60.0, "--audio-max-s", type=float, lo=1.0, hi=600.0,
                             help="longest music clip, in seconds")
    bind_host: str | None = opt(None, "--bind-host", help="listen address (default: --host)")
    mcast_if: str | None = opt(None, "--mcast-if", help="interface IP for multicast (default: --host)")
    mcast_port: int | None = opt(None, "--mcast-port", type=int,
                                 help="UDP port of the mesh's discovery beacons (default: BRAHMA_MCAST_PORT, else 45007)")
    lan_auto: str = opt("on", "--lan-auto", choices=("on", "off"),
                        help="meshes that form by themselves: hear other nodes' hellos on the LAN and join "
                             "them (same Mybrahma account: at once; any other node: after an approval on both "
                             "nodes). Needs the node on its LAN address and --identity-home (lanmesh.rs in brahma-expertd)")
    lan_hidden: str = opt("off", "--lan-hidden", choices=("on", "off"),
                          help="keep this node out of other devices' searches: it says no hello and answers no "
                               "handshake, and can still find others and link to one itself")
    lan_pair_port: int = opt(47105, "--lan-pair-port", type=int,
                             help="TCP port of the automatic LAN mesh's handshake (two nodes on one machine "
                                  "need different ones)")
    beacon_peers: list[str] = opt(flag="--beacon-peer", factory=list, action="append",
                                  help="also send the LAN beacon by unicast to this address (repeatable; for "
                                       "networks without multicast, e.g. cloud VPCs). Also "
                                       "BRAHMA_BEACON_PEERS, comma-separated")
    identity_home: str | None = opt(None, "--identity-home",
                                    help="federation: directory with node.key and config.json")
    release_keys: list = opt(flag="--release-key", factory=list, action="append",
                             help="a trusted release signer (repeatable): a model whose release.json is "
                                  "missing or signed by another key is refused")
    federation_port: int = opt(0, "--federation-port", type=int, help="federation: TLS port for internet peers")
    public_host: str | None = opt(None, "--public-host", help="federation: address internet peers use for this node")
    zone: str | None = opt(None, "--zone", help="federation: zone label in this node's peer record")
    public: bool = opt(False, "--public", action="store_true",
                       help="federation P2: join the public pool (seeds, DHT)")
    seeds: list[str] = opt(flag="--seed", factory=list, action="append",
                           help="P2: seed KEY@host:port or host:port (repeatable)")
    seed_node: bool = opt(False, "--seed-node", action="store_true", help="P2: serve peer exchange as a seed")
    relay_port: int = opt(0, "--relay-port", type=int, help="P2: relay TCP for nodes behind NAT on this port")
    relay_via: list[str] = opt(flag="--relay-via", factory=list, action="append",
                               help="P2: register at this relay KEY@host:port")
    federation_bind: str | None = opt(None, "--federation-bind", help="P2: listen address of the federation port")
    public_allow_private: bool = False    # P2: accept private/loopback addresses in public records (labs, tests)
    # Seeding (docs/seeding.md): serve and fetch hash-verified packages. auto = on with --public.
    seeding: str = opt("auto", "--seeding", choices=("auto", "on", "off"),
                       help="seeding: serve verified model and expert packages to any peer (auto: on with --public)")
    seed_origins: list[str] = opt(flag="--seed-origin", factory=list, action="append",
                                  help="seeding: https base URL a package's files sit under, tried when no peer "
                                       "can serve a chunk (CDN object storage, a Hugging Face mirror; repeatable)")
    seed_release_keys: list[str] = opt(flag="--seed-release-key", factory=list, action="append",
                                       help="seeding: another trusted manifest signer, a JWK or 64 hex "
                                            "(the shipped Asyml8 keys are always trusted; repeatable)")
    seed_max_mbps: float = opt(0.0, "--seed-max-mbps", type=float, lo=0.0,
                               help="seeding: upload cap in megabytes per second over all peers (0 = none)")
    # P2: seconds between peer-exchange rounds (0 = record ttl / 3)
    public_interval_s: float = opt(0.0, "--public-interval", type=float,
                                   help="P2: seconds between peer-exchange rounds")
    motherships: list[str] = opt(flag="--mothership", factory=list, action="append",
                                 help="BNP probe server host:port (repeatable)")
    net_probe: str = opt("auto", "--net-probe", choices=("auto", "on", "off"),
                         help="network calibration at boot (auto: real hardware only)")
    probe_port: int = opt(0, "--probe-port", type=int, help="also answer BNP probes on this port")
    verify: dict = opt(flag="--verify", factory=dict, action="append", metavar="KEY=VALUE",
                       help="work verification policy (verify.Policy), e.g. public_rate=0.05 own_rate=0.01")
    # Work receipts (native/dataplane/src/receipts.rs): auto = on only when federation is on (other operators' nodes).
    receipts: str = opt("auto", "--receipts", choices=("auto", "on", "off"),
                        help="signed receipts for other nodes' work (auto: on with federation; needs "
                             "--identity-home)")
    receipts_publish: bool = opt(False, "--receipts-publish", action="store_true",
                                 help="serve this node's work log to members")
    receipts_mirror: list[str] = opt(flag="--receipts-mirror", factory=list, action="append",
                                     help="node id (or all) whose log to mirror")
    receipts_period_s: float = 60.0       # receipts are signed and batched once per period
    # privacy.py: mode of a request that names none (private | mesh)
    privacy_default: str = opt("private", "--privacy-default", choices=_lazy("privacy", "MODES"),
                               help="privacy mode of a request that names none (private: trusted nodes only)")
    # privacy.py: first and last N layers stay on trusted nodes
    trusted_edge_layers: int = opt(1, "--trusted-edge-layers", type=int, lo=0,
                                   help="first and last N layers are placed on trusted nodes only")
    # privacy.py: mesh mode, one untrusted operator's share cap
    max_operator_share: float = opt(0.5, "--max-operator-share", type=float, lo=0.0, hi=1.0,
                                    help="mesh mode: most of a token step's routed rows one untrusted operator"
                                         " may see")
    # Paired phones and tablets (docs/attach-protocol.md): 0 = off, no cost on the expert path.
    devices_port: int = opt(0, "--devices-port", type=int, lo=0,
                            help="attach endpoint for paired phones and tablets (0 = off; "
                                 "docs/attach-protocol.md)")
    devices_bind: str | None = opt(None, "--devices-bind",
                                   help="listen address of the devices port (default: --bind-host)")
    devices_home: str | None = None       # where devices.json lives (default: $BRAHMA_HOME)
    # Node HTTPS names (docs/node-https.md): a certificate for <label>.<domain> and a secure devices port.
    devices_tls_port: int = opt(0, "--devices-tls-port", type=int, lo=0,
                                help="secure devices port for the browser host page (0 = the devices port + 1; "
                                     "not while --node-api is empty; docs/node-https.md)")
    node_api: str | None = opt(None, "--node-api",
                               help="mothership Edge Functions URL for this node's HTTPS name (default: "
                                    "BRAHMA_NODE_API, else Mybrahma's; empty = no secure port)")
    node_domain: str | None = opt(None, "--node-domain",
                                  help="the node names' domain (default: BRAHMA_NODE_DOMAIN, "
                                       "else Mybrahma's)")
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"


# Options of node.py that are not NodeConfig fields: (flag, argparse keywords, config.json key when
# it is a performance option).
NODE_ONLY_OPTIONS = [
    ("--model-dir", {"required": True, "help": "converted model directory (brahma models add)"}, None),
    ("--precision-mode", {"default": "default", "choices": ["default", "full"],
                          "help": "full = FP32 expert kernels, FP32 attention and LM head, FP32 rows on every "
                                  "link: the same greedy text as a single-process FP32 run on any CPU mix, at "
                                  "some speed cost"}, "precision_mode"),
    ("--log-level", {"default": "INFO"}, None),
]


def _options():
    return [(f, f.metadata["cli"]) for f in fields(NodeConfig) if "cli" in f.metadata]


def _choices(m) -> list | None:
    c = m["choices"]
    return list(c() if callable(c) else c) if c is not None else None


def node_arg_parser():
    """node.py's command line, from NodeConfig's field metadata and NODE_ONLY_OPTIONS."""
    import argparse
    ap = argparse.ArgumentParser(description="Run one node of the Brahma graph-native mesh")
    for f, m in _options():
        kw = {"dest": f.name}
        if m["action"] == "append":
            kw.update(action="append", default=[])
        elif m["action"]:
            kw["action"] = m["action"]
        elif m["required"]:
            kw["required"] = True
        else:
            kw["default"] = os.environ.get(m["env"], f.default) if m["env"] else f.default
        if m["type"] is not None:
            kw["type"] = m["type"]
        if m["choices"] is not None:
            kw["choices"] = _choices(m)
        for k in ("help", "metavar"):
            if m[k]:
                kw[k] = m[k]
        ap.add_argument(m["flag"], **kw)
    for flag, kw, _ in NODE_ONLY_OPTIONS:
        ap.add_argument(flag, **kw)
    return ap


def node_config(a) -> NodeConfig:
    """A NodeConfig from node_arg_parser's options: ranges clamped, the environment's mesh key,
    beacon peers and seeds added, and --precision-mode full applied."""
    if a.precision_mode == "full":              # one switch for FP32 kernels, dense layers and wire
        a.expert_precision, a.dense_precision, a.wire_policy, a.kv_cache = "fp32", "fp32", "fp32", "fp32"
    kw = {}
    for f, m in _options():
        v = getattr(a, f.name)
        if m["lo"] is not None:
            v = max(m["lo"], v)
        if m["hi"] is not None:
            v = min(v, m["hi"])
        kw[f.name] = v
    from . import verify
    kw["verify"] = verify.parse_policy(kw["verify"])
    kw["beacon_peers"] = kw["beacon_peers"] + os.environ.get("BRAHMA_BEACON_PEERS", "").replace(",", " ").split()
    kw["seeds"] = kw["seeds"] + os.environ.get("BRAHMA_SEEDS", "").replace(",", " ").split() + PUBLIC_SEEDS
    kw["public"] = kw["public"] or kw["seed_node"]
    return NodeConfig(**kw, cluster_key=os.environ.get("BRAHMA_CLUSTER_KEY"),
                      public_allow_private=os.environ.get("BRAHMA_PUBLIC_ALLOW_PRIVATE") == "1")


def _perf_options() -> list[tuple[str, str, list | None]]:
    out = [(f.name, m["flag"], _choices(m)) for f, m in _options() if m["perf"]]
    return out + [(key, flag, kw.get("choices")) for flag, kw, key in NODE_ONLY_OPTIONS if key]


# cli.py: the performance options config.json may set, passed to the node only when set.
PERF_FLAGS = [(k, flag) for k, flag, _ in _perf_options()]
PERF_ON_OFF = {k for k, _, c in _perf_options() if c is not None and sorted(c) == ["off", "on"]}
PERF_CHOICES = {k: tuple(c) for k, _, c in _perf_options() if c is not None and k not in PERF_ON_OFF}


# --- A node's size: tier, capacity and the limits derived from them ---------------------

CORES = {"threadripper": 96, "super": 96, "high": 32, "mid": 4, "low": 4}    # compute slots of an emulated tier


def tier_for_capacity(c: float) -> str:
    if c >= 12:
        return "super"
    if c >= 2.5:
        return "high"
    if c >= 0.6:
        return "mid"
    return "low"


def node_sizing(cfg: NodeConfig, spec, profile: dict, host_cores) -> dict:
    """A node's tier and capacity (measured with --tier auto, else the tier's), the factor that
    turns this host's compute time into the emulated tier's, its expert-cache size, queue limit,
    compute slots and expert RAM budget in MB (real models). `profile`: profiler.profile's
    report; `host_cores`: this host's logical cores (node.host_cores)."""
    if cfg.tier == "auto":
        capacity = profile["capacity"]
        tier = tier_for_capacity(capacity)
        emul_factor = 1.0
    else:
        from .profiler import PI5_CPU_S
        tier = cfg.tier
        capacity = TIERS[cfg.tier]["capacity"]
        # Convert this machine's compute time into the emulated tier's time.
        # Host-wide calibration (set by the launcher), not this process's noisy startup benchmark.
        host_bench = float(os.environ.get("BRAHMA_HOST_CPU_BENCH") or profile["cpu_bench_s"])
        to_pi5 = PI5_CPU_S / max(host_bench, 1e-4)
        emul_factor = to_pi5 * TIERS[cfg.tier]["slowdown"] if cfg.emulate else 1.0
    limits = derived_limits(capacity)
    if cfg.expert_ram_mb:
        # Size the cache by RAM, not CPU score: experts are multi-MB blocks.
        per = spec.expert_mb
        limits["max_ram_experts"] = max(limits["max_ram_experts"], int(cfg.expert_ram_mb * capacity / per))
    if cfg.max_cache_mb:
        # An emulated 1 TB machine still runs inside this host's RAM: cap the real cache.
        per = spec.expert_mb
        limits["max_ram_experts"] = max(1, min(limits["max_ram_experts"], int(cfg.max_cache_mb / per)))
    # Expert RAM budget in MB (real models). It decides kernel precision: FP32 when every
    # hosted expert fits at FP32, a half-precision kernel (half the RAM) when it doesn't.
    budget = cfg.expert_ram_mb * capacity if cfg.expert_ram_mb else 0.0
    if cfg.max_cache_mb:
        budget = min(budget, cfg.max_cache_mb) if budget else float(cfg.max_cache_mb)
    max_queue_depth = limits["max_queue_depth"]
    cores = CORES[tier] if cfg.emulate else host_cores()
    if not cfg.emulate:
        # Real hardware: the queue limit follows the cores, not the emulated tier's capacity. At
        # the floor of 20, 2-vCPU hosts in a 39-node mesh refused work under 156 chats.
        max_queue_depth = max(max_queue_depth, 32 * cores)
    return {"tier": tier, "capacity": capacity, "emul_factor": emul_factor,
            "max_ram_experts": limits["max_ram_experts"], "max_queue_depth": max_queue_depth, "cores": cores,
            "expert_mb": float(spec.expert_mb),                    # FP16 size
            "ram_budget_mb": budget}
