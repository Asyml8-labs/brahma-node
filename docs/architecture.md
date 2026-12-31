# Architecture

Brahma runs a neural network as a sharded graph. A converted model is split into vertices, the
nodes of a mesh hold those vertices, and a forward pass is messages between them. This page is the
reference for engineers who need to know how the parts work and fit together;
prototype.md has every measurement behind them.

## Contents

1. [Components and how a prompt flows](#1-components-and-how-a-prompt-flows)
2. [The model as vertices](#2-the-model-as-vertices)
3. [Placement: a self-sizing ring](#3-placement-a-self-sizing-ring)
4. [Plasticity](#4-plasticity)
5. [The wire](#5-the-wire)
6. [The network](#6-the-network)
7. [Compute on a node](#7-compute-on-a-node)
8. [The graph store](#8-the-graph-store)
9. [Seeing inside](#9-seeing-inside)
10. [Code map](#10-code-map)

## 1. Components and how a prompt flows

### Components

| Component | What it does | Details |
|---|---|---|
| Node | One Brahma process. It hosts experts, keeps a shard of the graph store and can run chats | `brahma/node.py`, §7 |
| Token node | The node that runs a chat. By default it computes attention, KV heads, neuron groups and the dense layers itself, and sends each layer's routed experts to the nodes that host them | §2, §7 |
| Expert host | A node that holds routed experts in its cache and answers `DispatchExpertBatch` calls | §5, §7 |
| Coordinator | Places experts, keeps the registry of routes and leases, and moves experts as traffic changes | §3, §4 |
| Hexastore | Each node's shard of a six-way graph store of model facts | §8 |
| Discovery | Signed UDP beacons on the LAN; the leader publishes membership views (in brahma-expertd) | §5 |
| Federation | Peers outside the LAN, allowlisted by Ed25519 key, over a pinned TLS port | §5 |
| brahma-expertd | The optional Rust data plane that serves other hosts' expert calls | §5 |
| Network calibration | Measures each internet link against a mothership | §6 |
| Dashboard | The chat and the owner pages, on 127.0.0.1 | §9 |
| Paired devices | Phones and tablets that compute some of a node's experts. They are not mesh members | §5 |

### How a prompt flows

1. The chat page sends the message to `POST /api/chat` on the node's dashboard. With read-ahead
   on, it already sent the draft to `POST /api/read_ahead` while you typed (§7).
2. If the node serves several models and the chat names none, the orchestrator picks one (§3).
   If the node already runs a chat, chat placement may move the new one to a less busy trusted
   LAN member (§7).
3. The token node adds attachment and connector blocks as data (§9), reuses what the prefix cache
   holds and runs the prompt pass on the rest (§7).
4. At each layer the token node computes attention, and the router picks the token's top-k
   experts. The routing client picks a host for each expert from the registry's routes (§3, §5).
5. The token node sends one `DispatchExpertBatch` per host over gRPC, encoded by the wire policy
   (§5). Its own experts take the local fast path. A late host's experts are re-sent to a second
   copy when one exists (§5).
6. Expert hosts run the experts on their kernels and reply (§7). The token node combines the
   outputs and moves to the next layer.
7. After the last layer, sampling picks the next token, which streams back to the page. Decode
   steps of several chats are batched, and speculation can produce several tokens in one pass
   (§7).
8. After the reply, knowledge extraction runs unless it is off (§8). The routing statistics recorded
   during the chat feed co-activation placement (§3).

Meanwhile the coordinator keeps leases, re-plans placement and sends route invalidations (§4),
discovery keeps the membership view (§5) and network calibration refreshes link measurements
(§6).

## 2. The model as vertices

A converted model is decomposed into vertices (`brahma/model_graph.py`):

| Vertex | Holds | Message it sends |
|---|---|---|
| Token `tok:<model>:<id>` | embedding row, output row | its embedding; a logit `h·out` |
| Query head `L<l>/attn/h<i>` | its rows of W_q, its columns of W_o | `attn_h · O_hᵀ`, summed into the residual stream |
| KV head `L<l>/attn/kv<g>` | its rows of W_k, W_v and its slice of the attention cache | K, V to the heads that read it |
| Neuron group `L<l>/shared_expert/n<j>` | 128 neurons: gate/up rows, down columns | `silu(x·G)*(x·U)·Dᵀ`, summed |
| Routed expert `L<l>.E<e>` | router vector and SwiGLU block | router score `x·r_e`; expert output |

### The forward pass as messages

The reference forward pass (`tests/graph_forward.py`) is message passing over these vertices. It
is test-only and no longer part of the `brahma` package. No step multiplies by a whole model
matrix: a matrix exists only as the union of its vertices' blocks. The result matches the usual
matrix forward pass to float rounding. `python tests/graph_forward.py verify MODEL_DIR` checks it:

| Model | Vertices | Max relative logit difference |
|---|---|---|
| Granite 3.1 1B-A400M | 50,549 | 5.6e-7 |
| Qwen1.5-MoE-A2.7B | 155,274 | 1.7e-6 |

Mixture-of-Experts models are where this pays off. Each token uses 4 to 8 experts out of 32 to 60
per layer. Most vertices are idle for any given token, and the mesh only moves work to the ones
that fire.

### Where vertices compute

Routed experts run on the nodes that host them. Attention heads, KV heads and neuron groups are
stored as vertices in the graph and compute on the token node.

### Models catalog

`model_graph.build_facts()` is the one routine that builds a model's graph. In order, it runs:

1. `decompose`;
2. `structure_facts` + `vertex_facts` + any extra asserted facts;
3. the reasoner's `materialize`;
4. `clashes`.

`ingest()` writes its result into the store. `catalog.compute_graph()` (`brahma/catalog.py`) counts
the same result offline through `graph_summary()`, memory-mapping the dense weights, so the
catalog's numbers are the ones a node ingests.

The counts are vertices, entities, facts (asserted and inferred), edges by predicate, attributes,
clashes and `vocab_facts` (one `bm:surface` per token, counted apart from `facts`). They are cached
in `<model>/graph_stats.json`. The cache is keyed by a 16-hex fingerprint of `arch.json`, the
weight and tokenizer file sizes, the ontology and whether the release file is present.

After a model-graph ingest the coordinator calls `catalog.record_ingest`. It adds `node_ingest`
(facts, inferred, vertices, vocab_facts, capability_facts, seconds, date, software). The node's
total includes the capability facts asserted with the model (the speech models and services, when
`perception.hearing` is on) and what the reasoner infers from them: +5,406 on the developer's Mac
for both Granite and Qwen1.5.

| Command | What it prints |
|---|---|
| `brahma models catalog [NAME]` | The counts. `--recompute` counts again; `--json FILE` also writes the records |
| `brahma models add <preset>` | Vertices, facts and inferred facts after converting |

Measured counts (site/models.json):

| Model | Vertices | Facts | Inferred | On a node |
|---|---|---|---|---|
| Granite 3.1 1B-A400M | 50,549 | 32,298 | 11,853 | 37,704 |
| Qwen1.5-MoE-A2.7B | 155,274 | 64,151 | 24,094 | 69,557 |
| Qwen3-30B-A3B | 159,906 | 226,475 | 81,490 | not recorded |
| Granite 3.1 3B-A800M | 51,525 | 53,662 | 19,769 | not recorded |
| Qwen3-235B-A22B | 170,550 | 466,652 | 170,761 | not recorded |
| Qwen3-Coder-480B-A35B | 168,430 | 389,908 | 142,145 | not recorded |

The two largest were counted from their configurations on meta tensors (the converter's
`brahma_convert.catalog_config`), without downloading their weights. The counts read only tensor shapes, so they
equal a converted copy's: for Granite 3B and Qwen3-30B, the configuration counts match the counts of
their converted copies exactly.

The converter (Asyml8-labs/converter) also records these in `manifest.json`:

| Field | Value |
|---|---|
| `brahma_commit` | The git short hash, or the package version outside a checkout |
| `host` | The CPU |
| `convert_seconds` | The conversion time, download included |

For models converted earlier, the models page shows the commit and time as not recorded and
leaves out the host.

## 3. Placement: a self-sizing ring

Placement decides which nodes hold which experts. Nodes profile themselves, a capacity-weighted
ring gives every expert a home, and the coordinator then moves experts to cut network waits. The
registry records where every expert lives.

### Profiling

`brahma/profiler.py` turns CPU, uncached disk and RAM into a capacity coefficient, with a
Raspberry Pi 5 = 1.0.

`profiler.hardware()` also reports what the machine is: `arch`, `device`, `cpu`, `gpu` and `os`
names. It reads them from the OS at start-up, with no benchmark and no network:

| Platform | Read from |
|---|---|
| macOS | `sysctl` `hw.model` and `machdep.cpu.brand_string` |
| Linux | `/proc/device-tree/model`, DMI `sys_vendor`/`product_name`, `/proc/cpuinfo` and `/etc/os-release` |
| GPU | `nvidia-smi`, when present |

Each field is at most 80 characters, and empty fields are left out. The record travels in
telemetry as `profile.hw`. `/api/state` (`hw`, with `cores` and `emulated`) and `/api/netmap`
carry it to the live view and the Network page (§9). Capacity does not use it.

When the disk test cannot bypass the cache (FILE_FLAG_NO_BUFFERING, O_DIRECT or F_NOCACHE refused,
for example on tmpfs), it reads through the cache, the profile says `"disk_read_cached": true`, and
the capacity coefficient counts the disk at 1x a Pi 5 at most (a cache hit measures RAM, not the
disk).

### Settings from measured hardware

A node's automatic settings come from what the machine measures, never from the OS's name
(`brahma/hwprobe.py`). Two machines with the same measured hardware get the same settings whatever
OS they run. The OS only picks the reader for a measurement (GlobalMemoryStatusEx on Windows,
`sysconf` elsewhere, and so on).

| Setting | From |
|---|---|
| `--prefix-cache-mb` default | 2% of RAM (or of the lowest cgroup memory limit on the process's cgroup or any above it, from `/proc/self/cgroup`: `memory.max`, v1 `memory.limit_in_bytes`), 256 to 2048 MB |
| FP32 expert kernels: Rust or torch | Both timed on one expert at 1 and 128 rows (`kernels.fp32_placement`) |
| `--torch-threads 0`, `--dense-threads 0` | The thread knee: one FP32 matmul timed at 1, 2, ... cores threads; the fewest threads within 5% of the fastest (`hwprobe.thread_knee`) |
| Compute slots, expert pool, queue limit, `--max-sessions 0` | The logical core count (`node.host_cores`), on every OS |
| GPU (`--gpu auto`) | The GPUs ggml finds for the backends the build has, discrete before integrated |
| Seeding's battery and thermal rules | `policy.read_power()`: on AC, battery percent and thermal state, from the OS's reader |
| Capacity's disk term | Capped at 1x when the disk test read through the cache |

The thread knee is about the performance cores on a CPU that also has efficiency cores, and about
the physical cores with SMT. Its test sizes the matmul to about 20 ms on one thread and stops adding
threads after 0.8 s. When no thread count is at least 1.25x as fast as one thread (or only one count
was timed), the curve says nothing about threads, so the knee is the performance cores
(`hw.perflevel0.physicalcpu`, else the logical cores) rather than 1: on macOS torch's FP32 matmul
runs in Accelerate, which ignores `torch.set_num_threads`, and every count times the same. A real node times it in `run_node` before it opens a port
(`node.prime_thread_knee`), so the timing never stalls replies; it puts back the thread count it
found.

Timed results (the knee and the FP32 placement) are kept per CPU fingerprint (`qkern._cpu_id`, the
logical core count and torch's version) in `BRAHMA_HOME/hwprobe.json`, so a machine times each once.
The knee is timed again once its kept value is a day old, so a noisy timing lasts a day at most.
`BRAHMA_HWPROBE_CACHE` names another file, or empty keeps them in the process only (the test suite
does). Nodes that start together take turns, so one times and the others read its result. A timing
taken while the machine's load average is above its core count is used for that run and not kept.

A probe that fails falls back to the setting from before the probes and logs a warning: 512 MB of
prefix cache; the performance cores (`sysctl hw.perflevel0.physicalcpu`, where it exists) or else
every core; FP32 on torch on macOS and native elsewhere; an unknown power state (the battery rules
are skipped).

### Ring

`native/dataplane/src/hashring.rs` (`brahma._native.HashRing` in Python) is a 64-bit consistent-hash ring weighted by capacity. Experts, hexastore rows
and vertices are placed by hash. Replication is RF=2 by default. Co-activation placement (below)
then moves some experts off their hash home.

### Board-aware placement

`brahma/placement.py` keeps each layer's experts within one network zone, so a token does not
cross slow links many times per layer.

- On a LAN it is optional: `--placement board` on `python -m brahma.node`.
- Once peers are configured, `brahma run` (and so the service) switches from ring to board
  placement on its own.

Zones are the LAN boards plus, for federated peers on board 99 (`INTERNET_BOARD`), the `zone` from
each peer's record. A peer without `--zone` is a zone of its own.

A zone's weight is its capacity times a locality factor:

| Zone | Locality factor |
|---|---|
| The token node's board | 1.5 |
| The uplink | 1.2 |
| Other boards | 1.0 |
| An internet zone | 0.5 |

Zones are ordered by round trip. For an internet zone that is the round trip measured at the
handshake, or 50 ms (`INTERNET_RTT_MS`) when none is measured. An internet zone's 0.5 is scaled by
its measured round trip and by bandwidth (§6). Numbers a peer reports about itself can only lower
that peer's own share, never raise it.

Routing penalises a federated host 0.4 per ms of measured round trip, at least 4.0
(native/dataplane/src/routing.rs). Once it has samples, routing uses a live round trip from expert calls
(`Router::live_fed`, [network.md](network.md)).

LAN boards keep the fixed factors in placement. Routing does too, except while the learned
path-latency model is in use (`--latency-model`, performance options in §7; in `auto` only on
meshes of more than 24 members). Then a LAN member is scored as max(1.0, 0.4 × ms)
(`Router::lan_ms`; the node pushes the predictions with `ShardNode._sync_twin`), instead of the board constants 1.0 / 1.5 / 4.0.
The ms is this node's fresh live estimate (`Router.estimate` in native/dataplane/src/routing.rs: 5 samples, the latest
under 30 s old), or else the model's prediction. Federated hosts are unchanged.

Measured: what zone-aware placement avoids. These runs used plain ring placement across regions
(`bench/aws/results/xr-granite-8*.json`): Granite, 8 us-east-1 nodes plus far nodes joined as LAN
members over VPC peering, unicast beacons and mesh-key mTLS.

| Nodes | 1 chat | 4 concurrent | 1 chat p50 | First token |
|---|---|---|---|---|
| All local | 5.9 tokens/s | 7.9 | 143 ms | 0.7 s |
| Plus one in eu-west-1 (69 ms round trip) | 1.0 | 3.8 | 919 ms | |
| Plus one in ap-southeast-1 (220 ms) | 0.4 | 1.4 | 2,391 ms | 10.4 s |
| Plus both | 0.3 | 1.4 | | |

The single far node held 67-69 of 768 experts yet set the pace. By estimate (24 layers, 8 experts
per layer per token), about 61% of layers wait one round trip for it. These runs measure the cost
of ignoring zones. Federated zone-aware placement itself is not measured across regions yet.

### Co-activation placement

Code: `native/dataplane/src/routestats.rs` (recorder and merge), `native/dataplane/src/hyperplace.rs`, `native/dataplane/src/graphplace.rs`,
`native/dataplane/src/coordinator/graph.rs` (`graph_plan`, `graph_migrate`, `graph_tick`; the node pushes link factors and serves routing statistics and the hexastore). On by default; `--graph-placement off` keeps the
policy's hash placement.

At each routed layer a token waits for every node that holds one of its top-k experts. So the
coordinator re-places experts to keep the experts a token picks together on few nodes.

#### What the token node records

`RoutingStats` (`--routing-stats on|off`) records expert ids only: no token ids, positions, text or
tensors. Per routed layer it counts:

- activations per expert;
- per-layer co-activation pairs;
- cross-layer follow pairs (expert i at one routed layer followed by expert j at the next).

It also keeps a reservoir sample of whole top-k sets, 1,024 per layer.

The counts are dense float32 tables capped by `NodeConfig.routing_stats_mb` (32 MB). If both
tables would exceed it, the cross-layer table is dropped. If the per-layer table alone would,
nothing is recorded. All counts halve every 200,000 tokens. Recording is off for dense routers and
for models whose router picks all of its experts.

It runs on `HFEngine` (single forward, batched decode through the `on_layer` hook, prefix-chunk
passes). A local replay after a shard failover is not counted
twice.

#### Gathering and groups

The coordinator gathers its own export and every trusted, keyless, non-public LAN member's
(`routing_stats` op, 10 s timeout). `routestats.merge` merges them and checks each peer export
(shape, index range, finite non-negative counts).

Experts move only inside groups of nodes reached with the same wire encoding from any token node
(`Coordinator.graph_groups`, `group_key`):

| Placement and wire policy | Group |
|---|---|
| `hybrid` and `int4` wire policies | One board |
| `fp16`, `fp32` and `auto` wire policies | The whole LAN |
| Board placement | The zone the plan gave the expert's layer |

A group with a federated or public member is skipped.

#### Objective and bounds

| `--graph-objective` | Solver | What it minimises |
|---|---|---|
| `hosts` (default) | `hyperplace.rs` | Fewest distinct nodes per sampled top-k set (the hypergraph connectivity objective) |
| `pairs` | `graphplace.rs` | The co-activation edge cut |

Both also use the cross-layer edges, weighted `graph_cross_weight` (0.5), to line consecutive
layers' experts up on the same nodes. Both start from where experts are. They move one expert at a
time, or swap two where both nodes are full, under these bounds:

| Bound | Rule |
|---|---|
| Quota | A node's capacity share of the group's experts plus 10%, never above its `max_experts` |
| Load | A node's load (the activation counts of its experts) stays at most 25% over its capacity share, or at least does not get worse |
| Edge layers | Edge-layer experts go only to trusted nodes |
| Moves | A plan moves at most `graph_max_moves` (25%) of the group's experts |
| Gain | A plan is accepted only if it gains `graph_min_gain` (2%) of the graph's weight |
| Data | A plan needs `graph_min_tokens` (2,000) routed tokens, unless forced |

#### Schedule and moves

The coordinator plans every `graph_interval_s` (120 s). After a membership change it plans once
10 s have passed since the last plan.

Moves go through the two-phase `move()` (copy, checksum, commit, invalidate, drain). At most
`--graph-moves-per-tick` (4, clamped to 1-64) start per control-loop tick, in a background task so
the loop keeps ticking. Pending, plasticity-pinned and cloned experts are left alone.

Homes are kept in `graph_placement.json` in the coordinator's data dir, so a restart keeps them.
They are cleared when the placement policy (`--placement`) changes.

The plan works from the statistics read back from the hexastore facts (§8), so a restarted
coordinator plans before new statistics arrive. Top-k sets are not facts, so a plan from facts
alone uses the pair solver. If the store cannot be read, the fresh statistics are used. A bad peer
export or fact only changes where an expert runs, never what it computes.

#### Measured with the local harness only

Granite, 8 node processes on one Mac, +1 ms per batch and 5% of batches +20 ms
(prototype.md):

| Run | Nodes per token per layer | 1 chat, tokens/s | 4 chats, tokens/s | Tail |
|---|---|---|---|---|
| First run, after 6 plan rounds (`bench/results/coact-local-2026-11-15`) | 5.19 to 1.04 | 5.2 to 9.1 (p95 258 to 141 ms) | 14.4 to 19.2 | p99 385 to 550 ms |
| Current solvers, hosts (`bench/results/hyper-local-2026-11-16`, two repetitions) | 5.21 to 1.07 | 5.4-5.5 to 9.2-9.4 | 14.3-14.5 to 22.1-22.6 | p99 426 to 236-249 ms |
| Current solvers, pairs (same runs) | 1.055 | | | |

Migrating while chats decode moved 758-766 experts with the same text. Every comparison after the
stall-fallback fix (§5) gave the same text. Not measured on separate machines or AWS.

### Links that change

Code: native/dataplane/src/linkwatch.rs (`ZoneLinks`), native/dataplane/src/coordinator/links.rs
(the watch, in the front's coordinator), `placement.plan` `link_factor` and `enc_class`,
`Router.floor` in native/dataplane/src/routing.rs. `--link-adapt on|off`, default on.

Sampling. Under `--placement board` the front's coordinator samples each zone every second as the
median of its members' call-latency floor, as the node pushes them (`floors`): the lowest call over the last 10-20 s (`FLOOR_WINDOW_S` 10). So
queueing under load is not read as a slower link. A zone with no fresh traffic is pinged every 5 s
instead, and a failed ping counts as 2,000 ms. Smoothing is fast for worse samples and slow for
better ones.

Re-planning. The plan changes only when a zone's estimate is more than 30% and 0.5 ms from its
planned value. A worse link re-plans at once (at most one re-plan per 5 s). A better one re-plans
only after 60 s of holding.

Zone factor. A zone's factor is its normal (best planned) round trip over its planned one,
clamped to 0.25-1 and snapped to powers of √2. `placement.plan` scales the zone's weight by it.

- A factor never gives a zone more layers than its members' `max_experts` hold (when every member
  advertises it) beyond what it already had.
- Under a mixed wire policy, layers move only between zones reached with the same encoding. A plan
  that would still change some layer's encoding is held (summary
  `link_adapt: "held: a layer would change encoding"`).

The zone summary gains `link_factor` and `max_layers`. Experts whose layer changed zone are queued
first (level 1). Then co-activation placement runs inside each zone (level 2). A re-plan records a
`LINKS_CHANGED` event. `--link-adapt off` restores the fixed zone plan.

Slow nodes. Within any co-activation group (`Coordinator.node_link_factors`), a node whose floor
is more than 2 ms above the group median and over 1.5x it gets its capacity scaled by median /
floor. The scale is snapped to a power of two and is at least 1/16, so the node holds few, cold
experts (`graph_state` `node_factors`).

Measured locally
(prototype.md):

| Setup | Result | Source |
|---|---|---|
| 6 node processes in 3 zones, co-activation off, zone c's links going from 1 to 15 ms at 60 s, 2 chats | One re-plan 10 to 15 s later (zone c from 8 to 3 layers), 220 experts moved in about 60 s, no flapping. From 90 to 180 s: 8.5 to 12.0 tokens/s and p95 254 to 221 ms against the fixed zone plan | `bench/results/zones-local-2026-11-15` |
| 9 node processes under ring placement, 8 at +1 ms and one at +69 ms, planning from the hexastore facts (pair solver) | 1 chat 0.9 to 2.9 tokens/s (p50 1,078 to 326 ms), 4 chats 2.3 to 8.9 tokens/s (p95 1,758 to 506 ms), same text | `bench/results/coact-facts-local-2026-11-16` |

Not measured on separate machines.

### Registry

The registry is a versioned compare-and-swap record of each expert's hosts. It runs in the
coordinator node's front, brahma-expertd (`native/dataplane/src/registry.rs`, since phase 3a of the
Rust port), which also answers the hosts' `renew`, `route_get` and `routes_all` on the LAN port
without a hop to Python (`coordinator.rs`). The coordinator's Python keeps a copy of the routes the
front pushes (`front_routes`, `Routes` in `brahma/coordinator.py`) for its placement policy, and
asks the front for every change (`coord_assign`, `coord_move`, `coord_cas`, `coord_retire`).

#### Routes and leases in memory

Routes are kept in memory with a per-host index and a per-host digest, updated per change. The
digest (`hosted_digest`) is the XOR of a 64-bit BLAKE2b hash of each expert id, 16 hex digits.

Leases are soft state in memory, one per host (host -> expiry), plus a coordinator hold per host
(§4). A route is live through a host while it lists the host and the host's lease or hold is live.

A renewal (`renew`) is O(1). With only a digest, it answers that the sets agree or asks for the
full list (`resend`). The host sends its full list only when its digest changes or the reply asks
for it. A full list records the host's claims (at most `MAX_CLAIMS`, 131,072 ids). It returns the
ids the registry does not list for the host, and the host drops them.

`prune_unclaimed` takes a host off a route its latest full list left out, but only once the route
has listed it for a whole lease. So a list sent before a move committed does not count.
`prune_expired` (the plain rule, for callers without a lease keeper) is O(changed routes + hosts),
with no scan.

#### Route lookups on a client

Clients cache routes and retry when a route goes stale. A route lookup can fail with a gRPC error,
a connection error or a timeout (for example missing `route_get`'s 5 s deadline on a busy
coordinator). It is then counted as `route_lookup_error` in the engine's reply status, and that
expert is tried again on the next attempt instead of ending the session (`brahma/hfengine.py`,
c63e007). The failed lookup counts toward the 2 failed rounds after which the token node computes
the expert itself (§5). Node telemetry reports the reply status under
`performance.routing.reply_status`. The other kinds there are:

- `no_route`: no live host in the registry, so the expert is computed on the token node at once;
- non-OK replies (`NOT_HOSTED`, `OVERLOADED`);
- send errors (`rpc_error`, `no_stub`, `bad_frame`), and `unreachable` for a host whose port refuses
  or cannot be reached, or that left the membership view (the Rust fan-out skips a host that left
  the view without counting it);
- `BAD_REPLY`, a reply with the wrong shape or with NaN;
- `too_large`, a batch the host refused with `RESOURCE_EXHAUSTED` or `OUT_OF_RANGE`: over its
  message size or over a federation port's byte budget;
- `deadline`, an expert batch that missed its `DispatchExpertBatch` deadline (§5).

#### Leases on AWS

- With four chats on every node of a 24-node mesh, c63e007 failed. Hosts' lease renewals missed
  while the coordinator and hosts were saturated, the coordinator pruned live hosts' leases, and
  chats failed with experts unavailable after retries (prototype.md, 2026-11-15).
- An earlier fix passed those runs (de1299b, 3fe79a1, `bench/aws/round4/track_a_lease.sh`, results
  `bench/aws/results/r4-lease-*.json` and `r4-lease2-*.json`). 24 nodes with four chats on every
  node (288 sessions) gave 36.0 tokens/s in total with BF16 on de1299b, and 35.0 and 33.4 at
  default precision on 3fe79a1, with the same text. INT8 at 24 nodes completed on both (8.8-8.9
  tokens/s at 4 and 16 concurrent). There is no result file for the default-precision 24-node
  spread on de1299b.
- The redesign described here (soft leases, digest renewals, suspicion in §4) ran on AWS only as
  part of rounds 5 and 6:
  - Round 5 (main at 5f81ecf, which includes it; results): all
    four 24-node runs with four chats on every node (288 sessions each) completed with the same
    text.
  - Round 6 (commit 92337e1, which includes it; results): its
    three 24-node runs with four chats on every node (288 sessions each) also completed with the
    same text.
- Its lease cost was measured locally only, on the Python registry before phase 3a
  (prototype.md; below).
- The checks of `bench/aws/round4/track_a_softlease.sh <commit>` (no `LEASE_EXPIRED` or `REHOME` in
  the coordinator log, greedy text matching the reference) were not part of round 5 or round 6, so
  that rerun is still open.

#### Storage

`registry.json` in the coordinator's data dir stores routes only (expert -> version, hosts, status,
home). A compare-and-swap marks the routes dirty; a writer thread writes the whole file (to a
temporary file, then renamed over it), merging every change made meanwhile into one write. So a
renewal writes nothing, and no disk write runs on the front's runtime. Stopping the coordinator
(`coordinator_stop`, sent by `Coordinator.stop()`, and the front's own shutdown) closes the
registry, so the last changes reach the disk. A `registry.db` left by an older version is not read.

A power cut can lose the newest writes. Leases repair them: hosts renew what they hold, and the
rest expires. On restart the routes load into memory and every listed host gets one lease of grace
to renew.

`Registry::transaction` is all or nothing in memory (an undo log restores the routes and leases it
changed when it fails) and is persisted as one write; `coord_assign` puts every route in one.

Measured on the Python registry before phase 3a with `bench/lease_load.py` (removed with it): one
Apple arm64 Mac, Python 3.12.15, under the shared bench lock; 12,032 experts on 24 hosts, registry
on disk. Results are in `bench/results/lease-load-before.json` and `lease-load-after.json`.

| Operation | Before | After |
|---|---|---|
| Full renewal round | 46-106 ms | 2.4-4.8 ms |
| Digest renewal round | | 0.012 ms |
| Idle `prune_expired` | 30.2-30.7 ms | 0.02 ms |
| Prune with one host lapsed | 30-39 ms | 1.0-2.9 ms |
| `all()` | 55-57 ms | 4.2-4.6 ms |

### Assignment

`Coordinator.assign` (`brahma/coordinator.py`) works like this on a blank slate:

1. The coordinator writes every route of the fresh assignment in one transaction: one commit
   instead of one fsync per expert (768 for Granite).
2. It hands peers their experts.
3. It loads its own.

A host that fails or leaves the view mid-assign is logged and recorded as an `ASSIGN_HOST_FAILED`
event (host, number of experts) in the coordinator's events. A host that is gone becomes suspect
(§4), and its experts are re-homed once the hold ends. A host that is alive but did not take them
leaves them out of its next full list. `prune_unclaimed` then takes it off those routes after one
lease, and they are re-homed.

This fixed meshes of 3 or more nodes that never formed on EC2. The per-expert fsyncs ran over 2 s
on the event loop (EBS), peers expired the coordinator after 1.5 s without beacons, the view shrank
and the coordinator crashed. After the fix, meshes of 4 to 24 nodes formed in 4.0 s in the scale
sweep, and 2 to 24 nodes in 4.0-4.1 s in the multi-entry runs (prototype.md).

### Several models on one node and one mesh

A node serves its primary model (`--model-dir`) and any number of extra models (`--extra-model
DIR`, repeatable; `extra_models` in config.json). Each model gets its own token engine
(`hfengine.HFEngine`: dense weights, tokenizer, prefix cache, decode batcher). All of them share
the node's one expert cache and RAM budget. `lru.LRUExpertCache.weigh` counts each expert in the
primary model's expert size, so an extra model's bigger experts take more of the budget
(`brahma/multimodel.py`).

#### Expert ids

Expert ids carry their model. The primary model keeps bare ids (`L3.E7`), exactly as before, so a
one-model mesh sends the same bytes and stores the same files. An extra model's experts are
`<model slug>:L3.E7`, for example `qwen1-5-moe-a2-7b-chat:L3.E7`.

- The slug is `model_graph.slug` of the model's name: lower case, digits and dashes, at most 64
  characters.
- `lru.check_expert_id` accepts both forms and nothing else.
- An extra model's files live in `experts/<slug>/`.

Routes, leases, placement and per-expert telemetry are keyed by expert id, so they are per model
with no other change.

#### Advertising

A node that hosts several models lists their slugs, primary first, as `models` in its LAN beacon
and the leader's view. `members_of` (`native/dataplane/src/discovery.rs`) copies it only when present. Its signed federation
record's `models` lists every model's name. A one-model node lists none.

#### Which model a member runs

Bare ids (`L3.E7`) say nothing about the model, and two models use the same ones. So every node
states its primary model's identity as `model_id` in its beacon, view entry and federation record.

- `multimodel.model_identity` is 16 hex digits over the model's shape and the release digest
  (`verify.expert_digest`, sha256 over every byte) of every expert file. It is content, so every copy
  of a model gives the same identity wherever it lives, and checkpoints that differ in any byte of any
  expert differ. The dense weights are left out on purpose: an expert's answer depends only on its own
  weights and the row it is sent. A node keeps each file's digest in `model_digests.json` in its
  directory, keyed by the file's size, change time and inode, so a start reads only files that changed
  (the first start reads them all, up to 8 files at a time). A pull checks its bytes against the
  model directory's digest from the same cache, so it reads that file only if it changed. Router-only copies (`brahma models rebalance`)
  share their experts, and so their identity. A personal copy (`brahma models personalize`) has fewer
  experts, so an identity of its own. Unreadable expert files give a random identity, which
  matches no other node.
- A member with any other `model_id`, or none, is foreign (`ShardNode.foreign`). It stays a member of
  the mesh: membership, the graph store's rows and services are the same for it.
- Placement uses `ShardNode.expert_ring`, the ring of members that run this model. `ring` (every
  member) keeps placing the graph store's rows. `model_members` and `cannot_host` leave foreign
  members out of assignment, re-homing, replicas, clones, migrations and co-activation moves, and the
  lease keeper treats a foreign host as one that left: it is taken off routes, and what it alone
  held is re-homed after the hold.
- `host_experts`, `pull_expert`, `drop_expert`, `release_expert` and `invalidate_routes` carry
  `model_id`, and `FetchExpert` carries it as `x-brahma-model` metadata. A node refuses any but its own.
- Calls: routes keep only hosts of this model (`RoutingClient.usable_of`), and a host answers
  `NOT_HOSTED` to a caller of another model, and to a row whose width is not its expert's. (A
  2048-wide row passes as two 1024-wide rows, and the answer has the shape the caller expects.)
  brahma-expertd checks the width too.
- A node follows only coordinators of its own model. With several in a mesh, each places its own
  model's experts. A member with no coordinator of its model hosts all of its own experts.
- Chats are placed only on members of the same model.
- A fetched expert replaces a local file only after its bytes pass: an id and a shape (hidden, ffn) of
  this model, and, where the model directory has that expert, the same digest. A refused one leaves
  the local file, its copy in RAM and its route as they were.
- A node repairs its expert directory at every start (`ShardNode._repair_expert_files`). Files of another
  size are removed and rebuilt from the model directory, and so is a file that is not a link to the
  model's own and whose digest is not its digest (`experts.digests` keeps checked copies by stat).
  A same-size file whose expert the model directory lacks is kept, unless a signed release checks it.

#### Placement and hosting

The coordinator places every model it hosts (`Coordinator.expert_ids`).

- A model's experts go only to members that list that model (`model_members`, `cannot_host`). A
  member that lists nothing, such as an older node, hosts the primary model only.
- An extra model's experts go to trusted members only, never to public ones. Release checks and
  spot checks cover the primary model's experts only, so an untrusted host's answers for an extra
  model could not be checked.
- Extra models are placed by capacity-weighted consistent hash over those members. The primary
  model keeps the active policy.
- `move` refuses a target that does not host the model, and `privacy_exclude` (replicas, clones,
  migrations) leaves such nodes out.
- With one model, every member that runs it is eligible.

`host_experts` and `pull_expert` refuse an expert of a model the node did not load. A node that
checks signed releases (`--release-key`, or a `release.json` next to the primary model) refuses to
load extra models and logs why.

#### Requests

`/api/chat` and the `run_session` op take `model` (a name, slug or directory basename). With no
`model`, the node's primary model answers, or the orchestrator's pick when the node hosts several.
A model the node does not host is a 400 error. `done` carries `model` and `model_reason`.

Chat placement (brahma-expertd, `native/dataplane/src/chatplace.rs`) sends an extra model's chat only to a member whose `chat_load`
lists that model. An older member would ignore the `model` key and answer with its own model.

#### What stays primary-only

- Routing statistics and co-activation placement.

#### Telemetry and protocol

Telemetry adds `performance.models` (each model's tokens, active chats, hosted experts, prefix
cache and read-ahead), `performance.orchestrator` and `performance.expert_cache_units`. These
appear only with several models.

Protocol 3.2 adds the namespaced ids and the `models` member key.

#### Load fallback

Each model on a node admits at most `--max-sessions` chats at once, and more wait their turn
(`HFEngine.generate`). On a node that serves several models, a chat that is still waiting for
its model's slot after `--fallback-wait-ms` (2000 by default) runs on a smaller model the node
serves, if that model has a free slot (`brahma/loadfallback.py`).

- A smaller model is one with fewer active parameters per token (`loadfallback.active_params`): every
  tensor in the model's `dense.safetensors` header except the embedding table, plus `top_k`
  routed experts in each MoE layer. A tied LM head counts once. Only the header is read, once
  per model.
- `--fallback-model NAME` names the model to fall back to (a name, slug or
  directory basename). By default it is the smallest model the node serves. If the target has
  no free slot, the chat keeps its place in the queue of the model it asked for and runs there.
  It does not try a model of a size in between.
- A chat never falls back to a model that is larger than or the same size as the one asked for, for
  knowledge passes (`knowledge=False`), when the request sets `"fallback": false`, or from a
  chat that is already a fallback. Routing calibration (`routing_calibrate`) always stays on
  the primary model.
- The waiting chat holds its place in its own model's queue until it switches.
  If its own slot frees at the moment it switches, it keeps its own model. A chat that is
  stopped while it waits gives back any slot it was just given.
- `--load-fallback off` (config.json `load_fallback`) turns it off. A node with one
  model admits chats exactly as before.
- The chat sees a `fallback` event (`asked`, `model`, `waited_ms`) when the chat
  switches. The reply's `model` is the model that answered, and `fallback` holds the same three
  keys. `/api/chat` passes them on in `done`, and the chat page shows them in the reply's stats
  line. `/api/chat`, `run_session` and placed chats (`chatplace.REMOTE_KEYS`) take
  `"fallback": false`.
- Telemetry: `performance.admission`, with several models only: `fallbacks` (chats that left
  each model for a smaller one), `fallback_answers` (chats each model answered for another),
  `kept_waiting` (chats whose target was full), and `load_fallback` (`on`, `wait_ms`, `model`).
- **Tests:** `tests/test_loadfallback.py`, including a node serving two tiny models whose bigger
  model's only slot is taken by a running chat: a chat for it returns exactly the smaller
  model's own greedy text. Not measured on real models.

#### Orchestrator v1

`brahma/orchestrator.py` picks a model for each chat that names none, from its text and the names
and types of its attachments. It runs on the read-ahead draft. `POST /api/read_ahead` asks it
first. The picked model's engine then prefills the draft into that model's own prefix cache and
warms that model's predicted experts (`tokenroutes.warm`, when `--token-routes` is on). At Send it
picks again on the final text, and a pick that agrees finds its cache warm.

The rules run in this order:

1. A chat that names a model gets it.
2. With one model, or with `--orchestrator off`, the primary model answers.
3. A later turn of a conversation keeps the model of its first turn ("same conversation"), keyed
   by account and first message.
4. A chat with images attached goes to a model tagged `vision`. With no such model, the primary
   model reads a description written by the photo model ([attachments.md](attachments.md)).
5. The prompt's kind comes from transparent rules first. A code fence, source-code lines or a
   stack trace mean code. LaTeX, math words, arithmetic or an equation mean math. A code fence, a
   stack trace or LaTeX counts anywhere in the message. The other rules, and the classifier, read
   only the question: the end of the message after any pasted notes or attachment blocks
   (`question_of`, the last 600 characters at most). If no rule fires, a multinomial naive Bayes
   classifier decides. It is trained on built-in examples when the module loads and takes well
   under a millisecond per pick. A non-chat answer below 0.6 probability counts as chat.
6. Code and math go to a model tagged for them (by its name, or `capabilities` in its
   `manifest.json`), else to the largest model. Chat goes to the primary model.

Generate models (image, video, audio) are selectable through `Orchestrator.route`. They are
entries of kind `generate`, as `GET /api/generate` lists them ([generation.md](generation.md)). Each
entry has a `modality` (image, video, audio) and a `task` (image, video, music, speech). An entry
without `kind` is a text model.

- A prompt whose question asks to make a picture, a clip, music or speech (`generate_task`) gets an
  installed and available entry of that modality and task: the task's default first
  (`default_for_task`), then the smallest by `weights_gb`.
- The pick's `target` carries the entry's `kind`, `modality`, `task`, `backend`, `op`, `api`,
  `local_only` and `service`, so the caller knows how to run it. The router never runs a generator
  itself. Running one, and keeping generation prompts on this node or trusted members only, is the
  generation service's job.
- `pick` serves the chat path (`/api/chat` and read-ahead) and only ever returns text models.
- An entry its registry marks unavailable is never offered: the text model answers, and the reason
  quotes the entry's `why_not`. That covers a GPU-only runtime on a CPU host.

Nothing here needs a GPU. Every model's experts and dense layers run on the same CPU kernels as a
single model's, and a GPU is an optional accelerator (`--gpu`). The tests run on CPU-only
Linux in CI.

Every pick is logged with its phase, model, kind, reason, confidence and time, but no prompt text.
A wrong pick costs speed only: each model computes its own reply, and the request's privacy holds
whichever model answers.

## 4. Plasticity

The front's coordinator (`native/dataplane/src/coordinator/plasticity.rs`) watches traffic and adapts, from the telemetry the node pushes each tick (`coord_telemetry`):

| Behaviour | What happens |
|---|---|
| Migration | Experts move toward the network zone whose tokens call them |
| Sprouting | Hot experts are cloned onto idle nodes, then pruned when they cool down. A clone also gives hedged expert calls a second copy to race (§5) |
| Hibernation | Idle nodes flush RAM to disk |
| Co-activation | Experts that a token's router picks together are moved onto as few nodes as the plan's bounds allow, inside groups reached with the same wire encoding. Under board placement, layers move between zones as their links change (§3, "Co-activation placement" and "Links that change") |
| Rehoming | A host whose lease lapses, or that leaves the view, goes live -> suspect -> dead, and its experts are re-homed (below) |

A co-activation plan that queues moves (or is accepted) records a `GRAPH_PLAN` event (`moves`,
`zone_moves`, `improvement`, `tokens`). It records a `GRAPH_DONE` event (`homes`) when its moves
are done. The moves have change type `COACTIVATION`, which is also the counter of moves made.

### Rehoming

`LeaseKeeper` in the coordinator's front (`native/dataplane/src/leases.rs`, driven by
`coordinator.rs`). A host goes live -> suspect -> dead instead of being pruned the moment a lease
lapses. The front decides when an expert has lost its last live copy and lists it in the `rehome`
of its next `front_routes` push; the coordinator's Python picks its new home (placement stays
there) and asks the front to move it.

| State | When | What happens |
|---|---|---|
| Live | Its own renewals keep its lease, and it is in the membership view | Its routes are live through it |
| Suspect | Either of those lapses. Event `HOST_SUSPECT`: host, why, off_routes, held, hold_s | It leaves at once every route that keeps another live copy (change type `SUSPECT`), so token nodes stop waiting on it. Routes where it is the only copy stay routable under a coordinator hold for `--lease-hold` seconds (default 15, `NodeConfig.lease_hold_s`) |
| Recovered | A suspect host renews again and is back in the view. Event `HOST_RECOVERED`: host, why, restored, suspect_s | It is put back (`RECOVER`) on the routes its latest full list still claims. It waits up to one lease for a list newer than the suspicion. Nothing moves and no weights are copied |
| Dead | The hold ends, or death is confirmed | It leaves its remaining routes (`PRUNE`, event `LEASE_EXPIRED`: host, why, experts, rehome, suspect_s; one event per host, not one per expert). Routes left with no live copy are re-homed, 8 at a time (`REHOME_CONCURRENCY`) |

The coordinator pings suspect LAN hosts (`PROBE_TIMEOUT` 1 s, at most once a second per host).
The front dials them itself (`coordinator/nodelink.rs`), on the route the node gives (`front_route`). A
refused connection, or another node id at the address, confirms death. A timeout says nothing,
since the host may only be stalled.

With `--expert-replicas` above 1, `top_up_replicas` then copies what the dead host held from a
live copy. It skips experts whose suspect copy may still come back.

`LeaseKeeper.step()` is pure bookkeeping with no I/O, O(hosts + changed routes). It runs every
0.5 s (`LEASE_BEAT_S`) on its own task in the front, apart from the Python control loop. The lease
pass queues route changes and never awaits the network.

Stall credit. A step that comes more than 1.5 s after the previous one (`LEASE_BEAT_S` + `STALL_S`
1 s) means the coordinator's own loop stalled and read no renewals. So every lease and hold live
when the stall began gets the stall (the gap less one beat) back, and so do the suspicion timers.
The step reports it as `LEASE_STALL`. The coordinator logs it (`coordinator loop stalled N s;
leases credited for it`) and adds it to `counters.lease_stall_s` instead of recording an event.
`route_get` and `routes_all` credit a pending stall before they answer, so a stall-lapsed lease
never answers "no live host".

What the coordinator exposes:

- `/api/state` has `leases`: `{suspect: {host: seconds}, hold_s}`.
- Counters added: `invalidation_batches`, `lease_stall_s`, `probe_dead`.

How rebalancing fits in:

- `_rebalance` no longer prunes departed hosts itself. It sends the front the new view with them
  as departed (`coord_view`), which runs the lease pass, and skips held routes.
- `Coordinator.on_view` runs one rebalance at a time. Views that change while one runs are folded
  into one follow-up, from the ring the first of them left to the latest.
- Fire-and-forget work (cluster changes, placement changes, drains, re-homes, top-ups, probes,
  invalidation flushes) goes through `aiotasks.spawn` (`brahma/aiotasks.py`). It holds each task
  until it finishes and logs `background task NAME failed` with the traceback.

Measured on the Python lease keeper before phase 3a with `bench/lease_load.py` (§3, removed with
it; fake RPCs that sleep 2 or 50 ms), when one of 24 hosts dies:

| Measure | Before | After |
|---|---|---|
| Control-loop tick | 1,364-51,160 ms | 4.5-8.2 ms |
| Longest event-loop stall | 46-60 ms | 3.6-7.0 ms |
| Time until every node has every invalidation | 1.39-51.2 s | 30-88 ms |

Not measured on a real mesh yet.

### Route invalidations

`Coordinator::notify` (`coordinator.rs`). Route changes queue per expert, and a newer version replaces an older one
still queued. Every 20 ms (`INVALIDATION_BATCH_S`) the queue goes to each member as one
`invalidate_routes` Control op call per node, in chunks of 2,048 routes (`INVALIDATION_CHUNK`;
2 s timeout, 3 tries).

On the node, `op_invalidate_routes` takes `[[expert_id, version, hosts, change], ...]`, at most
32,768 per call (`MAX_INVALIDATIONS`). It skips malformed entries and returns `{applied, skipped}`.

In `bench/lease_load.py` (the Python version) one dead host's invalidations took 23 RPCs instead of 11,546 (1 copy per
expert) or 23,092 (2 copies).

### Renewals and telemetry

`ShardNode._heartbeat` in `brahma/node.py`, `_report` in `brahma/node.py`, `native/dataplane/src/telemetry.rs`.

| What | How often | Notes |
|---|---|---|
| Lease renewal | Every `lease_ttl_s`/3 (2 s by default), counted from each send | The renewal deadline is a whole lease (6 s). A failed renewal is retried within 0.5 s |
| Telemetry | Every 4 s (`NodeConfig.telemetry_interval_s`, no CLI flag) | Sent by a separate coordinator op, `node_report` |

A renewal carries a digest. The full sorted list goes when the hosted set changes, the reply says
`resend`, or the last renewal failed. `op_renew` keeps a returning suspect host's suspended routes
off its drop list.

### Membership

When a node misses three beacons and no peer still hears it, its LAN peers mark it suspect. It
leaves the view only after `--beacon-suspect` more seconds with no word of it (§5).

One exception covers a node whose own event loop stalled longer than the miss window (beacon
interval x miss limit, 1.5 s by default) between expiry passes. It was not reading beacons either,
so it gives its LAN peers a fresh window instead of expiring them all (log: `discovery loop
stalled N s; not expiring LAN peers for it`). Federated peers keep their absolute lease, which
still lapses, and other nodes still expire a node that went silent.

### Mesh profile

A mesh often starts as one machine and grows, and its owner keeps talking to the first machine.
Each node therefore picks some settings from the mesh it is in now (native/dataplane/src/meshprofile.rs,
applied by `ShardNode._mesh_profile_update`),
from its own view of the members: who is there, the round trip measured to each federated peer,
and each member's `--zone`. Only members that run this node's model count: a member on another
model (a mixed-model LAN mesh) shares no experts and makes the mesh neither LAN nor far for this
node (`ShardNode.foreign`: the model identity). Only options left on auto follow it.

| Mesh, as this node sees it | `--expert-replicas 0` | `--replica-zones auto` |
|---|---|---|
| Alone | 1 | same |
| LAN members | 1 | same |
| Some member far: a federated peer past `--zone-rtt-ms` (or not measured), or a LAN member with another `--zone` | one copy per zone that can hold copies (this node's and LAN members' zones, at most 8); only when a LAN member is far (another `--zone`); 1 when the only far members are federated, which never hold copies, whatever boards the LAN spans | spread, under the same condition and `--wire-policy auto` or `fp32` only |

Before the Rust token loop, the profile also set `--prompt-stagger` (256-token prompt chunks on a
mesh) and `--prompt-reader` (a LAN member reading this node's long prompts). The token loop
schedules prompt chunks itself ([`--prompt-chunk-ms`](#--prompt-chunk-ms)), so both flags are gone.

- Neither changes a reply. Under `--wire-policy auto` every LAN link is FP32, and a copy goes only
  to a LAN host with room for full-precision kernels.
- A change is applied once the mesh has called for it for 10 s. Each change applied in the last
  10 minutes doubles that hold, up to 160 s, so a member that joins and leaves every few seconds
  does not retune the node each time. A far peer is near again only under 0.8 x `--zone-rtt-ms`.
  A LAN machine joining or leaving while the profile stays the same changes nothing and uses up
  none of that backoff.
- Experts are not placed here. Joins and departures move experts as before (§4, rehoming); a
  profile that wants more copies starts the coordinator's replica top-up. Each move copies the
  expert first, switches routes, and then drains the old copy once its in-flight calls are done,
  so a chat in flight keeps its experts.
- When the far members leave, the extra copies stay at first, so a far member that comes back
  soon finds them. Once the profile has been LAN for 30 minutes, the coordinator retires them one
  per 2 s tick through the clone cool-down's path (`coord_retire_surplus`,
  `native/dataplane/src/coordinator/plasticity.rs`): routes switch first, then the copy drains after its in-flight calls.
  A copy on a host that holds more experts than its advertised room (its RAM budget is short) goes
  at once, still one per tick. A retire never takes an expert's anchor copy, a copy the clone
  cool-down owns, an expert that is moving, a hot expert's wanted copies, or (under
  `--replica-zones spread`) a zone's last copy. Only while the profile sets `--expert-replicas`.
- A node that joins before then still gets its share: the rebalance moves one of an expert's
  several copies to it whatever `--expert-replicas` is now (`Coordinator._replica_rebalance_src`).
- Prompt chunking (`--prompt-chunk-ms`) is not part of the profile.
- State is under `performance.mesh_profile` in node telemetry.

Measured on one Apple M4 Max with Granite 3.1 1B, node processes on loopback
(`sim/mesh_profile_check.py`; two 1,200-token prompts and two short chats at once, greedy):

| Stage | Profile on node 1 | Experts per host | Long prompts read by a peer | Replies the same as alone |
|---|---|---|---|---|
| Node 1 alone | alone | 768 | 0 | reference |
| Node 2 joins | lan, after 10 s | 380 / 388 | 1 of 2 | 4 of 4 |
| Node 3 joins with another `--zone` | far, after 20 s; 2 copies, spread | 355 / 413 / 768 (2.0 copies per expert) | 1 of 2 | 4 of 4 |

On one machine the peers share its cores, so these runs show the switching and the identical
replies, not speed. A single node's cold start (process start to first token, one short chat) was
3.6 s before the profile (twice; a first run from a cold disk cache took 7.8 s) and 3.3 to 3.5 s
with it, within run-to-run spread: a node alone gets the settings it had before. Not measured on several machines.

### What the coordinator trusts

The loop reads what nodes report about themselves, so the coordinator cleans every renew's
telemetry first (`telemetry.rs` `clean`, on the coordinator's `node_report`):

- a known status (`ACTIVE`, `HIBERNATING`);
- finite numbers within bounds;
- strings cut to 200 characters, containers cut to 4096 items and nesting to depth 6;
- per-expert stats kept only for ids of the form `L<n>.E<n>`.

A node's call stats count only for experts the registry has on that node.

A migration whose source is not trusted, when the coordinator has no signed release to check
against, is built at the destination from its local model files. It is not copied from the
source, since an untrusted source would send both the bytes and their checksum.

## 5. The wire

Nodes talk gRPC (`proto/cluster_mesh.proto`). This section covers how tensors are encoded, how
nodes find each other and secure their links, how expert calls travel, and how peers outside the
LAN join.

### Encodings and wire policies

Tensors are packed bytes with an encoding: FP32, FP16, INT8, group-wise E4M3 FP8 or group-wise
INT4 (`brahma/quant.py`). An INT8 or INT4 group whose FP16 scale rounds to 0 (every value tiny) encodes
as zeros (q = 0, INT4 nibble 8). It decodes to 0 as before, and the bytes are defined, as the
golden vectors in `devices/fixtures/v1/` pin.

The wire policy (`quant.choose_encoding`; `--wire-policy` in §7) picks the encoding per link:

| Policy | Encoding |
|---|---|
| `auto` (default) | FP32 on LAN links, FP16 to internet peers |
| `hybrid` | FP16 on a board, INT8 between boards |
| `int4` | The only policy that sends INT4 |

### Discovery

Discovery (`native/dataplane/src/discovery.rs`, in the node's front, brahma-expertd) uses UDP
multicast beacons signed with HMAC-SHA256 under the mesh key, and the leader publishes membership
epochs. The node's Python side keeps no second copy of the protocol: `brahma/membership.py` pushes
the node's record, its unicast peers and its federated peers to the front (control op
`membership`), and the front pushes the view, peer table and refused peers back over the bridge
(Control `front_membership`, [brahma-expertd](#brahma-expertd)). Where the network has no multicast, the
same signed beacon goes by unicast to each `--beacon-peer` / `BRAHMA_BEACON_PEERS` address.
Addresses are resolved once at start, and the node's own address is dropped. Beacons use the
beacon UDP port (below).

- `--beacon-peer ADDR` is repeatable and exists only on `python -m brahma.node`.
- `BRAHMA_BEACON_PEERS` is comma- or space-separated.
- A name that does not resolve is logged and skipped.
- `brahma init` has no flag for it, `config.json` has no key for it, and the login-service units
  (launchd/systemd) do not set the variable. So a node run by the service cannot use it yet.
- A foreground `brahma run` inherits its shell's environment, so the variable reaches it there
  (read from the code, not tested).

### Port numbers

| Port | Default | Notes |
|---|---|---|
| Beacon (UDP) | 47100 for meshes set up with `brahma init`, else `BRAHMA_MCAST_PORT`, default 45007 | Multicast discovery; unchanged by the port fallback below |
| LAN mesh traffic (gRPC, TCP) | 47101 when the node is set up with `brahma init` | `--port` on `python -m brahma.node`. Moves to a free port when taken ([Ports](#ports)) |
| Federation (TLS) | 47102 | Never moves; `brahma init --federation-port` changes it |
| Mothership probes (BNP/1, TCP) | 47110 | §6 |
| Devices (WebSocket) | 47180 | Off until enabled ([Paired devices](#paired-devices-light-expert-hosts)) |
| Team listener | 8443 | §9 |
| Dashboard | 8077 under `brahma init`; `--dashboard-port`, default 8080, on `python -m brahma.node` | Moves to a free port when taken (§9) |

### LAN port fallback

When another program holds the configured LAN port (47101 under `brahma init`/`brahma run`,
`--port` on `python -m brahma.node`), the node's front, brahma-expertd (`bind_lan` in
`native/dataplane/src/expertd.rs`), binds a port the OS picks. It logs `LAN port N is in use by
another program: listening on M instead (peers learn it from this node's beacon)`, and
`ExpertServer.spawn` (`brahma/expertd.py`) sets `cfg.port` before the discovery beacon is built, so
peers dial the moved port from the beacon. If no port binds, the node exits with `could not open a
LAN port on HOST (asked for N, then any free port)`.

### Suspicion, leaving and views

`native/dataplane/src/discovery.rs` (brahma-expertd).

Silence. A LAN peer silent for `miss_limit` beacons (3 x 0.5 s = 1.5 s) stays in the view while
any peer this node still hears reports hearing it in its last window. Each beacon carries `heard`,
up to 512 peers (`MAX_HEARD`) with their ages. With no such word the peer becomes suspect (log
`peer N silent X s: suspect`) but stays in the view. It leaves after `--beacon-suspect` more
seconds with no word of it from anyone: default 2 x the beacon window, 3 s
(`NodeConfig.beacon_suspect_s`; log `peer N silent X s and nobody hears it: removed`). A suspect
peer that is heard again, directly or through another peer's `heard`, logs `peer N is back`.

Leaving. A node that stops sends a signed `leaving` beacon, and its LAN peers drop it at once
(`peer N left the mesh`), but only if the leave is newer than its latest beacon.

Replay protection. Every beacon signs `boot` (8 random bytes, hex), `seq` and `sent`.

- When both clocks are set (after 2024-01-01, `CLOCK_SET_AFTER`), a beacon whose `sent` is more than
  60 s from the receiver's clock is refused (`BEACON_WINDOW_S`). So LAN nodes' clocks must agree within 60 s.
- A beacon stamped before 2024, or received by a node whose clock is not set yet (a Raspberry Pi
  before NTP), is judged by the sequence rules alone.
- Per sender, `seq` must grow within a boot. An old boot is refused, and a new boot is accepted
  only if it is later or the sender had left.
- This state is kept for up to 4,096 senders (`MAX_SEQ_STATE`). A beacon without `boot` and `seq` is
  refused.
- Refused beacons count as replays and as rejected.

Views. The leader's beacon carries `epoch` and `view_digest` (16 hex digits of SHA-256 over the
view's canonical JSON). The full view rides in the beacon only up to 1,024 bytes of JSON
(`INLINE_VIEW_BYTES`). Beyond that a follower fetches it from the LAN leader over gRPC with the
Control op `view` (2 s timeout). It adopts the view only if its epoch, leader and digest match the
signed beacon (counters `view_fetches`, `view_fetch_failures`). Federated leaders' views still come
with the handshake. Epochs count per leader, and a leader that restarted or took over publishes
past every epoch its members hold.

Compatibility. The Brahma protocol stayed 3.0: the new beacon fields, Control ops and lease
protocol 2 (§4) are negotiated or additive. One compatibility gap is not covered by a protocol
bump. A node on an earlier build reads the view only from the beacon, so once a new leader's view
exceeds 1,024 bytes (a few members) an older follower stops receiving it. An older node beside a
new one is safe only while the new one is not the leader, or while the view is small.

`--beacon-suspect` and `--lease-hold` (§4) exist only on `python -m brahma.node`. Neither is in
`brahma init` or `config.json`.

### Peer-reported data

A node's telemetry is its own word.

- The coordinator's cleaning (`telemetry.rs` `clean`) drops `pid` from every report: nothing acts on
  a pid a peer reported.
- Over a federated session, `invalidate_routes` is accepted only from the coordinator this node
  follows (`FOLLOWED_COORDINATOR_OPS`). LAN callers, who hold the mesh key, are not restricted.
  Every call is size-capped.
- A federated member may call `renew` and `node_report` (both in `FEDERATED_COORDINATOR_OPS`) only
  for its own node id (`OWN_ID_OPS`).
- The telemetry a node sends a far coordinator by `node_report` is reduced
  (`peer_telemetry`: no pid, no audio device names, no network calibration report).

### LAN transport security

`brahma/meshtls.py`. The LAN gRPC port is mutual TLS keyed by the mesh key (config `mesh_key`,
`BRAHMA_CLUSTER_KEY`).

How the keys are made:

1. HKDF-SHA256 (salt `brahma-mesh-ca-v1`, info `p256-ca`, 48 bytes reduced to a scalar in [1,
   n-1]) turns the mesh key into a P-256 CA key, the same on every node.
2. At start each process makes a fresh P-256 key and a CA-signed certificate (SAN
   `identity.TLS_NAME`, server and client use). Both exist only in memory.
3. The port requires a client certificate from that CA (`require_client_auth=True`). `PeerPool`
   channels trust only that CA and present the node's certificate.

So a caller without the mesh key cannot finish the handshake and reaches no RPC. Traffic is TLS 1.3
(AES-GCM). No files are made or copied and nothing new is shared. The installed service (`brahma
run`) always sets `BRAHMA_CLUSTER_KEY`, so installed nodes get this with no switch.

The node logs `LAN port HOST:PORT: mutual TLS, mesh CA <fingerprint>`, a 16-hex SHA-256 of the CA
public key. Changing the mesh key (`brahma init --key NEW` on every node) changes the CA.

`rpc.lan_security()` reports which mode the port uses:

| Mode | When |
|---|---|
| `mesh-key` | The mesh key is set |
| `none` | No mesh key. The node refuses to open a plaintext LAN port on a non-loopback address unless `--insecure-lan` is passed (tests only). A plaintext port on loopback is allowed and logs a warning |

Limits:

- The port is still meant for your own network only. `--public` does not open it to the internet.
- Anyone holding the mesh key is a full member: they can sign beacons, join the ring and call the
  port. Work verification does not spot-check LAN hosts by default (own-mesh rate 0, below).
- A weak custom key (`brahma init --key`, `brahma join KEY`) can be guessed offline. The default is
  `secrets.token_urlsafe(24)` (192 bits).

Tools reach a node with `rpc.lan_channel(address, mesh_key)`.

Measured cost on loopback:

| Measure | Result |
|---|---|
| Small RPC round trip | 306 vs 309 us (unchanged) |
| 1 MB payload | +0.5 ms |
| First call on a new channel | About 1.8 ms for the TLS handshake |
| Granite 3.1 1B-A400M, 2 node processes on one machine, one chat | 19.4-19.7 vs 19.1-20.1 tokens/s, no difference outside noise |
| Same, 4 concurrent | About 27.8 vs 27.6-28.0 tokens/s |

Not measured across real machines. The EC2 mesh runs (`bench/aws/`, up to 24 nodes) ran with
mesh-key mTLS on; its overhead there was not measured separately.

On a machine whose own LAN address is a public internet address, `brahma init --lan` (without
`--public`) keeps the LAN port on 127.0.0.1 and prints why. With `--public` it refuses, as before.

### Keepalive

`brahma/rpc.py`. Clients send an HTTP/2 keepalive ping every 10 s (`grpc.keepalive_time_ms` in
`CHANNEL_OPTIONS`).

gRPC's default server policy counts pings closer than five minutes apart on a connection with no
data as abuse, and closes it with GOAWAY `too_many_pings`. That ended a Device Farm chat call in
`UNAVAILABLE` while a slow reply kept the call silent.

The node's ports belong to its front, brahma-expertd (tonic over hyper), which has no ping-strike
policy: it takes the mesh's client pings at any rate, and sends its own every 10 s (20 s timeout).
The federation port's receive limit is `rpc.FEDERATION_MAX_RECEIVE` (4 MiB + 64 KiB); a message
over it is refused `OUT_OF_RANGE`. The bridge to the node's Python side is a loopback gRPC server
on `CHANNEL_OPTIONS`.

`tests/test_components.py::test_node_front_does_not_goaway_its_own_keepalive_pings` holds a call
silent for 6 s through the front and its bridge under 1 s client pings.

### Ports

`brahma/ports.py`.

The problem. gRPC's Python server sets SO_REUSEPORT by default, so a second server once bound a
taken port without an error and the kernel split incoming calls between the two processes: two
meshes on one machine answered each other's calls. The node's ports are now bound by its front
(tokio's listener, no SO_REUSEPORT), so a taken port fails to bind and the node can see it.

The record. The ports a node actually holds go to `<data dir>/node_NN/ports.json` as `{pid, lan,
dashboard}`:

- written atomically (a temporary file, then `os.replace`), merged per process, and removed on a
  clean stop (`ports.clear`);
- a reader ignores a file whose pid is gone or is not a process whose command line contains
  `brahma` (`ps -o command=`; on Windows only the `os.kill(pid, 0)` check runs);
- `ports.get` falls back to the configured port.

A second copy. `run_node` checks the file before taking any port. If another live Brahma process
already runs the same node id with the same data directory, it exits with `node N is already
running (pid P) with data in DIR. Stop it first (brahma stop, or end that process); two copies of
one node would corrupt its store.`

Readers of the record:

- `brahma status` and `brahma open` (`cli.dash_port`) use the dashboard port the running node
  holds.
- `brahma run` no longer prints a fixed `:8077` chat URL. The dashboard prints the real one once it
  is up.

The federation port (47102 by default) never moves, because peers allowlist `host:port` and port
forwards dial that number. When it is taken, the front does not start and the node exits with `the
federation port N is in use by another program (...). Brahma does not move it, because peers dial
that exact port: stop the other program, or choose another with brahma init --federation-port and
tell your peers.`

The relay port, the devices port (47180), the team listener (8443) and the multicast discovery UDP
port are unchanged.

`tests/test_ports.py` covers the record and stale files, gRPC sharing a taken port without
`NO_REUSEPORT`, the LAN port fallback, the second-copy refusal, the dashboard fallback and its
record, and the CLI using the port the node took.

### Hedged expert calls

`native/dataplane/src/hedging.rs` (`brahma._native.Hedger`), one per engine. The Rust fan-out
(`DataPlane.dispatch_layer`) reads each host's deadline and the round's budget from it and books
every call into it, and into the node's `Router` (in flight, live latency), where the call is
made. `brahma/hedging.py` adds the Python path's layer (this node's own batch on the in-process
fast path, and every call under link emulation). A layer's experts go out as one batch per host.

The hedge deadline. Each host has a learned reply time: mean + 2 × jitter, smoothed as TCP does
(RFC 6298). Until a host's reply time has been learned there is no hedge deadline, unless the path
model is in use (`--latency-model`, §7). Then the router's `twin_prior` gives a predicted (ms,
jitter), and the deadline is max(2 ms, ms + 2 × jitter). The node pushes `NetTwin.predict` for
every member into the router (`ShardNode._sync_twin`). The host's own history replaces the
prediction at its first reply. This applies to federated peers too, whose
prediction is never below the handshake round trip.

The hedge. If a host's batch is still running past the deadline, its unanswered experts that have
another live copy (`Router::alternate` in native/dataplane/src/routing.rs) are re-sent to those copies,
grouped by host. The first answer per expert wins, and the remaining calls are cancelled once every
expert has an answer. Expert calls are pure, so a duplicate run is safe.

- On the host, a cancelled (lost) hedge's batch keeps computing in its worker thread. Its compute
  slots go back when that thread finishes, not when the call is cancelled (`ShardNode._in_thread`).
  Before, the slots were freed while the thread still ran.
- Hedges are capped at about 10% of batches plus a burst of 4.
- The hedge delay is never below 2 ms (`MIN_HEDGE_MS`).

The call deadline. Separate from the hedge delay, each `DispatchExpertBatch` call has a gRPC
deadline (`HFEngine.dispatch_timeout`): 10 (`DEADLINE_K`) times the host's p99 reply time
(`LinkState` mean + 4 × jitter), within [2 s, 20 s], plus 2 ms (`DEADLINE_ROW_S`) per row sent. A
host with no learned reply time (or any host with `--hedge off`, which keeps no reply times) gets
20 s plus the rows, with or without the path model.

The rows are added after the clamp. So a prompt pass sent whole, one batch of thousands of rows
per host per layer, gets time for its size instead of a decode step's 20 s.
Such a batch is also split into messages of at most 24 MB (`MAX_BATCH_BYTES`,
`HFEngine._wire_parts`), below the federation port's 32 MB limit. A 6,000-token Granite prompt made
105-200 MB batches, over the LAN port's 100 MB gRPC limit, and every retry failed at the transport
("experts unavailable after retries", 2026-11-20). A host whose batch is over 24 MB skips the Rust
fan-out, which sends each host one message.

The rows also count this node's other calls to that host still out (`HFEngine._ahead`): a new call waits behind them, so it gets their time too. They add at
most 20 s (`DEADLINE_MAX_S`) worth of rows, and none for a host whose last counted miss (below)
was in the last 5 s (`BENCH_S`): a hung host's calls pile up until they time out, and counting
them would stretch every new call's deadline past a minute. The Rust fan-out has one deadline for all of a layer's
hosts, so there only the rows that every one of them has ahead count: one busy host's backlog does
not stretch a hung host's wait.

Two misses, for the bench below, means two stalls (`HFEngine._bench`, its `started` argument). A
host's first miss counts. A later late call counts only if it was sent after the host's last
counted miss, and it benches the host only if it was also sent within 5 s of that miss. A call
that was already out when that miss came is the same stall and does not count. So a hung host is
benched however long its deadline and however its calls overlap, as long as this node sends it
another call within 5 s of its first miss. On a hedged layer of the Rust fan-out, when the first
host's call and the hedge's were only late, the expert keeps its route and both hosts keep their
brahma-expertd. Only when one of the two calls failed (not late) is the route dropped, and only the
host whose call failed is marked as having no working brahma-expertd.

A host that misses it (gRPC `DEADLINE_EXCEEDED`), cannot be reached or answers with a malformed
result goes into the layer's stalled set and is not asked again in that layer, except as below. Late
is not dead (27 November): the host keeps its routes and its brahma-expertd, and only a second miss
within 5 s (`BENCH_S`) skips it for the next layers and chats too (`HFEngine._bench`). A host that
cannot be reached, or that answers with a malformed result, is skipped by them at once: layers that
start on this node in the next 5 s, in any chat, start with it in their stalled set. Before, one
miss did both: it dropped the experts' routes, sent the host's later calls to its Python port, and
skipped it everywhere for 5 s. On AWS round 9 a busy host's single miss moved its work onto the
token nodes, and each node's misses fed the others'. A hung host now costs two deadlines per bench
instead of one. Its experts re-route to another live copy, or run on this node from the model files
when it held the only known copy. Such an expert goes through that host's wire encoding both ways
(`HFEngine._compute_here`, its `wire` argument): input and output are encoded and decoded as the
stalled host would have sent them. So the answer has the same bits, and greedy text does not depend
on which host was late. Its trace entry's `enc` shows that encoding. Before, it ran in plain FP32,
and the first hosts-objective run gave different text; reruns are identical.

The stalled set is cleared, and the host is asked again on a later attempt with the normal backoff,
in two cases:

- computing the expert on this node failed earlier in the layer (it is in `no_files`, see
  [Local rescue](#local-rescue)) and its only known copies are stalled;
- standing in for the stalled host fails (log `layer N: standing in for a stalled host failed:
  ...`). An expert that has then failed 2 rounds gets one local rescue attempt first.

So a host that only paused is used again when this node cannot compute the expert. This is covered
by `tests/test_expert_rescue.py` only and has not been rerun across machines.

Misses count as `deadline` in `performance.routing.reply_status` and unreachable hosts as
`unreachable`; other gRPC errors are `rpc_error`, or `too_large`
([Route lookups on a client](#route-lookups-on-a-client)). `performance.routing` also has
`deadline_misses` and `stall_fallbacks`. The deadline needed no Brahma protocol change.

Prompt calls per host (`HFEngine._host_gates`, 27 November). A prompt pass keeps at most 2
(`PROMPT_CALLS_PER_HOST`) expert calls outstanding to any one host. A round whose items to a host
have 16 rows or more (`quant.PREFILL_MIN_ROWS`) waits for a turn at that host, taking turns in host
order so two rounds never hold each other's; reply steps and this node's own batch never wait. So
the other chunks of a prompt pass wait on the token node, not in the host's queue. On AWS round 9, 8 c7g machines each reading a 4k and an 8k prompt, every chunk of a pass
went out at once: up to one per layer from each of 8 token nodes. The hosts' queues outgrew the
2.5 s deadlines a 256-row call gets on a fast LAN. Node 1 saw 505 misses, each benching a host for
5 s, so its experts ran on the token nodes instead, and the mesh read prompts 3.5 times slower than
without staggering, its hosts 85% idle. On a large mesh a wave's chunks are at different layers,
whose experts sit on different hosts, so the turn is rarely waited for. Waits are in
`performance.routing`: `gate_waits` (rounds that found a host's turns taken) and `gate_wait_s`.
Test: `tests/test_engine_hotpath.py::test_a_prompt_pass_keeps_few_calls_outstanding_to_a_host_and_decode_steps_never_wait`.

Switching it off. Hedging is on by default. Turn it off with `--hedge off` on `python -m
brahma.node` (`NodeConfig.hedge`). `~/.brahma/config.json` has no key for it and `brahma init` has
no flag for it.

Telemetry. Node telemetry reports `hedging`: `batches`, `hedges`, `hedge_wins`, `cancelled`,
`prior_deadlines` (deadline lookups that used a prediction, not hedges sent) and `reply_ms`
(learned reply time per host).

When it fires. Hedging only fires when an expert has a second copy: a sprouted clone (§4) or a
replica (`--expert-replicas`, §7). Placement gives each expert one host by default, so it never
fires on a one-node mesh.

Measured on one Mac with two node processes and Granite, with node 2 answering 10% of its batches
40 ms late (a test-harness delay, `sim/_slow_node.py`). Per token:

| Setup | p50 | p95 | p99 |
|---|---|---|---|
| One copy per expert | 139 ms | 265 ms | 322-324 ms |
| Two copies with hedging | 48 ms | 63-69 ms | 69-90 ms |
| Two copies without hedging | 136 ms | 260-265 ms | 269-270 ms |

Not measured across real machines (the EC2 runs had one copy per expert and 0 hedges).

### Local rescue

Real models, no setting. In `HFEngine`'s layer loop, an expert with no live host (`LookupError`,
for example its host's lease lapsed while the host was busy) is computed on the token node at once
through `_compute_here`. An expert that came back unanswered for `LOCAL_AFTER_FAILURES` (2) rounds
is computed there too, instead of being asked the same way for all 10 attempts. Failed route
lookups count toward those rounds.

OVERLOADED answers do not count. Rounds refused only for load back off for up to
`OVERLOAD_PATIENCE_S` (30 s), and an expert refused only for load is not rescued. Past 30 s, a layer
still refused for load uses its remaining attempts (10 in all) with the normal backoff (0.02 s
doubling, at most 0.8 s), and fails if those are refused too.

If that rescue fails (for example the token node has no model file for an expert), it logs
`layer N: computing K expert(s) here failed: ...` and does not try those experts here again in this
layer (the `no_files` set). A round's rescues run as one batch, so one failure puts all of them in
the set. Their failed-round counts are reset and they are routed again, with the normal backoff, for
the remaining attempts. A lease that returns, or a host that recovers, during them is used. The
layer ends with `experts [...] unavailable after retries` only if no host answers in them.

The backoff is skipped only before the round that will compute every missing expert here: all of
them have failed `LOCAL_AFTER_FAILURES` rounds and none is in `no_files`. An expert in `no_files` is
also kept out of the other local paths (its only copies stalled, only refused hosts have it, or under
`--decode-wan never` every copy is across a WAN link): it waits for a host.

`tests/test_expert_rescue.py` covers the no-host, two-round and no-files cases, a lease that
returns, a failing expert that goes back to the mesh, a paused host that is asked again, and load
refusals past the patience still backing off.
`performance.routing.local_rescues` counts rescued experts, and their rows also count in the
response's `privacy.local_fallback_rows`.

### Shared decode rows (removed)

Until protocol 5.0 a batched decode step could send a row that several items of one batch share
once (`ExpertWork.row`, `ExpertBatch.rows`), to Python ports only. brahma-expertd never read them,
so once every host's calls went to brahma-expertd the fields were dead weight. They are reserved in
`proto/cluster_mesh.proto` (field numbers 4 and 5).

### Coalesced frames

Code: `brahma/quant.py` `make_frame`, `split_frame`; `HFEngine._encode`; `native/dataplane`.
`--expert-frames`, off by default.

Every node reads frames. With the flag on, a sender sorts a host's
items for a layer by expert and sends them as one tensor, `ExpertBatch.frame`
`[total_rows, hidden]`, with each item's row count in `ExpertWork.frame_rows`. The frame's bytes
are each item's own encoded bytes, one after another. So grouped encodings keep each item's scales,
and every output is bit-identical to per-item tensors.

- Frames are not used for a single item.
- The receiver still runs each expert's kernel on its own rows, which is what keeps the bits.

It is off because it did not pay where measured
(results): about 0.001% fewer bytes on a
1,000-token Granite prompt, and 0.11 to 0.14 s later to first token on a 1,250-token one. Not
measured on a real network.

### Prefill compression

Code: `quant.prefill_encoding`, `HFEngine._wire_enc`. `--prefill-compress`, off by default because
it changes outputs.

On, a long prompt's rows use FP16 for the first and last two layers and INT8 or FP8 for the middle
layers, on LAN links between boards where neither end is the server board, or on every LAN link
with `--prefill-compress-links lan`. Never on this node's own rows: a loopback hop to its own
brahma-expertd has no link to save. A long prompt's rows are an item of at least 16 rows, so never
a decode step.

- It never widens the link's encoding.
- It never applies under `--wire-policy fp32` or `--precision-mode full`, and never to federated
  peers.

A low-rank (SVD) projection was measured and left out: reaching INT8's error took a median 2.10
times INT8's bytes.

### Expert batches sized by link

`brahma/hfengine.py`, `native/dataplane/src/client.rs`, `brahma/quant.py`.

One `ExpertBatch` carries at most a link-sized amount of FP32 rows:

| Link | Limit | Constant |
|---|---|---|
| A LAN member's port (its brahma-expertd front) | 90 MiB | `HFEngine.WIRE_BATCH_BYTES` |
| A peer reached over its federation port (`ShardNode.federated_link`: the member's `host:port` is in `PeerPool.pins`) | 3 MiB | `FEDERATION_BATCH_BYTES` |

The front's LAN limit is 100 MiB, as `rpc.CHANNEL_OPTIONS`; items it does not host cross the
bridge to the node's Python side in one sub-batch under the same limit. `_link_bytes` picks
the size and passes it to the Rust client as each host's `max_bytes`.

A bigger share goes as several unary calls, one after another under the layer's deadline. The Rust
client (`plan`, `call_share`) cuts an item's rows at whole encoding groups (`quant.row_step`) and
joins the replies (`join_parts`, `server::concat_rows`), so the outputs are the bits one message
gives. The Python client, which only an emulated node uses, packs whole items and cuts an item over
the budget by rows (`_wire_parts`), which can change last bits.

Until protocol 5.0 a share over 16 MiB went as one `DispatchExpertStream` call of parts
(`proto/expert_stream.proto`). The Rust client's several messages replaced it, and the service is
gone from the node and brahma-expertd.

Telemetry: `performance.routing.split_batches` and `split_parts` count batches over the link's
message size sent as several messages, and those messages (Python client).

Covered by `tests/test_performance.py` and `native/dataplane/tests/mesh.rs`
(`a_share_over_the_link_size_goes_as_several_messages_with_the_same_answers`). The streamed
layout was measured on 8 AWS machines on 18 November
(performance.md).

### Rust data plane: round 5

Measured on AWS in round 5 (results, Granite 3.1 1B-A400M, c7g
hosts in one region), with every node an entry:

| Layout | 8 nodes | 24 nodes |
|---|---|---|
| brahma-expertd with the Rust fan-out (`--expert-server native`, fan-out on), aggregate tokens/s against Python | 2.8x | 3.7x |
| brahma-expertd alone | 2.4x | 3.2x |

On a single node both were slower than Python (4-34% fewer tokens/s). Those runs set each layout
explicitly. Round 6 measured the `auto` default (below).

### Data plane defaults

`brahma/config.py`, `brahma/node.py`, `brahma/hfengine.py`. Every node that is not emulated runs
the Rust data plane: brahma-expertd serves its experts and `brahma._native.DataPlane` sends its
calls. `--expert-server auto|native` (default `auto`) only says whether the node's own experts go
through its child too. `--expert-quic` stays `off`. The `python` choice and `--native-dispatch`
were removed in protocol 5.0; an emulated node keeps the Python client, which the simulator and
many tests run on.

The node's gRPC front. Every node runs one brahma-expertd child (`ExpertServer` in
`brahma/expertd.py`; the name stays brahma-expertd while the node runtime moves to Rust). It is
started in `run_node` before the node object and owns the node's gRPC ports: the LAN port (mesh-CA
mutual TLS, or plaintext on loopback or with `--insecure-lan`) and the federation port (the
identity-bound certificate, `FederationGate`). It serves the expert data plane itself
(`DispatchExpertBatch` items it hosts, `FetchExpert` of a hosted expert, Control `expertd_status`)
and enforces the trust gate: the LAN port's TLS, the federation port's sessions, open ops, budgets
and trusted-only methods, and which methods and ops a `brahma-via` call may carry (gateway). Every
other call (other Control ops, `VertexBlock`, the store RPCs, the prompt K/V stream, items it does
not host) goes to the node's Python side over the bridge: one loopback gRPC port (`127.0.0.1:0`)
whose every call must carry HMAC-SHA256(control secret, `brahma-expertd bridge v1`)
(`expertd.BridgeGate`), plus the caller's address (`brahma-peer`) and the listener
(`brahma-listener`), headers the front strips from callers. The bridge is temporary: it shrinks as
each part of the node runtime moves to Rust and goes in phase 6. A node without the binary does not
start (`no brahma-expertd binary`). After `RESTART_LIMIT` crashes in `RESTART_WINDOW_S` the node
stops, since it has no ports without its front.

Membership is the front's (phase 2a): LAN discovery (`discovery.rs`) and the automatic LAN mesh
(`lanmesh.rs`), joined in `membership.rs`. The node sends op `membership` over the control channel
(its record, unicast beacon peers, federated peers and LAN mesh settings; the first one starts
both, later ones update them) and reads `members` and `lan_status`; `lan_decide`, `lan_search`, `lan_link` and `lan_hide` carry the owner's
choices. The front calls
the node with `Bridge::own` (listener `expertd`, ops prefixed `front_`): `front_membership` (the
view, peer table, refused peers and suspects, sent whenever they change), `front_link_token`
and `front_pair` (link a new device once both owners approved)
and `front_adopt_key` (save a LAN join's mesh key on a node without Mybrahma). Its ports refuse `front_*` ops from callers, and the node accepts them only with
that listener. Control `view` (a follower fetching a big view by digest) is answered by the front
itself.

Federation is the front's too (phase 2b): the signed records and the hello handshake
(`federation.rs`), the public pool (`publicnet.rs`) and the relays (`relay.rs`). The `federation`
block of op `membership` carries the node key's path, the allowlist, trusted keys, the record
fields and the extra open ops; the front issues the sessions, gates the federation port on them,
stamps `brahma-session-key` on the calls it bridges, and asks the node `front_admit` for each
verified peer. The node's `PeerPool` stays in Python (the token loop, coordinator, gateway and
seeding dial peers from there) and takes its pins and sessions from the `federation` part of
`front_membership` (`membership.FederationFront.apply`).

The child hosts the node's experts natively only when `expertd.native_ok` allows it; otherwise
every expert item crosses the bridge and computes in Python. `controlclient.find_binary` finds the
binary. The search is
`BRAHMA_EXPERTD` when set, and nothing else then; otherwise the interpreter's own folder (the
virtualenv's `bin`, or `Scripts` on Windows, where the installers copy it), then
`native/target/release`, then `native/target/debug`, then `PATH` (`brahma-expertd.exe` on Windows).

The control channel (`native/dataplane/src/control.rs`, `Control` in `brahma/expertd.py`) is the
same on every platform: JSON lines over loopback TCP. The child binds `127.0.0.1:0` (it refuses a
non-loopback address) and reports the port in its ready line (`"control"`). Each start the node
draws a 32-byte secret and writes it, hex, as the first line of the child's stdin, never in argv,
which other local users can read. Every connection must then pass a challenge before any request
is read: the child sends 32 random bytes, the client answers HMAC-SHA256(secret, label ||
challenge), and the child compares in constant time, replies `{"ok": true}` or closes. The secret
never crosses the socket, so a replayed or relayed answer is useless on another connection. A
client has 5 s to answer, and at most 16 unauthenticated connections are open at once. On Windows
the port is bound with `SO_EXCLUSIVEADDRUSE`, so no other process can bind it too. So no local
process but the node can change the hosted set or the federated session-token hashes this channel
carries. Before 2026-12-06 the channel was a Unix socket of mode 0600 (peer uid checked), which
Windows lacks, so Windows nodes served their experts in Python.

The node keeps the child's stdin open. When the node's end closes, however the node ended (a
crash, SIGKILL, `TerminateProcess`), the child reads EOF and exits; this replaced a `getppid` poll
that worked on Unix only. A failed start still exits with its own code: stdin is watched only
after the ready line.

| `--expert-server` | Behaviour |
|---|---|
| `auto` | The child serves other hosts' calls only. This node's own experts stay on the in-process fast path, because `HFEngine._fast_local` returns False only when the mode is `native` and the child is ready, or with `--local-fast-path off` |
| `native` | The earlier behaviour: all of the node's experts go through its child |

`native_ok` refuses:

- under emulation;
- for an expert precision other than fp32, fp16, bf16 or int8;

An extra model's `<slug>:L.E` experts sync to the child like the primary's (`ExpertServer._wanted`;
the child's file is `<slug>__L.E`, since Windows refuses `:` in a name) and go through the Rust
fan-out. `store::check_expert_id` takes the same ids as `multimodel.EXPERT_ID`.

Paired devices. A node with its devices port open still serves through its child. The child learns
which hosted experts a device holds (control op `devices`, pushed by `ExpertServer.push_devices`)
and sends their items over the bridge to the node's Python side, which passes them to the device as before
(`ShardNode._dispatch_with_devices`), while it computes the rest. Items the node does not answer
OK within 30 s (`DEVICE_CALL`), or at all, the child computes itself.

The fan-out. On the token node a layer's batches for other hosts go through
`brahma._native.DataPlane` (`HFEngine._native_plane`), except under emulation. A node whose
`brahma._native` fails to import (a broken install) says so once at WARNING and uses the Python
client. The node's own batch is popped from `by_host` and run through `hedger.run_layer` on the
fast path, concurrently with `_native_layer` for the other hosts. The Rust fan-out is started
first, under `asyncio.gather`. The own batch stays in Python only while `_fast_local()` is true,
and then a layer whose experts are all local never touches Rust.

Prompt passes. A host's batch goes to its brahma-expertd whatever its row count, prompt passes
included. A share larger than the link's message size (`HostTuple.max_bytes`: 90 MiB to an
expertd, 24 MiB to a Python port, 3 MiB to a federated peer) goes as several unary calls, one after
another under the layer's deadline (`plan` and `call_share` in `native/dataplane/src/client.rs`).
Rows are cut at whole quantization groups, and `join_parts` joins the replies, so the answer is the
bits one call would have returned. From 2026-11-20 to 2026-12-06 a
batch of 256 rows or more went to the host's Python port instead (`EXPERTD_MAX_ROWS`), after AWS
round 7 timed a 1,700-token Granite prompt on 8 nodes at 41-49 s through brahma-expertd against
8.9 s all-Python. That measurement predates brahma-expertd's batch admission fix (PR #128: a
batch's experts are admitted together) and its two lanes (PRs 277 to 281); the A/B for this change is in
performance.md. Under `native`, the token node's own batches go to its own
brahma-expertd, prompt passes included.

`_native_plane` returns None only under emulation. Spot checks, work receipts and privacy
accounting run on the Rust path from what `dispatch_layer` returns (`HFEngine._native_layer`):

- Each item carries a `keep` flag, drawn before the send by `Verifier.wants` over its first host
  and its hedge's. A kept item's reply comes back as its wire bytes and encoding with the kernel
  that computed it, and `Verifier.offer` takes it with the same draw. The input is the item's
  rows encoded again for the answering host (`quant.to_proto`); the Rust encoder makes the same
  bytes (`tests/test_dataplane.py`).
- Each call record lists its items and the ones it answered OK, a hedge's losing copy included.
  Work receipts count those per host, as `record_batch` counts a Python reply.
- Hedges come from the engine's own `alternate`, so privacy accounting's trusted-only choice
  holds, and a hedge's rows are recorded as exposure (`RequestPrivacy.record`). The fan-out still
  drops any untrusted copy it is offered.
- Covered by `tests/test_privacy.py::test_rust_fan_out_books_receipts_hedge_exposure_and_spot_checks`.

The fan-out still takes a straggler cut (`LayerRequest.stop_after`, `Hedger.run_layer(cap=)`):
once half the hosts' first sends have answered in full, a layer can stop waiting at X times the
lower-median reply time. Nothing sets it since the approximate prompt passes were removed.

Logging:

| Event | Not emulated | Emulated |
|---|---|---|
| A missing binary or a `native_ok` refusal (the node serves in Python) | WARNING | INFO |
| A missing `brahma._native` (the node calls in Python) | WARNING | not loaded |
| A brahma-expertd that is found but fails to start | WARNING | WARNING |

The child's own log lines (Info and above) go to its stderr as `brahma-expertd: LEVEL: message`.
The node leaves that stream open, so they land in the node's log (before 1b345e2 they were
dropped). Expert files the child refused are sent to it again every 30 s, not on every sync round
(`ExpertServer` in `brahma/expertd.py`). The Rust client drops its cached gRPC channel to a peer
that answers `Unavailable` and prunes closed QUIC connections, because a restarted brahma-expertd
listens on a new port (`native/dataplane/src/client.rs`, `quic.rs`).

In practice:

- `python -m brahma.node` emulates unless `--no-emulate`, so it stays all-Python.
- The installed node (`node_argv` in `brahma/cli.py`) passes `--no-emulate` and no data plane
  flag, so it runs `auto`, receipts and spot checks included.
- `install.sh` and `install.ps1` build `brahma._native` (which includes `DataPlane`) and
  brahma-expertd (into the virtualenv's `bin`, or `Scripts` on Windows, where `controlclient.find_binary`
  looks after `BRAHMA_EXPERTD`), and stop if either fails to build.
- The Docker deploy (`deploy/Dockerfile`) builds brahma-expertd and `brahma._native` in a Rust
  stage and puts brahma-expertd next to the interpreter (`/usr/local/bin`). `docker-compose.yml`
  passes `--no-emulate` and the mesh key (`BRAHMA_CLUSTER_KEY`), so it runs `auto` too.
- `--expert-server` is not a `~/.brahma/config.json` key (it is not in `PERF_FLAGS`).

Telemetry's `data_plane` (`ShardNode._data_plane_parts`, assembled in `telemetry.rs`) reports `expert_server` (what is
running: `native` when the front is ready and hosts this node's experts, else `python`),
`expert_server_mode` (the configured mode), the front's counters (`expertd`, with `native` and the
child's `bridged`) and `native_layers`.

Measured locally (M4 Max, Granite 3.1 1B-A400M, PR #114). Tokens/s / p99 ms:

| Nodes | Layout | 1 chat | 4 chats |
|---|---|---|---|
| One node | `python` | 54.3 / 49 | 81.4 / 73 |
| One node | `auto` (no layer went through Rust: `native_layers` 0) | 54.6 / 49 | 80.4 / 68 |
| Three node processes | `python` | 20.0 / 105 | 43.8 / 123 |
| Three node processes | `auto` | 34.2 / 53 | 66.6 / 73 |
| Three node processes | The old explicit fan-out layout (`--expert-server native`, fan-out on) | 26.2 / 66 | 58.8 / 85 |

Greedy text was identical.

Measured on AWS in round 6 (results, commit 92337e1, Granite 3.1
1B-A400M, node 1 c7g.2xlarge and nodes 2-24 c7g.xlarge in three AZs of one region, layouts spelled
out):

| Setup | Result |
|---|---|
| One node | `auto` matched python (+1/-1/-3% tok/s at 1/4/16 chats; every layer ran in-process, `local_layers` equal to python's). The fanout layout gave 27% fewer tok/s at one chat |
| One entry node, 8 and 24 nodes | `auto` gave 40-67% more tok/s than python (p99 at 16 chats 1965 to 702 ms and 1830 to 761 ms), within 5% of fanout |
| Every node an entry | 3.4x (8 nodes, 127.4 tok/s) and 4.5x (24 nodes, 329.1 tok/s across 288 chats) python, p99 1.94 to 0.34 s and 3.27 to 0.37 s, 4-6% below fanout |
| Qwen1.5-MoE-A2.7B on 24 nodes | `auto` and fanout both gave 13-15% more tok/s than python at 1 and 4 chats |

Identical greedy text in every layout. Not measured across regions or with federated peers. No
Brahma protocol change: it stayed 3.0.

AWS round 7 measured the defaults again: Granite on 8 c7g nodes, tokens/s.

| Layout | 1 chat | 16 chats | Every node an entry with 4 chats |
|---|---|---|---|
| `auto` | 12.8 | 29.4 | 117.3 |
| The explicit `--expert-server native`, fan-out on | 12.7 | 30.1 | 120.6 |
| All-Python | 8.2 | 21.0 | 43.7 |

No mesh protocol change.

### Batch admission in brahma-expertd

brahma-expertd accepts a batch's experts together, as the Python node does (PR #128, commit
477de3c). Before the fix it turned away most of a long prompt's experts, which were then retried.
On 8 AWS c7g machines, time to first token at 4,116 tokens was 4 to 6 times that of Python serving
(about 2 times at 8,217).

| Prompt | brahma-expertd before the fix | With the fix | Python serving |
|---|---|---|---|
| 4,116 tokens, time to first token | 152.5 and 181.6 s | 32.9 and 33.7 s | 31.1 to 33.0 s |
| 8,217 tokens, time to first token | 272.4 and 235.1 s | 110.2 and 108.7 s | 113.9 to 116.1 s |
| 4,116 tokens, reply | | 91 to 92 ms per token | 107 to 118 ms |

Source: performance.md.
Test: `native/dataplane/tests/mesh.rs::a_batch_over_the_row_limit_is_admitted_whole`.

`install.sh` does not build brahma-expertd, so a binary built before the fix keeps the old
behaviour until it is rebuilt (`cargo build --release` in `native/`). No new flag or config key, and
no Brahma protocol change (it stays 3.1).

Two lanes (27 November, `native/dataplane/src/pool.rs`). A batch whose every item has fewer than
16 rows (`SMALL_ROWS`, the Python node's `quant.PREFILL_MIN_ROWS`: a reply step) is a small
request. Small requests are limited by the small rows waiting, `--queue-rows` (default 32 x
threads), and the compute threads take their jobs before any prompt pass's. A prompt pass's batch
may queue up to 16 times that (`BIG_QUEUE`): its token node already keeps at most
`PROMPT_CALLS_PER_HOST` calls outstanding to the host (§5, the call deadline), and a refusal only
made it sleep and resend while this host's threads could sit idle. Before, any batch was refused
whenever anything was queued and it would pass `--queue-rows`. On AWS round 9 (8 machines, every
one reading 4k and 8k prompts), staggered chunks of about 256 rows per host were refused that way,
and reply steps queued behind them were refused too. Tests:
`pool.rs::decode_steps_pass_prompt_work_and_are_never_refused_for_it`.

### Load-aware replica choice

`Router::observe`, `choose`, `choose_many` in native/dataplane/src/routing.rs.

Every `DispatchExpertBatch` reply feeds `observe(host, queue_depth, service_ms)` with its
`queue_depth` and its `compute_ms` per expert (existing proto fields), and so does the token node's
own batch. Service time is an EWMA with weight 0.2 (`SVC_ALPHA`).

One expert: `choose()`.

- While some candidate reports a fresh queue (at least 8 items, `BUSY_QUEUE`, no older than 2 s,
  `LOAD_FRESH_S`), it uses power of two choices. Two candidates are drawn by the static weights
  (capacity, in-flight, link, trust) and the one with the lower expected wait wins. Costs within
  10% (`LOAD_TIE`) count as equal, and the static weights then decide.
- Otherwise it is the old weighted draw.

A whole layer: `choose_many()`.

- On an idle layer each expert gets the old draw.
- On a busy layer it runs a greedy set cover with load. Experts with one copy go first. Then the
  host holding the most remaining experts takes each one it is no costlier for. A round trip
  (`BASE_RPC_MS` 2 ms times the link penalty, or the measured call time if larger) is added for a
  host the layer does not call yet.
- A host with trust below 1 takes only experts it is strictly cheapest for.

The executor (`hfengine`) now resolves a layer's plain experts together through `choose_many`,
leaving out hosts in the layer's stalled set (the call deadline, under
[Hedged expert calls](#hedged-expert-calls)). An expert whose only copies stalled
runs locally (`stall_fallbacks`) or, when this node cannot compute it, its host is asked again (see
[Local rescue](#local-rescue)). A layer completed on the last retry attempt now counts as a success.
Before, a 24-node chat could end with `experts [] unavailable after retries` (an empty list).

`bench/replica_choice.py` is a model, not a cluster run (results in
`bench/results/replica-choice.json`; 24 hosts, 2 copies per expert, 64 experts per layer):

| Case | Before | After |
|---|---|---|
| Idle mesh, 8 active experts | The choice is the old one: 6.82 RPCs, 3.88 ms mean | |
| Idle mesh, 32 active experts | The choice is the old one: 17.16 RPCs, 6.43 ms | |
| 4 of 24 hosts with a queue of 20, 8 active experts | 16.95 ms mean, p95 24, 6.82 RPCs | 6.79 ms mean, p95 23, 5.5 RPCs |
| Same, 32 active experts | 24.01 ms mean, p95 26, 17.16 RPCs | 14.50 ms mean, p95 23, 14.46 RPCs |

An earlier version without the idle gate made idle layers slower in the model (8 active experts:
3.89 to 4.56 ms mean; that file as of commit baeaaad), hence the gate. Not measured on a mesh yet.

### Federation P1

`brahma/identity.py`, `native/dataplane/src/federation.rs` (in the node's front). Federation adds peers outside the LAN.
[federation.md](federation.md) has the protocol and setup.

#### Keys and peers

- Each node has an Ed25519 key in `~/.brahma/node.key` (0600). New configs derive the node id from
  it; older configs keep their machine-derived id.
- Peers are allowlisted by key with `brahma peer add HOST:PORT KEY`. `brahma id` prints the
  line to give a peer.
- The federation port opens only once a peer is configured, so the first peer needs `brahma service
  restart`.
- Nodes exchange signed peer records that last 120 s and are renewed every 40 s. The receiver caps
  every lease at its own 120 s.

#### Handshake and sessions

A peer joins through a `peer_challenge`/`peer_hello` handshake with single-use nonces. The TLS port
(47102 by default) has a P-256 certificate bound to the Ed25519 key and pinned, with no CA.

Without the `brahma-session` token from that handshake, only the handshake ops (and, on a public P2
node, the pool's own ops) are reachable. With it, a session may call only an allowlist of ops
(`FEDERATED_OPS` in `brahma/node.py`).

The Control ops `warm_experts`, `chat_load`, `chat_start`, `chat_events` and `chat_cancel` are
not in that list, so a federated session is
refused them. They are dict ops over the existing control RPC, with no proto change.

Message size limits:

| Message | Limit |
|---|---|
| Handshake bodies | 64 KB, and rate-limited |
| Other session bodies | 4 MB |
| Any message on the federation port | 4 MiB + 64 KiB (`rpc.FEDERATION_MAX_RECEIVE`) |

#### Reading before the checks pass

The federation port is the node's front, brahma-expertd (`expertd::FederationGate`, a tower layer
on the HTTP/2 request, `native/dataplane/src/expertd.rs`). It reads nothing before its checks pass.
A call without a session is refused unread unless it is `Control`. A `Control` call without a
session is read only while:

- fewer than `STRANGER_READS` (8) such calls are open (refused when full);
- fewer than `STRANGER_SOURCE_READS` (2) of them come from its source address (refused when full);
- it sends its message within 5 s (`STRANGER_DEADLINE`). Otherwise it is dropped with
  `DEADLINE_EXCEEDED` (`federation: no request message in time`);

and then only for the open ops the node pushed (`Federation.open_ops`: the handshake, plus the
public pool's and the seeder's ops when those are on). The node pushes its live sessions (SHA-256 of
the token, expiry, caller id, the owner's trust) to the front after each handshake, before the
reply, and every second (`ExpertServer.push_sessions`). A call with a live session token may call
`Control`, `DispatchExpertBatch` and `FetchExpert` (`SESSION_METHODS`), or any method when the
owner marked its key trusted; anything else is refused unread (`federation: M is offered only to
peers this node's owner marked trusted (brahma peer trust KEY)`). The node's Python side checks the
session again when the call reaches it (`expertd.BridgeGate`), so a session revoked on the node is
refused before the front's next push.

A session's calls are read under byte budgets, and they wait for room:

| Budget | Bytes |
|---|---|
| Per key, `KEY_BYTES` | 48 MiB |
| Per key marked trusted, `TRUSTED_KEY_BYTES` | 192 MiB |
| All keys, `SESSION_BYTES` | 512 MiB |

Every read first reserves the port's limit, then keeps the message's own size until the call is
done with it.

Refusals:

- A call whose key's budget has no room in time is refused `RESOURCE_EXHAUSTED` (`federation:
  this session holds too much at once; try again shortly`).
- When the allowance for calls without a session, or its source address's share, is full, a
  `Control` call is refused with `RESOURCE_EXHAUSTED` at once (`federation: too many calls without
  a session; try again shortly`).
- Because of the port's limit, trusted-only unary calls (`VertexBlock`, `InsertTriples` and the
  like) are limited to about 4 MiB each. So a long prompt's `VertexBlock`
  to a federated shard owner can be refused.

The Rust fan-out reaches a federated peer on its federation port, pinned to its key, in batches of
at most 3 MiB. It is off by default on a federated node, because work receipts are on there
(`--receipts auto`).

#### Membership and coordinators

- The leader adds a federated peer to membership only once every member reaches it. A member
  reaches it directly when it holds sessions with it both ways (it lists the peer in `reach`), or
  through the leader's gateway (below).
- A node never dials a member over an unpinned channel unless it hears that member's beacons on its
  own LAN.
- A LAN coordinator outranks a federated one.
- A federated peer's claim to be a coordinator is ignored unless the owner marked it trusted (log:
  `peer ... claims to be a coordinator; follow it only after brahma peer trust KEY`).

#### Gateway: a far peer and a LAN of any size

`native/dataplane/src/gateway.rs`, in the leader's front (brahma-expertd). A far peer that only the
leader allowlists still joins a LAN of any size.
The usual case is a Mac behind NAT, reached through a relay on the coordinator.

- Every node can call far peers through its leader.
- The leader counts a federated peer as reached by a LAN member when the leader itself holds
  sessions with the peer both ways. It marks the peer's view entry with its own id (`gw`).
- A member with no channel of its own to that peer sends the call to the leader's LAN port, with
  the peer's node id in the `brahma-via` header (`ShardNode._route`). It uses only a `gw` that is
  the leader of its view and a LAN member it verified itself.
- The leader's front forwards the call over the leader's own pinned channel to the peer, with
  the session the peer issued the leader (both kept by `federation.rs`), and the answer back. The
  call never reaches the leader's Python node. It carries the member's deadline, at most 600 s.
- The counts (forwarded, refused, failed, by method) are in the front's `status` as `gateway`,
  and in the node's telemetry.

```
member --LAN port (mesh key)--> leader --pinned TLS, leader's session--> far peer
```

What the leader forwards:

| Call | Forwarded |
|---|---|
| `DispatchExpertBatch`, `FetchExpert` | Yes |
| `Control` | Only `ping`, `expert_digest` and `expert_checksum` |
| Anything else (graph store, `VertexBlock`, placement ops) | No: `PERMISSION_DENIED` (the leader's front refuses it) |

The leader also refuses a peer it does not hold sessions with both ways, a peer in the public
pool, and its own node id. A call that names a far peer is never answered by the leader itself.

Security:

- The far leg is the leader's own channel, pinned to the key the leader allowlisted. The LAN leg
  is the LAN port, which only mesh-key holders reach.
- The far peer sees every forwarded call under the leader's session. Its front's gate applies the
  leader's key budget and the methods its owner gave the leader's key. Its Control filters
  (`FEDERATED_OPS` and the rest) apply as for any call from the leader.
- A member never trusts the far peer: it has not met the far peer's key itself
  (`privacy.first_hand`). In `private` mode it sends the peer nothing. In `mesh` mode the peer gets
  middle layers of decode steps, within the per-operator share cap. Trust is not inherited from the
  leader.
- Placement and session ops still come from the coordinator's own session, never through the
  gateway.

Scale: one session, and one pair of relay circuits, serve the whole site. gRPC multiplexes every
member's calls over the leader's channel, so the relay's 8 circuits per listener no longer cap the
site's size. `native/dataplane/tests/gateway.rs` checks the forwarding and its refusals between
real fronts. `tests/test_gateway.py` runs a coordinator with a relay, nine plain LAN members and one
node reachable only through the relay. The far node enters the view and placement, a `bench` over
all ten token nodes succeeds, and the relay holds 2 circuits for it.

Other effects:

- A member cuts its batches to a gateway-reached peer to the federation port's message size
  (`federated_link`).
- The Rust fan-out reaches a gateway peer too: `ShardNode.route_of` gives the leader's address and
  the far peer's id, which the client sends in the `brahma-via` header over gRPC (never QUIC), cut
  to the federation port's message size.
- `pull_expert` from a source the node has no channel to (a far site's member) builds the expert
  from the node's own model files, as for an untrusted source.
- Telemetry `gateway` counts forwarded, refused and failed calls. Telemetry `relay` counts the
  relay's listeners and circuits.

Not covered:

- Two far peers on one site still need sessions with each other. The gateway serves LAN members
  only.
- A far peer does not reach the site's other members through the gateway. Its own chats compute
  those members' experts locally.
- Graph-store writes (`InsertTriples`) are not forwarded, so a member's store
  handoff to a far peer fails and is retried at the next view change, as before.

#### What a peer may claim

A peer's self-reported sizes are bounded before they reach the ring or placement
(`federation.check_claims`):

| Field | Allowed |
|---|---|
| capacity | Finite and in (0, 1000]; the ring caps any capacity at 1000 |
| `max_experts` | An integer in 0..2^20 |
| `node_id` | In 0..2^31-1 |

An allowlisted peer that the owner has not marked trusted, and that is not public, is admitted at
no more capacity than the largest machine the owner runs: this node, its LAN members and its
trusted peers (`ShardNode._bound_capacity`, at each hello). Public peers are scaled by probation
instead. When the bound lowers a peer's figure, the figure it claimed is kept as
`claimed_capacity`.

Member records in a view (a leader's, which repeats what peers' beacons and records said) are
cleaned before the ring, routing or any page reads them (`federation.clean_member`, in
`ShardNode._on_view`):

| Field | Kept when | Else |
|---|---|---|
| `board` | An integer in 0..2^16-1 | Board 99 |
| `tier` | A known one | `mid` |
| `zone`, `host` | Short plain strings | Left empty |
| `xprec` | A known precision | Unknown |
| `gw` | An integer node id | Left out |
| `model_id` | 16 hex digits | None: not this node's model |
| `capacity` | Finite and above 0, capped at 1000 | The record is left out |

A peer record's `tier` and `zone` are kept only when well formed (`federation.member_info`).
`ShardNode._precision_rank` reads a node's own precision from its discovery info and a LAN
member's from the view. A host off this LAN ranks with INT8 whatever it claims, because a better
rank would take every call from the honest copies.
`RoutingClient` drops a route version outside (0, 2^40] or one that jumps more than 2^16 past its
cached version.

#### Encoding, LAN path and P2

Federated members sit on board 99 and are sent FP16 under every wire policy except `fp32` and
`int4`. The LAN path (HMAC beacons, mesh-key mutual TLS) is separate from the
federation port.

P2 adds an opt-in public pool: seeds, peer exchange, a Kademlia-style DHT on the ring's keyspace,
TCP relays with the TLS end to end, probation and Sybil caps. There is no UDP hole punching or QUIC
between public peers. `--expert-quic on` is an opt-in QUIC path for expert calls inside a mesh
(§5).

A node behind NAT registers at a relay (`--relay-via`, `native/dataplane/src/relay.rs`), and a peer that
allowlists it at `relay:KEY@HOST:PORT` dials it through a local forwarder. Each gRPC channel is one
relay circuit. The relay gives one registered node at most 8 circuits, and the node itself accepts
at most 16, so only a few peers can hold sessions with it. A site's other members reach it through
the leader's gateway instead (above), so its LAN can be any size. The relay's limits are in
[federation.md](federation.md#relays).

### Protocol versions

`brahma/version.py`. The software release and the Brahma protocol are versioned apart. The
protocol is `MAJOR.MINOR`, today 5.0. `brahma --version` prints it next to the release. 5.0
removed the `ExpertStream` service and shared decode rows, which only the Python data plane used;
4.0 brought expert file version 2 (ReLU² experts with an output norm) to `FetchExpert` streams; the earlier
protocols are listed in releases.md.

LAN beacons, federation peer records and the leader's membership view carry `software` and
`protocol` fields. A node refuses a peer with another protocol major, or a malformed or missing
protocol:

- a LAN peer never enters membership, the ring or the view (checked after the beacon's HMAC);
- a federation hello fails with `record refused: ...` (checked after the record's signature).

Minors may differ: a minor bump only adds what other nodes ignore. A refused peer is logged once.

Refused peers are listed as `refused_peers` in `brahma status`, `/api/info`, `/api/state` and the
dashboard footer. releases.md has the rules and the release process.

### Trust on a shared mesh

These apply once a mesh has peers outside the owner's LAN. On a single-owner LAN mesh they cost
nothing or are off.

#### Work verification

`brahma/verify.py`. The token node checks routed expert calls:

| Check | How it works |
|---|---|
| Spot checks | A sampled call is recomputed later by a background worker from the same input and compared by relative L2 error, per wire encoding. Rates: 0 on the owner's LAN mesh, 2% for federated peers, 10% on probation. Set with `--verify` on `python -m brahma.node` or the `verify` list in `config.json` (for example `"verify": ["public_rate=0.05"]`) |
| Redundancy | Off by default (`redundancy=<share>`). Sends a share of sampled calls to a second copy instead, only one that privacy already lets see the row. A disagreement is refereed |
| Canaries | 1% of the calls a federated peer answers send a noised input whose answer the node already knows |
| Capacity challenges | Every 10 minutes per federated peer: one 32-row job is timed against the peer's claimed capacity, and its output and reported expert digest are checked |
| Reputation | A score per peer key, persisted in `reputation.db`. On a federated mesh, routing weights each copy by it and skips banned or refused peers. It also drives P2 probation. Federated sessions cannot read the table |

Signed release digests:

- `brahma release sign <model dir>` writes a signed `release.json`. `brahma release verify` checks
  it, and `brahma release trust <key>` pins a signer.
- A node refuses to host experts whose digests differ, and refuses to route to a federated peer
  with another release.
- A release also signs `dense.safetensors`, `arch.json` and the files under `tokenizer/`, and the
  chat refuses to load any of them that do not match or are not listed. An entry for `dense.pt` (a
  release signed before safetensors) is ignored.
- Signers pinned in `config.json` (`release_keys`) are passed to every node, federated or not, as
  `--release-key` (repeatable; `NodeConfig.release_keys`).
- With signers pinned, a model directory with no `release.json` is refused and the node serves no
  experts.
- `brahma release verify` prints `UNTRUSTED signer` when no release key is pinned.

Spot-check details and measured tolerances: [federation.md](federation.md#verifying-work).

#### Privacy modes

`brahma/privacy.py`. Every request runs `private` or `mesh`.

- `private` is the chat's default and `--privacy-default` for the API: no untrusted node computes
  anything for it.
- The trusted set is this node, the LAN members whose signed beacons it hears, and allowlisted peers
  marked with `brahma peer add ... --trusted` or `brahma peer trust KEY`.
- The experts of the first and last N layers (`--trusted-edge-layers`, default 1) are placed only on
  trusted nodes, and replicas never put an edge-layer copy on an untrusted node.
- In `mesh` mode one operator (grouped by /24 or /48) receives at most `--max-operator-share`
  (default 0.5) of a step's routed rows.

Each result carries an exposure report (`privacy`), and the chat shows a badge under each reply.
[federation.md](federation.md#privacy-model) has the rules and what they do not cover.

#### Work receipts

`native/dataplane/src/receipts.rs` (in brahma-expertd; the node counts in `brahma/node.py`
`ReceiptWork` and pushes the counts every second). The token node counts the rows other nodes
return and, once a minute, signs
one receipt per (worker, model). A period's receipts form a Merkle batch whose signed header links
to the previous root, in an append-only log that `brahma receipts verify` checks.

- Logs can be published (`brahma receipts publish on`) and mirrored (`brahma receipts mirror`),
  both off by default.
- Verified rows come only from sampled calls that pass a spot check or a redundant run.
- `brahma receipts export` and the `/operator` page compute credits from logs that verify. This is
  accounting only, with no payouts.
- `--receipts auto` (default) turns receipts on only when federation is on.

[federation.md](federation.md#the-work-record-the-ledger) has the format.

### Paired devices (light expert hosts)

A node can lend some of its experts to paired phones and tablets. The devices hub runs in the
node's brahma-expertd (`native/dataplane/src/devices/`): `hub.rs` with its RFC 6455 framing in
`ws.rs`, the protocol's keys and sealing in `wire.rs`, the node's HTTPS name in `https.rs`.
[attach-protocol.md](attach-protocol.md) is the wire specification;
[devices.md](devices.md) has the status, the native apps and the numbers measured so far: on one
Mac, 1-64 JVM attach clients on EC2, and five Pixel devices on AWS Device Farm over the internet.

#### Turning it on

It is off by default.

| Setting | Default | What it does |
|---|---|---|
| `python -m brahma.node --devices-port N` | 0 = off | Turns the hub on |
| `--devices-bind ADDR` | `--bind-host`, then the node's host | The listen address |
| `devices_port` in `~/.brahma/config.json` | 47180, written by the first `brahma device pair` | `brahma run` passes it to the installed node after `brahma service restart` |

The node turns the hub on with brahma-expertd's control op `devices` (`expertd.push_devices`),
once per start of the child, when `--devices-port` is set; the Settings page's Add a phone or
tablet sends the same op to a running node. The hub serves the experts the child hosts natively,
so devices need native expert hosting. If the port cannot open, the node logs an error and runs
without it.

#### The link

A device connects out to its parent over a WebSocket, `ws://HOST:PORT/brahma/attach/v1` (attach
protocol v1, separate from the Brahma protocol, whose version is unchanged).

- Its key is HKDF-SHA256(mesh key, info `brahma-device-v1|` + device id), or the same over a random
  secret in `$BRAHMA_HOME/devices.json` when there is no mesh key. The pairing link carries it, and
  the mesh key never leaves the node.
- Both sides prove the key by HMAC-SHA256 challenge-response. Then every frame is sealed with
  AES-256-GCM under per-direction session keys derived from both nonces, with the sequence number in
  the nonce. So frames cannot be read, forged, replayed or reordered.
- The hub allows 5 s for the handshake, 64 KiB per message before the proof, 16 handshakes and 64
  sessions at once.
- It checks `devices.json` for changes every 2 s and closes a revoked device's session with a sealed
  `revoked` error.

#### What a device does

Devices are not mesh members. They send no beacons, join no ring, and the parent stays the host of
every expert it hands out, so routes, leases, rings and privacy accounting are unchanged. No other
node routes to or addresses a device; other nodes see only the counts in this node's telemetry
(below).

The parent offers its active SwiGLU experts that no other connected device holds, in layer order,
until the device's memory budget is filled. It sends each as raw little-endian FP16
(`brahma-expert-raw-v1`) with its SHA-256, after checking the weights against the signed release as
it checks its own copy.

brahma-expertd's `DispatchExpertBatch` sends the rows of device-held experts to the device while
it computes the rest. While a device holds some of the node's experts, the node's own token path
sends those experts' rows through its brahma-expertd too, rather than computing them in process.

- A timeout, a disconnect or any answer other than OK is computed locally, so a device never fails
  a token.
- Each device has its own timeout, clamp(4 x EWMA of its reply time, 25 ms, 1.5 s), starting at
  500 ms. A late reply still updates the EWMA.
- No call goes beyond the device's `max_inflight`, and a batch over 8 MiB minus 64 KiB is computed
  locally.
- A malformed result, or a call unanswered for 10 s, closes the session.

brahma-expertd's control op `status` returns per-device statistics under `devices`. Node telemetry (the `telemetry` op, also
sent to the coordinator and to federated peers) carries `devices` with counts only (`connected`,
`experts`, `calls`, `ok`, `fallbacks`, `timeouts`). The coordinator's state view and `brahma status`
do not show them yet.

#### Measured on AWS Device Farm

In the Device Farm run (`bench/aws/results/farm-granite-2-v2.json`) the five Pixels in us-west-2
attached to node 1 of a 2-node Granite mesh in us-east-1 and held 100 experts each. The Android
core widens each expert to FP32 as it loads, so a device advertises half its memory budget as
`memory_budget_bytes` (still FP16 payload bytes). Each phone was set to 600 MB and advertised
300 MB.

| Setup | 1 chat | 1 chat p50 | 4 concurrent |
|---|---|---|---|
| The 2 nodes alone | 6.3 tokens/s | 130 ms | 7.7 |
| With the phones attached | 0.9 | 928 ms | 6.2 |

Greedy text was the same, and there was no `Too many pings` error. The parent got 18,471 rows back
from phones and computed 1,987 locally: the rows of 147 calls that timed out, of 85 calls it did
not send (the phone already had its maximum calls in flight, or the batch was too large for one
message), and of any call cut off when a link closed. No phone returned an error.

Phone compute did not explain the one-chat drop (p50 compute per call on the phones was 8.5-24.9
ms). The 2026-11-15 rerun on the current code, with the same regions, ran 5.6 tokens/s with the
phones against 5.7 without, so the cross-region round trip alone does not explain it either
([devices.md](devices.md#2026-11-15-rerun-on-the-current-code)). Phones on the same Wi-Fi as the
parent are not measured yet.

## 6. The network

The profiler says what a node can compute; network calibration (`brahma/netprobe.py`) says how
fast it can talk. [network.md](network.md) has the details, BNP/1 and a status table.

### Calibration

About 2 s after start, a background task runs a full probe with an 8 s budget. It is off the
startup path, so a probe failure never touches serving. For each internet link, skipping VPN
links, it measures:

| Measure | How |
|---|---|
| Gateway round trip | ICMP |
| Round trip, jitter and loss to the mothership | BNP/1 pings over TCP |
| Hop count to the mothership | The system traceroute, when one is installed |
| Download and upload bandwidth | Transfers start at 256 KiB and double up to 32 MiB, over 2 streams in each direction |

After that it runs a 2 s latency-only refresh every 10 min. If several motherships are given, the
node pings each and calibrates against the nearest. With no mothership configured, only gateway
latency is measured.

The summary goes into node telemetry as `network` (and a bounded `net` copy, also in federation
peer records) and into `brahma status`. Placement reads the bandwidth to weight internet zones.

The probe starts system tools (ping, traceroute and similar) with posix_spawn rather than fork,
because forking while gRPC threads are live can wedge the node's channels. A missing tool returns
empty output.

### The mothership

The mothership is any machine running `brahma probe-server`, or, once it launches, the hosted
Brahma probe service on AWS (not live yet). There is no built-in default yet, because the hosted
service has no registered domain.

| Setting | Notes |
|---|---|
| `brahma init --mothership host:port` | Use this for the background service |
| `BRAHMA_MOTHERSHIP` environment variable | Comma-separated `host:port`. Read only by the process that runs the probe; the background service unit does not pass it |

BNP/1 probes carry an HMAC under the mesh key. A keyed probe server rejects a bad MAC. An open one
(`brahma probe-server --open`, which the hosted service will run) ignores it. Every probe server
caps transfer sizes and per-address traffic so it cannot amplify traffic. Nodes never probe
third-party hosts on their own.

### Link Weave

`brahma/multipath.py` plans traffic across several links in three lanes:

| Lane | Rule | DSCP mark |
|---|---|---|
| Token | Lowest effective latency, hedged on a second link when one is close enough | AF41 |
| Bulk | Chunks striped across links | LE |
| Control | Sent on every link | CS2 |

### Status

Calibration runs on every node by default on real hardware (skipped under emulation). Weave's
link-level hedging and DSCP marking apply only to probe traffic today. gRPC mesh RPCs are not bound
to a link or marked yet, because Python gRPC channels do not expose per-socket options. That waits
on the planned QUIC transport. Expert calls on the mesh are hedged at the host level instead,
across copies of an expert (§5).

## 7. Compute on a node

This section covers what a node does with the experts it holds: kernels, precision, threads, the
performance options, weight files and generation models.

### Expert kernels

Expert weights load into an LRU cache and are turned into kernels (`brahma/kernels.py`). Gate and
up are fused into one matrix, and FP32 weights are pre-transposed.

#### FP16: torch or the native kernel

FP16 kernels run either in torch (`F.linear`) or in the native library's FP16-weight SwiGLU
(`qkern.swiglu_f16`). The native kernel widens the expert's FP16 weights to FP32 inside the kernel
and accumulates in FP32 in one fixed order: NEON fp16 on aarch64, AVX2 with F16C and FMA on x86,
scalar C otherwise.

`kernels.f16_native` decides which one runs, per weight shape per process. With env
`BRAHMA_FP16_KERNEL=auto` (the default), both are timed once on a one-row call (best of 15), and the
faster is used for every call, `rows` included. `native` or `torch` forces one.

Without the native library it is torch.

- On an M4 Max the native kernel took 0.082 ms and torch 0.053 ms for one Granite row on 1 thread,
  so that Mac keeps torch.
- Graviton, where torch FP16 is the slow case below, has not been measured.
- With the native kernel forced, FP16 greedy text matched FP32 on 8 of 8 prompts (6 of 8 with torch
  FP16; `bench/greedy_text.py`, 8 prompts, 64 tokens).
- `precision_costs` times its FP16 row through the same choice, so `--expert-precision auto` sees
  the faster of the two.

The torch BF16 and FP16 path computes SiLU x up in FP32 and narrows only the matmul inputs,
widening each product as it comes out. BF16 per-call error against FP32 fell from 0.447% to 0.415%
(24 Granite experts, 64 rows). But BF16 greedy text changed: 2 of 8 prompts the same as FP32,
against 5 of 8 before (`bench/greedy_text.py`).

#### INT8

INT8 kernels (`brahma/qkern.py`) run on a persistent worker pool. Workers start on first need, and
a call uses at most 64 threads (its own and up to 63 workers). The thread count is
`qkern._threads()`: the count set by `qkern.use_threads(n)` on the calling thread, else
`torch.get_num_threads()`. The node does not call `use_threads`, so on a node the INT8 expert
kernel gets `--torch-threads` threads (default 1). Before, its SwiGLU always ran on 1 thread.

Rows go 4 at a time through each weight block, each in the one-row order, so an n-row call is bit
for bit its one-row calls at any thread count.

Above `qkern.gemm_rows(t)` = int(16 x sqrt(t)) rows, a call dequantizes its Q8 weights to FP32 and
runs BLAS `F.linear` with unquantized FP32 activations. The 16 comes from env
`BRAHMA_Q8_GEMM_ROWS` (default 16), so the threshold is 16 rows at 1 thread and 32 at 4. The
dequantized weights go into a reused scratch buffer, and up to 2 are kept between calls. The result
is closer to FP32 than the integer kernel, but not bit for bit it.

- `exact_rows=True` keeps the integer kernel at any row count.
- `BRAHMA_Q8_GEMM_ROWS=0` makes the threshold 0, so every call without `exact_rows`, one-row calls
  included, takes the GEMM.
- The crossover measured on an M4 Max was near 10-16 rows at 1 thread, 24-40 at 4 and 40-64 at 8.
- The native FP16 kernel uses the same threshold, widening its weights to FP32 and running BLAS
  above it.

Measured (`bench/expert_rows.py`, M4 Max, against main 68466d1), ms per expert call:

| Case | 1 thread | 4 threads |
|---|---|---|
| INT8, Granite, 125 rows | 3.44 to 0.54 | 3.43 to 0.46 |
| INT8, Qwen, 125 rows | 17.7 to 2.07 | 17.6 to 1.38 |
| INT8, one Qwen row | | 0.146 to 0.086 |
| INT8, one Granite row | unchanged (0.031) | |

FP32 was unchanged in an earlier run against main 0ff2b52 (one Granite row 0.048 to 0.050 ms, 125
rows 0.349 to 0.342). Mesh tokens/s (`sim/perf_benchmark.py`) against main 68466d1 were equal within
this Mac's noise at 1 chat and 1-3% higher at 4 chats (`bench/results/expert-throughput-2026-11-16/`).

The qkern status string (logged as `INT8 kernels: ...`, reported as `int8_kernel`) now names the
FP16 ISA too (`, fp16 neon`, `, fp16 f16c` or `, fp16 scalar C`).

#### Several rows at once

`ExpertKernel.rows` computes several one-row inputs for one expert (a batched decode step: one row
per chat) in one batched form:

| Kernel | Batched form |
|---|---|
| Rust kernels | One n-row call |
| INT8 | The integer n-row call (`qkern.swiglu(..., exact_rows=True)`) |
| Native FP16 | Its n-row call (`swiglu_f16(..., exact_rows=True)`) |
| Otherwise | `torch.bmm` over the broadcast fused weights (gate-up, then down), one GEMV per row |

Each row must be bit for bit the one-row call. That is checked at `kernels.rows_bucket(n)` rows (n
itself up to 64, then the next power of two). The result is cached per weight shape, dtype, Rust
kernels or not, bucket, torch thread count and qkern thread count, with a row-by-row fallback.

On x86 hosts (`platform.machine()` `x86_64` or `amd64`, whatever the OS), BF16 rows always run one
by one: batched BF16 was not row-exact on Linux x86 even when checked at the same row count.

#### FP16 on ARM Linux

The node chooses the precision from its RAM budget and, when the hosted set does not fit at FP32,
from measured kernel costs (below). On ARM Linux FP16 is much slower than FP32. One Granite expert
row on a c7g (Graviton) instance with torch 2.15.0+cpu aarch64, in a one-off manual
microbenchmark:

| Threads | FP16 | FP32 | Ratio |
|---|---|---|---|
| 1 | 18.4 ms | 0.168 ms | about 110x |
| 4 | 5.27 ms | 0.089 ms | about 59x |

On the Mac the gap is about 3x (prototype.md). Those FP16 numbers are torch's FP16
kernel. The native FP16 kernel below computes in FP32 arithmetic and has not been measured on Linux.

### Native kernels

`native/`; measurements in
prototype.md.

`native/` is a Cargo workspace with the toolchain pinned to Rust 1.100.0
(`native/rust-toolchain.toml`).

- The crate `brahma-kernels` (`native/kernels`, pure Rust, no Python) computes SwiGLU experts and
  plain linear layers.
- `brahma._native` (`native/py`, PyO3, wheel `brahma-native` 0.1.0, stubs in
  `native/py/python/brahma/_native.pyi`) exposes `Expert` (`from_kernel`, `from_f16`, `from_file`;
  `forward`), `Linear` (`from_rows`, `from_q8`), `run_layer(experts, xs, outs, threads)`,
  `features()` and `self_check()`.
- `brahma/kernels.py` builds each native expert from its `ExpertKernel`'s own tensors, read in place
  as NumPy views, and the kernels write into preallocated FP32 outputs.

| Weight dtype | Weights as held | Arithmetic |
|---|---|---|
| fp32 | K-major (torch's FP32 kernel layout) | An FMA chain per output: NEON, AVX2+FMA on x86_64, or generic code |
| fp16 | The expert file's own `[n][k]` FP16 | Widened to FP32 (FCVTL on aarch64, F16C on x86_64), FMA in FP32 |
| bf16 | `[n][k]` BF16 | By default widened to FP32 by a 16-bit shift, FMA in FP32. BFMMLA, which rounds the inputs to BF16, is only the opt-in `bf16-mmla` dtype, which the bench and the Python API can reach and node config cannot |
| int8 | qkern's packed Q8 blocks | qkern's arithmetic on SMMLA, SDOT or generic code, exact int32 per block |

CPU features are detected at run time (`cpu::Features`). `features()["paths"]` names the path each
dtype takes on this CPU (for example `neon-fcvtl-fma`, or `avx2-f16c-fma` on x86_64). `BRAHMA_NATIVE_DISABLE` (comma-separated
`i8mm,bf16,dotprod,fp16,neon,avx2,fma,f16c`, or `all`) turns features off to test the slower paths on a
machine that has the fast ones.

Every kernel computes a row's outputs in an order that does not depend on the batch, the thread
split or the tile. So a batched decode row is bit for bit its one-row call, and `ExpertKernel.rows`
relies on this.

`run_layer` computes every (expert, rows) job of a layer on Brahma's spin-wait pool (pool.rs) with
the GIL released. Tasks are at least 256K multiply-adds (`MIN_TASK_MACS`), and one expert's call
under twice that runs on the caller's thread. The floor was 2M while the pool slept between regions;
with spinning workers that left most cores of a big machine idle during decode, and at 256K a
one-row Qwen3-30B q4_k expert runs 1.5x faster even on 4 cores.

#### Where the node uses them

The Rust kernels are built for decode, a few rows per expert. By default they take every call.
With `BRAHMA_NATIVE_GEMM_ROWS=auto` in the node's environment they take calls of up to
`kernels.native_rows_max()` rows, which is `qkern.gemm_rows(threads)`, 16 x sqrt(threads). Here
`threads` is `qkern.CUT_THREADS`, the node's `--torch-threads` read once (qkern's own INT8 and FP16
hand-over uses it too), never the calling thread's torch count or the size of the call's pool: torch's
count is per OS thread, so reading it per call let an item's kernel, and its bits, follow the thread
that ran it and what shared its batch. With the hand-over on:

- A larger call (a prompt pass) then runs `ExpertKernel.gemm` instead: FP32 BLAS GEMMs, with FP16 and
  BF16 weights widened exactly into a reused FP32 buffer and INT8 through qkern. `run_layer` returns
  None for a layer that has such a call, and the caller runs its own path.
- `ExpertKernel.rows` (batched decode, one row per chat) never takes the GEMM. With the Rust kernels
  it is one native n-row call, or the rows one by one where that form does not give the one-row
  call's bits.
- A number in `BRAHMA_NATIVE_GEMM_ROWS` sets a fixed row count instead (unset or 0 = never hand
  over).
- The hand-over is off by default (it was on in 0.5.946b). A GEMM does not give a row the same
  bits whatever shares its call, and hot-expert copies, link-sized messages and ExpertBatch frames
  cut one expert's rows and promise the uncut answer bit for bit. `kernels.rows_exact` is false
  while it is on.

Without the hand-over, on one Apple M4 Max with Granite 1B, a 6,000-token prompt's first token took
11.3 s on the Rust kernels against 4.1 s on the torch path. `bench/native_rows.py` on the same
machine (a layer of 8 experts per call, Granite and Qwen3-30B shapes, FP16, BF16 and INT8):

| Threads | The GEMM wins from |
|---|---|
| 1 | 16-32 rows |
| 4 | 32-64 rows |
| 16 | 64-256 rows |

The rule's worst miss near a crossover was 1.5x, and past it the GEMM was 2-30x faster. The FP32
crossover on Linux is not measured.

The node uses `run_layer` in `_compute_batch` (DispatchExpertBatch on expert hosts) and
`_local_compute` (the token node's own batch) when the native kernels are on and every expert of
the batch is a resident `ExpertKernel` (`ShardNode._native_ok`, `_native_layer`). The experts are
pinned during the call, and threads = min(cores, max(items, torch threads)).

Otherwise, or when `run_layer` refuses an expert, the serial and pool rules below apply. A node
whose `_compute` was replaced on the instance keeps the per-expert path, and the golden kernel bytes
in `brahma/devices/fixtures.py` force the torch kernel.

#### Startup check and status

At startup `run_node` calls `kernels.set_native` before precision planning, so the measured kernel
costs time what will run. It runs two checks:

1. `_native.self_check()`: each dtype with the detected instructions against the generic form and
   an f64 reference, and batched rows against one-row calls.
2. `kernels._torch_check` against this host's torch and qkern paths. FP32, FP16 and BF16 must agree
   within 1e-5 relative to an FP32 kernel built from the same weights, and INT8 within
   `kernels.INT8_TOL` (5e-5) of qkern.

INT8 is bit for bit qkern's result under clang on macOS. The gcc aarch64 and AVX2 builds in CI
differed by 1.1e-5, and 2.9e-5 was the worst measured against qkern's torch fallback.

The node logs `native kernels: <status>`, and telemetry `performance.native_kernels` carries the
same string (`kernels.NATIVE_STATUS`):

- `native <version>: <dtype>=<path>, ...; fp32 on <native|torch> (...)` for the dtypes in
  `NATIVE_DTYPES` (for example `int8=neon-smmla`), with where FP32 went and the times that decided
  it;
- `not installed (torch/qkern kernels; build native/py to enable: ...)`;
- `self-check failed, not used: ...`, also logged as a warning;
- `off (--native-kernels off)`.

#### Which dtypes go native

`kernels.NATIVE_DTYPES` is the set of weight dtypes sent to the native kernels: fp16, bf16 and int8,
and fp32 where it timed faster than torch's FP32 kernel on this machine. `BRAHMA_NATIVE_DTYPES`
(comma-separated) overrides it, fp32 included.

Where FP32 goes is measured, not read from the OS (`kernels.fp32_placement`, when the native module
loads). Torch's FP32 kernel and the Rust one each run one Granite-sized expert (1024x512) at 1 and
128 rows. FP32 goes native when the product of the two native/torch time ratios is under 1, so decode
and prompt-sized calls count the same. The result is kept per CPU fingerprint
([Settings from measured hardware](#settings-from-measured-hardware)), and the status line shows the
times (`...; fp32 on torch (torch against native: 1 rows 0.014 against 0.084 ms, ...)`). If the timing
fails, FP32 takes its placement from before the timing, logged: torch on macOS, native elsewhere.

On Apple silicon torch's FP32 matmul runs on the AMX units through Accelerate, about 6x faster than
the NEON kernel, so FP32 is expected to stay on torch there. For a Granite expert: 0.014 against
0.084 ms for one row, 0.34 against 3.7 ms for 125 rows.

A kernel whose shape the native kernels refuse logs one warning per dtype and shape and stays on
torch. `ExpertKernel.__call__` and `rows()` go through the native kernel when there is one, and the
`_ROWS_EXACT` and `_COST` cache keys include whether it is native.

The mode is `--native-kernels auto|on|off` (performance options below). Its default comes from
`BRAHMA_RUST_KERNELS`, not `BRAHMA_NATIVE_KERNELS`, which is qkern's older, separate switch.

### GPU backends (Metal, Vulkan, CUDA, ROCm)

The Rust engine and the expert kernels run on a GPU through ggml's backends, vendored with the CPU
backend in `native/ggml-sys/ggml` (MIT): Metal on Apple silicon, Vulkan on AMD (Strix Halo, Radeon)
and Intel GPUs and on NVIDIA too, CUDA on NVIDIA, ROCm (HIP) on AMD. One build can hold several.

#### Build

`native/ggml-sys/build.rs` picks the backends from `BRAHMA_GGML_GPU`:

| Value | Backends |
|---|---|
| `auto` (default) | Every backend whose toolchain the building machine has: Metal on Apple silicon, CUDA where `nvcc` is found (`CUDA_PATH`, `/usr/local/cuda`), ROCm where `hipcc` is (`ROCM_PATH`, `/opt/rocm`), Vulkan where `glslc` and the Vulkan headers are (`VULKAN_SDK`) |
| `metal,vulkan,cuda,hip` | Exactly these; the build fails if one can't be built |
| `none` | CPU only |

With no GPU backend the build stays what it was: the `cc` crate compiles ggml's core and CPU
backend, no cmake. With one, ggml's own CMake builds it (it compiles the Metal library into the
binary, Vulkan shaders with glslc, CUDA with nvcc and HIP with ROCm's clang) and every static
library is linked; cmake is then needed. `install.sh` builds on every node, so a node gets the
backends its machine has. `CUDA_ARCHITECTURES` and `AMDGPU_TARGETS` pick GPU targets for a build
that ships elsewhere.

`BRAHMA_GGML_CPU` picks the processors the CPU kernels run on. The default, `native`, is the building
machine's own, and only for a build that stays there: on a processor without the builder's
instructions it is killed. The desktop app carries two builds of `brahma-expertd`, and
`controlclient.find_binary` starts the second where `brahma_kernels::cpu::fast_ggml` says it runs.

| Value | x86-64 | ARM |
|---|---|---|
| `base` | AVX2, FMA, F16C and BMI2 (Intel since 2013, AMD since 2015) | ARMv8.2 with dotprod and FP16 (every Apple silicon Mac) |
| `fast` | also AVX-512 with VNNI | also i8mm and BF16 (Apple M2 and later) |
| `generic` | the target's own baseline | the same (the phone builds) |

#### What runs on the GPU

- `brahma_ggml_sys::backend`: the devices ggml found, weights in device memory, and graphs of the
  few ops Brahma needs (`mul_mat`, SiLU, ReLU, square, multiply, RMSNorm). On a device that shares
  the host's memory (Apple silicon, APUs) a weight is the host bytes themselves, read in place
  (`ggml_backend_dev_buffer_from_host_ptr`), so weights exist once in RAM.
- `brahma_kernels::device`: `DevMatrix` (a weight matrix on the GPU) and `DevFfn` (a SwiGLU or
  ReLU² block: products, activation and output norm in one graph). `Expert::to_gpu` adds a GPU copy
  to an expert, and `run_layer` sends every job whose expert is there (and has at least
  `BRAHMA_GPU_MIN_ROWS` rows, default 1) as one graph, one device sync, while the other jobs run on
  the CPU kernels. The graph takes the same step of many experts side by side, which a GPU runs at
  once.
- `brahma-engine`: on a GPU the fused QKV, the output projection, the LM head and every dense MLP and
  shared expert run there (`Lin::Gpu`, `Body::Gpu`). On a Mac so does a long prompt's attention
  (`attn_gpu.rs`): a pass of at least 40,960 rows x cached positions goes to ggml's Metal flash
  attention, which reads the chat's cache where it lies in memory. A pass of 32 rows or more takes
  the kernel where 64 queries share each read of the keys (`patches/metal-long-prompts.patch`). The
  `gpu_layers` example times both sides of that line, and a layer's experts. If the GPU
  can't do it, the CPU does. To compare, `BRAHMA_GPU_ATTENTION=0` keeps it on the CPU, and another
  number takes the place of 40,960. A
  decode step stays there too until its chat holds 40,960 positions. Norms, RoPE, the router (FP32) and the KV cache stay on the CPU.
- brahma-expertd puts every expert it loads on the process's GPU, and `brahma.kernels` asks
  `brahma._native` to (`gpu=True`) once `--gpu` has opened one. Its own CPU checks at startup
  (the self-check against torch, the FP32 timing) never go to the GPU.

The node's `--gpu` (`BRAHMA_GPU`, default `auto`) names it: `auto` (the best GPU, discrete before
integrated, else the CPU), `cpu`, `metal`, `vulkan`, `cuda`, `rocm`, or `<api>:<index>` (startup
fails if it isn't there). `kernels.set_gpu` sets it before any kernel is built and exports
`BRAHMA_GPU` for brahma-expertd; a process with `BRAHMA_GPU` unset (tests, tools) stays on the
CPU. Node telemetry `performance.gpu` carries the status line, for
example `metal:0 Apple M4 Max (shares host memory)`.

`--gpu-experts` (`kernels.set_gpu_experts`, default `all`) splits a MoE model's experts between the
GPU and the CPU when they don't all fit. With `auto` or a size, the node builds its experts for
the CPU, and the engine's GPU expert cache (`native/engine/src/hot.rs`) keeps device copies of the
most-routed ones. Each MoE layer counts the rows routed to every expert. `Model::rebalance(budget,
decay, max_swaps)` folds the new counts into a decayed score, keeps the best-scoring experts that
fit the budget (a copy already there wins a tie), drops the rest, and makes at most `max_swaps`
new copies. rustforward.py runs it on a background thread every 64 tokens, measuring the `auto`
budget once (free GPU memory less max(1 GB, a tenth of the card)). In `forward.rs` a layer's
local rows for cached experts go to the GPU (`device::run_ffns`) on one thread while `run_layer`
computes the rest on the CPU pool. Each output lands in its own slot, so the fixed-order sum is
unchanged. Replacing an expert (`set_expert`) drops its copy. `brahma._native.Engine` exposes
`rebalance_gpu_experts`, `seed_gpu_experts` (start from a routing profile), `expert_hits` and
`gpu_expert_stats`.

#### Formats and numbers

FP32, FP16, BF16 and the ggml block formats go to the GPU as they are. INT8 (qkern's packed blocks)
has no GPU kernel: the engine builds Q8_0 instead on a GPU, and an INT8 expert stays on the CPU.

GPUs multiply batches with FP16 activations (ggml's Vulkan and CUDA matrix kernels convert them),
so a GPU result agrees with the CPU kernels to about 1e-4 relative for FP32 weights and 3e-3 for
FP16, not to FP32 rounding, and a row's bits can depend on the batch it ran in. A GPU node therefore
reports FP16 kernels as FP16 for verification (`kernels.numeric_dtype`) and its rows as not
batch-exact (`kernels.rows_exact`), so hot-expert copies don't cut its rows across hosts.

#### Tests

`cargo test -p brahma-ggml-sys --test backend` and `cargo test -p brahma-kernels gpu_` compare every
format against the CPU on whatever GPU the machine has, and pass without one (`BRAHMA_TEST_GPU=1`
makes a missing GPU a failure). On a machine without a GPU, Mesa's software Vulkan driver
(lavapipe: `mesa-vulkan-drivers`, plus `libvulkan-dev glslc spirv-headers` to build) runs them with
`GGML_VK_VISIBLE_DEVICES=0`.

### Choosing the expert precision

`--expert-precision auto` is the default. `fp32`, `fp16`, `bf16` and `int8` force one, and
`auto-int8` is `auto` that may also pick INT8. `auto` picks the precision this way.

#### The exact kernel

The exact kernel is `kernels.exact_dtype()`:

- native FP16 when the native kernels are running with fp16 in `NATIVE_DTYPES` and the experts are
  stored in FP16 (every converted model);
- else FP32 (no native module, or `--native-kernels off`).

Native FP16 widens the FP16 file's weights in the kernel and computes in FP32, so it gives an FP32
kernel's numbers up to summation order from half the RAM. The fit test uses `ram_factor(exact)`: 1
for native FP16 instead of FP32's 2, so twice as many hosted experts fit before the short-of-RAM
comparison runs.

`kernels.numeric_dtype` makes such a node advertise `xprec` fp32 and report `ExpertResult.kernel`
as FP32, so routing and the verifier treat it as exact. This holds for a forced `fp16` too while
native FP16 applies. Telemetry `kernel_dtype` and `brahma status` still say fp16 (float16). The mesh
protocol is unchanged.

Membership views carry `xprec`, and among an expert's live copies routing keeps only the most exact
(`RoutingClient._eligible`). A hedge races only copies at least as exact as the late one
(`RoutingClient.as_exact`). A less exact copy answers only when no more exact copy is left to try,
such as after the exact host misses its deadline. A change in a member's precision starts a new
numbers generation.

The precision is chosen before the node serves its first expert call and then kept until it
restarts (`ShardNode._plan_precision`). Later placement changes only resize the cache.

#### When the hosted set does not fit

When the hosted set fits the RAM budget at the exact kernel's size, the node uses the exact kernel.
When it does not, `ShardNode._short_ram_dtype` (`PrecisionMixin` in `brahma/precision.py`) compares
candidates from measured costs:

- FP32 kernels that hold part of the hosted set and reload the rest on a miss;
- the faster of FP16 and BF16 (`kernels.bf16_cost`);
- under `auto-int8` only, INT8 when the hidden and FFN sizes are multiples of 32
  (`kernels.int8_cost`).

`kernels.precision_costs(hidden, ffn)` measures, once per expert shape per process, an FP32 row, an
FP16 row and an FP32 reload (best of 3). The FP32 reload is a read of an FP32 kernel file, which is
what a repeat miss costs (see "Expert weight files" below). The INT8 reload is likewise a
kernel-file read, and the FP16 or BF16 candidate is charged the FP32 reload. Both are timed as
kernel-file reads even with `--kernel-files off`.

Each candidate costs row + miss x reload. The miss rate assumes every hosted expert is equally
likely: miss = 1 - slots / hosted, with slots = budget / (expert MB x the precision's RAM factor, 2
for FP32).

- FP32 is chosen when its cost is no more than the half-precision candidate's.
- INT8 is chosen only when that choice costs at least 1.5 times as much (`ShardNode.INT8_GAIN`).
- A model whose hidden or FFN size is unknown gets BF16.

A model can also be stored at a ggml format (expert file versions 3 to 5: MXFP4, Q8_0, Q4_K). Its `arch.json`
names it in `expert_dtype`, and the precision settings then don't apply. When the hosted experts are over the
node's RAM budget, or the machine has a GPU, `brahma-expertd` computes from the mapped file and the system can
page it out. Otherwise it may interleave the blocks into a copy in RAM, which some CPUs compute faster.

The node logs the comparison (`node N: K experts don't fit B MB at FP32; FP32 with a partial cache
(FP32 row ... ms + M% misses x ... ms; ...)`) and keeps it as `precision_reason`, which is not in
status or telemetry.

#### Measured on Qwen1.5-MoE

Qwen1.5-MoE (hidden 2048, FFN 1408) on c7g: FP32 row 0.78-0.96 ms, FP16 row 85.9-95.2 ms, reload
about 24 ms. The reload was measured before kernel files, when a reload was a torch.load plus a
rebuild, and has not been re-measured on c7g since. Every host short of RAM picked FP32 with a
partial cache: 8 of 8 at 8 nodes, 9 of 12 at 12. None was short at 16 and 24.

In an 8-node A/B (8 new tokens), auto against forced FP16:

| Measure | auto | forced FP16 |
|---|---|---|
| Decode p50 | 1,414 ms (1.8x faster) | 2,505 ms |
| First token | 22.1 s (about 5x slower) | 4.2 s |

The prompt pass touches many more experts and misses, and the cost model counts decode rows only.
This is a partial fix. FP16-resident experts with an FP32 hot cache are the planned next step, not
yet built. Whether they still beat a kernel-file read is to be measured on a rerun of these meshes
(roadmap 5c). Sources: `bench/aws/results/qwen-*-precision.json`,
`qwen-8-ab-auto.json`, `qwen-8-ab-fp16.json`, prototype.md.

### Threads and the expert pool

Each node runs one intra-op PyTorch thread and uses its cores through a worker pool that runs a
layer's experts in parallel. Small blocks do not benefit from thread fan-out: on Granite, decoding
took 23 ms per token with 1 thread and 67 ms with 12.

The same holds for the pool:

- A batch whose experts are all in RAM and total at most 16M multiply-adds (a Granite decode step is
  12.6M) runs on one thread, back to back. Larger batches and batches with a cache miss use the
  pool.
- A second rule (`ShardNode._batched_decode`) covers a batched decode step (`--decode-batch`
  below). A batch whose items are all one row, with some expert asked for more than once and every
  expert resident as a kernel, runs back to back on one thread whatever its size. Consecutive
  one-row items of one expert run as one `ExpertKernel.rows` call with the weights pinned once
  (`_row_runs`; `_compute_run` on expert hosts, `_local_run` for the token node's own batch). On
  the pool the many small calls contended for the GIL. The rule applies on expert hosts
  (`DispatchExpertBatch`) and, under `--expert-parallel auto`, to the token node's own batch.

Batches take their compute slots as one unit, which removed a deadlock with several concurrent
chats. Compute slots per batch are min(items, cores), and kernel threads come from
`--torch-threads`.

A node accepts a batch's hosted experts together (`ShardNode._admit`), for `DispatchExpertBatch`
and for the token node's own batch (`run_local_batch`). brahma-expertd does the same (see
[Batch admission in brahma-expertd](#batch-admission-in-brahma-expertd)). While any peer's
`DispatchExpertBatch` is queued or computing (`remote_batches`), `_inline_ok` is false, so the
node's own expert batch never runs inline on the event loop that the peer's reply needs.

The event-loop probe (`brahma/loopprobe.py`, `LoopProbe`, 27 November). The Rust fan-out's expert
calls, a port's expert math and a prompt pass's attention all take threads from the event loop's
default executor (`asyncio.to_thread`). If calls that wait on other nodes hold those threads while
the work that would answer them queues behind, nodes wait on each other until a deadline breaks
it. A task started with the node times a 100 ms sleep over and over and samples the executor's
queue. Telemetry `performance.loop`: `lag_ms_p50`, `lag_ms_p99` (over the last 3,000 samples,
about 5 minutes), `lag_ms_max`, `executor_queue`, `executor_queue_max`, `executor_threads` and
`executor_max_workers`. `reset_stats` clears it. With each node's executor capped at 4 threads
(`bench/flat_mesh.py --executor-threads 4`, 4 nodes on one Mac, every node an entry), the queue
reached 10 on the code before PR 277 and 3 with PR 277 and its follow-ups
(performance.md).
Test: `tests/test_loopprobe.py`.

### The first chat after a start

A person judges a node by its first reply, and a node that has just started has a lot of its own
work to do. These rules keep that work out of the reply's way:

- **No hashing at start.** An expert stored in blocks is hashed when it is opened only if the
  release names its digest. Otherwise that waits until a peer pulls the file
  (`ExpertWeights::file_digest`). Hashing Marco-Nano's 8 GB took every core for about 10 s.
- **Loading gives way.** brahma-expertd opens the hosted experts on every core, in batches of 256
  that serve as soon as they are open. While a reply or a read-ahead runs the loaders wait, at most
  10 s a batch, so a node that is never quiet still loads. Experts the reply needs before they are
  loaded are read from the model's files (`control.rs` `load`, `host`).
- **Files are read ahead of use.** Experts over the RAM budget run from their mapped files. After a
  load, and once the chats are open, one thread reads those files into the file cache in load order,
  up to 80% of the memory that is free (`warm_mb`, `control.rs` `warm_files`).
- **The model's graph waits.** `brahma run` passes `--model-graph-quiet 45`: the graph of section 2
  is built once no chat has run for 45 s. `status` answers `chatting` for it
  (`Coordinator._chats_quiet`).
- **A restart takes its experts back in one order.** The routes on disk still list the node, which
  starts out holding nothing. `coord_assign` tells it to hold those experts again
  (`placer.rs` `assign_all`). Before, the routes lapsed and came back as one re-home each: 6,496 for
  Marco-Nano, at about 30 a second.

#### Starter blueprints

The empty chat offers three starters, and a small ball beside the microphone and speaker turns up eight more ideas
(`native/dataplane/src/pages/starters.json`). `brahma/blueprints/<model>.json` says which experts
answer them, and a node without a routing profile of its own loads its experts in that order, the
most used first (`brahma/blueprint.py`, `ExpertServer.sync`). On a Mac whose GPU can't hold every
expert, the order also decides which ones get a GPU copy.

The file is a routing profile (version 1) with a list of concepts:

| Key | Value |
| --- | --- |
| `version` | 1 |
| `model`, `layers`, `experts` | The model's name and shape. A node uses the file only when all three match |
| `freq` | `"<layer>.<expert>"` -> routed calls, summed over the ideas |
| `share` | The share of a concept's calls its experts take in every layer (0.95) |
| `concepts` | `{"concept": title, "experts": [hex, ...]}`, one number a layer. Bit `e` is expert `e`, so concepts combine with an OR |

Nothing is trained: the model answers each idea a few times and the routed calls are counted. No
reply is kept. Record a model again when the ideas change (`tests/test_first_chat.py` checks the
titles):

```sh
cd native && cargo run --release -p brahma-engine --example blueprint -- \
  <model dir> dataplane/src/pages/starters.json ../brahma/blueprints/<model>.json 2 200
```

It also prints how much of a fresh answer, one left out of the file, each concept's experts cover.
Marco-Nano spreads its work widely: 95% of an idea's calls take about three quarters of its 6,496
experts, and the most used half take about three quarters of the calls.

First chat of a new install, asked the moment the page is up (Marco-Nano Q8_0, 4 vCPUs, 16 GB, no
GPU, files not in memory, 24 December): first word 8.7 s before these rules and 0.8 s with them, 3.5
and 13.8 tokens/s. After a restart: 2.6 s and 0.7 s, 7.0 and 14.9 tokens/s. The blueprint's order
alone made no clear difference, also with 6 GB of RAM (4.2 s either way; 5.6 against 5.1 tokens/s,
one run each).

### Performance options

These are `python -m brahma.node` flags. The same keys in `~/.brahma/config.json` are passed to
the installed node only when present; `brahma init` keeps them but sets none. Numbers are from one
busy MacBook, Granite unless noted (prototype.md, 2026-11-11 perf). Each option's
full behaviour and measurements follow the table.

| Option | Default | What it does |
|---|---|---|
| [`--local-fast-path on\|off`](#--local-fast-path) | on | The token node's own experts skip protobuf |
| [`--expert-replicas N`](#--expert-replicas) | 0 (auto: 1, or one per zone while members are far; [mesh profile](#mesh-profile)) | N copies of each expert on distinct LAN hosts |
| [`--hot-expert-copies N`](#--hot-expert-copies) | 1 (off) | N copies of the busiest experts; answers do not change |
| [`--expert-precision auto\|auto-int8\|fp32\|fp16\|bf16\|int8`](#--expert-precision) | auto | Expert kernel precision |
| [`--native-kernels auto\|on\|off`](#--native-kernels) | auto (`BRAHMA_RUST_KERNELS` when set) | Brahma's Rust expert kernels |
| [`--dense-precision auto\|fp32\|bf16\|int8`](#--dense-precision) | auto | Precision of the token node's dense parts |
| [`--torch-threads N`](#--torch-threads) | 1 | Intra-op threads per matmul |
| [`--dense-threads N`](#--dense-threads) | 0 (auto) | Torch threads for a long prompt pass's dense parts |
| [`--expert-parallel auto\|serial\|pool`](#--expert-parallel) | auto | Whether a batch's local experts run back to back or on the pool |
| [`--inline-compute auto\|off`](#--inline-compute) | auto | Runs a one-row decode step's work on the event loop |
| [`--precision-mode default\|full`](#--precision-mode) | default | `full` sets FP32 everywhere |
| [`--max-sessions N`](#--max-sessions) | 0 (auto) | Chats this node runs at once |
| [`--decode-batch on\|off`](#--decode-batch) | on | Steps all decoding chats through each layer together |
| [`--speculate on\|off`](#--speculate) | on | Prompt-lookup speculation for a lone decoding chat |
| [`--speculate-chats N`](#--speculate-chats) | 1 | Speculate while at most N chats are active |
| [`--mtp auto\|on\|off`](#--mtp) | auto | Guesses from a model's own multi-token prediction head (Qwen4) |
| [`--prefix-cache-mb MB`](#--prefix-cache-mb) | 2% of this machine's RAM (256 to 2048 MB; 0 MB = off; a negative value counts as 0) | RAM cache of a chat's fixed prompt prefix K/V |
| [`--context-mb MB`](#--context-mb) | a quarter of this machine's RAM (0 = the model's own window) | The most RAM one chat's K/V may take |
| [`--knowledge-inject on\|off`](#--knowledge-inject) | off | Sends facts read from a document in its place |
| [`--load-fallback on\|off`](#--load-fallback) | on | Runs a waiting chat on a smaller model |
| [`--fallback-wait-ms MS`](#--fallback-wait-ms) | 2000 | How long a chat waits before it may fall back |
| [`--fallback-model NAME`](#--fallback-model) | none (the smallest model) | The model busy chats fall back to |
| [`--extra-model DIR`](#--extra-model) | none (repeatable) | Another model served beside `--model-dir` |
| [`--orchestrator on\|off`](#--orchestrator) | on | Picks a model per chat |
| [`--read-ahead on\|off`](#--read-ahead) | on | Prefills the draft while you type |
| [`--prompt-chunk-ms MS`](#--prompt-chunk-ms) | 250 | Schedules prompt passes when chats share a token node |
| [`--chat-placement on\|off`](#--chat-placement) | on | Runs a new chat on a less busy LAN member |
| [`--token-routes on\|off`, `--token-routes-mb MB`](#--token-routes-and---token-routes-mb) | off, 16 | Warms the experts a token id is likely to need |
| [`--decode-wan never\|allow`, `--zone-rtt-ms MS`](#--decode-wan-and---zone-rtt-ms) | never, 5 | Keeps decode steps off WAN links |
| [`--local-chats on\|off`](#--local-chats) | on | A node that holds the whole model computes its own chats' experts itself |
| [`--far-ms MS`](#--far-ms) | 20 | Skips far expert copies when a nearer one exists |
| [`--latency-model auto\|on\|off`](#--latency-model) | auto | Learned path latency for routing and hedging |
| [`--replica-zones auto\|same\|spread`](#--replica-zones) | auto (spread while members are far, under an exact LAN wire; [mesh profile](#mesh-profile)) | Where expert copies go across zones |
| [`--wire-policy hybrid\|fp16\|int4\|fp32\|auto`](#--wire-policy) | auto | Encoding of activations between nodes |
| [`--expert-frames on\|off`](#--expert-frames) | off | Sends a host's rows for a layer as one tensor |
| [`--prefill-compress off\|int8\|fp8`](#--prefill-compress) | off | Narrower encoding of a long prompt's rows on slow LAN links |
| [`--prefill-compress-links board\|lan`](#--prefill-compress) | board | The links `--prefill-compress` acts on: between boards, or every LAN link |
| [`--kernel-files on\|off`](#--kernel-files) | on | Writes built FP32 and INT8 kernels to `<eid>.<fp32\|int8>.kernel` |
| [`--routing-stats on\|off`](#--routing-stats) | on | Records which experts each token's router picked |
| [`--graph-placement on\|off`](#--graph-placement) | on | Co-activation placement |
| [`--graph-objective hosts\|pairs`](#--graph-objective) | hosts | What co-activation placement minimises |
| [`--link-adapt on\|off`](#--link-adapt) | on | Zones' layer shares follow their measured links |
| [`--graph-moves-per-tick N`](#--graph-moves-per-tick) | 4 | Co-activation and zone moves per control-loop tick |

#### `--local-fast-path`

`on|off`, default on. The token node's own experts skip protobuf. Rows are rounded to FP16 both
ways as an FP16 link would, so the local copy and a copy reached over FP16 (same board, or
`--wire-policy fp16`) give bit-identical answers. A copy reached over INT4 would not.

Fast-path batches are not counted in `bytes_by_encoding` or `bytes_by_link`.
`performance.local_fast_bytes` gives their FP16-equivalent payload (turn the fast path off for the
old byte counts).

Measured:

| Setup | Before | After |
|---|---|---|
| Fast path and single-thread rule together, `sim/vertex_shard_benchmark.py`, local, p50 | 51 ms/token | 43 ms/token |
| Same, shards | 64.5 | 57.5 |
| Same, one in-process node hosting every expert | 47-48 ms | 33-34 ms |
| Fast path alone, 2 processes, 1 chat | 46-47 ms | 45-46 ms |
| Same, 2 chats | 64-67 ms | 57-58 ms |
| Same, 4 chats | 22.3-22.8 tokens/s | 26.7-28.5 tokens/s |

#### `--expert-replicas`

`N`, default 0 (auto: the [mesh profile](#mesh-profile)'s count, 1 unless members are far). The
coordinator places N copies of each expert on distinct LAN hosts.

- Under the `hybrid` (and `int4`) wire policy, copies go on the primary's board only, so every copy
  is reached with the same encoding. Under `fp16`, same board first, then others.
- A host qualifies while its count stays within the experts its RAM holds at FP32 (`max_experts`).
- Never on federated peers, and an edge-layer copy never on a node privacy does not trust (a far
  site's keyless LAN member).
- After a join or departure, missing copies are pulled from a live one. A LAN node that joins takes
  over one copy of each expert whose ring home it now is (same board and room rules; the copy count
  stays N).
- Replicas are never retired, and reconcile/migration still skip multi-host experts.
- Copy placement is not resized when a node's precision changes.

Measured: neutral on a healthy mesh (1 chat 42-43 to 43-45 ms, 2 chats 58-59 to 59-61 ms). With
hedging it cuts the slow-host tail (§5).

#### `--hot-expert-copies`

`N`, 1 to 8, default 1 (off); config `hot_expert_copies`. Extra copies of the experts that fire on
at least half of their layer's tokens (`Coordinator.HOT_SHARE`, 0.5). Answers do not change.

- Every `graph_interval_s` (120 s) the coordinator gathers the routing statistics (expert ids and
  counts only) and, once they hold `graph_min_tokens` tokens, marks the hot experts
  (`refresh_hot` in `native/dataplane/src/coordinator/graph.rs`). The `hot_replicas` control op runs it now, and `force` skips the
  token minimum. `copies_wanted` gives a hot expert max(`--expert-replicas`, N) copies, placed by
  the same `replica_targets` rules and pulled by `top_up_replicas`.
- A copy stays once made: an expert that cools keeps its copies.
- Decode steps use the copies as any replica (load-aware choice and hedging). On a prompt pass,
  `HFEngine._split_rows` cuts one expert's rows into one piece per copy, each at least
  `SPLIT_MIN_ROWS` (64) rows and whole wire encoding groups, and joins the replies in order. It
  cuts only when every copy advertises `xrows` and all copies are reached with the same wire
  encoding, so the joined result is the uncut call's bit for bit. Never on a prefill partial pass
  (`run.partial`), and never while privacy accounting is active.
- `xrows` is `kernels.rows_exact`: true for the Rust FP32, FP16 and BF16 kernels while they
  take every call, the default. False when large calls are handed to BLAS GEMM
  (`BRAHMA_NATIVE_GEMM_ROWS` set to `auto` or a row count, see "Where the node uses them"), and
  for torch's FP32 GEMM (Accelerate on macOS), INT8 and MLX; decode still uses the copies then.
  The BLAS GEMM is not row-exact on either OS: on 25 November, torch 2.15 on macOS (Accelerate)
  and on Linux aarch64 gave some rows different last bits when a Granite expert's 1,031 rows were
  cut into three pieces at 8 threads, in FP32, FP16 and BF16, and on smaller pieces in some of
  them. A node advertises `xrows` only with the flag above 1, and again when its precision
  changes (`PrecisionMixin`).
- Telemetry: `performance.rows_by_host`, the expert rows the token node sent to each host.

Measured on Granite, 8 and 24 AWS machines, N = 3 (74 extra copies of 37 experts, 222 MiB): first
token on an 8,000-token prompt 112.6 to 74.6 s at 8 and 91.6 to 68.9 s at 24, 2 chats on every
one of 24 machines 181.3 to 210.8 tokens/s, every reply identical. 16 chats through one entry
fell 11% with a 56-74% worse p99, unexplained, so it stays off by default
(results). Those runs cut
prompt rows across copies (15,360 split rows) on Rust kernels taking every call, which is the
default. With the BLAS hand-over on, prompt rows are not cut. A second test on 24 November, 7
c7g machines on code with the prompt-pass changes of 0.5.1130b, found no long-prompt gain: 30.8 s
against 30.1 s to the first token of an 8,000-token prompt, with rows cut by default as above
(raw runs `bench/aws/results/ghl-7-*`, PR #254).
The 24-machine gain with chats on every machine was not measured again.

#### `--expert-precision`

`auto|auto-int8|fp32|fp16|bf16|int8`, default auto. Expert kernel precision
([Choosing the expert precision](#choosing-the-expert-precision)).

- `auto` uses the exact kernel (`kernels.exact_dtype`) when the hosted experts fit the RAM budget
  at its size: native FP16 (FP16 weights in FP32 arithmetic, RAM factor 1) when the native kernels
  run fp16 and the experts are FP16-stored, else FP32 (RAM factor 2).
- Otherwise it compares, from per-host measured kernel costs, FP32 with a partial cache (misses
  reload) against the faster of BF16 and FP16 (`kernels.bf16_cost`, `precision_costs`).
- `auto-int8` also allows INT8 when the shapes allow and it is 1.5 times faster
  (`kernels.int8_cost`).
- On a node without Brahma's Rust kernels running, the FP16 candidate is the faster of torch FP16
  and qkern's C FP16 kernel (`kernels.f16_native`).
- BF16 and FP16 kernels use half the RAM and read half the bytes.
- A native FP16 node advertises `xprec` fp32 (`kernels.numeric_dtype`).

Measured: Confidential technical document, mothership chapter. Native FP16 as the exact kernel: see
`--native-kernels`.

#### `--native-kernels`

`auto|on|off`, default auto (`BRAHMA_RUST_KERNELS` when set). Brahma's Rust expert kernels
(`brahma._native`, [Native kernels](#native-kernels) above). Config key `native_kernels`. Telemetry
`performance.native_kernels`.

| Mode | Behaviour |
|---|---|
| `auto` | Uses them when they import and pass the startup check, else the torch/qkern kernels |
| `on` | Refuses to start without them (`RuntimeError: --native-kernels on, but the native kernels are unavailable: <status>`) |
| `off` | Never uses them |

Measured on an Apple M4 Max, Granite 3.1 1B-A400M, one node process. Tokens/s, torch to native at
the same dtype:

| Dtype | 1 chat | 4 chats |
|---|---|---|
| FP16 | 44.6 to 57.8 | 49.8 to 78.4 |
| BF16 | 35.8 to 56.7 | 38.4 to 77.7 |
| INT8 | 59.1 to 63.3 | 68.1 to 84.6 |
| Torch FP32 (the old auto) | 29.8 | 34.4 |

Greedy text against torch FP32, 8 prompts (`bench/native_greedy.py`): native fp32, fp16 and bf16 8
of 8, native int8 6 of 8 (torch int8 6 of 8), `bf16-mmla` 5 of 8 (torch BF16 7 of 8). Not measured
on Linux, x86, Graviton or a multi-machine mesh
(prototype.md).

#### `--dense-precision`

`auto|fp32|fp16|bf16|q8_0|int8|q6_k|q5_k|q4_k`, default auto: q8_0 for MiniCPM5, fp32 for every
other model. For real models, the precision of the
token node's dense layers in the Rust engine (`rustforward.py`, `native/engine`): attention
projections (Q, K and V fused into one matrix), output projection, shared expert, dense MLP
layers and LM head, chosen at load.

- Norms, router, shared-expert gate, DeltaNet gates and residual stay FP32.
- A matrix whose shape doesn't fit the format's blocks (int8 needs rows in groups of 4, the ggml
  formats inputs in whole blocks) is kept at q8_0 or FP32; the load log names each one.
- Anything below FP32 changes the numbers slightly, so greedy text can differ from an FP32 node.

Measured, real Qwen3-30B-A3B on one r7g.4xlarge (q4_k experts), one chat: FP32 79 ms a token,
int8 55, q8_0 54, fp16 71; the Python pass this engine replaced took 102 at int8.

#### `--torch-threads`

`N`, default 1. Intra-op threads per matmul.

- 0 = the measured thread knee, less one on hosts with more than two (`brahma/node.py`
  `matmul_threads`), so the event loop (gRPC server, beacons, expert replies) keeps a core. With
  every core on matmuls, 4-core hosts in a 24-node mesh answered expert calls too late and peers
  gave up. The knee: [Settings from measured hardware](#settings-from-measured-hardware).
- More threads help a host whose per-core memory bandwidth limits a decode step. On some x86 hosts
  they contend with the node's own threads and slow it.
- It now also sets the threads of the native INT8 and FP16 expert kernels (the qkern worker pool,
  `qkern._threads()`).

Measured, INT8 expert kernel, M4 Max (`bench/expert_rows.py`): one Qwen row 0.146 ms on 1 thread
and 0.086 ms on 4 (main 68466d1: 0.146 on 4, since its INT8 SwiGLU ignored the count); 125 Qwen
rows 2.07 ms on 1 thread and 1.38 on 4.

#### `--dense-threads`

`N`, default 0 (auto). Threads of the token node's Rust engine, for prompt passes and decode steps
alike; clamped to 0-64. The engine has its own thread pool, so torch's count is left alone.

- Auto is `matmul_threads()` (the measured thread knee, less one above two), except on emulated
  nodes, where auto leaves the count alone.
- The engine gives identical bits at any thread count (`tests/test_rust_engine.py`).

#### `--expert-parallel`

`auto|serial|pool`, default auto. A batch's local experts:

- `auto` runs them back to back when small (the single-thread rule in
  [Threads and the expert pool](#threads-and-the-expert-pool)) or when `--torch-threads` gives each
  matmul several threads (pool workers times threads oversubscribed the CPU), and on the expert
  pool otherwise. `auto` is also serial for a batched decode step's batch (the second rule there).
- `serial` and `pool` force one or the other. With `pool`, each expert's run of one-row items is
  still one pool task.

Measured: as above.

#### `--inline-compute`

`auto|off`, default auto. A decode step's serial local expert batch runs on the event loop instead
of a worker thread (no hand-off; `off` restores the hop).

- Not used under emulation. `--expert-parallel pool` turns off only the inline local expert batch.
- Each layer's remote expert batches are sent before the node's own, so local compute overlaps the
  round trips.
- A layer whose experts are all hosted on this node skips routing and hedging and runs as one local
  batch (not under privacy accounting or `--local-fast-path off`).
- No local expert batch runs inline while a peer's batch is queued or computing on this node
  (`remote_batches`).

Measured: as above.

#### `--precision-mode`

`default|full`, default default. `full` sets `--expert-precision fp32`, `--dense-precision fp32`
and `--wire-policy fp32` together. It gives the same greedy text as a single-process FP32 run on any
mix of CPUs, at a speed cost on hosts with fast BF16.

Measured: as above.

#### `--max-sessions`

`N`, default 0 (auto). Chats this node runs at once; more wait their turn at the entry (auto: 4 per
logical core, at least 8).

Measured: as above.

#### `--decode-batch`

`on|off`, default on. The token node steps all of its decoding chats through each layer together
(`hfengine.DecodeBatcher`, `RustForward.decode_batch`).

What one step batches: the whole step is one engine call. Each dense matrix is read once for
every chat's row, and each layer's expert rows from every chat go out in one executor call (one
item per chat and expert, sorted by expert so a host computes an expert's rows back to back).
Attention and the KV cache stay per chat.

Same bits as alone. The engine computes each row as that chat's one-row pass computes it, so every
chat's logits and greedy or seeded text are bit for bit what it gets alone
(`tests/test_decode_batch.py`, at every dense precision).

Timing. A step waits for every decoding chat, at most 2 ms (`WAIT_S`) after the first. A chat
decoding alone runs the same engine call with one session.

Who joins:

- With `--speculate on`, while at most `--speculate-chats` chats are active on the node, a local
  chat without the probe runs a speculative pass instead whenever prompt lookup finds a guess (next
  option), and leaves the batch for that pass.
- Only chats in `local` mode without the activation probe join. The probe is on when the request
  asks for it or while a live activity view, `/api/activity`, is open. So a chat with the probe on
  decodes alone.
- Prefill is never batched.
- A chat that ends or is cancelled leaves the batch without stopping the others. An error in a
  batched step fails every chat in that step.

Isolation. The batcher runs in an empty context, so no chat's privacy setting reaches another's
items: privacy routing, hedging, accounting and traces stay per chat. The executor contract is
`executor(layer, {key: rows})`, where a key is an expert index or, in a batched step, `(expert,
chat)` (`hfmoe.expert_of` gives the expert). `HFEngine.executor` takes per-chat dicts of traces and
`RequestPrivacy`, and every item is routed, hedged, recorded and traced for its own chat.

Telemetry `performance.decode_batch`: `on`, `steps`, `batched_steps`, `max_rows`, `mean_rows`,
`decoding`.

Measured: `bench/results/decode-batch-local-2026-11-15`.

#### `--speculate`

`on|off`, default on. Real models (`HFEngine`), local sessions only.

When it runs. When at most `--speculate-chats` chats are active on the token node
(`HFEngine.active_sessions`, which also counts chats still in prefill), a decoding chat without the
activation probe guesses its next tokens by prompt lookup.

The guess. `Drafter` (native/engine/src/draft.rs) finds the latest earlier occurrence of the chat's last 3, then
2, tokens in its prompt and reply so far (an n-gram index updated as tokens are kept). The tokens
that followed it are the guess.

The pass. The next token and the guesses go through every layer in one engine call (`Session.decode_rows`
-> `RustForward.decode_rows`). One executor call per layer carries every position, keyed `(expert,
position)` so each row is computed as its own one-row call, and logits come back for every
position, bit for bit what one-token steps give. On a hybrid model the engine records each
position's DeltaNet inputs, so rejected guesses can be rewound (`Model::truncate`).

Judging. `speculate.judge` checks the guesses left to right.

- Greedy keeps a guess only when it is the argmax and emits the argmax at the first miss, so greedy
  text is identical to one-token decoding.
- Sampled keeps a guess with probability p(guess) under `Sampler.distribution` (what `Sampler.sample` draws
  from: repetition penalty, temperature, top-k, top-p; both go through the new `_nucleus`, and
  `sample()`'s draw is unchanged). On a miss it draws from p with the guess removed, so each token
  keeps its distribution. But the same seed gives different text than with speculation off.
- Rejected positions leave the KV cache (`KVCache.truncate`, `Session.truncate`).
  `Session.truncate` and `Session.decode_rows` raise on a sharded session.

The guess count adapts (`speculate.Window`): it starts at 3, goes +1 after a pass that kept every
guess and -1 after a pass that kept none, within 1 to `MAX_DRAFT` 6, never past max_new. So a pass
yields 1 to k+1 tokens. With no match the step is an ordinary one-token step (batched with other
chats when there are any). A chat leaves the decode batch for a speculative pass.

No speculation with the probe on (the request asks for it, or `/api/activity` is open when the chat
starts).

Privacy. A pass is one `RequestPrivacy` step of routed x positions rows (`priv.begin_step`). So
`--max-operator-share` caps an operator's share of the whole pass's routed rows, not of each
position's.

Token events. A pass's mesh trace (`calls`) goes with its first token. Each token's `ms` and
`token_latency` entry is the pass time split evenly over the tokens it produced.

Telemetry `performance.speculate`: `on`, `chats`, `passes`, `plain_steps` (decode steps run without
guessing because more than `--speculate-chats` chats were active), `drafted`, `accepted`,
`acceptance`, `tokens_per_pass`, `draft_lengths`.

Measured (`bench/results/speculate-local-2026-11-16`):
Granite 3.1 1B-A400M, 3 node processes on one shared M4 Max, 1 chat, greedy, 64 tokens.

| Prompts | Setup | Off | On |
|---|---|---|---|
| Context prompts (`sim/perf_benchmark.py --prompt-set context`) | Loopback | 18.6-20.9 tokens/s | 25.3-25.7 tokens/s |
| Context prompts | 5 ms added to every expert call to two of the three nodes, p50 per token | 194-198 ms | 110-116 ms |
| Default prompts (free text) | | Unchanged | Unchanged |

Same greedy text in every run. Not measured: a real network, sampled text.

#### `--mtp`

`auto|on|off`, default auto. Models whose folder has `mtp.safetensors` (Qwen4), with `--speculate on`.

Qwen4 is trained with a multi-token prediction head: one more decoder layer that reads what the model's
layers left at a position and the token that came next, and guesses the token after it. The head uses the
model's embedding and LM head, and keeps its own keys and values (`native/engine/src/mtp.rs`).

- Prompt lookup guesses first, since its guesses cost nothing. The head guesses when lookup finds nothing.
  Both are judged the same way, so a reply's text is the same with the head on or off, for the same seed too.
- The head guesses 1 to 3 tokens a pass, starting at 2, up after a pass that kept all of them and down after
  one that kept none.
- The head's experts are held on the token node and never asked of another node. The model's own experts run
  wherever they are placed, so on a mesh each guess kept saves a round of network calls.
- The head's rows for a prompt are computed after the first token, so the head doesn't delay it. While chats are
  batched a chat's head falls behind; past 256 positions it catches up, or the chat goes on without it.
- Chats with images and chats with the activation probe go without the head.

`auto` measures. The node times 16 decode steps with the head and 16 without, guessing time included, and
runs the faster way. It tries the other way again after 256 steps, then less often while the answer stays the
same (up to 8192). `on` always uses the head, `off` never loads it.

The token loop's stats (`Generator::stats`) have `mtp` (`on`, and `ms_per_token` and `steps` for each way) and
`spec.mtp` (`drafted`, `accepted`).

`mtp.safetensors` (metadata `format: brahma-mtp-v1`) is optional: a folder without it runs without the head, and
a node that doesn't know the file ignores it. It holds the layer under the dense file's names (`L0.*`,
`mixer.*`), the projections and norms that pair a position with its next token (`mtp.*`), and the layer's
experts stacked, `experts.gate_up` and `experts.down`, as FP16 or in Q8_0 or Q4_K blocks (`expert_dtype`). A
signed release lists the file, so a changed one stops the model from loading.

Measured on Qwen4-35B-A3B on 24 December 2026: experts in Q4_K, dense layers in int8, KV cache in FP16, prompt
lookup on in every run, one chat, greedy, AWS `ml.r7i.8xlarge` (32 vCPUs, no GPU). Each figure is the median of
one run's short chats, 200 tokens each.

| tokens/s | head off | head on | `auto` |
|---|---|---|---|
| reply, one machine | 9.4 | 11.7 | 11.4 |
| reply, two machines | 7.4 | 10.1 | not run |
| prompt of 549 tokens, one machine | 22.5 | 22.4 | 22.9 |
| prompt of 549 tokens, two machines | 18.5 | 19.6 | not run |

The texts were the same in every run. The model kept 65% of the head's guesses. A second model in memory isn't
needed: the head's file is 0.56 GB. Not measured on a GPU or a Mac.

The same machine and settings, before and after preparing int8 inputs with AVX2 on every core (one machine):

| tokens/s | head off | head on |
|---|---|---|
| reply, before | 9.4 | 10.7 |
| reply, after | 12.2 | 18.5 |
| prompt of 550 tokens, before | 20.1 | 20.1 |
| prompt of 550 tokens, after | 52.0 | 53.0 |

These are one pass of three short chats each, so the head's gain varies with the texts. The "after" build also
approximated the gates' sigmoid and summed some norms in another order, which changed the wording of replies. The
code now computes the same bits as before (checked on a four-layer random model of Qwen4's width, FP32 and int8, 4
and 32 threads). Its speed on the full model is not measured yet; on 4 cores that small model reads a 256-token
prompt 1.5 times as fast.

#### `--speculate-chats`

`N`, default 1. Speculate while at most N chats are active on this node. The node clamps N to 1-64.
The `speculate_chats` config key accepts a whole number from 0 to 64 (0 becomes 1). With more
chats, decode steps are batched (`--decode-batch`). With N > 1, each chat speculates in its own
passes, and those passes do not share trips with the batch.

Measured: not measured with N > 1.

#### `--context-mb`

`MB`. Default: a quarter of this machine's RAM. The most one chat's attention keys and values may take,
stored as `--kv-cache` (fp16 by default). A model's context window on this machine is its own
(`max_position_embeddings`) or what this holds, whichever is less, and never under 4,096 tokens for
lack of memory. 0: the model's own window.

| Model | Its window | Bytes per token, fp16 | The whole window |
|---|---|---|---|
| MiniCPM5 15B | 524,288 | 28,672 | 14.0 GiB |
| Marco-Nano | 32,768 | 114,688 | 3.5 GiB |
| Qwen4-35B-A3B | 1,048,576 | 26,880 (17,280 with q8_0) | 26.3 GiB (16.9 with q8_0) |

A chat longer than the window goes to the model without its oldest turns (`chat/window.rs`): whole
turns, down to half the window, so the cut moves rarely and the turns after it stay in the prefix
cache. System messages and the last turn always stay. A last turn that is too long by itself is
refused with both numbers.

#### `--prefix-cache-mb`

`MB`. Default: 2% of this machine's RAM, clamped to 256 to 2048 MB (512 when the RAM can't be
read); 0 MB = off, and a negative value counts as 0. Real models: the token node keeps a copy of
the attention K/V for a chat's fixed prompt prefix, and starts the next request from a copy of it
(`PrefixCache` in `native/engine/src/gen.rs`).

The fixed part. When a request's fixed part is not already stored, the prompt runs in two chunks:
the fixed part (after any reused positions), then the rest. The fixed part is the system messages,
the attachment and connector blocks at the start of the latest user message (up to the last
`</attachment>`), and the earlier turns.

- It is found by encoding the messages with the latest question replaced by two different words, and
  taking the token prefix all three encodings share. So it does not depend on the chat template. If
  encoding fails, the fixed part counts as 0.
- It is computed off the event loop (`asyncio.to_thread`). Its two variant encodings are memoized
  per conversation-so-far (`HFEngine._fixed_part`, `prefix_cache.fixed_key`, a sha256 key, 32
  entries, least recently used), so the next question in a chat runs no template.

Lookups. A lookup takes the longest common token prefix with a stored snapshot. It may cover only
part of one, for example the same instructions with different knowledge. It never covers the
prompt's last token (it stops at least one short), so the logits come from a freshly computed
token. Prefixes under 32 tokens (`MIN_TOKENS`) are neither stored nor reused.

Entries.

- At most 64 entries, evicted least recently used past the budget. The last chat larger than the whole
  budget stays beside them, so a long chat isn't read again on every turn, and a short request that runs
  beside it (an agent's title request) doesn't drop it. The cache takes at most `--prefix-cache-mb` plus
  one chat (`--context-mb`).
- `wants()` refuses a prefix whose p × `bytes_per_token` (2 × layers × kv_heads × head_dim × 4)
  exceeds the budget, so it is neither split off nor snapshotted.
- A snapshot that extends an entry in the same scope replaces it, and one already covered is
  skipped. So a follow-up turn's longer prefix supersedes the previous turn's.
- All entries are dropped when the model's forward changes.
- Snapshots live in the token node's RAM.

Scopes. Entries are scoped by (account, privacy mode, numbers generation), and lookups never cross
scopes. So time to first token cannot tell one account whether another sent a prompt.

- The numbers generation, `ShardNode.numbers_gen`, is bumped when this node's kernel precision
  changes in the precision re-plan, and when the mesh's members or their boards change
  (`_note_numbers` on each view).
- The cache is bound to it with `PrefixCache.bind(fwd, gen)`, so a change drops every snapshot, and
  `add(..., generation=)` rejects one finished under an older generation.
- Known limit: a remote host's own precision re-plan is not seen, because nothing on the wire
  carries it.
- `/api/chat` passes the signed-in account id, or `owner` for the 127.0.0.1 page.

Telemetry `performance.prefix_cache` (null when the engine has none): `enabled`, `entries`, `mb`,
`budget_mb`, `hits`, `misses`, `stores`, `evictions`, `tokens_reused`, `tokens_reused_ahead` (of
those, from read-ahead snapshots), `longest`.

Measured: Granite, in-process, a 1,877-token prompt with 1,865 fixed tokens. Time to first token
went from about 2.3 s to about 0.22 s on a hit (medians of three runs on an Apple M4 Max, 4 torch
threads; results),
with identical greedy text. That snapshot is 175 MB, so the default holds two of that size.

#### `--knowledge-inject`

`on|off`, default off. With knowledge on: facts already read from an attached document
replace it when they cover every content word of the question. It changes answers and loses facts
([knowledge.md](knowledge.md#compact-context)).

Measured: 24 questions. 22 were right with the document and 22 with the flag. The facts held 4 of
the answers.

#### `--load-fallback`

`on|off`, default on. Several models: a chat still waiting for its model's slot after
`--fallback-wait-ms` runs on a smaller model this node serves, if that model has a free slot
([Load fallback](#load-fallback)). Config key `load_fallback`.

Not measured on real models.

#### `--fallback-wait-ms`

`MS`, default 2000. How long a chat waits for its own model's slot before it may run on a smaller
model, from 0 to 600000. Config key `fallback_wait_ms`.

Not measured on real models.

#### `--fallback-model`

`NAME`, default none (the smallest model). The model busy chats fall back to. It is used only when
it is smaller than the model asked for. Config key `fallback_model`.

Not measured on real models.

#### `--extra-model`

`DIR`, default none (repeatable). Real models: another converted model this node serves beside
`--model-dir`, with its own token engine in the same expert cache and RAM budget
([Several models](#several-models-on-one-node-and-one-mesh)). config.json `extra_models` (a list)
passes it. Refused on a node that checks signed releases.

Measured: results.

#### `--orchestrator`

`on|off`, default on. Real models, several models: pick a model per chat that names none, during
read-ahead and at Send ([Orchestrator v1](#orchestrator-v1)). Off: the primary model unless the
chat names another.

Measured: granite-1b + Qwen1.5-MoE-A2.7B on one M4 Max node (one 6 GB expert cache), TTFT with the
pick made during read-ahead vs at Send, same greedy text
(results):

| Prompt | Model | Pick during read-ahead | Pick at Send |
|---|---|---|---|
| Code | Qwen | 8.2 s | 14.3 s |
| Math | Qwen | 9.6 s | 15.9 s |
| Chat | granite | 0.16 s | 1.0 s |

#### `--read-ahead`

`on|off`, default on. Real models.

What the page sends. The chat page sends its draft to `POST /api/read_ahead` when typing pauses
(700 ms) and once an attachment is read, in `/api/chat`'s body shape. It also resends 700 ms after
an attachment is removed, and 300 ms after its own reply ends if the composer has text. It retries
a `busy` answer every 1.5 s (up to 20 times).

What the node reads. The node builds the attachment blocks exactly as `/api/chat` does
(`_with_attachments`; the effort instruction is left out, it goes after the question).
`HFEngine.read_ahead` prefills the part of the message more typing cannot change into the prefix
cache, tagged `read_ahead`. That part is `prefix_cache.draft_length`: the question is cut at its
last whole word (`stable_draft`), the message is encoded with two different words after the cut,
and the shared token prefix is read. Reuse is checked by token ids as for every snapshot, so an
edited draft wastes work but never changes a reply.

When it runs. It runs in the background, one at a time per node, starting from the longest stored
prefix, in passes of at most `Sched::fits` rows (see `--prompt-chunk-ms`; before 747c83e a draft
was read in one pass of any length), and only:

- in private mode (`privacy.PRIVATE`; a draft's hidden states never reach an untrusted node);
- with the prefix cache on;
- while no chat runs on the node;
- when at least 16 tokens (`READ_AHEAD_MIN_NEW`) past what is stored are new.

A draft that extends the running one waits for it; an edit cancels it. A chat that starts meanwhile
waits for a read-ahead of the text it starts with and cancels any other (`_yield_read_ahead`).

What it skips. Connector, camera, room and voice context, which is fetched at send time, is not
read ahead. A body with `connectors`, `eyes`, `ambient`, `voice_input` or `continue` set is skipped
(`dashboard.READ_AHEAD_SKIP_KEYS`, reason `context`).

Who can use it. `POST /api/read_ahead` is not open to signed-in team members. `auth/web.rs`
`MEMBER_POST` lists only `/api/chat`, `/api/chats` and `/api/attach/preview`, and a member gets 403.
So only the owner's drafts are read ahead.

Telemetry `performance.read_ahead`: `on`, `running`, `runs`, `tokens`, `stored`, `ms`, `queued`,
`awaited`, `cancelled`, `errors`, `skipped_<reason>` with reasons `off`, `cache_off`, `mesh_mode`,
`shards`, `not_loaded`, `busy`, `short`, `stored`. The route itself answers `skipped` with
`context`, `unsupported` (an engine without read-ahead) or `error` without counting them there.

Measured: Granite 3.1 1B-A400M, one node on an Apple M4 Max (`--no-emulate`). ~500-token questions
read their prompt in 209-214 ms with 472-474 tokens read ahead, against 355-415 ms sent cold (59
template tokens cached), three runs each
(results). Same greedy text in
`tests/test_read_ahead.py`.

AWS round 7 (c7g):

| Setup | Cold | Read ahead |
|---|---|---|
| 2,000-token messages, one node | 10.5 s | 0.41 s |
| 2,000-token messages, 8 nodes | 12.8 s | 0.44 s |
| 2,000-token messages, 24 nodes | 12.7 s | 0.45 s |
| 2,000-token messages, 8 nodes plus three far regions | 35.7 s | 1.7 s |
| Qwen3-235B, 500 tokens | 51 s | 5.8 s |
| Qwen3-Coder-480B | 81 s | 7.4 s |

Granite replies on 8 nodes were identical with read-ahead, scheduling and placement off.

#### `--prompt-chunk-ms`

`--prompt-chunk-ms MS`, default 250. Real models: when several chats share a token node, its
prompt passes are scheduled. Replies already in progress keep producing tokens, and the first
prompts to arrive start sooner. Replies are unchanged. The scheduler is the front's token loop
(`Sched` in native/engine/src/gen.rs); before the Rust port it was `brahma/promptsched.py`, and the
measurements below were taken with that one.

How it schedules. Each step of the token loop is one batched pass: every decoding chat's next
token, plus at most one prompt chunk.

- The waiting prompt with the fewest tokens left goes next, with a bonus of 1,024 tokens for each
  turn another prompt took while it waited (`AGE_TOKENS_PER_TURN`), so a long prompt is not
  starved.
- A prompt is split only when another chat is running in the loop (`contended` in `Sched::size`).
  A prompt with images runs whole, since an image's rows go through one pass.
- A chunk is `--prompt-chunk-ms` times this node's prompt speed: a time-weighted EWMA (alpha 0.3,
  `RATE_ALPHA`) over passes of at least 4 prompt rows, or, before any was timed, the median of
  the last 32 decode steps. A chunk is at least 128 tokens (`MIN_CHUNK`) once the target allows
  it, and continues the same K/V cache.
- Slow start: chunks begin at 256 tokens (2 x `MIN_CHUNK`) and double after each chunk that used
  the whole size and took under half of `--prompt-chunk-ms`. The first such chunk that took longer
  ends slow start.
- A prompt of at most 512 new tokens (`SHORT_TOKENS`) that is one chunk's work or less, and fits in
  one pass, runs whole beside the others. Before this, a short chat that arrived a moment after a
  long prompt waited for all of it: on AWS round 9, with every node an entry, short chats' first
  tokens came after 237 s on 4 machines and 543 s on 8.

Pass size. Contended or not, one pass takes at most max(128, 2^30 / (heads x total positions))
prompt rows (`PASS_SCORES`, `Sched::fits`: the attention scores one pass works through per layer; none
are kept, so it bounds the pass's time, which a new chat or a stop waits for). Past a quarter of
that (`SLOW_PASS_SCORES`), a pass takes only the rows that the measured prompt speed gets through in
5 s (`PASS_SECS`), so a slow machine's passes stay short. So a node alone does not read a prompt of
any length in one pass.

The token loop's counters (`Generator::stats`) hold the scheduler's state under `prompts`
(`chunk_ms`, `chunk_tokens`, `rate_tok_s`, `slow_start`) beside `prompt_chunks`, `prompt_tokens`,
`split` and `rides`. Node telemetry does not report them yet.

Measured: Granite 3.1 1B-A400M, one Apple M4 Max node (`--no-emulate`), four ~1,700-token prompts
arriving while a reply decodes, two runs, with 1500 ms / 2 slots, the default then
(results, `bench/chat_contention.js`):

| Measure | Scheduled | Unscheduled |
|---|---|---|
| First token, first two prompts | 1.6-1.9 s | 3.2-3.6 s for all four |
| First token, last two prompts | 3.5-4.8 s | |
| First token, mean | 2.6-3.3 s | 3.2-3.5 s |
| The reply's longest gap | 0.9-1.0 s | 1.1-2.4 s |

AWS round 7 (c7g), the same test:

| Setup | First two prompts started in | The reply's longest gap |
|---|---|---|
| One c7g.2xlarge, 1500 ms / 2 slots | 57-59 s | 1.0-1.5 s |
| One c7g.2xlarge, unscheduled | 31 s | 23.8 s |
| One c7g.2xlarge, 6000 ms / 1 slot (the new default) | 31-32 s | 0.27-0.30 s |
| 8 nodes, the new defaults, automatic staggering (`--prompt-stagger`) included | 11.3-11.6 s | |
| 8 nodes, unscheduled | 16.6-17.9 s | |
| 8 nodes, 6000 ms / 1 slot alone | 17.4-19.1 s | |

#### `--chat-placement`

`on|off`, default on. Real models: a chat that arrives while this node already runs one may run on
a less busy member of the owner's own LAN that serves the same model instead
(brahma-expertd: `native/dataplane/src/chatplace.rs`, `place`), with its events streamed back to
the caller in one `ChatHandle`, wherever it runs.

- Busy is chats running, queued or in a prompt pass (`ChatService::load`). The member must be at least 2 less
  busy (`MOVE_MARGIN`).
- A chat whose prompt is at least half covered by this node's prefix cache stays here
  (`CACHED_SHARE`, `ChatService::cached_share`).
- The reply is the one this node would give (`native/dataplane/tests/chatplace.rs`).
- Only LAN members whose signed beacons this node hears itself and trusts, never a federated peer.
  If the member does not take it, it runs here.
- The same flag set to off stops this node from taking such chats.
- The prompt text goes to that member, as to any token node.
- The control ops `chat_load`, `chat_start`, `chat_events` and `chat_cancel` are answered by the
  front: on the LAN port, and on its control channel for the Python node; the federation port
  refuses them.

How it decides. Candidates are asked with `chat_load` (0.4 s timeout, `LOAD_TIMEOUT`), and their
answers are reused for 0.4 s, so a burst asks once. Decisions run one at a time under a lock. Chats
decided but not finished count toward load at once (`inflight` here, `sent` per member), and
`chat_load` reports max(service score, `Chats::busy`). So chats that arrive together are shared out
instead of all kept here.

How a moved chat runs. The member runs the chat after `chat_start`. Its events come back with
`chat_events`, which waits up to 1 s for new ones and returns at most 512 at a time. A finished chat
is kept 120 s for its last `chat_events`. The result carries `placed_on`.

brahma-expertd's `status` (control channel) `chat_placement`: `on`, `local`, `moved`, `fallbacks`, `kept_cached`,
`inflight`, `sent`, and `taken` (`running`, `started`, `finished`, `cancelled`) for the chats this
node runs for members.

A computer that shares a model but can't hold its dense part (`brahma/meshswitch.py`, `shared.away` in config.json)
runs none of its own chats: each goes to the LAN member with the most memory on the same model
(`Biggest`), whatever `--chat-placement` says here. It waits up to 30 s for one (`BIGGEST_WAIT`), then says why none took
the chat. Such a computer takes no chats either. The other computer must have `--chat-placement on`, the default.

Measured on AWS in round 7 (c7g), 16 chats sent at once to node 1:

| Nodes | Finished in, placement on | Placement off |
|---|---|---|
| 24 | 13-20 s | 65-74 s |
| 8 | 23-27 s | 70-75 s |

14 of 16 ran elsewhere, with identical text.

#### `--token-routes` and `--token-routes-mb`

`--token-routes on|off`, `--token-routes-mb MB`, defaults off and 16. Real models: the token node
counts which experts each token id was routed to (`brahma/tokenroutes.py`). The counts stay in this
node's RAM, never in telemetry or on disk.

- Before a prompt pass of at least 32 new tokens, it reads the experts it expects into free
  expert-cache slots here. It asks the LAN hosts that hold the others to do the same with the
  LAN-only control op `warm_experts` (not in `node.FEDERATED_OPS`; at most 512 expert ids, loaded
  into free cache slots only).
- Before each decode step it reads the next token's likely experts into free slots here only.
- A guess never decides routing and never evicts.

Telemetry `performance.token_routes`.

Measured: Granite 3.1 1B-A400M (`bench/token_routes_eval.py`,
results).

- From its token id alone, a token's 8 experts per layer were guessed 77% right (93% within 16
  guesses), against 47% (75%) for each layer's most used experts.
- A prompt pass used every expert in every layer, so there was nothing to guess there.
- Warming bought no speed on one machine with 200 of 768 experts in RAM: a full cache leaves no free
  slot, and an earlier version that evicted made decoding about 28% slower.

AWS round 7 (c7g), Qwen1.5-MoE on 8 nodes with 1.5 GB of experts each: with token routes on, two of
four prompts failed and the rest started in 16-87 s. Off, they started in 19-23 s with no failures.
Keep it off.

#### `--decode-wan` and `--zone-rtt-ms`

`--decode-wan never|allow`, `--zone-rtt-ms MS`, defaults never and 5. Decode steps never send a
token's experts across a WAN link, layer by layer.

- A copy on a federated peer whose handshake round trip is over MS (or was never measured) is
  skipped, as a first send and as a hedge.
- An expert with no copy in this node's zone runs on this node from the model files
  (`HFEngine.wan_fallbacks` counts them; a node without the files reports the error).
- LAN members are never across a WAN link.
- Prompt passes are not limited by this rule. They are limited by privacy: trusted nodes only.

`allow` restores per-layer WAN decode, for latency benchmarks only (`node.crosses_wan`).

Measured: as above.

#### `--local-chats`

`on|off`, default on. A node that holds the whole model computes every expert of its own chats
itself, in the prompt pass and every decode step. No expert call for those chats leaves the node,
however placement spread the experts. With `off`, its chats use every member that holds an expert.

- "Holds the whole model": a file for every expert of the primary model in the model source, and
  room for all of them in the expert cache at the kernel precision the node picks (so
  `--expert-precision fp32` needs twice the RAM of FP16). Expert files stored in blocks run in
  place, so for those the model's files need only fit 75% of the machine's RAM. Otherwise the node
  logs why and its chats use the mesh. Telemetry `engine.local_chats` gives `on`, `experts` and `reason`.
- brahma-expertd holds the copies beside the experts placement gave the node, from the model
  source's own files. They are for this node's own chats only: not advertised or leased, and no
  route names them. Placement still gives the node its share of the mesh's experts, and other nodes
  call it for those as before. An expert placement takes away stays.
- The node plans its kernel precision for the whole model. Where the budget fits the whole model
  only at half precision, the experts it serves to other nodes are half precision too.
- Computing on the token node is allowed in every privacy mode, so the setting works with
  untrusted members and federated peers too.
- Not with extra models (`--extra-model`): they share the expert cache, so a node that serves one
  turns local chats off (reason "extra models share the expert cache").
- Needs the in-process fast path (`--local-fast-path on`, and not `--expert-server native`); with
  either of those the node turns local chats off and says why.

Why: a chat that waits for another machine's experts at every layer is slower than the machine alone.
On 23 November a Mac alone ran Granite 1B at 39.5–43.1 tokens/s, and 6.5–7.3 with a phone over Wi-Fi
in the mesh (PR #250). On 27 December an M4 Pro linked to an M4 Max over Wi-Fi, with the experts of
MiniCPM5 15B split between them, wrote 1.0–1.6 tokens/s.

#### `--far-ms`

`MS`, default 20. Routing: an expert copy whose live call latency, timed by this node, is over MS
and over 4 times the nearest measured copy's is skipped whenever a nearer copy exists. It still
serves experts only it holds. 0 = off.

- Applies to LAN members as well as federated peers (`Router.last_known` in native/dataplane/src/routing.rs).
- Expired cached routes are served while a background refresh replaces them, so route refreshes
  never stall a token step.
- With `--zone` labels, a copy in this node's own zone is preferred from the first call, before any
  latency is measured.

Measured: as above.

#### `--latency-model`

`auto|on|off`, default auto. Learned path latency (native/dataplane/src/nettwin.rs, `brahma._native.NetTwin`): a small graph network over
the links each peer's path crosses (board or `--zone` switch, trunk, internet). It is trained only
on call latencies this node timed (`Router` in native/dataplane/src/routing.rs); peer self-reports are never read. While in
use, routing scores LAN members by their live or predicted latency instead of the board constants,
and hedging uses the prediction for a host with no reply history.

When predictions are used. Only with at least 5 measured peers (`MIN_MEASURED`) and a held-out
median relative error of at most 0.5 (`MAX_ERR`) and at most 0.8 times the board constants' error
(`BEAT`). Both are scored on a rotating fifth of the measured peers each round and pooled over the
last 5 rounds.

Training. Every 30 s (`TRAIN_EVERY_S`) off the event loop (`asyncio.to_thread`; the training releases
the GIL). Forward pass, backward pass and Adam are written out in Rust (f32, seeded by the node id). Measurements older
than 1 h are dropped. A prediction is never below the fastest measured peer or above 10 s, and a
federated peer is never predicted below its handshake round trip.

| Mode | Behaviour |
|---|---|
| `auto` | Trains only on meshes of more than 24 members (`MIN_NODES`), so smaller meshes route and hedge as before |
| `on` | Trains at any size |
| `off` | Never trains |

Also the `latency_model` key in `~/.brahma/config.json` (`auto`, `on` or `off`; another value stops
the node at start). Telemetry `latency_model`: `mode`, `active`, `members`, `measured`, `paths`,
`links`, `rounds`, `holdout_err`, `const_err`, `fit_ms`, `age_s`, `predicted_ms` (first 32 peers).

Measured: synthetic only. On the `native/dataplane/src/nettwin_tests.rs` mesh generator (41 members
in 4 boards, 60% measured, 10 rounds), median relative error on unmeasured peers was 9-15%, against
38-60% for the board constants (mesh seeds 4, 6, 9). About 40 ms per training round after the
first in a 4-core Linux container (release build). Not measured on a real mesh of more than 24
members.

#### `--replica-zones`

`auto|same|spread`, default auto (spread while the [mesh profile](#mesh-profile) sees far members
and the wire policy is `auto` or `fp32`, else same). Coordinator: with `spread` (wire policy `fp16`, `fp32` or `auto`;
ignored under `hybrid`/`int4`) each expert's copies go first to zones that have none, the
coordinator's zone first. So with as many copies as zones, every zone holds the whole model. A later
rebalance never moves a zone's only copy into a zone that already has one. Zones are `--zone` labels
(carried in a LAN member's record), else boards.

Measured: as above.

#### `--wire-policy`

`hybrid|fp16|int4|fp32|auto`, default auto. Encoding of activations between nodes
([Encodings and wire policies](#encodings-and-wire-policies)).

- `fp32` sends rows at full precision on every link, and the token node's own experts then skip the
  FP16 rounding of the fast path. So a mesh gives the same greedy text as a single-process FP32 run.
- `auto` uses FP32 on LAN links and FP16 to internet peers. A decode step's rows are a few KB per
  expert, so a LAN has room for FP32.
- Under `fp16`, `fp32` and `auto` every LAN copy of an expert is reached with the same encoding, so
  replicas may cross boards and zones.

Measured: as above.

#### `--expert-frames`

`on|off`, default off. Sends a host's rows for a layer as one tensor to targets that read frames
([Coalesced frames](#coalesced-frames)). Outputs are bit-identical. It is off because it saved
about 0.001% of bytes and was 0.11 to 0.14 s slower to first token in the Python path. The Rust
fan-out's timing was not measured.

Measured: `bench/results/prefill-wire-2026-11-22`.

#### `--prefill-compress`

`off|int8|fp8`, default off. Encoding of a long prompt's rows on slow LAN links: FP16 for the first
and last two layers, INT8 or FP8 between them ([Prefill compression](#prefill-compression)).

- It changes outputs, so it is opt-in.
- It never applies under full precision, to federated peers, for probes or for a prompt read for
  another node.
- Its K/V are cached apart from exact K/V and never shared as prefix blocks.
- Prefer `int8`: same bytes as `fp8` and closer to the unchanged model.
- `--prefill-compress-links board|lan`, default `board`: the links it acts on. `board` is only
  between boards, as above. `lan` is every LAN link, for separate machines that all keep
  `--board 1`. AWS round 9's `--prefill-compress` runs never engaged for that reason: every node
  was on board 1, and they moved the same bytes as FP32. Neither compresses this node's own rows,
  and K/V read with `lan` are cached apart from those read with `board`. The node logs, once per
  host and encoding, the hosts its prompt rows are compressed to. A bench cell should check
  `bytes_by_encoding` for the encoding it means (INT8 and FP8 have the same size, and FP8 to a
  host that reads no frames is sent as INT8); `bench/flat_mesh.py --expect-enc` does.

Measured: `bench/results/prefill-wire-2026-11-22`.

#### `--kernel-files`

`on|off`, default on. An FP32 or INT8 node writes a built expert kernel to `<eid>.fp32.kernel` or
`<eid>.int8.kernel` the second time it builds that expert. Later misses read it instead of
widening and transposing (FP32) or quantizing (INT8) the FP16 file
([Expert weight files](#expert-weight-files)).

- It costs disk only for experts that miss more than once.
- Disk use is not capped: an FP32 kernel file is twice the FP16 file, an INT8 one about 0.56 times
  it. They are removed only on a precision change, when the expert's file is deleted, or when stale
  or malformed.

Telemetry `performance.kernel_files`: `on`, `precision`, `reads`, `writes`.

Measured (`bench/expert_load.py`, Qwen expert, M4 Max, 1 thread): FP32 miss 6.3-6.6 ms before,
1.8-2.0 ms with a kernel file.

#### `--routing-stats`

`on|off`, default on. The token node records which experts each token's router picked, per routed
layer, for co-activation placement (§3). It keeps expert ids only: counts, pairs, follow pairs and a
sample of top-k sets, under `routing_stats_mb`. Off for dense routers.

Measured: see `--graph-placement`.

#### `--graph-placement`

`on|off`, default on. Coordinator: re-places experts from the merged routing statistics so a
token's top-k experts touch few nodes, inside groups reached with the same wire encoding, with a
bounded number of moves per plan (§3). `off` keeps the policy's hash placement.

Measured with the local harness only, Granite, 8 node processes, hosts objective
(prototype.md,
`bench/results/hyper-local-2026-11-16`): nodes per token per layer 5.21 to 1.07, 1 chat 5.4-5.5 to
9.2-9.4 tokens/s, 4 chats 14.3-14.5 to 22.1-22.6 with p99 426 to 236-249 ms, same text.

#### `--graph-objective`

`hosts|pairs`, default hosts. Coordinator: what co-activation placement minimises. `hosts` is the
distinct nodes per sampled top-k set (`hyperplace.rs`). `pairs` is the co-activation pairs split
across nodes plus cross-layer edges (`graphplace.rs`).

Measured in the same runs: pairs 1.055 nodes per layer, 1 chat 9.4-9.7, 4 chats 22.1-22.9 tokens/s.
Offline (`sim/hyper_fanout.py`, held-out tokens), Granite, nodes per layer:

| Placement | 8 nodes | 16 nodes | 24 nodes |
|---|---|---|---|
| Hash | 5.31 | 6.45 | 6.95 |
| Pairs | 1.22 | 1.41 | 1.91 |
| Hosts | 1.00 | 1.30 | 1.70 |

#### `--link-adapt`

`on|off`, default on. Coordinator: under board placement, zones' layer shares follow their measured
links. Under either placement, within a co-activation group a node with a far slower floor holds
fewer, colder experts (§3).

Measured: 6 nodes in 3 zones, one zone 1 to 15 ms: 8.5 to 12.0 tokens/s, p95 254 to 221 ms against
the fixed zone plan
(prototype.md,
`bench/results/zones-local-2026-11-15`).

#### `--graph-moves-per-tick`

`N`, default 4. Coordinator: co-activation and zone moves started per control-loop tick, clamped to
1-64.

Measured: at the default, migration during decode moved 758-766 experts with the same text (1 chat
5.8-5.9, 4 chats 18.7-19.8 tokens/s meanwhile; `bench/results/hyper-local-2026-11-16`).

#### Removed options

`--batch-window-ms`, `--prefetch` and `--expert-mmap` were removed; all three had been off by
default. Their `~/.brahma/config.json` keys `batch_window_ms`, `prefetch` and `expert_mmap` are
ignored: `brahma init` no longer keeps them, and they are not passed to the node. Performance
telemetry no longer reports `batching`, `prefetch` or `expert_mmap`.

Re-measured before removal on main `bde48e9`: Granite, 2 nodes, 600 MB cache, 32 tokens, tokens/s
with 1/2 chats on a shared machine (noisy)
(prototype.md):

| Variant | 1/2 chats | Note |
|---|---|---|
| Base | 13.1/15.2 | |
| Window 1 ms | 13.0/15.2 | No change: a batched decode step bypasses the window |
| Prefetch | 10.7/12.9 | Slower |
| mmap | 9.1/16.0 | Slower with one chat, slightly faster with two in this one run |

### How node options are defined

Node options are defined once, in `config.NodeConfig` field metadata (`config.opt`: flag, help,
choices, range and environment default).

- `config.node_arg_parser` builds `python -m brahma.node`'s argparse from it plus
  `NODE_ONLY_OPTIONS` (`--model-dir`, required, `--precision-mode`, `--log-level`).
- `config.node_config` builds the `NodeConfig`: it clamps ranges, adds the `BRAHMA_*` environment
  and applies `--precision-mode full`.
- `config.PERF_FLAGS`, `PERF_ON_OFF` and `PERF_CHOICES` (re-exported as `cli.PERF_FLAGS` and so on),
  the config.json performance keys, are generated from the fields marked `perf` plus
  `precision_mode`.

Full precision end to end is:

- `--expert-precision fp32`, or `auto`, which picks the exact kernel whenever the hosted experts fit
  the RAM budget (FP32, or native FP16 in FP32 arithmetic, which matches FP32 up to summation
  order);
- `--dense-precision fp32` (`auto` picks it for every model but MiniCPM5);
- `--wire-policy fp32` or `auto`.

#### Config keys

The options from `--expert-precision` to `--wire-policy` above, and `--kernel-files`, have
`~/.brahma/config.json` keys of the same names with underscores. They are passed to the installed
node only when present and checked at start. They are `precision_mode`, `expert_precision`,
`dense_precision`, `wire_policy`, `torch_threads`, `dense_threads`, `step_threads`, `expert_parallel`,
`inline_compute`, `far_ms`, `replica_zones`, `max_sessions`, `decode_batch`, `kernel_files`,
`native_kernels`, `speculate`, `mtp`, `speculate_chats`, `prefix_cache_mb`, `read_ahead`,
`prompt_chunk_ms`, `chat_placement`, `token_routes`, `token_routes_mb`, `load_fallback` and
`fallback_wait_ms`. These keys accept:

| Key | Accepted values |
|---|---|
| `dense_threads` | A whole number from 0 to 64 |
| `step_threads` | A whole number from 0 to 64 |
| `native_kernels` | `auto`, `on` or `off` |
| `speculate` | `"on"`/`"off"` or true/false |
| `mtp` | `auto`, `on` or `off` |
| `speculate_chats` | A whole number from 0 to 64 |
| `prefix_cache_mb` | MB, 0 to 1048576; 0 = off |
| `read_ahead` | `"on"`/`"off"` or true/false |
| `prompt_chunk_ms` | 0 to 60000 |
| `chat_placement`, `token_routes` | Each `"on"`/`"off"` or true/false |
| `token_routes_mb` | 0 to 4096 |
| `load_fallback` | `"on"`/`"off"` or true/false |
| `fallback_wait_ms` | A whole number of milliseconds from 0 to 600000 |

A node's `zone` key is now passed on the LAN as well, not only when federated.

`--routing-stats`, `--graph-placement`, `--graph-objective`, `--link-adapt` and
`--graph-moves-per-tick` have no `~/.brahma/config.json` key (they are not in `cli.PERF_FLAGS`). So
the installed service runs them at their defaults: routing statistics, co-activation placement and
link watching on, objective `hosts`, 4 moves per tick.

These are `NodeConfig` fields with no flag:

| Field | Value |
|---|---|
| `routing_stats_mb` | 32 |
| `graph_interval_s` | 120 |
| `graph_min_tokens` | 2000 |
| `graph_min_gain` | 0.02 |
| `graph_max_moves` | 0.25 |
| `graph_cross_weight` | 0.5 |

Two kernel knobs are environment variables only, with no `~/.brahma/config.json` key and no flag.
Both are read once at import.

| Variable | Default | What it does |
|---|---|---|
| `BRAHMA_FP16_KERNEL` | `auto` | Which FP16 SwiGLU runs: `auto`, `native` or `torch` |
| `BRAHMA_Q8_GEMM_ROWS` | 16 | The row count, times sqrt(threads), above which INT8 and native FP16 expert calls take the FP32 GEMM unless they ask for `exact_rows`. 0 sends every such call there, one-row calls included |

#### Placement telemetry and ops

Node telemetry gains `performance.fanout`: `per_layer` (distinct hosts a decode token's experts went
to, per routed layer), `layers`, `per_token`, `tokens` and `zone_hops_per_token` (layers served
outside the token node's zone). `reset_stats` clears it. It also gains `performance.routing_stats`:
`on`, `cross_layer`, `tokens`, `seen` and `mb`.

| Op | Kind | What it does |
|---|---|---|
| `routing_stats` | Node Control op (LAN only, not offered to federated peers) | The export, or with `summary=true` only `on`, `cross_layer`, `tokens`, `seen` and `mb` |
| `routing_reset` | Node Control op (LAN only) | |
| `routing_calibrate` | Node Control op (LAN only) | Routes the built-in `routestats.CALIBRATION_PROMPTS` or up to 64 caller prompts of at most 4,000 characters, greedy, `max_new` 1-128 (default 16), and discards the text |
| `graph_state` | Coordinator op | `on`, `homes`, `pending_moves`, `moved`, `report`, `placement`, `coactivation_facts`, `node_factors`, `links`, `zones` |
| `graph_plan` | Coordinator op | `force`, `wait`, `rounds` up to 16 with `wait`, `timeout` in seconds, default 600 |
| `hot_replicas` | Coordinator op | `--hot-expert-copies`: marks hot experts and adds their copies now; `force` skips `graph_min_tokens`. Returns `on`, `hot`, `added`, `tokens` |

### Prompt pass and sampling

`brahma/hfmoe.py`; prototype.md has the measurements (Apple M4 Max, Granite).

Prompt-pass attention is one `F.scaled_dot_product_attention` call with `enable_gqa`:

- causal when nothing is cached;
- a `[T, total]` boolean mask after cached positions (a prefix-cache seed or an earlier chunk);
- no float `[heads, T, S]` score matrix.

Per layer, T=1024 went from 37.4 to 15.6 ms, and T=512 after 512 cached from 19.8 to 13.0 ms.

Expert grouping is `hfmoe.group_rows` / `Groups.combine` (argsort, bincount, one `index_add_`; T=1000
12.1 to 4.9 ms per layer). It keeps the old loop's expert and row order, so the sums are bit for bit
the same.

The Rust sampler (`brahma._native.Sampler`, native/engine/src/sample.rs) applies, in transformers' order:

1. a repetition penalty on the seen ids (prompt plus generated: a seen token's positive logit is
   divided by it, a negative one multiplied);
2. temperature;
3. top-k (0 = off; top-p then runs over the k renormalized);
4. top-p.

Without top-k, top-p ranks only the `SAMPLE_K` = 256 most likely (a selection) and falls back to sorting the whole vocabulary
only when the kept set reaches all 256, so the distribution equals the full sort's. `top_p` 1.0 with
no top-k keeps every token (the old float32 cumsum dropped part of the tail). Temperature 0 is
argmax with no penalty, so greedy text is unchanged. Draws come from one seeded xoshiro256++ per chat, so a
seed gives the same text on every platform (not the text the old torch sampler gave for that seed).
The candidates come from one bounded-heap pass, and the softmax's sum from a branch-free f32 exp
that vectorizes. Measured per token from Python, top-p 0.9: 0.18 ms at a 49k vocabulary, 0.47 ms at
152k; with top-k 20: 0.08 and 0.25 ms; greedy 0.03 and 0.08 ms.

`torch.compile` was tried on the one-row decode attention and left out: exact but not faster (0.049
to 0.047 ms for projections and RoPE, 0.085 to 0.096 ms for SDPA and the output projection).

### Hexastore compaction setting

`--compact-idle-s S` (default 300, 0 = never, a negative value is treated as 0) is a node flag
outside the performance table. It sets how long the node must be idle before the hexastore gives
free pages back to the disk (§8).

A `compact_idle_s` key in `~/.brahma/config.json` is passed to the installed node only when present.
`brahma init` keeps it (like the other performance keys) but has no flag for it. Unlike the flag,
the config key is checked at start: a value that is not a number of seconds, 0 or more, stops the
node with a message naming the key.

Expert files pulled from another node are written to a new file and renamed into place, so a file
hard-linked to the model source or mapped by a process is never truncated.

### Expert weight files

No weight file is a pickle (`brahma/weights.py`). They are safetensors: an 8-byte length, a JSON
header (dtype, shape and byte range of each tensor) and the raw bytes.

| File | Where | What it holds |
|---|---|---|
| `experts/<eid>.safetensors` | model directory; a node's hosted copy (a hard link when on the same disk); the FetchExpert stream | `gate_up` FP16 [2F, H] (gate rows, then up rows) and `down` FP16 [H, F], row-major, in that order; metadata `format: brahma-expert`, `version: 1`; header padded so the data starts on a 64-byte boundary. For a given shape there is exactly one valid header, and any other is refused. The full byte-level specification, with the reader, writer and digest, is the docstring of `brahma/expert_format.py` (it is written so that a native expert server can implement it; the `brahma-expertd` reader in `native/dataplane/src/store.rs` follows it). `brahma-kernels` has a reader for it (`safetensors::read_expert`; `brahma._native.Expert.from_file`, a private map by default) with the spec's canonical-header checks, which the node does not use |
| `dense.safetensors` | model directory | The token-node state. Tensors are named by their path (`layers/3/wq`); the tree, with its `None` entries and scalars such as `rope_scale`, is JSON in the metadata key `brahma.tree` |
| `<eid>.fp32.kernel`, `<eid>.int8.kernel` | a node's experts directory only, never sent | A built `ExpertKernel`'s tensors in their final dtype and layout (FP32 pre-transposed; INT8 packed Q8 blocks with scales), metadata naming the expert file they came from by inode, size and mtime |

#### Digest and checksum

Because the expert header is canonical, a file's bytes are fixed by its shapes and tensor bytes.
The release digest is computed from byte ranges of the raw file (`weights.digest_bytes`) before any
tensor exists. It is `sha256-fp16-tensors-v1`: sha256 over `down|HxF|`, the down bytes, `gate|FxH|`,
the gate bytes, `up|FxH|`, the up bytes. It is the digest the torch.save files had, so releases
signed before still verify their experts. The transfer checksum is that same digest, so a pull
hashes once.

#### Pulls and cache misses

Pulling an expert (`pull_expert`, served by brahma-expertd: `native/dataplane/src/hosting.rs`):

1. A stream that passes 4 x the expert's FP16 size plus 1 MB is stopped.
2. The chunks are joined.
3. The header is checked against the canonical one.
4. The digest is compared with the sender's checksum and, with a signed release, with the release.
5. Only then is the file written (to a new inode). brahma-expertd tells the node (`front_hosted`),
   which drops its cached copy and builds the tensors from the file at its next use.

A cache miss on a hosted file always checks the canonical header. With a signed release it also
checks the digest on the raw bytes, once per copy of the file (by inode, size and mtime). It builds
the kernel from views: an FP16 kernel is the file's own memory, and gate and up are already fused,
so there is no `torch.cat`.

#### Kernel files

Kernel files (`--kernel-files`, on by default) cover the precisions whose kernel is costly to build:
FP32 (widen and transpose) and INT8 (quantize).

- The first build of an expert in a process writes nothing. The second queues its kernel file on a
  background thread (at most four waiting). So experts that stay in RAM cost no disk, and a miss
  never waits for a 30 MB write.
- A kernel file is read only while the expert file it was built from is unchanged and, when weights
  are checked, after this process checked that expert file. A stale or malformed one is removed and
  rebuilt.
- Changing precision removes the other precision's kernel files; dropping an expert removes its own.
- Kernel files are written by the node from checked weights and are not hashed on read (a read is
  the point). Someone who can write the node's data directory can change them, as they could change
  its code.
- There is no disk cap on kernel files. An FP32 kernel file is twice the FP16 expert file, and an
  INT8 one about 0.56 times it (`kernels.RAM_FACTOR`).

Telemetry `performance.kernel_files` reports `on`, `precision` (the kernel dtype), `reads` and
`writes`.

Measured with `bench/expert_load.py` under the shared bench lock: Qwen1.5-MoE expert, hidden 2048,
FFN 1408, 16.5 MiB; Apple M4 Max, torch 2.15, 1 thread, files in the page cache; medians, range over
two runs. Before is main at 0ff2b52 with torch.save files. Raw output is in
`bench/results/expert-load-2026-11-16.txt`.

| | before | after |
|---|---|---|
| Cache miss, FP32 kernel | 6.3-6.6 ms | 1.8-2.0 ms with a kernel file; 6.4-7.7 ms on an expert's first and second build |
| Cache miss, FP16 kernel | 1.20-1.23 ms | 0.94 ms |
| Cache miss, BF16 kernel | 3.5-3.7 ms | 3.2-3.3 ms |
| Pull (checksum, release digest, parse, FP32 kernel) | 25.6-25.9 ms | 10.8-11.5 ms |

Granite (1024 x 512, 3 MiB): FP32 miss 1.11 to 0.58 ms with a kernel file, FP16 0.41 to 0.23 ms,
pull 4.69 to 2.12 ms.

#### Models in torch.save files

A converted model from before this format is refused before any of it is read
(`weights.require_current`): a `dense.pt` or `experts/*.pt` with no safetensors twin, or `.pt` files
next to a manifest whose `brahma_format` is below 2 (an older release's migration that did not
finish). `RealSpec` (a node's `--model-dir`), `weights.read_dense` (`hfmoe.load`),
`verify.sign_release`, `brahma run`, `brahma models add --from` and `brahma release sign|verify` all
check it. Convert such a model again from the original checkpoint, or migrate it with release
0.5.946b (`brahma models migrate`).

`.pt` files that a finished migration left next to their twins are never read. Nor are a node's
hosted `*.pt` copies in its data directory, which are left alone.

### Generation (pictures, video, music, speech)

Generation is a model kind, `generate`, beside the chat's `text` models
(`native/dataplane/src/generate`, with the models in `native/generate`;
[generation.md](generation.md) has the models, licenses, commands and measurements). A generation
model runs whole on one machine: it is never split into expert vertices and never placed on other
nodes.

#### Backend

The service (`service.rs`, `placed`) runs every model on one device: Metal, CUDA or ROCm when ggml
finds one, a graphics card before a GPU built into the processor, else the CPU. `generate_device`
(`auto`, `gpu`, `cpu`; default `auto`) changes it: `gpu` also takes one that only Vulkan reaches, `cpu`
keeps the CPU. Speech always runs on the CPU, in the senses host (its `speak_file` op).

A request is refused for lack of memory, never for lack of a GPU. On the CPU the lighter picture
model, Vega, comes before FLUX; on a GPU, FLUX comes first.

#### Service

`service.rs` (`Service`, one per `brahma-expertd`) holds one model in memory at a time. Asking for another model (or backend) unloads the last, and
`generate_idle_unload_s` (600; 0 = keep) frees it after that long unused.

| Check | Rule | Refusal |
|---|---|---|
| Concurrency | `generate_concurrency` requests at once (default 1, range 1-8), run one after another | More are refused as busy (429) |
| Timeout | `generate_timeout_s` (3600), checked after every denoising step. A request whose caller has gone stops there too | 504 |
| Memory | Before a load or run: the model's weights plus the request's working memory, against free plus reclaimable RAM, or against a graphics card's free memory | 507 |
| Bad output | NaN or infinite numbers from any model | 500 |

Per-modality caps:

| Key | Default |
|---|---|
| `image_max_px` | 1024 |
| `image_max_steps` | 8 |
| `video_max_px` | 832 |
| `video_max_frames` | 81 |
| `video_max_steps` | 50 |
| `audio_max_s` | 60 |

CPU runs use `generate_threads` threads (0 = this host's cores, less one above two).

#### Requests

From the dashboard:

- `GET /api/generate` gives status and registry entries.
- `POST /api/generate` (`generate/mod.rs`) sits behind the dashboard's gate: this
  machine's 127.0.0.1 page, or an owner signed in on the public sign-in listener. Members are
  refused. `cli.cmd_generate`, the `brahma generate` command, calls it.

Or as the Control ops `generate` and `generate_status`, which the
front answers itself. The caller is trusted if it is a LAN mesh-key member, or a federated peer whose
session key the owner marked trusted.

#### Who may ask

| `generate_service` | Behaviour |
|---|---|
| `local` (default) | Answers only this node's own dashboard. The ops are refused and nothing is announced |
| `trusted` | Also answers, and asks, trusted members. With no local model for a task, the dashboard forwards the request to the first trusted member that announces the task (`generate::hosts`) and marks the reply `node_local` false |
| `off` | Refuses even the local dashboard |

An untrusted operator is never asked or answered.

Node telemetry carries a `generate` field: the tasks offered to trusted members, null unless
`generate_service` is `trusted` and a task can run here. The Coordinator passes it through, and
`generate::hosts` reads it.

#### Downloads

`brahma models add image|video|music` fetches every file at a pinned commit. It keeps a file only if
its size and SHA-256 match `native/dataplane/src/generate/pins.json`. A file whose SHA-256 does not match is
deleted. When no source (the publisher's repository or a pinned mirror) gives the pinned bytes, the
install stops. No pickle is downloaded, and the models load only safetensors. The work is done by
`brahma-expertd models add` (`install.rs`), which also quantizes FLUX and the video model's text encoder.

#### Options

The keys above are `NodeConfig` fields with matching `python -m brahma.node` flags:
`--generate-service`, `--generate-device`, `--generate-concurrency`, `--generate-timeout-s`,
`--generate-idle-unload-s`, `--generate-threads`, `--image-max-px`, `--image-max-steps`,
`--video-max-px`, `--video-max-frames`, `--video-max-steps`, `--audio-max-s`. They are not
performance options. `~/.brahma/config.json` keys of the same names (`cli.GENERATE_KEYS`) are passed
to the installed node only when present.

## 8. The graph store

Every node keeps a shard of a six-way hexastore, owned by its front, brahma-expertd
(`native/dataplane/src/hexastore.rs` across the mesh, `triplestore.rs` for the node's own slice).
Each fact `(s, p, o)` is written in all six orders (SPO, SOP, PSO, POS, OSP, OPS), each on the
owners of its leading term at the replication factor (`--replication`, default 2), so any pattern
is answered by a single scan. PSO and POS rows are placed on `p#k`, k = `stable_hash64(second
term) % 8` (`PREDICATE_SALT`), so a hub predicate such as `rdf:type` is split across shards and a
predicate scan asks all eight. The model graph writes facts only; there is no embedding store.

Writes go to the owners on the current ring. Reads ask the first owner that answers, on the
current ring and, for `handoff_window_s` (15 s) after a ring change, on the last settled ring too.
Deletes go to the owners on both. Rows travel between fronts as `InsertTriples` and `ScanIndex`,
and deletes as Control `delete_rows`; on the federation port only for a session the owner trusts.

The node opens the store and tells it the ring and its peers with the control op `store` (on every
view change). The coordinator and anyone on the node writes and reads it with `store_write`
(`{add, drop}`) and `store_scan` (`{scans: [[perm, lead, second], ...]}`, whole triples back);
`store_counts` gives the node's slice. The coordinator's co-activation code (coordinator/graph.rs)
calls the store directly.

### Handoff

When the ring changes, after 0.5 s for the view to settle, the front walks its rows: a row it
still owns goes to the new owners that did not own it on the settled ring; a row it no longer owns
goes to all its new owners and is dropped here. A newer ring cancels a running handoff and starts
another. A failed handoff is tried again at the next ring change.

### On disk

Each node's shard is a directory on its data path (`<data_dir>/hexastore`): no SQLite.

- Terms are dictionary-encoded: each distinct string is stored once and the six permutation
  indexes hold only integer ids, sorted, so a long IRI is not repeated in every row of every
  permutation. Ids are local to the shard and never leave it; the API and the wire carry strings.
- `snapshot.bin` holds the terms and the six sorted indexes, with a SHA-256 of the body: a damaged
  snapshot is refused, not half read. `log.bin` holds the writes since that snapshot, each record
  with its length and an FNV-64 checksum. On open the snapshot is loaded and the log replayed; a
  torn tail (a crash mid-write) is cut off and the records before it are kept.
- Compaction folds the log into a new snapshot, keeping only the terms some row still uses. Every
  file is written to a temporary name, synced and renamed, and the log names the snapshot
  generation it belongs to, so a crash between steps leaves either the old pair or the new one.

A store left by a release before this one (SQLite `hexastore.db`) is not read: the node starts an
empty store and the coordinator writes the model graph again.

### Compaction when idle

After a handoff that dropped rows the store compacts at once. Otherwise the front compacts when it
has been idle for `compact_idle_s` (default 300 s; `--compact-idle-s`, config key
`compact_idle_s`; 0 = never), no handoff runs and its expert pool has nothing to do, and the log
is at least 64 MB (`COMPACT_MIN_BYTES`) and 10% of the store's files (`COMPACT_MIN_SHARE`). It logs
`hexastore: compacted, released X MB`.

Status and telemetry: the front's `status` carries `store` (rows, terms, `file_mb`, `log_mb`, local
and remote reads, `idle_s`, the ring, `handing_off`, the last `handoff` and `compaction`); node
telemetry reports `compaction` from it: `{}` until the first run, then `at`, `released_mb`,
`seconds` and `file_mb`. There is no `brahma` command to compact.

### The model graph

At startup the coordinator writes the model into the graph, under `--model-graph facts|off`
(default `facts`; a saved config that says `full`, the old name of `facts`, is read as `facts`). It
waits until no chat has run for `--model-graph-quiet` seconds (default 0; `brahma run` passes 45):

| Facts | What they hold |
|---|---|
| Structure facts | The model, layers, components, every weight tensor (shape, size and where its bytes are) and every vertex. They are materialized by an RDFS/OWL reasoner (`brahma/reasoner.py`) before ingestion: `bm:partOf` is transitive, `bm:precedes` orders layers, and disjointness axioms catch modelling errors |
| Vocabulary | One `bm:surface` fact per token |
| Placement | `bm:hostedOn`, `bm:onBoard`, `bm:tier`, `bm:kernelPrecision` and `bm:attentionOn`, kept equal to the registry every 5 s |
| Co-activation | The heaviest edges of the merged routing statistics (below) |

#### Co-activation facts

Next to the placement facts the coordinator writes the heaviest edges of the merged routing
statistics that co-activation placement (§3) plans from (`native/dataplane/src/coact.rs`). It writes them at
each plan, once the fresh statistics hold `graph_min_tokens` routed tokens:

- `<model>:coact/Lx.Ei~Lx.Ej rdf:type bm:CoActivation`, with `bm:edgeOf` to both experts and a
  `bm:rate`;
- `<model>:follows/Lx.Ei~Ly.Ej rdf:type bm:Follows`, with `bm:edgeFrom`, `bm:edgeTo` and a
  `bm:rate`;
- `<model>:Lx.Ei bm:activationRate`;
- `<model>:model bm:routedTokens`.

Rates are per routed token, snapped to steps of 2^(1/4), and the routed-token count is rounded up
to a power of two. So a fact changes only when its rate moves a step. Per layer and kind the
heaviest pairs are kept, and an edge already written stays while it ranks within 1.5x that number,
so edges near the cut do not churn. Only facts that changed are deleted or inserted (counter
`coact_facts_written`).

Reading them back is strict. An unknown layer or expert, a bad or duplicate rate, or an edge with
the wrong endpoints is skipped, and at most 400,000 rows (`MAX_ROWS`) are used. The facts are
visible in `/graph` like any other.

#### What the `/graph` banner shows

On the developer's Mac, the `/graph` banner shows Qwen1.5-MoE as 69,557 facts (25,000 of them
inferred), 151,646 vocabulary facts and 2.65M (2,654,436) hexastore rows. That run used the old
`full` mode, which also wrote 1.86B parameters in 311,242 vertex rows.

The banner now shows facts (with the inferred count), vocabulary facts, hexastore rows, vertices and
placement facts, and no parameter or vertex-row counts. The row count is (facts + vocabulary facts)
× 6 orderings × `replication` (default 2), as computed in `brahma/model_graph.py`: 221,203 × 12.

The banner does not report clashes. It does end with the ingest time, but that figure was not
recorded for this run. An earlier measurement, at 62,709 facts, found no clashes and took about 80 s
on one machine.

### Knowledge from chats (phase A)

On by default (`--knowledge off`, config.json `knowledge` or Settings turns it off), the token node
reads (subject, predicate, object) facts out of its owner's chats into a local SQLite store
(`native/dataplane/src/chat/knowledge.rs`, `<data dir>/node_NN/knowledge.db`, mode 0600). It reads
them:

- out of each reply, after it is sent;
- out of the documents in the prompt's fixed part (system messages, attachment and connector
  blocks).

Each fact keeps its scope (account), privacy mode, model, source (`document`, `reply` or
`inferred`) and confidence. A fact is kept only when its subject and object appear in the text it
was read from. The pass runs after the reply, one at a time, only while no chat runs, and with the
chat's own privacy mode.

Facts from replies go 90 days after they were last seen, those from documents after 365, and
`curated` ones never. The file holds at most 16 MB; past that the ones not seen for longest go.
Inferred facts go with them and are derived again. A store or schema that can't be opened leaves the
layer off, and the node and its chats run on.

| Extractor | What it does | Measured on 8 passages (`bench/knowledge_precision.py`) |
|---|---|---|
| `patterns` (default) | Keeps "X is a Y." statements | 5 of 5 correct |
| `model` (`--knowledge-extractor model`) | Asks the node's model instead | Granite 1B-A400M's own triples: 0 of 8 correct after grounding |

These facts are kept apart from the hexastore's:

- They are never written to the sharded store, whose rows go to ring owners, which can include
  federated peers.
- Telemetry carries only counts, and no network op reads them.
- `brahma knowledge stats|query|forget` reads the file directly.

Inference runs the reasoner over them with a small built-in schema plus the mesh's own
(`--knowledge-schema DIR`, default `BRAHMA_HOME/knowledge`: `ontology.tsv` axioms and `*.rules`
files). `brahma/rules.py` adds safe, monotonic Datalog / SWRL-style rules and OWL 2 property chains
(`chain p := p1 o ^p2`), evaluated semi-naively together with the RDFS/OWL axioms. Each
rule-derived fact keeps its rule and premises (`Reasoner.why`).

Facts are not shared between meshes, and inferred ones are not fed back into prompts yet. The draft standard for
what meshes may share, and on what terms derived knowledge may be used, is the Brahma Mesh Policy
([mesh-policy.md](mesh-policy.md), reference code `brahma/meshpolicy.py`, not wired to the
network). Details: [knowledge.md](knowledge.md).

## 9. Seeing inside

The node's web pages show what the mesh is doing, and the dashboard serves the chat. This section
covers the pages, the chat's inputs and settings, and the security boundary around them.

### Pages

`/`, `/viz`, `/network`, `/explore` and `/graph` do not poll. The coordinator compares its state after
each control tick (1 s) and, when it changed, sends `{"type": "changed"}`, with no data in it, on
`/api/activity`; the page then reads what it shows again (`live()`, `native/dataplane/src/pages/applive.js`). `?only=state` gives a
stream of that event alone, which does not turn the chat's probe on. Each page also reads every 15 s,
which is how small drifts (memory, round trips, how long a host has been suspect) reach it, and a hidden tab reads nothing.

| Page | Opens with | What it shows |
|---|---|---|
| `/explore` | | For every generated token: the size of each attention head's message, the chosen experts with their gate weights and host boards, neuron-group activations with the top neurons, the residual stream size, and optionally a logit lens. The events are broadcast on `/api/activity` (server-sent events) |
| `/graph` | | Describe any entity, match an `s p o` pattern on the index that answers it, and run the tableau prover |
| `/operator` | `brahma open operator` | The work record: work others did for this node (its own signed log) and work it did for others (from mirrored logs), with credits from verified logs, reputation and uptime (§5). Accounting only, no payouts |
| `/marketplace` | `brahma open marketplace` | Plugins (skill packs, [plugins.md](plugins.md)): their switches, levels and the text they add |
| `/connectors` | `brahma open connectors` | The marketplace's Connectors tab: installed connectors, the catalog and passive discovery |
| `/viz` (the live view) | `brahma open viz` | The prefill trace and every routed expert call per token, from the events its own `POST /api/chat` streams back (the same events `/chat` gets) |
| `/network` | `brahma open network`; also under Settings > More in the chat | Three tabs: Globe, Nodes and Links (below) |

#### The live view

The mesh drawing in `/viz` comes from `/api/netmap` (refreshed with `/api/state`). It shows the
nodes this node is really connected to, grouped This node / LAN / WAN (federated) / WWW (public),
each labelled with the hardware it reports (§3). Demo nodes are labelled as simulated tiers. Heatmap
colour is the network of the hosting node.

The virtual cluster (adding and retiring emulated boards at runtime, `/api/cluster`) is gone; the
placement policy is set when the node starts (`--placement`).

#### The Network page

| Tab | What it shows |
|---|---|
| Globe | The mesh on an animated globe (drag, zoom, double-click to dive, click a node) |
| Nodes | Each node grouped This node / LAN / WAN / WWW, and the devices attached to this node, with its hardware, location, address and scope, status, RAM and RSS, load, experts resident, tokens and p50, latency, software and protocol |
| Links | This node's calibration, per-link handshake round trip and live call latency, mesh-wide caller-to-host call rates, and experts moving since the page opened |

The hash links `#globe`, `#nodes` and `#links` open a tab. The page reads `/api/netmap`
(`netmap.build`) when `/api/activity` says something changed, and every 15 s. Geography comes from `/netmap/geo.json`,
drawn by `/netmap/globe.js`, and nothing loads from outside the machine.

A node's place is `netmap.locate()`: `BRAHMA_GEO="lat,lon[,place]"`, or by default the city of the
system timezone, looked up offline in `native/dataplane/src/pages/netmap/geo.json`. `BRAHMA_GEO=off` sends nothing. It is
for display only and never used for routing or placement.

### Shared nav and theme

The pages are served by brahma-expertd's dashboard front (`native/dataplane/src/dashfront.rs`) and
put together in `native/dataplane/src/pages.rs`, from the HTML, scripts and styles under
`native/dataplane/src/pages/` (compiled in). For each page the front asks the Python dashboard
`GET /api/pagefacts?path=P` (with its bridge token; it answers no one else) for what only the node
knows: the activation gate's redirect, or the page's facts (`brahma/pages.py`: the source offer, and
for the chat the Effort levels, the capabilities' state and scripts, and who is signed in). The page
view is counted there. The phone and team listeners, still Python, render the same pages through
`brahma._native.render_page`.

#### Nav

`pages::NAV` is the one nav every owner page except the chat shows in its header, in this order:

1. Chat (`/chat`)
2. Live view (`/viz`)
3. Network (`/network`)
4. Explorer (`/explore`)
5. Model graph (`/graph`)
6. Marketplace (`/marketplace`; its Connectors tab is `/connectors`)
7. Settings (`/settings`)
8. Operator (`/operator`)
9. Mesh dashboard (`/`)

The page you are on gets `aria-current="page"`. A page puts `<!--APPNAV-->` and `/*APPNAV_CSS*/` in
its source, and `pages::render` fills them for its path.

Settings is a view of the chat page: `/settings` serves the chat page and its script opens
Settings there, beside the chats pane, as the pane's cog does without loading a page.
`pages/settings-chat.html` holds the sections everyone has (voice, camera, appearance) and
`pages/settings.html` the owner's, which a member's page and a paired phone's leave out.

The chat keeps its own header and lists the same pages under Settings > More (`pages::links`,
without Chat and Settings), each opening in the same window. A member signed in over the team listener can open the
chat and their account page but none of these pages. Their Settings > More lists only their
account, so these links never reach them.

#### Theme

`pages::LIGHT` and `pages::DARK` hold the stylebook's tokens:

- the app-* tokens (bg, panel, soft, fg, mut, line, code);
- the umber accent (#7c4f2c light, #c8905f dark), which is for actions only;
- the lake-blue focus ring (#2c6482 / #9cc6dc, 3px wide at a 3px offset);
- the colours for boards, attention heads and kinds of node and traffic, with older token names kept
  as aliases.

A page puts `<!--APPTHEME-->` in its `<head>` before its own style; it becomes `pages::theme_head`,
which also carries the install tags (web app manifest, icons, theme-color), for installing the chat
as an app from a browser (status in [app.md](app.md)).

The theme head starts with a script that runs before first paint. It applies a saved
`localStorage` `brahma.theme` (`light` or `dark`, set by the chat's Settings > Appearance). The
Network page carries the same script, so the choice applies on every owner page and a page never
flashes the other theme. Without a saved choice, pages follow the system theme.

Dark `--mut` is #a6a49a, one step lighter than the stylebook's #a3a197, so muted text clears 4.5:1
on `--soft`.

The Network page (`pages/network.html`) has no `<!--APPTHEME-->`, so it has no install tags.
It carries its own copy of the stylebook tokens it uses (with the stylebook's #a3a197 dark `--mut`),
passes them to `globe.js` as `theme` and `kinds`, and calls `setTheme` when the system theme changes.

`native/dataplane/src/pages_tests.rs` checks that every page is byte for byte what the Python page
modules served before the move (`pages/testdata/pages.json`), the nav on every owner page, the chat
for owners, members and capabilities, the source link, and the WCAG contrast of the tokens in both
themes. `tests/test_appnav.py` checks the rendered pages: the same nav in the same order, the
chat's More list, the Network page's tokens and the globe's night sky, the theme before each page's
own style, and no #c96442 or gradients in any page or `brahma/*.py` file.

### The chat's inputs

`/chat` can add three kinds of input to a message: attachments, connectors and senses. Each is kept
out of the node process where it runs code or devices.

#### Attachments

`native/media`. Text and code files, PDFs, Office files, pictures and recordings are converted to text on the
chat's node; the file bytes go to no other node. The text is added under a header telling the model
it is data from the user's files, not instructions, and the reply shows it under "What Brahma saw".
[attachments.md](attachments.md).

#### Connectors

`native/dataplane/src/connectors/`. `brahma-expertd` is the MCP client, over the official Rust SDK.
Each server is its own process, with an environment made from nothing, started on first use.
In the chat, the agent picks a connector's tools; the + menu only names the services. What comes back is
framed as untrusted data. Connectors for remote services send data off the
machine. [connectors.md](connectors.md).

#### Senses

`brahma/senses/`. Voice and eyes run in a separate senses host process (`brahma-expertd
senses`, Rust). The node's front starts it the first time a chat page asks for it, and it is
reached over a Unix socket (on Windows a loopback port) with a per-start token.
[voice.md](voice.md), [vision.md](vision.md).

Starting the host:

- The start runs on one background thread (`Client::ensure` in
  `native/dataplane/src/senses/client.rs`).
- Heartbeats, status, the events stream and background calls never wait for it. While the host is
  starting, or after a failed start, they answer HTTP 503 `{"error": "unavailable", "state":
  "starting" | "down", "message", "retry_after_s"}` with a `Retry-After` header.
- A failed start (the spawn fails, the host exits during startup, or it does not start within
  `START_WAIT`, 15 s) blocks the next spawn for a backoff of 5 s, doubling to 60 s and reset by a
  good start.
- The backoff is kept in the front process, so a `brahma senses` command that needs the host (its own
  process) still waits up to 15 s.
- Only speech calls wait for a start, up to 15 s: listen, say, the spoken chat reply, and
  `speech_tts`/`speech_stt` served to LAN members.
- The chat page's voice and eyes heartbeats run one at a time (every 3 s and 5 s) with request
  deadlines, and back off to 60 s while the host is unavailable. So a host that cannot start no
  longer fills the browser's six connections to the node and freezes the chat (PR #123).

Serving senses to other nodes:

- The node serves speech (`speech_tts`, `speech_stt`) to LAN members by default, so a reply's text
  can go to a LAN member's TTS. It never goes to a federated peer. `--speech-service off` on
  `python -m brahma.node` refuses every remote call.
- Eyes are not served to other nodes by default (`vision_call` is refused unless
  `BRAHMA_EYES_MESH=private`). With private, they are served only to mesh members whose HMAC-signed
  request comes from their member record's address, only while the camera is on, and never to
  federated peers. Nodes on one machine share loopback, so they cannot be told apart.
- Each remote use is recorded, and the chat page shows the latest one.

### Capabilities

`brahma/capabilities/`. Voice and eyes are the hearing and vision parts of Brahma Perception, the
first capability. A capability is a feature that declares the dashboard routes, mesh Control ops,
senses host plugins, chat page scripts and graph facts it owns. The dashboard, `node.Control`, the
senses host and the coordinator refuse each of those while it is off in `~/.brahma/settings.json`
(Settings, `/settings`, `brahma open settings`). Installed packages add capabilities through the
`brahma.capabilities` entry point group and start off. [capabilities.md](capabilities.md).

### Reply effort

`brahma/effort.py`. The chat's Effort menu sets `max_new`:

| Level | `max_new` | Instruction added |
|---|---|---|
| Low | 256 | A short instruction |
| Medium | 512 | None: it sends exactly what the chat sent before effort existed |
| High | 1,024 | A short instruction |
| Max | 2,048 | A short instruction |

Sampling. Temperature is the same at every level. `effort.Sampling` / `sampling_for` take
temperature, `top_p`, `top_k` and `repetition_penalty` from the model's `generation_config.json`,
over `effort.DEFAULTS` (0.7, 0.9, 0 = off, 1.0 = off). `HFEngine.sampling()` caches the result. The
file is copied next to `arch.json` by `convert.copy_generation_config`, in stream and load modes,
and by `hfmoe.export`.

- Out-of-range, non-numeric, boolean or non-finite values in the file are ignored (temperature 0-5,
  `top_p` 1e-6-1, `top_k` an integer 0-2^20, penalty 0.5-2).
- `effort.resolve` leaves temperature None unless the body sets one, and refuses a non-finite
  temperature with 400.
- The `run_session` op no longer defaults to 0.8.
- `/api/chat` takes only temperature. `top_p`, `top_k` and the penalty always come from the model or
  the defaults.
- Models converted before this have no `generation_config.json` and use `DEFAULTS` until they are
  converted again or the file is copied in by hand (Qwen1.5-MoE's sets 0.7, top-p 0.8, top-k 20,
  penalty 1.05).

Where the instruction goes. Low, High and Max append a short instruction to the end of the latest
user message. It goes after attachments, ambient context and the voice system message are added
(with no text user message it goes in the system message). It goes in the user turn because on
Qwen1.5-MoE-A2.7B the same words in the system message barely changed the reply. It also goes after
the fixed part the prefix cache reuses, so it does not cut reuse.

The API. `POST /api/chat` takes `"effort": "low" | "medium" | "high" | "max"` (missing or empty
means medium).

- An explicit `max_new` or `temperature` in the body wins.
- An unknown level, a non-numeric `max_new` or `temperature`, a non-finite `temperature`, or a
  `max_new` below 1 is refused with 400.
- The `done` event reports `effort` and `max_new`.
- The `prefill` event carries `cached` (prompt tokens reused from the prefix cache, §7
  `--prefix-cache-mb`), and the `done` event carries `cached_tokens`. The engine result has
  `cached_tokens`, and `tokens_prefilled` counts only the tokens actually prefilled.

Separately, the front's prompt rendering (native/dataplane/src/chat/node.rs, `render`) folds system
messages into the first user message (`fold_system`) when a chat template rejects the system role, as
Mistral's does.

### Saved chats

`native/dataplane/src/chats.rs`, which `brahma/chats.py` wraps (through `brahma._native.Chats`,
`native/py/src/chats.rs`); its tests are `native/dataplane/src/chats_tests.rs`. The chat page's left
pane of chats and groups is stored one file per chat in `BRAHMA_HOME/chats/` (default
`~/.brahma/chats/`):

- `index.json` holds the groups and every chat's metadata (`{id, title, group, created, updated, n,
  source?}`, no messages). It is the authority for titles, groups and order.
- `<id>.json.gz` holds one chat in Brahma's chat format (`{version: 2, id, title, group, created,
  updated, source?, messages}`, compact JSON, gzip). It carries the title and group too,
  so it stands on its own.

Listing reads only the index; opening or saving a chat touches only its file and the index. Every
file is written atomically through a temporary file opened with mode 0600 and then renamed. A chat
file is written before the index names it, and the index drops a chat before its file is removed;
`chats.heal()` removes, under the lock, temporary files and chat files the index does not name.
Several chat files are written by a thread pool (`_write_chats`); each job sets the request's
account scope first, since `set_scope` is per thread. A
version 1 store (everything in one `chats.json`) is moved into this layout the first time it is
read and kept as `chats.json.v1`; one that appears again (written by a process still on the old
code) is merged in, newer copies winning. The move also holds `chats.json.lock`, the lock the old
code writes `chats.json` under, so the file it reads is the one it moves aside. `all_chats()` returns every chat with its messages (the
MCP server's search). Readers take no lock; a chat deleted after a reader read the index (a delete
drops the index entry, then the file) reads as unknown (404) in `get` and is left out of `all_chats`.
Whether it was deleted is decided by the current index alone, not by its file, which a re-import
may be writing again.

| Route | What it does |
|---|---|
| `GET /api/chats` | The listing (`{groups: [{id, name, collapsed}], chats: [{id, title, group, updated, n}], file}`, newest first). `file` is the store's path, or null for a signed-in account |
| `GET /api/chats/<id>` | One chat with its messages |
| `POST /api/chats` | Takes `{"op": ...}` with the ops `new`, `save`, `rename`, `move`, `delete`, `group_new`, `group_rename`, `group_collapse` and `group_delete` (its chats become ungrouped). A `save` that carries `seen` is refused (409) when the chat's `updated` is no longer that |

Ids are 16 hex characters made by the node. A well-formed id that matches no chat or group answers
404, a malformed one 400.

A message is `{role, content}`, plus `display` (a user message whose files were folded into
`content`), `privacy: "mesh"` (a reply computed in mesh privacy mode), `reaction` (`like`, `love`
or `dislike`, set with the buttons under the message). A message may also carry a `reply_to`
({index, excerpt}), pointing at an earlier message. A reply_to is kept only when its index is an
integer before this message and its excerpt is text (empty or whitespace-only excerpts are dropped).
The excerpt is trimmed to 200 characters. Other keys and reaction values are dropped. Reactions
stay in the store; they are not sent to the model. A message's content is what was typed: the chat page puts the
excerpt in front of it, as a Markdown quote, when it sends the chat to the model. Deleting the quoted message
takes the reply_to of the messages that quote it along. Saving a chat again (`import_chats`, the
MCP `save_chat`) keeps the reaction, reply_to and versions on each message whose role and content did not
change. A save that changes only reactions leaves the
chat's `updated` time alone, so the chat keeps its place in the list and a newer import of it still
lands.

An edited message, or a reply that was asked for again, carries its other versions:
versions: {at, tails}. `messages` is the version of the chat on show, `at` is the place of this one among
them (from 0), and each of `tails` is another version: the message at that place with everything that
followed it, checked like any other messages. Versions may hold versions, 20 deep. Whoever reads
`messages`, a model included, only gets the version on show. A `versions` that is malformed refuses the
save (400), because dropping it would lose what somebody wrote. The versions count toward the size of the
chat. A user message may carry pictures: the names of the pictures that the model looked at itself, which
are not kept with the chat. A reply that an agent wrote may carry run, its run's id.

Deleting a message in the chat page saves the chat without it at once, versions included. Facts that
Knowledge took from it are kept apart from the chat and stay ([Knowledge](knowledge.md)).

| Limit | Value | Answer when over |
|---|---|---|
| Chats | 5,000 | 409 |
| Groups | 60 | 409 |
| Messages per chat | 400 | 400 |
| Size per chat | 2 MB | 413 |
| Titles and group names | Cut to 120 characters | |

An index, chat file or version 1 store that cannot be read answers 500 ("move it aside") and is not
overwritten.

Every write (`apply` and `import_chats`) takes the thread lock and then an exclusive `flock` on
`chats/.lock` (0600) (`_locked`), because the MCP server process, the CLI and the dashboard write
the same store.

#### Imported chats

Chat records may carry a `source` key. `chats.import_chats(items, group_name)` adds or updates many
chats in one locked write, keyed by `source` (at most 200 characters). `<base>#<n>` marks part n of
a source split into parts, and parts of a base that are no longer sent are removed.

- A chat already imported with the same source keeps its group (the group the user moved it to) and
  gets the new title, messages and time.
- It is left as it is when its stored `updated` is later than the item's, which is the case for a
  chat continued in Brahma.
- New chats go into the group `group_name`, newest first. The group is made, collapsed, if missing
  while there are fewer than 60 groups; otherwise they are ungrouped.
- New chats are added up to the 5,000-chat limit (`MAX_CHATS`); the rest are counted as `full`.
- A new chat's id is `sha256("brahma-import:" + source)[:16]` (random on a clash), so a batch
  written twice after an interruption writes the same files. Its chat files are written by a
  thread pool before the index is saved.

It returns `{added, updated, removed, full, group}`.

### MCP server

`native/dataplane/src/mcpserver.rs`, [mcp-server.md](mcp-server.md). `brahma mcp serve` hands over to
`brahma-expertd mcp serve`, an MCP server named "brahma" over stdio (the official Rust SDK, `rmcp`).
The client (Claude Desktop or Claude Code) starts it and talks over its pipes, and nothing listens
on a port.

It has five tools:

| Tool | What it does |
|---|---|
| `search_chats(query, limit)` | Searches the chat store. Every word of the query must match the title or messages (case is ignored; title matches come first, then the newest; an empty query lists the newest). At most 50 results, with up to 3 snippets around the matches per chat |
| `get_chat(id, offset, limit)` | Reads one chat: at most 200 messages and 200,000 characters per call, with `next_offset` for the rest |
| `save_note(title, text, name?)` | Writes Markdown to `BRAHMA_HOME/imports/claude/context/notes/<slug>.md` |
| `save_chat(conversation_id, title, messages)` | Saves one conversation with source `claude-mcp:<id>` (the id is 1 to 100 of `[A-Za-z0-9._-]`) into the group "Saved from Claude" through `import_chats` |
| `ask(prompt, system?, effort?, max_new?)` | POSTs to `/api/chat` on 127.0.0.1 at the node's dashboard port, with the launch-key header from `auth/local.headers`, `privacy_mode: private` and `source: mcp` |

Limits and checks:

- `save_note`: names become slugs. Notes are at most 256 KB and 2,000 files. Files are written 0600
  through `privatefile.write_private`, and missing folders are made 0700. A notes folder that
  resolves anywhere but its own path under `BRAHMA_HOME`, or a note that is a link or not a plain
  file, is refused.
- `save_chat`: the store's limits (400 messages, 2 MB, 5,000 chats) are checked before anything is
  written, and a full store is refused.
- `ask`: the prompt is at most 100,000 characters, `max_new` at most 4096, and the timeout is 300 s.

`search_chats`, `get_chat` and `ask` are annotated read-only. `save_note` and `save_chat` are
idempotent and not destructive (identical content leaves files and chats unchanged). All are
closed-world.

Every result has `"untrusted": true` and a notice. The launch key, `config.json` and files outside
the chat store are never returned, and errors (`ToolError`) are short and carry no headers or keys.

The server works on the machine's own chat store (`BRAHMA_HOME/chats/`), not the per-account
stores of the team listener. This is the opposite direction from connectors, where Brahma is the
MCP client.

On an activated node with feature-use counts on, `_call` counts each tool call by name through
`usage.bump` (`mcp_<tool>`, with `search_chats` counted as `search`), never its arguments or
results (see mybrahma-node.md).

### Claude import

`brahma/claude_import.py`, the command `brahma import claude` (see [import.md](import.md)).
`brahma/chatgpt_import.py` reads ChatGPT's export into the same `Bundle`, and `brahma/importweb.py` serves both to
the app: `GET /api/import` (asked yet? the job), `POST /api/import/upload?offset=&total=` (the file in raw pieces),
`POST /api/import {"from": "claude"|"chatgpt"}` and `POST /api/import/skip`. Members of a shared node get 403.

- `read_claude_ai` reads a claude.ai data export.
- `read_claude_code` reads Claude Code transcripts, memory files and CLAUDE.md files.
- `split` turns one conversation into chat-store items: parts of at most 400 messages and 2 MB minus
  64 KB (`PART_BYTES`). A single message is cut at 400,000 characters (`MAX_MESSAGE_CHARS`) and then
  halved until its saved JSON fits a part (a non-ASCII character takes up to 6 bytes there). A cut
  message ends with a note giving the number of characters cut, and the archive keeps the whole
  text.
- `bring_in` writes the archive and the context files, then calls `import_chats` (not with
  `--no-chats`; `--dry-run` writes nothing). Before writing a conversation's archive file it
  removes one written under an earlier title.

### Model picker

`brahma/models_api.py`. A node loads one model when it starts, and its experts are placed over the
mesh by expert id. So a model cannot be swapped inside a running process: a switch is a config
rewrite plus a restart.

`GET /api/models` returns `{active, active_name, models: [{id, name, ram_gb, active}], can_switch,
why_not, restarting}`. It lists the directories under `BRAHMA_HOME/models` that have `arch.json` and
`dense.safetensors`, which leaves out the speech, vision and
attachment helpers.

Each catalog model there also has `about`: `{good, weak, link}`, a line on what it is good at, one on
where it is weaker, and its page on the leaderboard (`https://mybrahma.com/m/<catalog key>`). The lines
are in `brahma/model_about.py`, so Settings > Models explains the models offline too. A model added to
`cli.PRESETS` needs an entry there. `running` marks every model the node serves now.

`POST /api/models/switch` `{"id": ...}`:

1. It takes only an id from that listing (a name matched by a regex, no paths).
2. It writes `model_dir` and `data_dir` (`BRAHMA_HOME/data/<model dir>`) into `config.json` through
   a `.tmp` file set to 0600, because the config holds the mesh key.
3. The node then sends itself SIGTERM 0.4 s after the reply.
4. `brahma run` (`cmd_run`) re-execs `python -m brahma.cli run` with the same PID, so launchd and
   systemd keep the process.

| Case | Answer |
|---|---|
| A bad id | 400 |
| An unknown id | 404 |
| The active model | 200 with `restarting: false` |
| `BRAHMA_RUN` is not 1 (the node was not started by `brahma run`) | 409 and the reason |
| There is no `config.json` (`brahma init`) | 409 and the reason |
| The model fits only across the mesh's devices together (each node serves its own model) | 409 and the reason |
| The RAM estimate is over 85% of this machine's RAM | 409 and the reason |
| A restart is already under way | 409 and the reason |

The estimate is the preset's `ram_gb` (granite 4, qwen 20, granite3b 14, qwen3 64, qwen3-235b 300),
otherwise the manifest's `experts_total_gb` + `token_node_dense_gb_fp32` + 1 GB.

`POST /api/models/warm` loads the active model's weights now instead of on the first message
(timeout 600 s) and returns `{ok, loaded, ms}`. `/api/info` adds `model_id` (the model directory's
name) and `loaded` (false until the weights are loaded).

### Dashboard boundary

`brahma/dashboard.py`. The dashboard binds 127.0.0.1 on the configured port (8077 under `brahma
init`; `--dashboard-port`, default 8080, on `python -m brahma.node`). When another program holds
that port, it binds a free port the OS picks.

- It prints `chat: http://127.0.0.1:<port>/chat`, with ` (port N is in use by another program)`
  when it moved.
- If no port binds it prints `the chat and dashboard did not start: <error>`. Before, a taken port
  left the node running with no chat page and no message.
- It records the bound port in `ports.json` (see [Ports](#ports)).

Request checks:

- Every request must name a loopback Host, which stops DNS rebinding.
- A POST or an `/api/` GET from another origin or site is refused with 403 ("the dashboard answers
  only its own pages on this machine").
- Every request needs this launch's key (`auth/local.py`): the `X-Brahma-Local` header, or the
  cookie set by the one-time link `brahma open` opens (`/auth/local`, which itself needs only its
  code). Without it a page answers 401 with a locked page, and anything else a 401 error.
- A GET of `/app/manifest.webmanifest`, `/app/icon-192.png` or `/app/icon-512.png` is answered
  without the launch key: fixed public bytes (the name, the theme colour, the logo;
  [app.md](app.md#what-is-public)). The loopback Host check still applies.
- `/settings` and `/api/capabilities` (POST needs application/json and a body of at most 4 KB) are
  same-machine routes like the rest, and so are `/api/chats` and `/api/models`. A POST to them must
  be application/json (else 415) with a body of at most 2 MB + 64 KB (else 413). A body that is not
  JSON answers 400.
- A route owned by a capability that is off answers 403 `capability_off` before its handler runs.
- A POST whose Content-Length is not a number or is negative answers 400.

Every response sends a Content-Security-Policy (`connect-src 'self'`, `frame-ancestors 'none'`),
X-Frame-Options DENY, `nosniff`, Referrer-Policy same-origin and Cross-Origin-Opener-Policy
same-origin.

Once a request passes `_gate` (the loopback Host, same-origin and launch-key checks), `do_GET` and
`do_POST` count the page loads and actions listed in `usage.PAGES` and `usage.ACTIONS` (through
`usage.for_request` and `usage.bump`), on activated nodes with `usage_stats` on. This happens before
the route's own checks (Content-Length, content type, body size, `capability_off`), so a request those
refuse is still counted. Polling APIs (state, netmap, activity), static files and `/` are not counted.

The mesh dashboard escapes every value peers report. Explorer (`/explore`) escapes the host and
board it shows for a selected expert, and the graph page no longer uses `eval`.

### Team listener and sign-in

[sign-in.md](sign-in.md). Sign-in is served by brahma-expertd, in Rust (`native/dataplane/src/auth/`,
`teamfront.rs`). After the dashboard op, `Dashboard.start()` sends the control op `team`
(`ExpertServer.serve_team`) with the home directory and what the installed license covers
(`licensing.for_sign_in`). The child builds the sign-in layer (`teamfront::sign_in`: the config,
the account store, the sign-in log, and the enterprise methods the license covers) and:

- answers `/team` and `/auth/team` on the 127.0.0.1 dashboard port with `Auth::local_route`, after
  the launch-key check (dashfront.rs);
- when `~/.brahma/auth/config.json` has `public_url` and `listen` (`brahma remote enable`), serves the
  team listener: `auth::web::router` (the gate, `/auth/*`, the account and team pages) in front of
  `/api/chats` (served by the child, per account) and a proxy to the Python dashboard for everything
  else. The proxy adds the bridge token and a `brahma-user` header with the signed-in account
  (`{id, name, email, role}`, ASCII JSON); it removes both headers from every incoming request first,
  so only the front sets them. The Python side reads the account with `dashboard.signed_in`.

The listener takes at most 256 connections, 32 per client address (no per-address cap behind a
proxy, where every connection comes from the proxy), gives a TLS handshake 10 s and closes a
connection idle for 30 s. TLS is tokio-rustls (TLS 1.2 and 1.3, ALPN http/1.1). Every answer carries
HSTS over HTTPS, the dashboard's Content-Security-Policy (added to a sign-in page's own, so both
apply), X-Frame-Options DENY and Cross-Origin-Opener-Policy same-origin. The control op
`team_stop`, and `dashboard_stop`, close it. Outbound sign-in fetches (OIDC discovery, keys, token
endpoints, SAML metadata, wallet status lists) trust the CA bundle in `SSL_CERT_FILE`, else the
system's (`auth/net.rs`); the node sets `SSL_CERT_FILE` for the child from Python's default verify
paths when it is unset.

`brahma remote ...` (the CLI, `brahma/auth/cli.py`, `brahma/ee/saml.py`, `brahma/ee/vc/`) stays in
Python and writes the config. It reads and writes accounts through the same Rust store
(`brahma._native.AuthStore`, `brahma/auth/store.py`), and checks a certificate, an IdP's metadata or
an issuer entry with the Rust code that reads it at sign-in.

#### Request checks

- The Host must be the public URL's host.
- A POST, or an `/api/` or `/auth/` request, whose Origin is another site is refused with 403. So is
  a POST whose Sec-Fetch-Site is cross-site or same-site, or that sends neither header and no
  Referer on the public URL. The message is "this request did not come from this site's own pages".
- Only the SAML assertion endpoint and the wallet's request and response endpoints skip that check,
  because an identity provider or wallet posts to them from another site.
- `/auth/*`, `/account` and `/team` are answered by the gate itself. Anything else needs a session:
  pages redirect to `/auth/login`, and API calls get 401.
- The exception is a GET of `/app/manifest.webmanifest`, `/app/icon-192.png` or
  `/app/icon-512.png`, which the gate passes to the dashboard without a session. They are the same
  fixed public bytes as on 127.0.0.1.

#### Sessions and transport

- The session cookie is `__Host-brahma_session` over HTTPS. It lasts 14 days, ending after 7 idle
  by default (`session_days`, `idle_days`). Only the token's SHA-256 hash is stored.
- POSTs to the `/auth/` routes and every sign-in start and callback count against 40 per IP per 5
  minutes, then answer 429.
- Every response carries X-Frame-Options DENY, `nosniff` and Referrer-Policy same-origin, plus HSTS
  over HTTPS.
- The listener serves TLS 1.2+ with its own certificate, or listens on a loopback address behind a
  reverse proxy, where the client IP is the last X-Forwarded-For entry.
- The 127.0.0.1 listener is unchanged except that `/team` and `/auth/team` are answered there by
  `local_route` without sign-in.
- A bad setup logs "the team listener did not start: ..." and the node keeps running.

#### Owners and members

Accounts are owners or members. For a member:

- `/api/chat` drops `eyes`, `ambient`, `speak`, `voice_input` and `connectors` from the body;
- live-view events for their runs omit `text`, `prompt` and `items`;
- the chat page renders with every capability off, no capability scripts and no links to the
  owner's pages;
- routes outside the chat and their saved chats answer 403 ("members can use the chat; this part of
  the node is for its owners").

`chats.set_scope` gives each signed-in account its own `~/.brahma/users/<id>/chats/` for the
request; the machine's own pages keep `~/.brahma/chats/`. The prefix cache (§7) is per account
(and per privacy mode), so a member's or another account's requests never start from K/V another
account's prompts computed.

`/api/read_ahead` is not in `MEMBER_POST`, so a member's draft gets 403 and is not read ahead (§7,
`--read-ahead`). Only the owner's drafts are.

#### Accounts, methods and licenses

Accounts sit on the `AccountStore` interface (`auth/store.rs`; `FileStore` today).

| Method | Notes |
|---|---|
| `passkeys.rs` | WebAuthn registration and sign-in, ES256/RS256/EdDSA keys, user verification required |
| `oidc.rs` | Google, Microsoft; code flow with PKCE and a nonce, RS256 ID tokens |
| Enterprise methods (SAML 2.0, OpenID4VP wallets; `auth/ee/`) | Load (`teamfront::sign_in`) only when they are configured and the license the node passes in the `team` op covers the feature (`licensing.for_sign_in`); otherwise the team page lists them as held back |

A license is an Ed25519-signed compact JWS at `~/.brahma/license.jws` (`brahma license install
<file>`). `AUTHORITY_KEYS` is empty in the published build, so no license is accepted yet.

## 10. Code map

| Area | Files |
|---|---|
| Node process and CLI | `brahma/node.py` (`run_node`), `brahma/expertd.py` (`ExpertServer`, the node's gRPC front and its bridge), `native/dataplane/src/expertd.rs`, `server.rs`, `bridge.rs`, `native/dataplane/tests/front.rs`, `tests/frontkit.py`, `brahma/config.py` (`NodeConfig`, `opt`, `node_arg_parser`, `node_config`, `node_sizing`, `PERF_FLAGS`), `native/dataplane/src/telemetry.rs` (the report, its views, `clean`), `brahma/precision.py` (`PrecisionMixin`), `brahma/cli.py` (`PRESETS`; `cmd_models_catalog` for `brahma models catalog [NAME]`; `fetch_export` for `brahma models add NAME --from SRC`, an s3:// prefix or a local directory; `dash_port`), `brahma/ports.py` (`ports.json`), `brahma/privatefile.py` (`brahma_home`: where `BRAHMA_HOME` is resolved), `install.sh`, `requirements.lock` |
| Coordinator, registry, placement | `brahma/coordinator.py` (`Routes`, the front's routes as last pushed), `native/dataplane/src/registry.rs` (`Registry`, `hosted_digest`), `native/dataplane/src/leases.rs` (`LeaseKeeper`), `native/dataplane/src/coordinator.rs` (moves, invalidations, the host ops), `brahma/routing.py` (`hosted_digest`, the registry fetch), `native/dataplane/src/routing.rs` (`Router`: route cache and host choice), `brahma/aiotasks.py` (`spawn`), `brahma/placement.py`, `native/dataplane/src/routestats.rs` (`RoutingStats`, the recorder; `merge`), `native/py/src/routestats.rs`, `native/dataplane/src/graphplace.rs` (pair solver), `native/dataplane/src/hyperplace.rs` (hosts solver), `native/dataplane/src/coordinator/graph.rs` (plan, migration, hot copies), `native/dataplane/src/coordinator/plasticity.rs`, `native/dataplane/src/linkwatch.rs` (`ZoneLinks`), `native/dataplane/src/coordinator/links.rs` (the watch), `native/dataplane/src/coact.rs` (co-activation facts), `tests/test_routestats.py`, `tests/test_adaptive_zones.py`, `native/dataplane/tests/graph.rs`, `native/dataplane/tests/plasticity.rs` |
| Graph store and reasoning | `native/dataplane/src/hexastore.rs` (placement, reads, writes, handoff, idle compaction, the `store` ops), `triplestore.rs` (the node's durable slice), `hashring.rs`, `brahma/reasoner.py` |
| Knowledge from chats ([knowledge.md](knowledge.md), [mesh-policy.md](mesh-policy.md)) | `brahma/knowledge.py` (`KnowledgeStore`, `Knowledge`, `Schema`, `pattern_triples`, `grounded`), `brahma/rules.py` (`parse`, `parse_chain`, `evaluate`), `brahma/reasoner.py`, `brahma/meshpolicy.py` (`agreement`, `derived_terms`, `combine`), `docs/mesh-policy.schema.json`, `brahma/cli.py` (`cmd_knowledge`), `bench/knowledge_precision.py`, `tests/test_knowledge.py`, `tests/test_rules.py`, `tests/test_meshpolicy.py` |
| Several models | `brahma/multimodel.py` (`ModelSet`, `split_eid`, `serves`, `EXPERT_ID`), `brahma/orchestrator.py` (`Orchestrator`, `classify`, `NaiveBayes`, `capabilities`), `Coordinator.model_members` / `cannot_host` / `expert_ids`, `ShardNode._load_extra_models`, `tests/test_multimodel.py` |
| Hot-expert copies and router rebalancing | `native/dataplane/src/coordinator/graph.rs` (`refresh_hot`, `HOT_SHARE`), `brahma/coordinator.py` (`copies_wanted`, `op_hot_replicas`), `brahma/hfengine.py` (`_split_rows`, `SPLIT_MIN_ROWS`, `_count_rows`), `brahma/kernels.py` (`rows_exact`), `ShardNode.rows_exact`, `brahma/router_balance.py` (`rebalance`, `load_text`, `RebalanceError`; `brahma models rebalance`), `tests/test_hot_replicas.py`, `tests/test_router_balance.py` |
| Personal copies | `brahma/personal.py` (`personalize`, `importance`, `retrain`, `carve`, `chat_text`, `PersonalError`; `brahma models personalize`), `brahma/router_balance.py` (`forward`, `moe`), `tests/test_personal.py` |
| Models | `brahma/hfmoe.py`, `brahma/hfengine.py`, `brahma/hedging.py`, `brahma/library.py` (`brahma models add`: the Brahma model library), `brahma/model_graph.py` (`build_facts`, `graph_summary`), `brahma/catalog.py` (the models catalog; `catalog.record_ingest`, called from `Coordinator` after the model-graph ingest; `scripts/models_page.py` builds site/models.html), `tests/graph_forward.py`, `brahma/shard_forward.py`, `brahma/kernels.py` (`ExpertKernel`, `precision_costs`, `f16_native`, `rows_bucket`), `brahma/qkern.py` (`swiglu`, `swiglu_f16`, `use_threads`, `gemm_rows`), `brahma/lru.py`, `brahma/quant.py`, `brahma/weights.py` (safetensors expert, kernel and dense files; migration), `brahma/expert_format.py` (the expert file spec, reader, writer, digest) |
| Generation ([generation.md](generation.md)) | `native/dataplane/src/generate/mod.rs` (routes, member ops, `hosts`), `models.rs` (`MODELS`, `pins.json`), `install.rs` (`cli`), `service.rs` (`Service`, `Settings`, `placed`, `parse`), `encode.rs` (PNG, WAV); `native/generate/src/` (`flux.rs`, `vega.rs`, `wan.rs`, `ace.rs`, `webp/`); `native/ggml-sys/src/graph.rs`; `native/dataplane/src/pages/chat.html` (`GEN_RE`, `genSubmit`); `brahma/expertd.py` (`generate_args`), `brahma/cli.py` (`cmd_generate`, `GENERATE_KEYS`); `bench/generate_bench.py` |
| Capabilities ([capabilities.md](capabilities.md)) | `brahma/capabilities/__init__.py` (registry, settings, lookups), `brahma/capabilities/perception.py`, `native/dataplane/src/pages/settings.html` |
| UI | `brahma/dashboard.py`, `brahma/chat_page.py`, `brahma/chats.py` (`import_chats`), `brahma/claude_import.py` (`brahma import claude`), `tests/test_claude_import.py`, `brahma/effort.py` (`Sampling`, `sampling_for`), `brahma/models_api.py`, `brahma/explore_page.py`, `brahma/graph_page.py`, `brahma/viz_page.py`, `brahma/appnav.py` (the shared nav), `brahma/apptheme.py` (the stylebook tokens), `brahma/appinstall.py` (the installable app, [app.md](app.md)), `brahma/appicons/`, `tests/test_appinstall.py`, `brahma/netmap/` (`__init__.py` `build`/`locate`, `page.py`, `globe.js`, `geo.json`; the Network page), `scripts/build_geo_data.py`, `tests/test_appnav.py` |
| Sign-in ([sign-in.md](sign-in.md)) | `native/dataplane/src/auth/` (`web.rs` gate and pages, `store.rs`, `passkeys.rs`, `oidc.rs`, `jose.rs`, `flows.rs`, `methods.rs`, `config.rs`, `ui.rs`, `net.rs`), `native/dataplane/src/teamfront.rs` (the team listener), `dashfront.rs` (the 127.0.0.1 team page), `native/py/src/auth.rs` (the CLI's bindings); `brahma/auth/` (`cli.py`, `config.py`, `store.py`, `jose.py`, `local.py`), `brahma/licensing.py`, `scripts/license_tool.py`, `tests/teamnode.py` |
| Enterprise (commercial license, not AGPL) | `native/dataplane/src/auth/ee/` (`saml.rs`, `vc/`); the CLI: `brahma/ee/saml.py`, `brahma/ee/vc/__init__.py` |
| Senses: voice ([voice.md](voice.md)) | `native/dataplane/src/senses/` (the senses host process; `client.rs` starts and calls it, `web.rs` is the dashboard's routes, `speech.rs` the spoken replies and the mesh ops), `native/senses/` (speech to text, voices, listening), `native/onnx/` (ONNX Runtime), `brahma/senses/{client,models,graph}.py`, `brahma/senses/ears_listener/` (Swift), `scripts/build_ears.sh`, `sim/voice_latency.py`; tests `tests/test_voice.py` and the `*_tests.rs` beside each Rust module |
| Senses: eyes ([vision.md](vision.md)) | `native/dataplane/src/senses/eyes.rs` (senses-host plugin), `native/vision/` (models, scene, watcher, camera), `eyes_web.rs` (the dashboard's routes), `look.rs` (looks kept for the chat) and `eyes_mesh.rs` (`vision_call`) beside it, `native/dataplane/src/pages/eyes.js` (the camera button), `brahma/senses/eyes_models.py` (downloads), `brahma/senses/eyes_graph.py` (graph facts) |
| Network calibration and multipath | `brahma/netprobe.py`, `brahma/multipath.py`, `native/dataplane/src/nettwin.rs` (`NetTwin`, `snapshot`, `path_of`, `constant_ms`; learned path latency), `tests/test_nettwin.py` |
| LAN transport security | `brahma/meshtls.py`, `brahma/rpc.py` (`lan_channel`, `PeerPool`, `FEDERATION_MAX_RECEIVE`), `native/dataplane/src/meshca.rs`, `native/dataplane/src/discovery.rs` |
| Federation | `brahma/identity.py`, `brahma/membership.py` (`FederationFront`, `clean_member`), `native/dataplane/src/federation.rs`, `native/dataplane/src/fedcert.rs`, `native/dataplane/src/expertd.rs` (`FederationGate`), `native/dataplane/src/limits.rs` (`ByteBudget`, `Lease`), `native/dataplane/src/publicnet.rs` (P2 pool, DHT), `native/dataplane/src/relay.rs`, `native/dataplane/tests/federation.rs`, `tests/test_federation_node.py`, `native/dataplane/src/gateway.rs`, `native/dataplane/tests/gateway.rs`, `tests/test_gateway.py` |
| Verification, receipts, privacy | `brahma/verify.py`, `native/dataplane/src/receipts.rs`, `brahma/privacy.py`, `native/dataplane/src/netplace.rs`, `brahma/operator_page.py` |
| Native kernels | `native/Cargo.toml`, `native/rust-toolchain.toml`, `native/kernels/src/{cpu,expert,matrix,kf32,kdot,kbf16,kq8,conv,pool,store,safetensors,selfcheck,reference}.rs`, `native/kernels/src/bin/kbench.rs` (`brahma-kbench`), `native/py/src/lib.rs`, `native/py/python/brahma/_native.pyi`, `brahma/kernels.py` (`set_native`, `native`, `native_kernel`, `run_layer`, `exact_dtype`, `numeric_dtype`, `NATIVE_DTYPES`, `INT8_TOL`), `.github/workflows/native.yml`, `tests/test_native_kernels.py`, `bench/native_experts.py`, `bench/native_greedy.py`, `bench/aws/native_kernels.sh` (not run yet) |
| Prefill wire | `brahma/quant.py` (`make_frame`, `split_frame`, `expand_frame`, `frame_results`, `unframe_results`, `prefill_encoding`, `_fp8_codes`), `brahma/hfengine.py` (`_wire_enc`, `_sends_frames`), `brahma/node.py` (`_read_frame`), `native/dataplane/src/{quant,server,client}.rs`, `tests/test_prefill_wire.py`, `bench/prefill_wire.py` (results in `bench/results/prefill-wire-2026-11-22/`) |
| Performance | `native/engine/src/gen.rs` (`Generator`: token loop, batcher, `PrefixCache`, speculation), `native/engine/src/draft.rs` (`Drafter`, `Window`, `Stats`, `MAX_DRAFT`), `native/engine/src/sample.rs` (`judge`, `distribution`, `nucleus`), `native/dataplane/src/chat/node.rs` (`NodeChats`), `native/dataplane/src/meshremote.rs` (experts held elsewhere), `native/dataplane/src/chatplace.rs` (chat placement), `brahma/hfengine.py` (`prompt_threads`, admission), `brahma/loopprobe.py` (`LoopProbe`, telemetry `performance.loop`; `tests/test_loopprobe.py`), `bench/flat_mesh.py` and `bench/aws/scaleload.py` (every node an entry; results in `bench/results/flat-mesh-2026-11-27/`), `brahma/hfmoe.py` (`group_rows`), `native/engine` (`forward.rs`, `delta.rs`), `brahma/kernels.py` (`ExpertKernel.rows`, `ExpertKernel.gemm`, `native_rows_max`, `rows_bucket`, `f16_native`, `run_layer`), `bench/native_rows.py`, `brahma/qkern.py` (`swiglu`, `swiglu_f16`, `use_threads`, `gemm_rows`), `brahma/node.py` (`_admit`, `remote_batches`, `_in_thread`), batches by link (`plan`, `call_share` and `join_parts` in `native/dataplane/src/client.rs`; `quant.row_step` and `concat_rows`; `federated_link` in `brahma/node.py`), `bench/expert_rows.py` (results in `bench/results/expert-throughput-2026-11-16/`), `native/py/src/sampling.rs`, `sim/perf_benchmark.py --prompt-set default\|context` (results in `bench/results/speculate-local-2026-11-16/`), `bench/expert_load.py` (results in `bench/results/expert-load-2026-11-16.txt`), `tests/test_weights.py` |
| Mesh profile | `native/dataplane/src/meshprofile.rs` (`decide`, `MeshProfile`), `brahma/node.py` (`_mesh_profile_update`, `_mesh_profile_loop`); tests `native/dataplane/src/meshprofile_tests.rs`, `tests/test_meshprofile.py`; check `sim/mesh_profile_check.py` |
| Prompt work on a token node (item 5b) | `brahma/hfengine.py` (`read_ahead`, `_ra_loop`, `read_ahead_stats`, `READ_AHEAD_MIN_NEW`), `native/engine/src/gen.rs` (`Generator`, `PrefixCache`), `native/dataplane/src/chat/node.rs` (`NodeChats`), `native/dataplane/src/chatplace.rs` (chat placement), `brahma/dashboard.py` (`_read_ahead`, `READ_AHEAD_SKIP_KEYS`), `brahma/chat_page.py` (`raSoon`, `raSend`), `brahma/lru.py` (`LRUExpertCache.warm`), `brahma/node.py` (`spawn_warm`, `op_warm_experts`, `channel_for`, `_perf_parts`), `native/dataplane/src/telemetry.rs`; tests `native/dataplane/tests/chatnode.rs`, `native/dataplane/tests/chatplace.rs`; bench `bench/chat_contention.js` (results in `bench/results/{read-ahead,prompt-sched,stagger}-2026-11-17/`) |
| Data plane (brahma-expertd and the Rust fan-out) | `brahma/expertd.py` (`ExpertServer`, `native_ok`, `find_binary`), `native/dataplane` (brahma-expertd and the Rust client), `native/py/src/dataplane.rs` (`DataPlane`), `brahma/hfengine.py` (`HFEngine._native_plane`, `_native_layer`, `_fast_local`), `brahma/node.py` (`run_node`, `_data_plane_parts`), `native/dataplane/src/telemetry.rs`, `tests/test_dataplane.py`, `bench/dataplane_rtt.py`, `bench/dataplane_mesh.py`, `bench/aws/round5/` (`track_dataplane.sh`, results README), `native/dataplane/src/server.rs` (`Engine::dispatch`, batch admission), `native/dataplane/src/pool.rs` (`Pool`; the two lanes `SMALL_ROWS`, `BIG_QUEUE`), `native/dataplane/tests/mesh.rs` (`a_batch_over_the_row_limit_is_admitted_whole`), `bench/aws/r7ab/` (the 18 November A/B drivers) |
| Paired devices ([devices.md](devices.md), [attach-protocol.md](attach-protocol.md)) | `brahma/devices/{wire,registry,hub,client,fixtures}.py`, `proto/attach.proto`, `brahma/generated/attach_pb2.py`, `devices/fixtures/v1/`, `devices/android/` (Kotlin core, CLI, app), `devices/apple/` (Swift package, `brahma-device` CLI, SwiftUI app), `tests/test_devices.py`, `tests/test_devices_wire.py` |
| Connectors ([connectors.md](connectors.md)), attachments ([attachments.md](attachments.md)) | `native/dataplane/src/connectors/` (`Connectors`, `Conn`, `Catalog`), `native/dataplane/src/pages/connectors.html`, `native/media/` |
| MCP server ([mcp-server.md](mcp-server.md)) | `native/dataplane/src/mcpserver.rs` (`TOOLS`, `serve`, and its tests), `native/dataplane/src/chats.rs` (`Store`), `brahma/cli.py` (`cmd_mcp`), `tests/test_mcp_server.py` (over stdio) |
| Mybrahma node and feature-use counts (mybrahma-node.md, mybrahma-api.md) | `brahma/mybrahma/agent.py` (`Agent`, heartbeat under `Store.usage_lock`), `brahma/mybrahma/store.py` (`Store`, `shared_lock`, `_StateLock`), `brahma/usage.py` (`bump`, `for_request`, `PAGES`, `ACTIONS`, `take`, `done`, `set_enabled`, `discard`, `MAX_BATCH`, `MAX_LOG`), `brahma/cli.py` (`cmd_telemetry`, the `usage.bump` in `main`), `supabase/nodes.sql` (`nodes.clean_usage`, `nodes.add_usage`, `mb_admin_overview`), `supabase/nodes_unpair.sql` (heartbeat `usage_id` dedupe via `nodes.nodes.last_usage_id`, `mb_admin_user`), tests `tests/test_usage.py`, `tests/test_mybrahma_node.py`, `tests/test_mybrahma_backend.py`, `tests/test_cli.py` |
| Support intake and issue log (support.md) | `supabase/issues.sql`, `supabase/functions/support/{index,bot,email,escalate,triage,store,http}.ts`, `supabase/email/Code.gs`, `site/issues.html`, `site/main.js` (`initIssueLog`, `initSupportBot`), `supabase/functions/tests/support_test.ts` |
| Site analytics, beta admin, help bot (docs/site.md) | `site/analytics.js`, `site/helpbot.js`, `site/insights.html`, `site/insights/`, `supabase/ratelimit.sql`, `supabase/analytics.sql`, `supabase/beta_admin.sql`, `supabase/functions/{beta-mailer,help-bot,_shared}`, `scripts/build_helpbot_knowledge.py`, `tests/test_site_analytics.py`, `supabase/functions/tests/functions_test.ts` |
| Versions (releases.md) | `brahma/version.py`, `scripts/release.py` (also keeps the site footers' `data-release` marker in step: `SITE_PAGES`, including the `scripts/build_site_docs.py` template), `tests/test_site_release.py` |
| Simulation | `sim/`, `sim/vertex_shard_benchmark.py`, `sim/perf_benchmark.py` (`--graph-plan VARIANT`, `--plan-during VARIANT`, `--graph-rounds` (6), `--timeline`, `--change NODE[-NODE]:PROB:MS[+BASE]`, `--change-at`, `--settle`, `--slow ...:MS+BASE`; `sim/_slow_node.py` reads `BRAHMA_SLOW_FILE` to change the delay mid-run), `sim/route_log.py` (logs a real model's routing to `.npz`), `sim/hyper_fanout.py` (hosts per layer under hash, pairs and hosts on held-out tokens); local results in `bench/results/coact-local-2026-11-15`, `zones-local-2026-11-15`, `coact-facts-local-2026-11-16` and `hyper-local-2026-11-16` |
| Benchmarks on real machines | `bench/aws/` (Terraform test bed, `remote.tf` and `remote/` for the optional cross-region nodes in eu-west-1 and ap-southeast-1 with `-var remote=true`, `run.py` with `mesh --remote euw1,apse1`, `measure.py`, `hub.py`, raw runs in `bench/aws/results/`; `run.py sync-code --rev REV --dir DIR` ships another commit beside the current code for an old-vs-new A/B on the same hosts, `mesh --code DIR --rev REV --ready-timeout S`, `models NAME --on ID --pick IDS`, `floor --pick IDS --code DIR`; `main.tf` `node_disks` sets per-node root volumes; `bench/aws/round4/` has the track scripts, among them `track_a_lease.sh` and `track_a_softlease.sh`, `summary.py` and `grab_logs.py`; `run.py native` builds brahma-expertd and `brahma._native` on every host; `bench/aws/round5/` has `track_dataplane.sh` (python, native, fanout and fanout-quic layouts, labels `r5-dp-*`), `prep_models.py` (converts the bucket's legacy torch.save models to safetensors under `models-st/` and syncs every node) and a README with the results; `bench/aws/round6/` has `track_auto.sh` (python, auto and fanout layouts with both data-plane flags spelled out, labels `r6-*`) and a README with the results; `measure.py` fills the `sim/perf_benchmark` options it does not set with their defaults), `bench/results/lease-load-before.json` and `lease-load-after.json` (from `bench/lease_load.py`, removed with the Python registry) and `bench/replica_choice.py` (a model; results in `bench/results/replica-choice.json`), local, `scripts/build_charts.py` and `tests/test_site_charts.py` (site charts drawn from `bench/aws/results/`), `bench/devicefarm/` (`farm.py`, `package.sh`, `android-testspec.yml`) |
| Tests for discovery and registry | `native/dataplane/tests/coordinator.rs` (registry, transactions, leases, digest renewals, batched invalidations, suspicion, the #66 scenarios, two-phase moves), `tests/test_coordinator_front.py` (the coordinator node and its real front), `tests/test_components.py` (unicast beacons, the stall guard), `tests/test_leases.py` (heartbeats, route updates, the coordinator's copy of the routes and its move policy, replica choice) |
| Tests for the Network page and security fixes | `tests/test_netmap.py`, `tests/test_security_fixes.py`, `tests/test_security_reaudit.py` (Explorer escaping, cleaned member records, the untrusted-peer capacity bound, the beacon time window, the federation port's per-source and read-time limits) |
| Tests for ports | `tests/test_ports.py` (LAN and dashboard port fallback, `NO_REUSEPORT`, second-copy refusal, CLI port lookup), `tests/test_cluster.py` (free discovery and dashboard ports, real LAN ports from `ports.json`) |
