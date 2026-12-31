# Network calibration, multipath and QoS

This is the reference for how a Brahma node measures its network and what it does with the
numbers. It covers calibration at boot, how placement and routing use the measurements, LAN
discovery without multicast, the `/network` page, the mothership and its probe protocol, Link
Weave multipath, DSCP marking, and the status of each piece. It is for engineers who need exact
behaviour.

The profiler measures what a node can compute. Network calibration measures how fast it can
talk, because token speed across machines is set by round trips, not by compute.

## Contents

* [What a node measures at boot](#what-a-node-measures-at-boot)
* [How placement and routing use the measurements](#how-placement-and-routing-use-the-measurements)
* [LAN discovery where there is no multicast](#lan-discovery-where-there-is-no-multicast)
* [Meshes that form by themselves](#meshes-that-form-by-themselves)
* [The Network page (`/network`)](#the-network-page-network)
* [The mothership](#the-mothership)
* [BNP/1, the probe protocol](#bnp1-the-probe-protocol)
* [Link Weave: several internet links at once](#link-weave-several-internet-links-at-once)
* [QoS: marking packets so routers prioritise Brahma](#qos-marking-packets-so-routers-prioritise-brahma)
* [Status](#status)

## What a node measures at boot

The probe runs in the background, about 2 s after start, so it never delays startup or a token.

| Measure | How | Needs |
|---|---|---|
| Internet links | interfaces that carry a default route (`netstat -rn` on macOS, `ip route` on Linux), with their kind: Ethernet, Wi-Fi, iPhone tether, cellular, VPN | nothing |
| Gateway round trip | ICMP echo on an unprivileged datagram socket | nothing (Linux: `net.ipv4.ping_group_range`) |
| Round trip, jitter, loss to the mothership | 10 BNP pings over TCP, per link | a mothership |
| Hop count | the system `traceroute`, per link | a mothership, traceroute installed |
| Bandwidth down and up | adaptive transfers (256 KiB doubling to 32 MiB), 2 streams | a mothership |

The probe runs system tools (`traceroute`, `netstat`, `ip` and similar) through `posix_spawn`, not
`fork`. It runs while the node's gRPC threads are live, and forking a process with live gRPC
threads can wedge its channels. A missing tool gives an empty result.

After boot, the node refreshes latency every 10 minutes with a 2-second probe and no bandwidth
test. Results appear in `brahma status` and in the node's telemetry.

Calibrate now and print the report:

```bash
brahma net                                  # calibrate now and print the report
```

Set a mothership to calibrate against:

```bash
brahma init --mothership probe.example.com:47110   # repeatable, one per region
```

### How placement and routing use the measurements

The code is in `native/dataplane/src/netplace.rs`. Only numbers this node measured itself set distance. What a
peer says about itself can only lower its own weight.

#### Telemetry and peer records

Telemetry and peer records carry a compact summary, `net`: round trip, jitter, hops, down and up
bandwidth, gateway round trip, and link count. Every field is a bounded number. Anything else,
NaN or out of range is dropped. A federated peer's summary arrives in its signed record and is
kept as `net_claim`: signed, but self-reported.

#### Placement

Board-aware placement is the default once peers are configured. It scales an internet zone's 0.5
bonus by two factors:

| Factor | Formula | Clamp |
|---|---|---|
| Round trip | 50 ms / round trip | 0.25 to 2 |
| Bandwidth | bandwidth / 10 MB/s | 0.25 to 1 |

Both are snapped to powers of √2 so noise doesn't re-plan.

* The factors are computed per member and weight that member's capacity, because a peer picks
  its own zone label. A peer that names another peer's zone lowers only its own share.
* A member's round trip is the one the leader measured at its handshake.
* A member's bandwidth is the smaller of the token node's own calibrated uplink and that
  member's claim, so a claim cannot raise anything. The uplink comes from the boot probe and is
  kept across the 10-minute light refreshes, which measure latency only.
* Missing numbers give factors of 1, the P1 behaviour.
* The zone list in the plan summary shows `net_factor` (capacity-weighted), `rtt_factor`,
  `bw_factor` and `bw_mb_s` (slowest member link).
* Zone ordering still uses the slowest member's round trip.

#### Routing to federated peers

Routing to a federated peer uses a live round trip: an EWMA (multipath `LinkState`) of the
expert-call latencies this node times itself. Only batches with at least one OK result count, so
a peer that rejects fast doesn't look close.

That latency includes the peer's queueing and compute, so it is not comparable with a bare
handshake. The federated copies of an expert are scored by live latency only when every one of
them has a fresh estimate (5 samples, latest under 30 s). Otherwise all are scored by the
handshake round trip. That round trip is timed by the node's front (`federation.rs`, the `peer_challenge` call)
and reaches the node as the member entry's `rtt_ms`.

A peer's `net_claim` is never read. NaN, non-positive or non-numeric values fall back to the
inter-board constant, and values are capped at 10 s.

#### Learned path latency

| Setting | Where | Default | Values |
|---|---|---|---|
| `--latency-model auto\|on\|off` | `python -m brahma.node` | `auto` | `auto` trains only on meshes of more than 24 members, so smaller meshes behave as before; `on` trains at any size; `off` never trains |
| `latency_model` | `config.json` key | `auto` | same |

Set it with `--latency-model auto|on|off` on `python -m brahma.node`. The code is in
`native/dataplane/src/nettwin.rs`. It is a small graph network over the links each peer's path
crosses:

| Peer | Links on its path |
|---|---|
| LAN member | This node's access link, its board or `--zone` switch, then, if the member is in another group, the trunk between the two groups and that group's switch, and the member's access link |
| Federated peer | This node's access link and internet uplink, the internet segment for the peer's zone label, and the peer's access link |

Training data and inputs:

* It is trained only on the expert-call latencies this node timed itself (`Router` in native/dataplane/src/routing.rs).
  A peer's `net_claim` and its own measurements are never read.
* Its other inputs are the board, the `--zone` label, LAN capacity and, for a federated peer,
  the handshake round trip this node timed.
* It trains every 30 s off the event loop. Measurements older than 1 h are dropped.

Its predictions are used only while it beats the board constants:

* at least 5 measured peers;
* on a rotating held-out fifth of them (pooled over the last 5 rounds), a median relative error
  of at most 0.5 and at most 0.8 times the constants' error.

While it is in use:

* LAN routing scores a member by this node's fresh live estimate (5 samples, latest under
  30 s), else by the prediction, as `max(1.0, 0.4 × ms)`. This replaces the board constants
  1.0 / 1.5 / 4.0. Federated peers keep the handshake or live round-trip penalty (at least
  4.0). Placement, zone order and RPC timeouts are unchanged.
* Hedging uses the prediction for a host with no reply history, federated peers included. The
  hedge deadline is mean + 2 × jitter, at least 2 ms, so the host is hedged from its first
  calls. The host's own history replaces it once present.
* No prediction is below the fastest measured peer or, for a federated peer, below its
  handshake round trip. None is above 10 s.

Telemetry:

* `latency_model`: `mode`, `active`, `members`, `measured`, `paths`, `links`, `rounds`,
  `holdout_err`, `const_err`, `fit_ms`, `age_s`, and `predicted_ms` for the first 32 peers.
* `hedging.prior_deadlines` counts hedge-deadline lookups that used a prediction (several per
  batch), not hedges sent.

Synthetic results only:

| Setup | Result | Compared with | Source |
|---|---|---|---|
| `nettwin_tests.rs` mesh: 41 members in 4 boards, 60% measured, 10 rounds | Median relative error on unmeasured peers 14.8%, 8.6% and 14.6% (mesh seeds 4, 6, 9) | 59.4%, 38.0% and 59.6% for the board constants | `native/dataplane/src/nettwin_tests.rs` |
| Same, training time in a 4-core Linux container (release build) | About 40 ms per training round after the first (30 steps; the first runs 120) | | `native/dataplane/src/nettwin_tests.rs` |

The test asserts under 25% and under half the constants' on each of the three meshes. The model
does not win on every mesh: on mesh seed 7 of the same generator it stays off (held-out error above
the constants'), and the PyTorch model it replaced did the same on that mesh. Not measured on a
real mesh of more than 24 members.

#### Live round trips

Live round trips per host appear in:

* the node telemetry (`net_live`);
* `/api/state`;
* next to each node on `/viz`;
* the Links tab of the Network page (`/network#links`).

Recording one is about 0.4 µs per remote expert call.

#### Links that change

| Setting | Where | Default |
|---|---|---|
| `--link-adapt on\|off` | `python -m brahma.node` | on |

`--link-adapt on|off` is not a `config.json` key, so the installed node always runs it on. The code is
in `native/dataplane/src/linkwatch.rs`.

Under board placement the coordinator watches the round trip from itself to each zone:

* A zone's sample is the median of its members' call-latency floor (`Router.floor` in native/dataplane/src/routing.rs).
  The floor is the lowest expert call this node timed over the last 10 to 20 s, so queueing
  under load is not read as a slower link.
* A member's floor lapses 30 s after this node last called it.
* A zone with no traffic sample for 15 s is then pinged every 5 s instead (its lowest-numbered
  member, 2 s timeout). A failed ping counts as 2000 ms.
* Traffic and pings each keep their own estimate and their own normal (the best value the zone
  was planned at), so a switch between them is not read as a change.
* Smoothing is asymmetric: worse samples pull the estimate up fast, better ones pull it down
  slowly.

When the plan changes:

| Rule | Value |
|---|---|
| Change threshold | a zone's estimate more than 30% and 0.5 ms away from its planned value |
| Worse link | re-plan at once |
| Better link | re-plan only after 60 s of holding |
| Rate limit | at most once per 5 s |
| Zone factor | normal / planned, clamped to 0.25 to 1, snapped to powers of √2 |

`placement.plan` scales the zone's weight by the factor. Two limits hold on every plan:

* A factor never gives a zone more layers than its members' `max_experts` hold beyond the share
  it had without link factors (when every member advertises `max_experts`).
* Under a mixed wire policy (hybrid, int4), layers move only between zones reached with the same
  encoding. A plan that would still change some layer's encoding is held (summary
  `link_adapt: "held: a layer would change encoding"`).

The zone list in the plan summary shows `link_factor` and `max_layers`. A re-plan emits a
`LINKS_CHANGED` event. Experts whose layer changed zone move first. Then co-activation placement
runs inside each zone.

Slow nodes within a co-activation group, under any placement policy:

* A node whose floor is far above the group's median (more than 2 ms and 1.5 times) gets its
  capacity scaled by median / floor, snapped to a power of two and at least 1/16. So it holds
  few, cold experts (`graph_state` shows `node_factors`).
* This needs measured floors for at least two members.
* The coordinator's own share is never scaled.

Telemetry `performance.fanout.zone_hops_per_token` counts, for decode steps, the layers served
outside the token node's zone.

Zone re-planning when a link slows down, measured in a local run. Not measured on separate machines.

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| 6 node processes in 3 zones on one Mac; zone c's links go from 1 to 15 ms at 60 s; 2 chats; co-activation placement off | Granite | The layer plan changed once, 10 to 15 s later (zone c from 8 to 3 layers), and not again. From 90 to 180 s: 12.0 tok/s, p95 221 ms, same text | 8.5 tok/s, p95 254 ms with the zone plan fixed | prototype.md, `bench/results/zones-local-2026-11-15` |

#### What is not covered

* LAN boards keep their fixed placement bonuses. Their routing penalties stay fixed too, except
  on meshes where the learned latency model (above) is in use.
* A node does not measure bandwidth per LAN board.
* Under board placement each zone's share of layers now also follows its live floor relative to
  its own normal. Within a co-activation group a node whose floor is far above the group's
  median holds fewer, colder experts. Both read the floor, not the mean call latency, so slow
  compute and queueing, which capacity already covers, are not counted twice.
* Routing, the wire encoding and per-peer bandwidth are unchanged. The one routing exception is
  far-copy avoidance (below).
* The wire encoding does not follow the links. Every federated peer gets FP16 under every policy
  except `fp32` and `int4`, and LAN links have no bandwidth measurement to switch on.
* Bandwidth to a specific peer is not measured. Only each node's uplink to its mothership is.

Far-copy avoidance:

| Flag | Where | Default | What it does |
|---|---|---|---|
| `--far-ms` | `python -m brahma.node` | 20 ms, 0 = off | Routing skips any copy, LAN or federated, whose live call latency timed by this node is over that and over 4 times the nearest measured copy's, whenever a nearer copy exists (native/dataplane/src/routing.rs) |

## LAN discovery where there is no multicast

Nodes on a LAN find each other with UDP multicast beacons (`native/dataplane/src/discovery.rs`, run by
the node's front, brahma-expertd). Beacons are
signed with HMAC-SHA256 under the mesh key when one is set (`BRAHMA_CLUSTER_KEY`, which
`brahma run` sets from `config.json`).

Cloud VPCs and some VLANs carry no multicast. So a node can also send the same signed beacon by
unicast to a list of addresses, every beacon interval (0.5 s by default), alongside the
multicast.

The flag exists on `python -m brahma.node` (other node flags omitted here):

```bash
BRAHMA_CLUSTER_KEY="$MESH_KEY" python -m brahma.node --node-id 1 --host 10.0.1.11 --beacon-peer 10.0.1.12 --beacon-peer 10.0.2.13
```

The same list can come from the environment. `brahma run` started from a shell also passes it
through to the node it runs:

```bash
BRAHMA_BEACON_PEERS=10.0.1.12,10.0.2.13 brahma run
```

| Setting | What it does |
|---|---|
| `--beacon-peer ADDR` | Repeatable. One address per flag. |
| `BRAHMA_BEACON_PEERS` | A comma- or space-separated list, added to the flags |

How the list is used:

* Names resolve once at start, to IPv4 (no DNS on the beacon path). Restart the node to pick up
  a changed address.
* This node's own address (`--host`, or `--mcast-if`) and duplicates are dropped. A name that
  does not resolve is logged (`unicast beacon peer X does not resolve; skipped`) and skipped.
* List every other node on each node, as `bench/aws/run.py` does. A node only hears the beacons
  sent to it, and the leader's membership view only holds the nodes the leader hears.
* A member that this node hears, but whose own beacons say for 3 s that it does not hear this node,
  gets the beacons by unicast without being listed, until it leaves the mesh. This covers a router or
  firewall that drops multicast in one direction. The log says `peer N does not hear this node's
  multicast`.
* Unicast beacons are signed and checked with the mesh key exactly like multicast ones. Nothing
  new listens: the beacon socket was already bound to the port on every address, so it receives
  both copies. Unicast changes neither the beacon format nor the Brahma protocol.
* `config.json`'s `beacon_peers` holds the list for nodes run by `brahma run`, the login service
  and the desktop app: `brahma lan peer add IP` writes it, and `brahma run` passes each entry as
  `--beacon-peer`. `brahma lan peer` takes LAN IPv4 addresses only, and a running node takes a new
  list at once (`POST /api/lan/peers`). `brahma init` and `brahma join` keep the list. The same
  list also carries the automatic LAN mesh's hellos ([below](#if-your-router-blocks-multicast)).
  The login service does not pass `BRAHMA_BEACON_PEERS`.

### Ports to open

Open both of these between the hosts:

| Port | Protocol | Under `brahma init` and `brahma run` | Under `python -m brahma.node` |
|---|---|---|---|
| Beacon port | UDP | 47100 | 45007 by default (`BRAHMA_MCAST_PORT`) |
| LAN port | TCP | 47101 by default | `--port`, default 50051 |

If another program holds the LAN port, the node listens on a free port the OS picks instead. It
logs which one (`LAN port N is in use by another program: listening on M instead`), and peers
learn it from the beacon. A firewall rule for the configured port does not cover the moved one.
Free that port, or choose an unused one (`brahma init --port N`, or `--port` on
`python -m brahma.node`) and open that.

### When a LAN peer goes quiet

| Setting | Default | What it does |
|---|---|---|
| `miss_limit` | 3 beacons (3 x 0.5 s = 1.5 s) | A peer not heard for this long is checked with other peers' reports |
| `MAX_HEARD` | 512 peers | How many peers each beacon's `heard` list carries, with how long ago each was heard |
| `--beacon-suspect` | 2 x the beacon window, 3 s | Extra seconds a suspect peer stays before it is removed |

1. A peer this node has not heard for `miss_limit` beacons stays in the view while any peer this
   node still hears reports hearing it in its last window.
2. When nobody reports it, the peer becomes suspect (log: `peer N silent X s: suspect`) but stays
   in the view.
3. It leaves after `--beacon-suspect` more seconds with no word of it from anyone (log:
   `peer N silent X s and nobody hears it: removed`).
4. A suspect peer heard again, directly or through another peer, is put back (`peer N is back`).

`--beacon-suspect` is a `python -m brahma.node` flag (`NodeConfig.beacon_suspect_s`). It is not in
`brahma init` or `config.json`, so nodes started by `brahma run` use the default.

A node that stops sends a signed `leaving` beacon. Its LAN peers drop it at once
(`peer N left the mesh`), but only if the leave is newer than its latest beacon.

If a node's own event loop stalled for longer than the beacon window between checks, it was not
reading beacons either. So it gives every LAN peer a fresh window instead of expiring them all
(log: `discovery loop stalled <N>s; not expiring LAN peers for it`). Federated peers keep their
absolute lease, which still lapses, and other nodes still expire a node that went silent.

### Replay protection

Every beacon signs `boot` (8 random bytes, hex, new at each start), `seq` and `sent`, and replays
are refused.

Clock check:

* When both clocks are set (on or after 2024-01-01, `CLOCK_SET_AFTER`), a beacon sent more than
  60 s before or after the receiver's clock is refused (`discovery.BEACON_WINDOW_S`, the same
  window as LAN calls). So the clocks of a mesh's LAN machines must agree within 60 s.
* If either clock is not set yet (a time before 2024, such as a Raspberry Pi before NTP), the
  beacon is judged by the sequence rules alone.

Sequence rules, per sender:

* `seq` must grow within a boot.
* An old boot is refused.
* A new boot is accepted only if it was sent later than the last beacon accepted from that
  sender, or the sender had left the view.
* A sender that once sent `seq` cannot drop back to beacons without it.

The state is kept for up to 4096 senders (`MAX_SEQ_STATE`). Refused beacons count as replays and
as rejected.

### Membership views

Every beacon carries its sender's view `epoch`. The leader's also carries `view_digest` (16 hex
digits of SHA-256 over canonical JSON).

* The full view rides in the beacon only while its JSON is at most 1024 bytes
  (`INLINE_VIEW_BYTES`).
* A larger one is fetched from the LAN leader over its gRPC port (Control op `view`, 2 s
  timeout). It is adopted only if its epoch, leader and digest match the signed beacon.
* Fetches and failed fetches are counted (`view_fetches`, `view_fetch_failures` on the node's
  `Discovery` object). These counts and the replay count are not yet in telemetry or
  `/api/state`.

So the node's TCP port must be open between LAN hosts as well as the UDP beacon port, as the
port table above already requires. Federated leaders' views still come with the handshake.

These fields and the `view` op are additive and did not change the Brahma protocol version. Not
yet covered, and not marked by a protocol bump: a node on an earlier build reads the view only
from the beacon. Once a new leader's view is over 1024 bytes (a few members), an older follower
stops receiving it. An older node beside a new one is safe only while the new one is not the
leader, or while the view stays that small.

### Measured on AWS

One VPC: a 24-node EC2 mesh in one VPC (us-east-1, three availability zones) formed in 4.0 s
with unicast beacons. So did every mesh from 4 to 24 nodes after the mesh-startup fix (c31d56a)
(prototype.md, 2026-11-14).

Across regions (2026-11-14 rerun):

* 8 us-east-1 nodes plus one c7g.medium in eu-west-1, in ap-southeast-1, or both.
* Each remote node is in its own VPC, peered with the main us-east-1 VPC but not with the other
  remote VPC (`bench/aws/remote.tf`, applied with `-var remote=true`; then `bench/aws/run.py mesh`
  with `--remote euw1`, `--remote apse1` or `--remote euw1,apse1`).
* Unicast beacons and mesh-key mTLS worked unchanged between us-east-1 and each remote region.
* Placement was the plain ring (the `--placement` default), with no zone awareness.

| Setup | Model | Result | Source |
|---|---|---|---|
| All nodes local | Granite, one chat | 5.9 tok/s | `bench/aws/results/xr-granite-8*.json`, prototype.md, 2026-11-14 rerun |
| One node 69 ms away | Granite, one chat | 1.0 tok/s | same |
| One node 220 ms away | Granite, one chat | 0.4 tok/s | same |
| Both remote nodes | Granite, one chat | 0.3 tok/s | same |

In the one-remote runs the far node held only 67 to 69 of the 768 experts, yet it set the pace of
every token. The p50 per token grew by about 0.78 s at 69 ms and 2.2 s at 220 ms, roughly 10 to
11 round trips over Granite's 24 layers. This is the cost that federated zone-aware placement
([federation.md](federation.md)) is designed to avoid.

Across six regions (round 4, 2026-11-15):

* 8 c8g.xlarge in us-east-1 (three availability zones) plus one node in each of us-east-2,
  us-west-1, eu-west-1, eu-central-1, sa-east-1 and ap-southeast-1.
* Each remote node in its own VPC peered with us-east-1 (`bench/aws/round4/track_d.sh`).
* Unicast beacons and mesh-key mTLS worked across all six regions.

Round trips (average of 5 pings per run, from the mesh's node 1, the us-east-1 coordinator):

| Region | Round trip (ms) |
|---|---|
| us-east-2 | about 10 to 15 |
| us-west-1 | 58 to 60 |
| eu-west-1 | 68 to 69 |
| eu-central-1 | 92 to 93 |
| sa-east-1 | 112 to 114 |
| ap-southeast-1 | 212 to 229 |

One Granite chat, by setup (`bench/aws/results/r4-*-xr-*.json`, prototype.md,
2026-11-15 round 4):

| Setup | us-east-2 | eu-west-1 | ap-southeast-1 | All six |
|---|---|---|---|---|
| Plain ring placement, old build (c05b742) | 2.9 tok/s | 1.1 | 0.3 | 0.3 |
| Plain placement, new build (BF16, `--far-ms 0`) | 3.3 | 1.2 | 0.4 | |
| Zoned, new build (BF16 experts and dense) | 7.4 | 8.7 | 8.3 | 7.3 |

* The zoned runs used a zone label on each node (`--zone`, set by `run.py mesh --zones`: `use1`
  for the us-east-1 nodes, the site name for a remote one), `--expert-replicas 2
  --replica-zones spread`, `--wire-policy fp16` and `--far-ms 5`.
* For comparison, the 8 us-east-1 nodes alone ran at 9.3 tok/s (BF16, no replicas).
* In the two six-region zoned runs (BF16 and INT8 experts), 24 of 30 chats gave the FP32
  reference's exact text.

What was measured is zone-spread replicas on LAN members, not federated placement:

* Every node joined one mesh as a LAN member over the peered VPCs. A LAN member's `--zone` is
  carried in its member record, where `placement.zone_of` reads it.
* Primary placement was still the ring (the `--placement` default).
* The zone labels drove two things. `--replica-zones spread` gives each expert's second copy to
  a zone that has none, the coordinator's zone (us-east-1) first. Routing skips a copy whose
  live call latency is over `--far-ms` (and 4 times the nearest copy's) when a nearer one exists.
* Federated peers never get replicas (`Coordinator.replica_targets` only places them on members
  without a federation key, `_replica_room`).
* Federated board-aware placement with network calibration has not been run across regions yet.

## Meshes that form by themselves

`native/dataplane/src/lanmesh.rs`, run by the node's front, brahma-expertd (the dashboard and
`brahma lan` reach it through `brahma/membership.py`). Beside the mesh's own beacons, a node on its LAN address sends a hello on
UDP 47104 (the same multicast group, 239.255.10.1) every 2 s for its first minute, then every
15 s. The hello names the node key, a hash of the mesh key (`mesh_id`, which does not reveal the
key), the mesh's size, its address and the handshake port, and is signed with the node key. A
hello older than 60 s, signed wrongly, or naming an address outside the private, loopback and
link-local ranges is dropped.

Two nodes whose `mesh_id`s differ handshake on TCP 47105. The lower node key
dials. If it doesn't get through within 20 s of the other hearing it (it may not hear the other's
hellos, or a firewall may stop its calls), the higher one dials. While one call is under way each
end refuses another, so they never make two:

1. `hi`: node key, mesh id, size, name, model (identity and name), and a SHA-256 commitment to an X25519 share and a nonce.
2. `reveal`: the share and nonce, checked against the commitment.
3. `sig`: Ed25519 over the whole transcript. A node cannot claim a key it cannot sign for.
4. HKDF over the X25519 secret and the transcript gives a ChaCha20-Poly1305 session key and the
   6-digit code both owners see.

Inside the session each side says whether the other's key is on its Mybrahma account (checked
against the account's device list, refreshed at most every 10 minutes), and whether it is activated
itself. Both keys on one account: merge. Anything else: a join request on both nodes, which needs an
approval on each. The keeper sends its mesh key sealed in the session; the joiner saves it to
`config.json` and restarts with it. A joiner that stops being a coordinator still serves its own chat
and Settings on 127.0.0.1 (`--member-ui`).

### Find a device on your Wi-Fi

Settings > Devices on your Wi-Fi, and the activation screen of a new device, list the nodes whose
hellos were heard in the last 45 s. Being listed links nothing. **Link** on either device runs the
handshake above, whichever key is lower, and opens the same request, with the same 6-digit code, on both.

When exactly one of the two is activated, approving on both also puts the new device on the account:

1. The activated node makes a pairing token bound to the other's node key (`sub`; it works once, for
   10 minutes) and sends it inside the sealed session. It makes none before both approvals.
2. The other node pairs with it, as `brahma pair LINK` does, and answers whether that worked.
3. The two meshes become one. On a tie in size the activated node's mesh is kept.

If pairing fails, nothing is merged and both screens say why. The hello carries no account, activation
state or chat details, so a listener on the Wi-Fi learns only the fields named above.

**Hidden devices.** The switch "Let other devices find this one" (`lan_hidden` in `config.json`,
`--lan-hidden on`) stops the hellos and drops handshakes from others. A hidden node still hears others,
can start a link itself, and joins its own account's devices. The mesh it is already in still knows it.

When the two nodes run different models, the join request says so on both nodes before anyone
approves (`models_note` in `GET /api/lan`, `brahma lan` and Settings). Approving is safe: the nodes
share a mesh but no experts ([architecture.md](architecture.md#which-model-a-member-runs)). A
same-account merge asks nobody, so it records the difference in the node log and in the recent outcomes.

| Limit | Value |
|---|---|
| Open requests per node | 4 |
| Request lifetime | 10 minutes, then not asked again for an hour |
| After a denial | the node that was refused can't ask again for a day. The owner who refused can still press Link |
| Found devices listed | 64 |
| One handshake step | 10 s |

| Flag | Default | What it does |
|---|---|---|
| `--lan-auto on\|off` | `on` | the hellos and handshakes. `brahma lan auto off` sets it in `config.json` |
| `--lan-hidden on\|off` | `off` | keep this node out of other devices' searches (above) |
| `--lan-pair-port N` | 47105 | the handshake port. `lan_pair_port` in `config.json` |
| `--mcast-port N` | 45007 | the mesh's beacon port. `brahma run` passes 47100 |

Ports to open between LAN machines for it: UDP 47104 and TCP 47105.

What `/api/lan` (`hellos`), `brahma lan` and Settings report:

| Field | Meaning |
|---|---|
| `sent` | hellos this node sent to the group |
| `failing`, `last_error` | whether the latest send failed; the last failed send's errno, error, time and `hint` |
| `heard`, `last_heard_s` | valid hellos from other nodes (this mesh's too), and how long ago the last one came |
| `hint` | the send error's meaning while sends fail; after 180 s of sending fine with nothing heard, that the router may block multicast and how to add a machine by address |

The log warns (`lan: hello not sent to 239.255.10.1:47104 (errno N: ...). <hint>`) on the first
failed send and whenever the error changes; repeats are debug, and `lan: hellos are sent again`
follows a recovery.

### If your router blocks multicast

Some routers drop multicast between their clients (seen on a TP-Link Deco network: no hello
crossed between two Macs, even on one Deco unit, while unicast TCP and UDP did). Then add each
machine by address, on every machine:

```bash
brahma lan peer add 192.168.68.76
```

Each node sends its hello to the group and by unicast to every address in `beacon_peers`, to the
same port (UDP 47104). The listener is bound to the port on every address, so it takes unicast
hellos too, with the same checks: the signature, the 60 s window and a LAN address in the hello.
A unicast hello must also come from a LAN source address. Names are not taken (no DNS on the
hello path), and at most 64 addresses. Once the two nodes have merged, the same list carries the
mesh's beacons (`--beacon-peer`, [above](#lan-discovery-where-there-is-no-multicast)), so the
merged mesh keeps working without multicast.

List each machine on the other. A node hears only the hellos sent to it. One side is enough for
the two to join, since either can dial, but both need it for the beacons afterwards.

The Settings page has a form for the list (`POST /api/lan/peer`, `{op: add|remove, ip}`, owner
only). It runs the same check as the CLI (`membership.edit_peers`), writes `beacon_peers` into
`config.json` (kept 0600, it holds the mesh key) and hands the list to the running node. A node
started without a `config.json` takes it for this run only, and the form says so.

### Mixed models

Nodes of one mesh may run different models. Every model names its experts `L<layer>.E<idx>`, so a node
must never take another model's ids: it would build them from its own files, with the wrong weights or
no file at all. What keeps the models apart:

| Check | Where | What happens |
|---|---|---|
| Every node states its model | `model_id` in the LAN beacon, the leader's view and the federation record | A member with another `model_id`, or none, gets no experts, orders or calls of this model ([architecture.md](architecture.md#which-model-a-member-runs)) |
| Ids outside the node's model are refused | `host_experts`, `pull_expert` (`native/dataplane/src/hosting.rs`) | A batch with an id whose layer or index the node's model does not have is refused before anything is marked hosted. A pulled file is checked before it is written |
| A join request says when the models differ | `lanmesh.rs` handshake, Settings, `brahma lan`, `/api/lan` | Both owners see both models before either approves. A node built from #319 (before this release) sends no model id: this release shows it as "an unknown model", says the models may differ, and does not refuse it. The #319 node still refuses on its side, so a #319 node and a node of this release do not join: upgrade them together. A side with no id is never taken for the same model, whatever its name |
| One coordinator per model | the LAN merge (`ShardNode._adopt_mesh_key`) | The keeper says whether its mesh already has a coordinator for the joiner's model (`ShardNode._lan_coordinates`, from the view's `coordinator` and `model_id`). If so, the joiner gets `coordinator: false`, as `brahma join KEY` gives, also when it joins through a node of another model. If not, it is a coordinator (one that was `coordinator: false` becomes one), because nobody else coordinates its model. Two can still end up on one model: one joined with another model and then changed it, or two joined at once. Then the one with the lowest id stays, and any other that sees it on the LAN for 30 s writes `coordinator: false` and restarts as a member (`ShardNode._step_down`; only under `brahma run`) |

## The Network page (`/network`)

The coordinator's dashboard serves a Network page at `/network` (`brahma/netmap/`). It reads
`/api/netmap` (built by `netmap.build()`) when the `/api/activity` stream says something changed, and
every 15 s. It draws with
`/netmap/geo.json` and `/netmap/globe.js`. Nothing on the page loads from outside the machine.

It covers:

* this node;
* LAN members (signed multicast beacons);
* WAN members (allowlisted peers admitted through the federation handshake);
* the public pool (public members, verified public peer records that are not members, and the
  mothership);
* phones, tablets and browsers attached to this node ([devices.md](devices.md)), as devices: they compute
  experts for this node and are not nodes of the mesh. They are drawn beside this node. Devices attached
  to another node show as a count on that node, with no names.

To open it from the command line:

```bash
brahma open network
```

The page has three tabs. The hash links `/network#globe`, `/network#nodes` and `/network#links`
open one. The left and right arrow keys move between tabs when the tab bar has focus.

| Tab | What it shows |
|---|---|
| Globe | Every node on an animated globe. Drag to turn it, scroll or pinch to zoom, double-click to dive. Click a node for its connection, location, link round trip, live call latency, load, tokens, RAM, experts and software; click a device for its model, experts held, calls, power and thermal state. Nodes at one place fan out the further you zoom. Other people's computers that run Mybrahma are shown too, named as someone else's; they are not linked to yours. |
| Nodes | One table per group (LAN, WAN, WWW, Devices), one row per node or device. This node is the first row of LAN. A row's title is the computer's name and node id, `Studio (12602)`, or `Node 12602` when no name is known. The API sends it as `title` (`brahma/nodename.py`; `titled` in `lanmesh.rs` for the computers heard on the LAN), so every page shows the same text. See the column list below. |
| Links | This node's boot calibration, links from this node, expert calls across the mesh, and experts moving. See below. |

Nodes tab columns:

* hardware name and line (CPU, device, cores, GPU, OS and architecture; a demo node is marked as
  a simulated tier);
* location, address and scope, status;
* RAM and RSS, load (pressure and calls in flight);
* experts resident of `max_ram_experts` in RAM;
* tokens generated and token p50;
* latency: live call latency in ms, or the round trip when no call has been timed, "no answer" when
  the node did not reply to the last one, otherwise "not timed";
* software and protocol version.

A node that follows another's mesh reads these figures from its coordinator (the `state` op), at most
every 4 s while the page is open. When the coordinator does not answer, the page says so and shows this
node's own figures only.

A Mac's firewall lists programs one by one: the engine, `brahma-expertd-fast` (`brahma-expertd` on some
Intel Macs), answers other computers, so allowing only Mybrahma and its Python is not enough. A blocked
call looks connected and is closed at once, and the caller's log says `lan: call to ADDRESS ended: the
connection closed without an answer`. An antivirus or VPN with a network filter can do the same while the
firewall permits the engine.

**Not joined** lists your computers that are not in this mesh, on both the Nodes and Links tabs: the
devices on your Mybrahma account, and other computers running Mybrahma that this one hears on the
network. Each has the reason: offline, not heard here, not on your account, or how the last attempt to
connect ended and how many failed in a row (`tries` and `why` in `/api/lan`'s `found`). Only the owner
sees it.

Links tab sections:

* This node's connection: RTT and jitter to the mothership, hops, down and up MB/s, and the router's
  answer time. With no mothership set (the default) it says that those are not measured.
* Links from this node: round trip, live call latency, jitter, calls timed and time since the last
  call. The round trip to a federated peer is its handshake's. To a LAN member it is a `ping`, timed
  every 10 s while the page is open; routing does not use it.
* Expert calls across the mesh: caller → host call rate, total calls, latency and jitter.
* Experts moving: the last eight expert moves the coordinator logged (migrations, clones,
  re-homes) since the page opened.

### Hardware names

Hardware is what each node reports about itself. `profiler.hardware()` reads the device, CPU, GPU
and OS names (and the architecture) from its own operating system at start-up, with no benchmark
and no network. Each field is at most 80 characters. It travels in telemetry as `profile.hw`. The
live view (`/viz`) uses the same `/api/netmap` data for its mesh drawing, with each node labelled
by its reported hardware.

### Live interactions

Live interactions come from counters the nodes already keep. Every node counts and times its
remote expert calls per host (`net_live`).

* Those counters reach the coordinator in telemetry by the `node_report` op every 4 s
  (`NodeConfig.telemetry_interval_s`, no CLI flag), apart from lease renewals.

The page turns them into calls per second per node pair. Links between any two nodes light up,
pulse and show `calls/s · ms` while they talk, and fade when they stop. This node's own calls
light up at once from the `/api/activity` stream. Expert moves the coordinator logs (migrations,
clones, re-homes) run as teal lights from source to destination.

### Colours and theme

The page uses the Brahma stylebook's product colours in light and dark. It follows the system
theme, or the theme saved in the chat's Settings > Appearance, and re-colours when the system
theme changes. The globe is drawn flat, with no gradients or glow.

| What | Colour |
|---|---|
| This node | ink |
| LAN | moss |
| WAN | lake blue |
| WWW (public) | ochre |
| Devices attached to this node | plum |
| Probes | stone |
| Expert calls | clay |

The tier colours are the same on the Live view (`/viz`).

`native/dataplane/src/pages/netmap/globe.js` takes optional `theme` and `kinds` options (point colours per kind), and
`setTheme(theme, kinds)` changes them on a running globe. Without a theme it still draws the night
sky (stars, atmosphere, glowing lights) used by asyml8.com/insights.html. That page's copy,
`site/insights/globe.js`, is kept identical to the node's (checked by `tests/test_netmap.py`).

### Locations

Locations are coarse and offline.

| Setting | What the node reports |
|---|---|
| `BRAHMA_GEO="lat,lon[,place]"` | That place |
| unset (default) | Its system timezone, looked up in `native/dataplane/src/pages/netmap/geo.json` (IANA zone coordinates: the city of the zone, never an address) |
| `BRAHMA_GEO=off` | Nothing, and no timezone to Mybrahma or in an install report |

* The place goes into the node's telemetry so the coordinator can draw it. The coordinator
  checks its shape and range and never uses it for routing or placement.
* The coarse place and the hardware names are also in the reduced telemetry that federated peers
  receive. `BRAHMA_GEO=off` removes the place.
* On an activated node, other people's maps show the city of the timezone in its device profile. With
  `BRAHMA_GEO=off` the profile says `off` instead, and the next heartbeat takes the city off their maps.
  Set it for `brahma activate` too, or that command sends the timezone once. A place set with
  `BRAHMA_GEO="lat,lon"` is for your own mesh: Mybrahma still gets the timezone.
* A LAN member that reports nothing is drawn with this node. Anything else without a place
  is not drawn on the globe: it is named above it, under "Place not known", and a click shows its details.
* An old zone name (Windows says `Asia/Calcutta`) is read as today's (`Asia/Kolkata`). The list is
  `RENAMED_ZONES` in `brahma/netmap/__init__.py`.
* No address is ever sent to a geolocation service.
* Land, coastlines and borders are Natural Earth data (public domain) via world-atlas, rebuilt
  with `scripts/build_geo_data.py`.

## The mothership

The mothership is any machine running `brahma probe-server`. Once it launches, it can also be the
hosted Brahma probe service on AWS (not live yet).

* A node calibrates against the motherships it is given. With several regions configured, the
  node pings each one and calibrates against the nearest.
* Until the hosted service has a registered domain, there is no built-in default. Set the
  endpoints with `--mothership` or with `BRAHMA_MOTHERSHIP=host:port,host:port`.
* An unregistered name hard-coded into releases could be claimed by anyone, who would then
  receive every node's probes.

Any machine can be a mothership for its own mesh:

```bash
brahma probe-server              # requires your mesh key
```

```bash
brahma probe-server --open       # public, rate-limited (what the hosted service will run)
```

### Running it on AWS

* Run one probe server per region, as an ECS service or on a small Graviton instance, next to
  the hosted mesh.
* Put it behind a Network Load Balancer (TCP pass-through) or directly on an Elastic IP. An
  Application Load Balancer terminates connections and would hide the real round trip.
* Use a Route 53 latency-based record (`probe.<domain>`) so a node's first lookup already lands
  near it. The node still measures every region it is given.
* Open TCP 47110 in the security group.
* Don't put Global Accelerator in front of the probe. It would measure to the AWS edge, not to
  the region.

The server's own limits cap abuse:

| Limit | Value |
|---|---|
| Per transfer | 64 MiB |
| Per address, per minute | 4 connections and 512 MiB |
| Connections in total | 64 |

## BNP/1, the probe protocol

BNP/1 runs over TCP. The client sends a 45-byte header:

```text
"BNP1" | op (1 byte) | arg (u64) | unix ms (u64) | nonce (8) | HMAC-SHA256[:16] over the first 29 bytes
```

| op | Meaning |
|---|---|
| `P` | `arg` pings: the client sends 8 bytes, the server echoes them |
| `D` | the server sends `arg` bytes |
| `U` | the client sends `arg` bytes; the server replies with the count and its own elapsed ns |

With a key, the server rejects:

* a bad MAC (including a tampered size);
* a clock more than 60 s off;
* a replayed nonce.

An open server ignores the MAC, so a node's keyed probes will work against the hosted service
unchanged. No reply is bigger than what the client asked for over its own TCP connection, so the
server cannot be used to amplify traffic at a third party.

Federation P1 nodes have Ed25519 identities ([federation.md](federation.md)). BNP probes still
authenticate with the mesh-key HMAC, or not at all against an `--open` server. Keying probes to
node identities is not done yet.

## Link Weave: several internet links at once

Link bonding (LACP, 802.3ad) needs one switch at both ends, which links from different providers
never share. A node with, say, fiber plus a 5G modem or an iPhone tether aggregates at the
application layer instead (`brahma/multipath.py`). Its traffic is split into three lanes:

| Lane | Traffic | Strategy |
|---|---|---|
| Token | hidden vectors, expert outputs: small, on every token's critical path | The link with the lowest *effective* latency (RTT + 2 × jitter + 200 ms × loss). Hedged: if no reply arrives within the primary's p90, the same request goes out on the second link, and the first reply wins. A second link qualifies only if it can answer before the primary would retransmit a lost packet, so a satellite link never hedges fiber. Hedges are capped at about 10% of requests. |
| Bulk | expert pulls, model sync, KV migration | Chunks (1 MiB) go to whichever link is free, unless an idle link would finish the chunk at least 2× sooner. Throughput estimates update from every chunk. At the tail, idle links race chunks running 1.5× past their expected time on a slow link. A failed chunk is re-queued, and a link that fails 3 times is dropped. |
| Control | heartbeats, membership | Sent on every healthy link, so losing one link costs no failover time. |

Each link's round trip and jitter are smoothed from live traffic the way TCP does it (RFC 6298),
so the plan follows conditions after boot.

| OS | How a socket is pinned to its link |
|---|---|
| macOS | `IP_BOUND_IF`, which needs no root |
| Linux | `SO_BINDTODEVICE`, which needs `CAP_NET_RAW`. Without it the socket binds to the link's source address, which needs source-based routing to take effect. |

## QoS: marking packets so routers prioritise Brahma

Every lane marks its packets with a DSCP class from RFC 4594. RFC 8325 maps these classes to
Wi-Fi access categories:

| Lane | DSCP | Wi-Fi queue | Why |
|---|---|---|---|
| Token | AF41 (34) | Video | Interactive and latency-sensitive. Voice (EF) is left to real voice calls. |
| Control | CS2 (16) | Best effort | Network operations and management traffic |
| Bulk | LE (1), RFC 8622 | Background | Big transfers yield to the household's own traffic, so running a node doesn't make video calls stutter |

Brahma's default ports:

| Port | Service | Moves if taken? |
|---|---|---|
| 47101 | node (LAN port, unless set with `brahma init --port`) | yes, to a free port |
| 47102 | federation (served by the node's front, brahma-expertd: the handshake, the public pool's open ops and, with `--relay-port`, the relay run there too) | no |
| 47110 | probe | no |

Where marking helps:

| Network | Effect |
|---|---|
| Wi-Fi | The access point's WMM queues honor DSCP, and on most homes the Wi-Fi hop is the bottleneck. This is the biggest win. |
| Office and business networks | Switches and routers with a DSCP trust policy. Admins can also match Brahma's default ports: node 47101, federation 47102 and probe 47110. |
| Home routers with SQM or QoS (fq_codel/CAKE, OpenWrt, Eero, UniFi, Deco) | Many classify by device or port rather than DSCP. A rule for the Brahma machine or port 47101 works on all of them. |
| The internet | Most ISPs reset DSCP at their edge, so marks do not survive between homes. See below. |

A port-based rule for 47101 matches only while the node holds its configured LAN port (47101
unless set with `brahma init --port`). When another program holds that port, the node moves to a
free one (see [LAN discovery where there is no multicast](#lan-discovery-where-there-is-no-multicast)).
A rule for the machine still matches; a rule for 47101 does not. The federation and probe ports
do not move.

### Across the internet

Across the internet, latency comes from placement (federation P1 orders zones by the handshake
round trip), not from marks.

* Mesh expert calls are hedged across hosts, not across links: a late batch is re-sent to
  another copy of the same experts (see Status).
* Each expert batch to a host also has a deadline learned from that host's reply time. A host
  that misses it is skipped for the rest of the layer, and after a second miss within 5 s for the
  next 5 s (see Status).
* Link-level Weave hedging still applies only to probe traffic.

### Expert batches sized by link

Expert batches are also sized by the link they cross:

| Destination | Largest message of FP32 rows | Constant |
|---|---|---|
| A LAN member's port (its brahma-expertd front) | 90 MiB | `HFEngine.WIRE_BATCH_BYTES` |
| An internet peer over its federation port | 3 MiB | `HFEngine.FEDERATION_BATCH_BYTES` |

Bigger shares:

* The Rust fan-out sends a share over its link's message size as several messages, one after
  another under the layer's deadline. It cuts an item's rows at whole encoding groups and joins
  the replies, so the outputs are bit-identical to one message.
* Until protocol 5.0 such a share went as one `ExpertStream` call of parts (protocol 3.1). That
  service is gone.

## Status

| Piece | State |
|---|---|
| Link discovery, gateway ICMP, BNP latency, hops, bandwidth, nearest-mothership choice | done; runs at boot on real hardware (`--net-probe auto`) |
| `brahma net`, `brahma probe-server`, `--mothership`, status line | done |
| Unicast beacon peers for networks without multicast (`--beacon-peer`, `BRAHMA_BEACON_PEERS`) | done; used on a 24-node EC2 mesh, and between us-east-1 and six other regions (us-east-2, us-west-1, eu-west-1, eu-central-1, sa-east-1, ap-southeast-1) over VPC peering. `--beacon-peer` on `python -m brahma.node`; `BRAHMA_BEACON_PEERS` also through `brahma run` from a shell, not through the login service |
| Calibration in placement and routing (`netplace.rs`) | done for federated zones and peers, unit-tested with synthetic measurements. See [Calibration status](#calibration-status) |
| Link Weave planner, hedged requests, striped bulk transfers with tail racing | done and tested with simulated links; used by the probe |
| DSCP marks | on the probe sockets |
| Expert batches sized by link, streamed shares (`ExpertStream`) | built, unit-tested (`tests/test_performance.py`) and measured on 8 AWS machines in one region on 18 November. See [Batch sizing status](#batch-sizing-status) |
| Weave and DSCP on mesh traffic | **not yet**. Mesh RPCs use gRPC, whose Python channels don't expose per-socket options (interface binding, TOS). This needs the planned QUIC transport, or OS rules (pf, nftables) that need admin rights |
| Hedging across expert copies on different hosts | done (`brahma/hedging.py`, `--hedge on\|off` on `python -m brahma.node`, default on). Real-model path only; latency effect not yet measured end to end. See [Hedging and per-host deadlines](#hedging-and-per-host-deadlines) |

### Calibration status

LAN boards keep fixed constants. The exception: LAN routing uses measured or learned latency
while the latency model is in use (`nettwin.rs`, `--latency-model`; in the default `auto` only on
meshes of more than 24 members), unit-tested on synthetic meshes only.

Not yet measured on a real multi-site mesh (federated). The cross-region runs above used ring
placement, plain or with zone-spread replicas on LAN members (`--zone`, `--replica-zones spread`).

### Batch sizing status

Measured on 8 AWS machines in one region on 18 November
(performance.md):

* Prompts to 8,217 tokens completed with Python serving: 24 MiB messages on the old code, 16 MiB
  stream parts on the new, both with `--native-dispatch off`.
* They also completed with brahma-expertd and the Rust fan-out at up to 90 MiB per message.
* Single messages of up to 90 MiB to Python ports were refused.
* The Rust fan-out to Python ports at 24 MiB was not measured there, nor anything across the
  internet.

### Hedging and per-host deadlines

Hedging runs over gRPC:

* A host's expert batch that runs past its learned reply time (mean + 2 × jitter, min 2 ms) is
  re-sent to the experts' other live copies. Before the host has a reply time, and while the
  latency model is in use, its predicted reply time is used instead.
* The first answer wins, and the rest are cancelled.
* Hedges are capped at ~10% of batches plus a burst of 4.
* It fires only when an expert has a second copy (sprouted clone or replica), so never on a
  one-node mesh.
* Counters are in the node telemetry under `hedging`.

Each expert batch to a host also has a deadline learned from that host's reply time
(`HFEngine.dispatch_timeout`):

| Case | Deadline |
|---|---|
| Reply time known | 10 × its p99 (mean + 4 × jitter) within 2-20 s, plus 2 ms per row sent |
| Reply time not known yet | 20 s plus 2 ms per row sent |
| `--hedge off` | 20 s plus 2 ms per row sent |
| Spot-check calls (`brahma/verify.py`) | a fixed 20 s timeout |

The rows are added after the 20 s cap, so a prompt sent as one batch gets time for its size.

* A host that misses the deadline, cannot be reached or answers with a malformed result is skipped
  for the rest of the layer. Layers of any chat that start on the token node in the next 5 s
  (`BENCH_S`) skip it too: at once if it was unreachable or malformed, after a second miss within
  5 s if it was late. Its experts go to another copy, or are computed on the token node from the model files.
* When the token node cannot compute an expert (for example it has no model files for it) and every
  known copy is on a skipped host, the layer's list of skipped hosts is cleared. The host is asked
  again on one of the layer's remaining attempts (10 in all), with the normal backoff (see
  [Local rescue](architecture.md#local-rescue)). This is covered by `tests/test_expert_rescue.py`
  only and has not been rerun across machines.
* An expert computed on the token node because its only copies stalled has that host's wire
  encoding applied to its input and output (the bits the host would have sent). So greedy text does not
  depend on which host was late. The trace's `enc` field shows that encoding.
* Unlike hedging, the deadline needs no second copy of an expert.
* Misses are counted as `deadline`, and unreachable hosts as `unreachable`, under
  `performance.routing.reply_status`.
* Results with crashed and frozen machines are in
  performance.md.
