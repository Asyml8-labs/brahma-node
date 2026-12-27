# Phones, tablets and browsers as expert hosts

This doc covers phones, tablets and browsers as light expert hosts for a Brahma node: what has
been measured, what each platform allows, and the plan. It is for engineers who work on the
device apps, the attach protocol or the parent node.

## Contents

- [Status](#status)
- [Summary](#summary)
- [Measured on this Mac](#measured-on-this-mac)
- [Measured on real phones (AWS Device Farm)](#measured-on-real-phones-aws-device-farm)
- [What a node needs today](#what-a-node-needs-today)
- [Android: Samsung Galaxy S26](#android-samsung-galaxy-s26)
- [iPhone](#iphone)
- [Tablets](#tablets)
- [Browser](#browser)
- [Consoles: not pursued](#consoles-not-pursued)
- [Plan](#plan)

## Status

A node started with `--devices-port` serves paired devices (`brahma device pair`). Three devices
exist:

| Device | Where | Status (2026-11-15) |
|---|---|---|
| Python reference device | `brahma device run` | Built and tested on this Mac |
| Android app for phones and tablets | [devices/android](../devices/android/README.md) | The APK builds here. The debug APK has run on five Google devices on AWS Device Farm (Pixel 10, Pixel 11 Pro, Pixel 8a, Pixel 6 Pro and Pixel Tablet, Android 17), paired over the internet with a parent on EC2 |
| iPhone and iPad app | [devices/apple](../devices/apple/README.md) | Not compiled, because this Mac has no Xcode |

What the measurements show so far:

- On the current code the phones no longer slow the chat. With them it runs at 5.6 / 10.1
  tokens/s (one / four chats), against 5.7 / 10.2 without, with the same text
  ([2026-11-15 rerun](#2026-11-15-rerun-on-the-current-code)).
- On the much larger Qwen3-Coder-480B mesh, two Pixels and a Mac slowed one chat from 0.9 to
  0.6 tokens/s, also with the same text
  ([2026-11-18](#2026-11-18-round-7-phones-and-a-mac-on-the-qwen3-coder-480b-mesh)).
- Not yet run on the same Wi-Fi as a parent.
- Not yet run on the user's S26.
- The iOS app is still not compiled.

Consoles were dropped in favour of tablets. The numbers in this document are researched
estimates unless they are marked *measured*.

## Summary

| Platform | Verdict | Route | Main limits |
|---|---|---|---|
| Android, Galaxy S26 | Feasible | A native Kotlin app (built); later, Termux running the reference device | Background kills, Wi-Fi multicast filtering, about 4 GB per app when the screen is off |
| Android tablets (Galaxy Tab S11 and others) | Feasible | The same native Kotlin app as the phone | As for the phone; more memory, and usually on a charger |
| iPhone | Feasible with limits | Native Swift app, foreground only, while charging | Suspended within seconds in the background; 2-3 GB of weights; App Review rule 2.4.2 |
| iPad | Feasible with limits | The same native Swift app as the iPhone | Same background rules as iPhone; up to about 12 GB per app on 16 GB models with the increased-memory entitlement |
| Browser (Chrome on Android, Safari on iOS 26+, desktop) | Feasible with limits | Web page with a worker, WebSocket to the node, JS/WASM CPU or WebGPU kernels | Visible tab only; about 300 MB on iPhone, 500 MB on Android; secure context needed for WebGPU |
| Xbox Series X\|S | Not pursued | (a Developer Mode UWP app only) | Retail route closed; Dev Mode disables retail games; cannot be built or tested here |
| PlayStation 5 | Not feasible | None | Native code needs Sony's licensed-developer program and NDA |

The smallest useful role for every one of these devices is a *light expert host*. It holds a
slice of expert weights and answers expert calls. It does not run attention, store hexastore
rows, own vertices or coordinate.

A light host also connects out to a full node. It does not wait for the node to connect in.
iPhones, iPads and browsers cannot reliably accept connections, and Android has no supported
gRPC server.

## Measured on this Mac

*Measured* 2026-11-13.

| Setup | Value |
|---|---|
| Machine | M4 Max (48 GB) |
| Model | Granite 3.1 1B-A400M |
| Node | One node hosts every expert |
| Devices | Two "devices" run as local processes over loopback: the Android app's Kotlin core (JVM command-line client) and the Apple package (`brahma-device` for macOS) |
| Budget | 384 MB each, so 128 experts each |

These are the real protocol, crypto and kernels, but on Mac cores and with no Wi-Fi. They say
nothing yet about phone speed. This ran before the Kotlin core kept FP32 weights. With the
current core the same 384 MB budget holds 64 experts on the Kotlin client.

| Run | Tokens/s | Decode p50 | Decode p95 |
|---|---|---|---|
| Node alone (two runs) | 6.68, 7.06 | 134, 129 ms | 170, 152 ms |
| Node + 2 attached devices (two runs) | 8.05, 8.42 | 113, 109 ms | 131, 129 ms |

- Greedy output was identical with and without devices on all three prompts.
- The devices answered 13,068 items in the first run, with no fallbacks and no timeouts.
- The parent's learned timeout settled at its 25 ms floor. Device p50 was 1.2 ms for Swift and
  2.4 ms for Kotlin.
- Attached devices made the node faster here. The likely reason is that they compute their
  experts while the node computes its own (the devices hub, then in `brahma/node.py`; now in
  brahma-expertd, `native/dataplane/src/devices/hub.rs`).

The node-alone rows are well below the 28-34 tokens/s of the installed node in the README. That
figure was measured with a different setup (prototype.md, 2026-11-11
installed-node entry). Compare the rows of this table only with each other.

Kernel speed for one Granite expert (H 1024, F 512), one row, on this Mac:

| Kernel | Threads | Time |
|---|---|---|
| Swift with Accelerate | 1 | 0.12 ms |
| Kotlin on the JVM | 1 | 0.65 ms |
| Kotlin on the JVM | 16 | 0.14 ms |

The Kotlin figures are for the kernel that widened FP16 weights on every call. For the current
kernel see [below](#measured-on-real-phones-aws-device-farm).

## Measured on real phones (AWS Device Farm)

*Measured* 2026-11-14 with Granite 3.1 1B-A400M, in two runs: a first run, and a rerun with the
fixed kernel ([below](#rerun-with-the-fixed-kernel)).

| Setup | Value |
|---|---|
| Devices | Five Google devices on Android 17 running the debug APK: Pixel 10, Pixel 11 Pro, Pixel 8a, Pixel 6 Pro and Pixel Tablet |
| Device location | AWS Device Farm in us-west-2 |
| Parent | Node 1 of a 2-node mesh on EC2 in us-east-1 |
| Network | Every call crosses the internet. The round trip is an estimated 60-70 ms, not measured on its own. In the rerun the parent's p50 reply time per device, phone compute included, was 98-156 ms |
| First run | Each device had a 300 MB budget, ran the on-device kernel benchmark, then served for 15 minutes |
| Driver | `bench/devicefarm/farm.py` |
| Raw logs | As each device reported them: `bench/aws/results/farm-granite-2-devices.json`. The parent's view: `bench/aws/results/farm-granite-2.json` |

### First run

- All five installed the app, completed the attach handshake over the internet and loaded
  experts. The parent assigned 100 each to the Pixel 8a, Pixel 6 Pro and Pixel Tablet, 99 to the
  Pixel 11 Pro and 43 to the Pixel 10.
- Together they answered 3,355 items in 1,711 calls.
- Thermal status stayed at 0 on every device.

Kernel time on the device for one Granite expert (H 1024, F 512), with the kernel of that run.
That kernel kept FP16 weights and widened them on every call. Per-row time is the p50 of a call
divided by its rows.

| Device | SoC | Cores | 1 row, 1 thread | 64 rows, 1 thread (per row) | 64 rows, all cores (per row) |
|---|---|---|---|---|---|
| Pixel 10 | Tensor G5 | 8 | 22.5 ms | 0.68 ms | 0.22 ms (14.2 GFLOPS) |
| Pixel 11 Pro | Tensor G6 | 7 | 22.8 ms | 0.67 ms | 0.25 ms (12.7 GFLOPS) |
| Pixel 8a | Tensor G3 | 9 | 29.3 ms | 0.94 ms | 0.31 ms (10.0 GFLOPS) |
| Pixel Tablet | GS201 | 8 | 31.2 ms | 1.01 ms | 0.34 ms (9.2 GFLOPS) |
| Pixel 6 Pro | Tensor | 8 | 32.7 ms | 1.03 ms | 0.36 ms (8.7 GFLOPS) |

While serving, compute per call (p50) ranged from 19.2 ms on the Pixel 10 to 50.8 ms on the
Pixel 6 Pro.

#### One row was slow

One row cost 22-33 ms, and decoding sends one row at a time. The kernel of that run kept each
expert as FP16, to halve memory. It widened the whole expert to FP32 on every call (`Kernel.kt`
in `devices/android/core`). On ART that widening dominated small calls.

The app now widens each expert once, as it loads (`ExpertLoader`, chunk by chunk as the weights
arrive). The SHA-256 is still checked over the FP16 payload. The app then keeps the expert as
FP32. That takes twice the memory, so the device offers the parent half its memory budget and
holds half as many experts. Outputs are bit for bit the same.

| Where | One row, one thread |
|---|---|
| The Mac's JVM, not a phone (`./gradlew :core:bench`) | 0.64 → 0.33 ms |
| The Mac's JVM with C2 off (a JIT that does not vectorize the widening) | 1.99 → 0.88 ms |
| The phones ([rerun](#rerun-with-the-fixed-kernel)) | now 0.67-2.54 ms |

#### INT8 did not help

INT8 was slower than FP16 at 64 rows on every device, and about even at one row (1-6% faster).
In the rerun INT8 was slower than FP16 on every device at both sizes.

#### No tokens/s with phones in the first run

The measurement with the devices attached did not finish. The token node's chat call ended with
gRPC `UNAVAILABLE: Too many pings`. The cause was the node's gRPC server, not the phones:

- Clients ping their channels every 10 s (`grpc.keepalive_time_ms` in `rpc.CHANNEL_OPTIONS`).
- The LAN server kept gRPC's default receive policy. Under it, pings closer than five minutes
  apart while the server sends no data count as strikes. The third strike gets a GOAWAY
  `too_many_pings`.
- A chat call that waits a long time on slow hosts sends no data, so the node cut off its own
  client.

The LAN server now uses `rpc.SERVER_OPTIONS`. It accepts pings down to 5 s apart and never
strikes (`grpc.http2.max_ping_strikes 0`). The federation port, which is public, accepts the
same interval (`rpc.PING_POLICY`) but keeps gRPC's default strikes.
`tests/test_components.py::test_node_server_does_not_goaway_its_own_keepalive_pings` reproduces
the error with the old options and passes with the new ones. The rerun finished with no
`Too many pings`.

### Rerun with the fixed kernel

*Measured* 2026-11-14. The setup:

- The same five Pixels in us-west-2 and the same 2-node parent mesh in us-east-1.
- The APK that widens experts at load, and the node with `rpc.SERVER_OPTIONS`.
- Each device was given a 600 MB memory budget (`budget_mb 600`), which it advertises to the
  parent as 300 MB of FP16 payload.
- Each held 100 Granite experts. In the first run the Pixel 10 held 43 and the Pixel 11 Pro 99.
- Each ran the kernel benchmark, then served for 15 minutes.
- Raw logs, from the devices and from the parent, are in
  `bench/aws/results/farm-granite-2-v2.json`.

Kernel time for one Granite expert (H 1024, F 512), FP16 rows, before (first run) and after
(rerun). Per-row time is the p50 of a call divided by its rows.

| Device | 1 row, 1 thread, before → after | 64 rows, all cores (per row), after | Serve compute per call (p50), before → after |
|---|---|---|---|
| Pixel 10 | 22.5 → 0.77 ms | 0.17 ms (18.8 GFLOPS) | 19.2 → 8.5 ms |
| Pixel 11 Pro | 22.8 → 0.67 ms | 0.22 ms (14.2 GFLOPS) | 20.4 → 8.8 ms |
| Pixel 8a | 29.3 → 2.54 ms | 0.28 ms (11.4 GFLOPS) | 35.6 → 24.9 ms |
| Pixel Tablet | 31.2 → 1.12 ms | 0.23 ms (13.7 GFLOPS) | 36.9 → 15.9 ms |
| Pixel 6 Pro | 32.7 → 1.16 ms | 0.25 ms (12.5 GFLOPS) | 50.8 → 12.0 ms |

Serve compute per call is the p50 each device reported while serving. The first-run values are
from `bench/aws/results/farm-granite-2-devices.json`.

Tokens per second, from the parent's side (c1 is one chat, c4 is four at once):

| Run | c1 tok/s | c1 decode p50 / p95 | c4 tok/s | c4 decode p50 / p95 |
|---|---|---|---|---|
| 2 nodes alone | 6.3 | 130 / 161 ms | 7.7 | 445 / 486 ms |
| 2 nodes + 5 phones | 0.9 | 928 / 1059 ms | 6.2 | 452 / 972 ms |

Greedy output was identical with and without the phones.

Volume:

| Count | Value |
|---|---|
| Items the phones answered | 19,813 in 6,861 calls |
| Items that came back from phones with `OK` (parent's side) | 18,471 |
| Items the parent computed itself (fallbacks) | 1,987 |
| Fallbacks for the Pixel 8a | 1,519, including 84 of the 85 unsent calls |

The fallbacks were the items of three kinds of call:

- 147 calls that timed out.
- 85 calls not sent, because the phone already had its maximum calls in flight or the batch was
  too large for one message.
- Any call cut off when a link closed.

No phone returned an error. The worst thermal status any phone reported while serving was 1
(the Pixel 8a).

One chat slows down because of the round trip, not the phones. Compute on the phones is now
8.5-24.9 ms per call. The drop at c1 is close to the cross-region run with an EC2 node in
eu-west-1 instead of phones: 1.0 tokens/s with one node 69 ms away
(`bench/aws/results/xr-granite-8-euw1.json`, prototype.md). With four chats in
flight the parent overlaps the waits and keeps most of its speed. The
[2026-11-15 rerun](#2026-11-15-rerun-on-the-current-code), on the current code and with about the
same reply times per device, shows no drop at c1.

Not measured: phones on the same Wi-Fi as their parent. These runs put every call across the
internet.

### 2026-11-15 rerun on the current code

*Measured* 2026-11-15. The setup:

- The same five Pixels in us-west-2, each with a 600 MB budget.
- Paired with node 1 of a 2-node Granite mesh in us-east-1 (c7g.2xlarge and c7g.xlarge).
- The round-4 code (prototype.md, section '2026-11-15 (round 4)').
- Each served for 15 minutes.
- Raw logs, from the devices and from the parent, are in `bench/aws/results/r4-farm-granite.json`.

| Run | c1 tok/s | c1 decode p50 / p95 | c4 tok/s | c4 decode p50 / p95 |
|---|---|---|---|---|
| 2 nodes alone | 5.7 | 142 / 175 ms | 10.2 | 308 / 353 ms |
| 2 nodes + 5 phones | 5.6 | 145 / 182 ms | 10.1 | 313 / 358 ms |

Phones no longer slow the chat. On 2026-11-14 one chat dropped from 6.3 to 0.9 tokens/s with the
phones attached. Here it is 5.6 against 5.7.

Between the two runs the node code changed. The devices, regions, instance types and budgets did
not, and the Android app changed only in its pairing and status labels. Which change removed the
drop is not isolated. The parent's p50 reply time per device was 93-165 ms, about the same as on
2026-11-14 (98-156 ms).

Greedy output was identical with and without the phones.

| Count | 2026-11-15 | 2026-11-14 |
|---|---|---|
| Items back from phones with `OK` (parent's side) | 12,690 | 18,471 |
| Items the parent computed itself (fallbacks) | 852 | 1,987 |
| Experts the phones held | 378 in all: 100 each on the Pixel 10 and Pixel 8a, 91 on the Pixel 11 Pro, 73 on the Pixel Tablet and 14 on the Pixel 6 Pro | 500 (100 each) |

No phone returned an error. Same Wi-Fi is still unmeasured: every call in this run also crossed
the internet.

`bench/devicefarm/farm.py` now stops only its own run's hosts (`bed.stop(t, nodes)`), before the
run and when it ends. So it can run beside other meshes on the test bed.

### 2026-11-18 (round 7): phones and a Mac on the Qwen3-Coder-480B mesh

*Measured* 2026-11-18 with Qwen3-Coder-480B-A35B on the 13-host r7g mesh in us-east-1 (one
r7g.8xlarge as node 1 and twelve r7g.4xlarge, `--torch-threads 0`; see
`bench/aws/round7/README.md`, not in the repository yet). Three light hosts were paired with node 1, each with a
1 GB budget (`--budget-mb 1024`): a Google Pixel 11 Pro and a Pixel Tablet in AWS Device Farm
(us-west-2), and a Mac (Mac16,5) running `brahma-device` from
[devices/apple](../devices/apple/README.md). Every call crossed the internet. Raw run, from the
devices and from the parent: `bench/aws/results/r7-farm-qwen3coder480b-13.json`.

| Run | c1 tok/s | c1 decode p50 / p95 | c4 tok/s | c4 decode p50 / p95 |
|---|---|---|---|---|
| 13 nodes alone | 0.9 | 906 / 1285 ms | 0.9 | 4291 / 4613 ms |
| 13 nodes + 2 Pixels + Mac | 0.6 | 1427 / 1718 ms | 0.6 | 5771 / 8593 ms |

The parent's view of each light host after the run:

| Host | Experts held | Calls answered | Items `OK` | Fallbacks | Reply p50 |
|---|---|---|---|---|---|
| Mac | 11 | 203 | 541 | 21 | 54.7 ms |
| Pixel Tablet | 5 | 186 | 436 | 35 | 523 ms |
| Pixel 11 Pro | 5 | 150 | 276 | 16 | 485 ms |

* **Same text.** Greedy output was identical with and without the devices, for `measure.py` and
  for the `bench/chat5b.py text` run.
* **The devices slow this mesh.** One chat ran at 0.6 tokens/s with them against 0.9 without,
  and four chats at 0.6 against 0.9. The phones' reply time per call (p50 485-523 ms, as the
  parent measured it; 93-165 ms on the 2026-11-15 Granite run) is far above that of each mesh
  host (about 7-9 ms), and the three devices hold 21 of the model's 9,920 experts. Which of
  these causes the drop is not isolated.
* **Each expert is large.** A Qwen3-Coder-480B expert takes about 90 MB, so 1 GB holds 11 on the
  Mac and 5 on each phone, which offers the parent half its budget because it keeps FP32 weights.

`bench/devicefarm/farm.py` has new options for this run: `--devices` is now optional; `--pick`
picks the main nodes by id, in order (the first is the parent); `--mac` attaches this Mac too,
pairing it with `brahma device pair` and starting the given `brahma-device`; `--chat5b` runs
`bench/chat5b.py` commands (separated by `;;`) alone and with the devices; `--extra` adds node
arguments to every node; `--ready-timeout` (default 900 s) is passed to `measure.py`.

### JVM hub load test

`bench/aws/hub.py` ran 1 to 64 clients of the Android app's Kotlin attach core as JVM processes,
one thread each, on two c7g.4xlarge load hosts. All were paired with node 1 of a 2-node Granite
mesh on EC2. Raw runs are in `bench/aws/results/hub-granite-<N>.json`.

These are JVM processes, not phones. They test the parent's hub at a device count no phone lab
offers. These runs used the core from before it kept FP32 weights. `hub.py` sizes `--budget-mb`
as FP16 payload. With the current core, which offers the parent half of `--budget-mb`, each
client would hold about half as many experts.

- With 1, 8, 32 and 64 clients every client paired and connected, with 0 refused handshakes. At
  64 clients 3 got no experts, because the parent hands out only experts it hosts itself.
- One chat ran at 4.2-4.3 tokens/s with 8 to 64 clients, against 5.8-6.0 with the node alone.
  A single client holding 476 experts was the worst case, at 1.5 tokens/s.
- The parent handled slow replies as designed. It waited up to its learned timeout, then computed
  the row itself (fallbacks and timeouts in the results files).
- At 8 clients 1 of 10 chats diverged from the node-alone text, from a different floating-point
  summation order. The other runs matched.

## What a node needs today

The details below come from reading the code. File references are to `brahma/`.

### Every member does every job

There is one node type (`ShardNode`), with its expert precision plan in Rust
(`native/dataplane/src/precision.rs`) and its report assembled in Rust
(`native/dataplane/src/telemetry.rs`); its front (brahma-expertd) keeps its hexastore slice
(`native/dataplane/src/hexastore.rs`). Every member joins the consistent-hash ring. So every member
is also:

- a hexastore shard owner (replication 2),
- a target of admin calls such as `reset_stats`.

A device that only answered expert calls would break model-graph ingest, because a write that
reaches no owner fails the whole `store_write` (`hexastore.rs`, `insert_triples`).

### The expert call is small and well defined

Real models use one RPC, `DispatchExpertBatch` (`_send_batch`, `hfengine.py:579-614`). Each item
has an expert id `L<layer>.E<index>`, rows of the post-attention RMSNorm output, and an encoding.

The host computes `y = (silu(x·gateᵀ) * (x·upᵀ))·downᵀ` with no biases and no routing weight. The
token node applies the router gate. The answer must use the same encoding and shape as the
request, or the verifier counts it as a mismatch (`answer_error` and `compare` in `verify.py`).

### Wire encodings

The encodings are in `quant.py`: FP32, FP16, INT8, INT4 and INT4H, all little-endian.

- INT8 and INT4 use groups of 64 values over the flattened tensor, with all FP16 scales first,
  then the values.
- INT4 is symmetric with an offset of 8 and the low nibble first.
- INT4H is INT4 after a 64-point Hadamard rotation of each group. It is sent only to peers that
  advertise it.

| Policy | What it sends |
|---|---|
| `auto` (default) | FP32 on LAN links, FP16 to internet peers |
| `hybrid` | FP16 on a board, INT8 between boards |
| `int4` | The only policy that sends INT4 |

The policy is applied by `choose_encoding` in `quant.py`.

### Weights are FP16 safetensors files

There is one file per expert (`experts/L3.E7.safetensors`). Gate and up are fused in `gate_up`
[2F, H] and followed by `down` [H, F]. The header is canonical and the data starts on a 64-byte
boundary. `expert_format.py` specifies the format byte for byte, so a native host can read a file
without a pickle parser.

The FetchExpert stream carries the same bytes. Since Brahma protocol 3.0 its checksum is the
release digest (`sha256:...`). A placed host hard-links or copies the files from its own local
copy of the whole converted model (`materialize`, `native/dataplane/src/hosting.rs`). The coordinator sends
ids only. A phone that joined as a full member would need all of Granite (2.4 GB) or
Qwen1.5-MoE (24.9 GB) on disk.

### Liveness is strict

| Timer | Value | Where |
|---|---|---|
| Beacon interval | 0.5 s | |
| A silent LAN member becomes suspect | after 1.5 s (3 missed beacons) | |
| A suspect member leaves the view | after 3 s more with nobody hearing it | `State::expire` in `native/dataplane/src/discovery.rs` |
| Lease | 6 s, renewed every 2 s | |
| A lapsed host's sole copies stay routable | 15 s | `LeaseKeeper` in `native/dataplane/src/leases.rs` |

A silent LAN member becomes suspect rather than leaving, unless a member this node still hears
reports hearing it.

On the coordinator, a host whose lease lapses, or that leaves the view, is suspect too. It leaves
at once the routes that have another live copy, and its sole copies stay routable for 15 s. If it
renews again and is back in the view within that time, it goes back on the routes its latest
full list still claims. Nothing is moved and no weights are copied.

So a full member that suspends for a few seconds no longer loses all its experts to rehoming. One
that stays away longer than the hold still does. So does one whose process the coordinator's ping
finds gone (connection refused).

The 15 s and 3 s are set with `python -m brahma.node --lease-hold` and `--beacon-suspect`:

| Flag | Default | Config key |
|---|---|---|
| `--lease-hold` | 15 s | `NodeConfig.lease_hold_s` in `config.py` |
| `--beacon-suspect` | 3 s (2 x the 1.5 s beacon window) | `NodeConfig.beacon_suspect_s` in `config.py` |

`brahma init` does not set either. A node whose own event loop stalls for longer than 1.5 s does
not expire its LAN peers for that gap. It logs `discovery loop stalled` instead. Paired devices
are not members, so none of this applies to them.

### The LAN port needs the mesh key

Since Brahma protocol 2.0 the LAN gRPC port is mutual TLS keyed by the mesh key
(`brahma/meshtls.py`). Only nodes holding the mesh key can call it. Handing a phone the mesh key
would make it a full member that could call any node. That is why devices get their own derived
key and talk only to their parent.

### Privacy is enforced by the caller

The privacy mode never reaches the host. `ExpertBatch` in
`proto/cluster_mesh.proto` has no privacy field. The token node decides which hosts are trusted
and keeps the first and last layers on trusted nodes (`privacy.py`).

A host must never log or keep activations. It must answer `NOT_HOSTED` rather than forward a row.

### LAN hosts are never spot-checked

The own-mesh spot-check rate is 0 by default (`own_rate` in `verify.py`). A wrong implementation
on a LAN device would not be caught at run time, so every port needs conformance tests against
the Python kernels.

### Sizes that matter for a device

| | Granite 3.1 1B-A400M | Qwen1.5-MoE-A2.7B |
|---|---|---|
| Experts | 24 layers × 32 = 768 | 24 layers × 60 = 1,440 |
| One expert, FP16 | 3.0 MiB | 16.5 MiB |
| All experts, FP16 / INT4 (estimate) | 2.25 GiB / 0.6 GiB | 23.2 GiB / 6.2 GiB |
| One row on the wire, FP16 / INT4 | 2,048 B / 544 B | 4,096 B / 1,088 B |
| Traffic per token if one host holds every expert, FP16 / INT4 | about 797 KB / 219 KB | about 792 KB / 214 KB |

Expert work on a few rows is bound by memory bandwidth, not arithmetic. A phone reads one FP16
Qwen expert in about 0.3 ms at 50-75 GB/s. A Wi-Fi round trip is 2-10 ms. So the network sets
the speed, and the phone's compute matters much less. The layers run in order, so a token pays
one round trip for every layer in which it needs an expert on that device.

## Android: Samsung Galaxy S26

### The phone

The S26 and S26+ have 12 GB of RAM. They use the Exynos 2600 in most markets and the Snapdragon 8
Elite Gen 5 for Galaxy in the US, Canada and China. The S26 Ultra uses the Snapdragon everywhere
and has 16 GB only in the 1 TB model. They launched on One UI 8.5 (Android 16), and One UI 9
(Android 17) began rolling out in September 2026
([Samsung UK](https://www.samsung.com/uk/support/mobile-devices/what-are-the-differences-between-the-galaxy-s26-and-s25-series/),
[SamMobile](https://www.sammobile.com/news/galaxy-s26-stable-one-ui-9-0-update-released/)).

Arm has confirmed SME2 matrix instructions on the Exynos 2600
([Notebookcheck](https://www.notebookcheck.net/Arm-confirms-Exynos-2600-will-support-SME2-at-launch.1224328.0.html)).
Which chip a phone has shows in Settings > About phone > Model number.

### Memory

Android 17 adds a hard per-app memory limiter. For 12 GB phones it is 8,192 MiB while the app is
visible and 4,096 MiB when it is not
([AOSP memory limiter](https://source.android.com/docs/core/perf/memory-limiter)). Whether
One UI 9 applies it on the S26 is unverified. `adb shell am memory-limiter status` shows it.

Plan on about 3.5 GB of resident weights with the screen off. The Android app keeps weights as
FP32, so that is about 100 Qwen experts or about 550 of Granite's 768. In FP16 it would be 200
Qwen experts or all of Granite.

### Thermals

Review units of the S26 Ultra kept 42-67% of peak in sustained GPU benchmarks
([HotHardware](https://hothardware.com/reviews/samsung-galaxy-s26-ultra-review?page=2)). Plan on
about half of peak when sustained.

### Route 1: Termux with the reference client (later, not yet tested)

Termux would run the Python reference device, `brahma device run`, instead of an app. This is
step 4 in the [order of work](#order-of-work). The native app (Route 2) was built first, and
nothing has been run in Termux yet. The client imports NumPy and torch and needs the
`brahma-mesh[devices]` extra for `websockets`.

Termux has native packages for most of what Brahma needs: Python 3.14, `python-torch` 2.15,
`python-numpy`, `python-grpcio` 1.85 and `python-cryptography`
([package index](https://packages.termux.dev/apt/termux-main/dists/stable/main/binary-aarch64/Packages)).
PyPI's torch wheels do not install on Termux, so torch must come from `pkg`. `safetensors` has
been a core dependency since weight files became safetensors. It has no Termux package (checked
2026-11-16), so pip would have to build it from source. That has not been tried.

Problems to handle:

- The phantom process killer (Android 12+) kills child processes that use a lot of CPU in the
  background. Turn it off in Developer options ("Disable child process restrictions") or with
  `adb shell settings put global settings_enable_monitor_phantom_procs false`
  ([details](https://github.com/agnostic-apollo/Android-Docs/blob/master/en/docs/apps/processes/phantom-cached-and-empty-processes.md)).
- Samsung battery management has no developer-side fix
  ([dontkillmyapp](https://dontkillmyapp.com/samsung)). The user sets Termux to Unrestricted
  battery use, adds it to Never sleeping apps, and runs `termux-wake-lock`.
- Multicast discovery may not work. Android filters Wi-Fi multicast unless an app holds a
  `MulticastLock`, and Termux does not request the permission for it
  ([termux-app #536](https://github.com/termux/termux-app/issues/536)). This is one reason
  devices connect out to their parent instead of relying on beacons (see [Plan](#plan)).

### Route 2: a native Kotlin app

Built in [devices/android](../devices/android/README.md): a foreground service of type
`specialUse`, targeting API 35. The debug APK builds and 48 JUnit tests in `:core` pass against
the golden vectors on this Mac. The debug APK has run on five Pixels on AWS Device Farm (see
[Measured on real phones](#measured-on-real-phones-aws-device-farm)). It has not yet run on the
user's S26 or on the same Wi-Fi as a parent.

Debug builds add `AutomateActivity` (action `ai.brahma.device.AUTOMATE`) for unattended runs on
device farms. It pairs from a link without asking, runs the kernel benchmark and/or serves for N
minutes, and logs JSON lines to logcat (tags `BrahmaAutomate`, `BrahmaBench`, `BrahmaServe`) and
to `files/automation.jsonl`. The link, keys and rows are never logged.

Its extras are `mode` (`bench`, `serve` or `bench_then_serve`), `link`, `minutes`, `budget_mb`,
`charging_only`, `allow_public`, `shapes`, `threads`, `rows`, `encodings`, `bench_ms` and
`stats_s`. The release APK has no such component. `allow_public` lets a farm phone reach a parent
on a public address. It is read only when `BuildConfig.DEBUG` is true, so release builds still
refuse public parent addresses.

The notes below are the research behind the app.

| Topic | Finding |
|---|---|
| Foreground service | A foreground service of type `connectedDevice` or `specialUse` keeps it running with a notification. `dataSync` is limited to 6 hours a day on Android 15+ ([service types](https://developer.android.com/develop/background-work/services/fgs/service-types)) |
| gRPC | grpc-java supports Android only as a client; the Netty server is not supported there ([grpc-java](https://github.com/grpc/grpc-java)). The app connects out |
| LAN permission | Apps that target Android 17 need the `ACCESS_LOCAL_NETWORK` permission for LAN traffic ([Android](https://developer.android.com/privacy-and-security/local-network-permission)) |
| Kernels | NNAPI is deprecated (Android 15). The low-risk kernel is CPU code (Kotlin first, then NEON or SME2 through the NDK). Vulkan compute is a later option |
| Installing | Installing with `adb install` keeps working. Google's developer verification began on 2026-09-30 in four countries and goes global in 2027; adb installs stay allowed ([Android](https://developer.android.com/developer-verification)) |
| Play Store | A Play listing costs US$25 once, and Play reviews foreground-service declarations |

## iPhone

### Python is not an option

CPython supports iOS (PEP 730), but torch, grpcio and numpy have no iOS wheels on PyPI (checked
2026-11-13). Torch on iOS now means ExecuTorch, a runtime for exported graphs, not
`import torch`.

### A native Swift app works while it is on screen

grpc-swift 2 can serve on iOS 18+ through Network.framework. An app may accept inbound TCP in the
foreground without the Local Network permission
([TN3179](https://developer.apple.com/documentation/technotes/tn3179-understanding-local-network-privacy)).
When the app is suspended, iOS closes its listeners and connections
([Apple DTS](https://developer.apple.com/forums/thread/802375)).

`BGProcessingTask` runs only when the phone is idle. `BGContinuedProcessingTask` (iOS 26) is meant
for finite, user-started jobs. Using audio or VoIP background modes to stay awake breaks App
Review rule 2.5.4.

### Discovery

UDP multicast on iOS needs the `com.apple.developer.networking.multicast` entitlement. Apple
grants it on request to paid developer accounts only. Bonjour with a listed service type, or an
outbound connection to an address from a QR code, needs only the Local Network permission.

### Memory and compute

iPhone 17 Pro, Air and 18 Pro have 12 GB. iPhone 16 and 17 have 8 GB. Developers measure about
6 GB available to one app, and about 6.5 GB with the `increased-memory-limit` entitlement
([forum](https://developer.apple.com/forums/thread/834805)). Plan on 2-3 GB of weights.

Metal, Accelerate and MLX Swift are available. One sustained test on an iPhone 17 Pro kept 38% of
its GPU throughput after 10 minutes
([dev.to](https://dev.to/john-rocky/iphone-on-device-llm-the-gpu-wins-the-sprint-the-neural-engine-wins-the-marathon-42lo)).

### Distribution

- The Apple Developer Program costs US$99 a year.
- Free provisioning lasts 7 days and cannot get the multicast entitlement.
- TestFlight reaches 10,000 testers.
- Rule 2.4.2 bars "unnecessary strain on device resources" and unrelated background processes.
  It also applies to notarized EU apps.

A visible, opt-in mode that runs only while charging, backs off on heat and shows a live dashboard
is defensible under 2.4.2. Background serving is not.

### Shape of the app

- Serve only while the app is open, on screen and charging.
- Leave the screen to lock as usual; serving stops when it does.
- Back off at `.serious` thermal state.
- Disconnect cleanly when the app leaves the screen.

The app in [devices/apple](../devices/apple/README.md) does this. It connects out to its parent
over a WebSocket, so it needs no listener. Its Swift package passes `swift test` on this Mac. The
iOS app itself has not been compiled (no Xcode here).

## Tablets

Tablets run the same apps as the phones: one Kotlin app for Android phones and tablets, one Swift
app for iPhone and iPad. A tablet is often a better host than a phone. It is usually on a charger
and on Wi-Fi, it has more memory, and it can sit with the app on screen.

### iPad

The M5 iPad Pro has 12 GB of RAM in the 256 GB and 512 GB models and 16 GB in the 1 TB and 2 TB
models, with 153 GB/s of memory bandwidth ([Apple](https://www.apple.com/uk/ipad-pro/specs)).

With the `com.apple.developer.kernel.increased-memory-limit` entitlement, developers measured up
to about 12 GB per app on 16 GB iPads and about 6 GB on 8 GB ones. Apple does not publish the
limits ([MacRumors](https://www.macrumors.com/2021/09/17/ipados-15-up-to-12gb-ram-high-end-ipad-pro/),
[Apple forums](https://developer.apple.com/forums/thread/777370)). The app reads
`os_proc_available_memory()` and sizes its share from that, not from the model name.

iPadOS has the same background rules as iOS, so an iPad serves only while the app is on screen
and charging. In Stage Manager or Split View the app stays active while its window is visible.

### Android tablets

The Galaxy Tab S11 Ultra has a Dimensity 9400+ and 12 GB of RAM, 16 GB in the 1 TB model
([GSMArena](https://www.gsmarena.com/samsung_galaxy_tab_s11_ultra_5g-14057.php)). The Android 17
memory limiter and Samsung's battery management apply as on the S26.

On screens at least 600dp wide, Android 16 ignores fixed orientation and non-resizable settings
for apps that target API 36. So the app's screen must lay out at any size and orientation
([Android](https://android-developers.googleblog.com/2025/01/orientation-and-resizability-changes-in-android-16.html)).

## Browser

A browser cannot listen on a socket, join multicast or act as a gRPC server. gRPC-Web has no
bidirectional streaming ([grpc-web](https://github.com/grpc/grpc-web)). So a browser host
connects out over a WebSocket from a worker, and the node sends expert calls down it.
WebTransport reached Safari only in 26.4 and adds little for a few KB per call.

| Topic | Finding |
|---|---|
| WebGPU | Ships in Safari 26 on iOS and in Chrome on Android 12+ with Adreno and Mali GPUs ([Safari 26](https://developer.apple.com/documentation/safari-release-notes/safari-26-release-notes), [Chrome](https://developer.chrome.com/blog/new-in-webgpu-121)). `shader-f16` must be detected: older Adreno 6xx GPUs often lack it |
| Secure context | WebGPU and `crypto.subtle` need one. A page loaded from `http://192.168.1.10` has neither. The options are a public DNS name for the LAN address with a real certificate, a private CA installed on each device, or a CPU path written in plain JS or WASM with HMAC in JS, which works in any context |
| Memory | Safari kills tabs at around 0.5-1.4 GB ([study](https://arxiv.org/html/2605.20706), [WebKit bug 221530](https://bugs.webkit.org/show_bug.cgi?id=221530)). Plan on 300 MB on iPhone and 500 MB on Android |
| Background | iOS suspends hidden tabs. Chrome on Android freezes hidden pages and their workers after one minute ([blink-dev](https://groups.google.com/a/chromium.org/g/blink-dev/c/NXZ_aTNzR2w)). The Screen Wake Lock API keeps a visible tab awake |
| Speed | WebLLM keeps 71-80% of native throughput on a desktop GPU ([paper](https://arxiv.org/abs/2412.15803)). On a phone the Wi-Fi round trip dominates |

A browser host is worth one small code path. It needs no app store and reaches iPhones, iPads
and Android devices without an install. It is never the only holder of an expert.

**Built: the paired browser host** (`brahma/devices/browser/`). `brahma device pair` prints a
browser address, `http://<node>:<attach port>/brahma/host#link=<pairing link>`. The node serves the
page and its scripts on the attach port, with a strict Content-Security-Policy, so the page's
WebSocket goes back to the same origin. The pairing link sits in the URL fragment, which the
browser never sends to the server, and the page removes it from the address bar on load. The page:

* runs the device in a dedicated worker: the attach protocol, the four wire encodings and a JS
  FP32 expert kernel (`attach.js`, `client.js`), with `Hello.platform = "browser"`;
* uses its own SHA-256, HMAC, HKDF and AES-256-GCM, because a LAN page over http has no
  `crypto.subtle`, and `crypto.subtle` when the page is a secure context; both give the same bytes;
* offers 300 MB of weights on iPhone and iPad, 500 MB on Android and 1 GB elsewhere by default,
  and asks the parent for half of that, because weights are widened to FP32 in memory;
* shows the weights it holds as the memory they really take (FP32), and which crypto it uses;
* serves only while the tab is visible: hiding or closing it sends Goodbye, showing it again
  reconnects; the Screen Wake Lock keeps the screen on while it serves, where the browser allows it,
  and the page says so when it cannot (pages over plain http);
* keeps the link in `localStorage` only while the owner ticks "Remember this device".

The byte-level details are in [attach-protocol.md](attach-protocol.md#browsers). A node with an
HTTPS name (node-https.md) serves the page on a secure address too, where the wake
lock and `crypto.subtle` work; the plain address stays as the fallback.

Not built yet: WebGPU kernels, and the anonymous contributor mode, a visible tab that seeds
hash-verified expert packages for people with no node. That mode waits for the seeding protocol
(signed manifests and hash-checked chunks) to land, and does no batch compute until the
paid-compute gates pass. The design is in browser-contributor.md.

## Consoles: not pursued

The build covers tablets instead of consoles (decided 2026-11-13).

### Xbox Series X|S

The retail route is closed. The Xbox Store no longer accepts UWP games, a store app gets 1 GB and
is suspended in the background, and a compute-donation app is unlikely to pass certification
([FAQ](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/frequently-asked-questions)).

Developer Mode would allow a C# UWP app with about 4-5 GB as a Game-type app
([system resources](https://learn.microsoft.com/en-us/windows/uwp/xbox-apps/system-resource-allocation)).
But a console in Dev Mode cannot play retail games, UWP has no gRPC server, and this Mac cannot
build or test UWP. The ROG Xbox Ally handhelds are Windows 11 PCs and run the normal Python node.

### PlayStation 5

Native code needs Sony's PlayStation Partners program, an NDA and licensed dev kits
([Defold's PlayStation manual](https://defold.com/manuals/sony-playstation)). The hidden WebKit
view runs without a JIT, and Sony's security review rejected WebAssembly
([Sony WebKit 2020 retrospective](https://trac.webkit.org/wiki/SonyWebKit2020Retrospective)).
Brahma will not depend on jailbreaks.

## Plan

### Shared protocol: light hosts that connect out

One protocol for every new platform, built first in Python with a Python reference client. The
byte-level rules are in [attach-protocol.md](attach-protocol.md).

1. Attach endpoint on a full node. A device opens a WebSocket (RFC 6455, binary frames) to a full
   node, its *parent*. Frames are protobuf messages (`proto/attach.proto`): hello, challenge and
   proof, capabilities, assignment, weight chunks, expert calls and results, heartbeat and
   goodbye. The node's side is brahma-expertd's devices hub (`native/dataplane/src/devices`,
   RFC 6455 framing written there); the Python reference device uses the `websockets` package
   (the `devices` extra), which the installers and the app runtime include through the locks.
2. Pairing and authentication. `brahma device pair` makes a device id and a device key,
   `HKDF-SHA256(mesh key, "brahma-device-v1|" + device id)`. Without a mesh key, a random secret
   kept in `$BRAHMA_HOME/devices.json` takes its place. It prints them as a link, and a QR code of
   the browser page; the Settings page's Add a phone or tablet does the same.
   - The mesh key itself never goes to a device.
   - Attaching is a mutual HMAC-SHA256 challenge-response, so each side proves it holds the key.
   - After that every frame is sealed with AES-256-GCM under per-direction session keys derived
     from both nonces, with a sequence number in the nonce. Frames cannot be read, forged,
     replayed or reordered on the Wi-Fi.
   - `brahma device list` and `brahma device revoke` manage devices.
3. Devices stay behind their parent. A device is not a mesh member. The parent keeps hosting
   every expert it hands out. Routes, leases, the hexastore, embedding and vertex rings, admin
   fan-out and privacy accounting do not change. When the parent is asked for an expert a device
   holds, it forwards the rows to the device. This costs one extra Wi-Fi hop when the token node
   is not the parent. Nothing in the rest of the mesh has to know devices exist.
4. Never the only copy. The parent computes an expert itself when its device disconnects, times
   out or answers anything but `OK`. A device failing never fails a token. Timeouts for devices
   are short: 4x their learned reply time, between 25 ms and 1.5 s, starting at 500 ms. So a
   stalled phone costs at most 1.5 s, not the normal 20 s.
5. Weights over the connection. The parent sends each assigned expert as raw little-endian FP16
   (`brahma-expert-raw-v1`) with its SHA-256. It checks each one against the release first, as it
   does for its own experts. A device never needs the model on disk.
6. Privacy. Rows go only to devices the owner paired, so a paired device is treated as part of its
   parent. v1 has no untrusted devices. Devices never log or store activations, keep weights only
   in memory, and answer `NOT_HOSTED` for anything they do not hold.
7. Golden vectors. `python -m brahma.devices.fixtures` writes fixtures from the Python code:
   weights, inputs, outputs, encoded bytes for every encoding, keys, proofs and sealed frames.
   Every port is tested against them with the bounds the Python tests already use:
   - encoder bytes exact;
   - FP32 kernel `atol 1e-5, rtol 1e-4`;
   - FP16 `2e-3·max|ref| + 1e-3`;
   - end to end within the verifier's relative L2 limits (FP32 and FP16 `5e-3`, INT8 `1.2e-2`,
     INT4 `0.05`).

### Order of work

| Step | Platform | Branch | Tested how |
|---|---|---|---|
| 1 | Shared protocol, Python side and reference client, golden vectors, built | `devices/attach-protocol` | pytest; a mixed mesh on this Mac |
| 2 | Native Android app for phones and tablets (Kotlin, connect-out, foreground service), built | `devices/android-native` | JVM unit tests against golden vectors on this Mac; AWS Device Farm (five Pixels) over the internet; the S26 and an Android tablet over adb still to do |
| 3 | Native app for iPhone and iPad (Swift package plus a SwiftUI app), built except the app target | `devices/apple-host` | `swift test` on this Mac (a macOS build of the same code); then the user's iPhone and iPad, which needs Xcode |
| 4 | Android via Termux, using the reference client | later | On the S26 (needs Termux) |
| 5 | Browser host: JS CPU kernels, built; WebGPU and the anonymous contributor (seeding) mode later | `brahma/devices/browser` | Node 22+ or Deno tests against golden vectors and a running Python parent; the page in headless Chrome on localhost and over plain http on a LAN address |
| — | Xbox, PlayStation | none | Not pursued |

Background serving on iPhone and iPad is out of scope for the reasons above.
