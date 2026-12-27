# Brahma for Android phones and tablets

This is a native Kotlin app that makes an Android phone or tablet a light expert host for a
Brahma node, or, from stage 1 of docs/android-node.md, runs a full
Brahma node on the phone itself. This guide is for anyone who builds the app, installs it on a device, pairs it with a
node or runs it on a device farm.

## Contents

- [How it works](#how-it-works)
- [Build](#build)
- [Install on a phone or tablet](#install-on-a-phone-or-tablet)
- [Pair and serve](#pair-and-serve)
- [Run a full node on the phone](#run-a-full-node-on-the-phone)
- [Run from the Mac (CLI)](#run-from-the-mac-cli)
- [Tests](#tests)
- [Unattended runs (debug builds only, for device farms)](#unattended-runs-debug-builds-only-for-device-farms)
- [How it behaves](#how-it-behaves)
- [Kernel speed](#kernel-speed)
- [What was tested where](#what-was-tested-where)

## How it works

The device connects out to its *parent* (a full node started with `--devices-port`) over a
WebSocket. It receives some of the parent's experts and answers the expert calls the parent
forwards. It never joins the mesh.

If the device is slow, disconnected or answers anything but `OK`, the parent computes the expert
itself. So a phone going away never fails a token. The wire rules are in
[docs/attach-protocol.md](../../docs/attach-protocol.md). Why devices attach this way is in
[docs/devices.md](../../docs/devices.md).

| Module | What it is |
|---|---|
| `:core` | Pure Kotlin/JVM, no Android imports: FP16, the four wire encodings, the expert kernel, a protobuf codec for `proto/attach.proto`, HKDF/HMAC/AES-GCM, pairing links, and the device session over OkHttp's WebSocket. |
| `:cli` | A JVM main that attaches this Mac (or any JVM) to a parent with the same core. |
| `:app` | The Android app: one screen for phones and tablets, a foreground service that serves. |

## Build

You need JDK 17 and the Android SDK (platform 35, build-tools 35.0.0). The wrapper pins Gradle
8.10.2 with AGP 8.7.3 and Kotlin 2.0.21. Gradle 9 is not supported by AGP 8.7. The wrapper
downloads 8.10.2 if it is not cached.

Set up the environment:

```bash
cd devices/android
export JAVA_HOME=/opt/homebrew/opt/openjdk@17          # JDK 17; Gradle 8.10 does not run on newer JDKs
echo "sdk.dir=$HOME/Library/Android/sdk" > local.properties   # or set ANDROID_HOME
```

Build and check:

```bash
./gradlew :core:test :app:assembleDebug                 # tests + debug APK
./gradlew :app:lintDebug                                # lint (report in app/build/reports/)
./gradlew :core:bench                                   # kernel timings on this JVM
```

The debug APK is `app/build/outputs/apk/debug/app-debug.apk` (about 3.7 MB). It is signed with the
local debug key, which is fine for `adb install`.

That APK has only the light host. For the full node, build its Python runtime first; the next
`assembleDebug` packs it in (the APK is then about 107 MB):

```bash
python3 -m pip install maturin patchelf                 # once; also the Android NDK, and:
rustup target add aarch64-linux-android --toolchain 1.100.0
python3 node/build_runtime.py                           # writes app/build/node-runtime/
```

`node/build_runtime.py` takes Termux's Python 3.14 and torch packages, checks each file against
`node/runtime.lock.json`, rewrites their library paths to the app's own folder, rebuilds OpenBLAS
with locking (Termux's build gives wrong numbers on several threads), cross-compiles `cffi` and this
checkout's `brahma._native` (`native/py`), and adds this checkout's `brahma` package. `--lock` pins
newer files.

## Install on a phone or tablet

1. On the device, open Settings > About phone (tablet) > Software information and tap
   Build number seven times. Then turn on Settings > Developer options > USB debugging.
2. Connect it by USB and accept the "Allow USB debugging?" prompt. Check that `adb devices` lists
   it.
3. Install the APK:

   ```bash
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```

`adb` is in `~/Library/Android/sdk/platform-tools`. Wireless debugging works the same way:
Developer options > Wireless debugging > Pair device with pairing code, then `adb pair` and
`adb connect`.

## Pair and serve

1. On the parent's machine, run `brahma device pair --name "Galaxy S26"`. It prints a
   `brahma-attach://...` link at the end (its QR code opens the browser page instead).
2. On the device, do one of these:
   - tap a link you sent yourself;
   - copy the link, open Brahma and tap Paste, then Pair.

   The app always asks before pairing and shows the parent's name, address and device id. After
   pairing it clears the link from the clipboard.
3. Tap Start serving. Allow notifications when asked. The service runs without them, but the
   notification is how you see and stop it.
4. `brahma device list` on the parent shows the device. `brahma device revoke <id>` stops it.

The screen shows:

- the parent, state, experts held and calls served;
- fallbacks: items the device answered `NOT_HOSTED` or `OVERLOADED`, plus calls lost to a
  disconnect (work the parent did itself);
- mean compute time per call;
- charging and thermal state, and the memory budget.

One layout stacks for phones. At 600dp and wider (tablets, foldables open, phones in landscape)
status and pairing sit side by side. It resizes freely, as Android 16 requires on large screens.

### Samsung battery settings

One UI kills background work aggressively. For serving with the screen off:

- Settings > Apps > Brahma > Battery > Unrestricted. The app's Battery settings button opens
  the system list.
- Settings > Battery > Background usage limits > Never sleeping apps > add Brahma.
- Keep "Serve only while charging" on (the default) unless you mean to run on battery.

## Run a full node on the phone

A debug APK built with the runtime (see [Build](#build)) shows a **This phone as a node** pane.

1. Put a model in the app's private storage (debug builds; the app has no model download yet):
   `adb push` it to `/data/local/tmp`, make it readable, then
   `adb shell run-as ai.brahma.device cp -r /data/local/tmp/granite-1b files/node/models/`.
   Files `adb` writes to the app's external folder belong to the shell user and the app cannot read
   them.
2. Tap **Start node**. The first start unpacks the runtime (340 MB) into the app's files;
   later starts reuse it until the APK carries another runtime build, which also clears the node's
   saved prompt cache.
3. The pane shows the node's state from its own `/api/info` and `/api/state`. Stop it there or from
   the notification.

The node runs in its own process (`:node`) as a foreground service, with its LAN port and
dashboard on 127.0.0.1 only, under a random mesh key of its own. While the app is on screen it binds
to that service with `BIND_IMPORTANT`, so One UI runs the node on all cores rather than the 4 it
gives a background foreground-service. The app plays the startup sound
(`assets/sounds/brahma_startup_full.ogg`) once per launch, when the node first answers or the light
host first serves, and not with the ringer on silent or vibrate. The launcher and notification icons
are the Mybrahma mark (`site/favicon.svg`). Joining your mesh from the app is
stage 2. Starting the node stops the light host, and starting the light host stops the node: both
want the memory. On Android the node checks at start that its math library gives the same numbers
on one thread and on several, and refuses to serve if not.

## Run from the Mac (CLI)

```bash
./gradlew :cli:installDist
cli/build/install/cli/bin/cli '<link>' --budget-mb 512
```

The link is a secret, and other users on the machine can see command arguments. Prefer one of
these ways to pass it:

| Way | Example |
|---|---|
| Standard input | `cli - < linkfile` |
| A file | `--link-file PATH` |
| An environment variable | `BRAHMA_ATTACH_LINK` |

Other options: `--threads`, `--max-inflight`, `--stats-s`, `--allow-public`. The CLI logs
connection state and counters, never rows or keys. Ctrl-C sends Goodbye and closes.

## Tests

`./gradlew :core:test` runs 48 JUnit tests. Most run against the golden vectors in
[`devices/fixtures/v1`](../fixtures/v1), read by relative path.

| Suite | What it checks |
|---|---|
| encodings.json | Every encoder byte-exact and every decoder bit-exact, all 8 cases x 4 encodings, including zero-scale groups and ties (half to even). |
| FP16 | Every half round-trips. Rounding is checked against exact decimal arithmetic. |
| kernel.json | The FP32 kernel within `atol 1e-5, rtol 1e-4` (worst 1.0e-6); responses in every encoding within the verifier's bounds; results identical for 1 to 8 threads. |
| FP32 weights (`KernelFp32Test.kt`) | See below. |
| crypto.json | Device key, both proofs, session keys, the clear Hello and every sealed frame byte for byte, both directions. Replay, reorder, tamper, wrong direction and wrong key are rejected. The link parses to the fixture's fields. Errors never echo the key. |
| frames.json | All 13 messages decode to the listed fields and re-encode to the same bytes. Malformed frames are rejected. |
| Session | Runs against an in-process parent written in Kotlin from the spec (`FakeParent.kt`, on OkHttp's MockWebServer). See below. |
| Automation (`AutomationTest.kt`) | JSON line escaping and locale-free numbers, nearest-rank percentiles and the bounded reservoir, every automation extra and its errors (none echo the link), the bench over a small shape, and the field names of the bench and serve lines. Also the per-call compute-time hook against the fake parent. |

The FP16 encoder was also checked once over all 4,278,190,082 non-NaN floats against the JDK 27
`Float.floatToFloat16`, with 0 mismatches. That check is not part of the suite, which runs on
JDK 17.

The FP32 weights tests check that:

- kernel outputs are bit for bit those of the previous kernel, which widened FP16 on every call.
  The SHA-256 of the output bits was recorded from it at `4ed33f2`, over 4 shapes including
  non-finite weights, 1 to 64 rows, and 1 and 4 threads;
- two calls on one expert widen nothing (a counter of halves widened moves only at load) and give
  the same bits;
- chunks that split a half load the same floats as the exact table;
- memory is twice the payload and freed once.

The Session tests cover:

- the handshake, Capabilities, and Assign with 64 KiB chunks;
- sha256 mismatch and over-budget refusals;
- a call in all four encodings plus a `NOT_HOSTED` item;
- Release, Goodbye on stop, heartbeats when idle, idle close and reconnect;
- a wrong parent proof (closes without sending a proof), a tampered frame, a clear frame after the
  handshake, and a refusal at the handshake;
- `OVERLOADED` beyond `max_inflight`, thermal back-off and recovery, and a malformed call;
- a public parent address refused up front.

`tools/interop_parent.py` is a throwaway parent built from the repo's Python pieces
(`brahma.devices.wire`, `attach_pb2`, `quant`, `ExpertKernel`, `verify.answer_error`). It is a
test harness, not the real parent:

```bash
mkdir -m 700 -p /tmp/bd-an
# with the repo's Python environment (it needs the websockets package)
python tools/interop_parent.py --port 48731 --link-file /tmp/bd-an/link &
cli/build/install/cli/bin/cli --link-file /tmp/bd-an/link        # after ./gradlew :cli:installDist
```

## Unattended runs (debug builds only, for device farms)

The debug APK has one more component, `AutomateActivity` (from `app/src/debug`). The release APK
has no such component and never connects to a public address. `AutomateActivity` pairs without
asking, benchmarks the kernel and/or serves for a set time, and logs one JSON object per line:

```bash
adb shell pm grant ai.brahma.device android.permission.POST_NOTIFICATIONS
adb shell "am start -W -n ai.brahma.device/.AutomateActivity -a ai.brahma.device.AUTOMATE \
  --es mode bench_then_serve --ei minutes 10 --es budget_mb 1024 --es link '<brahma-attach://...>'"
adb logcat -d -s BrahmaAutomate BrahmaBench BrahmaServe
```

| Extra | Value | Notes |
|---|---|---|
| `mode` | `bench`, `serve`, `bench_then_serve` | |
| `link` | the pairing link | |
| `minutes` | | |
| `budget_mb` | | |
| `charging_only` | default false | |
| `allow_public` | default false | A farm phone reaching a cloud parent needs true |
| `shapes` | `granite,qwen` | Bench only |
| `threads` | `1,all` | Bench only |
| `rows` | `1,8,64` | Bench only |
| `encodings` | `FP16,INT8` | Bench only |
| `bench_ms` | | Bench only, per case |
| `stats_s` | 10 | Sets the serve line period |

The activity goes foreground at once, because Android 12+ allows starting a foreground service
only while the app is visible. It keeps the screen on, and closes when the run ends.

| Tag | When | Fields |
|---|---|---|
| `BrahmaBench` | One line per case | `event`, `model`, `manufacturer`, `soc`, `abi`, `sdk`, `cores`, `runtime`, `threads`, `shape`, `hidden`, `ffn`, `rows`, `encoding`, `calls`, `ms_p50`, `ms_p95`, `ms_mean`, `ms_per_row_p50`, `gflops` |
| `BrahmaServe` | Every `stats_s` (`event: serve`, percentiles over that interval) and at the end (`event: summary`, over the whole run) | `t_s`, `model`, `state`, `connected`, `parent_node`, `sessions`, `experts_held`, `experts_loaded`, `experts_refused`, `held_mb`, `calls`, `items_ok`, `items_not_hosted`, `items_overloaded`, `calls_dropped`, `fallbacks`, `window_calls`, `compute_ms_p50`, `compute_ms_p95`, `compute_ms_mean`, `thermal` (0-3), `thermal_status`, `charging`, `budget_mb`, `budget_set_mb`, `avail_mem_mb` |
| `BrahmaAutomate` | Run events | `start` (every setting except the link), `bench_done`, `serve_start`, `serve_stop`, `error`, and last `done` with `status` `ok` or `error` |

In `BrahmaBench`, a call is what serving does: decode the rows from the wire encoding, run the
kernel, encode the result.

In `BrahmaServe`, `held_mb` and `budget_mb` are memory. Weights are held as FP32, so they are
twice the FP16 payload the parent counts (the parent is told half of `budget_mb`). The same tag
also carries the service's plain-text state lines.

The same lines go to `files/automation.jsonl`:

```bash
adb shell run-as ai.brahma.device cat files/automation.jsonl
```

Serving ends with Goodbye. AWS Device Farm packaging is in
`bench/devicefarm` (`package.sh`, `android-testspec.yml`).

## How it behaves

### Foreground service, type `specialUse`

The service sets `PROPERTY_SPECIAL_USE_FGS_SUBTYPE` to describe the work. It does not use
`connectedDevice`. The work is compute for the user's own computer, and on Android 14+ that type
would need an unrelated permission (Bluetooth, USB, `CHANGE_NETWORK_STATE`...) just to pass its
check. Neither type has the daily limit `dataSync` has on Android 15+.

A partial wake lock is held while the app may serve (timed, refreshed every 10 minutes) and
released while it waits.

### Serve only while charging

This is on by default. Unplugged, the app sends Goodbye, drops its weights, releases the wake lock
and waits. Plugged in, it reconnects. "Charging" means on external power, so a Samsung battery
held at 85% still counts.

### Memory budget

The budget is min(your setting, what it already holds + half of the memory Android reports free
above its low-memory threshold). Weights live in SharedMemory (ashmem), outside the Java heap.

Each expert is widened from FP16 to FP32 as its chunks arrive, and the FP16 payload is never kept.
So each expert takes twice its payload. The device tells the parent half its memory budget as
`memory_budget_bytes`, which counts payload bytes, and so never holds more than the budget. The
protocol is unchanged. The device simply holds half as many experts as it would in FP16.

Android 17's memory limiter may cap apps at 4 GB with the screen off.

### Thermal

Android thermal status maps to the protocol's 0-3:

| Android status | Protocol |
|---|---|
| none | 0 |
| light, moderate | 1 |
| severe | 2 |
| critical and above | 3 |

At 2 the device asks for one call at a time. At 3 it sends Goodbye and waits to cool.
Capabilities are sent again whenever charging, thermal state or the budget (more than 5%)
changes, and on memory pressure.

### Pairing storage

The link is encrypted with an AES-256-GCM key in the Android Keystore. Only ciphertext is kept,
and it is excluded from backup and device transfer. The link field is masked and not saved in
instance state. The app uses no `EncryptedSharedPreferences`, no AndroidX and no Play Services.

### Network

The network security config allows `ws://` cleartext. Every frame after the handshake is
AES-256-GCM sealed under keys only the paired parent holds, after a mutual HMAC challenge.

The app refuses parents whose address is not loopback, RFC 1918, link-local, IPv6 ULA or
100.64/10 (tailnet). It resolves hostnames only to such addresses, and never uses an HTTP proxy.

### Security

- Proofs and digests are compared in constant time.
- Any protocol violation closes the connection.
- There are no analytics.
- Logs (logcat tag `BrahmaServe`) carry state and counters only, never rows, keys or the link.

### Speed

The kernel uses FP32 weights and FP32 accumulate. Weights are widened from FP16 once, at load
(`ExpertLoader` in `Kernel.kt`). A call only copies each weight row into per-thread scratch (a
plain float copy) before using it for every input row.

The kernel is multithreaded across output columns with work stealing, so big and little cores
balance. It uses 4-row register blocking for batches. Values and summation order are those of the
earlier kernel that widened per call, so results are bit for bit the same. The network reader only
decrypts, widens weight chunks and hands calls to a worker pool.

## Kernel speed

### On this Mac's JVM, not a phone

Setup: Apple M4 Max, 16 cores, OpenJDK 17. A Granite-sized expert H=1024, F=512 (3 MiB FP16,
6 MiB as FP32). Before is `4ed33f2` (FP16 widened on every call). After keeps FP32 from load.

`./gradlew :core:bench`, best call of many:

| threads | 1 row | 8 rows | 64 rows |
|---|---|---|---|
| 1 | 0.639 → 0.329 ms | 0.239 → 0.200 ms/row | 0.211 → 0.204 ms/row |
| 4 | 0.226 → 0.132 ms | 0.071 → 0.060 ms/row | 0.056 → 0.053 ms/row |
| 16 | 0.123 → 0.098 ms | 0.036 → 0.037 ms/row | 0.020 → 0.019 ms/row |

`./gradlew :core:bench --args=lines` runs the phones' benchmark (`ExpertBench`, what
`AutomateActivity` runs, with FP16 rows decoded and encoded around each call), p50 per call:

| threads | 1 row | 8 rows | 64 rows |
|---|---|---|---|
| 1 | 0.726 → 0.369 ms | 2.121 → 1.768 ms | 13.91 → 13.51 ms |
| 16 | 0.175 → 0.128 ms | 0.335 → 0.317 ms | 1.481 → 1.416 ms |

HotSpot's C2 vectorizes the widening, so on the Mac it was a modest share of one call. With C2
off (`-XX:TieredStopAtLevel=1`, a JIT that does not vectorize; still the Mac, still not ART), one
row on one thread went from 1.99 to 0.88 ms.

Through the CLI and a Python parent on localhost, one FP16 row on that expert now takes 0.57 ms
round trip at p50, 0.14 ms of it compute. It was 0.61 and 0.17 ms before.

### On five Pixels on AWS Device Farm

Setup: Android 17, ART. Before this change the same expert took 22.5 to 32.7 ms for one FP16 row
on one thread. `Kernel.kt` then widened the whole expert from FP16 to FP32 on every call, and on
ART that widening dominated small calls.

A rerun with the current debug APK measured the kernel with FP32 weights kept from load. It used
`budget_mb` 600, advertised to the parent as 300 MB of FP16 payload, and each phone held 100
Granite experts. Granite FP16 rows, p50, before → after:

| Device | 1 row, 1 thread | 64 rows, all cores (per row) | Serve compute per call |
|---|---|---|---|
| Pixel 10 | 22.5 → 0.77 ms | 0.22 → 0.17 ms | 19.2 → 8.5 ms |
| Pixel 11 Pro | 22.8 → 0.67 ms | 0.25 → 0.22 ms | 20.4 → 8.8 ms |
| Pixel 8a | 29.3 → 2.54 ms | 0.31 → 0.28 ms | 35.6 → 24.9 ms |
| Pixel Tablet | 31.2 → 1.12 ms | 0.34 → 0.23 ms | 36.9 → 15.9 ms |
| Pixel 6 Pro | 32.7 → 1.16 ms | 0.36 → 0.25 ms | 50.8 → 12.0 ms |

With 64 rows on all cores that is 11.4 to 18.8 GFLOPS (8.7 to 14.2 before). The per-device tables
are in the 2026-11-14 entries of docs/prototype.md. The raw logs are in
`bench/aws/results/farm-granite-2-devices.json` (before) and
`bench/aws/results/farm-granite-2-v2.json` (after).

## What was tested where

| What | Where | Result |
|---|---|---|
| `:core` unit tests (golden vectors, fake parent, automation, FP32 weights) | this Mac, JDK 17 | 48 pass |
| FP16 encoder over every float | this Mac, JDK 27 | 0 mismatches |
| CLI against `tools/interop_parent.py` (Python wire, quant, kernel, verifier) | this Mac, localhost | pass |
| `:app:assembleDebug`, `:app:lintDebug` | this Mac | builds; lint 0 errors |
| The app on a phone or tablet | AWS Device Farm: Pixel 10, Pixel 11 Pro, Pixel 8a, Pixel 6 Pro, Pixel Tablet (Android 17), debug APK via `AutomateActivity` | installed, paired over the internet, benchmarked, served 3,355 items; tokens/s not measured (ended with gRPC `Too many pings`) |
| The app on a phone or tablet, FP32 weights at load | AWS Device Farm (us-west-2): the same five devices, parent node 1 of a 2-node mesh in us-east-1, 15 min, 100 Granite experts each (`farm-granite-2-v2.json`) | finished, no `Too many pings`; 2 nodes alone 6.3 tok/s at 1 chat, 7.7 at 4; with the five phones 0.9 and 6.2; identical greedy text. The drop at 1 chat is the us-west-2 to us-east-1 round trip, not phone compute |
| The app on your own phone and tablet | Galaxy S26 and an Android tablet over adb | not yet |
| Against the real parent | EC2 `python -m brahma.node` with `--devices-port` (`bench/devicefarm/farm.py`) and 1-64 JVM CLI clients (`bench/aws/hub.py`) | pass: every device and client paired and connected, 0 refused handshakes |

Not yet done:

- QR scanning inside the app. The camera app's scanner opens the link instead, with no Play
  Services dependency.
- A tokens/s figure with a phone on the same Wi-Fi as its parent. The Device Farm phones are in
  another region, so the round trip dominates.
- A NEON FP16 or SME2 kernel through the NDK. It would keep FP16 in memory again (twice the
  experts per budget) without widening per call.
- Keeping weights across a reconnect.

The earlier `UNAVAILABLE: Too many pings` came from the parent, not the app. During a long silent
chat call, its LAN gRPC server answered the keepalive pings of Brahma's own gRPC clients (sent
every 10 s) with GOAWAY. It now runs with `rpc.SERVER_OPTIONS` (pings accepted down to 5 s apart,
no ping strikes), and the rerun above finished without it.
