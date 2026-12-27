# Brahma for iPhone and iPad

This is the Swift package and SwiftUI app that make an iPhone or iPad a light expert host for a
Brahma node. This guide is for anyone who builds the app in Xcode, pairs a device with a node, or
works on the package and its tests.

## Contents

- [How it works](#how-it-works)
- [Package layout](#package-layout)
- [Build and run on your iPhone and iPad](#build-and-run-on-your-iphone-and-ipad)
- [Pairing](#pairing)
- [How serving behaves](#how-serving-behaves)
- [The macOS CLI](#the-macos-cli)
- [Tests](#tests)
- [What is tested here, and what is not](#what-is-tested-here-and-what-is-not)
- [Kernel speed (this Mac)](#kernel-speed-this-mac)
- [Known gaps](#known-gaps)

## How it works

To try a device without building anything, open the browser address that `brahma device pair`
prints in Safari on the device. That page is the same light host, written in JavaScript, with a
300 MB weight budget ([docs/devices.md](../../docs/devices.md#browser)). This app is for more memory
and the native kernels.

The iPhone or iPad connects out to one Brahma node (its *parent*) and takes some of the parent's
experts. It computes the expert calls the parent forwards to it, while the app is open and the
device is charging.

The parent stays the host of every expert it hands out. It computes an expert itself whenever the
device is slow, gone or answers anything but OK. So a device never costs a token more than one
short timeout. The protocol is [docs/attach-protocol.md](../../docs/attach-protocol.md). Why
devices attach this way is in [docs/devices.md](../../docs/devices.md).

## Package layout

```text
devices/apple/
  Package.swift                  Swift package (iOS 18, macOS 14), Swift 6 strict concurrency
  Sources/BrahmaDevice/          the library: everything but the screens
    Encodings.swift              FP32, FP16, INT8, INT4 wire encodings (byte-exact)
    Proto.swift                  hand-written protobuf codec for proto/attach.proto
    Crypto.swift                 device key, proofs, session keys, AES-256-GCM sealing (CryptoKit)
    Link.swift                   brahma-attach:// pairing links
    Weights.swift                brahma-expert-raw-v1 payloads, chunk assembly with SHA-256
    Kernel.swift                 the expert kernel (Accelerate, FP32 accumulate, multithreaded)
    Engine.swift                 compute workers off the network loop
    Session.swift                one connection: handshake and session flow (an actor)
    Runner.swift                 stays attached: policy, reconnect with backoff, status
    Policy.swift                 when to serve, with how much memory and how many calls
    AppConditions.swift          the iPhone/iPad adapter's logic (scene, battery), testable here
    MacConditions.swift          the macOS adapter for the CLI
    Transport.swift              URLSessionWebSocketTask (iOS and macOS)
  Sources/brahma-device/         macOS CLI: attach this Mac, or benchmark the kernel
  Tests/BrahmaDeviceTests/       swift-testing suites (fixtures, session over a real socket, policy)
  Tests/interop/parent_stub.py   the CLI against a parent stub built on the Python reference
  App/                           the SwiftUI app (one universal iPhone + iPad target)
    project.yml                  XcodeGen spec -> Brahma.xcodeproj
    Brahma/                      views, model, Keychain, UIKit/VisionKit adapters, Info.plist, entitlements
```

## Build and run on your iPhone and iPad

The app target has never been compiled (see [what is not tested](#what-is-tested-here-and-what-is-not)).
Expect to fix small things the first time Xcode builds it.

1. Install the current Xcode from the App Store. It has to be at least as new as the iPhone's or
   iPad's OS: an iPad on iPadOS 26 needs Xcode 26. Open it once to install the components and the
   iOS platform, then run `sudo xcode-select -s /Applications/Xcode.app`.
2. Install XcodeGen with `brew install xcodegen`, then generate and open the project:

   ```bash
   cd devices/apple/App
   xcodegen
   open Brahma.xcodeproj
   ```

3. Select the Brahma target, then Signing & Capabilities. Tick *Automatically manage signing* and
   pick your Team. A free Apple ID works ("Personal Team": Xcode > Settings > Accounts > add your
   Apple ID). The bundle id is `ai.brahma.device.<your team id>`, so it is unique.
4. Plug in the iPhone or iPad, or pair it over Wi-Fi in Window > Devices and Simulators. On the
   device turn on Settings > Privacy & Security > Developer Mode and restart when asked.
5. Choose the device as the run destination and press Run. The scheme runs the Release build,
   because the kernels are much slower unoptimized. The first time, the device refuses to open an
   app from an unknown developer. Go to Settings > General > VPN & Device Management, tap your
   Apple ID, and tap Trust.
6. Repeat for the other device. The same target runs on iPhone and iPad.

### Signing and provisioning

| Account | What you get |
|---|---|
| Free provisioning (a Personal Team) | The app is signed for 7 days. After that it will not open until you run it from Xcode again. A free account can have 3 apps installed this way per device. |
| Apple Developer Program (US$99 a year) | One-year profiles, TestFlight for sharing builds, and distribution. |

### The increased-memory entitlement

`Brahma.entitlements` asks for `com.apple.developer.kernel.increased-memory-limit`. It raises the
per-app memory limit on devices that allow it. Developers measured it at about 6 GB on 8 GB iPads
and about 12 GB on 16 GB iPads. Apple does not publish the limits.

It has not been checked here whether a Personal Team may sign it. If Xcode refuses to sign with
it, delete the key from `Brahma.entitlements` (or remove the capability in Signing &
Capabilities). The app still works and simply gets a smaller budget, because it sizes its share
from `os_proc_available_memory()` either way. With the paid program, add the *Increased Memory
Limit* capability to the App ID if Xcode asks.

## Pairing

On the machine that runs the parent (started with `--devices-port`):

```bash
brahma device pair --name "Sunil's iPad"
```

It prints a QR code for the Safari page and, at the end, a `brahma-attach://` link for this app.
The Settings page's **Add a phone or tablet** shows the same QR code and links.

1. In the app, paste the `brahma-attach://` link (AirDrop or Notes gets it to the device) and tap
   Pair. The printed QR code opens the Safari page, not this app.
2. The first connection asks for Local Network access. Allow it, or the app cannot reach the
   node. You can change it later in Settings > Privacy & Security > Local Network.

`brahma device list` shows paired devices. `brahma device revoke <id>` cuts one off. A revoked
device shows *Refused* and stops retrying until it is paired again.

The link is a secret: it carries the device key. The app keeps it only in the Keychain
(`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`: not synced, not in backups to other devices). It
never logs the link and never puts it in user defaults.

Opening a `brahma-attach://` link from another app also works, because the app registers the
scheme. But any app or web page can open such a link, and iOS does not guarantee which app owns a
scheme. So the app asks before it pairs with a link it did not scan or receive by paste. Prefer
the in-app scanner over the Camera app.

## How serving behaves

### Only on screen and charging

The app serves while its scene is active and the battery state is *charging* or *full*. A visible
window in Split View or Stage Manager counts as on screen. Turn off **Serve only while charging**
(on by default) to serve on battery too; it still needs the app on screen, it still backs off
when the device gets hot, and it stops when the battery is under 20 % or Low Power Mode is on.

A short inactive spell (Control Center, a notification banner) keeps serving for 2 s. After that,
or at once when the app goes to the background, it sends Goodbye and closes. It uses a few seconds
of background time to get the Goodbye out. With the charging setting on (the default),
unplugging sends Goodbye too. It reconnects on its own when it is back on screen and charging.

### The screen locks as usual

The app does not keep the screen awake. When the device locks (Auto-Lock), the app leaves the
screen, so it says Goodbye and stops serving like any other time it goes to the background. To
serve for longer, set Settings > Display & Brightness > Auto-Lock to a longer time.

### Thermal back-off

At `.serious` it takes one call at a time and halves its threads, and tells the parent in
Capabilities. At `.critical` it says Goodbye and pauses until it cools.

### Memory

The weight budget is:

- 70% of what the app could allocate with no weights loaded (`os_proc_available_memory()` plus
  what it already holds),
- minus 512 MiB of headroom,
- in 64 MiB steps,
- at most 12 GiB or the limit you pick in the app.

The parent assigns experts whose sizes fit. Anything beyond is refused with
`Loaded{ok = false, "over memory budget"}`. If memory pressure from other apps shrinks the budget
below what is held, the app drops experts. Calls to them answer NOT_HOSTED and the parent computes
them. Capabilities are re-sent when the budget moves by more than 64 MiB, or when charging,
thermal state or limits change.

### Calls

Calls run on two compute workers off the network loop. Each kernel uses as many threads as the
device has performance cores (at least 2). Up to 4 calls are accepted at once. More are answered
OVERLOADED at once. Weights are kept only in memory and dropped on Release, on disconnect and
when unpaired. Rows are never logged or stored.

### Reconnects

After a lost connection the app reconnects with exponential backoff (0.5 s up to 30 s, with
jitter). A refusal at the handshake is not retried. That covers an unknown or revoked device, or
a node that cannot prove it holds the key.

## The macOS CLI

The same library runs on a Mac (Apple silicon), which is handy for testing a parent without a
phone.

Attach this Mac to a parent:

```bash
cd devices/apple
swift run -c release brahma-device '<brahma-attach://… link>' --budget-mb 512
```

Pass the link on standard input to keep it out of `ps`:

```bash
echo '<link>' | swift run -c release brahma-device - --budget-mb 512     # keeps the link out of `ps`
```

Benchmark the kernel:

```bash
swift run -c release brahma-device bench                                  # kernel timings
```

| Flag | Default | What it does |
|---|---|---|
| `--threads N` | performance cores, at most 4 | Kernel threads |
| `--max-inflight N` | 4 | Calls accepted at once |
| `--workers N` | 2 | Compute workers |
| `--require-charging` | | Serve only on AC power |
| `--stats-every S` | 10 | Stats interval |

The CLI logs state changes and counts (experts, calls, rows, mean compute time), never rows or
keys. It says Goodbye on Ctrl-C.

## Tests

```bash
cd devices/apple
./test.sh                     # swift test, with the swift-testing paths a CLT-only Mac needs
App/typecheck-macos.sh        # the app's model and views against the macOS SDK
swift build -c release && <venv>/bin/python Tests/interop/parent_stub.py .build/release/brahma-device
```

With Xcode selected, `swift test` works directly. Intel Macs are not supported (`Float16`).

## What is tested here, and what is not

This branch was built on a Mac with the Swift 6.3 Command Line Tools only: no Xcode, no iOS SDK,
no simulator.

### Tested on this Mac

`./test.sh` runs 35 tests, all passing. The package builds with no warnings.

- Encodings: every encoder gives the bytes in `devices/fixtures/v1/encodings.json` exactly, and
  every decoder the FP32 values exactly. That includes zero-scale groups and half-to-even
  rounding.
- Kernel against `kernel.json`, for all four encodings and 1, 2, 4 and 7 threads:
  - FP32 within `atol 1e-5, rtol 1e-4`;
  - FP16 within `2e-3 * max|ref| + 1e-3`;
  - decoded relative L2 within the spec bounds (INT4: see the known gaps);
  - the encoder applied to the reference output gives the fixture response bytes exactly.
- `crypto.json` byte for byte: device key, both proofs, both session keys, every sealed frame and
  the clear Hello. The opener rejects replay, gaps, reordering, tampering and reflected frames.
- Every message in `frames.json` decodes to the listed fields and re-encodes to the same bytes.
  Malformed protobuf is rejected. The link parses to the fixture's fields.
- The session end to end over a real WebSocket on 127.0.0.1, against a small fake parent
  (Network.framework `NWListener` + `NWProtocolWebSocket`). It covers:
  - handshake, Capabilities, Assign and chunked weights with SHA-256;
  - Loaded (ok, sha256 mismatch, size mismatch, over budget);
  - Call to Result for all encodings with NOT_HOSTED;
  - Release, OVERLOADED beyond max_inflight, heartbeats, idle close, Goodbye both ways;
  - a wrong parent proof (rejected, no Proof sent) and a refusal at the handshake;
  - replayed frames, text messages and out-of-order or unassigned chunks (all close).
- The runner reconnects with backoff after the parent drops. It says Goodbye and pauses when
  unplugged, comes back when plugged in, says Goodbye on stop, and stops retrying when refused.
- The serving policy, the scene/battery adapter logic and the backoff, as pure unit tests.
- Interop: `Tests/interop/parent_stub.py` runs the release CLI against a parent stub made from
  `brahma/devices/wire.py` and `brahma/quant.py`. It covers handshake, sealing, weights, calls in
  every encoding, Release, heartbeat, and Goodbye on Ctrl-C. It passes. The INT4 response's error
  equals the Python reference's own to the last digit.

### Not tested here

- The app target has never been compiled. There is no iOS SDK on this Mac. The model, the
  Keychain store and the SwiftUI views type-check against the macOS SDK
  (`App/typecheck-macos.sh`). The UIKit and VisionKit parts (`IOSPlatform.swift`,
  `QRScanner.swift`, the iOS-only view modifiers) have not been type-checked at all. Expect to
  fix small things the first time Xcode builds it.
- Nothing has run on an iPhone or iPad. That includes the memory limit, battery and thermal
  readings, the local-network prompt, ATS for `ws://`, the QR scanner, and kernel speed on A- and
  M-series chips.
- Not run against the real Python parent (`--devices-port`), which is being built on another
  branch. The fake parent and the interop stub follow the spec. The parent may still differ in
  details, for example the order it sends Loaded-related frames, or when it re-sends Assign.

## Kernel speed (this Mac)

*Measured* with `swift run -c release brahma-device bench` on an Apple M4 Max. A Granite-sized
expert (H = 1024, F = 512, 3 MiB of FP16 weights), median of 256 calls:

| rows per call | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---|---|---|---|
| 1  | 0.122 ms | 0.076 ms | 0.059 ms | 0.059 ms |
| 4  | 0.045 ms/row | 0.030 ms/row | 0.024 ms/row | 0.020 ms/row |
| 16 | 0.017 ms/row | 0.011 ms/row | 0.007 ms/row | 0.007 ms/row |
| 64 | 0.0058 ms/row | 0.0038 ms/row | 0.0031 ms/row | 0.0027 ms/row |

Cycling through 64 experts (192 MiB, weights from DRAM) is within about 15% of these.

Weights stay FP16 in memory, so an expert costs exactly its payload size. Each thread widens a
64-row tile to FP32 and multiplies it with Accelerate (`vDSP_mmul`, FP32 accumulate). Up to 8
rows, each row is a matrix-vector product. Beyond that it is one GEMM per tile. For a single row
the FP16 to FP32 widening is most of the time.

An iPhone will be several times slower. Not measured on a device yet: measure it there.

## Known gaps

- The app target has not been compiled, and nothing has run on a device (see above).
- Spec vs fixtures, INT4. `docs/attach-protocol.md` and `kernel.json` give a decoded relative L2
  bound of 0.05 for INT4. But the fixture's own INT4 response is 0.116 from its reference. INT4
  with 7 levels per 64-value group cannot do better on these values. So the tests accept INT4
  within 0.05 *or* no worse than the reference's own response (+1%). This port matches the
  reference exactly. The bound in the spec should be about 0.15.
- `brahma/quant.py` `wire_bytes()` counts INT8/INT4 bodies without the last group's padding,
  while `encode()` (and the spec) include it. It is only used for accounting, not on this wire.
  This port uses the exact length and rejects anything else.
- The kernel widens FP16 tiles with vImage before each multiply. A fused FP16 NEON or Metal kernel
  would cut single-row time further. Results are serialized with a copy per nesting level (about
  four copies of the output bytes), which is fine at these sizes.
- The link parser is stricter than the Python one on purpose. It rejects user-info in the host,
  non-numeric node ids, bad %-escapes and device ids outside `[A-Za-z0-9._-]`.
