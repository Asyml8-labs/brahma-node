# Attach protocol v1

This is the wire reference for anyone writing a light expert host: the Android app, the iPhone
and iPad app, the Python reference client, and later ports. It covers pairing, the handshake,
sealed frames, the session flow, the expert kernel, wire encodings and conformance.

Why devices attach this way is in [devices.md](devices.md). The schema is
[`proto/attach.proto`](../proto/attach.proto). The golden vectors are in
[`devices/fixtures/v1/`](../devices/fixtures/v1/), written by `python -m brahma.devices.fixtures`.
Where this page and the fixtures disagree, the fixtures win; report it as a bug.

## Roles

| Role | What it is | What it does |
|---|---|---|
| Parent | A normal full Brahma node started with `--devices-port` | Holds every expert it hands out. To the mesh nothing changes: the parent is still the host of those experts, and its routes, leases, rings and privacy accounting are untouched. |
| Device | A phone, a tablet or a browser tab | Connects out to one parent, receives some of the parent's experts, and answers the expert calls the parent forwards. It never joins the mesh, never accepts connections and never sees anything but expert rows. |

When the parent is asked for an expert it has given to a connected device, it sends the rows to
the device. The parent computes the expert itself if the device does not answer in time, answers
anything but `OK`, or is not connected. A failing device never fails a token. It costs at most
one short timeout.

## Transport and framing

The transport is a WebSocket (RFC 6455) to `ws://<host>:<port>/brahma/attach/v1`. Every
WebSocket message is binary and holds one frame:

```text
seq   u64 little-endian
body  seq == 0: the Frame protobuf in the clear (handshake only)
      seq >= 1: AES-256-GCM ciphertext of the Frame protobuf, with its 16-byte tag
```

A message is at most 8 MiB. Text messages close the connection. So does anything else that
breaks a rule on this page.

## Messages

Every frame carries one `Frame` protobuf. These are the messages this page describes:

| Message | Direction | Sent | Purpose |
|---|---|---|---|
| `Hello` | device → parent | handshake, `seq = 0` | Version, device id, nonce, platform, app version |
| `Challenge` | parent → device | handshake, `seq = 0` | Parent nonce, parent proof, parent node id |
| `Proof` | device → parent | handshake, `seq = 0` | Device proof |
| `Error` | parent → device | handshake, or sealed | Refusal, then close (for example a sealed `Error{"revoked"}`) |
| `Capabilities` | device → parent | first sealed frame, then on change | Memory budget, threads, encodings, model, charging and thermal state, `max_inflight` |
| `Assign` | parent → device | sealed | Gives the device an expert |
| `WeightChunk` | parent → device | sealed | Part of an expert's weights |
| `Loaded` | device → parent | sealed | Whether an expert loaded and checked out |
| `Call` | parent → device | sealed | Rows to compute for one or more experts |
| `Result` | device → parent | sealed | One `ItemResult` per item, plus `compute_ms` |
| `Release` | parent → device | sealed | Drops experts |
| `Heartbeat` | either | sealed | Keeps the session alive |
| `Goodbye` | either | sealed | Sent before a clean close |

`ItemResult` statuses are `OK`, `NOT_HOSTED` and `OVERLOADED`.

The same port also answers plain HTTP `GET` for the browser device's page: `/brahma/host` and
`/brahma/host/{host.js,worker.js,client.js,attach.js,host.css}`. Every other path is 404, and
these requests never reach the handshake ([Browsers](#browsers)).

## Pairing

On the parent's machine you run:

```bash
brahma device pair --name "Galaxy Tab"
```

This creates a device id (`d-` and 12 lowercase hex characters). It prints a QR code for the browser page,
its address, and a pairing link for the apps:

```text
brahma-attach://192.168.1.10:47180/?id=d-0123456789ab&key=<base64url, no padding>&node=3&name=Galaxy%20Tab
```

The device key is derived as follows:

```text
HKDF-SHA256(ikm = S, salt = none, info = "brahma-device-v1|" + device id, length = 32)
```

`S` is the mesh key (UTF-8) when the node has one. Otherwise it is a random 32-byte secret kept
in `$BRAHMA_HOME/devices.json`.

The link carries the key, so it is a secret. Show it only on the owner's screen. The device
stores the link in protected storage (Android Keystore-wrapped storage, the iOS Keychain).

| Command | What it does |
|---|---|
| `brahma device list` | Shows paired devices |
| `brahma device revoke <id>` | Stops a device from attaching. A revoked id is refused at the handshake and, if connected, closed. |

## Handshake

All three handshake frames are sent with `seq = 0`.

1. Device → parent: `Hello{version = 1, device_id, device_nonce (32 random bytes), platform,
   app_version}`.
2. Parent → device: `Challenge{parent_nonce (32 random bytes), parent_proof, parent_node_id}`.
   If the id is unknown or revoked, or the version is not 1, the parent sends `Error` and
   closes instead.
3. The device checks `parent_proof` (constant-time). If it is wrong, the other end does not
   hold the key, and the device closes. Otherwise it sends `Proof{device_proof}`.
4. The parent checks `device_proof` (constant-time) and closes on a mismatch.

```text
transcript(role) = "brahma-attach-v1|" + role + "|" + device_id + "|"
                   + device_nonce + parent_nonce + u32le(parent_node_id)
parent_proof = HMAC-SHA256(device_key, transcript("parent"))
device_proof = HMAC-SHA256(device_key, transcript("device"))
```

`role`, `device_id` and the literal strings are UTF-8 bytes. The nonces are raw bytes. Each side
proves it holds the key without revealing it. Each proof covers both nonces, so neither can be
replayed.

## Session

Both sides derive two session keys, one per direction:

```text
okm = HKDF-SHA256(ikm = device_key, salt = device_nonce + parent_nonce,
                  info = "brahma-attach-v1|session", length = 64)
k_d2p = okm[0:32]     device -> parent
k_p2d = okm[32:64]    parent -> device
```

Each direction keeps its own counter. It starts at 1 for its first sealed frame and rises by
exactly 1. A sealed frame is:

```text
head  = u64le(seq)
nonce = direction tag (4 bytes: "d2p\0" or "p2d\0") + head      (12 bytes)
body  = AES-256-GCM-Seal(key = k_dir, nonce, plaintext = Frame protobuf, aad = head)
frame = head + body                                             (body ends with the 16-byte tag)
```

The receiver accepts a frame only if its `seq` is exactly one more than the last one it accepted
in that direction and the tag verifies. Otherwise it closes. So frames cannot be forged,
replayed, reordered or dropped unnoticed, and rows are encrypted on the Wi-Fi. A key is never
used for more than 2^32 frames. A session that gets close to that reconnects.

## Session flow

1. The device sends `Capabilities` as its first sealed frame. It says:
   * how many bytes of weights it will hold (`memory_budget_bytes`, sized from what the OS
     allows the app, not from the model name);
   * threads;
   * `encodings` (all four in v1);
   * model, charging and thermal state;
   * `max_inflight`.

   It sends `Capabilities` again when its budget, charging or thermal state changes.
2. The parent picks experts for the device and sends `Assign`. Then it sends each expert's
   weights as `WeightChunk` frames in order: `offset` increasing from 0, at most 1 MiB of `data`
   each, and `last = true` on the final one. The assigned experts are those whose payload sizes
   add up to at most the budget.
3. The device checks each expert. The total size must equal `size`, which must equal
   `2 × 3 × hidden × ffn`. The SHA-256 of the payload must equal `sha256`. The device answers
   `Loaded{ok = true}`, or `Loaded{ok = false, error}` and discards the expert. The parent routes
   calls for an expert to the device only after `Loaded{ok = true}`.
4. The parent sends `Call{call_id, items}`. The device answers `Result{call_id, items,
   compute_ms}` with one `ItemResult` per item, in request order.
   * A device may answer calls out of order, and must answer every call it accepted.
   * For an expert it does not hold, it answers `NOT_HOSTED`.
   * When it is busy beyond `max_inflight`, it answers `OVERLOADED`.
   * A device never forwards rows anywhere.
5. `Release` drops experts. The parent may send a new `Assign` at any time.
6. Each side sends `Heartbeat` after 2 s with nothing else to send. Each side closes after
   hearing nothing for 10 s. `Goodbye` comes before a clean close (the iPad app leaving the
   screen, the parent stopping).

## What the parent does

This is how the parent, the devices hub in brahma-expertd (`native/dataplane/src/devices/hub.rs`),
behaves. A port can rely on it.

### Limits and timeouts

| Limit | Value |
|---|---|
| `Hello` to the first `Capabilities` | at most 5 s |
| Message size before the proof | over 64 KiB closes the connection |
| Handshakes at once | at most 16 |
| Sessions at once | at most 64 |
| Calls unanswered on one device | never more than `max_inflight` |
| Largest batch sent to a device | 8 MiB less 64 KiB; a larger batch the parent computes itself |
| Per-device call timeout | `clamp(4 × EWMA of its reply time, 25 ms, 1.5 s)`, starting at 500 ms |
| Call unanswered before the session closes | 10 s |
| Revocation check of `devices.json` | every 2 s |

A new connection for a device id replaces the old one.

### Assignment

The parent offers its active SwiGLU experts that no other connected device holds. It offers them
in layer order (`L0.E0`, `L0.E1`, …, `L1.E0`, …) until their payloads fill the budget. Layer order
keeps a device's share in as few layers as possible, because each layer that needs the device
costs a token one Wi-Fi round trip.

Each expert gets its own `Assign`, followed by its chunks, so the parent holds one payload at a
time. Before sending, the parent checks the weights against the signed release, as it checks its
own copy. It unpacks an expert stored in 4 or 8 bits to FP16 first, so the budget counts the
unpacked size. It cannot offer ReLU² experts or those of a model that clamps its SwiGLU; `status`
gives the reasons and counts under `unusable`, and the Settings page shows them.

The parent sends `Release` when it stops hosting an expert. It also sends `Release` when a smaller
budget no longer fits, starting from the end of layer order. An expert refused with
`Loaded{ok = false}`, or answered `NOT_HOSTED` after loading, is not offered to that session again.

### Calls

A batch sends one `Call` to each device that holds some of its experts, while the parent computes
the rest. A late answer still updates the EWMA. On a timeout, a closed connection or any status
but `OK`, the parent computes that item itself.

### Closing

The parent closes the session on a `Result` that:

* answers a call that is not pending;
* has the wrong number of items;
* is out of order;
* has an `OK` output whose encoding, shape or size differs from the request.

It also closes when a call stays unanswered for 10 s.

### Revocation

The parent sends a sealed `Error{"revoked"}` to a revoked device and closes. The reference device
stops on that error. After any other close it reconnects with backoff.

### Stats

The Control op `status` of brahma-expertd carries the hub's stats under `devices`, listing each
device with:

* connected, experts, calls, ok, fallbacks, timeouts, late answers;
* p50 and EWMA reply time;
* the current timeout.

Node telemetry carries `devices` as counts only, without names or ids.

## Raw weights (`brahma-expert-raw-v1`)

One expert's payload is three FP16 little-endian matrices, row-major, back to back:
`gate [F, H]`, then `up [F, H]`, then `down [H, F]`. `size = 6 × H × F`.

## The expert kernel

For rows `x [n, H]` (decoded to FP32):

```text
g = x · gateᵀ          [n, F]
u = x · upᵀ            [n, F]
h = silu(g) * u        silu(v) = v / (1 + e^(-v))
y = h · downᵀ          [n, H]
```

Weights are widened from FP16 to FP32, and every product is accumulated in FP32. There are no
biases and no routing weight. The token node applies the router gate, the shared expert and the
norms. The answer `y` is encoded in the request's encoding with the request's shape.

## Wire encodings

The encodings are the same as the mesh's (`brahma/quant.py`). All values are little-endian. A
tensor of `numel` values is flattened. INT8 and INT4 split it into groups of 64 and pad the last
group with zeros.

| Encoding | Layout | Scale and value |
|---|---|---|
| FP32 | 4 bytes per value | |
| FP16 | IEEE binary16, round to nearest even | |
| INT8 | All group scales first, then one signed byte per value (padding included) | `scale = f16(max(absmax / 127, 1e-8))`; `q = clip(rint(x / f32(scale)), -127, 127)` |
| INT4 | All group scales first, then two values per byte, low nibble first | `scale = f16(max(absmax / 7, 1e-8))`; `q = clip(rint(x / f32(scale)), -8, 7) + 8` |

* `rint` rounds half to even. The division is in FP32.
* A group whose FP16 scale is 0 (every `|x|` below about 4e-7) has `q = 0` for every value
  (nibble 8 in INT4).
* Decoding: `x = q × f32(scale)` (INT4: `q = nibble − 8`), truncated to `numel` values.

## Conformance

A port passes when, against the fixtures:

| Check | Fixture | Pass condition |
|---|---|---|
| Encoders and decoders | `encodings.json` | Every encoder produces the fixture bytes exactly, and every decoder the fixture FP32 values exactly |
| FP32 kernel | `kernel.json` | Matches `reference_f32` within `atol 1e-5, rtol 1e-4` |
| Encoded responses | | See below |
| Crypto | `crypto.json` | The key, proofs, session keys and every sealed frame match byte for byte, and the link parses to the fixture's fields |
| Frames | `frames.json` | Every message decodes to the listed fields and re-encodes to the same bytes |
| Live parent | | It completes a handshake and serves calls against a running Python parent (`tests/test_devices.py` shows how; `tests/test_devices_browser.py` does it for the browser port) |

For encoded responses, each encoding is compared with the reference passed through the same
encoding (encoded, then decoded, as `brahma/verify.py` compares). Decoding the port's own response
must be within these decoded relative L2 bounds:

| Encoding | Bound |
|---|---|
| FP32 and FP16 | `5e-3` |
| INT8 | `1.2e-2` |
| INT4 | `0.05` |

FP16 responses must also be within `2e-3 · max|ref| + 1e-3`.

LAN hosts are not spot-checked at run time, so these tests are the only check on a port.

## Browsers

`brahma/devices/browser/` is the port for a browser tab. Plain ES modules, no dependencies, no build
step:

* `attach.js`: frames, the link, the wire encodings, the expert kernel and the crypto;
* `client.js`: the device, with the same behaviour as `brahma/devices/client.py`;
* `worker.js`: runs the device in a dedicated worker, so computing an expert never blocks the page;
* `host.html`, `host.js`, `host.css`: the page.

The parent's attach port answers `GET /brahma/host` with the page and `GET /brahma/host/<file>` with
the files above. Every other path is 404, and so is a request whose `Host` header is not a plain
`host[:port]`. The page's CSP allows only its own scripts, styles and worker, nothing inline, and a
WebSocket back to the same host and port. `brahma device pair` prints
`http://<host>:<port>/brahma/host#link=<the pairing link, URL-encoded>`.

The pairing link rides in the URL fragment, which a browser never sends to any server, and the page
removes it from the address bar once read. It is kept in `localStorage` only while the owner ticks
"Remember this device"; unticking it or "Forget this device" deletes it.

A page served over `http` on a LAN address is not a secure context and has no `crypto.subtle`, so
SHA-256, HMAC, HKDF and AES-256-GCM are written in plain JS. In a secure context (https, localhost)
the page uses `crypto.subtle` for AES-GCM and the payload hash. Both paths match `crypto.json` byte
for byte. The page shows which one it uses.

`uint64` fields (call ids, offsets, sizes, times) decode as `BigInt`, so a call id above 2^53 comes
back in its `Result` exactly.

In `Hello` and `Capabilities` the tab sends `platform = "browser"`, the node's own version as
`app_version`, `cores = navigator.hardwareConcurrency` and `max_inflight = 1`. The memory menu sets
what the tab may use (300 MB on iPhone and iPad, 500 MB on Android and 1 GB elsewhere by default);
the budget sent is half of it, because weights are widened to FP32 once loaded. An expert the tab
cannot allocate is answered `Loaded(ok = false, error = "out of memory")`.

The tab serves only while it is visible. When it is hidden or closed it sends `Goodbye` and closes,
and it reconnects when shown again. It asks for a screen wake lock where the browser allows one
(secure contexts only); otherwise it tells the owner to keep the screen on.

A node with an HTTPS name (node-https.md) also serves the page at
`https://<label>.<domain>:<devices port + 1>/brahma/host`, where it is a secure context: AES-GCM
goes through `crypto.subtle`, the wake lock works, and the worker connects with `wss://` to its own
origin. The plain page asks `GET /brahma/host/info` for that address, checks that this device can
reach it (`/brahma/host/ping`), and then shows a link to it, or a message explaining what blocked
it. Native apps keep `ws://` on the plain port.

`tests/js/attach_conformance.mjs` runs the conformance list above, with both crypto paths, in Node
or Deno. `tests/test_devices_browser.py` runs it in Node 22+ (Deno when Node is older), attaches the
JS client to a real Python parent and serves calls in all four encodings with both crypto paths,
checks wrong keys, unknown devices, revocation and Goodbye, and checks the page the hub serves and
its headers.

## Device rules

* Never log, store or send activations anywhere but back to the parent in a `Result`.
* Keep weights in memory or app-private storage. Drop them on `Release` or when unpaired.
* Serve only while allowed. On iPhone and iPad, that is while the app is on screen and charging.
  On Android, it is while the foreground service runs. Send `Goodbye` and close before stopping.
* Back off at serious thermal state: lower `max_inflight`, or send `Goodbye`.
