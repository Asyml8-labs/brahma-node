# Brahma startup sound: hand-off to the app packages (5, 6, 7) and the node (3)

This folder holds the Brahma startup sound, its generator and a player for each surface. This
README is for whoever wires the sound into the desktop app (package 5), Android (6), iPhone and
iPad (7) and the node (3).

## The sound

The full version, "Brahma Awakens" v3. It opens with a heartbeat
of three deep hummed notes (C#2, G#2, then a long C#3 = 136.1 Hz over sub-bass). Then glass
windchimes resolve on a chord.

## The rule

Play the sound once per app launch, at the moment the node comes up successfully. Never play it:

- on the activation or pairing screen;
- on a failed start;
- on a reconnect or a restart of the node inside the same launch.

Every player below has a once-per-process guard.

| Surface | Package | File | Trigger | Silent when |
|---|---|---|---|---|
| Desktop app (Tauri) | 5 | `brahma_startup_full.ogg`, bundled as a Tauri resource | The node process the app starts prints `chat: http://127.0.0.1:<port>/chat` (brahma/dashboard.py:569), or the first passing health check after it, with the node activated | `BRAHMA_STARTUP_SOUND=0`; later a Settings toggle "Play startup sound" (default on) |
| Android | 6 | `brahma_startup_full.ogg` in `devices/android/app/src/main/res/raw/` | The attach session first reaches `AttachState.SERVING` (ServeService status updates); for phone-only users, the on-device model finishes loading | Ringer on silent or vibrate; Settings toggle |
| iPhone / iPad | 7 | `brahma_startup_full.m4a` in `devices/apple/App/Brahma/` (XcodeGen picks it up as a resource) | `AppModel`'s statusUpdates loop first sees `DeviceRunner` report `.serving`; for phone-only users, the on-device model finishes loading | Ring/silent switch on silent (`.ambient` session); Settings toggle |
| Node from the terminal | 3 | `brahma_startup.wav` (short version, 16-bit) in `brahma/assets/` | Right after brahma/dashboard.py prints the chat address | `BRAHMA_STARTUP_SOUND=0`; run as the desktop app's sidecar (`BRAHMA_SIDECAR=1`, which the desktop app sets); no TTY (service, login item, CI) |

The desktop app plays the full version. It sets `BRAHMA_SIDECAR=1` on the node it starts, so the
node doesn't also play the short one.

## What's in this folder

| Path | What |
|---|---|
| `brahma_startup_full.wav`, `brahma_startup_short.wav` | Masters, 48 kHz / 24-bit stereo, 6.2 s and 3.6 s, −16 LUFS, peak −1.4 dBFS |
| `*.ogg`, `*.m4a`, `*.mp3` | Exports for Android/desktop/web, Apple, and everything else |
| `brahma_chime.py` | Generator. `python3 brahma_chime.py <outdir>` with numpy, scipy and pyloudnorm rebuilds the masters |
| `integration/desktop-tauri/startup_sound.rs` | Tauri 2 player (rodio 0.20, vorbis feature). Compiled and decoded the OGG; guard tested |
| `integration/android/StartupSound.kt` | Android player, package `ai.brahma.device`. Built into the app as `devices/android/app/src/main/kotlin/ai/brahma/device/StartupSound.kt`; played on a Galaxy S26 when the phone's node first answered |
| `integration/apple/StartupSound.swift` | iOS player, `@MainActor` for Swift 6 strict concurrency. Not compiled yet |
| `brahma/startup_sound.py` + `brahma/assets/brahma_startup.wav` (moved into the node) | Node player for macOS (afplay), Linux (pw-play, paplay, aplay) and Windows (winsound), called right after the dashboard prints the chat address. Tests: `tests/test_startup_sound.py` |

## Acceptance tests to add

- Desktop (5):
  - the sound plays once when the node comes up after launch;
  - not on the activation screen;
  - not when the node is restarted by the app;
  - not with `BRAHMA_STARTUP_SOUND=0`;
  - the node doesn't play its own short version alongside.
- Android (6):
  - plays once when the attach session first reaches SERVING;
  - silent with the ringer on silent or vibrate;
  - not again on reconnect.
- iPhone/iPad (7):
  - plays once on the first `.serving`;
  - silent with the silent switch on;
  - doesn't stop the user's music.
- Node (3):
  - plays once after the chat address prints when started from a terminal;
  - silent as a service and as a sidecar.

## Checksums (SHA-256)

The WAV, MP3 and M4A files here carry a C2PA content-credentials record that marks them as
AI-generated. The record was added when they were copied in. The audio data is unchanged. The OGG
files don't carry one.

| File | Whole file | Audio data only (PCM after the 44-byte header) |
|---|---|---|
| brahma_startup_full.wav | `5b210a2c47dd02c69933b904cef88b2cd0a0a59768a7cea35b4160cb1ebe19be` | `1dbe0ce5560b943cf76b2fc0661d6613959444cfc036ec020106bd9e792d8428` |
| brahma_startup_short.wav | `af31ec758900aba39691807b2bea5ccbec19cb91c6a14188e1f27bad0f74bdb2` | `e691dd1eba3b9ab21def140ccf4a87dabfe6aa23d9a2be8c2b44c80a5e3fa95d` |
| brahma_startup_full.mp3 | `57fc18371f9a33270b3e7506c7f9d6c53096b9865a66e0479c1f48e76436c33b` | |

Other files without the record:

| File | SHA-256 |
|---|---|
| Full master, as the generator rebuilds it | `f696751598df6c3a20e8bad39728a0fdbf166f15c562b74c58e3eaec60d015f2` |
| Short master, as the generator rebuilds it | `0451512e5c1980c50ec175fbe672c60b695d415d7760a53338ba5fc2dd1db775` |
| The copy of brahma_startup_full.mp3 at the repo root (the same audio) | `3148ffb7381d8ed311aefe9304b84f3b4cc48989c3385d621744d5be733e7bbf` |

## Spec and brand notes

See the project docs `launch/mybrahma-app-spec.md` (section "Startup sound") and
`brand/brahma-startup-sound.md`.
