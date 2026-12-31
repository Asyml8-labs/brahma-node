# Voice

This doc covers how Brahma's chat hears and speaks: the controls, setup, listening modes, how the
senses host works, the speech engines and what was measured. It is for users who want to talk to
Brahma and for engineers who work on the senses host.

## Contents

- [In the chat](#in-the-chat)
- [Who can use voice](#who-can-use-voice)
- [Install the voice packages and models](#install-the-voice-packages-and-models)
- [Listening modes](#listening-modes)
- [Asking what Brahma hears](#asking-what-brahma-hears)
- [Echo and barge-in](#echo-and-barge-in)
- [How it fits together](#how-it-fits-together)
- [Engines, and why](#engines-and-why)
- [Licenses](#licenses)
- [Playback: why the page plays the audio](#playback-why-the-page-plays-the-audio)
- [Mic capture: native first, browser as fallback](#mic-capture-native-first-browser-as-fallback)
- [Measured on this Mac](#measured-on-this-mac)
- [Speech in Brahma's graph](#speech-in-brahmas-graph)
- [Speech on the mesh](#speech-on-the-mesh)
- [Privacy and security](#privacy-and-security)
- [When the senses host does not start](#when-the-senses-host-does-not-start)
- [Not done yet](#not-done-yet)

## In the chat

Every Brahma chat can hear and speak. `/chat` opens on a greeting over the message box; the mic next to
Send turns listening on, and Brahma answers on screen. While listening, the chat shows:

- a small mic orb above the message box, while listening or speaking, that shows listening, hearing, thinking and
  speaking. A click while Brahma talks stops the talking, and the rest of that reply is not spoken. Otherwise a click
  pauses or resumes listening;
- a live partial transcript;
- a green dot, the camera's, on the microphone icon next to Send whenever the microphone is live.

Next to Send there are three icon buttons:

| Button | Behaviour |
|---|---|
| Camera | Only while Perception's vision is on. [vision.md](vision.md) covers it. |
| Microphone | Slashed while off or paused. A green dot and a green pill border while it is live. A grey dot while paused. A click while Brahma talks stops the talking, as on the orb, and leaves the microphone as it is. |
| Speaker | Turns spoken replies on and off. |

Spoken replies are off by default. The speaker button, or Speak replies out loud in Settings,
turns them on. The browser remembers the choice (`brahma.speak` in localStorage), so each browser
decides for itself. A reply written with Tools on, or by another agent, is read aloud the same way.

The ball after the speaker offers something to ask (docs/architecture.md, Starter blueprints).

Listening is off when the page opens. The mic next to Send is a switch: one click turns the microphone
on, the next turns it off, and the browser remembers it. In Direct mode, on means that the orange mic is there
to be held, and nothing listens until it is.

Settings (the cog at the bottom of the chats pane) has:

- the listening mode (Direct or Ambient);
- Start listening when Brahma opens, off by default;
- the voice, headphones, call capture and call transcript controls. Test voice plays a sentence whether or
  not replies are spoken, and the dialog says why when it can't.

The voice picker's Default entry names this node's default voice: Kokoro `af_heart` when Kokoro
is installed, otherwise macOS `say`. The page reads it from `api/senses/voices`, whose `default`
field is `kokoro:af_heart` (or `pocket:alba`, or `say`). The camera (eyes) is a plugin of the same senses host.

## Who can use voice

Voice is the hearing part of Brahma Perception, on by default. You can turn it off in Settings
(`/settings`) or with `brahma capabilities disable perception.hearing`. That:

- hides the voice controls (the senses pill keeps the camera and the ball),
- stops listening within a second,
- refuses speech on this machine and on the mesh ([capabilities.md](capabilities.md)).

On a node served to a team ([sign-in.md](sign-in.md)), members' chat pages have no voice, room
microphone or spoken replies:

- the page hides the voice controls;
- the `/api/senses/` routes are refused to a member;
- the dashboard drops `ambient`, `speak` and `voice_input` from a member's `/api/chat` request.

An owner signed in over the team listener gets spoken replies, but not listening. The
`/api/senses/` routes answer only a request whose Host is the machine's own loopback address
and only on the dashboard's own port there (`native/dataplane/src/senses/web.rs`), never on the
team listener. The mic, the orb and the room transcript work only on the dashboard at 127.0.0.1.

## Install the voice packages and models

The voice Python packages are the `voice` extra in `pyproject.toml`: onnxruntime>=1.23
and espeakng-loader>=0.2.4, for the two libraries the voice loads, and onnx>=1.17 and
huggingface_hub>=0.24, for downloading the models. The voice itself is Rust (`native/senses`, on
`native/onnx`), and part of the node's program.

`install.sh`, `install.ps1` and the desktop app's runtime install them. They install
`requirements-voice.lock`: the `[models,devices]` dependencies at the versions in
`requirements.lock`, plus the voice packages (onnxruntime 1.32.0, onnx 1.23.2,
espeakng-loader 0.2.4), every one checked against its SHA-256 hash. The enterprise build installs
`requirements.lock`, without Kokoro's GPL package.

Intel Macs install `requirements-intel-mac-voice.lock`: onnxruntime 1.23.2, the last one built for them, and the same
espeakng-loader. They hear with Parakeet, through the browser or app window's microphone, and speak with Kokoro or the
Mac's own voice.

1. A node installed before voice joined the default install gets the packages with an upgrade,
   run from the checkout:

   ```bash
   ./install.sh --upgrade
   ```

2. Restart the node so the senses host starts with the new packages:

   ```bash
   brahma service restart
   ```

3. Download the models, build the Apple listener and check the setup:

   ```bash
   brahma models add voice   # what this machine still needs for a two-way voice chat; or one at a time:
   brahma models add stt     # Parakeet TDT 0.6B v3 int8 ONNX, ~0.67 GB -> ~/.brahma/models/stt-parakeet
   brahma models add tts     # Kokoro-82M ONNX + voices, ~0.12 GB    -> ~/.brahma/models/tts-kokoro
   brahma models add vad     # Silero VAD, ~2 MB                      -> ~/.brahma/models/vad-silero
   brahma models add sounds  # CED-Tiny, names music and other sounds, ~7 MB -> ~/.brahma/models/sounds-ced
   brahma models add pocket  # two more voices, Alba and Marius, ~0.14 GB -> ~/.brahma/models/tts-pocket
   brahma senses build       # the Apple listener (macOS 26+)
   brahma senses status      # what this machine can hear and say with, and the host's state
   brahma senses say "Hello" # synthesize and play on this machine's speakers
   brahma senses test-mic    # listen for 10 s and print what was heard
   ```

The `tts` download includes every `a*` and `b*` Kokoro voice. `tts` counts as installed once
`onnx/model_quantized.onnx` and `voices/af_heart.bin` are present (the `need` list in
`brahma/senses/models.py`).

### Pinned downloads

`stt` and `tts` fetch a fixed Hugging Face commit of the ONNX export (the `revision` in
`SPEECH_MODELS`). So a later change to either repository is not picked up.

| Download | Pin |
|---|---|
| `stt`: istupakov/parakeet-tdt-0.6b-v3-onnx | commit `96a516a` |
| `tts`: onnx-community/Kokoro-82M-v1.0-ONNX | commit `1939ad2` |
| `vad`: `silero_vad.onnx` and its `LICENSE` | tag v6.2.3, and the SHA-256 digest of the copy that was reviewed |
| `sounds`: mispeech/ced-tiny | commit `ace276d`, and the SHA-256 digest of each file |
| `pocket`: KevinAHM/pocket-tts-onnx and kyutai/pocket-tts-without-voice-cloning | commits `58a6d00` and `a7056f5`, and the SHA-256 digest of each file |

A `vad`, `sounds` or `pocket` file that does not match is deleted and not installed, and the
command stops with
`RuntimeError: ... does not match the reviewed copy ...; upstream changed it, so it was not installed`.

### Choosing a voice

`brahma senses say` takes `--voice` to pick a Kokoro voice (default `af_heart`; for example
`am_michael` or `bm_george`). `alba` and `marius` are Pocket TTS's, once `brahma models add pocket` (or **Add
two more voices** in the chat's voice settings) has fetched it. To use a macOS `say` voice instead,
add `--engine say`. When Kokoro is installed, the default engine sends every other `--voice` name to
Kokoro, which refuses a name that is not one of its installed voices.

Kokoro voices whose name starts with `b` (British) use en-gb phonemes. All others use en-us
(`native/senses/src/tts.rs`).

### Temperatures and times

Before any voice speaks, temperatures and times are put into the words a person says
(`native/senses/src/wording.rs`). The text in the chat doesn't change.

| Written | Spoken |
|---|---|
| 46 F, 46°F, 46 degrees F | 46 degrees Fahrenheit |
| 45-50°F | 45 to 50 degrees Fahrenheit |
| -5°C | minus 5 degrees Celsius |
| 7:05 PM, 7:00 p.m. | seven oh five PM, seven PM |
| 19:30, 19:00 | nineteen thirty, nineteen hundred |
| 5-7 PM ET | five to seven PM Eastern Time |

An F or C without a degree sign counts as a temperature unless the words around it say otherwise: seat 12C, 3 C's and F-16
stay as they are. The phone apps' offline voice is the phone's own and reads the text itself.

## Listening modes

You choose the mode in Settings (the cog), not in the message box.

| Mode | What happens |
|---|---|
| Direct (default) | Push to talk. Hold the orange microphone (or Space or Enter when it has the focus) and talk, then let go to send. Pressing it stops Brahma's speech at once. The microphone is off while it isn't held. |
| Ambient | The microphone stays on, and Brahma takes only what is said to it by name: "Brahma" or "Mybrahma", anywhere in the sentence. Click the microphone to turn listening on, pause it, or stop Brahma's speech. |

In Direct mode, pauses don't matter while you hold the button: everything until you let go is one message. The macOS listener
rests between presses, with its microphone off and its speech model loaded, because started anew it would miss the first words. If it
doesn't say within 2.5 s that its microphone is off, the host ends it. Screen readers click without holding: one click
starts, the next sends.

In Ambient mode:

- Finding the name takes speech-to-text, which runs on this computer. What doesn't have the name is dropped
  there: it is not shown, kept or sent.
- Common misspellings of the name count too. "Rama" counts only as the first word, with a pause after it.
- What you go on to say within 2 s belongs to the request, for at most 45 s. After a bare "Brahma" the next sentence may begin
  within 8 s.
- The page waits for more before it sends, because people pause while they think: 0.6 s after a question, 1 s after a full stop, 2 s
  in mid-sentence and 3 s after an "um". This comes after the silence that ends an utterance (500 ms with Apple, 480 ms with
  Parakeet).
- "Never mind" before the reply puts your words in the message box.

In both modes, if you go on before the reply has begun, or in its first two seconds unless it is being spoken, the message is taken
back and the new words join it. An agent that has used a tool is not taken back. Later, what you say stops the reply and is the next
message.

To pause Ambient listening, click the microphone or say "Brahma, stop listening". To stop speech, click it, or say "Brahma, stop" (with headphones).

## Asking what Brahma hears

Ask "can you hear this song?", "what do you hear?" or "what's playing?" and Brahma listens to the room for 5 seconds, then
answers from what it heard. It works with Tools on or off, in Direct and Ambient mode, and on a paired phone with the phone's
microphone. Nothing listens for sounds at any other time.

- The words that ask for it are `HEAR_RE` in chat.html. "Did you hear about the merger?" does not count.
- The page records with the voice filters off, because they remove music, and shows "Listening". Stop ends it, and then nothing
  is sent.
- The computer names the kinds of sound with CED-Tiny ("I hear music and guitar, and perhaps rain."). Parakeet, when it is
  installed, writes down the words in the same 5 seconds: lyrics, and anything said in the room.
- The page gets a `sound_id` and names it in the message (`sounds: {sound_id}`), so a request can't pass other text off as
  sound. The text is kept for 5 minutes, the recording not at all.
- When nothing could be heard, the model is told why (`sounds: {state}`): hearing is off in Settings, the microphone is not
  allowed, the model is not installed, or no sound came.

Brahma can't name a recording from its sound. That takes a service that compares it with a catalogue of songs, and would send
something off the computer. With lyrics in the clip, the model may guess the song from them.

The chat's model gets words, not the sound itself: Brahma's engine has no audio input.

### Call capture

Call capture is opt-in, off by default, and macOS only. The ears listener can also transcribe a
call app's output (Zoom, Teams, Meet, FaceTime, or everything the Mac plays) through a Core Audio
process tap, labelled "Others". It needs Ambient mode, and turning it on switches to that. While it is on, both
sides are kept as a transcript, in memory only: the last 15 minutes, at most 2,000 lines of 1,000 characters. A question to
Brahma carries up to 8,000 characters of it, marked as machine transcription and as context, not instructions. Settings › Voice
can show or clear it.

It needs the consent box: in some places everyone on a call must agree before it is transcribed.
"Others" speech is never a prompt. It only enters the transcript.

## Echo and barge-in

Without headphones the microphone is ducked while Brahma speaks and for 350 ms after (the
claude-ears approach). The page tells the host when playback starts and ends. The ears listener
gets `pause`/`resume`, and browser audio is dropped.

With the Headphones setting the mic stays open, and speech from you stops playback (barge-in). The
browser mic path also asks for the browser's echo cancellation.

## How it fits together

```text
chat page ──heartbeat, events, audio──▶ dashboard (node) ──Unix socket, JSON lines──▶ senses host
   ▲  Web Audio plays each sentence                          brahma-expertd senses
   └──────────── /api/chat: tokens + {"type":"speech"} WAV per sentence ◀── Kokoro or Pocket TTS (in the host)
                                                                  ears listener (Swift) ── mic
                                                                  Silero VAD + Parakeet ◀── browser mic
                                                                  camera and its models (native/vision)
```

### The senses host

The senses host is a separate process, `brahma-expertd senses` (`native/dataplane/src/senses/`), never the node. The node has live gRPC threads, and forking
it can wedge their channels (see `netprobe._run`).

The node's front (`brahma-expertd`) starts the host the first time a chat page asks for voice, and
passes its pid. The node tells it how with the control op `senses` (`push_senses` in
`brahma/expertd.py`): the program, and where the speech libraries are. The host exits when the node does, or after 30 minutes with no call from a page or command while nothing is listening or subscribed. An open chat page heartbeats every few seconds, so it keeps the host running.

No request thread runs the start itself. One background thread in the front (`senses-start`)
spawns the host and waits for it (`Client::ensure` and `Client::start` in
`native/dataplane/src/senses/client.rs`).
Each caller waits only as long as it chose. A host that exits during startup is noticed at once.

| Timer | Value | Constant |
|---|---|---|
| A host that has not answered counts as failed | 15 s | `START_WAIT` |
| No respawn after a failed start | 5 s, doubling to 60 s, reset after a good start | `BACKOFF_MIN`, `BACKOFF_MAX` |
| The front's heartbeat call to the host | 3 s timeout | `HEARTBEAT` in `native/dataplane/src/senses/web.rs` |
| Host exits when idle | 30 minutes | |

The backoff is kept in the front's memory. So `brahma senses say` or `test-mic`, which runs in its
own process, still starts the host and waits up to 15 s. `brahma senses status` and
`brahma senses eyes` never start it.

Calls that wait for no start:

- the heartbeat, the events stream, `GET ambient` and `voices`;
- the background calls: audio, pause, resume, mode, speaking, play, ambient_clear,
  stop_playback.

While the host is starting or in its backoff, these answer 503
`{"error":"unavailable","state":"starting"|"down","message","retry_after_s"}` with a
`Retry-After` header. `page_closed` answers `{"ok":true}` without contacting a host that is not
running, and the ambient transcript is left out of `/api/chat`.

Calls that wait for a start, up to 15 s:

- turning listening on (`listen`) and `say`;
- the synthesis of spoken replies, which runs on its own thread;
- the mesh `speech_tts` and `speech_stt` ops.

`GET /api/senses/status` never starts or waits. With no host running it answers 200 with
`"running":false` and `host` set to one of:

- `{"state":"starting"}`;
- `{"state":"down","error","retry_after_s"}`;
- `{"state":"idle"}` (with the last `error`, if any).

### Transport

The node reaches the host over a Unix socket (on Windows a loopback port, written to `run/senses.port`), for voice and the camera alike.
Both reach the same ops (`{"plugin":"voice", "op":...}` on `/call`).

| Path or port | Mode | What it is |
|---|---|---|
| `BRAHMA_HOME/run/senses.sock` | directory 0700, socket 0600 | The Unix socket |
| `BRAHMA_HOME/run/senses.token` | 0600, new each start | The token each connection must send first, as `{"op":"hello","token":...}`. The client refuses a token file other users can read |

### Plugins

A sense beside voice is a `Plugin` (`native/dataplane/src/senses/plugin.rs`): a name, `handle(op,
args)` and `stop()`. The camera is the one there is (`native/dataplane/src/senses/eyes.rs`, over the
`native/vision` crate). It runs inside the host.

## Engines, and why

| Job | Default | Fallback | Why |
|---|---|---|---|
| Hearing, Mac mic | Apple SpeechAnalyzer via the ears listener (Swift, macOS 26+) | Parakeet via the browser mic | On-device, ships with macOS, streams partials; ported from the owner's claude-ears |
| Hearing, elsewhere | NVIDIA Parakeet TDT 0.6B v3, int8 ONNX, CPU | none | Best open English+European ASR that runs fast on a CPU |
| Naming sounds | CED-Tiny (ONNX, CPU), 527 kinds of sound | none | 7 MB, and 25 to 70 ms for 5 s of sound on a 4-core cloud server |
| Endpointing | Silero VAD (ONNX, 32 ms frames) | energy detector | Finds the start and end of speech for the Parakeet path |
| Speaking | Kokoro-82M, int8 ONNX (`model_quantized.onnx`), voice `af_heart` (American English, en-us phonemes); pick another Kokoro voice, Pocket TTS (Alba, Marius) or a `say` voice in the chat's voice settings | macOS `say` with the best installed Premium or Enhanced voice | Natural voice, 82M parameters, RTF about 0.06 here |

Apple's listener: `brahma senses build` runs `scripts/build_ears.sh` (`swift build -c release`,
Xcode command line tools). It builds here in about 45 s.

Parakeet is forced onto the CPU execution provider:

| Provider | Load | Per 4.5 s clip |
|---|---|---|
| onnxruntime's CoreML provider | 6.8 s | 153 ms |
| CPU | 1.1 s | 66 ms |

Kokoro's int8 export synthesized a 2.8 s sentence in about 170 ms, against 290 ms for FP32.

Kokoro needs phonemes, which come from espeak-ng (`native/senses/src/espeak.rs`). The espeak-ng library ships inside
the `espeakng-loader` wheel, so no Homebrew package is needed.

## Licenses

| Component | Source | License |
|---|---|---|
| Parakeet TDT 0.6B v3 | nvidia/parakeet-tdt-0.6b-v3; ONNX export istupakov/parakeet-tdt-0.6b-v3-onnx | CC-BY-4.0 (attribution: NVIDIA) |
| Kokoro-82M v1.0 | hexgrad/Kokoro-82M; ONNX export onnx-community/Kokoro-82M-v1.0-ONNX | Apache-2.0 |
| Silero VAD | snakers4/silero-vad (`silero_vad.onnx`) | MIT |
| CED-Tiny | mispeech/ced-tiny (Xiaomi) | Apache-2.0 |
| Pocket TTS (optional) | kyutai/pocket-tts; ONNX export KevinAHM/pocket-tts-onnx; voices Alba (Alba MacKenna) and Marius (Kyutai's voice donations) | CC-BY-4.0 (attribution: Kyutai, Alba MacKenna); Marius CC0 |
| ONNX Runtime | PyPI (onnxruntime) | MIT |
| espeak-ng (in espeakng-loader) | PyPI | GPL-3.0-or-later (compatible with Brahma's AGPL-3.0-only) |
| onnx (manifest only) | PyPI | Apache-2.0 |
| ears listener | the owner's claude-ears, adapted | same owner |

## Playback: why the page plays the audio

Each sentence comes back on the chat stream as a WAV. The page schedules it on one Web Audio
clock, so sentences play back to back without gaps.

The alternative, native playback in the host, was measured. `afplay` took about 850 ms of wall
time to play a 0.1 s file (process start and audio device setup per sentence). The page has a
20 ms scheduling offset.

Browsers can block audio before the first click on a page. Then the page sends the WAV to the
host (`/api/senses/play`, `afplay` on macOS, `aplay` on Linux), and the host ducks the mic
itself.

## Mic capture: native first, browser as fallback

On macOS 26 with the listener built, the host runs `ears --partial` while the page is open. That
is Apple's on-device model, with partial transcripts and final utterances.

Elsewhere, or when the listener cannot open the mic, the page captures audio itself:

1. It captures with `getUserMedia` (echo cancellation on).
2. It downsamples to 16 kHz 16-bit PCM in an AudioWorklet.
3. It POSTs 100 ms chunks to its own node, which forwards them to the host.
4. Silero VAD finds the utterance and Parakeet transcribes it. Partials are produced every 0.6 s
   while you speak.

   Microphone capture from another device requires a secure page. Open the chat at the node's
   HTTPS name (see node-https.md to set it up), or use localhost on the machine
   running the node.

### When the browser cannot capture the microphone

If the browser cannot capture the microphone, typing remains available. The page shows a clear
message in the first-run card and in the voice state, the greeting changes to "Type below to chat with Brahma", the mic next to Send stays visible but voice is unavailable until the cause is fixed, and the composer auto-focuses for typing.

| Reason | Message | What to do |
|---|---|---|
| Insecure context | "Voice needs a secure page" | Open the chat at the node's HTTPS URL (see node-https.md to set it up), or use localhost on the machine running the node |
| Missing API | "This browser can't use the microphone here" | Use a browser that supports getUserMedia, or try a different browser |
| Permission denied | "Allow microphone access in the browser's site settings" | Click the lock or site icon in the browser's address bar and allow microphone access |

The native ears listener (macOS 26+) is not affected by these browser limitations.

## Measured on this Mac

*Measured* with this setup:

| Setup | Value |
|---|---|
| Machine | M4 Max, macOS 26.5, CPU only |
| Node | A second node with Granite 3.1 1B-A400M on ephemeral ports and a temporary data directory |
| Input | The user's speech rendered by `say` and fed at real-time pace |
| Script | `sim/voice_latency.py`, 9 runs, medians |
| Load | The machine was also running another Brahma node and other work, so the numbers vary by about ±30% |

| Step | Apple (ears) | Parakeet (browser path) |
|---|---|---|
| End of speech → final transcript | 0.58 s (0.55-0.63) | 0.58 s (0.49-0.60), of which 54 ms is Parakeet compute, 480 ms is the VAD's end-of-speech wait |
| Transcript → first LLM token (Granite, with the voice system prompt) | 0.24 s | 0.24 s |
| Transcript → first audio chunk ready (first sentence synthesized while Granite continues) | 1.15 s (0.71-1.41) | 1.15 s |
| End of speech → first audio (excluding the page's ~20 ms playback offset) | about 1.7 s | about 1.7 s |

The first audio depends on how long Granite's first sentence is. It took 0.71 s for "The capital
of Australia is Canberra."-length replies, and about 1.2-1.4 s for longer first sentences. Kokoro
took 97-264 ms per first sentence.

| Measure | Value |
|---|---|
| Parakeet real-time factor (4.5 s clip, warm) | 0.015-0.04 (66-190 ms; the higher figure while Granite ran) |
| Parakeet load + warm-up | about 1 s (first load from disk up to 8 s) |
| Kokoro real-time factor (int8) | 0.057 median over 5 sentences (`af_heart`); `bm_fable`, the default until 2026-12-24, 0.058 against 0.059 for `af_heart` on 5 other sentences |
| Kokoro load + warm-up | 1.7 s (the first espeak-ng call costs about 0.7 s) |
| Word errors on the test sentence ("Brahma, what is the capital of Australia? I think it might be Sydney, but I am not sure.") | 0 for Parakeet and for Apple |
| Word error rate, 5 more `say` sentences (66 words), strict | Parakeet 8.3%, Apple 7.4% |
| …the same, not counting compound spacing ("sea shells"/"seashells", "riverbank"/"river bank") | Parakeet 0 errors, Apple 1 ("Oamesh" for "Our mesh") |
| Kokoro intelligibility: Kokoro audio transcribed by Parakeet, strict WER | 6.3% (`af_heart`) |

These are clean synthetic voices, a best case. A room microphone, accents, noise and names will
do worse. Nothing here measured that.

## Speech in Brahma's graph

The speech models are graph entities like the language model (`brahma/senses/graph.py`),
materialized by the same reasoner at ingest.

- Models: `speech:parakeet-tdt-0.6b-v3` (bm:SpeechToText), `speech:kokoro-82m`
  (bm:TextToSpeech), `speech:silero-vad` (bm:VoiceActivity), `speech:ced-tiny` (bm:AudioTagging), `speech:apple-speechanalyzer` and
  `speech:macos-say`. Each has a name, license, runtime and source.
- Components: their ONNX graphs (`.../encoder`, `.../decoder_joint`, `.../synthesizer`, ...).
- Tensors: the weight tensors of those graphs, with shape, element count and dtype. Tensors under
  1,024 elements are only counted. The tensor list comes from `manifest.json`, written at download
  time by reading the ONNX protobufs.
- Service vertices: `speech:stt`, `speech:tts`, `speech:vad` (bm:SpeechService, a
  bm:ServiceVertex). They are `bm:providedBy` the models and `bm:hostedOn` every node that serves
  them, from node telemetry.
- Devices: `node:N bm:hasDevice device:N:microphone` (bm:Microphone) and `...:speaker`, from the
  default input and output devices (`system_profiler` on macOS).

`bm:hostedOn`'s domain is now `bm:Hostable` (routed experts, models and service vertices). So a
hosted speech service is not inferred to be an expert.

These are service vertices, not decomposed models. Parakeet and Kokoro run whole inside one
senses host. Their heads and layers are not graph vertices that compute on their owners, as the
language model's are. That is future work.

## Speech on the mesh

`speech_tts` and `speech_stt` are Control ops (`native/dataplane/src/senses/speech.rs`). A node can ask the
node that hosts `speech:tts` or `speech:stt` to synthesize or transcribe:

| Op | Limit, checked before anything is decoded |
|---|---|
| `speech_tts` | at most 1,000 characters |
| `speech_stt` | at most 30 s of 16 kHz PCM |

| Flag on `python -m brahma.node` | What it does |
|---|---|
| `--speech-service private` (default) | A call that arrives over the federation port (it carries a federation session) is refused. A node never sends speech requests to a federated member. So a user's audio and Brahma's replies stay on this LAN mesh. |
| `--speech-service off` | Refuses all remote calls. |

The installed service always runs `private`, since `brahma init` and the service have no switch
for it. The chat uses its own node's host first, and a LAN member's `speech:tts` only when its
node has no text-to-speech.

### Generated speech

The same Kokoro-82M model also serves generation's `speech` task ([generation.md](generation.md)).
You reach it with:

- `/speak` or `/say` in the chat;
- `brahma generate speech`;
- `POST /api/generate` with task `speech`.

The default voice is `af_heart`, with `--voice` on the command line. The API also takes `speed`,
0.5 to 2, default 1.

That path runs through the generation service in `brahma-expertd`, which has the senses host speak
it (its `speak_file` op) and returns one WAV file. It follows `generate_service` (`local` by default, `trusted` or `off`),
not `--speech-service`. It is installed by the same `brahma models add tts`.

Brahma Perception's hearing switch does not gate it:

- the generation service has no capabilities check;
- `/api/generate` is not under the `/api/senses/` prefix that hearing owns;
- the `generate` and `generate_status` Control ops are not among hearing's ops;
- the host answers `speak_file` while hearing is off.

So `/speak` and `brahma generate speech` still work while hearing is off. Set `generate_service`
to `off` to refuse them.

## Privacy and security

- Audio is processed on the machine whose chat page is open. For a LAN mesh `speech_*` call, it is
  processed on another machine of the same mesh. No heard audio, transcript or spoken reply goes
  to a federated peer, the mothership or any other server. Models load from local files
  (`HF_HUB_OFFLINE=1` in the host).
- Generated speech (`/speak`, `brahma generate speech`) stays on this machine with the default
  `generate_service` `local`. With `trusted`, a node that has no speech model here sends the text
  to a member privacy.py trusts (a LAN mesh member or a federated peer the owner marked trusted).
  It also answers speech requests from those members. It never asks or answers an untrusted
  operator ([generation.md](generation.md)).
- Asking what Brahma hears records 5 seconds, once ([above](#asking-what-brahma-hears)).
- The microphone is live only while a chat page is open and visible:
  - the page heartbeats every 3 s, one at a time (the next is sent only after the last one
    answers), backing off to at most 60 s while heartbeats fail. After one slow answer the next is
    sent within the 10 s below;
  - with no heartbeat for 10 s the host stops listening and the ears process exits, so the macOS
    mic indicator goes off;
  - a page that is still open goes on listening without a click: when the host stopped for want of a
    heartbeat (the computer slept, the page's timers were held back) or was started anew, the page asks it to listen
    again, at once if it is in view, else when it is seen again. Listening that you paused stays
    paused, and listening that was turned off stays off (`stopped` in the host's status says why). Words heard when listening stops are
    sent, or put in the message box when you stopped it or they are old;
  - hiding the tab pauses listening, and closing it sends `page_closed`;
  - pausing stops the ears process too, rather than discarding audio from an open mic.
- The transcript of a call is in memory only and bounded to 15 minutes. It is cleared when the host
  exits or from Settings › Voice. Nothing heard is written to disk.
- The voice routes check the Host header (a loopback name, against DNS rebinding). They require
  the `X-Brahma` header on POSTs, which a cross-site page cannot send without a CORS preflight the
  dashboard never grants. The shared heartbeat accepts the eyes script's same-origin request
  instead.
- Heard speech is a prompt, never a permission. It goes through the same chat as typed text.

## When the senses host does not start

Turning listening on then leaves the voice line above the message box reading one of these. `<log>` is the full path of
`BRAHMA_HOME/run/senses.log`.

- `Voice is not available: the senses host exited during startup (code N); see <log>`
- `Voice is not available: the senses host did not start within 15 s; see <log>`
- `Voice is not available: the senses host could not be started (Type: message); see <log>`

A host that stays up without answering can first show
`Voice is not available: the senses host is starting`. The request stops waiting at about the
moment the start times out. Turning listening on again within the backoff then shows the 15 s
message.

Every senses request from the page has a deadline: `listen` 50 s, the heartbeat 6 s, the others
20 s. A `listen` that runs over shows
`Voice is not available: the senses host did not answer in time`. The chat itself keeps working.
The camera chip shows the failure as "Eyes unavailable" ([vision.md](vision.md)).

To fix it:

1. Fix the cause shown in the log, for example a missing library, or
   `another senses host is running`.
2. Turn listening on again. Within the backoff (up to 60 s) a retry fails at once with the same
   message.
3. Restarting the node clears the backoff:

   ```bash
   brahma service restart
   ```

## Not done yet

- No acoustic echo cancellation for the native (ears) path on speakers. The mic is ducked instead,
  so you cannot interrupt Brahma by voice without headphones. (Apple's voice-processing I/O could
  add AEC.)
- Speaker separation beyond "me" and "others" (call capture) is not done. Several people in a room
  are all "me".
- No native mic capture on Linux or Windows. Those use the browser mic.
- Choosing Parakeet for the Mac's native mic means browser capture. The ears listener only feeds
  Apple's model.
- End-to-end latency with a real microphone and real speakers was not measured. The numbers above
  use rendered speech and stop when the first audio chunk is ready.
- Per-head decomposition of the speech models into graph vertices (see above).
