# Generation: pictures, video, speech and music

A Brahma node can make pictures from a prompt (and redraw a picture), short video clips, speech
from text, and music. This page covers the models, how to install and use them, the API, the
privacy and memory limits, and measured speeds.

## Contents

- [How generation runs](#how-generation-runs)
- [Models](#models)
- [Backends](#backends)
- [Install](#install)
- [Use it](#use-it)
- [Privacy](#privacy)
- [Limits](#limits)
- [Speed](#speed)
- [What it does not do](#what-it-does-not-do)

## How generation runs

Everything runs on the node's own machine. The prompt, any input picture and what is made never
leave it unless the owner turns that on. The node uses a GPU when the machine has one and the CPU
when it does not. No model needs a GPU.

The models are written in Rust (`native/generate`) on ggml, the library that also runs the chat's
experts (`native/ggml-sys`), so one build covers Metal, CUDA, ROCm, Vulkan and the CPU. Speech is
the voice model on onnxruntime. The service around them is part of `brahma-expertd`
(`native/dataplane/src/generate`).

Generation is a model kind, `generate`, beside the chat's `text` models, with three modalities:
`image`, `video` and `audio` (tasks `speech` and `music`). A text model is a mixture of experts
spread over the mesh. A generation model runs whole on one machine and is never split into experts
or placed on other nodes.

## Models

| task | model | license | backends | download |
|---|---|---|---|---|
| image | FLUX.1 [schnell], 4-bit (Black Forest Labs) | Apache-2.0 | GPU, CPU | 32 GB, quantized once to 9 GB |
| image | Segmind-Vega + VegaRT, 4 steps (Segmind) | Apache-2.0 | GPU, CPU | 3.3 GB |
| video | Wan2.1 T2V 1.3B (Wan team, Alibaba) | Apache-2.0 | GPU, CPU | 27 GB, its text encoder quantized once: 12.5 GB |
| music | ACE-Step 1.5 XL turbo (ACE Studio, StepFun) | MIT | GPU, CPU | 10 GB |
| speech | Kokoro-82M (hexgrad; ONNX export by onnx-community) | Apache-2.0 | CPU (onnxruntime) | 0.12 GB |

Every license allows commercial use. Models whose weights do not were left out:

- MusicGen (CC-BY-NC-4.0)
- AudioLDM 2 (CC-BY-NC-SA-4.0)
- SDXL-Turbo and SD-Turbo (Stability AI's non-commercial and community licenses)
- Stable Audio Open (Stability AI Community License)

## Backends

At the first request the node looks for a GPU. `generate_device` in `config.json` says which it may use:

| Value | What it does |
|---|---|
| `auto` (default) | Metal on a Mac, CUDA or ROCm elsewhere; without one of those, the CPU |
| `gpu` | also a GPU that only Vulkan reaches |
| `cpu` | always the CPU |

- A graphics card comes before a GPU built into the processor.
- The CUDA, ROCm and Vulkan backends are in the program only when it was built with them
  (`BRAHMA_GGML_GPU`, `native/ggml-sys/build.rs`).
- With a GPU, FLUX is the picture model to use first. On the CPU it is Vega, which is much faster
  there. `"model"` in a request, or `--model`, names either.

With no GPU the CPU runs everything. A request is refused only when the machine does not have the
memory for it, never because there is no GPU.

## Install

```bash
brahma models add image
```

```bash
brahma models add video
```

```bash
brahma models add music
```

```bash
brahma models add tts
```

- `add image` picks the image model for this machine: FLUX with a GPU, Vega without one.
  `brahma models add segmind-vega-rt` or `flux1-schnell-q4` names one.
- FLUX is downloaded in bf16 and quantized once to 4 bits. The video model's text encoder is
  quantized once to 8 bits. What that replaces is then deleted; `--keep-source` keeps it (about
  32 GB for FLUX).
- A download that broke off goes on where it stopped.
- `brahma models` lists each model and whether it is installed.
- A FLUX installed by an older version (`models/image-flux1-schnell-q4`) was in MLX's own format.
  Run `brahma models add flux1-schnell-q4` once more, then delete that folder. An older video
  install needs `brahma models add video` once: it downloads nothing and converts the text encoder.

Speech uses the chat's own text-to-speech ([voice.md](voice.md)). `install.sh` installs its
packages (`requirements-voice.lock`, or `requirements-intel-mac-voice.lock` on an Intel Mac).

### Pinned and checked downloads

Every file of the image, video and music models is fetched at a fixed commit. It is kept only if
its size and SHA-256 match `native/dataplane/src/generate/pins.json`.

- The large files' digests are the ones each publisher published. The small files' contents
  match the publisher's git blobs.
- FLUX.1 [schnell] is gated on Hugging Face (accept its terms and `hf auth login`). Without a
  token its files come from a public mirror whose bytes are identical, file by file. The digests
  decide, so it does not matter which host served them.
- A file that does not match is deleted and the install stops.
- No pickle file is downloaded. ACE-Step's repository has one, `silence_latent.pt`, which the
  model does not need; it is skipped. The models load only safetensors.
- Kokoro (speech) is not in `pins.json`. `brahma models add tts` fetches it at a pinned commit
  through `huggingface_hub` (`brahma/senses/models.py`). Brahma does not check its files against
  a list of pinned SHA-256 digests.

### Packages

- Pictures, video and music need no Python package: they are in `brahma-expertd`.
- Speech's `onnxruntime` and `espeakng-loader` are the `voice` extra, hash-locked in
  `requirements-voice.lock` (the main lock's versions plus those packages), which the installers use.

## Use it

In the chat:

```text
/image a lighthouse at dusk, oil painting
/image 512 a red fox in the snow
/video a paper boat drifting down a rainy street
/video 480x272 waves on a rocky shore
/music 30 calm lo-fi with warm piano chords
/speak Good morning. Here is today's plan.
```

- `/imagine` and `/draw` are the same as `/image`, and `/say` is the same as `/speak`.
- Attach a picture and `/image` redraws it.
- The result appears in the reply: a picture, an animated WebP clip, or an audio player. It shows
  its size or length, steps, time, backend, seed, model and license, and a Save link.
- Saved chats keep a line about it (prompt, size, seed), not the file.

From a terminal, with the node running:

```bash
brahma generate image "a lighthouse at dusk" --size 1024 --out lighthouse.png
```

```bash
brahma generate video "waves on a rocky shore" --frames 33
```

```bash
brahma generate music "calm lo-fi with warm piano" --seconds 30
```

```bash
brahma generate speech "Good morning." --voice af_heart
```

```bash
brahma generate image "the same scene in winter" --from-image lighthouse.png --strength 0.6 --seed 7
```

| Flag | Default | What it does |
|---|---|---|
| `--model` | the best installed one for the task | names a model id from `brahma models` |
| `--steps` | | sets the steps |
| `--seed` | | sets the seed |
| `--from-image` | | starts from a picture |
| `--strength` | 0.6 | from 0.05 (keep the picture) to 1 (redraw it) |
| `--out` (or `-o`) | | names the file to save |

### API

The API is on the dashboard port. Like the rest of the dashboard, it serves this machine only.
On a node served to a team, its owners signed in over the public listener can use it too, and
members cannot ([sign-in.md](sign-in.md)).

```text
GET  /api/generate
     {status: {kind: "generate", service, device, host: {platform, backend, gpu},
               tasks: {image|video|speech|music: {available, why_not}}, loaded, busy, limits, stats,
               remote_hosts},
      models: [model-registry entries, kind "generate"]}

POST /api/generate
     {modality: "image"|"video"|"audio", task?: "speech"|"music", model?, prompt,
      width?, height?, steps?, seed?,            image and video
      image_b64?, strength?,                     image: redraw this picture
      frames?, fps?,                             video
      seconds?, lyrics?,                         music
      voice?, speed?}                            speech (the prompt is the text read aloud)
  -> {kind: "generate", modality, task, mime, data_b64, bytes, model, license, backend, seed, steps,
      ms, load_ms, node_local, width/height (+ frames, fps) or seconds, sr, channels}
```

Files: pictures are PNG, clips animated WebP, sound WAV. Browsers play the clips in an `<img>`,
so no video codec is needed. None carries metadata, so the prompt is not written into the file.

Input limits:

- `prompt` and `lyrics` are at most 2,000 characters each.
- `image_b64` must decode to a PNG, JPEG, WebP or GIF of at most 12 MB and at most 4096 x 4096
  pixels in area (16 megapixels). The area is checked from the header, before the pixels are
  decoded.

Refusals are JSON `{error, kind, refused}`:

| Status | Meaning |
|---|---|
| 400 | bad input |
| 403 | off |
| 429 | busy |
| 503 | no model for the task on this machine |
| 504 | took too long |
| 507 | not enough memory |

The dashboard also answers with `{error}`:

| Status | Meaning |
|---|---|
| 413 | request too large |
| 415 | the body is not `application/json` |
| 500 | a model made NaN or infinite numbers, or its files are damaged |
| 502 | with `generate_service = trusted`: the trusted member asked for the task refused or did not answer |

### Mesh ops and the model registry

`generate` (same request and reply) and `generate_status` are Control ops.

A request router picks a model from the entries `GET /api/generate` lists. There is one per model with `kind: "generate"`, `modality`, `task`, `license`, the `backend`
this host would use, `installed`, `available` and `why_not`, `outputs`, and `local_only`.

Members with `generate_service = trusted` announce their tasks in telemetry.

## Privacy

`generate_service` in `~/.brahma/config.json` (or `--generate-service`):

| value | the dashboard on this machine | Control ops from other nodes | this node asks others |
|---|---|---|---|
| `local` (default) | yes | refused | never |
| `trusted` | yes | answered for members [privacy.py](../brahma/privacy.py) trusts: this LAN's mesh-key members and the peers the owner marked trusted | when it has no model for a task, a trusted member that has one |
| `off` | refused | refused | never |

No untrusted operator ever receives a generation request, whatever the chat's privacy mode. A
prompt and what is made from it are the content itself, not hidden vectors. A local-only node
does not announce its models in telemetry.

## Limits

| config.json key | default | what |
|---|---|---|
| `generate_concurrency` | 1 | requests admitted at once; they run one after another, more are refused as busy |
| `generate_timeout_s` | 3600 | checked after every step; past it the request is refused. Closing the page or stopping the request also ends it at the next step |
| `generate_idle_unload_s` | 600 | a model's memory is freed after this long unused (0 keeps it) |
| `generate_threads` | 0 | CPU threads for a CPU run (0: this host's cores, less one above two) |
| `generate_device` | auto | see [Backends](#backends) |
| `image_max_px`, `image_max_steps` | 1024, 8 | largest picture side (smallest 256), most steps |
| `video_max_px`, `video_max_frames`, `video_max_steps` | 832, 81, 50 | largest side (smallest 128), frames (4k+1), steps |
| `audio_max_s` | 60 | longest music clip |

One generation model is in memory at a time: asking for another model unloads the last.

Before loading or running, the node checks the memory it needs against what is available:

- Needed: the model's weights if not loaded, plus the request's working memory.
- Available: what the machine can hand out now (free plus reclaimable, every app counted), or a
  graphics card's free memory.

A request that cannot fit in the machine's memory at all is refused saying so. One that cannot fit
now is refused with both numbers.

## Speed

### Now, in Rust

Measured on 25 and 26 December 2026 on a small Linux machine without a GPU: 4 vCPUs (2 cores) of an
Intel Xeon with AVX-512, 15 GB of memory. Warm model, fixed seeds. The PyTorch column is the path
this one replaced, on the same machine, in turns with ours, with the same settings and in FP32, as
the app ran it on a CPU. Profiles of every row are in
`bench/results/generate-linux-x86_64-4vcpu-2026-12-25.json`.

| task | model | output | Rust | PyTorch |
|---|---|---|---|---|
| image | Segmind-Vega + VegaRT, 4 steps | 512x512 | 12.3 s | 18.6 s |
| image | Segmind-Vega + VegaRT, 4 steps | 1024x1024 | 47.5 s | not measured |
| image | FLUX.1 [schnell] 4-bit, 4 steps | 512x512 | 111 s, of which text 10 s | did not run here (MLX only) |
| video | Wan2.1 T2V 1.3B, one model pass (a clip takes 40) | 480x272, 17 frames | 19.0 s | 18.0 s |
| video | Wan2.1 T2V 1.3B, frames from the finished latents | 480x272, 17 frames | 48 s | 50 s |
| music | ACE-Step 1.5 XL turbo, one model pass (a song takes 8) | 15 s | 4.3 s | 3.9 s, derived |
| music | ACE-Step 1.5 XL turbo, 8 steps | 15 s | 44 to 47 s | did not fit (26 GB) |

- Vega is a third faster than it was, because its convolutions are ours (`native/ggml-sys/src/conv.rs`).
- A pass is about 5% slower for video and 12% slower for music. Matrix products are 70 to 90% of it,
  and MKL's in PyTorch are still a little faster than ours (`native/ggml-sys/src/matrix.rs`) and ggml's.
- The derived figure is twice the time of the first 16 of the model's 32 layers, which is what fits
  in this machine's memory in FP32.
- Video fits in less memory than it did: 15 GB, where the PyTorch path asked for 22.
- PyTorch can use Intel's AMX unit in BF16, on Xeon servers from 2023 on: 5.2 s a video pass. The app
  never ran it that way, and ggml doesn't use AMX for these weights.
- FLUX now runs on any machine with the memory for it.
- Without a GPU, the text encoders of FLUX and Wan unpack each 4-bit or 8-bit weight just before they
  use it. ggml's CPU products also round the other side to 8 bits, and T5 has a few features so large
  that the rest is lost in that: the encoder's output was off by up to 12%, single words by more, and is
  now within 0.2% of the same weights in FP16. It costs about 1 s for a clip and 6 s for a FLUX picture
  (that row is the measured 105 s and those 6), and no memory.
- Peak memory: 8.1 GB for Vega at 512 px, 9.8 GB at 1024 px, 10.5 GB for FLUX and for ACE-Step.

On a Mac's GPU, 26 December 2026: an Apple M4 Max (16 cores, 48 GB), Metal against the path this one
replaced (MLX for FLUX, PyTorch's MPS for the rest), in turns on the same machine at the same settings.
Medians; other programs were compiling meanwhile, so small gaps mean little. All runs and profiles
are in `bench/results/generate-m4max-2026-12-26.json`.

| task | model | output | Rust | Python | s/step | peak GB |
|---|---|---|---|---|---|---|
| image | Segmind-Vega + VegaRT, 4 steps | 512x512 | 0.48 s | 0.43 s | 0.073 / 0.056 | 6.0 / 15.4 |
| image | Segmind-Vega + VegaRT, 4 steps | 1024x1024 | 1.57 s | 1.75 s | 0.213 / 0.190 | 6.4 / 15.9 |
| image | FLUX.1 [schnell] 4-bit, 4 steps | 512x512 | 7.5 s | 6.4 s | 1.79 / 1.48 | 9.7 / 35.7 |
| image | FLUX.1 [schnell] 4-bit, 4 steps | 1024x1024 | 28.4 s | 32.8 s | 6.87 / 5.73 | 9.7 / 35.7 |
| video | Wan2.1 T2V 1.3B, 20 steps | 480x272, 17 frames | 34.5 s | 31.5 s | 1.59 / 1.42 | 11.4 / 22.5 |

- Two numbers in a column are Rust / Python. Python ran twice for each FLUX row and once for Wan; Rust
  ran three times for each FLUX row and once, warmed up, for Wan (31.6 to 33.6 s in another process).
- A step is 12 to 30% slower than it was. For FLUX that is attention (0.44 s a step at 1024 px), the
  matrix products (0.3 s) and many small operations: ours read FP32 values where MLX reads BF16.
- FLUX at 1024 px is faster all the same, because the Python path ran out of memory on this 48 GB Mac
  and swapped. In November, on a quieter machine, it took 28.1 s.
- Vega's 1024 px picture took Python 1.6 s in November, so the two are about even there.
- Loading: Vega 4 s against 10, Wan 11 s against 31, FLUX 15 to 17 s against 2 (MLX reads the
  weights later, when it first uses them).
- Music has not had its final run. A first one took 1.94 s against 1.87 for 15 s of sound.

Not measured yet in Rust: CUDA, ROCm, Vulkan, and arm64 Linux. To measure a machine:

```bash
cd native && cargo build --release -p brahma-generate --example make && cd ..
python bench/generate_bench.py --out bench/results/generate-HOST.json
```

### Before, in Python

The path that was removed, on 20 November 2026: an Apple M4 Max (16 cores, 48 GB) on macOS 26.5,
torch 2.15.0, MLX 0.32.4, diffusers 0.42.1; 15 threads on the CPU. Median of 3 runs on the GPU and
2 on the CPU, 1 for CPU video. Results in `bench/results/generate-m4max-2026-11-20*.json`.

| task | model | backend | output | steps | seconds per output | s/step | load s | peak GB |
|---|---|---|---|---|---|---|---|---|
| image | FLUX.1 [schnell] 4-bit | MLX | 512x512 | 4 | 6.4 | 1.46 | 2.2 | 22.6 |
| image | FLUX.1 [schnell] 4-bit | MLX | 1024x1024 | 4 | 28.1 | 5.75 | 2.2 | 22.6 |
| image | Segmind-Vega + VegaRT | MPS | 512x512 | 4 | 0.44 | 0.056 | 21.8 | 13.6 |
| image | Segmind-Vega + VegaRT | MPS | 1024x1024 | 4 | 1.6 | 0.20 | 21.8 | 13.6 |
| image | Segmind-Vega + VegaRT | CPU | 512x512 | 4 | 2.7 | 0.32 | 7.2 | 26.5 |
| image | Segmind-Vega + VegaRT | CPU | 1024x1024 | 4 | 11.8 | 1.13 | 7.2 | 26.5 |
| video | Wan2.1 T2V 1.3B | MPS | 480x272, 17 frames (1.1 s) | 20 | 30.8 | 1.39 | 16.1 | 21.1 |
| video | Wan2.1 T2V 1.3B | CPU | 480x272, 17 frames (1.1 s) | 20 | 183 | 6.40 | 14.0 | 31.4 |
| music | ACE-Step 1.5 XL turbo | MPS | 15 s, stereo 48 kHz | 8 | 1.9 (0.12x real time) | 0.17 | 10.4 | 12.4 |
| music | ACE-Step 1.5 XL turbo | CPU, fp32 | 15 s, stereo 48 kHz | 8 | 7.7 (0.52x real time) | 0.74 | 8.6 | 28.2 |
| speech | Kokoro-82M | CPU (onnxruntime) | 9.4 s | 1 | 0.52 (0.056x real time) | - | 0.8 | 0.6 |

The same on AWS, CPU only, 15 threads: m7i.4xlarge (Xeon Platinum 8488C) and m7g.4xlarge
(Graviton3), results in `bench/results/generate-linux-*-2026-11-20*.json`.

| task | model | output | x86_64 s | arm64 s | peak GB (x86 / arm) |
|---|---|---|---|---|---|
| image | Segmind-Vega + VegaRT | 512x512, 4 steps | 8.5 | 8.5 | 10.9 / 11.9 |
| image | Segmind-Vega + VegaRT | 1024x1024, 4 steps | 29.5 | 32.6 | 10.9 / 11.9 |
| video | Wan2.1 T2V 1.3B | 480x272, 17 frames, 20 steps | 401 | 513 | 32.3 / 32.6 |
| music | ACE-Step 1.5 XL turbo, fp32 | 15 s, 8 steps | 38.1 | 24.7 | 23.7 / 27.7 |
| speech | Kokoro-82M (onnxruntime) | 9.4 s | 1.34 | 0.84 | 0.6 / 0.6 |

Kokoro still runs the same way, so its rows stand.

### Tested where

| | real models | automated tests |
|---|---|---|
| Linux x86_64, CPU | every model: Vega (made and redrawn) and speech through a running node; FLUX (made and redrawn), a full Wan clip and an ACE-Step song from the model code | the service, its limits, downloads and API with a stand-in model; each layer against reference values |
| macOS arm64, Metal | every model from the model code: Vega, FLUX and Wan next to the Python path's pictures and clip, and a song; not yet through the packaged app | every operation against the CPU |
| Linux arm64, Windows | not yet | the parts that need no model |
| CUDA, ROCm, Vulkan | not yet | the choice of device and the memory refusal |

With the same seed, Vega's picture differs from PyTorch's by at most 1 of 255 levels, and the
15-second song's waveform correlates 0.92 with it.

## What it does not do

- No negative prompts or guidance settings, no LoRA loading by users, one output per request.
- Image-to-video, video-to-video and audio input (ACE-Step can repaint and cover songs) are not
  exposed.
- No split over several nodes: a model runs whole on one machine.
- The chat's automatic choice of a model per request is the request router's job. The
  orchestrator's `route` can already match a prompt such as "draw a lighthouse" to an installed
  generation model, but the chat does not call it yet. Until it does, the slash commands are how
  the chat asks for a picture, a clip or sound.
