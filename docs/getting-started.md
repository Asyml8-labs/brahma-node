# Getting started

This guide shows how to install a Brahma node, chat with it, add a second machine and find
where to go next. The [quick start](#quick-start) comes first. The sections after it are
reference for every option, with [troubleshooting](#troubleshooting) at the end.

A Brahma node is one process on one machine. It profiles the machine, hosts part of a model
as graph vertices, and serves chat, the explorer and the graph browser on a local port. The
first node on a network is its mesh's coordinator; other machines join it.

## Contents

- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Install](#install)
- [What the node does when it starts](#what-the-node-does-when-it-starts)
- [Models](#models)
- [Chat: voice, eyes, attachments, connectors](#chat-voice-eyes-attachments-connectors)
- [Add a second machine](#add-a-second-machine)
- [Join a machine over the internet (allowlisted peers)](#join-a-machine-over-the-internet-allowlisted-peers)
- [Privacy and trust](#privacy-and-trust)
- [Share the chat with a team (optional)](#share-the-chat-with-a-team-optional)
- [Public pool (optional)](#public-pool-optional)
- [Hedged expert calls (optional)](#hedged-expert-calls-optional)
- [Phones and tablets (optional)](#phones-and-tablets-optional)
- [Performance options (optional)](#performance-options-optional)
- [Work receipts](#work-receipts)
- [Versions and updating](#versions-and-updating)
- [Everyday commands](#everyday-commands)
- [Uninstall](#uninstall)
- [Developing](#developing)
- [Troubleshooting](#troubleshooting)

## Quick start

1. Check that the machine meets the [requirements](#requirements): macOS 14+ (Apple Silicon),
   macOS 13+ (Intel) or Linux (x86-64 or ARM64), 16 GB RAM and 27 GB of free disk
   for MiniCPM5 15B, the default model. A machine with less memory gets Marco-Nano 8B. No GPU is needed.

2. Install Brahma. The node listens on your network, so other Brahma machines on it can join
   (step 5). Add `--local-only` to keep it to this machine.

   ```bash
   git clone https://github.com/Asyml8-labs/brahma-node.git brahma
   cd brahma
   ./install.sh                    # MiniCPM5 15B
   ```

   The installer works inside `~/.brahma`, without `sudo`. It downloads the model (10.5 GB) and
   starts the node as a login service. Details are in [Install](#install).

3. Check that the node is up:

   ```bash
   brahma status
   ```

   The first start profiles the disk and loads the model, which takes about 20 to 60 s. If
   `brahma status` says not reachable, read `brahma logs`.

4. Open the chat:

   ```bash
   brahma open
   ```

   This opens chat at http://127.0.0.1:8077/chat. Type a message and send it.

5. Add a second machine on the same network: install Brahma on it the same way. The two nodes
   find each other within a few seconds.

   - On the same Mybrahma account, they join one mesh by themselves.
   - Otherwise each node shows a join request with a 6-digit code (Settings, "Machines on this
     network", or `brahma lan`). Check that both show the same code and approve on both machines.

   Experts then rebalance onto the new node if it runs the same model. More in [Add a second machine](#add-a-second-machine).

6. Go further:

   | To | Read |
   |---|---|
   | Run a larger model | [Models](#models) |
   | Talk to it, show it things, attach files, add connectors | [Chat](#chat-voice-eyes-attachments-connectors) |
   | Add a machine outside your LAN | [Join a machine over the internet](#join-a-machine-over-the-internet-allowlisted-peers) |
   | Choose which machines see a chat | [Privacy and trust](#privacy-and-trust) |
   | Let a team use your chat | [Share the chat with a team](#share-the-chat-with-a-team-optional) |
   | Add a phone or tablet | [Phones and tablets](#phones-and-tablets-optional) |
   | Run nodes for other people | [node-operators.md](node-operators.md) |
   | Look up a command | [Everyday commands](#everyday-commands) |
   | Fix a problem | [Troubleshooting](#troubleshooting) |

## Requirements

| | Minimum | Comfortable |
|---|---|---|
| OS | macOS 14+ (Apple Silicon), macOS 13+ (Intel) or Linux (x86-64 or ARM64) | macOS on Apple Silicon |
| RAM | 16 GB (MiniCPM5 15B) | 32 GB+ (30B models on one machine) |
| Disk | 27 GB (MiniCPM5 15B, the build and its tools) | 40 GB (a 30B model as well) |
| GPU | none | none |

Intel Macs install from `requirements-intel-mac-voice.lock`, with a torch Brahma packs for them
(`scripts/intel_mac_torch.py`), because PyPI has no current one. No speed has been
measured on Intel Mac hardware: the tests were run on an Apple Silicon Mac under Rosetta.

A node with FP32 or INT8 kernels and a partial expert cache can use more disk than this. It
writes a kernel file for each expert that misses more than once, up to twice the expert's FP16
size (see [Kernel files](#kernel-files)).

Building Brahma's native (Rust) kernels, which the installer does by default:

- needs a C compiler and linker. A fresh Linux has none: `sudo apt-get update && sudo apt-get install -y curl build-essential`
  (Ubuntu, Debian), `sudo dnf install -y curl gcc` (Fedora) or `sudo pacman -S --needed curl base-devel`
  (Arch). A Mac needs the Command Line Tools (`xcode-select --install`), and Windows the Microsoft C++
  Build Tools. The installer checks for them first and prints the command if one is missing
- needs network access to static.rust-lang.org, crates.io and PyPI (for maturin)
- adds a minimal Rust toolchain in `~/.brahma/rustup` and `~/.brahma/cargo` when the machine has
  no `cargo`; its disk use has not been measured
- has a pinned rustup only for Apple Silicon macOS and Linux (glibc) on arm64/aarch64 or x86_64. On other
  platforms the installer does not install Rust; it still tries the build with a `cargo` you
  installed yourself

Without the native kernels the node runs its torch kernels.

## Install

```bash
git clone https://github.com/Asyml8-labs/brahma-node.git brahma
cd brahma
./install.sh                    # MiniCPM5 15B; other Brahma machines on your network can join
```

Other install options:

```bash
./install.sh --lan              # accept other machines on your network
```

### What the installer does

The installer works entirely inside `~/.brahma`, without `sudo`:

1. If [uv](https://docs.astral.sh/uv/) is missing, it downloads the installer for a pinned
   uv (0.12.23) and runs it only if it matches the expected SHA-256. uv goes into
   `~/.local/bin`, and the shell profile is not edited (`UV_NO_MODIFY_PATH=1`). It then makes
   a Python 3.12 environment in `~/.brahma/venv`.
2. It installs the dependencies and Brahma:
   - Dependencies come from `requirements.lock`, at the versions and hashes the release was
     tested with (`uv pip install --require-hashes`).
   - Then it installs Brahma itself without dependencies, and links the `brahma` command into
     `~/.local/bin`.
   - Without a `requirements.lock` in the checkout it prints a warning and installs the newest
     matching dependencies, not hash-checked.
3. It builds Brahma's Rust data plane (`native/`): brahma-expertd, copied into
   `~/.brahma/venv/bin`, and the `brahma-native` wheel (the Rust fan-out and the native kernels),
   built with maturin 1.16.0 and installed into `~/.brahma/venv`:
   - If `cargo` is missing, it downloads rustup-init 1.29.3 from static.rust-lang.org and runs it
     only if it matches the expected SHA-256.
   - Rust goes into `~/.brahma/rustup` and `~/.brahma/cargo` (or `RUSTUP_HOME` and `CARGO_HOME`
     when you have set them), installed with `--no-modify-path`, so the shell profile is not
     edited.
   - The toolchain is the one `native/rust-toolchain.toml` pins (Rust 1.100.0).
   - The installer then prints the kernels' self-check line (`    native kernels: ...`).
   - A failed Rust install or build stops the install: every expert call between machines
     goes through the data plane.
4. It converts the model if needed (downloaded from Hugging Face), into `~/.brahma/models`.
5. It writes `~/.brahma/config.json`. This holds a stable node id, this node's public
   `key`, your mesh's secret key, ports, the model, and the RAM share for the expert cache
   (25% by default). The Ed25519 private key is `~/.brahma/node.key` (mode 0600). New
   configs take their node id from the key; older configs keep their existing id.
6. It installs a login service (`~/Library/LaunchAgents/ai.brahma.node.plist` on macOS,
   `~/.config/systemd/user/brahma-node.service` on Linux) and starts it.

### Check the node and open the chat

```bash
brahma status
```

```bash
brahma open
```

`brahma status` prints the tier, the capacity relative to a Raspberry Pi 5, the number of
experts hosted, the kernel precision and the graph size.

`brahma open` opens chat at http://127.0.0.1:8077/chat. If another program already holds port
8077, the node takes a free port instead and prints `chat: http://127.0.0.1:<port>/chat (port 8077 is in use by another program)`. `brahma status` and `brahma open` use that port.

`brahma run` in a shell prints
`Brahma node N starting (the chat address follows once it is up; open it with: brahma open)`.
Then it prints the `chat:` line once the dashboard is listening, and in a terminal a one-time
link that opens the chat in a browser on this machine. The plain `chat:` address shows a locked
page until the browser has been through a one-time link (`brahma open` makes one).

### Opt-in install report

The installer reports nothing unless you ask it to. This report is separate from the feature-use
counts an activated Mybrahma node sends in its heartbeat ([Privacy and trust](#privacy-and-trust)).
With `--report` (or `BRAHMA_REPORT_INSTALL=1`) it sends one report, at the end of the install, to the asyml8.com
database (the Supabase function `record_install`). The report holds:

- a random install id (kept in `~/.brahma/install_id`)
- whether this is an install or an upgrade
- the OS, the CPU type, the model preset and the Brahma version
- the timezone name

It never sends files, prompts or a location derived from your IP address.

```bash
./install.sh --report
```

`--invite CODE` sends the same report with the invite code from your beta approval email.
`--invite` turns the report on. `BRAHMA_INVITE` alone only supplies the code, so with the
environment variable also set `BRAHMA_REPORT_INSTALL=1`.

```bash
./install.sh --invite CODE
```

## What the node does when it starts

1. Profiles the machine. It measures CPU (a matmul benchmark), uncached disk reads and RAM, then
   turns them into a capacity coefficient (Raspberry Pi 5 = 1.0; a MacBook measures about 2.3 to
   3.3).
   - It also reads the device, CPU, GPU and OS names from the OS (no benchmark, no network).
   - It takes a coarse place: `BRAHMA_GEO="lat,lon[,place]"`, or by default the city of the
     system timezone, looked up offline. `BRAHMA_GEO=off` sends no place. The login service does
     not set `BRAHMA_GEO`, so an installed node uses the timezone.
   - The hardware names show on the Live view and the Network page, the place only on the Network
     page. The place is for display only and is never used for routing or placement.
2. Claims a share of the ring. Experts and graph rows are placed on a consistent-hash ring
   weighted by capacity.
3. Sizes its expert cache, and picks the kernel precision. See
   [Expert cache and precision](#expert-cache-and-precision).
4. Writes the model into the graph. Facts (the model's structure, every vertex and weight
   tensor, the vocabulary and the placement) go into the hexastore. Vertex parameters are no
   longer written. `--model-graph off` in `brahma init` (config key `model_graph`, default
   `facts`) skips this step; `full`, the old name, means `facts`. See
   [architecture](architecture.md).
5. Calibrates the network. About 2 s after start, in the background, it measures each internet
   link's gateway latency. With a mothership configured it also measures latency, jitter, loss,
   hops and bandwidth to it. It refreshes latency every 10 min. Serving never waits for this,
   and it is skipped in emulation (`--net-probe auto`). See [network](network.md).

### Expert cache and precision

First the node checks the native kernels: their own self-check, then a comparison with the
torch/qkern kernels on this machine. It logs the result as `native kernels: <status>` (in
`brahma logs`), so the kernel costs below time what will run.

`auto` precision then picks a full-precision kernel:

- Where the native kernels run and take FP16 (the default), and the experts are stored in FP16
  (every converted model), that is native FP16. The FP16 weights are computed in FP32 arithmetic:
  the same numbers as FP32 up to summation order, from half the RAM. Twice as many experts then
  fit before the short-of-RAM comparison below starts.
- Otherwise it is FP32 as before. That covers no native kernels, `native_kernels` set to `off`,
  or `BRAHMA_NATIVE_DTYPES` without `fp16`.

The node uses that kernel when every hosted expert fits the RAM budget at its size. When they do
not, `auto` precision (the default of the node's `--expert-precision` option; `brahma init` does
not change it) measures, once per expert shape, a row and a cache-miss reload for each candidate:

- FP32 with a partial cache
- the faster of FP16 and BF16
- INT8 (when the hidden and FFN sizes are multiples of 32)

How it chooses:

- Each candidate costs its row plus its expected misses times the reload.
- The FP32 and INT8 reload is timed as reading the expert's kernel file, which is what a repeat
  miss costs with `kernel_files` on (see [Kernel files](#kernel-files)). It is timed that way even
  when `kernel_files` is off, and the FP16 or BF16 candidate is charged the FP32 reload.
- The miss rate assumes every hosted expert is equally likely.
- FP16, BF16 and INT8 must beat FP32 by 10% to be chosen, and the current choice is kept when it
  is within 10% of the cheapest.
- The log line `experts don't fit ... at FP32` (in `brahma logs`) gives the choice and the
  measured costs.

FP16 speed varies widely by CPU:

- On an EC2 Graviton (c7g) instance with torch 2.15 for aarch64, one FP16 expert row measured 59
  to 110 times slower than FP32 (on the Mac about 3 times; see prototype). With
  Qwen1.5-MoE every short-of-RAM c7g host picked FP32 with a partial cache.
- Where the native kernel library builds, an FP16 node also has a native FP16 kernel (FP16
  weights, FP32 arithmetic). By default the node times it against torch's FP16 once per expert
  shape and uses the faster for every FP16 call. So the `auto` precision's FP16 candidate costs
  the faster of the two. A node with the optional Rust kernels built from `native/py` runs FP16,
  BF16 and INT8 experts in those instead.
- On an Apple M4 Max torch's stayed faster (one Granite expert row on one thread: 0.053 ms
  against 0.082 ms native). It has not yet been measured on Graviton.
- The ARM Linux FP16 numbers above are torch's FP16 kernel. Neither native FP16 kernel (Brahma's
  Rust one or qkern's) has been measured on ARM Linux.

BF16 experts now compute SiLU x up in FP32 and narrow only the input of the down projection. So
their greedy text can differ slightly from earlier builds. In one test of 8 prompts
(`bench/greedy_text.py`, 64 tokens) BF16 text matched FP32 on 2 prompts against 5 before, while
the per-call error against FP32 fell from 0.447% to 0.415%.

The cost model counts decode rows only, so with misses the first token can be slower than at
FP16. In the measured 8-node Qwen run, decode was 1.8 times faster and the first token about 5
times slower. Give an ARM Linux node a RAM budget large enough for FP32 where you can
(`--cache-pct` in `brahma init`).

### Network calibration (optional)

To measure latency, hops and bandwidth, point the node at a mothership (a BNP probe
server). The flag is repeatable; the node calibrates against the nearest one. It is saved
as `motherships` in `~/.brahma/config.json` and passed to the service. Re-running
`brahma init` changes only the flags you give; the model, ports, LAN setting and cache keep
their configured values. For example:

```bash
brahma init --mothership host:port
```

```bash
brahma service restart
```

For a one-off `brahma net` without changing the config, set the environment variable. It is
read only when no motherships are configured (by `--mothership` or in `config.json`):

```bash
BRAHMA_MOTHERSHIP=host:port,host:port brahma net
```

There is no built-in mothership yet: the hosted service has no domain. For your own mesh,
run a probe server on one machine and point the others at it on port 47110. By default it
needs the mesh key; `--open` makes it public and rate-limited.

```bash
brahma probe-server
```

## Models

`brahma models` lists the models. `brahma models add` downloads one from the Brahma model library, already
converted, and checks its signature. The library holds MiniCPM5 15B, the
default, Marco-Nano 8B, the default under 16 GB of memory, Qwen4-35B, which reads pictures, and
Ergo, for a mesh of large machines. The other models below are being added, and Settings shows them as "coming soon" until then.

```bash
brahma models
```

```bash
brahma models add minicpm5-15b
```

Once a model is on this machine, switch the node to it:

```bash
brahma models use minicpm5-15b
```

| Preset | Hugging Face model | RAM | In the library |
|---|---|---|---|
| `minicpm5-15b` (default) | openbmb/MiniCPM5-15B-A2.5B | ~12 GB | Yes, a 10.5 GB download |
| `marco-nano` (default under 16 GB of memory) | ATH-MaaS/Marco-Nano-Instruct | ~10 GB | Yes, an 8.9 GB download |
| `qwen4-35b` (reads pictures) | Qwen/Qwen4-35B-A3B | ~37 GB | Yes, a 39 GB download |
| `ergo` (1.1 trillion parameters) | Amazon-FMR/Ergo | ~625 GB (a mesh shares this) | Yes, a 622 GB download, under [Amazon's licence](https://huggingface.co/Amazon-FMR/Ergo/blob/main/LICENSE.md) |
| `qwen3` | Qwen/Qwen3-30B-A3B | ~21 GB | Coming soon |
| `qwen3-coder-30b` | Qwen/Qwen3-Coder-30B-A3B-Instruct | ~21 GB | Coming soon |
| `qwen3.6-35b` | Qwen/Qwen3.6-35B-A3B | ~70 GB at FP16 (a mesh shares this) | Coming soon |
| `qwen3-235b` | Qwen/Qwen3-235B-A22B | ~140 GB (a mesh shares this) | Coming soon |

`brahma models` lists every preset with its Hugging Face id and approximate RAM. It takes the preset
name, not an Ollama tag: see ollama.md.

### Copy a converted model

To skip the download, copy a model that was already converted (`arch.json`,
`dense.safetensors` and `experts/`) from an S3 prefix or a local directory:

```bash
brahma models add qwen3 --from /path/to/export
```

```bash
brahma models add qwen3 --from s3://bucket/prefix
```

Then switch to it with `brahma init --model qwen3` and a restart, as above.

- An `s3://` source needs the AWS CLI (`aws`) on PATH, signed in to an account that can read it.
  Brahma runs `aws s3 sync` with the CLI's own credentials.
- The copy goes to the preset's directory in `~/.brahma/models`.
- After the copy, an export without `arch.json`, dense weights or `experts/` is refused
  (`... is not a complete Brahma export (missing ...)`). A source that is neither `s3://` nor a
  directory is refused before anything is copied.
- Weights are safetensors, so a copy cannot run code. An export from before safetensors
  (`dense.pt`, `experts/*.pt`) is refused.

### Rebalance a model's experts (optional)

Some experts in a trained model get far more tokens than others. This command makes a new copy of
a model whose router spreads tokens more evenly. It trains on text you give it:

```bash
brahma models rebalance marco-nano --text ~/my-documents
```

What it does:

- It takes a few minutes on a laptop and needs enough memory for all the experts.
- It holds back a quarter of your files to check the result.
- It saves the new model (`marco-nano-8b-balanced`, or `--out DIR`) only if the balance improved and
  the loss on that held-back text rose by at most 1% (`--max-loss-rise`).
- Your original model isn't changed.

The new model is a different model, and its answers will differ. On Granite, 2 of 8 test answers
stayed the same word for word, and one of the others got a fact wrong that the original had right.

On 8 and 24 AWS machines it gave no clear speed gain and changed every reply in those runs
(results). So keep the
original for speed. Where a few busy experts slow a large mesh, hot-expert copies (below) spread
the load without changing any answer.

To use it, point every node of the mesh at it:

```bash
brahma init --model DIR
```

### Make a personal copy of a model (optional)

You use some of a model's experts all the time and others hardly at all. This command makes a smaller
copy that keeps the experts your chats lean on, retrains them a little on your own words and leaves the
rest out:

```bash
brahma models personalize granite
```

What it does:

- It reads the chats saved on this machine, or the files you name with `--text PATH...`. Nothing leaves the
  machine. It needs about 6,500 words of chats.
- It keeps three quarters of each layer's experts (`--keep`).
- It checks the copy on your newest quarter of chats, which it did not learn from. It saves the copy only if the
  loss there rose by at most 2% (`--max-loss-rise`).
- It took 13 to 18 minutes for Granite 1B on a 4-core cloud machine with no graphics card. Marco-Nano 8B
  took 42 minutes there with `--steps 16`, half the usual training.
- Run it again when you have chatted more. The new copy replaces the last one only if it does better on your
  newest chats.

```bash
brahma models use granite-1b-personal      # use the copy
brahma models use granite                  # go back
```

Your original model isn't changed. To free the space of the experts you don't use, delete the original's
directory; `brahma models add granite` downloads it again if you want them back.

Things to know:

- The copy is worse than the original at things you never chat about.
- Leaving experts out saves space, and the retraining makes up for it. To keep every expert and only retrain, add
  `--keep 1`: the copy is as big as the original and closer to how you write.
- It learned from private text. Keep it on your own machines: a mesh sends a model's experts to the machines
  that host them.
- It runs when you run it. Nothing retrains in the background.
- It works on `granitemoe`, `qwen2_moe`, `qwen3_moe` (Marco-Nano is one) and `olmoe` models, not yet on Qwen3.6,
  Qwen4, DeepSeek V4 or Ergo.

### Generation models (pictures, video, music, speech)

```bash
brahma models add image
```

`add image` installs the best image model this machine runs:

- FLUX.1 [schnell] on Apple silicon: about 32 GB download, quantized once to about 10 GB, and the
  download deleted unless you add `--keep-source`. FLUX is gated on Hugging Face: accept its
  terms and run `hf auth login`, or its files come from a public mirror whose bytes are identical
  (every file is SHA-256 checked either way).
- Segmind-Vega (3.3 GB) elsewhere.

`brahma models add segmind-vega-rt` names one model.

Also `video` (27 GB) and `music` (10 GB); speech is the voice model (`brahma models add tts`).

- Each runs on this machine's GPU when Brahma can use it (Metal, CUDA or ROCm), and on the CPU
  otherwise.
- Speech always runs on the CPU. No GPU is required.
- `brahma models` lists each generation model and whether it is installed.

Then `/image`, `/video`, `/music` or `/speak` in the chat, or `brahma generate`, makes one here.
Local only unless you set `generate_service` to `trusted` in `config.json`. See
[generation](generation.md).

### Several models on one node

A node can serve more converted models beside its own (the primary model, `model_dir`). List
their directories, as full paths (`~` is not expanded), as `extra_models` in
`~/.brahma/config.json`, then run `brahma service restart`:

```json
"extra_models": ["/Users/me/.brahma/models/qwen1.5-moe-a2.7b-chat"]
```

Each model has its own token engine and prefix cache (the prefix cache's RAM is split between
them). All of them share the node's one expert cache and RAM budget.

A chat that names no model gets one picked from its message:

- code and math go to a model tagged for them, else to the largest model
- other chats go to the primary model
- a chat with pictures attached goes to a model tagged `vision` when there is one
- a later turn keeps the model of the conversation's first turn

When read-ahead runs (see [Read-ahead](#read-ahead)), the pick is first made while you type, so
the picked model has already read most of the message when you send it. The reply's stats line
names the model that answered, with the reason on hover. `POST /api/chat` takes `"model"` (a
name, slug or directory name) to choose one. `--orchestrator off` on `python -m brahma.node`
keeps the primary model unless the chat names another; it has no `config.json` key.

When a model has no free chat slot (`max_sessions`), a chat that has waited 2 seconds for it runs
on a smaller model this node serves, if that model has a free slot. The reply's stats line says
which model was busy, which one answered and how long the chat waited. `"load_fallback": "off"`
in `config.json` turns this off, `"fallback_wait_ms"` sets the wait and `"fallback_model"`
names the model to fall back to (by default the smallest). A chat sent with `"fallback": false`
waits for its own model. See [load fallback](architecture.md#load-fallback).

An extra model's experts are placed only on machines that serve that model and that this node
trusts, never on public peers. A node that checks signed releases (`release_keys`, or a
`release.json` next to the primary model) does not load extra models and logs why. The chat's
model picker still switches only the primary model.

| Setup | Models | Result | Compared with | Source |
|---|---|---|---|---|
| One Apple M4 Max node, code question routed to Qwen | Granite (primary) and Qwen1.5-MoE | First token in 8.2 s with the pick made while typing | 14.3 s with the pick made at Send | results |
| Same node, chat question to Granite | Granite (primary) and Qwen1.5-MoE | 0.16 s | 1.0 s | same |

The text was the same. See
[architecture](architecture.md#several-models-on-one-node-and-one-mesh).

### Models catalog

`brahma models catalog` counts each converted model's graph the way a node builds it, without a
mesh, and prints the model's catalog record. The record holds:

- parameters (total and active per token)
- size on disk
- graph vertices, edges, facts (asserted and inferred) and vocabulary facts
- the facts of the last time a node ingested it

With no name it covers every model in `~/.brahma/models`. A name can be a preset (resolved the
same way as the other `models` actions) or a converted model's directory. Any other name exits
with `NAME: not a converted model`. `--json FILE` also writes the records to a file:

```bash
brahma models catalog
```

```bash
brahma models catalog qwen --json qwen.json
```

The counts are cached next to the model in `graph_stats.json`, keyed by a fingerprint of the model
and the ontology, so a second run only reads them; `--recompute` counts again. Counting maps the
dense weights rather than reading them, so it runs beside a serving node.

| Setup | Model | Counting took |
|---|---|---|
| Apple M4 Max (recorded in `site/models.json`, 2026-11-20) | granite | 4.6 s |
| same | Qwen1.5-MoE | 14.6 s |
| same | Qwen3-30B-A3B | 215.5 s |

`brahma models add` counts a model right after converting it and prints
`Graph: N vertices, N facts (N inferred)`. If counting fails it prints
`(graph counts skipped: ...)` and the add still succeeds. A node that ingests a model records its
totals in the same file.

A node reports more facts than the model alone. Its graph also holds facts about its own
capabilities (the speech models and services it runs) and what the reasoner infers from them. On
this Mac that is 5,406 more: 69,557 for Qwen1.5-MoE against the model's 64,151. Facts about which
machine hosts each piece are kept beside them and are not in that count.

Conversion now records the Brahma commit (the package version outside a git checkout), the time it
took (download included) and the host CPU in `manifest.json`; models converted before that show
them as not recorded.

The public page asyml8.com/models.html is generated from these records:

```bash
python scripts/models_page.py
```

What the script does:

- It merges this machine's models into `site/models.json`, which keeps models converted on other
  hosts.
- It refreshes every model's benchmark runs from `bench/aws/results`, and its install preset. A
  run counts when every load level it recorded produced tokens; runs of other runtimes and private
  experiments are left out.
- It renders `site/models.html` from the JSON.
- Where a model has no recorded node ingest, it fills one in from the node log
  (`~/.brahma/logs/node.log`, or `--node-log FILE`).

| Option | What it does |
|---|---|
| `--no-compute` | Uses cached counts only and writes nothing under `~/.brahma` |
| `--recompute` | Counts every local model again |
| `--models-root DIR` | Sets where to look for converted models (repeatable; default `~/.brahma/models`) |
| `--render-only` | Re-renders the page |

Never edit `site/models.html` by hand: the tests check that it equals the render of
`site/models.json`, so change the JSON or the script and re-render. The docs-sync workflow runs it
(with `--no-compute`) when a change touches the results, the converter, the model graph, the
catalog, this script or the presets.

## Chat: voice, eyes, attachments, connectors

The chat page lists saved chats, opens Settings and the node's other pages, and holds the
controls for voice, eyes, attachments and connectors.

### Saved chats and Settings

The chat page has a left pane of saved chats: **New chat**, rename, groups you can collapse,
and a ⋯ menu to move a chat into a group.

- Chats are saved on this machine only, one compressed file per chat in `~/.brahma/chats/`
  (0600), listed in `~/.brahma/chats/index.json`, with a lock file `~/.brahma/chats/.lock`. The pane remembers whether it is open.
- Chats saved from Claude (see [Brahma as an MCP server](mcp-server.md)) go into this machine's
  own chat store, in the group **Saved from Claude**.
- On a node served to a team, each signed-in account's chats are in
  `~/.brahma/users/<account>/chats/` (see
  [Share the chat with a team](#share-the-chat-with-a-team-optional)).

The cog at the bottom of the pane opens Settings: the model, voice and listening defaults, the
camera and the theme.

- Its **More** section links the node's other pages, in this order: Live view, Network,
  Explorer, Model graph, Connectors, Settings (`/settings`), Operator and the mesh dashboard.
  Each opens in a new tab.
- Every one of those pages has the same nav at the top (Chat first), with the current page
  marked. A team member signed in over the team listener sees only a link to their account
  there.
- The theme chosen under **Appearance** (Match the system, Light, Dark) is saved in this browser
  (localStorage `brahma.theme`). It applies to the chat and to every page in that list. With
  Match the system, or no saved choice, they follow the system theme. The sign-in pages always
  follow the system theme.

### Sending while a reply streams

You can keep typing and sending while Brahma answers. A message sent mid-reply joins a queue
above the message box, and the next one in the queue is sent as soon as the reply finishes,
with that reply in its context.

- Each queued message has **Send now**, which stops the current reply (what it wrote so far is
  kept) and sends that message at once. ✎ puts it back in the message box to edit, × removes it.
- The send button is **Stop** while the message box is empty, and queues the draft once you type.
- **Stop**, or a reply that fails, holds the queue. Press Send with an empty message box to go on,
  or Send now on any message.
- A spoken prompt interrupts like Send now. A `/<plugin> on|off|lite|full|ultra` switch runs at
  once and is not queued.
- Up to 10 messages wait at a time. The queue lives in the open page only. **New chat**, or
  opening another chat, puts what was queued back in the message box rather than sending it to
  the other chat, as far as 5 files allow. What would go over stays queued, held.
- [Read-ahead](#read-ahead) runs only while the node
  is idle, so a queued message is read when it is sent, right after the reply ends.

### Replying to a message

To answer one message in particular, choose **Reply** in its **...** menu (or right-click it, or press and hold it
on a touch screen). **Replying to ...** appears above the message box; **×** or Esc cancels it.

The model gets the first 200 characters of that message as a quote in front of yours. Your message shows the quote
above it, and a click on the quote goes back to the message it came from. If you delete that message, its quotes go
too, and **Undo** brings them back.

### Live view and the Network page

The Live view (`/viz`, `brahma open viz`) draws the nodes this node is connected to, grouped This
node / LAN / WAN / WWW, each labelled with its reported hardware.

The Network page (`/network`, `brahma open network`) has three tabs:

| Tab | Shows |
|---|---|
| Globe | Every node on an offline globe |
| Nodes | Per node: hardware, location, address, status, RAM, load, experts, tokens and latency |
| Links | Handshake round trips, call latency and jitter per link, and call rates across the mesh |

`/network#nodes` and `/network#links` open those tabs. Nothing on either page loads from outside
the machine.

### The default model

Every node starts on the default model, a new install and every device that links to your mesh: MiniCPM5 15B, or
Marco-Nano 8B on a machine with under 16 GB of memory. **Settings > Default model**
changes it. From this device's profile (its memory and free storage) the models fall in two groups:

- **Runs on this device**: fits in memory, or its dense part does and experts stream from the
  device's own disk (slower). Installed ones switch with **Use**; catalog ones get **Add**, which
  downloads and converts them, then **Use**.
- **Needs more devices**: more than this device can hold, even streaming from disk. Each says about
  how much memory is missing and links to adding a device. Once the linked devices hold it together,
  **Use** switches [all of them](#a-model-that-needs-several-computers).

The chat's model picker follows the same rule.

### The model picker

The model name at the top is a picker. It lists the converted chat models in `~/.brahma/models`
(not the speech, vision and attachment helpers kept there too). Choosing one writes it to
`config.json` and restarts the node to load it (the same as `brahma init --model X` and a
restart). The picker shows *Restarting* and then *Loading* until the new model answers.

The picker refuses, with the reason:

- when the node was not started by `brahma run`
- when there is no `config.json` (`brahma init`)
- when the model needs assist: even its dense part doesn't fit this machine's memory (a model over
  85% of RAM whose dense part fits streams its experts from disk instead), and the linked devices can't run it with
  this one

#### A model that needs several computers

A model that fits only across the linked devices switches your other computers on this network as well. The
confirmation names them, because each one restarts and a reply being written there stops. A computer switches when:

- it has the model: the same conversion, in a folder of any name. Nothing is downloaded there for you, so add the model on
  each computer first
- it can restart itself, and isn't restarting already
- its Mybrahma is new enough to be asked, and it answers within a few seconds

Any other computer keeps its model, and the message names it with the reason. When the computers that can
switch don't hold the model together, nothing changes on any of them.

This computer then holds a share of the experts, and its chats run on the computer with the most memory, which holds the
model's dense part. So that computer must be on for this one to chat, and a reply waits up to 30 seconds for
it. While chats run there, pictures go through this computer's picture reader, the abliterated versions can't be used from
here, and finished chats aren't read for facts. Picking a model that fits this computer alone ends the
sharing here and leaves the others as they are.

The login service (`brahma service install`) runs `brahma run`, so an installed node can switch.
A node started any other way (for example `python -m brahma.node`) cannot.

### Effort

**Effort**, in the **+** menu, sets how much work a reply gets.
It replaces the temperature and max-tokens controls.

| Effort | Instruction added to the end of your message |
|---|---|
| Low | Answer briefly and directly |
| Medium (default) | None |
| High | Think it through, then give a complete answer |
| Max | Work step by step and check the reasoning |

A higher level is slower because the reply is longer. No level limits the reply's length: it runs until
the model finishes, you press **Stop**, or the chat fills the model's context (up to 524,288 tokens
for MiniCPM5 and 32,768 for Marco-Nano, less on a machine without the memory for that). A reply that only repeats one passage is stopped, with **Continue** beside it. The
browser remembers the level.

The instruction goes in your message, not the system message, because Qwen1.5-MoE-A2.7B mostly
ignores system instructions. Asked about woodchucks (single runs, prototype.md):

| Effort | Instruction in your message | Same words in the system message |
|---|---|---|
| Low | 63 tokens in 30 s | 118 in 58 s |
| Max | 284 tokens worked in steps | 96 |

When a model's chat template rejects a system message (Mistral's does), system messages such as
voice mode's are folded into the first user message.

### Sampling settings

Temperature is the same at every level: the model's own, from the `generation_config.json` that
the converter copies next to `arch.json`. That file can also set top-p, top-k and the repetition
penalty. Without that file, and for any of these the file leaves out or sets out of range, the
node uses temperature 0.7, top-p 0.9, no top-k and no penalty (`brahma/effort.py`).
Qwen1.5-MoE's file sets temperature 0.7, top-p 0.8, top-k 20 and penalty 1.05.

Models converted before this version have no such file. To sample them as their authors tuned
them, do one of these:

- copy the checkpoint's `generation_config.json` into the model's directory in `~/.brahma/models`
  (next to `arch.json`) and run `brahma service restart`
- convert again with `brahma stop`, `brahma models add NAME` and `brahma start` (the conversion
  rewrites the model's files)

### The chat API

API callers use `POST /api/chat`:

| Field | Values | Notes |
|---|---|---|
| `"effort"` | `low`, `medium`, `high` or `max` | Missing means `medium` |
| `max_new`, `temperature` | Numbers | A request that sets them keeps those values (`brahma/effort.py`) |
| `"model"` | A name, slug or directory name | See [Several models on one node](#several-models-on-one-node) |
| `"privacy_mode"` | `"mesh"` | See [Privacy and trust](#privacy-and-trust) |

- The request cannot set top-p, top-k or the penalty; they always come from the model's file or
  the defaults.
- An unknown effort, a non-numeric `max_new` or `temperature`, a `temperature` that is not a
  finite number, or a `max_new` below 1 is refused with 400.
- The `done` event reports `effort`, `max_new` and `cached_tokens` (prompt tokens reused from
  the prefix cache, 0 without one). On real models the `prefill` event reports the same number as
  `cached`.

### Microphone, speaker and camera

Voice and eyes run on the machine whose `/chat` page is open, in separate host processes.

- Listening is off when the page opens. Turn it on with the mic next to Send, or tick **Start
  listening when Brahma opens** in Settings (off by default).
- Spoken replies are off too until you turn on the speaker button in the senses icons next to Send,
  or tick **Speak replies out loud** in Settings. The browser remembers the choice.
- The chat uses the microphone only while listening is on and a chat page is open and visible.
- The small network icon at the end of the same row is grey while this device is on its own and lit while others
  are linked to it. Click it for the network map, or to link a device.
- The camera stays off until you click the camera icon in the senses icons next to Send, or tick
  **Camera on while this page is open** under Camera in Settings. It then runs only while a chat
  page is open (a tab left in the background can keep it until the page closes or stops sending
  heartbeats).
- The browser remembers the camera choice, so later chat pages start the camera until you click
  the camera icon again (or untick **Camera on while this page is open** in Settings).
- The `brahma senses` commands below open them for the one command you type.

Voice and eyes are Brahma Perception, a built-in capability that is on by default. Turn either
part off in Settings (`/settings`, or `brahma open settings`) or with
`brahma capabilities disable perception.vision` or `brahma capabilities disable perception.hearing`.
The switches are saved in `~/.brahma/settings.json`. See [capabilities](capabilities.md).

### Voice

`install.sh` installs the voice packages (the `voice` extra, hash-checked from
`requirements-voice.lock`; Intel Macs have their own, `requirements-intel-mac-voice.lock`).

1. A node installed before voice joined the default install gets them with `./install.sh --upgrade`
   from the checkout, then `brahma service restart`.

2. Fetch the speech models (speech to text, text to speech, voice activity detection):

   ```bash
   brahma models add stt
   ```

   ```bash
   brahma models add tts
   ```

   ```bash
   brahma models add vad
   ```

3. On macOS 26 or later, build Apple's on-device listener (needs the Xcode command line tools).
   `brahma senses build` runs `scripts/build_ears.sh` from the checkout, so it works only with an
   editable install (`./install.sh --editable`). With the default install it stops with
   `run from a source checkout`. Without the listener the chat uses Parakeet through the browser
   microphone:

   ```bash
   brahma senses build
   ```

4. Check it:

   ```bash
   brahma senses status
   ```

`brahma senses test-mic` prints what the listener hears, and `brahma senses say TEXT` speaks a
line.

- With the `tts` model installed the default voice is Kokoro af_heart (American English). Without
  it macOS `say` speaks with the best installed Premium or Enhanced voice.
- `--voice NAME` picks another Kokoro voice (af_heart, bm_george, ...); for a macOS say voice add
  `--engine say`.
- The Voice picker in the chat's Settings chooses the voice for spoken replies (spoken replies
  are off until you turn them on; see above).

LAN members of your mesh may call this node's speech to text and text to speech. A chat whose
node has no text to speech speaks its reply through a LAN member's, so the reply text goes to
that member. The installed service never serves or sends speech to federated peers. See
[voice](voice.md).

### Eyes

Eyes need their models, a one-time download of 0.2 GB: Settings, Camera, **Add live camera**, or the command
below. Other machines of your mesh
cannot use this camera unless you set `BRAHMA_EYES_MESH=private` (see [vision](vision.md)).

```bash
brahma models add camera
```

```bash
brahma senses eyes doctor
```

### Attachments

Attachments (the **+** menu, drag and drop, or paste) are converted to text on the chat's node;
the file bytes do not leave it.

- Text, code, Office files and PDFs with a text layer work out of the box.
- Image descriptions and transcripts of recordings need an optional model (`brahma models add vision`,
  `brahma models add audio`).

See [attachments](attachments.md).

### Connectors

Connectors (MCP) attach read-only context from a connector to a message. The catalog is a
curated list; connectors that use a remote service send data off this machine.

```bash
brahma connectors catalog
```

```bash
brahma connectors add <id>
```

```bash
brahma open connectors
```

In the chat, name the service in your message, or pick it under **+** > **Connectors**. Brahma chooses the
tools it needs, and what they return reaches the model marked as untrusted data. See [connectors](connectors.md).

**Bring your Claude chats.** `brahma import claude EXPORT.zip` imports your claude.ai data export,
and `brahma import claude --code` imports this machine's Claude Code sessions. Together they bring the
chats, project instructions, memories and `CLAUDE.md` files. Add `--dry-run` to see the counts
first; it writes nothing. Importing again updates the same chats, but a chat you continued in
Brahma after importing it is left as it is. See [import](import.md).

**Use Brahma from Claude** (MCP server). `brahma mcp serve` lets Claude Code and Claude Desktop
use this node over MCP on stdio; the Claude app starts it, and nothing listens on a port. For
Claude Code:

```bash
claude mcp add brahma -- brahma mcp serve
```

Add `--scope user` (`claude mcp add --scope user brahma -- brahma mcp serve`) to use it in every
project. For Claude Desktop, add
`"brahma": {"command": "<full path from which brahma>", "args": ["mcp", "serve"]}` under
`mcpServers` in `claude_desktop_config.json` and restart it. The tools are `search_chats`,
`get_chat`, `save_note`, `save_chat` (into the group **Saved from Claude**) and `ask`. `ask`
runs a prompt on this node's model, so the node must be running (`brahma run` or the service),
and it always runs in private mode. See [mcp-server](mcp-server.md).

## Add a second machine

Install Brahma on the other machine. Nodes on one network form a mesh by themselves
([how](#meshes-that-form-by-themselves)). To join by hand instead (for example with `--lan-auto off`):

1. On the first machine, print the mesh key (the node must listen on the LAN, which is the default
   for new installs; an older `--local-only` install needs `brahma init --lan`, then
   `brahma service restart`):

   ```bash
   brahma key
   ```

2. On the other machine, after `./install.sh --no-service`:

   ```bash
   brahma join <key>
   ```

   ```bash
   brahma service install
   ```

Nothing else needs to be copied between machines. Experts rebalance onto the new node, which
adds both compute and expert cache.

### Meshes that form by themselves

Every node on the LAN sends a signed hello (UDP multicast, port 47104) every few seconds. When two
nodes in different meshes hear each other, the node with the lower key connects to the other's
TCP 47105 and they handshake:

- Each proves it holds its node key (Ed25519). The two agree a session key (X25519). Each commits
  to its share before seeing the other's, so neither side can steer the code.
- If each node finds the other's key in its own Mybrahma account's device list, they merge at once.
  Both sides must agree: one node claiming it is not enough.
- Otherwise both nodes show a request with the same 6-digit code for 10 minutes. It goes ahead only
  when the owner of each node approves it on that node. A denial on either node ends it, and the
  refused node can't ask again for a day. A request nobody answers expires and is not asked
  again for an hour. A node holds at most 4 open requests.
- If one of the two is activated and the other is not, the same approvals add the new one to the
  Mybrahma account. No key to type and no link to paste.
- On a merge, the mesh with more machines keeps its key (on a tie, the activated node's, else the lower node key). It sends
  the key to the other node over the session. That node saves it and restarts once, about 30 s
  later. Its experts and chats stay on it.
- If the two machines run different models, the request says so. They can join, but they share no
  experts: each keeps answering with its own model, at its own speed. To share the work, switch one to the
  other's model (the model menu in the chat page).

```bash
brahma lan                  # this node's mesh, open requests and their codes, recent outcomes
brahma lan approve ID       # or: brahma lan deny ID
brahma lan auto off         # stop joining by itself (then: brahma service restart)
```

In the app, open Settings > Devices on your Wi-Fi on one device, or the activation screen on a new one.
It lists the Brahma devices it finds. Press Link, check that both screens show the same code, and approve
on both. The switch "Let other devices find this one" hides a device from the others' searches.
Requests appear there by themselves too, with Approve and Refuse. Only the node's owner can answer them; a signed-in team member cannot.

`brahma lan` and the same Settings section also show how many hellos this node sent, how many it
heard from other machines, and the last error sending one, with what it means. On macOS, errno 65
(`No route to host`) means the app has no Local Network access. When the node has sent hellos for
3 minutes and heard none, they say the router may block multicast and how to add a machine by its
address. The node log warns about a failed send the first time and whenever the error changes.

The automatic mesh needs the node on its LAN address. A `--local-only` node and a node started with
`--lan-auto off` do neither, and a node set up before the search was the default keeps its old setting.
Settings > Devices on your Wi-Fi then offers **Turn on**, which does what `brahma init --lan` does and
restarts Mybrahma. On macOS the app asks for Local Network permission the first time.

#### If your router blocks multicast

Some home routers and mesh Wi-Fi systems (TP-Link Deco, for one) drop multicast between their
clients, so the hellos never arrive. Plain connections between the machines still work. Add each
machine by its IP address, on both machines:

```bash
brahma lan peer add 192.168.68.76     # on this machine: the other machine's address
brahma lan peer add 192.168.68.63     # on the other machine: this one's
brahma lan peer list                  # or: brahma lan peer remove IP
```

The node then sends its hello, and after a merge its mesh beacons, to those addresses too. Joining
works as before: the same handshake, code and approvals. Only LAN addresses are taken (private,
loopback and link-local IPv4), as for hellos. The list lives in `config.json` (`beacon_peers`). A
running node takes the new list at once; `brahma init` and `brahma join` keep it. `brahma lan` and
the Settings page show it.

Without a terminal (the Mybrahma app has no `brahma` command): open Settings > Machines on this
network, type the other machine's IP address under "Add a machine by IP address" and press Add,
then do the same on the other machine with this one's address. Remove takes one off. The form uses
the same rule as `brahma lan peer add|remove` and writes the same `config.json`; the hellos count
and the router hint show beside the list.

### How LAN nodes find and trust each other

- The nodes find each other by multicast on the LAN. They ignore beacons not signed with the
  key, so neighbours' meshes stay separate.
- The same key secures the LAN port (TCP 47101) with mutual TLS: traffic between nodes is
  encrypted, and only machines that hold the key can call the port.
- The machines' clocks must be within 60 s of each other. A beacon from a clock further off is
  refused once both clocks are set. A machine whose clock
  is not set yet (before 2024, such as a Pi before NTP) is still heard.
- Anyone with the key is a full member of the mesh, so keep it private.
- If another program holds a node's LAN port, the node listens on a free port instead and logs
  `LAN port N is in use by another program: listening on M instead (peers learn it from this node's beacon)`. The other nodes learn the new port from its
  beacon.

### Co-activation placement

Once the mesh has routed about 2,000 tokens, the coordinator also moves experts that the model
picks together for the same token onto the same machine. So a token's experts sit on fewer
machines.

- It checks every 2 minutes (and soon after a machine joins or leaves) and moves a few experts at
  a time in the background while chats run.
- Each plan moves at most a quarter of the experts, so the full effect takes several plans.
- Experts move only between machines that are reached with the same wire encoding, so the text of
  a reply does not change.
- A node records only which experts were chosen (expert ids, no token ids, text or tensors). The
  coordinator collects these counts only from your own trusted LAN machines, and experts on
  federated or public peers are not moved by it.
- It keeps the merged counts as facts in the mesh's graph store, so a restarted coordinator plans
  from them.
- A machine whose calls are much slower than those of the machines it shares experts with holds
  fewer experts.
- With board placement (an installed node uses it once internet peers are configured), layers
  also move away from a zone whose links slow down, and back once they recover.

To turn these off, start the node with `python -m brahma.node` and one of these flags:

| Flag | Where | What it stops |
|---|---|---|
| `--graph-placement off` | On the coordinator | Co-activation moves |
| `--link-adapt off` | On the coordinator | Zone moves on link changes |
| `--routing-stats off` | On each node | Recording |

`brahma init` has no option for them and `config.json` has no key, so the installed service always
runs them on.

### Networks without multicast

On a home network, use `brahma lan peer add IP` on each machine
([above](#if-your-router-blocks-multicast)). Where the network has no multicast (cloud VPCs, some
VLANs) and nodes run without `brahma run`, start each node with
`python -m brahma.node` and list every other node's address. Use `--beacon-peer` (repeatable) or
`BRAHMA_BEACON_PEERS` (comma- or space-separated), for example
`BRAHMA_BEACON_PEERS=10.0.1.11,10.0.2.12`. `node_cmd` in `bench/aws/run.py`
builds a complete command line for an EC2 mesh.

- The node then also sends the beacon it multicasts by unicast to each listed address, every
  beacon interval (0.5 s by default).
- Names are resolved once at start, so restart the node after an address changes.

Open these ports between the hosts:

| Traffic | Meshes set up with `brahma init` | `python -m brahma.node` |
|---|---|---|
| UDP, the beacon port | 47100 | `BRAHMA_MCAST_PORT`, default 45007 |
| TCP, the node port | 47101 | `--port` |

A node whose port is taken moves to a free one (see above), which a firewall rule for the fixed
number does not cover. Free the port, or choose another (`--port` on `python -m brahma.node`, or
`brahma init --port` and `brahma service restart`) and open that one.

`brahma run` started by hand in a shell also reads `BRAHMA_BEACON_PEERS` from its environment.
But `brahma init` has no option for it, it is not a `config.json` key, and the login service does
not pass it, so an installed service node cannot use it yet.

### When a machine leaves or goes quiet

- A node that shuts down tells the others: it sends a signed leaving beacon, and its LAN peers
  drop it immediately (`peer N left the mesh`).
- A LAN machine that is busy or briefly silent (no beacon for 3 beacon intervals, 1.5 s) stays in
  the mesh while any other node still hears it. Once nobody does, it is suspect, and it leaves 3 s
  later unless it is heard again.
- A machine whose lease renewals lapse, or that leaves the membership, becomes suspect at the
  coordinator. The coordinator takes it off every expert that has another live copy, but keeps
  the experts that only it holds in use for 15 s.
- If the machine comes back in that time, nothing moves and no weights are copied. If it does
  not, or if the coordinator's probe finds the process gone on a LAN host, those experts are
  re-homed to other machines.

Both times can be set on `python -m brahma.node`. Neither is in `brahma init` or `config.json`.

| Flag | Default | Who uses it | What it sets |
|---|---|---|---|
| `--lease-hold SECONDS` | 15 | Only the coordinator | The hold on sole copies |
| `--beacon-suspect SECONDS` | 2 x the beacon window, 3 s | Each node uses its own | How long a silent LAN peer stays as suspect |

Update every node of a mesh together. A node below protocol 3.2 (before 0.4.0) is refused.

## Join a machine over the internet (allowlisted peers)

A machine outside the LAN joins by key, one allowlisted pair at a time.

1. On the coordinator, give the name or IP address that peers can reach. Optionally add
   `--zone <label>` and `--federation-port <port>` (default 47102):

   ```bash
   brahma init --lan --public-host <name or IP>
   ```

2. On the remote machine, join as a member:

   ```bash
   brahma join <mesh key>
   ```

3. On each machine, print its public key, node id and ring id. It also prints the
   `brahma peer add` line to run on the other side. That line uses the `--public-host` address,
   or the LAN address if none is set. Peers dial the address you give `brahma peer add`, so
   replace it with one the other side can reach:

   ```bash
   brahma id
   ```

4. On both sides, add the other machine. The ring id is needed only for older configs whose node
   id is not derived from the key:

   ```bash
   brahma peer add <their-host>:47102 <their-key> [<their ring id>]
   ```

5. On the member, add the coordinator as trusted, or the member won't follow it (a remote peer's
   claim to be a coordinator counts only from a peer you trust):

   ```bash
   brahma peer add <coordinator-host>:47102 <coordinator-key> --trusted
   ```

6. Check the list:

   ```bash
   brahma peer list
   ```

7. The first peer opens the federation port only after a restart:

   ```bash
   brahma service restart
   ```

To remove a peer (its sessions end at once; it leaves the mesh within 40 s):

```bash
brahma peer remove <their-key>
```

Things to know:

* Both machines must be able to dial each other on the federation port (TCP 47102 by
  default), or one of them must register at a relay (`brahma init --relay-via`, see
  [federation.md](federation.md#p2-discovery-and-reach)). There is no UDP hole punching.
* With several LAN nodes, allowlist the internet peer on each of them and each of them on
  the internet peer. A federated peer joins the view only once every other member holds
  sessions with it both ways.
* Once peers are configured, placement becomes board- and zone-aware after the restart.
* A peer you have not marked trusted gets a share of experts no larger than the largest machine
  you run (this node, your LAN members or a trusted peer) would get, whatever capacity it claims.
  A public peer (added with `--public`, one whose own record says public, or any untrusted peer
  while this node is in the public pool) is scaled by probation instead.
* Update both machines of a federated link together. A node below protocol 3.2 (before 0.4.0) is
  refused.

See [federation](federation.md#p1-implementation) (P1) for the protocol and its limits.

## Privacy and trust

Every request runs in one of two modes:

| Mode | Which machines compute it |
|---|---|
| `private` (the chat's default) | Only trusted machines: this node, your LAN members, and allowlisted peers you mark trusted |
| `mesh` | Untrusted peers may compute middle layers. One operator (a key, or a /24 network) receives at most half of each step's routed rows by default |

An allowlisted peer is not trusted unless you mark it:

```bash
brahma peer add <their-host>:47102 <their-key> --trusted
```

```bash
brahma peer trust <their-key>
```

`brahma peer untrust <their-key>` reverses it. The experts of the first and last layer are
placed on trusted nodes.

The chat page has no mode switch: a chat request is `private` unless its body sets
`"privacy_mode": "mesh"` (`POST /api/chat`). Each chat reply shows a privacy badge with the mode
and, in mesh mode, each outside operator's share.

| `config.json` key | Default | What it does |
|---|---|---|
| `trusted_edge_layers` | 1 | Layers at each end placed on trusted nodes |
| `max_operator_share` | 0.5 | Largest share of routed rows one operator receives |
| `privacy_default` | | Sets the mode only for requests to the node's Control API that name none, not for the chat |

See [federation](federation.md#privacy-model).

Generation requests (`/image`, `/video`, `/music`, `/speak`; [generation](generation.md)) never
go to an untrusted machine in either mode, and by default not to any other machine:
`generate_service` is `local` until you set it to `trusted`.

Knowledge from chats (on by default; [knowledge](knowledge.md)):

- The node reads facts out of each of your finished replies and the prompt's documents into a local
  store. Turn it off, or forget them all, in Settings under "What Brahma learns from your chats".
- `brahma knowledge stats|query|forget` shows or deletes them, and `~/.brahma/knowledge` holds
  your own ontology and rules.
- The facts stay on this machine: no network operation reads them and telemetry carries only
  counts.

Feature-use counts (activated Mybrahma nodes only; mybrahma-node):

- A node activated with `brahma activate` or `brahma pair` counts how many times each feature is
  used, by name only: dashboard pages and actions (chat, explore, live view, network and others),
  CLI commands and MCP tool calls. Polling and static files are not counted.
- Counts are never prompts, replies, files or paths.
- Each heartbeat sends the next batch of counts (at most 64 KB of uses; a larger backlog goes out
  over several heartbeats), and the node deletes the batch once the mothership accepts it.
- The production mothership address is not built in yet, so a node sends heartbeats only to a
  mothership you set yourself (`--url`, `mybrahma_url` or `BRAHMA_MYBRAHMA_URL`;
  mybrahma-node).
- Counts are on by default. `brahma telemetry off` stops them and deletes counts not yet sent
  (`config.json` `"usage_stats": false`, kept when you re-run `brahma init`). `brahma telemetry on`
  turns them back on and `brahma telemetry status` shows which is set.
- A device that is unpaired or evicted deletes its unsent counts when it learns of it, so they
  are never sent under another account.
- The heartbeat itself keeps running when counts are off, since it renews the node certificate.
- A node that was never activated, such as a plain `install.sh` node, counts nothing.

```bash
brahma telemetry off
```

## Share the chat with a team (optional)

Off by default: the chat and dashboard answer only on 127.0.0.1. A node can also serve its chat
over HTTPS at a public address, next to the 127.0.0.1 dashboard, which does not change. Everyone
who reaches it that way signs in with a passkey, or with Google or Microsoft once those are set
up. Each account is an **owner** or a **member**.

1. Serve the chat with the node's own certificate. `--listen` defaults to `0.0.0.0:8443`:

   ```bash
   brahma remote enable --public-url https://brahma.example.com --tls-cert fullchain.pem --tls-key privkey.pem
   ```

   Or, when a reverse proxy holds the certificate, pass `--behind-proxy` instead of the two TLS
   options. The node then listens on `127.0.0.1:8443` unless `--listen` says otherwise.

2. Make the first owner's invite (one-time, valid 7 days by default, `--days` up to 30):

   ```bash
   brahma remote invite --role owner
   ```

3. Restart the node:

   ```bash
   brahma stop && brahma start
   ```

   `brahma logs` then shows `serving the chat to a team at <url> (sign-in required)`.

4. Open the link the invite printed (`<public url>/auth/invite/<token>`) on the device you will
   sign in from.

Invites default to `--role member`. What members get:

- the chat and their own saved chats only
- no camera, microphone (spoken input or room listening), spoken replies or connectors
- their prompts and replies are hidden from the live view

Over the team address the camera, listening and connectors refuse owners too; use them on the
machine itself.

The team page (invites, roles, removal, sign-in methods) is for owners. On the machine itself it
works at http://127.0.0.1:8077/team (the default dashboard port) without signing in. From the
command line:

- `brahma remote users` lists accounts.
- `brahma remote role <id> owner|member` changes a role.
- `brahma remote remove <id>` removes an account.
- The last owner cannot be made a member or removed.
- `brahma remote google` and `brahma remote microsoft` set up those sign-ins.

SAML single sign-on and wallet sign-in need a commercial license (`brahma license status`); this
build accepts none yet. See [sign-in](sign-in.md).

## Public pool (optional)

Off by default. A node that opts in publishes a signed record and can be found by other public
nodes. Records grant no access, so joining your mesh or sending it work still needs
`brahma peer add` on both sides.

1. No public seeds are run or shipped yet, so give one with `--seed KEY@IP:PORT` (repeatable) or
   the `BRAHMA_SEEDS` environment variable:

   ```bash
   brahma join --public --seed <seed key>@<seed IP>:47102
   ```

2. Restart:

   ```bash
   brahma service restart
   ```

A node with an open port can relay for nodes behind NAT (`brahma init --relay-port 47103`). A
node behind NAT registers at one with `brahma init --relay-via <relay key>@<relay IP>:47103`.
TLS runs end to end through the relay. There is no UDP hole punching.

To leave the pool:

```bash
brahma init --private
```

To allowlist a stranger found in the pool, add it with
`brahma peer add <their-host>:47102 <their-key> --public`. It starts on probation, and board
placement caps it per layer: one key at most 25% of a layer's experts, one /24 at most 50%. See
[federation](federation.md#p2-discovery-and-reach).

## Hedged expert calls (optional)

Expert calls are hedged by default. When an expert has a second live copy (a clone of a hot
expert, or a replica on another machine) and one host's reply runs past its learned reply time,
the request is also sent to the other copy and the first answer wins. Placement normally gives
each expert one host, so it never fires on a single node. It covers the real-model path only.

The node that `brahma init` sets up always runs with hedging on: `brahma init` has no flag for
it, and `~/.brahma/config.json` has no key for it. The only switch is `--hedge off` on a node you
start yourself with `python -m brahma.node` (next to its other arguments, such as the required
`--node-id`).

The counters show in node telemetry as `hedging` (`batches`, `hedges`, `hedge_wins`,
`cancelled`, `prior_deadlines`, and `reply_ms` per host). `prior_deadlines` counts the hedge
deadlines computed from a predicted reply time rather than a host's own reply history (each
deadline lookup, not each hedge sent). On a mesh where the latency model is active (see
[Learned latency model](#learned-latency-model)), a host with no reply history yet can be hedged
from its first call using its predicted reply time. Its own history replaces the prediction once
it has one.

To give every expert a second copy, start the coordinator with `--expert-replicas 2` (or set
`"expert_replicas": 2` in `~/.brahma/config.json` and restart the service). Copies go only to LAN
machines whose RAM has room.

| Setup | Result | Compared with |
|---|---|---|
| One Mac with a deliberately slowed second node, `--expert-replicas 2` | p95 per-token latency about 65 ms | 265 ms |

It has not been measured across real machines.

### Hot-expert copies (optional)

Some experts fire on at least half of a layer's tokens. Start every node of the mesh with
`--hot-expert-copies 3` (or set `"hot_expert_copies": 3` in each node's `~/.brahma/config.json`
and restart the service) to give those experts three copies on LAN machines whose RAM has room.
Answers do not change. It is off by default (1). The copies appear once the mesh has seen a
couple of thousand tokens.

Measured on Granite 3.1 1B-A400M on AWS, with 3 copies
(results):

| Workload | 8 machines | 24 machines |
|---|---|---|
| First token on an 8,000-token prompt (22 Nov; not seen on 24 Nov) | 112.6 to 74.6 s | 91.6 to 68.9 s |
| 2 chats on every machine, tokens/s | 81.2 to 78.8 | 181.3 to 210.8 |
| 16 chats through one machine, tokens/s | 27.4 to 24.4 | 27.1 to 24.2 |

A second test on 24 November, 7 c7g machines on code with the prompt-pass changes of 0.5.1130b,
found no long-prompt gain: the first token of an 8,000-token prompt took 30.8 s with hot copies
against 30.1 s without, and of a 4,000-token prompt 13.3 s against 12.2 s (raw runs
`bench/aws/results/ghl-7-*`, PR #254). The long-prompt row above no longer applies.

Turn it on only for a large mesh where chats start on every machine (the 24-machine row, not
measured again). Leave it off when many chats enter through one machine: they got 11% slower and
their slowest tokens much slower. The extra copies took 222 MiB across the mesh.

The 22 November long-prompt gain came from cutting one prompt's rows for a busy expert across its
copies. A node cuts them when it runs the Rust kernels at FP32, FP16 or BF16, the Linux default.
Setting `BRAHMA_NATIVE_GEMM_ROWS` to `auto` or a row count hands large calls to BLAS and stops the
cut ([node-operators.md](node-operators.md#cpu)). Nodes on Accelerate, MLX or INT8 never cut them.

## Phones and tablets (optional)

A paired phone or tablet can hold some of this node's experts and compute them. It connects out
to the node. The node stays the host and computes an expert itself whenever the device is slow or
gone. It needs a node set up with `brahma init --lan`, the default for new nodes.

### Pair a device

The quickest way is the Settings page: under Phones and tablets, click **Add a phone or tablet**. It
shows a QR code. Scan it with the device's camera, on the same Wi-Fi, and open it in the browser.
Nothing to install: the page serves while the tab is on screen. The first pair opens the devices port
on the running node and saves it in `config.json`, so there is nothing to restart.

From a terminal:

1. Pair a device. This prints a QR code for the browser page, its address, and a
   `brahma-attach://` link for the iPhone, iPad and Android apps:

   ```bash
   brahma device pair --name "Galaxy Tab"
   ```

2. The first pair turns on the devices port in `config.json`. Restart the node to open it:

   ```bash
   brahma service restart
   ```

3. Check the list:

   ```bash
   brahma device list
   ```

The link holds the device's key, so keep it on your own screen.

| Option | Default | What it does |
|---|---|---|
| `--host H` | The LAN host in `~/.brahma/config.json` for a node set up with `--lan`, else this machine's LAN IP | The address the device uses to reach this node |
| `--port P` | `devices_port` from `config.json`, else 47180 | The port in the link. It is written to `config.json` only by the first pair, so once `devices_port` is set, change the port there rather than with `--port` |

Pairing uses the mesh key from `config.json`, or `BRAHMA_CLUSTER_KEY` when the config has none, to
derive the device key. Without a mesh key it uses a random secret kept in
`~/.brahma/devices.json`. A device paired before the mesh key changed must be paired again.

Re-running `brahma init` does not keep `devices_port`: add `"devices_port": 47180` back to
`~/.brahma/config.json` (or pair once more) and restart the node.

A revoked device that is connected is closed within a few seconds:

```bash
brahma device revoke <id>
```

### The apps

The Android app for phones and tablets is in `devices/android` (see its
[README](../devices/android/README.md)). It builds a debug APK that you install with `adb`.

- The debug APK has run on five Google Pixel devices (four phones, one tablet) on AWS Device
  Farm, paired over the internet with a parent on EC2.
- Those runs used the debug APK's unattended automation entry for device farms with its
  debug-only `allow_public` override. Otherwise the app refuses a parent on a public address (see
  the Android README and `bench/devicefarm`).
- It has not been run on the same Wi-Fi as its parent or on your own phone over `adb`.

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| Five Pixels in us-west-2 attached to a two-node mesh in us-east-1, 2026-11-15 rerun on the current code | Granite | One chat 5.6 tokens/s; four chats at once 10.1, with the same text | 5.7 and 10.2 for the two nodes alone | `bench/aws/results/r4-farm-granite.json` |
| The same setup (100 experts each), 2026-11-14, older code | Granite | One chat 0.9; four chats 6.2 | 6.3 and 7.7 | `bench/aws/results/farm-granite-2-v2.json` |

The rerun used the same regions, so the cross-region round trip alone does not explain that
one-chat drop. Tokens/s with phones on the same Wi-Fi as their parent is not measured yet.

The iPhone and iPad app is in `devices/apple` (see its [README](../devices/apple/README.md)). It
has not been compiled yet, because that needs Xcode. Status and measured numbers for both are in
[devices.md](devices.md).

### Try the protocol from another computer

Install the `devices` extra there and run the Python reference device. It asks for the link
without echoing it, or reads `BRAHMA_DEVICE_LINK`:

```bash
brahma device run --budget-mb 2048
```

| Option | Default | What it does |
|---|---|---|
| `--budget-mb` | A quarter of RAM, at most 4 GB | The device gives its FP16 expert weights half of it, because it keeps them in memory as FP32 |
| `--max-inflight` | 2 | How many calls it computes at once |

It stops when the parent revokes or refuses it, and otherwise reconnects with backoff when the
connection drops. The protocol is in [attach-protocol.md](attach-protocol.md).

## Performance options (optional)

These options live in `~/.brahma/config.json`. Run `brahma service restart` after a change.

### Config keys

`~/.brahma/config.json` accepts `local_fast_path` (on by default) and `expert_replicas` (1).
They are passed to the node only when present, so leave them out to keep the defaults.

| Key | Default | Values |
|---|---|---|
| `local_fast_path` | on | `"on"` or `"off"` (or `true`/`false`) |
| `expert_replicas` | 1 | A whole number from 1 to 8 |

Any other value stops the node at start with a message naming the key.

The `batch_window_ms`, `prefetch` and `expert_mmap` keys were removed in this version. All three
were off by default. When re-measured, the batch window made no difference, and prefetch and
memory-mapped experts were slower with one chat (prototype.md). If they are still
in `config.json` they are ignored, with no error, and `brahma init` drops them.

Newer keys work the same way: `precision_mode`, `expert_precision`, `dense_precision`,
`wire_policy`, `torch_threads`, `expert_parallel`, `inline_compute`, `far_ms`, `replica_zones`,
`hot_expert_copies` (see [Hot-expert copies](#hot-expert-copies-optional)), `max_sessions`,
`decode_batch`, `prefill_compress`, `prefill_compress_links`, `kernel_files`, `native_kernels`
(`auto`, the default, `on` or `off`), `gpu` (`auto`, `cpu` or a device), `dense_threads`, `step_threads`, `speculate`,
`mtp`, `speculate_chats`,
`prefix_cache_mb`, `latency_model`, `read_ahead`, `prompt_chunk_ms`,
`chat_placement`, `token_routes`, `token_routes_mb`, `knowledge`,
`knowledge_extractor`, `load_fallback`, `fallback_wait_ms` (see
[Several models on one node](#several-models-on-one-node)). `"precision_mode": "full"` runs
everything at FP32.

Co-activation placement and link adaptation (`--graph-placement`, `--link-adapt`,
`--routing-stats`) are not `config.json` keys; see
[Co-activation placement](#co-activation-placement).

### Learned latency model

`latency_model` takes `"auto"` (the default), `"on"` or `"off"`. It is a small learned model of
call latency to each peer, trained only on round trips this node timed itself.

- In `auto` it trains only on meshes of more than 24 machines. Meshes of 24 machines or fewer are
  unchanged in `auto`.
- Its predictions are used for LAN routing and hedging only while at least 5 peers have been timed
  and, on held-out timed peers, the model's median error is at most 50% and at most 0.8 times the
  fixed board estimates' error.
- `"on"` trains at any mesh size (the same accuracy check applies), and `"off"` never trains.
- Node telemetry shows it as `latency_model` (`active`, `holdout_err`, `const_err`, among
  others).
- It has been checked only on synthetic meshes in the tests, not measured on a real mesh of that
  size.

### Dense precision and threads

| Key | Default | Values | What it covers |
|---|---|---|---|
| `dense_precision` | `auto`: `q8_0` for MiniCPM5, `fp32` for every other model | `auto`, `fp32`, `q8_0`, `bf16` or `int8` | The attention projections, the LM head, and the shared expert and dense MLP blocks. Norms, the router, the shared-expert gate and residuals stay FP32 |
| `dense_threads` | 0 = auto: this machine's cores, performance cores on Apple Silicon, less one above two | A whole number 0 to 64 | The threads the chat's node uses for attention and the shared/dense layers on prompt passes of 128 tokens or more. Replies and shorter prompt passes keep `torch_threads` |
| `step_threads` | 0 = auto: `dense_threads`' count when it measures faster at start, as it does for large models | A whole number 0 to 64 | The threads the chat's node uses for attention, the shared/dense layers and the LM head on each reply token. Small models keep `torch_threads` |
| `torch_threads` | 1 (0 = this machine's cores, performance cores on Apple Silicon, less one above two) | A whole number 0 to 64 | The intra-op threads per matmul, and now also the threads of the native INT8 and FP16 expert kernels in `brahma/qkern.py` (before, its INT8 experts always ran on one thread) |

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| One process on a shared Apple M4 Max, a 1,128-token prompt, medians of three rounds, `dense_threads` auto (11 threads) | Granite 3.1 1B-A400M | First token in about 0.9 s, same greedy text | About 1.2 s without the extra threads; about 2.1 s before this version's other prompt-pass changes | prototype.md |
| Apple M4 Max, `torch_threads` 4 | Qwen1.5-MoE, one INT8 expert row | 0.086 ms | 0.146 ms before | `bench/expert_rows.py` |

With more than one thread INT8 expert calls can get faster. Long prompt passes with more than
about 16 x sqrt(threads) rows per expert (16 at one thread, 32 at four) take a faster FP32 path at
INT8. The expert's weights are dequantized to FP32 and multiplied with the unquantized FP32
activations by BLAS. That is closer to FP32 than the integer kernel but not bit for bit it.
Native FP16 calls above that count widen their weights to FP32 the same way.

Two overrides have no `config.json` key and are read only from the node process's environment:

| Variable | Default | What it does |
|---|---|---|
| `BRAHMA_FP16_KERNEL` | `auto`, which times the native and torch FP16 kernels | `native` or `torch` forces one; without the native library it is always torch |
| `BRAHMA_Q8_GEMM_ROWS` | 16 | The row count at one thread above which INT8 and native FP16 expert calls take the FP32 path. 0 sends every call there except a batched decode step's rows, which keep the exact kernel |

### Batched decoding

`decode_batch` (on by default, `"on"` or `"off"`) steps concurrent chats through each layer
together without changing any chat's text.

- A chat decoding alone runs the same decode code as a batched one, so its text is the same
  either way.
- It applies to chats decoding at the same time on this node; a lone chat may speculate instead
  (see [`speculate`](#speculative-decoding)).
- A chat decodes alone while an explorer page is open (it records each token's activity).
- To turn it off, set `"decode_batch": "off"` and run `brahma service restart`.
- Node telemetry shows the counters as `performance.decode_batch` (`on`, `steps`,
  `batched_steps`, `max_rows`, `mean_rows`, `decoding`). See
  [architecture](architecture.md#7-compute-on-a-node).

### Rust fan-out and brahma-expertd

With other machines in the mesh, an installed node sends each layer's expert calls for them
through the Rust fan-out in `brahma._native`, which `install.sh` builds. Only an emulated node
(`python -m brahma.node` without `--no-emulate`) calls and serves in Python.

- Work receipts, spot checks and privacy accounting are booked from what the fan-out returns
  (see [Work receipts](#work-receipts)).
- The node's own experts stay on the in-process path while `local_fast_path` is on (the default).
- It also serves other machines' calls from a brahma-expertd child process
  (`--expert-server auto`, the default). `install.sh` builds it into `~/.brahma/venv/bin`;
  `BRAHMA_EXPERTD` points the node at another binary.
- A node with its devices port open for phones and tablets (`--devices-port`, which the first
  `brahma device pair` turns on) serves through brahma-expertd too; the child passes a device's
  experts to the node, which sends them on to the device.
- Both are node flags with no `config.json` key and no `brahma init` setting.
- Without them the node calls and serves experts in Python and logs why (see
  [Troubleshooting](#troubleshooting)).
- Prompt passes and reply steps both go to brahma-expertd.

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| Three node processes on one Apple M4 Max, `auto` | Granite 3.1 1B-A400M | 34.2 tokens/s with one chat, 66.6 with four, same greedy text | 20.0 and 43.8 for the all-Python layout | prototype.md |
| One node on the same Mac, `auto` | Granite 3.1 1B-A400M | Level | All-Python | same |
| AWS round 6 (2026-11-17), one c7g.2xlarge, `auto` | | Matched all-Python | All-Python | `bench/aws/round6/README.md` |
| Round 6, one entry node on 8 and 24 nodes | | 40-67% more tokens/s | All-Python | same |
| Round 6, four chats on every node | | 3.4x (8 nodes, 127.4 tokens/s) and 4.5x (24 nodes, 329.1) the all-Python total, same text | All-Python | same |
| AWS round 7 (17-18 November), 8 Graviton3 machines, the defaults | Granite | 12.8 tokens/s for one chat, 117.3 in total with four chats on every machine | 8.2 and 43.7 all-Python | |
| Round 7, a 1,700-token prompt on 8 machines, after prompt passes moved to the node's own port | Granite | 10.4 s | 41-49 s before; 8.9 s all-Python | |
| 8 AWS machines, 18 November, long prompts, brahma-expertd and the Rust fan-out, with prompt passes still going to brahma-expertd | | First token in 33 to 34 s at 4,116 tokens and 109 to 110 s at 8,217; replies at 4,116 tokens at 91 to 92 ms per token | Python serving: 31 to 33 s, 114 to 116 s; 107 to 118 ms | performance.md |

A brahma-expertd built before PR #128 (which admits a batch's experts together) took 4 to 6 times
as long as Python serving to the first token at 4,116 tokens and about twice as long at 8,217. So
rebuild it after updating (`cargo build --release` in `native/`), because `install.sh` does not
build it. It has not been measured across regions or with federated peers.

### Speculative decoding

`speculate` (on by default, `"on"` or `"off"`, or `true`/`false`) lets a chat decoding alone on
its node produce several tokens per round of expert calls. This works when its reply repeats text
from its prompt or earlier reply (quotes, code, names, lists, documents). In free text it rarely
finds a match, so most steps stay ordinary one-token steps.

- Greedy (temperature 0) text is identical with it on or off.
- Sampled chats keep the same token distribution, but the same seed gives different text than
  with it off. For seeded text that matches earlier versions, set `"speculate": "off"`.
- `speculate_chats` (default 1, a whole number 0 to 64, where 0 counts as 1) is how many chats
  may be active on the node for it to apply (a chat still reading its prompt counts). With more,
  each step makes one token, batched with the other chats when `decode_batch` is on.
- It does not apply while an explorer page is open (the activity probe).
- Qwen4 models can bring a small part of their own that guesses the next words of any text (`mtp`, `"auto"` by
  default). The node times it against plain decoding and uses it where it is faster. `"off"` saves its memory.
  The text is the same either way.
- Run `brahma service restart` after a change.
- Node telemetry shows `performance.speculate` (`on`, `chats`, `passes`, `plain_steps`,
  `drafted`, `accepted`, `acceptance`, `tokens_per_pass`, `draft_lengths`). See
  [architecture](architecture.md#7-compute-on-a-node).

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| Three node processes on one Apple M4 Max, one chat, greedy, 64 tokens, loopback, replies that repeat their context | Granite 3.1 1B-A400M | 25.3-25.7 tokens/s | 18.6-20.9 | `bench/results/speculate-local-2026-11-16` |
| Same, with 5 ms added to each expert call to two of the three nodes | Granite 3.1 1B-A400M | Median 110-116 ms per token | 194-198 ms | same |
| Same, short free-text answers, loopback | Granite 3.1 1B-A400M | Unchanged (20.0-21.1 tokens/s) | | same |

The greedy text was the same with it on and off in every run. It has not been measured on a real
network.

### Kernel files

`kernel_files` (on by default, `"on"` or `"off"`) applies to a node with FP32, INT8 or ggml
(q8_0, q6_k, q5_k, q4_k) expert kernels. After it has built an FP32 or INT8 kernel twice, or a ggml
kernel once (quantizing costs far more than the write), the node keeps a ready-built copy on disk
next to the expert file, so later loads of that expert are one read.

A model can ship its ggml kernels, so no node quantizes an expert on its miss path:

```bash
brahma quantize qwen3-235b --format q4_k     # every core; writes experts/<eid>.q4_k.kernel
```

A node running that format reads the shipped file when it was built from the node's expert file
(the release digest and size it records). A node that checks a signed release uses a shipped
file only when the release lists it, so sign the model again after quantizing
(`brahma release sign`); an unlisted file is skipped and the node builds from the expert file.

| Setup | One Qwen3-235B expert (4096 x 1536) | Build q4_k from the FP16 file | Read the q4_k kernel file | Source |
|---|---|---|---|---|
| Linux x86-64 container, 1 thread | 10.6 MB at q4_k | 1.43 s | 1.7 ms | timed 6 Dec 2026 with `kernels.ExpertKernel` on random FP16 weights |

| Setup | Model | FP32 miss that reads the kernel file | First and second misses (build from the expert file) | Miss on the torch.save files of earlier versions | Source |
|---|---|---|---|---|---|
| `bench/expert_load.py` on an Apple M4 Max (torch 2.15, 1 thread, medians over two runs) | One Qwen1.5-MoE expert | 1.8-2.0 ms | 6.4-7.7 ms | 6.3-6.6 ms | `bench/results/expert-load-2026-11-16.txt` |

The cost is disk: up to twice the expert's FP16 size for each expert that misses more than once,
with no cap. To save the disk, set `"kernel_files": "off"` and run `brahma service restart`. Node
telemetry shows `performance.kernel_files` (`on`, `precision`, `reads`, `writes`).

### Native kernels

`native_kernels` sets the node's `--native-kernels` flag for Brahma's Rust expert kernels
(`brahma._native`, built by `install.sh`).

| Value | What it does |
|---|---|
| `auto` | Uses them when they are built and pass the startup check, and otherwise the torch/qkern kernels |
| `on` | Refuses to start without them |
| `off` | Keeps the torch/qkern kernels |

- Without the key, the flag's default comes from the environment variable `BRAHMA_RUST_KERNELS`,
  else `auto`.
- `BRAHMA_NATIVE_DTYPES` (comma-separated, from `fp32`, `fp16`, `bf16` and `int8`) picks the
  weight types they take.
- Both variables reach a node you start with `brahma run` from your shell. The login service does
  not get your shell's environment, so there use the `native_kernels` key.
- On macOS FP32 stays on torch by default, because torch's FP32 runs on Accelerate there, about 6
  times faster than the native NEON code (one Granite expert row: 0.014 against 0.084 ms).
  Elsewhere all four types run natively.
- With the native kernels on, the experts' precision among the types they take, and every expert
  of a layer's batch in RAM, the node runs that batch in one native call on a persistent thread
  pool.
- A shape they refuse falls back to torch with a one-time warning in the log.
- Run `brahma service restart` after a change. Node telemetry shows the status line as
  `performance.native_kernels`.

Measured with Granite 3.1 1B-A400M in one node process on an Apple M4 Max, tokens/s from torch to
native at the same precision, one chat / four chats in total:

| Expert precision | Torch | Native |
|---|---|---|
| FP16 | 44.6 / 49.8 | 57.8 / 78.4 |
| BF16 | 35.8 / 38.4 | 56.7 / 77.7 |
| INT8 | 59.1 / 68.1 | 63.3 / 84.6 |

Torch FP32 ran at 29.8 / 34.4, so the new `auto` choice (native FP16) against the old one (torch
FP32) is 29.8 to 57.8 and 34.4 to 78.4. Against torch FP32's greedy text, native FP32, FP16 and
BF16 gave the same text on 8 of 8 prompts, and native INT8 on 6 of 8, the same as torch INT8.
This is one node process on one Mac; nothing has been measured on Linux, x86, AWS or a
multi-machine mesh yet.

### GPUs: Metal, Vulkan, CUDA, ROCm

When the machine has a GPU, the node uses it for the token node's dense layers and for the experts
it holds: Metal on Apple silicon, Vulkan or ROCm on AMD (Strix Halo, Radeon), CUDA or Vulkan on
NVIDIA. `install.sh` builds the GPU backends whose toolchain the machine has (`cmake`, plus the
Vulkan SDK or `glslc`, CUDA's `nvcc` or ROCm); a Mac needs nothing extra.

The `gpu` key (and the node's `--gpu` flag, default from `BRAHMA_GPU`) picks it:

| Value | What it does |
|---|---|
| `auto` (default) | The best GPU found (a discrete card before an integrated one), else the CPU |
| `cpu` | Never uses a GPU |
| `metal`, `vulkan`, `cuda`, `rocm`, or `vulkan:1` | That device, and refuses to start without it |

On a Mac or an APU the GPU reads the weights where they are in RAM, so they are not held twice.
INT8 has no GPU kernel: on a GPU, INT8 dense weights load as Q8_0 and INT8 experts stay on the CPU.
Node telemetry shows the device as `performance.gpu`. A GPU rounds activations to FP16, so its
results are within about 3e-3 of the CPU kernels'; it still verifies against any other host.

When a model's experts don't all fit on the card (a 35B MoE on an 8 to 16 GB GPU), set the
`gpu_experts` key (`--gpu-experts`, `BRAHMA_GPU_EXPERTS`):

| Value | What it does |
|---|---|
| `all` (default) | Every expert the node holds runs on the GPU |
| `auto` | The most-routed experts stay in the GPU memory left after loading (less 1 GB, or a tenth of the card); the rest run on the CPU kernels at the same time |
| `6G`, `512M` | The same, with that much GPU memory for experts |
| `none` | Every expert runs on the CPU |

With `auto` or a size the node counts the rows routed to each expert and, every 64 tokens, moves
up to 32 GPU copies toward the busiest ones. A token's experts then run on the GPU and the CPU at
once, and their outputs are summed in the same order as on the CPU, so the text is the same.

### Prefix cache

Real-model nodes keep a prefix cache, on by default. It uses 1024 MB of RAM on Apple Silicon,
where it keeps that state in FP16, and 512 MB in FP32 elsewhere. For each question the node keeps the attention state of the part of the prompt that does not depend on the question:
the instructions, the attached files and connector context in front of it, and earlier turns.

- The next request that starts with the same tokens (another question in the same chat, or the
  same instructions and files in a new one) reuses that state and prefills only the rest.
- On a follow-up, the previous question and its reply are prefilled once and reused from the
  question after that.
- Reuse happens only within one account and one privacy mode. On `/api/chat` the account is the
  signed-in user, and a page with no signed-in user (the 127.0.0.1 page) counts as one account.
- Prefixes under 32 tokens are not cached, and neither is a prefix too large for the whole cache
  (by default 1024 MB on Apple Silicon and 512 MB elsewhere).
- Stored prefixes are dropped when this node's expert precision changes or when a machine joins,
  leaves or changes board, since the same tokens could then give different numbers. A change of
  expert precision on another machine is not seen yet, because nothing it sends carries it.

| Setup | Model | Result | Compared with |
|---|---|---|---|
| One process on an Apple M4 Max, a 1,877-token prompt with 1,865 reusable tokens, medians over three runs | Granite 3.1 1B-A400M | First token in about 0.22 s, same greedy text | About 2.3 s |

A snapshot that size takes 175 MB in FP32, so 512 MB holds two of them.

The node flag is `--prefix-cache-mb` (0 turns it off). On an installed node, set
`prefix_cache_mb` in `~/.brahma/config.json` (MB, 0 to 1048576) and run `brahma service restart`;
any other value stops the node at start. Node telemetry shows `performance.prefix_cache`
(`enabled`, `entries`, `mb`, `budget_mb`, `hits`, `misses`, `stores`, `evictions`,
`tokens_reused`, `tokens_reused_ahead`, `longest`), or null when the engine has no cache.

### Read-ahead

The chat page also reads your message while you write it (read-ahead, on by default). When you
pause typing, or once an attached file has been read, the page sends the draft to this node. The
node reads the part that more typing cannot change (the files and the question up to its last
whole word) into the prefix cache. When you send, only the last words are read.

- It happens only in private mode, so a message you have not sent never reaches a machine outside
  the trusted set (this node, your LAN members and peers you marked trusted).
- It happens only while the node runs no other chat. A chat that arrives meanwhile stops it,
  unless it is reading that chat's own text: then the chat waits for it and starts from what it
  read.
- If you change what you wrote, the reply is the same as without read-ahead; only the work is
  wasted.
- Context fetched when you send (connectors, the camera, the room, voice) is not read ahead.
- On a node you serve to a team (`brahma remote`), only owners' drafts are read ahead; members'
  drafts are not.

| Setup | Model | Result | Compared with |
|---|---|---|---|
| One Apple M4 Max node, ~500-token questions | Granite 3.1 1B-A400M | Prompt read in about 0.21 s with read-ahead | 0.36-0.41 s without it |
| AWS, Graviton3 machines, 1, 8 and 24 machines, a 2,000-token message | | First word in about 0.4 s with read-ahead | 10.5-12.8 s without it |
| AWS, a question of about 420 tokens | Qwen3-Coder-480B | 7.4 s with read-ahead | 81 s |

Turn it off with `--read-ahead off`, or `"read_ahead": "off"` in `~/.brahma/config.json` and
`brahma service restart`. Node telemetry shows `performance.read_ahead`.

### Prompt scheduling

When several chats share a node, it schedules their prompts so that replies already being written
keep moving and the first prompts to arrive start sooner. A chat alone runs as before, and replies
do not change.

| Node flag | `config.json` key | Default |
|---|---|---|
| `--prompt-chunk-ms` | `prompt_chunk_ms` | 6000 |

The first row below used the earlier defaults (1,500 ms, 2 slots). On AWS the defaults changed
after measuring, and the AWS rows use the new ones.

| Setup | Model | Result | Compared with |
|---|---|---|---|
| One Apple M4 Max node, earlier defaults, four long prompts arriving while a reply was being written | Granite 3.1 1B-A400M | First two got their first token in 1.6-1.9 s, last two in 3.5-4.8 s; the reply never paused for more than about 1 s | 3.2-3.6 s for all four without scheduling; pauses up to 2.4 s |
| AWS, one Graviton3 machine, four long prompts arriving during a reply | | First two start in 31-32 s, as fast as with no scheduling; the reply never pauses for more than 0.3 s | 57-59 s with the earlier defaults; pauses of 23.8 s with no scheduling |
| AWS, 8 machines, staggered chunks (below) also on | | First two start in 11.3-11.6 s | 16.6-17.9 s unscheduled |

A long prompt (sent or read ahead) is read in several passes, so that one pass's attention scores
take at most about 1 GiB per layer. A pass is never under 128 tokens. Replies do not change.

Node telemetry shows `performance.prompt_sched`.

### Chat placement

With more than one of your machines on the LAN, a chat that arrives while this node is already
busy may run on one of your other machines. That machine must serve the same model and be at
least two chats less busy. You see the same reply in the same page.

- It only goes to your own LAN machines (never to a peer you federated with).
- A chat whose prompt is at least half in this node's prefix cache (an earlier turn, or a
  read-ahead) stays here.
- The chat's text is then on that machine too, which is one of your trusted machines.
- Turn it off with `--chat-placement off` or `"chat_placement": "off"`. On a machine with it off,
  other machines also stop handing it chats.
- brahma-expertd's `status` shows `chat_placement`.

| Setup | Result | Compared with |
|---|---|---|
| AWS, 16 chats sent at once to one of 24 machines | All finished in 13-20 s | 65-74 s |

### An experimental setting

* `--token-routes on`: the node learns which experts each token tends to use and reads them in
  ahead of time. Its guesses were good (77% of a token's experts from the token alone, Granite),
  but on one machine it bought no speed, and on AWS, with machines short of memory, it made
  prompts fail. Leave it off.

For more speed at a small cost in accuracy, `--dense-precision bf16 --torch-threads 0` gave 8
Graviton3 machines 6-16% more tokens per second, and adding `--expert-precision int8` 16-31% more;
the 32-token replies matched the default's in 47 and 40 of 63 chats respectively. On 24
machines with four chats on each, the first combination was slower than the defaults (277.9
against 301.7 tokens/s in total) and the second faster (335.1).

### Store compaction

`~/.brahma/config.json` also accepts `compact_idle_s`: how many seconds the node must be idle
before free space in the hexastore goes back to the disk.

| Key | Default | Values |
|---|---|---|
| `compact_idle_s` | 300 | 0 = never; a negative or non-numeric value stops the node at start with a message naming the key |

- It is passed to the node as `--compact-idle-s` only when present.
- Idle means no model work, no store reads or writes and no rebalance handoff running.
- The node compacts only when at least 64 MB and at least 10% of the store file are free. It works
  in steps of 4096 pages (16 MB at 4 KiB pages) that stop as soon as work arrives.
- Run `brahma service restart` after a change. Like the other performance keys, `compact_idle_s`
  is kept when you re-run `brahma init`.
- `brahma init` has no flag for it, and there is no `brahma` command to compact by hand.
- The last run shows in node telemetry as `compaction` (`released_mb`, `seconds`, `file_mb`,
  `free_mb`, or `skipped` when the disk has no room for the one-time conversion).

## Work receipts

With any federation configured (allowlisted peers, the public pool or a relay), the node signs,
once a minute, a receipt for the work other nodes did for its requests. It keeps them in a
hash-chained, Merkle-batched log. Verified rows are the sampled calls that passed a spot check or
a redundant run; the rest is reported as unverified. This is accounting only: there are no
payouts.

`brahma receipts on` or `off` overrides the automatic setting. `brahma receipts publish on|off`
and `brahma receipts mirror` set publishing and mirrors. Each applies after
`brahma service restart`.

```bash
brahma receipts list
```

```bash
brahma receipts verify
```

```bash
brahma receipts export
```

```bash
brahma open operator
```

See [federation](federation.md#the-work-record-the-ledger).

## Versions and updating

```bash
brahma --version
```

```bash
brahma update
```

`brahma update` prints the installed version, the Brahma protocol, how Brahma was installed and
the commands to update it by hand. The command never fetches or installs anything.

You rarely need it: a running node checks for a newer release every morning and night while it is
idle, installs it and restarts. See releases.md for how, and for
how to turn it off.

- Nodes refuse peers with another Brahma protocol major, so update every node of a mesh together.
- This version speaks Brahma protocol 5.0 (`brahma --version` prints it) and refuses every 3.x and 4.x node.
- It refuses a model converted before safetensors weights (`dense.pt`, `experts/*.pt`). Before
  updating, migrate such a model with 0.5.946b (`brahma models migrate all`), or convert it again.
- For an install from a checkout, it prints the two locked install steps `install.sh` runs. Voice
  has its own lock; see [voice](voice.md).

See releases.

The first start after updating from 0.3.0 or earlier converts this node's graph store to the new
dictionary-encoded format in place (about 1.5 s for the Granite store). Nothing needs to be done.
The store file shrinks on its own once the node has been idle for 300 s (the default) and at least
64 MB and 10% of the file are free; see [store compaction](#store-compaction). The first time, a
store made before this version is converted with one full SQLite `VACUUM`, and only if the disk
has room for it (twice the live data plus 256 MB free). The conversion took 1.6 s for the Granite
store and 17.7 s for a copy of a Qwen store; the store is held for that time.

## Everyday commands

```text
brahma status                  what this node is and hosts
brahma id                      this node's public key, node id and ring id, and the peer add line
brahma peer list               allowlisted internet peers
brahma open explore            watch which vertices fire per token
brahma open viz                the Live view: the nodes this node is connected to
brahma open network            every node on a globe, with Nodes and Links tables
brahma open operator           work receipts and accounting
brahma open connectors         installed and available MCP connectors
brahma open settings           the Settings page
brahma capabilities            capabilities such as Brahma Perception, on or off: list, enable REF, disable REF
brahma receipts list           the last signed receipt batches
brahma connectors list         installed connectors
brahma device list             paired phones and tablets
brahma senses status           voice: speech models, listener, audio devices, senses host
brahma remote status           team sign-in: what is set up
brahma license status          the commercial license for enterprise sign-in (SAML, wallets)
brahma telemetry status        feature-use counts in the Mybrahma heartbeat (activated nodes): on or off; brahma telemetry off|on
brahma update                  installed version and how to update
brahma memory                  prompt snapshots earlier versions left on disk (brahma memory clear deletes them)
brahma knowledge stats         facts read out of chats (--scope owner: yours)
brahma models                  converted models, voice and generation models, and what runs here
brahma logs                    follow ~/.brahma/logs/node.log (Linux unit from an older build: the journal)
brahma net                     measure links, latency, hops and bandwidth now (--json for the raw report)
brahma stop / brahma start     stop or start the service
brahma service restart         after changing config or code
brahma service uninstall       remove the login service
```

## Uninstall

```bash
brahma service uninstall
```

```bash
rm -rf ~/.brahma ~/.local/bin/brahma
```

This also deletes your saved chats (`~/.brahma/chats/`), the notes saved from Claude
(`~/.brahma/imports/claude/context/notes/`) and a Rust toolchain the installer put in
`~/.brahma/rustup` and `~/.brahma/cargo`.

## Developing

### Editable install

```bash
./install.sh --model granite --editable
```

With `--editable`, the service runs the code in your checkout. After a change, run
`brahma service restart`. The test suite runs with `.venv/bin/python -m pytest -q` from a
development virtualenv (see [CONTRIBUTING.md](../CONTRIBUTING.md)).

With `--editable` the installer also puts the native kernels' module (`brahma/_native*.so`) and
its type stubs (`brahma/_native.pyi`) next to the checkout's sources. `.gitignore` covers the
module and `native/target/`, but not the stubs, so `git status` lists `brahma/_native.pyi` as
untracked. `brahma service restart` does not rebuild it: after a change under `native/`, run the
installer again.

```bash
./install.sh --model granite --editable
```

The Rust tests (`cargo test` in `native/`) are in
[CONTRIBUTING.md](../CONTRIBUTING.md#native-kernels-native).

### EC2 test bed

For multi-host runs on EC2, `bench/aws` has a Terraform test bed and `run.py` to
start a mesh and measure it (results in `bench/aws/results`).

| Option | What it does |
|---|---|
| `-var remote=true` | Also creates one small node each in eu-west-1 (`euw1`) and ap-southeast-1 (`apse1`), peered with the main VPC |
| `-var 'remote_regions=[...]'` | Picks far regions from `use2` (us-east-2, a c7g.xlarge), `usw1` (us-west-1), `euw1`, `euc1` (eu-central-1), `sae1` (sa-east-1) and `apse1`; the others are c7g.medium |
| `node_disks` (Terraform) | A per-node root volume list (GB, parallel to `node_types`). A host with a nonzero entry gets a gp3 volume at 500 MB/s and 6,000 IOPS, for big models such as Qwen3-235B |

| `run.py` command | What it does |
|---|---|
| `run.py mesh ... --remote euw1,apse1` | Adds the far regions to a mesh, with `--remote-cache-mb` (default 700) as their expert budget |
| `run.py models` | Copies only Granite to the far regions (30 GB disks; a c7g.medium has 2 GiB RAM), so use them with Granite meshes |
| `run.py models NAME --on ID --pick IDS` | Exports the model on node `ID` if the bucket has no copy and syncs it only to the listed node ids. `granite3b`, `qwen3` and `qwen3-235b` are converted shard by shard (`brahma.convert --mode stream`) |
| `run.py floor ... --pick IDS --code DIR` | Measures decode floors on chosen nodes (one per instance type) with a chosen build |
| `run.py native` | Builds brahma-expertd and brahma._native on every host |
| `sync-code` | With no options, ships this checkout's HEAD (committed code only, via `git archive`) to `/opt/brahma` |
| `mesh` | Records the code directory and `--rev` in the result. `--ready-timeout` (default 900 s) is how long it waits for every expert to be placed |

Node lists may end in a comma. `bench/devicefarm` runs the debug Android
APK on AWS Device Farm devices paired with an EC2 mesh.

Nodes started with `--no-emulate` use brahma-expertd and brahma._native. A node without them
falls back to Python and logs a WARNING; `run.py native` builds both on every host.

### Compare two builds

To run an older commit beside the current code on the same hosts (an A/B of two builds), ship it
to its own directory and point a mesh at it:

```bash
python bench/aws/run.py sync-code --rev c05b742 --dir /opt/brahma-old
```

```bash
python bench/aws/run.py mesh 8 granite --code /opt/brahma-old --rev c05b742 --label old-granite-8
```

### Benchmark rounds

`bench/aws/round4` has the scripts of the 2026-11-15 round.

`bench/aws/round5` has the 2026-11-16 data-plane round
(`track_dataplane.sh`) and `prep_models.py`, which syncs every node's model from the bucket's
`models-st/<name>/`. Run it from the repo root after `run.py native`:

```bash
python3 bench/aws/round5/prep_models.py granite qwen
```

The round's results are in `bench/aws/round5/README.md` and
prototype.md. Round 5 ran
explicit layouts (`track_dataplane.sh` set `--expert-server` and `--native-dispatch` for each
leg). Since protocol 5.0 there is no Python layout outside emulation: `--native-dispatch` and
`--expert-server python` are gone, and those scripts need main before that change to rerun; see
prototype.md.

`bench/aws/round6` has the 2026-11-17 round of the `auto` default
(`track_auto.sh`, labels `r6-*`). It spelled out all three layouts, two of which protocol 5.0
removed:

- `--expert-server auto --native-dispatch auto`
- `--expert-server python --native-dispatch off`
- `--expert-server native --native-dispatch on`

After `run.py sync-code`, `run.py native` and `round5/prep_models.py granite qwen`, run it from
the repo root:

```bash
REV=$(git rev-parse --short HEAD) bash bench/aws/round6/track_auto.sh
```

Results are in `bench/aws/round6/README.md`.

### Tear down

The model bucket is no longer force-destroyed. Before `terraform destroy`, remove it from the
state, and import both resources again before the next apply:

```bash
terraform state rm aws_s3_bucket.b aws_s3_bucket_public_access_block.b
```

## Troubleshooting

### Install and kernels

| Symptom | Fix |
|---|---|
| `install.sh` says `The uv 0.12.23 installer does not match the expected checksum` | the installer did not run it. Install uv yourself (https://docs.astral.sh/uv/) and run `./install.sh` again |
| `install.sh` stopped with `brahma-expertd did not build` or `brahma._native did not build` | read the cargo output above it, fix what it names, and run `./install.sh` again |
| `install.sh` printed `rustup-init 1.29.3 does not match the expected checksum; not running it.` or `no pinned rustup for <triple>` | the installer did not install Rust. Install it yourself from https://rustup.rs and run `./install.sh` again |
| `brahma logs` shows `native kernels: self-check failed, not used: ...` | the node runs its torch kernels. Report it (see below), with that line |
| The node exits with `--native-kernels on, but the native kernels are unavailable: ...` | build them (run `./install.sh` again), or set `native_kernels` in `~/.brahma/config.json` to `auto` and run `brahma service restart` |
| `brahma status` shows `kernel fp16` with `auto` precision | expected with the native kernels: the FP16 weights are computed in FP32 arithmetic, and the node advertises full precision to the mesh |
| The node log says `brahma-expertd not used (--expert-server auto), serving experts in Python: no brahma-expertd binary (...)` (a WARNING) | the install did not build brahma-expertd. Run `cargo build --release` in `native/` or set `BRAHMA_EXPERTD`, then `brahma service restart` (see [Rust fan-out and brahma-expertd](#rust-fan-out-and-brahma-expertd)). A missing `brahma._native` is logged the same way |
| Long prompts on a mesh are much slower than they should be, and `performance.routing.reply_status` counts many `OVERLOADED` | the brahma-expertd binary predates PR #128, which admits a batch's experts together. Rebuild it with `cargo build --release` in `native/`, or point `BRAHMA_EXPERTD` at a new build, then run `brahma service restart` |
| With several machines each reading long prompts, short chats wait minutes for a first token, and `performance.routing.reply_status` counts many `deadline` misses | update every node (`brahma update` shows how): since PRs 277 and 281 a token node keeps at most 2 prompt calls outstanding to a host, a late host is benched only on its second miss, and a prompt with 512 tokens or fewer left to read no longer waits for a long one. Rebuild brahma-expertd on its hosts (`cargo build --release` in `native/`, then `brahma service restart`), since a binary built before PR 277 has no separate lane for reply steps. After the update, `performance.routing` has `deadline_misses` and `gate_waits`, and `performance.loop.executor_queue` shows work waiting for the node's thread pool |

### Starting, ports and the dashboard

| Symptom | Fix |
|---|---|
| `brahma status` says not reachable | `brahma logs`. The first start profiles the disk and loads the model, which takes about 20 to 60 s |
| Slow answers with Qwen | the expert cache holds only part of the model. Raise `--cache-pct` in `brahma init` if you have RAM, or add a machine |
| Port in use | the node takes a free port for its LAN port or its chat and says so in `brahma logs`; `brahma status` and `brahma open` follow it. To keep fixed numbers, pick unused ones: `brahma init --port 47111 --dashboard-port 8087`, then `brahma service restart`. The federation port does not move (peers dial it by number): `brahma init --federation-port` |
| `node N is already running (pid …)` | that node is already up, maybe as the login service. `brahma stop` first, or use it as it is |
| Mac asks for folder access | keep models in `~/.brahma/models` (the installer does). A login service can't read `~/Documents` without permission |
| The dashboard returns 403 `the dashboard answers only its own pages on this machine` | the dashboard listens on 127.0.0.1 and refuses a request whose Host is not `127.0.0.1` or `localhost` (for example a hosts-file alias or a proxy), and an API request or POST sent from another site's page. Open http://127.0.0.1:8077 or http://localhost:8077 (or the port `brahma status` prints) on that machine |
| `python -m brahma.node` exits with `refusing to open the LAN port on ... without a mesh key` | set `BRAHMA_CLUSTER_KEY` (`brahma run` does this), or pass `--insecure-lan` for a throwaway test network |

### Network calibration

| Symptom | Fix |
|---|---|
| `brahma status` network line says `no mothership configured` | only gateway latency was measured. Set one with `brahma init --mothership host:port` |
| `brahma net` shows errors for the mothership | check that TCP 47110 is open, that a keyed server has the same mesh key, and that both clocks are within 60 s. A server started with `--open` ignores the key |
| Gateway latency missing on Linux | ICMP on an unprivileged socket needs `net.ipv4.ping_group_range` to include your group |
| `brahma probe-server` exits with `No mesh key` | run `brahma init` first, or pass `--open` |

### LAN mesh

| Symptom | Fix |
|---|---|
| Two LAN machines with the same mesh key never see each other in `brahma status` | check that their clocks are within 60 s. Beacons from a clock further off are refused without a log line (a clock not set yet, before 2024, is exempt); turn on NTP on both |
| A machine does not join and the log says `Brahma protocol 1.0 is incompatible ... upgrade the older node` or `Brahma protocol 2.1 is incompatible with this node's 3.1` (listed as refused in `brahma status`) | update that machine; every node of a mesh must run protocol major 3 |
| Machines on the same network never see each other (a cloud VPC or a network without multicast) | start them with `python -m brahma.node` and `--beacon-peer` (or `BRAHMA_BEACON_PEERS`) listing every other node's address, and open the beacon UDP port and the node TCP port between them (see [Networks without multicast](#networks-without-multicast)). For a name that does not resolve the log says `unicast beacon peer X does not resolve; skipped` |
| A chat slows, or a machine is shown leaving the mesh while it is only busy | look at the coordinator's events for `HOST_SUSPECT`, `HOST_RECOVERED` and `LEASE_EXPIRED`. The dashboard's Plasticity events card shows when each happened; `events` in `/api/state` also names the host (`host`) and the reason (`why`). Look also at `leases` in `/api/state` (`suspect` lists each suspect host and its seconds as suspect, `hold_s` the hold). A host that recovers within the hold keeps its experts. If busy machines often lapse, raise `--lease-hold` (on the coordinator) or `--beacon-suspect` on `python -m brahma.node` (see [When a machine leaves or goes quiet](#when-a-machine-leaves-or-goes-quiet)). If an older node stops following the leader, update every node to the same build |
| Experts keep moving between machines a few minutes after the mesh forms or a machine joins | expected: co-activation placement is putting experts that are picked together on the same machine (see [Co-activation placement](#co-activation-placement)). The coordinator's events show `GRAPH_PLAN` (with `moves` and `improvement`) for each plan and `GRAPH_DONE` when its moves finish, and `LINKS_CHANGED` for a zone re-plan under board placement. See the dashboard's Plasticity events card or `events` in `/api/state`. Single moves are not listed as events; `counters` in `/api/state` counts them under `COACTIVATION`. To stop it, run the coordinator with `python -m brahma.node` and `--graph-placement off` (and `--link-adapt off` under board placement) |
| A long prompt on a mesh ends with `experts [...] unavailable after retries` | keep `--token-routes` off. On AWS, far machines with 1 vCPU and 2 GiB (c7g.medium, in other regions) still failed when every machine took chats |
| A chat ends with `experts [...] unavailable after retries` | the node computes an expert itself when no host has it or it came back unanswered for 2 rounds, but not one refused only for load. If its log says `layer N: computing K expert(s) here failed: ...`, it could not compute them and no host answered in the layer's remaining attempts (10 in all): read the error on that line, check that this machine has the model's expert files and, if the model has a signed release, run `brahma release verify DIR`. With no such line, look for `OVERLOADED` in `performance.routing.reply_status`: the node waits up to 30 s for busy hosts and then uses its remaining attempts, so reduce the load or add machines. `performance.routing.local_rescues` counts experts the node computed itself after the mesh failed them |

### Internet peers and the public pool

| Symptom | Fix |
|---|---|
| An internet peer never joins | check that TCP 47102 is open in both directions, that the peer is added on both sides (on every LAN member, and every LAN member on the peer), and that you ran `brahma service restart` after adding the first peer |
| Expert calls to an internet peer fail with `RESOURCE_EXHAUSTED` on long prompts | one side runs a build from before Brahma protocol 3.1, which sends expert work in pieces larger than the federation port accepts. Check the protocol with `brahma status` on both machines and update the older one (`brahma update` prints the commands) |
| The node log says `federation: hello to <address> failed` with `federation: too many calls without a session; try again shortly` | the peer at that address is answering many calls without a session at once and refuses more until some end (all such calls together may hold 32.5 MiB, 8 reads of 4 MiB + 64 KiB, and the calls from one address at most 2 of those reads, so several machines behind one NAT share 2). This node tries the hello again within 5 s on its own. If it keeps happening, the peer's owner should check for a flood of connections on its federation port (TCP 47102 by default) |
| `brahma init --lan` prints `This machine's address ... is a public internet address, so the LAN port stays on 127.0.0.1` | the LAN port is not opened to the internet. Reach other machines as allowlisted peers with `brahma peer add` (see [Join a machine over the internet](#join-a-machine-over-the-internet-allowlisted-peers)) |
| The node log says `peer ... claims to be a coordinator; follow it only after brahma peer trust KEY` | if that peer is your coordinator, run `brahma peer trust KEY`, or add it again with `--trusted`, then `brahma service restart`. A trusted peer may also compute private requests (see [Privacy and trust](#privacy-and-trust)) |
| `brahma peer add` says `KEY must be a peer's public key` | use the 64 hex characters that `brahma id` prints on the peer |
| `brahma peer add` says `ID must be the peer's ring id` | the optional third argument is the integer ring id from `brahma id` on the peer |
| A public-pool node finds no peers | no public seeds are run yet. Pass `--seed KEY@IP:PORT` (or set `BRAHMA_SEEDS`) and run `brahma service restart` |

### Models

| Symptom | Fix |
|---|---|
| `... holds torch.save weights (dense.pt, experts/*.pt), which this release never reads` | convert the model again (`brahma models add NAME`), or migrate it with release 0.5.946b (`brahma models migrate`) |
| The chat refuses with `dense.safetensors does not match the signed release, or the release does not list it` | have the release signer run `brahma release sign DIR` and copy the new `release.json` into the model directory on this machine. Until then `brahma release verify` lists `dense.safetensors` as a mismatch |
| `brahma release verify` says `UNTRUSTED signer` | no release key is pinned, so it only shows that the files match what that key signed. Pin the signer you expect with `brahma release trust KEY` |
| A model download says `does not match the reviewed copy ... upstream changed it, so it was not installed` | the file that failed the check was not installed (files of the same model that passed before it stay). Report it (see below) |
| A model's replies don't use the sampling settings on its model card (temperature, top-p, top-k, repetition penalty) | it was converted before `generation_config.json` was copied (or its checkpoint has none). Copy the checkpoint's `generation_config.json` next to the model's `arch.json` in `~/.brahma/models` and run `brahma service restart`, or run `brahma stop`, `brahma models add NAME` and `brahma start`. `POST /api/chat` can override only the temperature |
| The model picker refuses a switch | the reason is shown. The node must have been started by `brahma run` (the login service does this), `~/.brahma/config.json` must exist (`brahma init`), and the model must run on this device (Settings > Default model lists which do) or on your linked computers together, each of which needs the model and a current version of Mybrahma |

### Chat, voice and camera

| Symptom | Fix |
|---|---|
| Voice unavailable, or `the voice packages (onnxruntime) are not installed on this node` | install the `[voice]` extra into `~/.brahma/venv` and run `brahma models add stt`, `tts` and `vad` (see [Voice](#voice)) |
| The chat says `Voice is not available: the senses host exited during startup (code N)`, `the senses host did not start within 15 s` or `the senses host could not be started (...)`, or the camera icon next to Send shows its error state with the tooltip `The senses host is unavailable: ...` (a camera chip with a text label reads `Eyes unavailable`) | read `~/.brahma/run/senses.log`; it holds the host's own output, such as a Python traceback or `another senses host is running`. A missing `[voice]` extra or missing speech models do not stop the host from starting (they show up later, when voice is used). The chat keeps working meanwhile. After a failed start the node does not start the host again for 5 s, doubling with each failure up to 60 s. Once the cause is fixed, click the mic next to Send to turn listening on again; a camera that is on retries by itself. The wait lives in the node's memory, so `brahma service restart` clears it. `brahma senses status` shows whether the host is running and which speech models are installed |
| macOS asks for microphone or camera access | allow it for voice or eyes. The chat uses the microphone only after you turn listening on and while a chat page is open and visible, and the camera only after you turn it on with the camera icon and only while a chat page is open; `brahma senses` commands use them for the one command you type |
| The camera icon in the chat's message box (next to Send) has a slash through it, or a camera question gets a hint instead of a look | click the camera icon. The camera is off until you turn it on |
| A voice or camera route answers 403 `capability_off`, or a CLI command says `Brahma Perception (vision) is turned off on this machine` (or `(hearing)`) | `brahma capabilities enable perception.vision` (or `perception.hearing`), or use Settings, then reload open chat pages |
| `brahma capabilities` says `settings.json cannot be read` and every capability is off | fix or remove `~/.brahma/settings.json` (or the file `BRAHMA_SETTINGS` points to) |
| The chat pane says `Saved chats are not available: the chat store … cannot be read; move it aside to start a new one` (the message names the file: `~/.brahma/chats/index.json`, a chat's `~/.brahma/chats/<id>.json.gz`, or an older `~/.brahma/chats.json`) | move that file aside (for example add `.bad` to its name) and reload the chat page. Brahma does not overwrite a store it cannot read. Moving the index aside hides every chat; their files stay in `~/.brahma/chats/` |
| Sending is not faster with read-ahead | look at the node's telemetry `performance.read_ahead`; its `skipped_<reason>` counters say why drafts were not read: `mesh_mode` (the request was in mesh privacy mode), `cache_off` (`prefix_cache_mb` is 0), `busy` (another chat, or another account's read-ahead, was running), `short` (the draft was under 32 tokens) or `stored` (already read, or fewer than 16 new tokens). Team members' drafts are never read ahead. To turn read-ahead off, use `--read-ahead off` or `"read_ahead": "off"` in `~/.brahma/config.json` and `brahma service restart` |

### Generation

| Symptom | Fix |
|---|---|
| `/image`, `/video`, `/music` or `/speak` in the chat says `no image model this node can run: ... (brahma models add image)` (or `video`, `music`, `speech`; status 503), and `brahma generate` prints the same after `Nothing made:` | install a model for the task: `brahma models add image`, `video`, `music` or `tts` (speech) |
| Generation is refused with `... needs about N GB free and this machine has N GB free now; close something or try a smaller size`, or `... of GPU memory and the GPU has N GB free; try a smaller size, or generate_device = cpu` (status 507) | free memory (close other programs), or ask for a smaller size or fewer frames. When the GPU's memory is short, set `generate_device` to `cpu` in `~/.brahma/config.json`; when RAM is short and `generate_device` is `cpu`, set it to `auto` or `gpu` to use the GPU. Then `brahma service restart`. `... has N GB in all; it cannot run here at this size` means the machine is too small for that size |
| Generation is refused with `this node is already generating (1 at a time); try again shortly` (status 429) | wait for the running request to finish, or raise `generate_concurrency` (1 to 8) in `~/.brahma/config.json` and `brahma service restart`. Requests still run one after another; more are admitted to wait |
| Generation is refused with `generation took longer than this node allows (generate_timeout_s)` (status 504) | ask for fewer steps or frames, or a smaller size, or raise `generate_timeout_s` (3600 s by default) in `~/.brahma/config.json` and `brahma service restart` |
| `brahma generate` says `The node is not running on this machine (...): brahma start` | `brahma start`, then run the command again |

### Phones and tablets

| Symptom | Fix |
|---|---|
| `brahma device run` says `A device needs the websockets package` | install the `[devices]` extra into the Python that runs `brahma device run` (see [Phones and tablets](#phones-and-tablets-optional)); the node's devices port does not need it |
| `brahma device pair` prints `This node listens on this machine only` | the node's ports listen on 127.0.0.1 only, so a phone or tablet cannot reach it. Run `brahma init --lan`, then pair again and `brahma service restart`. To try `brahma device run` on the same machine instead, pair with `--host 127.0.0.1` |
| A device stops with `Pair again on the parent` or `The parent refused this device` | it was revoked or its key no longer matches (for example the mesh key changed). Run `brahma device pair` again and use the new link |
| `brahma device pair` prints `Devices port 47180 is now on in ... Restart the node to open it` | `brahma service restart` |
| The node log says `devices: cannot listen on port 47180` | another program uses that port. Set `devices_port` in `~/.brahma/config.json` to a free port, run `brahma service restart`, and pair the device again (its link holds the old port) |

### Team sign-in

| Symptom | Fix |
|---|---|
| `brahma logs` shows `the team listener did not start: ...` | the rest of the node runs; only the team address is down. Check the setup with `brahma remote status`, fix it with `brahma remote enable` (for example a port in use or an unreadable certificate), then `brahma stop && brahma start` |
| `brahma remote enable` says `sign-in needs HTTPS ... plain http is accepted only for a *.localhost name` | use an `https://` public URL with `--tls-cert` and `--tls-key`, or `--behind-proxy` |
| A page on the team address answers 403 `members can use the chat; this part of the node is for its owners` | the account is a member, and members get only the chat. If it should be an owner, run `brahma remote role <id> owner` on the node (ids from `brahma remote users`), or an owner changes it on the team page |

For other sign-in problems see [sign-in](sign-in.md).

### Claude and the MCP server

| Symptom | Fix |
|---|---|
| Claude's `ask` tool returns `the Brahma node is not running (no dashboard on port N)` | start the node with `brahma run`, or install the login service with `brahma service install` |
| Claude's `ask` tool returns `no Brahma node is configured on this machine` | run `brahma init`, then `brahma run` |
| Claude Desktop cannot start `brahma` | give the full path (`which brahma`) as `command` in `claude_desktop_config.json`; Desktop does not use your shell's PATH. If your node is not in `~/.brahma`, set `BRAHMA_HOME` in the server's `env` |

See [Brahma as an MCP server](mcp-server.md).

### Report a problem

For a problem not listed here, report it with the support bot at https://asyml8.com/issues.html.
It answers with a reference (ISS-NNNNNN), a priority and a target. Or email help@asyml8.com
(see support.md).

Status: the page goes live with the next site deploy. Email is not triaged automatically yet, so
an email gets no reference until the email intake is set up.

Report security issues privately as described in [SECURITY.md](../SECURITY.md).
