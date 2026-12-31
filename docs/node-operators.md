# Running a Brahma node

This guide is for people who run Brahma nodes, for themselves or for others. It covers what you
commit to, how to set up, operate and monitor a node, and the planned rewards.

Status: this guide covers what is live today and what is planned. Live today: local and
LAN meshes, your own machines joined across the internet by allowlisted key, the opt-in public
pool (P2), and receipt accounting. Planned: payouts and the hosted public mesh. Each section is
marked. Planned parts are proposals and will change; nothing in the planned sections is a promise
of earnings.

Companion docs: business-model.md, go-to-market.md. The
federation protocol is covered in [federation.md](federation.md): P1 (allowlisted peers) is
live; the public pool (P2: seeds, peer exchange, DHT, relays) is built and opt-in.

## Contents

- [What you commit to](#what-you-commit-to)
- [Live vs planned at a glance](#live-vs-planned-at-a-glance)
- [Set up a node (live)](#set-up-a-node-live)
- [Operate a node (live)](#operate-a-node-live)
- [Monitor a node (live)](#monitor-a-node-live)
- [Resources it uses](#resources-it-uses)
- [How the live features behave](#how-the-live-features-behave)
- [Speed on CPU (measured)](#speed-on-cpu-measured)
- [What it would earn (planned)](#what-it-would-earn-planned)
- [Privacy and security for operators](#privacy-and-security-for-operators)
- [FAQ](#faq)

## What you commit to

Running a node means:

1. Sharing resources. The node uses a share of RAM (25% by default) for the expert cache, CPU
   when serving tokens, several GB of disk per model, and network traffic that grows with the
   number of nodes. See [Resources it uses](#resources-it-uses).
2. Keeping two keys private. The mesh key works like a password for the whole mesh: anyone
   holding it is a full member. `~/.brahma/node.key` is the node's identity. See
   [Protecting your machine](#protecting-your-machine).
3. Knowing what passes through. On a LAN mesh the data stays on your network. Allowlisted
   internet peers receive the same data over TLS. A paired device gets rows from any chat whose
   routing reaches this node. See
   [What passes through a node](#what-passes-through-a-node-live-and-planned).
4. Knowing which ports open. gRPC and the dashboard listen by default. The federation port opens
   once you allowlist a peer and restart. The devices port and the team listener open only after
   you set them up. See [Ports](#ports).
5. Updating every node of a mesh together, and keeping the machines' clocks within 60 s of each
   other.

There are no payouts today. Receipts are accounting only. See
[What it would earn](#what-it-would-earn-planned).

## Live vs planned at a glance

| Capability | Status | Details |
|---|---|---|
| Install as a login service on macOS (launchd) or Linux (systemd user service) | Live | [Install](#install) |
| Discover other nodes on the same LAN (UDP multicast, HMAC-signed beacons), with unicast beacons where there is no multicast | Live | [LAN discovery and membership](#lan-discovery-and-membership) |
| Membership that rides out a busy or briefly silent machine | Live | [LAN discovery and membership](#lan-discovery-and-membership) |
| Join a LAN mesh with `brahma join <key>` | Live | [Add a second machine](#add-a-second-machine) |
| Self-profiling of CPU, disk and RAM; capacity-weighted placement of vertices | Live | [Placement](#placement) |
| Expert migration, cloning of hot experts, hibernation | Live | [Placement](#placement) |
| Extra copies of the busiest experts, with the same answers | Live, off by default (`--hot-expert-copies N`, config `hot_expert_copies`, 1 = off). Measured on 8 and 24 AWS machines | [Placement](#placement) |
| Co-activation placement | Live, on by default (measured on one Mac only; `--graph-placement off` / `--link-adapt off` on `python -m brahma.node`; no `config.json` key) | [Placement](#placement) |
| Chat UI, real-time explorer, graph browser | Live | [Monitor a node](#monitor-a-node-live) |
| Serving the chat to a team over HTTPS with sign-in (`brahma remote`) | Live, off by default ([sign-in.md](sign-in.md)) | [Team sign-in](#team-sign-in) |
| Network calibration at boot against a mothership you run (`brahma net`, `brahma probe-server`); there is no hosted mothership address yet | Live | [Network](#network) |
| Connecting your own machines across the internet by allowlisted key (`brahma id`, `brahma peer add`), federation P1 | Live | [Commands](#commands) |
| Discovering public nodes: seeds, peer exchange, DHT lookup, relays for nodes behind NAT (`brahma join --public`, federation P2); being in the pool grants no access to a mesh, and no public seeds are run yet | Live, opt-in | [FAQ](#can-people-on-the-internet-reach-my-node-today) |
| TLS between nodes over the internet | Live for allowlisted peers (TLS port 47102, P-256 certs bound to each node's Ed25519 key and pinned, no CA) | [Protecting your machine](#protecting-your-machine) |
| Checking peers' work: sampled spot checks, canaries, capacity challenges, persisted reputation that weights routing, signed release digests ([federation.md](federation.md#verifying-work)) | Live for federated peers, run by the token node; off on your own LAN mesh | [Anti-fraud](#anti-fraud) |
| Signed work receipts, hash-chained Merkle work log, `brahma receipts list\|verify\|export`, operator page (`brahma open operator`), credit accounting (accounting only: no payouts) | Live, on with federation (`brahma receipts on` otherwise); verified rows come from spot checks of federated peers' calls, so a LAN-only node's credits stay 0 ([federation.md](federation.md#the-work-record-the-ledger)) | [How work is counted](#how-work-is-counted) |
| Payouts | Planned | [What it would earn](#what-it-would-earn-planned) |
| Hedged expert calls on real models (`--hedge on\|off` on `python -m brahma.node`, default on) | Live, on by default | [Expert calls](#expert-calls-hedging-deadlines-and-learned-latency) |
| Expert call deadlines on real models | Live, no setting | [Expert calls](#expert-calls-hedging-deadlines-and-learned-latency) |
| Experts the mesh cannot serve, on real models: computed on the chat's node from the model files | Live, no setting | [Expert calls](#expert-calls-hedging-deadlines-and-learned-latency) |
| Learned path latency on large meshes (`--latency-model auto\|on\|off`) | Live: on by default for meshes of more than 24 members and used only while the accuracy check passes; in `auto`, meshes of 24 or fewer route and hedge as before. Tested on synthetic meshes only, not measured on a real mesh of that size | [Expert calls](#expert-calls-hedging-deadlines-and-learned-latency) |
| Reading a chat message while it is typed (read-ahead) | Live, on by default (`--read-ahead`, config `read_ahead`); private mode only. Measured in AWS round 7 | [Prompts and chats](#prompts-and-chats) |
| Prompts scheduled so replies keep moving when several chats share a node | Live, on by default. Measured in AWS round 7 | [Prompts and chats](#prompts-and-chats) |
| A new chat may run on a less busy machine of your own LAN | Live, on by default (`--chat-placement`, config `chat_placement`). Measured in AWS round 7 | [Prompts and chats](#prompts-and-chats) |
| Several models on one node and one mesh (orchestrator v1, `--orchestrator on\|off` on `python -m brahma.node`, no `config.json` key) | Live, off until `extra_models` is set. Measured on one Apple M4 Max node only ([architecture.md](architecture.md#several-models-on-one-node-and-one-mesh)) | [Several models](#several-models) |
| Knowledge from chats ([knowledge.md](knowledge.md)); the facts never leave the machine | Built, on by default (Settings, `--knowledge off` or config `knowledge` turns it off; `brahma knowledge stats\|query\|forget`) | [Prompts and chats](#prompts-and-chats) |
| Token-route expert warming | Live, off by default; not recommended (`--token-routes`) | [Prompts and chats](#prompts-and-chats) |
| Approximate prompt passes | Built, off by default because each can change replies | [Prompts and chats](#prompts-and-chats) |
| Multipath (Link Weave) and DSCP QoS on mesh traffic | Planned (probe traffic only today) | [QoS](#qos) |
| Paired phones and tablets as light expert hosts (`brahma device pair`; [devices.md](devices.md), [attach-protocol.md](attach-protocol.md)) | Live, off until the first `brahma device pair` and a restart | [Paired phones and tablets](#paired-phones-and-tablets) |
| Versions: `brahma --version`, `brahma update`, software and Brahma protocol version per node in `brahma status` | Live | [Versions and protocol](#versions-and-protocol) |
| Feature-use counts in the Mybrahma heartbeat (activated nodes; names and counts only) | Built, on by default (`brahma telemetry off`); the production mothership address is not built in yet | [Feature-use counts](#feature-use-counts-built-on-by-default-on-activated-nodes) |

## Set up a node (live)

### Install

1. From your Brahma checkout, run the installer:

   ```bash
   ./install.sh
   ```

   This configures the node and installs a login service, so the node starts now and every
   time you log in.

2. Check the node with `brahma status`, and open the chat with `brahma open`.

What the installer does:

- It installs uv 0.12.23 if uv is missing. It runs the uv installer only if it matches a pinned
  SHA-256, and it leaves your shell profile alone.
- Dependencies come from `requirements.lock`, hash-checked (`--require-hashes`). Brahma itself
  is installed with `--no-deps`. A checkout without `requirements.lock` falls back to unpinned
  dependencies and says so.
- It builds Brahma's native (Rust) expert kernels. See the next section.

### Native kernels

The installer builds Brahma's native (Rust) expert kernels and installs them into
`~/.brahma/venv`.

- If `cargo` is missing, it downloads rustup 1.29.3 (macOS and Linux on arm64 or x86_64). It
  runs it only if it matches a pinned SHA-256; your shell profile is not changed.
- The build runs with `RUSTUP_HOME` and `CARGO_HOME` set to `~/.brahma/rustup` and
  `~/.brahma/cargo` unless you have set them yourself. So Rust goes there even when you already
  have Rust installed elsewhere.
- With rustup, the build fetches the Rust toolchain pinned in `native/rust-toolchain.toml`
  (1.100.0). It also fetches maturin 1.16.0 (hash-checked against `native/maturin.lock`) and the
  Rust crates over the network.
- The install prints the kernels' self-check line (`native kernels: ...`).

The same build makes brahma-expertd and copies it into `~/.brahma/venv/bin`. A failed Rust
install or build stops the install: every expert call between machines goes through the data plane.

### Opt-in install report

The install reports nothing unless you ask it to. With the opt-in report, the script sends one
POST to the Brahma project's Supabase database (`public.record_install`) at the end of the
install:

```bash
./install.sh --report
```

It sends:

- a random install id (kept in `~/.brahma/install_id`)
- the event (`install`, or `upgrade` when that file already exists)
- OS, CPU architecture, model preset and Brahma version
- the system timezone name

It prints the exact body before sending, and a failed report changes nothing else.
`BRAHMA_REPORT_INSTALL=1` does the same.

To send the invite code from a beta approval email with the same report (at most 32 characters
are sent):

```bash
./install.sh --invite CODE
```

With `BRAHMA_REPORT_INSTALL=1`, `BRAHMA_INVITE` supplies the code instead.

The install report is separate from the feature-use counts an activated node sends in its
Mybrahma heartbeat ([Feature-use counts](#feature-use-counts-built-on-by-default-on-activated-nodes)).

### Add a second machine

To add a second machine on the same network, get the mesh key from the first machine with
`brahma key`. Then on the second machine run:

```bash
brahma join <key>
```

### Models and RAM

The CLI's model presets declare roughly this much RAM, as guidance (`brahma models` lists
them):

| Model | RAM |
|---|---|
| `minicpm5-15b` (MiniCPM5 15B, the default) | 12 GB; less streams experts from disk |
| `marco-nano` (Marco-Nano 8B, the default under 16 GB) | 10 GB; less streams experts from disk |
| Granite | 4 GB |
| Qwen | 20 GB |
| `granite3b` (Granite 3.1 3B-A800M) | 14 GB |
| `qwen3` (Qwen3-30B-A3B) | 64 GB |
| `qwen3-235b` (Qwen3-235B-A22B) | 300 GB |
| `qwen3-coder-480b` (Qwen3-Coder-480B-A35B) | 600 GB |
| `qwen3.6-35b` (Qwen3.6-35B-A3B) | 70 GB |

These are the whole model's working set. A mesh shares the experts out, so each machine needs
less when several machines hold them.

`brahma models add NAME --from s3://...|DIR` copies an already-converted export into the
preset's folder under `~/.brahma/models`, instead of downloading and converting the checkpoint
on each machine. An export is arch.json, dense.safetensors and experts/; an older dense.pt
export is refused. An s3:// source goes through the AWS CLI and its own
credentials. An export missing any of those three is refused.

## Operate a node (live)

### Commands

Node and service:

| Command | What it does |
|---|---|
| `brahma status` | Shows whether the node is running, what it holds and its last network calibration |
| `brahma open` | Opens the chat UI (`brahma open explore`, `graph`, `viz`, `network`, `operator`, `marketplace`, `connectors` and `settings` open the explorer, graph browser, live view, Network page, operator page, the marketplace's Plugins and Connectors tabs, and Settings page) |
| `brahma logs` | Shows the node log |
| `brahma stop` | Stops the node until next login |
| `brahma start` | Starts it again |
| `brahma service uninstall` | Removes the login service |
| `brahma --version` | Prints the software and Brahma protocol version |
| `brahma update` | Shows the installed version and the exact commands to update it; the command itself never fetches or installs anything. The running node updates itself: it checks for a newer release morning and night while idle and installs it (releases.md) |
| `brahma telemetry on\|off\|status` | Shows or sets feature-use counts in an activated node's Mybrahma heartbeat (feature names and counts only). On by default; `off` stops them and deletes unsent counts and is kept across `brahma init`; the heartbeat keeps running, since it renews the certificate (mybrahma-node.md, [Feature-use counts](#feature-use-counts-built-on-by-default-on-activated-nodes)) |

Network and peers:

| Command | What it does |
|---|---|
| `brahma net` | Measures this machine's links, latency, hops and bandwidth (see [network.md](network.md)) |
| `brahma id` | Prints this node's public key, node id and ring id, and the exact `brahma peer add HOST:PORT KEY [ID]` line to run on a peer |
| `brahma peer list` | Lists allowlisted internet peers (key, address, and ring id for older configs) |
| `brahma peer add HOST:PORT KEY [ID]` | Allowlists a peer by its public key. After the first peer, run `brahma service restart` to open the federation port (see [federation.md](federation.md)) |
| `brahma peer remove KEY` | Removes a peer; its sessions end at once and it leaves membership within 40 s |

Phones and tablets:

| Command | What it does |
|---|---|
| `brahma device pair [--name N] [--host H] [--port P]` | Pairs a phone or tablet and prints a QR code for the browser page, its address, and the pairing link for the apps (the Settings page's Add a phone or tablet does the same, with no restart). The link is a secret: it holds the device's key. The first pair writes `devices_port` to `~/.brahma/config.json` (the `--port` value, else 47180); apply it with `brahma service restart`. Later pairs do not change it. Warns if this node was not set up with `brahma init --lan` and no `--host` is given, since a device cannot reach a node that listens on 127.0.0.1 ([devices.md](devices.md)) |
| `brahma device list` | Lists paired devices with their id (`d-` and 12 hex digits), name, pairing date and whether they are revoked |
| `brahma device revoke ID` | Revokes a device; a running node re-reads the device list every 2 s and then closes that device's connection |
| `brahma device https [--renew]` | Shows the node's HTTPS name, its secure page, the certificate's expiry and renewal time, the last renewal error and the published LAN addresses. `--renew` publishes the addresses and asks for a new certificate now; a running node loads it within a few seconds. An empty `node_api` in `~/.brahma/config.json` (or `BRAHMA_NODE_API`) turns the name off; `node_domain` sets another domain (node-https.md) |
| `brahma device run [LINK] [--budget-mb N] [--max-inflight N]` | Runs this machine as a reference device for a parent node. The link comes from the argument, `BRAHMA_DEVICE_LINK`, or a prompt that does not echo. The budget defaults to a quarter of RAM, at most 4 GB; the FP16 expert weights it accepts are at most half of it. `--max-inflight` (default 2) is how many calls it computes at once. Needs `pip install 'brahma-mesh[devices]'` |

Receipts:

| Command | What it does |
|---|---|
| `brahma receipts list\|verify\|export` | Lists, verifies (signatures, Merkle roots, chain) and exports this node's work log with per-operator credits. Accounting only; payouts need legal review |
| `brahma receipts on\|off`, `publish on\|off`, `mirror ID...\|all\|none` | Turns receipts on or off, lets members fetch this node's log, mirrors other nodes' logs. Receipts default to on with federation and off otherwise; publishing and mirrors are off by default. Apply with `brahma service restart` |

Capabilities, connectors and senses:

| Command | What it does |
|---|---|
| `brahma connectors list` | Lists installed MCP connectors (see [connectors.md](connectors.md)) |
| `brahma import claude [EXPORT.zip\|folder] [--code] [--claude-dir DIR] [--no-chats] [--dry-run]` | Imports a claude.ai data export and, with `--code`, this machine's Claude Code sessions and memory. Text only. Chats go into the saved chats (groups "Claude" and "Claude Code"), context Markdown and a full archive under `~/.brahma/imports/claude/`. `--dry-run` reads and counts and writes nothing ([import.md](import.md)) |
| `brahma import chatgpt EXPORT.zip [--no-chats] [--dry-run]` | Imports a ChatGPT data export the same way: text only, into the group ChatGPT. The app has both in Settings > Bring your chats. See [import.md](import.md). |
| `brahma mcp serve` | Brahma as an MCP server for Claude Desktop and Claude Code, over stdio. The client starts it, and it listens on no port. Its tools search, read and save the saved chats and save Markdown notes, and `ask` runs a prompt on this node in private mode through the dashboard on 127.0.0.1. ([mcp-server.md](mcp-server.md)) |
| `brahma capabilities [list] \| enable REF \| disable REF` | Lists the capabilities on this machine, with each part on or off, and turns them on or off. Built in: Brahma Perception, `perception`, `perception.vision`, `perception.hearing`; installed extensions are marked. A change is saved to `~/.brahma/settings.json` (`BRAHMA_SETTINGS` points to another file) and takes effect at once, with no restart; open chat pages show it when reloaded (see [capabilities.md](capabilities.md)) |
| `brahma senses status` | Shows whether the senses host (voice and eyes) is running and which speech models it has (see [voice.md](voice.md)) |

### Team sign-in

Serving the chat to a team over HTTPS with sign-in is live and off by default (`brahma remote`;
[sign-in.md](sign-in.md)).

- Sign-in methods: passkeys, Google, Microsoft.
- Passkeys need the `auth` extra, which `install.sh` does not install.
- SAML and wallets need a commercial license, and the published build cannot accept one yet.

### Stopping and uninstalling

1. `brahma stop` stops the node. It starts again at next login.
2. `brahma service uninstall` removes the login service so it no longer starts.
3. Delete `~/.brahma` to remove everything the installer created: the virtual environment,
   config, logs, mesh key, converted models (`~/.brahma/models`) and cached data. The installer
   writes nothing system-wide and does not use sudo. If you also converted models by hand inside
   the repo, delete those separately.

## Monitor a node (live)

| What to see | Command |
|---|---|
| What the node holds | `brahma status` |
| Which heads, experts and neurons fire per token | `brahma open explore` |
| Every node this one is connected to, with its hardware, load and link latencies ([network.md](network.md#the-network-page-network)) | `brahma open network` |
| Work receipts and per-operator credits | `brahma open operator`, `brahma receipts list` |
| The node log | `brahma logs` |

The pages are served by the coordinator's dashboard, so open them on the first machine. A node
added with `brahma join` does not serve them.

Node telemetry carries counters for several features, named in the sections below (for example
`performance.routing.reply_status`, `latency_model` and `hedging.prior_deadlines`). When a mesh
slows down under load, three places say where the time goes:

- `performance.routing`: `deadline_misses` (expert calls past their deadline), `stall_fallbacks`
  (experts computed on this node for a late host), and `gate_waits` and `gate_wait_s` (prompt
  calls that waited for a turn at a host, see [Prompt scheduling](#prompt-scheduling)).
- `performance.prompt_sched`: how this node's prompt passes take turns, including `short`, the
  passes that took no turn ([Prompt scheduling](#prompt-scheduling)).
- `performance.loop`: how late the node's event loop wakes from a 100 ms sleep (`lag_ms_p50`,
  `lag_ms_p99`, `lag_ms_max`) and how many jobs wait for its default thread pool
  (`executor_queue`, `executor_queue_max`, `executor_threads`, `executor_max_workers`). Expert
  calls, a port's expert math and prompt attention all use that pool, so a queue that keeps growing
  means work is waiting for its threads.

## Resources it uses

### RAM

How it is used:

- A share of RAM holds the expert cache. Default is 25% of RAM.
- Each node running an MoE model also keeps routing counts in tables of at most 32 MB (which
  experts the tokens it runs picked; expert ids only). It also keeps a sample of up to 1,024
  top-k sets per layer.
- With `--token-routes on` (off by default), the node also keeps up to `--token-routes-mb`
  (default 16 MB) of per-token-id expert counts, in RAM only (never written to disk).
- Read-ahead snapshots of a message being typed are stored inside the prefix cache and its
  budget (`--prefix-cache-mb`, default 1024 on Apple Silicon, 512 elsewhere).

How to control it:

| Setting | What it does |
|---|---|
| `brahma init --cache-pct <n>` | Sets the expert cache's share of RAM |
| `token_routes_mb` and `prefix_cache_mb` in ~/.brahma/config.json | Set those budgets; then `brahma service restart` |
| `--routing-stats off` on `python -m brahma.node` | Stops the routing counts (`brahma init` and `config.json` have no setting for it) |

### CPU

How it is used:

- It runs attention heads, FFN neuron groups and experts assigned to this node. Placement is
  weighted by measured capacity, so a faster machine gets more work.
- On the chat's node, when a prompt pass reads 128 or more new tokens, attention and the
  shared/dense layers use this machine's cores (the performance cores on Apple Silicon), less one
  on machines with more than two. Tokens reused from the prefix cache do not count. Replies and
  shorter passes keep `torch_threads` (default 1).
- `torch_threads` also sets the thread count of the native INT8 and FP16 expert kernels. They run
  on a persistent worker pool that sleeps between calls (default 1, as before).
- When the native kernels are running and every expert in a layer's batch is resident, the batch
  runs in one native call. It runs on a thread pool of min(cores, max(experts in the call,
  `torch_threads`)) threads (the performance cores on Apple Silicon). On macOS this covers FP16,
  BF16 and INT8 experts; FP32 experts stay on torch there.
- Work is split into pieces of at least about 2 million multiply-adds, so a single expert call
  under about 4 million stays on one thread.
- Every expert call runs on the native kernels by default, so a row's result does not depend on
  how many rows share its call. `BRAHMA_NATIVE_GEMM_ROWS=auto` in the node's environment sends a
  call of more than 16 x sqrt(threads) rows (a prompt pass) to a BLAS matrix multiply instead, and
  a number sets a fixed row count (unset or 0 = never hand over). That is faster for long prompts
  but changes the last bits of a result, and with it on hot-expert copies do not cut an expert's
  rows across copies. On one M4 Max with Granite 1B, a 6,000-token prompt's first token took
  11.3 s on the native kernels against 4.1 s on the torch path
  (prototype.md); again on 25 November
  with the experts in RAM and MLX off, 8.9 s without the hand-over against 4.2 s with
  it, and no difference with MLX on (the Mac default). On 7 c7g (Graviton) machines on 24 November
  the hand-over made long prompts 16-21% slower, so leave it off on Linux.
- With chat placement on (the default), this machine may also run chats for your other LAN
  machines when they are busy.
- Read-ahead uses CPU while you type in a chat page, only when no chat runs on this node.

How to control it. Stop the node when you need the machine. Or set these keys in
~/.brahma/config.json and run `brahma service restart`:

| Key | Node flag | Values | What it does |
|---|---|---|---|
| `dense_threads` | `--dense-threads` on `python -m brahma.node` | 0 = auto, 1-64 to set a count | Threads of the Rust engine (dense layers of prompt passes and reply tokens) |
| `torch_threads` | | 0-64, 0 = cores less one | Threads per matmul and for the native INT8 and FP16 expert kernels |
| `native_kernels` | `--native-kernels` on `python -m brahma.node` | `auto`, `on` or `off` | `"off"` uses the torch kernels |
| `chat_placement` | | `"chat_placement": "off"` | Stops this node sending chats to other machines and taking theirs |
| `read_ahead` | | `"read_ahead": "off"` | Stops read-ahead |

For `dense_threads`, `step_threads` and `torch_threads`, any other value stops the node at start.

### Disk

What it holds:

- Converted model files, the expert cache spill, and this node's shard of the hexastore (model
  facts and parameters). Plan for several GB per model; exact size depends on the model.
- The coordinator's route registry: `registry.json` in the coordinator node's data dir
  (`~/.brahma/data/<model>/node_<NN>/` for an installed node).
- Unless `RUSTUP_HOME` and `CARGO_HOME` were set, the native-kernel build keeps the crate cache
  (and, with rustup, the Rust toolchain) in `~/.brahma/cargo` and `~/.brahma/rustup`. This holds
  also when Rust was already installed elsewhere (size not measured). The build output stays in
  the checkout's `native/target/`.

The hexastore shard stores each distinct term once (dictionary-encoded). On the Granite store
this cut the triple tables from 87 MB to 16 MB (developer measurement). A shard
from before 0.4.0 is not supported and is not detected: delete it before updating, and the node starts an empty one. After a ring change hands rows to another node, this
node prunes terms that no remaining row uses.

Freed pages are reused by later writes. The node gives free pages back to the disk when both
hold:

- it has done no model work, no store reads or writes and no rebalance handoff for 300 s
  (config.json `compact_idle_s`; 0 = never)
- at least 64 MB and 10% of the file is free

It works in steps of 4096 pages (16 MB at SQLite's default 4 KiB page size), stopping as soon as
work arrives. A store made before this version is converted first with one full VACUUM, which
holds the store for its whole duration. It runs only when idle and only if free disk is at least
2x the live data + 256 MB. There is no command to compact by hand.

| Setup | Store | Result | Time |
|---|---|---|---|
| Developer measurement | Granite store | 473 -> 379 MB | Conversion 1.6 s, later steps at most 22 ms each |
| Developer measurement | A Qwen store copy | 3.84 -> 3.65 GB | Conversion 17.7 s |

The route registry is kept by the node's front, brahma-expertd. Route writes go to disk from a
background writer thread, which writes the whole file to a temporary file and renames it over
`registry.json`. So a power cut, or a coordinator crash before that thread writes, can lose the
newest route writes. A `registry.db` left by an earlier version is not read; delete it. Renewals repair them: after a restart every listed host gets one lease to renew, a
host is taken off routes its own list leaves out, and it drops experts the registry does not
list for it.

How to control it: delete models you no longer use. Set `compact_idle_s` in
~/.brahma/config.json (0 = never); it is kept when you re-run `brahma init`.

### Network

What the node sends:

- Multicast discovery on the LAN. When `--beacon-peer` or `BRAHMA_BEACON_PEERS` is set, it also
  sends a unicast copy of each beacon to each listed peer on the same UDP port every beacon
  interval (0.5 s by default; names are resolved once at start).
- gRPC message passing between vertices. Traffic is per token and grows with the number of
  nodes.
- Each node renews its expert lease with the coordinator every 2 s (a short digest when its
  expert set has not changed). It sends its telemetry separately every 4 s.
- When the leader's membership view is larger than 1,024 bytes of JSON, LAN members fetch it
  from the leader over the gRPC port instead of reading it from the beacon.
- About 2 s after start the node runs one short probe (budget about 8 s) to the configured
  mothership: gateway ping, latency, hops and a bandwidth test of up to 32 MiB per transfer over
  2 streams each way. Hop count comes from the system `traceroute`, when one is installed. After
  that it runs a 2 s latency check every 10 minutes. With no mothership configured, only gateway
  latency is measured.
- Probes go only to the gateway and the motherships you configure (`brahma init --mothership`,
  or the `BRAHMA_MOTHERSHIP` environment variable as a fallback), never to third-party hosts.
- With allowlisted internet peers, the node also repeats the TLS hello to each peer every 40 s.
  Mesh RPCs to those peers go over the same pinned TLS connection.
- Hedged expert calls can add duplicate expert calls, capped at about 10% of batches plus a
  burst of 4, and only when an expert has a second copy.
- The coordinator copies expert weights between machines in two cases. Co-activation placement
  moves them only between LAN members, at most a quarter of a group's experts per plan. A zone
  re-plan moves a layer to another zone (not capped per plan; the zone can hold allowlisted
  peers). Both start 4 moves per control-loop tick by default.
- Under board placement, which the installed service uses once a peer is allowlisted, the
  coordinator also pings one member of each zone every 5 s while no recent expert calls to that
  zone give a round trip.
- Chat placement (on by default) sends a chat's prompt to the LAN machine that runs it and
  streams the chat's events back to this node.
- With `--token-routes on`, the node asks LAN hosts to read the experts a prompt will likely
  need (at most 512 expert ids per request).

How to control it. Run on a wired or fast Wi-Fi network. Then:

| Setting | What it does | Notes |
|---|---|---|
| `brahma init --mothership host:port` | Sets the mothership | |
| `--net-probe off` on `python -m brahma.node` | Turns calibration off | `brahma init` does not expose this flag, so the login service always runs it |
| `--hedge off` on `python -m brahma.node` | Turns hedging off | `brahma init` has no flag for it |
| `--graph-placement off` and `--link-adapt off` on `python -m brahma.node` | Turn off co-activation moves and zone re-plans on link changes (and their pings) | No `brahma init` flag or `config.json` key |
| `"chat_placement": "off"` in ~/.brahma/config.json, then `brahma service restart` | Turns chat placement off | `--chat-placement off` on `python -m brahma.node` |

### Ports

| Port | Use | When it is open | If another program holds it | How to change it |
|---|---|---|---|---|
| gRPC on 47101 | The LAN port, mesh traffic between vertices | Default | Moves to a free port the OS picks (see below) | `brahma init --port` |
| Dashboard on 8077 | Chat and pages | Default | Moves to a free port the OS picks (see below) | `brahma init --dashboard-port` |
| UDP 47100 | LAN discovery; unicast beacons from `--beacon-peer` use the same port. `python -m brahma.node` defaults to 45007 unless `BRAHMA_MCAST_PORT` is set | Default | | |
| Mothership's `host:port` (47110 is the `brahma probe-server` default) | BNP probes over TCP, outbound to the port in each mothership's `host:port`. Inbound only if you run `brahma probe-server` | Probes at start and every 10 minutes | | `brahma probe-server --host`, `--port` |
| TCP 47102 inbound | Federation (TLS) | Opened only once a peer is allowlisted (or the public pool or a relay port is on) and the service restarted. Bound to 0.0.0.0 by the login service; on `python -m brahma.node` it binds the gRPC address unless `--federation-bind` is given | Never moves, because peers allowlist `host:port` and port forwards dial that number. The node stops and says so | `brahma init --federation-port`, and tell your peers |
| Relay port (`--relay-port`, e.g. 47103) | Relay for nodes behind NAT | When set | Does not move | `--relay-port` |
| TCP 47180 inbound | Paired devices (WebSocket, every frame after the handshake sealed with AES-256-GCM) | Opened only when `devices_port` is set (by the first `brahma device pair`) and the service restarted. On the gRPC listen address (all interfaces only with `--lan`) unless `--devices-bind` is given | Does not move | `brahma device pair --port` (first pair only), or `devices_port` in `~/.brahma/config.json`. `--devices-port 0` on `python -m brahma.node` turns it off; `--devices-bind` sets its address, and `brahma init` has no flag for it |
| TCP 47191 inbound | The chat for paired phones over TLS ([phone.md](phone.md)) | Opened only when a phone is paired and the node has a certificate for its HTTPS name | | |
| TCP 47181 inbound (the devices port + 1, or `devices_tls_port`) | The browser host page over TLS (node-https.md) | Opened only when the devices port is on and the node has a certificate for its HTTPS name. On the same address as the devices port | | `devices_tls_port` |
| TCP 8443 | Team listener ([sign-in.md](sign-in.md)) | Opened only after `brahma remote enable` and a restart. Bound to 0.0.0.0 by default (127.0.0.1:8443 with `--behind-proxy`) | Does not move | `brahma remote enable --listen` |

When the gRPC port or the dashboard port moves, the node logs the new port. Peers learn a moved
gRPC port from its beacon. `<data dir>/node_NN/ports.json` records both, so `brahma status` and
`brahma open` reach a moved dashboard. The relay port, the devices port 47180 and the team
listener 8443 do not move either: each stays on the number you set.

A second copy of a node that is already running with the same node id and data directory is
refused before it takes any port (`node N is already running (pid P) with data in DIR`). Two
copies would corrupt its store.

### Senses host (voice and eyes)

The senses host is a separate process (`brahma-expertd senses`), started on first voice
or eyes use.

Starting:

- The node starts it on a background thread. While it is starting or cannot start, the
  dashboard's senses routes answer HTTP 503 `unavailable` at once instead of waiting, and voice
  and the camera show the message.
- Only speech waits for a start, up to 15 s: turning listening on, `say`, a spoken reply, and
  `speech_tts`/`speech_stt` served to LAN members.
- A host that exits during startup counts as failed at once; one that does not answer within
  15 s counts as failed then.
- After a failed start the node does not start it again for 5 s, doubling up to 60 s, and every
  senses call fails at once meanwhile. A good start resets this.
- That wait is kept in the node's memory. `brahma senses say` and `brahma senses test-mic` start
  the host themselves, so they do not share it and wait up to 15 s for their own start.

Running:

- Its output goes to `~/.brahma/run/senses.log`.
- It exits when the node exits or after 30 minutes with nothing to do.
- It listens on a Unix socket in `~/.brahma/run` (on Windows, a loopback port named in `run/senses.port`).
- The microphone is live only while a chat page is open and visible.
- The camera opens only after you turn it on with the camera icon in the chat's message box (next to Send) (it
  starts off), and only while a chat page is open (it closes 10 s after the page's last
  heartbeat). It also opens for the one `brahma senses eyes` command you type.

Models on disk:

| Part | Models | Size |
|---|---|---|
| Voice | Parakeet about 0.67 GB, Kokoro about 0.12 GB, plus Silero VAD and CED-Tiny | about 0.8 GB |
| `camera` | RF-DETR Medium 121 MB, PP-OCR 32 MB and MediaPipe 14 MB | about 0.2 GB |
| `vision-perception` | The `camera` models, plus Grounding DINO tiny 690 MB and Depth Anything V2 Small 99 MB | about 1 GB |

How to control it: turn off Brahma Perception, or one of its parts, in Settings or with
`brahma capabilities disable perception` (or `perception.vision`, `perception.hearing`). Do not
use voice or eyes. Delete the model folders under `~/.brahma/models` ([voice.md](voice.md),
[vision.md](vision.md), [capabilities.md](capabilities.md)).

### Paired devices

- The node keeps every expert it gives a device, so its RAM use does not drop. It skips
  computing an expert while a device answers for it. It computes it itself when the device times
  out, disconnects or answers anything but OK.
- When a device attaches, the node reads each assigned expert, checks it against the signed
  release when the model has one, and hashes it before sending it.
- Network: the hidden-state rows for experts a device holds go to that device and back. When a
  device attaches, the node sends it the raw FP16 weights of each expert it assigns (up to the
  device's budget; sent again on each new connection).
- Pairing state is in `~/.brahma/devices.json` (mode 0600), which holds no device keys.
- The devices port is served by the node's brahma-expertd, with the experts it hosts natively.
  `brahma device run` (the Python reference device) needs the optional `websockets` package
  (`brahma-mesh[devices]`), which `./install.sh` does not install.

How to control it: `brahma device revoke ID`. To close the port, remove `devices_port` from
`~/.brahma/config.json` and run `brahma service restart`.

### Connectors (MCP)

- The MCP servers you add, each its own process, started when used and stopped after 5 idle
  minutes.
- A connector for a remote service sends what the chat reads or sends through it off this
  machine.
- Config is in `~/.brahma/connectors.json`. Secrets are in the macOS login Keychain, or
  `~/.brahma/connector-secrets.json` (0600) on Linux and Windows.

How to control it: `brahma connectors list`, `brahma connectors remove`
([connectors.md](connectors.md)).

### MCP server (for Claude)

- A process the Claude app starts (`brahma mcp serve`) and talks to over its pipes. It listens on
  no network port.
- It reads and writes the chat store in `~/.brahma/chats/` (taking `chats/.lock`, shared with
  the dashboard), and writes Markdown notes in `~/.brahma/imports/claude/context/notes/` (0600, at
  most 256 KB each and 2,000 notes).
- `ask` connects only to this node's dashboard on 127.0.0.1, with the launch key from
  `~/.brahma/run/dashboard-<port>.json`.

How to control it: remove it from the Claude app's MCP settings (`claude mcp remove brahma`, or
the `mcpServers` entry in `claude_desktop_config.json`) ([mcp-server.md](mcp-server.md)).

### QoS

Probe sockets are marked with DSCP per lane: pings as AF41, bandwidth transfers as Lower Effort
(LE). Routers that honour DSCP can then let other household traffic go first. Only probe sockets
are marked today; gRPC mesh traffic is not. Routers that cannot read DSCP can match by port
instead: 47101 for gRPC, and the mothership's port (47110 by default) for probes.

## How the live features behave

### LAN discovery and membership

Nodes on the same LAN find each other by UDP multicast, with HMAC-signed beacons. On networks
without multicast, such as cloud VPCs, a node sends unicast copies to listed peers with
`--beacon-peer` / `BRAHMA_BEACON_PEERS` on `python -m brahma.node`. This is not yet in
`brahma init` or the login service.

Membership rides out a busy or briefly silent machine:

- A LAN peer this node has not heard for 3 beacons (1.5 s by default) stays in the view while
  another peer it hears still reports hearing it. Once nobody does, it is marked suspect and
  dropped after 3 s more.
- The coordinator marks a host suspect when its lease renewals lapse (6 s) or it leaves the view.
  It then at once stops sending it calls for experts that have another live copy.
- It keeps the host routable for the experts it holds the only copy of for 15 s, before
  re-homing those. The hold is shorter if the coordinator's ping finds its process gone
  (connection refused, or another node at its address).
- If the host renews and is in the view again in that time, the coordinator puts it back on its
  routes for the experts it still lists. No weights are copied.
- A node that stops cleanly sends a signed leaving beacon, and its LAN peers drop it at once.
- Beacons carry a boot id and sequence number, so a replayed old beacon is refused.
- Once both machines' clocks are set (on or after 2024-01-01), a beacon whose signed send time is
  more than 60 s from the receiver's clock is also refused. So keep LAN machines' clocks within
  60 s of each other (as LAN calls already need). A machine whose clock is not set yet, such as a
  Pi before NTP, is still heard under the boot id and sequence rules.

| Flag on `python -m brahma.node` | Default | What it does |
|---|---|---|
| `--lease-hold SECONDS` | 15 | How long the coordinator holds a suspect host's sole copies |
| `--beacon-suspect SECONDS` | 2 x the beacon window | How long a silent LAN peer stays as suspect |

These are on `python -m brahma.node` only; `brahma init` and `config.json` have no setting for
them.

### Placement

- The node profiles its CPU, disk and RAM. Vertices are placed weighted by capacity.
- Expert migration, cloning of hot experts and hibernation are live.
- Hot-expert copies (`--hot-expert-copies N`, off by default) keep extra copies of the experts
  that fire on at least half of a layer's tokens, on machines whose RAM has room. Answers do not
  change. On 8 and 24 AWS machines on 22 November they made the first token of an 8,000-token
  prompt 25-34% faster, but slowed 16 chats through one entry node by 11%
  ([getting-started.md](getting-started.md#hot-expert-copies-optional)). A second test on 7
  machines on 24 November, after the prompt-pass changes of 0.5.1130b, found no long-prompt gain
  (raw runs `bench/aws/results/ghl-7-*`, PR #254).
  The 22 November gain needed hosts on the Rust kernels at FP32, FP16 or BF16 without the BLAS
  hand-over ([CPU](#cpu)), which is the default. With `BRAHMA_NATIVE_GEMM_ROWS=auto` the copies
  are kept but do not split a prompt pass.
- Co-activation placement: experts the model picks together for the same token move onto the
  same machine, a few at a time, with the same text. With board placement, layers move away from
  zones whose links slow down and back when they recover. It is on by default and measured on
  one Mac only. Turn it off with `--graph-placement off` / `--link-adapt off` on
  `python -m brahma.node`; there is no `config.json` key.

### Expert calls: hedging, deadlines and learned latency

Hedged expert calls (live, on by default). On real models, when a host's expert batch runs past
its learned reply time, its unanswered experts are re-sent to another live copy, and the first
answer wins. It only engages when an expert has a second copy, such as a sprouted clone, so it
never fires on a one-node mesh.

Expert call deadlines (live, no setting). On real models, each host's expert batch has a
deadline learned from its reply times:

- The deadline is 10 x its estimated p99 reply time (the mean plus 4 x jitter), kept between 2 s
  and 20 s, plus 2 ms per row. It is 20 s plus 2 ms per row until its reply time is known.
- The rows counted include those of this node's other calls still out to that host, since the new
  call waits behind them: at most 20 s worth, and none for a host that was late in the last 5 s.
- A host that misses it, cannot be reached or answers with a malformed result is skipped for the
  rest of that layer. Its experts are sent to another copy, or computed on the chat's node from the
  model files when that host held the only known copy. When the chat's node cannot compute the
  expert itself (for example it has no model file for it) and that host holds the only known copy,
  the host is asked again on a later attempt, so a host that only paused does not end the reply if
  it answers within the remaining retries. This is covered by tests and has not been rerun across
  machines.
- Late is not dead: a host that only missed a deadline keeps its expert routes. It is skipped by
  every layer and chat on this node for 5 s only on a second miss, by a call sent after the first
  miss and within 5 s of it. A call already out when the first miss came is the same stall and does
  not count. A host that cannot be reached, or answers with a malformed result, is skipped for 5 s
  at once.
- Misses are counted as `deadline`, and unreachable hosts as `unreachable`, under
  `performance.routing.reply_status` in node telemetry.

Experts the mesh cannot serve (live, no setting). On real models, the expert is computed on the
chat's node from the model files:

- at once when it has no live host (for example its host's lease lapsed while busy);
- or after 2 rounds without an answer (a failed route lookup counts as one).

Experts computed this way are counted as `local_rescues` under `performance.routing` in node
telemetry. Each lookup that finds no live host is counted as `no_route` under
`performance.routing.reply_status`. The rows count in the response's `privacy.local_fallback_rows`.

When the local computation fails (for example the node has no model file for the expert), the node
logs `layer N: computing K expert(s) here failed: ...`, stops trying those experts locally in that
layer, and keeps asking the mesh with the normal backoff (0.02 s doubling, at most 0.8 s). It
reports `experts [...] unavailable after retries` only if no host answers in the remaining attempts
(10 in all). A host that comes back, or a lease that returns, meanwhile is used.

Rounds refused only for load still wait, up to 30 s, and those experts are not computed locally. A
layer still refused for load after 30 s keeps backing off through its remaining attempts, then
reports the same error.

Learned path latency on large meshes (live):

- A model trained only on round trips this node timed itself on real expert calls predicts call
  latency and jitter to each peer. Peers' self-reports are never used.
- While it is in use, routing to LAN members uses this node's own recent round trip to a member,
  or the prediction when it has none, in place of the fixed board estimates. Federated peers keep
  their handshake or live round trip.
- Hedging uses the prediction for a host with no reply history yet, so it can be hedged on its
  first calls.
- It is in use only with at least 5 measured peers. Its median relative error on held-out peers
  must be at most 0.5 and at most 0.8 x the board estimates' error on the same peers.
- State is under `latency_model` in node telemetry. `hedging.prior_deadlines` counts hedge
  deadlines computed from a prediction (each deadline lookup, not each hedge sent).
- Tested on synthetic meshes only, not measured on a real mesh of that size.

| Setting | Default | Values |
|---|---|---|
| `--latency-model auto\|on\|off` on `python -m brahma.node`, or `latency_model` in `config.json` | `auto` | `auto` trains only on meshes of more than 24 members, `on` at any size, `off` never. Any other value stops the node at start |

### Prompts and chats

| Feature | Status | Settings | Notes |
|---|---|---|---|
| Read-ahead: the chat page sends its draft while you type and the node prefills it into the prefix cache | Live, on by default; private mode only | `--read-ahead on\|off` on `python -m brahma.node`, config `read_ahead` | [Read-ahead](#read-ahead) |
| Prompt scheduling: replies keep moving when several chats share a node | Live, on by default | `--prompt-chunk-ms` 250; config `prompt_chunk_ms` | [Prompt scheduling](#prompt-scheduling) |
| Chat placement: a new chat may run on a less busy machine of your own LAN that serves the same model when this node is busy (never a federated peer) | Live, on by default | `--chat-placement on\|off`, config `chat_placement` | [Chat placement](#chat-placement) |
| Token-route expert warming | Live, off by default; not recommended | `--token-routes on\|off`, `--token-routes-mb` 0-4096 (default 16); config `token_routes`, `token_routes_mb` | [Token-route expert warming](#token-route-expert-warming) |
| Knowledge from chats: facts read out of finished replies and the prompt's documents into a local store, with a reasoner and your own rules | Built, on by default | `--knowledge off`, config `knowledge` or Settings | The facts never leave the machine |
| Prompt-row compression: a long prompt's rows sent narrower between machines (FP16 on the first and last two layers, INT8 or FP8 between) | Built, off by default because it changes replies | `--prefill-compress off\|int8\|fp8`, config `prefill_compress`; `--prefill-compress-links board\|lan`, config `prefill_compress_links` (default `board`, only between boards; `lan` for separate machines that all keep `--board 1`) | Never on a node's own rows, to federated peers or under full precision. On AWS at 4 to 50 machines, INT8 rows changed the reply to 23 and FP8 rows to 44 of 88 prompts (section) |

The flags are on `python -m brahma.node`. AWS round 7 ran on 17-18 November 2026
(prototype.md).

#### Read-ahead

The chat page sends its draft to the node:

- on a 700 ms typing pause;
- once an attachment is read;
- again after its own reply ends. A busy answer is retried every 1.5 s, up to 20 times.

The node prefills the part of the draft more typing cannot change into the prefix cache, so
sending the message prefills only its end.

- It runs only in private mode, with the prefix cache on, while no
  chat runs on the node, and only when at least 16 new tokens are left to read.
- A chat that arrives waits for a read-ahead of its own text and cancels any other.
- Connector, camera, room, voice and continue requests are not read ahead, and neither are team
  members' drafts (`/api/read_ahead` answers 403 to a member).
- A draft the user then changes costs wasted work, never a different reply.
- Counters are under `performance.read_ahead` and `performance.prefix_cache.tokens_reused_ahead`
  in node telemetry.

| Setup | Model | Result | Compared with |
|---|---|---|---|
| One Apple M4 Max, ~500-token questions, 3 runs each | Granite 3.1 1B | Prompt pass 209-214 ms | 355-415 ms cold |
| AWS round 7, a 2,000-token message, 1 c7g node | | First word in 0.41 s | 10.5 s cold |
| AWS round 7, a 2,000-token message, 8 c7g nodes | | First word in 0.44 s | 12.8 s cold |
| AWS round 7, a 2,000-token message, 24 c7g nodes | | First word in 0.45 s | 12.7 s cold |

#### Prompt scheduling

On a token node, prompt passes take turns fewest tokens left first. A prompt gains 1,024 tokens of
priority for each turn another prompt takes while it waits. Only when another chat would wait is a prompt split into chunks of about
`--prompt-chunk-ms` of work, with a decoding chat's step run between chunks (a chunk waits up to
`--prompt-chunk-ms` for a step in flight). Chunk sizes come from this node's measured prompt speed
(`rate_tok_s`; before any pass is timed, from its decode steps). Chunks start at most 256 tokens
and double after each one that used its whole size in under half of `--prompt-chunk-ms`; the first
slower one ends this slow start (`slow_start` in telemetry). A chunk is never held at 128 tokens
when that is more than `--prompt-chunk-ms` of work: on a slow mesh (Ergo on CPUs reads ~3 prompt
tokens a second) chunks are a few tokens, so a reply pauses about `--prompt-chunk-ms` at most. A
prompt with at most 512 tokens left that is also at most one chunk of work never waits for a turn,
as long as one pass can take it: it runs beside a long one, so a short chat's first token does not
wait for someone else's long prompt.

While chats are decoding, a prompt chunk (or a short prompt) rides in the decode batcher's next step:
its tokens join that step's one engine call, so they share its expert round trips, and on a mesh
those round trips are most of a step. The decoding chats then lose one step, not a step plus a
chunk. A chunk runs on its own, with a step let through first, when it can't ride: the Rust engine
is not loaded, the chunk carries the chat page's "what fired" probe, or a member sits across a WAN link while `--decode-wan` is `never` (a step never
sends an expert there and a prompt may). Ridden chunks run each row on its own, so their last bits
can differ from a one-chat prompt pass, which may use the 4-row matrix product. They are not timed,
because their time is the whole step's. `rides` in `performance.prompt_sched`, and `rides` and
`ride_tokens` in `performance.decode_batch`, count them. State is under `performance.prompt_sched`
in node telemetry.

| Setting | Default | Values |
|---|---|---|
| `--prompt-chunk-ms`, config `prompt_chunk_ms` | 250 | 0-60000; 0 = never split |

| Setup | Result | Compared with |
|---|---|---|
| AWS round 7, one c7g.2xlarge, four 1,700-token prompts sent during a reply | The first two started in 31-32 s | 57-59 s with the earlier defaults of 1500 ms and 2 slots |
| Same | The reply's longest pause was 0.27-0.30 s | 23.8 s unscheduled |

#### Chat placement

When this node already runs a chat, a new chat runs on a member of the owner's own LAN mesh that
serves the same model and is at least 2 chats less busy. Its events stream back to the chat page,
and the result gives that member's node id in `placed_on`.

- Only members whose signed beacons this node hears itself and that it trusts are asked, never a
  federated peer. The timeout is 0.4 s, and their answers are reused for 0.4 s, so a burst of
  chats asks once.
- A prompt whose prefix this node's cache holds by half or more stays here, shard requests stay
  here, and a chat the member cannot start runs here.
- A machine with it off neither moves its chats nor takes chats from others.
- Counters are under `chat_placement` in brahma-expertd's `status`.

| Setup | Result | Compared with |
|---|---|---|
| AWS round 7, 16 chats sent at once, 24 nodes | All finished in 13-20 s | 65-74 s |
| AWS round 7, 16 chats sent at once, 8 nodes | All finished in 23-27 s | 70-75 s |

14 of the 16 chats ran on other machines.

#### Prompt calls per host

A token node's prompt passes keep at most 2 expert calls outstanding to any one host, shared
between all of its prompt passes. The other chunks wait on this node, not in the host's queue, and
reply steps never wait. It matters when every node on a mesh reads long prompts at once. brahma-expertd runs reply steps in their own lane, ahead of prompt work. Before
these changes (PR 277, merged 30 November), AWS round 9 on 8 machines stalled: hosts' queues
outgrew the call deadlines, short chats waited 543 s for a first token and the hosts sat 85%
idle. On 6 node processes on one Mac, short chats' first token went from 38.6 s to
1.6 s with PR 277, with the same replies. The fix has not been rerun on AWS yet
(performance.md). A
brahma-expertd built before PR 277 has no lanes: rebuild it (`cargo build --release` in `native/`)
and run `brahma service restart`. There is no setting for either; `gate_waits` in
`performance.routing` counts the waits.

#### Token-route expert warming

The node counts which experts each token id is routed to (hashed, in this node's RAM only, never
in telemetry or on disk).

- Before a prompt pass of at least 32 tokens, it reads the prompt's likely experts into free
  cache slots on this node and on the LAN members that host them (the `warm_experts` op, expert
  ids only).
- Before each decode step, it reads the next token's likely experts that this node hosts.
- It never evicts.
- State is under `performance.token_routes` in node telemetry.

| Setup | Result | Compared with |
|---|---|---|
| AWS round 7, Qwen1.5-MoE on 8 nodes with 1.5 GB of experts each, with it on | 2 of 4 prompts failed, and the rest took 16-87 s to the first word | No failures and 19-23 s with it off |

### Several models

Several models on one node and one mesh:

- Extra converted models run beside the primary (`--extra-model`, config `extra_models`). Each
  has its own token engine in the same expert cache and RAM budget.
- A model is picked per chat from its prompt (orchestrator v1, `--orchestrator` on
  `python -m brahma.node`, no `config.json` key).
- An extra model's experts go only to trusted members that host it, never to public peers.
- A node that checks signed releases does not load extra models.
- Members share experts only with members whose primary model is the same. A mesh may hold nodes on
  different primary models: each group serves its own model, with its own coordinator
  ([details](architecture.md#which-model-a-member-runs)). The node log names members that run another model.
- Load fallback: a chat that waits more than 2 s for a busy model runs on a smaller model with a
  free slot (`load_fallback` in `config.json`; [details](architecture.md#load-fallback)).

It is live, off until `extra_models` is set, and measured on one Apple M4 Max node only
([architecture.md](architecture.md#several-models-on-one-node-and-one-mesh)).

### Paired phones and tablets

`brahma device pair` gives a device some of this node's experts over the attach protocol
([devices.md](devices.md), [attach-protocol.md](attach-protocol.md)). The node computes any
expert a device does not answer in time. It is live, off until the first `brahma device pair`
and a restart.

The debug APK ran on five Google devices on AWS Device Farm (Pixel 10, Pixel 11 Pro, Pixel 8a,
Pixel 6 Pro, Pixel Tablet). They were paired with an EC2 parent in another region over the
internet, which only debug builds allow (the release app refuses public parent addresses).

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| Five phones in us-west-2 attached to a 2-node mesh in us-east-1 (2026-11-15, round 4) | Granite | One chat 5.6 tokens/s; four chats 10.1, with the same text | 5.7 and 10.2 without phones | prototype.md |
| The same setup on 2026-11-14 | Granite | One chat 0.9; four chats 6.2 | 6.3 and 7.7 without phones | prototype.md |
| Samsung Galaxy (SM-S948U1, Android 17) on the same Wi-Fi as a Mac parent (2026-11-15) | | Held 222 experts and answered 253 calls in its first test with no fallbacks | | prototype.md |

### Versions and protocol

- `brahma --version` prints the version. `brahma update` prints how to update by hand and never pulls.
- A running node checks for a newer release morning and night while idle, retries a failed check, installs
  the release and restarts (releases.md). Settings > Updates, or
  `"auto_update": false` in `config.json`, turns that off.
  `brahma status` shows the software and Brahma protocol version per node.
- Nodes refuse peers with another protocol major (see releases.md).
- This version speaks Brahma protocol 3.3 (`brahma --version` prints it).

| Protocol | What it added |
|---|---|
| 3.0 | Sends expert weights between nodes as safetensors, not pickles |
| 3.1 | Streamed expert batches and a 4 MiB + 64 KiB message limit on the federation port |
| 3.2 | Several models per node (0.4.0) |
| 3.3 | Framed expert batches and the FP8 encoding (0.5.946b) |

How this version treats older nodes:

- A 3.2 node (0.4.0) meshes with it.
- This version refuses every node below 3.2, which includes protocol 3.0 and 3.1 development builds,
  2.x, and the tagged 0.3.0 release and earlier (protocol 1.0, plaintext LAN port). They show as
  refused in `brahma status`.

Update every node of a mesh together.

## Speed on CPU (measured)

Brahma runs on CPU. This section collects the measured speeds and the settings behind them.

### Measured speeds

| Setup | Model | Result | Compared with | Source |
|---|---|---|---|---|
| One MacBook, 0.3.0 | Granite | 28-34 tokens/s | | |
| EC2, CPU only, one c7g.2xlarge (2026-11-15, round 4) | Granite | One chat 10.9 tokens/s | | prototype.md |
| EC2, CPU only, 8 to 24 nodes (round 4) | Granite | One chat 7.0-7.3 tokens/s | | same |
| EC2, CPU only, 16 to 24 nodes, BF16 experts (round 4) | Qwen1.5-MoE-A2.7B | One chat 5.4 tokens/s | | same |
| EC2, CPU only, 9 machines: one r7g.8xlarge and eight r7g.4xlarge (round 4) | Qwen3-235B-A22B | One chat 0.4 tokens/s | | same |
| Round 7 (17-18 November 2026), 9 r7g.4xlarge | Qwen3-235B-A22B | One chat 1.0 tokens/s | | `bench/aws/round7/README.md`, not in the repository yet |
| Round 7, one r7g.8xlarge and 12 r7g.4xlarge | Qwen3-Coder-480B-A35B (not a `brahma init` preset) | One chat 0.9 tokens/s | | same |
| Round 5 (2026-11-16, main at 5f81ecf, Rust kernels built), one c7g.2xlarge | Granite | One chat 18.9 tokens/s | | prototype.md; `bench/aws/round5/README.md` |
| Round 5, 24-node mesh, four chats on every node at once, native expert server with its Rust fan-out (`--expert-server native` and `--native-dispatch on` on `python -m brahma.node`) | | 260.0 tokens/s in total | 69.6 | same |
| Round 5, one chat on 8 to 24 nodes, same layout | | 11.0 tokens/s | 6.8-7.1 | same |
| Round 5, a single machine, that layout with or without the fan-out | | 4-34% slower | | same |
| Local M4 Max, one node, `auto` (PR #114) | Granite | 54.6 tokens/s one chat, 80.4 with four | All-Python 54.3, 81.4 | |
| Local M4 Max, three node processes on the same machine, `auto` (PR #114) | Granite | 34.2 one chat, 66.6 with four | All-Python 20.0, 43.8 | |
| AWS round 6 (2026-11-17, commit 92337e1, c7g nodes in three AZs of one region), one c7g.2xlarge, `auto` | | 18.1 tokens/s one chat | All-Python 18.0 | prototype.md; `bench/aws/round6/README.md` |
| Round 6, one entry node on 8 and 24 nodes, `auto` | | 40-67% more tokens/s than all-Python | All-Python | same |
| Round 6, four chats on every node, 8 and 24 nodes, `auto` | | 127.4 and 329.1 tokens/s in total; p99 per token 0.34 and 0.37 s | All-Python 37.2 and 73.5; p99 1.94 and 3.27 s | same |
| AWS round 7 (17-18 November 2026), 8 c7g nodes, `auto` | Granite | 12.8 / 29.4 / 117.3 tokens/s (1 chat / 16 chats / four chats on every node) | All-Python 8.2 / 21.0 / 43.7; explicit `--expert-server native --native-dispatch on` 12.7 / 30.1 / 120.6 (level) | prototype.md |
| Round 7, 8 nodes, a 1,700-token prompt, after the 256-row rule (below) | | First word in 10.4 s under `auto` | 41-49 s before it; 8.9 s all-Python | same |
| 8 AWS machines, 18 November, long prompts, brahma-expertd, while prompt batches still went to brahma-expertd (before the 256-row rule; not re-run) | | First token 33 to 34 s at 4,116 tokens and 109 to 110 s at 8,217; replies at 4,116 tokens at 91 to 92 ms per token | Python serving 31 to 33 s and 114 to 116 s; 107 to 118 ms | performance.md |
| 8 AWS machines, brahma-expertd before PR #128 (same code) | | 152 to 182 s at 4,116 tokens and 235 to 272 s at 8,217 | 4 to 6 times and about 2 times as long as Python serving | |

Notes:

- Round 5 measured explicit layouts. Round 6 measured the `auto` default.
- The text was the same in every layout in rounds 5 and 6.
- Round 6's `auto` aggregate is 4% and 6% below the layout that sends every expert call, the
  node's own included, through brahma-expertd and the fan-out.
- `auto` is not measured across regions or with federated peers.

### The native data plane

Since PR #114 both flags default to `auto`. There is still no setting for them in `brahma init`
or `config.json`. Under `auto`:

- brahma-expertd, when its binary is installed, serves other hosts' calls
- the Rust fan-out, when `brahma._native` is installed, sends a layer's batches to other hosts
- the node's own experts stay in-process

Prompt passes and reply steps both go to a host's brahma-expertd.

| Flags | Layout |
|---|---|
| `auto` (default) | As above |
| `--expert-server native` | Use only to send even the node's own experts through brahma-expertd  |

brahma-expertd is not used in these cases:

- under emulation (`python -m brahma.node` emulates unless `--no-emulate`; the installed node
  passes `--no-emulate`)
- with an expert precision other than fp32, fp16, bf16 or int8
- when no binary is found

The node then serves its experts in Python and logs why, for example
`node N: brahma-expertd not used (--expert-server auto), serving experts in Python: ...`. It logs
this at INFO under `auto` and as a WARNING under `native`. brahma-expertd's own log lines (Info
and above) appear in the node's log (`brahma logs`), prefixed `brahma-expertd: LEVEL:`.

The Rust fan-out is skipped without a log line only under emulation. Spot checks, work receipts
and privacy accounting run on it. A missing `brahma._native` is logged (INFO under `auto`, WARNING
under `on`).

`install.sh` and `install.ps1` build `brahma._native` (which includes the fan-out) and
brahma-expertd, and `install.sh --upgrade` rebuilds both. `BRAHMA_EXPERTD` points the node at
another binary.

The node talks to its brahma-expertd over loopback TCP (`127.0.0.1`, a port the child picks).
Each connection must prove a secret the node draws at every start and hands the child on its
stdin, so other local users and programs cannot drive it. Nothing needs to be opened in a
firewall for it.

### Expert precision when RAM is short

On ARM Linux, torch's FP16 expert kernel measured about 59x (4 threads) to 110x (1 thread) slower
than FP32. That is one manual microbenchmark on AWS Graviton, torch 2.15 aarch64; not measured on
a Pi.

When the native kernels are running and the experts are stored in FP16 (any converted model),
`auto` first uses native FP16. The FP16 weights are computed in FP32 arithmetic, so the numbers
match FP32 up to summation order, from half the RAM. The node counts as FP32 for routing and
verification. The slowdown above is torch's FP16 kernel. The native kernels have not been
measured on ARM Linux, a Pi or Graviton.

Without them (or with `native_kernels` off) the exact kernel is FP32. Without the Rust kernels,
FP16 runs on qkern's native FP16 kernel or torch's, whichever `BRAHMA_FP16_KERNEL=auto` (the
default; `native` or `torch` forces one) timed faster once per expert shape. That kernel is not
measured on Graviton or a Pi either, so the 59-110x figure is for torch's FP16.

When a node's hosted experts do not fit its RAM budget at that exact kernel, the default expert
precision (`auto`) chooses one:

1. It measures on this host the row time of each option: FP32 with a partial cache; FP16 or
   BF16, whichever measured faster; with `auto-int8`, also INT8 when the expert's dimensions are
   multiples of 32.
2. It adds the expected cost of reloading the experts that option's cache cannot hold, assuming
   every hosted expert is equally likely.
3. It picks the cheapest: FP32 on a tie, and INT8 only when the other choice costs at least 1.5x
   as much.

The option is `--expert-precision auto|auto-int8|fp32|fp16|bf16|int8` on `python -m brahma.node`,
which `brahma init` has no flag for. The login service takes it from `expert_precision` in
~/.brahma/config.json.

What was measured:

- Before BF16 and INT8 were candidates, every Graviton host short of RAM with Qwen1.5-MoE picked
  FP32 with a partial cache, and decode ran 1.8x faster than forced FP16 on 8 nodes.
- The cost model counts decode rows only. The prompt pass misses more experts, so the first
  token was slower (22.1 s against 4.2 s in that run). An 8-token reply finished sooner with
  forced FP16 (0.4 against 0.2 tokens/s).
- In round 4 (2026-11-15) `auto` chose FP32 for Qwen1.5-MoE on 16 to 24 nodes and for
  Qwen3-30B-A3B on 8, where forced BF16 was about 1.4-1.9x faster for one chat
  (prototype.md).

A RAM budget large enough for the exact kernel (`brahma init --cache-pct`) is still best. The
node log line `node N: K experts don't fit B MB at FP32; ...` shows the choice and the measured
costs (prototype.md).

## What it would earn (planned)

The public mesh will let nodes contribute compute to requests from other people. The proposed
reward model is below. It is a proposal for discussion, and every number is a hypothesis.

### Credits, not a token

Rewards launch as credits and, for operators who qualify, fiat revenue share paid through a
licensed payments provider. Rewards will not launch as a cryptocurrency or speculative token. A
token would raise questions under securities law, money transmission rules and tax law in many
countries. Any token idea would need full legal review before it is even proposed publicly.

Credits can be spent on Brahma Pro, API usage and, later, other services. Cash payouts depend on
the country you live in, identity and tax checks, and minimum thresholds.

### How work is counted

Built today (accounting only): credits = verified rows x kflop_per_row / 10^6 per operator
(verified GFLOP), from verified receipt logs (`brahma receipts export`, `/operator`). There is no
uptime or reputation multiplier. The units and multipliers below are a proposal for payouts.

| Unit | Meaning |
|---|---|
| Verified token | A token whose computation through this node's vertices passed verification |
| Expert call | One routed expert execution on this node, verified by sampling |

Proposed weighting:

| Factor | Proposal |
|---|---|
| Capacity | Work on a node with more measured capacity is not paid more per unit; it simply receives more units. Weighting is per unit of verified work |
| Uptime | A multiplier for nodes that stay online and reachable for long stretches, because stable nodes let us keep experts in place instead of migrating them. Hypothesis: up to 1.25x for 95%+ uptime over 30 days |
| Reputation | New nodes start with a lower multiplier and earn it up through clean verification history |

### Payout thresholds (hypothesis)

| Item | Proposed |
|---|---|
| Credit balance needed to spend | No minimum |
| Cash payout minimum | Equivalent of $20 to $50 |
| Hold period before cash payout | 14 to 30 days, so verification and fraud checks can finish |
| Payout frequency | Monthly |

Be realistic: a single laptop will likely earn small amounts. Running a node should make sense
because you want to support the project or use the mesh, with credits as a bonus.

### Anti-fraud

The mesh cannot assume nodes are honest. The proposed checks:

| Mechanism | How it works |
|---|---|
| Spot-check recomputation | Built for expert calls: the token node recomputes a random sample (2% of a federated peer's calls, 10% on probation) after the token is out. It compares within a tolerance set from measured honest noise (FP16 below 1e-3 relative, INT4 on the wire up to about 3e-2) |
| Redundancy | Built, opt-in: a share of sampled calls also goes to a second copy; a disagreement is refereed and the outlier penalised |
| Reputation | Built: a score per node key from verification results and uptime. Peers on probation are sampled more often and get less traffic. Access to more sensitive traffic by reputation is design |
| Stake-free slashing of reputation | Operators do not post money as collateral. Built: a failed check cuts the key's reputation (and so its traffic); a score below 0.02 or a wrong release digest (24 h) bans the key; only checked work earns credits. Design: withholding credits already counted, suspending an operator across keys |
| Sybil limits | Built for public (P2) members: probation by key (50 verified calls and 24 h), a key at most 25% and a /24 at most 50% of a layer's experts. Design: identity checks before cash payouts; limits on how many nodes one identity can register with full rewards |

## Privacy and security for operators

### What passes through a node (live and planned)

#### Your LAN and allowlisted peers (live)

On a LAN mesh today, the nodes are yours and the data stays on your network. With allowlisted
internet peers (federation P1), the same data also travels to those machines, over TLS pinned to
each peer's key.

#### Routing statistics (live, on by default)

Each node records which experts the router picked for the tokens it runs. These are expert ids
only: no text, token ids or positions. The coordinator reads these counts only from trusted LAN
members, never from federated or public peers, to plan co-activation placement. It stores the
heaviest pairs and per-expert rates as facts in the mesh's hexastore. Like the model's other
facts, those rows are sharded over the ring, so they can be stored on a trusted allowlisted
peer's shard. `--routing-stats off` on `python -m brahma.node` stops recording.

#### Paired devices (live)

The expert rows (hidden vectors) for experts a paired phone or tablet holds go to that device,
and its answers come back, over the sealed devices connection. A paired device is treated as part
of this node: routes, rings, leases and privacy accounting see only this node. So a device gets
rows from any chat whose routing reaches this node. Pair only devices you control. A device never
joins the mesh; it receives only the weights of the experts it is assigned and the rows for those
experts ([attach-protocol.md](attach-protocol.md)).

#### Privacy modes (live)

Each chat request has a privacy mode.

- `private`, the default, keeps the request on trusted machines only.
- `mesh` mode spreads it across allowlisted untrusted operators. No single operator sees more
  than a share of a token step's routed rows (default 0.5). The first and last layers (default 1
  each) are placed on trusted nodes only.
- With speculative decoding (`--speculate`, or `speculate` in `~/.brahma/config.json`, on by
  default), a pass that checks several tokens at once counts as one step. So the share applies
  to the routed rows of the whole pass, not to each token's rows.

Mark a peer trusted with `brahma peer add --trusted`, or later with `brahma peer trust KEY`.
`brahma peer untrust KEY` reverses it. On `python -m brahma.node` the flags are
`--privacy-default`, `--max-operator-share` and `--trusted-edge-layers`.

#### Chat placement (live)

- With chat placement (`--chat-placement`, on by default), a chat that arrives while this node is
  busy can run on another of the owner's LAN machines. The chat's prompt text and its reply are
  then on that machine.
- It goes only to LAN members this node hears first-hand and trusts, never to a federated peer.
  Its control ops are refused to federated sessions: `chat_load`, `chat_start`, `chat_events`,
  `chat_cancel`, and `warm_experts` for token routes.
- Read-ahead runs only for chats in `private` mode, on this node.
- Token-route counts (`--token-routes`, off by default) stay in this node's RAM. Other LAN hosts
  receive only expert ids to read ahead.

#### Knowledge from chats (built, on by default)

Facts read out of the owner's finished chats go to `<data dir>/node_NN/knowledge.db` (0600), for 90
days after they were last seen, or a year for those from documents. Chats by team members and other
programs are not read. Settings or `--knowledge off` stops it. They are never written to the sharded graph store, whose rows can go to federated ring
owners. Telemetry carries only counts, and no Control op or other network operation reads them
([knowledge.md](knowledge.md#privacy)).

#### Generation (live)

Pictures, video, music and speech (`native/dataplane/src/generate`). See [generation](generation.md).

| `generate_service` in `config.json` | Who it serves |
|---|---|
| `local` (default) | The `generate` and `generate_status` Control ops refuse every other node, and the node does not announce its models |
| `trusted` | They answer, and the node may ask, only members `privacy.py` trusts (LAN mesh-key members and peers marked trusted); never an untrusted operator |
| `off` | Refuses everything |

- A model runs on the GPU when the host has one (Metal, CUDA, ROCm) and on the CPU otherwise;
  `generate_device = cpu` forces the CPU, and `gpu` also takes one only Vulkan reaches.
- `generate_concurrency`, `generate_timeout_s`, `generate_idle_unload_s`, `generate_threads` and
  the per-modality caps (`image_max_px`, `image_max_steps`, `video_max_px`, `video_max_frames`,
  `video_max_steps`, `audio_max_s`) bound each request.
- One model is in memory at a time, and a request is refused before loading when the memory is
  not there.

#### Speech (live)

- LAN members serve speech to each other by default (`speech_tts` and `speech_stt` over the LAN
  mesh port). So reply text can go to the LAN member that hosts text to speech when the chat's
  node has none.
- The chat does not send microphone audio to other nodes; `speech_stt` only answers LAN members
  that call it.
- These ops never answer federated peers and are never sent to them.
- While Brahma Perception's hearing part is off, `speech_stt`, `speech_tts` and `speech_status`
  are refused.
- `--speech-service private|off` on `python -m brahma.node` sets this (`off` refuses every remote
  call). `brahma init` has no flag for it, so the installed service always runs `private`.

#### Hardware and location (live)

Each node's telemetry carries the device, CPU, GPU and OS names it reads from its own operating
system at start-up. It also carries a coarse place for the Network page's globe:

- by default the city of the system timezone, looked up offline (no geolocation service is
  asked)
- or `BRAHMA_GEO="lat,lon[,place]"`
- `BRAHMA_GEO=off` reports none, and no timezone either

Both are also in the reduced telemetry federated peers receive. The place is display only, never
used for routing or placement. The login service does not pass `BRAHMA_GEO` to the node, so it
applies only to a node started from a shell where it is set (`brahma run`,
`python -m brahma.node`) ([network.md](network.md#the-network-page-network)).

#### Feature-use counts (built, on by default on activated nodes)

Only a node activated with Mybrahma counts (it has `~/.brahma/mybrahma/certificate.jws`), and only
while counts are on. Each use appends one feature name to `~/.brahma/usage.log`:

- the dashboard: page loads (`chat_page`, `explore`, `graph`, `network`, `live_view`, `operator`,
  `settings`, `connectors`) and actions (`chat`, `api_generate`, `attachments`, `connectors_use`,
  `model_switch`, `chat_save`). Polling APIs (state, netmap, activity), static files and `/` are
  not counted.
- the CLI: every command as `cli_<command>`, except `run`, `mcp`, `probe-server` and `telemetry`
- the MCP server: tool calls as `mcp_<tool>`; `search_chats` counts as `search`

Each heartbeat sends the next batch of counts not yet accepted, as feature names and counts only,
never prompts, replies, files or paths. A batch is at most 64 KB of uses, 64 names and 100000 per
name; a larger backlog goes out over several heartbeats. A batch is resent with the same id until
a reply confirms it, and the mothership does not add a batch whose id matches the last one it
added, so a batch whose reply was lost is not counted twice. The log stops growing at 4 MB until
heartbeats drain it; uses past that are not counted. Counting never breaks the feature it counts.

- `brahma telemetry off` (config.json `usage_stats: false`) stops counting and deletes unsent
  counts once any heartbeat in flight finishes, so no count goes out after it returns. It is kept
  across `brahma init`. A missing key or missing config.json means on; an unreadable or invalid
  config.json counts as off. If config.json cannot be read or written, `brahma telemetry on|off`
  exits and changes nothing.
- `brahma telemetry` controls only these counts. It does not change the node telemetry that mesh
  peers exchange.
- A device that is unpaired or evicted deletes its unsent counts when it learns of it, so they
  are never sent under another account.
- The heartbeat keeps running with counts off, because it renews the node's certificate.

The production mothership address is not built in yet, so a node sends heartbeats, and with them
counts, only to a mothership you set yourself (`--url`, `mybrahma_url` in config.json or
`BRAHMA_MYBRAHMA_URL`). The protocol is in mybrahma-api.md and the node side in
mybrahma-node.md.

#### Eyes (live)

By default no other node may use this machine's camera (`BRAHMA_EYES_MESH=local`; the choices are
`off`, `local` and `private`).

- With `BRAHMA_EYES_MESH=private`, a LAN mesh member may use it only if it signs the request with
  the mesh key and calls from the address in its member record. It may do so only while the
  camera is on (turned on in a chat page that is open on this machine, and vision not turned off
  in Settings).
- It may run `look`, `find`, `read_text` and `watch`, never with an image of its own, and gets
  the report as text. Camera frames are sent only with `BRAHMA_EYES_SHARE_FRAMES=1`.
- Every remote use is shown on this machine's chat page. Federated peers are never served.
- Nodes on one machine share the loopback address, so the address check cannot tell them apart.

#### On the public mesh (planned)

A node will process pieces of other people's requests: hidden state vectors between layers,
attention keys and values for the KV heads it owns, and expert inputs and outputs. A node does
not need the full prompt text to do its job, but activations can still reveal information about
the prompt. For that reason:

- Sensitive traffic is meant to be routed only to trusted or private meshes.
- Operators must not log, inspect or store activations beyond what the node needs. The terms of
  service will forbid it, and verification may detect tampering.
- Operators should know their node may process content they would not choose to process. The
  hosted service will have its own usage policy and abuse handling.

### Protecting your machine

| Measure | Status |
|---|---|
| Node runs as your user, not as root, via a login service | Live |
| LAN beacons are HMAC-signed with the mesh key, so other devices cannot join without the key | Live |
| Mesh key kept in `~/.brahma`; treat it like a password. It also derives the LAN port's CA, so anyone holding it is a full member: they can sign beacons, join the ring and call the LAN port. The default key is random (`secrets.token_urlsafe(24)`, 192 bits); a weak custom key (`brahma init --key`, `brahma join KEY`) can be guessed offline | Live |
| The LAN gRPC port is mutual TLS keyed by the mesh key, and every call carries a fresh token ([details](#the-lan-port)) | Live |
| Paired devices get a per-device key, HKDF-SHA256 of the mesh key and the device id, never the mesh key itself (without a mesh key, a random secret kept in `~/.brahma/devices.json` is used instead). The pairing link holds that key, so treat it as a secret; `brahma device run` reads it without echo when it is not given as an argument | Live |
| The devices port runs a mutual HMAC-SHA256 challenge-response before anything else, then seals every frame with AES-256-GCM under per-direction session keys and a sequence number, so frames cannot be read, forged, replayed or reordered. Limits: 5 s for the handshake, 64 KiB per message before the proof, 8 MiB after, 16 handshakes and 64 sessions at once | Live |
| `brahma device revoke` takes effect on a running node without a restart: the node re-reads `~/.brahma/devices.json` every 2 s, sends a sealed `revoked` error and closes the connection | Live |
| Devices cannot call the mesh: they hold no mesh key, only connect out to their parent's devices port, and that port answers only the attach protocol | Live |
| `brahma probe-server` needs the mesh key unless started with `--open`. A keyed server rejects bad MACs, clock skew over 60 s and replayed nonces. Every server caps each transfer at 64 MiB, each IP at 4 connections and 512 MiB per minute, and all clients at 64 connections (see [network.md](network.md)) | Live |
| TLS for node-to-node traffic over the internet, with per-node certificates | Live for allowlisted peers: P-256 certificates bound to each node's Ed25519 key and pinned, no CA |
| On the federation port, only the two handshake ops (`peer_challenge`, `peer_hello`) work without a session token; `brahma peer remove` ends that peer's sessions at once | Live |
| The federation port reads no request before its session check passes, and bounds what callers can make it hold ([details](#federation-port-limits)) | Live |
| An allowlisted internet peer cannot coordinate this node unless you mark it trusted, and its claimed capacity is bounded ([details](#what-an-untrusted-peer-can-do)) | Live |
| With `--public` (P2), the public-pool ops also work without a session, under per-source and node-wide rate limits ([federation.md](federation.md)) | Live, opt-in |
| The dashboard listens on 127.0.0.1 only and refuses requests a web page on another site could make through your browser ([details](#the-dashboard-and-the-team-listener)) | Live |
| The team listener (off by default) requires sign-in on every route except the sign-in routes and the three installable-app files ([details](#the-dashboard-and-the-team-listener)) | Live |
| The MCP server (`brahma mcp serve`) listens on no port (stdio only) and runs `ask` in private mode on 127.0.0.1 only ([details](#the-mcp-server)) | Live |
| `~/.brahma/node.key` is the node's identity (Ed25519, file mode 0600); keep it private, since anyone holding it can act as this node to your peers | Live |
| Sandboxing the node process (for example a restricted user or container profile) | Planned |
| Nodes only execute model math on data; they do not accept code from the mesh | Design goal, to be verified in the federation design |
| Signed releases | Tooling built (`scripts/release.py` writes SHA256SUMS and signs it with the owner's Ed25519 release key); no release has been signed or published yet, and there is no published release key yet (releases.md) |
| Release signers pinned in `~/.brahma/config.json` (`release_keys`, set with `brahma release trust KEY`) apply to every node, federated or not; with any pinned, a model without a matching signed `release.json` serves no experts | Live |
| `install.sh` installs a pinned, checksum-verified uv and dependencies hash-checked against `requirements.lock`. The voice, `vision-perception` and attachment (`brahma models add vision`, `audio`) downloads are pinned to reviewed Hugging Face commits or checked against SHA-256; a copy already in the Hugging Face cache is used as found. Language model presets (`brahma models add granite` and others) download the Hugging Face commit pinned in `PRESETS` (`brahma/cli.py`) and record it in the model's `manifest.json`; any other hub id downloads its current commit | Live |
| Reproducible builds | Partial: the wheel rebuilds byte-for-byte on the same machine; the sdist does not, and builds across machines have not been compared |

Report security issues privately using the process in SECURITY.md, not in public issues.

#### The LAN port

- The LAN gRPC port is mutual TLS keyed by the mesh key: traffic is encrypted, and only nodes
  holding the mesh key can call it.
- No certificate files are made or copied. The login service always passes the mesh key, so
  installed nodes get this with no setting.
- `brahma logs` shows `LAN port HOST:PORT: mutual TLS, mesh CA <fingerprint>`, the same
  fingerprint on every node of one mesh.
- Without a key, `python -m brahma.node` refuses a plaintext LAN port off loopback unless given
  `--insecure-lan` (test networks only).
- If the machine's own LAN address is a public internet address, `brahma init --lan` keeps the
  LAN port on 127.0.0.1 and prints why (with `--public` it refuses).

Nodes' clocks must agree within 60 s: a signed beacon stamped further from the receiver's clock
is refused.

#### Federation port limits

The federation port reads no request before its session check passes.

| Caller | Limit |
|---|---|
| A call without a session | Refused unread (`PERMISSION_DENIED`) unless it is `Control`, which is read and then answered only for the handshake ops (and the public-pool ops with `--public`) |
| All callers without a session together | May make the node hold at most 8 times the port's message limit (32.5 MiB). Each read first reserves a whole message limit, so at most 8 such messages are read at once, at most 2 of them from one source address |
| A call without a session that is slow | Must send its message within 5 s or it is dropped (`DEADLINE_EXCEEDED`, `federation: no request message in time`) |
| Callers without a session when the allowance is full | When that allowance, or one source address's share of it, is full, a call is refused at once (`RESOURCE_EXHAUSTED`, `federation: too many calls without a session; try again shortly`) |
| An allowlisted key | May make the node hold 48 MiB of its requests at once |
| A trusted key (`brahma peer trust KEY`) | 192 MiB |
| All sessions together | 512 MiB. Over that, calls wait for room. A single call that needs more than its key's limit fails (`federation: a call may hold at most N bytes`) |
| Every request message | At most 4 MiB + 64 KiB (was 32 MiB), so trusted-only calls such as a long prompt's `VertexBlock` to a federated shard owner can be refused |

#### What an untrusted peer can do

- An allowlisted internet peer cannot coordinate this node, and so cannot send it route updates,
  unless you mark it trusted (`brahma peer trust KEY`, or `brahma peer add ... --trusted`).
  `brahma logs` shows
  `peer ... claims to be a coordinator; follow it only after brahma peer trust KEY` when one
  tries.
- When this node has no signed release to check experts against, an expert it is asked to copy
  from an untrusted source is built from its own model files instead.
- Its claimed capacity is bounded (finite, above 0 and at most 1000).
- A peer you have not marked trusted is admitted, at each hello, at no more capacity than the
  largest machine you run (this node, your LAN members and your trusted peers). When that lowers
  it, the figure it claimed is kept as `claimed_capacity`.
- A peer treated as public has its capacity scaled by probation instead. A peer is treated as
  public when its record says so, when you added it with `brahma peer add --public`, or when this
  node runs `--public` and you have not marked the key trusted.
- Member records in a leader's view are cleaned before the ring, routing or pages read them:
  - an unknown tier becomes `mid`
  - a board that is not an integer from 0 to 65535 becomes the internet board (99)
  - a malformed zone or host is cleared
  - capacity is capped at 1000
  - a record without a usable capacity is dropped
- Explorer escapes the host and board it shows for the selected expert.

#### The dashboard and the team listener

The dashboard listens on 127.0.0.1 only. It refuses requests a web page on another site could
make through your browser:

- a non-loopback Host header on any route (DNS rebinding)
- POSTs and `/api/` GETs whose Origin is another origin or whose Sec-Fetch-Site is cross-site or
  same-site

It is separate from the team listener below and needs no sign-in. Every request needs this launch's
key (`brahma open` gives it to the browser), except the one-time link that sets the key cookie and
the three installable-app files (`/app/manifest.webmanifest`, `/app/icon-192.png`,
`/app/icon-512.png`; see [app.md](app.md#what-is-public)). With the key, it also answers the team
page (`/team`) without sign-in, since the person at the machine is treated as an owner.

The team listener (off by default):

- requires sign-in on every route except the sign-in routes under `/auth/` and a GET of the three
  installable-app files above
- checks Host and Origin, except on those three files
- rate-limits sign-in to 40 attempts per address per 5 minutes
- sends HSTS when the public URL is HTTPS
- keeps only session hashes and stores `~/.brahma/auth/` at 0700/0600
- logs sign-ins and refused sign-ins to `~/.brahma/auth/signin.log` (rotated at 5 MB)

Members get only the chat and their own saved chats. The camera, the room microphone, voice and
connectors are dropped from their chat requests, and owner pages answer 403
([sign-in.md](sign-in.md)).

#### The MCP server

`brahma mcp serve` listens on no port (stdio only). It:

- returns no launch key, config.json or files outside the chat store;
- marks every result untrusted;
- writes only 0600 files: notes inside the notes folder, with slug names, and the chat store,
  within its limits. A note that is a link or not a plain file is refused, and so is a notes
  folder that resolves anywhere but its own path under `~/.brahma`;
- runs `ask` in private mode on 127.0.0.1 only.

See [mcp-server.md](mcp-server.md).

## FAQ

### Is there anything to earn today?

No payouts. Receipt accounting exists (accounting only): `/operator` and
`brahma receipts export` show verified work per operator. Rewards are planned.

### Will there be a coin or token?

Not at launch. Rewards start as credits and fiat revenue share. Any token would require legal
review first.

### Will it slow down my computer?

It uses a share of RAM (25% by default) and CPU when serving tokens. Run `brahma stop` when you
need the machine, or lower `--cache-pct`.

On a LAN mesh of your own machines, a machine can also do work for another one:

- With chat placement (on by default), a chat that arrives on a busier machine can run on this
  one. This machine's CPU is then that chat's token node, and the chat's prompt text reaches it.

This happens only inside the same LAN mesh (the sending machine picks only members whose signed
beacons it hears itself and that it trusts), never with a federated peer: the ops are refused on
federated sessions.

| To refuse | Node flag | `config.json` |
|---|---|---|
| Placed chats (the node then also keeps its own chats) | `--chat-placement off` | `"chat_placement": "off"` |

Run `brahma service restart` after changing `config.json`.

### Does it need a GPU?

No. Brahma runs on CPU. The measured single-MacBook figure for Granite is 28-34 tokens/s
(0.3.0). EC2 figures and the data-plane settings behind them are in
[Speed on CPU](#speed-on-cpu-measured).

### Can I run it on a Raspberry Pi?

The code runs on Linux, and a 12-node emulated Raspberry Pi 5 cluster simulation reached about
4.3 tokens/s on Granite. We have not yet published measurements from physical Pi hardware. How
the node picks a kernel on ARM Linux is in
[Expert precision when RAM is short](#expert-precision-when-ram-is-short).

### Can people on the internet reach my node today?

Not unless you opt in. Discovery is LAN multicast, or unicast beacons only to addresses you list
with `--beacon-peer` or `BRAHMA_BEACON_PEERS`.

- Allowlisted peers. If you allowlist a peer with `brahma peer add` and restart the service, the
  federation port (47102 by default; the login service binds it on all interfaces) is open to
  anyone who can reach it. Only the challenge/hello handshake answers, and nothing else works
  without a session, which only an allowlisted key can get. A caller without a session cannot
  make the node read anything but `Control` messages of at most 4 MiB + 64 KiB. Other calls are
  refused unread, and all such callers together share 32.5 MiB (8 times that limit).
- The public pool. With `brahma join --public` (or `brahma init --seed-node`/`--relay-port`), the
  federation port listens on all interfaces and also answers the public-pool ops (pex_peers,
  dht_find, dht_provide) under rate limits. A relay port is open too if set.
- The LAN port. With `--lan`, the LAN port answers only nodes holding the mesh key, over mutual
  TLS. Every call must also carry a fresh token derived from the mesh key (valid for 60 s, each
  one accepted once). If the machine's own LAN address is a public internet address,
  `brahma init --lan` keeps the LAN port on 127.0.0.1 and prints why (with `--public` it
  refuses); reach other machines as allowlisted peers instead. The LAN port is still not opened
  to the internet by `--public`.
- The devices port. After `brahma device pair` and a restart, the devices port (47180 by default,
  bound like gRPC) is also open to anyone who can reach it. Nothing past the handshake works
  without a paired device's key.
- The probe server. Another exception you opt into: `brahma probe-server` listens on
  0.0.0.0:47110 by default and answers BNP network probes (only probes, keyed with the mesh key
  unless you pass `--open`) to anyone who can reach that port.

### Can I see what my node is doing?

Yes. `brahma open explore` shows which heads, experts and neurons fire per token.
`brahma open network` shows every node this one is connected to, with its hardware, load and
link latencies. `brahma status` shows what the node holds. See
[Monitor a node](#monitor-a-node-live).

### How do I remove everything?

`brahma stop`, then `brahma service uninstall`, then delete `~/.brahma`.

### Will I owe tax on rewards?

Possibly, depending on where you live and whether you receive cash. We will provide earnings
statements; get advice for your situation.

### What is the license?

The node is AGPL-3.0-only ([LICENSE](../LICENSE)). A commercial license is available for
organizations that cannot use the AGPL ([COMMERCIAL-LICENSE.md](../COMMERCIAL-LICENSE.md)).
Contributors sign a CLA. Model weights have their own licenses
(licensing/dependencies.md).
