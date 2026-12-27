# Public mesh: federation design

This document describes how self-hosted Brahma nodes discover and connect to public nodes to
extend the mesh, how work is verified and recorded, and what stays private. It is for engineers
who need exact behaviour, and for operators deciding what to open to whom.

The design is in the spirit of a blockchain network. Anyone can run a node, nodes find each other
without a central server, work is verifiable, and there is a public record of who did what.
Unlike most blockchains, it does not use proof-of-work or a speculative token.

## Status

| Piece | Status |
|---|---|
| P0: the private LAN mesh. The nodes of one owner on one LAN, sharing a secret key | Implemented |
| P1: node keys, allowlisted internet peers over key-pinned TLS, zone-aware placement (see [P1 implementation](#p1-implementation)) | Implemented |
| P2: opt-in public pool: seeds, peer exchange, DHT, TCP relays, probation, Sybil caps (see [P2 discovery and reach](#p2-discovery-and-reach)) | Implemented |
| Work verification: spot checks, redundancy, canaries, capacity challenges, persisted reputation, signed release digests (see [Verifying work](#verifying-work)) | Implemented |
| Privacy modes: edge layers on trusted nodes, private/mesh per request, per-operator cap | Implemented |
| P3: receipts, the hash-chained log, mirrors, /operator and accounting | Implemented |
| UDP hole punching, QUIC, verifier co-signing, a public log, payouts, enclaves, bonded tiers | Design |

## Contents

* [Goals](#goals)
* [Roles](#roles)
* [Identity](#identity)
* [Discovery](#discovery)
* [Connectivity](#connectivity)
* [Privacy model](#privacy-model)
* [Verifying work](#verifying-work)
* [The work record (the "ledger")](#the-work-record-the-ledger)
* [Sybil and abuse resistance](#sybil-and-abuse-resistance)
* [Phases](#phases)
* [P1 implementation](#p1-implementation)
* [P2 discovery and reach](#p2-discovery-and-reach)
* [Open questions](#open-questions)

## Goals

| # | Goal | What it means |
|---|---|---|
| 1 | Open participation | Anyone can run a public node (`brahma join --public`, P2). Being findable in the public pool does not let anyone into a mesh: that still takes the owner's allowlist. |
| 2 | Privacy by default | A user's prompt and the generated text never leave machines they trust. |
| 3 | Verifiable work | A node that returns wrong results is detected and loses reputation and rewards. |
| 4 | No single point of control | Discovery, routing and the work record do not depend on one company's server. The hosted Brahma service is one participant among many. |
| 5 | Works behind home routers | Most nodes sit behind NAT. |

## Roles

| Role | What it does | Who runs it |
|---|---|---|
| Token node | Embeddings, attention, the residual stream, sampling. Sees the prompt | The user's own machine, or a node they trust |
| Vertex node | Hosts experts and neuron groups, computes messages for hidden vectors it receives | Anyone (public) or the owner (private) |
| Seed node | Introduces new nodes to the network (bootstrap list, peer exchange) | A few well-known operators, the foundation, the hosted service |
| Relay | Forwards traffic for nodes that can't accept connections | Public nodes with open ports |
| Verifier | Recomputes a sample of work (the token node, built); co-signing receipt batches is not built | Token nodes plus designated verifiers |

## Identity

Implemented for P1 (`brahma/identity.py`):

* Each node has an Ed25519 keypair in `~/.brahma/node.key` (mode 0600). It is made at
  `brahma init`, or at the first `brahma run` of an older config.
* The node id is a hash of the public key. New configs take their ring id (`ring_id`,
  1000..60999) from that hash. Older configs keep their machine-derived id, since data
  directories are named by it.
* Federation connections use TLS with a self-signed certificate bound to that key, as libp2p
  does, and the dialer pins it. No certificate authority is needed: a peer is its key.
* A private mesh is a set of keys allowlisted by its owner (`brahma peer add`).
* The shared mesh key remains the LAN path. It signs the HMAC beacons and derives the CA for the
  LAN port's mutual TLS (`brahma/meshtls.py`, Brahma protocol 2.0).

## Discovery

Status: seeds, peer exchange and the DHT lookup are implemented for nodes that opt in with
`--public` (see [P2 discovery and reach](#p2-discovery-and-reach)). No seeds are run or shipped
yet, and there are no DNS seeds. Give seed addresses with `--seed` or `BRAHMA_SEEDS`.

| Method | How it works |
|---|---|
| Seeds | A configured list of seed addresses (`KEY@IP:port`, or `IP:port` trusted on first use). A new node asks a seed for peers. Planned: a list shipped with each release, and DNS seeds like `seed.brahmamesh.<tld>` that return several. |
| Peer exchange | Nodes gossip signed peer records: key, addresses or relays, capacity, models, zone, version. Records expire unless renewed. A node passes on only records it has dialled and found answering with their key. |
| DHT on the ring's keyspace | Items sit at the hash the ring uses (`stable_hash64` of the item), nodes at the same hash of their key, and lookups use Kademlia XOR distance. So finding "who hosts `qwen:L14.E3`" is an iterative DHT lookup that needs no coordinator. |
| LAN | Multicast stays. Machines on the same network find each other instantly and prefer each other, since that is the cheapest link. |

On LANs without multicast (cloud VPCs), `python -m brahma.node --beacon-peer ADDR` (repeatable,
or `BRAHMA_BEACON_PEERS`) also sends the same signed beacon by unicast to each listed address.
It goes to the beacon UDP port (`BRAHMA_MCAST_PORT`, 45007 by default). Names are resolved once at
start.

That is still the LAN path keyed by the mesh key, separate from federation. `brahma init` does not
set it, and it is not a `config.json` key. The installed login service does not pass the
variable, so a node started at login cannot use it yet.

## Connectivity

* Transport: gRPC over TLS today. QUIC later, for connection migration and better NAT traversal
  (not built).
* NAT: a node that cannot accept connections registers at a relay (`--relay-via`), a public node
  with an open port (`--relay-port`). The TLS runs end to end through the relay and is still
  pinned to the far node's key, so the relay sees only ciphertext (implemented, P2). UDP hole
  punching through a public peer, to skip the relay when it would work, is not built.
* Placement is network-aware, as `placement.py` already is per board. A token prefers vertices
  that are close, and a layer's experts are kept within one zone where possible.
* Measurements: nodes already measure latency, jitter, hops and bandwidth to a mothership at
  boot, then refresh latency every 10 min ([network.md](network.md)).
  * This needs a mothership set with `brahma init --mothership host:port` (there is no built-in
    default). By default it runs only on real hardware, not under emulation.
  * Placement reads the token node's own bandwidth from it to weight internet zones.
  * Routing to a federated peer follows a live round trip timed from expert calls
    ([network.md](network.md#how-placement-and-routing-use-the-measurements)).
  * LAN boards keep fixed constants.

## Privacy model

| Data | Where it goes |
|---|---|
| Prompt text and generated text | Token node only: the node running the chat. Chat placement (`--chat-placement`, default on) can run a chat on another of the owner's LAN machines that this node hears and trusts, never a federated peer. That machine gets the prompt and runs the chat, and the reply streams back to the node the chat page talks to. |
| Token embeddings, attention, KV cache | Token node, or the user's own private mesh. See [Token-node data](#token-node-data). |
| Hidden vectors sent to experts | Vertex nodes chosen for that layer. An extra model's experts (several models on one node, `--extra-model`) are placed only on trusted members that host that model, never on public or untrusted peers, because release and spot checks cover the primary model only. |
| Facts read out of chats (on by default) | This machine only: a local file, never written to the sharded store, not in telemetry beyond counts, and read by no network op ([knowledge.md](knowledge.md#privacy)) |
| Expert outputs | Back to the token node |
| Generation prompts, input pictures and outputs (pictures, clips, music, speech) | The machine that makes them, and, with `trusted`, the node that asked. See [Generation requests](#generation-requests). |

### Token-node data

The prefix cache's K/V copies of chats' fixed prompt prefixes are kept only on the token node:

| Setting | Default | What it does |
|---|---|---|
| `--prefix-cache-mb` | 1024 on Apple Silicon, 512 elsewhere | Prefix cache in the token node's RAM |
| `--read-ahead` | on | Prefills a draft the user has not sent yet |
| `--token-routes` | off | Keeps per-token-id expert counts |
| `--chat-placement` | on | May run a chat that arrives while this node already runs one on a less busy LAN member |

* Each prefix-cache entry belongs to one account and privacy mode, and lookups never cross them.
* Read-ahead runs only in private mode (no untrusted node computes anything for it). A mesh-mode
  draft is not read ahead.
* Token routes keep their counts in this node's RAM only, and send LAN hosts expert ids only
  (`warm_experts`).
* Chat placement sends the chat, prompt and reply text included, only to a LAN member this node
  hears first-hand and trusts. It is never a federated peer. That member is then the chat's token node and holds its embeddings,
  attention and KV cache.

### Generation requests

The `generate_service` setting decides who may ask this node to generate:

| `generate_service` | Behaviour |
|---|---|
| `local` (default) | The `generate` and `generate_status` Control ops refuse every other node, and the node's telemetry carries no generation field. |
| `trusted` | The node answers only the members `privacy.py` trusts: LAN mesh-key members, and federated peers whose session key the owner marked trusted. When it has no model for a task, it may send the request to a trusted member that announces one. Its telemetry then lists the tasks it offers and whether it has a GPU. The reduced copy a federated session reads carries that too. |
| `off` | Refuses every generation request, the local dashboard's included. The dashboard's status read still answers. |

An untrusted operator never gets a request, in either privacy mode, because the prompt and output
are content, not hidden vectors. See [generation.md](generation.md#privacy).

### Mitigations

Hidden vectors are not plaintext, but research on model inversion shows they can leak
information. Mitigations, from cheapest to strongest:

1. Keep the first and last layers' vertices on trusted nodes; those layers leak the most.
2. Spread each request's experts across many unrelated operators, so no one sees a whole
   sequence.
3. Let users mark requests "private mesh only". This is the default for enterprise.
4. Later: run vertices inside confidential-computing enclaves (AWS Nitro Enclaves, AMD SEV,
   Intel TDX) for verified-private public capacity.

Status: mitigations 1 to 3 are implemented (`brahma/privacy.py`, tests in
`tests/test_privacy.py`). 4 is design.

The prompt and reply stay on the node running the chat. With chat placement, that is a trusted
LAN member of the owner's, which streams the reply back to the node the chat page talks to.
Hidden vectors reach only your own nodes and the peers you allowlisted. Within that, the rules
below decide which of those may compute for a given request.

### Trusted set

The trusted set is this node, the LAN members whose mesh-key-signed beacons it hears (your own
machines), and the allowlisted peers you mark trusted:

```bash
brahma peer add <host>:47102 <key> --trusted   # or, for a peer already added:
brahma peer trust <key>
brahma peer untrust <key>
brahma peer list                               # trusted peers end in "trusted"
```

* A peer in the public pool (its record says `public`, or `brahma peer add --public`) is never
  trusted, even when its key is marked, and is never followed as a coordinator.
* An allowlisted peer is **not** trusted unless marked. So after upgrading, private requests stop
  using existing peers until you run `brahma peer trust`.
* A member this node knows only from another site's view (no key, and no beacons heard here) is
  not trusted.
* A view entry is a claim, since another site's leader may have relayed it. A keyed entry is
  trusted only while this node's own handshake holds a live lease for that key at that entry's
  address. A keyless one is trusted only when this node hears that node's signed LAN beacons from
  that address. A channel is refused to any keyed entry that fails the same check.
* Trust is read from `config.json` (`"trusted"`, keys that are also in `"peers"`) and applies
  within two seconds. A change of membership view applies at once.

### Paired phones and tablets

A node's paired devices ([devices.md](devices.md)) receive the hidden vectors routed to that
node's experts they hold.

* They are not mesh members. Privacy accounting counts them as their parent node. So a peer's
  paired devices are part of that peer's operator, and a trusted node's devices are trusted with
  it.
* That includes edge layers. A device is offered its parent's experts in layer order from
  layer 0, so it may hold first-layer experts that mitigation 1 keeps on trusted nodes.
* Devices must not log or store activations. v1 has no untrusted devices.
* A device's answers reach the token node as the parent's answers, so spot checks of a federated
  parent also cover its devices.
* With the default `own_rate` of 0, devices on your own mesh are not spot-checked, and a token
  node never checks its own devices' answers. Conformance tests against `devices/fixtures/v1`
  are the check.

### First and last layers (mitigation 1)

The experts of the first and last N layers (default 1 at each end, `--trusted-edge-layers`) are
placed only on trusted nodes.

* In board placement, an edge layer whose zone has no trusted node trades zones with the nearest
  middle layer.
* In ring placement, edge experts hash over trusted nodes only.
* Rebalancing, re-homing, decommissioning, sprouting, migration, co-activation migration and
  P2's per-layer Sybil caps all go through the same rule. A capped edge expert moves only to
  another trusted node. A co-activation plan puts edge-layer experts only on trusted nodes, and a
  planned move or saved home of an edge-layer expert on a node that stopped being trusted is
  dropped.
* Every 5 s the coordinator moves edge experts off nodes that stopped being trusted. It copies
  from the model files, never from the untrusted host.

### Per-request mode (mitigation 3)

Every request runs `private` or `mesh`:

| Mode | Behaviour |
|---|---|
| `private` | The chat's default, and `--privacy-default` for the API. No untrusted node computes anything for the request. Hedges go to trusted copies only. |
| `mesh` | Untrusted peers may compute middle layers of decode steps, under mitigation 2 below. |

In `private` mode, an expert whose copies are all on untrusted nodes runs on the token node from
the model files. It uses a small LRU apart from the hosted cache: up to 32 experts, fewer when the
RAM budget leaves less room beside the hosted set, none when it leaves none. In that last case
each is loaded per call. So the request is slower there and does not leak. If the token node has
no file for that expert, the request fails rather than use an untrusted node.

In both modes the prompt pass (prefill: the whole prompt, or the part the prefix cache does not
hold) goes to trusted nodes only. Its rows carry the prompt's vectors for every prompt token at
once, so `mesh` never shows them to an outside operator. Prompt rows with no trusted copy run on
the token node, as in `private`. The same holds for read-ahead.

Ask for a mode with `privacy_mode` in `POST /api/chat` or the `run_session` control op. An
unknown value is an error, never a silent `mesh`.

### Spread (mitigation 2)

In `mesh` mode, untrusted hosts are grouped into operators by network: /24 for IPv4, /48 for
IPv6. A hostname falls back to the key. So many keys on one network count as one.

* In each token step, one operator may receive at most `--max-operator-share` (default 0.5) of
  the step's routed rows. Rows over the cap run on a trusted copy or the token node.
* A speculative pass (`--speculate`, a chat decoding several positions in one pass) counts as one
  step of routed x positions rows. The cap therefore applies to the whole pass's rows, not to
  each position's rows. Positions that are later rejected were still sent.
* When an expert has copies with several operators, the one that has seen least of this request
  is chosen.

### What the response says

Every result carries `privacy`:

| Field | Meaning |
|---|---|
| mode | `private` or `mesh` |
| each operator | `own` for trusted nodes, with the rows it computed and their share. For an outside operator also `sent`, which includes sends that failed or were refused. |
| hosts | The hosts that computed experts |
| `max_untrusted_share` | The largest outside operator's share of the request's rows |
| `max_untrusted_step_share` | The largest share of one step's rows sent to an outside operator; a speculative pass is one step |
| `max_share_cap` | The cap, which counts every row sent to an operator, answered or not |
| `unanswered_untrusted_rows` | |
| `local_fallback_rows` | The rows computed on the token node instead of a host: no trusted host, every copy refused, a copy that stalled, no live host, or unanswered for 2 rounds, not counting OVERLOADED answers |
| `prompt_rows` | The rows routed in prompt passes |
| `prompt_local_fallback_rows` | The prompt-pass rows computed on the token node |

The chat shows a badge under each reply: "Private · your trusted machines only", or "Mesh" with
each outside operator's share.

Cost: on a mesh where every member is trusted (one owner's LAN) the checks are skipped. So
`private` costs nothing measurable there (granite-1b, two nodes on this Mac: p50 within run to
run noise of main; the per-layer executor overhead is a few microseconds, below noise).

### What the privacy model does not do

* It cannot tell whether a trusted peer is honest. Trust is the owner's decision.
* Hosts still see which experts a token chose. The share cap counts routed expert rows only.
* The edge rule covers routed experts. A model's dense (non-MoE) MLP layers never leave the token
  node anyway.
* The per-step cap bounds one operator's share. It does not stop operators that collude across
  networks. /24 grouping is a heuristic, not proof of who runs a machine.
* Nothing here encrypts vectors from the machine computing on them (enclaves, mitigation 4).
* The synthetic-model engine applies the same routing rule. Its vertices are always local.

## Verifying work

**Status: implemented for routed expert calls, on the token node** (`brahma/verify.py`, tests in
`tests/test_verify.py`).

* A call that passes a spot check or a redundant run adds its rows to that worker's verified rows
  in the current receipt period (the work record, P3). Nothing else credits work.

Open-weight models have public, fixed weights. A converted model can carry a signed
`release.json` (`brahma release sign <model dir>`). Its digests become graph facts (`bm:checksum`
on every expert, plus `bm:release`, `bm:signedBy`, `bm:signature`). Outputs are checked as
described below.

### Spot checks

After a peer answers an expert call, the token node makes one random draw. A sampled call is
queued and recomputed later by a background worker from the same decoded input, so the token
never waits for it.

The call passes if the relative L2 error against our own output, sent through the same wire
encoding, is within the tolerance:

| Encoding | Honest noise measured (at most) | Tolerance |
|---|---|---|
| FP16 | 6.5e-4 | 5e-3 |
| INT8 | 4.0e-3 | 1.2e-2 |
| INT4 | 2.6e-2 | 5e-2 |

* Honest noise was measured on 60 Granite-1B experts (peer FP16 kernel, verifier FP32).
* The tolerances flag 2% relative noise on the output in every encoding.
* An answer in a coarser encoding than the request is a mismatch.
* Smaller tampering (a 5% rescale under INT4) is not reliably caught by one check.

### Check rates

| Peer | Rate |
|---|---|
| The owner's own LAN mesh | 0 (no draw, no compute, routing unchanged) |
| Federated peers | 2% |
| A peer on probation | 10%, until 50 of its calls verified and its key was first seen 24 h ago (`probation_checks`, `probation_s`) |

Set them with `--verify public_rate=0.05,own_rate=0.01` on `python -m brahma.node`, or with
`"verify": ["public_rate=0.05"]` in config.json.

### Redundancy

Redundancy is optional (`redundancy=<share>`, default 0). A share of sampled calls goes to a
second copy instead of a local recompute.

* If the two disagree, a local recompute (or a third copy) referees, and whoever disagrees with
  it is penalised.
* The second and third copies are only nodes this node trusts with its hidden vectors (its own
  mesh and the keys marked trusted). So a check never sends a private-mode or edge-layer row, or
  rows past the per-operator cap, to another operator.
* With no trusted copy, the check falls back to a local recompute.
* It is off by default because it costs a second run of the sampled rows.

### Canaries

At `canary_rate` (1% of answered calls), the worker takes a sampled input and adds fresh noise,
so it is not a replay. It computes the answer itself, and sends the canary to the same peer in the
normal batch format with the current routing version.

A canary leaves outside a token's layer sequence, so a careful peer could tell it apart by
timing. Spot checks on real traffic cover that.

### Reputation

Each peer key has a score, persisted in `reputation.db` in the node's data directory.

| Event | Effect on the score |
|---|---|
| New key | starts at 0.2 |
| Verified call | adds 2% of the headroom |
| Uptime | adds a little, never past 0.5 on uptime alone |
| Mismatch or failed canary | multiplies it by 0.25 |
| Timeout (deadline passed, no reply) | multiplies it by 0.9 |
| Failed capacity challenge | multiplies it by 0.5 |
| OVERLOADED or NOT_HOSTED answers, errors on our side | skipped, not penalised |
| Score below 0.02 | the peer is banned |

* On a federated mesh, routing multiplies each copy's weight by the score
  (`RoutingClient.trust_of`, about 0.7 µs per choice). It never sends work to a banned or refused
  peer.
* If every copy of an expert is refused, the token node computes that expert itself. It uses the
  same path private mode uses: a RAM-budgeted fallback cache whose weights are checked against the
  signed release.
* Re-placing a refused peer's experts elsewhere is not automated yet.

### Capacity claims

Every 10 minutes per federated peer, a timed job (one hosted expert, 32 rows) is sent. Wall time
minus the handshake round trip must be within 4x (+25 ms) of what our own timing and the peer's
claimed capacity predict. Its output is checked too. It measures one expert's math and the link,
not sustained throughput.

### Model integrity

Release digests are sha256 over each expert's FP16 tensors and over the dense.safetensors file.
An expert's digest is the same value for a file, a move or a cached copy, computed from the
expert file's raw bytes.

What a node with a `release.json` checks:

* It checks each expert when it is assigned, every time it is pulled in a move, and when each
  copy of its hosted file is first paged in. It refuses (stops hosting) any that differ.
* A vertex shard refuses to start if dense.safetensors differs (one file hash, not one per vertex
  block).
* A manifest whose signature does not verify makes the node refuse every expert.
* A release also signs `dense.safetensors`, `arch.json` and the tokenizer files, and the chat
  refuses to load any that don't match.
* Weight files are safetensors, and a pulled expert is checked on its raw bytes before it is
  parsed. So a file can never run code (architecture.md, "Expert weight files").

Checks on peers:

* Peers advertise the release digest in their signed record. A node with a release refuses to
  route to a federated peer with another one, or none.
* It also refuses a peer that reports a different digest for an expert it hosts
  (`expert_digest`, checked during capacity challenges). Only a well-formed digest that differs
  counts. No reply (a timeout, an expert that just moved) skips that part of the challenge.
* A wrong digest bans the key for 24 hours (persisted). After that it starts earning trust again.
* Far-site LAN members reached through a federation leader are scored under the leader's key
  (`<leader key>#node:<id>`). Their mismatches also count against the leader, and the leader's
  view must carry their release digest.

Signer keys:

* Signer keys can be pinned with `brahma release trust <key>`, applied to every node, federated
  or not, after `brahma service restart`.
* With any key pinned, a manifest signed by another key, or a missing manifest, is refused like a
  bad signature (the node serves no experts).
* Without a pinned key, `brahma release verify` says the signer is untrusted. A manifest proves
  the files are consistent, not who made it.

The serving-side check protects an honest operator from corrupt or swapped files. A dishonest
operator can patch it out, which is what spot checks are for, and a reported digest is the
peer's own word.

## The work record (the "ledger")

The design:

* Every verified batch of work produces a **receipt** signed by the token node: who computed,
  which vertices, how many rows, how many were verified, and the time.
* Receipts are batched into Merkle trees. The root of each batch is signed by verifiers and
  published to an append-only log, which anyone can mirror and audit. It works like a
  blockchain's history, without proof-of-work, mining or a coin.
* Rewards ([node-operators.md](node-operators.md)) are computed from this log and paid through
  ordinary rails, as credits or revenue share. Any token or on-chain settlement would come later,
  only after legal review (securities, money transmission, tax).

**Status: receipts, the log, mirrors, the operator page and accounting are implemented**
(`native/dataplane/src/receipts.rs` in brahma-expertd, tests in `native/dataplane/src/receipts/tests.rs`
and `native/dataplane/tests/receipts.rs`; the node's side, counting, in `brahma/node.py` `ReceiptWork`).
Verified rows come from the spot checks
in "Verifying work". Payouts and verifier co-signing in the mesh are not built.

### Counting

The token node counts the expert rows other nodes return to it (`DispatchExpertBatch`).

Its own work is not counted. A count is a few dict updates. Nothing is signed, hashed or written
per token. The node hands its counts to its front (brahma-expertd) every second, which signs,
batches and logs them.

### Receipts, once a minute

Per (worker, model) and period, the node writes one receipt signed with its Ed25519 key. A receipt
holds:

* worker node id and key (the key only for federated peers; LAN members are named by node id);
* model and time window;
* calls, rows and verified rows per kind;
* the vertices touched: up to 64 ids, a count, and a SHA-256 digest of the full set;
* `kflop_per_row`, an estimate of the matmul cost of one row from the architecture.

### Merkle batches, hash-chained

A period's receipts are the leaves of an RFC 6962 Merkle tree.

* The header `{seq, prev, issuer, window, count, root}` is signed by the token node. `prev` is the
  previous batch's root.
* Verifiers can co-sign a header (`receipts::cosign`), but nothing in the mesh asks them to yet.
* Inclusion proofs (`receipts::proof_for` / `verify_proof`) let a worker prove one receipt without the rest
  of the batch.

### Log

The log is append-only JSONL, one batch per line, at `<data dir>/node_<id>/receipts/log.jsonl`
(0600, fsync per batch).

* `brahma receipts verify` checks every signature, Merkle root and chain link. So edits,
  reordering, insertions and deletions inside the log fail.
* Truncation at the end is visible only against a mirror (which detects a rewritten history as a
  fork), not from the log alone.
* On restart, only a last line missing its newline (a crash mid-write) is removed. A complete line
  that does not parse is kept and reported by verification.
* A period with more receipts than fit in one 1 MiB line is split over several batches.

### Publishing and mirrors

Publishing and mirrors are off by default. Nothing is sent anywhere unless configured.

| Command | What it does |
|---|---|
| `brahma receipts publish on` | Lets members fetch this node's log (`receipts_log` control op, 32 batches or 1 MiB per page; on the federation port only with a session) |
| `brahma receipts mirror <node id>\|all` | Makes this node pull those logs every 5 minutes, verifying each page before storing it |

Mirror limits and keys, for `brahma receipts mirror <node id>|all`:

* 64 MiB cap per issuer, checked against the incoming page.
* A reply over 4 MiB is refused before it is parsed.
* Parsing, verifying and writing run in worker threads, not on the event loop.
* A federated issuer's key is the allowlisted one. A LAN issuer's key is pinned on first use.

A published log reveals when and how much work ran, and on which workers. It carries no prompts or
activations.

### Defaults

| Setting | What it does |
|---|---|
| `--receipts auto` (default) | Turns receipts on only when federation is on, so a single-owner LAN mesh behaves as before |
| `brahma receipts on` | Turns them on anyway |

With federation on, `--receipts auto` is active and spot checks may be on. Both are booked from
what the Rust fan-out (`brahma._native.DataPlane`) returns, as is privacy accounting, so the token
node's calls go through Rust either way (`HFEngine._native_layer`). Only an emulated node calls in
Python.

### Accounting only

`brahma receipts export` and `/operator` compute credits per operator, from logs that verify:

```text
credits = Σ verified_rows × kflop_per_row / 10⁶ (verified GFLOP)
```

* The weight is the cost of one row of that work. A node's measured capacity does not change the
  rate.
* No payouts, no token, no money moves. Payouts need legal review.

`/operator` verifies logs incrementally:

* Each refresh checks only batches appended since the last one.
* It re-checks from the start when a file shrinks or is replaced.
* It re-hashes the already-checked bytes at most every 10 minutes to catch edits in place.
* The page polls every 10 s with one request in flight.

| Setup | Result |
|---|---|
| A week of log at 3 workers a minute, 39 MB | 2.3 s for the first view after start, about 8 ms after a new batch |

### Where verified rows come from

Verified rows come from work verification. Each sampled expert call that passes a spot check or a
redundant run adds its rows (`WorkMeter.verified`, via `ShardNode._receipt_verified`).

* Only sampled calls are checked: 2% of a federated peer's calls, 10% on probation, none on the
  owner's own LAN mesh. So a LAN-only node's credits stay 0.
* Verified rows are therefore a sample of the work, not all of it.
* A check that finishes after its period closes counts in the next period, capped at that
  period's rows.
* Vertex blocks are never verified, so they earn no credits.
* `/operator` lists, per operator that worked for this node, the reputation score this node holds
  for its key. A node's own score is kept by the nodes that check it and is shown as "n/a".

### What the work record does not cover

* An issuer can sign receipts for work that never happened (for its own sybils, say). Receipts
  prove only what the token node claims, until verifiers co-sign.
* There is no uptime multiplier, no log rotation, and no public mirror or anchor for log heads.

## Sybil and abuse resistance

| Measure | Status |
|---|---|
| Reputation is earned only by verified work (uptime alone stops at 0.5), so a fresh key starts low. Scores are per key, so a new identity starts over at 0.2. | Implemented |
| Probation: new nodes receive less traffic (routing weight times their score) and five times the check rate until 50 calls verify and the key is 24 h old. Public (P2) members are also placed at 0.1 of their claimed capacity while on probation, and a banned key is refused at the handshake. One reputation (verify.Reputation) serves both. | Implemented |
| Per-subnet and per-key limits on how much of a layer one operator can host: a key at most 25% of a layer's experts, a /24 or /48 at most 50% | Implemented for public members in board placement, P2 |
| Optional bonded tiers later, with deposits forfeited on proven fraud, if spot checks prove insufficient | Design |

## Phases

| Phase | What ships | Depends on |
|---|---|---|
| **P0 (done)** | Private LAN mesh: multicast discovery (plus unicast beacons to listed peers where there is no multicast, `--beacon-peer`), HMAC beacons, LAN port mutual TLS keyed by the mesh key, self-sizing ring, plasticity | none |
| **P1 (done)** | Node keys (Ed25519), allowlisted peers over the internet (`brahma peer add <addr> <key>`), gRPC+TLS with key-bound certificates (not QUIC), network-aware placement from the handshake round trip | P0 |
| **P2** | Seeds, peer exchange, DHT lookup, relays, probation tier and Sybil caps (built, opt-in); spot checks, canaries and the reputation inputs from them (built, see Verifying work) | P1 |
| **P3 (partly built)** | Signed receipts, Merkle-batched hash-chained work log, mirrors, operator dashboard, reward accounting: built (see "The work record"). Spot checks feed verified rows. Verifier co-signing in the mesh, a public log: not built | P2 |
| **P4** | Payouts (credits, then revenue share), enclave-backed private public capacity, bonded tiers if needed | P3 and legal review |

## P1 implementation

**Status: implemented** (`brahma/identity.py`; the handshake runs in the node's front,
`native/dataplane/src/federation.rs`, tests in `native/dataplane/tests/federation.rs` and
`tests/test_federation_node.py`). P1 joins machines that are not on the same LAN, by key, one
allowlisted pair at a time.

Where it runs (phase 2b of the Rust node runtime): the front, brahma-expertd, signs and verifies
the records, answers and makes the hello handshake with the node's `node.key` (the path is pushed
in op `membership`), issues the sessions and checks them on the federation port, and stamps the
caller's key (`brahma-session-key`) on each call it bridges to the node. The node keeps the
policy: the allowlist, trust and its record fields go to the front in op `membership`
(`federation` block, `membership.FederationFront.settings`), and the front asks the node to admit
each verified peer (`front_admit`: probation, capacity bounds, coordinator refusal, Mybrahma
checks). The front reports pinned peers, sessions, admissions and refusals in `front_membership`;
the node's `PeerPool` takes the pins and sessions from there, because the token loop, the
coordinator, the gateway and seeding still dial federated peers from Python. The wire is
unchanged (protocol major 6).

### Set up a federated pair

1. Set up the coordinator. This makes `~/.brahma/node.key` (0600):

   ```bash
   brahma init --lan --public-host <name or IP>   # coordinator; makes ~/.brahma/node.key (0600)
   ```

2. On the internet peer, run this instead of `brahma init`. It makes the peer a member:

   ```bash
   brahma join <mesh key>                         # on the internet peer instead: a member
   ```

3. On each machine, print this node's public key:

   ```bash
   brahma id                                      # on each: prints this node's public key
   ```

4. Exchange keys. Then on each side add the other, and check the list:

   ```bash
   brahma peer add <their-host>:47102 <their-key> [<their ring id>]   # the id only for older configs
   brahma peer list
   ```

5. Restart. The first peer opens the federation port:

   ```bash
   brahma service restart                                     # the first peer opens the federation port
   ```

To remove a peer later:

```bash
brahma peer remove <their-key>
```

Who leads:

* Whichever command set up the internet peer, a LAN coordinator outranks a federated one.
* A federated peer leads (and its view is adopted) only on a site with no coordinator of its
  own, and only if this node's owner marked it trusted (`brahma peer add ... --trusted` or
  `brahma peer trust <key>`).
* A peer's claim to be a coordinator is its own word, so an untrusted one is not followed.
* On the member, add the coordinator with `--trusted`. `brahma join <mesh key>` prints that
  `brahma peer add ... --trusted` line.

Addresses and zones:

* Peers dial the address in their allowlist. `--public-host` only fills the `addrs` of the signed
  record.
* `--federation-port` (default 47102) and `--zone <label>` are `brahma init` options.
* Without a zone, each peer is a zone of its own.

### The federation port does not move

Unlike the LAN and dashboard ports, the federation port never moves to a free port. Peers
allowlist host:port, and routers forward that exact number. If another program holds it when the
federation server starts, the node stops with:

```text
node N: the federation port P is in use by another program. Brahma does not move it, because peers dial that exact port: stop the other program, or choose another with brahma init --federation-port and tell your peers.
```

The federation server is built with SO_REUSEPORT off (`rpc.NO_REUSEPORT`). So a taken port fails
to bind and is detected, instead of being silently shared with the other process.

### Node identity

An Ed25519 key in `node.key`. The node id is a hash of the public key, and its integer form
(`ring_id`, 1000..60999) is the ring id for new configs. Older configs keep their machine-derived
id, since data directories are named by it, and get a key on the next `brahma init` or
`brahma run`.

A peer's record must carry the id its key derives
(`brahma id` prints the full `peer add` line).

### Peer records

A peer record holds `{key, node_id, addrs, capacity, models, zone, tier, protocol, expires}`, plus
`coordinator`, `max_experts`, `reach`, a per-process `boot` id, and `software`. It is signed by the
node key over canonical JSON.

Records of another protocol major, or without a well-formed `protocol`, are refused. Minors may
differ (see releases.md).

Rejected records: unsigned, tampered, expired or incomplete records, records of a protocol this node
refuses, and records signed to last longer than 120 s plus 30 s of clock slack.

Claims are bounded (`verify_record`, via `federation.check_claims`). Otherwise the record is
refused with the error shown:

| Field | Allowed | Error |
|---|---|---|
| `capacity` | a finite number in (0, 1000] | `bad capacity` |
| `max_experts` | an integer in 0..2^20 | `bad max_experts` |
| `node_id` | an integer in 0..2^31-1 | `bad node_id` |

The ring caps a node's capacity at 1000 as well. A record's `tier` and `zone` are kept only when
well formed:

| Field | Kept when | Otherwise |
|---|---|---|
| `tier` | a known tier | `mid` |
| `zone` | up to 64 letters, digits and `._:/-` | `net-` and the first 8 characters of the key id |

Some allowlisted peers are neither marked trusted by the owner nor treated as public by this node
(see Probation and Sybil limits in [P2](#p2-discovery-and-reach)). Such a peer is admitted, at each
hello, at no more capacity than the owner's largest machine (this node, its LAN members, trusted
federated peers). A larger claim is kept as `claimed_capacity`.

Records live 120 s and are renewed every 40 s. The receiving node sets the lease: a session and an
admission last at most its own 120 s from now.

### Handshake

The handshake is `peer_challenge` then `peer_hello` over the gRPC control channel.

* Each side signs the other's fresh nonce together with both keys. The responder accepts only
  allowlisted keys.
* Nonces are stateless (an HMAC over the issue time with a per-process secret), single-use and
  expire after 30 s. Only answered ones are remembered, so callers that never complete a hello
  cannot exhaust anything.
* A peer enters discovery membership only once this node also holds a session to it (the
  responder says hello back first). So every member is reachable both ways.
* Members carry `board` 99: never a LAN board, FP16 on the wire under every policy except `fp32`
  and `int4`, and a far link for routing. They also carry their zone and the round trip measured
  during the handshake.
* A member across the internet follows the leader's view from the hello replies, the way LAN
  members follow it from beacons. (A LAN view larger than 1,024 bytes of JSON is fetched from the
  LAN leader with the `view` op and adopted only if its epoch, leader and digest match the signed
  beacon.)
* The LAN multicast and HMAC path is unchanged.

Every member record in a view is cleaned before the ring, routing or pages read it
(`federation.clean_member`):

| Field | Rule |
|---|---|
| `board` | an integer in 0..65535, else 99 |
| `tier` | a known one, else `mid` |
| `zone`, `host` | short plain strings, else cleared |
| `xprec` | one of `fp32`, `fp16`, `bf16`, `int8`, else cleared |
| `capacity` | finite and above 0, lowered to 1000 when larger |

A record without a usable capacity is left out.

### A far peer's precision is not believed

Routing sends an expert to its most exact live copies, and nothing checks what precision a peer
says it runs. So a host this node does not hear on its own LAN (a federated peer, or a far site's
member in a relayed view) ranks with INT8 whatever it claims. Claiming FP32 cannot pull calls away
from honest LAN copies. Such a host still serves an expert that has no better copy, and among far
copies the usual load and latency choice applies.

### TLS bound to keys

gRPC's TLS stack offers no Ed25519 signatures. So the federation port presents a P-256
certificate (kept in `federation-tls.key/.crt`). An extension holds the node's Ed25519 key and its
signature over the certificate's public key, as libp2p does.

The dialer fetches the certificate and checks that the binding verifies and names the allowlisted
key. It then pins that certificate as the channel's only root. No CA.

### Session gate

On the federation port only `peer_challenge` and `peer_hello` work without a session. Every other
RPC, streams included, needs the token the hello issued, sent as `brahma-session` metadata. The
token lapses with the peer's record.

The handshake ops are size-checked before they are parsed (64 KB) and rate-limited per source and
node-wide.

The federation port is the node's front, brahma-expertd, and its gate (`expertd::FederationGate`,
`native/dataplane/src/expertd.rs`) reads no request before its checks pass:

* Without a session, anything but `Control` is refused unread.
* `Control` is read only while fewer than 8 such calls are open (`STRANGER_READS`), and fewer than
  2 from one source address (`STRANGER_SOURCE_READS`), and then only for the open ops the node
  pushed to its front.
* Such a call must send its message within 5 s (`STRANGER_DEADLINE`), or it is dropped with
  `DEADLINE_EXCEEDED` `federation: no request message in time`.

Byte limits:

| Limit | Value | Constant |
|---|---|---|
| Largest message, federation port | 4 MiB + 64 KiB | `rpc.FEDERATION_MAX_RECEIVE` |
| Largest message, LAN port | 100 MiB | |
| Requests held at once, per key | 48 MiB | `KEY_BYTES` |
| Requests held at once, per key the owner marked trusted (`brahma peer trust KEY`) | 192 MiB | `TRUSTED_KEY_BYTES` |
| Requests held at once, all keys | 512 MiB | `SESSION_BYTES` |
| Expert batch pieces on this port | 3 MiB of FP32 rows | `HFEngine.FEDERATION_BATCH_BYTES` |

How the byte budget works:

* Each read first reserves the port's receive limit (4 MiB + 64 KiB), then keeps the message's own
  size until the call ends.
* When the allowance for calls without a session, or the caller's source address's share of it,
  is full, a `Control` call is refused at once with `RESOURCE_EXHAUSTED`
  `federation: too many calls without a session; try again shortly`.
* Session calls wait for room (up to `LEASE_WAIT`), then fail with `RESOURCE_EXHAUSTED`
  `federation: this session holds too much at once; try again shortly`.
* Expert batches larger than the port's limit cross it as several `ExpertBatch` messages of at
  most 3 MiB of rows each.

Keepalive pings:

* Both ports accept client keepalive pings (clients ping every 10 s) down to 5 s apart, even with
  no call open (`rpc.PING_POLICY`).
* The federation port keeps gRPC's default ping strikes, because the port is public. A peer that
  keeps pinging faster than that while no data flows is cut off with GOAWAY `too_many_pings`.
* The LAN port never strikes (`rpc.SERVER_OPTIONS`, `grpc.http2.max_ping_strikes` 0). So a long
  silent chat call between mesh members is not dropped.

### What a session may call

A session proves who the caller is, not that it may reconfigure the node (`node.FEDERATED_OPS`).

| Caller | Ops allowed |
|---|---|
| Any session | `ping`, `telemetry` (a reduced copy, see below), `expert_digest`, `expert_checksum` (both answer only for experts the node hosts), `receipts_log` and the data-plane RPCs |
| A peer marked trusted | also `delete_rows` (the graph store spans the ring; the front serves it from its store, `native/dataplane/src/server.rs`) |
| The coordinator this node follows | Placement (`host_experts`, `pull_expert`, `drop_expert`, `release_expert`, `hibernate`, `warm_routes`, `reset_stats`, `run_session`) and `invalidate_routes` (route updates in batches, at most 32,768 per call, `node.MAX_INVALIDATIONS`) |
| A federated member, on a coordinator | `renew` and `node_report` (telemetry) for its own node id only (`node.OWN_ID_OPS`), plus `route_get` / `routes_all`. Every other coordinator op (`assign`, `set_plasticity`, ...) is refused. |

The reduced telemetry copy has no audio device names, no network calibration report, no pid and
no refused peers' addresses. The telemetry a node sends a federated coordinator with `renew` or
`node_report` is reduced the same way. It still carries `profile.hw`, the hardware names, and the
coarse `geo` the [Network page](network.md#the-network-page-network) draws. A session peer this
node does not trust gets less still (`telemetry.UNTRUSTED_TELEMETRY`): what the node is and hosts,
and nothing about the requests it ran, such as which experts fired, token counts, latencies or
cache counters.

Ops no federated session may call ("not offered to federated peers"):

* the chat-placement ops: `chat_load`, `chat_start`, `chat_events`, `chat_cancel`;
* the prefix-block ops: `block_has`, `block_get`, `block_put`;
* token-route warming: `warm_experts` (expert ids to read into free cache slots, at most 512 per
  call, from token routes).

These are not in `node.FEDERATED_OPS` or any of the sets above, so every federated session is
refused them, even a peer marked trusted. Chat placement and token routes use only LAN members.
`warm_experts` and the chat-placement ops are Control ops added in round 7 (item 5b).

The generation ops (`generate`, `generate_status`) are not in those sets either. They go to the
generation service, which refuses a federated session unless the owner set
`generate_service = trusted` and marked that session's key trusted
([generation.md](generation.md#privacy)).

Other protections:

* The coordinator drops any `pid` from the telemetry it receives (`telemetry.rs` `clean`). The cluster
  manager never signals a process a peer reported: a node it did not start is left running and
  logged.
* Expert ids must be `L<n>.E<n>`, so no op names a file outside the expert directory.
* A `pull_expert` from a node this one does not trust, with no signed release, builds the expert
  from the local model files instead of taking the source's bytes (the source supplies their
  checksum too). This applies to every caller, LAN included, since a LAN coordinator can be misled
  by telemetry. The coordinator does the same when it plans a migration from an untrusted source
  (`host_experts` on the destination instead of `pull_expert`).
* A LAN caller is refused `chat_start` by a node started with `--chat-placement off`.
* Apart from that, LAN callers are not restricted.

### Network-aware placement

`brahma` switches to board-aware placement once peers are configured. Zones are boards on the LAN
and the record's zone for federated peers, so a layer's experts stay in one zone.

| Rule | Value |
|---|---|
| Internet zone weight bonus | 0.5 |
| The token node's own board | 1.5 |
| Zone order | by measured round trip, so the near zones take the first and most layers |
| Routing penalty for a federated host | 0.4 per ms of round trip, at least 4.0 (the inter-board trunk), so tokens prefer close vertices |

Since roadmap item 7:

* The 0.5 bonus is scaled by the measured round trip and bandwidth.
* Routing uses a live round trip from expert calls once it has samples.
* Records carry an optional bounded `net` summary of the peer's own calibration, which can only
  lower that peer's own share ([network.md](network.md#how-placement-and-routing-use-the-measurements)).

Board placement also follows each zone's link as it changes (`--link-adapt` on
`python -m brahma.node`, default on; the installed service always runs it on):

* A zone's link factor (0.25 to 1) comes from the coordinator's own call-latency floor to the
  zone's members (the median of `Router.floor` in native/dataplane/src/routing.rs, pinged when there is no traffic).
* It never gives a zone more layers than its members' `max_experts` hold (when every member
  advertises it).
* It moves layers only between zones of the same wire encoding. Otherwise the plan is held.

Co-activation placement (`--graph-placement`, default on) leaves federated and public members out:

* A group containing one keeps the policy's placement.
* Routing statistics are gathered only from trusted LAN members (no federation key, not public).
* The `routing_stats`, `routing_reset` and `routing_calibrate` ops are not in
  `node.FEDERATED_OPS`.
* The merged statistics' heaviest edges are also written to the graph store as facts (expert ids,
  rates and a rounded token count; no token ids or text). Like other graph-store rows they sit on
  whichever ring members own those shards, which can include a trusted federated member. An
  untrusted one refuses `InsertTriples` and `ScanIndex`, and a bad fact read back can only change
  where an expert runs.

See [network.md](network.md).

### What P1 does not cover

* The federation port does not authenticate clients at the TLS layer. A client is authenticated by
  its hello signature, and the session token is a bearer token inside the pinned, encrypted
  channel. Anyone can reach the two handshake ops, and nothing else.
* The LAN port is not the federation port and has no allowlist or per-peer keys.
  * It is mutual TLS keyed by the mesh key (`brahma/meshtls.py`), so only callers holding the mesh
    key finish the handshake. Every key holder is a full member: it can sign beacons, join the
    ring and call the LAN port.
  * Without a mesh key, `python -m brahma.node` opens a plaintext port only on loopback, or off
    loopback with `--insecure-lan` (tests only). The installed service always has the key.
* Every member must reach a federated peer before the peer joins the view.
  * Each node announces `reach`, the federated peers it holds sessions with both ways. The leader
    puts a federated peer in the view (so in the ring and in placement) only once every other
    member reaches it.
  * A LAN member reaches it either directly (it lists the peer in `reach`) or through the leader's
    gateway, when the leader holds sessions with the peer both ways.
  * So with a LAN of several nodes, allowlist the internet peer on the leader (the coordinator)
    only, and the leader on the internet peer. The other members need no per-peer setup.
  * The gateway forwards a member's expert calls (`DispatchExpertBatch`, `FetchExpert`, and the
    `ping`, `expert_digest` and `expert_checksum` Control ops) over the leader's own pinned session, and nothing else. The far peer sees them as
    the leader's calls, under the leader's key budget and the trust its owner gave the leader.
  * A member does not trust a peer it reaches through the gateway. In `private` mode it sends it
    nothing; in `mesh` mode the share cap applies. See
    [architecture.md](architecture.md#gateway-a-far-peer-and-a-lan-of-any-size).
  * Not through the gateway: the public pool, a second far peer (two far peers on one site must
    reach each other directly), and the far peer's own calls to the site's other members.
  * A node with federation on never dials a member unpinned unless it hears that member's beacons
    on its own LAN. So a remote site never reaches the leader's LAN over an unpinned channel.
* Both sides must be able to dial each other, or one of them must be reachable through a relay
  ([P2](#p2-discovery-and-reach)). There is no UDP hole punching.
* The round trip in the view, which placement uses, is the leader's own measurement. Each node
  routes with the round trip from its own handshake.
* `peer remove` ends the peer's sessions at once (the gate re-checks the allowlist on every call).
  It drops the peer from membership at the next renewal round, within 40 s.
* Seeds, peer exchange, the DHT and relays are in [P2](#p2-discovery-and-reach). QUIC is not
  built.

## P2 discovery and reach

**Status: implemented, opt-in** (in the node's front: `native/dataplane/src/publicnet.rs` and
`relay.rs`, tests in `native/dataplane/tests/publicnet.rs`, `relay.rs` and
`tests/test_federation_node.py`; probation and the Sybil caps stay the node's, in
`ShardNode._probation` and `placement.cap_layer_share`). The node pushes the pool's settings
(seeds, relays, items it hosts) in op `membership` and asks the front with Control `public_find`
and `public_peers`. A private mesh is unaffected. Without `--public` a node answers none
of the public ops, dials no public peer and publishes nothing.

### Commands

Opt in to the public pool:

```bash
brahma join --public --seed <seed key>@<seed IP>:47102   # opt in to the public pool
```

Run a seed (`--seed-node` alone also turns public on):

```bash
brahma init --public --seed-node                         # on a seed (--seed-node alone also turns public on)
```

Run a relay for nodes behind NAT (the port must be open):

```bash
brahma init --relay-port 47103                           # relay for nodes behind NAT (port must be open)
```

Behind NAT, be reachable through a relay:

```bash
brahma init --relay-via <relay key>@<relay IP>:47103     # behind NAT: be reachable through that relay
```

Allowlist a peer that is behind a relay:

```bash
brahma peer add relay:<relay key>@<relay IP>:47103 <their key>   # allowlist a peer that is behind a relay
```

Then restart:

```bash
brahma service restart
```

`--seed` may be given several times, and `BRAHMA_SEEDS` adds more (comma or space separated).

### Bind addresses

| Node | Federation port binds | LAN port binds |
|---|---|---|
| Public node | all interfaces. Only the federation port (and relay port) open there. | its own bind address: 127.0.0.1, or with `--lan` (as `brahma join KEY --public` sets) the LAN interface's own address rather than 0.0.0.0 |
| Federated, not public (allowlisted peers only) | 0.0.0.0 (`--federation-bind 0.0.0.0`) | its own address |
| Not `--public`, on a machine whose own address is public (a VPS) | | 127.0.0.1; it reaches the mesh through its federation port |

* `brahma init` refuses `--lan` with `--public` when the LAN interface's address is itself a
  public one.
* On a VPS without `--public`, `brahma init --lan` prints why the LAN port stays on 127.0.0.1.

### LAN clocks

Signed LAN beacons carry the sender's clock. When both clocks are set (on or after
2024-01-01), a beacon sent more than 60 s from the receiver's clock is refused as a replay
(`discovery.BEACON_WINDOW_S`). A machine whose clock is not set yet, such as a Pi before NTP, gets
only the per-sender boot and sequence checks.

### Public records

Public records are P1 records (same signature, same 120 s lease capped by the receiver) with
`kind: "peer"` and `public: true`. They are at most 2 KB and carry the node id their key derives.

* Addresses must be global IP literals: no hostnames, loopback, private, link-local or multicast.
  So a record cannot make public nodes dial into a LAN.
* `BRAHMA_PUBLIC_ALLOW_PRIVATE=1` lifts this for labs and tests.
* A node leaves addresses that fail this check out of its own record and logs it.
* Forged, tampered, expired, oversize, wrong-kind, wrong-id and over-long-lease records are
  rejected.

### Records grant no access

The public pool is separate from the allowlist. A public peer can be found, exchanged and asked
DHT questions. Joining a mesh, sending it work or receiving hidden vectors still needs
`brahma peer add` on both sides and the P1 handshake.

On the federation port, a public node opens three more ops without a session: `pex_peers`,
`dht_find` and `dht_provide`. Everything else still needs a session.

With seeding on (the default with `--public`), it also opens `seed_have` and `seed_chunk`. Any
peer may fetch chunks of packages the node holds, and the receiver checks each chunk against a
manifest signed by the release key ([seeding.md](seeding.md)). Seeding opens nothing else.

### Seeds and peer exchange

* A node with fewer than 8 verified peers asks its seeds. A seed given without a key is pinned to
  the key its certificate is bound to on first use.
* Every round (every 40 s; `--public-interval` on `brahma.node`), a node dials up to 8 records it
  has not verified. That is a pinned TLS fetch: the key must answer at that address, else the
  record is dropped.
* Each round it also swaps 16-record samples with 3 verified peers. A bootstrap asks a seed for
  64.
* Only verified records are passed on. A record counts as verified only at the addresses that
  were dialled. A renewal or a lookup answer that moves a record makes it unverified again.
* An entry first learned second hand (from gossip or a lookup answer) becomes verified when its
  key answers directly at the same addresses and relays. This holds even when the record it sends
  is not newer than the stored one, as in a lookup (`PeerBook.add`). A record answered at a
  different address still needs its own dial.
* Earlier builds left such entries unverified. So a node sent provider records (`dht_provide`
  goes only to verified entries) to the few peers it had dialled, which could be outside the
  item's K closest, and lookups could miss the provider.
* A caller's own record is dialled at once, but only at the address the call came from, and only
  if a certificate thread is free.
* Gossiped records and lookup answers do make a node dial addresses it was told about (at most 8
  verifications a round, plus the lookups' queries). So a record can point a node's dials at a
  third party's IP:port, though only global addresses and only a TLS handshake.
* Certificate fetches to public peers run on their own 4 threads, never on the default thread
  pool that expert compute uses. At most 4 run at once.

### DHT

The DHT uses Kademlia-style XOR distance over the ring's 64-bit keyspace.

| Thing | Where it sits |
|---|---|
| An item (`model:L14.E3`) | `stable_hash64(item)`, the hash `HashRing.lookup` uses |
| A node | `stable_hash64("dht:" + key)` |

* Each public node announces the experts it hosts as signed provider records on the 8 nodes
  closest to each item. The lease is 10 min, renewed every 200 s or when the set changes.
* `find_providers` is an iterative lookup: 3 queries in flight, 3 s per query and 10 s in all.
* On the LAN port, the `public_find {item}` and `public_peers` control ops answer from the node.
* Tests check lookups against a brute-force sort of all nodes and against ring placement (every
  expert's provider is its ring owner).
* Answers are claims. A provider is dialled with TLS pinned to its key, but whether its work is
  right is for spot checks (implemented, see [Verifying work](#verifying-work)).
* Attention and neuron-group vertices are not announced yet, only experts.

### Relays

A relay (`--relay-port`) accepts registrations from nodes that prove their key (a signature over a
fresh nonce and the relay's key). It splices a dialer's TCP stream to the registered node's
outbound connection.

gRPC's pinned TLS runs end to end inside, so the relay can neither read nor alter the RPCs. It
learns which key was asked for and how many bytes flowed.

| Limit | Value |
|---|---|
| Listeners | 256 (4 per source IP) |
| Circuits | 64 (8 per listener) |
| Connect attempts per source IP | 2/s, burst 10 |
| Bandwidth | 8 MB/s shared by all circuits |
| Per circuit | 1 GB |
| Idle timeout | 300 s |
| Relayed circuits a registered node opens at once | at most 16 (the slot is taken before the circuit's task starts) |
| New relayed circuits a registered node accepts | at most 8 a second |

Each gRPC channel through the relay is one circuit, and a node opens 2 channels per peer. So the
per-listener limit allows about 4 peers with their own sessions to a node behind the relay. A
site's members do not need their own: they reach the node through their leader's gateway, over the
leader's 2 circuits, whatever the site's size. Telemetry `relay` (on the relay node) shows the
listeners and the circuits open now (`open`, and `busiest` for the most on one listener).

A public record may list relays instead of addresses. A node dials such a record through a local
forwarder.

### Caps

| Cap | Value |
|---|---|
| Per source (an IPv4 address or an IPv6 /64), requests | 5 requests/s (burst 20) |
| Per source, new peer or provider records | 1/s (burst 64) |
| Node-wide, open-op requests over all sources | 50/s (burst 100) |
| Node-wide, signature-checked records | 128/s (burst 256) |
| Records per `dht_provide` | at most 32 (about 2 ms of event-loop time measured on this Mac) |
| Held peer records | 1024 (4096 on a seed), 8 per /24 or /48, 16 per k-bucket |
| Provider records | 16 per item, 2 per /24 (or /48) per item, 4096 per key, 20 000 in all |
| Request size | requests over 256 KB are refused |

* The node-wide caps mean rotating addresses cannot add up past these.
* In a full k-bucket, live entries keep their place, as in Kademlia. A renewal that moves a record
  into a full /24 is refused.
* A provider record is verified when its key has a verified peer record at the same addresses.
  When a cap is full, a verified provider evicts an unverified one. Unverified ones never evict.
  Lookups list verified providers first.

### Probation and Sybil limits

Probation reads the node's one reputation, `verify.Reputation` (`ShardNode.reputation`, persisted
in reputation.db), which work verification feeds:

* Verified calls raise a key's score. Mismatches, failed canaries and failed capacity challenges
  lower it. A wrong release digest bans it for 24 h.
* Uptime alone stops at 0.5.
* A public peer is on probation until 50 of its calls verified and its key was first seen 24 h ago
  (`--verify probation_checks=…,probation_s=…`).
* On probation, its capacity (so its ring share, placement weight and routing share) is scaled to
  0.1 (`probation_weight`).
* A banned key is refused at the handshake.

Board placement caps public members per layer: one key at most 25% of a layer's experts, one /24
(or /48) at most 50%. A capped expert moves to the next best member under both caps, same zone
first.

Whether a peer is public is this node's decision, not the peer's:

| Peer | Treated as |
|---|---|
| Its record says `public: true` | public. Leaving the flag out does not opt out. |
| A key the owner marked public (`brahma peer add HOST:PORT KEY --public`) | public |
| On a node in public mode, any allowlisted key the owner has not marked trusted | public |
| The owner's own members and trusted keys | never scaled or capped |
| Any other allowlisted peer (not trusted and not public) | not scaled by probation or capped per layer. At each hello its capacity is bounded at the owner's largest machine (this node, its LAN members, trusted federated peers); a larger claim is kept as `claimed_capacity`. |

### What P2 does not cover yet

* No UDP hole punching and no QUIC: a node behind NAT is reachable only through a relay.
* No seeds are run and none ship with a release. No DNS seeds.
* A public peer's placement share is set when it is admitted (each handshake). Leaving probation
  takes effect at its next hello, not immediately.
* The peer book lives in memory and restarts empty (reputation is persisted).
* The DHT is plain Kademlia.
  * An operator who grinds keys can sit near an item, and per-/24 caps do not stop an operator
    with many subnets.
  * Provider targets come from the node's own book (up to 1024 peers), so in a larger pool they
    are the closest it knows.
  * Provider eclipse is reduced, not ruled out. An operator whose fresh keys answer at their own
    addresses gets verified records too, limited to 2 per /24 per item. Until the real host's
    record arrives, fakes can hold an item's slots.
  * A node-wide bucket a flood can drain also slows honest callers. It limits harm to the token
    path, not to the pool.
  * Callers that arrive through a relay share one rate-limit bucket (they all come from the
    forwarder on 127.0.0.1).
* Sybil caps apply in board placement (`--placement board`, which the CLI picks once federation is
  on), not in ring placement. They cap how much of a layer a key or subnet hosts, not how many
  layers.
* The relay's control lines (register, connect, accept) are plaintext TCP, and the circuit id is a
  bearer token. Someone on the path to the relay can see which key was asked for.
* A caller without a session can still make a node read a `Control` message of up to 4 MiB +
  64 KiB before the 64 KB handshake check or the 256 KB public-op check. Up to 8 such reads can
  run at once (`STRANGER_READS`), at most 2 of them from one source address, each sent within 5 s.
* The front learns a new or revoked session from the node: after each handshake (before the reply)
  and every second. Between those pushes a revoked session still passes the front's gate; the
  node's Python side checks it again (`expertd.BridgeGate`) for every call that reaches it, but an
  expert batch for experts the front hosts is computed there without that second check.
* The request of a trusted-only RPC over the federation port (`VertexBlock`, `InsertTriples`,
  `ScanIndex`) must fit one message of 4 MiB + 64 KiB. Before
  protocol 3.1 the limit was 32 MiB. Replies are not held to it. These RPCs have no streaming form yet.

## Open questions

* Is the public mesh fast enough for chat? Tokens are sequential through layers, so latency across
  the internet compounds per layer. Expect public capacity to fit batch work, long-context
  retrieval and overflow first, and interactive chat within a region.
* How much do hidden vectors leak in practice for these models, and is the first/last-layer rule
  enough?
* Governance: who maintains the seed list and the verifier set. A foundation is one option; see
  the business model.
