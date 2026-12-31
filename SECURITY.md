# Security policy

How to report a vulnerability in Brahma, what is in scope, and how the prototype protects a node
today. Brahma nodes run on people's own machines, so security reports matter a lot to us.

## Reporting a vulnerability

Please do not open public issues for vulnerabilities.

Use GitHub's private vulnerability reporting on this repository (Security → Report a
vulnerability). We aim to acknowledge within 3 business days and to agree on a disclosure timeline
with you.

### If you cannot use GitHub

Send a short report with no exploit details to help@asyml8.com, or to the support bot at
https://asyml8.com/issues.html.

- Leave a contact email in the bot form so we can reach you.
- Describe what is affected, not how to exploit it.
- Do not include keys, tokens or passwords.

We then ask you for the details privately. The public issue log never shows what a security report
says, only that one is under review.

## Scope

* The node process, CLI and installer (`brahma/`, `install.sh`)
* Discovery and transport (beacon signing, mTLS, mesh-key TLS in `brahma/meshtls.py`, gRPC
  handlers)
* The web UI (`/chat`, `/explore`, `/graph`, `/viz`, `/network`, `/api/*`)
* Model download and loading (untrusted model files)

## Current security model (prototype)

### The LAN port and the mesh key

* By default the node listens on 127.0.0.1 only. `--lan` exposes its gRPC port to your network.
  On a machine whose own address is public it stays on 127.0.0.1, and
  `brahma init --lan --public` refuses.
* Discovery beacons are HMAC-signed with the mesh key in `~/.brahma/config.json` (mode 0600).
  Anyone with the key can join the mesh.
* The LAN gRPC port is mutual TLS keyed by the mesh key (`brahma/meshtls.py`). Every node derives
  the same private CA from the key. So traffic is encrypted (TLS 1.3), and only nodes that hold the
  key complete the handshake and reach an RPC.
* Without a mesh key, `python -m brahma.node` opens a plaintext LAN port only on loopback, or
  elsewhere with `--insecure-lan` (throwaway test networks only).
* Anyone with the mesh key is a full member: they can sign beacons, join the ring and call the LAN
  port. The key `brahma init` generates is random (192 bits). A custom key passed to
  `brahma init --key` or `brahma join KEY` can be guessed offline if it is weak. The LAN port is
  meant for your own network only.

### The web UI

* Every request to the web UI needs this launch's key (`brahma/auth/local.py`). `brahma open` gives your
  browser a cookie for it through a link that works once. A program running as you can read the key.
* The web UI listens on 127.0.0.1 only. It refuses requests from other sites (Host, Origin and
  Sec-Fetch checks), escapes everything peers report, sends a Content-Security-Policy, and refuses
  to be framed.

### Internet peers

* Internet peers (allowlisted node keys over key-pinned TLS, and the opt-in public pool) are
  described in [docs/federation.md](docs/federation.md), with the status of each part.
* An allowlisted internet peer is still not trusted until you mark it trusted
  (`brahma peer trust KEY`). Until then:
  - its claim to be a coordinator is ignored;
  - without a signed release, its expert weights are not copied to your nodes (they are built
    from your own model files instead);
  - with a signed release, a copy must match the release.
* Every peer's claimed capacity is bounded (at most 1000).

### Telemetry

* Telemetry, including the copy sent to federated peers, carries this machine's hardware names
  (CPU, device model, GPU, OS, read from the OS at start-up) and a coarse location.
* The location is the city of the system timezone, looked up offline, or
  `BRAHMA_GEO=lat,lon[,place]`. `BRAHMA_GEO=off` sends no location
  and no timezone, to other nodes or to Mybrahma.
* The location is shown on `/network` only. Routing and placement do not read it.

### Model files and releases

* Weights are never unpickled. Expert files, the expert transfer between nodes and the dense
  token-node weights are safetensors (`brahma/weights.py`): a length, a JSON header and raw tensor
  bytes.
* An expert pulled from a peer is checked on the bytes as received before any tensor is built from
  them. The checks are the canonical header, the transfer checksum, and the signed release digest
  when there is one. A malformed, foreign or pickled file is refused.
* Nothing in `brahma/` calls `torch.load` or reads a pickle. A converted model from before this
  format (`dense.pt`, `experts/*.pt` without a safetensors twin) is refused before any of it is read:
  convert it again from the original checkpoint, or migrate it with release 0.5.946b.
* A release that lists `dense.pt` but not `dense.safetensors` vouches for no dense weights, so the
  node refuses them until its signer signs again.
* Pin release signers with `brahma release trust <key>` to refuse models that a key you trust did
  not sign.
* A release signed with `brahma release sign` (`release.json`) covers `arch.json` and the
  `tokenizer/` files as well as the dense weights and every expert. The chat refuses to load any
  listed file that does not match.
* With a signer pinned, a model with no `release.json`, or one signed by another key, is refused
  and the node serves no experts. Without a pinned signer, `brahma release verify` prints
  "UNTRUSTED signer".

### The installer and model downloads

* When uv is missing, `install.sh` installs uv 0.12.23 only if its installer matches a pinned
  SHA-256, and leaves your shell profile alone.
* It installs dependencies from `requirements.lock` with `--require-hashes`, then Brahma with
  `--no-deps`. Without a lock file it falls back to unpinned dependencies and says so.
* Model downloads are pinned:
  - the speech models (Parakeet, Kokoro), the attachment models (`brahma models add vision|audio`:
    SmolVLM, whisper-base) to reviewed Hugging Face commits;
  - Silero VAD and every model of the camera, to the SHA-256 of the reviewed copy.

  A downloaded file that does not match is not installed. A copy that is already present is used
  as it is, without this check.
