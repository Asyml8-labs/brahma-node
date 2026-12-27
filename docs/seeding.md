# Seeding: hash-verified packages from any peer

Status: built in the front, `native/dataplane/src/seeding/` (EP3), and served by `brahma-expertd`;
the Python node only pushes its settings (`federation.seeding` in op `membership`). The public pool's first job is to move model weights and
per-expert packages. Every chunk a node receives is checked against a hash in a manifest signed
by the Asyml8 release key, so the receiver does not need to trust the peer that served it. Any
node may seed, certified or not. Seeding gives a peer no other access: it is not allowlisted,
admitted to a mesh or sent any work.

Seeding receipts are kept for a credits ledger that a later package builds (EP4). Nothing here
counts credits, pays anyone or moves money.

## Packages

A model is published as several packages:

| Package | Name | Files |
|---|---|---|
| Base | `<model>/base` | every file of the converted model except the expert files: `dense.safetensors`, `arch.json`, `manifest.json`, `release.json`, `tokenizer/**` |
| Expert | `<model>/experts/<eid>` | one file, `experts/<eid>.safetensors` |

Paths are relative to the model directory, so a fetch into a model directory puts every file where
the node expects it. Node-local files are never packaged: kernel caches (`*.kernel`), legacy
`*.pt`, temporary files and anything hidden.

## Manifest format

A manifest is a compact JWS (`native/dataplane/src/auth/jose.rs`), signed with Ed25519
(`seeding/manifest.rs`).

Header:

```json
{"alg": "EdDSA", "typ": "brahma-seed-manifest+jws", "kid": "<RFC 7638 thumbprint of the release key>"}
```

Payload (format version 1):

```json
{
  "format": "brahma-seed-manifest", "v": 1,
  "kind": "expert",                       // "model" for a base package
  "package": "olmoe-1b-7b/experts/L3.E5",
  "expert": "L3.E5",                       // expert packages only
  "model": {"name": "olmoe-1b-7b", "hash": "blake3:<64 hex>"},
  "chunk_size": 1048576,
  "total_size": 3145728,
  "files": [{"path": "experts/L3.E5.safetensors", "size": 3145728,
             "blake3": "<64 hex>", "first": 0, "count": 3}],
  "chunks": ["<64 hex>", "<64 hex>", "<64 hex>"],
  "origins": ["https://cdn.example/models/olmoe-1b-7b/1"],      // optional, https only, at most 8
  "created": 1795392000
}
```

- `chunk_size` is a power of two from 64 KiB to 4 MiB (default 1 MiB). Each file is cut into
  chunks of that size, its last chunk shorter. Every file starts a new chunk, and chunk indices
  run across the package file after file (`first`, `count`). An empty file is one empty chunk.
- `chunks[i]` is the BLAKE3 hash of chunk `i`. `files[].blake3` is the hash of the whole file.
- `total_size` is the sum of the file sizes.
- `model.hash` is BLAKE3 over the canonical JSON `{"files": {path: file blake3}}` for every file of
  the model (base and experts). All packages of one model carry the same model hash.
- The **manifest hash** is `blake3:` + BLAKE3 over the payload bytes exactly as signed in the JWS.
  Receipts and the seed ops name a manifest by it.

A manifest is accepted only when all of these hold:

1. `typ` and `alg` are as above (`none` and every other algorithm are refused).
2. `kid` is the thumbprint of a trusted release key, and the signature verifies with that key.
3. The payload is well formed and consistent: known format and version, chunk ranges that match
   the file sizes, a chunk count that matches the files, `total_size` that matches, file paths that
   are relative with no empty, `.`, `..` or hidden parts, no backslash or `:`, no path listed twice,
   https origins only.

Until a manifest passes, the fetcher creates nothing on disk, not even the destination
directory, and asks no peer for anything.

## Release keys

The node trusts the keys in `native/dataplane/src/seeding/release_keys.json` (compiled into
`brahma-expertd`) and any
the owner adds with `--seed-release-key` (a JWK, or 64 hex characters of a raw Ed25519 public
key). The shipped key also signs the model library.

Release tooling, `scripts/seed_release.py`:

```bash
# once, on the machine that will hold the key (outside the repository; the script refuses a path inside it)
python scripts/seed_release.py keygen ~/.brahma-release
#   writes ~/.brahma-release/seed-release.key (0600) and prints the public JWK:
#   add that line to native/dataplane/src/seeding/release_keys.json "keys" in a reviewed commit

# for each model release
export BRAHMA_RELEASE_KEY=~/.brahma-release/seed-release.key
python scripts/seed_release.py build models/converted/olmoe-1b-7b out/olmoe-1b-7b \
    --name olmoe-1b-7b --origin https://cdn.example/models/olmoe-1b-7b/1
#   out/olmoe-1b-7b/base.jws, experts/<eid>.jws, index.json

python scripts/seed_release.py verify out/olmoe-1b-7b/base.jws --model-dir models/converted/olmoe-1b-7b
```

The key follows the convention of `scripts/release.py`: an Ed25519 PEM outside the repository,
`BRAHMA_RELEASE_KEY_PASSPHRASE` for an encrypted one. `.gitignore` lists `seed-release.key`.
`build` and `verify` run `brahma-expertd seed-manifest build|verify` (the script reads the key and
hands it to the binary on stdin); `brahma-expertd seed-keys [--key K]...` prints the trusted keys.

## Fetch rules

`Fetcher::fetch(manifest, dest, peers, origins)` (`seeding/fetch.rs`):

1. Verify the manifest (above).
2. **Resume.** Read every file of the package already under `dest`, complete or as a
   `<file>.seed-part` left by an interrupted fetch, and hash each chunk. Chunks that match are
   kept and not fetched again. There is no separate state file, so a fetch killed at any point
   resumes the same way.
3. Ask each peer once whether it holds the manifest (`seed_have`). A peer that cannot be reached
   takes one failure (below).
4. Fetch the missing chunks with `concurrency` workers (default 8), at most `per_peer` requests in
   flight to one peer (default 2, the federation port's limit for a caller without a session). Each request goes to a peer drawn by penalty-book weight among
   those not dropped in this fetch, not blocked, and that have not already failed this chunk.
5. **Check before write.** A chunk is written at its offset in the file's `.seed-part` only if
   its length and BLAKE3 hash match the manifest.
6. **Origins.** A chunk that no peer can serve is read from the origins in order: first the
   node's `--seed-origin` list, then the manifest's `origins`. An origin is a base URL with the
   files under it at their package paths, read with HTTP Range requests (object storage behind a
   CDN, or a Hugging Face mirror, `https://huggingface.co/<org>/<repo>/resolve/<revision>`).
   Origin data is checked like peer data. Origins must be https, and a redirect off https is refused.
7. When every chunk is in, each `.seed-part` is flushed and renamed over its file. That gives a
   new inode, so a hard link to the old file (a model source, say) is never written through. The
   package is then added to the node's store and served.

If a chunk cannot be had from any peer or origin, the fetch fails with the missing chunks listed. What was
verified stays on disk for the next attempt.

## Bad peers and penalties

The penalty book (`seeding/peers.rs`) is kept per peer key. The key is the one the
peer's pinned TLS certificate is bound to (`fedcert.rs`).

| Event | Effect |
|---|---|
| Chunk with the wrong hash or length | dropped for the rest of this fetch; score × 0.25; 1 strike; logged as a warning; the chunk goes to another source |
| Timeout, transport error, malformed reply | score × 0.9; 0.25 strike; dropped for this fetch after 3 such failures |
| "Not held", or refused by its contribution policy | another source; no penalty |
| Busy: its rate limit, or the federation port's limit on calls without a session (two in flight per source address) | asked again after a short random back-off, up to 8 times, then another source; no penalty |
| Good chunk | score rises 5% of the way back to 1.0 |
| 3 strikes within 24 hours | blocked for 1 hour, doubling with each later block, up to 24 hours; weight 0 while blocked |

A new peer starts at score 1.0. Peers are drawn with probability proportional to their score, so
a penalized peer is asked less often. On a node, a bad chunk also records a `mismatch` in the
node's compute reputation (`verify.Reputation`; the front tells the node with bridge op
`front_seed_bad`). That lowers the peer's trust for routing, but
a single bad chunk does not ban it.

Telemetry: the node's `telemetry` op (and the front's `status`) has a `seeding` section with the book's counters
(`bad_chunks`, `fails`, `blocks`, `good_chunks`), the number of blocked peers, and the last 16
penalty events (the first 16 hex characters of the peer key, event, reason).

## Serving

A node serves only chunks of packages it holds and has verified: the ones it fetched, and ones
added from disk with `seed_add` after every chunk was checked. Each chunk is hashed again as it is
read. A chunk that no longer matches is never sent. The package is dropped from the store, and the
peer is told the node does not hold it.

Two ops are open to any peer, on the federation port without a session (like the public pool's
`pex_peers` and `dht_*`):

| Op | Request | Reply |
|---|---|---|
| `seed_have` | `{"manifests": ["blake3:…", …]}` (at most 256) | `{"have": [the ones held]}` |
| `seed_chunk` | `{"manifest": "blake3:…", "chunk": i}` | `{"data": "<base64 of chunk i>"}` |

Errors: `not held`, `not serving: <reason>`, `rate limited` (per source address, 16 requests a
second with a burst of 32), `bad request` for bad input. Serving can
also be capped in bytes per second over all peers (`--seed-max-mbps`).

While seeding and the policy allow it, a public node advertises `seed:<manifest hash>` in the DHT
for each package it holds. `seed_fetch` without a peer list asks the DHT for those providers.

### Contribution policy

Every seed request asks the policy first (`seeding/policy.rs`). The rules come from the
app spec's serving rules (`--seeding off` turns contribution off):

- the device is idle: no user input for 5 minutes;
- plugged in, or on battery at 15% or more; below 15% it stops and resumes only at 20%;
- not on a metered or cellular connection (a tethered phone counts as cellular);
- within thermal limits: at "serious" (2 on the 0 nominal, 1 fair, 2 serious, 3 critical scale) it
  stops, and it resumes after the state drops below that and 60 seconds have passed.

The policy reads device state from a probe. The node's default probe reads battery and AC status
(Linux sysfs, macOS `pmset -g batt`, Windows `GetSystemPowerStatus`), and the default route's link
type from sysfs. A value it cannot read does
not block serving: a desktop has no battery, and a headless server has no user input. The
desktop and mobile apps supply real idle, battery, metered and thermal values, and own the
settings screen (app packages 3, 6 and 7).

## Seeding receipts

After a chunk from a peer passes its hash check, the receiver signs a receipt with its node
identity key (`seeding/receipts.rs`). The envelope is the work receipt's (`native/dataplane/src/receipts.rs`): `{"body": {...}, "sig":
"<hex>"}`, an Ed25519 signature over a context string and the canonical JSON of the body. The
context is `brahma-seed-receipt-v1|`, not the work receipt's, so neither kind passes as the other.

```json
{"body": {"v": 1, "kind": "seed", "issuer": "<receiver key>", "server": "<serving peer key>",
          "manifest": "blake3:<64 hex>", "package": "olmoe-1b-7b/experts/L3.E5",
          "chunk": 2, "bytes": 1048576, "chunk_hash": "<64 hex>", "t": 1795392000123},
 "sig": "<128 hex>"}
```

- Only chunks a peer served earn a receipt. Origin chunks and chunks reused from disk earn none.
- A node never issues a receipt to itself.
- Receipts are appended to `<node dir>/receipts/seeding.jsonl` (0600), one line per receipt:
  `{"seq": n, "prev": "<sha256 of the previous line>", "receipt": {...}}`. `prev` chains the
  lines, so an edited, reordered or removed line inside the log is caught. Cutting lines off
  the end is not caught by the log alone.

Internal API for the credits package: `ReceiptLog::page(after, limit)`, `::totals()` (chunks and
bytes per server key, verified receipts only) and `::verify()` (every signature, sequence and
link). On a node, the same data comes from the `seed_receipts` op, which only the owner can call
(LAN port).

## Node options and ops

| Option | Default | Meaning |
|---|---|---|
| `--seeding auto\|on\|off` | auto | auto: on with `--public`. Needs federation (`--identity-home`, `--federation-port`) |
| `--seed-origin URL` | none | an https origin base URL (repeatable), tried before the manifest's |
| `--seed-release-key KEY` | none | another trusted manifest signer (repeatable) |
| `--seed-max-mbps N` | 0 | upload cap in MB/s over all peers (0: none) |

The owner calls these ops on the LAN port; the front answers them itself (on the federation port
they are refused):

- `seed_fetch {"manifest": "<jws>", "peers": ["KEY@host:port", …]}` fetches into
  `<node dir>/seeding/packages/<package>`. Without `peers` it asks the DHT for providers.
- `seed_add {"manifest": "<jws>", "root": "<dir>"}` serves a package already on disk, after
  checking every chunk.
- `seed_status` and `seed_receipts {"after", "limit"}` or `{"totals": true}`.

Files: `<node dir>/seeding/seeds/` holds the packages served, one manifest and root path each.
`<node dir>/seeding/peers.json` is the penalty book.

## Not built here

- The credits ledger, caps and anti-farming rules (EP4).
- A settings screen and platform probes for idle, metered and thermal state (app packages).
- Serving chunks of a package that is only partly fetched. A node serves a package once every
  chunk is in.
- A binary chunk RPC. Chunks travel base64 in Control replies, which adds a third to the bytes on
  the wire.
- Browser-tab contributors.
