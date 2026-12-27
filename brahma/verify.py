# SPDX-License-Identifier: AGPL-3.0-only
"""Work verification, reputation and model integrity (docs/federation.md, "Verifying work").

What is built here, and where it runs:

  spot checks     The token node keeps a random sample of the expert calls a peer answered and,
                  after the token is out, recomputes them from the same decoded input and compares
                  (relative L2 against our FP32 output sent through the same wire encoding, within
                  the tolerance for the kernel precision the peer reports and that encoding, see
                  TOLERANCE). Sampling is one draw from the OS CSPRNG per answered call to a peer
                  whose rate is above zero; the recompute runs in a background worker, never on the
                  token path.
  redundancy      A share (`redundancy`) of sampled calls is re-sent to a second copy run by an
                  independent operator (another key and another /24 or /48, `independent`) instead
                  of being recomputed here, and every sampled call is when this node cannot
                  recompute it. If the two disagree, a referee (a local recompute when possible,
                  else a third copy) decides and the outlier is penalised.
  canaries        A canary is a sampled real input with small fresh noise added (so it is not a
                  replay), whose output we compute ourselves, sent to a public peer in the normal
                  one-batch format. It is sent from the background worker, so a careful peer can tell
                  it from token traffic by timing; spot checks on real traffic cover that gap.
  reputation      Per peer key, persisted in SQLite: rises slowly with verified work and uptime,
                  falls sharply on mismatches, failed canaries, timeouts and failed capacity
                  challenges. Routing multiplies its weights by it (RoutingClient.trust_of); a
                  banned or integrity-refused peer gets no traffic. New keys start on probation
                  (low score, more checks) until they have `probation_checks` verified calls and were first
                  seen `probation_s` ago.
  capacity        A timed benchmark job (one expert, `challenge_rows` rows) sent to a public peer;
  challenges      its wall time minus the measured round trip is compared with what our own
                  timing and the peer's claimed capacity predict. Outputs are checked too.
  integrity       `release.json`: a signed list of per-expert digests (sha256 over the FP16
                  tensors, computed from the expert file's raw bytes: weights.digest_bytes) and the
                  sha256 of dense.safetensors. A node refuses to load an expert whose digest differs,
                  and checks a pulled expert's bytes before parsing them; peers whose record carries
                  another release digest, or who report a different digest for an expert, are
                  refused by routing.

Defaults: own-mesh (LAN) rate 0, so a single-owner LAN mesh does no extra work and routing is
unchanged; federated peers are "public" (2%, 25% on probation; a quarter of checks go to an
independent second copy when one exists). Random draws (which calls are checked, which copy
referees) come from secrets.SystemRandom, and probe and canary inputs from their own fresh CSPRNG
seeds, so a peer that sees many draws learns nothing about the next one.

Limits (stated, not hidden): a spot check proves one sampled call, not every call; a peer that
cheats rarely is caught at a rate set by the sample rate. The serving-side digest check protects
an honest operator from corrupt or substituted files; a dishonest operator can patch the check
out, which is what spot checks and canaries are for. Expert digests reported by a peer are self
reports. Capacity challenges measure one expert's math and the link, not sustained throughput.
"""
from __future__ import annotations

import asyncio
import glob
import hashlib
import json
import logging
import math
import os
import random
import secrets
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Awaitable, Callable

import torch

from . import identity, quant
from . import weights as W
from .generated import cluster_mesh_pb2 as pb
from .identity import canonical

log = logging.getLogger("brahma.verify")

K_UNKNOWN, K_FP32, K_FP16, K_BF16, K_INT8 = (pb.KERNEL_UNKNOWN, pb.KERNEL_FP32, pb.KERNEL_FP16,
                                             pb.KERNEL_BF16, pb.KERNEL_INT8)
# ggml block formats: kernel -> the precision name the reference recomputes the expert at
GGML_KERNELS = {pb.KERNEL_Q8_0: "q8_0", pb.KERNEL_Q6_K: "q6_k", pb.KERNEL_Q5_K: "q5_k", pb.KERNEL_Q4_K: "q4_k",
                pb.KERNEL_MXFP4: "mxfp4"}
KERNEL_NAMES = {K_UNKNOWN: "?", K_FP32: "FP32", K_FP16: "FP16", K_BF16: "BF16", K_INT8: "INT8",
                **{k: n.upper() for k, n in GGML_KERNELS.items()}}
_KERNEL_OF = {torch.float32: K_FP32, torch.float16: K_FP16, torch.bfloat16: K_BF16, torch.int8: K_INT8,
              **{n: k for k, n in GGML_KERNELS.items()}}


def kernel_of(dtype) -> int:
    """The ExpertResult.kernel value for an expert kernel dtype (unknown for anything else)."""
    return _KERNEL_OF.get(dtype, K_UNKNOWN)


# Relative L2 error allowed between a peer's output and our FP32 output sent through the same
# wire encoding, by the kernel precision the peer reports (ExpertResult.kernel) and the encoding.
# Measured 2026-11-15 on this repo's kernels (Apple M4 Max, torch 2.15): 60 Granite-1B and 20
# Qwen1.5-MoE experts x rows 1/4/32 x input scale 0.1/1/4 x with and without a 30x outlier channel
# (1,440 checks per cell). Honest max / 2%-relative-noise-added min:
#                 wire FP32           FP16                INT8                INT4 (and INT4H)
#   FP32 kernel   0 / 1.87e-2         0 / 1.86e-2         0 / 2.03e-2         0 / 5.8e-2
#   FP16 kernel   9.2e-4 / 1.88e-2    6.7e-4 / 1.87e-2    4.7e-3 / 2.02e-2    4.5e-2 / 5.7e-2
#   BF16 kernel   6.4e-3 / 1.94e-2    6.6e-3 / 1.93e-2    1.07e-2 / 2.09e-2   7.7e-2 / 5.7e-2
#   INT8 kernel   1.34e-2 / 2.03e-2   1.34e-2 / 2.01e-2   1.64e-2 / 2.22e-2   1.03e-1 / 5.2e-2
# FP32 here is exact on one machine; across machines FP32 differs by ~1e-6, which can flip a
# rounding step of the wire, so the FP32 row takes the FP16 kernel's numbers as its floor. Each
# bound sits between honest max and the 2% noise floor, except under INT4, where a 2% tamper is
# inside honest noise for every kernel (INT4 is only sent under the opt-in `int4` wire policy).
# An answer without a kernel (a paired device's) is held to the widest row (INT8): a peer could claim
# INT8 anyway, so this gives a cheat nothing, and an honest one is not penalised for running BF16
# or INT8. The bound a careful cheat can stay under is therefore the INT8 row:
# about 1.7% relative noise on the FP16 wire internet peers get (it was 5% under INT4).
# FP8 wire, measured 2026-11-22 the same way on 20 Granite-1B experts (360 checks per kernel), honest
# max / 2% noise min: FP32 0 / 2.9e-2, FP16 2.0e-3 / 3.1e-2, BF16 2.0e-3 / 3.0e-2, INT8 3.0e-2 / 3.3e-2.
# Prefill compression never sends FP8 to a federated peer (quant.prefill_encoding).
TOLERANCES = {
    K_FP32: {quant.FP32: 2e-3, quant.FP16: 2e-3, quant.INT8: 8e-3, quant.INT4: 0.06, quant.INT4H: 0.06,
             quant.FP8: 8e-3},
    K_FP16: {quant.FP32: 5e-3, quant.FP16: 5e-3, quant.INT8: 8e-3, quant.INT4: 0.06, quant.INT4H: 0.06,
             quant.FP8: 8e-3},
    K_BF16: {quant.FP32: 1.0e-2, quant.FP16: 1.0e-2, quant.INT8: 1.4e-2, quant.INT4: 0.09, quant.INT4H: 0.09,
             quant.FP8: 1.4e-2},
    K_INT8: {quant.FP32: 1.7e-2, quant.FP16: 1.7e-2, quant.INT8: 1.9e-2, quant.INT4: 0.11, quant.INT4H: 0.11,
             quant.FP8: 3.2e-2},
}
TOLERANCES[K_UNKNOWN] = TOLERANCES[K_INT8]
# A ggml answer is checked against our own run at the same format (quantization from the FP16 file
# is deterministic), so only summation order and the down input's Q8_K/Q8_0 rounding differ between
# machines: the BF16 row covers that. Against FP32 they would be 1.5% (Q8_0) to 12% (Q4_K) off on
# random weights, wider than any tamper worth catching.
for _k in GGML_KERNELS:
    TOLERANCES[_k] = TOLERANCES[K_BF16]
# By wire alone, for callers that do not know the kernel (the widest honest bound).
TOLERANCE = dict(TOLERANCES[K_UNKNOWN])


def tolerance(encoding: int, kernel: int = K_UNKNOWN) -> float:
    row = TOLERANCES.get(kernel, TOLERANCES[K_UNKNOWN])
    return row.get(encoding, row[quant.INT4])


def compare(expected: torch.Tensor, got: torch.Tensor, encoding: int) -> float:
    """Relative L2 error of `got` against `expected` sent through `encoding`; inf if unusable.
    INT4 has two honest encoders that the same decoder reads (this release's, with a scale search,
    and v1's absmax/7, which paired devices use); they differ by ~14% on a row, so
    the answer is compared with both and the closer counts. Neither lets a peer hide anything the
    other would show."""
    if tuple(got.shape) != tuple(expected.shape) or not bool(torch.isfinite(got).all()):
        return math.inf
    ref, got = expected.float(), got.float()
    if encoding == quant.FP32:
        return float((got - ref).norm() / (ref.norm() + 1e-6))
    shape = tuple(ref.shape)
    refs = [quant.decode(quant.encode(ref, encoding), encoding, shape)]
    if encoding == quant.INT4:
        refs.append(quant.decode(quant.encode(ref, encoding, int4_v1=True), encoding, shape))
    return min(float((got - r).norm() / (r.norm() + 1e-6)) for r in refs)


def agrees(expected: torch.Tensor, got: torch.Tensor, encoding: int, kernel: int = K_UNKNOWN,
           ref_kernel: int = K_FP32) -> bool:
    """`got` (computed by `kernel`) is within tolerance of `expected` (computed by `ref_kernel`).
    Two peers' answers are compared with the sum of their bounds against FP32 (triangle inequality)."""
    tol = tolerance(encoding, kernel)
    if ref_kernel != K_FP32:
        tol += tolerance(encoding, ref_kernel)
    return compare(expected, got, encoding) <= tol


def answer_error(expected: torch.Tensor, got, sent_encoding: int) -> float:
    """compare() for a peer's pb.Tensor answer. The answer must come back in the encoding we sent:
    a peer may not pick a coarser encoding to widen its own tolerance."""
    if got.encoding != sent_encoding:
        return math.inf
    return compare(expected, quant.from_proto(got), sent_encoding)


# -- policy and reputation -------------------------------------------------------------

@dataclass
class Policy:
    own_rate: float = 0.0            # share of calls checked when the owner's own (LAN) mesh served them
    public_rate: float = 0.02        # ... when a federated / public peer served them
    probation_rate: float = 0.25     # ... while that peer is on probation (a new key is checked hard)
    probation_checks: int = 50       # verified calls before a peer leaves probation
    probation_s: float = 86400.0     # ... and the key must have been seen this long (Sybil farming costs time)
    probation_weight: float = 0.1    # a public member's placement capacity is scaled by this on probation (P2)
    redundancy: float = 0.25         # share of checks sent to an independent second copy instead of recomputed here
    canary_rate: float = 0.01        # canaries per answered call from a public peer
    challenge_s: float = 600.0       # capacity challenge interval per public peer (0 = never)
    challenge_rows: int = 32
    challenge_slack: float = 4.0     # allowed factor over the time the claimed capacity predicts
    challenge_floor_ms: float = 25.0 # plus this much jitter
    reputation_routing: bool = True  # routing weights use reputation for public peers
    queue: int = 64                  # sampled checks waiting; more are dropped (and counted)


START, BAN_BELOW, UPTIME_CAP = 0.2, 0.02, 0.5
INTEGRITY_BAN_S = 86400.0   # a well-formed wrong expert digest bans a key for this long (then it re-earns trust)
EVENTS = ("ok", "mismatch", "canary_fail", "timeout", "capacity_fail", "integrity_fail", "uptime")


class Reputation:
    """Per-key score in [0, 1], persisted. Fresh keys start at START (probation).

    This is the node's one reputation: the verifier feeds it (spot checks, redundancy, canaries,
    capacity challenges, release digests, uptime), routing reads score() (trust_of), and P2
    admission of public members reads tier() / traffic_weight() (ShardNode._probation)."""

    def __init__(self, path: str = ":memory:", probation_checks: int = 50, probation_s: float = 0.0,
                 probation_weight: float = 0.1):
        self.probation_checks, self.probation_s, self.probation_weight = probation_checks, probation_s, probation_weight
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS reputation (key TEXT PRIMARY KEY, score REAL, "
                        "verified INTEGER, mismatches INTEGER, canary_fails INTEGER, timeouts INTEGER, "
                        "capacity_fails INTEGER, integrity_fails INTEGER, first_seen REAL, last_seen REAL, "
                        "integrity_at REAL DEFAULT 0)")
        self.rows: dict[str, dict] = {}
        cols = ("score", "verified", "mismatches", "canary_fails", "timeouts", "capacity_fails",
                "integrity_fails", "first_seen", "last_seen", "integrity_at")
        self.cols = cols
        for r in self.db.execute("SELECT key, " + ", ".join(cols) + " FROM reputation"):
            self.rows[r[0]] = dict(zip(cols, r[1:]))

    def get(self, key: str) -> dict:
        r = self.rows.get(key)
        if r is None:
            now = time.time()
            r = {"score": START, "verified": 0, "mismatches": 0, "canary_fails": 0, "timeouts": 0,
                 "capacity_fails": 0, "integrity_fails": 0, "first_seen": now, "last_seen": now,
                 "integrity_at": 0.0}
        return r

    def score(self, key: str) -> float:
        r = self.rows.get(key)
        return START if r is None else r["score"]

    def banned(self, key: str) -> bool:
        r = self.rows.get(key)
        return r is not None and (r["score"] < BAN_BELOW or
                                  time.time() - (r.get("integrity_at") or 0.0) < INTEGRITY_BAN_S)

    def probation(self, key: str) -> bool:
        """Until `probation_checks` calls verified and the key was first seen `probation_s` ago."""
        r = self.rows.get(key)
        return (r is None or r["verified"] < self.probation_checks
                or time.time() - (r.get("first_seen") or 0.0) < self.probation_s)

    def tier(self, key: str) -> str:
        """"barred" (banned: no traffic, refused admission), "probation" or "trusted"."""
        return "barred" if self.banned(key) else "probation" if self.probation(key) else "trusted"

    def traffic_weight(self, key: str) -> float:
        """Share of its claimed capacity a public member is placed with (P2 probation)."""
        return {"barred": 0.0, "probation": self.probation_weight, "trusted": 1.0}[self.tier(key)]

    def record(self, key: str, event: str) -> float:
        if event not in EVENTS:
            raise ValueError(event)
        with self._lock:
            r = dict(self.get(key))
            s = r["score"]
            if event == "ok":
                s += 0.02 * (1 - s)
                r["verified"] += 1
            elif event == "uptime":
                if s < UPTIME_CAP:                  # uptime alone never buys full trust
                    s = min(UPTIME_CAP, s + 0.002 * (1 - s))
            elif event in ("mismatch", "canary_fail"):
                s *= 0.25
                r["mismatches" if event == "mismatch" else "canary_fails"] += 1
            elif event == "timeout":
                s *= 0.9
                r["timeouts"] += 1
            elif event == "capacity_fail":
                s *= 0.5
                r["capacity_fails"] += 1
            elif event == "integrity_fail":
                s = 0.0
                r["integrity_fails"] += 1
                r["integrity_at"] = time.time()
            r["score"], r["last_seen"] = s, time.time()
            self.rows[key] = r
            self.db.execute(f"INSERT OR REPLACE INTO reputation (key, {', '.join(self.cols)}) "
                            f"VALUES ({', '.join('?' * (len(self.cols) + 1))})",
                            [key] + [r.get(c) or 0 for c in self.cols])
            return s

    def snapshot(self) -> dict:
        return {k: {**v, "score": round(v["score"], 4), "probation": self.probation(k), "banned": self.banned(k)}
                for k, v in self.rows.items()}

    def close(self) -> None:
        self.db.close()


# -- the verifier ----------------------------------------------------------------------

Dispatch = Callable[[int, str, object, int], Awaitable[object]]   # (host, eid, pb.Tensor, layer) -> pb.Tensor


class PeerBusy(RuntimeError):
    """A peer answered, but not with work: OVERLOADED backpressure or NOT_HOSTED after a move."""


def is_timeout(e: BaseException) -> bool:
    """Deadline passed with no reply: asyncio's timeout, or a gRPC DEADLINE_EXCEEDED."""
    if isinstance(e, (asyncio.TimeoutError, TimeoutError)):
        return True
    code = getattr(e, "code", None)
    try:
        return callable(code) and getattr(code(), "name", "") == "DEADLINE_EXCEEDED"
    except Exception:
        return False


def well_formed_digest(d) -> bool:
    return (isinstance(d, str) and len(d) == 71 and d.startswith("sha256:")
            and all(c in "0123456789abcdef" for c in d[7:]))


def voucher_key(leader_key: str, nid: int) -> str:
    """Reputation key of a far-site LAN member, reached through (and vouched for by) its site's leader."""
    return f"{leader_key}#node:{nid}"


def voucher_of(key: str) -> str | None:
    head, sep, _ = key.partition("#node:")
    return head if sep else None


class Verifier:
    """Samples answered expert calls on the hot path (one random draw) and checks them later.

    Callbacks keep it independent of the node:
      key_of(host)      -> (reputation key, is_public)
      reference(eid, x) -> our own output, or None when we cannot compute it (runs in a thread)
      dispatch(...)     -> the peer's pb.Tensor output for one expert call, or raises
      copies(eid)       -> live hosts of an expert (for redundancy)
      may_see(host)     -> whether a host may see any hidden-state row of this node (privacy.Trust):
                           redundancy sends a sampled row only to such copies, so a check never
                           widens who saw a vector (private mode, edge layers, the share cap)
      experts_on(host)  -> experts we route to that host (for canaries and challenges)
      public_hosts()    -> public peers currently in the membership
      capacity_of, rtt_of, my_capacity, encoding_for(host)
      digest_of(host, eid) -> the digest a peer reports for an expert (async), when a release is known
      on_verified(host, eid, rows) -> a served call passed a check (receipts count its rows as verified)
    """

    def __init__(self, policy: Policy, reputation: Reputation, *, key_of: Callable[[int], tuple[str, bool]],
                 reference: Callable[[str, torch.Tensor], torch.Tensor | None] | None = None,
                 dispatch: Dispatch | None = None, copies: Callable[[str], list[int]] | None = None,
                 experts_on: Callable[[int], list[str]] | None = None,
                 public_hosts: Callable[[], list[int]] | None = None,
                 capacity_of: Callable[[int], float] | None = None, my_capacity: float = 1.0,
                 rtt_of: Callable[[int], float | None] | None = None,
                 encoding_for: Callable[[int], int] | None = None,
                 digest_of: Callable[[int, str], Awaitable[str | None]] | None = None,
                 release: "Release | None" = None, self_id: int = -1, hidden: int = 64,
                 seed: int | None = None, on_verified: Callable[[int, str, int], None] | None = None,
                 may_see: Callable[[int], bool] | None = None,
                 independent: Callable[[int, int], bool] | None = None):
        self.policy, self.rep = policy, reputation
        self.may_see = may_see
        self.independent = independent
        self.on_verified = on_verified
        reputation.probation_checks = policy.probation_checks
        reputation.probation_s, reputation.probation_weight = policy.probation_s, policy.probation_weight
        self.key_of, self.reference, self.dispatch = key_of, reference, dispatch
        self.copies, self.experts_on, self.public_hosts = copies, experts_on, public_hosts
        self.capacity_of, self.my_capacity, self.rtt_of = capacity_of, my_capacity, rtt_of
        self.encoding_for, self.digest_of, self.release = encoding_for, digest_of, release
        self.self_id, self.hidden = self_id, hidden
        # Draws a peer must not predict. `seed` is for tests only: a seeded Mersenne Twister can be
        # recovered from its outputs, so a node never passes one.
        self.rng = random.Random(seed) if seed is not None else secrets.SystemRandom()
        self._seeds = random.Random(seed ^ 0x5EED) if seed is not None else None
        self.queue: deque = deque()
        self.refused: dict[str, str] = {}         # key -> reason (release / digest mismatch)
        # called after anything that can move trust(): the node pushes it to its router at once,
        # so a refused host gets no further calls
        self.on_trust: Callable[[], None] | None = None
        self.last_challenge: dict[str, float] = {}
        self.stats = {"sampled": 0, "checked": 0, "ok": 0, "mismatch": 0, "redundant": 0, "canaries": 0,
                      "canary_fail": 0, "challenges": 0, "capacity_fail": 0, "timeouts": 0, "dropped": 0,
                      "skipped": 0, "local_fallback": 0}
        self.errors: deque = deque(maxlen=200)    # (kind, encoding name, relative error) of recent checks
        self._wake: asyncio.Event | None = None
        self.on = policy.own_rate > 0              # the hot path's only test; refresh() keeps it current

    def _fresh_seed(self) -> int:
        """A seed for one probe or canary input, independent of the sampling draws."""
        return self._seeds.getrandbits(63) if self._seeds is not None else secrets.randbits(63)

    # -- hot path -------------------------------------------------------------------
    def refresh(self, has_public: bool) -> None:
        """Called on membership change: sampling is on only if some served call could be sampled."""
        p = self.policy
        self.on = p.own_rate > 0 or (has_public and (p.public_rate > 0 or p.probation_rate > 0
                                                     or p.canary_rate > 0))

    def rate(self, host: int) -> tuple[float, str, bool]:
        key, public = self.key_of(host)
        if not public:
            return self.policy.own_rate, key, False
        return (self.policy.probation_rate if self.rep.probation(key) else self.policy.public_rate), key, True

    def offer(self, host: int, eid: str, sent, got, layer: int, kernel: int = K_UNKNOWN,
              r: float | None = None) -> None:
        """One answered call (wire input `sent`, wire output `got`, both pb.Tensor; `kernel` the
        precision the host says computed it, ExpertResult.kernel). Cheap: a draw, or `r` when the item
        was drawn before it was sent."""
        if host == self.self_id:
            return
        rate, key, public = self.rate(host)
        if r is None:
            r = self.rng.random()
        if r < rate:
            self._enqueue(("spot", host, key, eid, sent, got, layer, kernel))
        elif public and r < rate + self.policy.canary_rate:
            self._enqueue(("canary", host, key, eid, sent, None, layer, K_UNKNOWN))

    def checked(self, host: int, eid: str, ok: bool, rows: int = 1) -> None:
        """A spot check the front ran on a call `host` answered for one of its chats (the token
        loop's checks run there now: chat/verify.rs): its verdict moves the host's reputation as
        a check run here would, and a match's rows count as verified work."""
        if host == self.self_id:
            return
        key, _ = self.key_of(host)
        self.stats["checked"] += 1
        self._record(key, "ok" if ok else "mismatch")
        if ok and self.on_verified is not None:
            try:
                self.on_verified(host, eid, int(rows))
            except Exception as e:                  # accounting never breaks checking
                log.debug("on_verified: %s", e)

    def _enqueue(self, job) -> None:
        if len(self.queue) >= self.policy.queue:
            self.stats["dropped"] += 1
            return
        self.stats["sampled"] += 1
        self.queue.append(job)
        if self._wake is not None:
            self._wake.set()

    def trust(self, host: int) -> float:
        """Routing weight factor: 1 for the own mesh, the reputation score for public peers,
        0 for banned or integrity-refused peers."""
        key, public = self.key_of(host)
        if not public:
            return 1.0
        voucher = voucher_of(key)
        if key in self.refused or self.rep.banned(key) or (voucher and (voucher in self.refused
                                                                       or self.rep.banned(voucher))):
            return 0.0
        if not self.policy.reputation_routing:
            return 1.0
        return min(self.rep.score(key), self.rep.score(voucher)) if voucher else self.rep.score(key)

    def check_release(self, host: int, release_digest: str | None) -> None:
        """Refuse a public peer that serves another release of our model (or none, when we have one);
        lift that refusal once it advertises ours (re-handshake, or a leader's next view)."""
        if self.release is None:
            return
        key, public = self.key_of(host)
        if not public:
            return
        if release_digest != self.release.digest:
            self.refused[key] = f"release {release_digest or 'none'} != {self.release.digest[:16]}"
        elif self.refused.get(key, "").startswith("release "):
            del self.refused[key]
        self._trust_moved()

    def _trust_moved(self) -> None:
        if self.on_trust is not None:
            self.on_trust()

    # -- background -----------------------------------------------------------------
    async def run(self, tick_s: float = 60.0) -> None:
        self._wake = asyncio.Event()
        last_tick = 0.0
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=tick_s)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            await self.drain()
            if time.monotonic() - last_tick >= tick_s:
                last_tick = time.monotonic()
                await self.tick()

    async def drain(self) -> None:
        while self.queue:
            job = self.queue.popleft()
            try:
                await self._run_job(job)
            except Exception as e:                  # never let a check take the node down
                log.debug("verify job %s failed: %s", job[0], e)

    async def tick(self) -> None:
        """Uptime credit, and capacity challenges when due, for public peers in the membership."""
        now = time.time()
        for host in (self.public_hosts() if self.public_hosts else []):
            key, public = self.key_of(host)
            if not public:
                continue
            self.rep.record(key, "uptime")
            self._trust_moved()
            if self.policy.challenge_s > 0 and now - self.last_challenge.get(key, 0.0) >= self.policy.challenge_s:
                self.last_challenge[key] = now
                try:
                    await self.challenge(host)
                except Exception as e:
                    log.debug("challenge %s failed: %s", host, e)

    async def _local(self, eid: str, x: torch.Tensor, kernel: int = K_FP32) -> torch.Tensor | None:
        """Our own output for `eid`: FP32, or at the host's ggml format when `kernel` is one."""
        if self.reference is None:
            return None
        if kernel in GGML_KERNELS:
            return await asyncio.to_thread(self.reference, eid, x, GGML_KERNELS[kernel])
        return await asyncio.to_thread(self.reference, eid, x)

    def _record(self, key: str, event: str) -> None:
        stat = "timeouts" if event == "timeout" else event
        if stat in self.stats:
            self.stats[stat] += 1
        self.rep.record(key, event)
        voucher = voucher_of(key)               # a leader answers for the far-site members it vouches for
        if voucher and event in ("mismatch", "canary_fail", "integrity_fail"):
            self.rep.record(voucher, event)
        self._trust_moved()

    async def _ask(self, host: int, eid: str, sent, layer: int):
        """(output, kernel, outcome): outcome "ok", "timeout" (deadline passed, no reply) or "skip"
        (backpressure, a stale route, or an error on our side: no fault of the peer's). `dispatch`
        may return the pb.Tensor alone or (pb.Tensor, kernel)."""
        try:
            out = await self.dispatch(host, eid, sent, layer)
        except Exception as e:
            return None, K_UNKNOWN, ("timeout" if is_timeout(e) else "skip")
        if isinstance(out, tuple):
            return out[0], int(out[1] or K_UNKNOWN), "ok"
        return out, K_UNKNOWN, "ok"

    def _no_answer(self, key: str, outcome: str) -> None:
        if outcome == "timeout":
            self._record(key, "timeout")
        else:
            self.stats["skipped"] += 1

    async def _run_job(self, job) -> None:
        kind, host, key, eid, sent, got, layer = job[:7]
        kernel = job[7] if len(job) > 7 else K_UNKNOWN
        if kind == "canary":
            await self.canary(host, key, eid, sent, layer)
            return
        self.stats["checked"] += 1
        x, y, enc = quant.from_proto(sent), quant.from_proto(got), sent.encoding
        if got.encoding != enc:
            self._record(key, "mismatch")
            return
        # Only copies that may see this node's rows (the sampled call may have been private-mode
        # or on an edge layer, and a batch can coalesce rows of several requests), and only copies
        # run by another operator: two keys of one operator, or on one /24, could agree on a lie.
        others = [h for h in (self.copies(eid) if self.copies else [])
                  if h != host and h != self.self_id and (self.may_see is None or self.may_see(h))
                  and (self.independent is None or self.independent(host, h))]
        local_ok = self.reference is not None
        if others and self.dispatch and (not local_ok or self.rng.random() < self.policy.redundancy):
            await self._redundant(host, key, eid, sent, y, enc, layer, others, kernel)
            return
        ref = await self._local(eid, x, kernel)
        if ref is None:
            self.stats["skipped"] += 1
            return
        err = compare(ref, y, enc)
        self.errors.append(("spot", f"{KERNEL_NAMES.get(kernel, '?')}/{quant.NAMES.get(enc, enc)}", err))
        ok = err <= tolerance(enc, kernel)
        self._record(key, "ok" if ok else "mismatch")
        if ok:
            self._verified(host, eid, y)

    def _verified(self, host: int, eid: str, y) -> None:
        """The served call (host's output `y`) checked out: its rows count as verified work."""
        if self.on_verified is not None:
            try:
                self.on_verified(host, eid, int(y.shape[0]) if y.dim() > 1 else 1)
            except Exception as e:                  # accounting never breaks checking
                log.debug("on_verified: %s", e)

    async def _redundant(self, host, key, eid, sent, y, enc, layer, others, kernel=K_UNKNOWN) -> None:
        """Same work to a second copy; on disagreement a referee (local, else a third copy) decides."""
        self.stats["redundant"] += 1
        alt = self.rng.choice(others)
        alt_key, _ = self.key_of(alt)
        g2, k2, outcome = await self._ask(alt, eid, sent, layer)
        if g2 is None:
            self._no_answer(alt_key, outcome)
            return
        if g2.encoding != enc:
            self._record(alt_key, "mismatch")
            return
        y2 = quant.from_proto(g2)
        if agrees(y2, y, enc, kernel, k2):
            self._record(key, "ok")
            self._record(alt_key, "ok")
            self._verified(host, eid, y)             # the served call; the second copy's run was ours
            return
        ref, rk = await self._local(eid, quant.from_proto(sent)), K_FP32
        local_ok = ref is not None                  # this node can run the expert itself
        if ref is None:
            third = [h for h in others if h != alt and (self.independent is None or self.independent(alt, h))]
            g3, rk, _ = (await self._ask(third[0], eid, sent, layer)) if third else (None, K_UNKNOWN, "skip")
            if g3 is None or g3.encoding != enc:
                self.stats["skipped"] += 1       # two copies disagree and nobody can referee
                return
            ref = quant.from_proto(g3)
        verdict = {}
        for k, out, kk in ((key, y, kernel), (alt_key, y2, k2)):
            if kk in GGML_KERNELS and local_ok:             # a ggml answer: our run at its format
                r = await self._local(eid, quant.from_proto(sent), kk)
                verdict[k] = r is not None and agrees(r, out, enc, kk, K_FP32)
            elif kk != rk and (kk in GGML_KERNELS or rk in GGML_KERNELS):
                self.stats["skipped"] += 1               # a third copy at another format can't referee
                continue
            else:
                verdict[k] = agrees(ref, out, enc, kk, rk)
            self._record(k, "ok" if verdict[k] else "mismatch")
        if verdict.get(key):
            self._verified(host, eid, y)

    async def canary(self, host: int, key: str, eid: str, seed_sent, layer: int) -> bool | None:
        """A sampled input plus fresh noise, our own output for it, sent like any batch."""
        if self.dispatch is None or self.reference is None:
            return None
        enc = self.encoding_for(host) if self.encoding_for else seed_sent.encoding
        x = quant.from_proto(seed_sent).float()
        x = x + 0.05 * x.std() * torch.randn(x.shape, generator=torch.Generator().manual_seed(self._fresh_seed()))
        probe = quant.to_proto(x, enc)
        expected = await self._local(eid, quant.from_proto(probe))
        if expected is None:
            return None
        self.stats["canaries"] += 1
        got, kernel, outcome = await self._ask(host, eid, probe, layer)
        if got is None:
            self._no_answer(key, outcome)
            return False if outcome == "timeout" else None
        if kernel in GGML_KERNELS:
            expected = await self._local(eid, quant.from_proto(probe), kernel)
        err = answer_error(expected, got, enc)
        self.errors.append(("canary", f"{KERNEL_NAMES.get(kernel, '?')}/{quant.NAMES.get(enc, enc)}", err))
        ok = err <= tolerance(enc, kernel)
        self._record(key, "ok" if ok else "canary_fail")
        return ok

    async def challenge(self, host: int, eid: str | None = None) -> dict | None:
        """Timed benchmark job: is the peer about as fast as the capacity it claims? Outputs checked too."""
        key, _ = self.key_of(host)
        eids = [eid] if eid else (self.experts_on(host) if self.experts_on else [])
        if not eids or self.dispatch is None or self.reference is None:
            return None
        eid = self.rng.choice(sorted(eids))
        if self.release is not None and self.digest_of is not None:
            claimed = await self.digest_of(host, eid)
            want = self.release.experts.get(eid)
            # Only a well-formed digest that differs is an integrity failure. No reply (timeout, the
            # expert moved off the peer, a stale route) skips this part; the timed job below still runs.
            if want and well_formed_digest(claimed):
                if claimed != want:
                    self.refused[key] = f"{eid} digest {claimed} != release"
                    self._record(key, "integrity_fail")
                    return {"integrity": False}
                if self.refused.get(key, "").startswith(f"{eid} digest "):
                    del self.refused[key]
                    self._trust_moved()
            elif want:
                self.stats["skipped"] += 1
        enc = self.encoding_for(host) if self.encoding_for else quant.FP16
        g = torch.Generator().manual_seed(self._fresh_seed())
        probe = quant.to_proto(torch.randn(self.policy.challenge_rows, self.hidden, generator=g), enc)
        x = quant.from_proto(probe)
        expected = await self._local(eid, x)            # warm (weights loaded), then time it
        t0 = time.perf_counter()
        await self._local(eid, x)
        local_ms = (time.perf_counter() - t0) * 1e3
        self.stats["challenges"] += 1
        t0 = time.perf_counter()
        got, kernel, outcome = await self._ask(host, eid, probe, int(eid[1:].split(".")[0]) if eid.startswith("L") else 0)
        wall_ms = (time.perf_counter() - t0) * 1e3
        if got is None:
            self._no_answer(key, outcome)
            return {outcome: True}
        if kernel in GGML_KERNELS:
            expected = await self._local(eid, x, kernel)
        rtt = (self.rtt_of(host) if self.rtt_of else None) or 0.0
        claimed_cap = max(1e-3, self.capacity_of(host) if self.capacity_of else 1.0)
        predicted = local_ms * self.my_capacity / claimed_cap
        observed = max(0.0, wall_ms - rtt)
        fast_enough = observed <= self.policy.challenge_slack * predicted + self.policy.challenge_floor_ms
        correct = answer_error(expected, got, enc) <= tolerance(enc, kernel)
        self._record(key, "ok" if correct else "mismatch")
        if not fast_enough:
            self._record(key, "capacity_fail")
        return {"expert": eid, "local_ms": round(local_ms, 2), "wall_ms": round(wall_ms, 2), "rtt_ms": rtt,
                "predicted_ms": round(predicted, 2), "fast_enough": fast_enough, "correct": correct}

    def snapshot(self) -> dict:
        p = self.policy
        errs: dict[str, list[float]] = {}
        for kind, enc, e in self.errors:
            errs.setdefault(f"{kind}:{enc}", []).append(e)
        return {"on": self.on, "policy": {"own_rate": p.own_rate, "public_rate": p.public_rate,
                                         "probation_rate": p.probation_rate, "redundancy": p.redundancy,
                                         "canary_rate": p.canary_rate, "challenge_s": p.challenge_s},
                "stats": dict(self.stats), "queued": len(self.queue), "refused": dict(self.refused),
                "max_error": {k: round(max(v), 5) for k, v in errs.items() if math.isfinite(max(v))},
                "release": ({"digest": self.release.digest, "signer": self.release.signer,
                             "trusted_signer": self.release.trusted} if self.release else None),
                "reputation": self.rep.snapshot()}


# -- model integrity: signed release manifests ---------------------------------------

RELEASE_FILE = "release.json"
RELEASE_CONTEXT = b"brahma-release-v1|"
ALGO = "sha256-fp16-tensors-v1"


class IntegrityError(ValueError):
    pass


def expert_digest(w) -> str:
    """sha256 over sorted tensor names, shapes and FP16 bytes: the same for a file, a move or a cache copy.
    `w` is weights, or a canonical expert file's raw bytes (hashed as they are, nothing built)."""
    if not isinstance(w, dict) and not hasattr(w, "raw"):          # bytes, a read buffer or an mmap
        return W.digest_bytes(w)
    w = w.raw() if hasattr(w, "raw") else w
    if W.is_relu2(w) or W.stored_format(w):                         # versions 2 to 5 hash tensors as stored
        return W.digest_bytes(W.expert_bytes(w))
    h = hashlib.sha256()
    for k in sorted(w):
        t = w[k].detach().to(torch.float16).contiguous()
        h.update(k.encode() + b"|" + "x".join(map(str, t.shape)).encode() + b"|")
        h.update(t.numpy().tobytes())
    return "sha256:" + h.hexdigest()


def file_digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _covered(model_dir: str) -> list[str]:
    """The files besides the experts that a release must list: the dense weights (and qwen4_exp's n-gram
    table, vision tower and multi-token prediction head, when there are), and what decides how text or images
    become ids and back (arch.json, the tokenizer files): a swapped tokenizer or architecture changes every
    answer as surely as swapped weights. The engine checks every listed file before it loads the model
    (hfengine), so the 102 GB table is hashed once per load."""
    names = [W.DENSE_FILE, "ngram.safetensors", "vision.safetensors", "mtp.safetensors",
             "preprocessor_config.json", "arch.json"] + sorted(
        os.path.relpath(p, model_dir).replace(os.sep, "/")       # the same keys on every platform
        for p in glob.glob(os.path.join(model_dir, "tokenizer", "**", "*"), recursive=True))
    return [n for n in names if os.path.isfile(os.path.join(model_dir, n))]


def sign_release(model_dir: str, ident: identity.Identity, name: str | None = None) -> dict:
    """Digest every expert file, dense.safetensors, arch.json and the tokenizer files, sign the list
    with `ident`, write release.json."""
    W.require_current(model_dir)
    experts = {}
    for path in sorted(glob.glob(os.path.join(model_dir, "experts", "*" + W.EXPERT_EXT))):
        eid = os.path.basename(path)[:-len(W.EXPERT_EXT)]
        experts[eid] = W.digest_bytes(W.read_bytes(path))
    # kernel files the model ships (brahma quantize): a node uses one only when it is listed here
    kernel_files = {os.path.basename(p): file_digest(p)
                    for p in sorted(glob.glob(os.path.join(model_dir, "experts", "*" + W.KERNEL_EXT)))}
    names = _covered(model_dir)
    if os.path.isfile(os.path.join(model_dir, "generation_config.json")):
        names.append("generation_config.json")
    files = {n: file_digest(os.path.join(model_dir, n)) for n in names}
    if not name:
        try:
            with open(os.path.join(model_dir, "arch.json")) as f:
                name = json.load(f).get("name")
        except (OSError, ValueError):
            name = None
    body = {"model": name or os.path.basename(os.path.abspath(model_dir)), "algo": ALGO, "experts": experts,
            "files": files, "signer": ident.key, "created": round(time.time(), 3)}
    if kernel_files:
        body["kernels"] = kernel_files
    rel = {"body": body, "sig": ident.sign(RELEASE_CONTEXT + canonical(body))}
    tmp = os.path.join(model_dir, RELEASE_FILE + ".tmp")
    with open(tmp, "w") as f:
        json.dump(rel, f)
    os.replace(tmp, os.path.join(model_dir, RELEASE_FILE))
    return rel


def sign_overlay(overlay_dir: str, ident: identity.Identity) -> dict:
    """Sign a variant overlay (overlay.py): the release format with no experts, the overlay's two
    files, and "base", the digest of the base model it applies to."""
    from .overlayfiles import OVERLAY_FILE, OVERLAY_JSON
    with open(os.path.join(overlay_dir, OVERLAY_JSON)) as f:
        meta = json.load(f)
    if not meta.get("base"):
        raise IntegrityError("the overlay names no base model (write it with --base)")
    files = {n: file_digest(os.path.join(overlay_dir, n)) for n in (OVERLAY_FILE, OVERLAY_JSON)}
    body = {"model": meta.get("name") or os.path.basename(os.path.abspath(overlay_dir)), "algo": ALGO,
            "experts": {}, "files": files, "base": meta["base"], "signer": ident.key,
            "created": round(time.time(), 3)}
    rel = {"body": body, "sig": ident.sign(RELEASE_CONTEXT + canonical(body))}
    tmp = os.path.join(overlay_dir, RELEASE_FILE + ".tmp")
    with open(tmp, "w") as f:
        json.dump(rel, f)
    os.replace(tmp, os.path.join(overlay_dir, RELEASE_FILE))
    return rel


class Release:
    def __init__(self, rel: dict, trusted_keys: set[str] | None = None):
        body = rel.get("body") if isinstance(rel, dict) else None
        if not isinstance(body, dict) or not isinstance(body.get("experts"), dict) or body.get("algo") != ALGO \
                or not isinstance(body.get("files") or {}, dict):
            raise IntegrityError("malformed release manifest")
        if not identity.verify(str(body.get("signer", "")), str(rel.get("sig", "")), RELEASE_CONTEXT + canonical(body)):
            raise IntegrityError("release signature does not verify")
        self.body, self.sig = body, rel["sig"]
        self.experts: dict[str, str] = body["experts"]
        # dense.pt is never read: an entry for it (a release signed before safetensors) vouches for nothing
        self.files: dict[str, str] = {n: d for n, d in (body.get("files") or {}).items() if n != W.LEGACY_DENSE}
        self.signer = body["signer"]
        self.kernels: dict[str, str] = body.get("kernels") or {}
        if not isinstance(self.kernels, dict):
            raise IntegrityError("malformed release manifest")
        # True / False against configured signer keys (config.json "release_keys"); None = none configured,
        # so the manifest proves consistency (corrupt or swapped files) but not who made the release.
        # Pinned signers are enforced: with keys configured, a manifest signed by any other key is
        # refused like a bad signature (the node then serves no experts).
        if trusted_keys and self.signer not in trusted_keys:
            raise IntegrityError(f"release signed by {self.signer[:16]}..., not a trusted release key")
        self.trusted = True if trusted_keys else None
        self.digest = "sha256:" + hashlib.sha256(canonical(body)).hexdigest()
        self.verified: dict[str, object] = {}     # eid -> identity of the verified copy (file stat)
        self.refused: dict[str, str] = {}

    def check_expert(self, eid: str, w, tag=None) -> None:
        """Raise IntegrityError unless `w` (weights, or an expert file's raw bytes) matches the release.
        With `tag` (the identity of the copy the weights came from, e.g. the hosted file's inode, size
        and mtime) a repeat check of the same copy is skipped; without one (weights from the wire or
        the model source) it always hashes."""
        if tag is not None and self.verified.get(eid) == tag:
            return
        try:
            got = expert_digest(w)
        except W.WeightsError as e:
            self.verified.pop(eid, None)
            self.refused[eid] = "malformed"
            raise IntegrityError(f"{eid}: not a valid expert file ({e})") from None
        self.check_digest(eid, got, tag)

    def check_digest(self, eid: str, got: str, tag=None) -> None:
        """Raise IntegrityError unless `got` (an expert_digest) is the release's digest for `eid`."""
        want = self.experts.get(eid)
        if want != got:
            self.verified.pop(eid, None)
            self.refused[eid] = got
            raise IntegrityError(f"{eid}: digest {got[:23]} is not the release's {str(want)[:23]}")
        if tag is not None:
            self.verified[eid] = tag

    def check_kernel(self, eid: str, buf, meta: dict) -> None:
        """Raise IntegrityError unless a shipped kernel file (raw bytes `buf`, metadata `meta`) is the
        one this release lists for it and was built from the release's expert file."""
        name = f"{eid}.{meta.get('dtype')}{W.KERNEL_EXT}"
        want = self.kernels.get(name)
        if want is None:
            raise IntegrityError(f"{name} is not in the release")
        if meta.get("src_digest") != self.experts.get(eid):
            raise IntegrityError(f"{name} was built from another expert file")
        if "sha256:" + hashlib.sha256(memoryview(buf)).hexdigest() != want:
            raise IntegrityError(f"{name}: digest is not the release's")

    def forget(self, eid: str) -> None:
        self.verified.pop(eid, None)

    def check_file(self, model_dir: str, name: str) -> bool:
        want = self.files.get(name)
        # weights and the architecture are covered or refused: an unlisted one was added or swapped in
        return want is not None and file_digest(os.path.join(model_dir, name)) == want

    def unlisted(self, model_dir: str) -> list[str]:
        """Weights, and files that decide how text becomes ids and back, which this release does not list: added
        after it was signed. (generation_config.json is checked when listed: effort.py clamps it.)"""
        return sorted(n for n in _covered(model_dir) if n not in self.files)


def load_release(model_dir: str | None, trusted_keys: set[str] | None = None) -> Release | None:
    """The model's release manifest, None when there is none. A manifest that does not verify
    raises: a tampered list must not silently turn the checks off."""
    if not model_dir:
        return None
    path = os.path.join(model_dir, RELEASE_FILE)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return Release(json.load(f), trusted_keys)


def release_facts(model_dir: str, m: str) -> list[tuple[str, str, str]]:
    """Graph facts for a signed release: bm:checksum per expert, the release digest and signature."""
    try:
        rel = load_release(model_dir)
    except (IntegrityError, OSError, ValueError):
        return []
    if rel is None:
        return []
    from .model_graph import RDF_TYPE, lit
    model = f"{m}:model"
    R = f"{m}:release:{rel.digest[7:23]}"
    f = [(model, "bm:release", R), (R, RDF_TYPE, "bm:Release"), (R, "bm:digest", lit(rel.digest)),
         (R, "bm:signedBy", lit(rel.signer)), (R, "bm:signature", lit(rel.sig)), (R, "bm:algo", lit(ALGO))]
    f += [(f"{m}:{eid}", "bm:checksum", lit(d)) for eid, d in sorted(rel.experts.items())]
    f += [(R, "bm:fileChecksum", lit(f"{n}={d}")) for n, d in sorted(rel.files.items())]
    return f


def parse_policy(items: list[str]) -> dict:
    """`["public_rate=0.05", "own_rate=0.01,redundancy=0.2"]` -> Policy overrides, type-checked."""
    defaults = Policy()
    out: dict = {}
    for item in items:
        for part in filter(None, item.split(",")):
            k, _, v = part.partition("=")
            k = k.strip().replace("-", "_")
            if not hasattr(defaults, k):
                raise ValueError(f"unknown verification setting {k!r}")
            kind = type(getattr(defaults, k))
            val = v.strip().lower() in ("1", "true", "on", "yes") if kind is bool else kind(v)
            if k.endswith("rate") or k in ("redundancy", "probation_weight"):
                if not 0.0 <= val <= 1.0:
                    raise ValueError(f"{k} must be between 0 and 1")
            out[k] = val
    return out
