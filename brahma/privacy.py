# SPDX-License-Identifier: AGPL-3.0-only
"""Privacy modes and placement constraints (federation.md, "Privacy model", mitigations 1-3).

The node's chats run in its front (brahma-expertd), which applies the per-request rules below to
every row it routes (native/dataplane/src/chat/privacy.rs) from what this module tells it: the
trusted set, each untrusted host's operator, and the node's settings (hfengine.mesh_state).

Hidden vectors are not plaintext, but they can leak what a prompt said. Four rules limit
who sees them:

* **Trusted set.** This node, the LAN members whose beacons it hears (they share the mesh
  key, so they are the owner's machines), and the allowlisted peers the owner marked trusted
  (`brahma peer add ... --trusted`, `brahma peer trust KEY`). An allowlisted peer is not
  trusted unless marked, a member this node learned of only through another site's view
  is not trusted either, and a member in the public pool (its record says `public`, or this
  node treats it as public) is never trusted, even when its key is marked.
* **First and last layers.** Placement keeps the experts of the first and last N layers
  (default 1 at each end) on trusted nodes, through assignment, rebalancing, migration and
  sprouting; under `--vertex-compute shards` their attention and neuron-group vertices too.
* **Per-request mode.** "private": no untrusted node computes anything for the request; an
  expert with no trusted copy runs on the token node from the model files instead. "mesh":
  untrusted peers may compute middle layers, but each untrusted operator (grouped by key and
  by /24, /48 for IPv6) gets at most `max_share` of the request's routed rows per token step,
  and among copies of an expert the least-exposed operator is chosen. Rows over the cap run
  on trusted nodes or on the token node.
* **Prompt passes.** A prompt pass (prefill: the prompt's whole text at once, or the part the
  prefix cache does not hold) goes to trusted nodes only, in every mode. "mesh" lets untrusted
  peers compute middle layers of decode steps; it never shows them the prompt's vectors. Prompt
  rows with no trusted copy run on the token node, as in private mode. Vertex owners (`--vertex-
  compute shards`) compute a session's prompt and keep its K/V, so an untrusted node never owns one.

What this does not do: it cannot tell whether a trusted peer is honest, it does not hide
which experts a token chose from the hosts that run them, the share cap covers routed
experts only (vertex owners are fixed for a session), and nothing here encrypts vectors
from the machine that computes on them (enclaves are P4).

On a mesh where every member is trusted (one owner's LAN) every check is skipped, so the
private default costs nothing there.
"""
from __future__ import annotations

import ipaddress
import re
import threading
import time
from collections import OrderedDict
from typing import Callable

PRIVATE, MESH = "private", "mesh"
MODES = (PRIVATE, MESH)
DEFAULT_MODE = PRIVATE
MAX_OPERATOR_SHARE = 0.5         # mesh mode: an untrusted operator sees at most this share of a step's rows
EDGE_LAYERS = 1                  # first and last layers kept on trusted nodes
OWN = "own"                      # the operator label of every trusted node
_LAYER = re.compile(r"(?:^|[:/])L(\d+)[./]")


def mode_of(value, default: str = DEFAULT_MODE) -> str:
    """A request's privacy mode; ValueError for anything else, so a typo never means "mesh"."""
    if value in (None, ""):
        return default
    v = str(value).strip().lower()
    if v not in MODES:
        raise ValueError(f"privacy_mode must be one of {', '.join(MODES)}, not {value!r}")
    return v


def layer_of(entity: str) -> int | None:
    """Layer of an expert id ("L3.E7") or vertex entity ("m:L3/attn/kv0"); None if it has none."""
    m = _LAYER.search(entity)
    return int(m.group(1)) if m else None


def edge_layers(n_layers: int, n: int = EDGE_LAYERS) -> frozenset[int]:
    n = max(0, min(int(n), n_layers))
    return frozenset(range(n)) | frozenset(range(n_layers - n, n_layers)) if n else frozenset()


def operator_of(member: dict) -> str:
    """Who runs an untrusted member: its /24 (IPv4) or /48 (IPv6) network, so many keys on one
    network count as one operator; a hostname falls back to the key."""
    host = str(member.get("host") or "")
    try:
        ip = ipaddress.ip_address(host)
        net = ipaddress.ip_network(f"{host}/{24 if ip.version == 4 else 48}", strict=False)
        return f"net:{net}"
    except ValueError:
        key = member.get("key")
        return f"key:{key[:16]}" if key else f"host:{host}"


def _addr(m: dict) -> tuple:
    return (str(m.get("host")), str(m.get("port")))


def first_hand(node, nid: int, m: dict) -> bool:
    """Whether this node verified the identity behind view entry `m` itself, at `m`'s address.

    A membership view can be relayed by another site's leader, so its entries are claims. A keyed
    entry counts only while this node's own federation handshake with that node id holds a live
    lease for the same key at the same address; a keyless entry only when this node hears that
    node's mesh-key-signed LAN beacons from the same address (or federation is off, so the only
    view source is this LAN's own signed beacons)."""
    if m.get("key"):
        f = getattr(node, "federated", {}).get(nid)
        return bool(f) and f.get("key") == m["key"] and float(f.get("expires") or 0) > time.time() \
            and _addr(f) == _addr(m)
    if not getattr(node, "federation", None):
        return True                               # LAN only: views come from mesh-key-signed beacons
    p = node.discovery.peers.get(nid)
    return p is not None and "expires" not in p and _addr(p) == _addr(m)


class Trust:
    """Which members of this node's view may see its hidden vectors. Cached for a second and
    per membership view, so routing pays one set lookup."""

    TTL_S = 1.0

    def __init__(self, node):
        self.node = node
        self._at, self._key, self._len, self._untrusted = 0.0, None, -1, frozenset()
        self._keys_at, self._keys = 0.0, frozenset()

    def keys(self) -> frozenset[str]:
        """Keys the owner marked trusted (config.json "trusted"), re-read at most once a second."""
        now = time.monotonic()
        if now - self._keys_at > self.TTL_S:
            self._keys_at = now
            home = getattr(self.node.cfg, "identity_home", None)
            cfg = self.node._config() if home else {}
            allowed = cfg.get("peers") or {}
            self._keys = frozenset(k for k in cfg.get("trusted") or () if k in allowed)
        return self._keys

    def _member_trusted(self, nid: int, m: dict, keys: frozenset[str]) -> bool:
        if nid == self.node.node_id:
            return True
        if m.get("public") or (getattr(self.node, "federated", None) or {}).get(nid, {}).get("public"):
            return False                          # the public pool never gets private work, marked or not
        if m.get("key") and m["key"] not in keys:
            return False
        return first_hand(self.node, nid, m)      # never on a relayed view entry's word alone

    def untrusted(self) -> frozenset[int]:
        members = self.node.members                 # replaced, never mutated, on each view: identity is the version
        now = time.monotonic()
        if members is not self._key or len(members) != self._len or now - self._at > self.TTL_S:
            keys = self.keys()
            self._untrusted = frozenset(n for n, m in members.items() if not self._member_trusted(n, m, keys))
            self._key, self._len, self._at = members, len(members), now
        return self._untrusted

    def untrusted_in(self, members: dict) -> frozenset[int]:
        """The untrusted ids of any members dict (placement plans over hypothetical views too)."""
        if members is self.node.members:
            return self.untrusted()
        keys = self.keys()
        return frozenset(n for n, m in members.items() if not self._member_trusted(n, m, keys))

    def trusted(self, nid: int) -> bool:
        """A node outside this node's view (a stale route) is not trusted either."""
        return nid not in self.untrusted() and (nid == self.node.node_id or nid in self.node.members)

    def all_trusted(self) -> bool:
        return not self.untrusted()

    def operator(self, nid: int) -> str:
        if self.trusted(nid):
            return OWN
        return operator_of(self.node.members.get(nid, {}))


class FallbackExperts:
    """Experts the token node computes itself in private mode when no trusted node hosts them:
    loaded from the model files on first use, kept in a small LRU apart from the hosted cache.
    `limit` (an int, or a callable re-read on every load) bounds it; the node passes the room its
    RAM budget leaves beside the hosted set, so 0 means nothing is kept."""

    LIMIT = 32

    def __init__(self, load: Callable[[str], object], limit: int | Callable[[], int] = LIMIT):
        self.load, self._limit = load, limit
        self.cache: OrderedDict[str, object] = OrderedDict()
        self.lock = threading.Lock()
        self.loads = 0

    @property
    def limit(self) -> int:
        return max(0, int(self._limit() if callable(self._limit) else self._limit))

    def get(self, eid: str):
        with self.lock:
            k = self.cache.get(eid)
            if k is not None:
                self.cache.move_to_end(eid)
                return k
        k = self.load(eid)
        limit = self.limit
        with self.lock:
            self.loads += 1
            if limit:
                self.cache[eid] = k
            while len(self.cache) > limit:
                self.cache.popitem(last=False)
        return k
