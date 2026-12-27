# SPDX-License-Identifier: AGPL-3.0-only
"""The node's membership, as its front keeps it (brahma-expertd: native/dataplane/src/discovery.rs,
lanmesh.rs, federation.rs, publicnet.rs, relay.rs and membership.rs). The Rust node runtime, phases
2a and 2b.

LAN discovery (signed multicast beacons, SWIM suspicion, the peer table, the leader's versioned view),
the automatic LAN mesh (signed hellos, the Ed25519 + X25519 handshake, ChaCha20-Poly1305 sealed lines,
join requests), federation (signed peer records, the pinned-TLS hello handshake, sessions), the public
pool (seeds, peer exchange, the DHT, its caps) and the NAT relays run in brahma-expertd. Nothing here
decides membership:

* `Membership` (node.discovery) is what the node tells the front and the copy the front sends back.
  The node pushes its own record, its unicast beacon peers, the LAN mesh settings and the federation
  settings (`FederationFront.settings`) over the control channel (op `membership`, expertd.py). The
  front tells the node over the bridge (Control `front_membership`, which only the front can send)
  whenever the view, the peer table, the refused peers or the federation state change; `apply` takes
  it, and calls `on_view` (ShardNode._on_view: ring, routing, pages) when the view did.
* `FederationFront` (node.federation) is the node's side of federation: the settings it pushes (the
  allowlist from config.json, trusted and public-marked keys, its record fields), the admission policy
  the front asks for each verified peer (Control `front_admit`, ShardNode._admit_peer: probation, the
  capacity bound, coordinator claims; the front decides the public pool and Mybrahma certificates
  first, mybrahma/mod.rs), and the pins and sessions the front reports, which the node's PeerPool
  dials federated peers with. Who a federated caller is comes from the
  front too: a bridged call on the federation port carries its live session's key
  (`brahma-session-key`, which the front strips from what callers send).
* `LanFront` (node.lanmesh) is the dashboard's handle on the LAN mesh: its status and the owner's
  approvals, over the control channel. Whether a peer key is one of the Mybrahma account's devices, the
  device list after a link, and saving a LAN join's mesh key are the front's own (mybrahma/mod.rs). It asks
  the node, over the bridge, to make or use a pairing token when an approval links a new device to the
  account (`front_link_token`, `front_pair`).
* The peer-list rules (`lan_peer`, `edit_peers`) stay here: `brahma lan peer add|remove` and the
  Settings form check what the owner typed before any node runs.
"""
from __future__ import annotations

import asyncio
import copy
import ipaddress
import logging
import math
import os
import re
import socket
import ssl
import time

from . import config, multimodel, version
from .rpc import LISTENER_HEADER, SESSION_KEY_HEADER

MAX_CAPACITY = 1000.0        # the ring builds round(128 * capacity) slots per node: bound what a peer may claim
MAX_EXPERTS_CLAIM = 1 << 20
ZONE = re.compile(r"[A-Za-z0-9._:/-]{1,64}")
XPREC = ("fp32", "fp16", "bf16", "q8_0", "int8", "q6_k", "q5_k", "mxfp4", "q4_k")     # expert kernel precisions a node may advertise, most exact first
log = logging.getLogger("brahma.membership")

MAX_PEERS = 64                         # addresses a node sends its hello to by unicast
NAME_LEN = 64
PAIR_PORT = 47105                      # TCP: the LAN mesh handshake (lanmesh.rs)
HELLO_PORT = 47104                     # UDP: LAN mesh hellos


def clean_member(m) -> dict | None:
    """A member record from a view (a leader's, or one a peer's beacon carried), made safe to keep:
    the ring, routing and every page read these fields. Board an int, tier a known one, zone and
    host short plain strings, xprec a known precision or None, capacity finite in (0, MAX_CAPACITY],
    max_experts an int in [0, MAX_EXPERTS_CLAIM] (dropped when it is not an int), hw a device profile of two
    numbers {ram_gb, disk_gb} (dropped otherwise).
    None for a record without a usable capacity (it can't be placed on the ring)."""
    if not isinstance(m, dict):
        return None
    m = dict(m)
    try:
        cap = float(m.get("capacity"))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(cap) or cap <= 0:
        return None
    m["capacity"] = min(cap, MAX_CAPACITY)
    b = m.get("board")
    m["board"] = b if isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 1 << 16 else config.INTERNET_BOARD
    if m.get("tier") not in config.TIERS:
        m["tier"] = "mid"
    for k in ("zone", "host"):
        v = m.get(k)
        if v is not None and not (isinstance(v, str) and (ZONE.fullmatch(v) if k == "zone" else 0 < len(v) <= 255
                                                          and "<" not in v and ">" not in v)):
            m[k] = None
    if "xprec" in m and not (isinstance(m["xprec"], str) and m["xprec"] in XPREC):   # a list would not even hash
        m["xprec"] = None
    gw = m.get("gw")
    if "gw" in m and not (type(gw) is int and 0 <= gw < 1 << 31):   # the gateway's node id (gateway.rs)
        del m["gw"]
    if "max_experts" in m:          # room for experts: placement, replicas and prompt readers read it
        mx = m["max_experts"]
        if type(mx) is int:
            m["max_experts"] = min(max(0, mx), MAX_EXPERTS_CLAIM)
        else:                       # a bool, float, string or None is not a count
            del m["max_experts"]
    m["model_id"] = multimodel.clean_model_id(m.get("model_id"))
    hw = m.pop("hw", None)          # the device profile model fit reads (models_api.mesh_fit); discovery.rs clean_hw
    if isinstance(hw, dict) and all(type(hw.get(k)) in (int, float) and math.isfinite(hw[k]) and 0 <= hw[k] <= 1e6
                                    for k in ("ram_gb", "disk_gb")):
        m["hw"] = {"ram_gb": float(hw["ram_gb"]), "disk_gb": float(hw["disk_gb"])}
    return m


def zone_of(m: dict) -> int | str:
    """A member's placement zone: LAN members by board, federated peers by the zone in their record
    (the front's placement reads the same: placement.rs Member::zone)."""
    return m.get("zone") or int(m["board"])


def lan_address(ip) -> bool:
    """A LAN address: private, loopback or link-local, the only kind a hello may name."""
    return ip.is_private or ip.is_loopback or ip.is_link_local


def lan_peer(text: str) -> str | None:
    """A peer address for unicast hellos, normalized: an IPv4 LAN address, optionally ":PORT". None for
    anything else, names included: no DNS on the hello path."""
    host, _, port = str(text or "").strip().partition(":")
    try:
        ip = ipaddress.IPv4Address(host)
        n = int(port) if port else None
    except ValueError:
        return None
    if not lan_address(ip) or ip.is_unspecified or (n is not None and not 0 < n < 65536):
        return None
    return f"{ip}:{n}" if n else str(ip)


class PeerError(ValueError):
    """A peer list change that was refused; the message says why, in plain words."""


def edit_peers(peers, op: str, value: str) -> tuple[list[str], str]:
    """`brahma lan peer add|remove IP` and the Settings page's form, one rule for both: the new list
    and what happened. LAN IPv4 addresses only, no port, no names; at most MAX_PEERS."""
    peers = list(peers or [])
    if op not in ("add", "remove"):
        raise PeerError("add or remove a machine by its IP address")
    value = str(value or "").strip()
    if not value:
        raise PeerError("Give the other machine's IP address on this network.")
    ip = lan_peer(value)
    if ip is None or ":" in ip:
        raise PeerError(f"{value[:64]} is not a LAN address. Use the other machine's IPv4 address on this network: "
                        "a private (192.168.x.x, 10.x.x.x, 172.16-31.x.x), loopback or link-local one.")
    if op == "add":
        if ip in peers:
            return peers, f"{ip} is already on the list."
        if len(peers) >= MAX_PEERS:
            raise PeerError(f"The list is full ({MAX_PEERS} addresses). Remove one first.")
        return peers + [ip], f"Added {ip}."
    if ip not in peers:
        raise PeerError(f"{ip} is not on the list.")
    return [p for p in peers if p != ip], f"Removed {ip}."


def default_name() -> str:
    s = "".join(c for c in (os.environ.get("BRAHMA_NODE_NAME") or socket.gethostname()) if c.isprintable())
    return s.strip()[:NAME_LEN] or "a Brahma node"


def _ipv4(host: str) -> str:
    """An interface address as the front takes it (an IPv4 literal): a name is resolved here."""
    try:
        return str(ipaddress.IPv4Address(host))
    except ValueError:
        return socket.gethostbyname(host)


class Membership:
    """node.discovery: the node's record and settings for the front, and the front's view, peer table,
    refused peers and federation state for the node."""

    def __init__(self, info: dict, *, group: str, port: int, interface: str, interval_s: float = 0.5,
                 miss_limit: int = 3, suspect_s: float | None = None, unicast_peers=(), insecure: bool = False,
                 on_view=None):
        self.info = {**version.describe(), **info}
        self.node_id = int(info["node_id"])
        self.settings = {"group": group, "port": int(port), "interface": interface, "interval_s": float(interval_s),
                         "miss_limit": int(miss_limit), "suspect_s": suspect_s, "insecure": bool(insecure)}
        self.unicast_peers = list(dict.fromkeys(p for p in unicast_peers if p))
        self.on_view = on_view
        self.peers: dict[int, dict] = {self.node_id: dict(self.info)}   # the front's table once it tells us
        self.view: dict = {"epoch": 0, "leader": self.node_id, "members": {}}
        self.refused: dict[int, dict] = {}
        self.stats: dict = {}
        self.leader_id = self.node_id
        self.suspects: list[int] = []
        self.lan: dict | None = None             # the LAN mesh settings when it is on (ShardNode._lan_settings)
        self.federation = None                   # FederationFront when federation is on
        self.kick = None                         # () -> None: push to the front now (expertd.py)

    # -- what the node tells the front ----------------------------------------------------------
    def _changed(self) -> None:
        if self.kick is not None:
            self.kick()

    def update_info(self, **kv) -> None:
        self.info.update(kv)
        self.peers[self.node_id] = dict(self.info)
        self._changed()

    def set_unicast_peers(self, peers) -> None:
        """Replace the unicast beacon addresses on a running node (brahma lan peer add|remove)."""
        self.unicast_peers = list(dict.fromkeys(p for p in peers if p))
        self._changed()

    def request(self) -> dict:
        """The control op `membership`: everything the front needs, sent whole (it compares)."""
        cfg = {**self.settings, "interface": _ipv4(self.settings["interface"])}
        fed = self.federation.settings() if self.federation is not None else None
        # a copy: the caller keeps it to compare with the next one, and update_info edits self.info in place
        return copy.deepcopy({"op": "membership", "config": cfg, "info": self.info, "unicast": self.unicast_peers,
                              "lan": self.lan, **({"federation": fed} if fed else {})})

    # -- what the front tells the node ----------------------------------------------------------
    def apply(self, snap: dict) -> None:
        """The front's view, peer table and refused peers (Control front_membership). The federation
        state in it is FederationFront.apply's (ShardNode._front_op)."""
        self.peers = {int(k): v for k, v in (snap.get("peers") or {}).items()}
        self.refused = {int(r["node_id"]): r for r in snap.get("refused") or () if isinstance(r, dict)}
        self.leader_id = int(snap.get("leader", self.node_id))
        self.suspects = sorted(int(n) for n in snap.get("suspects") or ())
        self.stats = {k: snap.get(k) for k in ("rejected", "replays", "view_fetches", "view_fetch_failures")}
        view = snap.get("view")
        if isinstance(view, dict) and isinstance(view.get("members"), dict) and view != self.view:
            self.view = view
            if self.on_view is not None:
                self.on_view(view)

    @property
    def is_leader(self) -> bool:
        return self.leader_id == self.node_id


class FederationFront:
    """node.federation: federation runs in the front (federation.rs); this is what the node pushes to it
    and keeps of what it reports. `settings()` is pushed with op `membership`; `apply()` takes the
    `federation` part of each `front_membership` snapshot."""

    def __init__(self, node, ident, *, key_path: str, ttl_s: float | None = None):
        self.node, self.ident, self.key = node, ident, ident.key
        self.key_path = key_path
        self.ttl_s = ttl_s
        self.seeding: dict | None = None           # seeding settings (seeding/mod.rs); None keeps it off
        self.public: dict | None = None            # the public pool's settings (ShardNode._public_settings)
        self.relay: dict | None = None             # relay settings: the relay run here and the relays used
        self.rejected = 0
        self.refusals: list[dict] = []
        self.admitted: set[int] = set()
        self._mutual: set[str] = set()
        self._pinned: dict[str, bytes] = {}        # address -> certificate DER the front pinned

    def settings(self) -> dict:
        n = self.node
        cfg = n._config()
        return {"identity": self.key_path, "allowlist": dict(cfg.get("peers") or {}),
                "peer_ids": dict(cfg.get("peer_ids") or {}), "trusted": sorted(n.trust.keys()),
                "public_peers": sorted(cfg.get("public_peers") or ()),
                "record": {**version.describe(), **n._describe()},
                **({"ttl_s": self.ttl_s} if self.ttl_s else {}),
                **({"public": {**self.public, "items": n._public_items()}} if self.public is not None else {}),
                **({"relay": self.relay} if self.relay else {}),
                **({"seeding": self.seeding} if self.seeding else {})}

    def trusted(self, key: str | None) -> bool:
        return key is not None and key in self.node.trust.keys()

    def mutual(self, key: str) -> bool:
        """Sessions both ways with that peer, as the front last said."""
        return key in self._mutual

    @staticmethod
    def session_key(md: dict) -> str | None:
        """The key of a federation caller's live session (the front stamps it on bridged calls)."""
        if md.get(LISTENER_HEADER) != "federation":
            return None
        return md.get(SESSION_KEY_HEADER) or None

    async def apply(self, fed: dict, pool) -> None:
        """Pins and sessions into the node's PeerPool, the peers reached both ways, the admitted ids
        (node.federated keeps those only), refusals and counters."""
        if not isinstance(fed, dict):
            return
        seen = set()
        mutual = set()
        for p in fed.get("peers") or ():
            try:
                address, key, der = str(p["address"]), str(p["key"]), bytes.fromhex(p["cert"])
            except (KeyError, TypeError, ValueError):
                continue
            seen.add(address)
            if self._pinned.get(address) != der or address not in pool.pins:
                try:
                    await pool.pin(address, key, ssl.DER_cert_to_PEM_cert(der).encode())
                except ValueError as e:
                    log.warning("federation: %s: %s", address, e)
                    continue
                self._pinned[address] = der
            if p.get("session"):
                pool.sessions[address] = str(p["session"])
            else:
                pool.sessions.pop(address, None)
            if p.get("mutual"):
                mutual.add(key)
        for address in [a for a in self._pinned if a not in seen]:
            del self._pinned[address]
            await pool.unpin(address)
        self._mutual = mutual
        admitted = {int(n) for n in fed.get("admitted") or ()}
        gone, self.admitted = self.admitted - admitted, admitted
        self.rejected = int(fed.get("rejected") or 0)
        self.refusals = [r for r in fed.get("refusals") or () if isinstance(r, dict)]
        now = time.time()
        # dropped by the front (revoked, lapsed), or lapsed here: an entry the node admitted a moment
        # ago may not be in a snapshot sent before it
        for nid in [n for n, f in self.node.federated.items()
                    if n in gone or float(f.get("expires") or 0) <= now]:
            del self.node.federated[nid]


class LanFront:
    """node.lanmesh: the automatic LAN mesh in the front, for the dashboard (its HTTP threads) and
    `brahma lan`."""

    def __init__(self, node):
        self.node = node

    def _call(self, msg: dict, timeout: float = 5.0) -> dict:
        server = getattr(self.node, "expertd", None)
        loop = getattr(server, "loop", None)
        if server is None or server.control is None or loop is None:
            raise ConnectionError("the node's front is not running")
        fut = asyncio.run_coroutine_threadsafe(server.control.request(msg, timeout=timeout), loop)
        return fut.result(timeout + 1.0)

    def status(self) -> dict:
        st = self._call({"op": "lan_status"})
        st.pop("ok", None)
        return st

    def decide(self, request_id: str, ok: bool) -> tuple[bool, bool]:
        """-> (the request was waiting and is decided now, the other node had approved already)."""
        r = self._call({"op": "lan_decide", "id": str(request_id), "ok": bool(ok)})
        return bool(r.get("decided")), bool(r.get("approved_there"))

    def search(self) -> None:
        """Say hello now, so the devices being looked for see this one too."""
        self._call({"op": "lan_search"})

    def link(self, key: str) -> str | None:
        """Ask a found device to link: a request opens on both, and links nothing until both owners approve.
        -> why it could not be asked, or None."""
        return self._call({"op": "lan_link", "key": str(key)}).get("why")

    def hide(self, hidden: bool) -> None:
        self._call({"op": "lan_hide", "hidden": bool(hidden)})
        self.node.discovery.lan["hidden"] = bool(hidden)         # what a restarted front starts with

    @property
    def peers(self) -> list[str]:
        return list(self.node.discovery.unicast_peers)
