# SPDX-License-Identifier: AGPL-3.0-only
"""The network map behind /network: every node this mesh knows, where it is, and how it is linked.

Tiers, in Brahma's own terms:

* ``self``  this node (the coordinator whose dashboard serves the page)
* ``lan``   members heard through signed multicast beacons on this network
* ``wan``   members admitted through the federation handshake (allowlisted internet peers)
* ``www``   the public pool: members that declare themselves public, verified records in the
            public peer book that are not members, and the mothership(s) this node probes
* ``device``  phones, tablets and browsers attached to this node (brahma-expertd devices/hub.rs). Not nodes: they
            compute experts for this one. Another node's devices show as a count on that node.

Location. A node places itself from its operator's setting (``BRAHMA_GEO="lat,lon[,place]"``)
or, by default, from its system timezone, looked up offline in geo.json (IANA zone coordinates):
city-of-the-timezone precision, never an address. ``BRAHMA_GEO=off`` reports nothing. Nodes
put this coarse place in their telemetry so the coordinator can draw them; it is a display-only
claim, checked for shape and range here and never read by routing or placement. Members that
report nothing are drawn where they must be (a LAN member sits with this node) or not drawn
at all: the page counts them as "location unknown". Nothing is looked up online, and peer addresses are never sent
to a geolocation service.
"""
from __future__ import annotations

import ipaddress
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from ..nodename import title, titles

MAX_PLACE = 64
MAX_BOOK = 200                       # public-pool records drawn at most


@lru_cache(maxsize=1)
def geo_bytes() -> bytes:
    """GET /netmap/geo.json: the map the globe draws and the zone table (native/dataplane/src/pages/netmap)."""
    from .. import _native
    return _native.page_file("/netmap/geo.json")[1]


@lru_cache(maxsize=1)
def zones() -> dict:
    return json.loads(geo_bytes()).get("tz", {})


# Old names of zones, which systems and browsers still report (Windows' own table and ICU keep Asia/Calcutta).
# Only names of the same place: tzdata's links also join different places (Iceland to Africa/Abidjan).
RENAMED_ZONES = {
    "Africa/Asmera": "Africa/Asmara", "America/Buenos_Aires": "America/Argentina/Buenos_Aires",
    "America/Catamarca": "America/Argentina/Catamarca", "America/Coral_Harbour": "America/Atikokan",
    "America/Cordoba": "America/Argentina/Cordoba", "America/Fort_Wayne": "America/Indiana/Indianapolis",
    "America/Godthab": "America/Nuuk", "America/Indianapolis": "America/Indiana/Indianapolis",
    "America/Jujuy": "America/Argentina/Jujuy", "America/Louisville": "America/Kentucky/Louisville",
    "America/Mendoza": "America/Argentina/Mendoza", "Asia/Ashkhabad": "Asia/Ashgabat",
    "Asia/Calcutta": "Asia/Kolkata", "Asia/Dacca": "Asia/Dhaka", "Asia/Istanbul": "Europe/Istanbul",
    "Asia/Katmandu": "Asia/Kathmandu", "Asia/Macao": "Asia/Macau", "Asia/Rangoon": "Asia/Yangon",
    "Asia/Saigon": "Asia/Ho_Chi_Minh", "Asia/Thimbu": "Asia/Thimphu", "Asia/Ujung_Pandang": "Asia/Makassar",
    "Asia/Ulan_Bator": "Asia/Ulaanbaatar", "Atlantic/Faeroe": "Atlantic/Faroe", "Europe/Kiev": "Europe/Kyiv",
    "Europe/Nicosia": "Asia/Nicosia", "Pacific/Enderbury": "Pacific/Kanton", "Pacific/Ponape": "Pacific/Pohnpei",
    "Pacific/Truk": "Pacific/Chuuk",
}


def system_timezone() -> str | None:
    """This machine's timezone by its current IANA name."""
    tz = _system_timezone()
    return RENAMED_ZONES.get(tz, tz)


def _system_timezone() -> str | None:
    """From TZ, /etc/localtime, /etc/timezone or, on Windows, the registry."""
    tz = os.environ.get("TZ", "").lstrip(":")
    if tz and "/" in tz:
        return tz
    if sys.platform == "win32":
        from ..osplat import win_timezone
        return win_timezone()
    try:
        target = os.path.realpath("/etc/localtime")
        if "zoneinfo/" in target:
            return target.split("zoneinfo/", 1)[1]
    except OSError:
        pass
    try:
        name = Path("/etc/timezone").read_text().strip()
        return name or None
    except OSError:
        return None


def geo_off(setting: str | None = None) -> bool:
    """The operator turned location off (``BRAHMA_GEO=off``): no place and no timezone leaves this machine."""
    setting = os.environ.get("BRAHMA_GEO", "") if setting is None else setting
    return setting.strip().lower() in ("off", "none", "0", "no")


def shared_timezone() -> str | None:
    """The timezone this machine tells anyone else: None when location is off."""
    return None if geo_off() else system_timezone()


def _place_from_tz(tz: str) -> str:
    return tz.rsplit("/", 1)[-1].replace("_", " ")


def locate(setting: str | None = None, tz: str | None = None) -> dict | None:
    """This node's coarse place: {lat, lon, place, cc, country, tz, source} or None.

    ``setting`` defaults to $BRAHMA_GEO: "off", "lat,lon" or "lat,lon,place"; unset uses the timezone."""
    setting = (os.environ.get("BRAHMA_GEO", "") if setting is None else setting).strip()
    if geo_off(setting):
        return None
    if setting:
        parts = [p.strip() for p in setting.split(",", 2)]
        try:
            lat, lon = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            lat = lon = None
        g = clean_geo({"lat": lat, "lon": lon, "place": parts[2] if len(parts) > 2 else "configured",
                       "source": "configured"})
        if g:
            return g
    tz = tz or system_timezone()
    z = zones().get(tz or "")
    if not z:
        return None
    lat, lon, cc, country = z
    return {"lat": lat, "lon": lon, "place": _place_from_tz(tz), "cc": cc, "country": country, "tz": tz,
            "source": "timezone"}


def clean_geo(g) -> dict | None:
    """A peer's (or the operator's) location claim, reduced to bounded, well-formed fields."""
    if not isinstance(g, dict):
        return None
    try:
        lat, lon = float(g.get("lat")), float(g.get("lon"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    out = {"lat": round(lat, 3), "lon": round(lon, 3)}
    for k, n in (("place", MAX_PLACE), ("country", MAX_PLACE), ("cc", 2), ("tz", MAX_PLACE)):
        v = g.get(k)
        if isinstance(v, str) and v.strip():
            out[k] = "".join(ch for ch in v.strip()[:n] if ch.isprintable())
    src = g.get("source")
    out["source"] = src if src in ("configured", "timezone") else "reported"
    return out


def address_scope(host) -> str:
    """'private', 'global' or 'unknown' for an IP literal (hostnames are 'unknown')."""
    try:
        ip = ipaddress.ip_address(str(host).strip("[]"))
    except ValueError:
        return "unknown"
    return "global" if ip.is_global else "private"


def _num(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def hw_of(t: dict) -> dict | None:
    """The machine a node runs on (profiler.hardware(), sent in its telemetry): short strings only."""
    hw = t.get("hw")                                  # the coordinator's snapshot carries it as "hw"
    if hw is None and isinstance(t.get("profile"), dict):
        hw = t["profile"].get("hw")                   # a node's own telemetry, inside "profile"
    if not isinstance(hw, dict):
        return None
    out = {k: str(hw[k])[:80] for k in ("device", "cpu", "gpu", "os", "arch") if isinstance(hw.get(k), str) and hw[k]}
    return out or None


def build(node, snapshot: dict | None, pool: dict | None = None, lan_ms: dict | None = None) -> dict:
    """The map, from the node's membership, beacons, federation sessions, the public pool as the front
    lists it (`op_public_peers`, None with public mode off), network calibration, the coordinator's latest state snapshot and the LAN members' round trips
    (nearby.RoundTrips). Runs on the event loop."""
    snapshot, lan_ms = snapshot or {}, lan_ms or {}
    me = node.node_id
    tele = {n["node_id"]: n for n in snapshot.get("nodes", []) if isinstance(n, dict) and "node_id" in n}
    if me not in tele and hasattr(node, "telemetry"):      # the coordinator has not answered: this node knows itself
        own = node.telemetry()
        tele[me] = {**own, "hosted": len(own["hosted"])}
    own_geo = getattr(node, "geo", None)
    lan_beacons = {n for n, p in dict(node.discovery.peers).items() if "expires" not in p}
    live = node.routing.live_stats(64)
    net = {}
    try:
        from .._native import net_compact
        net = net_compact(getattr(node, "network", None))
    except Exception:
        pass

    nodes, links = [], []
    names = titles(node)
    for nid, m in sorted(dict(node.members).items()):
        t = tele.get(nid, {})
        if nid == me:
            tier = "self"
        elif m.get("public"):
            tier = "www"
        elif m.get("key") and nid not in lan_beacons:
            tier = "wan"
        else:
            tier = "lan"
        geo = own_geo if nid == me else clean_geo(t.get("geo"))
        where = (geo or {}).get("source")
        if geo is None and tier == "lan" and own_geo:
            geo, where = dict(own_geo, source="lan"), "lan"
        lv = live.get(str(nid)) or {}
        bytes_by_link = t.get("bytes_by_link") or {}
        row = {
            "id": f"n{nid}", "node_id": nid, "title": names.get(nid) or title(None, nid), "tier": tier, "member": True, "geo": geo, "where": where or "unknown",
            "host": m.get("host"), "port": m.get("port"), "scope": address_scope(m.get("host")),
            "board": m.get("board"), "capacity": _num(m.get("capacity")), "coordinator": bool(m.get("coordinator")),
            "zone": m.get("zone"), "software": m.get("software") or t.get("software"),
            "protocol": m.get("protocol") or t.get("protocol"), "key": (m.get("key") or "")[:16] or None,
            **{k: t.get(k) for k in ("label", "status", "ring_share", "inflight", "pressure", "busy", "served",
                                     "tokens_generated", "token_p50_ms", "token_p95_ms", "ram_gb", "rss_mb",
                                     "resident", "max_ram_experts", "kernel", "hosted", "idle_s")},
            "net": t.get("net") if isinstance(t.get("net"), dict) else None,
            "hw": hw_of(t) or (hw_of({"profile": getattr(node, "profile", None)}) if nid == me else None),
            "cores": t.get("cores"), "hw_tier": t.get("tier"),
            "emulated": bool(t.get("emulated")),
            "devices": _num((t.get("devices") or {}).get("connected")) if isinstance(t.get("devices"), dict) else None,
            "bytes_out": sum(v for v in bytes_by_link.values() if isinstance(v, (int, float))),
            # Mybrahma: the certificate status the front's admission found (native/dataplane/src/mybrahma)
            "public": bool(m.get("public")), "work": m.get("work"), "mb_status": m.get("mb_status"),
            "mb_tier": m.get("mb_tier"), "mb_own": bool(m.get("mb_own")),
        }
        nodes.append(row)
        if nid != me:
            links.append({"a": f"n{me}", "b": row["id"], "tier": tier,
                          "rtt_ms": _num(t.get("route_rtt_ms")) or _num(m.get("rtt_ms")) or _num(lan_ms.get(nid)),
                          "answers": lan_ms.get(nid, 0) is not None,
                          "live_ms": _num(lv.get("ms")), "jitter_ms": _num(lv.get("jitter_ms")),
                          "samples": lv.get("samples", 0), "age_s": lv.get("age_s")})

    # the public pool: verified records that are not members (found, not connected)
    book = []
    mb = getattr(node, "mybrahma", None)
    revoked = mb.revoked() if mb is not None else None
    if pool:
        member_keys = {m.get("key") for m in node.members.values() if m.get("key")}
        for body in (pool.get("peers") or [])[:MAX_BOOK]:
            key = body["key"]
            if key in member_keys:
                continue
            addrs = body.get("addrs") or []
            mb_status, mb_claims = _book_cert(body, key, revoked)
            book.append({"id": "k" + key[:12], "node_id": body.get("node_id"), "tier": "www", "member": False,
                         "public": True, "mb_status": mb_status, "mb_tier": (mb_claims or {}).get("tier"),
                         "verified": bool(body.get("verified")), "geo": clean_geo(body.get("geo")),
                         "where": "reported" if clean_geo(body.get("geo")) else "unknown",
                         "host": str(addrs[0]) if addrs else None, "key": key[:16],
                         "software": body.get("software"), "status": "known (public pool)"})
            links.append({"a": f"n{me}", "b": "k" + key[:12], "tier": "www", "known": True})
    nodes += book

    for i, ms in enumerate(getattr(node.cfg, "motherships", None) or []):
        host = str(ms).rsplit(":", 1)[0]
        mid = f"m{i}"
        nodes.append({"id": mid, "tier": "www", "member": False, "mothership": True, "label": "mothership",
                      "host": str(ms), "scope": address_scope(host), "geo": None, "where": "unknown",
                      "status": "probe target", "net": net or None})
        links.append({"a": f"n{me}", "b": mid, "tier": "www", "probe": True,
                      "rtt_ms": _num(net.get("rtt_ms")), "jitter_ms": _num(net.get("jitter_ms")),
                      "hops": net.get("hops")})

    flows = []
    hub = node.devices_stats() if hasattr(node, "devices_stats") else None
    for d in (hub or {}).get("devices") or []:
        if not d.get("connected"):
            continue
        did = f"d:{d['id']}"
        nodes.append({"id": did, "node_id": None, "tier": "device", "member": False, "label": d["name"] or d["id"],
                      "geo": dict(own_geo, source="attached") if own_geo else None, "where": "attached",
                      "host": None, "status": "serving" if d["experts"] else "attached", "hosted": d["experts"],
                      "inflight": d["inflight"], "cores": d["cores"] or None,
                      "software": d["app_version"] or None, "hw": hw_of({"hw": {"device": d["model"], "os": d["platform"]}}),
                      "attached": {k: d[k] for k in ("loading", "budget_mb", "used_mb", "calls", "ok", "fallbacks",
                                                     "timeouts", "p50_ms", "charging", "thermal", "since")}})
        links.append({"a": f"n{me}", "b": did, "tier": "device", "rtt_ms": None, "live_ms": _num(d["ewma_ms"]),
                      "jitter_ms": None, "samples": d["calls"], "age_s": None})
        flows.append({"a": f"n{me}", "b": did, "calls": d["calls"], "ms": _num(d["ewma_ms"]),
                      "jitter_ms": None, "age_s": None})

    # who is calling whom, mesh-wide: every node counts its remote expert calls per host and times
    # them (brahma._native.Router, fed from the token path); the counters reach the coordinator in each
    # node's telemetry every lease_ttl/3. Cumulative, so the page turns them into calls per second.
    members = set(node.members)
    for nid in sorted(members):
        table = live if nid == me else (tele.get(nid, {}).get("net_live") or {})
        if not isinstance(table, dict):
            continue
        for host, st in list(table.items())[:64]:
            try:
                h = int(host)
            except (TypeError, ValueError):
                continue
            if h == nid or h not in members or not isinstance(st, dict):
                continue
            flows.append({"a": f"n{nid}", "b": f"n{h}", "calls": int(st.get("samples") or 0),
                          "ms": _num(st.get("ms")), "jitter_ms": _num(st.get("jitter_ms")), "age_s": _num(st.get("age_s"))})
    # experts moving between nodes (migrations, sprouted clones, re-homes) from the coordinator's log
    moves = [{"t": e.get("t"), "kind": e.get("kind"), "expert": e.get("expert"),
              "a": f"n{e['src']}" if e.get("src") is not None else None, "b": f"n{e['dst']}"}
             for e in (snapshot.get("events") or [])[-60:]
             if isinstance(e, dict) and e.get("dst") is not None]

    counts = {k: sum(1 for n in nodes if n["tier"] == k) for k in ("self", "lan", "wan", "www", "device")}
    from ..mybrahma import globe
    return globe.decorate({"t": time.time(), "self": f"n{me}", "node_id": me, "geo": own_geo,
            "epoch": snapshot.get("epoch"), "nodes": nodes, "links": links, "flows": flows, "moves": moves,
            "counts": counts,
            "calibration": net or None,
            "public": {k: pool.get(k) for k in ("records", "verified")} if pool else None,
            "federation": bool(getattr(node, "federation", None)),
            "software": snapshot.get("software"), "protocol": snapshot.get("protocol")}, mb)


def _book_cert(body: dict, key: str, revoked) -> tuple[str, dict | None]:
    """A public-pool record's Mybrahma certificate status, checked against the record's own key. A revoked
    key stays revoked when the record leaves its certificate out."""
    from ..mybrahma import cert
    if revoked and key in revoked:
        return "revoked", None
    c = body.get("mbcert")
    if not isinstance(c, str) or len(c) > cert.MAX_CERT_CHARS:
        return "none", None
    return cert.status(c, key, revoked)
