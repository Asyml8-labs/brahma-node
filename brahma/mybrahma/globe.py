# SPDX-License-Identifier: AGPL-3.0-only
"""Globe colours for Mybrahma (spec: "Globe colours"), decided here so the page only draws them.

Each node gets one colour, first match wins:

1. own (green): this node, its LAN members (they hold this mesh's key, so they are the owner's machines),
   a peer whose valid certificate names this node's account, and directory nodes whose account hash is
   this node's. The node you are on pulses (the page's "self" ring).
2. gold or silver: another account's helper, from a valid certificate's or the directory's tier
   (score >= 4.0 gold, 1.0 to 4.0 silver; the mothership sets the tier, none with contribution off).
3. blue: any other certified node, or a peer the owner allowlisted.
4. grey: a self-declared public node without a valid certificate (none, lapsed, revoked), labelled
   unverified.
5. mothership: its existing colour.

Directory nodes (GET /directory, signed, cached 60 s) are drawn beside the mesh. At most MAX_POINTS points
are drawn; past that, other accounts' nodes are grouped by place into clusters. One of the account's devices
that is also in this mesh is drawn once, as the mesh's node.
"""
from __future__ import annotations

from collections import OrderedDict

from ..identity import ring_id, valid_key
from ..nodename import device_id, title

MAX_POINTS = 2000
COLOURS = ("own", "gold", "silver", "blue", "grey", "mothership")
LABELS = {"own": "Your node", "gold": "Helper · gold", "silver": "Helper · silver", "blue": "Verified",
          "grey": "Unverified", "mothership": "Mothership"}


def classify(n: dict) -> str:
    """The colour of one node row (netmap.build's rows, or a directory point)."""
    if n.get("tier") == "device":           # attached to this node, not a node: the page's device colour
        return "device"
    if n.get("mothership"):
        return "mothership"
    if n.get("tier") in ("self", "lan") or n.get("mb_own"):
        return "own"
    certified = n.get("mb_status") == "certified" or n.get("directory")
    if certified and n.get("mb_tier") in ("gold", "silver"):
        return n["mb_tier"]
    if certified:
        return "blue"
    if n.get("tier") == "wan" and not n.get("public"):     # an allowlisted peer, by key
        return "blue"
    return "grey"


def _place_key(place: dict | None) -> str:
    if not place:
        return "unknown"
    return str(place.get("tz") or f"{place.get('lat')},{place.get('lon')}")


def directory_points(directory: dict | None, own: dict, names: dict[str, str], room: int) -> list[dict]:
    """Rows for the directory's nodes: this node itself is left out (the mesh draws it); own devices first,
    then helpers, then the rest; past `room` points, other accounts' nodes are clustered by place."""
    if not directory:
        return []
    own_a, own_k = own.get("a"), own.get("k")
    rows = []
    for d in directory.get("nodes") or []:
        if not isinstance(d, dict) or d.get("k") == own_k:
            continue
        mine = bool(own_a) and d.get("a") == own_a
        place = d.get("place") if isinstance(d.get("place"), dict) else None
        geo = None
        if place and isinstance(place.get("lat"), (int, float)) and isinstance(place.get("lon"), (int, float)):
            geo = {"lat": place["lat"], "lon": place["lon"], "place": place.get("city") or
                   str(place.get("tz") or "").rsplit("/", 1)[-1].replace("_", " "),
                   "country": place.get("country"), "cc": place.get("cc"), "tz": place.get("tz"),
                   "source": "reported"}
        tier = d.get("tier") if d.get("tier") in ("gold", "silver") else "none"
        rows.append({"id": "d" + str(d.get("k"))[:12], "tier": "www", "member": False, "directory": True,
                     "mb_own": mine, "mb_status": "certified", "mb_tier": tier, "geo": geo,
                     "where": "reported" if geo else "unknown", "online": bool(d.get("online")),
                     "platform": d.get("platform"), "k": d.get("k"),
                     "title": names.get(str(d.get("k"))) if mine else None,
                     "status": ("online" if d.get("online") else "offline") + " · directory"})
    rank = {"own": 0, "gold": 1, "silver": 2, "blue": 3}
    for r in rows:
        r["colour"] = classify(r)
    rows.sort(key=lambda r: (rank.get(r["colour"], 4), not r["online"]))
    keep = [r for r in rows if r["colour"] == "own"]
    rest = [r for r in rows if r["colour"] != "own"]
    space = max(0, room - len(keep))
    if len(rest) <= space:
        return keep + rest
    shown, extra = rest[:max(0, space - 64)], rest[max(0, space - 64):]
    groups: "OrderedDict[str, dict]" = OrderedDict()
    for r in extra:
        g = groups.setdefault(_place_key(r["geo"]), {"geo": r["geo"], "count": 0, "gold": 0, "silver": 0,
                                                     "online": 0})
        g["count"] += 1
        g["online"] += r["online"]
        if r["colour"] in ("gold", "silver"):
            g[r["colour"]] += 1
    for c in directory.get("clusters") or []:
        if isinstance(c, dict) and isinstance(c.get("count"), int):
            place = c.get("place") if isinstance(c.get("place"), dict) else None
            g = groups.setdefault(_place_key(place), {"geo": None, "count": 0, "gold": 0, "silver": 0, "online": 0})
            if g["geo"] is None and place and isinstance(place.get("lat"), (int, float)):
                g["geo"] = {"lat": place["lat"], "lon": place.get("lon"), "place": place.get("city") or "",
                            "country": place.get("country"), "tz": place.get("tz"), "source": "reported"}
            for f in ("count", "gold", "silver", "online"):
                g[f] += int(c.get(f) or 0)
    clusters = []
    for i, (key, g) in enumerate(list(groups.items())[:64]):
        clusters.append({"id": f"c{i}", "tier": "www", "member": False, "directory": True, "cluster": g["count"],
                         "geo": g["geo"], "where": "reported" if g["geo"] else "unknown",
                         "colour": "gold" if g["gold"] else "silver" if g["silver"] else "blue",
                         "status": f"{g['count']} nodes · {g['online']} online · {g['gold']} gold, "
                                   f"{g['silver']} silver"})
    return keep + shown + clusters


def decorate(m: dict, agent) -> dict:
    """Add a colour to every row of a netmap.build map, the directory's nodes, and this node's Mybrahma
    status. `agent` may be None (Mybrahma off on this node)."""
    own, names, status, directory = {}, {}, None, None
    if agent is not None:
        try:
            st = agent.store.state()
            own = dict(st.get("directory") or {})
            names = {str(d.get("k")): title(d.get("name"), device_id(d)) for d in st.get("devices") or []}
            status = agent.status()
            agent.want_directory()
            agent.want_devices()
            directory = agent.directory()
        except Exception:
            pass
    rows = m.get("nodes") or []
    for r in rows:
        r["colour"] = classify(r)
    # the account's devices by the node id their key derives: a LAN member carries no key of its own
    mine = {ring_id(d["public_key"]): d for d in (status or {}).get("devices") or []
            if isinstance(d.get("public_key"), str) and valid_key(d["public_key"])}
    for r in rows:
        if r["colour"] == "own" and r.get("node_id") in mine:
            r["k"] = mine[r["node_id"]].get("k")
    meshed = {r["k"] for r in rows if r.get("k")}
    room = max(0, MAX_POINTS - len(rows))
    dpts = [r for r in directory_points(directory, own, names, room) if r.get("k") not in meshed]
    m["nodes"] = rows + dpts
    m["directory_count"] = len(dpts)
    m["colours"] = {c: sum(1 for r in m["nodes"] if r.get("colour") == c) for c in COLOURS}
    if status is not None:
        own_devices = {d.get("k"): d for d in status.get("devices") or []}
        for r in m["nodes"]:
            d = own_devices.get(r.get("k")) if r.get("k") else None
            if d and not d.get("this"):
                own_title = title(d.get("name"), device_id(d))
                r.setdefault("title", own_title)
                r["device"] = {"public_key": d.get("public_key"), "title": own_title, "platform": d.get("platform")}
        m["mybrahma"] = {k: status.get(k) for k in ("activated", "certificate", "devices", "node", "public_key",
                                                     "how", "ca_trusted")}
    return m
