# SPDX-License-Identifier: AGPL-3.0-only
"""The /network globe's data (brahma/netmap): locating nodes, checking peers' claims, the map."""
import os
import json
import math
from types import SimpleNamespace

from brahma import netmap
from brahma.identity import ring_id
from brahma.nodename import device_id, title, titles
from brahma import _native, pages



# -- location -------------------------------------------------------------------------------
def test_locate_from_timezone():
    g = netmap.locate("", tz="Europe/Berlin")
    assert g["source"] == "timezone" and g["cc"] == "DE" and g["place"] == "Berlin"
    assert abs(g["lat"] - 52.5) < 0.5 and abs(g["lon"] - 13.4) < 0.5


def test_locate_configured_and_off():
    assert netmap.locate("off") is None
    g = netmap.locate("51.5,-0.12,London lab", tz="Asia/Tokyo")
    assert g == {"lat": 51.5, "lon": -0.12, "place": "London lab", "source": "configured"}
    # a bad setting falls back to the timezone rather than inventing a place
    assert netmap.locate("999,1", tz="Asia/Tokyo")["cc"] == "JP"
    assert netmap.locate("", tz="Not/AZone") is None


def test_an_old_zone_name_still_has_a_place(monkeypatch):
    """Windows calls India's zone Asia/Calcutta, which the zone table lists as Asia/Kolkata (28 Dec 2026)."""
    from brahma.osplat import WINDOWS_TZ
    monkeypatch.setenv("TZ", WINDOWS_TZ["India Standard Time"])
    assert netmap.system_timezone() == "Asia/Kolkata" and netmap.locate("")["place"] == "Kolkata"
    placeless = {tz for tz in WINDOWS_TZ.values() if netmap.RENAMED_ZONES.get(tz, tz) not in netmap.zones()}
    assert placeless == {"Etc/UTC", "Etc/GMT+12"}                    # an offset is not a place
    assert set(netmap.RENAMED_ZONES.values()) <= set(netmap.zones())


def test_clean_geo_bounds_a_peers_claim():
    assert netmap.clean_geo(None) is None
    assert netmap.clean_geo({"lat": 91, "lon": 0}) is None
    assert netmap.clean_geo({"lat": float("nan"), "lon": 0}) is None
    assert netmap.clean_geo({"lat": "x", "lon": 0}) is None
    g = netmap.clean_geo({"lat": 10.12345, "lon": -20, "place": "P" * 500 + "\x1b[2J", "cc": "USA",
                          "source": "gps", "extra": "dropped"})
    assert g["lat"] == 10.123 and len(g["place"]) == netmap.MAX_PLACE and g["cc"] == "US"
    assert g["source"] == "reported" and "extra" not in g


def test_address_scope():
    assert netmap.address_scope("192.168.1.4") == "private"
    assert netmap.address_scope("8.8.8.8") == "global"
    assert netmap.address_scope("[::1]") == "private"
    assert netmap.address_scope("node.example") == "unknown"


# -- the map --------------------------------------------------------------------------------
class Live:
    def __init__(self, table):
        self.table = table

    def live_stats(self, limit=32):
        return self.table


def fake_node():
    berlin = netmap.locate("", tz="Europe/Berlin")
    members = {
        1: {"host": "192.168.1.2", "port": 1, "board": 1, "capacity": 1.0},
        2: {"host": "192.168.1.3", "port": 1, "board": 1, "capacity": 1.0},                      # LAN, no claim
        3: {"host": "81.2.69.160", "port": 1, "board": 2, "capacity": 2.0, "key": "k" * 40, "rtt_ms": 80},  # WAN
        4: {"host": "203.0.113.9", "port": 1, "board": 2, "capacity": 1.0, "key": "p" * 40, "public": True},
    }
    return SimpleNamespace(
        node_id=1, geo=berlin, members=members,
        discovery=SimpleNamespace(peers={2: {"last_seen": 0}, 3: {"expires": 9e9}}),
        routing=Live({"2": {"ms": 3.0, "jitter_ms": 0.5, "samples": 40, "age_s": 1}, "3": {"ms": 82.0, "samples": 9}}),
        network={"rtt_ms": 21.0, "jitter_ms": 1.0, "hops": 9},
        cfg=SimpleNamespace(motherships=["probe.example:47110"]),
        public=True,
        federation=object(),
    )


# what the front answers to `public_peers` (native/dataplane/src/publicnet.rs)
POOL = {"records": 2, "verified": 2, "peers": [
    {"key": "z" * 40, "node_id": 99, "addrs": ["198.51.100.7:4"], "verified": True, "geo": None, "mbcert": None},
    {"key": "p" * 40, "node_id": 4, "addrs": None, "verified": True}]}          # a member: skipped


def snapshot():
    return {"epoch": 7, "nodes": [
        {"node_id": 2, "status": "ACTIVE", "net_live": {"3": {"ms": 90.0, "samples": 5}, "1": {"ms": 3.1, "samples": 12}}},
        {"node_id": 3, "status": "ACTIVE", "route_rtt_ms": 79.0, "geo": {"lat": 51.5, "lon": -0.12, "place": "London"}},
        {"node_id": 4, "geo": {"lat": 500, "lon": 0}, "net_live": {"77": {"samples": 3}, "4": {"samples": 1}}},
    ], "events": [{"t": 1.0, "kind": "MIGRATE", "expert": "L1.E2", "src": 2, "dst": 3},
                  {"t": 2.0, "kind": "ASSIGN", "experts": 5}]}


def test_build_tiers_places_and_links():
    assert netmap.build(fake_node(), snapshot())["public"] is None                    # public mode off
    m = netmap.build(fake_node(), snapshot(), POOL)
    assert m["public"] == {"records": 2, "verified": 2}
    by = {n["id"]: n for n in m["nodes"]}
    assert by["n1"]["tier"] == "self" and by["n1"]["where"] == "timezone"
    assert by["n2"]["tier"] == "lan" and by["n2"]["where"] == "lan" and by["n2"]["geo"]["cc"] == "DE"
    assert by["n3"]["tier"] == "wan" and by["n3"]["geo"]["place"] == "London" and by["n3"]["where"] == "reported"
    assert by["n4"]["tier"] == "www" and by["n4"]["geo"] is None and by["n4"]["where"] == "unknown"   # bad claim dropped
    assert by["k" + "z" * 12]["member"] is False and by["k" + "z" * 12]["verified"] is True
    assert not any(n["id"] == "k" + "p" * 12 for n in m["nodes"])                                   # members not doubled
    assert by["m0"]["mothership"] and m["counts"] == {"self": 1, "lan": 1, "wan": 1, "www": 3, "device": 0}
    link3 = next(x for x in m["links"] if x["b"] == "n3")
    assert link3["rtt_ms"] == 79.0 and link3["live_ms"] == 82.0
    json.dumps(m)                                                                                     # serialisable


def test_a_name_always_has_its_node_number():
    node = fake_node()
    node._lan_name = lambda: "Studio"
    io = {"public_key": "ab" * 32, "name": "Io", "platform": "macos"}
    phone = {"public_key": "cd" * 32, "name": "Pixel", "platform": "android"}
    node.mybrahma = SimpleNamespace(store=SimpleNamespace(state=lambda: {"devices": [io, phone]}))
    node.members = {node.node_id: {}, ring_id(io["public_key"]): {}, 7: {}}
    n = ring_id(io["public_key"])
    assert titles(node) == {node.node_id: f"Studio ({node.node_id})", n: f"Io ({n})", 7: "Node 7"}
    assert title(phone["name"], device_id(phone)) == "Pixel"        # a phone is not a node: it has no number


def test_build_flows_are_mesh_wide_and_members_only():
    m = netmap.build(fake_node(), snapshot())
    flows = {(f["a"], f["b"]): f for f in m["flows"]}
    assert flows[("n1", "n2")]["calls"] == 40                # this node's own counters
    assert flows[("n2", "n3")]["calls"] == 5                 # another node's, from its telemetry
    assert flows[("n2", "n1")]["calls"] == 12
    assert ("n4", "n77") not in flows and ("n4", "n4") not in flows   # non-members and self-calls dropped
    assert m["moves"] == [{"t": 1.0, "kind": "MIGRATE", "expert": "L1.E2", "a": "n2", "b": "n3"}]


def test_attached_devices_are_drawn_with_this_node_but_are_not_nodes():
    node = fake_node()
    row = {"id": "d-5b2f", "name": "Galaxy <S26>", "platform": "android", "app_version": "", "model": "SM-S948U1" + "x" * 55,
           "connected": True, "since": 1, "experts": 1, "loading": 1, "budget_mb": 0.0, "used_mb": 1.0,
           "cores": 8, "max_inflight": 2, "inflight": 0, "calls": 12, "ok": 11, "fallbacks": 1, "timeouts": 0,
           "late": 0, "busy": 0, "not_ok": 0, "p50_ms": 7.5, "ewma_ms": 7.5, "timeout_ms": 30.0,
           "charging": True, "thermal": 1}
    gone = {**row, "id": "d-0000", "connected": False}                     # an ended session: not drawn
    node.devices_stats = lambda: {"on": True, "devices": [row, gone]}      # brahma-expertd's hub (status op)
    snap = snapshot()
    snap["nodes"][0]["devices"] = {"connected": 2}                          # another node's: a count only
    snap["nodes"][1]["devices"] = "evil"
    m = netmap.build(node, snap)
    by = {n["id"]: n for n in m["nodes"]}
    d = by["d:d-5b2f"]
    assert d.get("colour") == "device"
    assert d["tier"] == "device" and d["member"] is False and d["node_id"] is None and d["host"] is None
    assert d["label"] == "Galaxy <S26>" and d["status"] == "serving" and d["hosted"] == 1 and len(d["hw"]["device"]) == 64
    assert d["where"] == d["geo"]["source"] == "attached" and d["geo"]["lat"] == node.geo["lat"]
    assert d["attached"]["loading"] == 1 and d["attached"]["charging"] is True and d["attached"]["ok"] == 11
    assert next(x for x in m["links"] if x["b"] == d["id"])["live_ms"] == 7.5
    assert next(f for f in m["flows"] if f["b"] == d["id"])["calls"] == 12 and m["counts"]["device"] == 1
    assert by["n2"]["devices"] == 2 and by["n3"]["devices"] is None
    json.dumps(m)
    node.geo = None
    assert {n["id"]: n for n in netmap.build(node, snap)["nodes"]}["d:d-5b2f"]["geo"] is None


def test_network_page_escapes_what_a_device_says():
    PAGE = pages.render("/network")
    body = PAGE.split("function deviceDetail", 1)[1].split("\n}\n", 1)[0]
    for raw in ("${n.label}", "${h.device}", "${n.software}", "+n.label", "+n.software"):
        assert raw not in body
    assert "esc(name(n))" in body and "device:['Devices'" in PAGE


def test_geo_json_shape():
    geo = json.loads(netmap.geo_bytes())
    for level in geo["land"].values():
        assert sum(level["rows"]) <= len(__import__("base64").b64decode(level["bits"])) * 8
        assert level["dots"] > 1000
    assert geo["coast"]["points"] > 1000 and "America/New_York" in geo["tz"]
    lat, lon, cc, country = geo["tz"]["Asia/Kolkata"]
    assert cc == "IN" and math.isfinite(lat)


def test_page_loads_only_local_assets():
    import re
    PAGE = pages.render("/network")
    assert 'src="/netmap/globe.js"' in PAGE and "/api/netmap" in PAGE and "/api/activity" in PAGE
    # The one remote URL is the AGPL source link, a plain <a> the browser fetches nothing for.
    link = re.search(r'<a class="source-link"[^>]*>[^<]*</a>', PAGE).group(0)
    assert PAGE.count(link) == 1
    page = PAGE.replace(link, "")
    assert "http://" not in page and "https://" not in page


# -- hardware: what each node really is (profiler.hardware(), Nodes tab, live view) -----------
def test_hardware_reads_this_machine_without_the_network():
    from brahma import profiler
    hw = profiler.hardware()
    assert hw["arch"] and all(isinstance(v, str) and 0 < len(v) <= 80 for v in hw.values())
    assert set(hw) <= {"arch", "device", "cpu", "gpu", "os"}


def test_build_reports_each_nodes_hardware_and_keeps_only_short_strings():
    node = fake_node()
    node.profile = {"hw": {"device": "Raspberry Pi 5 Model B Rev 1.0", "cpu": "Cortex-A76", "os": "Debian 12"}}
    snap = snapshot()
    snap["nodes"][0].update(profile={"hw": {"cpu": "AMD Ryzen 9 7950X" + "x" * 200, "gpu": 7, "os": ["no"],
                                            "evil": "<b>"}}, cores=16, tier="mid", emulated=True)
    by = {n["id"]: n for n in netmap.build(node, snap)["nodes"]}
    assert by["n1"]["hw"]["device"].startswith("Raspberry Pi 5")                  # this node: its own profile
    assert by["n2"]["hw"] == {"cpu": ("AMD Ryzen 9 7950X" + "x" * 200)[:80]}        # strings only, bounded
    assert by["n2"]["cores"] == 16 and by["n2"]["hw_tier"] == "mid" and by["n2"]["emulated"] is True
    assert by["n3"]["hw"] is None and by["n3"]["emulated"] is False                # nothing reported
    snap["nodes"][1]["hw"] = {"device": "Mac16,5", "cpu": "Apple M4 Max"}            # the coordinator's snapshot shape
    by = {n["id"]: n for n in netmap.build(node, snap)["nodes"]}
    assert by["n3"]["hw"] == {"device": "Mac16,5", "cpu": "Apple M4 Max"}


def test_network_page_has_globe_nodes_and_links_tabs():
    PAGE = pages.render("/network")
    for t in ("globe", "nodes", "links"):
        assert f'href="#{t}" role="tab" id="t-{t}"' in PAGE
    assert 'id="v-nodes" role="tabpanel"' in PAGE and 'id="v-links" role="tabpanel"' in PAGE
    assert "${esc(hwName(n))}" in PAGE and "${esc(hwLine(n))}" in PAGE and "${hwName(n)}" not in PAGE
    assert "showTab(location.hash.slice(1))" in PAGE                           # /network#links opens Links


def test_a_node_without_a_place_is_named_not_drawn():
    PAGE = pages.render("/network")
    assert "vis.filter(n=>n.geo).map(" in PAGE and "Place not known" in PAGE and "satellite" not in PAGE
    assert "orbit" not in _native.page_file("/netmap/globe.js")[1].decode()
    assert "Someone else" in PAGE and "${esc(name(n)+" in PAGE       # whose it is, and escaped


def test_live_view_draws_the_real_network_not_the_simulator():
    PAGE = pages.render("/viz")
    for gone in ("DeskPi", "Threadripper", "api/cluster", "CL-BEGIN", "Virtual cluster"):
        assert gone not in PAGE, gone
    assert "fetch('api/netmap')" in PAGE and "hwName(n)" in PAGE and 'href="/network#links"' in PAGE


def test_the_tray_counts_the_devices_connected_now():
    from brahma.dashboard import _linked_now
    node = fake_node()                                   # nodes 2 and 3 of its own mesh; 4 is the public pool's
    assert _linked_now(node) == 2
    node.devices = SimpleNamespace(sessions={"phone": object()})
    assert _linked_now(node) == 3
    node.members, node.devices = {1: node.members[1]}, None
    assert _linked_now(node) == 0


def test_the_machine_is_told_to_brahma_code(monkeypatch):
    """The power board's facts: the node's profile, and a speed test only where there was one."""
    from brahma import dashboard
    from brahma.mybrahma import profile
    monkeypatch.setattr(profile, "_run", lambda cmd: "")
    node = SimpleNamespace(mybrahma=None, profile={
        "cpu_threads": 16, "cpu_bench_s": 0.015, "disk_read_mb_s": 5100.0, "ram_gb": 48.0, "capacity": 9,
        "hw": {"cpu": "Apple M4 Max", "gpu": "Apple M4 Max GPU"}})
    want = {"pid": os.getpid(), "threads": 16, "cpu_bench_s": 0.015, "disk_read_mb_s": 5100.0, "ram_gb": 48.0,
            "gpu": "Apple M4 Max GPU", "accel_mem_gb": 36.0}
    assert dashboard._machine(node) == want
    state = {"speed": {"up_mbps": 100.0, "down_mbps": 400.0}}
    node.mybrahma = SimpleNamespace(store=SimpleNamespace(state=lambda: state))
    assert dashboard._machine(node) == {**want, "up_mbps": 100.0, "down_mbps": 400.0}
