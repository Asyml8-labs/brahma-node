# SPDX-License-Identifier: AGPL-3.0-only
"""The node's side of membership (brahma/membership.py): what it tells its front (brahma-expertd) and
the copy the front sends back, the dashboard's LAN mesh API, the peer-list rules, and saving a LAN
join's mesh key. LAN discovery and the LAN mesh themselves run in the front and are tested there
(native/dataplane/tests/membership.rs); the tests at the end run the real binary."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from brahma import membership, rpc, version
from brahma.generated import cluster_mesh_pb2 as pb
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.membership import LanFront, Membership
from brahma.node import ShardNode

MODEL = {"id": "a" * 16, "name": "Qwen1.5 MoE"}


def _info(nid, **kv):
    return {"node_id": nid, "host": "127.0.0.1", "port": 1, "board": 1, "tier": "mid", "capacity": 1.0,
            "coordinator": False, **kv}


def _membership(nid=1, **kw):
    return Membership(_info(nid), group="239.255.10.1", port=45007, interface="127.0.0.1", **kw)


class _H:
    """Just enough of BaseHTTPRequestHandler for brahma/lanweb.py."""

    def __init__(self, path, body=None, user=None):
        import io
        raw = json.dumps(body).encode() if body is not None else b""
        self.path, self.auth_user = path, user
        self.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
        self.rfile, self.wfile = io.BytesIO(raw), io.BytesIO()
        self.status = None

    def send_response(self, code):
        self.status = code

    def send_header(self, *a):
        pass

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue())


# -- what the node tells the front, and what it takes back ----------------------------------------

def test_the_request_carries_the_record_peers_lan_and_federation_settings():
    m = _membership(unicast_peers=["10.0.0.2", "", "10.0.0.2", "10.0.0.3"])
    kicks = []
    m.kick = lambda: kicks.append(1)
    m.update_info(xprec="fp16")
    m.lan = {"name": "x"}
    req = m.request()
    assert req["op"] == "membership" and req["info"]["xprec"] == "fp16"
    assert req["info"]["protocol"] == version.PROTOCOL                   # every record states it
    assert req["unicast"] == ["10.0.0.2", "10.0.0.3"]
    assert req["lan"] == {"name": "x"} and "federation" not in req, "federation off: no block"
    assert req["config"]["interface"] == "127.0.0.1" and req["config"]["port"] == 45007
    m.federation = SimpleNamespace(settings=lambda: {"identity": "/k", "allowlist": {"K": "h:1"}})
    assert m.request()["federation"] == {"identity": "/k", "allowlist": {"K": "h:1"}}
    sent = m.request()
    m.update_info(xprec="int8")
    assert m.request() != sent, "the copy the caller kept is not the live record"
    m.set_unicast_peers(["10.0.0.4"])
    assert m.request()["unicast"] == ["10.0.0.4"] and len(kicks) == 3, "each change pushes at once"


def test_apply_takes_the_fronts_view_and_calls_on_view_only_when_it_changes():
    views = []
    m = _membership(on_view=views.append)
    snap = {"leader": 2, "suspects": [3], "rejected": 4, "replays": 1, "view_fetches": 0, "view_fetch_failures": 0,
            "peers": {"1": _info(1), "2": _info(2, coordinator=True), "3": _info(3), "7": _info(7, key="k7")},
            "refused": [{"node_id": 9, "protocol": "99.0", "reason": "majors must match"}, "junk"],
            "view": {"epoch": 5, "leader": 2, "members": {"1": {}, "2": {}, "3": {}}}}
    m.apply(snap)
    assert set(m.peers) == {1, 2, 3, 7}, "federated peers come in the front's table too"
    assert m.leader_id == 2 and not m.is_leader and m.suspects == [3] and m.stats["rejected"] == 4
    assert set(m.refused) == {9}
    assert views == [snap["view"]]
    m.apply(snap)
    assert len(views) == 1, "the same view is not news"
    m.apply({**snap, "view": {"epoch": 6, "leader": 2, "members": "junk"}})
    assert len(views) == 1 and m.view["epoch"] == 5, "a view without members is not taken"


def test_only_the_front_may_send_front_ops():
    node = SimpleNamespace(discovery=_membership(), federation=None)

    async def _front_op(op, p):
        return await ShardNode._front_op(node, op, p)
    node._front_op = _front_op

    class Ctx:
        def __init__(self, md):
            self.md = md

        def invocation_metadata(self):
            return self.md
    snap = {"view": {"epoch": 1, "leader": 1, "members": {"1": {}}}, "peers": {}}
    req = pb.ControlRequest(op="front_membership", json=json.dumps(snap))
    for md in ((), ((rpc.LISTENER_HEADER, "lan"),), ((rpc.LISTENER_HEADER, "federation"),)):
        r = asyncio.run(ShardNode.Control(node, req, Ctx(md)))
        assert not r.ok and "the front's" in r.error and node.discovery.view["epoch"] == 0, md
    r = asyncio.run(ShardNode.Control(node, req, Ctx(((rpc.LISTENER_HEADER, "expertd"),))))
    assert r.ok and node.discovery.view["epoch"] == 1
    bad = pb.ControlRequest(op="front_adopt_key", json=json.dumps({"mesh_key": "short"}))
    assert not asyncio.run(ShardNode.Control(node, bad, Ctx(((rpc.LISTENER_HEADER, "expertd"),)))).ok


# -- the peer list --------------------------------------------------------------------------------

def test_peers_are_lan_ipv4_addresses_only():
    assert membership.lan_peer(" 192.168.68.76 ") == "192.168.68.76"
    assert membership.lan_peer("10.0.0.2:47110") == "10.0.0.2:47110"
    assert membership.lan_peer("169.254.3.4") == "169.254.3.4" and membership.lan_peer("127.0.0.1") == "127.0.0.1"
    for bad in ("8.8.8.8", "phobos.local", "0.0.0.0", "192.168.1.5:0", "192.168.1.5:70000", "fe80::1", "", None):
        assert membership.lan_peer(bad) is None, bad


def test_peer_edits_follow_one_rule():
    peers, said = membership.edit_peers([], "add", " 192.168.1.9 ")
    assert peers == ["192.168.1.9"] and said == "Added 192.168.1.9."
    assert membership.edit_peers(peers, "add", "192.168.1.9")[1] == "192.168.1.9 is already on the list."
    for op, value in (("add", "192.168.1.9:47110"), ("add", "8.8.8.8"), ("add", ""), ("rename", "10.0.0.1"),
                      ("remove", "10.0.0.3")):
        with pytest.raises(membership.PeerError):
            membership.edit_peers(peers, op, value)
    full = [f"10.0.{i // 250}.{i % 250 + 1}" for i in range(membership.MAX_PEERS)]
    with pytest.raises(membership.PeerError, match="full"):
        membership.edit_peers(full, "add", "192.168.1.1")
    assert membership.edit_peers(peers, "remove", "192.168.1.9") == ([], "Removed 192.168.1.9.")


# -- the dashboard API ----------------------------------------------------------------------------

def test_lan_api_is_owner_only_and_decides_requests():
    from brahma import lanweb

    class LM:
        decided = []

        def status(self):
            return {"on": True, "requests": []}

        def decide(self, rid, ok):
            self.decided.append((rid, ok))
            return rid == "r1", True

    node = SimpleNamespace(lanmesh=LM(), cfg=SimpleNamespace(lan_auto="on", host="192.168.1.2"))
    h = _H("/api/lan", user={"role": "member"})
    assert lanweb.route(h, "get", node) and h.status == 403, "a team member cannot manage the mesh"
    h = _H("/api/lan")
    assert lanweb.route(h, "get", node) and h.json()["on"] is True
    h = _H("/api/lan/decide", {"id": "r1", "ok": True})
    assert lanweb.route(h, "post", node) and h.json() == {"ok": True, "approved_there": True}
    h = _H("/api/lan/decide", {"id": "r1", "ok": "yes"})
    assert lanweb.route(h, "post", node) and h.status == 400
    assert node.lanmesh.decided == [("r1", True)]
    assert not lanweb.route(_H("/api/other"), "get", node)
    off = SimpleNamespace(lanmesh=None, cfg=SimpleNamespace(lan_auto="on", host="127.0.0.1"))
    h = _H("/api/lan")
    lanweb.route(h, "get", off)
    assert h.json()["on"] is False and "set to work alone" in h.json()["why"]


def test_lan_api_searches_links_and_hides_for_the_owner_only(tmp_path, monkeypatch):
    from brahma import lanweb
    monkeypatch.setattr(lanweb, "brahma_home", lambda: str(tmp_path))
    calls = []

    class LM:
        def status(self):
            return {"on": True, "requests": [], "found": [{"key": "aa", "name": "Mine"}, {"key": "bb", "name": "New"}]}

        def search(self):
            calls.append("search")

        def link(self, key):
            calls.append(("link", key))
            return None if key == "bb" else "that device is no longer on this Wi-Fi"

        def hide(self, on):
            calls.append(("hide", on))

    mb = SimpleNamespace(can_vouch=lambda: True, store=SimpleNamespace(state=lambda: {"devices": [{"public_key": "aa"}]}))
    node = SimpleNamespace(lanmesh=LM(), mybrahma=mb, cfg=SimpleNamespace(lan_auto="on", host="192.168.1.2"))

    def post(path, body, user=None, on=node):
        h = _H(path, body, user)
        assert lanweb.route(h, "post", on)
        return h.status, h.json()

    for path, body in (("search", {}), ("link", {"key": "bb"}), ("hidden", {"on": True})):
        assert post("/api/lan/" + path, body, {"role": "member"})[0] == 403
        assert lanweb.route(h := _H("/api/lan/" + path), "get", node) and h.status == 405
    assert calls == [], "a team member and a GET reach nothing"

    assert post("/api/lan/search", {}) == (200, {"ok": True})
    assert post("/api/lan/link", {"key": "bb"}) == (200, {"ok": True})
    status, out = post("/api/lan/link", {"key": "cc"})
    assert status == 409 and "no longer on this Wi-Fi" in out["message"]
    assert post("/api/lan/link", {})[0] == 400 and post("/api/lan/hidden", {"on": "yes"})[0] == 400
    assert post("/api/lan/hidden", {"on": True}) == (200, {"ok": True, "saved": False}), "no config.json: this run only"
    (tmp_path / "config.json").write_text(json.dumps({"mesh_key": "k" * 32}))
    assert post("/api/lan/hidden", {"on": True}) == (200, {"ok": True, "saved": True})
    assert json.loads((tmp_path / "config.json").read_text()) == {"mesh_key": "k" * 32, "lan_hidden": True}
    assert calls == ["search", ("link", "bb"), ("link", "cc"), ("hide", True), ("hide", True)]

    h = _H("/api/lan")
    lanweb.route(h, "get", node)
    assert [(f["name"], f["linked"]) for f in h.json()["found"]] == [("Mine", True), ("New", False)]
    off = SimpleNamespace(lanmesh=None, cfg=node.cfg)
    assert post("/api/lan/search", {}, on=off)[0] == 409


def test_a_computer_set_to_work_alone_can_be_put_on_its_network_from_settings(tmp_path, monkeypatch):
    from brahma import cli, lanweb, models_api
    monkeypatch.setattr(lanweb, "brahma_home", lambda: str(tmp_path))
    restarts, address = [], ["192.168.1.2"]
    monkeypatch.setattr(models_api, "request_restart", lambda: restarts.append(1))
    monkeypatch.setattr(cli, "lan_ip", lambda: address[0])
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    path = tmp_path / "config.json"
    alone = {"mesh_key": "k" * 32, "lan": False, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 47101}
    # cli.node_argv starts such a node with --lan-auto off too, and that must not hide the reason
    node = SimpleNamespace(lanmesh=None, cfg=SimpleNamespace(lan_auto="off", host="127.0.0.1"))

    def post(user=None):
        h = _H("/api/lan/on", {}, user)
        assert lanweb.route(h, "post", node)
        return h.status, h.json()

    assert lanweb.status(node)["can_turn_on"] is False and post()[0] == 409, "no config.json to change"
    path.write_text(json.dumps(alone))
    st = lanweb.status(node)
    assert st["can_turn_on"] is True and "set to work alone" in st["why"]
    assert post({"role": "member"})[0] == 403
    for address[0] in ("127.0.0.1", "8.8.8.8"):              # no network, and a public address
        assert post()[0] == 409
    assert json.loads(path.read_text()) == alone and not restarts

    address[0] = "192.168.1.2"
    assert post() == (200, {"ok": True, "restarting": True}) and restarts == [1]
    on = json.loads(path.read_text())
    assert on == {**alone, "lan": True, "lan_auto": "on", "host": "192.168.1.2", "bind_host": "0.0.0.0"}
    path.write_text(json.dumps({**alone, "public": True}))
    assert post()[0] == 200 and json.loads(path.read_text())["bind_host"] == "192.168.1.2", "never 0.0.0.0 when public"
    monkeypatch.delenv(models_api.RUN_ENV)
    assert post() == (200, {"ok": True, "restarting": False}) and len(restarts) == 2


def test_lan_status_while_the_front_restarts_says_off_not_an_error():
    from brahma import lanweb
    node = SimpleNamespace(discovery=_membership(), expertd=None,
                           cfg=SimpleNamespace(lan_auto="on", host="192.168.1.2", beacon_peers=["10.0.0.9"]))
    node.lanmesh = LanFront(node)
    st = lanweb.status(node)
    assert st["on"] is False and st["peers"] == ["10.0.0.9"]


def _lan_node(**cfg):
    node = SimpleNamespace(discovery=_membership(), cfg=SimpleNamespace(lan_auto="on", host="192.168.1.2", **cfg))
    node.lanmesh = LanFront(node)
    node.set_lan_peers = lambda peers: ShardNode.set_lan_peers(node, peers)
    return node


def test_lan_api_sets_the_running_nodes_peers():
    from brahma import lanweb
    node = _lan_node()
    h = _H("/api/lan/peers", {"peers": ["192.168.1.9", "8.8.8.8", "10.0.0.3"]}, user={"role": "member"})
    assert lanweb.route(h, "post", node) and h.status == 403, "owner only"
    h = _H("/api/lan/peers", {"peers": ["192.168.1.9", "8.8.8.8", "10.0.0.3"]})
    assert lanweb.route(h, "post", node) and h.json() == {"peers": ["192.168.1.9", "10.0.0.3"]}
    assert node.lanmesh.peers == node.discovery.request()["unicast"] == ["192.168.1.9", "10.0.0.3"]
    h = _H("/api/lan/peers", {"peers": "192.168.1.9"})
    assert lanweb.route(h, "post", node) and h.status == 400
    off = SimpleNamespace(lanmesh=None, cfg=SimpleNamespace(lan_auto="off", host="192.168.1.2",
                                                             beacon_peers=["192.168.1.9"]))
    h = _H("/api/lan")
    lanweb.route(h, "get", off)
    assert h.json()["peers"] == ["192.168.1.9"], "the list shows even while the automatic mesh is off"


def test_settings_form_adds_and_removes_a_peer_like_the_cli(tmp_path, monkeypatch):
    """POST /api/lan/peer (the Settings page's form): the same rule as `brahma lan peer add|remove`
    (membership.edit_peers), written to config.json and used by the running node at once."""
    from brahma import lanweb

    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"node_id": 3, "beacon_peers": ["10.0.0.3"]}))
    node = _lan_node()

    def post(body, user=None):
        h = _H("/api/lan/peer", body, user=user)
        assert lanweb.route(h, "post", node)
        return h

    assert post({"op": "add", "ip": "192.168.1.9"}, user={"role": "member"}).status == 403, "owner only"
    h = post({"op": "add", "ip": "192.168.1.9"})
    assert h.status == 200 and h.json()["message"] == "Added 192.168.1.9." and h.json()["saved"]
    assert h.json()["this_host"] == "192.168.1.2"
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["beacon_peers"] == ["10.0.0.3", "192.168.1.9"] and cfg["node_id"] == 3, "the rest of config.json stays"
    assert node.lanmesh.peers == ["10.0.0.3", "192.168.1.9"]
    assert post({"op": "add", "ip": "192.168.1.9"}).json()["message"] == "192.168.1.9 is already on the list."
    for bad in ("8.8.8.8", "phobos.local", "192.168.1.9:47110", ""):
        h = post({"op": "add", "ip": bad})
        assert h.status == 400 and h.json()["error"] == "refused", bad
    assert "not a LAN address" in post({"op": "add", "ip": "8.8.8.8"}).json()["message"]
    assert post({"op": "remove", "ip": "10.0.0.9"}).json()["message"] == "10.0.0.9 is not on the list."
    h = post({"op": "remove", "ip": "10.0.0.3"})
    assert h.json()["peers"] == ["192.168.1.9"] and node.lanmesh.peers == ["192.168.1.9"]
    assert json.loads((tmp_path / "config.json").read_text())["beacon_peers"] == ["192.168.1.9"]
    assert post({"op": "rename", "ip": "10.0.0.3"}).status == 400
    if os.name != "nt":
        assert (tmp_path / "config.json").stat().st_mode & 0o777 == 0o600, "config.json holds the mesh key"
    # without a config.json (a node started by hand) the running node still takes it, for this run
    (tmp_path / "config.json").unlink()
    h = post({"op": "add", "ip": "10.0.0.4"})
    assert h.json()["saved"] is False and "10.0.0.4" in h.json()["peers"]


def test_settings_page_has_the_peer_form_and_the_models_note():
    import re
    from brahma import pages
    page = pages.render("/settings")
    section = re.search(r'<section class="cap" id="lan".*?</section>', page, re.S).group(0)
    script = next(s for s in re.findall(r"<script>.*?</script>", page, re.S) if "#lan-sum" in s)
    assert 'id="lan-forms"' in section
    assert "api/lan/peer'" in script and "data-peer-rm" in script
    assert "router may block multicast" not in script, "the hint text comes from the node (hellos)"
    assert "hellos(s.hellos)+peers(s)" in script, "the list and the hellos hint side by side"
    assert "E(r.models_note)" in script


# -- saving a LAN join's mesh key (front_adopt_key) -----------------------------------------------

def test_a_node_that_takes_another_meshs_key_stops_being_a_coordinator(tmp_path):
    """The LAN merge's joiner gets the keeper's mesh key and coordinator: false, as brahma join KEY gives,
    before the restart that reads them, when the keeper's mesh already coordinates its model. Otherwise it is
    one, even if it was not: nobody else coordinates its model. (With Mybrahma on, the front's agent does
    this: mybrahma/tests.rs.)"""
    for coordinated in (True, False):
        for was in (True, False):
            home = tmp_path / f"{coordinated}-{was}"
            home.mkdir()
            (home / "config.json").write_text(json.dumps({"coordinator": was, "mesh_key": "old", "node_id": 7}))
            seen = []
            node = SimpleNamespace(mybrahma=None, cfg=SimpleNamespace(identity_home=str(home)),
                                   _mesh_key_replaced=lambda why, seen=seen: seen.append(why))
            ShardNode._adopt_mesh_key(node, "the-keepers-key", coordinated)
            cfg = json.loads((home / "config.json").read_text())
            assert cfg["mesh_key"] == "the-keepers-key" and cfg["coordinator"] is not coordinated
            assert cfg["node_id"] == 7 and seen == ["lan"]


def test_the_second_coordinator_of_a_model_becomes_a_member(tmp_path, monkeypatch):
    """A node that joined with another model stays a coordinator, then restarts on the keeper's model."""
    from brahma import models_api
    restarts = []
    monkeypatch.setattr(models_api, "request_restart", lambda: restarts.append(1))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    path = tmp_path / "config.json"

    def node(nid, foreign=(), **first):
        path.write_text(json.dumps({"coordinator": True, "mesh_key": "k", "node_id": nid}))
        restarts.clear()
        return SimpleNamespace(coordinator=object(), node_id=nid, foreign=frozenset(foreign), inflight=0,
                               members={5: {"coordinator": True, **first}, 9: {"coordinator": True}, 7: {}},
                               cfg=SimpleNamespace(identity_home=str(tmp_path)))

    def runs(n, *at):
        return [ShardNode._step_down(n, t) for t in at], json.loads(path.read_text())["coordinator"], len(restarts)
    assert runs(node(9), 0.0, 29.0, 31.0, 60.0) == ([False, False, True, False], False, 1), "after 30 s, once"
    assert json.loads(path.read_text())["mesh_key"] == "k"
    assert runs(node(5), 0.0, 99.0) == ([False, False], True, 0), "the lowest id stays"
    assert runs(node(9, foreign=[5]), 0.0, 99.0) == ([False, False], True, 0), "it coordinates another model"
    assert runs(node(9, key="far"), 0.0, 99.0) == ([False, False], True, 0), "not on this LAN"
    n = node(9)
    ShardNode._step_down(n, 0.0)
    first = n.members.pop(5)
    ShardNode._step_down(n, 20.0)                     # it went away meanwhile: counted from its return
    n.members[5] = first
    assert runs(n, 40.0, 60.0) == ([False, False], True, 0)
    n.inflight = 1
    assert runs(n, 80.0) == ([False], True, 0), "not in the middle of work"
    monkeypatch.delenv(models_api.RUN_ENV)
    assert runs(node(9), 0.0, 99.0) == ([False, False], True, 0), "started by hand"


def test_a_node_with_mybrahma_leaves_the_join_to_the_front(tmp_path):
    """Mybrahma on but its agent not running yet in the front: the join fails and config.json is untouched."""
    (tmp_path / "config.json").write_text(json.dumps({"coordinator": True, "mesh_key": "old"}))
    node = SimpleNamespace(mybrahma=object(), cfg=SimpleNamespace(identity_home=str(tmp_path)))
    with pytest.raises(RuntimeError):
        ShardNode._adopt_mesh_key(node, "the-keepers-key", True)
    assert json.loads((tmp_path / "config.json").read_text()) == {"coordinator": True, "mesh_key": "old"}


def test_a_join_that_fails_after_writing_the_key_puts_config_back_without_mybrahma(tmp_path):
    """No Mybrahma: the key goes into config.json, and if the restart step then fails the old config returns."""
    (tmp_path / "config.json").write_text(json.dumps({"coordinator": True, "mesh_key": "old"}))

    def replaced(reason):
        raise RuntimeError("restart failed")
    node = SimpleNamespace(mybrahma=None, cfg=SimpleNamespace(identity_home=str(tmp_path)),
                           _mesh_key_replaced=replaced)
    with pytest.raises(RuntimeError):
        ShardNode._adopt_mesh_key(node, "the-keepers-key", True)
    assert json.loads((tmp_path / "config.json").read_text()) == {"coordinator": True, "mesh_key": "old"}


def test_a_peer_edit_and_a_lan_join_at_once_keep_both_in_config_json(tmp_path, monkeypatch):
    """A Settings peer edit reads config.json, a LAN join then saves its mesh key, and the edit writes: the
    edit must not put back the copy it read, which would restart the node into the old mesh."""
    from brahma import lanweb

    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"coordinator": True, "mesh_key": "old", "beacon_peers": []}))
    read, go = threading.Event(), threading.Event()
    real = membership.edit_peers

    def slow_edit(peers, op, value):                  # the edit has read config.json and is about to write it
        read.set()
        go.wait(5)
        return real(peers, op, value)
    monkeypatch.setattr(membership, "edit_peers", slow_edit)
    node = SimpleNamespace(lanmesh=None, cfg=SimpleNamespace(beacon_peers=[], host=""), set_lan_peers=lambda p: p)
    edit = threading.Thread(target=lanweb.edit_peer, args=(node, "add", "192.168.1.9"))
    edit.start()
    assert read.wait(5)
    joiner = SimpleNamespace(mybrahma=None, cfg=SimpleNamespace(identity_home=str(tmp_path)),
                             _mesh_key_replaced=lambda why: None)
    join = threading.Thread(target=ShardNode._adopt_mesh_key, args=(joiner, "the-keepers-key", True))
    join.start()
    join.join(0.3)
    go.set()
    edit.join(5)
    join.join(5)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["beacon_peers"] == ["192.168.1.9"]
    assert cfg["mesh_key"] == "the-keepers-key" and cfg["coordinator"] is False, "the join's key survives the edit"


# -- the real front -------------------------------------------------------------------------------

KEY = "membership-test-mesh-key-0123456789"


def _free_udp() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _Stand(pb_grpc.ClusterMeshServiceServicer):
    """A stand-in node with the real Membership and the real Control for the front's ops."""

    Control = ShardNode.Control
    _front_op = ShardNode._front_op

    def __init__(self, nid: int, port: int, coordinator: bool = False):
        self.node_id, self.mybrahma, self.views = nid, None, []
        self.discovery = Membership(_info(nid, coordinator=coordinator), group="239.255.10.1", port=port,
                                    interface="127.0.0.1", interval_s=0.1, miss_limit=3, on_view=self.views.append)

    def in_view(self):
        return set((self.discovery.view or {}).get("members") or {})


async def _until(cond, timeout=10.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        await asyncio.sleep(0.05)
    return False


async def test_two_fronts_give_their_nodes_one_view_and_a_leaving_node_leaves_it(tmp_path):
    from frontkit import Front
    port = _free_udp()
    a, b = _Stand(1, port, coordinator=True), _Stand(2, port)
    fa = await Front(a, str(tmp_path / "a"), cluster_key=KEY).start()
    fb = await Front(b, str(tmp_path / "b"), cluster_key=KEY).start()
    try:
        assert await _until(lambda: a.in_view() == b.in_view() == {"1", "2"}), (a.in_view(), b.in_view())
        assert a.discovery.is_leader and b.discovery.leader_id == 1
        assert set(b.discovery.peers) == {1, 2} and b.discovery.view["epoch"] == a.discovery.view["epoch"]
        snap = await fa.server.control.request({"op": "members"})
        assert snap["ok"] and set(snap["view"]["members"]) == {"1", "2"}
        b.discovery.update_info(xprec="fp16")              # a record change reaches the other node's view
        assert await _until(lambda: (a.discovery.view["members"].get("2") or {}).get("xprec") == "fp16")
        # a LAN caller cannot speak for the front: front_* ops are refused at its ports
        import grpc
        ch = rpc.lan_channel(fa.lan, KEY)
        try:
            with pytest.raises(grpc.aio.AioRpcError) as e:
                await pb_grpc.ClusterMeshServiceStub(ch).Control(
                    pb.ControlRequest(op="front_membership", json=json.dumps({"view": {"members": {}}})), timeout=5)
            assert e.value.code() == grpc.StatusCode.PERMISSION_DENIED
        finally:
            await ch.close()
        assert set(a.discovery.view["members"]) == {"1", "2"}
    finally:
        await fb.stop()
    try:
        assert await _until(lambda: a.in_view() == {"1"}), "the leave beacon takes it out at once"
    finally:
        await fa.stop()
