# SPDX-License-Identifier: AGPL-3.0-only
"""A far peer that only the leader allowlists joins a LAN of any size: the leader's view admits it
once the LAN members say they call far peers through the leader, and members route their calls for
it through the leader's LAN port. The leader's front forwards them over its session
(native/dataplane/src/gateway.rs; its refusals are native/dataplane/tests/gateway.rs). Last, node
processes: a coordinator with a relay, nine plain LAN members and one node reachable only through
the relay."""
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import types

import pytest

from brahma import identity
from brahma import membership as federation
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.node import ShardNode, _route
from brahma.rpc import control, lan_channel
from tinymodel import write_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# -- admission (who joins the view, and its `gw`, is the front's: native/dataplane/tests/membership.rs) --

def test_a_relayed_view_cannot_name_a_bad_gateway():
    assert federation.clean_member({"capacity": 1.0, "gw": 7})["gw"] == 7
    for bad in ("7", 7.0, True, -1, 1 << 40, [7]):
        assert "gw" not in federation.clean_member({"capacity": 1.0, "gw": bad})


# -- routing on a member -----------------------------------------------------------------

def _member(members, leader=1, federation_on=False, pins=()):
    peers = types.SimpleNamespace(pins=set(pins))
    disc = types.SimpleNamespace(peers={n: dict(m) for n, m in members.items() if not m.get("key")})
    n = types.SimpleNamespace(node_id=2, members=members, view_leader=leader, peers=peers, discovery=disc,
                              federation=object() if federation_on else None, federated={})
    n.via_gateway = lambda nid: ShardNode.via_gateway(n, nid)
    return n


def test_a_member_calls_a_far_peer_through_the_leader_only():
    lan = {1: {"host": "10.0.0.1", "port": 50051}, 2: {"host": "10.0.0.2", "port": 50051}}
    far = {"host": "127.0.0.1", "port": 40000, "key": "kf", "gw": 1}
    n = _member({**lan, 9: far})
    assert _route(n, 9) == ("10.0.0.1:50051", 9)
    assert _route(n, 1) == ("10.0.0.1:50051", None)          # LAN members: direct, as before
    assert ShardNode.via_gateway(n, 9) and not ShardNode.via_gateway(n, 1)
    assert ShardNode.federated_link(n, 9)                     # cut to the far port's message size
    lapsed = _member({**lan, 9: far}, pins={"127.0.0.1:40000"})    # pinned once, own session lapsed
    assert _route(lapsed, 9) == ("10.0.0.1:50051", 9) and ShardNode.via_gateway(lapsed, 9)   # native path agrees
    for bad in ({**far, "gw": 3},                             # not the leader of this node's view
                {**far, "gw": 2},                             # this node itself
                {**far, "gw": None}, {**far, "gw": "1"}):
        with pytest.raises(ConnectionError):
            _route(_member({**lan, 9: bad}), 9)
    with pytest.raises(ConnectionError):                     # a leader entry that is itself keyed
        _route(_member({1: {**lan[1], "key": "kl"}, 2: lan[2], 9: far}), 9)
    # with federation on, the leader must be a LAN member whose beacons this node hears at that address
    n = _member({**lan, 9: far}, federation_on=True)
    n.discovery.peers[1]["host"] = "10.0.0.99"
    with pytest.raises(ConnectionError):
        _route(n, 9)


# -- node processes: a coordinator with a relay, nine plain LAN members, one node behind NAT ----

def _free_port() -> int:
    """A free port left in TIME_WAIT. The nodes bind their ports seconds or minutes after this test
    picks them, and on a busy runner a plain bind(0) port goes to another program in between (an
    outgoing connection's local port). A port in TIME_WAIT is handed to no bind(0) or connect for a
    minute, while a server binding it with SO_REUSEADDR (brahma-expertd, the dashboard) still can."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        with socket.create_connection(("127.0.0.1", port)):
            conn, _ = s.accept()
            conn.close()                          # this side closes first, so the port is in TIME_WAIT
    return port


MEMBERS = 9                                       # more than the 8 circuits one relay gives one listener


async def test_a_node_behind_nat_joins_a_lan_larger_than_the_relay_circuit_cap(tmp_path):
    """Only the coordinator and the far node are configured for each other. The members get a
    mesh key and nothing else: no identity, no federation port, no allowlist."""
    ha, hf = tmp_path / "a", tmp_path / "f"
    ka, kf = identity.load_or_create(str(ha)).key, identity.load_or_create(str(hf)).key
    ia, i_f = identity.ring_id(ka), identity.ring_id(kf)
    fa, ff, rport = _free_port(), _free_port(), _free_port()
    (ha / "config.json").write_text(json.dumps({"peers": {kf: f"relay:{ka}@127.0.0.1:{rport}"}, "trusted": []}))
    (hf / "config.json").write_text(json.dumps({"peers": {ka: f"127.0.0.1:{fa}"}, "trusted": [ka]}))
    ids = [ia] + [n for n in range(101, 101 + MEMBERS + 2) if n not in (ia, i_f)][:MEMBERS]
    lan = {n: _free_port() for n in ids + [i_f]}
    mcast = 44000 + os.getpid() % 1000
    model = write_model(tmp_path / "model", layers=4, experts=32)     # 4 layers: the zone plan can give the far site one
    procs = []

    def spawn(nid, extra, key, mc):
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(nid), "--host", "127.0.0.1",
               "--port", str(lan[nid]), "--data-dir", str(tmp_path / f"d{nid}"), "--dashboard-port", str(_free_port()),
               "--profile-disk-mb", "8", "--placement", "board", "--beacon-peer", "127.0.0.1",
               "--privacy-default", "mesh", "--model-dir", model,
               "--decode-wan", "allow", *extra]           # decode steps may use the far node before it is measured
        env = {**os.environ, "BRAHMA_CLUSTER_KEY": key, "BRAHMA_MCAST_PORT": str(mc), "BRAHMA_BEACON_PEERS": "",
               "BRAHMA_HOME": str(tmp_path / f"home{nid}"), "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "1"}
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(tmp_path / f"n{nid}.log", "w"),
                                      stderr=subprocess.STDOUT))

    def logs():
        return "\n".join(f"--- {p.name}\n{p.read_text()[-1500:]}" for p in sorted(tmp_path.glob("n*.log")))

    async def wait(stub, done, what, tries=240):
        st = None
        for _ in range(tries):
            try:
                st = await control(stub, "state", timeout=5)
                if done(st):
                    return st
            except Exception:
                pass
            await asyncio.sleep(0.5)
        pytest.fail(f"{what}; last state nodes={st and sorted(n['node_id'] for n in st['nodes'])}\n{logs()}")

    spawn(ia, ["--coordinator", "--assign-after", str(MEMBERS + 1), "--identity-home", str(ha),
               "--federation-port", str(fa), "--public-host", "127.0.0.1", "--relay-port", str(rport),
               "--zone", "site-0"], "site", mcast)
    for n in ids[1:]:
        spawn(n, ["--zone", "site-0"], "site", mcast)
    ca = lan_channel(f"127.0.0.1:{lan[ia]}", "site")
    cf = lan_channel(f"127.0.0.1:{lan[i_f]}", "home")
    sa = pb_grpc.ClusterMeshServiceStub(ca)
    try:
        await wait(sa, lambda st: len(st["nodes"]) == MEMBERS + 1 and st["experts"] and all(st["experts"].values()),
                   "the LAN did not form")
        spawn(i_f, ["--identity-home", str(hf), "--federation-port", str(ff), "--relay-via",
                    f"{ka}@127.0.0.1:{rport}", "--zone", "site-home"], "home", mcast + 1)
        st = await wait(sa, lambda st: i_f in {n["node_id"] for n in st["nodes"]}
                        and i_f in {h for hs in st["experts"].values() for h in hs},
                        "the far node did not enter the coordinator's view and placement")
        assert len(st["nodes"]) == MEMBERS + 2
        member = pb_grpc.ClusterMeshServiceStub(lan_channel(f"127.0.0.1:{lan[ids[1]]}", "site"))
        view = await control(member, "view", timeout=5)
        assert view["members"][str(i_f)]["gw"] == ia              # a plain member reaches it through A
        b = await control(sa, "bench", {"prompts": ["def return"], "sessions": 2 * (MEMBERS + 1), "max_new": 8},
                          timeout=300)
        assert b["ok"] == 2 * (MEMBERS + 1), (b["ok"], b["errors"])  # every token node, the plain members too
        tf = await control(pb_grpc.ClusterMeshServiceStub(cf), "telemetry", timeout=10)
        assert tf["served"] > 0                                    # tokens reached experts on the far node
        for _ in range(20):          # the gateway's counters reach telemetry with the front's next status
            t = await control(sa, "telemetry", timeout=10)
            gw = t["gateway"]
            if gw["forwarded"]:
                break
            await asyncio.sleep(0.5)
        assert gw["forwarded"] > 0 and gw["by_method"].get("DispatchExpertBatch", 0) > 0, gw   # members' tokens
        assert t["relay"]["listeners"] == 1 and t["relay"]["busiest"] <= 4, t["relay"]        # one session's channels
    finally:
        await ca.close()
        await cf.close()
        for p in procs:
            p.send_signal(signal.SIGTERM)
        for p in procs:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
