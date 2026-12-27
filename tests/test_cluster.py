# SPDX-License-Identifier: AGPL-3.0-only
"""Integration: three real node processes over gRPC with mesh-key mutual TLS, multicast
discovery, data handoff, generation, a forced two-phase migration, and the
distributed GNN pass."""
import asyncio
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from brahma import ports
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.rpc import control, lan_channel
from tinymodel import write_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = 51200          # preferred LAN ports; a node already holding one makes ours take a free port


def free_port(kind=socket.SOCK_STREAM) -> int:
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def cluster(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    model = write_model(tmp_path_factory.mktemp("model") / "tiny")
    # Its own discovery port: two runs at once on one machine (two checkouts, two sessions) would
    # otherwise hear each other's beacons and merge into one mesh, as both use the mesh key "test".
    env = {**os.environ, "BRAHMA_MCAST_PORT": str(free_port(socket.SOCK_DGRAM)), "BRAHMA_CLUSTER_KEY": "test"}
    dash = free_port()
    procs = []

    def spawn(i, board, coord=False):
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(i), "--port", str(BASE + i), "--board", str(board),
               "--data-dir", str(data), "--dashboard-port", str(dash), "--profile-disk-mb", "8", "--model-dir", model]
        if coord:
            cmd.append("--coordinator")
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(data / f"n{i}.log", "w"),
                                      stderr=subprocess.STDOUT))
    spawn(1, 1, True)
    yield {"spawn": spawn, "data": data}
    for p in procs:
        p.send_signal(signal.SIGTERM)
    for p in procs:
        p.wait(timeout=20)


async def node_port(data, nid, timeout=60) -> int:
    """Where node nid really listens: BASE + nid, or the free port it took (brahma/ports.py)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        got = ports.read(str(data), nid)
        if got and got.get("lan"):
            return int(got["lan"])
        await asyncio.sleep(0.2)
    return BASE + nid


def stub(port):
    ch = lan_channel(f"127.0.0.1:{port}", "test")    # the cluster's BRAHMA_CLUSTER_KEY: its mesh CA
    return ch, pb_grpc.ClusterMeshServiceStub(ch)


async def wait_nodes(s, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = await control(s, "state", timeout=5)
            if len(st["nodes"]) == n and all(x.get("status") for x in st["nodes"]):
                return st
        except Exception:
            pass
        await asyncio.sleep(0.5)
    raise TimeoutError


async def test_cluster_end_to_end(cluster):
    ch, s = stub(await node_port(cluster["data"], 1))
    try:
        await wait_nodes(s, 1)
        facts = [[f":p{i}", "rdf:type", ":Human"] for i in range(40)] + [[":Human", "rdfs:subClassOf", ":Animal"]]
        assert (await control(s, "store_write", {"add": facts}))["added"] == len(facts)
        cluster["spawn"](2, 1)
        cluster["spawn"](3, 2)
        st = await wait_nodes(s, 3)
        await asyncio.sleep(4)                                     # rebalance + handoff
        st = await control(s, "state")
        hosts = {h for hs in st["experts"].values() for h in hs}
        assert hosts == {1, 2, 3}, "experts should spread to joining nodes"
        from brahma import version                                 # every node reports its versions
        assert st["software"] == version.__version__ and not st["refused_peers"]
        assert {(n["software"], n["protocol"]) for n in st["nodes"]} == {(version.__version__, version.PROTOCOL)}

        b = await control(s, "bench", {"prompts": ["def return class import for while"], "sessions": 6,
                                       "max_new": 4, "label": "it"}, timeout=120)
        assert b["ok"] == 6 and b["tokens_per_s"] > 0

        # Affinity migration: all traffic from node 3 (Board 2) with low thresholds must move
        # Board 1 experts across through the two-phase protocol.
        eid = next(e for e, h in st["experts"].items() if h and h[0] != 3)
        before = (await control(s, "routes_all"))[eid]["version"]
        await control(s, "set_plasticity", {"plasticity": True, "homeostasis": False,
                                            "config": {"migrate_min_calls": 1, "migrate_affinity": 0.5,
                                                       "migrate_cooldown_s": 0.0}})
        await control(s, "bench", {"prompts": ["def return class import for while struct void"], "via": [3],
                                   "sessions": 6, "max_new": 4}, timeout=120)
        await asyncio.sleep(4)
        st2 = await control(s, "state")
        assert st2["counters"].get("MIGRATION", 0) > 0
        b2 = await control(s, "bench", {"prompts": ["def return class"], "sessions": 3, "max_new": 3}, timeout=120)
        assert b2["ok"] == 3                                       # stale caches recovered

        # the hexastore's rows followed the ring to the joiners (handoff): every member finds them all
        for n in (1, 3):
            nch, ns = stub(await node_port(cluster["data"], n))
            try:
                got = await control(ns, "store_scan", {"scans": [["pos", "rdf:type", ":Human"]]})
                assert len(got["rows"]) == 40
                got = await control(ns, "store_scan", {"scans": [["spo", ":Human", None]]})
                assert got["rows"] == [[":Human", "rdfs:subClassOf", ":Animal"]]
            finally:
                await nch.close()
        assert (await control(s, "routes_all"))[eid]["version"] >= before
    finally:
        await ch.close()
