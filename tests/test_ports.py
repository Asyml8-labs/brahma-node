# SPDX-License-Identifier: AGPL-3.0-only
"""A node takes a free port when its configured LAN or dashboard port is held by another program,
records what it got in <data dir>/node_NN/ports.json, and refuses to start a second copy of a
node that is already running. brahma status / open and the launchers read the record."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import urllib.request

import pytest

from brahma import ports
from brahma.auth import local
from brahma.config import NodeConfig
from brahma.dashboard import Dashboard
from test_media import FakeCoord


def held_port():
    """A listening socket some other program could have left on a port."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    return s, s.getsockname()[1]


@pytest.fixture
def other_brahma():
    """A live process whose command line names brahma, as a running node's does."""
    # The padding makes the command line longer than 80 columns, as a node started from a deep
    # virtualenv path can be: "brahma" must still be found past the point Linux ps cuts at.
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)  " + "#" * 80, "brahma.node"])
    yield p.pid
    p.kill()
    p.wait()


def _why(pid):
    """What the liveness check sees of pid, for a failure message."""
    ps = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True)
    try:
        cmdline = open(f"/proc/{pid}/cmdline", "rb").read()
    except OSError as e:
        cmdline = repr(e)
    return f"ps rc={ps.returncode} out={ps.stdout!r} err={ps.stderr!r} cmdline={cmdline!r}"


def test_record_round_trip_and_stale_files(tmp_path, other_brahma):
    d = ports.node_dir(str(tmp_path), 7)
    ports.write(d, lan=51207)
    ports.write(d, dashboard=8077)                     # merged with what this process wrote before
    with open(os.path.join(d, ports.FILE)) as f:
        assert json.load(f) == {"lan": 51207, "dashboard": 8077, "pid": os.getpid()}
    # This process's own record is not "another copy running".
    assert ports.running_pid(d) is None
    ports.clear(d)
    assert not os.path.exists(os.path.join(d, ports.FILE))

    # A record left by a live brahma process counts; one whose process has gone does not.
    with open(os.path.join(d, ports.FILE), "w") as f:
        json.dump({"pid": other_brahma, "lan": 51207, "dashboard": 9100}, f)
    assert ports.running_pid(d) == other_brahma, _why(other_brahma)
    assert ports.get(str(tmp_path), 7, "dashboard", 8077) == 9100
    gone = subprocess.Popen([sys.executable, "-c", "pass", "brahma.node"])
    gone.wait()
    with open(os.path.join(d, ports.FILE), "w") as f:
        json.dump({"pid": gone.pid, "dashboard": 9100}, f)
    assert ports.read(str(tmp_path), 7) is None
    assert ports.get(str(tmp_path), 7, "dashboard", 8077) == 8077
    ports.clear(d)                                     # not ours: left alone
    assert os.path.exists(os.path.join(d, ports.FILE))


def test_lan_port_falls_back_to_a_free_port(tmp_path):
    """The node's front takes the LAN port; a taken one moves to a free port, which the node's
    config (and so its beacon) carries."""
    from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
    from frontkit import Front
    holder, busy = held_port()

    async def go():
        front = Front(pb_grpc.ClusterMeshServiceServicer(), str(tmp_path / "a"))
        front.cfg.port = busy
        await front.start()
        moved = front.cfg.port
        assert moved and moved != busy and front.lan == f"127.0.0.1:{moved}"
        await front.stop()

        again = Front(pb_grpc.ClusterMeshServiceServicer(), str(tmp_path / "b"))   # free again: used as asked
        again.cfg.port = moved
        await again.start()
        assert again.cfg.port == moved
        await again.stop()
    try:
        asyncio.run(go())
    finally:
        holder.close()


def test_second_copy_of_a_running_node_is_refused(tmp_path, other_brahma):
    from brahma.node import run_node
    d = ports.node_dir(str(tmp_path), 2)
    os.makedirs(d)
    with open(os.path.join(d, ports.FILE), "w") as f:
        json.dump({"pid": other_brahma, "lan": 51202}, f)
    cfg = NodeConfig(node_id=2, host="127.0.0.1", port=0, data_dir=str(tmp_path))
    with pytest.raises(SystemExit, match="already running"):
        asyncio.run(run_node(cfg, None))


def test_a_starting_node_claims_its_directory_first(tmp_path, monkeypatch):
    # before the LAN port, the store and the profile: a second copy started meanwhile is refused
    import brahma.node as node_mod
    d = ports.node_dir(str(tmp_path), 3)
    seen = {}

    def first_setup_step(*a, **kw):                     # set_native runs before the store and profile
        with open(os.path.join(d, ports.FILE)) as f:
            seen.update(json.load(f))
        raise SystemExit("stop here")
    monkeypatch.setattr(node_mod.kernels, "set_native", first_setup_step)
    cfg = NodeConfig(node_id=3, host="127.0.0.1", port=0, data_dir=str(tmp_path))
    with pytest.raises(SystemExit, match="stop here"):
        asyncio.run(node_mod.run_node(cfg, None))
    assert seen == {"pid": os.getpid()}


async def test_dashboard_falls_back_and_records_its_port(tmp_path):
    holder, busy = held_port()
    coord = FakeCoord()
    coord.node.dir = ports.node_dir(str(tmp_path), 1)
    dash = Dashboard(coord, busy)
    try:
        await dash.start()
        assert dash.server is not None and dash.port != busy     # before: no chat page at all
        assert ports.read_dir(coord.node.dir) is None             # this process's own record
        with open(os.path.join(coord.node.dir, ports.FILE)) as f:
            assert json.load(f)["dashboard"] == dash.port
        # The launch key (auth/local.py) is named by the port the dashboard really has.
        assert local.read(dash.port) is not None and local.read(busy) is None
        assert dash.local.port == dash.port and local.read(dash.port)["secret"] == dash.local.secret

        def get():
            req = urllib.request.Request(f"http://127.0.0.1:{dash.port}/chat", headers=local.headers(dash.port))
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        assert await asyncio.to_thread(get) == 200
    finally:
        await dash.stop()
        holder.close()


def test_cli_uses_the_port_the_node_took(tmp_path, other_brahma):
    from brahma import cli
    cfg = {"data_dir": str(tmp_path), "node_id": 5, "dashboard_port": 8077}
    assert cli.dash_port(cfg) == 8077
    d = ports.node_dir(str(tmp_path), 5)
    os.makedirs(d)
    with open(os.path.join(d, ports.FILE), "w") as f:
        json.dump({"pid": other_brahma, "dashboard": 53001}, f)
    assert cli.dash_port(cfg) == 53001
