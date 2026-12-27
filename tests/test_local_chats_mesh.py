# SPDX-License-Identifier: AGPL-3.0-only
"""--local-chats in a real mesh: two node processes on the tiny model share its experts, and each
reply's trace names the node that computed every expert. A node that holds the whole model computes its
own chats alone and still answers the other node's calls."""
import os
import signal
import subprocess
import sys
import time

import pytest

from brahma import controlclient
from test_gateway import _free_port
from test_rust_chats import ROOT, _chat_post, _udp_port
from tinymodel import write_model


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Node 1 (coordinator, --local-chats at its default, on) and node 2 (off)."""
    if controlclient.find_binary() is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    data, homes, procs, logs = tmp_path_factory.mktemp("data"), {}, [], []
    model = write_model(tmp_path_factory.mktemp("model") / "tiny", name="Tiny Pair")
    mcast = str(_udp_port())
    for i in (1, 2):
        homes[i] = tmp_path_factory.mktemp(f"home{i}")
        env = {**os.environ, "BRAHMA_MCAST_PORT": mcast, "BRAHMA_CLUSTER_KEY": "local-chats", "BRAHMA_HOME": str(homes[i])}
        cmd = [sys.executable, "-m", "brahma.node", "--node-id", str(i), "--port", str(_free_port()), "--board", str(i),
               "--data-dir", str(data), "--dashboard-port", str(_free_port()), "--profile-disk-mb", "8",
               "--max-cache-mb", "512", "--no-emulate", "--model-dir", model,
               *(["--coordinator"] if i == 1 else ["--member-ui", "--local-chats", "off"])]
        logs.append(open(data / f"n{i}.log", "w"))
        procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=logs[-1], stderr=subprocess.STDOUT))
    yield {"data": data, "homes": homes}
    for p in procs:
        p.send_signal(signal.SIGTERM)
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    for f in logs:
        f.close()


def _computed_by(home) -> tuple[set, str]:
    """The nodes that computed a new chat's experts, as its trace names them, and how it went."""
    try:
        status, events = _chat_post(home, {"messages": [{"role": "user", "content": "Hello there"}], "max_new": 6,
                                           "temperature": 0, "topology": True})
    except OSError as e:                                         # still starting
        return set(), str(e)
    if status != 200:
        return set(), f"{status} {events}"
    return {int(c["host"]) for e in events for c in e.get("calls") or []}, str(events)[:2000]


def test_a_node_that_keeps_its_chats_computes_every_expert_and_still_serves_the_other(pair):
    t0, hosts, said = time.time(), set(), ""
    while time.time() - t0 < 150 and hosts != {1, 2}:            # node 2 joins and takes its share
        time.sleep(1)
        hosts, said = _computed_by(pair["homes"][2])
    logs = "\n".join((pair["data"] / f"n{i}.log").read_text(errors="replace")[-3000:] for i in (1, 2))
    assert hosts == {1, 2}, f"node 2's chat ran on {hosts}: {said}\n{logs}"
    hosts, said = _computed_by(pair["homes"][1])
    assert hosts == {1}, f"node 1's chat ran on {hosts}: {said}\n{logs}"
    hosts, said = _computed_by(pair["homes"][2])
    assert hosts == {1, 2}, f"node 1 stopped answering node 2: {hosts}: {said}"
