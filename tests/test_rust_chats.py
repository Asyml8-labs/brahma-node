# SPDX-License-Identifier: AGPL-3.0-only
"""The node's chats run in brahma-expertd's Rust token loop (native/dataplane/src/chat/node.rs):
a real node process on the tiny model answers a session through hfengine.generate, which asks
its front (`generate`), and the front renders the prompt from the model's own chat template
(chat_template.jinja) with brahma-engine's Jinja renderer. And the token side of the node imports
without torch. The chat page's POST /api/chat is the front's too (dashfront.rs)."""
import asyncio
import glob
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from brahma import controlclient, ports
from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
from brahma.rpc import control, lan_channel
from test_gateway import _free_port
from tinymodel import write_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "rust-chats"


def test_the_token_side_imports_without_torch():
    code = "import sys, brahma.hfengine; sys.exit(1 if 'torch' in sys.modules else 0)"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr or "brahma.hfengine imported torch"


def _udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def node(tmp_path_factory):
    if controlclient.find_binary() is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    data = tmp_path_factory.mktemp("data")
    model = write_model(tmp_path_factory.mktemp("model") / "tiny", name="Tiny Rust")
    home = tmp_path_factory.mktemp("home")
    env = {**os.environ, "BRAHMA_MCAST_PORT": str(_udp_port()), "BRAHMA_CLUSTER_KEY": KEY, "BRAHMA_HOME": str(home)}
    cmd = [sys.executable, "-m", "brahma.node", "--node-id", "1", "--port", str(_free_port()), "--board", "1",
           "--data-dir", str(data), "--dashboard-port", str(_free_port()), "--profile-disk-mb", "8",
           "--model-dir", model, "--coordinator"]
    log = open(data / "n1.log", "w")
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    yield {"data": data, "proc": p, "home": home}
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        p.kill()
    log.close()


async def _stub(data, timeout=90):
    t0 = time.time()
    while time.time() - t0 < timeout:
        got = ports.read(str(data), 1)
        if got and got.get("lan"):
            ch = lan_channel(f"127.0.0.1:{int(got['lan'])}", KEY)
            return ch, pb_grpc.ClusterMeshServiceStub(ch)
        await asyncio.sleep(0.2)
    raise TimeoutError("the node did not report its port")


async def _session(s, req, timeout=180):
    """run_session once the model is loaded (the first call loads it; a node still starting refuses)."""
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            return await control(s, "run_session", req, timeout=120)
        except Exception as e:
            last = e
            await asyncio.sleep(1)
    raise AssertionError(f"no reply: {last}")


def test_a_node_replies_through_its_fronts_token_loop(node):
    async def run():
        ch, s = await _stub(node["data"])
        try:
            chat = {"messages": [{"role": "user", "content": "Hello there"}], "max_new": 6, "temperature": 0,
                    "token_ids": True}
            first = await _session(s, chat)
            again = await control(s, "run_session", chat, timeout=120)
            raw = await control(s, "run_session", {"prompt": "abc", "max_new": 3, "temperature": 0}, timeout=120)
            return first, again, raw
        finally:
            await ch.close()
    first, again, raw = asyncio.run(run())
    log = (node["data"] / "n1.log").read_text(errors="replace")
    assert first.get("node") == 1, f"{first}\n{log[-4000:]}"
    assert first["model"] == "Tiny Rust"
    assert 1 <= first["new_tokens"] <= 6 and first["stop"] in ("eos", "length")
    # the prompt is the node's chat template, rendered by Python and tokenized there
    assert first["prompt_ids"][:2] == [257, ord("u")] and first["prompt_tokens"] == len(first["prompt_ids"])
    assert len(first["token_ids"]) == first["new_tokens"]
    assert isinstance(first["text"], str)
    assert again["text"] == first["text"] and again["token_ids"] == first["token_ids"]     # greedy
    assert again["privacy"]["mode"] == "private"
    assert 1 <= raw["new_tokens"] <= 3 and raw["node"] == 1


def test_the_mesh_push_names_the_routed_members_the_node_can_reach():
    """chat_mesh (hfengine.mesh_state): the registry's routes, and each member they name as the
    front's client dials it: a LAN member plainly, a federated one by its pinned certificate and
    session, a far one through its leader; members with no channel and this node are left out."""
    import base64
    from types import SimpleNamespace

    from brahma import hfengine

    async def call_coordinator(op, timeout=0):
        assert op == "routes_all"
        return {"L0.E0": {"version": 3, "hosts": [1, 2]}, "L0.E1": {"version": 1, "hosts": [3, 4, 5]}}

    def route_of(nid):
        if nid == 5:
            raise ConnectionError("no verified channel")
        return ("10.0.0.9:7000", 4) if nid == 4 else ("ignored", None)
    members = {1: {"host": "127.0.0.1", "port": 1}, 2: {"host": "10.0.0.2", "port": 7002, "xq": 7102, "board": 2},
               3: {"host": "203.0.113.3", "port": 7003, "key": "k3"}, 4: {"host": "198.51.100.4", "port": 7004},
               5: {"host": "10.0.0.5", "port": 7005}}
    node = SimpleNamespace(
        node_id=1, members=members, cfg=SimpleNamespace(board=1, expert_quic="on"), route_of=route_of,
        wire_encoding=lambda nid: 1, federated_link=lambda nid: nid == 3, call_coordinator=call_coordinator,
        trust=SimpleNamespace(trusted=lambda nid: nid != 3,
                              operator=lambda nid: "own" if nid != 3 else "net:203.0.113.0/24"), routing=SimpleNamespace(trust=lambda nid: 1.0),
        peers=SimpleNamespace(pin_der={"203.0.113.3:7003": b"\x30\x82der"}, sessions={"203.0.113.3:7003": "tok"}))
    got = asyncio.run(hfengine.mesh_state(node))
    assert got["op"] == "chat_mesh" and got["node_id"] == 1 and got["board"] == 1
    assert {r["expert"]: (r["version"], r["hosts"]) for r in got["routes"]} == {"L0.E0": (3, [1, 2]),
                                                                              "L0.E1": (1, [3, 4, 5])}
    hosts = {h["id"]: h for h in got["hosts"]}
    assert sorted(hosts) == [2, 3, 4]
    assert hosts[2]["addr"] == "10.0.0.2:7002" and hosts[2]["quic"] == "10.0.0.2:7102" and hosts[2]["trusted"]
    assert hosts[2]["max_bytes"] == hfengine.WIRE_BATCH_BYTES and hosts[2]["board"] == 2 and hosts[2]["lan"]
    assert base64.b64decode(hosts[3]["cert"]) == b"\x30\x82der" and hosts[3]["session"] == "tok"
    assert not hosts[3]["trusted"] and not hosts[3]["lan"] and hosts[3]["max_bytes"] == hfengine.FEDERATION_BATCH_BYTES
    assert hosts[4]["addr"] == "10.0.0.9:7000" and hosts[4]["via"] == 4 and "cert" not in hosts[4]
    # the per-chat privacy rules the front applies (chat/privacy.rs): who runs each host, the cap
    # and the trusted edge, and no WAN decode or spot checks unless the node says so
    assert hosts[2]["operator"] == "own" and hosts[3]["operator"] == "net:203.0.113.0/24"
    assert not hosts[3]["wan"] and not hosts[3]["public"] and hosts[3]["rate"] == 0.0
    assert got["max_share"] == 0.5 and got["edge_layers"] == 1 and got["decode_wan"] == "never"

    async def unreachable(op, timeout=0):
        raise ConnectionError("no coordinator")
    node.call_coordinator = unreachable
    got = asyncio.run(hfengine.mesh_state(node))
    assert got["routes"] == [] and got["hosts"] == []


def _chat_post(home, body: dict, timeout=180):
    """POST /api/chat on the node's dashboard port with its launch key: (status, events or error)."""
    import urllib.error
    import urllib.request
    t0 = time.time()
    while time.time() - t0 < timeout:
        keys = glob.glob(os.path.join(str(home), "run", "dashboard-*.json"))
        if keys:
            break
        time.sleep(0.2)
    else:
        raise AssertionError("the dashboard did not publish its launch key")
    with open(keys[0]) as f:
        key = json.load(f)
    port = int(os.path.basename(keys[0])[len("dashboard-"):-len(".json")])
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "X-Brahma-Local": key["secret"]})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read().decode()
            return r.status, [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_the_chat_page_runs_in_the_front(node):
    msgs = [{"role": "user", "content": "Hello there"}]
    t0, st, got = time.time(), None, None
    while time.time() - t0 < 180:                      # the first chat waits for the model to load
        st, got = _chat_post(node["home"], {"messages": msgs, "max_new": 4, "temperature": 0})
        if st == 200 and got and got[-1]["type"] == "done":
            break
        time.sleep(1)
    log = (node["data"] / "n1.log").read_text(errors="replace")
    assert st == 200 and got[-1]["type"] == "done", f"{st} {got}\n{log[-4000:]}"
    # only the front checks the shape of messages: the answer is the front's
    st, err = _chat_post(node["home"], {"messages": 3})
    assert (st, err.get("error")) == (400, "messages must be a list")
    # a spoken reply runs in the front too (chatapi/speak.rs), with no tts model here: still done
    st, got = _chat_post(node["home"], {"messages": msgs, "max_new": 4, "temperature": 0, "speak": True})
    assert st == 200 and got[-1]["type"] == "done", (st, got)
