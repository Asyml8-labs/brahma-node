# SPDX-License-Identifier: AGPL-3.0-only
"""Picking a model that needs several computers switches the owner's linked ones too (brahma/meshswitch.py): which are
asked, told and left out, and, on real node processes that restart, where the small computer's chats then run."""
import asyncio
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import pytest
from test_chat_ui import _model
from test_gateway import _free_port
from test_rust_chats import ROOT, _chat_post, _udp_port
from tinymodel import write_model

from brahma import controlclient, meshswitch, models_api, overlayfiles, variants

PLAN = {"experts_total_gb": 60, "token_node_dense_gb_fp32": 10}        # 71 GB; the dense part alone needs 12


@pytest.fixture
def mesh(tmp_path, monkeypatch):
    """Node 1 (8 GB) with a model of its own and Big, and what each linked computer (2 to 4) answers. `answers[n]`:
    {op: its answer, or the exception}."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("BRAHMA_HOME", str(home))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api, "ram_gb", lambda: 8.0)
    models_api._restart.clear()
    own, big = _model(home, "own", "Own"), _model(home, "big", "Big")
    (big / "manifest.json").write_text(json.dumps({"plan": PLAN}))
    (home / "config.json").write_text(json.dumps({"model_dir": str(own), "coordinator": True, "mesh_key": "k"}))
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    hw = lambda gb, **kw: {"hw": {"ram_gb": gb, "disk_gb": 100.0}, **kw}
    yes = lambda i, **kw: {"ok": True, "id": i, "active": False, "coordinator": False, **kw}
    it = types.SimpleNamespace(home=home, big=big, asked=[], answers={
        2: {"model_check": yes("big"), "switch_model": {"ok": True}},
        3: {"model_check": yes("my-big"), "switch_model": {"ok": True}},
        4: {"model_check": yes("big"), "switch_model": {"ok": True}}})
    it.node = types.SimpleNamespace(
        node_id=1, spec=types.SimpleNamespace(source_dir=str(own), name="Own"), _loop=loop, stub_for=lambda n: n,
        members={1: {}, 2: hw(32.0), 3: hw(64.0), 4: hw(16.0), 5: hw(512.0, key="another site"), 6: {}},
        _config=lambda: json.loads((home / "config.json").read_text()))

    async def control(stub, op, payload=None, timeout=30.0):
        it.asked.append((stub, op, payload))
        r = it.answers[stub][op]
        if isinstance(r, Exception):
            raise r
        return r
    from brahma import rpc
    monkeypatch.setattr(rpc, "control", control)
    it.config = lambda: json.loads((home / "config.json").read_text())
    it.told = lambda: [(n, p["id"], p["coordinator"]) for n, op, p in it.asked if op == "switch_model"]
    it.pick = lambda: models_api.switch(it.node, "big")
    yield it
    models_api._restart.clear()
    loop.call_soon_threadsafe(loop.stop)


def test_the_pick_goes_to_every_linked_computer_the_biggest_first(mesh):
    status, r = mesh.pick()
    assert status == 200 and r["restarting"] and r["fit"] == "mesh" and models_api.restart_pending(), r
    assert mesh.told() == [(3, "my-big", True), (2, "big", False), (4, "big", False)]
    assert {n for n, _, _ in mesh.asked} == {2, 3, 4}, "a federated peer is not one of the owner's computers"
    assert {p["base"] for _, op, p in mesh.asked if op == "model_check"} == {overlayfiles.base_digest(str(mesh.big))}
    cfg = mesh.config()
    assert cfg["model_dir"] == str(mesh.big) and cfg["shared"] == {"away": True} and cfg["coordinator"] is False
    assert models_api.chats_away(mesh.node) and cfg["mesh_key"] == "k"
    assert "Node 3, Node 2 and Node 4" in r["message"] and r["left_out"] == []


def test_computers_that_cannot_are_left_out_by_name(mesh):
    mesh.node.members[7] = mesh.node.members[8] = {"hw": {"ram_gb": 64.0, "disk_gb": 1.0}}
    mesh.answers[2]["model_check"] = RuntimeError("model_check failed: unknown op model_check")
    mesh.answers[4]["model_check"] = TimeoutError()
    mesh.answers[7] = {"model_check": {"ok": False, "why": "missing"}}
    mesh.answers[8] = {"model_check": {"ok": False, "why": "<b>anything</b>"}}
    mesh.answers[3]["model_check"]["id"] = "big"
    mesh.node.members[3]["hw"]["ram_gb"] = 96.0
    status, r = mesh.pick()
    assert status == 200 and mesh.told() == [(3, "big", True)]
    assert "Node 2 needs a newer version" in r["message"] and "Node 4 didn't answer" in r["message"]
    assert "Node 7 doesn't have the model yet" in r["message"] and "Node 8 could not switch" in r["message"]
    assert [x["node_id"] for x in r["left_out"]] == [2, 4, 7, 8] and "<b>" not in r["message"]


def test_nothing_changes_when_the_ones_that_can_are_too_small_together(mesh):
    before = mesh.config()
    mesh.answers[3]["model_check"] = {"ok": False, "why": "missing"}
    status, r = mesh.pick()
    assert status == 409 and mesh.told() == [] and mesh.config() == before and not models_api.restart_pending()
    assert "Node 3 doesn't have the model yet" in r["error"] and "No model was changed" in r["error"]


def test_a_failure_part_way(mesh):
    mesh.answers[3]["switch_model"] = RuntimeError("switch_model failed: OSError")
    before = mesh.config()
    status, r = mesh.pick()                                 # the biggest fails first: nobody else is told
    assert status == 409 and [t[0] for t in mesh.told()] == [3] and mesh.config() == before
    mesh.asked.clear()
    mesh.node.members[2]["hw"]["ram_gb"] = 72.0             # now the others hold it without node 3 ...
    mesh.answers[3]["switch_model"], mesh.answers[2]["switch_model"] = {"ok": True}, TimeoutError()
    status, r = mesh.pick()                                 # ... and node 2, told first, does not answer
    assert status == 200 and mesh.told() == [(2, "big", True), (3, "my-big", True), (4, "big", False)]
    assert [x["node_id"] for x in r["left_out"]] == [2]


def test_a_computer_whose_answer_to_the_switch_is_lost_is_asked_again(mesh, monkeypatch):
    before, real = mesh.config(), asyncio.sleep
    monkeypatch.setattr(meshswitch, "CONFIRM_S", 0.5)
    monkeypatch.setattr(meshswitch.asyncio, "sleep", lambda s: real(0.01))
    yes = mesh.answers[3]["model_check"]
    replies = iter([yes, {"ok": False, "why": "restart"}, TimeoutError(), {**yes, "active": True, "coordinator": True}])

    class Lost(dict):                                       # node 3 restarts into the model; only its answer was lost
        def __getitem__(self, op):
            return TimeoutError() if op == "switch_model" else next(replies)
    mesh.answers[3] = Lost()
    status, r = mesh.pick()
    assert status == 200 and r["left_out"] == [] and [x["node_id"] for x in r["switched"]] == [3, 2, 4], r
    assert [c for _, _, c in mesh.told()] == [True, False, False] and mesh.config()["coordinator"] is False

    models_api._restart.clear()
    (mesh.home / "config.json").write_text(json.dumps(before))
    mesh.asked.clear()
    replies = iter([yes, *[TimeoutError()] * 1000])         # it never comes back: don't say that nothing changed
    status, r = mesh.pick()
    assert status == 409 and [n for n, _, _ in mesh.told()] == [3] and mesh.config() == before
    assert "Node 3 didn't confirm the switch" in r["error"] and "No other model was changed" in r["error"]


def test_one_that_runs_the_model_already_is_not_restarted(mesh):
    mesh.answers[3]["model_check"].update(active=True, coordinator=True)
    status, _ = mesh.pick()
    assert status == 200 and mesh.told() == [(2, "big", False), (4, "big", False)] and mesh.config()["coordinator"] is False


def test_a_model_of_its_own_ends_the_sharing(mesh):
    mesh.pick()
    mesh.node.spec.source_dir = str(mesh.big)
    models_api._restart.clear()
    mesh.asked.clear()
    status, _ = models_api.switch(mesh.node, "own")
    cfg = mesh.config()
    assert status == 200 and mesh.asked == [] and "shared" not in cfg and cfg["coordinator"] is True


def test_a_linked_computer_says_whether_it_can(mesh, monkeypatch):
    base = overlayfiles.base_digest(str(mesh.big))
    ask = lambda b=base: meshswitch.check(mesh.node, b)
    assert ask() == {"ok": True, "id": "big", "active": False, "coordinator": False}
    assert ask("manifest:sha256:0")["why"] == ask(None)["why"] == "missing"
    mesh.node.spec.source_dir, mesh.node.coordinator = str(mesh.big), object()
    assert ask() == {"ok": True, "id": "big", "active": True, "coordinator": True}
    mesh.node.spec.source_dir = str(mesh.home / "models" / "own")
    models_api._restart.set()
    assert ask()["why"] == "restart"
    models_api._restart.clear()
    monkeypatch.delenv(models_api.RUN_ENV)
    assert ask()["why"] == "no_run"


def test_a_biggest_computer_keeps_its_own_chats(mesh, monkeypatch):
    monkeypatch.setattr(models_api, "ram_gb", lambda: 64.0)
    models_api.write_model_config("big", coordinator=True)
    assert mesh.config()["shared"] == {"away": False} and not models_api.chats_away(mesh.node)


def test_an_abliterated_version_says_why_it_cannot_run_here(mesh, monkeypatch):
    monkeypatch.setattr(variants, "listing", lambda *a: [{"id": "v", "name": "V", "kind": "variant", "switch_to": "big"}])
    assert models_api.experimental(mesh.node)[0].get("switch_to") == "big"
    models_api.write_model_config("big", coordinator=False)
    x = models_api.experimental(mesh.node)[0]
    assert "too small" in x["why"] and "switch_to" not in x


# -- real nodes: `mybrahma run` processes that restart themselves ------------------------------------------------------

RUN = """import os, subprocess, sys
from brahma import cli, models_api
cli.MESH_MCAST_PORT = int(os.environ["TEST_MCAST"])
models_api.ram_gb = lambda: float(os.environ["TEST_RAM_GB"])
again = [sys.executable, os.path.abspath(__file__)]
if sys.platform == "win32":         # no exec there: the new node is a child, as models_api.reexec starts it
    models_api.reexec = lambda: sys.exit(subprocess.call(again))
else:
    models_api.reexec = lambda: os.execv(sys.executable, again)
if __name__ == "__main__":          # the node's helper process imports this file again
    cli.cmd_run(None)
"""


def _post(home, path, body, timeout=60):
    keys = glob.glob(os.path.join(str(home), "run", "dashboard-*.json"))
    if not keys:
        return 0, "not up yet"
    with open(keys[0]) as f:
        secret = json.load(f)["secret"]
    port = os.path.basename(keys[0])[len("dashboard-"):-len(".json")]
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Content-Type": "application/json", "X-Brahma-Local": secret},
                                 data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except (OSError, ValueError) as e:
        return 0, str(e)


def _stop(p):
    """Tell node process `p` to stop. On Windows it is killed with its children: after a restart, one of them is the node."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        p.send_signal(signal.SIGTERM)


def _until(ask, ok, seconds, logs):
    t0, r = time.time(), None
    while time.time() - t0 < seconds:
        r = ask()
        if ok(r):
            return r
        time.sleep(1)
    raise AssertionError(f"still {r}\n" + "\n".join(f"== {p}\n{p.read_text(errors='replace')[-4000:]}" for p in logs))


@pytest.fixture
def three(tmp_path):
    """Three computers of 8, 24 and 16 GB (as they tell each other), each on a tiny model of its own. All have
    Shared, whose manifest says 26 GB, 10 of them dense."""
    if controlclient.find_binary() is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    shared = write_model(tmp_path / "shared", name="Tiny Shared")
    with open(os.path.join(shared, "manifest.json"), "w") as f:
        json.dump({"plan": {"experts_total_gb": 15, "token_node_dense_gb_fp32": 10}}, f)
    (tmp_path / "run_node.py").write_text(RUN)
    mcast, homes, procs, logs = str(_udp_port()), {}, [], []
    for i, ram in ((1, 8), (2, 24), (3, 16)):
        home = homes[i] = tmp_path / f"home{i}"
        (home / "models").mkdir(parents=True)
        own = write_model(home / "models" / "own", name=f"Own {i}", ffn=16 + 8 * i)
        shutil.copytree(shared, home / "models" / ("shared" if i != 2 else "another-name"))
        (home / "config.json").write_text(json.dumps({
            "node_id": i, "mesh_key": "shared-switch", "coordinator": True, "host": "127.0.0.1", "bind_host": "127.0.0.1",
            "port": _free_port(), "dashboard_port": _free_port(), "model_dir": own, "data_dir": str(home / "data" / "own"),
            "cache_mb": 512, "lan": False, "auto_update": False, "activation_gate": False}))
        env = {**os.environ, "BRAHMA_HOME": str(home), "TEST_RAM_GB": str(ram), "TEST_MCAST": mcast,
               "PYTHONPATH": ROOT}
        logs.append(tmp_path / f"n{i}.log")
        with open(logs[-1], "w") as out:
            procs.append(subprocess.Popen([sys.executable, str(tmp_path / "run_node.py")], cwd=ROOT, env=env, stdout=out,
                                          stderr=subprocess.STDOUT))
    yield types.SimpleNamespace(homes=homes, logs=logs, procs=procs)
    for p in procs:
        _stop(p)
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()


def test_three_computers_switch_together_and_the_small_one_chats_through_the_biggest(three):
    models = lambda n: _post(three.homes[n], "/api/models", None)
    active = lambda r: r[0] == 200 and r[1]["active_name"]
    ask = {"messages": [{"role": "user", "content": "Hello there"}], "max_new": 6, "temperature": 0}

    def chat(n):
        try:
            return _chat_post(three.homes[n], ask)
        except OSError as e:
            return 0, str(e)
    done = lambda r: r[0] == 200 and r[1] and r[1][-1]["type"] == "done"
    _until(lambda: models(1), lambda r: r[0] == 200 and len(r[1]["linked"]) == 2, 120, three.logs)
    assert next(m for m in models(1)[1]["models"] if m["id"] == "shared")["fit"] == "mesh"
    status, r = _post(three.homes[1], "/api/models/switch", {"id": "shared"})
    assert status == 200 and [x["node_id"] for x in r["switched"]] == [2, 3] and r["left_out"] == [], r
    for n in (1, 2, 3):
        _until(lambda n=n: models(n), lambda r: active(r) == "Tiny Shared", 120, three.logs)
    # after the restarts the small one may see the 16 GB computer first, and chats there until it sees the biggest
    _until(lambda: chat(1), lambda r: done(r) and r[1][-1]["node"] == 2, 150, three.logs)
    for n, on in ((1, 2), (2, 2), (3, 3)):
        _, events = _until(lambda n=n: chat(n), done, 150, three.logs)
        assert events[-1]["node"] == on and events[-1]["new_tokens"] > 0, (n, events[-1])
    assert [json.loads((three.homes[n] / "config.json").read_text())["coordinator"] for n in (1, 2, 3)] == [False, True, False]

    _stop(three.procs[1])                                   # the biggest goes: the next one takes over
    three.procs[1].wait(timeout=30)
    _, events = _until(lambda: chat(1), done, 120, three.logs)
    assert events[-1]["node"] == 3
    _stop(three.procs[2])
    three.procs[2].wait(timeout=30)
    _, events = chat(1)
    assert events[-1]["type"] == "error" and "too small to run this model alone" in events[-1]["error"], events[-1]

    status, r = _post(three.homes[1], "/api/models/switch", {"id": "own"})           # back to its own, alone
    assert status == 200 and r["restarting"], r
    _until(lambda: models(1), lambda r: active(r) == "Own 1", 120, three.logs)
    _, events = _until(lambda: chat(1), done, 120, three.logs)
    assert events[-1]["node"] == 1
