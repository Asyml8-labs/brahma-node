# SPDX-License-Identifier: AGPL-3.0-only
"""What a fresh node does (and holds back) so its first chat is quick: the model's graph waits for
the chats to go quiet (coordinator._chats_quiet), and the experts the chat page's ideas use load first
(blueprint.py)."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from brahma import blueprint, expertd
from brahma._native import load_routing_profile
from brahma.coordinator import Coordinator
from brahma.expertd import ExpertServer


def _quiet(answers, quiet_s):
    """-> (seconds waited, times asked) by `_chats_quiet` while the front answers `answers` (then: no
    chat runs)."""
    left, asked = list(answers), []

    async def status():
        asked.append(1)
        return {"chatting": left.pop(0) if left else False}
    me = SimpleNamespace(node=SimpleNamespace(expertd=SimpleNamespace(status=status)))
    t = time.monotonic()
    asyncio.run(asyncio.wait_for(Coordinator._chats_quiet(me, quiet_s), 10))
    return time.monotonic() - t, len(asked)


def test_the_model_graph_waits_until_no_chat_has_run_for_a_while():
    assert _quiet([], 0.0)[1] == 0, "0 builds at once"
    assert _quiet([], 0.1)[0] >= 0.1
    assert _quiet([True, True, True], 0.1)[0] >= 0.4, "every running chat starts the wait again"


# -- the starter blueprints -----------------------------------------------------------------------
STARTERS = Path(__file__).parents[1] / "native/dataplane/src/pages/starters.json"
SHIPPED = sorted(Path(blueprint.DIR).glob("*.json"))


def _arch(d, **kw):
    return SimpleNamespace(**{"name": d["model"], "layers": d["layers"], "experts": d["experts"], **kw})


def test_a_blueprint_is_found_by_its_model_and_only_for_that_shape():
    assert SHIPPED
    for p in SHIPPED:
        d = json.loads(p.read_text())
        assert blueprint.path(_arch(d)) == str(p)
        assert blueprint.path(_arch(d, experts=d["experts"] + 1)) is None, "another model of the same name"
        assert blueprint.path(_arch(d, name="Nobody's model")) is None
    assert blueprint.path(None) is None


def test_the_shipped_blueprints_cover_the_ideas_the_chat_page_shows():
    ideas = json.loads(STARTERS.read_text())
    titles = [i["title"] for i in ideas["starters"] + ideas["ball"]]
    for p in SHIPPED:
        d = json.loads(p.read_text())
        assert [c["concept"] for c in d["concepts"]] == titles, f"record {p.name} again (examples/blueprint.rs)"
        freq = load_routing_profile(str(p))
        assert freq, "a routing profile the node reads"
        used = [0] * d["layers"]
        for c in d["concepts"]:
            masks = [int(h, 16) for h in c["experts"]]
            assert len(masks) == d["layers"] and all(0 < m < 1 << d["experts"] for m in masks)
            used = [a | b for a, b in zip(used, masks)]
        for layer, mask in enumerate(used):                  # every expert a concept names was counted
            assert all(f"{layer}.{e}" in freq for e in range(d["experts"]) if mask >> e & 1)


def test_a_new_node_loads_the_blueprints_experts_first(tmp_path, monkeypatch):
    """Until the node has a routing profile of its own, `sync` orders the hosted set by the shipped one."""
    d = json.loads(SHIPPED[0].read_text())
    sent = []

    async def request(req, timeout=0):
        sent.append(req)
        return {"hosted": [e["id"] for e in req["experts"]], "errors": {}}
    ids = [f"L0.E{e}" for e in range(d["experts"])]
    me = ExpertServer.__new__(ExpertServer)
    me.node = SimpleNamespace(dir=str(tmp_path), spec=SimpleNamespace(arch=_arch(d)), ram_budget_mb=0,
                              hosted_mb=lambda: 0.0, model_id="m", kernel_dtype="q8_0")
    me.cfg, me.dir, me.synced = SimpleNamespace(node_id=1), str(tmp_path), None
    me.control, me.native = SimpleNamespace(request=request), None
    me._wanted = lambda: {e: (f"/x/{e}", "q8_0", None, None, 0.0) for e in ids}
    monkeypatch.setattr(expertd.importweb, "imported", lambda: True)      # before that, coding goes first (test_chatgpt_import.py)
    asyncio.run(me.sync())
    got = [e["id"] for e in sent[0]["experts"]]
    calls = [d["freq"].get(f"0.{e[4:]}", 0) for e in got]
    assert sorted(got) == sorted(ids) and got != ids
    assert calls == sorted(calls, reverse=True)
    assert "warm_mb" not in sent[0], "the experts fit the RAM budget: they are copied into it"

    (tmp_path / "routing_profile.json").write_text(json.dumps(
        {"version": 1, "layers": d["layers"], "experts": d["experts"], "freq": {"0.7": 3, "0.5": 9}}))
    me.synced = None
    asyncio.run(me.sync())
    assert [e["id"] for e in sent[1]["experts"]][:2] == ["L0.E5", "L0.E7"], "the node's own profile wins"

    monkeypatch.setattr(expertd, "available_gb", lambda: 2.0)
    me.node.hosted_mb, me.node.ram_budget_mb, me.synced = lambda: 200.0, 100, None
    asyncio.run(me.sync())
    assert all(e["in_place"] for e in sent[2]["experts"])
    assert 0 < sent[2]["warm_mb"] < 2048, "part of the free memory, so the last files don't push the first out"
