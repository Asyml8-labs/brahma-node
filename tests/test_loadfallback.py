# SPDX-License-Identifier: AGPL-3.0-only
"""Load fallback (brahma/loadfallback.py): a chat still waiting for a busy model's admission slot
after --fallback-wait-ms runs on a smaller model the node serves, if that model has a free slot.

  size       smaller = fewer active parameters per token (dense header + routed experts)
  rules      never to a larger or equal model, never for knowledge passes, never when the request
             says "fallback": false, never from a chat that is already a fallback; a full target
             means the chat keeps waiting for its own model; --load-fallback off and one-model
             nodes admit as before
  target     --fallback-model names it; by default the smallest model
  reporting  the reply, the fallback event, the done event, the chat page and telemetry name the
             model that answered and how long the chat waited
  end to end two real models on one node, the bigger one's only slot taken by a running chat: a
             chat for it returns exactly the smaller model's own greedy text
"""
import asyncio
import json
import shutil
import subprocess
import time
import types

import pytest

from brahma import cli, config
from brahma import multimodel as mm
from brahma.hfengine import HFEngine
from brahma.loadfallback import (
    DEFAULT_WAIT_MS,
    IN_FALLBACK,
    LoadFallback,
    active_params,
)
from brahma import pages

BIG, MID, SMALL = "Big Chat MoE", "Mid MoE", "Small MoE"
CHAT_TIMEOUT_S = 10.0


# -- stand-ins: engines that admit chats with HFEngine's own code ------------------------------

class _Eng:
    """HFEngine's admission (generate, _slots, has_free_slot, max_sessions) around a fake chat."""
    generate = HFEngine.generate
    _slots = HFEngine._slots
    has_free_slot = HFEngine.has_free_slot
    max_sessions = HFEngine.max_sessions

    def __init__(self, node, name, params):
        self.node = node
        self.spec = types.SimpleNamespace(name=name, active_params=params)
        self.ran = []
        self.gate: asyncio.Event | None = None

    async def _generate(self, *args, **kw):
        self.ran.append(kw)
        if kw.get("on_event") is not None:
            await kw["on_event"]({"type": "prefill", "tokens": 3})
        if self.gate is not None:
            await self.gate.wait()
        return {"text": f"reply of {self.spec.name}", "model": self.spec.name, "in_fallback": IN_FALLBACK.get()}


def _node(sizes=((BIG, 10.0), (SMALL, 1.0)), wait_ms=40, on="on", named="", slots=1):
    cfg = types.SimpleNamespace(max_sessions=slots, load_fallback=on, fallback_wait_ms=wait_ms, fallback_model=named)
    node = types.SimpleNamespace(cfg=cfg)
    engines = [_Eng(node, name, int(b * 1e9)) for name, b in sizes]
    node.models = mm.ModelSet(engines[0].spec, engines[0])
    for e in engines[1:]:
        node.models.add(e.spec, e)
    node.engine = engines[0]
    node.load_fallback = LoadFallback(node)
    return node, {e.spec.name: e for e in engines}


async def _fill(eng):
    """Take the engine's only slot with a running chat; returns (task, gate)."""
    gate = asyncio.Event()
    eng.gate = gate
    started = asyncio.Event()

    async def on_event(ev):
        started.set()
    t = asyncio.ensure_future(eng.generate(messages=[{"role": "user", "content": "long"}], on_event=on_event))
    await asyncio.wait_for(started.wait(), CHAT_TIMEOUT_S)
    eng.gate = None
    return t, gate


async def _chat(eng, content="hi", **kw):
    events = []

    async def on_event(ev):
        events.append(ev)
    r = await asyncio.wait_for(eng.generate(messages=[{"role": "user", "content": content}], on_event=on_event,
                                            **kw), CHAT_TIMEOUT_S)       # a broken rule fails, never hangs
    return r, events


# -- size ------------------------------------------------------------------------------------

def _write_tiny(tmp, tied=False):
    from test_model_graph import _tiny
    from test_multimodel import _write
    a, dense, experts = _tiny(tied=tied)
    return a, dense, RealSpecLite(_write(tmp, a, dense, experts), a)


class RealSpecLite:
    """What active_params reads of a RealSpec: arch and source_dir."""
    def __init__(self, d, a):
        self.source_dir, self.arch, self.name = d, a, a.name


def _numel(dense):
    import torch
    n = 0
    for k, v in dense.items():
        if k in ("embed", "inv_freq"):
            continue
        if isinstance(v, torch.Tensor):
            n += v.numel()
        elif isinstance(v, list):
            for layer in v:
                for x in layer.values():
                    if isinstance(x, torch.Tensor):
                        n += x.numel()
                    elif isinstance(x, dict):
                        n += sum(t.numel() for t in x.values())
    return n


def test_smaller_means_fewer_active_parameters_per_token(tmp_path):
    a, dense, spec = _write_tiny(tmp_path / "a")
    routed = len(a.moe_layers) * a.top_k * 3 * a.hidden * a.ffn
    assert active_params(spec) == _numel(dense) + routed          # dense header, embeddings left out
    a2, dense2, tied = _write_tiny(tmp_path / "tied", tied=True)
    assert active_params(tied) == _numel(dense2) + a2.vocab * a2.hidden + routed   # the embedding is the head
    gone = RealSpecLite(str(tmp_path / "missing"), a)              # no dense file: arch.json alone
    est = active_params(gone)
    assert routed < est < active_params(spec)                     # attention, router, head; no shared expert
    assert active_params(types.SimpleNamespace(name="x")) == 0     # nothing known: never a target
    assert active_params(types.SimpleNamespace(active_params=7)) == 7


# -- the rules -------------------------------------------------------------------------------

async def test_a_waiting_chat_runs_on_the_smaller_model_after_the_wait():
    _, e = _node(wait_ms=60)
    big, small = e[BIG], e[SMALL]
    t, gate = await _fill(big)
    t0 = time.perf_counter()                 # the clock loadfallback times the wait with (the loop's
                                             # ticks ~16 ms apart on Windows and can read under 60 ms)
    r, events = await _chat(big)
    took = time.perf_counter() - t0
    gate.set()
    await t
    assert r["text"] == f"reply of {SMALL}" and r["model"] == SMALL and r["in_fallback"] is True
    assert r["fallback"]["asked"] == BIG and r["fallback"]["model"] == SMALL
    assert 60 <= r["fallback"]["waited_ms"] <= took * 1e3 + 5
    assert events[0] == {"type": "fallback", **r["fallback"]} and events[1]["type"] == "prefill"
    assert len(small.ran) == 1 and len(big.ran) == 1                 # the filler only
    assert big.has_free_slot() and small.has_free_slot()               # every slot given back
    assert big.queued == 0 and big.admitted_waits == 1


async def test_no_fallback_when_the_models_own_slot_frees_within_the_wait():
    _, e = _node(wait_ms=2000)
    big, small = e[BIG], e[SMALL]
    t, gate = await _fill(big)
    asyncio.get_running_loop().call_later(0.03, gate.set)
    r, events = await _chat(big)
    await t
    assert r["model"] == BIG and "fallback" not in r and not small.ran
    assert all(ev["type"] != "fallback" for ev in events)


async def test_never_to_a_larger_or_equal_model():
    node, e = _node(sizes=((BIG, 10.0), (SMALL, 1.0), ("Twin MoE", 1.0)), wait_ms=20)
    small, big, twin = e[SMALL], e[BIG], e["Twin MoE"]
    lf = node.load_fallback
    assert lf.candidate(small) is None                 # the smallest has nothing smaller (twin is equal)
    assert lf.candidate(big) in (small, twin)
    node.cfg.fallback_model = "Twin MoE"
    assert lf.candidate(small) is None and lf.candidate(big) is twin     # equal size: never
    node.cfg.fallback_model = ""
    t, gate = await _fill(small)
    asyncio.get_running_loop().call_later(0.15, gate.set)
    r, _ = await _chat(small)
    await t
    assert r["model"] == SMALL and "fallback" not in r and not big.ran and not twin.ran


async def test_never_for_knowledge_passes():
    node, e = _node(wait_ms=10)
    big, small = e[BIG], e[SMALL]
    assert node.load_fallback.why_not(big, {"knowledge": False}) == "knowledge pass"
    t, gate = await _fill(big)
    asyncio.get_running_loop().call_later(0.12, gate.set)
    r, _ = await _chat(big, knowledge=False)
    await t
    assert r["model"] == BIG and not small.ran


async def test_never_when_the_request_says_no():
    node, e = _node(wait_ms=10)
    big, small = e[BIG], e[SMALL]
    assert node.load_fallback.why_not(big, {"fallback": False}) == "request"
    assert node.load_fallback.why_not(big, {"fallback": True}) is None
    t, gate = await _fill(big)
    asyncio.get_running_loop().call_later(0.12, gate.set)
    r, _ = await _chat(big, fallback=False)
    await t
    assert r["model"] == BIG and not small.ran and big.ran[-1]["fallback"] is False


async def test_never_from_a_chat_that_is_already_a_fallback():
    node, e = _node(sizes=((BIG, 10.0), (MID, 4.0), (SMALL, 1.0)), wait_ms=10, named=MID)
    big, mid, small = e[BIG], e[MID], e[SMALL]
    tok = IN_FALLBACK.set(True)
    try:
        assert node.load_fallback.why_not(big, {}) == "already a fallback"
    finally:
        IN_FALLBACK.reset(tok)
    nested = {}

    async def mid_chat(*args, **kw):            # the fallback chat on Mid asks Big's slot again
        nested["r"] = await asyncio.wait_for(big.generate(messages=[{"role": "user", "content": "inner"}]),
                                             CHAT_TIMEOUT_S)
        return {"text": "mid", "model": MID}
    mid._generate = mid_chat
    t, gate = await _fill(big)
    asyncio.get_running_loop().call_later(0.12, gate.set)
    r, _ = await _chat(big)
    await t
    assert r["model"] == MID and r["fallback"]["asked"] == BIG
    assert nested["r"]["model"] == BIG and "fallback" not in nested["r"] and not small.ran   # waited, did not fall again


async def test_a_full_smaller_model_means_the_chat_keeps_its_place_for_its_own_model():
    node, e = _node(wait_ms=20)
    big, small = e[BIG], e[SMALL]
    tb, gate_b = await _fill(big)
    ts, gate_s = await _fill(small)
    first = asyncio.ensure_future(_chat(big))
    await asyncio.sleep(0.005)
    second = asyncio.ensure_future(_chat(big, "second", fallback=False))     # queued behind the first
    await asyncio.sleep(0.06)                                      # past the wait: Small is still full
    assert node.load_fallback.kept_waiting[mm.model_slug(BIG)] == 1 and big.queued == 2
    order = []
    big.gate = asyncio.Event()
    orig = big._generate

    async def tagged(*args, **kw):
        order.append(kw["messages"][0]["content"])
        return await orig(*args, **kw)
    big._generate = tagged
    gate_s.set()                                                   # Small frees now: too late, no switch
    await ts
    await asyncio.sleep(0.02)
    assert not first.done() and len(small.ran) == 1
    gate_b.set()
    await tb
    await asyncio.sleep(0.01)
    assert order == ["hi"]                                         # the first chat goes first
    big.gate.set()
    (r1, ev1), (r2, _) = await first, await second
    assert order == ["hi", "second"]
    assert r1["model"] == BIG and "fallback" not in r1 and r2["model"] == BIG
    assert all(ev["type"] != "fallback" for ev in ev1) and big.has_free_slot()


async def test_fallback_model_names_the_target_and_the_default_is_the_smallest():
    sizes = ((BIG, 10.0), (MID, 4.0), (SMALL, 1.0))
    node, e = _node(sizes=sizes, wait_ms=10, named="mid-moe")      # a slug works as well as a name
    t, gate = await _fill(e[BIG])
    r, _ = await _chat(e[BIG])
    gate.set()
    await t
    assert r["model"] == MID and not e[SMALL].ran
    node, e = _node(sizes=sizes, wait_ms=10)
    assert node.load_fallback.candidate(e[BIG]) is e[SMALL] and node.load_fallback.candidate(e[MID]) is e[SMALL]
    t, gate = await _fill(e[BIG])
    r, _ = await _chat(e[BIG])
    gate.set()
    await t
    assert r["model"] == SMALL and not e[MID].ran


async def test_the_default_target_full_means_waiting_even_with_a_mid_sized_model_free():
    _, e = _node(sizes=((BIG, 10.0), (MID, 4.0), (SMALL, 1.0)), wait_ms=10)
    tb, gate_b = await _fill(e[BIG])
    ts, gate_s = await _fill(e[SMALL])
    asyncio.get_running_loop().call_later(0.1, gate_b.set)
    r, _ = await _chat(e[BIG])
    gate_s.set()
    await asyncio.gather(tb, ts)
    assert r["model"] == BIG and not e[MID].ran


def test_a_named_model_that_is_larger_or_not_served_is_never_a_target(caplog):
    node, e = _node(sizes=((BIG, 10.0), (MID, 4.0), (SMALL, 1.0)), named=BIG)
    lf = node.load_fallback
    assert lf.candidate(e[MID]) is None and lf.candidate(e[SMALL]) is None and lf.candidate(e[BIG]) is None
    node.cfg.fallback_model = MID
    assert lf.candidate(e[SMALL]) is None and lf.candidate(e[BIG]) is e[MID]
    node.cfg.fallback_model = "no such model"
    with caplog.at_level("ERROR", logger="brahma.loadfallback"):
        assert lf.candidate(e[BIG]) is None and lf.candidate(e[MID]) is None
    assert sum("does not serve it" in r.message for r in caplog.records) == 1      # said once


async def test_off_and_one_model_nodes_admit_as_before():
    node, e = _node(on="off", wait_ms=0)
    assert not node.load_fallback.on and node.load_fallback.why_not(e[BIG], {}) == "off"
    t, gate = await _fill(e[BIG])
    asyncio.get_running_loop().call_later(0.08, gate.set)
    r, _ = await _chat(e[BIG])
    await t
    assert r["model"] == BIG and not e[SMALL].ran
    one, e1 = _node(sizes=((BIG, 10.0),), wait_ms=0)
    assert not one.load_fallback.on and one.load_fallback.stats()["fallbacks"] == {mm.model_slug(BIG): 0}
    t, gate = await _fill(e1[BIG])
    asyncio.get_running_loop().call_later(0.05, gate.set)
    r, _ = await _chat(e1[BIG])
    await t
    assert r == {"text": f"reply of {BIG}", "model": BIG, "in_fallback": False}      # no new keys
    bare = types.SimpleNamespace(cfg=types.SimpleNamespace(max_sessions=1))        # no load_fallback at all
    eng = _Eng(bare, BIG, 1)
    assert (await eng.generate(messages=[]))["model"] == BIG


async def test_stopping_a_waiting_chat_gives_every_slot_back():
    node, e = _node(wait_ms=5000)
    big, small = e[BIG], e[SMALL]
    t, gate = await _fill(big)
    w = asyncio.ensure_future(_chat(big))
    await asyncio.sleep(0.02)
    w.cancel()                                                     # stopped during the wait
    with pytest.raises(asyncio.CancelledError):
        await w
    node.cfg.fallback_wait_ms = 5
    ts, gate_s = await _fill(small)
    k = asyncio.ensure_future(_chat(big))
    await asyncio.sleep(0.05)                                      # past the wait, Small full: kept waiting
    k.cancel()
    with pytest.raises(asyncio.CancelledError):
        await k
    gate.set()
    gate_s.set()
    await asyncio.gather(t, ts)
    assert big._slots()._value == 1 and small._slots()._value == 1 and big.queued == 0
    r, _ = await _chat(big)
    assert r["model"] == BIG


async def test_telemetry_counts_fallbacks_per_model():
    from brahma.node import ShardNode
    node, e = _node(wait_ms=5)
    for _ in range(2):
        t, gate = await _fill(e[BIG])
        await _chat(e[BIG])
        gate.set()
        await t
    st = ShardNode._fallback_stats(node)
    b, s = mm.model_slug(BIG), mm.model_slug(SMALL)
    assert st["fallbacks"] == {b: 2, s: 0} and st["fallback_answers"] == {b: 0, s: 2}
    assert st["kept_waiting"] == {b: 0, s: 0}
    assert st["load_fallback"] == {"on": True, "wait_ms": 5, "model": None}
    one, _ = _node(sizes=((BIG, 10.0),))
    assert ShardNode._fallback_stats(one) == {}                # one model: telemetry as before
    assert json.dumps(st)                                          # plain JSON for /api/info


def test_options_defaults_and_config_json():
    a = config.node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1"])
    cfg = config.node_config(a)
    assert (cfg.load_fallback, cfg.fallback_wait_ms, cfg.fallback_model) == ("on", DEFAULT_WAIT_MS, "")
    a = config.node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1", "--load-fallback", "off", "--fallback-wait-ms", "-5",
                                             "--fallback-model", "Small MoE"])
    cfg = config.node_config(a)
    assert (cfg.load_fallback, cfg.fallback_wait_ms, cfg.fallback_model) == ("off", 0, "Small MoE")
    assert "load_fallback" in cli.PERF_ON_OFF and ("fallback_wait_ms", "--fallback-wait-ms") in cli.PERF_FLAGS
    assert cli.perf_value("load_fallback", False) == "off" and cli.perf_value("fallback_wait_ms", 500) == "500"
    for bad in (-1, 600_001, 1.5, "soon", True):
        with pytest.raises(SystemExit):
            cli.perf_value("fallback_wait_ms", bad)
    base = {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "/d",
            "dashboard_port": 2, "model_dir": "/m", "cache_mb": 64}
    argv = cli.node_argv({**base, "fallback_model": "Small MoE", "load_fallback": "on", "fallback_wait_ms": 750})
    assert argv[argv.index("--fallback-model") + 1] == "Small MoE"
    assert argv[argv.index("--load-fallback") + 1] == "on" and argv[argv.index("--fallback-wait-ms") + 1] == "750"
    assert "--fallback-model" not in cli.node_argv(base) and "--load-fallback" not in cli.node_argv(base)


# -- the chat endpoint and page ----------------------------------------------------------------

def test_the_chat_page_says_which_model_answered_and_how_long_it_waited():
    PAGE = pages.render("/chat").rsplit("</main>", 1)[1]              # Settings' own scripts come before
    assert "ev.type==='fallback'" in PAGE and "fbHTML(ev.fallback,false)" in PAGE
    if not shutil.which("node"):
        pytest.skip("node not available to run the page's helper")
    lines = [ln for ln in PAGE.splitlines() if ln.startswith(("const esc=", "const fbHTML="))]
    assert len(lines) == 2
    js = "\n".join(lines) + (
        "\nconst f={asked:'Big <b>',model:'Small MoE',waited_ms:2049};"
        "\nprocess.stdout.write(JSON.stringify([fbHTML(f,false),fbHTML(f,true),fbHTML(undefined,false)]))")
    done, live, none = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True,
                                                 timeout=30, check=True).stdout)
    assert "Big &lt;b&gt; was busy: Small MoE answered after a 2.0 s wait" in done and "<b>" not in done
    assert "is busy: Small MoE is answering" in live and none == ""


# -- end to end: a real node serving two models ------------------------------------------------

