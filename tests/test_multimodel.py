# SPDX-License-Identifier: AGPL-3.0-only
"""Several models on one node and one mesh (brahma/multimodel.py) and the orchestrator that picks
one per chat (brahma/orchestrator.py).

  ids          an extra model's experts are "<model>:L.E", the primary's stay bare; never a path
  cache        one expert cache for every model, weighed by expert size; files per model
  routing      two models on one node, their experts on another, chats in both: each model's
               text is what that model gives on a mesh of its own
  compat       one-model nodes advertise and route exactly as before; an older peer (no "models")
               serves the primary only and never gets an extra model's chat or experts
  placement    the coordinator places a model's experts only on members that host it
  orchestrator its picks and reasons, read-ahead into the picked model's own prefix cache
"""
import asyncio
import json
import os
import threading
import types
from dataclasses import asdict

import pytest
import torch

from brahma import multimodel as mm
from brahma import version
from brahma._native import HashRing
from brahma.hfmoe import Arch
from brahma.lru import LRUExpertCache, check_expert_id
from brahma.orchestrator import Orchestrator, classify
from test_model_graph import _tiny
from meshkit import _chat
import hostkit

QUESTION = "Which node runs attention and which nodes host the experts for a chat?"
CODE_Q = "Write a python function that parses a config file and returns a dict of its keys"


# -- two tiny models of different families --------------------------------------------------------

def _tiny_b():
    """Another family: wider rows, more experts, no shared expert, its own name ("coder")."""
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2       # noqa: E731
    H, heads, kv, hd, V, E, F = 48, 4, 2, 12, 60, 6, 24
    a = Arch(model_type="qwen2_moe", hidden=H, layers=2, heads=heads, kv_heads=kv, head_dim=hd, vocab=V,
             experts=E, top_k=2, ffn=F, rms_eps=1e-6, router="softmax_topk", shared=False, moe_layers=[0, 1],
             name="Tiny Coder MoE")
    layers, experts = [], {}
    for l in range(2):
        layers.append({"n1": 1 + r(H), "n2": 1 + r(H), "wq": r(heads * hd, H), "wk": r(kv * hd, H),
                       "wv": r(kv * hd, H), "wo": r(H, heads * hd), "bq": r(heads * hd), "bk": r(kv * hd),
                       "bv": r(kv * hd), "bo": None, "q_norm": None, "k_norm": None, "router": r(E, H)})
        for e in range(E):
            experts[f"L{l}.E{e}"] = {"gate": r(F, H), "up": r(F, H), "down": r(H, F)}
    dense = {"embed": r(V, H), "norm": 1 + r(H), "inv_freq": 1.0 / (10000 ** (torch.arange(0, hd, 2) / hd)),
             "rope_scale": 1.0, "lm_head": r(V, H), "layers": layers}
    return a, dense, experts


def _write(tmp, a, dense, experts):
    from brahma import weights
    os.makedirs(tmp / "experts")
    weights.write_dense(str(tmp / "dense.safetensors"), dense)
    for eid, w in experts.items():
        weights.write_expert(str(tmp / "experts" / f"{eid}.safetensors"), w)
    (tmp / "arch.json").write_text(json.dumps(asdict(a)))
    return str(tmp)


@pytest.fixture
def two_models(tmp_path):
    A = _tiny()
    A[0].name = "Tiny MoE"
    B = _tiny_b()
    return {"a": (*A, _write(tmp_path / "model_a", *A)), "b": (*B, _write(tmp_path / "model_b", *B))}


SLUG_A, SLUG_B = mm.model_slug("Tiny MoE"), mm.model_slug("Tiny Coder MoE")


async def _nodes(tmp, layout):
    """layout: [(primary dir, [extra dirs])]: one node each, all on one LAN, FP32 on every link."""
    import grpc

    from brahma.config import NodeConfig
    from brahma.generated import cluster_mesh_pb2_grpc as pb_grpc
    from brahma.hfengine import RealSpec
    from brahma.node import ShardNode
    nodes, servers = [], []
    for i, (primary, extras) in enumerate(layout, 1):
        server = grpc.aio.server()
        port = server.add_insecure_port("127.0.0.1:0")
        cfg = NodeConfig(node_id=i, port=port, emulate=False, data_dir=str(tmp / "data"), profile_disk_mb=1,
                         wire_policy="fp32", extra_models=list(extras))
        node = ShardNode(cfg, RealSpec(primary))
        pb_grpc.add_ClusterMeshServiceServicer_to_server(node, server)
        await server.start()
        nodes.append(node)
        servers.append(server)
    members = {nd.node_id: {**nd.members[nd.node_id]} for nd in nodes}
    for nd in nodes:
        nd.members = dict(members)
        nd.ring = HashRing({i: 1.0 for i in members})
    return nodes, servers


async def _host(host, token_nodes, eids):
    await hostkit.place(host, eids)
    for t in token_nodes:
        for e in eids:
            t.routing.invalidate(e, 1, [host.node_id])


async def _close(nodes, servers):
    for s in servers:
        await s.stop(0)


# -- ids and the cache ---------------------------------------------------------------------------

def test_expert_ids_carry_their_model_and_are_never_a_path():
    assert mm.split_eid("tiny-coder:L3.E7") == ("tiny-coder", "L3.E7") and mm.split_eid("L3.E7") == ("", "L3.E7")
    assert mm.model_slug("Qwen1.5-MoE-A2.7B-Chat") == "qwen1-5-moe-a2-7b-chat"
    for ok in ("L3.E7", "tiny-coder:L3.E7", "qwen1-5-moe-a2-7b-chat:L23.E59"):
        assert check_expert_id(ok) == ok
    for bad in ("../x:L3.E7", "a/b:L3.E7", "Tiny:L3.E7", "-x:L3.E7", ":L3.E7", "x:L3.E7/..", "x::L3.E7", "L3.E7:x"):
        with pytest.raises(ValueError):
            check_expert_id(bad)


def test_one_cache_holds_every_model_weighed_by_size_with_files_per_model(tmp_path):
    c = LRUExpertCache(str(tmp_path), max_experts=4)
    assert c.path("L0.E1") == str(tmp_path / "L0.E1.safetensors")
    assert c.path("big:L0.E1") == str(tmp_path / "big" / "L0.E1.safetensors")       # its own subdirectory
    assert c.kernel_path("big:L0.E1", "fp32") == str(tmp_path / "big" / "L0.E1.fp32.kernel")
    c.set_weigh(lambda e: 2.5 if e.startswith("big:") else 1.0)
    w = {"gate": torch.zeros(2, 2), "up": torch.zeros(2, 2), "down": torch.zeros(2, 2)}
    c.put("L0.E0", w, dirty=False)
    c.put("L0.E1", w, dirty=False)
    assert c.units() == 2.0
    c.put("big:L0.E0", w, dirty=False)                  # 4.5 units > 4: the oldest goes
    assert list(c.cache) == ["L0.E1", "big:L0.E0"] and c.units() == 3.5
    c.drop("big:L0.E0")
    assert c.units() == 1.0
    one = LRUExpertCache(str(tmp_path / "one"), max_experts=2)     # one model: a count, as before
    for i in range(3):
        one.put(f"L0.E{i}", w, dirty=False)
    assert list(one.cache) == ["L0.E1", "L0.E2"] and one.weigh is None


# -- routing: two models on one mesh ---------------------------------------------------------------

# -- compatibility ----------------------------------------------------------------------------

def test_protocol_7_refuses_every_older_peer():
    """7.0 (expert file version 3) is a new major: an older node can't read or run a 4-bit model's
    experts, so no 3.x to 6.x node shares its mesh."""
    assert version.PROTOCOL == "7.0"
    assert all(version.check(f"{M}.{m}")[0] == "major" for M in (3, 4, 5, 6) for m in range(4))


def test_members_say_what_they_host_and_older_ones_host_the_primary():
    old, one, two = {"host": "a"}, {"models": ["tiny-moe"]}, {"models": ["tiny-moe", "tiny-coder-moe"]}
    assert mm.serves(old, "", "tiny-moe") and not mm.serves(old, "tiny-coder-moe", "tiny-moe")
    assert mm.serves(one, "", "tiny-moe") and not mm.serves(one, "tiny-coder-moe", "tiny-moe")
    assert mm.serves(two, "tiny-coder-moe", "tiny-moe") and mm.serves(two, "tiny-moe", "tiny-moe")
    assert mm.advertised({"models": ["Tiny Coder MoE", "x"] + ["y"] * 50}) == ["tiny-coder-moe", "x", "y"]
    # the view carries "models" only for members that list them: views_keep_the_record_fields_routing_reads
    # in native/dataplane/tests/membership.rs


def test_an_unknown_model_name_is_refused():
    """Which member takes an extra model's chat is the front's (chatplace.rs: a member that lists it)."""
    ms = mm.ModelSet(types.SimpleNamespace(name="Tiny MoE"), "eng-a")
    ms.add(types.SimpleNamespace(name="Tiny Coder MoE"), "eng-b")
    assert ms.resolve("Tiny Coder MoE") == SLUG_B
    with pytest.raises(KeyError):
        ms.resolve("not-here")


# -- the orchestrator ------------------------------------------------------------------------

def _orch(names=("Tiny MoE", "Big Chat MoE", "Small Coder"), sizes=(1.0, 10.0, 2.0), on="on", vision=False):
    specs = [types.SimpleNamespace(name=n, expert_mb=s, expert_ids=["L0.E0"] * 10, source_dir=None)
             for n, s in zip(names, sizes)]
    if vision:
        specs.append(types.SimpleNamespace(name="Tiny VL Vision", expert_mb=1.0, expert_ids=["L0.E0"], source_dir=None))
    ms = mm.ModelSet(specs[0], None)
    for s in specs[1:]:
        ms.add(s, None)
    return Orchestrator(types.SimpleNamespace(models=ms, cfg=types.SimpleNamespace(orchestrator=on)))


def test_orchestrator_rules_and_classifier():
    assert classify("```python\nprint(1)\n```")[:2] == ("code", "rule: code fence")
    assert classify("Traceback (most recent call last):\n  File x")[0] == "code"
    assert classify("what is \\frac{1}{2} + \\frac{1}{3}")[:2] == ("math", "rule: LaTeX")
    assert classify("what is 17 * 23?")[0] == "math"
    assert classify("implement a trie in java")[0] == "code"
    assert classify("tell me a story about a dragon")[0] == "chat"
    assert classify("Explain the causes of world war one")[0] == "chat"
    # pasted notes full of math words say little: the question at the end decides
    notes = "Notes:\n\n" + "The router solves a matrix equation per layer. " * 40
    assert classify(notes + "\n\nWrite a short poem about the sea")[0] == "chat"
    assert classify(notes + "\n\nSolve for x: 3x + 7 = 2x - 5")[0] == "math"
    assert classify("```python\nx = 1\n```\n" + notes + "\n\nWhat does it print?")[0] == "code"   # pasted code


def test_orchestrator_picks_and_says_why():
    o = _orch()
    code = o.pick(_chat(CODE_Q))
    assert code.model == "small-coder" and code.kind == "code" and "tagged code" in code.reason
    math = o.pick([{"role": "user", "content": "solve 3x + 5 = 20"}])
    assert math.model == "big-chat-moe" and "largest model" in math.reason     # no math model: the largest
    chat = o.pick([{"role": "user", "content": "write a short poem about the sea"}])
    assert chat.model == "tiny-moe" and chat.kind == "chat"                    # chat: the primary
    img = o.pick([{"role": "user", "content": "what is in this picture?"}], files=[("cat.png", b"", "image/png")])
    assert img.model == "tiny-moe" and img.kind == "image" and "no vision model" in img.reason
    v = _orch(vision=True)
    assert v.pick([{"role": "user", "content": "describe"}], files=[("a.jpg", b"", None)]).model == "tiny-vl-vision"
    # a conversation keeps the model of its first turn
    conv = [{"role": "user", "content": CODE_Q}, {"role": "assistant", "content": "def f(): ..."},
            {"role": "user", "content": "thanks, now tell me a joke"}]
    later = o.pick(conv)
    assert later.model == "small-coder" and later.reason == "same conversation"
    assert o.pick(conv, scope="another-account").model == "tiny-moe"           # sticky only within its account
    off = _orch(on="off")
    assert off.pick(_chat(CODE_Q)).model == "tiny-moe" and off.pick(_chat(CODE_Q)).reason == "orchestrator off"
    one = _orch(names=("Tiny MoE",), sizes=(1.0,))
    assert one.pick(_chat(CODE_Q)).reason == "one model on this node"
    st = o.stats()
    assert st["by_model"]["small-coder"] >= 2 and "code" in st["capabilities"]["small-coder"]
    assert all(set(p) == {"t", "phase", "model", "kind", "reason", "confidence", "ms"} for p in st["recent"])


def test_the_rust_chat_asks_the_node_which_model_answers():
    """chatapi/page.rs asks front_pick_model for a chat that names no model: the orchestrator's pick,
    from the prompt and the attachments' names and types."""
    import asyncio
    from brahma.node import CHAT_PAGE_OPS, ShardNode
    assert "front_pick_model" in CHAT_PAGE_OPS
    node = types.SimpleNamespace(orchestrator=_orch(vision=True))

    def ask(p):
        return asyncio.run(ShardNode._chat_page_op(node, "front_pick_model", p))
    got = ask({"messages": _chat(CODE_Q), "files": [], "scope": "owner"})
    assert got["model"] == "small-coder" and "tagged code" in got["reason"]
    got = ask({"messages": [{"role": "user", "content": "describe"}], "files": [{"name": "a.jpg", "mime": None}],
               "scope": "owner"})
    assert got["model"] == "tiny-vl-vision"
    with pytest.raises(ValueError):
        ask({"messages": "x", "files": []})


def test_read_ahead_route_picks_a_model_and_the_chat_can_name_one():
    from brahma import effort
    from brahma.dashboard import _chat_model, _read_ahead
    from test_chat_ui import _H
    seen = []

    class _Eng:
        def __init__(self, name):
            self.name = name

        async def read_ahead(self, messages, privacy_mode=None, cache_scope=None):
            seen.append(self.name)
            return {"status": "started", "tokens": 40}
    o = _orch()
    ms = o.node.models
    for s in ms.names():
        ms.engines[s] = _Eng(s)
    node = types.SimpleNamespace(models=ms, orchestrator=o, engine=ms.engines[ms.primary],
                                 engine_for=lambda m: ms.engine_for(m))
    coord = types.SimpleNamespace(node=node)
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()

    def post(body):
        h = _H("/api/read_ahead", body)
        h.auth_user = None
        h._err = lambda code, msg: (setattr(h, "status", code), h.wfile.write(json.dumps({"error": msg}).encode()))
        _read_ahead(h, coord, loop, effort)
        return h.status, h.json()
    try:
        st, r = post({"messages": _chat(CODE_Q)})
        assert st == 200 and r["model"] == "small-coder" and seen[-1] == "small-coder" and "model_reason" in r
        st, r = post({"messages": _chat(CODE_Q), "model": "Big Chat MoE"})
        assert r["model"] == "big-chat-moe" and seen[-1] == "big-chat-moe" and "model_reason" not in r
        assert post({"messages": _chat(CODE_Q), "model": "nope"})[0] == 400
    finally:
        loop.call_soon_threadsafe(loop.stop)
        t.join(2)
    assert _chat_model(types.SimpleNamespace(models=mm.ModelSet(types.SimpleNamespace(name="x"), None)),
                       {"messages": []}, None, "owner", "send") == (None, None)            # one model: no change
    with pytest.raises(KeyError):
        _chat_model(types.SimpleNamespace(models=mm.ModelSet(types.SimpleNamespace(name="x"), None)),
                    {"model": "y"}, None, "owner", "send")


def test_the_router_selects_generate_models_and_never_an_unavailable_one():
    """Generate models (image, video, audio) are registry entries of kind "generate" with a modality
    and a task (as GET /api/generate lists them). route() may pick one for a prompt that
    asks to make one; pick() (the chat path) never does. An entry its registry marks unavailable
    (no backend on this host) is never offered: the text model answers, and the reason says why."""
    from brahma.orchestrator import generate_task

    def entry(i, modality, task, **kw):
        return {"id": i, "kind": "generate", "modality": modality, "task": task, "name": i, "installed": True,
                "available": True, "why_not": None, "backend": "cpu", "op": "generate", "api": "/api/generate",
                "local_only": True, "service": "local", **kw}
    vega = entry("segmind-vega-rt", "image", "image", weights_gb=3.3, backend="metal")
    flux = entry("flux1-schnell-q4", "image", "image", weights_gb=6.0, default_for_task=True, backend="metal")
    kokoro = entry("kokoro-82m", "audio", "speech", weights_gb=0.3)
    ace = entry("acestep-v15-xl-turbo", "audio", "music", weights_gb=8.0)
    o = _orch()
    o.node.generators = [vega, flux, kokoro, ace, entry("wan2.1-t2v-1.3b", "video", "video"), {"id": "a-text-model"}]
    draw = [{"role": "user", "content": "Draw a cat sitting on a laptop, watercolor style"}]
    r = o.route(draw)
    assert r.model == "flux1-schnell-q4" and r.kind == "generate"               # the task's default first
    assert r.target == {"kind": "generate", "modality": "image", "task": "image", "backend": "metal",
                        "op": "generate", "api": "/api/generate", "local_only": True, "service": "local"}
    assert o.route([{"role": "user", "content": "compose a song about rain"}]).model == "acestep-v15-xl-turbo"
    assert o.route([{"role": "user", "content": "read this paragraph aloud please"}]).model == "kokoro-82m"
    assert o.route([{"role": "user", "content": "make a short video clip of waves"}]).model == "wan2.1-t2v-1.3b"
    assert o.pick(draw).kind != "generate"                                       # chat: text models only
    assert o.route(_chat(CODE_Q)).model == "small-coder"                         # no ask to make: as pick
    assert generate_task("what is in this image?") is None and generate_task("generate a logo for my cafe") == "image"
    assert generate_task("compose a song about rain") == "music" and generate_task("narrate this story") == "speech"
    # one model of a task cannot run here, the other can
    o.node.generators = [{**flux, "available": False, "backend": None, "why_not": "needs 6 GB of memory"}, vega]
    assert o.route(draw).model == "segmind-vega-rt"
    o.node.generators = [{**flux, "available": False, "backend": None, "why_not": "needs 6 GB of memory"}]
    r = o.route(draw)
    assert r.model == "tiny-moe" and "no image model available here (needs 6 GB" in r.reason
    assert o.stats()["by_kind"]["generate"] == 5
