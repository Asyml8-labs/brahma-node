# SPDX-License-Identifier: AGPL-3.0-only
import asyncio

import torch

from graph_forward import GraphForward, VertexCache
from tinymodel import tiny
from brahma.hfmoe import local_executor
from brahma.rustforward import RustForward
from brahma.model_graph import (decompose, ontology, placement_facts, pick_index, reasoner_for,
                                structure_facts, vertex_facts, vertex_ontology)


def _tiny(model_type="qwen2_moe", qk_norm="none", shared=True, tied=False):
    return tiny(experts=4, vocab=50, model_type=model_type, qk_norm=qk_norm, shared=shared, tied=tied)


def _run(fwd, cache, ex, ids, steps=3):
    outs = []
    with torch.no_grad():
        cur = ids
        for _ in range(steps):
            lg = asyncio.run(fwd.forward(cur, cache, ex))
            outs.append(lg)
            cur = [int(lg.argmax())]
    return outs


def test_graph_forward_matches_matrix_forward():
    for kw in ({}, {"qk_norm": "head"}, {"qk_norm": "full", "shared": False, "tied": True}):
        a, dense, experts = _tiny(**kw)
        ex = local_executor(experts)
        gf = GraphForward(a, decompose(a, dense, "t", group=5), "t")
        ref = _run((_f := RustForward(a, dense)), _f.new_cache(), ex, [3, 7, 11])
        got = _run(gf, VertexCache(), ex, [3, 7, 11])
        for x, y in zip(ref, got):
            assert torch.allclose(x, y, atol=1e-5, rtol=1e-5), kw


def test_vertices_are_views_and_cover_every_parameter():
    a, dense, _ = _tiny()
    V = decompose(a, dense, "t", group=5)
    covered = sum(t.numel() for ps in V.values() for t in ps.values())
    total = sum(t.numel() for t in (dense["embed"], dense["lm_head"], dense["norm"], dense["inv_freq"]))
    for d in dense["layers"]:
        for v in d.values():
            if isinstance(v, dict):
                total += sum(t.numel() for t in v.values())
            elif v is not None:
                total += v.numel()
    assert covered == total
    assert V["t:L0/attn/h1"]["q"].data_ptr() == dense["layers"][0]["wq"][8].data_ptr()   # a view, not a copy


def test_facts_materialize_without_clashes():
    a, dense, _ = _tiny()
    V = decompose(a, dense, "t", group=5)
    r, abox = reasoner_for(ontology() + vertex_ontology() + structure_facts(a, dense, "t") + vertex_facts(a, "t", V))
    facts, new = r.materialize(abox)
    assert r.clashes(facts) == []
    assert ("t:L1.E2/down", "bm:partOf", "t:model") in facts           # transitive partOf
    assert ("t:L1.E2", "rdf:type", "bm:Component") in facts            # subclass chain
    assert ("t:L0/attn/h3", "bm:readsKV", "t:L0/attn/kv1") in facts    # GQA: 2 heads per KV head
    assert ("t:L0/shared_expert/n4", "rdf:type", "bm:NeuronGroup") in facts


def test_what_a_model_does_not_have_gets_no_vertex():
    a, dense, _ = _tiny()
    dense["norm"] = None
    del dense["layers"][0]["n1"], dense["layers"][0]["n2"]             # Qwen4: norms sit with the residual copies
    for k in ("wq", "wk", "wv", "wo"):                                 # a linear-attention layer
        del dense["layers"][1][k]
    V = decompose(a, dense, "t", group=5)
    r, abox = reasoner_for(ontology() + vertex_ontology() + structure_facts(a, dense, "t") + vertex_facts(a, "t", V))
    facts, _ = r.materialize(abox)
    assert r.clashes(facts) == []
    seen = {s for s, _, _ in facts}
    assert "t:L0/attn/h3" in seen and "t:L1/input_norm" in seen
    assert not {"t:final_norm", "t:L0/input_norm", "t:L1/attn/h0", "t:L1/attn/kv0"} & (seen | set(V))


def test_placement_facts_and_index_choice():
    st = {"nodes": [{"node_id": 2, "board": 1, "tier": "pi5", "kernel": "fp32"}], "experts": {"L0.E1": [2]}}
    f = placement_facts(st, "t", 1)
    assert ("t:L0.E1", "bm:hostedOn", "node:2") in f and ("node:2", "bm:onBoard", "board:1") in f
    assert ("t:model", "bm:attentionOn", "node:1") in f
    assert pick_index("s", None, None) == ("spo", "s", None)
    assert pick_index(None, "p", "o") == ("ops", "o", "p")
    assert pick_index(None, "p", None) == ("pso", "p", None)


def test_probe_records_what_fired_without_changing_logits():
    a, dense, experts = _tiny()
    ex = local_executor(experts)
    fwd = RustForward(a, dense)
    with torch.no_grad():
        plain = asyncio.run(fwd.forward([3, 7, 11], fwd.new_cache(), ex))
        pr = {"lens_stride": 1}
        probed = asyncio.run(fwd.forward([3, 7, 11], fwd.new_cache(), ex, probe=pr))
    assert torch.equal(plain, probed)
    r = pr["layers"][1]
    assert len(r["heads"]) == a.heads and len(r["experts"]) == a.top_k
    assert len(r["groups"]) == 1 and r["neurons"] == 24 and 0 < r["fired"] <= 24      # 24 shared neurons / 128 per group
    assert "lens" in r and r["resid"] > 0
