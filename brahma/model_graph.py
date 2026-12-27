# SPDX-License-Identifier: AGPL-3.0-only
"""A converted model, decomposed into the graph (Sections 3, 4, 6, 9).

What becomes graph data:

  * Structure, as triples in the six-way hexastore. The model, every decoder layer,
    every component (attention, norms, router, shared expert, dense MLP, embedding,
    LM head, RoPE), every weight tensor (shape, parameter count, where its bytes are)
    and every routed expert. `bm:partOf` is transitive, so the reasoner materializes
    "this tensor is part of layer 3 and of the model" before ingestion. There is no
    `hasPart`: "what are the parts of X" is an OPS scan, which is what the index is for.
  * Vocabulary: one `bm:surface` triple per token.
  * Placement, kept in sync with the registry: which node hosts each expert, each
    node's board, tier and kernel precision, and which node runs attention.
  * Per-entity vectors in the EMBEDDING_STORE, placed by Hash(entity) like every
    other row: each token's embedding (`tok:<model>:<id>`) and each expert's router
    vector (its row of the router matrix). The token node reads both back from the
    graph: the router is the set of expert vectors, not a matrix it owns.

What stays outside, and why: attention projections, the LM head, routed-expert
SwiGLU blocks and the attention cache are dense tensors whose math needs them whole.
They are graph entities with their shape and file recorded, but their bytes stay
in files or memory. Storing them as triples would cost six copies (times RF) for
no query anyone would run.
"""
from __future__ import annotations

import re

import torch

from .reasoner import DISJOINT, DOMAIN, RANGE, RDF_TYPE, SUBCLASS, SUBPROP, TRANSITIVE, Reasoner, Triple

PART_OF = "bm:partOf"
IN_LAYER = "bm:inLayer"
PRECEDES = "bm:precedes"
HOSTED_ON = "bm:hostedOn"
SURFACE = "bm:surface"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "model"


def lit(v) -> str:
    """Literals are quoted strings; entities are bare (`ns:name`)."""
    return '"' + str(v) + '"'


def is_literal(term: str) -> bool:
    return term.startswith('"')


def ontology() -> list[Triple]:
    """TBox for models on the mesh."""
    sub = [("bm:MoEModel", "bm:Model"), ("bm:DenseModel", "bm:Model"),
           ("bm:MoELayer", "bm:DecoderLayer"), ("bm:DenseLayer", "bm:DecoderLayer"),
           ("bm:AttentionBlock", "bm:Component"), ("bm:RMSNorm", "bm:Component"),
           ("bm:Router", "bm:Component"), ("bm:Expert", "bm:Component"),
           ("bm:RoutedExpert", "bm:Expert"), ("bm:SharedExpert", "bm:Expert"),
           ("bm:DenseMLP", "bm:Component"), ("bm:Embedding", "bm:Component"),
           ("bm:LMHead", "bm:Component"), ("bm:RotaryEmbedding", "bm:Component"),
           ("bm:HostedExpert", "bm:RoutedExpert"), ("bm:RoutedExpert", "bm:Hostable")]
    t: list[Triple] = [(a, SUBCLASS, b) for a, b in sub]
    t += [(PART_OF, RDF_TYPE, TRANSITIVE), (PRECEDES, RDF_TYPE, TRANSITIVE),
          (IN_LAYER, SUBPROP, PART_OF),
          (IN_LAYER, DOMAIN, "bm:Component"), (IN_LAYER, RANGE, "bm:DecoderLayer"),
          (HOSTED_ON, DOMAIN, "bm:Hostable"), (HOSTED_ON, RANGE, "bm:ComputeNode"),   # experts, speech services (senses/graph.py)
          ("bm:onBoard", DOMAIN, "bm:ComputeNode"), ("bm:onBoard", RANGE, "bm:Board"),
          ("bm:attentionOn", RANGE, "bm:ComputeNode"),
          ("bm:routedBy", DOMAIN, "bm:RoutedExpert"), ("bm:routedBy", RANGE, "bm:Router"),
          ("bm:tiedTo", DOMAIN, "bm:LMHead"), ("bm:tiedTo", RANGE, "bm:Embedding"),
          ("bm:RoutedExpert", DISJOINT, "bm:SharedExpert"),
          ("bm:Component", DISJOINT, "bm:ComputeNode"),
          ("bm:Component", DISJOINT, "bm:WeightTensor"),
          ("bm:DecoderLayer", DISJOINT, "bm:Component")]
    return t


def reasoner_for(triples: list[Triple]) -> tuple[Reasoner, list[Triple]]:
    r, abox = Reasoner.from_triples(triples)
    r.tbox.define("bm:HostedExpert", all_of=["bm:RoutedExpert"], some=[(HOSTED_ON, "bm:ComputeNode")])
    return r, abox


# -- structure ------------------------------------------------------------------------

_LAYER_PARTS = {           # dense layer key -> (component suffix, class)
    "n1": ("input_norm", "bm:RMSNorm"), "n2": ("post_attn_norm", "bm:RMSNorm"),
    "wq": ("attn", "bm:AttentionBlock"), "wk": ("attn", "bm:AttentionBlock"),
    "wv": ("attn", "bm:AttentionBlock"), "wo": ("attn", "bm:AttentionBlock"),
    "bq": ("attn", "bm:AttentionBlock"), "bk": ("attn", "bm:AttentionBlock"),
    "bv": ("attn", "bm:AttentionBlock"), "bo": ("attn", "bm:AttentionBlock"),
    "q_norm": ("attn", "bm:AttentionBlock"), "k_norm": ("attn", "bm:AttentionBlock"),
    "router": ("router", "bm:Router"),
    "shared": ("shared_expert", "bm:SharedExpert"), "shared_gate": ("shared_expert", "bm:SharedExpert"),
    "mlp": ("mlp", "bm:DenseMLP"),
}


def _shape(t: torch.Tensor) -> str:
    return "x".join(str(s) for s in t.shape)


def _tensor(out: list, ent: str, comp: str, t: torch.Tensor, where: str) -> None:
    out += [(ent, RDF_TYPE, "bm:WeightTensor"), (ent, PART_OF, comp), (ent, "bm:shape", lit(_shape(t))),
            (ent, "bm:params", lit(t.numel())), (ent, "bm:storedIn", lit(where))]


def structure_facts(arch, dense: dict, m: str, source_dir: str = "") -> list[Triple]:
    """Asserted (not yet materialized) facts for one model. `m` is the model slug."""
    a, model = arch, f"{m}:model"
    f: list[Triple] = []
    dense_model = a.router == "dense"
    kv_bytes = 2 * a.layers * a.kv_heads * a.head_dim * 2
    f += [(model, RDF_TYPE, "bm:DenseModel" if dense_model else "bm:MoEModel"),
          (model, "bm:name", lit(a.name or m)), (model, "bm:modelType", lit(a.model_type)),
          (model, "bm:hiddenSize", lit(a.hidden)), (model, "bm:numLayers", lit(a.layers)),
          (model, "bm:numHeads", lit(a.heads)), (model, "bm:numKVHeads", lit(a.kv_heads)),
          (model, "bm:headDim", lit(a.head_dim)), (model, "bm:vocabSize", lit(a.vocab)),
          (model, "bm:expertsPerLayer", lit(a.experts)), (model, "bm:topK", lit(a.top_k)),
          (model, "bm:expertFFN", lit(a.ffn)), (model, "bm:routerKind", lit(a.router)),
          (model, "bm:rmsEps", lit(a.rms_eps)), (model, "bm:kvBytesPerToken", lit(kv_bytes))]
    if source_dir:
        f.append((model, "bm:sourceDir", lit(source_dir)))

    def comp(ent: str, cls: str, parent: str) -> None:
        f.extend([(ent, RDF_TYPE, cls), (ent, PART_OF, parent)])

    total = 0
    emb = f"{m}:embed"
    comp(emb, "bm:Embedding", model)
    _tensor(f, f"{emb}/weight", emb, dense["embed"], "graph:EMBEDDING_STORE tok:* (and dense.safetensors#embed)")
    total += dense["embed"].numel()
    head = f"{m}:lm_head"
    comp(head, "bm:LMHead", model)
    if dense.get("lm_head") is None:
        f.append((head, "bm:tiedTo", emb))
    else:
        _tensor(f, f"{head}/weight", head, dense["lm_head"], "dense.safetensors#lm_head")
        total += dense["lm_head"].numel()
    if dense["norm"] is not None:
        fn = f"{m}:final_norm"
        comp(fn, "bm:RMSNorm", model)
        _tensor(f, f"{fn}/weight", fn, dense["norm"], "dense.safetensors#norm")
    rope = f"{m}:rope"
    comp(rope, "bm:RotaryEmbedding", model)
    f.append((rope, "bm:scale", lit(dense.get("rope_scale", 1.0))))
    _tensor(f, f"{rope}/inv_freq", rope, dense["inv_freq"], "dense.safetensors#inv_freq")

    for l, d in enumerate(dense["layers"]):
        L = f"{m}:L{l}"
        f += [(L, RDF_TYPE, "bm:MoELayer" if l in a.moe_layers and "mlp" not in d else "bm:DenseLayer"),
              (L, PART_OF, model), (L, "bm:layerIndex", lit(l))]
        if l + 1 < a.layers:
            f.append((L, PRECEDES, f"{m}:L{l + 1}"))
        made = set()
        for key, val in d.items():
            if val is None or key not in _LAYER_PARTS:
                continue
            suffix, cls = _LAYER_PARTS[key]
            c = f"{L}/{suffix}"
            if c not in made:
                f.extend([(c, RDF_TYPE, cls), (c, IN_LAYER, L)])
                made.add(c)
            tensors = val.items() if isinstance(val, dict) else [(key, val)]
            for name, t in tensors:
                tname = name if not isinstance(val, dict) else f"{key}.{name}"
                _tensor(f, f"{c}/{tname}", c, t, f"dense.safetensors#layers/{l}/{tname.replace('.', '/')}")
                total += t.numel()
        if f"{L}/attn" in made:
            f += [(f"{L}/attn", "bm:numHeads", lit(a.heads)), (f"{L}/attn", "bm:numKVHeads", lit(a.kv_heads))]

    per_expert = 3 * a.hidden * a.ffn
    for eid in a.expert_ids:
        l, e = (int(x) for x in eid[1:].split(".E"))
        E, L = f"{m}:{eid}", f"{m}:L{l}"
        f += [(E, RDF_TYPE, "bm:RoutedExpert"), (E, IN_LAYER, L), (E, "bm:expertIndex", lit(e)),
              (E, "bm:meshId", lit(eid)), (E, "bm:weightsFile", lit(f"experts/{eid}.safetensors")),
              (E, "bm:sizeMB", lit(round(per_expert * 2 / 2**20, 2)))]
        if not dense_model:
            f.append((E, "bm:routedBy", f"{L}/router"))
        for name, shape in (("gate", (a.ffn, a.hidden)), ("up", (a.ffn, a.hidden)), ("down", (a.hidden, a.ffn))):
            T = f"{E}/{name}"
            f += [(T, RDF_TYPE, "bm:WeightTensor"), (T, PART_OF, E), (T, "bm:shape", lit(f"{shape[0]}x{shape[1]}")),
                  (T, "bm:params", lit(shape[0] * shape[1])), (T, "bm:storedIn", lit(f"experts/{eid}.safetensors#"
                                                     + {"gate": f"gu[0:{a.ffn}]", "up": f"gu[{a.ffn}:{2 * a.ffn}]"}.get(name, name)))]
        total += per_expert
    f.append((model, "bm:totalParams", lit(total)))
    if source_dir:                                  # signed release: bm:checksum per expert (verify.py)
        from .verify import release_facts
        f += release_facts(source_dir, m)
    return f


def vocabulary_facts(tok, m: str, vocab: int) -> list[Triple]:
    n = min(vocab, len(tok))
    names = tok.convert_ids_to_tokens(list(range(n)))
    return [(token_entity(m, i), SURFACE, lit(s)) for i, s in enumerate(names) if s is not None]


def token_entity(m: str, i: int) -> str:
    return f"tok:{m}:{i}"


# -- placement (changes at runtime) --------------------------------------------------

def placement_facts(state: dict, m: str, attention_node: int) -> set[Triple]:
    """Facts derived from a coordinator state snapshot, already materialized."""
    f: set[Triple] = {(f"{m}:model", "bm:attentionOn", f"node:{attention_node}")}
    for n in state.get("nodes", []):
        N = f"node:{n['node_id']}"
        B = f"board:{n['board']}"
        f |= {(N, RDF_TYPE, "bm:ComputeNode"), (N, "bm:onBoard", B), (B, RDF_TYPE, "bm:Board"),
              (N, "bm:tier", lit(n.get("tier")))}
        if n.get("kernel"):
            f.add((N, "bm:kernelPrecision", lit(n["kernel"])))
    for eid, hosts in state.get("experts", {}).items():
        E = f"{m}:{eid}"
        for h in hosts:
            f.add((E, HOSTED_ON, f"node:{h}"))
        if hosts:
            f.add((E, RDF_TYPE, "bm:HostedExpert"))
    return f


# -- queries ---------------------------------------------------------------------------

def pick_index(s: str | None, p: str | None, o: str | None) -> tuple[str, str | None, str | None]:
    """Which permutation answers a pattern with one scan: (perm, lead, second)."""
    if s:
        return "spo", s, p
    if o:
        return "ops", o, p
    if p:
        return "pso", p, None
    raise ValueError("bind at least one of s, p, o")


# -- vertices: the parameters themselves, one small block per graph vertex -------------

_NEURON_RE = re.compile(r"/(shared_expert|mlp)/n\d+$")
NEURON_GROUP = 128      # FFN neurons per vertex (SwiGLU is exactly separable per neuron)


def head_vertex(m: str, l: int, h: int) -> str:
    return f"{m}:L{l}/attn/h{h}"


def kv_vertex(m: str, l: int, g: int) -> str:
    return f"{m}:L{l}/attn/kv{g}"


def _groups(n: int, size: int) -> list[tuple[int, int]]:
    return [(s, min(n, s + size)) for s in range(0, n, size)]


def decompose(arch, dense: dict, m: str, group: int = NEURON_GROUP) -> dict[str, dict[str, torch.Tensor]]:
    """Split every dense parameter into vertex-sized blocks (views; nothing is copied).

    Vertices: one per token (embedding row, output row), one per query head (its rows of
    W_q, its columns of W_o), one per KV head (its rows of W_k and W_v; the attention
    cache will live here), one per FFN neuron group (gate/up rows, down columns), one
    router vector per routed expert, and small norm/bias vectors on their components.
    Routed experts' SwiGLU blocks stay on their expert vertex (the expert files). What a
    model doesn't have gets no vertex: Qwen4's norms sit with its residual copies, and a hybrid
    model's linear-attention layers have no heads."""
    a, V = arch, {}
    hd = a.head_dim
    emb = dense["embed"]
    out = dense.get("lm_head")                     # None: tied, the output row is the embedding row
    for i in range(emb.shape[0]):
        V[token_entity(m, i)] = {"emb": emb[i]} if out is None else {"emb": emb[i], "out": out[i]}
    if dense["norm"] is not None:
        V[f"{m}:final_norm"] = {"w": dense["norm"]}
    V[f"{m}:rope"] = {"w": dense["inv_freq"]}
    for l, d in enumerate(dense["layers"]):
        L = f"{m}:L{l}"
        for key, part in (("n1", "input_norm"), ("n2", "post_attn_norm")):
            if d.get(key) is not None:
                V[f"{L}/{part}"] = {"w": d[key]}
        if d.get("bo") is not None:
            V[f"{L}/attn"] = {"b": d["bo"]}
        rep = a.heads // a.kv_heads
        heads, kv_heads = (a.heads, a.kv_heads) if d.get("wq") is not None else (0, 0)
        for h in range(heads):
            s = slice(h * hd, (h + 1) * hd)
            p = {"q": d["wq"][s], "o": d["wo"][:, s]}
            if d.get("bq") is not None:
                p["bq"] = d["bq"][s]
            if d.get("q_norm") is not None:
                p["qn"] = d["q_norm"][s] if a.qk_norm == "full" else d["q_norm"]
            V[head_vertex(m, l, h)] = p
        for g in range(kv_heads):
            s = slice(g * hd, (g + 1) * hd)
            p = {"k": d["wk"][s], "v": d["wv"][s]}
            for b, key in (("bk", "bk"), ("bv", "bv")):
                if d.get(key) is not None:
                    p[b] = d[key][s]
            if d.get("k_norm") is not None:
                p["kn"] = d["k_norm"][s] if a.qk_norm == "full" else d["k_norm"]
            V[kv_vertex(m, l, g)] = p
        assert a.heads == a.kv_heads * rep
        if d.get("router") is not None:
            for e in range(d["router"].shape[0]):
                V.setdefault(f"{m}:L{l}.E{e}", {})["router"] = d["router"][e]
        for name in ("shared", "mlp"):
            if d.get(name) is None:
                continue
            w = d[name]
            comp = f"{L}/{'shared_expert' if name == 'shared' else 'mlp'}"
            gate = w.get("gate")
            rows = w["up"] if gate is None else gate
            for j, (s0, s1) in enumerate(_groups(rows.shape[0], group)):
                p = {"up": w["up"][s0:s1], "down": w["down"][:, s0:s1]}
                if gate is not None:
                    p = {"gate": gate[s0:s1], **p}
                if "norm" in w:
                    p["norm"] = w["norm"]
                V[f"{comp}/n{j}"] = p
            if name == "shared" and d.get("shared_gate") is not None:
                V[comp] = {"w": d["shared_gate"][0]}
    return V


def vertex_facts(arch, m: str, V: dict) -> list[Triple]:
    """Structure facts for the vertices (tokens get only their surface form elsewhere)."""
    f: list[Triple] = []
    a = arch
    rep = a.heads // a.kv_heads
    for l in range(a.layers):
        attn = f"{m}:L{l}/attn"
        if head_vertex(m, l, 0) not in V:
            continue
        for g in range(a.kv_heads):
            K = kv_vertex(m, l, g)
            f += [(K, RDF_TYPE, "bm:KVHead"), (K, PART_OF, attn), (K, "bm:headIndex", lit(g)),
                  (K, "bm:holdsCacheBytesPerToken", lit(2 * a.head_dim * 2))]
        for h in range(a.heads):
            H = head_vertex(m, l, h)
            f += [(H, RDF_TYPE, "bm:AttentionHead"), (H, PART_OF, attn), (H, "bm:headIndex", lit(h)),
                  (H, "bm:readsKV", kv_vertex(m, l, h // rep))]
    for ent in V:
        if _NEURON_RE.search(ent):
            comp = ent.rsplit("/", 1)[0]
            f += [(ent, RDF_TYPE, "bm:NeuronGroup"), (ent, PART_OF, comp),
                  (ent, "bm:neurons", lit(V[ent]["up"].shape[0]))]
    return f


def vertex_ontology() -> list[Triple]:
    return [("bm:AttentionHead", SUBCLASS, "bm:Vertex"), ("bm:KVHead", SUBCLASS, "bm:Vertex"),
            ("bm:NeuronGroup", SUBCLASS, "bm:Vertex"), ("bm:RoutedExpert", SUBCLASS, "bm:Vertex"),
            ("bm:readsKV", DOMAIN, "bm:AttentionHead"), ("bm:readsKV", RANGE, "bm:KVHead"),
            ("bm:Vertex", DISJOINT, "bm:WeightTensor")]


# -- ingestion into the mesh -----------------------------------------------------------

def build_facts(arch, dense: dict, m: str, source_dir: str = "", extra: list[Triple] | None = None) -> dict:
    """The model's graph before it is written anywhere: its vertices, asserted facts, and the facts
    the reasoner materializes from them. `ingest` writes these; `graph_summary` counts them (the
    models catalog, brahma/catalog.py, so its numbers are the ones a node ingests)."""
    V = decompose(arch, dense, m)
    asserted = structure_facts(arch, dense, m, source_dir) + vertex_facts(arch, m, V) + list(extra or [])
    r, abox = reasoner_for(ontology() + vertex_ontology() + asserted)
    facts, new = r.materialize(abox)
    return {"V": V, "asserted": asserted, "inferred": new, "facts": sorted(facts), "clashes": r.clashes(facts),
            "reasoner": r, "abox": abox}


def graph_summary(built: dict, vocab_facts: int | None) -> dict:
    """Counts for a `build_facts` result. Edges are facts whose object is an entity (by predicate);
    attributes are facts whose object is a literal. `facts` excludes the vocabulary (one bm:surface
    per token), which is counted on its own."""
    facts = built["facts"]
    edges: dict[str, int] = {}
    attributes, entities = 0, set()
    for s, p, o in facts:
        entities.add(s)
        if is_literal(o):
            attributes += 1
        else:
            edges[p] = edges.get(p, 0) + 1
            entities.add(o)
    return {"vertices": len(built["V"]), "entities": len(entities), "facts": len(facts),
            "asserted": len(built["asserted"]), "inferred": len(built["inferred"]), "vocab_facts": vocab_facts,
            "edges": sum(edges.values()), "edges_by_type": dict(sorted(edges.items(), key=lambda kv: (-kv[1], kv[0]))),
            "attributes": attributes, "clashes": len(built["clashes"])}


async def ingest(write, replication: int, arch, dense: dict, tok, m: str, status: dict | None = None,
                 source_dir: str = "", extra: list[Triple] | None = None) -> dict:
    """Write the model's facts into the sharded hexastore (materialized first). `write(rows)` adds
    triples to it: the front's `store_write` (native/dataplane/src/hexastore.rs), which places
    each row at `replication` copies. `extra`: more asserted facts (TBox and ABox) materialized with the
    model's, e.g. the speech models and services (senses/graph.py)."""
    import asyncio
    import time
    st = status if status is not None else {}

    async def retry(fn, *args):
        for attempt in range(6):        # a node can join or leave mid-ingest; handoff moves rows after
            try:
                return await fn(*args)
            except Exception:
                if attempt == 5:
                    raise
                await asyncio.sleep(0.5 * 2 ** attempt)
    t0 = time.perf_counter()
    st.update(phase="facts", model=m)
    built = await asyncio.to_thread(build_facts, arch, dense, m, source_dir, extra)
    V, asserted, new, r, abox, clashes = (built[k] for k in ("V", "asserted", "inferred", "reasoner", "abox",
                                                              "clashes"))
    facts = built["facts"]
    for i in range(0, len(facts), 20000):
        await retry(write, facts[i:i + 20000])
        st["facts_written"] = min(len(facts), i + 20000)
    vocab = vocabulary_facts(tok, m, arch.vocab)
    for i in range(0, len(vocab), 20000):
        await retry(write, vocab[i:i + 20000])
        st["vocab_written"] = min(len(vocab), i + 20000)
    out = {"model": m, "vertices": len(V), "asserted": len(asserted), "inferred": len(new),
           "facts": len(facts), "vocab_facts": len(vocab), "clashes": clashes[:5],
           "hexastore_rows": (len(facts) + len(vocab)) * 6 * replication,
           "seconds": round(time.perf_counter() - t0, 1), "reasoner": r, "abox": abox + list(facts)}
    st.update(phase="done", **{k: v for k, v in out.items() if k not in ("reasoner", "abox")})
    return out
