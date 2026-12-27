# SPDX-License-Identifier: AGPL-3.0-only
"""The forward pass as message passing over model vertices (no model matrix anywhere).

Every step reads only the parameters of one vertex, computes that vertex's message,
and the receiving vertex sums or reduces the messages it gets:

  token vertex      h = emb(tok)                               (lookup, one vertex)
  per layer:
    RMSNorm         reduce over h on the token's own state      (norm weight vector)
    KV-head g       k_g, v_g = x·K_gᵀ, x·V_gᵀ; appends to its own cache shard
    query head h    q_h = x·Q_hᵀ; attends over the cache of kv-head h // rep;
                    message m_h = attn_h · O_hᵀ                  -> summed into h
    expert e        router message x·r_e (one dot product per expert vertex);
                    the token keeps the top-k and sends x to those experts
    neuron group j  silu(x·G_jᵀ) * (x·U_jᵀ) · D_jᵀ               -> summed (shared/dense FFN)
  output            logit_v = h·out_v for every token vertex v

Reductions that span vertices (Q/K RMSNorm over the full projection in OLMoE) run as
two-phase messages: each vertex sends a partial sum of squares, the sum comes back.

The matrices exist only as the union of vertex blocks; no step multiplies by a whole
model matrix. `forward` matches the Rust engine (RustForward) to float rounding (tests and
`python tests/graph_forward.py verify <model_dir>`). This module runs the vertices in one
process; the mesh places each vertex on the shard that owns Hash(vertex). It is a reference,
not a serving path (tests use it).
"""
from __future__ import annotations

import asyncio
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from brahma.hfmoe import ExpertExecutor, _rotate_half  # noqa: E402
from brahma.model_graph import head_vertex, kv_vertex, token_entity  # noqa: E402


class VertexCache:
    """Attention cache, one shard per KV-head vertex: (layer, g) -> K, V."""

    def __init__(self):
        self.k: dict[tuple[int, int], torch.Tensor] = {}
        self.v: dict[tuple[int, int], torch.Tensor] = {}
        self.length = 0

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (*self.k.values(), *self.v.values()))


def _rms(x: torch.Tensor, w: torch.Tensor, eps: float, ss: torch.Tensor | None = None, n: int = 0) -> torch.Tensor:
    x = x.float()
    ms = (ss / n) if ss is not None else x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(ms + eps) * w


class GraphForward:
    def __init__(self, arch, vertices: dict[str, dict[str, torch.Tensor]], m: str):
        self.a, self.V, self.m = arch, vertices, m
        self.messages = 0                  # vertex messages produced (for reporting)
        self.layer_groups: list[list[str]] = []
        for l in range(arch.layers):
            gs = []
            for comp in ("shared_expert", "mlp"):
                j = 0
                while f"{m}:L{l}/{comp}/n{j}" in vertices:
                    gs.append(f"{m}:L{l}/{comp}/n{j}")
                    j += 1
            self.layer_groups.append(gs)

    # -- vertices -------------------------------------------------------------------
    def _tokens(self, ids: list[int]) -> torch.Tensor:
        self.messages += len(ids)
        return torch.stack([self.V[token_entity(self.m, i)]["emb"] for i in ids]) * self.a.emb_mult

    def _rope(self, p0: int, T: int):
        inv = self.V[f"{self.m}:rope"]["w"]
        scale = getattr(self, "rope_scale", 1.0)
        pos = torch.arange(p0, p0 + T, dtype=torch.float32)
        freqs = torch.outer(pos, inv)
        emb = torch.cat((freqs, freqs), -1)
        return (emb.cos() * scale), (emb.sin() * scale)

    def _attention(self, l: int, x: torch.Tensor, cache: VertexCache, p0: int) -> torch.Tensor:
        a, m, V = self.a, self.m, self.V
        T, hd, rep = x.shape[0], a.head_dim, a.heads // a.kv_heads
        cos, sin = self._rope(p0, T)
        ks, vs = {}, {}
        for g in range(a.kv_heads):                                    # KV-head vertices
            P = V[kv_vertex(m, l, g)]
            k = x @ P["k"].T + (P["bk"] if "bk" in P else 0)
            v = x @ P["v"].T + (P["bv"] if "bv" in P else 0)
            ks[g], vs[g] = k, v
        qs = {}
        for h in range(a.heads):                                       # query-head vertices
            P = V[head_vertex(m, l, h)]
            qs[h] = x @ P["q"].T + (P["bq"] if "bq" in P else 0)
        if a.qk_norm == "full":                                        # two-phase reduction
            ssq = sum(q.pow(2).sum(-1, keepdim=True) for q in qs.values())
            ssk = sum(k.pow(2).sum(-1, keepdim=True) for k in ks.values())
            qs = {h: _rms(q, V[head_vertex(m, l, h)]["qn"], a.rms_eps, ssq, a.heads * hd) for h, q in qs.items()}
            ks = {g: _rms(k, V[kv_vertex(m, l, g)]["kn"], a.rms_eps, ssk, a.kv_heads * hd) for g, k in ks.items()}
        if a.clip_qkv:
            c = a.clip_qkv
            qs = {h: q.clamp(-c, c) for h, q in qs.items()}
            ks = {g: k.clamp(-c, c) for g, k in ks.items()}
            vs = {g: v.clamp(-c, c) for g, v in vs.items()}
        if a.qk_norm == "head":
            qs = {h: _rms(q, V[head_vertex(m, l, h)]["qn"], a.rms_eps) for h, q in qs.items()}
            ks = {g: _rms(k, V[kv_vertex(m, l, g)]["kn"], a.rms_eps) for g, k in ks.items()}
        for g in range(a.kv_heads):                                    # each KV vertex owns its cache
            k = ks[g] * cos + _rotate_half(ks[g]) * sin
            key = (l, g)
            cache.k[key] = k if key not in cache.k else torch.cat([cache.k[key], k])
            cache.v[key] = vs[g] if key not in cache.v else torch.cat([cache.v[key], vs[g]])
        scale = a.attn_scale if a.attn_scale is not None else 1 / math.sqrt(hd)
        total = cache.k[(l, 0)].shape[0]
        mask = torch.arange(total).view(1, total) > torch.arange(p0, p0 + T).view(T, 1)
        out = torch.zeros(T, a.hidden)
        for h in range(a.heads):
            P = V[head_vertex(m, l, h)]
            q = qs[h] * cos + _rotate_half(qs[h]) * sin
            K, Vv = cache.k[(l, h // rep)], cache.v[(l, h // rep)]
            att = (q @ K.T * scale).masked_fill(mask, float("-inf")).softmax(-1)
            out += (att @ Vv) @ P["o"].T                               # head message
            self.messages += 1
        bo = V.get(f"{m}:L{l}/attn", {}).get("b")
        return out + bo if bo is not None else out

    def _route(self, l: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.a
        if a.router == "dense":
            T = x.shape[0]
            return torch.arange(a.experts).repeat(T, 1), torch.ones(T, a.experts)
        logits = torch.stack([x @ self.V[f"{self.m}:L{l}.E{e}"]["router"] for e in range(a.experts)], -1)
        self.messages += a.experts
        if a.router == "topk_softmax":
            vals, idx = logits.topk(a.top_k, dim=-1)
            return idx, vals.softmax(-1)
        probs = logits.softmax(-1)
        vals, idx = probs.topk(a.top_k, dim=-1)
        if a.norm_topk:
            vals = vals / vals.sum(-1, keepdim=True)
        return idx, vals

    def _neurons(self, groups: list[str], x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x)
        for g in groups:
            P = self.V[g]
            y += (F.silu(x @ P["gate"].T) * (x @ P["up"].T)) @ P["down"].T
        self.messages += len(groups)
        return y

    async def forward(self, ids: list[int], cache: VertexCache, executor: ExpertExecutor) -> torch.Tensor:
        a, m, p0 = self.a, self.m, cache.length
        h = self._tokens(ids)
        for l in range(a.layers):
            L = f"{m}:L{l}"
            att = await asyncio.to_thread(self._attention, l, _rms(h, self.V[f"{L}/input_norm"]["w"], a.rms_eps),
                                          cache, p0)
            h = h + att * a.resid_mult
            x = _rms(h, self.V[f"{L}/post_attn_norm"]["w"], a.rms_eps)
            if f"{L}.E0" not in self.V and a.router != "dense":       # dense MLP layer: neuron groups only
                y = self._neurons(self.layer_groups[l], x)
            else:
                idx, gates = self._route(l, x)
                groups: dict[int, list[tuple[int, int]]] = {}
                for t in range(x.shape[0]):
                    for s in range(a.top_k):
                        groups.setdefault(int(idx[t, s]), []).append((t, s))
                rows = {e: torch.tensor([t for t, _ in ts]) for e, ts in groups.items()}
                outs = await executor(l, {e: x[r] for e, r in rows.items()})
                self.messages += len(outs)
                y = torch.zeros_like(x)
                for e, ts in groups.items():
                    g = gates[rows[e], torch.tensor([s for _, s in ts])].unsqueeze(-1)
                    y.index_add_(0, rows[e], g * outs[e])
                if self.layer_groups[l]:                               # shared expert as neuron groups
                    sg = self.V[f"{L}/shared_expert"]["w"]
                    y = y + torch.sigmoid((x @ sg).unsqueeze(-1)) * self._neurons(self.layer_groups[l], x)
            h = h + y * a.resid_mult
        cache.length += len(ids)
        hf = _rms(h[-1:], self.V[f"{m}:final_norm"]["w"], a.rms_eps)[0]
        return await asyncio.to_thread(self._logits, hf)

    def _logits(self, hf: torch.Tensor) -> torch.Tensor:
        """One dot product per token vertex. Stacked here only to vectorize the loop."""
        n = self.a.vocab
        outs = [(lambda p: p.get("out", p["emb"]))(self.V[token_entity(self.m, i)]) for i in range(n)]
        self.messages += n
        return torch.stack(outs) @ hf / self.a.logits_div


# -- verification -----------------------------------------------------------------------

def disk_executor(model_dir: str, keep: int = 96) -> ExpertExecutor:
    """Loads routed experts from their files on demand (small LRU), for verification."""
    import os
    from collections import OrderedDict

    from brahma import weights
    from brahma.hfmoe import swiglu
    weights.require_current(model_dir)
    cache: OrderedDict = OrderedDict()

    async def run(layer, work):
        out = {}
        for e, x in work.items():
            eid = f"L{layer}.E{e}"
            if eid not in cache:
                w = weights.read_expert(weights.expert_path(os.path.join(model_dir, "experts"), eid))
                cache[eid] = {k: v.float() for k, v in w.items()}
                if len(cache) > keep:
                    cache.popitem(last=False)
            cache.move_to_end(eid)
            out[e] = swiglu(cache[eid], x)
        return out
    return run


async def verify(model_dir: str, prompt: str = "The capital of France is", steps: int = 4) -> dict:
    from transformers import AutoTokenizer

    from brahma.hfmoe import KVCache, load

    from brahma.rustforward import RustForward
    from brahma.model_graph import decompose, slug
    arch, dense = load(model_dir)
    m = slug(arch.name)
    tok = AutoTokenizer.from_pretrained(f"{model_dir}/tokenizer")
    ids = tok(prompt).input_ids
    t0 = time.perf_counter()
    V = decompose(arch, dense, m)
    t_dec = time.perf_counter() - t0
    ref, gf = RustForward(arch, dense), GraphForward(arch, V, m)
    gf.rope_scale = dense["rope_scale"]
    ex = disk_executor(model_dir)
    c1, c2 = KVCache(arch.layers), VertexCache()
    worst, same, seq = 0.0, 0, []
    cur = ids
    with torch.no_grad():
        for _ in range(steps):
            a = await ref.forward(cur, c1, ex)
            t1 = time.perf_counter()
            b = await gf.forward(cur, c2, ex)
            worst = max(worst, ((a - b).abs().max() / a.abs().max()).item())
            nxt_a, nxt_b = int(a.argmax()), int(b.argmax())
            same += nxt_a == nxt_b
            seq.append(nxt_b)
            cur = [nxt_a]
    return {"model": arch.name, "vertices": len(V), "decompose_s": round(t_dec, 2),
            "messages": gf.messages, "steps": steps, "same_next_token": f"{same}/{steps}",
            "max_rel_logit_diff": f"{worst:.2e}", "text": tok.decode(seq),
            "cache_kv_vertices": len(c2.k), "cache_bytes": c2.bytes()}


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "verify":
        import json
        print(json.dumps(asyncio.run(verify(sys.argv[2])), indent=2))
    else:
        print(__doc__)
