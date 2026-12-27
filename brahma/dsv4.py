# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4 (`deepseek_v4`: DeepSeek-V4-Flash, V4-Pro) and V4.1 (`deepseek_v41`: DeepSeek-V4.1-Flash):
the arch.json settings, the engram table file and the numeric reference.

The converter (Asyml8-labs/converter) writes V4 and V4.1 checkpoints, streaming the Hub's FP8/FP4 files; the Rust
engine runs them (native/engine/src/dsv4.rs). `Reference` below is V4's forward pass the engine must
match: it matches transformers (models/deepseek_v4) on a tiny random model, tests/test_dsv4.py, and the
engine matches it, tests/test_dsv4_engine.py. `Reference41`, V4.1's, matches DeepSeek's own model.py
(tests/test_dsv41.py), and the engine matches it (tests/test_dsv41_engine.py). The design, read from the
released code and checkpoint (Hub revision 60d8d70 of DeepSeek-V4-Flash, and DeepSeek's inference/model.py):

  attention   shared-KV MQA: one KV head with K == V, queries through a low-rank projection, partial
              interleaved RoPE on the last rope_dim dims, a learned sink logit per head, the output
              de-rotated at the query position, and a grouped output projection (o_groups). Every
              layer sees a sliding window of `window` positions; on top:
                sliding  nothing more (RoPE theta 1e4)
                csa      one compressed entry per csa_ratio tokens (overlapping windows of 2 x ratio,
                         softmax-gated pooling, RMSNorm, RoPE at the window start), of which a Lightning
                         Indexer (index_heads heads of index_dim, its own compressor) keeps the top
                         index_topk per query
                hca      one entry per hca_ratio tokens, every causal entry seen
              (csa/hca: the compressed RoPE, theta 160000 with YaRN).
  residual    manifold-constrained hyper-connections: hc_mult streams per token; before attention and
              before the MoE a projection gives a read mix (sigmoid), a write mix (2 sigmoid) and an
              hc x hc stream mix made doubly stochastic by hc_iters Sinkhorn steps; a final head folds
              the streams before the norm and LM head
  moe         every layer: scores sqrt(softplus(logits)); the hash layers take their experts from a
              token-id table (tid2eid), the rest the top k of scores + a correction bias; weights are
              the chosen scores normalized, times routed_scale; one shared expert; SwiGLU with the gate
              clamped to <= swiglu_limit and up to [-limit, limit], routed and shared alike

V4.1 (read from DeepSeek's inference/model.py and engram.py shipped with DeepSeek-V4.1-Flash, and its
config.json and tensor index, snapshot 1214) changes, against V4:

  attention   no per-head query norm; per-layer compress ratio 0 (window only), 1 (every token one
              compressed entry, a plain projection) or 2 (softmax-gated pooling of 2 tokens, no position
              bias, no overlap); RoPE of every compressed layer at compress theta with YaRN and no
              attention scaling. Sharing: only kv_sources compress, later layers of the same ratio read
              the latest source's entries; the indexer's keys come from the source's latent (wk, k_norm),
              and only index_sources score: the layers between reuse the latest source's picks. Two-level
              top-k: the candidate source keeps, per query, the candidate_blocks blocks of
              candidate_block_size entries with the best entry score (the query's newest block always),
              and later index sources pick their top index_topk inside those blocks.
  engram      on engram layers, before the block: the n-grams (2 .. max) ending at each position, over a
              normalized ("compressed") token vocabulary, hash into a prime-sized bucket per (n, head) of
              one FP8 table per layer; the rows' projection gives a key per stream and a shared value,
              each stream adds value x sigmoid(signed sqrt(normalized stream . key)).
  residual    the hyper-connection read mix of a sublayer comes from the stream before the previous
              sublayer (attention reads with the previous layer's FFN mix, the FFN with this layer's
              attention mix); no hc_head: the last FFN mix folds the streams before the norm and head.
  moe         no hash layers: every layer routes by score + correction bias.

The engram tables (98 GB of FP8 each in V4.1-Flash) stay as stored, FP8 values and E8M0 scales, in
their own file (ENGRAM_FILE), memory-mapped, beside the dense state.

Graph mapping: each routed expert is an expert node `L<layer>.E<idx>` (an ordinary SwiGLU file);
everything else is the token node's dense state. The V4 settings are arch.dsv4; the clamp is
arch.swiglu_limit, because it belongs to every expert kernel's arithmetic.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .hfmoe import Arch

V41_TYPES = {"deepseek_v41", "deepseek_v41_text"}
ENGRAM_FILE = "engram.safetensors"
ENGRAM_FORMAT = "brahma-engram-v1"


def is_v41(arch: Arch) -> bool:
    return arch.model_type in V41_TYPES


def source(sources: list[int], l: int) -> int | None:
    """V4.1: the layer whose compressed KV (or indexer picks) layer l uses: the latest source <= l."""
    return max((s for s in sources if s <= l), default=None)


def ratio(arch: Arch, l: int) -> int:
    v = arch.dsv4
    if is_v41(arch):
        return v["ratios"][l]
    return {"csa": v["csa_ratio"], "hca": v["hca_ratio"]}.get(v["kinds"][l], 0)


# -- V4.1's engram: the table file -----------------------------------------------------------------


def read_engram(model_dir: str, mmap: bool = True) -> dict[str, torch.Tensor]:
    """The engram tables, "L<layer>.weight" (E4M3 bytes) and "L<layer>.scale" (E8M0 bytes, one per 32),
    as views of the memory-mapped file."""
    from . import weights as W
    tensors, meta = W.decode(W.read_bytes(os.path.join(model_dir, ENGRAM_FILE), mmap))
    if meta.get("format") != ENGRAM_FORMAT:
        raise W.WeightsError(f"{ENGRAM_FILE} is not a brahma engram table")
    return tensors


def scale_f32(scale: torch.Tensor) -> torch.Tensor:
    """Block scales as FP32: E8M0 (float8_e8m0fnu, or its raw bytes as uint8: 2^(b - 127)) or float."""
    if scale.dtype == torch.uint8:
        return (scale.to(torch.float32) - 127.0).exp2()
    return scale.to(torch.float32)


def engram_rows(table: dict, l: int, ids: torch.Tensor) -> torch.Tensor:
    """Rows `ids` of layer l's table, widened exactly to FP32."""
    w, s = table[f"L{l}.weight"][ids], table[f"L{l}.scale"][ids]
    v = w.view(torch.float8_e4m3fn).float()
    return (v.unflatten(-1, (s.shape[-1], -1)) * scale_f32(s).unsqueeze(-1)).flatten(-2)


# -- the reference forward pass -------------------------------------------------------------------


def rms(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim (unweighted when w is None), FP32, as transformers' V4 norms."""
    x32 = x.float()
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else w * y


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """V4's interleaved RoPE on the last 2 * cos.shape[-1] dims of x [n, (heads,) d]; cos/sin [n, rd/2]."""
    c, s = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
    if x.dim() == 3:
        c, s = c.unsqueeze(1), s.unsqueeze(1)
    rd = c.shape[-1]
    nope, r = x[..., :-rd], x[..., -rd:]
    rot = torch.stack((-r[..., 1::2], r[..., 0::2]), -1).flatten(-2)
    return torch.cat([nope, r * c + rot * s], -1)


def swiglu_clamped(w: dict, x: torch.Tensor, limit: float) -> torch.Tensor:
    """V4's SwiGLU: gate clamped to <= limit and up to [-limit, limit] before SiLU x up (limit 0: none)."""
    g, u = F.linear(x, w["gate"]), F.linear(x, w["up"])
    if limit > 0:
        g, u = g.clamp(max=limit), u.clamp(min=-limit, max=limit)
    return F.linear(F.silu(g) * u, w["down"])


class _Comp:
    """One compressor's state: the projected rows (kv | gate, no position bias) of every position so
    far, and the entries made from them (one per complete window of `ratio` positions); V4.1 also
    keeps the index keys made from the same windows."""

    def __init__(self, ratio: int, overlap: bool):
        self.ratio, self.overlap = ratio, overlap
        self.rows: torch.Tensor | None = None
        self.entries: torch.Tensor | None = None
        self.index_keys: torch.Tensor | None = None

    @property
    def count(self) -> int:
        return 0 if self.entries is None else self.entries.shape[0]


def _cat(a: torch.Tensor | None, b: torch.Tensor) -> torch.Tensor:
    return b if a is None else torch.cat([a, b])


class Cache:
    """A session's state for the reference: every layer's rotated K (= V) rows and, on csa/hca layers
    (V4.1: on KV sources), the compressor (and V4's indexer compressor) state; V4.1 also the token ids,
    for the engram's n-grams. It keeps the whole history; the engine's own cache keeps only the window
    and the compressors' pending rows."""

    def __init__(self, arch: Arch):
        v = arch.dsv4
        self.length = 0
        self.ids: list[int] = []
        self.keys: list[torch.Tensor | None] = [None] * arch.layers
        if is_v41(arch):
            self.comp = [_Comp(ratio(arch, l), False) if l in v["kv_sources"] else None for l in range(arch.layers)]
            self.index = [None] * arch.layers
        else:
            self.comp = [_Comp(ratio(arch, l), k == "csa") if k in ("csa", "hca") else None
                         for l, k in enumerate(v["kinds"])]
            self.index = [_Comp(v["csa_ratio"], True) if k == "csa" else None for k in v["kinds"]]


def topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """[t, n] bool: each row's top k scores, ties at the k-th going to the earliest entries. ReLU scores
    tie often (at exactly 0), and topk breaks ties by how many entries it scans, so a prompt run in
    pieces would pick other entries than one pass; DeepSeek's and transformers' topk leave ties to the
    implementation."""
    k = min(k, scores.shape[-1])
    if k == 0:
        return torch.zeros(scores.shape, dtype=torch.bool)
    kth = scores.topk(k, dim=-1).values[:, -1:]
    above, tie = scores > kth, scores == kth
    return above | (tie & (tie.cumsum(-1) <= k - above.sum(-1, keepdim=True)))


class Reference:
    """DeepSeek-V4's forward pass in FP32 torch, over converted dense state and expert records
    (`experts`: id -> {gate, up, down}). forward() takes a session's new token ids and returns the
    logits of the last one; a prompt in pieces, or token by token, gives what one pass gives.
    `clamp=False` drops the SwiGLU clamp (to measure what it changes). Reference41 is V4.1's."""

    def __init__(self, arch: Arch, dense: dict, experts: dict[str, dict], clamp: bool = True):
        self.a, self.v, self.d, self.experts = arch, arch.dsv4, dense, experts
        self.limit = arch.swiglu_limit if clamp else 0.0

    def new_cache(self) -> Cache:
        return Cache(self.a)

    def _cs(self, compressed: bool, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = "compress" if compressed else "main"
        freqs = pos.float()[:, None] * self.d[f"inv_freq_{key}"]
        sc = self.d[f"rope_scale_{key}"]
        return freqs.cos() * sc, freqs.sin() * sc

    def _mixes(self, hp: dict, h: torch.Tensor):
        """Hyper-connection mixes of the streams h [n, hc, D]: (pre [n, hc] read, post [n, hc] write,
        comb [n, hc, hc] stream mix, made doubly stochastic by Sinkhorn)."""
        a, hc = self.a, self.v["hc_mult"]
        eps = self.v["hc_eps"]
        mix = F.linear(rms(h.reshape(h.shape[0], -1), None, a.rms_eps), hp["fn"])
        pre_w, post_w, comb_w = mix.split([hc, hc, hc * hc], dim=-1)
        pre_b, post_b, comb_b = hp["base"].split([hc, hc, hc * hc])
        s0, s1, s2 = hp["scale"].unbind(0)
        comb_w = comb_w.view(-1, hc, hc)
        pre = torch.sigmoid(pre_w * s0 + pre_b) + eps
        post = 2 * torch.sigmoid(post_w * s1 + post_b)
        comb = torch.softmax(comb_w * s2 + comb_b.view(hc, hc), dim=-1) + eps
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        for _ in range(self.v["hc_iters"] - 1):
            comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
            comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
        return pre, post, comb

    @staticmethod
    def _hc_read(pre: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return (pre.unsqueeze(-1) * h).sum(dim=1)

    @staticmethod
    def _hc_write(post: torch.Tensor, comb: torch.Tensor, out: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Hyper-connection write: post x block output + comb^T @ streams -> [n, hc, D]."""
        return post.unsqueeze(-1) * out.unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), h)

    def _compress(self, cw: dict, st: _Comp, rows_new: torch.Tensor, end: int, width: int) -> None:
        """Add a segment's projected rows (ending at position `end`) to a compressor and make the
        entries of every window it completes (transformers' CSA/HCA compressor and indexer math)."""
        st.rows = _cat(st.rows, rows_new)
        r, first, last = st.ratio, st.count, end // st.ratio
        if last <= first:
            return
        n = last - first
        W = 2 * width if st.overlap else width
        chunk = st.rows[first * r:last * r].view(n, r, 2 * W)
        kv, gate = chunk[..., :W], chunk[..., W:] + cw["ape"]
        if st.overlap:
            d = width
            nk = kv.new_zeros((n, 2 * r, d))
            ng = gate.new_full((n, 2 * r, d), float("-inf"))
            nk[:, r:], ng[:, r:] = kv[..., d:], gate[..., d:]
            if n > 1:
                nk[1:, :r], ng[1:, :r] = kv[:-1, :, :d], gate[:-1, :, :d]
            if first > 0:                                   # the window before: its first half
                prev = st.rows[(first - 1) * r:first * r]
                nk[0, :r], ng[0, :r] = prev[:, :d], (prev[:, W:] + cw["ape"])[:, :d]
            kv, gate = nk, ng
        comp = rms((kv * gate.softmax(dim=1, dtype=torch.float32)).sum(dim=1), cw["norm"], self.a.rms_eps)
        cos, sin = self._cs(True, torch.arange(first, last) * r)
        st.entries = _cat(st.entries, rope(comp, cos, sin))

    def _visible(self, l: int, qp: torch.Tensor, n: int, index) -> torch.Tensor:
        """[t, n] bool: which compressed entries each query sees (causal; csa: the indexer's picks)."""
        thr = (qp + 1) // ratio(self.a, l)
        causal = torch.arange(n).view(1, -1) < thr.view(-1, 1)
        if index is None:
            return causal
        iq, iw, keys = index
        scores = torch.matmul(iq.float(), keys.float().T.unsqueeze(0))          # [t, heads, n]
        scores = F.relu(scores) * self.v["index_dim"] ** -0.5
        scores = (scores * iw.unsqueeze(-1)).sum(dim=1)                       # [t, n]
        scores = scores.masked_fill(~causal, float("-inf"))
        return topk_mask(scores, self.v["index_topk"]) & causal

    def _window(self, l: int, kv: torch.Tensor, cache: Cache, pos: torch.Tensor):
        """Add the new rotated K rows to layer l's cache -> (the window's keys, [T, k] mask)."""
        p0, w = cache.length, self.v["window"]
        cache.keys[l] = _cat(cache.keys[l], kv)
        s0 = max(0, p0 - (w - 1))
        kpos = torch.arange(s0, p0 + kv.shape[0])
        mask = (kpos.view(1, -1) <= pos.view(-1, 1)) & (kpos.view(1, -1) > pos.view(-1, 1) - w)
        return cache.keys[l][s0:], mask

    def _attend(self, p: dict, q: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor, cos, sin) -> torch.Tensor:
        """Queries [T, H, hd] over keys (= values) [k, hd] where mask [T, k], with the heads' sink logits;
        the output de-rotated at the query positions and through the grouped output projection."""
        a, v = self.a, self.v
        H, T = a.heads, q.shape[0]
        bias = torch.zeros(mask.shape).masked_fill_(~mask, float("-inf"))
        w = torch.matmul(q.transpose(0, 1), keys.T) * a.attn_scale + bias          # [H, T, k]
        logits = torch.cat([w, p["sinks"].view(H, 1, 1).expand(H, T, 1)], -1)
        probs = F.softmax(logits - logits.max(dim=-1, keepdim=True).values, dim=-1)[..., :-1]
        o = rope(torch.matmul(probs, keys).transpose(0, 1), cos, -sin)              # [T, H, hd], de-rotated
        g = v["o_groups"]
        wa = p["wo_a"].view(g, v["o_lora"], -1)
        grouped = o.reshape(T, g, -1)
        mid = torch.cat([F.linear(grouped[:, i], wa[i]) for i in range(g)], -1)
        return F.linear(mid, p["wo_b"])

    def _attention(self, l: int, x: torch.Tensor, cache: Cache) -> torch.Tensor:
        """New positions [T, D] through layer l's attention -> [T, D]. Updates the cache."""
        a, v, p = self.a, self.v, self.d["layers"][l]
        kind, H, hd = v["kinds"][l], a.heads, a.head_dim
        T, p0 = x.shape[0], cache.length
        end = p0 + T
        pos = torch.arange(p0, end)
        cos, sin = self._cs(kind != "sliding", pos)
        qr = rms(F.linear(x, p["wq_a"]), p["q_norm"], a.rms_eps)
        q = rope(rms(F.linear(qr, p["wq_b"]).view(T, H, hd), None, a.rms_eps), cos, sin)
        kv = rope(rms(F.linear(x, p["wkv"]), p["kv_norm"], a.rms_eps), cos, sin)
        keys, mask = self._window(l, kv, cache, pos)
        if kind in ("csa", "hca"):
            c = p["comp"]
            st = cache.comp[l]
            self._compress(c, st, torch.cat([F.linear(x, c["wkv"]), F.linear(x, c["wgate"])], -1), end, hd)
            index = None
            if kind == "csa":
                ix, ist = p["index"], cache.index[l]
                self._compress(ix, ist, torch.cat([F.linear(x, ix["wkv"]), F.linear(x, ix["wgate"])], -1), end,
                               v["index_dim"])
                ccos, csin = self._cs(True, pos)
                iq = rope(F.linear(qr, ix["wq_b"]).view(T, v["index_heads"], v["index_dim"]), ccos, csin)
                index = (iq, F.linear(x, ix["wproj"]) * v["index_heads"] ** -0.5, ist.entries)
            if st.count:
                mask = torch.cat([mask, self._visible(l, pos, st.count, index)], 1)
                keys = torch.cat([keys, st.entries])
        return self._attend(p, q, keys, mask, cos, sin)

    def _moe(self, l: int, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        a, p = self.a, self.d["layers"][l]
        scores = F.softplus(F.linear(x, p["router"])).sqrt()
        if "tid2eid" in p:
            idx = p["tid2eid"].long()[ids]
        else:
            idx = (scores + p["bias"]).topk(a.top_k, dim=-1).indices
        w = scores.gather(1, idx)
        gates = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * a.routed_scale
        y = swiglu_clamped(p["shared"], x, a.swiglu_limit)
        for e in idx.unique().tolist():
            r, k = (idx == e).nonzero(as_tuple=True)
            y[r] += gates[r, k, None] * swiglu_clamped(self.experts[f"L{l}.E{e}"], x[r], self.limit)
        return y

    def _head(self, pre: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        out = rms(self._hc_read(pre, h), self.d["norm"], self.a.rms_eps)
        head = self.d["lm_head"] if self.d.get("lm_head") is not None else self.d["embed"]
        return F.linear(out, head)[0]

    def forward(self, ids: list[int], cache: Cache) -> torch.Tensor:
        """New token ids through every layer -> logits [vocab] of the last one."""
        a = self.a
        tid = torch.tensor(ids)
        h = self.d["embed"][tid].unsqueeze(1).expand(-1, self.v["hc_mult"], -1).contiguous()
        for l in range(a.layers):
            p = self.d["layers"][l]
            pre, post, comb = self._mixes(p["hc_attn"], h)
            out = self._attention(l, rms(self._hc_read(pre, h), p["n1"], a.rms_eps), cache)
            h = self._hc_write(post, comb, out, h)
            pre, post, comb = self._mixes(p["hc_ffn"], h)
            h = self._hc_write(post, comb, self._moe(l, rms(self._hc_read(pre, h), p["n2"], a.rms_eps), tid), h)
        cache.length += len(ids)
        hp = self.d["hc_head"]
        last = h[-1:]
        mix = F.linear(rms(last.reshape(1, -1), None, a.rms_eps), hp["fn"])
        pre = torch.sigmoid(mix * hp["scale"] + hp["base"]) + self.v["hc_eps"]
        return self._head(pre, last)


class Reference41(Reference):
    """DeepSeek-V4.1's forward pass (DeepSeek's inference/model.py) in FP32 torch, as Reference; the
    engram tables `dense["engram_table"]` as read_engram gives them (hfmoe.load does). It matches
    DeepSeek's model.py run with its kernels' activation quantization left out (tests/test_dsv41.py)."""

    def _engram_ids(self, cache: Cache, T: int) -> torch.Tensor:
        """[T, engram layers, (ngram - 1) x heads] table rows of the n-grams ending at the new positions
        (DeepSeek's NgramHashState: positions before the sequence read as the pad token)."""
        e = self.d["engram"]
        n = self.v["engram"]["ngram"]
        comp = e["token_map"].long()[torch.tensor(cache.ids)]
        pos = torch.arange(len(cache.ids) - T, len(cache.ids))
        toks, blocked = [], torch.zeros(T, dtype=torch.bool)
        for shift in range(n):
            blocked = blocked | (pos < shift)
            toks.append(torch.where(blocked, e["pad"], comp[(pos - shift).clamp_min(0)]))
        prod = torch.stack(toks, -1).unsqueeze(1) * torch.tensor(e["mult"]).unsqueeze(0)      # [T, layers, n]
        primes = torch.tensor(e["primes"])                                                     # [layers, n-1, heads]
        rolling, out = prod[..., 0], []
        for i in range(1, n):
            rolling = torch.bitwise_xor(rolling, prod[..., i])
            out.append(rolling.unsqueeze(-1) % primes[:, i - 1])
        return torch.cat(out, -1) + torch.tensor(e["offsets"])

    def _engram(self, l: int, h: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """The engram of layer l on the streams h [T, hc, D]: each stream gains the rows' value, gated by
        how its normalized dot with the stream's key goes."""
        p, D, hc = self.d["layers"][l]["engram"], self.a.hidden, self.v["hc_mult"]
        emb = engram_rows(self.d["engram_table"], l, rows).flatten(-2)                # [T, cols x dim]
        key, value = F.linear(emb, p["wkv"]).split([hc * D, D], dim=-1)
        key = key.unflatten(-1, (hc, D))
        eps = self.a.rms_eps
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
        dot = (h * (p["q"] * p["k"]) * key).sum(-1) * rstd * D ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        return h + gate.unsqueeze(-1) * value.unsqueeze(-2)

    def _compress41(self, l: int, x: torch.Tensor, st: _Comp, end: int) -> None:
        """A KV source's new latents: ratio 1, one per position (a projection); above, softmax-gated pools of
        each complete window of `ratio` positions. Each latent, rotated at its window's first position,
        becomes an entry, and through wk and k_norm an index key."""
        a, p = self.a, self.d["layers"][l]
        c, ix, r = p["comp"], p["index"], st.ratio
        first = st.count
        if r == 1:
            lat = rms(F.linear(x, c["wkv"]), c["norm"], a.rms_eps)
        else:
            st.rows = _cat(st.rows, torch.cat([F.linear(x, c["wkv"]), F.linear(x, c["wgate"])], -1))
            n = end // r - first
            if n <= 0:
                return
            chunk = st.rows[first * r:(first + n) * r].view(n, r, -1)
            kv, gate = chunk.chunk(2, dim=-1)
            lat = rms((kv * gate.softmax(dim=1)).sum(dim=1), c["norm"], a.rms_eps)
        cos, sin = self._cs(True, torch.arange(first, first + lat.shape[0]) * r)
        st.index_keys = _cat(st.index_keys, rope(rms(F.linear(lat, ix["wk"]), ix["k_norm"], a.rms_eps), cos, sin))
        st.entries = _cat(st.entries, rope(lat, cos, sin))

    def _pick(self, l: int, x: torch.Tensor, qr: torch.Tensor, pos: torch.Tensor, st: _Comp, shared: dict):
        """An index source's [T, n] picks among the n compressed entries: the indexer's top index_topk of
        the causal ones; within the candidate blocks after the candidate source, which sets them."""
        v, p = self.v, self.d["layers"][l]["index"]
        T, ih, idim = x.shape[0], v["index_heads"], v["index_dim"]
        cos, sin = self._cs(True, pos)
        iq = rope(F.linear(qr, p["wq_b"]).view(T, ih, idim), cos, sin)
        w = F.linear(x, p["wproj"]) * (idim ** -0.5 * ih ** -0.5)
        scores = (F.relu(torch.matmul(iq, st.index_keys.T)) * w.unsqueeze(-1)).sum(dim=1)     # [T, n]
        n = scores.shape[-1]
        counts = (pos + 1) // st.ratio
        causal = torch.arange(n).view(1, -1) < counts.view(-1, 1)
        scores = scores.masked_fill(~causal, float("-inf"))
        cand = v["candidate"]
        if cand and l == cand["source"]:
            bs = cand["block_size"]
            blocks = F.pad(scores, (0, -n % bs), value=float("-inf")).unflatten(-1, (-1, bs)).amax(-1)
            # the block holding the query's newest entry is pinned in: it may not be full yet
            last = torch.div(counts - 1, bs, rounding_mode="floor")
            blocks = blocks.masked_fill(torch.arange(blocks.shape[-1]).view(1, -1) == last.view(-1, 1), float("inf"))
            keep = topk_mask(blocks, cand["blocks"]) & (blocks > float("-inf"))
            shared["candidates"] = keep.repeat_interleave(bs, dim=-1)[:, :n]
        elif cand and l > cand["source"]:
            scores = scores.masked_fill(~shared["candidates"], float("-inf"))
        return topk_mask(scores, v["index_topk"]) & (scores > float("-inf"))

    def _attention41(self, l: int, x: torch.Tensor, cache: Cache, shared: dict) -> torch.Tensor:
        a, v, p = self.a, self.v, self.d["layers"][l]
        H, hd, r = a.heads, a.head_dim, v["ratios"][l]
        T, p0 = x.shape[0], cache.length
        pos = torch.arange(p0, p0 + T)
        cos, sin = self._cs(r > 0, pos)
        qr = rms(F.linear(x, p["wq_a"]), p["q_norm"], a.rms_eps)
        q = rope(F.linear(qr, p["wq_b"]).view(T, H, hd), cos, sin)
        kv = rope(rms(F.linear(x, p["wkv"]), p["kv_norm"], a.rms_eps), cos, sin)
        keys, mask = self._window(l, kv, cache, pos)
        if r:
            st = cache.comp[source(v["kv_sources"], l)]
            if l in v["kv_sources"]:
                self._compress41(l, x, st, p0 + T)
            if l in v["index_sources"]:
                shared["picks"] = self._pick(l, x, qr, pos, st, shared) if st.count else torch.zeros(T, 0, dtype=torch.bool)
            if st.count:
                mask = torch.cat([mask, shared["picks"]], 1)
                keys = torch.cat([keys, st.entries])
        return self._attend(p, q, keys, mask, cos, sin)

    def forward(self, ids: list[int], cache: Cache) -> torch.Tensor:
        """New token ids through every layer -> logits [vocab] of the last one."""
        a, v = self.a, self.v
        T, hc = len(ids), v["hc_mult"]
        cache.ids += list(ids)
        tid = torch.tensor(ids)
        e = v["engram"]
        rows = self._engram_ids(cache, T) if e else None
        h = self.d["embed"][tid].unsqueeze(1).expand(-1, hc, -1).contiguous()
        pre = torch.zeros(T, hc)
        pre[:, 0] = 1.0                       # the first read takes stream 0 (all streams are equal there)
        shared: dict = {}
        for l in range(a.layers):
            p = self.d["layers"][l]
            if e and l in e["layers"]:
                h = self._engram(l, h, rows[:, e["layers"].index(l)])
            pre_a, post, comb = self._mixes(p["hc_attn"], h)
            out = self._attention41(l, rms(self._hc_read(pre, h), p["n1"], a.rms_eps), cache, shared)
            h = self._hc_write(post, comb, out, h)
            pre, post, comb = self._mixes(p["hc_ffn"], h)
            h = self._hc_write(post, comb, self._moe(l, rms(self._hc_read(pre_a, h), p["n2"], a.rms_eps), tid), h)
        cache.length += T
        return self._head(pre[-1:], h[-1:])
