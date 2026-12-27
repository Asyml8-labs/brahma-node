# SPDX-License-Identifier: AGPL-3.0-only
"""Real open-weight MoE models on the mesh.

Supported Hugging Face architectures, implemented to match `transformers`
numerically (see tests/test_hfmoe.py):

  granitemoe  IBM Granite 3.x MoE   top-k on logits, softmax over the k; embedding,
                                    attention, residual and logit multipliers
  qwen2_moe   Qwen1.5 / Qwen2 MoE   softmax over all experts then top-k; shared expert
                                    behind a sigmoid gate; QKV bias; dense layers mixed in
  qwen3_moe   Qwen3 MoE             renormalized top-k; per-head Q/K RMSNorm
  olmoe       AllenAI OLMoE         Q/K RMSNorm over the full projection; optional QKV clip
  ergo        Amazon Ergo           sigmoid router with a selection-only bias, renormalized and
                                    scaled; ungated ReLU² experts, each with its own output
                                    RMSNorm; one shared expert (also normed); a dense first layer;
                                    pre and post norms around attention and the FFN, joined to the
                                    residual by learned gates; sliding-window attention with
                                    interleaved rotary on 3 of every 4 layers, full attention
                                    without positions on the 4th (docs/ergo.md)
  minicpm5_moe OpenBMB MiniCPM5 MoE sigmoid router with a selection-only bias, renormalized and scaled;
                                    SwiGLU experts beside one ungated shared expert; dense first
                                    layer(s); full attention with a sigmoid output gate
  qwen3_5_moe Qwen3.5 / Qwen3.6 MoE hybrid: 3 of every 4 layers Gated DeltaNet (linear attention,
                                    a [k_dim, v_dim] state per value head), the 4th gated full
                                    attention (sigmoid output gate, RoPE on a quarter of each head);
                                    renormalized top-k with a sigmoid-gated shared expert on every
                                    layer; zero-centered RMSNorm. Also its text config,
                                    qwen3_5_moe_text. Vision tower and MTP layer not converted.
  qwen4_moe   Qwen4 (35B-A3B)       qwen4_exp under its release name (also qwen4_moe_text).
  qwen4_exp   Qwen3.8-Flash-Next    the qwen3_5_moe hybrid plus gated residual copies (4 copies of the
                                    hidden state, sigmoid read and write gates, a final mixer instead
                                    of a final norm), hashed n-gram embeddings on layer 2 (a 20B-value
                                    table in its own memory-mapped file) and Qwen Sparse Attention (an
                                    indexer keeps the top 512 blocks of 4 keys per query). Also its
                                    text config, qwen4_exp_text (qwen4exp.py). The forward pass
                                    is the engine's (native/engine/src/qwen4.rs). Vision tower and MTP
                                    layer not converted.
  deepseek_v4 DeepSeek-V4-Flash/Pro (dsv4.py; converted by the converter): compressed sparse attention,
                                    hyper-connections, hash and bias-corrected routing, a SwiGLU clamp
                                    (arch.json swiglu_limit, applied by every expert kernel: ffn,
                                    kernels.ExpertKernel, brahma-expertd). The engine runs it
                                    (native/engine/src/dsv4.rs), matching dsv4.Reference.
  deepseek_v41 DeepSeek-V4.1-Flash, text only (dsv4.py; converted by the converter): V4 with KV and indexer sharing
                                    across layers, a two-level indexer, engram n-gram tables
                                    (engram.safetensors, memory-mapped). The engine runs it
                                    (native/engine/src/dsv4.rs), matching dsv4.Reference41.

Graph mapping (Section 9): each routed expert becomes an expert node
`L<layer>.E<idx>` (gate/up/down SwiGLU block, one file) hosted on a shard and
paged through its LRU cache. Everything else (embeddings, attention, norms,
router, shared experts, dense MLP layers, LM head) is the token node's dense
state. This module loads a converted model in that layout (load) and keeps the session-cache
carriers, the executor helpers and sampling; the forward pass itself runs in the Rust engine
(rustforward.py, native/engine). Expert calls go through an executor, so the identical pass runs
locally for verification or over gRPC on the mesh. Converting a checkpoint into this layout is the
converter's job (the private Asyml8-labs/converter repository); a node only loads Brahma models.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Awaitable, Callable

import torch
import torch.nn.functional as F

from . import hfarch as _hfarch

# Hybrid layers (Qwen3.5 / Qwen3.6, the Qwen3-Next design): Gated DeltaNet linear attention with a
# fixed-size recurrent state per head, and every few layers gated full attention. `qwen3_5_moe` is
# the checkpoint's multimodal config (its text_config is used; the vision tower is not converted).
HYBRID_TYPES = {"qwen3_5_moe", "qwen3_5_moe_text"}
# Qwen3.8-Flash-Next (`qwen4_exp`): the same hybrid plus gated residual copies, n-gram embeddings and
# sparse attention (qwen4exp.py). Qwen4 (`qwen4_moe`, Qwen/Qwen4-35B-A3B) is the same model under its
# release name: transformers 5.27 subclasses every qwen4_exp class unchanged.
QWEN4_TYPES = {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}
# DeepSeek-V4 and V4.1 (dsv4.py): converted from the Hub's FP8/FP4 checkpoint by the converter; the engine
# runs them (rustforward.py).
V4_TYPES = {"deepseek_v4", "deepseek_v41", "deepseek_v41_text"}
MOE_TYPES = {"granitemoe", "qwen2_moe", "qwen3_moe", "olmoe", "ergo", "minicpm5_moe"} | HYBRID_TYPES | QWEN4_TYPES | V4_TYPES
# Dense models: each MLP is split into column slices that become expert nodes.
# SwiGLU is separable over its intermediate dimension, so sum(slices) == MLP exactly.
DENSE_TYPES = {"llama", "mistral", "qwen2", "qwen3", "granite"}
SUPPORTED = MOE_TYPES | DENSE_TYPES

# Every supported family starts on hfarch's default adapter; a family registers its own as it lands.
_default_family_adapter = _hfarch.default()
for _family in SUPPORTED:
    _hfarch.register(_family, _default_family_adapter)
del _family, _default_family_adapter


@dataclass
class Arch:
    model_type: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab: int
    experts: int
    top_k: int
    ffn: int
    rms_eps: float
    router: str                       # "topk_softmax" (Granite) | "softmax_topk" | "sigmoid_bias" (Ergo, MiniCPM5) | "dense"
    norm_topk: bool = False
    qk_norm: str = "none"             # none | head | full
    clip_qkv: float | None = None
    attn_scale: float | None = None   # None -> 1/sqrt(head_dim)
    emb_mult: float = 1.0
    resid_mult: float = 1.0
    logits_div: float = 1.0
    shared: bool = False
    moe_layers: list[int] = field(default_factory=list)
    name: str = ""
    # Ergo (all off for the other models, so their arch.json files load unchanged)
    sandwich: bool = False            # post-attention and post-FFN norms, joined to the residual by learned gates
    routed_scale: float = 1.0         # routed experts' gates are multiplied by this after renormalizing
    rope_style: str = "half"          # "half" (rotate the two halves) | "pairs" (rotate interleaved pairs)
    window: int = 0                   # sliding attention window on the local layers (0: every layer sees all)
    global_every: int = 0             # every n-th layer attends to everything, without rotary (0: none)
    global_qk_scale: float | None = None   # those layers' Q and K are each multiplied by its square root
    # Hybrid models (HYBRID_TYPES; all off for the others, like Ergo's). layer_types[l] is "linear_attention" (Gated DeltaNet) or
    # "full_attention"; empty means every layer is full attention.
    layer_types: list[str] = field(default_factory=list)
    attn_gate: bool = False           # q_proj also yields a per-head output gate: out * sigmoid(gate)
    rotary_dim: int = 0               # RoPE on the first rotary_dim dims of a head (0: all of them)
    norm_shift: float = 0.0           # zero-centered RMSNorm: x̂ · (shift + w)
    lin_k_heads: int = 0              # DeltaNet query/key heads
    lin_v_heads: int = 0              # DeltaNet value heads (each with a [k_dim, v_dim] state)
    lin_k_dim: int = 0
    lin_v_dim: int = 0
    conv_kernel: int = 0              # causal depthwise conv over q, k and v
    qwen4: dict = field(default_factory=dict)   # qwen4_exp: gated residual, PLE and indexer (qwen4exp.py)
    vision: dict = field(default_factory=dict)  # qwen4_exp's vision tower (vision.safetensors; set by the converter)
    mrope_section: list[int] = field(default_factory=list)   # M-RoPE frequencies for (t, h, w) image positions
    expert_dtype: str = "fp16"        # how the expert files store matrices: "fp16", or a block format (expert_format.BLOCKS)
    swiglu_limit: float = 0.0         # experts' SwiGLU: gate clamped to <= limit, up to [-limit, limit] (0: none)
    dsv4: dict = field(default_factory=dict)    # deepseek_v4/v41: attention, hyper-connection, routing (and engram) settings (dsv4.py)
    # MLA attention fields (DeepSeek-V3/Kimi K2); all off for other models so their arch.json loads unchanged
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    # MoE routing fields (DeepSeek-V3/Kimi K2); all off for other models so their arch.json loads unchanged
    e_score_correction_bias: torch.Tensor | None = None
    routed_scaling_factor: float = 1.0
    n_group: int = 0
    topk_group: int = 0
    topk_method: str = "greedy"
    n_routed_experts: int = 0

    @property
    def linear_layers(self) -> list[int]:
        return [l for l, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def topk(self) -> int:
        """num_experts_per_tok for MLA models."""
        return self.top_k

    @property
    def hybrid(self) -> bool:
        """Some layers keep a recurrent state instead of a growing K/V cache."""
        return "linear_attention" in self.layer_types

    @property
    def attn_layers(self) -> list[int]:
        """The layers that keep keys and values."""
        lin = set(self.linear_layers)
        return [l for l in range(self.layers) if l not in lin]

    @property
    def adapter(self):
        """The family adapter bound when the converter built this Arch (runtime only, never an arch.json field)."""
        adapter = getattr(self, "_adapter", None)
        if adapter is not None:
            return adapter
        try:
            return _hfarch.get(self.model_type)
        except KeyError:
            return _hfarch.default()

    def tensor_names(self) -> dict:
        return self.adapter.tensor_names(self)

    def tensor_name(self, key: str, layer: int | None = None) -> str:
        return self.adapter.tensor_name(key, layer=layer)

    def router_spec(self):
        return self.adapter.router(self)

    def expert_spec(self):
        return self.adapter.expert(self)

    def token_node(self):
        return self.adapter.token_node(self)

    # Fields added for Ergo, the hybrid models and DeepSeek-V4. record() leaves them out at their defaults, so every
    # other model's arch.json and fingerprint stay byte for byte what older releases write and expect.
    LATE_FIELDS = ("sandwich", "routed_scale", "rope_style", "window", "global_every", "global_qk_scale",
                   "layer_types", "attn_gate", "rotary_dim", "norm_shift", "lin_k_heads", "lin_v_heads",
                   "lin_k_dim", "lin_v_dim", "conv_kernel", "qwen4", "vision", "mrope_section", "swiglu_limit",
                   "dsv4", "q_lora_rank", "kv_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim",
                   "routed_scaling_factor", "n_group", "topk_group", "topk_method", "n_routed_experts",
                   "expert_dtype")

    def record(self) -> dict:
        """The fields for arch.json and model fingerprints."""
        d = asdict(self)
        for k in self.LATE_FIELDS:
            f = self.__dataclass_fields__[k]
            if d[k] == (f.default_factory() if callable(f.default_factory) else f.default):
                del d[k]
        # e_score_correction_bias is runtime-only; omit it from JSON-safe records
        if "e_score_correction_bias" in d:
            del d["e_score_correction_bias"]
        return d

    @property
    def expert_ids(self) -> list[str]:
        return self.token_node().expert_ids(self)

    def is_global(self, l: int) -> bool:
        """Layer l attends to the whole context without rotary positions (Ergo's every 4th layer)."""
        return bool(self.global_every) and (l + 1) % self.global_every == 0

    @property
    def ergo_layout(self) -> bool:
        """Uses Ergo's sandwich norms, windows, global layers or router, which only the engine's pass
        implements (not shard_forward's sharded attention or router_balance; docs/ergo.md)."""
        return self.sandwich or bool(self.window) or bool(self.global_every) or self.router == "sigmoid_bias"

    def window_of(self, l: int) -> int:
        """How many positions, the newest included, layer l attends to (0: all of them)."""
        return 0 if self.is_global(l) else self.window


# -- load ---------------------------------------------------------------------------


def load_arch(out: str) -> Arch:
    with open(os.path.join(out, "arch.json")) as f:
        return Arch(**json.load(f))


def load(out: str) -> tuple[Arch, dict]:
    from . import weights
    dense = weights.read_dense(out)                     # safetensors: tensors and a JSON tree, no pickle
    arch = load_arch(out)

    def f32(x):
        if isinstance(x, torch.Tensor):
            return x.float()
        if isinstance(x, dict):
            return {k: f32(v) for k, v in x.items()}
        if isinstance(x, list):
            return [f32(v) for v in x]
        return x
    dense = f32(dense)
    if arch.qwen4.get("ple_layers"):
        from .qwen4exp import read_table
        dense["ngram_table"] = read_table(out)          # memory-mapped, in its stored dtype
    if arch.dsv4.get("engram"):
        from .dsv4 import read_engram
        dense["engram_table"] = read_engram(out)        # memory-mapped FP8 bytes and E8M0 scales
    return arch, dense


# -- forward ------------------------------------------------------------------------

_GQA = tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 5)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, enable_gqa: bool = False, **kw) -> torch.Tensor:
    """F.scaled_dot_product_attention. torch below 2.5 (Intel Macs run 2.2.2) has no enable_gqa, so
    there each KV head is repeated for its group of query heads, which is what enable_gqa computes."""
    if _GQA:
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa, **kw)
    if enable_gqa:
        rep = q.shape[-3] // k.shape[-3]
        k, v = k.repeat_interleave(rep, -3), v.repeat_interleave(rep, -3)
    return F.scaled_dot_product_attention(q, k, v, **kw)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    return x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps) * w


def swiglu(w: dict, x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """SiLU(x gateᵀ) * (x upᵀ), times downᵀ; with `limit` > 0 (arch.swiglu_limit, DeepSeek-V4) the gate
    clamped to <= limit and up to [-limit, limit] first."""
    g, u = x @ w["gate"].T, x @ w["up"].T
    if limit > 0:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return (F.silu(g) * u) @ w["down"].T


def ffn(w: dict, x: torch.Tensor, eps: float = 1e-6, limit: float = 0.0) -> torch.Tensor:
    """One FFN block, by the keys it holds: SwiGLU {gate, up, down} (clamped by `limit`, the model's
    swiglu_limit), or an ungated ReLU² block {up, down} (Ergo), with an output RMSNorm when it has
    "norm". An expert record carries that norm's epsilon as "eps"; a block of the dense state uses
    the model's (`eps`)."""
    if "gate" in w:
        return swiglu(w, x, limit)
    y = F.relu(x @ w["up"].T).square() @ w["down"].T
    if "norm" in w:
        y = rmsnorm(y, w["norm"], float(w["eps"]) if "eps" in w else eps)
    return y


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


# executor(layer, {key: rows}) -> {key: rows out}. A key is an expert index, or (expert, session)
# when one call carries several sessions' rows for the same expert (decode_batch): each such item is
# computed on its own, as that session's one-row call would be.
ExpertExecutor = Callable[[int, dict], Awaitable[dict]]


def expert_of(key) -> int:
    """The expert index of an executor work key (an int, or (expert, session))."""
    return key if isinstance(key, int) else key[0]


class KVCache:
    """Per-layer keys and values in buffers that double when full, so a decode step writes one
    row in place instead of copying the whole history (torch.cat) in every layer."""

    def __init__(self, layers: int):
        self.k: list[torch.Tensor | None] = [None] * layers
        self.v: list[torch.Tensor | None] = [None] * layers
        self.used = [0] * layers
        self.length = 0

    def append(self, l: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Add T new positions to layer l -> all of the layer's keys and values so far."""
        n, t = self.used[l], k.shape[0]
        buf = self.k[l]
        if buf is None or n + t > buf.shape[0]:
            cap = max(64, 2 * (n + t))
            nk, nv = k.new_empty((cap, *k.shape[1:])), v.new_empty((cap, *v.shape[1:]))
            if n:
                nk[:n], nv[:n] = self.k[l][:n], self.v[l][:n]
            self.k[l], self.v[l] = nk, nv
        self.k[l][n:n + t], self.v[l][n:n + t] = k, v
        self.used[l] = n + t
        return self.k[l][:n + t], self.v[l][:n + t]

    def truncate(self, n: int) -> None:
        """Forget every position from n on (speculative tokens the model did not accept). The
        buffers keep their size; the next append overwrites the dropped rows."""
        n = max(0, int(n))
        self.used = [min(u, n) for u in self.used]
        self.length = min(self.length, n)


class HybridCache(KVCache):
    """A hybrid model's session state in Python (a prefix-cache snapshot, the engine session's
    copy): keys and values for its full-attention layers (as KVCache), and for each DeltaNet layer
    the last conv_kernel - 1 conv inputs and the recurrent state. Those two hold the whole history
    at a fixed size, so the state can't be cut back to an earlier position."""

    def __init__(self, layers: int, linear: list[int]):
        super().__init__(layers)
        self.linear = frozenset(linear)
        self.conv: list[torch.Tensor | None] = [None] * layers
        self.state: list[torch.Tensor | None] = [None] * layers

    def truncate(self, n: int) -> None:
        if max(0, int(n)) < self.length:
            raise ValueError(f"a recurrent state can't go back from position {self.length} to {n}")

    def state_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.conv + self.state if t is not None)


def new_cache(arch: Arch) -> KVCache:
    """An empty session cache for `arch`."""
    return HybridCache(arch.layers, arch.linear_layers) if arch.hybrid else KVCache(arch.layers)


NORMS = ("n1", "n2", "q_norm", "k_norm")


def shift_norms(dense: dict, shift: float) -> dict:
    """A copy of `dense` whose RMSNorm weights are shift + w (a zero-centered norm, x̂ · (1 + w),
    as a plain one). The other tensors are shared, not copied; DeltaNet's own norm is left as is.
    A dense dict shifted already (a forward's own .d, handed to another forward) is returned as is."""
    if dense.get("norm_shifted"):
        return dense
    layers = [{**p, **{k: shift + p[k].float() for k in NORMS if p.get(k) is not None}} for p in dense["layers"]]
    return {**dense, "norm": shift + dense["norm"].float(), "layers": layers, "norm_shifted": shift}


def local_executor(experts: dict[str, dict], limit: float = 0.0) -> ExpertExecutor:
    """An executor computing `experts` in this process, their SwiGLU clamped by `limit` (the model's
    arch.swiglu_limit)."""
    async def run(layer: int, work: dict) -> dict:
        return {e: ffn(experts[f"L{layer}.E{expert_of(e)}"], x, limit=limit) for e, x in work.items()}
    return run


class Groups:
    """A prompt pass's routed rows grouped by expert (group_rows)."""

    __slots__ = ("experts", "rows", "order", "tok")

    def __init__(self, experts: list[int], rows: dict[int, torch.Tensor], order: torch.Tensor, tok: torch.Tensor):
        self.experts, self.rows, self.order, self.tok = experts, rows, order, tok

    def combine(self, outs: dict, gates: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        """sum over each row's experts of gate x output, as [T, hidden]."""
        Y = torch.cat([outs[e] for e in self.experts])
        gw = gates.reshape(-1)[self.order].unsqueeze(-1).to(Y.dtype)
        return torch.zeros(like.shape[0], Y.shape[1], dtype=Y.dtype).index_add_(0, self.tok, gw * Y)


def group_rows(idx: torch.Tensor, n_experts: int) -> Groups:
    """Rows of a [T, k] routing grouped by expert, without a Python loop over T x k.

    Experts come in the order a scan of (token, slot) first meets them and each expert's rows in
    token order, the order the per-row loop this replaces built: combine() then adds every row's
    expert outputs in that loop's order, so the sums are bit for bit the same."""
    T, k = idx.shape
    flat = idx.reshape(-1).long()
    n = flat.numel()
    if n == 0:
        return Groups([], {}, flat, flat)
    pos = torch.arange(n)
    first = torch.full((n_experts,), n, dtype=torch.long).scatter_reduce_(0, flat, pos, "amin")
    present = (first < n).nonzero().squeeze(1)
    eorder = present[first[present].argsort()]
    rank = torch.empty(n_experts, dtype=torch.long)
    rank[eorder] = torch.arange(eorder.numel())
    order = (rank[flat] * n + pos).argsort()
    tok = order // k
    experts = eorder.tolist()
    counts = torch.bincount(flat, minlength=n_experts)[eorder].tolist()
    return Groups(experts, dict(zip(experts, tok.split(counts))), order, tok)

