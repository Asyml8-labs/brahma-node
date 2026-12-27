# SPDX-License-Identifier: AGPL-3.0-only
"""Per-family architecture adapters for the mesh.

Today hfmoe.Arch is one dataclass with a few switches, and the family-specific behavior is
scattered through its branches (Ergo's sandwich norms, Qwen4's gated residual copies, the hybrid
DeltaNet state). This splits that behavior into a pluggable adapter with four responsibilities:

  * tensor-name mapping -- the mesh's canonical key -> the checkpoint's tensor path
  * router              -- how tokens are routed to experts
  * expert function     -- the block a routed expert runs
  * token-node forward  -- which dense keys compose the token node

The DefaultAdapter is today's generic behavior -- the plain attention + SwiGLU MoE that llama /
mistral / qwen / granite and qwen2_moe / qwen3_moe / olmoe / granitemoe all share; a specialized
family registers an adapter over it. An adapter reads a duck-typed arch (the fields hfmoe.Arch
already carries) and touches no tensors, so a default install stays light: this module pulls in no
heavy dependencies, and hfmoe.py is left unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Protocol, runtime_checkable

# The router kinds the generic selection understands. Ergo's "sigmoid_bias" and the Qwen4 routers
# are family-specific: a family that needs one registers its own adapter (see register / get).
GENERIC_ROUTERS = frozenset({"dense", "topk_softmax", "softmax_topk"})

# The generic family -> router-kind table, mirroring the converter's generic choices (brahma_convert.hfexport.arch_from_config).
# A dense family routes every token to every expert ("dense"); granitemoe softens after the
# top-k; the qwen/olmoe MoE families keep the top-k of the softmax.
GENERIC_ROUTER_BY_TYPE = {
    "llama": "dense", "mistral": "dense", "qwen2": "dense", "qwen3": "dense", "granite": "dense",
    "granitemoe": "topk_softmax",
    "qwen2_moe": "softmax_topk", "qwen3_moe": "softmax_topk", "olmoe": "softmax_topk",
}

# The generic mesh-key -> checkpoint-path mapping. A "{l}" placeholder is filled with the layer
# index; global keys carry no placeholder. This is exactly the layout the converter's export_model writes
# for the non-specialized families.
TENSOR_NAMES: dict[str, str] = {
    "embed": "model.embed_tokens.weight",
    "norm": "model.norm.weight",
    "lm_head": "model.lm_head.weight",
    "inv_freq": "model.rotary_emb.inv_freq",
    "rope_scale": "model.rotary_emb.attention_scaling",
    "n1": "model.layers.{l}.input_layernorm.weight",
    "n2": "model.layers.{l}.post_attention_layernorm.weight",
    "wq": "model.layers.{l}.self_attn.q_proj.weight",
    "wk": "model.layers.{l}.self_attn.k_proj.weight",
    "wv": "model.layers.{l}.self_attn.v_proj.weight",
    "wo": "model.layers.{l}.self_attn.o_proj.weight",
    "bq": "model.layers.{l}.self_attn.q_proj.bias",
    "bk": "model.layers.{l}.self_attn.k_proj.bias",
    "bv": "model.layers.{l}.self_attn.v_proj.bias",
    "bo": "model.layers.{l}.self_attn.o_proj.bias",
    "q_norm": "model.layers.{l}.self_attn.q_norm.weight",
    "k_norm": "model.layers.{l}.self_attn.k_norm.weight",
    "router": "model.layers.{l}.mlp.router.weight",
    "shared": "model.layers.{l}.mlp.shared_expert",
    "shared_gate": "model.layers.{l}.mlp.shared_expert_gate.weight",
    "mlp": "model.layers.{l}.mlp",
}


def _softmax(row: list[float]) -> list[float]:
    m = max(row) if row else 0.0
    es = [math.exp(v - m) for v in row]
    s = sum(es) or 1.0
    return [e / s for e in es]


def _renorm(gates: list[float]) -> list[float]:
    s = sum(gates) or 1.0
    return [g / s for g in gates]


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _matmul(v: list[float], w: list[list[float]]) -> list[float]:
    """w @ v: out[i] = sum_j v[j] * w[i][j], over lists (the tensor math, reference form)."""
    return [sum(v[j] * w[i][j] for j in range(len(v))) for i in range(len(w))]


@dataclass(frozen=True)
class RouterSpec:
    """The generic router: which of the experts each token goes to, and with what gate.

    kind is one of the GENERIC_ROUTERS (a specialized router needs its own adapter). select() is
    the reference routing the token node runs -- the engine does the same on its tokens; this
    pure-Python form is what a family's adapter and its tests share.
    """
    kind: str
    top_k: int
    norm_topk: bool          # renormalize the k gates after the top-k (qwen3 / hybrid)
    shared: bool             # a shared expert gated in parallel with the routed ones
    experts: int

    def select(self, logits: list[list[float]]) -> list[list[tuple[int, float]]]:
        out: list[list[tuple[int, float]]] = []
        for row in logits:
            n = len(row)
            if self.kind == "dense":
                out.append([(e, 1.0) for e in range(n)])
                continue
            if self.kind not in GENERIC_ROUTERS:
                raise NotImplementedError(
                    f"the generic router handles {sorted(GENERIC_ROUTERS)}; "
                    f"router kind {self.kind!r} needs its own adapter")
            if self.kind == "softmax_topk":
                scores = _softmax(row)
                order = sorted(range(n), key=lambda e: scores[e], reverse=True)
                top = order[: self.top_k]
                gates = [scores[e] for e in top]
            else:  # "topk_softmax" -- the Granite order: keep the top-k first, then soften over k
                order = sorted(range(n), key=lambda e: row[e], reverse=True)
                top = order[: self.top_k]
                gates = _softmax([row[e] for e in top])
            if self.norm_topk:
                gates = _renorm(gates)
            out.append([(e, gates[i]) for i, e in enumerate(top)])
        return out


@dataclass(frozen=True)
class ExpertSpec:
    """The generic expert block: a SwiGLU (gate / up / down), no per-expert output norm.

    A specialized family (e.g. Ergo's ungated ReLU-squared experts, each with its own output
    RMSNorm) is a different ExpertSpec; the generic one runs only "swiglu".
    """
    fn: str          # "swiglu"
    norm: bool       # a per-expert output RMSNorm after the block (the generic expert: False)

    def apply(self, w: Mapping[str, list], x: list[float]) -> list[float]:
        """One expert forward, the generic SwiGLU: silu(x @ gate.T) * (x @ up.T), then @ down.T,
        over lists. The engine does it on tensors; this is the reference a family's adapter and its
        tests share. A non-swiglu expert needs its own adapter."""
        if self.fn != "swiglu":
            raise NotImplementedError(
                f"the generic expert only runs swiglu; a {self.fn!r} expert needs its own adapter")
        g = [_silu(v) for v in _matmul(x, w["gate"])]
        u = _matmul(x, w["up"])
        h = [g[i] * u[i] for i in range(len(g))]
        return _matmul(h, w["down"])


@dataclass(frozen=True)
class NodeSpec:
    """The token-node forward: which dense keys compose the token node, and which expert nodes it
    dispatches to. The math is engine-side (rustforward); this is the family's composition of it."""
    global_keys: tuple[str, ...] = ()      # model level: embed / norm / lm_head / rope / layers
    layer: tuple[str, ...] = ()            # every full-attention layer carries these
    moe: tuple[str, ...] = ()              # added on a MoE layer (the routing key; shared when set)
    dense: tuple[str, ...] = ()            # on a non-MoE layer, in place of the routing key

    def layer_keys(self, arch, l: int) -> list[str]:
        moe = getattr(arch, "router", "") == "dense" or l in set(getattr(arch, "moe_layers", ()))
        keys = list(self.layer)
        if moe:
            keys += list(self.moe)
            if getattr(arch, "shared", False):
                keys += ["shared", "shared_gate"]
        else:
            keys += list(self.dense)
        return keys

    def expert_ids(self, arch) -> list[str]:
        """The expert nodes L<layer>.E<idx> the token node schedules. A dense router slices every
        layer into experts; otherwise only the model's moe_layers do."""
        n = int(getattr(arch, "experts", 0))
        layers = getattr(arch, "moe_layers", None)
        if getattr(arch, "router", "") == "dense" and not layers:
            layers = range(int(getattr(arch, "layers", 0)))
        return [f"L{l}.E{e}" for l in (layers or []) for e in range(n)]


@runtime_checkable
class FamilyAdapter(Protocol):
    """A per-family adapter over the four behaviors hfmoe.Arch currently hard-codes. An arch is
    duck-typed: the adapter reads its fields (model_type, layers, experts, top_k, moe_layers,
    router, norm_topk, shared, head_dim) with getattr, so it runs against hfmoe.Arch or a stand-in."""
    name: str

    def tensor_names(self, arch) -> Mapping[str, str]: ...
    def router(self, arch) -> RouterSpec: ...
    def expert(self, arch) -> ExpertSpec: ...
    def token_node(self, arch) -> NodeSpec: ...


class DefaultAdapter:
    """Today's generic behavior: plain attention + SwiGLU MoE. The fallback every unregistered
    family resolves to; a specialized family subclasses or composes over it."""
    name = "generic"

    def __init__(self, name: str = "generic") -> None:
        self.name = name

    def tensor_names(self, arch) -> Mapping[str, str]:
        return dict(TENSOR_NAMES)

    def tensor_name(self, key: str, layer: int = 0) -> str:
        """Resolve one key to its path, filling the "{l}" placeholder for layer-level keys."""
        t = TENSOR_NAMES[key]
        return t.format(l=layer) if "{l}" in t else t

    def router(self, arch) -> RouterSpec:
        """The generic router kind: an arch's explicit generic router is honored, else the family's
        generic choice is derived from its model_type (the converter's arch_from_config rules)."""
        kind = getattr(arch, "router", None)
        if kind not in GENERIC_ROUTERS:
            kind = GENERIC_ROUTER_BY_TYPE.get(getattr(arch, "model_type", ""), "softmax_topk")
        return RouterSpec(
            kind=kind,
            top_k=int(getattr(arch, "top_k", 0)),
            norm_topk=bool(getattr(arch, "norm_topk", False)),
            shared=bool(getattr(arch, "shared", False)),
            experts=int(getattr(arch, "experts", 0)),
        )

    def expert(self, arch) -> ExpertSpec:
        return ExpertSpec(fn="swiglu", norm=False)

    def token_node(self, arch) -> NodeSpec:
        return NodeSpec(
            global_keys=("embed", "norm", "lm_head", "inv_freq", "rope_scale", "layers"),
            layer=("n1", "n2", "wq", "wk", "wv", "wo"),
            moe=("router",),
            dense=("mlp",),
        )


# --- registry -----------------------------------------------------------------

_REGISTRY: dict[str, FamilyAdapter] = {}


def register(name: str, adapter: FamilyAdapter, overwrite: bool = True) -> FamilyAdapter:
    """Register a family adapter under name (the model_type, or "generic"/"default"). Returns the
    stored adapter; with overwrite=False a re-register is a no-op and returns the existing one."""
    if not overwrite and name in _REGISTRY:
        return _REGISTRY[name]
    _REGISTRY[name] = adapter
    return adapter


def get(name: str) -> FamilyAdapter:
    """Look up a registered adapter by name; raise KeyError if none is registered."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"no family adapter registered as {name!r}; registered: {families()}") from None


def families() -> list[str]:
    """The names of every registered adapter, sorted."""
    return sorted(_REGISTRY)


def default() -> FamilyAdapter:
    """The DefaultAdapter -- the generic family every unregistered model_type falls back to."""
    return get("generic")


def get_adapter(model_type: str) -> FamilyAdapter:
    """Resolve a model_type to its adapter, or the default if no family registered one."""
    if model_type in _REGISTRY:
        return _REGISTRY[model_type]
    return default()


# The generic adapter is the fallback every unregistered family resolves to, registered under its
# own name and a "default" alias so get("generic") and get("default") both return it.
_default = DefaultAdapter(name="generic")
register("generic", _default)
register("default", _default)


__all__ = [
    "FamilyAdapter", "DefaultAdapter", "RouterSpec", "ExpertSpec", "NodeSpec",
    "GENERIC_ROUTERS", "GENERIC_ROUTER_BY_TYPE", "TENSOR_NAMES",
    "register", "get", "families", "default", "get_adapter",
]
