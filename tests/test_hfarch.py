# SPDX-License-Identifier: AGPL-3.0-only
"""brahma.hfarch: the per-family architecture adapter.

The package splits hfmoe.Arch's family switches into a pluggable FamilyAdapter -- a tensor-name
mapping, a router, an expert function and a token-node forward -- with a DefaultAdapter for
today's generic attention + SwiGLU MoE (llama / mistral / qwen / granite and qwen2_moe / qwen3_moe
/ olmoe / granitemoe). It reads a duck-typed arch and touches no tensors, so the tests here run
without torch or transformers -- the "keep the default install light" part of the task.
"""
import math
import subprocess
import sys
from types import SimpleNamespace

import pytest

from brahma import hfarch
from brahma.hfarch import (
    DefaultAdapter,
    ExpertSpec,
    FamilyAdapter,
    NodeSpec,
    RouterSpec,
    default,
    families,
    get,
    get_adapter,
    register,
)


@pytest.fixture(autouse=True)
def _isolate_registry():
    """Each test starts from the same registry; a register() in one test can't leak into the next."""
    saved = dict(hfarch._REGISTRY)
    try:
        yield
    finally:
        hfarch._REGISTRY.clear()
        hfarch._REGISTRY.update(saved)


def _arch(**kw):
    """A duck-typed stand-in for hfmoe.Arch: just the fields the default adapter reads."""
    d = dict(model_type="qwen3_moe", layers=3, experts=4, top_k=2,
             moe_layers=[0, 2], router=None, norm_topk=True, shared=False, head_dim=16)
    d.update(kw)
    return SimpleNamespace(**d)


# -- protocol -------------------------------------------------------------------

def test_default_adapter_satisfies_the_protocol():
    a = default()
    assert isinstance(a, FamilyAdapter)
    assert a.name == "generic"
    # the four behaviors are present and callable
    for behavior in ("tensor_names", "router", "expert", "token_node"):
        assert callable(getattr(a, behavior))


# -- registry -------------------------------------------------------------------

def test_register_and_get_roundtrip():
    a = DefaultAdapter(name="qwen3_moe")
    assert register("qwen3_moe", a) is a
    assert get("qwen3_moe") is a


def test_default_is_registered_and_get_missing_raises():
    assert get("generic") is default()
    assert get("default") is default()          # the default's own alias
    assert "generic" in families()
    with pytest.raises(KeyError):
        get("not-registered")


def test_register_overwrites_by_default():
    a1, a2 = DefaultAdapter(name="generic"), DefaultAdapter(name="other")
    register("generic", a1)
    register("generic", a2)
    assert get("generic") is a2
    register("generic", a1, overwrite=False)
    assert get("generic") is a2                 # a second register with overwrite=False is a no-op


def test_get_adapter_falls_back_to_the_default():
    assert get_adapter("granitemoe") is default()          # no family registered -> the default
    register("qwen3_moe", DefaultAdapter(name="qwen3_moe"))
    assert get_adapter("qwen3_moe") is get("qwen3_moe")    # a registered family wins


# -- the default adapter's four behaviors ---------------------------------------

def test_tensor_name_mapping_is_the_generic_layout():
    names = default().tensor_names(_arch())
    assert names["embed"] == "model.embed_tokens.weight"
    assert names["norm"] == "model.norm.weight"
    assert names["lm_head"] == "model.lm_head.weight"
    assert names["n1"] == "model.layers.{l}.input_layernorm.weight"
    assert names["wq"] == "model.layers.{l}.self_attn.q_proj.weight"
    assert names["wo"] == "model.layers.{l}.self_attn.o_proj.weight"
    assert names["router"] == "model.layers.{l}.mlp.router.weight"
    assert names["shared_gate"] == "model.layers.{l}.mlp.shared_expert_gate.weight"
    # a layer-level key resolves its {l} placeholder
    assert default().tensor_name("wq", layer=2) == "model.layers.2.self_attn.q_proj.weight"


def test_router_kind_is_derived_from_the_family():
    assert default().router(_arch(model_type="granitemoe")).kind == "topk_softmax"
    assert default().router(_arch(model_type="qwen3_moe")).kind == "softmax_topk"
    assert default().router(_arch(model_type="llama", router="dense")).kind == "dense"
    # an explicit generic router on the arch is honored
    assert default().router(_arch(model_type="", router="topk_softmax")).kind == "topk_softmax"


def test_router_spec_selects_the_generic_way():
    # dense: every token to every expert, gate 1
    r = RouterSpec("dense", top_k=0, norm_topk=False, shared=False, experts=4)
    assert r.select([[1.0, 1.0, 1.0, 1.0]]) == [[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]]
    # softmax_topk, k=2: the two largest logits win, in descending gate order
    r = RouterSpec("softmax_topk", top_k=2, norm_topk=False, shared=False, experts=4)
    picked = r.select([[1.0, 0.0, -10.0, 0.5]])[0]
    assert [e for e, _ in picked] == [0, 3]
    assert picked[0][1] > picked[1][1]
    # norm_topk renormalizes the chosen gates to sum to 1
    r = RouterSpec("softmax_topk", top_k=2, norm_topk=True, shared=False, experts=4)
    gates = [g for _, g in r.select([[1.0, 0.0, -10.0, 0.5]])[0]]
    assert math.isclose(sum(gates), 1.0, rel_tol=1e-9)
    # the default adapter's router is one of the generic kinds, not a specialized one
    with pytest.raises(NotImplementedError):
        RouterSpec("sigmoid_bias", 2, False, False, 4).select([[1.0, 0.0]])


def test_expert_is_the_generic_swiglu_block():
    spec = default().expert(_arch())
    assert spec == ExpertSpec(fn="swiglu", norm=False)
    # silu(x @ gate.T) * (x @ up.T), then @ down.T, over lists; identity block -> silu of x
    w = {"gate": [[1, 0], [0, 1]], "up": [[1, 0], [0, 1]], "down": [[1, 0], [0, 1]]}
    e = math.exp(1.0)
    out = spec.apply(w, [1.0, -1.0])
    assert out[0] == pytest.approx(e / (1 + e))
    assert out[1] == pytest.approx(1 / (1 + e))


def test_token_node_composes_the_generic_dense_state():
    spec = default().token_node(_arch())
    assert isinstance(spec, NodeSpec)
    for key in ("embed", "norm", "lm_head", "layers"):
        assert key in spec.global_keys
    for key in ("n1", "n2", "wq", "wk", "wv", "wo"):
        assert key in spec.layer
    assert "router" in spec.moe and "mlp" in spec.dense
    # a MoE layer carries the router; a dense layer carries the mlp instead
    a = _arch(moe_layers=[0, 2], router="softmax_topk")
    assert "router" in spec.layer_keys(a, 0) and "mlp" not in spec.layer_keys(a, 0)
    assert "mlp" in spec.layer_keys(a, 1) and "router" not in spec.layer_keys(a, 1)
    # a dense-router family slices every layer into experts
    assert "router" in spec.layer_keys(_arch(model_type="llama", router="dense", moe_layers=[]), 0)
    assert spec.expert_ids(a) == [f"L{l}.E{e}" for l in (0, 2) for e in range(4)]


# -- the package stays light ----------------------------------------------------

def test_hfarch_imports_without_torch():
    """The default install is light: importing the package must not pull in torch."""
    code = "import sys; import brahma.hfarch; assert 'torch' not in sys.modules, 'hfarch pulled in torch'"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    assert r.returncode == 0, r.stderr
