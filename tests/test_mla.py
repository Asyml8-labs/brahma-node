# SPDX-License-Identifier: AGPL-3.0-only
"""MLA config parsing for DeepSeek-V3/Kimi K2 models."""
import os
import tempfile
import pytest
import torch
from types import SimpleNamespace

from brahma.hfmoe import Arch
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert.hfexport import _deepseek_moe_records, write_experts
from brahma_convert import hfexport  # noqa: E402


def _kimi_style_config():
    """A Kimi K2-style config with MLA attention and MoE routing fields."""
    return SimpleNamespace(
        model_type="kimi_k2",
        hidden_size=4096,
        num_hidden_layers=27,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        rms_norm_eps=1e-6,
        # MLA attention fields
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        # MoE routing fields
        n_routed_experts=64,
        num_experts_per_tok=6,
        e_score_correction_bias=[0.1] * 64,
        routed_scaling_factor=8.0,
        n_group=4,
        topk_group=2,
        topk_method="grouped",
        intermediate_size=14336,
        num_local_experts=64,
        moe_intermediate_size=14336,
    )


def test_kimi_config_fields_on_arch():
    """arch_from_config on a Kimi-style config exposes every MLA and MoE routing field."""
    cfg = _kimi_style_config()
    arch = hfexport.arch_from_config(cfg)

    # MLA attention fields
    assert arch.q_lora_rank == 1536
    assert arch.kv_lora_rank == 512
    assert arch.qk_rope_head_dim == 64
    assert arch.qk_nope_head_dim == 128
    assert arch.v_head_dim == 128
    # Derived head_dim
    assert arch.head_dim == arch.qk_nope_head_dim + arch.qk_rope_head_dim == 192

    # MoE routing fields
    assert arch.n_routed_experts == 64
    assert arch.top_k == 6
    assert arch.experts == 64
    assert arch.e_score_correction_bias is not None
    assert torch.allclose(arch.e_score_correction_bias, torch.tensor([0.1] * 64))
    assert arch.routed_scaling_factor == 8.0
    assert arch.n_group == 4
    assert arch.topk_group == 2
    assert arch.topk_method == "grouped"


def test_mla_record_is_json_safe():
    """Arch.record() omits e_score_correction_bias so it can be JSON-serialized."""
    cfg = _kimi_style_config()
    arch = hfexport.arch_from_config(cfg)
    rec = arch.record()
    assert "e_score_correction_bias" not in rec
    import json
    json.dumps(rec)  # no TypeError


def test_mla_e_score_correction_bias_shape_validation():
    """Wrong-length e_score_correction_bias raises ValueError."""
    cfg = _kimi_style_config()
    cfg.e_score_correction_bias = [0.1] * 32  # wrong length
    with pytest.raises(ValueError, match="e_score_correction_bias length"):
        hfexport.arch_from_config(cfg)


def test_mla_routed_scaling_factor_zero_is_kept_and_missing_defaults_to_one():
    """An explicit routed_scaling_factor of 0.0 stays 0.0; only a missing one becomes 1.0."""
    cfg = _kimi_style_config()
    cfg.routed_scaling_factor = 0.0
    assert hfexport.arch_from_config(cfg).routed_scaling_factor == 0.0
    del cfg.routed_scaling_factor
    assert hfexport.arch_from_config(cfg).routed_scaling_factor == 1.0


def _tiny_deepseek_moe_layer():
    """A tiny mock DeepSeek MoE layer for testing."""
    H, I, E = 256, 512, 8
    gate = torch.randn(E, H, I)
    up = torch.randn(E, H, I)
    down = torch.randn(E, I, H)
    router_weight = torch.randn(E, H)
    router_bias = torch.randn(E)

    class MockExperts:
        def __init__(self):
            # Store as [E, H, 2I] which is the expected fused layout
            self.gate_up_proj = torch.cat([gate, up], dim=2)
            self.down_proj = down

        def __iter__(self):
            for e in range(E):
                yield SimpleNamespace(
                    gate_proj=SimpleNamespace(weight=gate[e]),
                    up_proj=SimpleNamespace(weight=up[e]),
                    down_proj=SimpleNamespace(weight=down[e])
                )

    class MockMoe:
        def __init__(self):
            self.experts = MockExperts()
            self.router = SimpleNamespace(
                weight=router_weight,
                e_score_correction_bias=router_bias
            )
            self.shared_expert = SimpleNamespace(
                gate_proj=SimpleNamespace(weight=torch.randn(H, I)),
                up_proj=SimpleNamespace(weight=torch.randn(H, I)),
                down_proj=SimpleNamespace(weight=torch.randn(I, H))
            )
            self.shared_expert_gate = SimpleNamespace(
                weight=torch.randn(1, H)
            )

    return MockMoe()


def test_deepseek_moe_expert_split_writes_routed_and_shared_files():
    """_deepseek_moe_records splits routed and shared experts correctly."""
    moe = _tiny_deepseek_moe_layer()
    arch = Arch(
        model_type="deepseek_v3",
        hidden=256,
        layers=1,
        heads=8,
        kv_heads=2,
        head_dim=32,
        vocab=1024,
        experts=8,
        top_k=2,
        ffn=512,
        rms_eps=1e-6,
        router="dense",
        moe_layers=[0],
        n_routed_experts=8,
    )

    dense_routing, experts = _deepseek_moe_records(0, moe, arch)

    # Routed experts L0.E0..L0.E7
    assert set(experts.keys()) == {f"L0.E{e}" for e in range(8)} | {"L0.shared"}

    # Expert shapes
    for e in range(8):
        rec = experts[f"L0.E{e}"]
        assert "gate" in rec and "up" in rec and "down" in rec
        assert rec["gate"].shape == (512, 256)
        assert rec["up"].shape == (512, 256)
        assert rec["down"].shape == (256, 512)

    # Shared expert
    shared = experts["L0.shared"]
    assert "gate" in shared and "up" in shared and "down" in shared
    assert shared["gate"].shape == (512, 256)
    assert shared["up"].shape == (512, 256)
    assert shared["down"].shape == (256, 512)

    # Router bias preserved
    assert "router_bias" in dense_routing
    assert dense_routing["router_bias"].shape == (8,)

    # Write files and verify count
    with tempfile.TemporaryDirectory() as tmpdir:
        write_experts(tmpdir, experts)
        files = [f for f in os.listdir(tmpdir) if f.endswith(".safetensors")]
        assert len(files) == 9
        assert "L0.E0.safetensors" in files
        assert "L0.E7.safetensors" in files
        assert "L0.shared.safetensors" in files