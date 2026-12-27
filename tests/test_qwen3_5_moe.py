# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen3.5 / Qwen3.6 MoE (`qwen3_5_moe`): hybrid layers, Gated DeltaNet linear attention with a
recurrent state per head and gated full attention, checked against transformers' reference on a
tiny random-weight model. No download, no AWS."""
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen3_5MoeTextConfig"):
    pytest.skip("this transformers has no qwen3_5_moe", allow_module_level=True)

from brahma.hfmoe import HybridCache, load, local_executor
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert import hfexport  # noqa: E402
from brahma_convert.hfexport import export_model  # noqa: E402
from brahma.rustforward import RustForward

TOL = dict(atol=2e-6, rtol=1e-5)          # FP32 both sides: rounding only
TYPES = ["linear_attention", "linear_attention", "full_attention",
         "linear_attention", "linear_attention", "full_attention"]


def text_config(**over):
    # Shapes chosen so mistakes show: key and value head dims differ, two value heads per key head
    # (as in the real 16/32), RoPE on a quarter of each head (partial_rotary_factor 0.25).
    kw = dict(vocab_size=97, hidden_size=64, num_hidden_layers=6, layer_types=TYPES, num_attention_heads=4,
              num_key_value_heads=2, head_dim=16, linear_conv_kernel_dim=4, linear_key_head_dim=8,
              linear_value_head_dim=12, linear_num_key_heads=2, linear_num_value_heads=4,
              moe_intermediate_size=24, shared_expert_intermediate_size=40, num_experts=6,
              num_experts_per_tok=2, rms_norm_eps=1e-6, max_position_embeddings=256)
    kw.update(over)
    return kw


def _perturb(model):
    with torch.no_grad():                 # norms start at 0 (zero-centered) or 1; make them matter
        for n, p in model.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * 0.2)
    return model


def tiny_hybrid(seed=0):
    cfg = transformers.Qwen3_5MoeTextConfig(**text_config())
    torch.manual_seed(seed)
    return _perturb(transformers.AutoModelForCausalLM.from_config(cfg).eval()), cfg


def _mesh(model, cfg, precision="fp32"):
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    return RustForward(arch, dense, precision), local_executor(experts)


def _ref_steps(model, prompt, steps):
    """transformers: the prompt in one pass, then one token at a time with its cache -> logits
    after the prompt and after each step."""
    with torch.no_grad():
        out = model(torch.tensor([prompt]), use_cache=True)
        pkv, rows = out.past_key_values, [out.logits[0, -1]]
        for t in steps:
            out = model(torch.tensor([[t]]), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            rows.append(out.logits[0, -1])
    return rows


PROMPT = [3, 17, 42, 8, 91, 5, 60, 12]
STEPS = [33, 70, 2, 18, 44]
LONG = [(7 * i + 3) % 97 for i in range(150)]       # over two DeltaNet chunks of 64


def test_arch_reads_the_hybrid_layout():
    _, cfg = tiny_hybrid()
    a = hfexport.arch_from_config(cfg)
    assert a.hybrid and a.linear_layers == [0, 1, 3, 4] and a.attn_layers == [2, 5]
    assert a.moe_layers == list(range(6)) and a.shared and a.norm_topk and a.attn_gate
    assert a.rotary_dim == 4 and a.norm_shift == 1.0 and a.expert_ids[0] == "L0.E0"
    # the default pattern is three DeltaNet layers, then one attention layer (Qwen3.6-35B-A3B: 40 layers)
    default = transformers.Qwen3_5MoeTextConfig(**text_config(num_hidden_layers=8, layer_types=None))
    assert hfexport.arch_from_config(default).attn_layers == [3, 7]


@pytest.mark.parametrize("prompt", [PROMPT, LONG], ids=["short", "two-chunks"])
async def test_prompt_and_decode_match_transformers(prompt):
    model, cfg = tiny_hybrid()
    ref = _ref_steps(model, prompt, STEPS)
    fwd, ex = _mesh(model, cfg)
    rc = fwd.new_cache()
    with torch.no_grad():
        got = [await fwd.forward(prompt, rc, ex)]
        for t in STEPS:
            got.append(await fwd.forward([t], rc, ex))
    for i, (g, r) in enumerate(zip(got, ref)):
        assert torch.allclose(g, r, **TOL), f"position {i}: {(g - r).abs().max()}"
    # state, not a growing cache: DeltaNet layers hold no K/V
    cache = rc.to_python()
    assert isinstance(cache, HybridCache)
    assert all(cache.k[l] is None for l in fwd.a.linear_layers)
    assert cache.used[2] == len(prompt) + len(STEPS) and cache.length == len(prompt) + len(STEPS)
    assert tuple(cache.state[0].shape) == (4, 8, 12) and tuple(cache.conv[0].shape) == (2 * 16 + 48, 3)


async def test_prompt_in_chunks_and_staggered_match_one_pass():
    model, cfg = tiny_hybrid()
    ref = _ref_steps(model, LONG, [])[0]
    fwd, ex = _mesh(model, cfg)
    with torch.no_grad():
        c = fwd.new_cache()
        await fwd.forward(LONG[:70], c, ex)                  # a prefix-cache seed or an earlier chunk
        two = await fwd.forward(LONG[70:], c, ex)
        stag = await fwd.forward_staggered(LONG, fwd.new_cache(), ex, 16)
    assert torch.allclose(two, ref, **TOL) and torch.allclose(stag, ref, **TOL)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "int8"])
async def test_decode_batch_is_each_session_alone(precision):
    """Two sessions (and five) stepping together: each row bit for bit its session's own decode step,
    and at FP32 transformers' numbers."""
    model, cfg = tiny_hybrid()
    fwd, ex = _mesh(model, cfg, precision)
    prompts = [PROMPT, LONG[:23], [44], LONG[50:120], [9, 1, 70, 33]]
    steps = [[(11 * b + 7 * i + 1) % 97 for i in range(4)] for b in range(len(prompts))]
    with torch.no_grad():
        solo = []
        for p, s in zip(prompts, steps):
            c = fwd.new_cache()
            await fwd.forward(p, c, ex)
            solo.append([await fwd.forward([t], c, ex) for t in s])
        for n in (2, 5):
            caches = [fwd.new_cache() for _ in prompts[:n]]
            for p, c in zip(prompts, caches):
                await fwd.forward(p, c, ex)
            batched = [await fwd.decode_batch([s[i] for s in steps[:n]], caches, ex) for i in range(4)]
            for b in range(n):
                for i in range(4):
                    assert torch.equal(batched[i][b], solo[b][i]), f"{n} sessions: session {b} step {i}"
    if precision == "fp32":
        for b in range(2):
            ref = _ref_steps(model, prompts[b], steps[b])[1:]
            for i in range(4):
                assert torch.allclose(solo[b][i], ref[i], **TOL), (b, i)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "int8"])
async def test_decode_rows_and_truncate_rewind_the_recurrent_state(precision):
    """A speculative check: T positions in one pass, each bit for bit its own decode step, and a
    rejected tail dropped by restoring the DeltaNet states kept after each position."""
    model, cfg = tiny_hybrid()
    fwd, ex = _mesh(model, cfg, precision)
    toks = [33, 70, 2, 18, 44, 9]
    with torch.no_grad():
        c = fwd.new_cache()
        await fwd.forward(PROMPT, c, ex)
        rows = [await fwd.forward([t], c, ex) for t in toks]
        c = fwd.new_cache()
        await fwd.forward(PROMPT, c, ex)
        got = await fwd.decode_rows(toks[:4], c, ex)
        for t in range(4):
            assert torch.equal(got[t], rows[t]), t
        c.truncate(c.length - 2)                            # keep two of the four
        assert c.length == len(PROMPT) + 2 and c.used[2] == len(PROMPT) + 2
        for t in range(2, 6):
            assert torch.equal(await fwd.forward([toks[t]], c, ex), rows[t]), f"after rewind, step {t}"
        with pytest.raises(ValueError):                     # no marks: a recurrent state can't go back
            c.truncate(c.length - 1)


async def test_multimodal_checkpoint_config_uses_its_text_model():
    """Qwen/Qwen3.6-35B-A3B's config.json is `qwen3_5_moe` with a text_config, and its weights sit
    under model.language_model (a vision tower beside it)."""
    tc = text_config()
    cfg = transformers.Qwen3_5MoeConfig(text_config=tc, vision_config=dict(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=64))
    torch.manual_seed(3)
    model = _perturb(transformers.Qwen3_5MoeForConditionalGeneration(cfg).eval())
    arch = hfexport.arch_from_config(cfg)
    assert arch.model_type == "qwen3_5_moe" and arch.linear_layers == [0, 1, 3, 4]
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([PROMPT])).logits[0, -1]
    dense, experts = export_model(model, arch)
    fwd = RustForward(arch, dense)
    with torch.no_grad():
        got = await fwd.forward(PROMPT, fwd.new_cache(), local_executor(experts))
    assert torch.allclose(got, ref, **TOL), (got - ref).abs().max()


def _prefix_keys(src_dir):
    """Rewrite a saved text model as the hub checkpoint lays it out: model.language_model.*, plus
    vision and MTP tensors the converter must skip."""
    from safetensors.torch import load_file, save_file
    for f in [f for f in os.listdir(src_dir) if f.endswith(".safetensors")]:
        path = os.path.join(src_dir, f)
        t = load_file(path)
        out = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v for k, v in t.items()}
        out["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(3, 3)
        out["mtp.fc.weight"] = torch.zeros(2, 2)
        save_file(out, path, metadata={"format": "pt"})


async def test_streaming_export_of_the_hub_layout(tmp_path):
    from brahma import weights
    from brahma_convert import convert
    from brahma_convert.stream_export import stream_export
    model, cfg = tiny_hybrid()
    model.save_pretrained(tmp_path / "src")
    _prefix_keys(str(tmp_path / "src"))
    info = convert.inspect(str(tmp_path / "src"), nodes=3)
    assert info["supported"] and info["family"] == "moe" and info["hybrid"]
    assert info["arch"]["linear_layers"] == 4 and info["plan"]["expert_nodes"] == 36
    arch = hfexport.arch_from_config(cfg)
    r = stream_export(str(tmp_path / "src"), cfg, arch, str(tmp_path / "out"), log=lambda m: None)
    assert r["skipped"] == 2 and r["ignored"] == []
    a2, dense = load(str(tmp_path / "out"))
    assert a2 == arch and dense["layers"][0]["A_log"].dtype == torch.float32
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(tmp_path / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    with torch.no_grad():
        ref = model(torch.tensor([PROMPT])).logits[0, -1]
        ours = await (_f := RustForward(a2, dense)).forward(PROMPT, _f.new_cache(), local_executor(experts))
    # FP16 files vs the FP32 reference: rounding-level differences only.
    assert (ours - ref).abs().max() < 0.05 and int(ours.argmax()) == int(ref.argmax())


@pytest.mark.parametrize("precision", ["bf16", "int8"])
async def test_low_precision_dense_stays_close(precision):
    model, cfg = tiny_hybrid()
    fwd32, ex = _mesh(model, cfg)
    fwd, _ = _mesh(model, cfg, precision)
    with torch.no_grad():
        ref = await fwd32.forward(PROMPT, fwd32.new_cache(), ex)
        c = fwd.new_cache()
        await fwd.forward(PROMPT[:5], c, ex)
        for t in PROMPT[5:]:
            low = await fwd.forward([t], c, ex)
    assert float((low - ref).norm() / ref.norm()) < 0.02


# -- the engine: sessions, prefix snapshots, the decode batcher and speculation on a hybrid model ---

def test_converter_without_the_transformers_class(tmp_path, monkeypatch):
    """Intel Macs run transformers 4.57, which has no qwen3_5_moe class: convert.config reads config.json
    as attributes instead, and the exporter computes plain RoPE itself. Both give what the class gives."""
    from brahma_convert import convert
    from brahma_convert.stream_export import JsonConfig, default_rope, rope
    model, cfg = tiny_hybrid()
    model.save_pretrained(tmp_path / "src")
    arch = hfexport.arch_from_config(cfg)
    real = rope(cfg, arch)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained",
                        classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(ValueError("no qwen3_5_moe here"))))
    j = convert.config(str(tmp_path / "src"))
    assert isinstance(j, JsonConfig) and j.model_type == cfg.model_type
    assert hfexport.arch_from_config(j) == arch
    inv, scale = rope(j, arch)
    assert torch.equal(inv, real[0]) and scale == real[1]
    assert torch.equal(default_rope(j, arch)[0], real[0])
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "config.json").write_text('{"model_type": "something_else"}')
    with pytest.raises(ValueError):
        convert.config(str(tmp_path / "other"))           # only the hybrid family has this fallback
