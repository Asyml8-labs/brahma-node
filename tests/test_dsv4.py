# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4 (deepseek_v4): the converter and the numeric reference must match transformers.

A tiny random-weight model from transformers' modeling code, laid out like V4-Flash (sliding, CSA and
HCA layers; hash then bias-corrected routing; hyper-connections), small enough that the window, both
compressors, the indexer's top-k and the SwiGLU clamp all act within 30 tokens. The converter is checked
by quantizing it into the Hub's FP8/FP4 layout and converting that. dsv4.Reference is the pass the Rust
engine must match (tests/test_dsv4_engine.py). No download, no AWS.
"""
import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "DeepseekV4Config"):
    pytest.skip("this transformers has no deepseek_v4", allow_module_level=True)

from brahma import dsv4, hfmoe
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert import fp8  # noqa: E402
from brahma.dsv4 import Reference
from brahma_convert.dsv4_export import export_model  # noqa: E402
from brahma.hfmoe import Arch  # noqa: E402
from brahma_convert import dsv4_export, hfexport  # noqa: E402

IDS = [3, 17, 42, 8, 91, 5, 60, 12, 33, 70, 2, 18, 44, 9, 81, 27, 64, 11, 50, 7, 39, 15, 88, 4, 23, 66, 31, 58]
KINDS = ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention",
         "compressed_sparse_attention", "heavily_compressed_attention"]
TOL = 1e-5     # transformers' own cached and uncached passes differ by up to 2e-6 on this model


def tiny_config(**kw):
    return transformers.DeepseekV4Config(**{**dict(
        vocab_size=97, hidden_size=64, moe_intermediate_size=32, num_hidden_layers=5, num_attention_heads=4,
        num_key_value_heads=1, head_dim=32, qk_rope_head_dim=16, q_lora_rank=32, num_experts_per_tok=2,
        n_routed_experts=8, n_shared_experts=1, routed_scaling_factor=1.5, sliding_window=8,
        layer_types=KINDS, compress_rates={"compressed_sparse_attention": 4, "heavily_compressed_attention": 8},
        num_hash_layers=2, o_groups=2, o_lora_rank=16, index_n_heads=8, index_head_dim=16, index_topk=3,
        hc_mult=4, hc_sinkhorn_iters=20, swiglu_limit=0.3, max_position_embeddings=128, rms_norm_eps=1e-6,
        rope_theta=10000.0, compress_rope_theta=160000.0, tie_word_embeddings=False,
        rope_scaling={"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32,
                      "beta_fast": 32, "beta_slow": 1}), **kw})


def tiny(seed: int = 0, **kw):
    """Random init leaves biases, sinks, hyper-connection bases and the hash table at zero and the
    experts too small to reach the clamp: perturb them so every part matters. 8 indexer heads: with
    2, the indexer's ReLU scores often tie at exactly 0 (test_indexer_ties_...)."""
    cfg = tiny_config(**kw)
    torch.manual_seed(seed)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n or n.endswith((".base", ".scale", "hc_base", "hc_scale", "sinks", "position_bias")):
                p.add_(torch.randn(p.shape, generator=g) * 0.3)
            if "experts" in n:
                p.mul_(8.0)
        for n, b in model.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.copy_(torch.randn(b.shape, generator=g) * 0.05)
            elif n.endswith("tid2eid"):
                b.copy_(torch.stack([torch.randperm(8, generator=g)[:2] for _ in range(cfg.vocab_size)]))
    return model, cfg


@pytest.fixture(scope="module")
def v4():
    model, cfg = tiny()
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    with torch.no_grad():
        ref = model(torch.tensor([IDS])).logits[0]              # every position, one uncached pass
    return model, cfg, arch, dense, experts, ref


def _decode(ref: Reference, ids, split):
    """A prompt of `split` tokens, then the rest one at a time -> the logits after each."""
    c = ref.new_cache()
    with torch.no_grad():
        out = [ref.forward(ids[:split], c)]
        out += [ref.forward([t], c) for t in ids[split:]]
    return out, c


# -- the architecture -------------------------------------------------------------------------

FLASH = {   # deepseek-ai/DeepSeek-V4-Flash config.json, revision 60d8d70 (read 2026-11-19)
    "architectures": ["DeepseekV4ForCausalLM"], "attention_bias": False, "attention_dropout": 0.0,
    "bos_token_id": 0, "eos_token_id": 1, "expert_dtype": "fp4", "hc_eps": 1e-06, "hc_mult": 4,
    "hc_sinkhorn_iters": 20, "head_dim": 512, "hidden_act": "silu", "hidden_size": 4096, "index_head_dim": 128,
    "index_n_heads": 64, "index_topk": 512, "initializer_range": 0.02, "max_position_embeddings": 1048576,
    "model_type": "deepseek_v4", "moe_intermediate_size": 2048, "n_routed_experts": 256, "n_shared_experts": 1,
    "norm_topk_prob": True, "num_attention_heads": 64, "num_experts_per_tok": 6, "num_hidden_layers": 43,
    "num_hash_layers": 3, "num_key_value_heads": 1, "num_nextn_predict_layers": 1, "o_groups": 8,
    "o_lora_rank": 1024, "q_lora_rank": 1024, "qk_rope_head_dim": 64,
    "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                            "scale_fmt": "ue8m0", "weight_block_size": [128, 128]},
    "rms_norm_eps": 1e-06, "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16,
                                            "original_max_position_embeddings": 65536, "type": "yarn"},
    "rope_theta": 10000, "routed_scaling_factor": 1.5, "scoring_func": "sqrtsoftplus", "sliding_window": 128,
    "swiglu_limit": 10.0, "tie_word_embeddings": False, "topk_method": "noaux_tc", "torch_dtype": "bfloat16",
    "use_cache": True, "vocab_size": 129280, "compress_rope_theta": 160000,
    "compress_ratios": [0, 0] + [4, 128] * 20 + [4, 0]}


def test_arch_reads_the_v4_flash_layout(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(FLASH))
    cfg = transformers.AutoConfig.from_pretrained(str(tmp_path))
    a = hfexport.arch_from_config(cfg, name="DeepSeek-V4-Flash")
    v = a.dsv4
    assert a.layers == 43 and a.experts == 256 and a.top_k == 6 and a.ffn == 2048
    assert v["kinds"][:4] == ["sliding", "sliding", "csa", "hca"] and v["kinds"][-1] == "csa"
    assert (v["kinds"].count("sliding"), v["kinds"].count("csa"), v["kinds"].count("hca")) == (2, 21, 20)
    assert v["hash_layers"] == [0, 1, 2] and a.swiglu_limit == 10.0 and a.routed_scale == 1.5
    assert len(a.expert_ids) == 11008 and v["rope_dim"] == 64 and v["window"] == 128
    # arch.json carries the V4 settings and the clamp, and reads back as the same Arch
    rec = json.loads(json.dumps(a.record()))
    assert rec["swiglu_limit"] == 10.0 and rec["dsv4"]["index_topk"] == 512 and Arch(**rec) == a
    assert dsv4_export.dense_params(a) == 7_306_849_879                                # 29.2 GB at FP32
    from brahma_convert import convert
    plan = convert.plan(a, 13, False)
    assert plan["expert_nodes"] == 11008 and plan["expert_calls_per_token"] == 258
    assert plan["token_node_dense_gb_fp32"] == round(7_306_849_879 * 4 / 2**30, 2)


def test_chat_template_renders_deepseeks_chat_mode():
    """The template the converter gives V4's tokenizer (the Hub's has none) renders a conversation
    as DeepSeek's encoding_dsv4.encode_messages does in chat mode (its tests/test_input_2, without
    the reasoning, which chat mode drops)."""
    from transformers.utils.chat_template_utils import _compile_jinja_template
    from brahma_convert.dsv4_export import CHAT_TEMPLATE
    msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there! How can I help you?"},
            {"role": "user", "content": "What is the capital of France?"}]
    bos, eos = "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>"
    render = _compile_jinja_template(CHAT_TEMPLATE).render
    text = render(messages=msgs, bos_token=bos, eos_token=eos, add_generation_prompt=True)
    assert text == (bos + "You are a helpful assistant.<\uff5cUser\uff5c>Hello<\uff5cAssistant\uff5c></think>"
                    "Hi there! How can I help you?" + eos + "<\uff5cUser\uff5c>What is the capital of France?"
                    "<\uff5cAssistant\uff5c></think>")
    assert render(messages=msgs[:2], bos_token=bos, eos_token=eos, add_generation_prompt=False).endswith("Hello")



def test_fp8_and_fp4_dequantize_as_transformers_does():
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize
    ref = Fp8Dequantize(None)
    g = torch.Generator().manual_seed(3)
    w = torch.randn(256, 384, generator=g) * 0.03
    q, s = fp8.quantize_fp8(w)
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float8_e8m0fnu and tuple(s.shape) == (2, 3)
    assert torch.equal(fp8.dequantize(q, s), ref._dequantize_one(q, s, torch.float32))
    assert (fp8.dequantize(q, s) - w).abs().max() < 0.01
    w = torch.randn(96, 128, generator=g) * 0.03
    q, s = fp8.quantize_fp4(w)
    assert q.dtype == torch.int8 and tuple(q.shape) == (96, 64) and tuple(s.shape) == (96, 4)
    assert torch.equal(fp8.dequantize(q, s), ref._dequantize_one(q, s, torch.float32))
    stats: dict = {}
    assert torch.equal(fp8.widen(q, s, torch.float16, stats=stats).float(), fp8.dequantize(q, s))
    assert stats == {"values": 96 * 128, "inexact": 0, "nonfinite": 0}       # E2M1 x 2^k fits FP16 here
    # raw E8M0 bytes, and a last partial block (sharing its scale) as DeepSeek's kernels lay it out
    assert torch.equal(fp8.scale_f32(torch.tensor([127, 120, 130], dtype=torch.uint8)),
                       torch.tensor([1.0, 2.0 ** -7, 8.0]))
    w = torch.randn(200, 300, generator=g) * 0.03
    q, s = fp8.quantize_fp8(w)
    assert tuple(s.shape) == (2, 3) and (fp8.dequantize(q, s) - w).abs().max() < 0.01
    with pytest.raises(ValueError):
        fp8.dequantize(q, s[:1])
    # an expert value outside FP16's range is counted, not hidden
    stats = {}
    fp8.widen(torch.tensor([[1e-9, 1.0]]), None, torch.float16, stats=stats)
    assert stats["inexact"] == 1


# -- the reference forward pass ------------------------------------------------------------------

def test_prompt_and_decode_match_transformers(v4):
    """A 20-token prompt, then 8 decode steps: window, compressors, indexer picks and clamp all act."""
    model, cfg, arch, dense, experts, ref = v4
    assert arch.dsv4["kinds"] == ["sliding", "csa", "hca", "csa", "hca"]
    assert len(IDS) // arch.dsv4["csa_ratio"] > arch.dsv4["index_topk"]     # the indexer really drops entries
    out, cache = _decode(Reference(arch, dense, experts), IDS, 20)
    for i, o in enumerate(out):
        assert torch.allclose(o, ref[19 + i], atol=TOL, rtol=TOL), (19 + i, (o - ref[19 + i]).abs().max())
    assert cache.length == len(IDS) and cache.comp[1].count == 7 and cache.comp[2].count == 3
    # the clamp binds in this model: without it the logits move far past the tolerance
    plain, _ = _decode(Reference(arch, dense, experts, clamp=False), IDS, 20)
    assert max(float((p - o).abs().max()) for p, o in zip(plain, out)) > 1e-3


def test_prompt_in_pieces_matches_one_pass(v4):
    model, cfg, arch, dense, experts, ref = v4
    r = Reference(arch, dense, experts)
    c = r.new_cache()
    with torch.no_grad():
        r.forward(IDS[:7], c)
        r.forward(IDS[7:13], c)
        out = r.forward(IDS[13:22], c)
    assert torch.allclose(out, ref[21], atol=TOL, rtol=TOL)


def test_indexer_ties_pick_the_same_entries_however_the_prompt_is_split():
    """With 2 indexer heads the scores tie at exactly 0 (all ReLUs off). topk breaks such ties by
    how many entries it scans, so a prompt in pieces would attend to other entries than one pass;
    ties go to the earliest entries instead, so every split agrees."""
    model, cfg = tiny(index_n_heads=2)
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    r = Reference(arch, dense, experts)
    ids = torch.randint(3, 97, (60,), generator=torch.Generator().manual_seed(5)).tolist()
    ties = []
    seen = Reference._visible
    v = arch.dsv4

    def spy(self, l, qp, n, index):
        if index is not None:
            iq, iw, keys = index
            s = (torch.relu(torch.matmul(iq, keys.T.unsqueeze(0))) * v["index_dim"] ** -0.5 * iw.unsqueeze(-1)).sum(1)
            s = s.masked_fill(torch.arange(n).view(1, -1) >= ((qp + 1) // dsv4.ratio(arch, l)).view(-1, 1),
                              float("-inf"))
            if n > v["index_topk"]:
                kth = s.topk(v["index_topk"], dim=-1).values[:, -1:]
                ties.append(int(((s == kth).sum(-1) > 1)[kth[:, 0] > float("-inf")].sum()))
        return seen(self, l, qp, n, index)

    def split(k):
        c = r.new_cache()
        with torch.no_grad():
            if k:
                r.forward(ids[:k], c)
            return r.forward(ids[k:], c)
    Reference._visible = spy
    try:
        whole = split(0)
    finally:
        Reference._visible = seen
    assert sum(ties) > 0                                   # the k-th score really is tied, more than once
    for k in (1, 17, 34, 40, 59):
        assert torch.allclose(split(k), whole, atol=TOL, rtol=TOL), k


# -- the converter: an FP8/FP4 checkpoint in the Hub's own layout ------------------------------------

FP8_KINDS = ("attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_a", "attn.wo_b", "attn.indexer.wq_b",
             "ffn.shared_experts.w1", "ffn.shared_experts.w2", "ffn.shared_experts.w3")
F32_KINDS = ("hc_", "attn_sink", ".ape", "gate.bias")


def _hub_names(model) -> dict[str, torch.Tensor]:
    """The model's tensors under DeepSeek's checkpoint names (the Hub index of V4-Flash), experts
    split back into w1/w3/w2 per expert."""
    out = {}
    sd = {k: v for k, v in model.state_dict().items()}
    out["embed.weight"], out["head.weight"], out["norm.weight"] = (sd.pop("model.embed_tokens.weight"),
                                                                   sd.pop("lm_head.weight"), sd.pop("model.norm.weight"))
    for k in ("fn", "base", "scale"):
        out[f"hc_head_{k}"] = sd.pop(f"model.hc_head.hc_{k}")
    attn = {"q_a_proj": "wq_a", "q_a_norm": "q_norm", "q_b_proj": "wq_b", "kv_proj": "wkv", "kv_norm": "kv_norm",
            "o_a_proj": "wo_a", "o_b_proj": "wo_b"}
    comp = {"kv_proj": "wkv", "gate_proj": "wgate", "kv_norm": "norm"}
    for k in list(sd):
        if not k.startswith("model.layers."):
            continue
        l, rest = k[len("model.layers."):].split(".", 1)
        v = sd.pop(k)
        pre = f"layers.{l}."
        if rest == "input_layernorm.weight":
            out[pre + "attn_norm.weight"] = v
        elif rest == "post_attention_layernorm.weight":
            out[pre + "ffn_norm.weight"] = v
        elif rest.startswith(("attn_hc.", "ffn_hc.")):
            hc, p = rest.split(".")
            out[pre + f"hc_{hc[:-3]}_{p}"] = v
        elif rest == "self_attn.sinks":
            out[pre + "attn.attn_sink"] = v
        elif rest.startswith("self_attn.compressor.indexer."):
            r = rest[len("self_attn.compressor.indexer."):]
            if r == "position_bias":
                out[pre + "attn.indexer.compressor.ape"] = v
            elif r == "q_b_proj.weight":
                out[pre + "attn.indexer.wq_b.weight"] = v
            elif r == "scorer.weights_proj.weight":
                out[pre + "attn.indexer.weights_proj.weight"] = v
            else:
                m, w = r.split(".")
                out[pre + f"attn.indexer.compressor.{comp[m]}.{w}"] = v
        elif rest.startswith("self_attn.compressor."):
            r = rest[len("self_attn.compressor."):]
            if r == "position_bias":
                out[pre + "attn.compressor.ape"] = v
            else:
                m, w = r.split(".")
                out[pre + f"attn.compressor.{comp[m]}.{w}"] = v
        elif rest.startswith("self_attn."):
            m, w = rest[len("self_attn."):].split(".")
            out[pre + f"attn.{attn[m]}.{w}"] = v
        elif rest == "mlp.gate.weight":
            out[pre + "ffn.gate.weight"] = v
        elif rest == "mlp.gate.e_score_correction_bias":
            out[pre + "ffn.gate.bias"] = v
        elif rest == "mlp.gate.tid2eid":
            out[pre + "ffn.gate.tid2eid"] = v
        elif rest.startswith("mlp.shared_experts."):
            m = rest.split(".")[2]
            out[pre + "ffn.shared_experts." + {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}[m] + ".weight"] = v
        elif rest == "mlp.experts.gate_up_proj":
            f = v.shape[1] // 2
            for e in range(v.shape[0]):
                out[pre + f"ffn.experts.{e}.w1.weight"], out[pre + f"ffn.experts.{e}.w3.weight"] = v[e, :f], v[e, f:]
        elif rest == "mlp.experts.down_proj":
            for e in range(v.shape[0]):
                out[pre + f"ffn.experts.{e}.w2.weight"] = v[e]
        else:
            raise KeyError(k)
    assert not [k for k in sd if not k.endswith("inv_freq")], sd.keys()
    return out


def _quantized_checkpoints(tmp_path, model, cfg):
    """(quantized dir, its dequantized twin): the Hub's formats (FP8 dense with 16 x 16 block scales
    here, FP4 experts, BF16 and F32 elsewhere), and the same values written out widened."""
    from safetensors.torch import save_file
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize
    deq = Fp8Dequantize(None)._dequantize_one
    q, twin = {}, {}
    for k, v in _hub_names(model).items():
        v = v.detach()
        if ".experts." in k:
            w, s = fp8.quantize_fp4(v)
            q[k], q[k[:-len("weight")] + "scale"] = w, s
            twin[k] = deq(w, s, torch.float32)
        elif k.endswith(".weight") and k.rsplit(".", 1)[0].split(".", 2)[-1] in FP8_KINDS:
            w, s = fp8.quantize_fp8(v, (16, 16))
            q[k], q[k[:-len("weight")] + "scale"] = w, s
            twin[k] = deq(w, s, torch.float32)
        elif not v.is_floating_point():
            q[k] = twin[k] = v.to(torch.int64)
        elif any(t in k for t in F32_KINDS):
            q[k] = twin[k] = v.float().contiguous()
        else:
            q[k] = v.to(torch.bfloat16).contiguous()
            twin[k] = q[k].float()
    qdir, tdir = tmp_path / "fp8", tmp_path / "twin"
    for d in (qdir, tdir):
        d.mkdir()
    keys = sorted(q)
    half = len(keys) // 2          # weights and scales split across two shards, as on the Hub
    save_file({k: q[k].contiguous() for k in keys[:half]}, str(qdir / "model-00001-of-00002.safetensors"))
    save_file({k: q[k].contiguous() for k in keys[half:]}, str(qdir / "model-00002-of-00002.safetensors"))
    shard = {k: f"model-0000{1 + (i >= half)}-of-00002.safetensors" for i, k in enumerate(keys)}
    (qdir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": shard}))
    save_file({k: t.contiguous() for k, t in twin.items()}, str(tdir / "model.safetensors"))
    c = cfg.to_dict()
    (tdir / "config.json").write_text(json.dumps(c))
    c["quantization_config"] = {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                                "scale_fmt": "ue8m0", "weight_block_size": [16, 16], "expert_dtype": "fp4"}
    (qdir / "config.json").write_text(json.dumps(c))
    return qdir, tdir


def _tokenizer(path, vocab: int) -> None:
    """A word-level tokenizer with DeepSeek's BOS and EOS and, like the Hub's, no chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    bos, eos = "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>"
    words = [bos, eos, "[UNK]"] + [f"w{i}" for i in range(3, vocab)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=t, bos_token=bos, eos_token=eos, unk_token="[UNK]").save_pretrained(str(path))


def test_fp8_checkpoint_converts_to_what_transformers_loads(tmp_path, v4):
    """Quantize the tiny model into the Hub layout, run `convert` on it (streamed shard by shard), and
    run the reference over the files it wrote against transformers loading the same values (its own
    renames and dequantizer) from the twin."""
    from brahma import weights
    from brahma_convert import convert
    from brahma.hfmoe import load
    model, cfg, *_ = v4
    qdir, tdir = _quantized_checkpoints(tmp_path, model, cfg)
    _tokenizer(qdir, cfg.vocab_size)
    ref_model, info = transformers.AutoModelForCausalLM.from_pretrained(str(tdir), dtype=torch.float32,
                                                                        output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"], info
    out = tmp_path / "out"
    m = convert.convert(str(qdir), str(out), nodes=2)
    assert m["export_mode"] == "stream" and m["model_type"] == "deepseek_v4"
    dq = m["dequantized"]
    assert dq["experts"]["inexact"] == 0 and dq["dense"]["nonfinite"] == 0 and dq["experts"]["values"] > 0
    arch, dense = load(str(out))
    assert arch == hfexport.arch_from_config(transformers.AutoConfig.from_pretrained(str(qdir)), name="fp8")
    assert json.loads((out / "arch.json").read_text())["swiglu_limit"] == cfg.swiglu_limit
    assert len(list((out / "experts").iterdir())) == len(arch.expert_ids)
    tok = transformers.AutoTokenizer.from_pretrained(str(out / "tokenizer"))
    assert tok.chat_template == dsv4_export.CHAT_TEMPLATE
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(out / "experts"), e)).items()} for e in arch.expert_ids}
    with torch.no_grad():
        ref = ref_model(torch.tensor([IDS])).logits[0]
    got, _ = _decode(Reference(arch, dense, experts), IDS, 20)
    for i, o in enumerate(got):
        assert torch.allclose(o, ref[19 + i], atol=TOL, rtol=TOL), (19 + i, (o - ref[19 + i]).abs().max())
    info = convert.inspect(str(qdir), nodes=2)
    assert info["supported"] and info["family"] == "moe"
    # --verify: transformers loads the FP8/FP4 checkpoint (dequantized, exactly), the executor clamps
    v = convert.convert(str(qdir), str(tmp_path / "again"), nodes=2, do_verify=True)["verification"]
    assert v["passed"] and v["max_abs_logit_diff"] < 1e-4, v
    words = " ".join(f"w{i}" for i in IDS)
    assert convert.verify(str(qdir), str(out), prompt=words)["max_abs_logit_diff"] < 1e-4
    with pytest.MonkeyPatch.context() as mp:                  # the executor without the clamp
        mp.setattr(convert, "ffn", lambda w, x, eps, limit: hfmoe.ffn(w, x, eps))
        assert convert.verify(str(qdir), str(out), prompt=words)["max_abs_logit_diff"] > 1e-2
    with pytest.raises(ValueError, match="streaming"):
        convert.convert(str(qdir), str(tmp_path / "again"), mode="load")
