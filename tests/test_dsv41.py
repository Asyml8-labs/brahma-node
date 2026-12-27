# SPDX-License-Identifier: AGPL-3.0-only
"""DeepSeek-V4.1 (deepseek_v41): the converter and dsv4.Reference41 against DeepSeek's own code.

No transformers release has V4.1; the source of truth is the inference code DeepSeek ships with the
weights (inference/model.py, engram.py, convert.py of DeepSeek-V4.1-Flash, snapshot 1214). A tiny
random-weight V4.1 with the real tensor names: sliding, ratio-2 and ratio-1 layers, KV and indexer
sharing, the two-level (candidate) indexer acting, and two engram layers. Its weights are quantized
into the Hub's formats (FP8 in 32 x 32 blocks, FP4 experts, FP8 engram tables) and converted by
convert.convert; the reference over the converted files must give DeepSeek's model.py logits.

DeepSeek's code is not part of this repo: set DSV41_REFERENCE to a folder holding its model.py,
engram.py and convert.py to run that comparison (it is copied to its own folder and run with
`python -I`, its GPU kernels replaced by tests/dsv41_deepseek_run.py's torch). Without it those
tests skip; everything else (the real config and tensor index, conversion, the reference's own
consistency) still runs. No download, no AWS.
"""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from brahma import dsv4
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert import dsv4_export, fp8  # noqa: E402
from brahma.dsv4 import Reference41  # noqa: E402
from brahma.hfmoe import Arch  # noqa: E402
from brahma_convert.stream_export import JsonConfig  # noqa: E402
from brahma_convert import hfexport  # noqa: E402

REF = os.environ.get("DSV41_REFERENCE", "")
HERE = os.path.dirname(os.path.abspath(__file__))
ATOL, RTOL = 5e-5, 1e-5     # DeepSeek's model.py vs the reference: 1.8e-5 at most here (logits up to 3.3)

# -- the real checkpoint -----------------------------------------------------------------------------

TEXT = {   # DeepSeek-V4.1-Flash config.json "text_config", snapshot 1214 (read 2026-12-16)
    "model_type": "deepseek_v41_text", "vocab_size": 129280, "hidden_size": 5120, "moe_intermediate_size": 2304,
    "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
    "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8, "hidden_act": "silu",
    "swiglu_limit": 10.0, "rms_norm_eps": 1e-20, "attention_bias": False, "attention_dropout": 0.0,
    "initializer_range": 0.02, "use_cache": True, "tie_word_embeddings": False, "max_position_embeddings": 1048576,
    "rope_theta": 10000, "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                                          "original_max_position_embeddings": 65536},
    "n_routed_experts": 384, "n_shared_experts": 1, "num_experts_per_tok": 6, "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc", "norm_topk_prob": True, "routed_scaling_factor": 1.5, "sliding_window": 128,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0], "compress_rope_theta": 160000,
    "kv_source_layer_ids": [2, 8, 14, 20], "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512, "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14], "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000, "engram_n_heads": 8, "engram_head_dim": 256, "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 99092, "num_nextn_predict_layers": 3, "dspark_block_size": 5,
    "dspark_noise_token_id": 128799, "dspark_target_layer_ids": [37, 38, 39], "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3}
FLASH41 = {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
           "transformers_version": "5.6.0", "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
           "image_token_id": 129264,
           "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                                   "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
           "text_config": TEXT,
           "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 32, "hidden_size": 1024,
                             "num_attention_heads": 16, "intermediate_size": 2816, "patch_size": 14,
                             "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024,
                             "min_pixels": 295936, "max_wh_ratio": None}}
INFERENCE = {  # its inference/config.json, the same model in model.py's ModelArgs names
    "vocab_size": 129280, "dim": 5120, "moe_inter_dim": 2304, "n_layers": 40, "n_mtp_layers": 3,
    "dspark_block_size": 5, "dspark_noise_token_id": 128799, "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256, "dspark_n_routed_experts": 128, "dspark_n_activated_experts": 3, "n_heads": 64,
    "n_routed_experts": 384, "n_shared_experts": 1, "n_activated_experts": 6, "score_func": "sqrtsoftplus",
    "route_scale": 1.5, "swiglu_limit": 10.0, "q_lora_rank": 1280, "head_dim": 512, "rope_head_dim": 64,
    "norm_eps": 1e-20, "o_groups": 8, "o_lora_rank": 1024, "window_size": 128, "kv_source_layers": [2, 8, 14, 20],
    "index_source_layers": [2, 8, 14, 20, 24, 28, 32, 36], "original_seq_len": 65536, "rope_theta": 10000,
    "rope_factor": 16, "beta_fast": 32, "beta_slow": 1, "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "candidate_source_layer": 20, "candidate_topk_blocks": 2048, "candidate_block_size": 8, "hc_mult": 4,
    "hc_sinkhorn_iters": 20, "hc_eps": 1e-06, "engram_layer_ids": [1, 14], "engram_vocab_size": 16000000,
    "engram_num_embeddings": [384006168, 384016682], "engram_max_ngram_size": 4, "engram_pad_id": 2,
    "engram_compressed_vocab_size": 99092, "dtype": "fp8", "expert_dtype": "fp4", "compress_rope_theta": 160000,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0], "engram_n_heads": 8, "engram_head_dim": 256}
# Every tensor name of its model.safetensors.index.json (96,085 tensors in 48 shards, read 2026-12-16), layer
# and expert numbers replaced by N and E, with the layers it appears on where not all 40.
ALL = "all"
INDEX = {
    "embed.weight": ALL, "head.weight": ALL, "norm.weight": ALL,
    "layers.N.attn.attn_sink": ALL, "layers.N.ffn.gate.bias": ALL, "layers.N.ffn.gate.bias_vl": ALL,
    "layers.N.hc_attn_base": ALL, "layers.N.hc_attn_fn": ALL, "layers.N.hc_attn_scale": ALL,
    "layers.N.hc_ffn_base": ALL, "layers.N.hc_ffn_fn": ALL, "layers.N.hc_ffn_scale": ALL,
    "layers.N.attn.kv_norm.weight": ALL, "layers.N.attn.q_norm.weight": ALL, "layers.N.attn_norm.weight": ALL,
    "layers.N.ffn.gate.weight": ALL, "layers.N.ffn_norm.weight": ALL,
    **{f"layers.N.attn.{w}.{k}": ALL for w in ("wkv", "wo_a", "wo_b", "wq_a", "wq_b") for k in ("weight", "scale")},
    **{f"layers.N.ffn.experts.E.{w}.{k}": ALL for w in ("w1", "w2", "w3") for k in ("weight", "scale")},
    **{f"layers.N.ffn.shared_experts.{w}.{k}": ALL for w in ("w1", "w2", "w3") for k in ("weight", "scale")},
    "layers.N.attn.compressor.norm.weight": [2, 8, 14, 20], "layers.N.attn.compressor.wkv.weight": [2, 8, 14, 20],
    "layers.N.attn.compressor.wgate.weight": [2, 8, 14],
    "layers.N.attn.indexer.k_norm.weight": [2, 8, 14, 20], "layers.N.attn.indexer.wk.weight": [2, 8, 14, 20],
    "layers.N.attn.indexer.weights_proj.weight": [2, 8, 14, 20, 24, 28, 32, 36],
    "layers.N.attn.indexer.wq_b.weight": [2, 8, 14, 20, 24, 28, 32, 36],
    "layers.N.attn.indexer.wq_b.scale": [2, 8, 14, 20, 24, 28, 32, 36],
    **{f"layers.N.engram.{k}": [1, 14] for k in ("embed.weight", "embed.scale", "q_weight", "k_weight",
                                                    "wkv.weight", "wkv.scale")},
    # skipped on purpose: the DSpark draft layers (mtp.0-2), the vision tower and its aligner
    "mtp.N.attn_norm.weight": "skip", "vision.blocks.N.attn.wqkv.weight": "skip", "aligner.w1.weight": "skip",
    "image_start": "skip", "image_end": "skip", "image_newline": "skip"}
DENSE_PARAMS = 8_299_021_424    # the index's non-expert, non-engram-table, non-skipped tensors (header shapes)


def _cfg(d: dict) -> JsonConfig:
    return JsonConfig(json.loads(json.dumps(d)))


def model_args(cfg: dict, **runtime) -> dict:
    """A V4.1 config.json -> the ModelArgs of DeepSeek's model.py (its inference/config.json names)."""
    t, rs = cfg["text_config"], cfg["text_config"]["rope_scaling"]
    out = {"vocab_size": t["vocab_size"], "dim": t["hidden_size"], "moe_inter_dim": t["moe_intermediate_size"],
           "n_layers": t["num_hidden_layers"], "n_mtp_layers": t["num_nextn_predict_layers"],
           "n_heads": t["num_attention_heads"], "n_routed_experts": t["n_routed_experts"],
           "n_shared_experts": t["n_shared_experts"], "n_activated_experts": t["num_experts_per_tok"],
           "score_func": t["scoring_func"], "route_scale": t["routed_scaling_factor"], "swiglu_limit": t["swiglu_limit"],
           "q_lora_rank": t["q_lora_rank"], "head_dim": t["head_dim"], "rope_head_dim": t["qk_rope_head_dim"],
           "norm_eps": t["rms_norm_eps"], "o_groups": t["o_groups"], "o_lora_rank": t["o_lora_rank"],
           "window_size": t["sliding_window"], "kv_source_layers": t["kv_source_layer_ids"],
           "index_source_layers": t["index_source_layer_ids"], "original_seq_len": rs["original_max_position_embeddings"],
           "rope_theta": t["rope_theta"], "rope_factor": rs["factor"], "beta_fast": rs["beta_fast"],
           "beta_slow": rs["beta_slow"], "index_n_heads": t["index_n_heads"], "index_head_dim": t["index_head_dim"],
           "index_topk": t["index_topk"], "candidate_source_layer": t["candidate_source_layer_id"],
           "candidate_topk_blocks": t["candidate_topk_blocks"], "candidate_block_size": t["candidate_block_size"],
           "hc_mult": t["hc_mult"], "hc_sinkhorn_iters": t["hc_sinkhorn_iters"], "hc_eps": t["hc_eps"],
           "engram_layer_ids": t["engram_layer_ids"], "engram_vocab_size": t["engram_vocab_size"],
           "engram_num_embeddings": t["engram_num_embeddings"], "engram_max_ngram_size": t["engram_max_ngram_size"],
           "engram_pad_id": t["engram_pad_token_id"], "engram_compressed_vocab_size": t["engram_compressed_vocab_size"],
           "engram_n_heads": t["engram_n_heads"], "engram_head_dim": t["engram_head_dim"],
           "compress_rope_theta": t["compress_rope_theta"], "compress_ratios": t["compress_ratios"],
           "dspark_block_size": t.get("dspark_block_size", 0), "dtype": "fp8",
           "expert_dtype": cfg["quantization_config"]["expert_dtype"]}
    for k in ("noise_token_id", "target_layer_ids", "markov_rank", "n_routed_experts"):
        if f"dspark_{k}" in t:
            out[f"dspark_{k}"] = t[f"dspark_{k}"]
    if "dspark_num_experts_per_tok" in t:
        out["dspark_n_activated_experts"] = t["dspark_num_experts_per_tok"]
    return {**out, **runtime}


def test_model_args_mapping_reproduces_deepseeks_inference_config():
    """The HF config and DeepSeek's inference/config.json describe the same model: the key mapping
    the comparison below relies on is checked against the real pair."""
    got = model_args(FLASH41)
    assert {k: got[k] for k in INFERENCE} == INFERENCE


def test_arch_reads_the_v41_flash_layout():
    a = hfexport.arch_from_config(_cfg(FLASH41), name="DeepSeek-V4.1-Flash")
    v = a.dsv4
    assert a.model_type == "deepseek_v41" and a.layers == 40 and a.experts == 384 and a.top_k == 6
    assert a.ffn == 2304 and a.hidden == 5120 and a.rms_eps == 1e-20 and a.swiglu_limit == 10.0
    assert a.routed_scale == 1.5 and len(a.expert_ids) == 15360
    assert v["ratios"] == [0, 0] + [2] * 18 + [1] * 20                  # the MTP layers' three left out
    assert [dsv4.source(v["kv_sources"], l) for l in (2, 7, 8, 19, 20, 39)] == [2, 2, 8, 14, 20, 20]
    assert [dsv4.source(v["index_sources"], l) for l in (21, 24, 27, 39)] == [20, 24, 24, 36]
    assert v["candidate"] == {"source": 20, "blocks": 2048, "block_size": 8}
    assert v["engram"]["layers"] == [1, 14] and v["engram"]["rows"] == [384006168, 384016682]
    rec = json.loads(json.dumps(a.record()))
    assert Arch(**rec) == a and rec["dsv4"]["kv_sources"] == [2, 8, 14, 20]
    # the dense count from the arch is the one the checkpoint's own tensor shapes give
    assert dsv4_export.dense_params(a) == DENSE_PARAMS
    # the engram buckets: DeepSeek's prime layout fills exactly the rows the checkpoint has
    primes = dsv4_export.engram_primes(v["engram"])
    assert [sum(p for s in layer for p in s) for layer in primes] == [384006168, 384016682]
    assert dsv4_export.engram_table_bytes(a) == (384006168 + 384016682) * (256 + 8)
    from brahma_convert import convert
    plan = convert.plan(a, 16, False)
    assert plan["expert_nodes"] == 15360 and plan["expert_calls_per_token"] == 40 * 6
    assert plan["engram_table_gb"] == round((384006168 + 384016682) * 264 / 2**30, 2)


def test_every_tensor_of_the_real_index_is_exported_or_skipped_on_purpose():
    """Each name of the real index goes somewhere in the exporter (dense state, expert file, engram
    table) or is skipped deliberately; and the layers each per-layer tensor appears on are the ones
    the arch asks the export for."""
    a = hfexport.arch_from_config(_cfg(FLASH41))
    for pat, layers in INDEX.items():
        key = pat.replace("layers.N.", "layers.3.").replace(".N.", ".0.").replace(".E.", ".5.")
        if layers == "skip":
            assert dsv4_export.SKIP_V41.match(key), key
            continue
        assert not dsv4_export.SKIP_V41.match(key) or key.endswith("bias_vl"), key
        if key.endswith("bias_vl"):
            continue
        name = key[:-len(".scale")] + ".weight" if key.endswith(".scale") and "hc_" not in key else key
        rest = name.split(".", 2)[2] if name.startswith("layers.") else None
        known = (name in dsv4_export.TOP or dsv4_export.ENGRAM_TABLE.match(key) or
                 (rest is not None and (rest in dsv4_export.PER_LAYER or dsv4_export.EXPERT.match(rest) or
                                        dsv4_export.SHARED.match(rest))))
        assert known, key
        if isinstance(layers, list) and "engram.embed" not in pat:
            path = ".".join(dsv4_export.PER_LAYER[rest])
            assert [l for l in range(40) if path in dsv4_export._needed(a, l)] == layers, pat
    assert dsv4_export.SKIP_V41.match("layers.7.ffn.gate.bias_vl")


# -- a tiny V4.1 ----------------------------------------------------------------------------------

V = 97
TINY_RATIOS = [0, 2, 2, 1, 1, 1, 0]
IDS = [5, 17, 42, 8, 91, 5, 17, 12, 33, 70, 9, 18, 44, 9, 81, 27, 64, 11, 50, 7, 39, 15, 88, 4, 23, 66, 31, 58]
PROMPT = 20


def tokenizer(path, vocab: int = V) -> int:
    """A word-level tokenizer with DeepSeek's BOS/EOS and a pad at 2; every 5th word is another's
    capitalized form (W4 beside w4), so the engram's compressed vocabulary is smaller than the
    tokenizer's. Returns that compressed size."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    bos, eos = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
    words = [bos, eos, "<pad>"] + [f"W{i - 1}" if i % 5 == 0 else f"w{i}" for i in range(3, vocab)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<pad>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=t, bos_token=bos, eos_token=eos, pad_token="<pad>").save_pretrained(str(path))
    return vocab - len([i for i in range(3, vocab) if i % 5 == 0])


def tiny_config(compressed_vocab: int) -> dict:
    from sympy import nextprime
    rows, p = [], 19                         # engram_vocab_size 20: the moduli are the primes above 19, in order
    for _ in range(2):                       # two engram layers, (3 - 1) n-gram sizes x 2 heads each
        layer = []
        for _ in range(4):
            p = nextprime(p)
            layer.append(p)
        rows.append(sum(layer))
    t = dict(TEXT)
    t.update(vocab_size=V, hidden_size=64, moe_intermediate_size=32, num_hidden_layers=7, num_attention_heads=4,
             head_dim=32, qk_rope_head_dim=16, q_lora_rank=32, o_lora_rank=16, o_groups=2, swiglu_limit=1.0,
             rope_scaling={"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1,
                           "original_max_position_embeddings": 16},
             n_routed_experts=8, num_experts_per_tok=2, sliding_window=8, compress_ratios=TINY_RATIOS,
             kv_source_layer_ids=[1, 3], index_source_layer_ids=[1, 3, 5], index_n_heads=8, index_head_dim=32,
             index_topk=5, candidate_source_layer_id=3, candidate_topk_blocks=2, candidate_block_size=4,
             engram_layer_ids=[1, 4], engram_num_embeddings=rows, engram_max_ngram_size=3, engram_vocab_size=20,
             engram_n_heads=2, engram_head_dim=32, engram_compressed_vocab_size=compressed_vocab,
             num_nextn_predict_layers=0, dspark_block_size=0)
    for k in [k for k in t if k.startswith("dspark_") and k != "dspark_block_size"]:
        del t[k]
    c = {k: v for k, v in FLASH41.items() if k != "vision_config"}
    return {**c, "text_config": t}


def hub_tensors(cfg: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random FP32 weights under the real checkpoint's names and shapes (model.py's), scaled so every
    part acts: the SwiGLU clamp binds, the hyper-connection mixes and engram gates are far from flat."""
    t = cfg["text_config"]
    g = torch.Generator().manual_seed(seed)
    D, H, hd, ql, ol, grp = t["hidden_size"], t["num_attention_heads"], t["head_dim"], t["q_lora_rank"], \
        t["o_lora_rank"], t["o_groups"]
    E, F, hm, ih, idim = t["n_routed_experts"], t["moe_intermediate_size"], t["hc_mult"], t["index_n_heads"], \
        t["index_head_dim"]
    mix = (2 + hm) * hm

    def lin(o, i, s=1.0):
        return torch.randn(o, i, generator=g) * i ** -0.5 * s

    def near1(*shape):
        return 1 + 0.3 * torch.randn(*shape, generator=g)

    out = {"embed.weight": torch.randn(V, D, generator=g), "head.weight": lin(V, D), "norm.weight": near1(D)}
    cols = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"] * t["engram_head_dim"]
    for l, r in enumerate(t["compress_ratios"][:t["num_hidden_layers"]]):
        p = f"layers.{l}."
        out.update({p + "attn_norm.weight": near1(D), p + "ffn_norm.weight": near1(D),
                    p + "attn.attn_sink": torch.randn(H, generator=g),
                    p + "attn.wq_a.weight": lin(ql, D), p + "attn.q_norm.weight": near1(ql),
                    p + "attn.wq_b.weight": lin(H * hd, ql, 2.0), p + "attn.wkv.weight": lin(hd, D),
                    p + "attn.kv_norm.weight": near1(hd), p + "attn.wo_a.weight": lin(grp * ol, H * hd // grp),
                    p + "attn.wo_b.weight": lin(D, grp * ol), p + "ffn.gate.weight": lin(E, D, 2.0),
                    p + "ffn.gate.bias": 0.05 * torch.randn(E, generator=g)})
        for k in ("attn", "ffn"):
            out.update({p + f"hc_{k}_fn": lin(mix, hm * D, 0.5), p + f"hc_{k}_base": 0.3 * torch.randn(mix, generator=g),
                        p + f"hc_{k}_scale": near1(3)})
        for w, (o, i) in {"w1": (F, D), "w3": (F, D), "w2": (D, F)}.items():
            out[p + f"ffn.shared_experts.{w}.weight"] = lin(o, i, 3.0)
            for e in range(E):
                out[p + f"ffn.experts.{e}.{w}.weight"] = lin(o, i, 3.0)
        if l in t["kv_source_layer_ids"]:
            out.update({p + "attn.compressor.wkv.weight": lin(hd, D), p + "attn.compressor.norm.weight": near1(hd),
                        p + "attn.indexer.wk.weight": lin(idim, hd), p + "attn.indexer.k_norm.weight": near1(idim)})
            if r > 1:
                out[p + "attn.compressor.wgate.weight"] = lin(hd, D, 3.0)
        if l in t["index_source_layer_ids"]:
            out.update({p + "attn.indexer.wq_b.weight": lin(ih * idim, ql), p + "attn.indexer.weights_proj.weight": lin(ih, D)})
        if l in t["engram_layer_ids"]:
            rows = t["engram_num_embeddings"][t["engram_layer_ids"].index(l)]
            out.update({p + "engram.embed.weight": torch.randn(rows, t["engram_head_dim"], generator=g),
                        p + "engram.wkv.weight": lin(D * (hm + 1), cols), p + "engram.q_weight": near1(hm, D),
                        p + "engram.k_weight": near1(hm, D)})
    return out


FP8_NAMES = re.compile(r"\.(attn\.(wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)|ffn\.shared_experts\.w[123]|engram\.wkv)\.weight$")
F32_NAMES = re.compile(r"(attn_sink|gate\.bias|hc_\w+)$")


def write_hub(path, cfg: dict, weights: dict[str, torch.Tensor]) -> None:
    """The weights in the Hub's formats: FP8 in 32 x 32 blocks, FP4 experts, the engram tables FP8 per
    1 x 32, F32 sinks/biases/hyper-connections, BF16 the rest; plus a tensor of each kind the export
    skips. Two shards with weights and scales split across them, and the index."""
    from safetensors.torch import save_file
    out = {}
    for k, w in weights.items():
        if ".ffn.experts." in k:
            out[k], out[k[:-6] + "scale"] = fp8.quantize_fp4(w)
        elif FP8_NAMES.search(k):
            out[k], out[k[:-6] + "scale"] = fp8.quantize_fp8(w, (32, 32))
        elif k.endswith("engram.embed.weight"):
            out[k], out[k[:-6] + "scale"] = fp8.quantize_fp8(w, (1, 32))
        elif F32_NAMES.search(k):
            out[k] = w.float()
        else:
            out[k] = w.to(torch.bfloat16)
    D = cfg["text_config"]["hidden_size"]
    out.update({"mtp.0.attn_norm.weight": torch.ones(D, dtype=torch.bfloat16), "image_start": torch.zeros(D),
                "vision.norm.weight": torch.ones(8), "layers.0.ffn.gate.bias_vl": torch.zeros(8)})
    keys = sorted(out)
    shards = {"model-00001-of-00002.safetensors": keys[::2], "model-00002-of-00002.safetensors": keys[1::2]}
    for f, ks in shards.items():
        save_file({k: out[k].contiguous() for k in ks}, str(path / f))
    json.dump({"metadata": {}, "weight_map": {k: f for f, ks in shards.items() for k in ks}},
              open(path / "model.safetensors.index.json", "w"))
    json.dump(cfg, open(path / "config.json", "w"))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """(hub dir, config, arch, dense, experts) of the tiny model, converted by convert.convert."""
    from brahma import weights
    from brahma_convert import convert
    from brahma.hfmoe import load
    root = tmp_path_factory.mktemp("dsv41")
    hub = root / "hub"
    hub.mkdir()
    cfg = tiny_config(tokenizer(hub))
    write_hub(hub, cfg, hub_tensors(cfg))
    m = convert.convert(str(hub), str(root / "out"), nodes=2)
    assert m["model_type"] == "deepseek_v41" and m["export_mode"] == "stream"
    dq = m["dequantized"]
    assert dq["experts"]["inexact"] == 0 and dq["dense"]["nonfinite"] == 0
    arch, dense = load(str(root / "out"))
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(root / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    return hub, cfg, arch, dense, experts, root


def _decode(ref: Reference41, ids, split):
    c = ref.new_cache()
    with torch.no_grad():
        out = [ref.forward(ids[:split], c)]
        out += [ref.forward([t], c) for t in ids[split:]]
    return torch.stack(out), c


def test_converted_files(tiny):
    hub, cfg, arch, dense, experts, root = tiny
    v = arch.dsv4
    assert v["ratios"] == TINY_RATIOS and v["candidate"]["source"] == 3
    assert len(list((root / "out" / "experts").iterdir())) == len(arch.expert_ids) == 7 * 8
    # the engram tables are the checkpoint's bytes, row for row
    from safetensors import safe_open
    with safe_open(str(hub / "model-00001-of-00002.safetensors"), "pt") as a, \
            safe_open(str(hub / "model-00002-of-00002.safetensors"), "pt") as b:
        hubt = {k: f.get_tensor(k) for f in (a, b) for k in f.keys()}
    for l in (1, 4):
        assert torch.equal(dense["engram_table"][f"L{l}.weight"], hubt[f"layers.{l}.engram.embed.weight"].view(torch.uint8))
        assert torch.equal(dense["engram_table"][f"L{l}.scale"], hubt[f"layers.{l}.engram.embed.scale"].view(torch.uint8))
    # dense weights: exactly the dequantized checkpoint
    assert torch.equal(dense["layers"][2]["wo_a"], fp8.dequantize(hubt["layers.2.attn.wo_a.weight"],
                                                                  hubt["layers.2.attn.wo_a.scale"], (32, 32)))
    assert "wgate" in dense["layers"][1]["comp"] and "wgate" not in dense["layers"][3]["comp"]
    assert set(dense["layers"][5]["index"]) == {"wq_b", "wproj"} and "comp" not in dense["layers"][5]
    assert "hc_head" not in dense
    # convert-time checks: a missing tensor and an unknown one are errors
    from brahma_convert import convert
    info = convert.inspect(str(hub), nodes=2)
    assert info["supported"] and info["family"] == "moe"
    with pytest.raises(ValueError, match="no deepseek_v41"):           # nothing to verify against
        convert.convert(str(hub), str(root / "again"), do_verify=True)
    assert json.loads((root / "out" / "manifest.json").read_text())["plan"]["engram_table_gb"] >= 0


def test_convert_refuses_an_incomplete_or_unknown_checkpoint(tiny, tmp_path):
    from safetensors.torch import load_file, save_file
    from brahma_convert import convert
    hub = tiny[0]
    for case in ("missing", "unknown"):
        d = tmp_path / case
        shutil.copytree(hub, d)
        f = d / "model-00001-of-00002.safetensors"
        t = load_file(str(f))
        if case == "missing":
            t.pop(next(k for k in t if k.endswith("attn.indexer.wk.weight")))
        else:
            t["layers.0.attn.something_new"] = torch.zeros(2)
        save_file(t, str(f))
        with pytest.raises(ValueError, match="missing|does not know"):
            convert.convert(str(d), str(tmp_path / f"{case}-out"), nodes=2)


def test_reference_prompt_in_pieces_matches_one_pass(tiny):
    _, _, arch, dense, experts, _ = tiny
    r = Reference41(arch, dense, experts)
    whole, _ = _decode(r, IDS, len(IDS))
    for split in (1, 7, 13, 27):
        c = r.new_cache()
        with torch.no_grad():
            r.forward(IDS[:split], c)
            got = r.forward(IDS[split:], c)
        assert torch.allclose(got, whole[0], atol=ATOL, rtol=RTOL), (split, (got - whole[0]).abs().max())
    # the clamp binds in this model
    plain, _ = _decode(Reference41(arch, dense, experts, clamp=False), IDS, PROMPT)
    ref, _ = _decode(r, IDS, PROMPT)
    assert (plain - ref).abs().max() > 1e-3


def test_the_tiny_model_exercises_every_v41_part(tiny):
    """Sharing, both index levels and the engram really act at this size."""
    _, _, arch, dense, experts, _ = tiny
    r = Reference41(arch, dense, experts)
    seen: dict = {}
    pick = Reference41._pick

    def spy(self, l, x, qr, pos, st, shared):
        out = pick(self, l, x, qr, pos, st, shared)
        seen.setdefault(l, []).append((out.sum(-1).max().item(), st.count,
                                       shared.get("candidates", torch.ones(1, dtype=torch.bool)).all().item()))
        return out
    Reference41._pick = spy
    try:
        _, c = _decode(r, IDS, PROMPT)
    finally:
        Reference41._pick = pick
    assert sorted(seen) == [1, 3, 5]                                   # index sources only
    assert c.comp[1].count == len(IDS) // 2 and c.comp[3].count == len(IDS) and c.comp[2] is None
    v = arch.dsv4
    assert max(n for n, cnt, _ in seen[1]) == v["index_topk"] < max(cnt for _, cnt, _ in seen[1])
    assert not all(full for _, _, full in seen[5])                     # the candidates left blocks out
    no_engram = dict(dense, layers=[{k: x for k, x in d.items() if k != "engram"} for d in dense["layers"]])
    plain = Reference41(Arch(**{**arch.record(), "dsv4": {**v, "engram": {}}}), no_engram, experts)
    assert (_decode(plain, IDS, PROMPT)[0] - _decode(r, IDS, PROMPT)[0]).abs().max() > 1e-2


def test_engram_hash_params_match_deepseeks(tiny):
    """The token map, multipliers and bucket layout the converter stored are engram.py's."""
    if not REF:
        pytest.skip("DSV41_REFERENCE is not set (a folder with DeepSeek's V4.1 model.py, engram.py, convert.py)")
    hub, cfg, arch, dense, _, root = tiny
    ref = root / "deepseek"
    _copy_ref(ref)
    script = f"""
import json, sys
sys.path.insert(0, {str(ref)!r})
from engram import EngramLayout, build_compressed_token_map, compute_hash_multipliers
from transformers import AutoTokenizer
class A: pass
a = A()
for k, v in json.load(open({str(root / 'args.json')!r})).items(): setattr(a, k, v)
lay = EngramLayout.from_args(a)
tm, n = build_compressed_token_map(AutoTokenizer.from_pretrained({str(hub)!r}))
print(json.dumps({{"map": tm, "n": n, "primes": lay.primes,
                  "mult": compute_hash_multipliers(lay.layer_ids, lay.max_ngram_size, n).tolist()}}))
"""
    (root / "args.json").write_text(json.dumps(model_args(cfg)))
    got = json.loads(subprocess.run([sys.executable, "-I", "-c", script], check=True, capture_output=True,
                                    text=True).stdout)
    e = dense["engram"]
    assert got["map"] == e["token_map"].long().tolist() and got["n"] == arch.dsv4["engram"]["compressed_vocab"]
    assert got["primes"] == e["primes"] and got["mult"] == e["mult"]


def _copy_ref(dst) -> None:
    dst.mkdir(exist_ok=True)
    for f in ("model.py", "engram.py", "convert.py"):
        shutil.copy(os.path.join(REF, f), dst / f)


def test_matches_deepseeks_model_py(tiny):
    """DeepSeek's convert.py turns the same Hub checkpoint into its own layout, and its model.py runs it
    (prefill, then one token at a time); the reference over Brahma's converted files gives its logits."""
    if not REF:
        pytest.skip("DSV41_REFERENCE is not set (a folder with DeepSeek's V4.1 model.py, engram.py, convert.py)")
    hub, cfg, arch, dense, experts, root = tiny
    ref = root / "deepseek"
    _copy_ref(ref)
    conv = root / "deepseek-converted"
    subprocess.run([sys.executable, "-I", str(ref / "convert.py"), "--hf-ckpt-path", str(hub), "--save-path",
                    str(conv), "--model-parallel", "1", "--expert-dtype", "fp4"], check=True, capture_output=True)
    for f in ("special_tokens_map.json",):
        if (hub / f).exists():
            shutil.copy(hub / f, conv / f)
    (root / "args.json").write_text(json.dumps(model_args(cfg, max_seq_len=64, max_batch_size=1, temperature=0)))
    (root / "ids.json").write_text(json.dumps(IDS))
    out = root / "deepseek-logits.safetensors"
    p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "dsv41_deepseek_run.py"), str(ref), str(conv),
                        str(root / "args.json"), str(root / "ids.json"), str(PROMPT), str(out)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-3000:]
    from safetensors.torch import load_file
    theirs = load_file(str(out))["logits"]
    unexpected = json.loads(open(str(out) + ".unexpected.json").read())
    assert unexpected and all(dsv4_export.SKIP_V41.match(k) for k in unexpected), unexpected
    ours, _ = _decode(Reference41(arch, dense, experts), IDS, PROMPT)
    assert theirs.shape == ours.shape == (len(IDS) - PROMPT + 1, V)
    err = (ours - theirs).abs().max().item()
    assert torch.allclose(ours, theirs, atol=ATOL, rtol=RTOL), err
    assert (theirs[1:] - theirs[:-1]).abs().max() > 1e-2           # each step's logits are its own
