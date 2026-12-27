# SPDX-License-Identifier: AGPL-3.0-only
"""Runs DeepSeek's own V4.1 inference/model.py on CPU, for tests/test_dsv41.py.

    python -I dsv41_deepseek_run.py REF_DIR CKPT_DIR ARGS_JSON IDS_JSON PROMPT_LEN OUT

REF_DIR holds DeepSeek's model.py and engram.py (copied there by the test, not imported from where
they were found); CKPT_DIR is what DeepSeek's convert.py wrote (model0-mp1.safetensors and the
tokenizer). Their GPU kernels (kernel.py: tilelang) are replaced by the plain torch below, FP32 and
without the kernels' activation quantization (act_quant / fp4_act_quant round activations to
FP8/FP4 and back; here they leave them as they are). The FP8/FP4 weight GEMMs dequantize the stored
weights exactly and multiply in FP32. The vision modules are stubs: text only. The model's bf16
parameters are widened to FP32 after loading. Writes the logits after the prompt and after each
decode step (the model's own prefill-then-one-token-at-a-time path) to OUT (safetensors).

Independent of brahma on purpose: nothing here imports it.
"""
import json
import os
import sys
import types

import torch
import torch.nn.functional as F

FP4 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _scale(s: torch.Tensor) -> torch.Tensor:
    return s.float()                                     # float8_e8m0fnu -> its power of two


def dequant_fp8(w: torch.Tensor, s: torch.Tensor, block: int) -> torch.Tensor:
    rows, cols = w.shape
    full = _scale(s).repeat_interleave(block, 0)[:rows].repeat_interleave(block, 1)[:, :cols]
    return w.float() * full


def dequant_fp4(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    u8 = w.view(torch.uint8)
    q = torch.stack([FP4[(u8 & 0xF).long()], FP4[(u8 >> 4).long()]], -1).flatten(-2)
    return q * _scale(s).repeat_interleave(32, 1)


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    return x if inplace else (x, None)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=None):
    if not inplace:
        raise NotImplementedError("model.py only quantizes FP4 activations in place")
    return x


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    return F.linear(a.float(), dequant_fp8(b, b_s, block_size))


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    return F.linear(a.float(), dequant_fp4(b, b_s))


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    """kernel.sparse_attn: each query attends to the kv rows topk_idxs names (-1: none), plus the
    head's sink logit in the softmax's denominator; a query with no row gives zeros."""
    b, s, h, d = q.shape
    idx = topk_idxs.long()
    valid = idx >= 0
    rows = kv[torch.arange(b).view(b, 1, 1), idx.clamp_min(0)].float()           # [b, s, k, d]
    scores = torch.einsum("bshd,bskd->bshk", q.float(), rows) * softmax_scale
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))
    m = scores.amax(-1, keepdim=True).clamp_min(-1e30)
    e = (scores - m).exp()
    den = e.sum(-1) + (attn_sink.float().view(1, 1, h) - m.squeeze(-1)).exp()
    return (torch.einsum("bshk,bskd->bshd", e, rows) / den.unsqueeze(-1)).to(q.dtype)


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])
    comb = (mixes[..., 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).unflatten(-1, (hc, hc))
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def main(ref, ckpt, args_json, ids_json, prompt_len, out):
    kernel = types.ModuleType("kernel")
    for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
        setattr(kernel, f.__name__, f)
    image = types.ModuleType("image_processor")
    image.IMAGE, image.IMAGE_END, image.IMAGE_NEW_LINE, image.IMAGE_START = 0, 1, 2, 3
    vision = types.ModuleType("vision")
    vision.Aligner = vision.ViT = None
    sys.modules.update(kernel=kernel, image_processor=image, vision=vision)
    sys.path.insert(0, ref)
    import model as M
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer

    torch.set_default_dtype(torch.float32)
    args = M.ModelArgs(**json.loads(open(args_json).read()))
    net = M.Transformer(args, AutoTokenizer.from_pretrained(ckpt)).eval()
    sd = load_file(os.path.join(ckpt, "model0-mp1.safetensors"))
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing:
        raise SystemExit(f"model.py wants tensors the checkpoint lacks: {missing[:5]}")
    for p in net.parameters():
        if p.dtype == torch.bfloat16:
            p.data = p.data.float()
    ids = torch.tensor(json.loads(open(ids_json).read()))
    logits = [net(ids[None, :prompt_len], 0)[1][0]]
    for i in range(prompt_len, len(ids)):
        logits.append(net(ids[None, i:i + 1], i)[1][0])
    save_file({"logits": torch.stack(logits).contiguous(), "unexpected": torch.tensor([len(unexpected)])}, out)
    json.dump(sorted(unexpected), open(out + ".unexpected.json", "w"))


if __name__ == "__main__":
    main(*sys.argv[1:5], int(sys.argv[5]), sys.argv[6])
