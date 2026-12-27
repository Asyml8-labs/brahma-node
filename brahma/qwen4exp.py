# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen3.8-Flash-Next (`qwen4_exp`, also its text config `qwen4_exp_text`) and Qwen4 (`qwen4_moe`,
`qwen4_moe_text`: Qwen/Qwen4-35B-A3B), the same model under its release name: the files a
converted copy carries beside dense.safetensors and how the node reads them. Building the
architecture record and exporting a transformers model is the converter's (Asyml8-labs/converter).

The reference is transformers 5.27, models/qwen4_exp/modeling_qwen4_exp.py (models/qwen4_moe
subclasses it unchanged and drops the MTP weights on load). It is the Qwen3.5/3.6 hybrid (Gated
DeltaNet layers, gated full-attention layers, softmax top-k experts with a sigmoid-gated shared
expert) with three additions, all on the token node:

  gated residual   The residual stream is hc (4) copies of the hidden state. Before each attention
                   and MoE block a read gate mixes the copies, each normed on its own (zero-centered
                   RMSNorm per hidden-size group): sigmoid(up(silu(down(x̂) / hc))) times x̂, averaged
                   over the copies. A write gate 2 * sigmoid(inject(x̂) / hc) adds the block's output
                   back into each copy. A final mixer (read gate only) folds them before the LM head.
                   There is no other RMSNorm on the layer inputs and no final norm.
  n-gram (PLE)     On the layers in ple_layer_ids (one-indexed; layer 2 in the release): bigram and
                   trigram ids hashed from the token ids alone (int64 multiply and XOR with splitmix64
                   multipliers, modulo a prime per head; EOS starts a new segment), 16 table rows per
                   token. A key per copy gates a shared value against the copy, and a dilated depthwise
                   conv (kernel 4, dilation 3) adds local context. The table (20B values, 41 GB in
                   BF16) is its own memory-mapped file on the token node (NGRAM_FILE), not part of
                   dense.safetensors; one token reads 16 rows of it. A smaller download stores
                   its rows in ggml blocks (TABLE_BLOCKS).
  QSA              Qwen Sparse Attention on every attention layer: an indexer (its own query heads and
                   one key head, RMSNorm, RoPE) averages raw keys over complete blocks of 4 tokens,
                   scores each block per query (ReLU dot products summed over heads) and keeps the top
                   budget / 4 blocks plus the incomplete tail block. While a query sees at most
                   budget + 3 tokens (2,051 in the release) every token is kept, so QSA is full
                   attention there.

The forward pass is the Rust engine's (native/engine/src/qwen4.rs, through rustforward.py), checked
against transformers in tests/test_qwen4_exp.py.
"""
from __future__ import annotations

import os

import torch

NGRAM_FILE = "ngram.safetensors"
NGRAM_FORMAT = "brahma-ngram-v1"
# Block formats of a stored table (metadata "blocks"; tensors U8 [rows, row bytes]): name -> ggml type,
# bytes per 32 weights. Its rows (128 weights) are too short for the K-quants' blocks of 256.
TABLE_BLOCKS = {"q8_0": (8, 34), "q5_0": (6, 22)}
VISION_FILE = "vision.safetensors"
# The multi-token prediction head, a small part of the model that guesses the tokens after the next one for
# speculative decoding (native/engine/src/mtp.rs). A folder without it runs without the head.
MTP_FILE = "mtp.safetensors"
MTP_FORMAT = "brahma-mtp-v1"


def read_table(model_dir: str, mmap: bool = True) -> dict[str, torch.Tensor]:
    """The n-gram tables as views of the memory-mapped file (one token reads 16 rows of it); one stored
    in blocks comes back as FP32 in memory."""
    from . import weights as W
    tensors, meta = W.decode(W.read_bytes(os.path.join(model_dir, NGRAM_FILE), mmap))
    if meta.get("format") != NGRAM_FORMAT:
        raise W.WeightsError(f"{NGRAM_FILE} is not a brahma n-gram table")
    if "blocks" in meta:
        from .kernels import native
        t, size = TABLE_BLOCKS[meta["blocks"]]
        dim = {n: x.shape[1] // size * 32 for n, x in tensors.items()}
        tensors = {n: torch.frombuffer(bytearray(native().ggml_dequantize(t, x.contiguous().numpy(), x.shape[0], dim[n])),
                                       dtype=torch.float32).reshape(-1, dim[n]) for n, x in tensors.items()}
    return {name[1:]: t for name, t in tensors.items()}
