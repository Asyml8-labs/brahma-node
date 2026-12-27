# SPDX-License-Identifier: AGPL-3.0-only
"""A tiny converted model on disk for tests that run whole nodes: random weights (2 layers, 16 experts
per layer, hidden 32) written as a model directory (arch.json, dense and expert safetensors) with a
byte-level BPE tokenizer folder and a chat template, so `python -m brahma.node --model-dir` serves it
on the Rust engine like any converted model."""
import json
import os
from dataclasses import asdict

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "[UNK]"]


def expert_weights(eid: str, hidden: int = 256, ffn: int = 512) -> dict:
    """One SwiGLU expert's FP32 weights {gate, up, down}, the same for the same id on every call: rows
    for tests of expert math (kernels, verification) that need no model around them."""
    import torch

    from brahma._native import stable_hash64
    g = torch.Generator().manual_seed(stable_hash64(f"7:expert:{eid}") % (2**63 - 1))
    return {"gate": torch.randn(ffn, hidden, generator=g) / hidden ** 0.5,
            "up": torch.randn(ffn, hidden, generator=g) / hidden ** 0.5,
            "down": torch.randn(hidden, ffn, generator=g) / ffn ** 0.5 * 0.5}


def _byte_chars() -> list[str]:
    """GPT-2's byte-level alphabet: byte b's printable stand-in (tokenizers' ByteLevel)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    m = dict(zip(bs, cs))
    return [chr(m[b]) for b in range(256)]


def write_tokenizer(model_dir: str, vocab: int) -> None:
    """A byte-level BPE tokenizer (the kind every converted model uses, and the only kind the Rust
    tokenizer reads): ids 0..255 the bytes, no merges, then the special tokens; `vocab` must hold
    them all (VOCAB)."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    if vocab < 256 + len(SPECIAL):
        raise ValueError(f"a byte-level tokenizer needs {256 + len(SPECIAL)} ids, not {vocab}")
    t = Tokenizer(models.BPE({c: i for i, c in enumerate(_byte_chars())}, []))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens([AddedToken(w, special=True, normalized=False) for w in SPECIAL])
    fast = PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   unk_token="[UNK]", additional_special_tokens=["<|im_start|>"])
    d = os.path.join(model_dir, "tokenizer")
    fast.save_pretrained(d)
    with open(os.path.join(d, "chat_template.jinja"), "w") as f:
        f.write(TEMPLATE)


VOCAB = 256 + len(SPECIAL)       # the byte tokens and the special ones


def tiny(experts: int = 16, layers: int = 2, seed: int = 1, name: str = "Tiny MoE", vocab: int = 64,
         model_type: str = "qwen2_moe", qk_norm: str = "none", shared: bool = False, tied: bool = False,
         ffn: int = 16):
    """(Arch, dense, experts) of a random qwen2_moe-style model: hidden 32, top-2 routing, every layer MoE.
    qk_norm "none", "head" or "full"; shared adds a shared expert (ffn 24) and its gate; tied drops lm_head."""
    import torch

    from brahma.hfmoe import Arch
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2       # noqa: E731
    H, heads, kv, hd, F, S = 32, 4, 2, 8, ffn, 24
    a = Arch(model_type=model_type, hidden=H, layers=layers, heads=heads, kv_heads=kv, head_dim=hd, vocab=vocab,
             experts=experts, top_k=2, ffn=F, rms_eps=1e-6, router="softmax_topk", qk_norm=qk_norm, shared=shared,
             moe_layers=list(range(layers)), name=name)
    qn = (lambda n: 1 + r(n)) if qk_norm != "none" else (lambda n: None)     # noqa: E731
    blocks, ex = [], {}
    for l in range(layers):
        d = {"n1": 1 + r(H), "n2": 1 + r(H), "wq": r(heads * hd, H), "wk": r(kv * hd, H), "wv": r(kv * hd, H),
             "wo": r(H, heads * hd), "bq": r(heads * hd), "bk": r(kv * hd), "bv": r(kv * hd), "bo": None,
             "q_norm": qn(heads * hd if qk_norm == "full" else hd), "k_norm": qn(kv * hd if qk_norm == "full" else hd),
             "router": r(experts, H)}
        if shared:
            d["shared"] = {"gate": r(S, H), "up": r(S, H), "down": r(H, S)}
            d["shared_gate"] = r(1, H)
        blocks.append(d)
        for e in range(experts):
            ex[f"L{l}.E{e}"] = {"gate": r(F, H), "up": r(F, H), "down": r(H, F)}
    dense = {"embed": r(vocab, H), "norm": 1 + r(H), "inv_freq": 1.0 / (10000 ** (torch.arange(0, hd, 2) / hd)),
             "rope_scale": 1.0, "lm_head": None if tied else r(vocab, H), "layers": blocks}
    return a, dense, ex


def write_model(path, **kw) -> str:
    """tiny(**kw) as a converted model directory at `path` (created), with its tokenizer (a vocabulary
    of VOCAB unless given)."""
    from brahma import weights
    kw.setdefault("vocab", VOCAB)
    a, dense, experts = tiny(**kw)
    path = str(path)
    os.makedirs(os.path.join(path, "experts"))
    weights.write_dense(os.path.join(path, "dense.safetensors"), dense)
    for eid, w in experts.items():
        weights.write_expert(os.path.join(path, "experts", f"{eid}.safetensors"), w)
    with open(os.path.join(path, "arch.json"), "w") as f:
        json.dump(asdict(a), f)
    write_tokenizer(path, a.vocab)
    return path
