# SPDX-License-Identifier: AGPL-3.0-only
"""Retrain a converted MoE model's router so its tokens spread more evenly across the experts.

A trained MoE can lean on a few experts: in Granite 3.1 1B-A400M some experts fire on every token
of a layer and others on under 2%. On a mesh the hot experts set the pace of the machines that host
them. This module fine-tunes only the router matrices, one per MoE layer, with two terms:

    loss = KL(original model's next-token distribution || this model's) + alpha * L_balance

    L_balance = N * sum_i f_i * P_i      (Switch Transformer; averaged over the MoE layers)

f_i is the share of top-k picks that went to expert i and P_i is the mean router probability of
expert i. f_i comes from a hard choice, so it carries no gradient: each expert's probability is
pushed down in proportion to how overloaded it is. L_balance is 1 when tokens are spread evenly.

Every other weight (experts, attention, norms, embeddings, LM head) is frozen, so a rebalanced
model differs from its source only in the router tensors of dense.safetensors. The source model
is never changed; `save` writes a new model directory that links the source's expert files.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import math
import shutil
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from . import osplat, weights
from .hfmoe import (HYBRID_TYPES, QWEN4_TYPES, V4_TYPES, Arch, _rotate_half, ffn, group_rows, load, rmsnorm,
                    shift_norms, swiglu)

Batch = Sequence[Sequence[int]]

# Granite 3.1 1B-A400M, 200 steps on 256 chunks of 128 tokens, scored on 127 held-out chunks: balance
# (N * sum f^2) 1.478 -> 1.322, effective experts 25.6 -> 27.7 of 32, loss on the real next token
# 2.476 -> 2.496 nats (0.8% worse), 91.6% of top-1 tokens unchanged.
ALPHA, STEPS, LR = 1.0, 200, 0.002
CHUNK = 128                  # tokens per training sequence
MAX_NLL_RISE_PCT = 1.0       # refuse to save a model this much worse on held-out text
MIN_TRAIN, MIN_HOLD = 32, 8  # chunks
TEXT_EXT = (".txt", ".md", ".rst", ".py", ".js", ".ts", ".json", ".html", ".csv", ".tex", ".log")


class RebalanceError(ValueError):
    """The model cannot be rebalanced, or the result failed its accuracy check (nothing saved)."""


def select(a: Arch, logits: torch.Tensor, bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's experts and gates from its router logits, as the engine routes them."""
    if a.router == "topk_softmax":
        vals, idx = logits.topk(a.top_k, dim=-1)
        return idx, vals.softmax(-1)
    if a.router == "sigmoid_bias":
        s = torch.sigmoid(logits)
        if bias is not None:
            s = s + bias
        vals, idx = s.topk(a.top_k, dim=-1)
        raw_sigmoids = torch.sigmoid(logits)
        gates = raw_sigmoids.gather(-1, idx)
        if a.norm_topk:
            gates = gates / gates.sum(-1, keepdim=True)
        return idx, gates * a.routed_scale
    probs = logits.softmax(-1)
    vals, idx = probs.topk(a.top_k, dim=-1)
    if a.norm_topk:
        vals = vals / vals.sum(-1, keepdim=True)
    return idx, vals


def balance_loss(logits: torch.Tensor, idx: torch.Tensor, experts: int) -> torch.Tensor:
    """N * sum_i f_i * P_i over one layer's rows: 1 when the picks and probabilities are even."""
    picks = torch.bincount(idx.reshape(-1), minlength=experts).to(logits.dtype)
    f = picks / picks.sum()
    return experts * (f.detach() * logits.softmax(-1).mean(0)).sum()


def router_layers(arch: Arch, dense: dict) -> list[int]:
    return [l for l, p in enumerate(dense["layers"]) if "router" in p]


class Frozen:
    """The frozen part of the model a router trains against, in FP32 torch so it carries gradients
    (the serving engine is Rust and has none). Plain attention layers only: hybrid models are
    refused before one is built. Ergo models use their own forward pass."""

    def __init__(self, a: Arch, dense: dict):
        self.a = a
        self.d = shift_norms(dense, a.norm_shift) if a.norm_shift else dense
        self.lm_head = self.d["lm_head"] if self.d["lm_head"] is not None else self.d["embed"]

    def rope(self, T: int) -> tuple[torch.Tensor, torch.Tensor]:
        """cos and sin for positions 0..T-1: [T, 1, rotary dims]."""
        freqs = torch.outer(torch.arange(T, dtype=torch.float32), self.d["inv_freq"])
        emb = torch.cat((freqs, freqs), -1)
        s = self.d["rope_scale"]
        return (emb.cos() * s).unsqueeze(1), (emb.sin() * s).unsqueeze(1)

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        r = self.a.rotary_dim
        if not r or r == x.shape[-1]:
            return x * cos + _rotate_half(x) * sin
        xr = x[..., :r]
        return torch.cat([xr * cos + _rotate_half(xr) * sin, x[..., r:]], -1)

    def qkv(self, l: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Queries, keys and values of x's rows at their rotary positions: [n, heads | kv_heads, head_dim]."""
        a, p = self.a, self.d["layers"][l]
        n = x.shape[0]
        q, k, v = (F.linear(x, p[w], p.get("b" + w[1:])) for w in ("wq", "wk", "wv"))
        if a.qk_norm == "full":
            q, k = rmsnorm(q, p["q_norm"], a.rms_eps), rmsnorm(k, p["k_norm"], a.rms_eps)
        if a.clip_qkv:
            q, k, v = (t.clamp(-a.clip_qkv, a.clip_qkv) for t in (q, k, v))
        q, k, v = q.view(n, a.heads, a.head_dim), k.view(n, a.kv_heads, a.head_dim), v.view(n, a.kv_heads, a.head_dim)
        if a.qk_norm == "head":
            q, k = rmsnorm(q, p["q_norm"], a.rms_eps), rmsnorm(k, p["k_norm"], a.rms_eps)
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin), v

    @property
    def scale(self) -> float:
        a = self.a
        return a.attn_scale if a.attn_scale is not None else 1 / math.sqrt(a.head_dim)


def moe(fwd: Frozen, l: int, experts: Mapping[str, dict], router: torch.Tensor, x: torch.Tensor,
        on_route: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
        on_output: Callable[[int, int, torch.Tensor], None] | None = None) -> torch.Tensor:
    """Layer l's mixture of experts on rows x. `on_output(layer, expert, its gated outputs)`."""
    a, p = fwd.a, fwd.d["layers"][l]
    logits = x @ router.T
    idx, gates = select(a, logits, p.get("router_bias"))
    if on_route is not None:
        on_route(l, logits, idx)
    g = group_rows(idx, a.experts)
    outs = {e: swiglu(experts[f"L{l}.E{e}"], x[r]) for e, r in g.rows.items()}
    if on_output is not None:
        for e, r in g.rows.items():
            on_output(l, e, outs[e] * gates[r][idx[r] == e].unsqueeze(-1))
    y = g.combine(outs, gates, x)
    if "shared" in p:
        y = y + torch.sigmoid(x @ p["shared_gate"].T) * swiglu(p["shared"], x)
    return y


def forward(fwd: Frozen, experts: Mapping[str, dict], routers: dict[int, torch.Tensor], ids: torch.Tensor,
            on_route: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None,
            ffn_pass: Callable[..., torch.Tensor] = moe) -> torch.Tensor:
    """Logits at every position of [B, T] token ids, differentiable in `routers` and in the experts'
    weights: the model's prompt pass with a batch dimension. `on_route(layer, logits, idx)`. `ffn_pass`
    stands in for `moe` (personal.py wraps it)."""
    if fwd.a.ergo_layout:
        return _forward_ergo(fwd, experts, routers, ids, on_route)
    a, d = fwd.a, fwd.d
    B, T = ids.shape
    n = B * T
    h = d["embed"][ids.reshape(-1)] * a.emb_mult
    cos, sin = fwd.rope(T)
    cos, sin = cos.repeat(B, 1, 1), sin.repeat(B, 1, 1)
    for l, p in enumerate(d["layers"]):
        q, k, v = fwd.qkv(l, rmsnorm(h, p["n1"], a.rms_eps), cos, sin)
        out = F.scaled_dot_product_attention(
            q.view(B, T, a.heads, a.head_dim).transpose(1, 2), k.view(B, T, a.kv_heads, a.head_dim).transpose(1, 2),
            v.view(B, T, a.kv_heads, a.head_dim).transpose(1, 2), is_causal=True, scale=fwd.scale,
            enable_gqa=a.heads > a.kv_heads).transpose(1, 2)
        h = h + F.linear(out.reshape(n, a.heads * a.head_dim), p["wo"], p.get("bo")) * a.resid_mult
        x = rmsnorm(h, p["n2"], a.rms_eps)
        if "mlp" in p:
            y = swiglu(p["mlp"], x)
        else:
            y = ffn_pass(fwd, l, experts, routers[l], x, on_route)
        h = h + y * a.resid_mult
    return (rmsnorm(h, d["norm"], a.rms_eps) @ fwd.lm_head.T / a.logits_div).view(B, T, -1)


def load_experts(model_dir: str, arch: Arch) -> dict:
    """Every expert's weights as FP32 tensors (frozen)."""
    out = {}
    for eid in arch.expert_ids:
        w = weights.read_expert(weights.expert_path(os.path.join(model_dir, "experts"), eid))
        if arch.ergo_layout:
            out[eid] = {"up": w["up"].float(), "down": w["down"].float(), "norm": w["norm"].float(), "eps": float(w["eps"])}
        else:
            out[eid] = {k: w[k].float() for k in ("gate", "up", "down")}
    return out


@dataclass
class Evaluation:
    """Balance and fidelity on held-out text. `even` is the share of tokens an expert would get."""
    tokens: int
    even_pct: float
    effective_experts: float        # mean over layers of exp(entropy of the picks)
    effective_min: float
    hottest_pct: float              # mean over layers of the hottest expert's share of tokens
    hottest_max_pct: float
    balance: float                  # N * sum f^2, 1 when even
    nll: float                      # nats per token on the real next token
    nll_source: float
    top1_agreement: float           # with the source model
    kl: float                       # KL(source || this), nats per token
    picks: list = field(default_factory=list, repr=False)


@torch.no_grad()
def evaluate(fwd: Frozen, experts: dict, source: dict, routers: dict, data: Batch, batch: int = 8) -> Evaluation:
    a = fwd.a
    layers = len(source)
    index = {l: i for i, l in enumerate(sorted(source))}
    picks = torch.zeros(layers, a.experts)
    nll = nll0 = kl = agree = 0.0
    count = 0

    def note(l, _logits, idx):
        picks[index[l]] += torch.bincount(idx.reshape(-1), minlength=a.experts).float()
    for i in range(0, len(data), batch):
        ids = torch.tensor(data[i:i + batch])
        ref = forward(fwd, experts, source, ids)[:, :-1].log_softmax(-1)
        got = forward(fwd, experts, routers, ids, note)[:, :-1].log_softmax(-1)
        tgt = ids[:, 1:]
        nll += float(-got.gather(-1, tgt.unsqueeze(-1)).sum())
        nll0 += float(-ref.gather(-1, tgt.unsqueeze(-1)).sum())
        kl += float((ref.exp() * (ref - got)).sum())
        agree += float((ref.argmax(-1) == got.argmax(-1)).sum())
        count += tgt.numel()
    f = picks / picks.sum(1, keepdim=True)
    eff = (-(f.clamp_min(1e-12).log() * f).sum(1)).exp()
    hot = f.max(1).values * a.top_k * 100
    return Evaluation(tokens=count, even_pct=100 * a.top_k / a.experts, effective_experts=float(eff.mean()),
                      effective_min=float(eff.min()), hottest_pct=float(hot.mean()), hottest_max_pct=float(hot.max()),
                      balance=float((f * f).sum(1).mean() * a.experts), nll=nll / count, nll_source=nll0 / count,
                      top1_agreement=agree / count, kl=kl / count, picks=picks.tolist())


def _forward_ergo(fwd: Frozen, experts: dict, routers: dict[int, torch.Tensor], ids: torch.Tensor,
            on_route: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None) -> torch.Tensor:
    """Ergo layout forward pass: embedding, q/k norm, global/sliding attention, gated joins, dense/MoE FFN."""
    a, d = fwd.a, fwd.d
    B, T = ids.shape
    n = B * T
    h = d["embed"][ids.reshape(-1)] * a.emb_mult
    h = h.view(B, T, -1)
    cos, sin = None, None
    if not a.rotary_dim or a.rotary_dim == h.shape[-1]:
        freqs = torch.outer(torch.arange(T, dtype=torch.float64), d["inv_freq"])
        emb = torch.cat((freqs, freqs), -1)
        s = float(d["rope_scale"])
        cos = (emb.cos() * s).unsqueeze(1).float()
        sin = (emb.sin() * s).unsqueeze(1).float()
    for l, p in enumerate(d["layers"]):
        x = rmsnorm(h, p["n1"], a.rms_eps)
        q = (x @ p["wq"].T).view(B, T, a.heads, a.head_dim)
        k = (x @ p["wk"].T).view(B, T, a.kv_heads, a.head_dim)
        v = (x @ p["wv"].T).view(B, T, a.kv_heads, a.head_dim)
        if a.qk_norm == "head":
            q = rmsnorm(q.view(B * T, a.heads, a.head_dim), p["q_norm"], a.rms_eps).view(B, T, a.heads, a.head_dim)
            k = rmsnorm(k.view(B * T, a.kv_heads, a.head_dim), p["k_norm"], a.rms_eps).view(B, T, a.kv_heads, a.head_dim)
        if a.is_global(l):
            if a.global_qk_scale is not None:
                q = q * math.sqrt(a.global_qk_scale)
                k = k * math.sqrt(a.global_qk_scale)
        else:
            if a.rotary_dim and a.rotary_dim != h.shape[-1]:
                r = a.rotary_dim
                q_r, k_r = q[..., :r], k[..., :r]
                q_r = q_r * cos[:T] + _rotate_half(q_r) * sin[:T]
                k_r = k_r * cos[:T] + _rotate_half(k_r) * sin[:T]
                q = torch.cat([q_r, q[..., r:]], -1)
                k = torch.cat([k_r, k[..., r:]], -1)
            else:
                q = q * cos[:T] + _rotate_half(q) * sin[:T]
                k = k * cos[:T] + _rotate_half(k) * sin[:T]
        w = a.window_of(l)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        if w != 0:
            mask = mask & (torch.arange(T).unsqueeze(0) - torch.arange(T).unsqueeze(1) < w)
        mask = mask.unsqueeze(0).unsqueeze(0)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=False, scale=fwd.scale, attn_mask=mask, enable_gqa=a.heads > a.kv_heads
        ).transpose(1, 2)
        y = (out.reshape(n, a.heads * a.head_dim) @ p["wo"].T).view(B, T, -1)
        y = rmsnorm(y, p["post_attn"], a.rms_eps)
        g = torch.sigmoid(p["gate_attn"])
        h = g * y + torch.sqrt(1 + g) * torch.exp(-0.5 * F.softplus(p["gate_attn"])) * h
        x = rmsnorm(h, p["n2"], a.rms_eps)
        if "mlp" in p:
            y = ffn(p["mlp"], x, a.rms_eps)
        else:
            logits = x @ routers[l].T
            idx, gates = select(a, logits, p.get("router_bias"))
            if on_route is not None:
                on_route(l, logits, idx)
            g_rows = group_rows(idx, a.experts)
            y = g_rows.combine({e: ffn(experts[f"L{l}.E{e}"], x[r], a.rms_eps) for e, r in g_rows.rows.items()}, gates, x)
            if "shared" in p:
                y = y + ffn(p["shared"], x, a.rms_eps)
        y = rmsnorm(y, p["post_ffn"], a.rms_eps)
        g_ffn = torch.sigmoid(p["gate_ffn"])
        h = g_ffn * y + torch.sqrt(1 + g_ffn) * torch.exp(-0.5 * F.softplus(p["gate_ffn"])) * h
    return (rmsnorm(h, d["norm"], a.rms_eps) @ fwd.lm_head.T / a.logits_div).view(B, T, -1)


@torch.inference_mode(False)
@torch.enable_grad()
def train(fwd: Frozen, experts: dict, data: Batch, alpha: float = ALPHA, steps: int = STEPS, batch: int = 4,
          lr: float = LR, seed: int = 0, log: Callable[[str], None] | None = None) -> dict[int, torch.Tensor]:
    """New router matrices {layer: [experts, hidden]}. `lr` is relative to the routers' weight scale:
    at 0.01 the routers drifted (6% of top-1 tokens changed on Granite for almost no balance)."""
    source = {l: fwd.d["layers"][l]["router"].float() for l in router_layers(fwd.a, fwd.d)}
    routers = {l: w.clone().requires_grad_(True) for l, w in source.items()}
    scale = float(torch.cat([w.reshape(-1) for w in source.values()]).std())
    opt = torch.optim.Adam(list(routers.values()), lr=lr * scale)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = random.Random(seed)
    for step in range(steps):
        ids = torch.tensor(rng.sample(list(data), min(batch, len(data))))
        with torch.no_grad():
            target = forward(fwd, experts, source, ids).log_softmax(-1)
        terms: list[torch.Tensor] = []
        got = forward(fwd, experts, routers, ids,
                      lambda _l, logits, idx: terms.append(balance_loss(logits, idx, fwd.a.experts))).log_softmax(-1)
        kd = (target.exp() * (target - got)).sum(-1).mean()
        bal = torch.stack(terms).mean()
        loss = kd + alpha * bal
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if log and (step % 25 == 0 or step == steps - 1):
            log(f"step {step}: kl {kd.item():.4f} balance {bal.item():.4f}")
    return {l: w.detach() for l, w in routers.items()}


def save(model_dir: str, out: str, routers: dict[int, torch.Tensor], info: dict) -> None:
    """A new model directory: the source's files with new router tensors in dense.safetensors. Expert
    files are hard-linked (same bytes, no second copy). The source model is not touched, and a
    signed release file is not carried over: this is a different model."""
    if os.path.abspath(out) == os.path.abspath(model_dir):
        raise ValueError("refusing to overwrite the source model")
    if os.path.exists(out):
        raise FileExistsError(out)
    _arch, dense = load(model_dir)
    for l, w in routers.items():
        if dense["layers"][l]["router"].shape != w.shape:
            raise ValueError(f"layer {l}: router shape changed")
        dense["layers"][l]["router"] = w.float()
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "experts"))
    shutil.copytree(os.path.join(model_dir, "tokenizer"), os.path.join(tmp, "tokenizer"))
    shutil.copy2(os.path.join(model_dir, "arch.json"), os.path.join(tmp, "arch.json"))
    src = os.path.join(model_dir, "experts")
    for name in os.listdir(src):
        if name.endswith(weights.EXPERT_EXT):
            try:
                os.link(os.path.join(src, name), os.path.join(tmp, "experts", name))
            except (OSError, AttributeError):       # Android has no os.link
                shutil.copy2(os.path.join(src, name), os.path.join(tmp, "experts", name))
    weights.write_dense(os.path.join(tmp, weights.DENSE_FILE), dense)
    with open(os.path.join(model_dir, "manifest.json")) as f:
        manifest = json.load(f)
    manifest.pop("verification", None)      # it checked the source's outputs, which this model changes
    manifest["router_balance"] = {"source": os.path.basename(os.path.abspath(model_dir)), **info}
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, out)


def text_files(paths: Sequence[str]) -> list[str]:
    """Text files under `paths` (files, or directories walked in sorted order, hidden ones skipped)."""
    out: list[str] = []
    for path in paths:
        if os.path.isfile(path):
            out.append(path)
        elif os.path.isdir(path):
            for root, dirs, names in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                out += [os.path.join(root, n) for n in sorted(names)
                        if not n.startswith(".") and n.lower().endswith(TEXT_EXT)]
        else:
            raise RebalanceError(f"{path}: no such file or directory")
    return out


def load_text(tok, paths: Sequence[str], chunk: int = CHUNK, max_per_file: int = 8,
              max_chunks: int = 512) -> tuple[list[list[int]], list[list[int]]]:
    """(train, held-out) token chunks. A whole file goes to one side (one file in four is held out),
    so the check runs on text the training never saw; with under four files, each file's last
    quarter is held out instead."""
    files = text_files(paths)
    train: list[list[int]] = []
    hold: list[list[int]] = []
    by_file = len(files) >= 4
    for f in files:
        if len(train) + len(hold) >= max_chunks:
            break
        with open(f, "rb") as fh:
            raw = fh.read(256 * 1024)
        if b"\0" in raw:
            continue
        ids = tok(raw.decode("utf-8", "ignore"), add_special_tokens=False)["input_ids"]
        parts = [ids[i:i + chunk] for i in range(0, len(ids) - chunk + 1, chunk)][:max_per_file if by_file else None]
        if by_file:
            side = hold if int(hashlib.sha256(os.path.basename(f).encode()).hexdigest(), 16) % 4 == 0 else train
            side.extend(parts)
        else:
            cut = len(parts) - max(1, len(parts) // 4) if parts else 0
            train.extend(parts[:cut])
            hold.extend(parts[cut:])
    return train, hold


def check_memory(need: int, what: str) -> None:
    """Refuse training that would not fit in this machine's memory."""
    try:
        ram = osplat.win_memory()[0] if osplat.WINDOWS else os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, TypeError):    # TypeError: win_memory() could not tell
        return
    if need > 0.8 * ram:
        raise RebalanceError(f"training needs about {need / 2**30:.1f} GB for {what}; this machine has "
                             f"{ram / 2**30:.1f} GB")


def check_family(model_dir: str, what: str) -> None:
    """Refuse a model whose layers are not the plain attention `forward` runs, before loading it."""
    try:
        with open(os.path.join(model_dir, "arch.json")) as f:
            mt = json.load(f).get("model_type")
    except FileNotFoundError:
        return                                      # load() says what is missing
    if mt in HYBRID_TYPES | QWEN4_TYPES | V4_TYPES:
        raise RebalanceError(f"{what} is not built for {mt} models yet")


def rebalance(model_dir: str, out: str, train_data: Batch, hold_data: Batch, alpha: float = ALPHA, steps: int = STEPS,
              lr: float = LR, max_nll_rise: float = MAX_NLL_RISE_PCT, seed: int = 0,
              log: Callable[[str], None] = lambda _m: None) -> dict:
    """Train, check on held-out text and save to `out`. Saves only if the balance improved and the loss
    on the real next token rose by at most `max_nll_rise` percent; else raises RebalanceError."""
    if os.path.exists(out):
        raise FileExistsError(out)
    if len(train_data) < MIN_TRAIN or len(hold_data) < MIN_HOLD:
        raise RebalanceError(f"need at least {MIN_TRAIN} training and {MIN_HOLD} held-out chunks of text, got "
                             f"{len(train_data)} and {len(hold_data)}: give it more text")
    check_family(model_dir, "router rebalancing")
    arch, dense = load(model_dir)

    if not router_layers(arch, dense):
        raise RebalanceError("this model has no expert router to rebalance")
    src = os.path.join(model_dir, "experts")            # training holds every expert in FP32
    check_memory(2 * sum(e.stat().st_size for e in os.scandir(src) if e.name.endswith(weights.EXPERT_EXT)), "the experts")
    fwd = Frozen(arch, dense)
    experts = load_experts(model_dir, arch)
    source = {l: dense["layers"][l]["router"].float() for l in router_layers(arch, dense)}
    before = evaluate(fwd, experts, source, source, hold_data)
    routers = train(fwd, experts, train_data, alpha=alpha, steps=steps, lr=lr, seed=seed, log=log)
    after = evaluate(fwd, experts, source, routers, hold_data)
    rise = 100 * (after.nll / before.nll - 1)
    report = {"alpha": alpha, "steps": steps, "held_out_tokens": after.tokens,
              "balance": [round(before.balance, 4), round(after.balance, 4)],
              "effective_experts": [round(before.effective_experts, 2), round(after.effective_experts, 2)],
              "hottest_expert_pct": [round(before.hottest_pct, 1), round(after.hottest_pct, 1)],
              "nll": [round(before.nll, 4), round(after.nll, 4)], "nll_rise_pct": round(rise, 2),
              "top1_unchanged_pct": round(100 * after.top1_agreement, 1)}
    if after.balance >= before.balance:
        raise RebalanceError(f"the balance did not improve; nothing saved: {json.dumps(report)}")
    if rise > max_nll_rise:
        raise RebalanceError(f"held-out loss rose {rise:.2f}%, over the {max_nll_rise}% limit; nothing saved "
                             f"(try a smaller --alpha): {json.dumps(report)}")
    save(model_dir, out, routers, report)
    return report
