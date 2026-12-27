# SPDX-License-Identifier: AGPL-3.0-only
"""A smaller copy of a converted MoE model, fitted to one person's own text.

Each person leans on some of a model's experts and hardly touches others. `personalize` reads a sample of
their text (the chats saved on this machine, or files), and on this machine only:

1. scores every expert by how much it adds to the answers on that text: the size of its gated output,
   summed over the tokens routed to it. A count of tokens alone treats an expert that decides a word and
   one that barely moves it the same;
2. keeps each layer's best and leaves the rest out. The router's rows for them go too, so a token that
   would have used one takes its next choice;
3. retrains the kept experts with small low-rank changes (LoRA) to win back what that cost. The loss is
   the person's own next words plus the distance from the full model's answers. Attention, norms,
   embeddings and router stay frozen;
4. compares the copy with the full model on the person's newest text, which steps 1 to 3 never saw, and
   saves only when it passes. An earlier personal copy is replaced only by one that does better.

The result is an ordinary model directory with fewer experts a layer, renumbered from 0
(manifest.json "personal" has each layer's original numbers), so every engine and platform runs it as it is.
The source model is never changed: going back is using the source again. Experts whose weights did not
change are hard links to the source's files.

The copy holds what it learned from private text. It carries no release signature and is for its
owner's own machines: a mesh sends experts to the machines that host them.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Sequence

import torch
from torch.utils.checkpoint import checkpoint

from . import router_balance as rb
from . import weights
from .hfmoe import Arch, load

KEEP = 0.75                  # share of each layer's experts kept
BATCH, LR, RANK = 4, 1e-3, 8
CHUNK = 256                  # tokens a sequence
CONTEXT = 16                 # a sequence's first tokens are read but not scored: they have nothing to go on
MAX_LOSS_RISE_PCT = 2.0      # refuse to save a copy this much worse than the full model on held-out text
MIN_TRAIN, MIN_HOLD = 16, 8  # sequences
MAX_TRAIN, MAX_HOLD = 128, 32
HOLD_SHARE = 0.25
GGML = {"q8_0": 8, "q4_k": 12}       # stored formats experts can be written back in: ggml's type ids


class PersonalError(rb.RebalanceError):
    """No personal copy was saved: the model or the text does not allow one, or it failed its check."""


@dataclass
class Passage:
    """A sequence of token ids, and which of them are the text itself (not a chat template's words)."""
    ids: list[int]
    own: list[bool]


# -- the text ----------------------------------------------------------------------------------

def _chat_pieces(tok, messages: list[dict]) -> Iterable[tuple[str, bool]]:
    """A chat as the model is served it, cut into (text, is it a message's own words)."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages
            if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip()]
    if not msgs:
        return
    if not tok.chat_template:
        for m in msgs:
            yield m["content"] + "\n\n", True
        return
    text, at = tok.apply_chat_template(msgs, tokenize=False), 0
    for m in msgs:
        words = m["content"].strip()
        i = text.find(words, at)
        if i < 0:                       # the template rewrote it (a reply's reasoning cut out): not scored
            continue
        yield text[at:i], False
        yield words, True
        at = i + len(words)
    yield text[at:], False


def _sequences(tok, texts: Iterable[Iterable[tuple[str, bool]]], limit: int) -> list[Passage]:
    """`texts` one after another as sequences of CHUNK tokens, at most `limit`, those with nothing to
    score left out."""
    out: list[Passage] = []
    ids: list[int] = []
    own: list[bool] = []
    for pieces in texts:
        for text, is_own in pieces:
            t = tok(text, add_special_tokens=False)["input_ids"] if text else []
            ids += t
            own += [is_own] * len(t)
        while len(ids) >= CHUNK:
            if sum(own[CONTEXT:CHUNK]) >= CONTEXT:
                out.append(Passage(ids[:CHUNK], own[:CHUNK]))
                if len(out) == limit:
                    return out
            del ids[:CHUNK], own[:CHUNK]
    return out


def chat_text(tok, chats: list[dict]) -> tuple[list[Passage], list[Passage]]:
    """(train, held-out) sequences of saved chats: the newest quarter of the chats is held out, so the check
    is on what the person asked later. Both sides take the most recent chats first."""
    newest = sorted((c for c in chats if c.get("messages")), key=lambda c: c.get("updated") or 0, reverse=True)
    cut = max(1, round(len(newest) * HOLD_SHARE))

    def pieces(cs):
        return (_chat_pieces(tok, c["messages"]) for c in cs)
    return _sequences(tok, pieces(newest[cut:]), MAX_TRAIN), _sequences(tok, pieces(newest[:cut]), MAX_HOLD)


def file_text(tok, paths: Sequence[str]) -> tuple[list[Passage], list[Passage]]:
    """(train, held-out) sequences of text files, split as `brahma models rebalance` splits them."""
    train, hold = rb.load_text(tok, paths, chunk=CHUNK, max_chunks=MAX_TRAIN + MAX_HOLD)
    return [Passage(i, [True] * len(i)) for i in train], [Passage(i, [True] * len(i)) for i in hold]


def _batch(seqs: Sequence[Passage]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids [B, T], and as 0 or 1 which next tokens [B, T-1] count."""
    own = torch.tensor([s.own for s in seqs], dtype=torch.float32)
    own[:, :CONTEXT] = 0
    return torch.tensor([s.ids for s in seqs]), own[:, 1:]


# -- the experts -------------------------------------------------------------------------------

class Stored(Mapping):
    """A model directory's experts as FP32, read from their files each time they are asked for: a layer
    at a time is in memory, so a model larger than memory works."""

    def __init__(self, model_dir: str, arch: Arch):
        self.dir, self.ids, self.arch = os.path.join(model_dir, "experts"), arch.expert_ids, arch

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def __getitem__(self, eid: str) -> dict[str, torch.Tensor]:
        w = weights.read_expert(weights.expert_path(self.dir, eid), mmap=True)
        fmt = weights.stored_format(w)
        if fmt is None:
            return {k: w[k].float() for k in ("gate", "up", "down")}
        gu, down = (_unpack(fmt, w[n], n_cols) for n, n_cols in (("gate_up", self.arch.hidden), ("down", self.arch.ffn)))
        return {"gate": gu[:self.arch.ffn], "up": gu[self.arch.ffn:], "down": down}


def _ggml():
    from .kernels import native
    mod = native()
    if mod is None:
        raise PersonalError("this model's experts are stored in blocks, which needs brahma's native kernels")
    return mod


def _unpack(fmt: str, rows: torch.Tensor, n: int) -> torch.Tensor:
    raw = _ggml().ggml_dequantize(GGML[fmt], rows.contiguous().numpy(), rows.shape[0], n)
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).view(-1, n)


def _pack(fmt: str, w: torch.Tensor) -> torch.Tensor:
    raw = _ggml().ggml_quantize(GGML[fmt], w.contiguous().numpy(), *w.shape)
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(w.shape[0], -1)


class Kept(Mapping):
    """The kept experts under their new numbers, with their low-rank changes added in."""

    def __init__(self, source: Mapping, keep: dict[int, list[int]]):
        self.source = source
        self.old = {f"L{l}.E{i}": f"L{l}.E{e}" for l, es in keep.items() for i, e in enumerate(es)}
        self.delta: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}

    def __len__(self) -> int:
        return len(self.old)

    def __iter__(self):
        return iter(self.old)

    def __getitem__(self, eid: str) -> dict[str, torch.Tensor]:
        w = self.source[self.old[eid]]
        for k, (b, a) in self.delta.get(eid, {}).items():
            w[k] = w[k] + b @ a
        return w

    def changed(self, eid: str) -> bool:
        return any(bool(b.any()) for b, _ in self.delta.get(eid, {}).values())

    def add_deltas(self, arch: Arch, rank: int, seed: int) -> list[torch.Tensor]:
        """A zero change for every kept expert; returns what training may move."""
        g = torch.Generator().manual_seed(seed)
        h, f = arch.hidden, arch.ffn
        for eid in self.old:
            self.delta[eid] = {k: (torch.zeros(m, rank, requires_grad=True),
                                   (torch.randn(rank, n, generator=g) * (0.1 / rank ** 0.5)).requires_grad_(True))
                               for k, m, n in (("gate", f, h), ("up", f, h), ("down", h, f))}
        return [t for d in self.delta.values() for ba in d.values() for t in ba]


# -- choosing, training, checking ----------------------------------------------------------------

@torch.no_grad()
def importance(fwd: rb.Frozen, experts: Mapping, routers: dict[int, torch.Tensor],
               data: Sequence[Passage]) -> dict[int, torch.Tensor]:
    """{layer: how much each expert added to the answers on `data`}: the summed size of its gated outputs."""
    out = {l: torch.zeros(fwd.a.experts) for l in routers}

    def note(l: int, e: int, y: torch.Tensor) -> None:
        out[l][e] += y.norm(dim=-1).sum()

    def layer(*a):
        return rb.moe(*a, on_output=note)
    for i in range(0, len(data), BATCH):
        rb.forward(fwd, experts, routers, _batch(data[i:i + BATCH])[0], ffn_pass=layer)
    return out


def _logp(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, :-1].log_softmax(-1)


def _nll(logp: torch.Tensor, ids: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    return -(logp.gather(-1, ids[:, 1:, None]).squeeze(-1) * own).sum()


def _kl(ref: torch.Tensor, got: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
    return ((ref.exp() * (ref - got)).sum(-1) * own).sum()


def _checkpointed(*args) -> torch.Tensor:
    return checkpoint(rb.moe, *args, use_reentrant=False)


@torch.inference_mode(False)
@torch.enable_grad()
def retrain(full: tuple, small: tuple, data: Sequence[Passage], steps: int, seed: int,
            log: Callable[[str], None]) -> None:
    """Fit the kept experts' low-rank changes (small[1].delta) in place. `full` and `small` are each
    (Frozen, experts, routers). One layer's experts are in memory at a time: the backward pass
    works each layer out again."""
    params = small[1].add_deltas(small[0].a, RANK, seed)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 6) * 0.5 * (1 + math.cos(math.pi * i / steps)))
    rng, order = random.Random(seed), []
    for step in range(steps):
        while len(order) < BATCH:
            order += rng.sample(range(len(data)), len(data))
        ids, own = _batch([data[order.pop()] for _ in range(BATCH)])
        with torch.no_grad():
            ref = _logp(rb.forward(*full, ids))
        got = _logp(rb.forward(*small, ids, ffn_pass=_checkpointed))
        n = own.sum().clamp_min(1)
        nll, kl = _nll(got, ids, own) / n, _kl(ref, got, own) / n
        opt.zero_grad(set_to_none=True)
        (nll + kl).backward()
        opt.step()
        sched.step()
        if step % 10 == 0 or step == steps - 1:
            log(f"step {step + 1} of {steps}: loss {nll.item():.3f}, distance from the full model {kl.item():.3f}")
    for p in params:
        p.requires_grad_(False)


@torch.no_grad()
def compare(full: tuple, others: Sequence[tuple], data: Sequence[Passage]) -> list[dict[str, float]]:
    """The full model and each of `others` on `data`: loss (nats a token) on the real next token, and
    for the others the share of tokens where the likeliest next one is the full model's, in percent."""
    nll, same, n = [0.0] * (1 + len(others)), [0.0] * len(others), 0.0
    for i in range(0, len(data), BATCH):
        ids, own = _batch(data[i:i + BATCH])
        ref = _logp(rb.forward(*full, ids))
        nll[0] += _nll(ref, ids, own).item()
        n += own.sum().item()
        for j, m in enumerate(others):
            got = _logp(rb.forward(*m, ids))
            nll[j + 1] += _nll(got, ids, own).item()
            same[j] += ((ref.argmax(-1) == got.argmax(-1)) * own).sum().item()
    return [{"loss": nll[0] / n}] + [{"loss": a / n, "same_pct": 100 * s / n} for a, s in zip(nll[1:], same)]


# -- the model directory -------------------------------------------------------------------------

def carve(arch: Arch, dense: dict, keep: dict[int, list[int]]) -> tuple[Arch, dict]:
    """The model's arch and dense weights with only `keep`'s experts: {layer: their numbers, in order}."""
    n = {len(es) for es in keep.values()}
    if len(n) != 1:
        raise ValueError("every layer keeps the same number of experts")
    layers = []
    for l, p in enumerate(dense["layers"]):
        if l in keep:
            p = {**p, **{k: p[k][keep[l]] for k in ("router", "router_bias") if p.get(k) is not None}}
        layers.append(p)
    return replace(arch, experts=n.pop()), {**dense, "layers": layers}


def _link(src: str, dst: str) -> None:
    try:
        os.link(src, dst)
    except (OSError, AttributeError):       # another disk, or Android, which has no os.link
        shutil.copy2(src, dst)


def _write(model_dir: str, out: str, arch: Arch, dense: dict, experts: Kept, info: dict) -> None:
    """The personal model's directory, complete or not at all; one already at `out` is replaced."""
    tmp = out + ".part"                     # the model list skips .part and .old directories
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "experts"))
    shutil.copytree(os.path.join(model_dir, "tokenizer"), os.path.join(tmp, "tokenizer"))
    with open(os.path.join(model_dir, "arch.json")) as f:
        shape = json.load(f)
    with open(os.path.join(tmp, "arch.json"), "w") as f:
        json.dump({**shape, "experts": arch.experts, "name": f"{arch.name or info['source']} (personal)"}, f, indent=1)
    weights.write_dense(os.path.join(tmp, weights.DENSE_FILE), dense)
    for eid, old in experts.old.items():
        dst = weights.expert_path(os.path.join(tmp, "experts"), eid)
        if not experts.changed(eid):
            _link(weights.expert_path(os.path.join(model_dir, "experts"), old), dst)
            continue
        w = experts[eid]
        if arch.expert_dtype != "fp16":
            w = {"gate_up": _pack(arch.expert_dtype, torch.cat([w["gate"], w["up"]])),
                 "down": _pack(arch.expert_dtype, w["down"])}
        weights.write_expert(dst, w)
    with open(os.path.join(model_dir, "manifest.json")) as f:
        manifest = json.load(f)
    manifest.pop("verification", None)      # it checked the source's outputs, which this model changes
    if plan := manifest.get("plan"):        # the app reads a model's sizes here
        plan.pop("mesh", None)
        plan["expert_nodes"] = len(experts)
        plan["experts_total_gb"] = round(info["expert_bytes"][1] / 2**30, 2)
    manifest["personal"] = info
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    old = out + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(out):
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)


def _runnable(arch: Arch, dense: dict, experts: Mapping) -> tuple[rb.Frozen, Mapping, dict[int, torch.Tensor]]:
    """What rb.forward takes: the frozen part, the experts and the routers."""
    return rb.Frozen(arch, dense), experts, \
        {l: dense["layers"][l]["router"].float() for l in rb.router_layers(arch, dense)}


def _source_of(model_dir: str) -> str | None:
    """The source a personal copy records; None for any other directory."""
    try:
        with open(os.path.join(model_dir, "manifest.json")) as f:
            return json.load(f).get("personal", {}).get("source")
    except (OSError, ValueError):
        return None


def _bytes(model_dir: str) -> int:
    return sum(e.stat().st_size for e in os.scandir(os.path.join(model_dir, "experts")))


def personalize(model_dir: str, out: str, train: Sequence[Passage], hold: Sequence[Passage], keep: float = KEEP,
                steps: int | None = None, max_loss_rise: float = MAX_LOSS_RISE_PCT, seed: int = 0,
                log: Callable[[str], None] = lambda _m: None) -> dict:
    """Make `out` from `model_dir` and return its record (manifest.json "personal"). `steps` is one pass over
    `train` unless given: a second pass memorized the text and did no better on later chats. Raises
    PersonalError, leaving `out` as it was, when the copy fails its check on `hold` or does no better than
    the personal copy already at `out`."""
    name = os.path.basename(os.path.abspath(model_dir))
    if os.path.abspath(out) == os.path.abspath(model_dir):
        raise PersonalError("the personal copy needs a directory of its own")
    if os.path.exists(out) and _source_of(out) != name:
        raise PersonalError(f"{out} exists and is not a personal copy of {name}")
    if len(train) < MIN_TRAIN or len(hold) < MIN_HOLD:
        raise PersonalError(f"not enough text: {len(train)} passages of {CHUNK} tokens to learn from and {len(hold)} to "
                            f"check on, {MIN_TRAIN} and {MIN_HOLD} are needed")
    rb.check_family(model_dir, "a personal copy")
    arch, dense = load(model_dir)
    full = _runnable(arch, dense, Stored(model_dir, arch))
    routed = sorted(full[2])
    if not routed or arch.ergo_layout:
        raise PersonalError(f"a personal copy is not built for {arch.model_type} models yet")
    if arch.expert_dtype != "fp16" and arch.expert_dtype not in GGML:
        raise PersonalError(f"experts stored as {arch.expert_dtype} cannot be retrained yet")
    n = math.ceil(arch.experts * keep)
    if not arch.top_k <= n <= arch.experts:
        raise PersonalError(f"this model uses {arch.top_k} of its {arch.experts} experts for every token: keep "
                            f"between {arch.top_k / arch.experts:.2f} and 1")
    size = _bytes(model_dir)
    if (free := shutil.disk_usage(os.path.dirname(os.path.abspath(out))).free) < size * n / arch.experts:
        raise PersonalError(f"the copy needs {size * n / arch.experts / 1e9:.1f} GB of disk, {free / 1e9:.1f} GB is free")
    # The low-rank changes with their gradients and the optimizer's two averages, a batch's next-word
    # probabilities (the full model's, the copy's and what the loss makes of them), and the dense weights.
    deltas = len(routed) * n * RANK * 3 * (arch.hidden + arch.ffn) * 4
    words = BATCH * CHUNK * arch.vocab * 4
    rb.check_memory(4 * deltas + 6 * words + 2 * os.path.getsize(os.path.join(model_dir, weights.DENSE_FILE)), "this model")

    steps = math.ceil(len(train) / BATCH) if steps is None else steps

    t0 = time.perf_counter()
    log(f"Reading how {name} answers on {len(train)} passages ...")
    score = importance(*full, train)
    kept = {l: sorted(s.topk(n).indices.tolist()) for l, s in score.items()}
    small_arch, small_dense = carve(arch, dense, kept)
    experts = Kept(full[1], kept)
    small = _runnable(small_arch, small_dense, experts)
    log(f"Keeping {n} of {arch.experts} experts a layer and retraining them ...")
    cut = compare(full, [small], hold)[1]
    if steps:
        retrain(full, small, train, steps, seed, log)
    before = []
    if os.path.exists(out):
        old = load(out)
        before = [_runnable(*old, Stored(out, old[0]))]
    was, now, *last = compare(full, [small, *before], hold)
    rise = 100 * (now["loss"] / was["loss"] - 1)
    info = {"source": name, "experts": [arch.experts, n], "kept": {str(l): es for l, es in kept.items()},
            "steps": steps, "passages": [len(train), len(hold)],
            "loss": {"full": round(was["loss"], 4), "cut": round(cut["loss"], 4), "personal": round(now["loss"], 4)},
            "loss_rise_pct": round(rise, 2), "same_next_word_pct": round(now["same_pct"], 1),
            "expert_bytes": [size, round(size * n / arch.experts)], "seconds": round(time.perf_counter() - t0)}
    if rise > max_loss_rise:
        raise PersonalError(f"on your newest text the copy is {rise:.1f}% worse than {name}, over the {max_loss_rise:g}% "
                            f"limit; nothing saved. Keep more of its experts (--keep {(1 + n / arch.experts) / 2:.3g}) or give it more text")
    if last and now["loss"] >= last[0]["loss"]:
        raise PersonalError(f"the personal copy you have does as well on your newest text (loss {last[0]['loss']:.3f}, the "
                            f"new one {now['loss']:.3f}); it stays")
    _write(model_dir, out, small_arch, small_dense, experts, info)
    return info
