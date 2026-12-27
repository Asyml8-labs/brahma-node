# SPDX-License-Identifier: AGPL-3.0-only
"""Model variants as small overlays on one converted base, chosen per request.

A community weight edit (a llama.cpp LoRA, or a projection edit; see lora_delta) can be merged into
a full converted copy (the converter's `brahma-convert convert --lora`), or kept as an overlay that an engine applies
at run time on top of the stock model, so one base in memory serves every variant. This module
writes and reads that overlay and holds the reference math an engine must match.

An overlay directory:

  overlay.safetensors  factors keyed by `<target>.<part>`
  overlay.json         {"format": FORMAT, "name", "base", "source": {path, sha256, kind}, "targets":
                        {target: {"op", "rank", "experts"}}}
  release.json         optional: verify.sign_overlay, the signed release format with no experts, the
                       two files above, and "base", the digest of the base model's release

Targets are the converted model's names: `layers/<l>/<w>` for a token-node matrix (wo, wout,
shared/<gate|up|down>, mlp/<gate|up|down>) and `experts/<l>/<gate|up|down>` for one weight of every
routed expert in layer l. Weights are [out, in], y = W x. Two ops:

  lowrank  `.a` [r, in], `.b` [out, r], the scale folded into b:  y += b (a x),  W' = W + b a
  project  `.u` [out, k] orthonormal, `.s` [1] or [k]:            y -= u (s ∘ uᵀ y), W' = W - u diag(s) uᵀ W

For an expert stack the factors carry a leading expert axis ([E, r, in], [E, out, r]; `.u` is
shared by all experts) and expert L<l>.E<e> uses row e. `project` acts on the output only, so an
engine needs no base weights to apply it. The Rust engine (native/engine/src/edit.rs) runs overlays
whose targets are all projections of the matrices that write a layer's output (wo, wout, down)."""
from __future__ import annotations

import json
import os
import re

import torch

from .lora_delta import LoraDelta, ProjectionEdit, load_edit
from .overlayfiles import OVERLAY_FILE, OVERLAY_JSON, base_digest

FORMAT = "brahma-overlay-v1"
_DENSE = [(re.compile(r"^model\.layers\.(\d+)\.self_attn\.o_proj\.weight$"), "wo"),
          (re.compile(r"^model\.layers\.(\d+)\.linear_attn\.out_proj\.weight$"), "wout"),
          (re.compile(r"^model\.layers\.(\d+)\.mlp\.shared_expert\.(gate|up|down)_proj\.weight$"), "shared/{}"),
          (re.compile(r"^model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.weight$"), "mlp/{}")]
_EXPERTS = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(gate|up|down)_proj$")


def target_of(key: str) -> str:
    """The converted model's name for a checkpoint tensor an edit touches."""
    if m := _EXPERTS.match(key):
        return f"experts/{m[1]}/{m[2]}"
    for rx, name in _DENSE:
        if m := rx.match(key):
            return f"layers/{m[1]}/" + name.format(*m.groups()[1:])
    raise ValueError(f"{key}: no overlay target for this tensor")


def from_edit(edit) -> tuple[dict, dict]:
    """(tensors, targets) for an edit: factors keyed `<target>.<part>`, and per target its op."""
    tensors, targets = {}, {}
    for key, payload in [*edit.dense.items(), *edit.experts.items()]:
        t, experts = target_of(key), key in edit.experts
        if isinstance(edit, LoraDelta):
            b, a, s = payload
            tensors[t + ".a"], tensors[t + ".b"] = a.half(), (s * b).half()
            targets[t] = {"op": "lowrank", "rank": a.shape[-2], "experts": experts}
        elif isinstance(edit, ProjectionEdit):
            u, s = payload
            tensors[t + ".u"], tensors[t + ".s"] = u.float(), s.float()
            targets[t] = {"op": "project", "rank": u.shape[1], "experts": experts}
        else:
            raise TypeError(f"{type(edit).__name__}: not an overlay source")
    return tensors, targets


def write(edit_path: str, out: str, base: str | None = None, name: str | None = None) -> dict:
    """Write the overlay for the edit at `edit_path`. With `base` (a converted model directory) every
    target is checked against the base's shapes and the overlay records the base's digest."""
    from safetensors.torch import save_file
    edit = load_edit(edit_path, _v_heads(base) if base else None)
    tensors, targets = from_edit(edit)
    meta = {"format": FORMAT, "name": name or os.path.basename(os.path.abspath(out)), "base": None,
            "source": {k: v for k, v in edit.record().items() if k != "tensors"}, "targets": targets}
    if base:
        _check_shapes(base, tensors, targets)
        meta["base"] = base_digest(base)
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(out, OVERLAY_FILE),
              metadata={"format": FORMAT})
    with open(os.path.join(out, OVERLAY_JSON), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    return meta


def _v_heads(base: str) -> tuple[int, int]:
    from .hfmoe import load_arch
    arch = load_arch(base)
    return arch.lin_k_heads, arch.lin_v_heads


def _check_shapes(base: str, tensors: dict, targets: dict) -> None:
    from . import weights as W
    from .hfmoe import load_arch
    arch, dense = load_arch(base), W.read_dense(base)
    sample = W.read_expert(W.expert_path(os.path.join(base, "experts"), arch.expert_ids[0]))
    for t, spec in targets.items():
        if spec["experts"]:
            _, l, part = t.split("/")
            shape = tuple(sample[part].shape)
            n = tensors[t + (".a" if spec["op"] == "lowrank" else ".u")].shape
            if spec["op"] == "lowrank" and n[0] != arch.experts:
                raise ValueError(f"{t}: {n[0]} experts in the edit, {arch.experts} in the base")
            if int(l) not in arch.moe_layers:
                raise ValueError(f"{t}: layer {l} has no routed experts in the base")
        else:
            shape = tuple(_node(dense, t).shape)
        if spec["op"] == "lowrank":
            want = (tensors[t + ".b"].shape[-2], tensors[t + ".a"].shape[-1])
        else:
            want = (tensors[t + ".u"].shape[0], shape[-1])
        if shape != want:
            raise ValueError(f"{t}: the base stores {shape}, the overlay expects [out, in] = {want}")


def _node(dense: dict, target: str):
    node = dense
    for p in target.split("/"):
        node = node[int(p)] if isinstance(node, list) else node[p]
    return node


class Overlay:
    """A loaded overlay. `merge_dense` / `merge_expert` are the reference for what an engine computes."""

    def __init__(self, meta: dict, tensors: dict):
        if meta.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} overlay")
        self.meta, self.tensors, self.targets = meta, tensors, meta["targets"]
        self.name, self.base = meta.get("name"), meta.get("base")

    def _delta(self, t: str, w: torch.Tensor, e: int | None) -> torch.Tensor:
        spec, x = self.targets[t], self.tensors
        if spec["op"] == "lowrank":
            a, b = x[t + ".a"].float(), x[t + ".b"].float()
            if e is not None:
                a, b = a[e], b[e]
            return w + b @ a
        u, s = x[t + ".u"], x[t + ".s"]
        return w - (u * s) @ (u.T @ w)

    def merge_dense(self, dense: dict) -> dict:
        """The base's token-node tree with every dense target edited (in place; returned)."""
        for t, spec in self.targets.items():
            if not spec["experts"]:
                *path, last = t.split("/")
                parent = _node(dense, "/".join(path))
                w = parent[last]
                parent[last] = self._delta(t, w.float(), None).to(w.dtype)
        return dense

    def merge_expert(self, eid: str, w: dict) -> dict:
        """Expert `eid`'s weights (L<l>.E<e>) with this overlay's edits."""
        l, e = (int(p[1:]) for p in eid.split("."))
        out = dict(w)
        for part in ("gate", "up", "down"):
            t = f"experts/{l}/{part}"
            if t in self.targets:
                out[part] = self._delta(t, w[part].float(), e).to(w[part].dtype)
        return out


def load(path: str, base: str | None = None, trusted_keys: set[str] | None = None) -> Overlay:
    """Read an overlay. Its signed release, when present, must verify and cover both files. With
    `base`, the overlay must be tied to that base, and a signed base takes only a signed overlay."""
    from safetensors.torch import load_file

    from . import verify
    rel = verify.load_release(path, trusted_keys)
    if rel is not None:
        for n in (OVERLAY_FILE, OVERLAY_JSON):
            if not rel.check_file(path, n):
                raise verify.IntegrityError(f"{n} does not match the overlay's release")
    with open(os.path.join(path, OVERLAY_JSON)) as f:
        meta = json.load(f)
    if base is not None:
        want = base_digest(base)
        if want.startswith("sha256:") and rel is None:
            raise verify.IntegrityError("the base model is signed; its overlays must be too")
        tied = rel.body.get("base") if rel is not None else meta.get("base")
        if tied != want:
            raise verify.IntegrityError(f"overlay is for base {str(tied)[:23]}, not {want[:23]}")
    return Overlay(meta, load_file(os.path.join(path, OVERLAY_FILE)))
