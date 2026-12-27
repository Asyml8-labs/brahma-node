# SPDX-License-Identifier: AGPL-3.0-only
"""Merge a weight edit into a checkpoint while it converts: a llama.cpp LoRA adapter (GGUF) or an
abliteration stored as its directions (edit.safetensors).

Some community releases ship a weight edit as a small GGUF LoRA beside their quantized files, for
example SC117's rank-2 abliteration of Qwen4-35B-A3B (78 down/out projections in layers 8-33).
The converter's `brahma-convert convert SRC --lora adapter.gguf` (Asyml8-labs/converter) adds that delta to the source's own BF16 weights
as the streaming exporter reads them, so the converted model is the edited one, built from
lossless weights instead of from a re-quantized file.

Each adapted tensor `blk.<l>.<name>.weight` has `.lora_a` and `.lora_b`. In llama.cpp's layout a
weight of shape [out, in] (numpy order) gets lora_a [r, in] and lora_b [out, r], and an expert stack
[E, out, in] gets [E, r, in] and [E, out, r]. The delta is scale · lora_b @ lora_a with
scale = alpha / r (`adapter.lora.alpha`; 1 when the file sets no alpha), as llama.cpp applies it.
llama.cpp also reorders a DeltaNet layer's value heads (tiled over the key heads, where the checkpoint
groups them by key head), so `ssm_out`'s input side is put back in the checkpoint's order. The file
doesn't say how many heads there are: the caller does (`v_heads`), and without it such an adapter is
refused.

A projection edit (ProjectionEdit, OpenUncensored's `edit.safetensors`) stores, per edited tensor,
the refusal directions B [hidden, k] and a strength s, one for all of them or one each; the edit is
W' = W - B diag(s) Bᵀ W.

Only the tensor names below are mapped. Any other adapted tensor, and any mapped one the checkpoint
never supplies, is an error: a half-applied edit is never written out."""
from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np
import torch

# llama.cpp name -> checkpoint name under model.layers.<l>. (after the exporter's text-model rename)
DENSE_NAMES = {"attn_output": "self_attn.o_proj.weight", "ssm_out": "linear_attn.out_proj.weight",
               "ffn_down_shexp": "mlp.shared_expert.down_proj.weight",
               "ffn_gate_shexp": "mlp.shared_expert.gate_proj.weight",
               "ffn_up_shexp": "mlp.shared_expert.up_proj.weight", "ffn_down": "mlp.down_proj.weight"}
EXPERT_NAMES = {"ffn_down_exps": "down"}
TEXT_PREFIX = "model.language_model."            # multimodal checkpoints' text model         # fused mlp.experts.down_proj [E, H, I] or per expert
TENSOR = re.compile(r"^blk\.(\d+)\.([a-z_]+)\.weight\.lora_([ab])$")

_GGML = {0: np.float32, 1: np.float16}           # 30 = BF16, read below
_KV = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def take(self, fmt: str):
        v = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return v

    def string(self) -> str:
        n = self.take("<Q")
        s = self.data[self.pos:self.pos + n].decode()
        self.pos += n
        return s

    def value(self, kind: int):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, n = self.take("<I"), self.take("<Q")
            return [self.value(item) for _ in range(n)]
        return self.take(_KV[kind])


def read_gguf(path: str) -> tuple[dict, dict[str, np.ndarray]]:
    """The metadata and every tensor (F32, F16 or BF16, as float32 in numpy order) of a GGUF file."""
    data = Path(path).read_bytes()
    r = _Reader(data)
    if data[:4] != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    r.pos = 4
    version, n_tensors, n_kv = r.take("<I"), r.take("<Q"), r.take("<Q")
    if version < 2:
        raise ValueError(f"{path}: GGUF version {version} is too old")
    meta = {}
    for _ in range(n_kv):
        key = r.string()
        meta[key] = r.value(r.take("<I"))
    infos = []
    for _ in range(n_tensors):
        name, nd = r.string(), r.take("<I")
        ne = [r.take("<Q") for _ in range(nd)]
        infos.append((name, ne, r.take("<I"), r.take("<Q")))
    align = int(meta.get("general.alignment", 32))
    base = -(-r.pos // align) * align
    tensors = {}
    for name, ne, kind, off in infos:
        shape = tuple(reversed(ne))
        count = int(np.prod(shape)) if shape else 1
        if kind == 30:
            raw = np.frombuffer(data, np.uint16, count, base + off).astype(np.uint32) << 16
            arr = raw.view(np.float32)
        elif kind in _GGML:
            arr = np.frombuffer(data, _GGML[kind], count, base + off).astype(np.float32)
        else:
            raise ValueError(f"{path}: tensor {name} has ggml type {kind}; only F32, F16 and BF16 adapters merge")
        tensors[name] = arr.reshape(shape)
    return meta, tensors


class _Edit:
    """Edits keyed by checkpoint tensor name (dense matrices, and fused expert stacks that also match
    the per-expert layout); apply() changes each tensor as it streams past, check_done() refuses a
    half-applied edit."""
    path: str
    sha256: str

    def _index(self, dense: dict, experts: dict) -> None:
        self.dense, self.experts = dense, experts
        self.pending = set(dense) | set(experts)
        self.per_expert: dict[str, set] = {k: set() for k in experts}

    @property
    def tensors(self) -> int:
        return len(self.dense) + len(self.experts)

    def _edit(self, key: str, t: torch.Tensor, payload, e: int | None) -> torch.Tensor:
        raise NotImplementedError

    def apply(self, key: str, t: torch.Tensor) -> torch.Tensor:
        if key in self.dense:
            t = self._edit(key, t, self.dense[key], None)
        elif key in self.experts:                  # fused [E, out, in] (or [E, in, out])
            t = self._edit(key, t, self.experts[key], None)
        else:
            m = re.match(r"^(model\.layers\.\d+\.mlp\.experts)\.(\d+)\.(\w+)_proj\.weight$", key)
            if not (m and (key := f"{m[1]}.{m[3]}_proj") in self.experts):
                return t
            t = self._edit(key, t, self.experts[key], int(m[2]))
            self.per_expert[key].add(int(m[2]))
        self.pending.discard(key)
        return t

    def check_done(self, experts: int) -> None:
        """experts: the model's routed experts per layer, for checkpoints that store them one by one."""
        missing = sorted(self.pending) + sorted(k for k, seen in self.per_expert.items()
                                                if seen and len(seen) != experts)
        if missing:
            raise ValueError(f"{self.path}: {len(missing)} edited tensors never appeared in the checkpoint "
                             f"(or not for every expert), e.g. {missing[:3]}")

    def record(self) -> dict:
        return {"path": self.path, "sha256": self.sha256, "tensors": self.tensors, "kind": type(self).__name__}


def _v_grouped(a: torch.Tensor, v_heads: tuple[int, int] | None, what: str) -> torch.Tensor:
    """lora_a [r, value heads * head] from llama.cpp's head order to the checkpoint's."""
    if not v_heads or not all(v_heads):
        raise ValueError(f"{what}: needs the model's DeltaNet head counts to undo llama.cpp's head order")
    nk, nv = v_heads
    if nv % nk or a.shape[-1] % nv:
        raise ValueError(f"{what}: {a.shape[-1]} inputs don't split into {nv} value heads over {nk} key heads")
    return a.reshape(a.shape[0], nv // nk, nk, -1).transpose(1, 2).reshape(a.shape).contiguous()


class LoraDelta(_Edit):
    """A llama.cpp LoRA adapter (GGUF): adds scale · lora_b @ lora_a. `v_heads`: the model's DeltaNet
    (key heads, value heads), needed when the adapter edits a DeltaNet output projection."""

    def __init__(self, path: str, v_heads: tuple[int, int] | None = None):
        meta, tensors = read_gguf(path)
        if meta.get("general.type", "adapter") != "adapter" or meta.get("adapter.type", "lora") != "lora":
            raise ValueError(f"{path}: not a LoRA adapter ({meta.get('general.type')}, {meta.get('adapter.type')})")
        self.path, self.alpha = path, float(meta.get("adapter.lora.alpha", 0.0))
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        pairs: dict[tuple[int, str], dict] = {}
        for name, t in tensors.items():
            m = TENSOR.match(name)
            if not m:
                raise ValueError(f"{path}: unexpected tensor {name}")
            pairs.setdefault((int(m[1]), m[2]), {})[m[3]] = t
        dense: dict[str, tuple] = {}
        experts: dict[str, tuple] = {}             # fused checkpoint name -> (B [E, out, r], A [E, r, in], scale)
        for (l, kind), ab in sorted(pairs.items()):
            if set(ab) != {"a", "b"}:
                raise ValueError(f"{path}: blk.{l}.{kind} has lora_{''.join(ab)} only")
            a, b = torch.from_numpy(ab["a"].copy()), torch.from_numpy(ab["b"].copy())
            rank = a.shape[-2]
            if b.shape[-1] != rank or a.dim() != b.dim():
                raise ValueError(f"{path}: blk.{l}.{kind}: lora_a {tuple(a.shape)} and lora_b {tuple(b.shape)} don't pair")
            scale = self.alpha / rank if self.alpha else 1.0
            if kind == "ssm_out":
                a = _v_grouped(a, v_heads, f"{path}: blk.{l}.{kind}")
            if kind in DENSE_NAMES and a.dim() == 2:
                dense[f"model.layers.{l}.{DENSE_NAMES[kind]}"] = (b, a, scale)
            elif kind in EXPERT_NAMES and a.dim() == 3:
                experts[f"model.layers.{l}.mlp.experts.{EXPERT_NAMES[kind]}_proj"] = (b, a, scale)
            else:
                raise ValueError(f"{path}: blk.{l}.{kind} ({a.dim()}-D) has no checkpoint mapping")
        self._index(dense, experts)

    def _edit(self, key, t, payload, e):
        b, a, s = payload
        if e is not None:
            b, a = b[e], a[e]
        elif b.dim() == 3 and t.shape[0] != b.shape[0]:
            raise ValueError(f"{key}: {t.shape[0]} experts in the checkpoint, {b.shape[0]} in the adapter")
        delta = s * (b @ a)
        if t.shape != delta.shape:
            if t.dim() < 2 or t.shape[-1] == t.shape[-2] or t.shape != delta.transpose(-1, -2).shape:
                raise ValueError(f"{key}: checkpoint {tuple(t.shape)} vs adapter delta {tuple(delta.shape)}")
            delta = delta.transpose(-1, -2)        # the checkpoint stores this one [in, out]
        return (t.float() + delta).to(t.dtype)

    def record(self) -> dict:
        return {**super().record(), "alpha": self.alpha}


class ProjectionEdit(_Edit):
    """An abliteration stored as its directions (OpenUncensored's edit.safetensors): for each edited
    tensor `<name>.B`, an orthonormal basis [H, k] of the hidden size, and `<name>.s`, a strength for all
    k directions or [k] of them. The edit is W' = W - B diag(s) Bᵀ W on the output (hidden) dimension, for every expert of a stack."""

    def __init__(self, path: str):
        from safetensors.torch import load_file
        self.path = path
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        raw = load_file(path)
        names = {k[:-2] for k in raw if k.endswith((".B", ".s"))}
        if not names or len(names) * 2 != len(raw):
            raise ValueError(f"{path}: expected <name>.B and <name>.s pairs, got {sorted(raw)[:4]}")
        dense, experts = {}, {}
        for n in sorted(names):
            if n + ".B" not in raw or n + ".s" not in raw:
                raise ValueError(f"{path}: {n} needs both .B and .s")
            basis, s = raw[n + ".B"].float(), raw[n + ".s"].float().reshape(-1)
            if basis.dim() != 2 or basis.shape[1] > basis.shape[0]:
                raise ValueError(f"{path}: {n}.B is {tuple(basis.shape)}, not a [hidden, k] basis")
            if len(s) not in (1, basis.shape[1]):
                raise ValueError(f"{path}: {n}.s holds {len(s)} strengths for {basis.shape[1]} directions")
            err = (basis.T @ basis - torch.eye(basis.shape[1])).abs().max().item()
            if err > 1e-3:                         # otherwise W - s B Bᵀ W rescales instead of projecting out
                raise ValueError(f"{path}: {n}.B is not orthonormal (max |BᵀB - I| = {err:.2g})")
            key = "model." + n[len(TEXT_PREFIX):] if n.startswith(TEXT_PREFIX) else n
            if re.match(r"^model\.layers\.\d+\.mlp\.experts\.\w+_proj$", key):
                experts[key] = (basis, s)
            elif re.match(r"^model\.layers\.\d+\..+\.weight$", key):
                dense[key] = (basis, s)
            else:
                raise ValueError(f"{path}: {n} is not a layer weight")
        self._index(dense, experts)

    def _edit(self, key, t, payload, e):
        basis, s = payload
        w, h = t.float(), basis.shape[0]
        if w.dim() >= 2 and w.shape[-2] == h:      # [.., out = hidden, in], as transformers stores it
            w = w - (basis * s) @ (basis.T @ w)
        elif w.dim() >= 2 and w.shape[-1] == h:    # stored [.., in, out]
            w = w - (w @ (basis * s)) @ basis.T
        else:
            raise ValueError(f"{key}: checkpoint {tuple(t.shape)} has no hidden dimension of {h}")
        return w.to(t.dtype)


def load_edit(path: str, v_heads: tuple[int, int] | None = None) -> _Edit:
    """A llama.cpp LoRA adapter (.gguf; `v_heads` as LoraDelta) or a projection edit (.safetensors)."""
    if path.endswith(".gguf"):
        return LoraDelta(path, v_heads)
    if path.endswith(".safetensors"):
        return ProjectionEdit(path)
    raise ValueError(f"{path}: expected a .gguf LoRA adapter or an edit .safetensors")
