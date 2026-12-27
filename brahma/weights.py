# SPDX-License-Identifier: AGPL-3.0-only
"""Weight files: safetensors, never pickle (docs/architecture.md, "Weight files").

Expert weights cross the network and sit on disk. A torch.save file is a pickle, and unpickling
bytes from a peer or a copied model directory is a code-execution risk even with
weights_only=True (CVE-2025-32434 bypassed it before torch 2.6). Every expert and dense file is
now a safetensors file: an 8-byte little-endian header length, a JSON header naming each tensor's
dtype, shape and byte range, then the raw tensor bytes. Reading one is a bounds check and a view.

Expert files (`experts/<eid>.safetensors` in a model directory, the hosted copy on a node, and
the FetchExpert stream) are specified in expert_format.py, the one place the format is defined
(the Rust expert server implements the same spec): FP16 `gate_up` [2F, H] (gate rows, then up
rows) and `down` [H, F], row-major, a canonical header padded so the data is 64-byte aligned,
and metadata {"format": "brahma-expert", "version": "1"}. The release digest (verify.ALGO) is
computed straight from byte ranges of the raw file before any tensor is built (digest_bytes).
It is the same digest the torch.save files had, so releases signed before this format still
verify.

Kernel files (`<eid>.<fp32|int8>.kernel`, node-local, never sent) hold a built ExpertKernel's
tensors in its final dtype and layout (FP32 pre-transposed, INT8 packed Q8 blocks), so a cache
miss on an FP32 or INT8 node is one read instead of a widen-and-transpose or a quantize. They are
written by the node from weights that already passed its checks and are bound to the canonical
file they came from by its identity (inode, size, mtime): lru.py uses one only while that file is
unchanged and, with a signed release, after this process checked that file.

Dense files (`dense.safetensors`) hold the token-node state, a tree of dicts and lists of
tensors, flattened: tensor names are paths ("layers/3/wq") and the tree (with its None leaves and
scalars such as rope_scale) is JSON in the metadata key "brahma.tree".

Nothing here reads a torch.save file. A converted model from before this format (dense.pt,
experts/*.pt) is refused before any of it is read (require_current()).
"""
from __future__ import annotations

import json
import os
import struct
import threading

import torch

from . import expert_format as EF

KERNEL_FORMAT = "brahma-kernel-v1"
DENSE_FORMAT = "brahma-dense-v1"
EXPERT_EXT = EF.EXT                  # spec, reader, writer and digest: expert_format.py
KERNEL_EXT = ".kernel"
DENSE_FILE = "dense.safetensors"
LEGACY_DENSE = "dense.pt"            # refused, never read
MODEL_FORMAT = 2                     # manifest.json "brahma_format": 2 = safetensors weights
MAX_HEADER = 16 << 20                # a dense header for a 94-layer model is well under 1 MB
MAX_DIM = 1 << 20                    # no expert matrix side is a million wide

DTYPES = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
          "I8": torch.int8, "U8": torch.uint8, "I16": torch.int16, "I32": torch.int32, "I64": torch.int64,
          "BOOL": torch.bool}
NAMES = {v: k for k, v in DTYPES.items()}


WeightsError = EF.FormatError         # a weight file this format does not allow (malformed, wrong shape, pickle)


# -- safetensors, strictly -------------------------------------------------------------

def _parts(tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None) -> list:
    """Canonical safetensors pieces: the header (length prefix included), then each tensor's bytes as
    a buffer of the tensor itself (no copy), in sorted name order."""
    header, parts, off = {}, [], 0
    for name in sorted(tensors):
        t = tensors[name].detach()
        if t.dtype not in NAMES:
            raise WeightsError(f"{name}: dtype {t.dtype} is not storable")
        t = t.contiguous().cpu()
        n = t.numel() * t.element_size()
        header[name] = {"dtype": NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + n]}
        if n:
            parts.append(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        off += n
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    h = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return [struct.pack("<Q", len(h)) + h] + parts


def encode(tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> bytes:
    """Canonical safetensors bytes: tensors in sorted name order, header JSON with sorted keys and no
    spaces, padded with spaces to 8 bytes. The same tensors always give the same bytes."""
    return b"".join(_parts(tensors, metadata))


def write_tensors(path: str, tensors: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> None:
    """encode() written to `path` atomically, straight from the tensors' memory."""
    write_atomic(path, _parts(tensors, metadata))


def _header(buf) -> tuple[dict, dict, int]:
    """(tensor entries, metadata, data start) of a safetensors buffer, every entry bounds-checked:
    known dtype, int shape, byte range inside the buffer and of the right size, ranges in order and
    without gaps or overlap, covering the data exactly (the safetensors rules)."""
    n = len(buf)
    if n < 8:
        raise WeightsError("not a safetensors file (too short)")
    hlen = struct.unpack("<Q", bytes(buf[:8]))[0]
    if hlen > MAX_HEADER or 8 + hlen > n:
        raise WeightsError(f"safetensors header length {hlen} out of range")
    try:
        head = json.loads(bytes(buf[8:8 + hlen]).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:   # RecursionError: [[[... nests
        raise WeightsError(f"safetensors header is not JSON: {e}") from None
    if not isinstance(head, dict):
        raise WeightsError("safetensors header is not an object")
    meta = head.pop("__metadata__", None) or {}
    if not isinstance(meta, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items()):
        raise WeightsError("safetensors metadata must map strings to strings")
    start, size = 8 + hlen, n - 8 - hlen
    spans = []
    for name, e in head.items():
        if not isinstance(e, dict) or set(e) != {"dtype", "shape", "data_offsets"}:
            raise WeightsError(f"{name[:40]!r}: malformed tensor entry")
        dt, shape, offs = e["dtype"], e["shape"], e["data_offsets"]
        if dt not in DTYPES:
            raise WeightsError(f"{name[:40]!r}: dtype {str(dt)[:8]!r} not allowed")
        if not isinstance(shape, list) or not all(type(d) is int and 0 <= d <= 1 << 40 for d in shape):
            raise WeightsError(f"{name[:40]!r}: bad shape")
        if not (isinstance(offs, list) and len(offs) == 2 and all(type(o) is int for o in offs)
                and 0 <= offs[0] <= offs[1] <= size):
            raise WeightsError(f"{name[:40]!r}: data offsets out of range")
        numel = 1
        for d in shape:
            numel *= d
        if numel * DTYPES[dt].itemsize != offs[1] - offs[0]:
            raise WeightsError(f"{name[:40]!r}: {offs[1] - offs[0]} bytes for shape {shape} {dt}")
        spans.append((offs[0], offs[1], name))
    spans.sort()
    pos = 0
    for a, b, name in spans:
        if a != pos:
            raise WeightsError(f"{name[:40]!r}: tensor data overlaps or leaves a gap")
        pos = b
    if pos != size:
        raise WeightsError("safetensors data has trailing bytes")
    return head, meta, start


def decode(buf, names: set[str] | None = None) -> tuple[dict[str, torch.Tensor], dict]:
    """Tensors (views of `buf`, no copy) and metadata from safetensors bytes. `buf` must stay alive
    and unchanged while the tensors are used: a bytearray read from a file, or an mmap."""
    head, meta, start = _header(buf)
    if names is not None and set(head) != names:
        raise WeightsError(f"tensors {sorted(head)[:6]}, expected {sorted(names)}")
    out = {}
    for name, e in head.items():
        a, b = e["data_offsets"]
        dt = DTYPES[e["dtype"]]
        if b == a:
            out[name] = torch.empty(e["shape"], dtype=dt)
        else:
            out[name] = torch.frombuffer(buf, dtype=dt, count=(b - a) // dt.itemsize, offset=start + a).view(e["shape"])
    return out, meta


read_bytes = EF.read_file              # a writable buffer (torch-allocated array, or a copy-on-write mmap)
write_atomic = EF.write_file          # new file renamed over the old: never truncates a hard-linked inode


# -- experts (the format itself: expert_format.py) ------------------------------------------

class Expert(dict):
    """{gate, up, down} where gate and up are views of the file's fused `gate_up` [2F, H], kept as
    `.gu` (no copy), so ExpertKernel takes it as it is. Behaves as the plain dict others expect."""

    gu: torch.Tensor


def expert(gu: torch.Tensor, down: torch.Tensor) -> Expert:
    f = int(gu.shape[0]) // 2
    w = Expert(gate=gu[:f], up=gu[f:], down=down)
    w.gu = gu
    return w


def is_relu2(w) -> bool:
    """An ungated ReLU² expert with an output norm (expert file version 2: Amazon Ergo)."""
    return isinstance(w, dict) and "gate" not in w and {"up", "down", "norm", "eps"} <= set(w) and not stored_format(w)


def stored_format(w) -> str | None:
    """The ggml format of an expert stored in blocks (expert file versions 3 to 5: its file's tensors,
    uint8 rows); None for FP16 and wider weights."""
    return EF.block_format(w)


def _shapes(w: dict) -> tuple[int, int]:
    """(hidden, ffn) of SwiGLU weights, checking the three matrices agree."""
    if not (isinstance(w, dict) and {"gate", "up", "down"} <= set(w)):
        raise WeightsError("expert weights need gate, up and down")
    f, h = (int(x) for x in w["gate"].shape)
    if tuple(w["up"].shape) != (f, h) or tuple(w["down"].shape) != (h, f):
        raise WeightsError(f"expert shapes gate {tuple(w['gate'].shape)} up {tuple(w['up'].shape)} "
                           f"down {tuple(w['down'].shape)} do not agree")
    return h, f


def _expert_parts(w: dict) -> list:
    w = w.raw() if hasattr(w, "raw") else w
    if stored_format(w):
        return EF.block_parts(w)
    if is_relu2(w):
        return EF.relu2_parts(w["up"], w["down"], w["norm"], w["eps"])
    h, f = _shapes(w)
    gu = getattr(w, "gu", None)
    if gu is None or tuple(gu.shape) != (2 * f, h):
        gu = torch.cat([w["gate"], w["up"]], 0)
    return EF.parts(gu, w["down"])


def expert_bytes(w: dict) -> bytes:
    """The canonical expert file for {gate, up, down}, or {up, down, norm, eps} for a ReLU² expert
    (any float dtype; matrices stored as FP16, the norm and epsilon as FP32), or for an expert stored in blocks."""
    return b"".join(_expert_parts(w))


def write_expert(path: str, w: dict) -> None:
    write_atomic(path, _expert_parts(w))


digest_bytes = EF.digest              # verify.ALGO over a file's raw bytes (no tensor is built)


def expert_shape_of(buf) -> tuple[int, int]:
    """(hidden, ffn) of an expert file's bytes of any version, from its header."""
    return EF.inspect(buf)[1:3]


def expert_sizes(hidden: int, ffn: int) -> frozenset[int]:
    """Bytes of an expert file of this shape, in each version (SwiGLU, ReLU², blocks of either)."""
    out = {len(EF.header(hidden, ffn)) + EF.size(EF.VERSION, hidden, ffn),
           len(EF.header_relu2(hidden, ffn)) + EF.size(EF.VERSION_RELU2, hidden, ffn)}
    for fmt, b in EF.BLOCKS.items():
        if hidden % b.weights == 0 and ffn % b.weights == 0:
            out |= {len(EF.header_blocks(fmt, hidden, ffn, r)) + EF.size_blocks(fmt, hidden, ffn, r)
                    for r in (False, True)}
    return frozenset(out)


def parse_expert(buf) -> dict:
    """Views of an expert file's bytes (call after its checks passed): an FP16 SwiGLU Expert for
    version 1, {up, down (FP16), norm, eps (FP32)} for version 2, the block rows for versions 3 to 5."""
    ver = EF.inspect(buf)[0]
    if ver in EF.FORMAT_OF_VERSION:
        return EF.block_tensors(buf)
    if ver == EF.VERSION_RELU2:
        return EF.relu2_tensors(buf)
    return expert(*EF.tensors(buf))


def read_expert(path: str, mmap: bool = False) -> Expert:
    return parse_expert(read_bytes(path, mmap))


def expert_path(experts_dir: str, eid: str) -> str:
    return os.path.join(experts_dir, f"{eid}{EXPERT_EXT}")


# -- kernel files ------------------------------------------------------------------------

def write_kernel(path: str, tensors: dict[str, torch.Tensor], meta: dict[str, str]) -> None:
    write_tensors(path, tensors, {**meta, "format": KERNEL_FORMAT})


def read_kernel(path: str, mmap: bool = False) -> tuple[dict[str, torch.Tensor], dict]:
    tensors, meta = decode(read_bytes(path, mmap))
    if meta.get("format") != KERNEL_FORMAT:
        raise WeightsError(f"{os.path.basename(path)} is not a kernel file")
    return tensors, meta


# -- dense -------------------------------------------------------------------------------

def _flatten(x, path: str, tensors: dict):
    if isinstance(x, torch.Tensor):
        tensors[path] = x
        return {"t": path}
    if isinstance(x, dict):
        if not all(isinstance(k, str) and k and "/" not in k for k in x):
            raise WeightsError(f"{path or 'dense'}: keys must be non-empty strings without '/'")
        return {"d": {k: _flatten(v, f"{path}/{k}" if path else k, tensors) for k, v in x.items()}}
    if isinstance(x, (list, tuple)):
        return {"l": [_flatten(v, f"{path}/{i}" if path else str(i), tensors) for i, v in enumerate(x)]}
    if x is None or isinstance(x, (bool, int, float, str)):
        return {"v": x}
    raise WeightsError(f"{path}: {type(x).__name__} is not storable in a dense file")


def _unflatten(node, tensors: dict, used: set, depth: int = 0):
    if depth > 32 or not isinstance(node, dict) or len(node) != 1:
        raise WeightsError("malformed dense tree")
    (kind, v), = node.items()
    if kind == "t":
        if not isinstance(v, str) or v not in tensors or v in used:
            raise WeightsError(f"dense tree names tensor {str(v)[:40]!r} that is missing or repeated")
        used.add(v)
        return tensors[v]
    if kind == "d" and isinstance(v, dict):
        return {str(k): _unflatten(c, tensors, used, depth + 1) for k, c in v.items()}
    if kind == "l" and isinstance(v, list):
        return [_unflatten(c, tensors, used, depth + 1) for c in v]
    if kind == "v" and (v is None or isinstance(v, (bool, int, float, str))):
        return v
    raise WeightsError("malformed dense tree")


def write_dense(path: str, dense: dict) -> None:
    tensors: dict = {}
    tree = _flatten(dense, "", tensors)
    write_tensors(path, tensors, {"format": DENSE_FORMAT, "brahma.tree": json.dumps(tree, separators=(",", ":"))})


def parse_dense(buf) -> dict:
    tensors, meta = decode(buf)
    if meta.get("format") != DENSE_FORMAT:
        raise WeightsError("not a brahma dense file")
    try:
        tree = json.loads(meta.get("brahma.tree", ""))
    except ValueError:
        raise WeightsError("dense tree is not JSON") from None
    used: set = set()
    out = _unflatten(tree, tensors, used)
    if used != set(tensors):
        raise WeightsError("dense file holds tensors its tree does not name")
    return out


def read_dense(model_dir: str, mmap: bool = False) -> dict:
    """The token-node state of a converted model (WeightsError for one in torch.save files)."""
    require_current(model_dir)
    return parse_dense(read_bytes(os.path.join(model_dir, DENSE_FILE), mmap))


# -- models from before this format ------------------------------------------------------

_current: dict[str, tuple] = {}
_current_lock = threading.Lock()


def _manifest(model_dir: str) -> dict:
    try:
        with open(os.path.join(model_dir, "manifest.json")) as f:
            m = json.load(f)
        return m if isinstance(m, dict) else {}
    except (OSError, ValueError):
        return {}


def _torch_save(model_dir: str) -> bool:
    """The model's weights are torch.save files: a dense.pt or experts/*.pt with no safetensors twin, or
    .pt files next to a manifest below MODEL_FORMAT (an older release's migration that did not finish).
    .pt files left next to their twins in a finished model are ignored: nothing reads them."""
    try:
        names = set(os.listdir(os.path.join(model_dir, "experts")))
    except OSError:
        names = set()
    pt = [n for n in names if n.endswith(".pt")]
    dense = os.path.isfile(os.path.join(model_dir, LEGACY_DENSE))
    return any(n[:-3] + EXPERT_EXT not in names for n in pt) \
        or (dense and not os.path.isfile(os.path.join(model_dir, DENSE_FILE))) \
        or (bool(pt or dense) and _manifest(model_dir).get("brahma_format", 1) < MODEL_FORMAT)


def require_current(model_dir: str) -> None:
    """Raise WeightsError for a model whose weights are torch.save files. Everything that opens a
    model calls this first. Cheap (cached per process by the manifest's mtime)."""
    model_dir = os.path.abspath(model_dir)
    try:
        st = os.stat(os.path.join(model_dir, "manifest.json"))
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    with _current_lock:
        if key is not None and _current.get(model_dir) == key:
            return
    if _torch_save(model_dir):
        raise WeightsError(f"{model_dir} holds torch.save weights (dense.pt, experts/*.pt), which this release never "
                           "reads: convert it again from the original checkpoint (brahma models add NAME), or "
                           "migrate it with release 0.5.946b (brahma models migrate)")
    if key is not None:
        with _current_lock:
            _current[model_dir] = key
