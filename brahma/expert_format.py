# SPDX-License-Identifier: AGPL-3.0-only
"""The Brahma expert file: specification, reader, writer and release digest.

This module is the one place the expert file format is defined. Python (brahma/weights.py,
lru.py, node.py) and the Rust expert server read and write exactly what is written here, so a
change to it is a format version bump (and, because the same bytes are the FetchExpert stream,
a Brahma protocol major bump: brahma/version.py).

Where the format is used
------------------------
  experts/<eid>.safetensors      in a converted model directory
  <data_dir>/node_NN/experts/... a node's hosted copy (often a hard link to the model's file)
  FetchExpert                    the chunks of the stream concatenate to the file's bytes

<eid> is "L<layer>.E<index>" (regex L\\d{1,5}\\.E\\d{1,6}). Node-local kernel files
(`<eid>.<fp32|int8>.kernel`) are a private cache of one Python node and are NOT this format.

File layout (format "brahma-expert", version "1")
------------------------------------------------
The file is a valid safetensors file (https://github.com/huggingface/safetensors):

  bytes [0, 8)        N, the header length: unsigned 64-bit little-endian
  bytes [8, 8+N)      the header: UTF-8 JSON, then ASCII spaces (0x20) as padding
  bytes [8+N, end)    the tensor data, exactly the two tensors below, no gaps

For an expert with hidden size H and FFN size F (both 1..1048576), it holds two tensors, both
dtype "F16" (IEEE 754 binary16, little-endian), C-contiguous (row-major), in this order:

  name      shape      data_offsets                 bytes  contents
  gate_up   [2F, H]    [0, 4FH]                     4FH    rows 0..F-1 are the gate projection
                                                           (W_gate, F x H), rows F..2F-1 the up
                                                           projection (W_up, F x H)
  down      [H, F]     [4FH, 6FH]                   2FH    the down projection (W_down, H x F)

  SwiGLU:   y = W_down (silu(W_gate x) * (W_up x)),  x and y of length H

Row-major [2F, H] means element (r, c) of gate_up is at data byte 2 * (r * H + c). This is the
layout an FP16/BF16 kernel multiplies with directly (y = x @ gate_up^T); an FP32 kernel uses its
transpose.

The header is canonical: exactly the JSON produced by

  {"__metadata__": {"format": "brahma-expert", "version": "1"},
   "down":    {"data_offsets": [4FH, 6FH], "dtype": "F16", "shape": [H, F]},
   "gate_up": {"data_offsets": [0, 4FH],   "dtype": "F16", "shape": [2F, H]}}

serialized with keys sorted at every level, no whitespace (separators "," and ":"), integers in
decimal without leading zeros or signs, then padded with spaces so that 8 + N is a multiple of 64.
For a given (H, F) there is exactly one valid header; a reader compares the header bytes it read
with the bytes it would write for the H and F named in "down".shape, and refuses any difference.
The file size is exactly 8 + N + 6FH.

Alignment: the data starts at offset 8 + N, a multiple of 64, so `gate_up` is 64-byte aligned in
the file (and in an mmap of it, whose base is page aligned). `down` starts 4FH bytes later: also
64-byte aligned when F*H is a multiple of 16, which holds for every supported model (H and F are
multiples of 64). Safetensors does not allow gaps between tensors, so for other shapes `down` is
only 2-byte aligned; readers must not assume more.

Release digest ("sha256-fp16-tensors-v1", verify.ALGO)
------------------------------------------------------
The value signed per expert in release.json, and the transfer checksum of FetchExpert /
pull_expert / expert_checksum, is "sha256:" + lowercase hex of SHA-256 over, in this order:

  b"down|" + str(H) + b"x" + str(F) + b"|"     then the 2FH data bytes of down
  b"gate|" + str(F) + b"x" + str(H) + b"|"     then the first 2FH data bytes of gate_up
  b"up|"   + str(F) + b"x" + str(H) + b"|"     then the last 2FH data bytes of gate_up

(decimal ASCII, no padding). It is computed over byte ranges of the raw file after only the
header has been checked; no tensor is built. It equals the digest of the logical tensors
{gate, up, down} in FP16, sorted by name, that releases signed over the earlier torch.save
files used, so those releases still verify.

Version "2": ReLU² experts with an output norm (Amazon Ergo)
----------------------------------------------------------
An ungated expert, y = RMSNorm_eps(W_down relu(W_up x)²) * norm, is a version "2" file. It is the
same safetensors container with four tensors, in this data order:

  name   dtype  shape   data_offsets                     contents
  up     F16    [F, H]  [0, 2FH]                         W_up
  down   F16    [H, F]  [2FH, 4FH]                       W_down
  norm   F32    [H]     [4FH, 4FH + 4H]                  the output RMSNorm weight
  eps    F32    [1]     [4FH + 4H, 4FH + 4H + 4]         the output RMSNorm epsilon

and the canonical header (keys sorted, no whitespace, padded as in version 1):

  {"__metadata__": {"activation": "relu2-norm", "format": "brahma-expert", "version": "2"},
   "down": ..., "eps": ..., "norm": ..., "up": ...}

The epsilon is a tensor, not a header field, so the header holds integers only and every reader
builds the same bytes. The file size is exactly 8 + N + 4FH + 4H + 4. `up` is 64-byte aligned,
`down` too when F*H is a multiple of 32, and `norm` when F*H is a multiple of 16.

Its digest (the same `sha256:` value, under the same release algorithm name) is SHA-256 over

  b"relu2|"                                      the version tag, so no v1 file can collide
  b"down|" + H + b"x" + F + b"|"   then the 2FH data bytes of down
  b"eps|1|"                         then the 4 bytes of eps
  b"norm|" + H + b"|"               then the 4H bytes of norm
  b"up|" + F + b"x" + H + b"|"     then the 2FH data bytes of up

A reader tells the versions apart by the header's "__metadata__"."version" and then compares the
whole header with the canonical one for that version, as for version 1. A reader that only knows
version 1 refuses a version 2 file at check 3, so an older node fails closed.

Versions "3", "4" and "5": experts stored in ggml blocks
--------------------------------------------------------
The matrices are stored as the blocks a kernel computes on, so a node downloads less and runs the
file's own bytes in place. Each matrix row is a run of blocks, one format per version:

  version  format  block                 for
  "3"      mxfp4   32 weights, 17 bytes  checkpoints published in MXFP4 (Amazon Ergo, DeepSeek-V4's
                                         experts): their 4-bit values, repacked without rounding
  "4"      q8_0    32 weights, 34 bytes  models quantized to 8 bits when they were converted
  "5"      q4_k    256 weights, 144 B    models quantized to 4 bits when they were converted

The blocks are ggml's: block_mxfp4 is one E8M0 scale byte, 2^(b - 127), where 255 (NaN) is refused,
then 16 bytes of E2M1 codes (byte 1 + j holds weight j in its low nibble and weight j + 16 in its high
nibble; codes 0..7 are 0, 0.5, 1, 1.5, 2, 3, 4, 6 and 8..15 the same negated); block_q8_0 is an FP16
scale and 32 int8; block_q4_K is an FP16 scale and minimum, 12 bytes of 6-bit scales and 128 bytes of
4-bit codes. A scale that is not finite is refused.

A row of n weights is R(n) = n / (weights a block) * (bytes a block), and H and F are whole blocks.
"__metadata__"."activation" names the expert's function:

  "swiglu"      gate_up U8 [2F, R(H)], down U8 [H, R(F)]                    the function of version 1
  "relu2-norm"  up U8 [F, R(H)], down U8 [H, R(F)], norm F32 [H], eps F32 [1]    that of version 2

in those data orders, no gaps, with the canonical header rule of version 1 (H is "down".shape[0], F is
the weights in a "down" row). The digest (same algorithm name) is SHA-256 over format + b"|" +
activation + b"|", then for each tensor in name order: name + b"|" + its shape as decimals joined by
"x" + b"|" and its data bytes. A node computes these files at their own format only: no other
precision is made from them.

What a reader must check, in order, before using any tensor data:
  1. the file is at least 8 bytes and N <= 4096 and 8 + N <= file size;
  2. the header is UTF-8 JSON naming "down" with a two-integer shape [H, F] ([H, R(F)] in versions
     3 to 5) in range;
  3. the header bytes equal the canonical header for (H, F) (this fixes names, dtypes, shapes,
     offsets, metadata and padding);
  4. the file size is 8 + N + 6FH (version 1), or 8 + N + 4FH + 4H + 4 with an epsilon in
     (0, 1) (version 2), or 8 + N + the block tensors, with the same epsilon rule;
  5. the digest matches the expected one (the sender's checksum, the signed release), when
     there is one.
"""
from __future__ import annotations

import hashlib
import json
import math
import mmap as _mmap
import os
import struct
import threading
from typing import NamedTuple

import torch

FORMAT = "brahma-expert"
VERSION = "1"                  # SwiGLU: gate_up and down
VERSION_RELU2 = "2"            # ReLU² with an output norm: up, down, norm, eps
ACTIVATION_RELU2 = "relu2-norm"
ACTIVATION_SWIGLU = "swiglu"
EXT = ".safetensors"
ALIGN = 64
MAX_HEADER = 4096
MAX_DIM = 1 << 20


class Blocks(NamedTuple):
    """A ggml block format that expert files store their matrices in."""
    version: str                   # the expert file version that holds it
    weights: int                   # in one block
    bytes: int                     # of one block


BLOCKS = {"mxfp4": Blocks("3", 32, 17), "q8_0": Blocks("4", 32, 34), "q4_k": Blocks("5", 256, 144)}
FORMAT_OF_VERSION = {b.version: fmt for fmt, b in BLOCKS.items()}


class FormatError(ValueError):
    """Bytes that are not a valid expert file of this format."""


def header(hidden: int, ffn: int) -> bytes:
    """The canonical header for an expert of this shape, length prefix and padding included."""
    if not (0 < hidden <= MAX_DIM and 0 < ffn <= MAX_DIM):
        raise FormatError(f"expert shape {hidden}x{ffn} out of range")
    gu = 4 * ffn * hidden
    head = {"__metadata__": {"format": FORMAT, "version": VERSION},
            "down": {"data_offsets": [gu, gu + 2 * hidden * ffn], "dtype": "F16", "shape": [hidden, ffn]},
            "gate_up": {"data_offsets": [0, gu], "dtype": "F16", "shape": [2 * ffn, hidden]}}
    h = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % ALIGN)
    return struct.pack("<Q", len(h)) + h


def header_relu2(hidden: int, ffn: int) -> bytes:
    """The canonical version 2 header for an expert of this shape."""
    if not (0 < hidden <= MAX_DIM and 0 < ffn <= MAX_DIM):
        raise FormatError(f"expert shape {hidden}x{ffn} out of range")
    m = 2 * ffn * hidden
    head = {"__metadata__": {"activation": ACTIVATION_RELU2, "format": FORMAT, "version": VERSION_RELU2},
            "down": {"data_offsets": [m, 2 * m], "dtype": "F16", "shape": [hidden, ffn]},
            "eps": {"data_offsets": [2 * m + 4 * hidden, 2 * m + 4 * hidden + 4], "dtype": "F32", "shape": [1]},
            "norm": {"data_offsets": [2 * m, 2 * m + 4 * hidden], "dtype": "F32", "shape": [hidden]},
            "up": {"data_offsets": [0, m], "dtype": "F16", "shape": [ffn, hidden]}}
    h = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % ALIGN)
    return struct.pack("<Q", len(h)) + h


def _block_row(fmt: str, n: int) -> int:
    """Bytes of a row of n weights."""
    b = BLOCKS[fmt]
    if n % b.weights:
        raise FormatError(f"{fmt} rows hold whole blocks of {b.weights} weights, got {n}")
    return n // b.weights * b.bytes


def _block_layout(fmt: str, hidden: int, ffn: int, relu2: bool) -> list[tuple[str, str, list[int], int, int]]:
    """(name, dtype, shape, begin, end) of a block file's tensors, in data order."""
    rows = [("up", "U8", [ffn, _block_row(fmt, hidden)])] if relu2 else \
        [("gate_up", "U8", [2 * ffn, _block_row(fmt, hidden)])]
    rows.append(("down", "U8", [hidden, _block_row(fmt, ffn)]))
    if relu2:
        rows += [("norm", "F32", [hidden]), ("eps", "F32", [1])]
    out, at = [], 0
    for name, dt, shape in rows:
        end = at + math.prod(shape) * (4 if dt == "F32" else 1)
        out.append((name, dt, shape, at, end))
        at = end
    return out


def header_blocks(fmt: str, hidden: int, ffn: int, relu2: bool) -> bytes:
    """The canonical header of an expert of this shape and activation stored in `fmt` blocks."""
    if not (0 < hidden <= MAX_DIM and 0 < ffn <= MAX_DIM):
        raise FormatError(f"expert shape {hidden}x{ffn} out of range")
    head = {n: {"data_offsets": [a, b], "dtype": dt, "shape": s}
            for n, dt, s, a, b in _block_layout(fmt, hidden, ffn, relu2)}
    head["__metadata__"] = {"activation": ACTIVATION_RELU2 if relu2 else ACTIVATION_SWIGLU,
                            "format": FORMAT, "version": BLOCKS[fmt].version}
    h = json.dumps(head, sort_keys=True, separators=(",", ":")).encode()
    h += b" " * (-(8 + len(h)) % ALIGN)
    return struct.pack("<Q", len(h)) + h


def size_blocks(fmt: str, hidden: int, ffn: int, relu2: bool) -> int:
    """The tensor data bytes of a block file."""
    return _block_layout(fmt, hidden, ffn, relu2)[-1][4]


def size(version: str, hidden: int, ffn: int) -> int:
    """The tensor data bytes of an FP16 expert file (version 1 or 2) of this shape."""
    return 6 * hidden * ffn if version == VERSION else 4 * hidden * ffn + 4 * hidden + 4


def inspect(buf) -> tuple[str, int, int, int]:
    """(version, H, F, data start) after checks 1-4, for a file of any version."""
    n = len(buf)
    if n < 8:
        raise FormatError("not an expert file (too short)")
    hlen = struct.unpack("<Q", bytes(buf[:8]))[0]
    if hlen > MAX_HEADER or 8 + hlen > n:
        raise FormatError("not an expert file (header length)")
    raw = bytes(buf[:8 + hlen])
    try:
        head = json.loads(raw[8:].decode("utf-8"))
        h, f = head["down"]["shape"]
        ver, relu2 = head["__metadata__"]["version"], "norm" in head
    except (UnicodeDecodeError, ValueError, KeyError, TypeError, RecursionError) as e:   # [[[... nests
        raise FormatError(f"not an expert file: {type(e).__name__}") from None
    if not (type(h) is int and type(f) is int and 0 < h <= MAX_DIM and 0 < f <= MAX_DIM):
        raise FormatError("not an expert file (shape)")
    if not isinstance(ver, str):
        raise FormatError("not an expert file (version)")
    if ver in FORMAT_OF_VERSION:
        fmt = FORMAT_OF_VERSION[ver]
        weights, nbytes = BLOCKS[fmt][1:]
        if f % nbytes:
            raise FormatError("not an expert file (shape)")
        f = f // nbytes * weights                               # "down" rows are blocks of F weights
        want, data = header_blocks(fmt, h, f, relu2), size_blocks(fmt, h, f, relu2)
    elif ver in (VERSION, VERSION_RELU2):
        relu2 = ver == VERSION_RELU2
        want, data = (header_relu2 if relu2 else header)(h, f), size(ver, h, f)
    else:
        raise FormatError(f"{FORMAT} version {str(ver)[:8]!r} is not one this node reads")
    if raw != want:
        raise FormatError(f"expert header is not the canonical {FORMAT} v{ver} header")
    if n != 8 + hlen + data:
        raise FormatError(f"expert file is {n} bytes, expected {8 + hlen + data}")
    if relu2:
        eps = struct.unpack("<f", bytes(buf[n - 4:n]))[0]
        if not 0 < eps < 1:                                             # NaN fails too
            raise FormatError(f"norm epsilon {eps} is not in (0, 1)")
    return ver, h, f, 8 + hlen


def layout(buf) -> tuple[int, int, int]:
    """(H, F, data start) of a version 1 (SwiGLU) file after checks 1-4. Reads only the header."""
    ver, h, f, start = inspect(buf)
    if ver != VERSION:
        raise FormatError(f"a {FORMAT} v{ver} file where a v{VERSION} (SwiGLU) expert was expected")
    return h, f, start


def _is_relu2(buf) -> bool:
    """The activation of a block file whose header passed `inspect`."""
    n = struct.unpack("<Q", bytes(buf[:8]))[0]
    return json.loads(bytes(buf[8:8 + n]))["__metadata__"]["activation"] == ACTIVATION_RELU2


def digest(buf) -> str:
    """The release digest over a file's raw bytes (checks 1-4 first; no tensor is built)."""
    ver, h, f, start = inspect(buf)
    mv = memoryview(buf)
    s = hashlib.sha256()
    if ver == VERSION:
        g0, u0, d0 = start, start + 2 * f * h, start + 4 * f * h
        s.update(f"down|{h}x{f}|".encode())
        s.update(mv[d0:d0 + 2 * h * f])
        s.update(f"gate|{f}x{h}|".encode())
        s.update(mv[g0:u0])
        s.update(f"up|{f}x{h}|".encode())
        s.update(mv[u0:d0])
    elif ver in FORMAT_OF_VERSION:
        relu2, fmt = _is_relu2(buf), FORMAT_OF_VERSION[ver]
        s.update(f"{fmt}|{ACTIVATION_RELU2 if relu2 else ACTIVATION_SWIGLU}|".encode())
        for name, _, shape, a, b in sorted(_block_layout(fmt, h, f, relu2)):
            s.update(f"{name}|{'x'.join(map(str, shape))}|".encode())
            s.update(mv[start + a:start + b])
    else:
        u0, d0, n0 = start, start + 2 * f * h, start + 4 * f * h
        e0 = n0 + 4 * h
        s.update(b"relu2|")
        s.update(f"down|{h}x{f}|".encode())
        s.update(mv[d0:n0])
        s.update(b"eps|1|")
        s.update(mv[e0:e0 + 4])
        s.update(f"norm|{h}|".encode())
        s.update(mv[n0:e0])
        s.update(f"up|{f}x{h}|".encode())
        s.update(mv[u0:d0])
    return "sha256:" + s.hexdigest()


def tensors(buf) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate_up [2F, H], down [H, F]) FP16 views of the file's bytes, no copy. `buf` must be writable
    (bytearray, numpy array, or a copy-on-write mmap) and stay alive while they are used."""
    h, f, start = layout(buf)
    gate_up = torch.frombuffer(buf, dtype=torch.float16, count=2 * f * h, offset=start).view(2 * f, h)
    down = torch.frombuffer(buf, dtype=torch.float16, count=h * f, offset=start + 4 * f * h).view(h, f)
    return gate_up, down


def relu2_tensors(buf) -> dict[str, torch.Tensor]:
    """{up [F, H] F16, down [H, F] F16, norm [H] F32, eps [1] F32} views of a version 2 file, no copy."""
    ver, h, f, start = inspect(buf)
    if ver != VERSION_RELU2:
        raise FormatError(f"a {FORMAT} v{ver} file where a v{VERSION_RELU2} (ReLU²) expert was expected")
    m = 2 * f * h
    return {"up": torch.frombuffer(buf, dtype=torch.float16, count=f * h, offset=start).view(f, h),
            "down": torch.frombuffer(buf, dtype=torch.float16, count=h * f, offset=start + m).view(h, f),
            "norm": torch.frombuffer(buf, dtype=torch.float32, count=h, offset=start + 2 * m),
            "eps": torch.frombuffer(buf, dtype=torch.float32, count=1, offset=start + 2 * m + 4 * h)}


def relu2_parts(up: torch.Tensor, down: torch.Tensor, norm: torch.Tensor, eps) -> list:
    """A version 2 file as [header, up, down, norm, eps] buffers. `eps` is a float or a 1-element tensor."""
    f, h = (int(x) for x in up.shape)
    if tuple(down.shape) != (h, f) or tuple(norm.reshape(-1).shape) != (h,):
        raise FormatError(f"up {tuple(up.shape)}, down {tuple(down.shape)} and norm "
                          f"{tuple(norm.shape)} do not agree")
    e = torch.as_tensor(eps, dtype=torch.float32).reshape(-1)
    if e.numel() != 1 or not (0 < float(e) < 1):
        raise FormatError(f"norm epsilon {e.tolist()} is not one number in (0, 1)")
    bufs = [t.detach().to(dt).contiguous().cpu().reshape(-1)
            for t, dt in ((up, torch.float16), (down, torch.float16), (norm, torch.float32), (e, torch.float32))]
    return [header_relu2(h, f)] + [memoryview(b.view(torch.uint8).numpy()) for b in bufs]


def block_tensors(buf) -> dict[str, torch.Tensor]:
    """A block file's tensors by name, views of its bytes, no copy: gate_up or up, and down as uint8
    block rows; norm and eps (FP32) for a ReLU² expert."""
    ver, h, f, start = inspect(buf)
    if ver not in FORMAT_OF_VERSION:
        raise FormatError(f"a {FORMAT} v{ver} file where an expert stored in blocks was expected")
    dts = {"U8": torch.uint8, "F32": torch.float32}
    return {n: torch.frombuffer(memoryview(buf)[start + a:start + b], dtype=dts[dt]).view(shape)
            for n, dt, shape, a, b in _block_layout(FORMAT_OF_VERSION[ver], h, f, _is_relu2(buf))}


def block_format(t) -> str | None:
    """The format of block_tensors()'s dict; None for any other weights. The shapes tell: there are F (or
    2F) up rows, and a "down" row is F weights' bytes, a different size in every format."""
    if not isinstance(t, dict) or "down" not in t or t["down"].dtype != torch.uint8:
        return None
    f = int(t["up"].shape[0]) if "norm" in t else int(t["gate_up"].shape[0]) // 2
    for fmt, b in BLOCKS.items():
        if f % b.weights == 0 and f // b.weights * b.bytes == int(t["down"].shape[1]):
            return fmt
    raise FormatError(f"a down row of {int(t['down'].shape[1])} bytes for {f} weights is no stored format")


def _finite_scales(fmt: str, rows: torch.Tensor) -> bool:
    b = rows.reshape(-1, BLOCKS[fmt].bytes)
    if fmt == "mxfp4":
        return not bool((b[:, 0] == 255).any())
    n = 2 if fmt == "q4_k" else 1                               # leading FP16s: the scale, and Q4_K's minimum
    return bool(torch.isfinite(b[:, :2 * n].contiguous().view(torch.float16)).all())


def block_parts(t: dict[str, torch.Tensor]) -> list:
    """A block file as [header, tensors...] buffers, from block_tensors()'s dict."""
    fmt, relu2 = block_format(t), "norm" in t
    if fmt is None:
        raise FormatError("not the tensors of an expert stored in blocks")
    h, f = int(t["down"].shape[0]), int(t["up" if relu2 else "gate_up"].shape[0]) // (1 if relu2 else 2)
    lay = _block_layout(fmt, h, f, relu2)
    if set(t) != {x[0] for x in lay} or any(list(t[n].shape) != s for n, _, s, _, _ in lay):
        raise FormatError(f"tensors { {n: tuple(v.shape) for n, v in t.items()} } are not a {fmt} expert")
    for n in (("up" if relu2 else "gate_up"), "down"):
        if t[n].dtype != torch.uint8 or not _finite_scales(fmt, t[n]):
            raise FormatError(f"{n}: not {fmt} blocks with finite scales")
    if relu2 and not (0 < float(t["eps"]) < 1):
        raise FormatError(f"norm epsilon {float(t['eps'])} is not in (0, 1)")
    bufs = [t[n].detach().to(torch.float32 if dt == "F32" else torch.uint8).contiguous().cpu().reshape(-1)
            for n, dt, _, _, _ in lay]
    return [header_blocks(fmt, h, f, relu2)] + [memoryview(b.view(torch.uint8).numpy()) for b in bufs]


def mxfp4_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """MXFP4 as checkpoints store it (codes [rows, n/2]: byte k holds weights 2k, low nibble, and 2k + 1;
    scales [rows, n/32]: E8M0 bytes) as version 3 block rows [rows, 17n/32]. Moves bits, never rounds."""
    r, half = (int(x) for x in codes.shape)
    nb = half // 16
    if half % 16 or tuple(scales.shape) != (r, nb):
        raise FormatError(f"MXFP4 codes {tuple(codes.shape)} and scales {tuple(scales.shape)} do not agree")
    c = codes.contiguous().view(torch.uint8).view(r, nb, 16)
    w = torch.stack((c & 15, c >> 4), -1).view(r, nb, 32)              # one weight's code each, in order
    s = scales.contiguous().view(torch.uint8).view(r, nb, 1)
    return torch.cat((s, w[..., :16] | (w[..., 16:] << 4)), -1).view(r, nb * BLOCKS["mxfp4"].bytes)


def parts(gate_up: torch.Tensor, down: torch.Tensor) -> list:
    """The file as [header, gate_up bytes, down bytes] (buffers of the tensors, no copy)."""
    f2, h = (int(x) for x in gate_up.shape)
    if f2 % 2 or tuple(down.shape) != (h, f2 // 2):
        raise FormatError(f"gate_up {tuple(gate_up.shape)} and down {tuple(down.shape)} do not agree")
    gu = gate_up.detach().to(torch.float16).contiguous().cpu()
    d = down.detach().to(torch.float16).contiguous().cpu()
    return [header(h, f2 // 2), memoryview(gu.reshape(-1).view(torch.uint8).numpy()),
            memoryview(d.reshape(-1).view(torch.uint8).numpy())]


def encode(gate_up: torch.Tensor, down: torch.Tensor) -> bytes:
    return b"".join(parts(gate_up, down))


def read_file(path: str, mmap: bool = False):
    """A file's bytes as a writable buffer: a uint8 array from torch's allocator (a fresh bytearray
    would be zero-filled first), or a private copy-on-write mmap."""
    with open(path, "rb") as fh:
        size = os.fstat(fh.fileno()).st_size
        if mmap and size:
            return _mmap.mmap(fh.fileno(), size, access=_mmap.ACCESS_COPY)
        buf = torch.empty(size, dtype=torch.uint8).numpy()
        if size and fh.readinto(memoryview(buf)) != size:
            raise FormatError(f"{path}: short read")
        return buf


def write_file(path: str, blob) -> None:
    """Write `blob` (bytes or a list of buffers) to a new file renamed over `path`: never truncates
    the old inode, which may be hard-linked to a model's file or memory-mapped."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            for part in (blob if isinstance(blob, list) else (blob,)):
                fh.write(part)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read(path: str, mmap: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate_up, down) from an expert file. Callers that check a digest read the bytes with
    read_file, check digest(buf), then call tensors(buf)."""
    return tensors(read_file(path, mmap))


def write(path: str, gate_up: torch.Tensor, down: torch.Tensor) -> None:
    write_file(path, parts(gate_up, down))
