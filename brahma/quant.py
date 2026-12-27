# SPDX-License-Identifier: AGPL-3.0-only
"""Wire encodings for vectors crossing the mesh (Section 10).

Compute stays FP32/FP16 locally. INT8 and INT4 are group-wise symmetric: each group of 64 values
carries one FP16 scale. A 1024-dim vector is 2,048 bytes in FP16, 1,056 in INT8 and 544 in INT4.

INT4 uses the whole -8..7 range (the scale is set by whichever extreme needs it) and picks, per
group, the scale among a few clip ratios that gives the least squared error; the decoder is the
the plain group decoder (paired devices use INT4). INT4H rotates each group by a 64-point Hadamard
matrix first, which spreads an outlier channel's energy over its group, then quantizes the same
way; its decoder rotates back. Nodes send each other INT4H under the `int4` policy.

Relative L2 of the wire round trip alone, 256 rows x 1024 (numpy, measured 2026-11-15):
  Gaussian rows       INT8 0.60%   INT4 before 10.8%   INT4 now 9.6%   INT4H 9.5%
  2 outlier channels  INT8 1.40%   INT4 before 17.2%   INT4 now 16.4%  INT4H 7.4%
(4-bit uniform quantization of a Gaussian cannot go much below 9.5%.) INT8 is the encoding
between boards under the default `hybrid` policy; INT4 only under the `int4` policy.

FP8 is E4M3 (sign, 4 exponent bits, 3 mantissa bits, largest value 448) of each value over its
group's FP16 scale, absmax / 448. It is the size of INT8; it is sent only with --prefill-compress
fp8 (prefill_encoding).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .generated import cluster_mesh_pb2 as pb

GROUP = 64

FP32, FP16, INT8, INT4, INT4H, FP8 = pb.FP32, pb.FP16, pb.INT8, pb.INT4, pb.INT4H, pb.FP8
NAMES = {FP32: "FP32", FP16: "FP16", INT8: "INT8", INT4: "INT4", INT4H: "INT4H", FP8: "FP8"}
_CLIP = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)      # INT4 scale candidates, as shares of the full-range scale


def _hadamard(n: int) -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(n)).astype(np.float32)      # symmetric and orthonormal: H @ H = I


_H = _hadamard(GROUP)


def _e4m3(code: int) -> float:
    e, m = code >> 3, code & 7
    return m * 2.0 ** -9 if e == 0 else (8 + m) * 2.0 ** (e - 10)


# Magnitudes of codes 0..126 (127 is NaN, never written).
_FP8_VALUES = np.array([_e4m3(c) for c in range(127)], dtype=np.float32)
_FP8_DECODE = np.concatenate([_FP8_VALUES, [np.nan], -_FP8_VALUES, [np.nan]]).astype(np.float32)


def _fp8_codes(r: np.ndarray) -> np.ndarray:
    """E4M3 codes of `r`: round to nearest, ties to the even code; past 448 saturates; NaN is 0.
    Rounds on the FP32 bits (a table search took 4x as long end to end); quant.rs does the same."""
    nan = np.isnan(r)
    m = np.minimum(np.where(nan, np.float32(0), np.abs(r)), np.float32(448)).astype(np.float32)
    u = m.view(np.uint32)
    normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20) - 960  # keep 3 mantissa bits, rebias 127 to 7
    c = np.where(m >= 2.0 ** -6, normal, np.rint(m * 512).astype(np.uint32))
    return (c | ((np.signbit(r) & ~nan).astype(np.uint32) << 7)).astype(np.uint8)


def _groups(x: np.ndarray) -> tuple[np.ndarray, int]:
    pad = (-len(x)) % GROUP
    if pad:
        x = np.concatenate([x, np.zeros(pad, dtype=x.dtype)])
    return x.reshape(-1, GROUP), pad


def _ratio(g: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """g / scale per group. A group whose FP16 scale rounds to 0 (all |x| tiny) quantizes to 0:
    it decodes to 0 either way, and this keeps the bytes defined (no NaN-to-int cast)."""
    s = scale.astype(np.float32)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s != 0, g / s, np.float32(0))


def encode(t: torch.Tensor, encoding: int, int4_v1: bool = False) -> bytes:
    """`int4_v1`: INT4 with the scale absmax/7 and no search, the bytes attach protocol v1 fixes
    for paired devices (devices/fixtures/v1); the mesh's INT4 decodes the same way."""
    x = t.detach().to(torch.float32).contiguous().view(-1)
    if encoding == FP16:                 # torch's cast: numpy's bits (round to nearest even), vectorised
        return x.to(torch.float16).numpy().tobytes()
    x = x.numpy()
    if encoding == FP32:
        return x.tobytes()
    g, _ = _groups(x)
    absmax = np.abs(g).max(axis=1)
    if encoding == INT8:
        scale = np.maximum(absmax / 127.0, 1e-8).astype(np.float16)
        q = np.clip(np.rint(_ratio(g, scale)), -127, 127).astype(np.int8)
        return scale.tobytes() + q.tobytes()
    if encoding == FP8:
        a = np.abs(g)
        scale = np.maximum(np.where(np.isnan(a), np.float32(0), a).max(axis=1) / 448.0, 1e-8).astype(np.float16)
        return scale.tobytes() + _fp8_codes(_ratio(g, scale)).tobytes()
    if encoding == INT4 and int4_v1:
        scale = np.maximum(absmax / 7.0, 1e-8).astype(np.float16)
        q = np.clip(np.rint(_ratio(g, scale)), -8, 7).astype(np.int8)
    elif encoding in (INT4, INT4H):
        if encoding == INT4H:
            g = g @ _H
        scale, q = _int4(g)
    if encoding in (INT4, INT4H):
        q = (q.astype(np.int16) + 8).astype(np.uint8).reshape(-1)
        packed = (q[0::2] | (q[1::2] << 4)).astype(np.uint8)
        return scale.tobytes() + packed.tobytes()
    raise ValueError(f"unknown encoding {encoding}")


def _int4(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(FP16 scale per group, q in -8..7). The full-range scale lets the negative extreme reach -8;
    each group then keeps the clip ratio in _CLIP with the least squared error."""
    full = np.maximum(np.maximum(g.max(axis=1) / 7.0, -g.min(axis=1) / 8.0), 1e-8)
    best_s = best_q = best_e = None
    for c in _CLIP:
        s = (full * c).astype(np.float16)
        q = np.clip(np.rint(_ratio(g, s)), -8, 7)
        e = ((q * s.astype(np.float32)[:, None] - g) ** 2).sum(axis=1)
        if best_e is None:
            best_s, best_q, best_e = s, q, e
        else:
            m = e < best_e
            best_s, best_q, best_e = np.where(m, s, best_s), np.where(m[:, None], q, best_q), np.where(m, e, best_e)
    return best_s.astype(np.float16), best_q.astype(np.int8)


def decode(data: bytes, encoding: int, shape: tuple[int, ...]) -> torch.Tensor:
    numel = int(np.prod(shape)) if shape else 0
    if encoding == FP16:                 # widened by torch (vectorised); numpy's astype is a scalar loop
        return torch.from_numpy(np.frombuffer(data, dtype=np.float16)[:numel].copy()).float().view(*shape)
    if encoding == FP32:
        x = np.frombuffer(data, dtype=np.float32)
    else:
        ngroups = -(-numel // GROUP)
        scale = np.frombuffer(data[: 2 * ngroups], dtype=np.float16).astype(np.float32)
        body = np.frombuffer(data[2 * ngroups:], dtype=np.uint8)
        if encoding == INT8:
            q = body.view(np.int8).astype(np.float32).reshape(ngroups, GROUP)
        elif encoding == FP8:
            q = _FP8_DECODE[body].reshape(ngroups, GROUP)
        elif encoding in (INT4, INT4H):
            lo = (body & 0x0F).astype(np.int16) - 8
            hi = (body >> 4).astype(np.int16) - 8
            q = np.empty(lo.size * 2, dtype=np.float32)
            q[0::2], q[1::2] = lo, hi
            q = q.reshape(ngroups, GROUP)
        else:
            raise ValueError(f"unknown encoding {encoding}")
        x = q * scale[:, None]
        if encoding == INT4H:
            x = x @ _H
        x = x.reshape(-1)
    return torch.from_numpy(np.ascontiguousarray(x[:numel])).view(*shape)


def to_proto(t: torch.Tensor, encoding: int) -> pb.Tensor:
    return pb.Tensor(data=encode(t, encoding), encoding=encoding, shape=list(t.shape))


def from_proto(msg: pb.Tensor) -> torch.Tensor:
    return decode(msg.data, msg.encoding, tuple(msg.shape))


def row_step(dim: int) -> int:
    """Rows a cut must be a multiple of so each piece holds whole encoding groups: then the pieces'
    encodings, joined by concat_rows, are byte for byte the encoding of the uncut rows."""
    return GROUP // math.gcd(max(1, dim), GROUP)


def concat_rows(parts: list[pb.Tensor]) -> pb.Tensor:
    """Row pieces of one tensor (same encoding and row shape, cut at whole groups: row_step) as one
    Tensor, without decoding: FP32/FP16 data joins as is; grouped encodings keep every piece's
    scales first, then every piece's body, as encode() lays out the uncut tensor."""
    if len(parts) == 1:
        return parts[0]
    enc, tail = parts[0].encoding, tuple(parts[0].shape[1:])
    scales, bodies, rows = [], [], 0
    for i, t in enumerate(parts):
        if t.encoding != enc or tuple(t.shape[1:]) != tail or not t.shape:
            raise ValueError("row pieces differ in encoding or row shape")
        numel = int(np.prod(t.shape))
        rows += int(t.shape[0])
        if enc in (FP32, FP16):
            want = numel * (4 if enc == FP32 else 2)
            if len(t.data) != want:
                raise ValueError("row piece data does not match its shape")
            bodies.append(t.data)
            continue
        if i < len(parts) - 1 and numel % GROUP:
            raise ValueError("row piece is not cut at a whole encoding group")
        ngroups = -(-numel // GROUP)
        body = ngroups * GROUP if enc in (INT8, FP8) else ngroups * GROUP // 2
        if len(t.data) != 2 * ngroups + body:
            raise ValueError("row piece data does not match its shape")
        scales.append(t.data[:2 * ngroups])
        bodies.append(t.data[2 * ngroups:])
    return pb.Tensor(data=b"".join(scales + bodies), encoding=enc, shape=[rows, *tail])


class FrameError(ValueError):
    """A frame or framed reply that does not match its run-length header."""


def make_frame(parts: list[pb.Tensor]) -> pb.Tensor:
    """Items' Tensors ([rows, hidden], one encoding) as one frame [total rows, hidden]: their data
    joined unchanged, so each item's bytes are what its own Tensor would carry."""
    return pb.Tensor(data=b"".join(t.data for t in parts), encoding=parts[0].encoding,
                     shape=[sum(int(t.shape[0]) for t in parts), int(parts[0].shape[1])])


def split_frame(frame: pb.Tensor, rows: list[int]) -> list[pb.Tensor]:
    """The items' Tensors of a frame. The header comes from the wire: every length is checked
    against the data before anything is cut."""
    if len(frame.shape) != 2 or not frame.shape[1] or frame.encoding not in NAMES \
            or not rows or any(n <= 0 for n in rows) or sum(rows) != frame.shape[0]:
        raise FrameError("frame shape does not match its rows")
    hidden, enc = int(frame.shape[1]), frame.encoding
    sizes = [wire_bytes(n * hidden, enc) for n in rows]
    if sum(sizes) != len(frame.data):
        raise FrameError("frame data does not match its rows")
    out, a = [], 0
    for n, size in zip(rows, sizes):
        out.append(pb.Tensor(data=frame.data[a:a + size], encoding=enc, shape=[n, hidden]))
        a += size
    return out


def expand_frame(batch: pb.ExpertBatch) -> None:
    """A framed ExpertBatch into per-item tensors, in place."""
    if any(w.HasField("tensor") for w in batch.items):
        raise FrameError("a framed batch carries no other rows")
    for w, t in zip(batch.items, split_frame(batch.frame, [w.frame_rows for w in batch.items])):
        w.tensor.CopyFrom(t)
        w.frame_rows = 0
    batch.ClearField("frame")


def frame_results(res: pb.ExpertBatchResult) -> None:
    """The OK items' outputs as one frame, in place (left per item if they cannot share one)."""
    ok = [r for r in res.items if r.status == pb.OK]
    if not ok or any(len(r.output.shape) != 2 or r.output.encoding != ok[0].output.encoding
                     or r.output.shape[1] != ok[0].output.shape[1] for r in ok):
        return
    res.frame.CopyFrom(make_frame([r.output for r in ok]))
    for r in ok:
        r.ClearField("output")


def unframe_results(res: pb.ExpertBatchResult, rows: list[int]) -> None:
    """A framed reply into per-item outputs, in place. `rows`: each item's rows, as sent."""
    if len(rows) != len(res.items):
        raise FrameError("framed reply does not match the items sent")
    ok = [(r, n) for r, n in zip(res.items, rows) if r.status == pb.OK]
    if any(r.HasField("output") for r, _ in ok):
        raise FrameError("framed reply also carries per-item outputs")
    for (r, _), t in zip(ok, split_frame(res.frame, [n for _, n in ok])):
        r.output.CopyFrom(t)
    res.ClearField("frame")


def wire_bytes(dim: int, encoding: int) -> int:
    """Payload bytes of one `dim`-vector (INT4H is the same size as INT4)."""
    if encoding == FP32:
        return 4 * dim
    if encoding == FP16:
        return 2 * dim
    ngroups = -(-dim // GROUP)
    body = ngroups * GROUP if encoding in (INT8, FP8) else ngroups * GROUP // 2
    return 2 * ngroups + body


# Policies under which every LAN copy of an expert is reached with the same encoding, so which copy
# answered never changes the rows (replicas may cross boards and zones).
UNIFORM_POLICIES = ("fp16", "fp32", "auto")
POLICIES = ("hybrid", "fp16", "int4", "fp32", "auto")


PREFILL_MIN_ROWS = 16        # one item's rows; a decode step (speculate.MAX_DRAFT is 6) never qualifies
PREFILL_EDGE_LAYERS = 2      # the first and last layers matter most to the next token


def prefill_encoding(mode: str, base: int, layer: int, n_layers: int, policy: str, lan: bool, slow: bool) -> int:
    """--prefill-compress: the encoding of one layer's prefill rows on one link. Only on `slow`
    links (LAN, another board): FP16 on the edge layers, `mode` between them, and never wider than
    the link's `base`. Full precision (`fp32`) is never compressed. Nor is an internet peer:
    a spot check can only catch tampering above the wire's noise (verify.TOLERANCE)."""
    if mode == "off" or policy == "fp32" or not lan or not slow:
        return base
    edge = layer < PREFILL_EDGE_LAYERS or layer >= n_layers - PREFILL_EDGE_LAYERS
    want = FP16 if edge else (FP8 if mode == "fp8" else INT8)
    return want if wire_bytes(GROUP, want) < wire_bytes(GROUP, base) else base


def choose_encoding(policy: str, src_board: int, dst_board: int, server_board: int = 0, lan: bool = True) -> int:
    """Hybrid rule (the default): FP16 on a board and on server links, INT8 between Board 1 and
    Board 2. `fp32`: full precision on every link. `auto`: full precision on LAN links (a decode
    step's rows are a few KB, far below a LAN's bandwidth), FP16 to internet peers. `int4`: INT4
    between boards and to internet peers, as INT4H (INT4 with each group Hadamard-rotated).

    Internet peers (`lan` False) are not the owner's machines, and a spot check can only catch
    tampering larger than the wire's own noise, so every policy but `fp32` and `int4` sends them
    FP16 (tolerance 5e-3, where INT4's is 5e-2; verify.TOLERANCE)."""
    if policy == "fp32" or (policy == "auto" and lan):
        return FP32
    if policy == "int4" and (not lan or src_board != dst_board):
        return INT4H
    if policy in ("auto", "fp16") or not lan or src_board == dst_board:
        return FP16
    if server_board in (src_board, dst_board):
        return FP16
    return INT8
