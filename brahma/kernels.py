# SPDX-License-Identifier: AGPL-3.0-only
"""Compute-ready expert weights.

Experts are stored as FP16 with gate and up already fused (expert_format.py: `gate_up` [2F, H] and `down`
[H, F]). The old hot path upcast all three matrices to FP32 on every call, and that copy cost
4-7x the matmuls themselves. A kernel is built once, when the expert enters the RAM cache:

  * gate and up are one matrix (the file's `gate_up`, used as it is), so one matmul replaces two;
  * FP32 kernels are pre-transposed (`x @ W` is the fastest FP32 layout here);
  * FP16 kernels keep the row-major layout and use half the RAM, for nodes whose
    hosted set doesn't fit at FP32. Where the native library built they run in it
    (qkern.swiglu_f16: FP16 weights, FP32 arithmetic); else `F.linear` in FP16;
  * INT8 kernels (dtype torch.int8) hold Q8 blocks (qkern: int8 weights, one FP32 scale per 32)
    at 1.125 bytes a weight, and run gate+up, SiLU and down in one native call. They are lossy, so
    `exact` is False and the cache reads the FP16 file for checksums and transfers.

A built FP32 or INT8 kernel can be saved as a node-local kernel file (tensors() / from_tensors();
lru.py), so the next cache miss of that expert is one read instead of a rebuild.

With Brahma's Rust kernels built (brahma._native, native/), `--native-kernels auto` (the default)
runs every kernel above through them once they pass a self-check at startup: FP32 and FP16 weights
in FP32 arithmetic (FP16 widened in the kernel), BF16 with BFMMLA, INT8 with qkern's exact
arithmetic on SMMLA, and a layer's experts in one call (run_layer) on a persistent thread pool
without the GIL. They read this module's own tensors in place. `off`, or no module, leaves the
torch/qkern path below exactly as it is; `on` refuses to start without them. With
BRAHMA_NATIVE_GEMM_ROWS set (off by default) they take calls of up to native_rows_max() rows: a
prompt pass's larger calls then run as FP32 BLAS GEMMs instead (ExpertKernel.gemm; FP16 and BF16
weights widened exactly into a reused buffer), and run_layer declines a layer that has one, so
the node's own path runs it.

A model whose experts clamp their SwiGLU (arch.json `swiglu_limit`, DeepSeek-V4: the gate clamped to
<= limit and up to [-limit, limit] before SiLU(gate) * up) gives its kernels that limit (`limit`; the
node's expert cache sets it per model, lru.py). Every path applies it: the Rust kernels take it per
call (and keep clamped experts off the GPU), the torch paths clamp `glu`'s inputs, and qkern's fused
INT8 and FP16 kernels, which have no clamp, hand clamped calls to the same arithmetic in torch.

ggml block formats (GGML_DTYPES: q8_0, q6_k, q5_k, q4_k; 8.5 to 4.5 bits a weight) run only in the
Rust kernels, which quantize the FP16 file's weights at load and compute with ggml's CPU dot products
(native/ggml-sys). Their dtype is the name string; there is no torch path for them, and they are lossy
(`exact` is False), so the cache reads the FP16 file for checksums and transfers.

With a GPU (`--gpu`, set_gpu: ggml's Metal, Vulkan, CUDA or ROCm backend in brahma._native), every
native expert built after set_gpu runs there (on a GPU that shares the host's memory it reads the
same bytes in place); INT8 has no GPU kernel and stays on the CPU. With `--gpu-experts` set to a size
or `auto` (set_gpu_experts) they are built on the CPU instead, and the token node's engine keeps
copies of the most-routed ones in that much GPU memory (rustforward.py, native/engine/src/hot.rs). GPU results agree with the CPU
kernels to FP16 activation rounding, so on a GPU node FP16 kernels count as FP16 (numeric_dtype) and
rows are not batch-exact (rows_exact).

Measured per call, single thread (Granite 1024x512 / Qwen 2048x1408 experts):
  old FP16->FP32 upcast + SwiGLU   0.18 / 1.08 ms
  FP16 kernel                      0.05 / 0.25 ms
  FP32 kernel                      0.016 / 0.13 ms
"""
from __future__ import annotations

import logging
import os
import platform
import threading
import time

import torch
import torch.nn.functional as F

from . import qkern
from .qkern import glu
from .weights import is_relu2, stored_format
from .config import NATIVE_MODES      # auto | on | off (--native-kernels)
from .config import parse_gpu_experts

log = logging.getLogger("brahma.kernels")

# ggml block formats, most exact first, with bytes per weight (block scales included). Models can be
# stored at mxfp4, q8_0 or q4_k (expert_format.BLOCKS); all but mxfp4 are also quantized from FP16 files.
GGML_BYTES = {"q8_0": 34 / 32, "q6_k": 210 / 256, "q5_k": 176 / 256, "q4_k": 144 / 256, "mxfp4": 17 / 32}
GGML_DTYPES = tuple(GGML_BYTES)
# Columns (hidden and ffn) a ggml format needs whole blocks of: Q8_0 and its Q8_0 activations work in
# 32s, the K-quants and their Q8_K activations in 256s.
GGML_BLOCK = {"q8_0": 32, "q6_k": 256, "q5_k": 256, "q4_k": 256, "mxfp4": 32}

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16, "int8": torch.int8,
          **{n: n for n in GGML_DTYPES}}

# Precisions whose kernel is costly to build from the FP16 file (widen and transpose, quantize): a
# node keeps a kernel file for them, named by these strings. FP16 kernels are the file's own
# tensors; BF16 is one cheap cast.
KERNEL_FILE_DTYPES = (torch.float32, torch.int8, *GGML_DTYPES)
KERNEL_FILE_NAMES = ("fp32", "int8", *GGML_DTYPES)

# RAM per expert relative to its FP16 file, by kernel dtype (INT8: 1 byte + a 4-byte scale per 32).

RAM_FACTOR = {torch.float32: 2.0, torch.float16: 1.0, torch.bfloat16: 1.0, torch.int8: 1.125 / 2,
              **{n: b / 2 for n, b in GGML_BYTES.items()}}


def is_ggml(dtype) -> bool:
    return isinstance(dtype, str) and dtype in GGML_BYTES


def ggml_fits(dtype: str, hidden: int, ffn: int) -> bool:
    """This expert shape is whole blocks of the ggml format."""
    b = GGML_BLOCK[dtype]
    return hidden % b == 0 and ffn % b == 0


def ram_factor(dtype: torch.dtype) -> float:
    return RAM_FACTOR.get(dtype, 1.0)


def _probe_expert(hidden: int, ffn: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(*shape, generator=g) * 0.02).half()
            for k, shape in (("gate", (ffn, hidden)), ("up", (ffn, hidden)), ("down", (hidden, ffn)))}


_COST: dict[tuple, float] = {}
_X86 = platform.machine().lower() in ("x86_64", "amd64")
_ROWS_EXACT: dict[tuple, bool] = {}          # (weight shape, dtype, rows bucket, threads) -> rows() may batch


def rows_bucket(n: int) -> int:
    """The row count a batched form is checked at for an n-row call: n itself up to 64 rows (a BLAS
    picks its algorithm by the exact count: on Linux x86 torch's BF16 product of 40 rows differed
    from its one-row calls where 64 rows matched), then the power of two at or above n, so a check
    is done once per batch size seen (at most the number of chats) and never for every large n."""
    n = int(n)
    return n if n <= 64 else 1 << (n - 1).bit_length()


_PRECISION: dict[tuple[int, int], tuple[float, float, float]] = {}


def precision_costs(hidden: int, ffn: int) -> tuple[float, float, float]:
    """(FP32 row, FP16 row, FP32 reload) seconds for one SwiGLU expert of this shape on this host.

    The reload is what a cache miss costs at FP32: reading a saved FP16 expert back and widening it
    into an FP32 kernel. Measured once per shape and process. FP16 matmul speed varies by two orders
    of magnitude across CPUs (about 3 times slower than FP32 on Apple silicon, 59 to 110 times on
    Graviton with torch aarch64), so `auto` precision compares these instead of assuming FP16 is
    the cheap fallback."""
    key = (int(hidden), int(ffn))
    if key not in _PRECISION:
        w = _probe_expert(hidden, ffn)
        t32 = ExpertKernel(w, torch.float32).cost()
        t16 = ExpertKernel(w, torch.float16).cost()
        _PRECISION[key] = (t32, t16, _reload_cost(w, torch.float32))
    return _PRECISION[key]


def _reload_cost(w: dict, dtype: torch.dtype) -> float:
    """Best of 3: a cache miss at this precision. FP32 and INT8 misses read the node's kernel file
    (lru.py) when it has one, so that is what is timed; other precisions parse the FP16 expert file."""
    from . import weights
    blob = bytearray(weights.expert_bytes(w))
    k = ExpertKernel(weights.parse_expert(blob), dtype)
    kblob = bytearray(weights.encode(k.tensors())) if dtype in KERNEL_FILE_DTYPES else None
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        if kblob is not None:
            ExpertKernel.from_tensors(weights.decode(bytearray(kblob))[0], dtype, k.ffn)
        else:
            ExpertKernel(weights.parse_expert(bytearray(blob)), dtype)
        best = min(best, time.perf_counter() - t0)
    return best


_BF16: dict[tuple[int, int], float] = {}


def bf16_cost(hidden: int, ffn: int) -> float:
    """Seconds for one row through a BF16 SwiGLU kernel of this shape on this host (measured once per
    shape and process). Graviton runs BF16 kernels about as fast as FP32 at half the RAM and the bytes
    read, where FP16 is two orders of magnitude slower; on CPUs without BF16 instructions it is slow."""
    key = (int(hidden), int(ffn))
    if key not in _BF16:
        _BF16[key] = ExpertKernel(_probe_expert(hidden, ffn), torch.bfloat16).cost()
    return _BF16[key]


_F16_NATIVE: dict[tuple, bool] = {}          # FP16 weight shape -> the native kernel is the faster here
F16_KERNEL = os.environ.get("BRAHMA_FP16_KERNEL", "auto")       # auto | native | torch


def f16_native(gu: torch.Tensor, d: torch.Tensor) -> bool:
    """Whether FP16 kernels of this shape run in qkern (FP16 weights, FP32 arithmetic) or in torch.
    torch's FP16 matmul runs at FP32 speed on Apple silicon and 59 to 110 times slower on Graviton;
    the native kernel is near bandwidth speed on both. With `auto` the two are timed once per shape
    and process on a one-row call, and the faster is used for every call, rows() included."""
    if qkern.lib() is None or F16_KERNEL == "torch":
        return False
    if F16_KERNEL == "native":
        return True
    key = (tuple(gu.shape), tuple(d.shape))
    if key not in _F16_NATIVE:
        f = int(d.shape[1])
        x = torch.randn(1, int(gu.shape[1]))

        def native():
            qkern.swiglu_f16(gu, d, f, x)

        def plain():
            h = F.linear(x.to(torch.float16), gu).float()
            F.linear((F.silu(h[:, :f]) * h[:, f:]).to(torch.float16), d)
        best = {}
        with torch.no_grad():
            for name, fn in (("native", native), ("torch", plain)):
                fn()
                t = float("inf")
                for _ in range(15):
                    t0 = time.perf_counter()
                    fn()
                    t = min(t, time.perf_counter() - t0)
                best[name] = t
        _F16_NATIVE[key] = best["native"] <= best["torch"]
    return _F16_NATIVE[key]


_INT8: dict[tuple[int, int], tuple[float, float]] = {}


def int8_cost(hidden: int, ffn: int) -> tuple[float, float]:
    """(INT8 row, INT8 reload) seconds for one SwiGLU expert of this shape on this host, measured once
    per shape and process. The row is fast where the native Q8 kernel built (qkern) and decode is
    bandwidth bound; with the torch fallback it is slow, and `auto` won't choose it. The reload is a
    cache miss: reading the FP16 file and quantizing it."""
    key = (int(hidden), int(ffn))
    if key not in _INT8:
        w = _probe_expert(hidden, ffn)
        _INT8[key] = (ExpertKernel(w, torch.int8).cost(), _reload_cost(w, torch.int8))
    return _INT8[key]


class ExpertKernel:
    __slots__ = ("gu", "d", "ffn", "dtype", "gs", "ds", "nat", "h", "act", "limit")

    def __init__(self, w: dict[str, torch.Tensor], dtype: "torch.dtype | str" = torch.float32,
                 limit: float = 0.0):
        self.dtype = dtype
        self.limit = float(limit)               # SwiGLU clamp (arch.swiglu_limit); 0: none
        self.gs = self.ds = self.act = None
        if stored_format(w):
            self._build_stored(w)
            return
        if is_relu2(w):
            self._build_relu2(w)
            return
        self.ffn = int(w["gate"].shape[0])
        self.h = int(w["gate"].shape[1])
        fused = getattr(w, "gu", None)                              # weights.Expert: gate+up as stored
        if fused is None or tuple(fused.shape) != (2 * self.ffn, int(w["gate"].shape[1])):
            fused = torch.cat([w["gate"], w["up"]], 0)
        if is_ggml(dtype):
            self._build_ggml(fused, w["down"])
            return
        if dtype == torch.int8:
            hidden = int(w["gate"].shape[1])
            if hidden % qkern.QB or self.ffn % qkern.QB:
                raise ValueError(f"INT8 kernels need hidden and ffn in multiples of {qkern.QB}, "
                                 f"got {hidden}x{self.ffn}")
            # packed Q8: gate+up [2F/4, H/32, 4, 32] int8 with scales [2F/4, H/32, 4]; down likewise
            self.gu, self.gs = qkern.quantize(fused)
            self.d, self.ds = qkern.quantize(w["down"])
            return
        gu = fused.to(dtype)                                        # [2F, H]; no copy when already dtype
        d = w["down"].to(dtype)                                   # [H, F]
        if dtype == torch.float32:
            self.gu, self.d = gu.T.contiguous(), d.T.contiguous()
        else:
            self.gu, self.d = gu.contiguous(), d.contiguous()

    def _build_ggml(self, fused: torch.Tensor, down: torch.Tensor) -> None:
        """A ggml block-format expert, quantized from the FP16 weights by the Rust kernels. It keeps
        no torch tensors: the native Expert owns the quantized weights."""
        if not ggml_fits(self.dtype, self.h, self.ffn):
            raise ValueError(f"{self.dtype} kernels need hidden and ffn in multiples of "
                             f"{GGML_BLOCK[self.dtype]}, got {self.h}x{self.ffn}")
        m = native()
        if m is None:
            raise RuntimeError(f"{self.dtype} expert kernels need Brahma's Rust kernels: {NATIVE_STATUS}")
        self.gu = self.d = None
        self.nat = m.Expert.from_f16(_np(fused.to(torch.float16)), _np(down.to(torch.float16)),
                                     self.h, self.ffn, self.dtype)

    def _build_stored(self, w: dict) -> None:
        """An expert stored in ggml blocks, run on the file's own rows (nothing is quantized here)."""
        fmt = stored_format(w)
        if self.dtype != fmt:
            raise ValueError(f"this expert is stored at {fmt} and runs at nothing else, not {self.dtype}")
        t = {"gu": w["up"] if "norm" in w else w["gate_up"], "d": w["down"],
             **{k: w[k] for k in ("norm", "eps") if k in w}}
        self.ffn = int(t["gu"].shape[0]) // (1 if "norm" in t else 2)
        self._from_ggml(self, t)

    def _build_relu2(self, w: dict) -> None:
        """An ungated ReLU² expert (Amazon Ergo: up, down, output norm and eps), run by the Rust
        kernels at a ggml format: relu(up x)², down, then the output RMS-normalised, all in one call."""
        self.ffn, self.h = int(w["up"].shape[0]), int(w["up"].shape[1])
        if not is_ggml(self.dtype):
            raise ValueError(f"ReLU² experts run at a ggml format ({', '.join(GGML_DTYPES)}), not {self.dtype}")
        if not ggml_fits(self.dtype, self.h, self.ffn):
            raise ValueError(f"{self.dtype} kernels need hidden and ffn in multiples of "
                             f"{GGML_BLOCK[self.dtype]}, got {self.h}x{self.ffn}")
        m = native()
        if m is None:
            raise RuntimeError(f"{self.dtype} expert kernels need Brahma's Rust kernels: {NATIVE_STATUS}")
        self.gu = self.d = None
        self.act = (w["norm"].detach().float().contiguous().reshape(-1), float(w["eps"]))
        self.nat = m.Expert.from_f16(_np(w["up"].to(torch.float16)), _np(w["down"].to(torch.float16)),
                                     self.h, self.ffn, self.dtype, norm=self.act[0].numpy(), eps=self.act[1])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """[n, H] FP32 in, [n, H] FP32 out. Rust kernels take calls of up to native_rows_max() rows;
        a prompt pass's many-row calls go to the torch path, whose BLAS GEMM is faster there."""
        nk = native_kernel(self)
        if nk is not None:
            if is_ggml(self.dtype) or _rows(x, self.hidden) <= native_rows_max(self.dtype, qkern.CUT_THREADS):
                return _native_forward(nk, x, self.hidden, limit=self.limit)
            return self.gemm(x)
        return self._torch_call(x)

    def gemm(self, x: torch.Tensor) -> torch.Tensor:
        """Many rows (a prompt pass) as FP32 BLAS GEMMs. FP16 and BF16 weights are widened into a
        reused FP32 buffer first (exact), so the arithmetic is the FP32 kernel's; on macOS that runs
        on the AMX units through Accelerate, on Linux through torch's BLAS. INT8 goes to qkern,
        which dequantizes and runs BLAS itself past qkern.gemm_rows() rows."""
        f, lim = self.ffn, self.limit
        x = x.reshape(-1, self.hidden).float()
        if self.dtype == torch.float32:
            return glu(x @ self.gu, f, lim) @ self.d
        if self.dtype == torch.int8:
            return qkern.swiglu(self.gu, self.gs, self.d, self.ds, f, x, limit=lim)
        n_gu, n_d = self.gu.numel(), self.d.numel()
        buf = qkern._take_scratch(n_gu + n_d)
        try:
            gu = buf[:n_gu].view(self.gu.shape)
            d = buf[n_gu:n_gu + n_d].view(self.d.shape)
            gu.copy_(self.gu)                                     # [2F, H] widened
            d.copy_(self.d)                                       # [H, F] widened
            return glu(x @ gu.t(), f, lim) @ d.t()
        finally:
            qkern._give_scratch(buf)

    def _torch_call(self, x: torch.Tensor) -> torch.Tensor:
        """The torch/qkern path: FP32 BLAS, qkern's INT8 and FP16 kernels (which widen the weights to
        FP32 and run BLAS themselves past qkern.gemm_rows() rows), BF16 through F.linear."""
        f, lim = self.ffn, self.limit
        if self.dtype == torch.float32:
            return glu(x @ self.gu, f, lim) @ self.d
        if self.dtype == torch.int8:
            return qkern.swiglu(self.gu, self.gs, self.d, self.ds, f, x, limit=lim)
        if self.dtype == torch.float16 and f16_native(self.gu, self.d):
            return qkern.swiglu_f16(self.gu, self.d, f, x, limit=lim)
        # Only the matmul inputs are reduced: SiLU x up runs in FP32 and each product is widened
        # as it comes out (torch has no FP32-output BF16/FP16 matmul on CPU).
        h = F.linear(x.to(self.dtype), self.gu).float()
        return F.linear(glu(h, f, lim).to(self.dtype), self.d).float()

    def rows(self, X: torch.Tensor) -> torch.Tensor:
        """[n, H] rows that are n separate one-row calls (batched decode: one row per chat) -> [n, H],
        row i bit for bit self(X[i:i+1]). torch.bmm over the weights broadcast to n entries runs one
        GEMV per row, so the weights are read from memory once for all n while cached, with one
        call's overhead instead of n. INT8 kernels (qkern) quantize and compute each row on its own,
        so their batched form is the n-row integer kernel (never the FP32 GEMM that a many-row
        prefill call takes); the native FP16 kernel likewise. Whether the batched form gives the one-row
        call's bits is checked once per process for this shape, dtype, thread count and row count
        (rows_bucket), at that count; if not, the rows run one by one."""
        n = X.shape[0]
        if n == 1:
            return self(X)
        if is_ggml(self.dtype):           # each (row, output) is its own ggml dot product: always exact
            return _native_forward(self.nat, X, self.hidden, limit=self.limit)
        if self.dtype == torch.bfloat16 and _X86:
            # Linux x86 CI: BF16 batched rows differed from their one-row calls for some inputs even
            # with the check run at the same row count, so no check can vouch for them: one by one.
            return torch.cat([self(X[i:i + 1]) for i in range(n)])
        nk = native_kernel(self)
        nat = nk is not None                              # Rust kernels: one n-row call, never the GEMM
        if nat:
            batched = lambda T: _native_forward(nk, T, self.hidden, limit=self.limit)
        elif self.dtype == torch.int8:
            batched = self._q8_rows
        elif self.dtype == torch.float16 and f16_native(self.gu, self.d):
            batched = self._f16_rows
        else:
            batched = self._bmm_rows
        b = rows_bucket(n)
        key = (tuple(self.gu.shape), self.dtype, nat, self.limit > 0, b, torch.get_num_threads(), qkern._threads())
        ok = _ROWS_EXACT.get(key)
        if ok is None:
            T = torch.randn(b, self.hidden, generator=torch.Generator().manual_seed(0))
            with torch.no_grad():
                ok = _ROWS_EXACT[key] = torch.equal(batched(T), torch.cat([self(T[i:i + 1]) for i in range(b)]))
        if not ok:
            return torch.cat([self(X[i:i + 1]) for i in range(n)])
        return batched(X)

    def _q8_rows(self, X: torch.Tensor) -> torch.Tensor:
        return qkern.swiglu(self.gu, self.gs, self.d, self.ds, self.ffn, X, exact_rows=True, limit=self.limit)

    def _f16_rows(self, X: torch.Tensor) -> torch.Tensor:
        return qkern.swiglu_f16(self.gu, self.d, self.ffn, X, exact_rows=True, limit=self.limit)

    def _bmm_rows(self, X: torch.Tensor) -> torch.Tensor:
        n, f = X.shape[0], self.ffn
        if self.dtype == torch.float32:
            h = torch.bmm(X.unsqueeze(1), self.gu.expand(n, *self.gu.shape)).squeeze(1)
            return torch.bmm(glu(h, f, self.limit).unsqueeze(1), self.d.expand(n, *self.d.shape)).squeeze(1)
        gu, d = self.gu.t(), self.d.t()
        h = torch.bmm(X.to(self.dtype).unsqueeze(1), gu.expand(n, *gu.shape)).squeeze(1).float()
        a = glu(h, f, self.limit).to(self.dtype)
        return torch.bmm(a.unsqueeze(1), d.expand(n, *d.shape)).squeeze(1).float()

    @property
    def hidden(self) -> int:
        return self.h

    def cost(self) -> float:
        """Seconds of math for one token row, measured alone on this host (best of 25).
        Emulation scales this, never the measured wall time, so Python bookkeeping and
        thread contention inside one host process aren't multiplied into Pi time."""
        key = (self.hidden, self.ffn, self.dtype, native_kernel(self) is not None)
        if key not in _COST:
            x = torch.randn(1, self.hidden)
            with torch.no_grad():
                self(x)
                best = float("inf")
                for _ in range(25):
                    t0 = time.perf_counter()
                    self(x)
                    best = min(best, time.perf_counter() - t0)
            _COST[key] = best
        return _COST[key]

    @property
    def nbytes(self) -> int:
        if is_ggml(self.dtype):
            return int(self.nat.nbytes)
        n = self.gu.numel() * self.gu.element_size() + self.d.numel() * self.d.element_size()
        if self.gs is not None:
            n += (self.gs.numel() + self.ds.numel()) * 4
        return n

    @property
    def exact(self) -> bool:
        """True when raw() gives back the FP16 weights bit for bit (FP32 and FP16 kernels). BF16 drops
        mantissa bits and INT8 is quantized: the cache reads their FP16 file instead."""
        return self.dtype in (torch.float32, torch.float16)

    def tensors(self) -> dict[str, torch.Tensor]:
        """What a kernel file stores: this kernel's tensors exactly as it computes with them (for a
        ggml format, its blocks as uint8 rows: gate+up [2F, row bytes of H], down [H, row bytes of F])."""
        if is_ggml(self.dtype):
            g, d = self.nat.ggml_weights()
            t = {"gu": torch.frombuffer(bytearray(g), dtype=torch.uint8).view(self._gu_rows(), -1),
                 "d": torch.frombuffer(bytearray(d), dtype=torch.uint8).view(self.h, -1)}
            if self.act is not None:                      # ReLU²: up blocks in gu, plus the output norm
                t.update(norm=self.act[0], eps=torch.tensor([self.act[1]], dtype=torch.float32))
            return t
        t = {"gu": self.gu, "d": self.d}
        if self.dtype == torch.int8:
            t.update(gs=self.gs, ds=self.ds)
        return t

    @classmethod
    def from_tensors(cls, t: dict[str, torch.Tensor], dtype: torch.dtype, ffn: int,
                     limit: float = 0.0) -> "ExpertKernel":
        """A kernel from tensors() output (a kernel file), shapes and dtypes checked."""
        from .weights import WeightsError
        k = cls.__new__(cls)
        k.ffn, k.dtype, k.gs, k.ds, k.nat, k.act = int(ffn), dtype, None, None, None, None
        k.limit = float(limit)
        f2 = 2 * k.ffn
        if is_ggml(dtype):
            return cls._from_ggml(k, t)
        try:
            gu, d = t["gu"], t["d"]
            if dtype == torch.int8:
                gs, ds = t["gs"], t["ds"]
                rg, qb = qkern.RG, qkern.QB
                g, nb = int(gu.shape[0]), int(gu.shape[1])
                hidden = nb * qb
                ok = (set(t) == {"gu", "d", "gs", "ds"} and gu.dtype == d.dtype == torch.int8
                      and gs.dtype == ds.dtype == torch.float32 and g * rg == f2
                      and tuple(gu.shape) == (g, nb, rg, qb) and tuple(gs.shape) == (g, nb, rg)
                      and tuple(d.shape) == (hidden // rg, k.ffn // qb, rg, qb)
                      and tuple(ds.shape) == (hidden // rg, k.ffn // qb, rg))
                k.gs, k.ds = gs, ds
            elif dtype == torch.float32:
                h = int(gu.shape[0])
                ok = set(t) == {"gu", "d"} and gu.dtype == d.dtype == dtype and \
                    tuple(gu.shape) == (h, f2) and tuple(d.shape) == (k.ffn, h)
            else:
                h = int(gu.shape[1])
                ok = set(t) == {"gu", "d"} and gu.dtype == d.dtype == dtype and \
                    tuple(gu.shape) == (f2, h) and tuple(d.shape) == (h, k.ffn)
        except (KeyError, IndexError, ValueError):
            ok = False
        if not ok:
            raise WeightsError("kernel file tensors do not match its dtype and shape")
        k.gu, k.d = gu, d
        k.h = int(gu.shape[1]) * qkern.QB if dtype == torch.int8 else int(gu.shape[0] if dtype == torch.float32
                                                                           else gu.shape[1])
        return k

    @staticmethod
    def _from_ggml(k: "ExpertKernel", t: dict[str, torch.Tensor]) -> "ExpertKernel":
        """A ggml kernel over a kernel file's blocks, read in place; the Rust side checks the byte
        counts and that every block scale is finite."""
        from .weights import WeightsError
        m = native()
        if m is None:
            raise WeightsError(f"{k.dtype} kernel files need Brahma's Rust kernels: {NATIVE_STATUS}")
        gu, d = t.get("gu"), t.get("d")
        relu2 = set(t) == {"gu", "d", "norm", "eps"}
        if not (relu2 or set(t) == {"gu", "d"}) or gu.dtype != torch.uint8 or d.dtype != torch.uint8 \
                or gu.dim() != 2 or d.dim() != 2 or int(gu.shape[0]) != (1 if relu2 else 2) * k.ffn:
            raise WeightsError("kernel file tensors do not match its dtype and shape")
        k.h = int(d.shape[0])
        k.gu = k.d = None
        extra = {}
        if relu2:
            norm, eps = t["norm"], t["eps"]
            if norm.dtype != torch.float32 or tuple(norm.shape) != (k.h,) or eps.dtype != torch.float32 \
                    or eps.numel() != 1:
                raise WeightsError("kernel file tensors do not match its dtype and shape")
            k.act = (norm.contiguous(), float(eps.reshape(-1)[0]))
            extra = {"norm": k.act[0].numpy(), "eps": k.act[1]}
        try:
            k.nat = m.Expert.from_kernel(k.dtype, k.h, k.ffn, gu.contiguous().numpy(), d.contiguous().numpy(),
                                         gpu=GPU is not None, **extra)
        except (ValueError, TypeError) as e:
            raise WeightsError(f"kernel file refused: {e}") from None
        return k

    def _gu_rows(self) -> int:
        return self.ffn if self.act is not None else 2 * self.ffn

    def raw(self) -> dict[str, torch.Tensor]:
        """Back to {gate, up, down} for checksums, persistence and transfer (exact only when `exact`)."""
        if self.dtype == torch.int8 or is_ggml(self.dtype):
            raise ValueError(f"a {self.dtype} kernel cannot give back its exact weights; read the expert file")
        gu, d = (self.gu.T, self.d.T) if self.dtype == torch.float32 else (self.gu, self.d)
        return {"gate": gu[: self.ffn].contiguous(), "up": gu[self.ffn:].contiguous(), "down": d.contiguous()}


def is_swiglu(w) -> bool:
    return isinstance(w, dict) and {"gate", "up", "down"} <= set(w)


def expert_forward(w: dict[str, torch.Tensor], x: torch.Tensor, limit: float = 0.0) -> torch.Tensor:
    """The reference expert on [n, hidden]: SwiGLU {gate, up, down} (its gate and up clamped by `limit`,
    as glu), or a ReLU² expert {up, down, norm, eps} (expert file version 2) in FP32 arithmetic
    whatever the stored dtype."""
    if "gate" in w:
        g, u = x @ w["gate"].T, x @ w["up"].T
        if limit > 0:
            g, u = g.clamp(max=limit), u.clamp(-limit, limit)
        return (F.silu(g) * u) @ w["down"].T
    x = x.float()
    y = F.relu(x @ w["up"].float().T).square() @ w["down"].float().T
    return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + float(w["eps"])) * w["norm"].float()


# -- Brahma's Rust kernels (brahma._native) --------------------------------------------------


def _default_native_dtypes() -> set[str]:
    """Weight dtypes the native kernels take: FP16, BF16 and INT8, and FP32 once fp32_placement()
    has timed it faster than torch's FP32 kernel on this machine (native(), at load).
    BRAHMA_NATIVE_DTYPES (comma-separated) overrides the set, FP32 included."""
    env = os.environ.get("BRAHMA_NATIVE_DTYPES")
    if env is not None:
        return {d.strip() for d in env.split(",") if d.strip()}
    return {"fp16", "bf16", "int8"}


NATIVE_DTYPES = _default_native_dtypes()
# The set fp32_placement() may add FP32 to: not one BRAHMA_NATIVE_DTYPES or a caller has set
_MEASURED_DTYPES = NATIVE_DTYPES if os.environ.get("BRAHMA_NATIVE_DTYPES") is None else None
_NATIVE_LOCK = threading.Lock()
_native_mode = os.environ.get("BRAHMA_RUST_KERNELS", "auto")
_native_mod = None
_native_tried = False
NATIVE_STATUS = "not loaded"
_TORCH_DTYPE_NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16", torch.int8: "int8"}


def set_native(mode: str) -> str:
    """--native-kernels: `auto` uses brahma._native when it imports and passes its checks, `on`
    raises unless it does, `off` never uses it. Returns the status line for the node's log."""
    global _native_mode, _native_tried, _native_mod
    if mode not in NATIVE_MODES:
        raise ValueError(f"native kernels must be one of {NATIVE_MODES}, not {mode!r}")
    with _NATIVE_LOCK:
        _native_mode, _native_tried, _native_mod = mode, False, None
    m = native()
    if mode == "on" and m is None:
        raise RuntimeError(f"--native-kernels on, but the native kernels are unavailable: {NATIVE_STATUS}")
    return NATIVE_STATUS


GPU: str | None = None         # the GPU native experts run on ("metal:0"), set by set_gpu
GPU_STATUS = "cpu (not set)"


def set_gpu(spec: str) -> str:
    """--gpu: the GPU for brahma._native's experts and engines ("auto", "cpu", "metal", "vulkan",
    "cuda", "rocm" or "<api>:<index>"); also exported as BRAHMA_GPU for brahma-expertd. A named
    device that isn't there raises; `auto` without a GPU is the CPU. Returns the status line."""
    global GPU, GPU_STATUS
    m = native()                                             # its CPU self-check first, never on the GPU
    os.environ["BRAHMA_GPU"] = spec
    if m is None:
        if spec not in ("auto", "cpu"):
            raise RuntimeError(f"--gpu {spec} needs Brahma's Rust kernels: {NATIVE_STATUS}")
        GPU, GPU_STATUS = None, f"cpu (no native kernels: {NATIVE_STATUS})"
        return GPU_STATUS
    d = m.set_gpu(spec)
    if d is None:
        _, compiled = m.gpu_devices()
        GPU, GPU_STATUS = None, f"cpu (--gpu {spec}; backends built: {compiled or 'none'})"
    else:
        GPU = d["id"]
        GPU_STATUS = f"{d['id']} {d['name']}" + (" (shares host memory)" if d["shares_host_memory"] else "")
    return GPU_STATUS


GPU_EXPERTS: str | int = "all"  # --gpu-experts: "all", "auto", or a budget in bytes (0 = none)
GPU_RESERVE = 1 << 30           # `auto` leaves this much (or a tenth of the card, if more) free
def set_gpu_experts(spec) -> str | int:
    """--gpu-experts (config.parse_gpu_experts): the setting native experts and the engine's GPU
    expert cache follow from now on."""
    global GPU_EXPERTS
    GPU_EXPERTS = parse_gpu_experts(spec)
    return GPU_EXPERTS


def gpu_expert_budget() -> int:
    """GPU bytes for the engine's expert cache now: the --gpu-experts size, or under `auto` the
    GPU's free memory less the reserve. 0 without a GPU or under "all" (nothing to cache)."""
    if GPU is None or GPU_EXPERTS == "all":
        return 0
    if GPU_EXPERTS != "auto":
        return int(GPU_EXPERTS)
    d = next((d for d in native().gpu_devices()[0] if d["id"] == GPU), None)
    if d is None:
        return 0
    return max(0, d["free_bytes"] - max(GPU_RESERVE, d["total_bytes"] // 10))


def exact_dtype() -> torch.dtype:
    """The expert kernel `auto` precision uses when the hosted set fits its RAM budget. For experts
    stored in FP16 (every converted model's expert files) with the native kernels running FP16,
    that is FP16: they widen the FP16 file's weights in the kernel and
    compute in FP32, the same numbers as an FP32 kernel built from that file (it widens the same
    values ahead of time) up to summation order, from half the RAM and half the bytes read per
    token. On Granite: greedy text identical to FP32 on 8 of 8 prompts, and one node's tokens/s
    29.8 -> 57.8 (torch FP32 -> native FP16). Otherwise FP32: torch's FP16 path rounds activations."""
    if native() is not None and "fp16" in NATIVE_DTYPES:
        return torch.float16
    return torch.float32


def numeric_dtype(dt: "torch.dtype | str") -> "torch.dtype | str":
    """The precision a kernel of dtype `dt` computes at, as the mesh compares nodes (xprec for
    routing, ExpertResult.kernel for verification): native FP16 kernels over FP16-stored experts count
    as FP32 (exact_dtype)."""
    if dt == torch.float16 and GPU is None and exact_dtype() == torch.float16:
        return torch.float32
    return dt


def rows_exact(dt: torch.dtype) -> bool:
    """A row's output bits do not depend on the rows sharing its call or the thread count, so one
    expert's rows may be cut across hosts. True of the Rust FP32, FP16 and BF16 kernels (checked on
    Granite experts); not of torch's FP32 GEMM (Accelerate on macOS), nor of a GPU's."""
    # False while large calls are handed to BLAS GEMM (BRAHMA_NATIVE_GEMM_ROWS, off by default): a
    # GEMM does not promise a row the same bits whatever shares its call.
    if is_ggml(dt):
        return native() is not None and GPU is None
    return native() is not None and _TORCH_DTYPE_NAMES.get(dt) in NATIVE_DTYPES - {"int8"} \
        and GPU is None and native_rows_max(dt, qkern.CUT_THREADS) >= 1 << 62


def native_mode() -> str:
    return _native_mode


def native():
    """The brahma._native module once it has passed its checks in this process, else None."""
    global _native_mod, _native_tried, NATIVE_STATUS
    if _native_tried:
        return _native_mod
    with _NATIVE_LOCK:
        if _native_tried:
            return _native_mod
        mod, status = None, "off (--native-kernels off)"
        if _native_mode != "off":
            try:
                from . import _native as m
            except ImportError as e:
                status = f"not installed (torch/qkern kernels; build native/py to enable: {e})"
            else:
                try:
                    ok, msg = m.self_check()
                    if ok:
                        ok, msg = _torch_check(m)
                    if ok:
                        msg = _paths(m) + fp32_placement(m)
                except Exception as e:                       # a broken build must never take the node down
                    ok, msg = False, f"{type(e).__name__}: {e}"
                if ok:
                    mod, status = m, f"native {m.__version__}: {msg}"
                else:
                    status = f"self-check failed, not used: {msg}"
                    log.warning("native kernels: %s", status)
        _native_mod, NATIVE_STATUS, _native_tried = mod, status, True
        return mod


# INT8 against qkern: both compute the same Q8 quantization, but qkern is C built on the host, and the
# compiler decides whether `x - d*q` in the activation's second pass is fused (clang on macOS: yes,
# and native matches it bit for bit; gcc and the AVX2 path group it and the block scale differently).
# A one-step difference in a q2 value moves that activation by amax/(127*256), so the outputs differ
# by a few 1e-5 relative, flat in the row count (1..512) and in K (96..2048). Worst measured: 2.9e-5
# against qkern's torch fallback (unfused, another summation order) over 12 seeds, 3 shapes and 4 row
# counts; 1.1e-5 against the gcc aarch64 and AVX2 builds in CI. INT8 itself is ~1e-2 from FP32.
INT8_TOL = 5e-5


def _torch_check(m) -> tuple[bool, str]:
    """The native experts, built from torch kernels' tensors the way ExpertKernel hands them over,
    against the torch and qkern paths on this host (catches a layout or binding mismatch)."""
    w = _probe_expert(96, 64)
    x = torch.randn(5, 96, generator=torch.Generator().manual_seed(2)) * 2
    # FP16 and BF16 weights run in FP32 arithmetic natively (torch rounds the activations to FP16 or
    # BF16 as well), so they are held to the FP32 kernel built from the same FP16 or BF16 weights.
    wb = {n: v.to(torch.bfloat16) for n, v in w.items()}
    for dt, ref, rw, tol in ((torch.float32, torch.float32, w, 1e-5), (torch.float16, torch.float32, w, 1e-5),
                             (torch.bfloat16, torch.float32, wb, 1e-5), (torch.int8, torch.int8, w, INT8_TOL)):
        k, r = ExpertKernel(w, dt), ExpertKernel(rw, ref)
        r.nat = False                                        # the torch/qkern path itself
        with torch.no_grad():
            want = r(x)
        nk = _build_native(m, k)
        got = _native_forward(nk, x, k.hidden)
        err = float((got - want).abs().max() / want.abs().max().clamp_min(1e-12))
        if not err <= tol:
            return False, f"{_TORCH_DTYPE_NAMES[dt]} differs from the torch path by {err:.2e} (limit {tol:.0e})"
    return True, ""


def _paths(m) -> str:
    feats = m.features()
    return ", ".join(f"{k}={v}" for k, v in feats["paths"].items() if k in NATIVE_DTYPES) or "no dtypes"


# fp32_placement times one expert of this shape (a Granite 1B expert: hidden 1024, FFN 512)
FP32_PROBE_SHAPE = (1024, 512)
FP32_PROBE_ROWS = (1, 128)


def time_fp32(m, threads: int | None = None) -> dict:
    """Torch's FP32 expert kernel against the Rust one on one expert at FP32_PROBE_ROWS rows (best
    of several calls each, ms). FP32 goes native when the product of the two native/torch time
    ratios is under 1, so decode (1 row) and prompt-sized calls (128) count the same."""
    hidden, ffn = FP32_PROBE_SHAPE
    k = ExpertKernel(_probe_expert(hidden, ffn), torch.float32)
    k.nat = False                                            # torch's own FP32 path
    nk = _build_native(m, k)
    g = torch.Generator().manual_seed(3)
    out: dict = {"rows": list(FP32_PROBE_ROWS), "torch_ms": [], "native_ms": []}
    with torch.no_grad():
        for rows in FP32_PROBE_ROWS:
            x = torch.randn(rows, hidden, generator=g)
            runs = 20 if rows == 1 else 3
            for fn, key in ((lambda: k._torch_call(x), "torch_ms"),
                            (lambda: _native_forward(nk, x, hidden, threads), "native_ms")):
                fn()                                         # warm-up
                best = float("inf")
                for _ in range(runs):
                    t0 = time.perf_counter()
                    fn()
                    best = min(best, time.perf_counter() - t0)
                out[key].append(round(best * 1e3, 4))
    out["native"] = fp32_native_faster(out["torch_ms"], out["native_ms"])
    return out


def fp32_native_faster(torch_ms: list[float], native_ms: list[float]) -> bool:
    """The product of the native/torch time ratios over the timed row counts is under 1."""
    ratio = 1.0
    for t, n in zip(torch_ms, native_ms):
        ratio *= max(n, 1e-6) / max(t, 1e-6)
    return ratio < 1.0


def _fp32_before() -> dict:
    """FP32's placement before it was timed: torch where FP32 matmuls run on Accelerate (the AMX
    units, about 6x the NEON kernel on Apple silicon), the Rust kernels elsewhere. Only used when
    the timing fails."""
    import sys
    return {"native": sys.platform != "darwin"}


def _fp32_timing_valid(v) -> bool:
    """A kept time_fp32() result: the flag and three equal-length lists of numbers (anything else
    is timed again)."""
    if not (isinstance(v, dict) and isinstance(v.get("native"), bool)):
        return False
    lists = [v.get(key) for key in ("rows", "torch_ms", "native_ms")]
    return all(isinstance(xs, list) and len(xs) == len(lists[0]) > 0 and
               all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in xs) for xs in lists)


def fp32_placement(m) -> str:
    """Times FP32 on this machine (time_fp32, once per CPU fingerprint, hwprobe.measured) and adds
    FP32 to NATIVE_DTYPES when the Rust kernel is faster, or leaves it to torch. Nothing changes
    when BRAHMA_NATIVE_DTYPES or a caller has set the dtypes. Returns a note for the status line."""
    if _MEASURED_DTYPES is None or NATIVE_DTYPES is not _MEASURED_DTYPES:
        return ""
    from . import hwprobe
    threads = _threads()
    r = hwprobe.measured("fp32_kernel", lambda: time_fp32(m, threads), _fp32_before,
                         key=f"{getattr(m, '__version__', '?')}/t{threads}",
                         valid=_fp32_timing_valid)
    if r["native"]:
        NATIVE_DTYPES.add("fp32")
    else:
        NATIVE_DTYPES.discard("fp32")
    where = "native" if r["native"] else "torch"
    if "torch_ms" in r:
        times = ", ".join(f"{rows} rows {t} against {n} ms" for rows, t, n in
                          zip(r["rows"], r["torch_ms"], r["native_ms"]))
        return f"; fp32 on {where} (torch against native: {times})"
    return f"; fp32 on {where} (not timed)"


def _np(t: torch.Tensor):
    """A CPU tensor as a NumPy array over the same memory (16-bit floats as int16 bits)."""
    t = t.detach().contiguous()
    if t.dtype in (torch.float16, torch.bfloat16):
        t = t.view(torch.int16)
    return t.numpy()


def _build_native(m, k: "ExpertKernel", gpu: bool = False):
    """A brahma._native.Expert reading this kernel's own tensors in place; on the GPU if `gpu` and
    --gpu opened one (the startup checks build theirs on the CPU)."""
    dt = _TORCH_DTYPE_NAMES[k.dtype]
    if k.dtype == torch.int8:
        return m.Expert.from_kernel(dt, k.hidden, k.ffn, _np(k.gu), _np(k.d), _np(k.gs), _np(k.ds), gpu=gpu)
    return m.Expert.from_kernel(dt, k.hidden, k.ffn, _np(k.gu), _np(k.d), gpu=gpu)


_NATIVE_WARNED: set = set()


def native_kernel(k: "ExpertKernel"):
    """This kernel's native counterpart (built on first use), or None when native kernels are off or
    can't take it."""
    nk = getattr(k, "nat", None)
    if is_ggml(k.dtype):
        return nk
    if nk is False:                                          # refused before, or forced to torch
        return None
    m = native()                                             # first: loading it places FP32 (fp32_placement)
    if m is None or _TORCH_DTYPE_NAMES.get(k.dtype) not in NATIVE_DTYPES:
        return None
    if nk is None:
        try:
            nk = _build_native(m, k, gpu=GPU is not None and GPU_EXPERTS == "all")
        except (ValueError, TypeError, KeyError) as e:
            key = (k.dtype, tuple(k.gu.shape))
            if key not in _NATIVE_WARNED:
                _NATIVE_WARNED.add(key)
                log.warning("native kernels can't take a %s expert %s: %s; using torch", k.dtype, key[1], e)
            nk = False
        k.nat = nk
    return nk or None


def _threads() -> int:
    return max(1, torch.get_num_threads())


def _rows(x: torch.Tensor, hidden: int) -> int:
    return x.numel() // max(1, hidden)


# Rows per call past which the Rust kernels hand over to ExpertKernel.gemm (FP32 BLAS). They are
# built for decode, a few rows per expert, and stream each weight block once per few rows; a prompt
# pass sends an expert hundreds of rows, where a GEMM reuses every weight across all of them. On one
# Apple M4 Max a Granite 1B node with the Rust kernels took 11.3 s to a 6,000-token prompt's first
# token against 4.1 s on the torch path (bench/agent/phase1_speed.py, 2026-11-19).
#
# The crossover follows qkern's own rule for INT8, 16 x sqrt(threads) rows (qkern.gemm_rows).
# bench/native_rows.py on the M4 Max, a layer of 8 experts per call, Granite (1024x512) and Qwen3-30B
# (2048x768) shapes, FP16/BF16/INT8: the GEMM won from 16-32 rows on 1 thread, 32-64 on 4 and
# 64-256 on 16. The rule picks the faster path except near a crossover, where the worst miss was
# 1.5x (Granite INT8, 16 threads, 128 rows); past it the GEMM was 2-30x faster (results in
# bench/results/native-rows-2026-11-20/). FP32, a Rust dtype where it timed faster than torch
# (fp32_placement), takes the same rule; its crossover is not measured.
#
# Off by default since 2026-11-24: with it on, a row's bits depend on how many rows share its call,
# and hot expert copies, link-sized messages and ExpertBatch frames all cut one expert's rows and
# promise the uncut answer bit for bit (tests/test_prefill_wire.py failed with it on).
# BRAHMA_NATIVE_GEMM_ROWS turns it on: `auto` for the rule above, or a fixed row count (0 or unset
# = never hand over).
_GEMM_ROWS_ENV = os.environ.get("BRAHMA_NATIVE_GEMM_ROWS")


def native_rows_max(dtype: torch.dtype, threads: int) -> int:
    """Largest call (rows) the Rust kernels take for this dtype and thread count."""
    if _GEMM_ROWS_ENV == "auto":
        return qkern.gemm_rows(threads)
    n = int(_GEMM_ROWS_ENV or 0)
    return 1 << 62 if n <= 0 else n


def _native_forward(nk, x: torch.Tensor, hidden: int, threads: int | None = None,
                    limit: float = 0.0) -> torch.Tensor:
    shape = x.shape
    x2 = x.detach().reshape(-1, hidden)
    if x2.dtype != torch.float32:
        x2 = x2.float()
    x2 = x2.contiguous()
    out = torch.empty(x2.shape[0], hidden)
    nk.forward(x2.numpy(), out.numpy(), threads or _threads(), limit)
    return out.view(*shape[:-1], hidden)


def run_layer(items: list, threads: int | None = None) -> list[torch.Tensor] | None:
    """[(ExpertKernel, x [n, H])] -> [y [n, H]]: every expert of a layer in one native call (a
    persistent pool, the GIL released), or None when native kernels can't take all of them (the
    caller then runs its own path). Also None when any item has more rows than native_rows_max(): a
    prompt pass, which the caller's torch path (BLAS) runs faster. The cut-off is ExpertKernel.__call__'s
    (qkern.CUT_THREADS), not `threads`: callers size the pool by the items in the call, and an item's kernel,
    so its bits, must not depend on what shares its call. The call takes one SwiGLU clamp: items
    whose kernels' limits differ (two models') are None too."""
    m = native()
    if m is None or not items:
        return None
    nks, xs, outs, shapes = [], [], [], []
    limit = getattr(items[0][0], "limit", 0.0)
    for k, x in items:
        nk = native_kernel(k) if isinstance(k, ExpertKernel) else None
        if nk is None or k.limit != limit or _rows(x, k.hidden) > native_rows_max(k.dtype, qkern.CUT_THREADS):
            return None
        x2 = x.detach().reshape(-1, k.hidden)
        if x2.dtype != torch.float32:
            x2 = x2.float()
        x2 = x2.contiguous()
        nks.append(nk)
        xs.append(x2)
        outs.append(torch.empty(x2.shape[0], k.hidden))
        shapes.append(x.shape)
    m.run_layer(nks, [x.numpy() for x in xs], [o.numpy() for o in outs], threads or _threads(), limit)
    return [o.view(*s[:-1], o.shape[1]) for o, s in zip(outs, shapes)]


def _kernel_list(model_dir: str, fmt: str) -> str:
    return os.path.join(model_dir, "experts", f"kernels.{fmt}.json")


def quantize_experts(model_dir: str, fmt: str, threads: int = 0, log_every: int = 500) -> dict:
    """Write `experts/<eid>.<fmt>.kernel` next to every expert file of a converted model: the ggml
    blocks a node would otherwise build on each miss, so a node of a 4-bit model reads them straight
    in (lru.py, shipped kernel files). Each names its expert file by release digest and size. Files
    already current are kept. The Rust quantizer releases the GIL, so threads use every core."""
    import glob
    import hashlib
    import json
    from concurrent.futures import ThreadPoolExecutor
    from . import weights as W
    if not is_ggml(fmt):
        raise ValueError(f"{fmt!r} is not a ggml format ({', '.join(GGML_DTYPES)})")
    if native() is None:
        raise RuntimeError(f"quantizing needs Brahma's Rust kernels: {NATIVE_STATUS}")
    W.require_current(model_dir)
    files = sorted(glob.glob(os.path.join(model_dir, "experts", "*" + W.EXPERT_EXT)))
    if not files:
        raise FileNotFoundError(f"no expert files in {model_dir}/experts")
    done = {"written": 0, "kept": 0, "bytes": 0}
    lock = threading.Lock()
    t0 = time.perf_counter()

    def count(key: str, nbytes: int = 0) -> None:
        with lock:
            done[key] += 1
            done["bytes"] += nbytes
            n = done["written"] + done["kept"]
        if log_every and n % log_every == 0:
            log.warning("quantized %d/%d experts to %s (%.0f s)", n, len(files), fmt, time.perf_counter() - t0)

    def one(path: str) -> None:
        out = path[:-len(W.EXPERT_EXT)] + f".{fmt}{W.KERNEL_EXT}"
        buf = W.read_bytes(path)
        digest = W.digest_bytes(buf)
        try:
            meta = W.read_kernel(out)[1]
            if meta.get("dtype") == fmt and meta.get("src_digest") == digest:
                return count("kept")
        except (W.WeightsError, OSError, ValueError):
            pass
        w = W.parse_expert(buf)
        if not (is_swiglu(w) or is_relu2(w)):
            raise ValueError(f"{os.path.basename(path)}: not a SwiGLU or ReLU² expert")
        k = ExpertKernel(w, fmt)
        W.write_kernel(out, k.tensors(), {"dtype": fmt, "ffn": str(k.ffn), "src_digest": digest,
                                          "src_size": str(os.path.getsize(path))})
        count("written", os.path.getsize(out))

    with ThreadPoolExecutor(max_workers=threads or os.cpu_count() or 1) as ex:
        list(ex.map(one, files))
    done["experts"], done["seconds"] = len(files), round(time.perf_counter() - t0, 1)

    # Write kernel digest list for the format
    _write_kernel_digest_list_for_release(model_dir, fmt, files, W)
    return done


def _write_kernel_digest_list_for_release(model_dir: str, fmt: str, expert_paths: list, W) -> None:
    """Write <model>/experts/kernels.<fmt>.json with sha256 digests of all kernel files for release signing."""
    import hashlib
    import json
    import os
    import tempfile

    experts = {}
    for path in expert_paths:
        eid = os.path.basename(path)[: -len(W.EXPERT_EXT)]
        kernel_path = path[:-len(W.EXPERT_EXT)] + f".{fmt}{W.KERNEL_EXT}"
        kernel_bytes = W.read_bytes(kernel_path)
        meta = W.read_kernel(kernel_path)[1]
        src_digest = meta.get("src_digest", "")
        sha = hashlib.sha256(kernel_bytes).hexdigest()
        experts[eid] = {
            "file": os.path.basename(kernel_path),
            "sha256": f"sha256:{sha}",
            "src_digest": src_digest
        }

    digest_list = {"version": 1, "format": fmt, "experts": experts}

    kernel_list_path = _kernel_list(model_dir, fmt)
    tmp_fd = None
    tmp_path = None
    try:
        tmp_fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(kernel_list_path), prefix=".kernels_tmp_")
        with os.fdopen(tmp_fd, "w") as f:
            json.dump(digest_list, f, indent=2)
        tmp_fd = None
        os.replace(tmp_path, kernel_list_path)
        tmp_path = None
    finally:
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
