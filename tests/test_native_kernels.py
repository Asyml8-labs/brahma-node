# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma's Rust kernels (brahma._native) against the torch/qkern kernels, and the fallback.

The native module is optional: the tests that need it skip when it is not built (no Rust
toolchain), and the fallback tests run either way.
"""
import sys

import numpy as np
import pytest
import torch

from brahma import kernels, qkern
from brahma.kernels import ExpertKernel

try:
    from brahma import _native
except ImportError:
    _native = None

needs_native = pytest.mark.skipif(_native is None, reason="brahma._native not built")


ALL_DTYPES = {"fp32", "fp16", "bf16", "int8"}


@pytest.fixture
def native_on(monkeypatch):
    """Native kernels on for every dtype (the default set leaves FP32 to torch on macOS)."""
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", set(ALL_DTYPES))
    old = kernels.native_mode()
    kernels.set_native("on")
    yield
    kernels.set_native(old)


@pytest.fixture
def native_off():
    old = kernels.native_mode()
    kernels.set_native("off")
    yield
    kernels.set_native(old)


def _expert(hidden=256, ffn=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {k: (torch.randn(*s, generator=g) * 0.05).half()
            for k, s in (("gate", (ffn, hidden)), ("up", (ffn, hidden)), ("down", (hidden, ffn)))}


def _torch(w, dt):
    k = ExpertKernel(w, dt)
    k.nat = False                       # this kernel always takes the torch/qkern path
    return k


def _rel(a, b):
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


# (dtype, torch reference dtype, reference weights rounded to, tolerance). FP16 and BF16 weights
# run in FP32 arithmetic natively, so they are held to the FP32 kernel built from the same FP16 or
# BF16 weights (torch's own FP16/BF16 paths also round the activations); INT8 is qkern's arithmetic,
# within kernels.INT8_TOL of how the host's C compiler rounds it (bit for bit with clang on macOS).
CASES = [(torch.float32, torch.float32, None, 1e-5), (torch.float16, torch.float32, None, 1e-5),
         (torch.bfloat16, torch.float32, torch.bfloat16, 1e-5), (torch.int8, torch.int8, None, kernels.INT8_TOL)]


@needs_native
@pytest.mark.parametrize("dt,ref,wround,tol", CASES)
@pytest.mark.parametrize("rows", [1, 3, 8, 125])
def test_native_expert_matches_torch(native_on, dt, ref, wround, tol, rows):
    w = _expert(seed=rows)
    x = torch.randn(rows, 256, generator=torch.Generator().manual_seed(1)) * 2
    k = ExpertKernel(w, dt)
    assert kernels.native_kernel(k) is not None
    rw = w if wround is None else {n: v.to(wround) for n, v in w.items()}
    with torch.no_grad():
        got, want = k(x), _torch(rw, ref)(x)
    assert got.shape == want.shape and got.dtype == torch.float32
    assert _rel(got, want) < tol


@needs_native
def test_native_bf16_is_closer_than_torch_bf16(native_on):
    """BF16 weights with FP32 activations (native) against the torch BF16 path, which also rounds
    the activations: measured from the FP32 kernel of the FP16 weights, native is closer."""
    w = _expert(seed=11)
    x = torch.randn(16, 256, generator=torch.Generator().manual_seed(3)) * 2
    with torch.no_grad():
        exact = _torch(w, torch.float32)(x)
        nat = ExpertKernel(w, torch.bfloat16)(x)
        tb = _torch(w, torch.bfloat16)(x)
    assert _rel(nat, exact) < _rel(tb, exact)


@needs_native
def test_bf16_mmla_opt_in(native_on):
    k = ExpertKernel(_expert(seed=5), torch.bfloat16)
    nk = _native.Expert.from_kernel("bf16-mmla", 256, 128, kernels._np(k.gu), kernels._np(k.d))
    x = torch.randn(4, 256)
    want = kernels._native_forward(kernels.native_kernel(k), x, 256)
    assert nk.dtype == "bf16" and nk.path in ("neon-bfmmla", "generic-bf16-rounded")
    assert _rel(kernels._native_forward(nk, x, 256), want) < 2e-2


def test_default_dtypes(monkeypatch):
    """FP32 is not in the set until fp32_placement() has timed it, on any OS."""
    monkeypatch.delenv("BRAHMA_NATIVE_DTYPES", raising=False)
    for plat in ("darwin", "linux", "win32"):
        monkeypatch.setattr(sys, "platform", plat)
        assert kernels._default_native_dtypes() == {"fp16", "bf16", "int8"}
    monkeypatch.setenv("BRAHMA_NATIVE_DTYPES", "int8, fp16")
    assert kernels._default_native_dtypes() == {"int8", "fp16"}


@needs_native
def test_fp32_goes_to_the_faster_kernel_as_timed_here(monkeypatch):
    """The real timing on this machine: FP32 joins the native set exactly when time_fp32 says the
    Rust kernel is faster, and the status line shows the times."""
    from brahma import hwprobe
    hwprobe.forget()
    own = {"fp16", "bf16", "int8"}
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", own)
    monkeypatch.setattr(kernels, "_MEASURED_DTYPES", own)
    old = kernels.native_mode()
    try:
        status = kernels.set_native("auto")
        r = hwprobe.measured("fp32_kernel", lambda: None, lambda: None,
                             key=f"{_native.__version__}/t{kernels._threads()}")
        assert isinstance(r["native"], bool) and ("fp32" in own) == r["native"]
        assert ("fp32 on native" if r["native"] else "fp32 on torch") in status
        assert len(r["torch_ms"]) == len(r["native_ms"]) == 2
    finally:
        kernels.set_native(old)
        hwprobe.forget()


@needs_native
def test_dtypes_outside_the_set_stay_on_torch(native_on, monkeypatch):
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", {"int8"})
    k32, k8 = ExpertKernel(_expert(), torch.float32), ExpertKernel(_expert(), torch.int8)
    assert kernels.native_kernel(k32) is None and kernels.native_kernel(k8) is not None
    assert kernels.run_layer([(k32, torch.randn(1, 256)), (k8, torch.randn(1, 256))]) is None


@needs_native
def test_native_int8_is_qkern_bit_for_bit(native_on):
    # clang contracts qkern's `x - d*q` into an FMA as native does; other compilers differ within
    # kernels.INT8_TOL (test_native_expert_matches_torch covers them)
    if qkern.lib() is None or "neon" not in qkern.STATUS or sys.platform != "darwin":
        pytest.skip("qkern's NEON build with clang (macOS) is the bit-exact reference")
    w = _expert(1024, 512, 4)
    x = torch.randn(9, 1024, generator=torch.Generator().manual_seed(2)) * 3
    with torch.no_grad():
        assert torch.equal(ExpertKernel(w, torch.int8)(x), _torch(w, torch.int8)(x))


@needs_native
@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16, torch.int8])
def test_native_rows_are_one_row_calls(native_on, dt):
    """Batched decode: row i of an n-row call is bit for bit the one-row call, at any thread count."""
    k = ExpertKernel(_expert(seed=3), dt)
    X = torch.randn(7, 256, generator=torch.Generator().manual_seed(5))
    alone = torch.cat([k(X[i:i + 1]) for i in range(7)])
    assert torch.equal(k.rows(X), alone)
    for threads in (1, 3, 8):
        assert torch.equal(kernels._native_forward(kernels.native_kernel(k), X, 256, threads), alone)


@needs_native
def test_run_layer_equals_separate_calls(native_on):
    ks = [ExpertKernel(_expert(seed=i), dt) for i, dt in
          enumerate([torch.float32, torch.int8, torch.float16, torch.bfloat16, torch.float32])]
    xs = [torch.randn(m, 256, generator=torch.Generator().manual_seed(m)) for m in (1, 4, 1, 2, 0)]
    alone = [k(x) for k, x in zip(ks, xs)]
    for threads in (1, 4):
        ys = kernels.run_layer(list(zip(ks, xs)), threads)
        assert all(torch.equal(a, b) for a, b in zip(ys, alone))


def test_run_layer_declines_without_native(native_off):
    k = ExpertKernel(_expert(), torch.float32)
    assert kernels.run_layer([(k, torch.randn(1, 256))]) is None


@needs_native
@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16, torch.int8])
def test_prompt_sized_calls_take_the_gemm(native_on, monkeypatch, dt):
    """A call past native_rows_max() rows (a prompt pass) runs as FP32 BLAS GEMMs (ExpertKernel.gemm)
    instead of the Rust kernels, which are built for decode: a Granite node with them took 11.3 s
    to a 6,000-token prompt's first token against 4.1 s on the torch path (2026-11-19). Smaller
    calls stay native, and run_layer declines a layer with a prompt-sized call, so the node's own
    path runs it (each expert through __call__, so the GEMM). Only with BRAHMA_NATIVE_GEMM_ROWS set."""
    monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", "auto")
    k = ExpertKernel(_expert(), dt)
    big = kernels.native_rows_max(dt, qkern.CUT_THREADS) + 1
    xb = torch.randn(big, 256, generator=torch.Generator().manual_seed(1))
    xs = torch.randn(4, 256, generator=torch.Generator().manual_seed(2))
    assert torch.equal(k(xb), k.gemm(xb))
    assert torch.equal(k(xs), kernels._native_forward(kernels.native_kernel(k), xs, 256))
    assert kernels.run_layer([(k, xb)]) is None
    assert kernels.run_layer([(k, xs)]) is not None
    # the GEMM is FP32 arithmetic on the same weights: FP16 widened exactly, so FP32's kernel
    ref = {torch.float32: torch.float32, torch.float16: torch.float32, torch.bfloat16: torch.float32,
           torch.int8: torch.int8}[dt]
    w = _expert()
    if dt == torch.bfloat16:
        w = {n: t.to(torch.bfloat16).to(torch.float16) for n, t in w.items()}
    tol = kernels.INT8_TOL if dt == torch.int8 else 1e-5
    assert _rel(k.gemm(xb), _torch(w, ref)(xb)) < tol


@needs_native
def test_an_items_kernel_does_not_depend_on_its_batch(native_on, monkeypatch):
    """An item gets the same kernel, so the same bits, alone or beside others and on any thread.
    Node._native_layer sizes run_layer's pool by the items in the call, and torch's thread count is
    per OS thread (a pool worker keeps the one it started with); the Rust-or-GEMM cut-off followed
    both, so on a one-thread host a 21-row item ran on the Rust kernels next to another expert's item
    and as a GEMM alone, and a scatter-gather frame changed a reply's numbers."""
    monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", "auto")          # the cut-off exists only with the hand-over on
    monkeypatch.setattr(qkern, "CUT_THREADS", 1)
    k, k2 = ExpertKernel(_expert(seed=1), torch.float16), ExpertKernel(_expert(seed=2), torch.float16)
    n = kernels.native_rows_max(torch.float16, 1) + 1           # a GEMM at one thread, Rust at two
    assert n <= kernels.native_rows_max(torch.float16, 2)
    g = torch.Generator().manual_seed(4)
    x, x1 = torch.randn(n, 256, generator=g), torch.randn(1, 256, generator=g)
    pairs = [(k, x), (k2, x1)]
    ys = kernels.run_layer(pairs, threads=2) or [kk(xx) for kk, xx in pairs]   # as the node runs it
    assert torch.equal(ys[0], k.gemm(x)) and torch.equal(ys[1], k2(x1))
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(4)                                 # this thread's own count
        assert torch.equal(k(x), k.gemm(x))
    finally:
        torch.set_num_threads(old)


@needs_native
def test_gemm_rows_override(native_on, monkeypatch):
    """BRAHMA_NATIVE_GEMM_ROWS sets the hand-over row count; unset (the default) or 0 keeps every
    call on the Rust kernels, so a row's bits never depend on what shares its call."""
    k = ExpertKernel(_expert(), torch.float16)
    x = torch.randn(500, 256, generator=torch.Generator().manual_seed(3))
    for off in (None, "0"):
        monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", off)
        assert torch.equal(k(x), kernels._native_forward(kernels.native_kernel(k), x, 256))
        assert kernels.run_layer([(k, x)]) is not None
    monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", "8")
    assert kernels.native_rows_max(torch.float16, 1) == 8
    assert torch.equal(k(x), k.gemm(x))


@needs_native
def test_native_reads_kernel_tensors_in_place(native_on):
    k = ExpertKernel(_expert(), torch.float32)
    x = torch.randn(2, 256)
    y0 = k(x)
    k.gu.mul_(2)                         # the native expert reads these same bytes
    k2 = _torch(_expert(), torch.float32)
    k2.gu.mul_(2)
    assert _rel(k(x), k2(x)) < 1e-5 and not torch.equal(k(x), y0)


@needs_native
def test_buffers_are_checked():
    w = _expert()
    k = ExpertKernel(w, torch.float32)
    nk = _native.Expert.from_kernel("fp32", 256, 128, k.gu.numpy(), k.d.numpy())
    x = np.zeros((2, 256), np.float32)
    nk.forward(x, np.zeros((2, 256), np.float32))
    with pytest.raises(ValueError):
        nk.forward(np.zeros((2, 255), np.float32), np.zeros((2, 256), np.float32))
    with pytest.raises(ValueError):
        nk.forward(x, np.zeros((3, 256), np.float32))
    ro = np.zeros((2, 256), np.float32)
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        nk.forward(x, ro)
    with pytest.raises((TypeError, ValueError)):
        nk.forward(x.astype(np.float64), np.zeros((2, 256), np.float32))
    with pytest.raises((TypeError, ValueError)):
        nk.forward(np.zeros((256, 4), np.float32)[:, :2].T, np.zeros((2, 256), np.float32))   # not contiguous
    with pytest.raises(ValueError):
        _native.Expert.from_kernel("fp32", 256, 64, k.gu.numpy(), k.d.numpy())            # wrong shape
    with pytest.raises(ValueError):
        _native.Expert.from_kernel("int8", 256, 128, k.gu.numpy(), k.d.numpy())           # no scales
    with pytest.raises(ValueError):
        _native.Expert.from_kernel("fp8", 256, 128, k.gu.numpy(), k.d.numpy())
    out = np.zeros((2, 256), np.float32)
    with pytest.raises(ValueError):
        _native.run_layer([nk, nk], [x, x], [out, out])                                   # same output twice
    # an input that is (part of) an output: a shared and a mutable view of the same floats
    buf = np.zeros((4, 256), np.float32)
    with pytest.raises(ValueError):
        nk.forward(buf[:2], buf[:2])
    with pytest.raises(ValueError):
        nk.forward(buf[1:3], buf[:2])
    nk.forward(buf[:2], buf[2:])                                                          # side by side is fine
    with pytest.raises(ValueError):
        _native.run_layer([nk, nk], [buf[:2], x], [out, buf[:2]])                         # one job's input, another's output
    _native.run_layer([nk, nk], [buf[:2], x], [out, buf[2:]])


def _expert_file(w) -> bytes:
    """A canonical expert file (brahma/expert_format.py)."""
    from brahma import expert_format
    return expert_format.encode(torch.cat([w["gate"], w["up"]], 0), w["down"])


@needs_native
@pytest.mark.parametrize("dt", ["fp32", "fp16", "bf16", "int8"])
@pytest.mark.parametrize("mmap", [True, False])
def test_expert_file_loads(native_on, tmp_path, dt, mmap):
    w = _expert(seed=7)
    p = tmp_path / "L0.E0.safetensors"
    p.write_bytes(_expert_file(w))
    nk = _native.Expert.from_file(str(p), dt, mmap)
    assert (nk.hidden, nk.ffn, nk.dtype) == (256, 128, dt)
    k = ExpertKernel(w, kernels.DTYPES[dt])
    x = torch.randn(3, 256)
    got = kernels._native_forward(nk, x, 256)
    assert torch.equal(got, k(x))           # the same weights by either route: the same bits


@needs_native
def test_bad_expert_files_are_refused(tmp_path):
    blob = bytearray(_expert_file(_expert()))
    p = tmp_path / "e.safetensors"
    for bad in (blob[:-2], blob + b"\0\0", blob.replace(b'"version":"1"', b'"version":"2"'),
                blob.replace(b'"F16"', b'"F32"', 1), b"\xff" * 16):
        p.write_bytes(bytes(bad))
        with pytest.raises(ValueError):
            _native.Expert.from_file(str(p), "fp16")
    with pytest.raises(OSError):
        _native.Expert.from_file(str(tmp_path / "missing.safetensors"), "fp16")


@needs_native
def test_native_linear_matches_qlinear():
    w = torch.randn(36, 96) * 0.1
    x = torch.randn(5, 96)
    q = qkern.QLinear(w)
    lin = _native.Linear.from_q8(q.q.numpy(), q.s.numpy(), 36, 96)
    out = np.zeros((5, 36), np.float32)
    lin.forward(x.numpy(), out)
    # without a C compiler (Windows) q is qkern's torch fallback, which rounds a few inputs one step away
    assert _rel(torch.from_numpy(out), q(x)) < kernels.INT8_TOL
    lin32 = _native.Linear.from_rows(w.numpy(), 36, 96, "fp32")
    lin32.forward(x.numpy(), out)
    assert _rel(torch.from_numpy(out), x @ w.T) < 1e-5


@needs_native
def test_self_check_and_features():
    ok, msg = _native.self_check()
    assert ok, msg
    f = _native.features()
    assert set(f["paths"]) == {"fp32", "fp16", "bf16", "int8"}


def test_off_keeps_the_torch_path(native_off):
    k = ExpertKernel(_expert(), torch.float32)
    assert kernels.native() is None and kernels.native_kernel(k) is None
    x = torch.randn(2, 256)
    assert torch.equal(k(x), _torch(_expert(), torch.float32)(x))
    assert kernels.NATIVE_STATUS.startswith("off")


def test_auto_falls_back_when_the_module_is_missing(monkeypatch):
    old = kernels.native_mode()
    import brahma
    monkeypatch.setitem(sys.modules, "brahma._native", None)      # import now raises ImportError
    monkeypatch.delattr(brahma, "_native", raising=False)
    try:
        status = kernels.set_native("auto")
        assert kernels.native() is None and "not installed" in status
        k = ExpertKernel(_expert(), torch.int8)
        x = torch.randn(3, 256)
        assert torch.equal(k(x), _torch(_expert(), torch.int8)(x))
        with pytest.raises(RuntimeError):
            kernels.set_native("on")
    finally:
        monkeypatch.undo()
        kernels.set_native(old)


@needs_native
def test_failed_self_check_is_not_used(monkeypatch):
    old = kernels.native_mode()
    monkeypatch.setattr(_native, "self_check", lambda: (False, "simulated failure"), raising=False)
    try:
        assert "self-check failed" in kernels.set_native("auto") and kernels.native() is None
        with pytest.raises(RuntimeError):
            kernels.set_native("on")
    finally:
        monkeypatch.undo()
        kernels.set_native(old)


def test_bad_mode_is_refused():
    with pytest.raises(ValueError):
        kernels.set_native("maybe")


@needs_native
def test_auto_precision_is_native_fp16_counted_as_fp32(native_on, monkeypatch):
    """With the native kernels, `auto` precision runs FP16 kernels (FP32 arithmetic on the FP16
    file's weights) where it ran FP32, and the node advertises and reports them as FP32."""
    import test_precision_accuracy as tpa
    from brahma import verify
    assert kernels.exact_dtype() == torch.float16 and kernels.numeric_dtype(torch.float16) == torch.float32
    assert kernels.numeric_dtype(torch.bfloat16) == torch.bfloat16
    fake, plan, infos = tpa._fake_node(hosted=10, budget=0.0)          # FP16 expert files
    plan()
    assert fake.kernel_dtype == torch.float16 and {"xprec": "fp32"} in infos
    fake, plan, infos = tpa._fake_node(hosted=100, budget=310.0)       # fits at FP16
    plan()
    assert fake.kernel_dtype == torch.float16 and {"xprec": "fp32"} in infos
    assert verify.kernel_of(kernels.numeric_dtype(torch.float16)) == verify.K_FP32
    # numbers: native FP16 against the torch FP32 kernel of the same file
    w = _expert(seed=13)
    x = torch.randn(4, 256, generator=torch.Generator().manual_seed(4))
    assert _rel(ExpertKernel(w, torch.float16)(x), _torch(w, torch.float32)(x)) < 1e-5


def test_auto_precision_stays_fp32_without_native(native_off):
    assert kernels.exact_dtype() == torch.float32 and kernels.numeric_dtype(torch.float16) == torch.float16


def test_rows_are_not_called_exact_while_large_calls_go_to_gemm(monkeypatch):
    """Hot-expert copies cut an expert's rows across hosts only when a row's bits cannot depend on
    its call; a call handed to BLAS GEMM gives no such promise."""
    if kernels.native() is None:
        pytest.skip("Rust kernels not built")
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", {"fp32", "fp16", "bf16", "int8"})
    monkeypatch.setattr(kernels, "GPU", None)
    monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", "auto")
    assert not kernels.rows_exact(torch.float32)
    monkeypatch.setattr(kernels, "_GEMM_ROWS_ENV", None)
    assert kernels.rows_exact(torch.float32)
    monkeypatch.setattr(kernels, "GPU", "vulkan:0")          # a GPU's batches: not row-exact
    assert not kernels.rows_exact(torch.float32)


# -- ggml block formats (native/ggml-sys): Rust only, quantized at load ------------------------


@needs_native
@pytest.mark.parametrize("dt", ["q8_0", "q6_k", "q5_k", "q4_k"])       # mxfp4: tests/test_weights.py
def test_ggml_experts_close_to_fp32_and_rows_exact(native_on, dt):
    H, F = 512, 256
    g = torch.Generator().manual_seed(7)
    w = {n: (torch.randn(*s, generator=g) * 0.03).half() for n, s in
         (("gate", (F, H)), ("up", (F, H)), ("down", (H, F)))}
    x = torch.randn(6, H, generator=g)
    want = ExpertKernel(w, torch.float32)(x)
    k = ExpertKernel(w, dt)
    assert k.hidden == H and k.ffn == F and not k.exact and kernels.rows_exact(dt)
    y = k(x)
    err = float((y - want).norm() / want.norm())
    # relative L2 on random weights (no outliers): Q8_0 ~1.5%, Q6_K ~3.6%, Q5_K ~6.6%, Q4_K ~12.5%
    assert err < {"q8_0": 0.03, "q6_k": 0.06, "q5_k": 0.1, "q4_k": 0.18}[dt], err
    assert torch.equal(k.rows(x), y)
    assert torch.equal(torch.cat([k(x[i:i + 1]) for i in range(6)]), y)
    assert k.nbytes == pytest.approx(3 * H * F * kernels.GGML_BYTES[dt])
    with pytest.raises(ValueError):
        k.raw()
    out = kernels.run_layer([(k, x[:2]), (k, x[2:])])
    assert torch.equal(torch.cat(out), y)


@needs_native
def test_ggml_refuses_shapes_that_are_not_whole_blocks(native_on):
    w = {"gate": torch.zeros(96, 160).half(), "up": torch.zeros(96, 160).half(), "down": torch.zeros(160, 96).half()}
    with pytest.raises(ValueError):
        ExpertKernel(w, "q4_k")
    assert ExpertKernel(w, "q8_0").hidden == 160


def test_ggml_needs_the_rust_kernels(native_off):
    w = {n: torch.zeros(*s).half() for n, s in (("gate", (256, 256)), ("up", (256, 256)), ("down", (256, 256)))}
    with pytest.raises(RuntimeError):
        ExpertKernel(w, "q4_k")
