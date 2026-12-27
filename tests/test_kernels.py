# SPDX-License-Identifier: AGPL-3.0-only
import torch

from brahma.kernels import ExpertKernel
from brahma.lru import LRUExpertCache
from brahma.kernels import expert_forward
from brahma.verify import expert_digest as weights_checksum   # the checksum brahma-expertd serves (hosting.rs)


def _expert(h=64, f=48, dtype=torch.float16):
    g = torch.Generator().manual_seed(0)
    return {k: (torch.randn(*s, generator=g) * 0.1).to(dtype)
            for k, s in (("gate", (f, h)), ("up", (f, h)), ("down", (h, f)))}


def test_kernels_match_reference():
    w = _expert()
    x = torch.randn(3, 64)
    ref = expert_forward({k: v.float() for k, v in w.items()}, x)
    assert torch.allclose(ExpertKernel(w, torch.float32)(x), ref, atol=1e-5)
    y16 = ExpertKernel(w, torch.float16)(x)
    assert y16.dtype == torch.float32
    assert (y16 - ref).abs().max() < 2e-3 * ref.abs().max() + 1e-3


def test_raw_roundtrip_is_exact():
    w = _expert()
    for dt in (torch.float32, torch.float16):
        k = ExpertKernel(w, dt)
        raw = k.raw()
        assert all(torch.equal(raw[n].half(), w[n]) for n in w)
        assert weights_checksum(raw) == weights_checksum(w)
    assert ExpertKernel(w, torch.float16).nbytes * 2 == ExpertKernel(w, torch.float32).nbytes


def test_cache_prepares_once_and_persists_raw(tmp_path):
    w = _expert()
    from brahma import weights
    weights.write_expert(str(tmp_path / "L0.E0.safetensors"), w)
    c = LRUExpertCache(str(tmp_path), 1, keep_fp16=True, prepare=lambda d: ExpertKernel(d, torch.float32))
    k = c.get("L0.E0")
    assert isinstance(k, ExpertKernel) and c.get("L0.E0") is k
    assert weights_checksum(c.get_raw("L0.E0")) == weights_checksum(w)
    c.put("L0.E1", _expert(), dirty=True)           # evicts E0; E1 is dirty, then evict E1
    c.put("L0.E2", _expert(), dirty=False)
    back = weights.read_expert(str(tmp_path / "L0.E1.safetensors"))
    assert set(back) == {"gate", "up", "down"} and back["gate"].dtype == torch.float16


# -- INT8 (Q8) kernels ---------------------------------------------------------------------------

import pytest  # noqa: E402

from brahma import kernels as kernels_mod, qkern  # noqa: E402


def _qkern_native(k):
    """Runs in qkern's C library (without the Rust kernels)."""
    return kernels_mod.f16_native(k.gu, k.d)


def _rel(a, b):
    return float((a - b).norm() / b.norm())


@pytest.fixture
def torch_fallback(monkeypatch):
    """The path a host without a C compiler takes."""
    monkeypatch.setattr(qkern, "_LIB", None)
    monkeypatch.setattr(qkern, "_TRIED", True)


def test_int8_kernel_close_to_reference():
    w = _expert(h=64, f=64)
    x = torch.randn(3, 64)
    ref = expert_forward({k: v.float() for k, v in w.items()}, x)
    k8 = ExpertKernel(w, torch.int8)
    y = k8(x)
    assert y.dtype == torch.float32 and y.shape == ref.shape
    assert _rel(y, ref) < 0.02                                  # Q8 weights; activations ~15 bits
    assert k8.hidden == 64 and k8.cost() > 0


def test_native_int8_matches_torch_fallback(monkeypatch):
    """The compiled kernel and the torch fallback compute the same quantized product."""
    if qkern.lib() is None:
        pytest.skip(f"no native INT8 kernel here: {qkern.STATUS}")
    from brahma import kernels
    w = _expert(h=96, f=64)
    x = torch.randn(5, 96, generator=torch.Generator().manual_seed(0)) * 4
    k = ExpertKernel(w, torch.int8)
    k.nat = False                       # qkern's C library, not the Rust kernels
    native = k(x)
    monkeypatch.setattr(qkern, "_LIB", None)
    ref = ExpertKernel(w, torch.int8)
    ref.nat = False
    ref = ref(x)
    # The same quantization; how the C compiler rounds x - d*q can move one q2 step (kernels.INT8_TOL)
    assert float((native - ref).abs().max() / ref.abs().max()) < kernels.INT8_TOL


def test_int8_kernel_is_lossy_and_smaller():
    w = _expert(h=64, f=64)
    k8, k16 = ExpertKernel(w, torch.int8), ExpertKernel(w, torch.float16)
    assert k8.nbytes * 2 == k16.nbytes * 1.125                  # 1 byte + a 4-byte scale per 32 weights
    assert not k8.exact and not ExpertKernel(w, torch.bfloat16).exact
    assert k16.exact and ExpertKernel(w, torch.float32).exact
    with pytest.raises(ValueError):
        k8.raw()                                                 # never a silently wrong checksum
    with pytest.raises(ValueError):
        ExpertKernel(_expert(h=64, f=48), torch.int8)           # ffn not in whole 32-blocks


@pytest.mark.parametrize("fallback", [False, True])
def test_qlinear_any_shape(request, fallback):
    if fallback:
        request.getfixturevalue("torch_fallback")
    g = torch.Generator().manual_seed(3)
    w, b = torch.randn(37, 50, generator=g), torch.randn(37, generator=g)
    x = torch.randn(2, 3, 50, generator=g)
    y = qkern.QLinear(w, b)(x)
    assert y.shape == (2, 3, 37)
    assert _rel(y, x @ w.T + b) < 0.01


def test_qlinear_threads_split_rows(monkeypatch):
    """A matrix big enough to split across threads (an LM head) gives the one-thread answer."""
    g = torch.Generator().manual_seed(4)
    w, x = torch.randn(4100, 1024, generator=g) * 0.02, torch.randn(1, 1024, generator=g)
    lin = qkern.QLinear(w)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        one = lin(x)
        torch.set_num_threads(3)
        assert torch.allclose(lin(x), one)
    finally:
        torch.set_num_threads(old)
    assert _rel(one, x @ w.T) < 0.01


def test_int8_cost_is_measured_and_cached():
    from brahma import kernels
    row, reload = kernels.int8_cost(64, 32)
    assert row > 0 and reload > 0
    assert kernels.int8_cost(64, 32) == (row, reload)


def test_int8_cache_keeps_exact_weights(tmp_path):
    """A lossy kernel can't give its weights back, so the cache writes the exact FP16 file before
    keeping the kernel, and checksums and transfers read that file."""
    w = _expert(h=64, f=64)
    c = LRUExpertCache(str(tmp_path), 1, keep_fp16=True, loader=lambda eid: w,
                       prepare=lambda d: ExpertKernel(d, torch.int8))
    k = c.get("L0.E0")                                           # from the loader: dirty until saved
    assert isinstance(k, ExpertKernel) and k.dtype == torch.int8
    assert (tmp_path / "L0.E0.safetensors").exists() and "L0.E0" not in c.dirty
    assert weights_checksum(c.get_raw("L0.E0")) == weights_checksum(w)
    c.put("L0.E1", _expert(h=64, f=64), dirty=True)             # evicts E0, which reloads from its file
    assert weights_checksum(c.get_raw("L0.E0")) == weights_checksum(w)


def _need_native():
    if qkern.lib() is None:
        pytest.skip(f"no native INT8 kernel here: {qkern.STATUS}")


@pytest.mark.parametrize("threads", [1, 2, 5])
def test_int8_many_rows_are_the_one_row_calls_on_any_threads(threads):
    """4-row blocks, a remainder and a second pass of rows: each row bit for bit its own one-row
    call, on any thread count (ExpertKernel.rows and batched decode rely on it)."""
    _need_native()
    w = _expert(h=128, f=96)
    k8 = ExpertKernel(w, torch.int8)
    k8.nat = False                      # qkern's C kernel, not the Rust kernels
    X = torch.randn(70, 128, generator=torch.Generator().manual_seed(5)) * 3
    with qkern.use_threads(1):
        one = torch.cat([k8(X[i:i + 1]) for i in range(70)])
    with qkern.use_threads(threads):
        assert torch.equal(k8.rows(X), one)
        assert torch.equal(qkern.swiglu(k8.gu, k8.gs, k8.d, k8.ds, k8.ffn, X, exact_rows=True), one)


def test_int8_prefill_rows_take_the_gemm_and_stay_close():
    """Past gemm_rows() an expert call dequantizes to FP32 and runs BLAS: not the integer kernel's
    bits, but as close to FP32 as it."""
    _need_native()
    w = _expert(h=128, f=96)
    k8 = ExpertKernel(w, torch.int8)
    X = torch.randn(qkern.gemm_rows(qkern.CUT_THREADS) + 9, 128, generator=torch.Generator().manual_seed(6))
    ref = expert_forward({k: v.float() for k, v in w.items()}, X)
    with qkern.use_threads(1):
        gemm, exact = k8(X), k8.rows(X)
    assert _rel(gemm, ref) < 0.02 and _rel(exact, ref) < 0.02
    assert _rel(gemm, exact) < 0.02


def test_int8_dequant_is_torch_dequantize():
    _need_native()
    q, s = qkern.quantize(torch.randn(64, 96, generator=torch.Generator().manual_seed(8)))
    buf = torch.empty(64 * 96)
    assert torch.equal(qkern._dequant_into(q, s, qkern.lib(), buf), qkern.dequantize(q, s))


def test_int8_pool_serves_concurrent_callers():
    """Several Python threads calling the kernel at once share its worker pool and each gets its
    own answer (a call never waits for a worker; the caller does what no worker takes)."""
    _need_native()
    from concurrent.futures import ThreadPoolExecutor
    w = _expert(h=256, f=512)                     # past qkern's PAR_MIN_MACS at 8 rows, so calls use the pool
    k8 = ExpertKernel(w, torch.int8)
    k8.nat = False                                # qkern's C kernel and its pool, not the Rust kernel
    xs = [torch.randn(8, 256, generator=torch.Generator().manual_seed(i)) for i in range(16)]
    with qkern.use_threads(1):
        want = [k8.rows(x) for x in xs]

    def call(x):
        with qkern.use_threads(4):
            return k8.rows(x)
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(call, xs * 3))
    assert all(torch.equal(g, want[i % 16]) for i, g in enumerate(got))
    assert qkern.lib().bq_pool_workers() >= 3


@pytest.mark.parametrize("threads", [1, 3])
def test_native_fp16_is_the_fp32_product_and_rows_are_exact(threads, monkeypatch):
    """FP16 weights widened to FP32 in the kernel: the FP32 kernel's numbers but for the order of the
    sums, and any number of rows bit for bit their one-row calls (H = 100 leaves a tail)."""
    _need_native()
    from brahma import kernels
    monkeypatch.setattr(kernels, "F16_KERNEL", "native")        # auto may pick torch's on this host
    w = _expert(h=100, f=64)
    k16, k32 = ExpertKernel(w, torch.float16), ExpertKernel(w, torch.float32)
    assert _qkern_native(k16)
    X = torch.randn(70, 100, generator=torch.Generator().manual_seed(9))
    with qkern.use_threads(1):
        one = torch.cat([k16(X[i:i + 1]) for i in range(70)])
    assert _rel(one, k32(X)) < 1e-5
    with qkern.use_threads(threads):
        assert torch.equal(k16.rows(X), one)
        assert _rel(k16(X), k32(X)) < 1e-5                       # past gemm_rows(): widen and BLAS


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("threads", [1, 3])
def test_rows_are_the_one_row_calls_at_large_batches_and_threads(dtype, threads):
    """The batched form is checked per size bucket and thread count, at the bucket's size: rows()
    is bit for bit the one-row calls at 40 rows and with several torch threads, not only at 3."""
    from brahma.kernels import rows_bucket
    assert [rows_bucket(n) for n in (2, 3, 40, 64, 65, 200)] == [2, 3, 40, 64, 128, 256]
    k = ExpertKernel(_expert(h=128, f=96), dtype)
    k.nat = False                       # the torch path's own batched forms, not the Rust kernels'
    X = torch.randn(40, 128, generator=torch.Generator().manual_seed(11))
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        assert torch.equal(k.rows(X), torch.cat([k(X[i:i + 1]) for i in range(40)]))
    finally:
        torch.set_num_threads(old)


def test_bf16_kernel_keeps_the_elementwise_part_in_fp32():
    w = _expert(h=128, f=96)
    x = torch.randn(4, 128, generator=torch.Generator().manual_seed(12))
    ref = expert_forward({k: v.float() for k, v in w.items()}, x)
    y = ExpertKernel(w, torch.bfloat16)(x)
    assert y.dtype == torch.float32 and _rel(y, ref) < 0.02


def test_fp16_kernel_choice_is_timed_once_per_shape(monkeypatch):
    from brahma import kernels
    monkeypatch.setattr(kernels, "F16_KERNEL", "auto")
    monkeypatch.setattr(kernels, "_F16_NATIVE", {})
    k = ExpertKernel(_expert(h=64, f=32), torch.float16)
    first = _qkern_native(k)
    assert len(kernels._F16_NATIVE) == (1 if qkern.lib() is not None else 0)
    assert _qkern_native(k) == first
    monkeypatch.setattr(kernels, "F16_KERNEL", "torch")
    assert not _qkern_native(k)


def test_gpu_experts_option_parses_sizes():
    from brahma import config, kernels
    try:
        assert kernels.set_gpu_experts("6G") == 6 << 30
        assert kernels.set_gpu_experts("512MiB") == 512 << 20
        assert kernels.set_gpu_experts("1.5g") == 3 << 29
        assert kernels.set_gpu_experts("none") == 0 and kernels.set_gpu_experts("0") == 0
        assert kernels.set_gpu_experts("AUTO") == "auto"
        for bad in ("lots", "-1G", True):
            with pytest.raises(ValueError):
                config.parse_gpu_experts(bad)
    finally:
        kernels.set_gpu_experts("all")


def _clamped_reference(w, x, limit):
    g, u = x @ w["gate"].float().T, x @ w["up"].float().T
    if limit:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return (torch.nn.functional.silu(g) * u) @ w["down"].float().T


def test_swiglu_limit_reaches_every_kernel_path():
    """DeepSeek-V4's SwiGLU clamp (arch.swiglu_limit) in each dtype's call, batched rows, prompt GEMM and
    layer call, on the native kernels where they run and on torch/qkern: the clamped expert, far from
    the unclamped one."""
    import pytest
    from brahma import kernels
    w = _expert(64, 64)
    w = {k: v * 4 for k, v in w.items()}
    x = torch.randn(5, 64, generator=torch.Generator().manual_seed(3))
    lim = 0.5
    want, plain = _clamped_reference(w, x, lim), _clamped_reference(w, x, 0.0)
    err = lambda y: float((y - want).abs().max() / want.abs().max())
    assert float((plain - want).abs().max() / want.abs().max()) > 0.3      # the clamp binds
    for dt, tol in ((torch.float32, 1e-5), (torch.float16, 1e-5), (torch.bfloat16, 2e-2), (torch.int8, 4e-2)):
        for native in (True, False):
            k = ExpertKernel(w, dt, limit=lim)
            if not native:
                k.nat = False
            elif kernels.native_kernel(k) is None:
                continue
            for how, y in (("call", k(x)), ("rows", k.rows(x)), ("gemm", k.gemm(x)),
                           ("expert_forward", expert_forward({n: v.float() for n, v in w.items()}, x, lim))):
                # without qkern (no C compiler), FP16 calls run torch's FP16 matmul, which rounds the activations too
                torch_f16 = dt == torch.float16 and not native and how in ("call", "rows") and not kernels.f16_native(k.gu, k.d)
                assert err(y) < (2e-3 if torch_f16 else tol), (dt, native, how, err(y))
            if native:
                assert err(kernels.run_layer([(k, x), (k, x[:2])])[0]) < tol
    if kernels.native() is not None:
        a, b = ExpertKernel(w, torch.float16, limit=lim), ExpertKernel(w, torch.float16)
        assert kernels.run_layer([(a, x), (b, x)]) is None        # one clamp per layer call
        q = ExpertKernel(w, "q8_0", limit=lim)
        assert err(q(x)) < 4e-2 and err(q.rows(x)) < 4e-2
    else:
        pytest.skip("native kernels not built")


def test_cache_clamps_each_models_kernels(tmp_path):
    """A node's expert cache gives each kernel its model's clamp (node.swiglu_limit), whether built from
    weights or read from a kernel file."""
    pytest.importorskip("brahma._native")               # brahma.node needs the native module
    from types import SimpleNamespace
    from brahma import weights
    from brahma.node import swiglu_limit
    w = _expert()
    node = SimpleNamespace(spec=SimpleNamespace(arch=SimpleNamespace(swiglu_limit=10.0)))
    c = LRUExpertCache(str(tmp_path), 4, keep_fp16=True, prepare=lambda d: ExpertKernel(d, torch.float32))
    c.swiglu_limit = lambda eid: swiglu_limit(node, eid)
    weights.write_expert(c.path("L0.E0"), w)
    assert c.get("L0.E0").limit == 10.0
    c.flush_kernel_files()
    for _ in range(2):                                  # rebuilt, then its kernel file read back
        c.cache.clear()
        assert c.get("L0.E0").limit == 10.0
    assert swiglu_limit(SimpleNamespace(spec=None), "L0.E0") == 0.0


def test_glu_act_default_is_swiglu():
    """Default act="swiglu" matches the original behavior."""
    h = torch.randn(5, 96)
    ffn = 48
    y_default = qkern.glu(h, ffn)
    y_explicit = qkern.glu(h, ffn, act="swiglu")
    assert torch.equal(y_default, y_explicit)


def test_glu_act_situ_formula():
    """act="situ" computes 4*tanh(g/4)*sigmoid(g) * 25*tanh(u/25)."""
    h = torch.randn(5, 96)
    ffn = 48
    g, u = h[:, :ffn], h[:, ffn:]
    y = qkern.glu(h, ffn, act="situ")
    want = 4 * torch.tanh(g / 4) * torch.sigmoid(g) * 25 * torch.tanh(u / 25)
    assert torch.equal(y, want)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_glu_act_situ_dtype_preserved(dtype):
    """act="situ" preserves the input dtype."""
    h = torch.randn(5, 96).to(dtype)
    ffn = 48
    y = qkern.glu(h, ffn, act="situ")
    assert y.dtype == dtype


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_glu_act_swiglu_dtype_preserved(dtype):
    """act="swiglu" preserves the input dtype."""
    h = torch.randn(5, 96).to(dtype)
    ffn = 48
    y = qkern.glu(h, ffn, act="swiglu")
    assert y.dtype == dtype


def test_glu_act_invalid_raises():
    """Unsupported activation names raise ValueError."""
    h = torch.randn(5, 96)
    ffn = 48
    for bad in ("silu", "relu", "gelu", "", "SWIGLU", "SiTu"):
        with pytest.raises(ValueError, match="Unsupported activation"):
            qkern.glu(h, ffn, act=bad)
