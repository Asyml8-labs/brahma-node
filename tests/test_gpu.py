# SPDX-License-Identifier: AGPL-3.0-only
"""The Rust engine and experts on a GPU (ggml's Metal, Vulkan, CUDA or ROCm backend) against the same
engine on the CPU kernels. Skipped where the build or machine has no GPU; on a machine without one,
Mesa's software Vulkan driver runs them (GGML_VK_VISIBLE_DEVICES=0, docs/architecture.md "GPU backends").
GPUs multiply with FP16 activations, so logits agree to about 1e-3 of their scale, not bit for bit."""
import json

import pytest
import torch

from brahma import kernels
from test_hfmoe import arch_from_config, export_model, tiny, tiny_dense
from test_rust_engine import MOE, PROMPTS, build_engine, fp16_experts, logits_of, native_expert

native = kernels.native()
GPUS = native.gpu_devices()[0] if native is not None and hasattr(native, "gpu_devices") else []
pytestmark = pytest.mark.skipif(not GPUS, reason="no GPU in this build or machine")


@pytest.fixture
def gpu():
    """The process's GPU for the test (set_gpu), the CPU again after."""
    status = kernels.set_gpu("auto")
    yield status
    kernels.set_gpu("cpu")


def model_for(mt):
    model, cfg = tiny(mt) if mt in MOE else tiny_dense(mt)
    arch = arch_from_config(cfg, slices=4)
    dense, experts = export_model(model, arch)
    return arch, dense, fp16_experts(experts)


def test_set_gpu_names_the_device_and_marks_numbers_inexact(gpu):
    assert kernels.GPU == GPUS[0]["id"] and kernels.GPU_STATUS.startswith(GPUS[0]["id"])
    assert kernels.numeric_dtype(torch.float16) == torch.float16      # not FP32-exact on a GPU
    assert not kernels.rows_exact(torch.float16)
    kernels.set_gpu("cpu")
    assert kernels.GPU is None
    with pytest.raises(ValueError):
        kernels.set_gpu("cuda:7")


def test_experts_go_to_the_gpu_and_int8_stays_on_the_cpu(gpu):
    h, f = 256, 128
    gate, up, down = torch.randn(f, h) * 0.05, torch.randn(f, h) * 0.05, torch.randn(h, f) * 0.05
    w = {"gate": gate, "up": up, "down": down}
    assert native_expert(w).gpu is None                       # placement is asked for
    e = native_expert(w, gpu=True)
    assert e.gpu == kernels.GPU and e.gpu_note is None
    x = torch.randn(4, h)
    out = torch.empty(4, h)
    e.forward(x.numpy(), out.numpy())
    a = torch.nn.functional.silu(x @ gate.half().float().T) * (x @ up.half().float().T)
    want = a @ down.half().float().T
    assert float((out - want).abs().max()) <= 5e-3 * float(want.abs().max())
    gu = torch.cat([gate, up]).half().contiguous().view(torch.int16).numpy()
    i8 = native.Expert.from_f16(gu, down.half().contiguous().view(torch.int16).numpy(), h, f, "int8", gpu=True)
    assert i8.gpu is None and "no GPU kernel" in i8.gpu_note


@pytest.mark.parametrize("mt", ["qwen3_moe", "ergo", "llama"])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "q8_0", "int8", "q4_k"])
def test_engine_on_the_gpu_gives_the_cpu_engines_tokens(mt, dtype):
    """A prompt pass and 8 greedy steps: the GPU engine's logits within 2e-2 of the CPU engine's
    scale and the same tokens. INT8 builds Q8_0 on a GPU."""
    arch, dense, experts = model_for(mt)
    kernels.set_gpu("cpu")
    cpu = build_engine(arch, dense, experts, dtype)
    try:
        kernels.set_gpu("auto")
        dev = build_engine(arch, dense, experts, dtype, gpu=True)
        assert dev.gpu == kernels.GPU and cpu.gpu is None
        tol = 2e-2 if dtype not in ("q4_k",) else 6e-2
        for ids in PROMPTS[:3]:
            sc, sg = cpu.new_session(), dev.new_session()
            want, got = logits_of(cpu, [sc], [ids])[0], logits_of(dev, [sg], [ids])[0]
            for _ in range(8):
                scale = max(1.0, float(want.abs().max()))
                assert float((got - want).abs().max()) <= tol * scale, f"{mt} {dtype}"
                tok = int(want.argmax())
                if int(got.argmax()) != tok:          # a near tie may flip; it must be one
                    top = want.topk(2).values
                    assert float(top[0] - top[1]) <= tol * scale
                want, got = logits_of(cpu, [sc], [[tok]])[0], logits_of(dev, [sg], [[tok]])[0]
    finally:
        kernels.set_gpu("cpu")



def test_startup_checks_stay_on_the_cpu_with_a_gpu_set():
    """The self-check against torch (1e-5) runs on the CPU kernels even when BRAHMA_GPU names a GPU
    before the module loads (a node's child process): on the GPU it failed and turned them off."""
    import os
    import subprocess
    import sys
    code = "from brahma import kernels; assert kernels.native() is not None, kernels.NATIVE_STATUS"
    env = {**os.environ, "BRAHMA_GPU": "auto"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
