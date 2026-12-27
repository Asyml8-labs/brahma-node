# SPDX-License-Identifier: AGPL-3.0-only
"""The Rust token-node engine (brahma._native.Engine): the raw engine with its experts in-process
must compute what RustForward computes with a torch executor (test_hfmoe checks both against
transformers)."""
import json

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
from brahma import kernels  # noqa: E402
from brahma.hfmoe import Arch, local_executor
from brahma.rustforward import RustForward  # noqa: E402
from test_hfmoe import arch_from_config, export_model, tiny, tiny_dense  # noqa: E402

native = kernels.native()
pytestmark = pytest.mark.skipif(native is None or not hasattr(native, "Engine"),
                                reason=f"no Rust engine: {kernels.NATIVE_STATUS}")

PROMPTS = [[3, 17, 42, 8, 91], [5, 60], [12, 12, 30, 4, 77, 81, 2], [44], [9, 1, 70, 33]]
MOE = ["granitemoe", "qwen2_moe", "qwen3_moe", "olmoe", "ergo", "minicpm5_moe"]
DENSE = ["llama", "qwen3"]
PRECISIONS = ["fp32", "fp16", "bf16", "q8_0", "int8", "q6_k", "q5_k", "q4_k"]
# The hidden-256 test models' matrices that can't take a precision: int8 needs rows in groups of 4
# (lm_head has 97), the ggml formats need inputs in whole blocks (256; q8_0 32) and Ergo's shared
# expert (40 wide) and dense first layer (96 wide) aren't.
_K = {"q6_k", "q5_k", "q4_k"}
FALLBACKS_256 = {
    "qwen3_moe": {"int8": ("lm_head",)},
    "ergo": {"int8": ("lm_head", "shared.down"), "q8_0": ("shared.down",),
             **{d: ("mlp.down", "shared.down") for d in _K}},
}


def fp16_experts(experts: dict) -> dict:
    """Expert weights rounded to FP16, so the torch reference and the Rust FP16 experts hold the same."""
    return {e: {k: (v.half().float() if k in ("gate", "up", "down") else v) for k, v in w.items()}
            for e, w in experts.items()}


def native_expert(w: dict, gpu: bool = False):
    if "gate" in w:
        gu = torch.cat([w["gate"], w["up"]]).half().contiguous().view(torch.int16).numpy()
        return native.Expert.from_f16(gu, w["down"].half().contiguous().view(torch.int16).numpy(), w["up"].shape[1], w["up"].shape[0], "fp16",
                                      gpu=gpu)
    return native.Expert.from_f16(w["up"].half().contiguous().view(torch.int16).numpy(), w["down"].half().contiguous().view(torch.int16).numpy(), w["up"].shape[1],
                                  w["up"].shape[0], "fp16", norm=w["norm"].float().numpy(), eps=float(w["eps"]), gpu=gpu)


def build_engine(arch: Arch, dense: dict, experts: dict, dtype: str = "fp32", skip: set = frozenset(), gpu: bool = False,
                 fallbacks=(), kv: str = "fp32"):
    """fallbacks: the matrices (name without the layer, e.g. "shared.down") expected to fall back
    to another precision because their shape doesn't fit `dtype`'s blocks; any other fallback fails."""
    eng = native.Engine(json.dumps(arch.record()), dtype, arch.norm_shift, kv)

    def put(name, t):
        t = t.detach().float().contiguous()
        eng.put(name, t.numpy(), list(t.shape))
    for k in ("embed", "norm", "lm_head", "inv_freq"):
        if dense.get(k) is not None:
            put(k, dense[k])
    put("rope_scale", torch.tensor([float(dense["rope_scale"])]))
    for l, p in enumerate(dense["layers"]):
        for k, v in p.items():
            if v is None:
                continue
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if kk != "eps":
                        put(f"L{l}.{k}.{kk}", vv)
            else:
                put(f"L{l}.{k}", v)
    got = {f.split(":")[0].split(".", 1)[-1] if f.startswith("L") else f.split(":")[0] for f in eng.build()}
    assert got == set(fallbacks), f"{dtype} fell back on {sorted(got)}, expected {sorted(fallbacks)}"
    for eid, w in experts.items():
        if eid in skip:
            continue
        l, e = eid[1:].split(".E")
        eng.set_expert(int(l), int(e), native_expert(w, gpu))
    return eng


def logits_of(eng, sessions, ids, all_logits=False, remote=None):
    lb, rows, _ = eng.forward(sessions, ids, all_logits=all_logits, threads=2, remote=remote)
    return torch.frombuffer(bytearray(lb), dtype=torch.float32).view(rows, -1)


def model_for(mt, hidden=64):
    model, cfg = tiny(mt, hidden) if mt in MOE else tiny_dense(mt)
    arch = arch_from_config(cfg, slices=4)
    dense, experts = export_model(model, arch)
    return arch, dense, fp16_experts(experts)


def close(a, b, tol=1e-4):
    scale = max(1.0, float(b.abs().max()))
    assert float((a - b).abs().max()) <= tol * scale, f"max diff {(a - b).abs().max()} (scale {scale})"


@pytest.mark.parametrize("mt", MOE + DENSE)
async def test_prompt_then_decode_matches_the_wrapper(mt):
    """fp32 dense: a prompt pass, then 16 greedy decode steps, logits within 1e-4 and the same tokens."""
    arch, dense, experts = model_for(mt)
    fwd, ex = RustForward(arch, dense), local_executor(experts)
    eng = build_engine(arch, dense, experts)
    for ids in PROMPTS:
        cache, sid = fwd.new_cache(), eng.new_session()
        want = await fwd.forward(ids, cache, ex)
        got = logits_of(eng, [sid], [ids])[0]
        close(got, want)
        tok = int(want.argmax())
        for _ in range(16):
            want = await fwd.forward([tok], cache, ex)
            got = logits_of(eng, [sid], [[tok]])[0]
            close(got, want)
            assert int(got.argmax()) == int(want.argmax())
            tok = int(want.argmax())
        assert eng.length(sid) == len(ids) + 16


@pytest.mark.parametrize("mt", ["qwen3_moe", "ergo"])
@pytest.mark.parametrize("dtype", PRECISIONS)
def test_batched_step_is_each_session_alone(mt, dtype):
    """Every precision loads and decodes, and a step for several sessions gives each row bit for bit
    its one-session result. Hidden 256 so the attention and lm_head matrices fit the k-quant blocks
    and run at the precision under test; only the listed matrices may fall back."""
    arch, dense, experts = model_for(mt, hidden=256)
    eng = build_engine(arch, dense, experts, dtype, fallbacks=FALLBACKS_256[mt].get(dtype, ()))
    solo, sids = [], []
    for ids in PROMPTS:
        sid = eng.new_session()
        lg = logits_of(eng, [sid], [ids])[0]
        rows = []
        tok = int(lg.argmax())
        for _ in range(4):
            lg = logits_of(eng, [sid], [[tok]])[0]
            rows.append(lg)
            tok = int(lg.argmax())
        solo.append(rows)
    for ids in PROMPTS:
        sids.append(eng.new_session())
    nxt = [int(logits_of(eng, [s], [ids])[0].argmax()) for s, ids in zip(sids, PROMPTS)]
    for step in range(4):
        lg = logits_of(eng, sids, [[t] for t in nxt])
        for b in range(len(PROMPTS)):
            assert torch.equal(lg[b], solo[b][step]), f"{dtype} session {b} step {step}"
        nxt = [int(r.argmax()) for r in lg]
        assert torch.isfinite(lg).all()


@pytest.mark.parametrize("mt", ["qwen3_moe", "granitemoe", "ergo"])
def test_prompt_pass_equals_one_token_at_a_time(mt):
    arch, dense, experts = model_for(mt)
    eng = build_engine(arch, dense, experts)
    ids = PROMPTS[2]
    a, b = eng.new_session(), eng.new_session()
    whole = logits_of(eng, [a], [ids], all_logits=True)
    for t, tok in enumerate(ids):
        close(logits_of(eng, [b], [[tok]])[0], whole[t])


def kv_model():
    """qwen3_moe with 32-value heads (one q8_0 / q4_0 block per head) and a longer context."""
    cfg = transformers.Qwen3MoeConfig(vocab_size=97, hidden_size=64, num_hidden_layers=3, num_attention_heads=4,
                                      num_key_value_heads=2, num_experts_per_tok=2, max_position_embeddings=1024,
                                      rms_norm_eps=1e-6, intermediate_size=96, moe_intermediate_size=48,
                                      num_experts=6, head_dim=32, norm_topk_prob=True, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    arch = arch_from_config(cfg, slices=4)
    dense, experts = export_model(model, arch)
    return arch, dense, fp16_experts(experts)


KV_BYTES = {"fp32": lambda kvd: kvd * 4, "fp16": lambda kvd: kvd * 2,
            "q8_0": lambda kvd: kvd // 32 * 34, "q4_0": lambda kvd: kvd // 32 * 18}


@pytest.mark.parametrize("kv,tol", [("fp16", 2e-3), ("q8_0", 5e-2), ("q4_0", 0.25)])
def test_a_quantized_kv_cache(kv, tol):
    """Each KV type holds its format's bytes per position, gives a prompt's rows bit for bit what one
    token at a time gives and a batched step what each chat gives alone, stays near the fp32 cache's
    logits, and survives export and import."""
    arch, dense, experts = kv_model()
    ref = build_engine(arch, dense, experts)
    eng = build_engine(arch, dense, experts, kv=kv)
    assert eng.kv == kv
    ids = [(7 * i + 3) % 97 for i in range(300)]    # past one 256-key chunk
    a, b, r = eng.new_session(), eng.new_session(), ref.new_session()
    whole = logits_of(eng, [a], [ids], all_logits=True)
    close(whole, logits_of(ref, [r], [ids], all_logits=True), tol)
    kvd = arch.kv_heads * arch.head_dim
    assert eng.kv_bytes(a) == arch.layers * 2 * len(ids) * KV_BYTES[kv](kvd)
    assert ref.kv_bytes(r) == arch.layers * 2 * len(ids) * KV_BYTES["fp32"](kvd)
    for t, tok in enumerate(ids):
        assert torch.equal(logits_of(eng, [b], [[tok]])[0], whole[t]), f"row {t}"
    c = eng.new_session()
    logits_of(eng, [c], [PROMPTS[0]])
    step = logits_of(eng, [a, c], [[5], [6]])
    assert torch.equal(step[1], logits_of(eng, [eng.new_session()], [PROMPTS[0] + [6]])[0])
    ks, vs, n = eng.export_kv(a)
    d = eng.new_session()
    eng.load_kv(d, [np.frombuffer(k, dtype=np.float32) for k in ks], [np.frombuffer(v, dtype=np.float32) for v in vs], n)
    assert eng.kv_bytes(d) == eng.kv_bytes(a)
    assert torch.equal(logits_of(eng, [d], [[9]]), logits_of(eng, [a], [[9]]))


def test_a_block_kv_type_falls_back_to_fp16_for_heads_of_16():
    arch, dense, experts = model_for("qwen3_moe")
    assert build_engine(arch, dense, experts, kv="q4_0").kv == "fp16"
    with pytest.raises(ValueError):
        build_engine(arch, dense, experts, kv="q3_k")


def test_truncate_and_kv_export_import():
    arch, dense, experts = model_for("qwen3_moe")
    eng = build_engine(arch, dense, experts)
    a = eng.new_session()
    logits_of(eng, [a], [PROMPTS[0]])
    ks, vs, n = eng.export_kv(a)
    want = logits_of(eng, [a], [[7, 8]], all_logits=True)
    eng.truncate(a, n)
    assert eng.length(a) == n
    assert torch.equal(logits_of(eng, [a], [[7, 8]], all_logits=True), want)
    b = eng.new_session()
    eng.load_kv(b, [np.frombuffer(k, dtype=np.float32) for k in ks], [np.frombuffer(v, dtype=np.float32) for v in vs], n)
    assert torch.equal(logits_of(eng, [b], [[7, 8]], all_logits=True), want)
    eng.drop_session(a)
    with pytest.raises(KeyError):
        eng.length(a)


async def test_remote_experts_through_the_callback():
    """Experts the node doesn't hold go to `remote` once per layer; the result is the all-local one."""
    arch, dense, experts = model_for("qwen3_moe")
    held = build_engine(arch, dense, experts)
    far = {e for e in experts if int(e.split(".E")[1]) % 2}
    part = build_engine(arch, dense, experts, skip=far)
    calls = []

    def remote(layer, keys, xb):
        x = torch.frombuffer(bytearray(xb), dtype=torch.float32).view(len(keys), -1)
        calls.append((layer, keys))
        outs = []
        for i, (e, _) in enumerate(keys):
            assert f"L{layer}.E{e}" in far
            outs.append(native_forward(experts[f"L{layer}.E{e}"], x[i:i + 1]))
        return torch.cat(outs).contiguous().numpy().tobytes()
    a, b = held.new_session(), part.new_session()
    want = logits_of(held, [a], [PROMPTS[0]])
    got = logits_of(part, [b], [PROMPTS[0]], remote=remote)
    assert torch.equal(got, want)
    assert calls and len({c[0] for c in calls}) == len(calls)        # at most one call per layer
    with pytest.raises(ValueError):
        logits_of(part, [part.new_session()], [PROMPTS[0]])           # no remote for missing experts


def native_forward(w, x):
    out = torch.empty_like(x)
    native_expert(w).forward(x.numpy(), out.numpy())
    return out


def test_refuses_a_hybrid_config_without_its_deltanet_sizes():
    with pytest.raises(ValueError):
        native.Engine(json.dumps({"hidden": 8, "layers": 1, "heads": 1, "kv_heads": 1, "head_dim": 8, "vocab": 4,
                                  "experts": 2, "top_k": 1, "rms_eps": 1e-6, "router": "softmax_topk",
                                  "layer_types": ["linear_attention"]}), "fp32")


async def test_an_eight_expert_router_stays_close_at_q8_0():
    """Eight experts interleave in groups of 4, so where this CPU interleaves Q8_0 (Apple silicon
    with i8mm) a ggml precision builds the router Q8_0 and the routing product runs through
    ggml's packed GEMV; where it does not, the router stays FP32. Either way the engine builds
    without a fallback, and a one-row pass stays close to the FP32 router's logits. Which of the
    two a machine takes is pinned by the engine's own test (the_router_rides_the_packed_gemv_
    when_it_can_be_interleaved); this is the end-to-end guard for both."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=256, num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=64, intermediate_size=96,
                         moe_intermediate_size=48, num_experts=8, num_experts_per_tok=2,
                         decoder_sparse_step=1, mlp_only_layers=[], max_position_embeddings=128,
                         rms_norm_eps=1e-6, norm_topk_prob=True)
    torch.manual_seed(0)
    with torch.no_grad():
        model = Qwen3MoeForCausalLM(cfg).eval()
    arch = arch_from_config(cfg, slices=4)
    dense, experts = export_model(model, arch)
    experts = fp16_experts(experts)
    ids = [3, 17, 42, 8, 91, 5, 60, 12, 30, 4]
    ref = build_engine(arch, dense, experts)
    want = logits_of(ref, [ref.new_session()], [ids])
    q8 = build_engine(arch, dense, experts, "q8_0")
    close(logits_of(q8, [q8.new_session()], [ids]), want, 0.05)


# -- the node on the Rust engine (rustforward.RustForward in HFEngine) ---------------------------

def rust_engine(arch, dense, experts, precision="fp32"):
    from brahma.rustforward import RustForward
    from test_decode_batch import _engine
    return _engine(RustForward(arch, dense, precision, threads=2), experts)


def counting(ex):
    calls = []

    async def run(layer, work):
        calls.append((layer, list(work)))
        return await ex(layer, work)
    run.engine_local = True                    # nothing to record: held experts stay in-process
    return run, calls


PROMPT_TEXTS = ["hello there", "why", "a longer prompt than the rest", "ok"]


def test_a_failed_pass_leaves_every_session_as_it_was():
    arch, dense, experts = model_for("qwen3_moe")
    part = build_engine(arch, dense, experts, skip={e for e in experts if int(e.split(".E")[1]) % 2})
    a, b = part.new_session(), part.new_session()
    held = build_engine(arch, dense, experts)
    c = held.new_session()
    logits_of(held, [c], [PROMPTS[0]])

    def broken(layer, keys, xb):
        raise RuntimeError("host gone")
    with pytest.raises(ValueError):
        logits_of(part, [a, b], [PROMPTS[0], PROMPTS[1]], remote=broken)
    assert part.length(a) == part.length(b) == 0
    with pytest.raises(ValueError):
        logits_of(part, [a, b], [PROMPTS[0], []])                  # every session needs a token

    def ok(layer, keys, xb):
        x = torch.frombuffer(bytearray(xb), dtype=torch.float32).view(len(keys), -1)
        return torch.cat([native_forward(experts[f"L{layer}.E{e}"], x[i:i + 1]) for i, (e, _) in enumerate(keys)]
                         ).contiguous().numpy().tobytes()
    assert torch.equal(logits_of(part, [a], [PROMPTS[0]], remote=ok), logits_of(held, [held.new_session()], [PROMPTS[0]]))
    assert len(part.export_kv(a)[0]) == arch.layers


async def test_an_unmarked_executor_gets_every_routed_row():
    """An executor that doesn't say nothing needs recording (engine_local) sees held experts too."""
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    fwd = RustForward(arch, dense, "fp32", threads=2)
    for eid, w in experts.items():
        fwd.hold(eid, kernels.ExpertKernel(w, torch.float16))
    calls = []
    base = local_executor(experts)

    async def ex(layer, work):
        calls.append(layer)
        return await base(layer, work)
    await fwd.forward(PROMPTS[0], fwd.new_cache(), ex)
    assert calls
    calls.clear()
    ex.engine_local = True
    await fwd.forward(PROMPTS[0], fwd.new_cache(), ex)
    assert not calls
    assert fwd.new_cache().k[0].shape[0] == 0                       # an empty session reads as empty


async def test_a_staggered_prompt_is_the_one_pass_answer_and_a_failed_chunk_rolls_back():
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    ex = local_executor(experts)
    fwd = RustForward(arch, dense, "fp32", threads=2)
    ids = PROMPTS[2] + PROMPTS[0]
    want = await fwd.forward(ids, fwd.new_cache(), ex)
    c = fwd.new_cache()
    close(await fwd.forward_staggered(ids, c, ex, chunk=3), want)
    assert c.length == len(ids)
    seen = []

    async def dies(layer, work):
        seen.append(layer)
        if len(seen) > len(fwd.moe_layers):                         # the second chunk's first layer
            raise RuntimeError("host gone")
        return await ex(layer, work)
    c = fwd.new_cache()
    with pytest.raises(RuntimeError, match="host gone"):         # the executor's own error
        await fwd.forward_staggered(ids, c, dies, chunk=3)
    assert c.length == 0


def test_an_expert_evicted_while_being_held_is_not_kept():
    from types import SimpleNamespace
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    fwd = RustForward(arch, dense, "fp32", threads=2)
    eid = next(iter(experts))
    k = kernels.ExpertKernel(experts[eid], torch.float16)

    class Racing(dict):                                             # the eviction lands between read and hold
        def get(self, key, default=None):
            v = super().get(key, default)
            self.pop(key, None)
            return v
    cache = Racing({eid: k})
    fwd.node = SimpleNamespace(hosted={eid: "active"}, experts=SimpleNamespace(cache=cache))
    held, released = [], []
    hold, release = fwd.hold, fwd.release
    fwd.hold = lambda x, kk: held.append(x) or hold(x, kk)
    fwd.release = lambda x: released.append(x) or release(x)
    l, e = (int(x) for x in eid[1:].split(".E"))
    fwd._adopt_resident(l, [e])
    assert held == released == [eid]


async def test_built_from_the_model_folder_python_holds_no_dense_copy(tmp_path):
    """From `source` the engine reads the mapped dense file; Python keeps no tensor of it and builds
    its FP32 pass only when a caller asks, and the answers are those of an engine given the dict."""
    from brahma import weights
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    weights.write_dense(str(tmp_path / weights.DENSE_FILE), dense)
    with open(tmp_path / "arch.json", "w") as f:
        json.dump(arch.record(), f)
    ex = local_executor(experts)
    ref = RustForward(arch, dense, "q8_0", threads=2)
    want = await ref.forward(PROMPTS[0], ref.new_cache(), ex)
    fwd = RustForward(arch, precision="q8_0", threads=2, source=str(tmp_path))
    assert fwd._d is None
    got = await fwd.forward(PROMPTS[0], fwd.new_cache(), ex)
    assert torch.equal(got, want)
    assert [("mlp" in p) for p in fwd.d["layers"]] == [("mlp" in p) for p in dense["layers"]]
    with pytest.raises(ValueError):
        RustForward(arch)


async def test_a_cancelled_pass_waits_for_its_engine_call_before_rolling_back():
    """Cancelling a staggered prompt can't stop the engine call already running; the rollback waits
    for it, so the session ends where it started and nothing runs beside the engine."""
    import asyncio
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    base = local_executor(experts)
    fwd = RustForward(arch, dense, "fp32", threads=2)
    started, release = asyncio.Event(), asyncio.Event()

    async def slow(layer, work):
        started.set()
        await release.wait()
        return await base(layer, work)
    c = fwd.new_cache()
    task = asyncio.ensure_future(fwd.forward_staggered(PROMPTS[2] + PROMPTS[0], c, slow, chunk=3))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()                                          # still waiting for the engine call
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert c.length == 0


def test_loaders_on_two_threads_do_not_deadlock():
    """One thread builds a layer (native work without the GIL) while another puts tensors: neither
    waits for the builder while holding the GIL, so both finish."""
    import threading
    arch, dense, _ = model_for("qwen3_moe", hidden=256)
    eng = native.Engine(json.dumps(arch.record()), "q4_k", arch.norm_shift)
    layer = {f"L0.{k}": v.detach().float().contiguous() for k, v in dense["layers"][0].items()
             if v is not None and not isinstance(v, dict)}
    for n, t in layer.items():
        eng.put(n, t.numpy(), list(t.shape))
    big = torch.randn(4096, 4096)                       # a long copy into the builder on the other thread
    errors = []
    go = threading.Barrier(2)                           # both start together, so the puts overlap the build

    def builder():
        try:
            go.wait(10)
            eng.build_layer()
        except Exception as e:                          # noqa: BLE001
            errors.append(e)

    def putter():
        try:
            go.wait(10)
            for _ in range(20):                       # one key: each put replaces the last copy
                eng.put("spare", big.numpy(), list(big.shape))
        except Exception as e:                          # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=builder, daemon=True), threading.Thread(target=putter, daemon=True)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert not any(t.is_alive() for t in ts), "loader threads deadlocked"
    assert not errors, errors


async def test_the_executor_runs_in_the_requests_context():
    """The engine calls the executor from its own thread; the coroutine must still see the
    request's context variables (EXACT_WIRE keeps a probe's rows uncompressed)."""
    import contextvars
    from brahma.rustforward import RustForward
    arch, dense, experts = model_for("qwen3_moe")
    fwd = RustForward(arch, dense, "fp32", threads=2)
    var = contextvars.ContextVar("brahma_test_var", default="engine thread")
    base, seen = local_executor(experts), set()

    async def ex(layer, work):
        seen.add(var.get())
        return await base(layer, work)
    var.set("request")
    await fwd.forward(PROMPTS[0], fwd.new_cache(), ex)
    assert seen == {"request"}
