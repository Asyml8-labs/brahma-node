# SPDX-License-Identifier: AGPL-3.0-only
"""The mesh forward pass must match transformers' reference implementation. The tiny models are exported
with the private converter (brahma_convert); those tests skip where it is not installed."""
import json
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
from brahma.hfmoe import Arch, load, local_executor
from brahma.rustforward import RustForward

GRANITE_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "granite-3.1-1b-a400m-instruct")


def arch_from_config(cfg, **kw):
    """The converter's Arch for a transformers config (brahma_convert, Asyml8-labs/converter): the tests
    that export a tiny model skip where the converter is not installed."""
    return pytest.importorskip("brahma_convert.hfexport").arch_from_config(cfg, **kw)


def export_model(model, arch):
    """The converter's dense state and expert records for a transformers model (see arch_from_config)."""
    return pytest.importorskip("brahma_convert.hfexport").export_model(model, arch)


def tiny(model_type: str, hidden: int = 64):
    """hidden: 256 gives attention and lm_head matrices whose rows fit the k-quant blocks."""
    common = dict(vocab_size=97, hidden_size=hidden, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, num_experts_per_tok=2, max_position_embeddings=128, rms_norm_eps=1e-6)
    if model_type == "granitemoe":
        cfg = transformers.GraniteMoeConfig(**common, intermediate_size=48, num_local_experts=6,
                                            embedding_multiplier=3.0, attention_multiplier=0.1,
                                            residual_multiplier=0.5, logits_scaling=4.0, tie_word_embeddings=True)
    elif model_type == "qwen2_moe":
        cfg = transformers.Qwen2MoeConfig(**common, intermediate_size=96, moe_intermediate_size=48, num_experts=6,
                                          shared_expert_intermediate_size=80, decoder_sparse_step=1,
                                          mlp_only_layers=[1], norm_topk_prob=False, tie_word_embeddings=False)
    elif model_type == "qwen3_moe":
        cfg = transformers.Qwen3MoeConfig(**common, intermediate_size=96, moe_intermediate_size=48, num_experts=6,
                                          head_dim=hidden // 4, norm_topk_prob=True, tie_word_embeddings=False)
    elif model_type == "ergo":
        if not hasattr(transformers, "ErgoConfig"):          # added in transformers 5.25
            pytest.skip(f"transformers {transformers.__version__} has no Ergo")
        # 8 layers: the dense first layer, local layers with a 3-position window (shorter than the
        # test prompts, so it cuts), and global layers 3 and 7 without positions
        cfg = transformers.ErgoConfig(**{**common, "num_hidden_layers": 8}, first_dense_intermediate_size=96,
                                      moe_intermediate_size=48, shared_intermediate_size=40, num_experts=6,
                                      sliding_window=3, global_attention_every_n_layers=4,
                                      global_attention_scale=1.7)
    elif model_type == "minicpm5_moe":
        if not hasattr(transformers, "MiniCPM5MoeConfig"):
            pytest.skip(f"transformers {transformers.__version__} has no MiniCPM5 MoE")
        cfg = transformers.MiniCPM5MoeConfig(**common, intermediate_size=96, moe_intermediate_size=48,
                                             n_routed_experts=6, head_dim=hidden // 2, routed_scaling_factor=3.66,
                                             tie_word_embeddings=False)
    else:
        cfg = transformers.OlmoeConfig(**common, intermediate_size=48, num_experts=6, clip_qkv=3.0)
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    with torch.no_grad():                 # random init leaves some norms at 1; perturb so they matter
        for n, p in model.named_parameters():
            if "norm" in n or "residual_gate" in n:
                p.add_(torch.randn_like(p) * 0.2)
            if model_type == "ergo" and n.endswith(("experts.up_proj", "experts.down_proj")):
                p.normal_(0, 0.1)         # Ergo's stacked expert tensors are left uninitialized
            if model_type == "minicpm5_moe" and "mlp." in n:
                p.mul_(10)                # its init is too small for the experts to show in the logits
        if model_type in ("ergo", "minicpm5_moe"):   # a router bias that changes which experts are picked
            for layer in model.model.layers[1:]:
                layer.mlp.gate.e_score_correction_bias.copy_(torch.randn(6) * 0.3)
    return model, cfg


async def mesh_logits(model, cfg, ids, split=None, chunk=False):
    arch = arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    fwd, ex = RustForward(arch, dense), local_executor(experts)
    cache = fwd.new_cache()
    if split is None:
        return await fwd.forward(ids, cache, ex)
    await fwd.forward(ids[:split], cache, ex)
    if chunk:                                                  # the rest as one prompt pass after cached positions
        return await fwd.forward(ids[split:], cache, ex)
    out = None
    for t in ids[split:]:
        out = await fwd.forward([t], cache, ex)                # incremental decoding with KV cache
    return out


@pytest.mark.parametrize("mt", ["granitemoe", "qwen2_moe", "qwen3_moe", "olmoe", "ergo", "minicpm5_moe"])
async def test_matches_transformers(mt):
    model, cfg = tiny(mt)
    ids = [3, 17, 42, 8, 91, 5, 60, 12]
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0, -1]
    full = await mesh_logits(model, cfg, ids)
    inc = await mesh_logits(model, cfg, ids, split=5)
    assert torch.allclose(full, ref, atol=1e-4, rtol=1e-4), (full - ref).abs().max()
    assert torch.allclose(inc, ref, atol=1e-4, rtol=1e-4), (inc - ref).abs().max()
    if mt == "qwen2_moe":
        assert arch_from_config(cfg).shared and arch_from_config(cfg).moe_layers == [0, 2]
    if mt == "ergo":                  # a prompt pass after cached positions: the windowed mask with p0 > 0
        cont = await mesh_logits(model, cfg, ids, split=3, chunk=True)
        assert torch.allclose(cont, ref, atol=1e-4, rtol=1e-4), (cont - ref).abs().max()


def test_inspect_reports_ergo_convertible(tmp_path):
    """With model_graph and prefill handling Ergo (docs/ergo.md E8), inspect plans it like any model."""
    convert = pytest.importorskip("brahma_convert.convert")
    model, _ = tiny("ergo")
    model.save_pretrained(tmp_path / "ergo")
    info = convert.inspect(str(tmp_path / "ergo"))
    assert info["supported"] and info["arch"]["experts"] == 6


@pytest.mark.parametrize("precision", ["bf16", "int8"])
async def test_low_precision_dense_stays_close(precision):
    """Attention projections (with biases, for qwen2_moe) and the LM head in BF16 or Q8 blocks
    (any shape: padded to whole blocks): the logits stay close to FP32, incrementally too."""
    for mt in ("granitemoe", "qwen2_moe"):
        model, cfg = tiny(mt)
        arch = arch_from_config(cfg)
        dense, experts = export_model(model, arch)
        ids = [3, 17, 42, 8, 91, 5, 60, 12]
        ref = await (_f := RustForward(arch, dense)).forward(ids, _f.new_cache(), local_executor(experts))
        fwd = RustForward(arch, dense, precision)
        cache = fwd.new_cache()
        await fwd.forward(ids[:5], cache, local_executor(experts))
        for t in ids[5:]:
            low = await fwd.forward([t], cache, local_executor(experts))
        assert float((low - ref).norm() / ref.norm()) < 0.02, mt


@pytest.mark.skipif(not os.path.exists(GRANITE_DIR), reason="Granite weights not downloaded")
async def test_real_granite_matches_transformers():
    model = transformers.AutoModelForCausalLM.from_pretrained(GRANITE_DIR, dtype=torch.float32).eval()
    tok = transformers.AutoTokenizer.from_pretrained(GRANITE_DIR)
    ids = tok("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        ref = model(ids).logits[0, -1]
    ours = await mesh_logits(model, model.config, ids[0].tolist())
    assert torch.allclose(ours, ref, atol=2e-3, rtol=1e-3), (ours - ref).abs().max()
    assert int(ours.argmax()) == int(ref.argmax())


def tiny_dense(model_type: str):
    common = dict(vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=128, rms_norm_eps=1e-6)
    cls = {"llama": transformers.LlamaConfig, "mistral": transformers.MistralConfig,
           "qwen2": transformers.Qwen2Config, "qwen3": transformers.Qwen3Config,
           "granite": transformers.GraniteConfig}[model_type]
    extra = {"granite": dict(embedding_multiplier=4.0, attention_multiplier=0.08, residual_multiplier=0.4,
                             logits_scaling=3.0), "qwen3": dict(head_dim=16)}.get(model_type, {})
    torch.manual_seed(1)
    model = transformers.AutoModelForCausalLM.from_config(cls(**common, **extra)).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * 0.2)
    return model, model.config


@pytest.mark.parametrize("mt", ["llama", "mistral", "qwen2", "qwen3", "granite"])
async def test_dense_models_sliced_into_expert_nodes(mt):
    model, cfg = tiny_dense(mt)
    ids = [5, 9, 33, 70, 2, 18]
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0, -1]
    arch = arch_from_config(cfg, slices=4)
    assert arch.router == "dense" and arch.experts == 4 and arch.ffn == 24
    assert torch.allclose(await mesh_logits(model, cfg, ids), ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(await mesh_logits(model, cfg, ids, split=3), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not os.path.exists(GRANITE_DIR), reason="needs a tokenizer from the Granite download")
def test_convert_cli_end_to_end(tmp_path):
    convert = pytest.importorskip("brahma_convert.convert")
    cfg = transformers.LlamaConfig(vocab_size=49155, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(2)
    src = tmp_path / "tiny-llama"
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(src)
    transformers.AutoTokenizer.from_pretrained(GRANITE_DIR).save_pretrained(src)
    info = convert.inspect(str(src), slices=4, nodes=3)
    assert info["supported"] and info["family"] == "dense" and info["plan"]["expert_nodes"] == 8
    m = convert.convert(str(src), str(tmp_path / "out"), slices=4, do_verify=True, nodes=3)
    assert m["verification"]["passed"] and m["verification"]["same_next_token"]
    assert len(os.listdir(tmp_path / "out" / "experts")) == 8
    listed = convert.list_models(str(tmp_path))
    assert listed[0]["verified"] is True and listed[0]["router"] == "dense"


@pytest.mark.parametrize("mt", ["granitemoe", "qwen2_moe", "qwen3_moe", "olmoe", "llama", "qwen2"])
async def test_streaming_export_matches_reference(tmp_path, mt):
    from brahma.hfmoe import load
    stream_export = pytest.importorskip("brahma_convert.stream_export").stream_export
    model, cfg = tiny(mt) if mt in ("granitemoe", "qwen2_moe", "qwen3_moe", "olmoe") else tiny_dense(mt)
    model.save_pretrained(tmp_path / "src")
    arch = arch_from_config(cfg, slices=4)
    stream_export(str(tmp_path / "src"), cfg, arch, str(tmp_path / "out"), log=lambda m: None)
    a2, dense = load(str(tmp_path / "out"))
    from brahma import weights
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(tmp_path / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    ids = [3, 17, 42, 8, 60, 12]
    with torch.no_grad():
        ref = model(torch.tensor([ids])).logits[0, -1]
    ours = await (_f := RustForward(a2, dense)).forward(ids, _f.new_cache(), local_executor(experts))
    # FP16 files vs FP32 reference: rounding-level differences only.
    assert (ours - ref).abs().max() < 0.05 and int(ours.argmax()) == int(ref.argmax())


def test_experts_reads_the_transformers_4_granite_layout():
    """transformers 4 GraniteMoe (Intel Macs) has no `experts`: input_linear.weight is [E, 2I, H] with
    the gate half first, output_linear.weight is [E, H, I]."""
    from types import SimpleNamespace
    hfexport = pytest.importorskip("brahma_convert.hfexport")
    _experts = hfexport._experts
    E, I, H = 3, 4, 2
    gu, down = torch.arange(E * 2 * I * H).reshape(E, 2 * I, H).float(), torch.randn(E, H, I)
    moe = SimpleNamespace(input_linear=SimpleNamespace(weight=gu), output_linear=SimpleNamespace(weight=down))
    got = _experts(moe, SimpleNamespace(ffn=I, experts=E))
    assert len(got) == E
    for e, w in enumerate(got):
        assert torch.equal(w["gate"], gu[e, :I]) and torch.equal(w["up"], gu[e, I:]) and torch.equal(w["down"], down[e])


def _ergo_arch(**kw) -> Arch:
    """A hand-made Ergo-layout Arch: needs no transformers with Ergo, so these tests run in CI."""
    return Arch(model_type="ergo", hidden=64, layers=4, heads=4, kv_heads=2, head_dim=16, vocab=97, experts=6,
                top_k=2, ffn=48, rms_eps=1e-6, router="sigmoid_bias", norm_topk=True, qk_norm="head", shared=True,
                moe_layers=[1, 2, 3], sandwich=True, routed_scale=8 ** 0.5, rope_style="pairs", window=3,
                global_every=4, **kw)


def _random_ergo(arch: Arch) -> tuple[dict, dict[str, dict]]:
    """Random dense state and expert records in `_export_ergo`'s layout, for `_ergo_arch()`."""
    g = torch.Generator().manual_seed(0)
    H, F, S, D = arch.hidden, arch.ffn, 40, 96
    r = lambda *s, sd=0.2: torch.randn(*s, generator=g) * sd
    nw = lambda: 1 + r(H)
    q, kv = arch.heads * arch.head_dim, arch.kv_heads * arch.head_dim
    dense = {"embed": r(arch.vocab, H, sd=1.0), "norm": nw(), "lm_head": r(arch.vocab, H),
             "inv_freq": 1e6 ** -(torch.arange(0, arch.head_dim, 2).float() / arch.head_dim),
             "rope_scale": 1.0, "layers": []}
    experts = {}
    for l in range(arch.layers):
        d = {"n1": nw(), "n2": nw(), "post_attn": nw(), "post_ffn": nw(), "gate_attn": r(H, sd=1.0),
             "gate_ffn": r(H, sd=1.0), "wq": r(q, H), "wk": r(kv, H), "wv": r(kv, H), "wo": r(H, q),
             "bq": None, "bk": None, "bv": None, "bo": None,
             "q_norm": 1 + r(arch.head_dim), "k_norm": 1 + r(arch.head_dim)}
        if l in arch.moe_layers:
            d["router"], d["router_bias"] = r(arch.experts, H, sd=1.0), r(arch.experts, sd=0.3)
            d["shared"] = {"up": r(S, H), "down": r(H, S), "norm": nw()}
            for e in range(arch.experts):
                experts[f"L{l}.E{e}"] = {"up": r(F, H), "down": r(H, F), "norm": nw(),
                                         "eps": torch.tensor([arch.rms_eps])}
        else:
            d["mlp"] = {"up": r(D, H), "down": r(H, D)}
        dense["layers"].append(d)
    return dense, experts


async def test_ergo_paths_agree_without_transformers_ergo():
    """The parity tests need transformers with Ergo, which CI's lock lacks. This one needs only
    the engine: on a prompt longer than the window, one prompt pass, a prompt then single steps, a
    prompt in two passes and decode_rows all give the same logits, so a change to the window, the
    global layers, the pair rotary or the residual gates that breaks one path still fails in CI."""
    arch = _ergo_arch(global_qk_scale=1.7)
    dense, experts = _random_ergo(arch)
    fwd, ex = RustForward(arch, dense), local_executor(experts)
    ids = [3, 17, 42, 8, 91, 5, 60, 12]
    full = await fwd.forward(ids, fwd.new_cache(), ex)
    cache = fwd.new_cache()
    await fwd.forward(ids[:2], cache, ex)
    steps = [await fwd.forward([t], cache, ex) for t in ids[2:]]
    two = fwd.new_cache()
    await fwd.forward(ids[:4], two, ex)
    split = await fwd.forward(ids[4:], two, ex)
    rows_cache = fwd.new_cache()
    await fwd.forward(ids[:2], rows_cache, ex)
    rows = await fwd.decode_rows(ids[2:], rows_cache, ex)
    for name, got in (("steps", steps[-1]), ("two passes", split), ("decode_rows", rows[-1])):
        assert torch.allclose(got, full, atol=1e-5, rtol=1e-5), (name, (got - full).abs().max())
    for t in range(len(steps)):
        assert torch.allclose(rows[t], steps[t], atol=1e-5, rtol=1e-5), t
    # and they match transformers' Ergo on these weights, saved once (fixtures/ergo_tiny_logits.json)
    # because CI's transformers has no Ergo; drop the fixture once the lock reaches 5.25
    with open(os.path.join(os.path.dirname(__file__), "fixtures", "ergo_tiny_logits.json")) as f:
        ref = json.load(f)
    assert ref["ids"] == ids
    assert torch.allclose(full, torch.tensor(ref["last_logits"]), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("mt", ["granitemoe", "qwen2_moe", "qwen3_moe", "olmoe"])
def test_other_models_arch_records_are_unchanged(mt):
    """The Ergo fields stay out of every other model's arch.json and fingerprint, so a node on this
    release and one on the last agree on the same model, and the last release loads this one's files."""
    rec = arch_from_config(tiny(mt)[1]).record()
    assert not set(Arch.LATE_FIELDS) & set(rec)
    assert Arch(**rec) == arch_from_config(tiny(mt)[1])
    ergo = _ergo_arch().record()
    assert Arch(**ergo) == _ergo_arch() and "sandwich" in ergo


def _ergo_checkpoint(arch: Arch, dense: dict, experts: dict, path, bf16_layer: int | None = None,
                     drop=(), extra=None) -> None:
    """`dense` and `experts` written back in Ergo's serving layout (the inverse of transformers'
    conversion_mapping "ergo"), across two shards."""
    from safetensors.torch import save_file
    t = {"tok_embeddings.weight": dense["embed"], "norm.weight": dense["norm"], "output.weight": dense["lm_head"]}
    names = {"n1": "attention_norm.weight", "n2": "ffn_norm.weight", "post_attn": "post_attention_norm.weight",
             "post_ffn": "post_ffn_norm.weight", "gate_attn": "post_attention_residual.scale",
             "gate_ffn": "post_ffn_residual.scale", "wo": "attention.wo.weight",
             "q_norm": "attention.q_norm.weight", "k_norm": "attention.k_norm.weight",
             "router_bias": "feed_forward.router_bias"}
    for l, d in enumerate(dense["layers"]):
        p = f"layers.{l}."
        t.update({p + n: d[k] for k, n in names.items() if k in d})
        t[p + "attention.wqkv.weight"] = torch.cat([d["wq"], d["wk"], d["wv"]])
        if l in arch.moe_layers:
            t[p + "feed_forward.gate_kernel"] = d["router"].T
            t[p + "feed_forward.shared_up_proj"] = d["shared"]["up"].T
            t[p + "feed_forward.shared_down_proj"] = d["shared"]["down"].T
            t[p + "feed_forward.shared_expert_output_norm.scale"] = d["shared"]["norm"]
            ex = [experts[f"L{l}.E{e}"] for e in range(arch.experts)]
            dt = torch.bfloat16 if l == bf16_layer else torch.float32
            t[p + "feed_forward.up_proj"] = torch.stack([w["up"].T for w in ex]).to(dt)
            t[p + "feed_forward.down_proj"] = torch.stack([w["down"].T for w in ex]).to(dt)
            t[p + "feed_forward.expert_output_norm.scale"] = torch.stack([w["norm"] for w in ex])
        else:
            t[p + "feed_forward.up.weight"], t[p + "feed_forward.down.weight"] = d["mlp"]["up"], d["mlp"]["down"]
    t.update(extra or {})
    t = {k: v.contiguous() for k, v in t.items() if k not in drop}
    keys = sorted(t)
    for i, part in enumerate((keys[::2], keys[1::2])):
        save_file({k: t[k] for k in part}, str(path / f"model-0000{i + 1}-of-00002.safetensors"))


async def test_ergo_checkpoint_streams_into_the_records_the_engine_runs(tmp_path, monkeypatch):
    """stream_export reads Ergo's serving layout into exactly the records _export_ergo builds from
    transformers (matrices FP16, vectors FP32, experts as expert file v2), one expert at a time."""
    SE = pytest.importorskip("brahma_convert.stream_export")
    from brahma import weights as W
    arch = _ergo_arch()
    dense, experts = _random_ergo(arch)
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    _ergo_checkpoint(arch, dense, experts, src, bf16_layer=2)
    monkeypatch.setattr(SE, "rope", lambda cfg, a: (dense["inv_freq"], 1.0))     # needs transformers' Ergo
    assert SE.stream_export(str(src), None, arch, str(out), log=lambda m: None) == {"experts": 18, "ignored": [], "skipped": 0}
    _, got = load(str(out))
    vectors = SE._VECTORS

    def same(path, a, b, bf16=False):
        if isinstance(b, dict):
            assert set(a) == set(b), path
            for k in b:
                same(f"{path}.{k}", a[k], b[k], bf16)
        elif isinstance(b, list):
            for i, (x, y) in enumerate(zip(a, b)):
                same(f"{path}[{i}]", x, y)
        elif isinstance(b, torch.Tensor):
            leaf = path.rsplit(".", 1)[-1]
            want = b if leaf in vectors or leaf == "eps" or b.dim() == 1 else (b.bfloat16() if bf16 else b).half().float()
            assert torch.equal(a.float(), want), path
        else:
            assert a == b, path
    same("dense", got, dense)
    for eid, w in experts.items():
        back = W.read_expert(W.expert_path(str(out / "experts"), eid))
        assert W.is_relu2(back)
        same(eid, {k: v.float() for k, v in back.items()}, w, bf16=eid.startswith("L2."))
    ids = [3, 17, 42, 8, 91, 5, 60, 12]
    ex = {eid: {k: v.float() for k, v in W.read_expert(W.expert_path(str(out / "experts"), eid)).items()}
          for eid in experts}
    a = await (_f := RustForward(arch, got)).forward(ids, _f.new_cache(), local_executor(ex))
    b = await (_f := RustForward(arch, dense)).forward(ids, _f.new_cache(), local_executor(experts))
    assert (a - b).abs().max() < 0.05 and a.argmax() == b.argmax()           # FP16 storage, nothing else


@pytest.mark.parametrize("case,match", [
    ("quantized", "only the BF16"),
    ("range", "beyond FP16's range"),
    ("no_norm", "experts need"),
    ("no_shared", "shared expert needs"),
])
def test_ergo_checkpoints_the_converter_cannot_read_are_refused(tmp_path, monkeypatch, case, match):
    SE = pytest.importorskip("brahma_convert.stream_export")
    arch = _ergo_arch()
    dense, experts = _random_ergo(arch)
    kw = {"quantized": {"extra": {"layers.1.feed_forward.up_proj_scale": torch.zeros(6, 4, dtype=torch.uint8)}},
          "no_norm": {"drop": {"layers.3.feed_forward.expert_output_norm.scale"}},
          "no_shared": {"drop": {"layers.1.feed_forward.shared_up_proj"}}}.get(case, {})
    if case == "range":
        dense["layers"][0]["wo"][0, 0] = 1e6
    _ergo_checkpoint(arch, dense, experts, tmp_path, **kw)
    monkeypatch.setattr(SE, "rope", lambda cfg, a: (dense["inv_freq"], 1.0))
    with pytest.raises(ValueError, match=match):
        SE.stream_export(str(tmp_path), None, arch, str(tmp_path / "out"), log=lambda m: None)
