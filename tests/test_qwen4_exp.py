# SPDX-License-Identifier: AGPL-3.0-only
"""Qwen3.8-Flash-Next (`qwen4_exp`) and Qwen4 (`qwen4_moe`, the same model under its release name) in
the Rust engine: gated residual copies, n-gram embeddings (PLE) and Qwen Sparse Attention on top of
the Qwen3.6 hybrid, checked against transformers' reference on a tiny random-weight model. The indexer budget is
8 tokens in blocks of 4, so from the 12th visible token on it really drops tokens. No download, no AWS.

The reference's block top-k is torch.topk, whose choice among equal scores depends on the row's
length (and so differs between its own prompt pass and decode step). Brahma keeps the earliest of
equal blocks; the reference does too with its own deterministic option, which these tests turn on."""
import os

import pytest
import torch

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeTextConfig"):
    pytest.skip("this transformers has no qwen4_moe (5.27 or later)", allow_module_level=True)

from transformers.models.qwen4_exp import modeling_qwen4_exp  # noqa: E402

from brahma import kernels, qwen4exp  # noqa: E402
from brahma.hfmoe import load, local_executor  # noqa: E402
pytest.importorskip("brahma_convert")      # the private converter (Asyml8-labs/converter) builds these models
from brahma_convert.hfexport import export_model  # noqa: E402

if kernels.native() is None or not hasattr(kernels.native(), "Engine"):
    pytest.skip("Brahma's Rust kernels are not built", allow_module_level=True)

from brahma.rustforward import RustForward  # noqa: E402
from brahma_convert import hfexport, qwen4export  # noqa: E402


def make_forward(arch, dense, precision="fp32"):
    return RustForward(arch, dense, precision, threads=2)

TOL = dict(atol=2e-6, rtol=1e-5)          # FP32 both sides: rounding only
EOS = 1
TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]


@pytest.fixture(autouse=True)
def _deterministic_reference(monkeypatch):
    """Equal block scores keep the earliest block in the reference too (see the module docstring)."""
    topk = modeling_qwen4_exp.select_topk_indices
    monkeypatch.setattr(modeling_qwen4_exp, "select_topk_indices",
                        lambda scores, budget, deterministic=False: topk(scores, budget, deterministic=True))


def text_config(**over):
    # 3 DeltaNet layers then one attention layer, PLE on layer 2 (index 1) as in the release; key and
    # value head dims differ, two value heads per key head, RoPE on a quarter of each attention head
    # (8 of 32 dims) and so on half of the indexer's 16; a small n-gram vocabulary base.
    kw = dict(vocab_size=97, hidden_size=64, num_hidden_layers=4, layer_types=TYPES, num_attention_heads=4,
              num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=8,
              linear_value_head_dim=12, linear_num_key_heads=2, linear_num_value_heads=4,
              moe_intermediate_size=24, shared_expert_intermediate_size=40, num_experts=8, num_experts_per_tok=2,
              hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ngram_vocab_size_base=50,
              make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1,
              indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4, eos_token_id=EOS,
              output_gate_type="sigmoid", max_position_embeddings=512,
              rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25})
    kw.update(over)
    return kw


def _perturb(model):
    with torch.no_grad():                 # norms start at 0 (zero-centered) or 1, convs at 0; make them matter
        for n, p in model.named_parameters():
            if "norm" in n:
                p.add_(torch.randn_like(p) * 0.2)
            if "ple.conv1d" in n:
                p.normal_(0, 0.3)
    return model


def tiny(seed=0, kind="exp", **over):
    cls = transformers.Qwen4MoeTextConfig if kind == "moe" else transformers.Qwen4ExpTextConfig
    cfg = cls(**text_config(**over))
    torch.manual_seed(seed)
    return _perturb(transformers.AutoModelForCausalLM.from_config(cfg).eval()), cfg


def _mesh(model, cfg, precision="fp32"):
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    return make_forward(arch, dense, precision), local_executor(experts)


def _ref_steps(model, prompt, steps):
    """transformers: the prompt in one pass, then one token at a time with its cache."""
    with torch.no_grad():
        out = model(torch.tensor([prompt]), use_cache=True)
        pkv, rows = out.past_key_values, [out.logits[0, -1]]
        for t in steps:
            out = model(torch.tensor([[t]]), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            rows.append(out.logits[0, -1])
    return rows


PROMPT = [3, 17, 42, 8, 91, 5, 60, 12]                       # 8 visible: QSA keeps all
STEPS = [33, 70, 2, 18, 44, 9, 51]                           # decode passes 12 visible: QSA drops blocks
LONG = [(7 * i + 3) % 97 for i in range(150)]                # three DeltaNet chunks, QSA drops most keys
WITH_EOS = [5, 9, EOS, 22, 31, EOS, EOS, 40, 13, 77, 64, 2, 19, EOS, 8, 3, 50, 61]   # n-gram segments


def test_arch_and_hash_match_the_reference():
    model, cfg = tiny()
    a = hfexport.arch_from_config(cfg)
    assert a.linear_layers == [0, 1, 2] and a.attn_layers == [3] and a.layer_types[3] == "full_attention"
    q = a.qwen4
    assert q["hc"] == 4 and q["ple_layers"] == [1] and q["idx_budget"] == 8 and q["idx_ratio"] == 4
    assert a.rotary_dim == 8 and q["gate_act"] == "sigmoid"
    emb = model.model.layers[1].ple.ple_embedding
    hp = qwen4export.hash_params(a)["1"]
    assert hp["mult"] == emb.layer_multipliers.tolist()
    assert hp["sizes"] == emb.ngram_heads_vocab_sizes.tolist() and hp["offsets"] == emb.ngram_heads_offsets.tolist()
    assert qwen4export.table_rows(a, 0) == emb.ngram_embedding.weight.shape[0]
    # the release's multipliers are near 2**63 / vocab: int64 wraps; the ids must still match bit for bit
    big = qwen4export.layer_multipliers(248320, 3, 0, 1234)
    ref = transformers.models.qwen4_exp.modeling_qwen4_exp._build_layer_multipliers(248320, 3, 0, 1234)
    assert big == ref.tolist()


@pytest.mark.parametrize("prompt", [PROMPT, LONG, WITH_EOS], ids=["short", "long", "eos-segments"])
async def test_prompt_and_decode_match_transformers(prompt):
    model, cfg = tiny()
    ref = _ref_steps(model, prompt, STEPS)
    fwd, ex = _mesh(model, cfg)
    cache = fwd.new_cache()
    with torch.no_grad():
        got = [await fwd.forward(prompt, cache, ex)]
        for t in STEPS:
            got.append(await fwd.forward([t], cache, ex))
    for i, (g, r) in enumerate(zip(got, ref)):
        assert torch.allclose(g, r, **TOL), f"position {i}: {(g - r).abs().max()}"
    assert cache.length == len(prompt) + len(STEPS)


async def test_full_attention_would_answer_differently():
    """The test above bites: a reference keeping every block (the same weights, a budget past the
    prompt) answers the long prompt differently, and under 12 visible tokens the same (QSA keeps
    everything there)."""
    model, cfg = tiny()
    full, _ = tiny(indexer_budget=1024)
    fwd, ex = _mesh(model, cfg)
    with torch.no_grad():
        long_ours = await fwd.forward(LONG, fwd.new_cache(), ex)
        short_ours = await fwd.forward(PROMPT[:7], fwd.new_cache(), ex)
    assert (long_ours - _ref_steps(full, LONG, [])[0]).abs().max() > 1e-3
    assert torch.allclose(short_ours, _ref_steps(full, PROMPT[:7], [])[0], **TOL)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "int8"])
async def test_decode_batch_is_each_session_alone(precision):
    """Two sessions (and five) stepping together: each row bit for bit its session's own decode step,
    and at FP32 transformers' numbers."""
    model, cfg = tiny()
    fwd, ex = _mesh(model, cfg, precision)
    prompts = [PROMPT, LONG[:23], [44], WITH_EOS, [9, 1, 70, 33]]
    steps = [[(11 * b + 7 * i + 1) % 97 for i in range(5)] for b in range(len(prompts))]
    steps[3][1] = EOS
    with torch.no_grad():
        solo = []
        for p, s in zip(prompts, steps):
            c = fwd.new_cache()
            await fwd.forward(p, c, ex)
            solo.append([await fwd.forward([t], c, ex) for t in s])
        for n in (2, 5):
            caches = [fwd.new_cache() for _ in prompts[:n]]
            for p, c in zip(prompts, caches):
                await fwd.forward(p, c, ex)
            batched = [await fwd.decode_batch([s[i] for s in steps[:n]], caches, ex) for i in range(5)]
            for b in range(n):
                for i in range(5):
                    assert torch.equal(batched[i][b], solo[b][i]), f"{n} sessions: session {b} step {i}"
    if precision == "fp32":
        for b in range(len(prompts)):
            ref = _ref_steps(model, prompts[b], steps[b])[1:]
            for i in range(5):
                assert torch.allclose(solo[b][i], ref[i], **TOL), (b, i)


VERY_LONG = [(13 * i * i + 7 * i + 5) % 97 for i in range(700)]   # ~85x the indexer budget


async def test_long_prompt_matches_transformers_and_q8_kv_stays_close():
    """700 positions, where each query keeps 11 of up to 700 keys: prompt and decode against the
    reference, and the q8_0 KV cache (the long-context memory option) close to FP32."""
    model, cfg = tiny()
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    ex = local_executor(experts)
    ref = _ref_steps(model, VERY_LONG, STEPS[:3])
    out = {}
    for kv in ("fp32", "q8_0"):
        fwd = RustForward(arch, dense, "fp32", threads=2, kv=kv)
        assert fwd.eng.kv == kv
        c = fwd.new_cache()
        with torch.no_grad():
            out[kv] = [await fwd.forward(VERY_LONG, c, ex)] + [await fwd.forward([t], c, ex) for t in STEPS[:3]]
    for g, r in zip(out["fp32"], ref):
        assert torch.allclose(g, r, **TOL), float((g - r).abs().max())
    rel = [float((g - r).norm() / r.norm()) for g, r in zip(out["q8_0"], out["fp32"])]
    assert 0 < max(rel) < 0.02, rel


async def test_prompt_in_chunks_and_staggered_match_one_pass():
    model, cfg = tiny()
    ref = _ref_steps(model, LONG, [])[0]
    fwd, ex = _mesh(model, cfg)
    with torch.no_grad():
        c = fwd.new_cache()
        await fwd.forward(LONG[:70], c, ex)                  # a prefix-cache seed or an earlier chunk
        two = await fwd.forward(LONG[70:], c, ex)
        stag = await fwd.forward_staggered(LONG, fwd.new_cache(), ex, 16)
        odd = await fwd.forward_staggered(WITH_EOS, fwd.new_cache(), ex, 5)
    assert torch.allclose(two, ref, **TOL) and torch.allclose(stag, ref, **TOL)
    assert torch.allclose(odd, _ref_steps(model, WITH_EOS, [])[0], **TOL)


@pytest.mark.parametrize("precision", ["fp32", "bf16", "int8"])
async def test_decode_rows_and_truncate_rewind_every_state(precision):
    """A speculative check: T positions in one pass, each bit for bit its own decode step, and a
    rejected tail dropped by restoring the DeltaNet, PLE conv and n-gram states and cutting the
    K/V, indexer keys and block keys."""
    model, cfg = tiny()
    fwd, ex = _mesh(model, cfg, precision)
    toks = [33, EOS, 2, 18, 44, 9, 70, 5]
    with torch.no_grad():
        c = fwd.new_cache()
        await fwd.forward(PROMPT, c, ex)
        rows = [await fwd.forward([t], c, ex) for t in toks]
        c = fwd.new_cache()
        await fwd.forward(PROMPT, c, ex)
        got = await fwd.decode_rows(toks[:6], c, ex)
        for t in range(6):
            assert torch.equal(got[t], rows[t]), t
        c.truncate(c.length - 4)                            # keep two of the six
        assert c.length == len(PROMPT) + 2
        for t in range(2, 8):
            assert torch.equal(await fwd.forward([toks[t]], c, ex), rows[t]), f"after rewind, step {t}"
        with pytest.raises(ValueError):                     # no marks: a recurrent state can't go back
            c.truncate(c.length - 1)


async def test_multimodal_checkpoint_config_uses_its_text_model():
    """Qwen/Qwen3.8-Flash-Next's config.json is `qwen4_exp` with a text_config, and its weights sit
    under model.language_model (a vision tower beside it)."""
    cfg = transformers.Qwen4ExpConfig(text_config=text_config(), vision_config=dict(
        depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=64),
        image_token_id=90, video_token_id=91, vision_start_token_id=92, vision_end_token_id=93)
    torch.manual_seed(3)
    model = _perturb(transformers.Qwen4ExpForConditionalGeneration(cfg).eval())
    arch = hfexport.arch_from_config(cfg)
    assert arch.model_type == "qwen4_exp" and arch.linear_layers == [0, 1, 2] and arch.vision["depth"] == 1
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([LONG[:40]])).logits[0, -1]
    dense, experts = export_model(model, arch)
    fwd = make_forward(arch, dense)
    with torch.no_grad():
        got = await fwd.forward(LONG[:40], fwd.new_cache(), local_executor(experts))
    assert torch.allclose(got, ref, **TOL), (got - ref).abs().max()


# Qwen/Qwen4-35B-A3B's text config, scaled down: interleaved M-RoPE sections, an MTP layer (not
# converted), indexer heads narrower than the attention heads.
QWEN4_RELEASE = dict(rope_parameters={"rope_type": "default", "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
                                      "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
                     mtp={"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1},
                     mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False)


async def test_qwen4_moe_text_matches_transformers():
    model, cfg = tiny(kind="moe", **QWEN4_RELEASE)
    arch = hfexport.arch_from_config(cfg)
    assert arch.model_type == "qwen4_moe_text" and arch.rotary_dim == 8 and arch.qwen4["idx_budget"] == 8
    fwd, ex = _mesh(model, cfg)
    for prompt in (LONG, WITH_EOS):
        ref = _ref_steps(model, prompt, STEPS)
        c = fwd.new_cache()
        with torch.no_grad():
            got = [await fwd.forward(prompt, c, ex)] + [await fwd.forward([t], c, ex) for t in STEPS]
        for i, (g, r) in enumerate(zip(got, ref)):
            assert torch.allclose(g, r, **TOL), f"position {i}: {(g - r).abs().max()}"


async def test_qwen4_moe_hub_checkpoint_streams(tmp_path):
    """Qwen/Qwen4-35B-A3B's config.json is `qwen4_moe` with a text_config and a vision_config; its
    weights sit under model.language_model beside vision and MTP tensors."""
    from brahma import weights
    from brahma_convert import convert
    from brahma_convert.stream_export import stream_export
    cfg = transformers.Qwen4MoeConfig(text_config=text_config(split_ngram_parts=12, **QWEN4_RELEASE),
                                      vision_config=dict(depth=1, hidden_size=16, intermediate_size=32,
                                                         num_heads=2, out_hidden_size=64))
    torch.manual_seed(3)
    model = _perturb(transformers.Qwen4MoeForConditionalGeneration(cfg).eval())
    text = transformers.AutoModelForCausalLM.from_config(cfg.text_config).eval()
    text.load_state_dict({k.replace("model.language_model.", "model."): v for k, v in model.state_dict().items()
                          if not k.startswith("model.visual.")}, strict=True)
    text.save_pretrained(tmp_path / "src")
    _hub_layout(str(tmp_path / "src"))
    cfg.save_pretrained(tmp_path / "src")                    # the hub's multimodal config.json
    info = convert.inspect(str(tmp_path / "src"), nodes=3)
    assert info["model_type"] == "qwen4_moe" and info["supported"] and "QSA" in info["hybrid"]
    arch = hfexport.arch_from_config(cfg)
    assert arch.model_type == "qwen4_moe"
    r = stream_export(str(tmp_path / "src"), cfg, arch, str(tmp_path / "out"), log=lambda m: None)
    assert r["skipped"] == 2 and r["ignored"] == []
    a2, dense = load(str(tmp_path / "out"))
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(tmp_path / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    fwd = make_forward(a2, dense)
    with torch.no_grad():
        ref = model(input_ids=torch.tensor([LONG[:40]])).logits[0, -1]
        ours = await fwd.forward(LONG[:40], fwd.new_cache(), local_executor(experts))
    assert (ours - ref).abs().max() < 0.05 and int(ours.argmax()) == int(ref.argmax())


@pytest.mark.parametrize("precision", ["bf16", "int8"])
async def test_low_precision_dense_stays_close(precision):
    model, cfg = tiny()
    fwd32, ex = _mesh(model, cfg)
    fwd, _ = _mesh(model, cfg, precision)
    with torch.no_grad():
        ref = await fwd32.forward(LONG[:30], fwd32.new_cache(), ex)
        c = fwd.new_cache()
        await fwd.forward(LONG[:25], c, ex)
        for t in LONG[25:30]:
            low = await fwd.forward([t], c, ex)
    assert float((low - ref).norm() / ref.norm()) < 0.02


def _hub_layout(src_dir):
    """Rewrite a saved text model as the hub checkpoint lays it out: model.language_model.*, plus
    vision and MTP tensors the converter must skip. save_pretrained already splits the n-gram table
    into ngram_embedding.shard_<i> tensors (12 here, so shard_10 sorts before shard_2 as text); they
    are spread over two files, out of order."""
    from safetensors.torch import load_file, save_file
    files = [f for f in os.listdir(src_dir) if f.endswith(".safetensors")]
    assert len(files) == 1
    t = load_file(os.path.join(src_dir, files[0]))
    out = {("model.language_model." + k[len("model."):] if k.startswith("model.") else k): v for k, v in t.items()}
    out["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(3, 3)
    out["mtp.fc.weight"] = torch.zeros(2, 2)
    shards = sorted(k for k in out if ".shard_" in k)
    assert len(shards) == 12
    late = {k: out.pop(k) for k in shards[:4]}               # shards 0, 1, 10, 11 come second
    save_file(out, os.path.join(src_dir, files[0]), metadata={"format": "pt"})
    save_file(late, os.path.join(src_dir, "model-zz.safetensors"), metadata={"format": "pt"})


async def test_streaming_export_of_the_hub_layout(tmp_path):
    from brahma import weights
    from brahma_convert import convert
    from brahma_convert.stream_export import stream_export
    model, cfg = tiny(split_ngram_parts=12)
    model.save_pretrained(tmp_path / "src")
    # transformers' own load of the 12 shards is the order the exporter must reproduce
    back = transformers.AutoModelForCausalLM.from_pretrained(str(tmp_path / "src"))
    want = model.model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach()
    assert torch.equal(back.model.layers[1].ple.ple_embedding.ngram_embedding.weight.detach(), want)
    _hub_layout(str(tmp_path / "src"))
    info = convert.inspect(str(tmp_path / "src"), nodes=3)
    assert info["supported"] and info["family"] == "moe" and "QSA" in info["hybrid"]
    assert info["arch"]["linear_layers"] == 3 and info["plan"]["expert_nodes"] == 32
    assert info["plan"]["ngram_table_gb_bf16"] == round(1392 * 4 * 2 / 2**30, 2)
    arch = hfexport.arch_from_config(cfg)
    r = stream_export(str(tmp_path / "src"), cfg, arch, str(tmp_path / "out"), log=lambda m: None)
    assert r["skipped"] == 2 and r["ignored"] == []
    a2, dense = load(str(tmp_path / "out"))
    assert a2 == arch and dense["layers"][1]["ple_conv"].dtype == torch.float32
    assert torch.equal(dense["ngram_table"]["1"], want)
    assert not os.path.exists(tmp_path / "out" / (qwen4exp.NGRAM_FILE + ".tmp"))
    experts = {e: {k: v.float() for k, v in weights.read_expert(
        weights.expert_path(str(tmp_path / "out" / "experts"), e)).items()} for e in arch.expert_ids}
    fwd = make_forward(a2, dense)
    mapped = RustForward(a2, precision="fp32", threads=2, source=str(tmp_path / "out"))   # the table mmapped
    with torch.no_grad():
        ref = model(torch.tensor([LONG[:40]])).logits[0, -1]
        ours = await fwd.forward(LONG[:40], fwd.new_cache(), local_executor(experts))
        from_file = await mapped.forward(LONG[:40], mapped.new_cache(), local_executor(experts))
    # FP16 files vs the FP32 reference: rounding-level differences only.
    assert (ours - ref).abs().max() < 0.05 and int(ours.argmax()) == int(ref.argmax())
    assert torch.allclose(from_file, ours, atol=1e-5, rtol=1e-5)


def test_streaming_export_refuses_a_bad_table(tmp_path):
    """A missing shard, or hash buffers that are not the config's, stop the export."""
    from safetensors.torch import load_file, save_file
    from brahma_convert.stream_export import stream_export
    model, cfg = tiny(split_ngram_parts=12)
    arch = hfexport.arch_from_config(cfg)
    for case in ("missing", "hash"):
        src = tmp_path / case / "src"
        model.save_pretrained(src)
        _hub_layout(str(src))
        f = [p for p in os.listdir(src) if p.endswith(".safetensors") and p != "model-zz.safetensors"][0]
        t = load_file(src / f)
        if case == "missing":
            t.pop(next(k for k in t if k.endswith("shard_3.weight")))
        else:
            k = next(k for k in t if k.endswith("layer_multipliers"))
            t[k] = t[k] + 2
        save_file(t, src / f, metadata={"format": "pt"})
        with pytest.raises(ValueError):
            stream_export(str(src), cfg, arch, str(tmp_path / case / "out"), log=lambda m: None)
        assert not os.path.exists(tmp_path / case / "out" / qwen4exp.NGRAM_FILE)
        assert not os.path.exists(tmp_path / case / "out" / (qwen4exp.NGRAM_FILE + ".tmp"))


def test_export_files_and_release_digest(tmp_path):
    """The load-mode export writes the table beside the dense file; a signed release lists it, so a
    changed table is caught before the model loads."""
    from brahma import identity, verify, weights
    from brahma_convert.hfexport import write_dense_files
    model, cfg = tiny()
    arch = hfexport.arch_from_config(cfg)
    dense, experts = export_model(model, arch)
    out = tmp_path / "m"
    os.makedirs(out / "experts")
    write_dense_files(str(out), arch, dense)
    for eid, w in experts.items():
        weights.write_expert(weights.expert_path(str(out / "experts"), eid), w)
    import json
    from dataclasses import asdict
    (out / "arch.json").write_text(json.dumps(asdict(arch)))
    assert "ngram_table" not in weights.read_dense(str(out))
    _, d2 = load(str(out))
    assert torch.equal(d2["ngram_table"]["1"], dense["ngram_table"]["1"])
    ident = identity.load_or_create(str(tmp_path / "id"))
    rel = verify.Release(verify.sign_release(str(out), ident))
    assert qwen4exp.NGRAM_FILE in rel.files and rel.check_file(str(out), qwen4exp.NGRAM_FILE)
    with open(out / qwen4exp.NGRAM_FILE, "r+b") as fh:
        fh.seek(-4, 2)
        fh.write(b"\x01\x02\x03\x04")
    assert not rel.check_file(str(out), qwen4exp.NGRAM_FILE)


def _head(cfg, seed=7):
    """A random multi-token prediction head for `cfg` as a checkpoint has it: {name after "mtp.": tensor}, and
    the same head in transformers' own layer, whose class leaves these weights unread."""
    one = type(cfg)(**{**text_config(), "hidden_size": cfg.hidden_size, "moe_intermediate_size": cfg.moe_intermediate_size,
                       "num_hidden_layers": 1, "layer_types": ["full_attention"], "ple_layer_ids": []})
    torch.manual_seed(seed)
    ref = _perturb(transformers.AutoModelForCausalLM.from_config(one).eval())
    h, sd = cfg.hidden_size, ref.model.state_dict()
    extra = {"fc_embedding.weight": torch.randn(h, h) / h ** 0.5, "fc_hidden.weight": torch.randn(h, h) / h ** 0.5,
             "pre_fc_norm_embedding.weight": torch.randn(h) * 0.2,
             "pre_fc_norm_hidden.weight": torch.randn(cfg.hc_count * h) * 0.2}
    layer = {k: v for k, v in sd.items() if k.startswith(("layers.0.", "hyper_connection_mixer."))}
    # the hub stacks a layer's experts: [E, 2F, H] and [E, H, F]
    ex = {k: layer.pop(k) for k in list(layer) if ".mlp.experts." in k}
    if any(k.endswith("gate_up_proj") for k in ex):
        layer.update(ex)
    else:
        part = lambda p: torch.stack([ex[f"layers.0.mlp.experts.{e}.{p}_proj.weight"] for e in range(cfg.num_experts)])
        layer["layers.0.mlp.experts.gate_up_proj"] = torch.cat([part("gate"), part("up")], 1)
        layer["layers.0.mlp.experts.down_proj"] = part("down")
    return {k: v.clone().contiguous() for k, v in {**extra, **layer}.items()}, ref


def _reference_draft(model, ref, w, ids, k):
    """The head's k guesses after `ids` in PyTorch, everything computed again for each: position p's residual
    copies beside the embedding of the token at p + 1, through the head's layer at position p + 1. A guess's own
    residual and its token make the next row."""
    base, h, hc = model.model, model.config.hidden_size, model.config.hc_count
    eps = model.config.rms_norm_eps
    norm = lambda x, g: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1 + g)
    seen = []
    hook = base.layers[-1].register_forward_hook(lambda m, i, o: seen.append(o))
    base(torch.tensor([ids[:-1]]))
    hook.remove()
    res, toks, out = seen[0], list(ids[1:]), []
    layer, make = ref.model.layers[0], modeling_qwen4_exp.create_compression_mask
    for _ in range(k):
        n = len(toks)
        e = norm(base.embed_tokens(torch.tensor([toks])), w["pre_fc_norm_embedding.weight"]) @ w["fc_embedding.weight"].T
        x = norm(res, w["pre_fc_norm_hidden.weight"]).view(1, n, hc, h) @ w["fc_hidden.weight"].T + e.unsqueeze(-2)
        pos = (torch.arange(n) + 1).view(1, 1, -1).expand(3, 1, -1)
        mask = make(config=ref.config, inputs_embeds=e, attention_mask=None, cache=None)
        y = layer(x.flatten(-2), position_embeddings=ref.model.rotary_emb(e, pos), attention_mask=mask)
        out.append(int(model.lm_head(ref.model.hyper_connection_mixer(y))[0, -1].argmax()))
        res, toks = torch.cat([res, y[:, -1:]], 1), toks + [out[-1]]
    return out


async def test_the_prediction_head_guesses_as_pytorch_does(tmp_path):
    """A converted folder with the multi-token prediction head: the engine's guesses are the ones the same head
    gives in PyTorch, over prompts short and past the indexer's budget, and after further tokens."""
    import json
    from safetensors.torch import load_file, save_file
    from brahma import weights as W
    from brahma_convert import compact
    from brahma_convert.stream_export import stream_export
    big = dict(hidden_size=256, moe_intermediate_size=256, ple_embed_dim=512)       # whole Q4_K blocks
    model, cfg = tiny(kind="moe", **big)
    w, ref = _head(cfg)
    with torch.no_grad():                                   # weights FP16 holds, as a converted folder keeps them
        for x in (*model.state_dict().values(), *ref.state_dict().values(), *w.values()):
            if x.is_floating_point() and x.dim():
                x.copy_(x.half().float())
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    model.save_pretrained(src)
    f = [p for p in os.listdir(src) if p.endswith(".safetensors")]
    t = {k: v for p in f for k, v in load_file(os.path.join(src, p)).items()}
    save_file({**t, **{f"mtp.{k}": v for k, v in w.items()}}, os.path.join(src, f[0]), metadata={"format": "pt"})
    arch = hfexport.arch_from_config(cfg)
    r = stream_export(src, cfg, arch, out, log=lambda m: None)
    assert r["skipped"] == 0 and r["ignored"] == []

    def engine(folder, a):
        """The folder's engine, and what runs the model's own experts: here in PyTorch, or held in blocks."""
        fwd = RustForward(a, precision="fp32", threads=2, source=folder)
        experts = {e: W.read_expert(W.expert_path(os.path.join(folder, "experts"), e)) for e in a.expert_ids}
        if a.expert_dtype == "fp16":
            return fwd, local_executor({e: {k: v.float() for k, v in x.items()} for e, x in experts.items()})
        assert all(fwd.hold(e, kernels.ExpertKernel(x, a.expert_dtype)) for e, x in experts.items())
        return fwd, None

    async def drafts(fwd, ex, prompt, more):
        c = fwd.new_cache()
        fwd.eng.mtp_start(c.sid)
        ids, got = list(prompt), []
        await fwd.forward(ids[:-1], c, ex)
        got.append(fwd.eng.mtp_draft(c.sid, ids[1:], 3))
        for step in more:                       # several tokens accepted at a time
            await fwd.forward([ids[-1], *step[:-1]], c, ex)
            ids += step
            got.append(fwd.eng.mtp_draft(c.sid, step, 3))
        return got

    cases = [([3, 17], [[42]]), (PROMPT, [[33], [70, 2], [18, 44, 9]]), (LONG[:60], [[5], LONG[61:75]]), (WITH_EOS, [[4]])]
    want = []
    with torch.no_grad():
        for prompt, more in cases:
            ids = list(prompt)
            want.append([_reference_draft(model, ref, w, ids, 3)])
            for step in more:
                ids += step
                want[-1].append(_reference_draft(model, ref, w, ids, 3))
    ours = engine(out, arch)
    assert [await drafts(*ours, *c) for c in cases] == want
    assert len({x for c in want for g in c for x in g}) > 8                # not one token over and over

    # the head added later to a model converted without it, and stored in blocks with the other experts
    packed = str(tmp_path / "q4_k")
    (tmp_path / "out" / "arch.json").write_text(json.dumps(arch.record()))
    compact.store(out, packed, "q4_k")
    path = os.path.join(packed, qwen4exp.MTP_FILE)
    first = open(path, "rb").read()
    assert len(first) < os.path.getsize(os.path.join(out, qwen4exp.MTP_FILE))
    os.remove(path)
    assert qwen4export.add_mtp(src, packed, log=lambda m: None)["expert_dtype"] == "q4_k"
    assert open(path, "rb").read() == first
    with pytest.raises(FileExistsError):
        qwen4export.add_mtp(src, packed, log=lambda m: None)
    a4, _ = load(packed)
    ours = engine(packed, a4)
    got = [await drafts(*ours, *c) for c in cases]
    same = [x == y for g, h in zip(got, want) for x, y in zip(sum(g, []), sum(h, []))]
    assert sum(same) > len(same) / 2                        # 4-bit rounding moves some guesses of a random head
