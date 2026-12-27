# SPDX-License-Identifier: AGPL-3.0-only
"""Router rebalancing (brahma/router_balance.py): the Switch load-balancing loss, a forward pass that
matches production, router-only training, the accuracy check and the saved model."""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import os

import pytest
import torch

from brahma import cli
from brahma import router_balance as rb
from brahma.hfmoe import load, local_executor
from brahma.rustforward import RustForward
from test_model_graph import _tiny
from meshkit import _model_dir


def _model(tmp_path, router="softmax_topk"):
    a, dense, experts = _tiny()
    a = dataclasses.replace(a, router=router)
    d = _model_dir(tmp_path / "src", a, dense, experts)
    (tmp_path / "src" / "tokenizer").mkdir()
    (tmp_path / "src" / "tokenizer" / "tokenizer.json").write_text("{}")
    (tmp_path / "src" / "manifest.json").write_text(json.dumps({"brahma_format": 2, "verification": {"passed": True}}))
    return d


def _chunks(n, seed=0, T=12):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50, (n, T), generator=g).tolist()


def _digests(d):
    out = {}
    for root, _dirs, names in os.walk(d):
        for n in names:
            p = os.path.join(root, n)
            out[os.path.relpath(p, d)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def test_balance_loss_is_one_when_even_and_higher_when_skewed():
    N = 4
    even = torch.zeros(8, N)                                      # equal probabilities
    idx = torch.arange(8).remainder(N).view(-1, 1)                # equal picks
    assert float(rb.balance_loss(even, idx, N)) == pytest.approx(1.0)
    skew = torch.tensor([[5.0, 0, 0, 0]]).repeat(8, 1)
    assert float(rb.balance_loss(skew, torch.zeros(8, 1, dtype=torch.long), N)) > 3.5


def test_balance_loss_trains_only_through_the_probabilities():
    with torch.inference_mode(False), torch.enable_grad():   # another test may leave grad off on this thread
        logits = torch.tensor([[3.0, 0, 0, 0]] * 4, requires_grad=True)
        idx = logits.topk(1).indices
        rb.balance_loss(logits, idx, 4).backward()
    assert logits.grad[0, 0] > 0 > logits.grad[0, 1]              # descent moves probability off the hot expert


@pytest.mark.parametrize("router", ["softmax_topk", "topk_softmax"])
def test_forward_matches_production(tmp_path, router):
    d = _model(tmp_path, router)
    arch, dense = load(d)
    experts = rb.load_experts(d, arch)
    fwd = rb.Frozen(arch, dense)
    src = {l: dense["layers"][l]["router"] for l in rb.router_layers(arch, dense)}
    ids = _chunks(3)
    with torch.no_grad():
        mine = rb.forward(fwd, experts, src, torch.tensor(ids))[:, -1]
        eng = RustForward(arch, dense, "fp32", threads=2)
        prod = torch.stack([asyncio.run(eng.forward(x, eng.new_cache(), local_executor(experts))) for x in ids])
    torch.testing.assert_close(mine, prod, rtol=1e-4, atol=1e-4)


def test_training_improves_balance_and_changes_only_the_routers(tmp_path):
    d = _model(tmp_path)
    arch, dense = load(d)
    experts = rb.load_experts(d, arch)
    before = {k: v.clone() for k, v in experts["L0.E0"].items()}
    fwd = rb.Frozen(arch, dense)
    src = {l: dense["layers"][l]["router"].clone() for l in rb.router_layers(arch, dense)}
    data = _chunks(16)
    new = rb.train(fwd, experts, data, alpha=5.0, steps=40, lr=0.05)
    assert set(new) == set(src) and all(not torch.equal(new[l], src[l]) for l in src)
    assert all(torch.equal(dense["layers"][l]["router"], src[l]) for l in src)      # the loaded model is untouched
    assert all(torch.equal(experts["L0.E0"][k], before[k]) for k in before)
    a, b = rb.evaluate(fwd, experts, src, src, data), rb.evaluate(fwd, experts, src, new, data)
    assert a.top1_agreement == 1.0 and a.kl == pytest.approx(0, abs=1e-6)
    assert b.balance < a.balance


def test_save_writes_a_new_model_and_leaves_the_source_alone(tmp_path):
    d = _model(tmp_path)
    (tmp_path / "src" / "release.json").write_text("{}")
    was = _digests(d)
    arch, dense = load(d)
    new = {l: dense["layers"][l]["router"] + 0.01 for l in rb.router_layers(arch, dense)}
    out = str(tmp_path / "out")
    rb.save(d, out, new, {"alpha": 1.0})
    assert _digests(d) == was
    a2, d2 = load(out)
    assert a2 == arch and all(torch.equal(d2["layers"][l]["router"], new[l]) for l in new)
    assert torch.equal(d2["embed"], dense["embed"])
    assert not os.path.exists(os.path.join(out, "release.json"))         # signed for the source only
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["router_balance"]["alpha"] == 1.0 and "verification" not in m
    name = f"{arch.expert_ids[0]}.safetensors"
    assert os.path.samefile(os.path.join(d, "experts", name), os.path.join(out, "experts", name))
    with pytest.raises(FileExistsError):
        rb.save(d, out, new, {})
    with pytest.raises(ValueError):
        rb.save(d, d, new, {})


def test_rebalance_refuses_a_model_that_got_worse(tmp_path):
    d = _model(tmp_path)
    was = _digests(d)
    out = str(tmp_path / "out")
    with pytest.raises(rb.RebalanceError, match="nothing saved"):
        rb.rebalance(d, out, _chunks(rb.MIN_TRAIN), _chunks(rb.MIN_HOLD, 1), alpha=5.0, steps=10, lr=0.05, max_nll_rise=-100)
    assert not os.path.exists(out) and _digests(d) == was
    with pytest.raises(rb.RebalanceError, match="more text"):
        rb.rebalance(d, out, _chunks(2), _chunks(1), steps=1)


@pytest.mark.parametrize("mt", ["qwen3_5_moe", "qwen3_5_moe_text", "qwen4_moe", "deepseek_v4"])
def test_rebalance_refuses_families_it_is_not_built_for_before_loading(tmp_path, mt):
    d = tmp_path / mt
    d.mkdir()
    (d / "arch.json").write_text(json.dumps({"model_type": mt}))     # no weights: it must stop first
    with pytest.raises(rb.RebalanceError, match="not built for"):
        rb.rebalance(str(d), str(tmp_path / "out"), _chunks(rb.MIN_TRAIN), _chunks(rb.MIN_HOLD, 1))


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [hash(w) % 50 for w in text.split()]}


def test_text_is_split_by_file_so_the_check_sees_unseen_text(tmp_path):
    for i in range(12):
        (tmp_path / f"f{i}.txt").write_text(" ".join(f"w{i}x{j}" for j in range(30)))
    (tmp_path / "bin.txt").write_bytes(b"a\0b " * 100)
    (tmp_path / ".hidden.txt").write_text("x " * 100)
    train, hold = rb.load_text(_Tok(), [str(tmp_path)], chunk=10)
    assert train and hold and len(train) + len(hold) == 36
    assert not {tuple(c) for c in train} & {tuple(c) for c in hold}
    one = tmp_path / "one.txt"
    one.write_text(" ".join(f"o{j}" for j in range(80)))
    train, hold = rb.load_text(_Tok(), [str(one)], chunk=10)
    assert len(train) == 6 and len(hold) == 2
    with pytest.raises(rb.RebalanceError):
        rb.load_text(_Tok(), [str(tmp_path / "missing")])


def test_cli_passes_its_options_and_reports_a_refusal(tmp_path, monkeypatch, capsys):
    d = _model(tmp_path)
    seen = {}

    def fake(src, out, train, hold, **kw):
        seen.update(src=src, out=out, **kw)
        return {"balance": [1.4, 1.3], "effective_experts": [25, 27], "hottest_expert_pct": [69, 60],
                "nll": [2.4, 2.41], "nll_rise_pct": 0.4, "top1_unchanged_pct": 92}
    monkeypatch.setattr(rb, "rebalance", fake)
    monkeypatch.setattr(rb, "load_text", lambda tok, paths: ([[1]], [[2]]))
    monkeypatch.setattr("brahma._native.Tokenizer", lambda p: _Tok())
    cli.main(["models", "rebalance", d, "--text", str(tmp_path), "--alpha", "0.5", "--steps", "7"])
    assert seen["src"] == d and seen["out"] == d + "-balanced" and seen["alpha"] == 0.5 and seen["steps"] == 7
    assert seen["max_nll_rise"] == 1.0 and "different model" in capsys.readouterr().out

    def no(*_a, **_k):
        raise rb.RebalanceError("held-out loss rose")
    monkeypatch.setattr(rb, "rebalance", no)
    with pytest.raises(SystemExit, match="Not rebalanced"):
        cli.main(["models", "rebalance", d, "--text", str(tmp_path)])
    with pytest.raises(SystemExit, match="Give it text"):
        cli.main(["models", "rebalance", d])
