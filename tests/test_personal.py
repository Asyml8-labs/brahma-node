# SPDX-License-Identifier: AGPL-3.0-only
"""Personal copies (brahma/personal.py): choosing a person's experts, the cut model running in the
engine, retraining, the check before saving and what is written."""
from __future__ import annotations

import asyncio
import json
import os

import pytest
import torch

from brahma import cli
from brahma import personal as P
from brahma import router_balance as rb
from brahma import weights
from brahma.hfmoe import load, local_executor
from brahma.rustforward import RustForward
from test_router_balance import _digests, _model
from tinymodel import tiny
from meshkit import _model_dir


def _passages(n, seed=0, T=24):
    """Text with a habit of its own: each token is followed by the one 3 later."""
    g = torch.Generator().manual_seed(seed)
    return [P.Passage([(int(s) + 3 * i) % 50 for i in range(T)], [True] * T) for s in torch.randint(0, 50, (n,), generator=g)]


def _runnable(d):
    arch, dense = load(d)
    return P._runnable(arch, dense, P.Stored(d, arch))


def _make(tmp_path, d, **kw):
    out = str(tmp_path / "src-personal")
    kw = {"keep": 0.75, "steps": 12, "max_loss_rise": 1e9, **kw}
    return out, P.personalize(d, out, _passages(P.MIN_TRAIN), _passages(P.MIN_HOLD, 1), **kw)


def test_importance_is_the_size_of_each_experts_part_of_the_answer(tmp_path):
    fwd, experts, routers = _runnable(_model(tmp_path))
    data = _passages(4)
    want = {l: torch.zeros(fwd.a.experts) for l in routers}

    def slow(fwd, l, experts, router, x, on_route=None):
        idx, gates = rb.select(fwd.a, x @ router.T)
        for row in range(len(x)):
            for e, g in zip(idx[row].tolist(), gates[row]):
                want[l][e] += (g * rb.swiglu(experts[f"L{l}.E{e}"], x[row:row + 1])).norm()
        return rb.moe(fwd, l, experts, router, x, on_route)
    with torch.no_grad():
        rb.forward(fwd, experts, routers, P._batch(data)[0], ffn_pass=slow)
    got = P.importance(fwd, experts, routers, data)
    for l in want:
        torch.testing.assert_close(got[l], want[l], rtol=1e-4, atol=1e-5)


def test_a_copy_runs_in_the_engine_as_the_full_model_with_those_experts_masked(tmp_path):
    d = _model(tmp_path)
    out, info = _make(tmp_path, d, steps=0)
    kept = {int(l): es for l, es in info["kept"].items()}
    full = _runnable(d)
    masked = {}
    for l, w in full[2].items():                # a router row that can never win stands for a missing expert
        w = w.clone()
        w[[e for e in range(full[0].a.experts) if e not in kept[l]]] = float("nan")
        masked[l] = w

    def layer(fwd, l, experts, router, x, on_route=None):
        logits = (x @ router.T).nan_to_num(nan=float("-inf"))
        idx, gates = rb.select(fwd.a, logits)
        g = rb.group_rows(idx, fwd.a.experts)
        y = g.combine({e: rb.swiglu(experts[f"L{l}.E{e}"], x[r]) for e, r in g.rows.items()}, gates, x)
        p = fwd.d["layers"][l]
        return y + torch.sigmoid(x @ p["shared_gate"].T) * rb.swiglu(p["shared"], x)
    ids = _passages(3, 2)
    with torch.no_grad():
        want = rb.forward(full[0], full[1], masked, P._batch(ids)[0], ffn_pass=layer)[:, -1]
        arch, dense = load(out)
        assert arch.experts == 3 and len(os.listdir(os.path.join(out, "experts"))) == len(arch.expert_ids)
        eng = RustForward(arch, dense, "fp32", threads=2)
        ex = local_executor(rb.load_experts(out, arch))
        got = torch.stack([asyncio.run(eng.forward(s.ids, eng.new_cache(), ex)) for s in ids])
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_retraining_lowers_the_loss_and_the_saved_copy_is_what_was_checked(tmp_path):
    d = _model(tmp_path)
    (tmp_path / "src" / "manifest.json").write_text(json.dumps(
        {"verification": {"passed": True}, "plan": {"expert_nodes": 8, "experts_total_gb": 9.0, "mesh": {}}}))
    was = _digests(d)
    out, info = _make(tmp_path, d, steps=40)
    assert info["loss"]["personal"] < info["loss"]["cut"]
    assert _digests(d) == was                                           # the source is never changed
    saved = P.compare(_runnable(d), [_runnable(out)], _passages(P.MIN_HOLD, 1))[1]
    assert saved["loss"] == pytest.approx(info["loss"]["personal"], abs=2e-3)     # FP16 files
    m = json.load(open(os.path.join(out, "manifest.json")))
    assert m["personal"]["source"] == "src" and "verification" not in m
    assert m["plan"] == {"expert_nodes": 6, "experts_total_gb": 0.0}          # sizes the app reads
    assert load(out)[0].name == "Tiny MoE (personal)"


def test_unchanged_experts_are_links_and_no_signature_is_carried_over(tmp_path):
    d = _model(tmp_path)
    (tmp_path / "src" / "release.json").write_text("{}")
    out, info = _make(tmp_path, d, steps=0)
    for l, es in info["kept"].items():
        for new, old in enumerate(es):
            assert os.path.samefile(os.path.join(d, "experts", f"L{l}.E{old}.safetensors"),
                                    os.path.join(out, "experts", f"L{l}.E{new}.safetensors"))
    assert not os.path.exists(os.path.join(out, "release.json"))


def test_a_copy_that_fails_its_check_is_not_saved(tmp_path):
    d = _model(tmp_path)
    with pytest.raises(P.PersonalError, match=r"nothing saved.*--keep 0\.875"):
        _make(tmp_path, d, max_loss_rise=-100)
    assert os.listdir(tmp_path) == ["src"]


def test_a_new_copy_replaces_the_last_one_only_when_it_does_better(tmp_path):
    d = _model(tmp_path)
    out, first = _make(tmp_path, d, steps=20)
    was = _digests(out)
    with pytest.raises(P.PersonalError, match="it stays"):
        _make(tmp_path, d, steps=0)
    assert _digests(out) == was
    _, better = _make(tmp_path, d, steps=60)
    assert better["loss"]["personal"] < first["loss"]["personal"] and _digests(out) != was
    assert sorted(os.listdir(tmp_path)) == ["src", "src-personal"]


def test_it_never_writes_over_a_directory_that_is_not_its_own_copy(tmp_path):
    d = _model(tmp_path)
    (tmp_path / "src-personal").mkdir()
    (tmp_path / "src-personal" / "manifest.json").write_text("{}")
    with pytest.raises(P.PersonalError, match="not a personal copy"):
        _make(tmp_path, d)
    with pytest.raises(P.PersonalError, match="directory of its own"):
        P.personalize(d, d, _passages(P.MIN_TRAIN), _passages(P.MIN_HOLD))


def test_it_refuses_too_little_text_and_too_few_experts(tmp_path):
    d = _model(tmp_path)
    with pytest.raises(P.PersonalError, match="not enough text"):
        P.personalize(d, str(tmp_path / "out"), _passages(2), _passages(2))
    with pytest.raises(P.PersonalError, match="for every token"):
        _make(tmp_path, d, keep=0.1)


@pytest.mark.parametrize("fmt, worst", [("q8_0", 0.01), ("q4_k", 0.1)])
def test_block_rows_read_back_as_the_weights_packed(fmt, worst):
    w = torch.randn(6, 512, generator=torch.Generator().manual_seed(0))
    rows = P._pack(fmt, w)
    assert rows.dtype == torch.uint8 and rows.shape[0] == 6
    assert (P._unpack(fmt, rows, 512) - w).norm() / w.norm() < worst


def test_experts_stored_in_blocks_are_read_and_written_in_blocks(tmp_path):
    a, dense, experts = tiny(experts=4, vocab=50, ffn=32)
    a.expert_dtype = fmt = "q8_0"
    blocks = {e: {"gate_up": P._pack(fmt, torch.cat([w["gate"], w["up"]]).float()), "down": P._pack(fmt, w["down"].float())}
              for e, w in experts.items()}
    d = _model_dir(tmp_path / "src", a, dense, blocks)
    (tmp_path / "src" / "tokenizer").mkdir()
    (tmp_path / "src" / "manifest.json").write_text("{}")
    out, info = _make(tmp_path, d, steps=8)
    w = weights.read_expert(os.path.join(out, "experts", "L0.E0.safetensors"))
    assert weights.stored_format(w) == fmt
    saved = P.compare(_runnable(d), [_runnable(out)], _passages(P.MIN_HOLD, 1))[1]
    assert saved["loss"] == pytest.approx(info["loss"]["personal"], rel=0.01)


class _Tok:
    chat_template = "yes"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, tokenize=True):
        assert not tokenize
        return "<s>You are a bot." + "".join(f"<{m['role']}>{m['content'].strip()}</s>" for m in messages)


def _chat(at, word, n=40):
    return {"updated": at, "messages": [{"role": "user", "content": f"{word} " * n},
                                        {"role": "assistant", "content": f"{word.upper()} " * n}]}


def test_chats_are_split_by_time_and_only_their_own_words_are_scored():
    tok = _Tok()
    train, hold = P.chat_text(tok, [_chat(i, w) for i, w in enumerate(["old", "mid", "late", "new"])] + [{"messages": []}])

    def text(side, own):
        return "".join(chr(t) for s in side for t, o in zip(s.ids, s.own) if o is own)
    assert "new" in text(hold, True) and not any(w in text(hold, True) for w in ("old", "mid", "late"))
    assert "new" not in text(train, True) and "late" in text(train, True)
    assert "You are a bot" in text(train, False) and "bot" not in text(train, True) and "<user>" not in text(train, True)
    assert all(len(s.ids) == P.CHUNK == len(s.own) for s in train + hold)


def test_a_model_without_a_chat_template_reads_the_words_alone():
    tok = _Tok()
    tok.chat_template = None
    train, _hold = P.chat_text(tok, [_chat(i, "word") for i in range(4)])
    assert train and all(all(s.own) for s in train)


def test_the_command_uses_this_machines_chats_and_reports(tmp_path, monkeypatch, capsys):
    d = _model(tmp_path)
    monkeypatch.setattr(cli, "find_model", lambda _n: d)
    monkeypatch.setattr("brahma._native.Tokenizer", lambda _p: object())
    monkeypatch.setattr("brahma.chats.all_chats", lambda: ["the chats"])
    seen = []
    monkeypatch.setattr(P, "chat_text", lambda _t, chats: seen.append(chats) or (_passages(P.MIN_TRAIN), _passages(P.MIN_HOLD, 1)))
    run = ["models", "personalize", "src", "--steps", "2", "--max-loss-rise", "1000"]
    cli.main(run)
    said = capsys.readouterr().out
    assert seen == [["the chats"]] and "4 -> 3" in said and "brahma models use src-personal" in said
    assert os.path.exists(tmp_path / "src-personal" / "arch.json")
    monkeypatch.setattr(P, "chat_text", lambda _t, _c: ([], []))
    with pytest.raises(SystemExit, match="Not saved: not enough text"):
        cli.main(run)
