# SPDX-License-Identifier: AGPL-3.0-only
"""brahma._native.Tokenizer (the Rust tokenizer and chat template) must match transformers exactly, and
_native.check_stop / cut_stop must keep the stop-string rules the node had in Python."""
import json
import random

import pytest

_native = pytest.importorskip("brahma._native")
pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors  # noqa: E402

TEMPLATE = ("{% for m in messages %}<|role|>{{ m['role'] }}<|end|>{{ m['content'] }}{{ eos_token }}\n{% endfor %}"
            "{% if add_generation_prompt %}<|role|>assistant<|end|>{% endif %}")
TEXTS = ["hello world", "a , b . it 's , don 't ?", " spaces  twice ", "don't stop, ok?", "<|role|>user<|end|>hi</s>",
         "héllo 🙂 日本語", ""]
CHATS = [[{"role": "user", "content": "hi there"}],
         [{"role": "system", "content": "be brief"}, {"role": "user", "content": "héllo"},
          {"role": "assistant", "content": "ok "}]]


@pytest.fixture
def model(tmp_path):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.post_processor = processors.ByteLevel(trim_offsets=False)
    t.add_special_tokens(["</s>", "<|role|>", "<|end|>"])
    t.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(TEMPLATE)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "eos_token": "</s>", "pad_token": "</s>",
        "extra_special_tokens": ["<|role|>", "<|end|>"], "clean_up_tokenization_spaces": True}))
    return str(tmp_path)


def _reference(path):
    """transformers' own tokenizer. transformers 4 (Intel Macs) cannot read this folder (extra_special_tokens
    is a list), so there it is built from tokenizer.json, by name."""
    transformers = pytest.importorskip("transformers")
    if not transformers.__version__.startswith("4."):
        return transformers.AutoTokenizer.from_pretrained(path)
    ref = transformers.PreTrainedTokenizerFast(
        tokenizer_file=f"{path}/tokenizer.json", eos_token="</s>", pad_token="</s>",
        additional_special_tokens=["<|role|>", "<|end|>"],
        clean_up_tokenization_spaces=False)             # 4 cleans up BPE text too; the node follows 5
    with open(f"{path}/chat_template.jinja") as f:
        ref.chat_template = f.read()
    return ref


def _ids(got) -> list[int]:
    return got if isinstance(got, list) else list(got["input_ids"])     # transformers 4 gives the ids alone


def test_matches_transformers(model):
    ref, ours = _reference(model), _native.Tokenizer(model)
    assert (len(ours), ours.eos_token_id) == (len(ref), ref.eos_token_id)
    assert set(ours.all_special_ids) == set(ref.all_special_ids)
    assert ours.convert_ids_to_tokens(list(range(len(ref)))) == ref.convert_ids_to_tokens(list(range(len(ref))))
    assert ours.convert_ids_to_tokens(len(ref)) is None and ours.convert_ids_to_tokens(0) == ref.convert_ids_to_tokens(0)
    for s in TEXTS:
        ids = ours(s).input_ids
        assert ids == ref(s).input_ids
        assert ours(s, add_special_tokens=False)["input_ids"] == ref(s, add_special_tokens=False)["input_ids"]
        for skip in (False, True):
            assert ours.decode(ids, skip_special_tokens=skip) == ref.decode(ids, skip_special_tokens=skip)
    for chat in CHATS:
        got = ref.apply_chat_template(chat, add_generation_prompt=True, tokenize=True)
        assert ours.apply_chat_template(chat, add_generation_prompt=True) == _ids(got)
        text = ref.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        assert ours.apply_chat_template(chat, add_generation_prompt=True, tokenize=False) == text
    got = ref.apply_chat_template(CHATS[1], continue_final_message=True, add_generation_prompt=False, tokenize=True)
    assert ours.apply_chat_template(CHATS[1], continue_final_message=True) == _ids(got)


TOOLS_TEMPLATE = ("{% if tools %}<|role|>system<|end|>{% for t in tools %}{{ t['function']['name'] }};{% endfor %}"
                  "{{ eos_token }}\n{% endif %}" + TEMPLATE +
                  "{% if add_generation_prompt and enable_thinking is defined and not enable_thinking %}"
                  "<think></think>{% endif %}")
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
                                           "parameters": {"type": "object", "properties": {}}}}]


def test_tools_and_template_variables_match_transformers(model, tmp_path):
    """A chat with tools, or with a template variable such as Qwen3's enable_thinking, renders as
    transformers renders it."""
    (tmp_path / "chat_template.jinja").write_text(TOOLS_TEMPLATE)
    ref, ours = _reference(model), _native.Tokenizer(model)
    for kw in ({"tools": TOOLS}, {"enable_thinking": False}, {"tools": TOOLS, "enable_thinking": True}, {}):
        got = ref.apply_chat_template(CHATS[0], add_generation_prompt=True, tokenize=True, **kw)
        assert ours.apply_chat_template(CHATS[0], add_generation_prompt=True, **kw) == _ids(got), kw
    assert "get_weather" in ours.apply_chat_template(CHATS[0], tools=TOOLS, tokenize=False)


def test_python_values_reach_the_template_as_they_are(model, tmp_path):
    (tmp_path / "chat_template.jinja").write_text(
        "{% for m in messages %}{% for k, v in m.items() %}{{ k }}={{ v }};{% endfor %}|{% endfor %}"
        "{{ extra | tojson }}")
    ours = _native.Tokenizer(model)
    msgs = [{"role": "user", "content": "x", "n": 3, "f": 0.5, "b": True, "none": None, "t": (1, "a")}]
    out = ours.apply_chat_template(msgs, tokenize=False, extra={"z": [1, 2.5, None, False], "a": "é"})
    assert out == "role=user;content=x;n=3;f=0.5;b=True;none=None;t=(1, 'a');|" + '{"z": [1, 2.5, null, false], "a": "é"}'
    with pytest.raises(TypeError):
        ours.apply_chat_template([{"role": "user", "content": object()}])


def test_tool_call_tokens_match_transformers(model, tmp_path):
    """The template and the ids of tool-call tokens read as on transformers'."""
    (tmp_path / "chat_template.jinja").write_text(TOOLS_TEMPLATE + "{# <tool_call> JSON calls #}")
    ref, ours = _reference(model), _native.Tokenizer(model)
    assert ours.chat_template == ref.chat_template
    for t in ("<|role|>", "</s>", "not-a-token"):
        assert ours.convert_tokens_to_ids(t) == ref.convert_tokens_to_ids(t), t
    assert ours.convert_tokens_to_ids(["<|role|>", "</s>"]) == ref.convert_tokens_to_ids(["<|role|>", "</s>"])
    assert ours.unk_token_id is None


def test_template_is_sandboxed(model, tmp_path):
    (tmp_path / "chat_template.jinja").write_text("{{ messages.__class__.__mro__[1].__subclasses__() }}")
    with pytest.raises(ValueError):
        _native.Tokenizer(model).apply_chat_template(CHATS[0])
    (tmp_path / "chat_template.jinja").write_text("{% set n = namespace(_x=1) %}")
    with pytest.raises(ValueError):
        _native.Tokenizer(model).apply_chat_template(CHATS[0])
    (tmp_path / "chat_template.jinja").write_text("{{ raise_exception('no system role') }}")
    with pytest.raises(ValueError, match="no system role"):
        _native.Tokenizer(model).apply_chat_template(CHATS[0])


def test_no_chat_template(model, tmp_path):
    (tmp_path / "chat_template.jinja").unlink()
    tok = _native.Tokenizer(model)
    assert tok.chat_template is None
    assert tok("hi").input_ids
    with pytest.raises(ValueError, match="no chat template"):
        tok.apply_chat_template(CHATS[0])


def test_today_is_the_local_date(model, tmp_path):
    from datetime import datetime
    (tmp_path / "chat_template.jinja").write_text("{{ strftime_now('%Y-%m-%d') }}")
    before = datetime.now().strftime("%Y-%m-%d")
    got = _native.Tokenizer(model).apply_chat_template(CHATS[0], tokenize=False)
    assert got in (before, datetime.now().strftime("%Y-%m-%d"))


def test_encoding_and_ids(model):
    import numpy as np
    tok = _native.Tokenizer(model)
    enc = tok("hi")
    assert "input_ids" in enc and list(enc.keys()) == ["input_ids"] and dict(enc) == {"input_ids": enc.input_ids}
    with pytest.raises(KeyError):
        enc["attention_mask"]
    ids = enc.input_ids
    assert tok.decode(np.array(ids, dtype=np.int64)) == tok.decode(ids) == "hi"
    torch = pytest.importorskip("torch")
    assert tok.decode(torch.tensor(ids)) == "hi" and tok.decode([torch.tensor(ids[0])]) == "h"


def test_a_folder_transformers_4_cannot_read(tmp_path):
    """A tokenizer folder transformers 5 wrote (a class 4.57 lacks, extra_special_tokens as a list) reads
    like any other: the same ids, end token and chat text."""
    transformers = pytest.importorskip("transformers")
    vocab = {w: i for i, w in enumerate(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "the", "capital", "of",
                                         "france", "is", "user", "assistant", "hi", "\n", "[UNK]"])}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                                unk_token="[UNK]", additional_special_tokens=["<|im_start|>"])
    d = tmp_path / "tokenizer"
    fast.save_pretrained(d)
    (d / "chat_template.jinja").write_text(
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    cfg = json.loads((d / "tokenizer_config.json").read_text())
    cfg["tokenizer_class"] = "Qwen3_5Tokenizer"
    cfg["extra_special_tokens"] = ["<|im_start|>"]
    (d / "tokenizer_config.json").write_text(json.dumps(cfg))
    tok = _native.Tokenizer(str(d))
    assert tok("the capital of france is")["input_ids"] == fast("the capital of france is")["input_ids"]
    assert tok.eos_token_id == 2 and tok.convert_tokens_to_ids("<|im_end|>") == 2
    assert tok.unk_token_id == 12 and tok.convert_tokens_to_ids("nope") == 12
    text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    assert text == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_missing_folder_or_tokenizer(tmp_path):
    with pytest.raises(FileNotFoundError):
        _native.Tokenizer(str(tmp_path / "nope"))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError):
        _native.Tokenizer(str(tmp_path))


# -- stop strings ----------------------------------------------------------------------------------

def _cut_stop(text, stops):
    """The rule the node had in Python (toolgrammar.cut_stop), in characters."""
    hits = [i for i in (text.find(s) for s in stops) if i >= 0]
    if hits:
        cut = min(hits)
        return text[:cut], True, cut
    held = max((k for s in stops for k in range(1, len(s)) if text.endswith(s[:k])), default=0)
    return text, False, len(text) - held


def test_check_stop():
    assert _native.check_stop(None) == [] and _native.check_stop([]) == []
    assert _native.check_stop("</s>") == ["</s>"] and _native.check_stop(["a", "b"]) == ["a", "b"]
    assert _native.check_stop(["é" * 64]) == ["é" * 64]                        # characters, not bytes
    for bad in (["x"] * 5, [""], "", ["y" * 65], [3], ("a",), 3, {"a": 1}):
        with pytest.raises(ValueError, match=r"^stop: at most 4 strings of 1-64 characters$"):
            _native.check_stop(bad)


def test_cut_stop_keeps_the_python_rule():
    assert _native.cut_stop("ab</to", ["</tool_call>"]) == ("ab</to", False, 2)
    assert _native.cut_stop("ab</tool_call>cd", ["</tool_call>"]) == ("ab", True, 2)
    assert _native.cut_stop("日本é", ["éx"]) == ("日本é", False, 2)
    rng = random.Random(7)
    alphabet = "ab<>/é日🙂 "
    for _ in range(3000):
        stops = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 4))) for _ in range(rng.randint(0, 4))]
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        assert _native.cut_stop(text, stops) == _cut_stop(text, stops), (text, stops)


def test_a_draft_is_counted_through_the_rust_template(model, tmp_path):
    """hfengine.read_ahead decides whether a draft is worth reading by its prompt tokens: the chat template's,
    or the messages' text alone for a template that refuses a system role (the front folds it)."""
    from brahma.hfengine import HFEngine
    eng = object.__new__(HFEngine)
    eng.tok = _native.Tokenizer(model)
    chat = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello world"}]
    assert eng._draft_tokens(chat) == len(eng.tok.apply_chat_template(chat, add_generation_prompt=True))
    (tmp_path / "chat_template.jinja").write_text(
        "{% if messages[0]['role'] == 'system' %}{{ raise_exception('no system role') }}{% endif %}" + TEMPLATE)
    eng.tok = _native.Tokenizer(model)
    assert eng._draft_tokens(chat) == len(eng.tok("be brief\nhello world", add_special_tokens=False).input_ids)
