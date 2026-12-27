# SPDX-License-Identifier: AGPL-3.0-only
"""Test fixtures for the Rust tokenizer (native/engine/src/tokenizer), made with the Python reference.

    python3 scripts/gen_tokenizer_fixtures.py fixtures
        Trains small tokenizers with Hugging Face `tokenizers` (BPE, Unigram, WordPiece, WordLevel with
        every normalizer, pre-tokenizer, post-processor and decoder the Rust side implements) and small
        SentencePiece models with `sentencepiece`, and writes them with the ids and text Python gives
        for a hard corpus to native/engine/tests/data/tokenizers/.
    python3 scripts/gen_tokenizer_fixtures.py ref DIR [DIR ...]
        For real model tokenizer folders (tokenizer.json or tokenizer.model, tokenizer_config.json):
        writes DIR/brahma_tokref.json, the reference the Rust test checks when BRAHMA_TOKENIZER_DIRS
        lists the folders (or their parents).

Needs: pip install tokenizers transformers sentencepiece protobuf. The reference for a tokenizer.json
is Reference below (tokenizers + the transformers 5 decode rules, what the node ran before the Rust
tokenizer); for a tokenizer.model alone it is transformers' AutoTokenizer, which builds the backend
from it.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "native", "engine", "tests", "data", "tokenizers")


_NAMED = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


def _content(token):
    return token.get("content") if isinstance(token, dict) else token


class Reference:
    """A tokenizer.json folder as transformers 5 reads it: `tokenizers` with the special tokens of
    tokenizer_config.json and its decode cleanup."""

    def __init__(self, path: str):
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        self.tokens = {k: _content(cfg[k]) for k in _NAMED if cfg.get(k) is not None}
        extra = cfg.get("extra_special_tokens") or cfg.get("additional_special_tokens") or []
        if isinstance(extra, dict):
            extra = list(extra.values())
        names = dict.fromkeys([*self.tokens.values(), *map(_content, extra)])
        self.all_special_ids = [i for i in map(self.t.token_to_id, names) if i is not None]
        self.eos_token_id = self.t.token_to_id(self.tokens["eos_token"]) if "eos_token" in self.tokens else None
        unk = self.tokens.get("unk_token")
        self.unk_token_id = self.t.token_to_id(unk) if unk is not None else None
        # transformers 5: no space cleanup for BPE, which it would corrupt
        self.clean_spaces = bool(cfg.get("clean_up_tokenization_spaces")) and type(self.t.model).__name__ != "BPE"

    def __len__(self) -> int:
        return self.t.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        text = self.t.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)
        if self.clean_spaces:
            for a, b in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"),
                         (" 'm", "'m"), (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")):
                text = text.replace(a, b)
        return text


# ---------------------------------------------------------------- corpus

ADDED_SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<s>", "</s>", "<unk>", "<pad>"]


def corpus() -> list[str]:
    texts = [
        "", " ", "  ", "\n", "\t", "\r\n", "a", "Hello world", "Hello  world", "Hello   world   ",
        " leading space", "trailing space ", "   three leading", "tabs\tand\ttabs\t\t", "line\nbreaks\n\nhere\n",
        "windows\r\nline\r\nends\r\n", "mixed \t\n \u00a0 whitespace\u3000runs\u2028and\u0085more",
        "I'm sure you're right, they've said it's fine and we'll see; I'd go. DON'T SHOUT, Y'ALL'RE LOUD.",
        "'s 't 're 've 'm 'll 'd 'S 'T 'RE 'Ve 'ſ ſ",
        "The quick brown fox jumps over the lazy dog. THE QUICK BROWN FOX!",
        "Numbers: 1 12 123 1234 12345 1234567890 3.14159 -42 +7 1,000,000 2024-12-21",
        "Arabic-Indic ٠١٢٣٤٥٦٧٨٩ and superscripts x² y³ ½ ¼ Ⅻ ⅷ ① ⑳",
        "Café naïve résumé coöperate fiancée Ångström São Paulo",
        "Cafe\u0301 nai\u0308ve re\u0301sume\u0301 A\u030a e\u0301\u0301 a\u0328\u0301 \u1e0b\u0323",
        "Ｆｕｌｌｗｉｄｔｈ ＡＢＣ １２３ ｶﾀｶﾅ ﬁ ﬂ ﬃ ㎏ ℡ ™ Ⅸ",
        "中文测试：你好，世界！这是一个测试句子。",
        "日本語のテキストです。ひらがな、カタカナ、漢字。ｱｲｳ",
        "한국어 텍스트입니다. 안녕하세요! \u1100\u1161\u11a8 \u1112\u1161\u11ab",
        "Русский текст: Привет, мир! Ёжик в тумане.",
        "Ελληνικά: Γειά σου Κόσμε! ΣΊΣΥΦΟΣ ς",
        "עברית: שלום עולם", "العربية: مرحبا بالعالم!", "हिन्दी: नमस्ते दुनिया। क्षत्रिय",
        "ไทย: สวัสดีชาวโลก", "Tiếng Việt: Xin chào thế giới",
        "Emoji: 😀 😃 👍🏽 👨‍👩‍👧‍👦 🏳️‍🌈 🇫🇷🇩🇪 ❤️ ☺️ #️⃣ 🧑🏿‍🚀",
        "Symbols: © ® ™ § ¶ † ‡ • … ‰ ′ ″ € £ ¥ ₹ ∑ ∫ √ ∞ ≠ ≤ ≥ ← → ↑ ↓ ⌘ ⌥",
        "Punctuation!!! ??? ... --- ___ *** ### @@@ $$$ %%% ^^^ &&& ((( ))) [[[ ]]] {{{ }}} ||| \\\\ /// ~~~ ```",
        "code: def f(x):\n    return x**2 + 1  # comment\n\tif a==b and c!=d: pass",
        "fn main() { let v: Vec<u32> = (0..10).map(|i| i * 2).collect(); println!(\"{v:?}\"); }",
        "URL https://example.com/path?q=1&r=two#frag and mail user.name+tag@example.org",
        "JSON {\"key\": [1, 2.5, true, null], \"nested\": {\"a\": \"b\"}}",
        "Zero\u200bwidth\u200cjoiners\u200dand\ufeffBOM and soft\u00adhyphen",
        "Controls \x01\x02\x07\x1b\x7f\x85 and NUL \x00 here",
        "Private use \ue000\uf8ff\U000f0000 and replacement \ufffd",
        "Surrogate-ish planes: \U0001d400\U0001d401 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 𝟘𝟙𝟚",
        "Added tokens: <|endoftext|> and <|im_start|>user\nhi<|im_end|>",
        "glued<|im_start|>tokens<|im_end|>here<|endoftext|><|endoftext|>",
        "  <|im_start|>  spaced  <|im_end|>  ", "<s>start</s> and <unk> <pad>", "<|im_start|><|im_end|>",
        "single word: think <think>inside</think> unthink thinker [MASK] mask [mask]",
        "ending with special <|endoftext|>", "<|endoftext|> starting with special",
        "ALLCAPS lowercase MiXeD CamelCase snake_case kebab-case SCREAMING_SNAKE",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "a" * 300 + " " + "ab" * 150,
        "▁ already ▁▁ has ▁metaspace▁ chars", "ĠĠ byte level looking Ġchars Ċ",
        "\u3000ideographic space start", "end with newline\n", "\n\nstarts with newlines",
        "   \n   \n   ", "\t\t\n\t", "x\u0300\u0301\u0302\u0303\u0304\u0305 stacked",
        "Ⓐⓑⓒ ⒜⒝ ㊀ ㍿ ℌℍℎ ℵ K Å ǅ ǈ ǋ",
        "Mixed中文English混合text123数字",
        "İstanbul ıi ß ẞ ŉ ǰ ΐ",
        "Dots... and—dashes–here “quotes” ‘single’ «guillemets» „low“",
    ]
    rng = random.Random(1234)
    pool = [t for t in texts if t]
    for _ in range(8):
        parts = rng.sample(pool, 3)
        texts.append(rng.choice(["", " ", "\n", "<|im_start|>", "  "]).join(parts))
    return texts


def training_corpus() -> list[str]:
    rng = random.Random(7)
    base = corpus()
    words = []
    for t in base:
        words.extend(t.split())
    out = list(base) * 3
    for _ in range(3000):
        out.append(" ".join(rng.choice(words) for _ in range(rng.randint(3, 12))))
    return out


# ---------------------------------------------------------------- tokenizer.json cases

def build_cases():
    from tokenizers import Tokenizer, AddedToken, Regex, decoders, models, normalizers, pre_tokenizers, \
        processors, trainers

    train = training_corpus()
    GPT2 = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    LLAMA3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    QWEN2 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    O200K = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
             r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
             r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    TEKKEN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?"
              r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    DSV3 = [r"\p{N}{1,3}", "[一-龥\u3040-ゟ゠-ヿ]+",
            r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]
    KIMI = (r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")

    def split(p, behavior="isolated", invert=False):
        return pre_tokenizers.Split(Regex(p), behavior=behavior, invert=invert)

    def specials(tok, extra=(), normal=()):
        toks = [AddedToken(t, special=True, normalized=False) for t in ADDED_SPECIAL + list(extra)]
        tok.add_special_tokens(toks)
        if normal:
            tok.add_tokens(list(normal))

    def bpe_bytelevel(name, pre, normalizer=None, post=None, vocab=400, extra_added=(), normal_added=(),
                      decoder=None, model_kw=None):
        tok = Tokenizer(models.BPE(**(model_kw or {})))
        if normalizer is not None:
            tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        tok.decoder = decoder or decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                 show_progress=False, special_tokens=[])
        tok.train_from_iterator(train, tr)
        specials(tok, extra_added, normal_added)
        if post is not None:
            tok.post_processor = post
        return name, tok

    def template(bos="<s>", eos=None):
        single = (f"{bos} " if bos else "") + "$A" + (f" {eos}" if eos else "")
        sp = [(t, None) for t in [bos, eos] if t]
        return single, sp

    cases = []

    def add(name, tok, cfg=None, template_tokens=None):
        cases.append((name, tok, cfg or {}, template_tokens))

    # byte-level BPE families
    add(*bpe_bytelevel("bpe_gpt2", pre_tokenizers.ByteLevel(add_prefix_space=False),
                       post=processors.ByteLevel(trim_offsets=True)),
        cfg={"eos_token": "<|endoftext|>", "bos_token": "<|endoftext|>", "unk_token": "<|endoftext|>",
             "clean_up_tokenization_spaces": True})
    add(*bpe_bytelevel("bpe_gpt2_prefix_space", pre_tokenizers.ByteLevel(add_prefix_space=True)),
        cfg={"eos_token": "<|endoftext|>"})
    add(*bpe_bytelevel("bpe_llama3", pre_tokenizers.Sequence([split(LLAMA3), pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False)]), extra_added=["<|begin_of_text|>"]),
        cfg={"bos_token": "<|begin_of_text|>", "eos_token": "<|endoftext|>",
             "clean_up_tokenization_spaces": True}, template_tokens=("<|begin_of_text|>", None))
    add(*bpe_bytelevel("bpe_qwen2", pre_tokenizers.Sequence([split(QWEN2), pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False)]), normalizer=normalizers.NFC(),
        normal_added=[AddedToken("<think>", normalized=False, special=False),
                      AddedToken("</think>", normalized=False, special=False)]),
        cfg={"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
             "additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    add(*bpe_bytelevel("bpe_deepseek_v3", pre_tokenizers.Sequence(
        [split(DSV3[0]), split(DSV3[1]), split(DSV3[2]),
         pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])),
        cfg={"bos_token": {"content": "<s>", "lstrip": False}, "eos_token": "</s>"},
        template_tokens=("<s>", None))
    add(*bpe_bytelevel("bpe_o200k", pre_tokenizers.Sequence([split(O200K), pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False)])), cfg={"eos_token": "<|endoftext|>"})
    add(*bpe_bytelevel("bpe_tekken", pre_tokenizers.Sequence([split(TEKKEN), pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False)])), cfg={"bos_token": "<s>", "eos_token": "</s>"},
        template_tokens=("<s>", "</s>"))
    add(*bpe_bytelevel("bpe_kimi", pre_tokenizers.Sequence([split(KIMI), pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False)])), cfg={"eos_token": "<|im_end|>"})
    add(*bpe_bytelevel("bpe_smollm", pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                              pre_tokenizers.ByteLevel(add_prefix_space=False)])),
        cfg={"eos_token": "<|endoftext|>", "bos_token": "<|endoftext|>"})
    add(*bpe_bytelevel("bpe_roberta", pre_tokenizers.ByteLevel(add_prefix_space=True),
                       post=processors.RobertaProcessing(("</s>", 0), ("<s>", 0))),
        cfg={"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>"},
        template_tokens="roberta")
    add(*bpe_bytelevel("bpe_bytelevel_normalizer", pre_tokenizers.Split(Regex(r"\s+"), "merged_with_next"),
                       normalizer=normalizers.Sequence([normalizers.Strip(), normalizers.ByteLevel()]),
                       decoder=decoders.ByteLevel()), cfg={})
    add(*bpe_bytelevel("bpe_added_flags", pre_tokenizers.ByteLevel(add_prefix_space=False),
                       normalizer=normalizers.Lowercase(),
                       normal_added=[AddedToken("think", single_word=True, normalized=False),
                                     AddedToken("[MASK]", lstrip=True, rstrip=True, normalized=True),
                                     AddedToken("SPACED", lstrip=True, normalized=False, special=False),
                                     AddedToken("Hello", normalized=True),
                                     AddedToken("WORLD", rstrip=True, normalized=False)]),
        cfg={"mask_token": "[MASK]", "eos_token": "<|endoftext|>",
             "extra_special_tokens": {"a": "<|im_start|>", "b": "<pad>"}})
    # Ids for vocab entries and pairs
    add(*bpe_bytelevel("bpe_merges_ignore", pre_tokenizers.ByteLevel(add_prefix_space=False),
                       model_kw={"ignore_merges": True}), cfg={})

    # SentencePiece-style BPE with byte fallback (Llama 2 legacy, and the Metaspace forms)
    def bpe_spm(name, normalizer, pre, decoder, post=None, unk=True, fuse=True):
        tok = Tokenizer(models.BPE(unk_token="<unk>" if unk else None, fuse_unk=fuse, byte_fallback=True))
        if normalizer is not None:
            tok.normalizer = normalizer
        if pre is not None:
            tok.pre_tokenizer = pre
        tok.decoder = decoder
        tr = trainers.BpeTrainer(vocab_size=350, show_progress=False,
                                 special_tokens=["<unk>", "<s>", "</s>"] + [f"<0x{i:02X}>" for i in range(256)],
                                 limit_alphabet=120)
        tok.train_from_iterator(train, tr)
        specials(tok)
        if post is not None:
            tok.post_processor = post
        return name, tok

    llama2_dec = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
                                    decoders.Strip(" ", 1, 0)])
    add(*bpe_spm("bpe_llama2_legacy", normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]),
                 None, llama2_dec), cfg={"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"},
        template_tokens=("<s>", None))
    add(*bpe_spm("bpe_metaspace_first", None, pre_tokenizers.Metaspace(prepend_scheme="first", split=False),
                 llama2_dec), cfg={"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"},
        template_tokens=("<s>", None))
    add(*bpe_spm("bpe_metaspace_first_strip", normalizers.Sequence([normalizers.Strip(), normalizers.Replace(
        Regex(" {2,}"), " ")]), pre_tokenizers.Metaspace(prepend_scheme="first", split=True),
        decoders.Metaspace(prepend_scheme="first")), cfg={"unk_token": "<unk>"})
    add(*bpe_spm("bpe_metaspace_never_nounk", None, pre_tokenizers.Metaspace(prepend_scheme="never", split=True),
                 decoders.Sequence([decoders.Metaspace(prepend_scheme="never"), decoders.ByteFallback()]),
                 unk=False), cfg={})
    add(*bpe_spm("bpe_metaspace_always_nofuse", None, pre_tokenizers.Metaspace(prepend_scheme="always"),
                 decoders.Sequence([decoders.ByteFallback(), decoders.Metaspace()]), fuse=False), cfg={})
    add(*bpe_spm("bpe_gemma_like", normalizers.Replace(" ", "▁"),
                 pre_tokenizers.Split(" ", "merged_with_previous"),
                 decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])),
        cfg={"bos_token": "<s>", "eos_token": "</s>"}, template_tokens=("<s>", None))

    # BPE with a continuing-subword prefix and an end-of-word suffix (old OpenAI GPT / CLIP style)
    tok = Tokenizer(models.BPE(unk_token="<unk>", end_of_word_suffix="</w>"))
    tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.BPEDecoder(suffix="</w>")
    tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=350, show_progress=False, special_tokens=["<unk>"],
                                                       end_of_word_suffix="</w>", limit_alphabet=200))
    specials(tok)
    add("bpe_suffix_whitespace", tok, {"unk_token": "<unk>"})
    tok = Tokenizer(models.BPE(unk_token="[UNK]", continuing_subword_prefix="##"))
    tok.normalizer = normalizers.NFD()
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.decoder = decoders.WordPiece()
    tok.train_from_iterator(train, trainers.BpeTrainer(vocab_size=350, show_progress=False, special_tokens=["[UNK]"],
                                                       continuing_subword_prefix="##", limit_alphabet=150))
    add("bpe_prefix_wordpiece_decoder", tok, {"unk_token": "[UNK]", "clean_up_tokenization_spaces": True})

    # Unigram
    def unigram(name, normalizer, pre, decoder, byte_fallback=False, vocab=600, post=None):
        tok = Tokenizer(models.Unigram())
        if normalizer is not None:
            tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        tok.decoder = decoder
        tr = trainers.UnigramTrainer(vocab_size=vocab, show_progress=False, unk_token="<unk>",
                                     special_tokens=["<pad>", "</s>", "<unk>"] + (
                                         [f"<0x{i:02X}>" for i in range(256)] if byte_fallback else []),
                                     max_piece_length=12)
        tok.train_from_iterator(train, tr)
        if byte_fallback:
            # the trainer makes a fresh model, so the flag goes in afterwards
            j = json.loads(tok.to_str())
            j["model"]["byte_fallback"] = True
            tok = Tokenizer.from_str(json.dumps(j))
        specials(tok)
        if post is not None:
            tok.post_processor = post
        return name, tok

    add(*unigram("unigram_metaspace", normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()]),
                 pre_tokenizers.Metaspace(), decoders.Metaspace(), vocab=350,
                 post=processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])),
        cfg={"eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "clean_up_tokenization_spaces": True})
    add(*unigram("unigram_byte_fallback", normalizers.NFKD(), pre_tokenizers.Sequence(
        [pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Metaspace(prepend_scheme="always")]),
                 decoders.Sequence([decoders.Metaspace(), decoders.ByteFallback(), decoders.Fuse()]),
                 byte_fallback=True, vocab=450), cfg={"unk_token": "<unk>"})
    add(*unigram("unigram_replace_strip", normalizers.Sequence([
        normalizers.Replace(Regex(r"\A +| +\z"), ""), normalizers.Replace(Regex(" {2,}"), " "),
        normalizers.Replace(" ", "▁"), normalizers.Replace(Regex("\\A▁"), "▁▁"), normalizers.StripAccents()]),
        pre_tokenizers.Metaspace(prepend_scheme="always", split=False),
        decoders.Sequence([decoders.Replace("▁", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)])),
        cfg={"unk_token": "<unk>"})
    add(*unigram("unigram_nmt_punct", normalizers.Sequence([normalizers.Nmt(), normalizers.NFKC()]),
                 pre_tokenizers.Sequence([pre_tokenizers.Punctuation("isolated"), pre_tokenizers.Metaspace()]),
                 decoders.Metaspace()), cfg={"unk_token": "<unk>"})

    # WordPiece
    def wordpiece(name, normalizer, pre, post=None, decoder=None):
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]", max_input_chars_per_word=40))
        tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        tok.decoder = decoder or decoders.WordPiece()
        tok.train_from_iterator(train, trainers.WordPieceTrainer(
            vocab_size=500, show_progress=False, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
            limit_alphabet=300))
        if post is not None:
            tok.post_processor = post
        return name, tok

    add(*wordpiece("wordpiece_bert", normalizers.BertNormalizer(), pre_tokenizers.BertPreTokenizer(),
                   post=processors.BertProcessing(("[SEP]", 3), ("[CLS]", 2))),
        cfg={"unk_token": "[UNK]", "sep_token": "[SEP]", "cls_token": "[CLS]", "pad_token": "[PAD]",
             "mask_token": "[MASK]", "clean_up_tokenization_spaces": True}, template_tokens="bert")
    add(*wordpiece("wordpiece_bert_cased", normalizers.BertNormalizer(lowercase=False, strip_accents=True,
                                                                      handle_chinese_chars=False),
                   pre_tokenizers.BertPreTokenizer(),
                   post=processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                      special_tokens=[("[CLS]", 2), ("[SEP]", 3)])),
        cfg={"unk_token": "[UNK]", "clean_up_tokenization_spaces": False})
    add(*wordpiece("wordpiece_nfd_strip", normalizers.Sequence([normalizers.NFD(), normalizers.StripAccents(),
                                                                normalizers.Lowercase()]),
                   pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Digits(False)])),
        cfg={"unk_token": "[UNK]"})

    # WordLevel with the remaining pre-tokenizers and decoders
    def wordlevel(name, normalizer, pre, decoder=None):
        tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
        if normalizer is not None:
            tok.normalizer = normalizer
        tok.pre_tokenizer = pre
        if decoder is not None:
            tok.decoder = decoder
        tok.train_from_iterator(train, trainers.WordLevelTrainer(vocab_size=400, show_progress=False,
                                                                 special_tokens=["<unk>", "<pad>"]))
        return name, tok

    add(*wordlevel("wordlevel_punct_digits", normalizers.Lowercase(), pre_tokenizers.Sequence([
        pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Punctuation("contiguous"), pre_tokenizers.Digits(True)])),
        cfg={"unk_token": "<unk>", "clean_up_tokenization_spaces": True})
    add(*wordlevel("wordlevel_split_behaviors", None, pre_tokenizers.Sequence([
        split(r"\s+", "removed"), split(r"[.,!?;:]", "merged_with_previous"), split(r"\d", "merged_with_next"),
        split(r"[aeiou]+", "contiguous"), split(r"[^\x00-\x7f]", "isolated", invert=True)]),
                   decoder=decoders.CTC(pad_token="<pad>", word_delimiter_token="|")), cfg={"unk_token": "<unk>"})
    add(*wordlevel("wordlevel_chardelim", normalizers.Sequence([normalizers.Strip(left=True, right=False),
                                                                normalizers.Prepend("_")]),
                   pre_tokenizers.Sequence([pre_tokenizers.CharDelimiterSplit("e"),
                                            pre_tokenizers.Punctuation("removed"),
                                            pre_tokenizers.Punctuation("merged_with_next")]),
                   decoder=decoders.Sequence([decoders.Replace(Regex("_+"), "-"), decoders.Strip("-", 1, 1),
                                              decoders.Fuse()])), cfg={})
    add(*wordlevel("wordlevel_invert_split", normalizers.NFKC(),
                   split(r"\p{L}+|\p{N}+", "isolated", invert=True)), cfg={})
    return cases


# ---------------------------------------------------------------- SentencePiece cases

def spm_cases(tmp: str):
    import sentencepiece as spm

    text_path = os.path.join(tmp, "train.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        for line in training_corpus():
            line = line.replace("\n", " ").replace("\r", " ").strip()
            if line:
                f.write(line + "\n")
    rules = os.path.join(tmp, "rules.tsv")
    with open(rules, "w", encoding="utf-8") as f:
        # source code points <tab> target code points: a small custom charsmap
        for src, dst in [("FF21", "41"), ("FF22", "42"), ("FB01", "66 69"), ("2460", "31"), ("3000", "20"),
                         ("65 301", "E9"), ("41 30A", "C5"), ("200B", ""), ("FF41", "61"), ("2122", "54 4D"),
                         ("D7", "78"), ("1F600", "3A 29"), ("E9", "65 301")]:
            f.write(f"{src}\t{dst}\n")

    def train(name, **kw):
        prefix = os.path.join(tmp, name)
        args = dict(input=text_path, model_prefix=prefix, vocab_size=kw.pop("vocab_size", 400),
                    character_coverage=0.995, bos_id=1, eos_id=2, unk_id=0, pad_id=-1, minloglevel=2)
        args.update(kw)
        spm.SentencePieceTrainer.train(**args)
        with open(prefix + ".model", "rb") as f:
            return f.read()

    out = []
    uni_nmt = train("uni_nmt", model_type="unigram", vocab_size=600)
    out.append(("spm_unigram_t5", uni_nmt, {"tokenizer_class": "T5Tokenizer", "extra_ids": 3, "eos_token": "</s>",
                                             "unk_token": "<unk>", "pad_token": "<pad>"}))
    uni_rules = train("uni_rules", model_type="unigram", vocab_size=600, normalization_rule_tsv=rules,
                      user_defined_symbols=["<sep>", "@@"], control_symbols=["<ctl>"])
    out.append(("spm_unigram_generic", uni_rules, {}))
    bpe_bf = train("bpe_bf", model_type="bpe", byte_fallback=True, normalization_rule_name="identity",
                   vocab_size=900, user_defined_symbols=["<sep>"], control_symbols=["<ctl>"], character_coverage=0.98)
    out.append(("spm_bpe_llama", bpe_bf, {"tokenizer_class": "LlamaTokenizer", "bos_token": "<s>",
                                          "eos_token": "</s>", "unk_token": "<unk>"}))
    out.append(("spm_bpe_llama_legacy", bpe_bf, {"tokenizer_class": "LlamaTokenizerFast", "legacy": True,
                                                 "add_eos_token": True}))
    out.append(("spm_bpe_generic", bpe_bf, {"legacy": False}))
    bpe_plain = train("bpe_plain", model_type="bpe", normalization_rule_name="identity", vocab_size=800, character_coverage=0.98,
                      remove_extra_whitespaces=False, add_dummy_prefix=False)
    out.append(("spm_bpe_generic_nodummy", bpe_plain, {}))
    return out


# ---------------------------------------------------------------- reference output

def reference_small(path: str, texts: list[str], rng: random.Random) -> dict:
    t = Reference(path)
    return reference(t, texts, rng, t.encode,
                     len(t), t.all_special_ids, t.eos_token_id, t.unk_token_id,
                     lambda i: t.t.id_to_token(i), lambda s: t.t.token_to_id(s))


def reference_transformers(path: str, texts: list[str], rng: random.Random) -> dict:
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(path)
    return reference(t, texts, rng, lambda s, sp: t(s, add_special_tokens=sp).input_ids,
                     len(t), t.all_special_ids, t.eos_token_id, t.unk_token_id,
                     lambda i: t.convert_ids_to_tokens(i), lambda s: t.backend_tokenizer.token_to_id(s))


FULL_IDS = 12


def _ids_or_hash(i: int, ids: list[int]):
    """ids, or past the first FULL_IDS texts the FNV-1a 64 of "1,2,3" as 16 hex digits."""
    return ids if i < FULL_IDS else f"{fnv64(','.join(map(str, ids)).encode()):016x}"


def reference(t, texts, rng, encode, vocab_size, special_ids, eos, unk, id_to_token, token_to_id) -> dict:
    enc = [encode(s, False) for s in texts]
    enc_sp = [encode(s, True) for s in texts]
    # decodes: the encodings, and random id runs (byte tokens, specials, anything)
    seqs = list(enc[:15])
    ids = list(range(vocab_size))
    byte_ids = [token_to_id(f"<0x{b:02X}>") for b in range(256)]
    byte_ids = [i for i in byte_ids if i is not None]
    for _ in range(25):
        n = rng.randint(1, 12)
        seq = [rng.choice(ids) for _ in range(n)]
        if byte_ids and rng.random() < 0.5:
            at = rng.randint(0, len(seq))
            seq[at:at] = [rng.choice(byte_ids) for _ in range(rng.randint(1, 4))]
        seqs.append(seq)
    seqs += [s for s in enc_sp[:10] if s not in seqs]
    dec = [t.decode(s, skip_special_tokens=False) for s in seqs]
    dec_skip = [t.decode(s, skip_special_tokens=True) for s in seqs]
    probe = sorted(set(rng.sample(ids, min(25, len(ids))) + special_ids))
    return {
        "vocab_size": vocab_size,
        "special_ids": special_ids,
        "eos_id": eos,
        "unk_id": unk,
        # the first texts' ids in full (readable when a test fails), the rest as hashes to keep
        # the fixtures small
        "encode": [_ids_or_hash(i, e) for i, e in enumerate(enc)],
        # null where the post-processor added nothing
        "encode_special": [None if a == b else _ids_or_hash(i, b) for i, (a, b) in enumerate(zip(enc, enc_sp))],
        "decode_ids": seqs,
        "decode": dec,
        "decode_skip": dec_skip,
        # [id, its token, that token's id back (None when the string is not a vocab key)]
        "id_to_token": [[i, id_to_token(i), token_to_id(id_to_token(i)) if id_to_token(i) is not None else None]
                        for i in probe],
    }


# ---------------------------------------------------------------- regex classes

# The character classes the split patterns of real models use. The Rust side translates Oniguruma
# patterns to the regex crate, so every code point's membership is checked against Oniguruma.
CLASSES = [r"\s", r"\p{L}", r"\p{N}", r"\p{Lu}", r"\p{Ll}", r"\p{Lt}", r"\p{Lm}", r"\p{Lo}", r"\p{M}",
           r"\p{P}", r"\p{S}", r"\p{Han}", r"\d", r"\w", r"[^\r\n\p{L}\p{N}]", r"[\p{L}\p{M}&&[^\p{Han}]]",
           "[一-龥\u3040-ゟ゠-ヿ]", r"[A-Za-z]", r"(?i:[a-z])", r"(?i:k)", r"(?i:s)", r"."]


def classes() -> dict:
    """{pattern: [[first, last], ...]} code point ranges Oniguruma matches (surrogates left out)."""
    from tokenizers import Regex, pre_tokenizers

    cps = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    text = "".join(map(chr, cps))
    out = {}
    for p in CLASSES:
        non = bytearray(len(cps))
        for piece, (a, b) in pre_tokenizers.Split(Regex(p), "removed").pre_tokenize_str(text):
            assert b - a == len(piece)
            non[a:b] = b"\x01" * (b - a)
        ranges = []
        for i, c in enumerate(cps):
            if non[i]:
                continue
            if ranges and (ranges[-1][1] == c - 1 or (ranges[-1][1] == 0xD7FF and c == 0xE000)):
                ranges[-1][1] = c
            else:
                ranges.append([c, c])
        out[p] = ranges
    return out


# ---------------------------------------------------------------- normalizers per code point

def fnv64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def normalizer_hashes(t5_dir: str) -> list:
    """[[normalizer json, changed code point count, FNV-1a 64 of "cp:output\n" for each]].

    Every code point goes through each normalizer alone; only the ones it changes are hashed, so
    the fixture stays a few bytes while covering all of Unicode."""
    from tokenizers import Tokenizer, normalizers

    t5 = json.loads(Tokenizer.from_file(os.path.join(t5_dir, "tokenizer.json")).to_str()) \
        if os.path.isfile(os.path.join(t5_dir, "tokenizer.json")) else None
    norms = [normalizers.NFC(), normalizers.NFD(), normalizers.NFKC(), normalizers.NFKD(),
             normalizers.Lowercase(), normalizers.StripAccents(), normalizers.Nmt(),
             normalizers.BertNormalizer(), normalizers.BertNormalizer(lowercase=False, strip_accents=False),
             normalizers.BertNormalizer(handle_chinese_chars=False, strip_accents=True, lowercase=False),
             normalizers.ByteLevel(), normalizers.Strip()]
    js = [json.loads(Tokenizer_with(n).to_str())["normalizer"] for n in norms]
    if t5 is not None:
        js.append(t5["normalizer"])
    out = []
    cps = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    for j in js:
        n = Tokenizer.from_str(json.dumps({"version": "1.0", "normalizer": j, "model": {
            "type": "WordLevel", "vocab": {}, "unk_token": "x"}})).normalizer
        buf = bytearray()
        count = 0
        for ch in cps:
            o = n.normalize_str(ch)
            if o != ch:
                count += 1
                buf += f"{ord(ch)}:{o}\n".encode("utf-8", "surrogatepass")
        if j.get("type") == "Precompiled":
            # the charsmap is in spm_unigram_t5/tokenizer.model; the test reads it from there
            j = {"type": "Precompiled", "precompiled_charsmap": "spm_unigram_t5/tokenizer.model"}
        out.append([j, count, f"{fnv64(bytes(buf)):016x}"])
    return out


def pre_tokenizer_hashes() -> list:
    """[[pre_tokenizer json, count, FNV-1a 64]] over "a" + code point + "a": for each code point
    where the pieces are not just that text, "cp:" and the pieces joined with U+0001, then a newline."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    pres = [pre_tokenizers.Punctuation(), pre_tokenizers.BertPreTokenizer(), pre_tokenizers.Whitespace(),
            pre_tokenizers.WhitespaceSplit(), pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.Digits(individual_digits=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
            pre_tokenizers.Metaspace(prepend_scheme="never"), pre_tokenizers.CharDelimiterSplit("\u00e9")]
    out = []
    cps = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    for pre in pres:
        t = Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
        t.pre_tokenizer = pre
        j = json.loads(t.to_str())["pre_tokenizer"]
        buf = bytearray()
        count = 0
        for ch in cps:
            text = "a" + ch + "a"
            pieces = [p for p, _ in pre.pre_tokenize_str(text)]
            if pieces != [text]:
                count += 1
                buf += f"{ord(ch)}:{chr(1).join(pieces)}\n".encode("utf-8")
        out.append([j, count, f"{fnv64(bytes(buf)):016x}"])
    return out


def Tokenizer_with(n):
    from tokenizers import Tokenizer, models
    t = Tokenizer(models.WordLevel({"x": 0}, unk_token="x"))
    t.normalizer = n
    return t


def _drop_byte_added(path: str) -> None:
    """The trainers can only put <0xXX> byte tokens in the vocab as special tokens; real models
    (Llama, Gemma) keep them as plain vocab entries, so take them out of added_tokens."""
    with open(path, encoding="utf-8") as f:
        j = json.load(f)
    keep = [t for t in j["added_tokens"] if not (len(t["content"]) == 6 and t["content"].startswith("<0x")
                                                 and t["content"].endswith(">"))]
    if len(keep) != len(j["added_tokens"]):
        j["added_tokens"] = keep
        write_json(path, j)


def write_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def fixtures() -> None:
    from tokenizers import processors

    texts = corpus()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    write_json(os.path.join(OUT, "corpus.json"), texts)
    write_json(os.path.join(OUT, "classes.json"), classes())
    names = []
    for name, tok, cfg, tt in build_cases():
        d = os.path.join(OUT, name)
        os.makedirs(d)
        if tt is not None and tt not in ("roberta", "bert"):
            bos, eos = tt
            single = (f"{bos} " if bos else "") + "$A" + (f" {eos}" if eos else "")
            tok.post_processor = processors.Sequence([processors.ByteLevel(trim_offsets=False),
                                                      processors.TemplateProcessing(
                single=single, special_tokens=[(x, tok.token_to_id(x)) for x in (bos, eos) if x])])
        elif tt == "roberta":
            tok.post_processor = processors.RobertaProcessing(("</s>", tok.token_to_id("</s>")),
                                                              ("<s>", tok.token_to_id("<s>")))
        elif tt == "bert":
            tok.post_processor = processors.BertProcessing(("[SEP]", tok.token_to_id("[SEP]")),
                                                           ("[CLS]", tok.token_to_id("[CLS]")))
        tok.save(os.path.join(d, "tokenizer.json"), pretty=False)
        _drop_byte_added(os.path.join(d, "tokenizer.json"))
        write_json(os.path.join(d, "tokenizer_config.json"), cfg)
        write_json(os.path.join(d, "expected.json"), reference_small(d, texts, random.Random(name)))
        names.append(name)
    with tempfile.TemporaryDirectory() as tmp:
        for name, model, cfg in spm_cases(tmp):
            d = os.path.join(OUT, name)
            os.makedirs(d)
            with open(os.path.join(d, "tokenizer.model"), "wb") as f:
                f.write(model)
            write_json(os.path.join(d, "tokenizer_config.json"), cfg)
            write_json(os.path.join(d, "expected.json"), reference_transformers(d, texts, random.Random(name)))
            names.append(name)
    # T5's Precompiled charsmap is the one from transformers' conversion of spm_unigram_t5
    from transformers import AutoTokenizer
    t5 = AutoTokenizer.from_pretrained(os.path.join(OUT, "spm_unigram_t5"))
    with tempfile.TemporaryDirectory() as tmp:
        t5.backend_tokenizer.save(os.path.join(tmp, "tokenizer.json"))
        write_json(os.path.join(OUT, "normalizers.json"), normalizer_hashes(tmp))
    write_json(os.path.join(OUT, "pre_tokenizers.json"), pre_tokenizer_hashes())
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(OUT) for f in fs)
    print(f"{len(names)} cases, {total / 1e6:.2f} MB in {OUT}", file=sys.stderr)


def ref(dirs: list[str]) -> None:
    texts = corpus()
    for d in dirs:
        cases = [d] if any(os.path.isfile(os.path.join(d, f)) for f in ("tokenizer.json", "tokenizer.model")) \
            else [os.path.join(d, x) for x in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, x))]
        for c in cases:
            rng = random.Random(os.path.basename(c))
            if os.path.isfile(os.path.join(c, "tokenizer.json")):
                r = reference_small(c, texts, rng)
            elif os.path.isfile(os.path.join(c, "tokenizer.model")):
                r = reference_transformers(c, texts, rng)
            else:
                continue
            r["texts"] = texts
            write_json(os.path.join(c, "brahma_tokref.json"), r)
            print(f"wrote {c}/brahma_tokref.json", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "fixtures":
        fixtures()
    elif len(sys.argv) >= 3 and sys.argv[1] == "ref":
        ref(sys.argv[2:])
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
