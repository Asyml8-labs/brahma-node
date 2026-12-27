# SPDX-License-Identifier: AGPL-3.0-only
"""Makes this folder's files with transformers and torch: Whisper's features of ../audio's
synthetic voice (the frames that are not silent), what its beam search picks from scripted scores,
and how its speech pipeline joins windows. Run: python native/media/testdata/transcribe/make.py"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2Config, GPT2LMHeadModel, WhisperFeatureExtractor
from transformers.models.whisper.tokenization_whisper import _find_longest_common_sequence

HERE = Path(__file__).parent
VOCAB, EOS, PROMPT = 16, 10, [11, 12, 14, 15]
SUPPRESS, BEGIN_SUPPRESS, MAX_LENGTH = [3], [5, EOS], 24


def scores(seed: int, tokens: list[int]) -> list[float]:
    """Logits that depend on every token so far (the test in transcribe.rs makes the same)."""
    h = seed
    for t in tokens:
        h = (h * 31 + t + 1) % 1000003
    return [(h * (t + 7) * 2654435 % 10007) / 10007 * 6 for t in range(VOCAB)]


def beam(seed: int) -> list[int]:
    def script(ids, _):
        out = torch.log_softmax(torch.tensor([scores(seed, r) for r in ids.tolist()]), -1)
        out[:, SUPPRESS] = -torch.inf
        if ids.shape[1] == len(PROMPT):
            out[:, BEGIN_SUPPRESS] = -torch.inf
        return out
    model = GPT2LMHeadModel(GPT2Config(vocab_size=VOCAB, n_positions=32, n_embd=8, n_layer=1, n_head=1))
    out = model.generate(torch.tensor([PROMPT]), attention_mask=torch.ones(1, len(PROMPT)), num_beams=5,
                         do_sample=False, max_length=MAX_LENGTH, eos_token_id=EOS, pad_token_id=EOS,
                         logits_processor=[script])
    return [t for t in out[0, len(PROMPT):].tolist() if t < EOS]


def windows(seed: int) -> list[list[int]]:
    """Windows of one long text, each repeating the end of the last with a few words misheard."""
    r = random.Random(seed)
    text = [r.randrange(40) for _ in range(120)]
    cuts = [text[a:a + r.randrange(30, 45)] for a in range(0, 120, 30)]
    return [[r.randrange(40) if r.random() < 0.1 else t for t in c] for c in cuts]


voice = np.fromfile(HERE / "../audio/voice.flac.python.f32", "<f4")
mel = WhisperFeatureExtractor()(voice, sampling_rate=16000, return_tensors="np").input_features[0]
mel[:, :160].astype("<f4").tofile(HERE / "voice.mel.f32")
joins = [windows(s) for s in range(8)] + [[[1, 2, 3], [4, 5]], [[1, 2, 3, 4], [3, 4, 5], [9]]]
(HERE / "python.json").write_text(json.dumps({
    "beams": [{"seed": s, "words": beam(s)} for s in range(1, 41)],
    "joins": [{"windows": w, "words": [int(t) for t in _find_longest_common_sequence(w)]} for w in joins],
}, separators=(",", ":")) + "\n")
