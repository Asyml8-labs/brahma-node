# SPDX-License-Identifier: AGPL-3.0-only
"""The two optional models that turn attached pictures and recordings into text (docs/attachments.md):
where they come from, and whether they are here. native/media runs them, on the node that runs the
chat, from BRAHMA_HOME/models/vision and BRAHMA_HOME/models/audio."""
from __future__ import annotations

import os

from .privatefile import brahma_home

_TEXT = ["generation_config.json", "tokenizer.json", "tokenizer_config.json"]
# `files` are the ones native/media/src/models.rs opens (a test checks). `revision` pins the commit,
# so the weights can't change under an install.
MODELS = {
    "vision": {"hub": "HuggingFaceTB/SmolVLM-256M-Instruct", "use": "describes images and reads text in them",
               "size": "about 0.5 GB", "license": "Apache-2.0", "revision": "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
               "files": ["onnx/vision_encoder_fp16.onnx", "onnx/embed_tokens_fp16.onnx",
                         "onnx/decoder_model_merged_fp16.onnx", *_TEXT]},
    "audio": {"hub": "onnx-community/whisper-base", "use": "transcribes speech in recordings",
              "size": "about 0.3 GB", "license": "Apache-2.0", "revision": "27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c",
              "files": ["onnx/encoder_model.onnx", "onnx/decoder_model_merged.onnx", *_TEXT]},
}


def folder(kind: str) -> str:
    return os.path.join(brahma_home(), "models", kind)


def installed(kind: str) -> bool:
    return all(os.path.isfile(os.path.join(folder(kind), f)) for f in MODELS[kind]["files"])


def download(kind: str) -> str:
    from huggingface_hub import snapshot_download
    m = MODELS[kind]
    return snapshot_download(m["hub"], local_dir=folder(kind), allow_patterns=m["files"], revision=m["revision"])
