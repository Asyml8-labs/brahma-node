# SPDX-License-Identifier: AGPL-3.0-only
"""The speech models Brahma uses, where they live, and how `brahma models add stt|tts|vad|sounds|pocket` gets them.

Each model goes to BRAHMA_HOME/models/<dir>. Only the files the runtime needs are fetched, and
nothing is downloaded unless the user runs `brahma models add`. After a download, a small
manifest (manifest.json) lists the ONNX graphs' weight tensors (name, shape, parameter count),
so the graph facts (graph.py) do not have to parse hundreds of MB again.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

from ..download import fetch
from . import brahma_home

_SILERO = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.3/"
_CED = "https://huggingface.co/mispeech/ced-tiny/resolve/ace276d29dd0bb3f3517b0fa8cf300738c409019/"
_POCKET_ONNX = "https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/58a6d00cf13d239b6748cb0769f35c580a8f606c/"
_POCKET_VOICES = ("https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/"
                  "a7056f505a4a8ca72d8b5fb1440071d6f1a35739/")

# id: the graph entity slug. kind: what the model does. The license is the one published with the
# files that are downloaded (checked on the model pages, Nov 2026).
SPEECH_MODELS = {
    "stt": {
        "id": "parakeet-tdt-0.6b-v3", "name": "NVIDIA Parakeet TDT 0.6B v3", "kind": "bm:SpeechToText",
        "dir": "stt-parakeet", "hub": "istupakov/parakeet-tdt-0.6b-v3-onnx",
        "revision": "96a516af41686ac16739edcdf3f3292d8cab5789",   # pinned: a repo owner can't swap the ONNX later
        "upstream": "nvidia/parakeet-tdt-0.6b-v3", "license": "CC-BY-4.0",
        "attribution": "Parakeet TDT 0.6B v3 by NVIDIA, CC BY 4.0; ONNX export by istupakov",
        "runtime": "onnxruntime (CPU), int8 encoder and decoder",
        "files": ["README.md", "config.json", "vocab.txt",
                  "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"],
        "need": ["encoder-model.int8.onnx", "decoder_joint-model.int8.onnx", "vocab.txt"],
        "graphs": {"encoder": "encoder-model.int8.onnx",
                   "decoder_joint": "decoder_joint-model.int8.onnx"},
        "size": "about 0.67 GB", "use": "speech-to-text for the browser microphone and non-Mac nodes",
    },
    "tts": {
        "id": "kokoro-82m", "name": "Kokoro-82M v1.0", "kind": "bm:TextToSpeech",
        "dir": "tts-kokoro", "hub": "onnx-community/Kokoro-82M-v1.0-ONNX",
        "revision": "1939ad2a8e416c0acfeecc08a694d14ef25f2231",
        "upstream": "hexgrad/Kokoro-82M", "license": "Apache-2.0",
        "attribution": "Kokoro-82M by hexgrad, Apache-2.0; ONNX export by onnx-community",
        "runtime": "onnxruntime (CPU), int8 (model_quantized.onnx); espeak-ng phonemes",
        "files": ["README.md", "config.json", "tokenizer.json", "tokenizer_config.json",
                  "onnx/model_quantized.onnx", "voices/a*.bin", "voices/b*.bin"],
        "need": ["onnx/model_quantized.onnx", "voices/af_heart.bin"],
        "graphs": {"synthesizer": "onnx/model_quantized.onnx"},
        "size": "about 0.12 GB", "use": "Brahma's speaking voice",
    },
    "vad": {
        "id": "silero-vad", "name": "Silero VAD", "kind": "bm:VoiceActivity",
        "dir": "vad-silero",
        # Pinned to the v6.2.3 release tag (master moved to the v6.3 graph, Dec 2026), and each file is
        # still checked against the digest of the copy that was reviewed
        "downloads": [
            ("silero_vad.onnx", _SILERO + "src/silero_vad/data/silero_vad.onnx",
             "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"),
            ("LICENSE", _SILERO + "LICENSE", "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b"),
        ],
        "upstream": "snakers4/silero-vad", "license": "MIT",
        "attribution": "Silero VAD by the Silero Team, MIT",
        "runtime": "onnxruntime (CPU), 32 ms frames at 16 kHz",
        "need": ["silero_vad.onnx"],
        "graphs": {"vad": "silero_vad.onnx"},
        "size": "about 2 MB", "use": "finds where speech starts and ends (endpointing)",
    },
    "sounds": {
        "id": "ced-tiny", "name": "CED-Tiny", "kind": "bm:AudioTagging",
        "dir": "sounds-ced",
        "downloads": [
            ("model.onnx", _CED + "model.onnx", "3890f227660be71886ff48633d11a731993e0206db8a486781412c28a0873435"),
            ("config.json", _CED + "config.json", "3a060c57c28b8138cf66bbab2c0dcab79f07c871b600f52a06f2652bf3cad2bd"),
        ],
        "upstream": "mispeech/ced-tiny", "license": "Apache-2.0",
        "attribution": "CED-Tiny by Heinrich Dinkel et al. (Xiaomi), Apache-2.0",
        "runtime": "onnxruntime (CPU), a few seconds at 16 kHz",
        "need": ["model.onnx", "config.json"],
        "graphs": {"tagger": "model.onnx"},
        "size": "about 7 MB", "use": "names music, instruments and other sounds when you ask Brahma to listen",
    },
    # Optional: two more voices to pick in the chat's settings. Nothing needs it.
    "pocket": {
        "id": "pocket-tts", "name": "Pocket TTS (English, April 2026)", "kind": "bm:TextToSpeech",
        "dir": "tts-pocket",
        "downloads": [                      # the files native/senses/src/pocket.rs names, each checked
            ("flow_lm_main_int8.onnx", _POCKET_ONNX + "onnx/english_2026-04/flow_lm_main_int8.onnx",
             "f9bd8106b79a0192c1c43399ab938fb24900a95c1c599870d75a884e99000116"),
            ("flow_lm_flow_int8.onnx", _POCKET_ONNX + "onnx/english_2026-04/flow_lm_flow_int8.onnx",
             "3dd781ee5abee9e195320bf0106bebd6372a852b3b36352524ee78b40554635d"),
            ("mimi_decoder_int8.onnx", _POCKET_ONNX + "onnx/english_2026-04/mimi_decoder_int8.onnx",
             "3630450a3297a101792a6ac66619ebc70ab916b265e6220c2afaef8b1673f925"),
            ("text_conditioner.onnx", _POCKET_ONNX + "onnx/english_2026-04/text_conditioner.onnx",
             "4ecee995fb69f85c7a7493d11f7b5ee15d9950facc7ab3f5c9c49ef1e03847bb"),
            ("LICENSE", _POCKET_ONNX + "onnx/LICENSE",
             "fe7b4ce83b8381cc5b216bbb4af73c570688d1b819c73bbaed8ca401f4677cd6"),
            ("tokenizer.json", _POCKET_VOICES + "languages/english_2026-04/tokenizer.json",
             "f498428e1eafee50492f7be13dc9bfafcfc12e508cd0eb1b01c92ecd5d8c6687"),
            ("alba.safetensors", _POCKET_VOICES + "languages/english_2026-04/embeddings/alba.safetensors",
             "1b704240aa9da36ab32ac05c46a8a9172031c82bc07dbab9df834f0063b24985"),
            ("marius.safetensors", _POCKET_VOICES + "languages/english_2026-04/embeddings/marius.safetensors",
             "e919b89ed4f621728f925071b9a26f249dc716fe5b795df4c4e99d2fe1a3d8de"),
        ],
        "upstream": "kyutai/pocket-tts", "license": "CC-BY-4.0",
        "attribution": "Pocket TTS by Kyutai, CC BY 4.0; ONNX export by KevinAHM; voice Alba by Alba MacKenna, "
                       "CC BY 4.0; voice Marius from Kyutai's voice donations, CC0",
        "runtime": "onnxruntime (CPU), int8",
        "need": ["text_conditioner.onnx", "flow_lm_main_int8.onnx", "flow_lm_flow_int8.onnx", "mimi_decoder_int8.onnx",
                 "tokenizer.json", "alba.safetensors", "marius.safetensors"],
        "graphs": {"text": "text_conditioner.onnx", "language_model": "flow_lm_main_int8.onnx",
                   "flow": "flow_lm_flow_int8.onnx", "decoder": "mimi_decoder_int8.onnx"},
        "size": "about 0.14 GB", "use": "adds the voices Alba and Marius",
    },
}

# Apple's on-device model is part of macOS, not a download; the ears listener uses it.
APPLE_STT = {"id": "apple-speechanalyzer", "name": "Apple SpeechAnalyzer (SpeechTranscriber)",
             "kind": "bm:SpeechToText", "license": "part of macOS (Apple)",
             "runtime": "on-device, macOS 26+, via the ears listener (Swift)"}
SAY_TTS = {"id": "macos-say", "name": "macOS say", "kind": "bm:TextToSpeech", "license": "part of macOS (Apple)",
           "runtime": "/usr/bin/say with the best installed Premium or Enhanced voice"}


def model_dir(key: str) -> str:
    return os.path.join(brahma_home(), "models", SPEECH_MODELS[key]["dir"])


def missing() -> list[str]:
    """The speech models this machine doesn't have yet (`brahma models add voice` gets them). Kokoro counts on a
    Mac too: `say` speaks without it, in the Mac's own voices."""
    have = {"stt": installed("stt") or apple_stt_available(), "vad": installed("vad") or apple_stt_available(),
            "tts": installed("tts"), "sounds": installed("sounds")}
    return [k for k, ok in have.items() if not ok and not excluded(k)]


def excluded(key: str) -> str | None:
    """Why this build leaves the speech model `key` out (the enterprise build has no Kokoro), or None."""
    from .. import edition
    return edition.excluded("kokoro") if key == "tts" else None


def installed(key: str) -> bool:
    if excluded(key):
        return False
    d = model_dir(key)
    return all(os.path.isfile(os.path.join(d, f)) for f in SPEECH_MODELS[key]["need"])


def macos_major() -> int:
    if platform.system() != "Darwin":
        return 0
    try:
        return int(platform.mac_ver()[0].split(".")[0])
    except (ValueError, IndexError):
        return 0


def ears_binary() -> str | None:
    """The built ears listener, if any (scripts/build_ears.sh)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("BRAHMA_EARS_BIN", ""),
              os.path.join(here, "ears_listener", ".build", "release", "ears"),
              os.path.join(brahma_home(), "bin", "ears")):
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def apple_stt_available() -> bool:
    return macos_major() >= 26 and ears_binary() is not None


def say_available() -> bool:
    return os.path.isfile("/usr/bin/say")


def audio_devices() -> dict:
    """The default microphone and speaker names (macOS: system_profiler, about 0.3 s; started with
    posix_spawn via netprobe._run, so it is safe inside the node). Empty where unknown."""
    if platform.system() != "Darwin":
        return {}
    from ..netprobe import _run
    try:
        data = json.loads(_run(["/usr/sbin/system_profiler", "SPAudioDataType", "-json"], timeout=5) or "{}")
    except ValueError:
        return {}
    out = {}
    for group in data.get("SPAudioDataType", []):
        for dev in group.get("_items", []):
            if dev.get("coreaudio_default_audio_input_device") == "spaudio_yes":
                out["microphone"] = dev.get("_name", "microphone")
            if dev.get("coreaudio_default_audio_output_device") == "spaudio_yes":
                out["speaker"] = dev.get("_name", "speaker")
    return out


def available() -> dict:
    """What this machine can do, cheaply (file checks only). Reported in node telemetry."""
    return {"stt": installed("stt"), "tts": installed("tts"), "pocket": installed("pocket"), "vad": installed("vad"),
            "sounds": installed("sounds"), "apple_stt": apple_stt_available(), "say": say_available(), "macos": macos_major() or None}


def manifest(key: str) -> dict | None:
    try:
        with open(os.path.join(model_dir(key), "manifest.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def build_manifest(key: str) -> dict:
    """List each ONNX graph's weight tensors (initializers): name, shape, parameter count, dtype.
    Reads only the graph protobufs (no external data, no inference)."""
    import onnx
    m = SPEECH_MODELS[key]
    d = model_dir(key)
    out = {"model": m["id"], "components": {}}
    for comp, rel in m["graphs"].items():
        path = os.path.join(d, rel)
        if not os.path.isfile(path):
            continue
        g = onnx.load(path, load_external_data=False).graph
        tensors, nodes = [], [0]

        def add(t, name):
            n = 1
            for s in t.dims:
                n *= int(s)
            tensors.append({"name": name, "shape": [int(s) for s in t.dims], "params": n,
                            "dtype": onnx.TensorProto.DataType.Name(t.data_type).lower()})

        def walk(graph, prefix=""):
            # Weights sit in initializers, and (Silero) in Constant nodes inside If branches.
            for t in graph.initializer:
                add(t, prefix + t.name)
            for nd in graph.node:
                nodes[0] += 1
                for at in nd.attribute:
                    if at.type == onnx.AttributeProto.GRAPH:
                        walk(at.g, f"{prefix}{nd.name or nd.op_type}/{at.name}/")
                    elif nd.op_type == "Constant" and at.name == "value" and len(at.t.dims) >= 1:
                        add(at.t, prefix + (nd.output[0] if nd.output else nd.name))
        walk(g)
        out["components"][comp] = {"file": rel, "bytes": os.path.getsize(path), "nodes": nodes[0],
                                   "tensors": tensors, "params": sum(t["params"] for t in tensors)}
    out["params"] = sum(c["params"] for c in out["components"].values())
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(out, f)
    return out


def download(key: str, log=print) -> str:
    """Fetch one approved speech model into BRAHMA_HOME/models/<dir> and write its manifest."""
    if why := excluded(key):
        raise RuntimeError(why)
    m = SPEECH_MODELS[key]
    d = model_dir(key)
    os.makedirs(d, exist_ok=True)
    if "hub" in m:
        from huggingface_hub import snapshot_download
        log(f"Downloading {m['hub']} ({m['size']}, {m['license']}) to {d} ...")
        snapshot_download(m["hub"], local_dir=d, allow_patterns=m["files"], revision=m["revision"])
    else:
        log(f"Downloading {m['name']} ({m['size']}, {m['license']}) to {d} ...")
        for name, url, want in m["downloads"]:
            fetch(url, Path(d) / name, want, log)
    if not installed(key):
        raise RuntimeError(f"download finished but {', '.join(m['need'])} are not all in {d}")
    try:
        man = build_manifest(key)
        log(f"Manifest: {sum(len(c['tensors']) for c in man['components'].values())} weight tensors, "
            f"{man['params'] / 1e6:.1f}M parameters.")
    except ImportError:
        log("onnx is not installed, so no tensor manifest was written (graph facts list components only).")
    return d
