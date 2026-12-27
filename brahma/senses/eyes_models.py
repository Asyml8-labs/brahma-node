# SPDX-License-Identifier: AGPL-3.0-only
"""The camera's models: what they are, where their files are, and how they get here.

They run in the senses host (native/vision), on ONNX Runtime: on the CPU, and on Apple silicon the
largest three on the GPU. Nothing downloads at run
time: `install()` (Settings, Camera; `brahma models add camera`; `brahma models add
vision-perception`) fetches what is missing into BRAHMA_HOME/models/vision-perception. Every file
must match the digest of the copy that was reviewed. native/vision/src/models.rs opens them by the
names below.

Faces are found (where, how many), never recognised: no model here can tell who someone is.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
import zlib
from pathlib import Path

from ..privatefile import brahma_home


def _hf(repo: str, commit: str, file: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{commit}/{file}"


_MP = "https://storage.googleapis.com/mediapipe-models"
_DINO = ("IDEA-Research/grounding-dino-tiny", "a2bb814dd30d776dcf7e30523b00659f4f141c71")
_OCR_FIND = ("PaddlePaddle/PP-OCRv6_small_det_onnx", "28fe5895c24fd108c19eb3e8479f4ab385fbfc62")
_OCR_TURN = ("PaddlePaddle/PP-LCNet_x0_25_textline_ori_onnx", "aea1f18d97338aaf84b463f90192f2820524a00a")
_OCR_READ = ("PaddlePaddle/PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513")

# Our own graphs, which hold no weights: each reads them from the publisher's file beside it. Grounding
# DINO comes without a graph (scripts/export_grounding.py). The other two are the publishers' own,
# written so that Apple's GPU takes them (scripts/apple_graphs.py).
GRAPHS = {"grounding": ("grounding-dino-tiny.onnx.zz", "grounding-dino-tiny/brahma.onnx"),
          "detector": ("rf-detr-medium.apple.onnx.zz", "rf-detr-medium.apple.onnx"),
          "depth": ("depth-anything-v2-small.apple.onnx.zz", "depth-anything-v2-small.apple.onnx")}

# model key -> {file: (address, sha256)}
FILES: dict[str, dict[str, tuple[str, str]]] = {
    "detector": {"rf-detr-medium.onnx": (
        _hf("onnx-community/rfdetr_medium-ONNX", "8553cefdd984bbaeb9d9ca8743d6a6a1c3e29dce", "onnx/model.onnx"),
        "768928acf337ac86d069c9d55a929e11e563c1e1d272a3ffc9366248d66b2654")},
    "hands": {"mediapipe/gesture_recognizer.task": (
        f"{_MP}/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482")},
    "pose": {"mediapipe/pose_landmarker_lite.task": (
        f"{_MP}/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
        "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a")},
    "faces": {"mediapipe/blaze_face_short_range.tflite": (
        f"{_MP}/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f")},
    "ocr": {
        "pp-ocr/find.onnx": (_hf(*_OCR_FIND, "inference.onnx"),
                             "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"),
        "pp-ocr/turn.onnx": (_hf(*_OCR_TURN, "inference.onnx"),
                             "94a6a0a0425f2b5f08b5df72086f2d72abe40f1d22f6d12d2cd83674f11f2ff3"),
        "pp-ocr/read.onnx": (_hf(*_OCR_READ, "inference.onnx"),
                             "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"),
        "pp-ocr/read.yml": (_hf(*_OCR_READ, "inference.yml"),
                            "ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1")},
    "grounding": {
        "grounding-dino-tiny/model.safetensors": (
            _hf(*_DINO, "model.safetensors"), "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3"),
        "grounding-dino-tiny/tokenizer.json": (
            _hf(*_DINO, "tokenizer.json"), "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
        "grounding-dino-tiny/tokenizer_config.json": (
            _hf(*_DINO, "tokenizer_config.json"), "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56")},
    "depth": {"depth-anything-v2-small.onnx": (
        _hf("onnx-community/depth-anything-v2-small", "4472b7362082ad9968fee890ca0f1e5aca36b93d", "onnx/model.onnx"),
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c")},
}
EXTRA = ("grounding", "depth")      # finding things by name, and distance: a look works without them

# What the graph and the docs say about each model (eyes_graph.py).
CARDS = {
    "detector": {"name": "RF-DETR Medium", "hub": "onnx-community/rfdetr_medium-ONNX", "license": "Apache-2.0",
                 "type": "bm:ObjectDetector", "task": "object detection, 80 COCO classes"},
    "grounding": {"name": "Grounding DINO tiny", "hub": _DINO[0], "license": "Apache-2.0",
                  "type": "bm:ObjectDetector", "task": "open-vocabulary detection from a text query"},
    "depth": {"name": "Depth Anything V2 Small", "hub": "onnx-community/depth-anything-v2-small",
              "license": "Apache-2.0", "type": "bm:DepthEstimator", "task": "relative monocular depth"},
    "ocr": {"name": "PP-OCRv6 small", "hub": _OCR_READ[0], "license": "Apache-2.0",
            "type": "bm:TextReader", "task": "text detection and recognition"},
    "hands": {"name": "MediaPipe Gesture Recognizer", "hub": "mediapipe-models/gesture_recognizer",
              "license": "Apache-2.0", "type": "bm:PoseEstimator", "task": "hand landmarks and gestures"},
    "pose": {"name": "MediaPipe Pose Landmarker lite", "hub": "mediapipe-models/pose_landmarker_lite",
             "license": "Apache-2.0", "type": "bm:PoseEstimator", "task": "body pose landmarks"},
    "faces": {"name": "MediaPipe BlazeFace short range", "hub": "mediapipe-models/blaze_face_short_range",
              "license": "Apache-2.0", "type": "bm:FaceDetector",
              "task": "face presence and boxes (no identification)"},
}


def vp_dir() -> Path:
    return Path(brahma_home()) / "models" / "vision-perception"


def _here(name: str) -> bool:
    """Whether a file is there and not empty."""
    path = vp_dir() / name
    return path.is_file() and path.stat().st_size > 0


def file_status() -> dict[str, dict]:
    """Per model: whether all its files are there, and where the first one is."""
    out = {}
    for key, files in FILES.items():
        there = all(map(_here, (*files, *GRAPHS.get(key, ())[1:])))
        out[key] = {"installed": there, "path": str(vp_dir() / next(iter(files))) if there else None}
    return out


def camera_missing() -> list[str]:
    """What the live camera's scene report still needs (`brahma models add camera`)."""
    return [k for k, v in file_status().items() if k not in EXTRA and not v["installed"]]


def _fetch(url: str, dest: Path, sha256: str, log=print) -> None:
    """Download and check one file. The log's last line is what Settings shows while it runs."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"  downloading {url}")
    h, got, said = hashlib.sha256(), 0, 0
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            h.update(chunk)
            f.write(chunk)
            got += len(chunk)
            if got - said >= 10_000_000:
                said = got
                total = int(r.headers.get("Content-Length") or 0)
                log(f"  {dest.name}: {got / 1e6:.0f}" + (f" of {total / 1e6:.0f}" if total else "") + " MB")
    if h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: does not match the reviewed copy (sha256 {h.hexdigest()}, want {sha256}); "
                           "upstream changed it, so it was not installed")
    tmp.replace(dest)


def install(log=print, everything: bool = True) -> dict[str, str]:
    """Fetch what is missing. `everything` adds the models a look works without (EXTRA)."""
    done = {}
    for key, files in FILES.items():
        if key in EXTRA and not everything:
            continue
        missing = [f for f in files if not _here(f)]
        for f in missing:
            _fetch(files[f][0], vp_dir() / f, files[f][1], log)
        if key in GRAPHS:
            ours, dest = Path(__file__).with_name(GRAPHS[key][0]), vp_dir() / GRAPHS[key][1]
            tmp = dest.with_suffix(f".{os.getpid()}.part")
            tmp.write_bytes(zlib.decompress(ours.read_bytes()))
            tmp.replace(dest)
        done[CARDS[key]["name"]] = "downloaded" if missing else "present"
    return done
