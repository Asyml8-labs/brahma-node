# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma Perception: vision (the camera, docs/vision.md) and hearing (the microphone, speech in
and spoken replies out, docs/voice.md). On by default; each part can be turned off on its own.

What turning a part off does, and where it is enforced:

* vision: the camera chip is not loaded in the chat page; /api/senses/eyes/* and /senses/eyes.js
  answer 403 (native senses/eyes_web.rs); the senses host refuses the eyes plugin's ops and the plugin
  closes the camera within a second; the mesh op `vision_call` is refused (native senses/eyes_mesh.rs);
  this node's vision facts leave the graph.
* hearing: the chat page hides the microphone, listening modes and voice settings and sends no
  spoken-reply requests; the dashboard's voice routes, /api/senses/*, answer 403 (native
  senses/web.rs; the shared heartbeat stays while either part is on);
  the senses host refuses microphone and speech ops and stops listening within a second; the
  mesh ops speech_stt, speech_tts and speech_status are refused (native senses/speech.rs);
  speech facts leave the graph.
"""
from __future__ import annotations

import importlib.util
import platform
import sys

from . import Capability, Part


def _no_voice() -> str:
    """Where hearing stays off and can't be turned on: Intel Macs, whose runtime has no speech
    packages (requirements-intel-mac.lock)."""
    if (sys.platform, platform.machine()) == ("darwin", "x86_64"):
        return "Voice is not available on Intel Macs."
    return ""


VISION_PACKAGES = ("onnxruntime",)


def _no_vision() -> str:
    """Where the live camera can't be turned on: an install without ONNX Runtime, which its models
    run on (the enterprise build)."""
    if all(importlib.util.find_spec(m) for m in VISION_PACKAGES):
        return ""
    return "Live video is not part of this install. The camera button in the chat takes pictures."


def _graph_facts(node_id: int, parts: set, state: dict | None) -> set:
    out: set = set()
    if "hearing" in parts and state is not None:
        from ..senses.graph import placement_facts
        out |= set(placement_facts(state))
    if "vision" in parts:
        from ..senses.eyes_graph import cached_vision_facts
        out |= set(cached_vision_facts(node_id))
    return out


def _doctor() -> dict:
    from ..senses import models as speech
    from ..senses import eyes_models
    out = {}
    if _no_vision() or not eyes_models.camera_missing():
        out["vision"] = "Ready"                                # where unsupported, that text is shown instead
    else:
        out["vision"] = {"status": "Needs a one-time download", "add": {"key": "camera", "label": "Add live camera (0.2 GB)"}}
    if need := speech.missing():
        say = need == ["tts"] and speech.say_available()
        out["hearing"] = {"status": "Ready, with this Mac's own voice" if say else "Needs a one-time download", "add": {"key": "voice", "label": "Add voice (0.8 GB)"}}
    else:
        out["hearing"] = "Ready"
    return out


CAPABILITY = Capability(
    id="perception",
    title="Camera and voice",
    summary="Lets a chat see through this machine's camera and hear through its microphone, "
            "and speak replies. Models run on this machine; nothing is recorded to disk.",
    parts=(
        Part("vision", "Camera",
             "Let a chat see what is in front of the camera. People are counted, never identified. "
             "The camera stays off until you turn it on in the chat.",
             unsupported=_no_vision),
        Part("hearing", "Voice",
             "Talk to Brahma and hear it answer.",
             unsupported=_no_voice),
    ),
    default=True,
    docs="docs/capabilities.md#brahma-perception",
    host_plugins={"eyes": "vision"},
    page_scripts={"senses/eyes.js": "vision"},
    graph_facts=_graph_facts,
    doctor=_doctor,
)
