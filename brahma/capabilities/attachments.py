# SPDX-License-Identifier: AGPL-3.0-only
"""Attachments: describing photos and transcribing recordings added to a chat (native/media,
docs/attachments.md). Each part needs one model, which Settings downloads when asked. With a part
off its model is left alone, and the chat gets the file's size and format only."""
from __future__ import annotations

from . import Capability, Part


def _doctor() -> dict:
    from ..attachment_models import installed
    from ..models_api import HELPERS
    return {part: "Ready" if installed(kind) else
            {"status": "Needs a one-time download",
             "add": {"key": kind, "label": f"Add it ({HELPERS[kind]['disk_gb']} GB)"}}
            for part, kind in (("photos", "vision"), ("recordings", "audio"))}


CAPABILITY = Capability(
    id="attachments",
    title="Photos and recordings",
    summary="Lets a chat use the pictures and sound files you attach. The models run on this "
            "machine, and the files never leave it.",
    parts=(
        Part("photos", "Photos", "Describe attached pictures and read the text in them."),
        Part("recordings", "Recordings", "Turn speech in attached audio and video into text."),
    ),
    default=True,
    docs="docs/attachments.md",
    doctor=_doctor,
)
