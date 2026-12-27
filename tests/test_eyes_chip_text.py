# SPDX-License-Identifier: AGPL-3.0-only
"""Text test that pins the eyes chip's down and timeout labels and tooltips."""
from pathlib import Path


EYES_JS = (Path(__file__).resolve().parents[1] / "native/dataplane/src/pages/eyes.js").read_text(encoding="utf-8")


def test_eyes_chip_text_labels():
    """Pin the eyes chip's down and timeout labels and tooltips."""
    # EYES_JS contains the five strings from the JS chip code
    assert "E.mode==='nohost'?'Eyes unavailable'" in EYES_JS
    assert "E.mode==='error'?'Camera error'" in EYES_JS
    assert "'the node did not answer in time'" in EYES_JS
    assert "el.title=E.error" in EYES_JS
    assert "bPause.title=E.error" in EYES_JS

    # the front's heartbeat route has the host_down error message
    web = (Path(__file__).resolve().parents[1] / "native/dataplane/src/senses/web.rs").read_text(encoding="utf-8")
    assert "The senses host is unavailable: " in web and '"host_down"' in web

    # docs/vision.md contains the four documented labels
    vision_md_path = Path(__file__).resolve().parents[1] / "docs" / "vision.md"
    vision_md_text = vision_md_path.read_text(encoding="utf-8")
    assert "Eyes unavailable" in vision_md_text
    assert "The senses host is unavailable: ..." in vision_md_text
    assert "Camera error" in vision_md_text
    assert "the node did not answer in time" in vision_md_text
