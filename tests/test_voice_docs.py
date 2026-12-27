# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for voice.md documentation content."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VOICE_MD = ROOT / "docs" / "voice.md"


def test_browser_mic_fallback_is_documented():
    """Verify docs/voice.md explains browser mic fallback behavior."""
    content = VOICE_MD.read_text()

    # (1) insecure context shows 'Voice needs a secure page' with https and localhost URLs
    assert "Voice needs a secure page" in content
    assert "https" in content
    assert "localhost" in content

    # (2) missing API shows 'This browser can't use the microphone here'
    assert "This browser can't use the microphone here" in content

    # (3) permission denied shows the browser settings message
    assert "browser settings" in content.lower() or "browser's site settings" in content.lower()

    # (4) the orb stays visible but voice is unavailable
    assert "orb" in content.lower()
    assert "non-functional" in content.lower() or "voice is unavailable" in content.lower()

    # (5) the heading changes to emphasize typing
    assert "Type below to chat with Brahma" in content

    # (6) the composer auto-focuses for typing
    assert "auto-focuses" in content.lower() or "focuses the composer" in content.lower()
