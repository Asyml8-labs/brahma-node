# SPDX-License-Identifier: AGPL-3.0-only
"""Play the Brahma startup sound when a node comes up.

Call play_startup_sound() once the node is up: right after brahma/dashboard.py
prints the chat address ("chat: http://127.0.0.1:<port>/chat").

It never blocks startup and never raises. It stays silent when:
  - BRAHMA_STARTUP_SOUND=0 (or "off"/"false"/"no") is set,
  - the node runs as the desktop app's sidecar (BRAHMA_SIDECAR=1); the app plays
    its own, longer version,
  - stdout is not a terminal (service, login item, CI, docker),
  - no audio player is available on this machine.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

SOUND = Path(__file__).resolve().parent / "assets" / "brahma_startup.wav"
_OFF = {"0", "off", "false", "no"}
_played = False


def startup_sound_enabled() -> bool:
    if os.environ.get("BRAHMA_STARTUP_SOUND", "").strip().lower() in _OFF:
        return False
    if os.environ.get("BRAHMA_SIDECAR") == "1":
        return False
    try:
        return sys.stdout.isatty()
    except Exception:
        return False


def _player_command(path: Path) -> list[str] | None:
    if sys.platform == "darwin":
        return ["afplay", str(path)] if shutil.which("afplay") else None
    for cmd in (["pw-play", str(path)], ["paplay", str(path)], ["aplay", "-q", str(path)]):
        if shutil.which(cmd[0]):
            return cmd
    return None


def _done() -> bool:
    """Played: not again in this process, nor in one that replaces it (brahma run re-executes
    itself on a model switch, models_api.reexec), which inherits the environment."""
    global _played
    _played = True
    os.environ["BRAHMA_STARTUP_SOUND"] = "0"
    return True


def play_startup_sound(path: Path = SOUND) -> bool:
    """Start playback in the background. Returns True if playback was started.
    Plays at most once per process, so a reconnect or restart of the server
    inside the same process stays silent."""
    if _played:
        return False
    try:
        if not startup_sound_enabled() or not path.is_file():
            return False
        if sys.platform == "win32":
            import winsound
            winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC)
            return _done()
        cmd = _player_command(path)
        if cmd is None:
            return False
        subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
        return _done()
    except Exception:
        return False
