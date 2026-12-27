# SPDX-License-Identifier: AGPL-3.0-only
"""The node's startup sound (brahma/startup_sound.py, assets/sounds/README.md): once per process,
only from a terminal, never as a service, a sidecar or with BRAHMA_STARTUP_SOUND=0."""
import pytest

from brahma import startup_sound as ss


@pytest.fixture
def started(monkeypatch):
    calls = []
    monkeypatch.setattr(ss, "_played", False)
    monkeypatch.setattr(ss.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("BRAHMA_STARTUP_SOUND", "")              # restored after each test
    monkeypatch.delenv("BRAHMA_SIDECAR", raising=False)
    monkeypatch.setattr(ss, "_player_command", lambda p: ["player", str(p)])
    monkeypatch.setattr(ss.subprocess, "Popen", lambda cmd, **k: calls.append(cmd))
    monkeypatch.setattr(ss.sys, "platform", "darwin")
    return calls


def test_plays_once_from_a_terminal(started):
    assert ss.SOUND.is_file()                                   # shipped with the package
    assert ss.play_startup_sound() and not ss.play_startup_sound()
    assert started == [["player", str(ss.SOUND)]]


@pytest.mark.parametrize("env", [("BRAHMA_STARTUP_SOUND", "0"), ("BRAHMA_STARTUP_SOUND", "off"), ("BRAHMA_SIDECAR", "1")])
def test_silent_when_turned_off_or_a_sidecar(started, monkeypatch, env):
    monkeypatch.setenv(*env)
    assert not ss.play_startup_sound() and started == []


def test_silent_without_a_terminal_or_a_player(started, monkeypatch):
    monkeypatch.setattr(ss.sys.stdout, "isatty", lambda: False, raising=False)
    assert not ss.play_startup_sound()
    monkeypatch.setattr(ss.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(ss, "_player_command", lambda p: None)
    assert not ss.play_startup_sound() and started == []


def test_a_failing_player_never_raises(started, monkeypatch):
    def boom(*a, **k):
        raise OSError("no audio device")
    monkeypatch.setattr(ss.subprocess, "Popen", boom)
    assert ss.play_startup_sound() is False


def test_a_restarted_node_stays_silent(started, monkeypatch):
    """brahma run re-executes itself on a model switch: the new process keeps the environment."""
    assert ss.play_startup_sound()
    monkeypatch.setattr(ss, "_played", False)                  # a fresh process image
    assert ss.os.environ["BRAHMA_STARTUP_SOUND"] == "0" and not ss.play_startup_sound()
