# SPDX-License-Identifier: AGPL-3.0-only
"""The egg that greets people in a terminal (brahma/banner.py): who sees it, and that it matches the README's."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from brahma import banner

ROOT = Path(__file__).resolve().parent.parent
CLI = "from brahma.cli import main; main()"
ESCAPE = re.compile(r"\x1b\[[?\d;]*[A-Za-z]")


def _env(tmp_path, **extra):
    env = {k: v for k, v in os.environ.items() if k not in ("NO_COLOR", "BRAHMA_ANIMATION", "COLUMNS", "LINES")}
    return {**env, "TERM": "xterm-256color", "BRAHMA_HOME": str(tmp_path / "home"), "PYTHONPATH": str(ROOT), **extra}


def _in_terminal(tmp_path, *args, columns=80, lines=40, **extra):
    """`brahma *args` in a pseudo-terminal of that size. -> (exit status, everything it wrote)."""
    pty, fcntl, termios = (pytest.importorskip(m) for m in ("pty", "fcntl", "termios"))   # not on Windows
    import struct
    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", lines, columns, 0, 0))
    p = subprocess.Popen([sys.executable, "-c", CLI, *args], env=_env(tmp_path, **extra), stdin=theirs,
                         stdout=theirs, stderr=theirs, close_fds=True)
    os.close(theirs)
    wrote = b""
    while True:
        try:
            chunk = os.read(ours, 65536)
        except OSError:                           # Linux says EIO when the other end closes
            break
        if not chunk:
            break
        wrote += chunk
    os.close(ours)
    return p.wait(timeout=60), wrote.decode().replace("\r\n", "\n")


def test_every_frame_is_plain_ascii_in_one_outline():
    assert len(banner.FRAMES) == 6 and len({tuple(f) for f in banner.FRAMES}) == 6
    for frame in banner.FRAMES:
        assert len(frame) == banner.HEIGHT and "".join(frame).isascii()
        assert [len(line) for line in frame] == [len(line) for line in banner.FRAMES[0]]
    assert banner.WIDTH <= 36                     # fits a phone's width on GitHub


def test_the_readme_opens_with_the_same_egg():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("```text\n" + "\n".join(banner.FRAMES[0]) + "\n```\n\n# Brahma\n")


def test_brahma_alone_turns_the_egg_and_says_where_to_start(tmp_path):
    status, wrote = _in_terminal(tmp_path)
    assert status == 0
    assert wrote.count(f"\x1b[{banner.HEIGHT}A") == 4 * len(banner.FRAMES)
    assert wrote.index("\x1b[?25l") < wrote.index("\x1b[?25h"), "the cursor comes back"
    text = ESCAPE.sub("", wrote)
    assert all("\n".join(f) in text for f in banner.FRAMES)
    assert banner.CAPTION in text and "brahma open" in text and "brahma --help" in text


@pytest.mark.parametrize("extra", [{"BRAHMA_ANIMATION": "0"}, {"BRAHMA_ANIMATION": "off"}, {"TERM": "dumb"}])
def test_it_keeps_still(tmp_path, extra):
    status, wrote = _in_terminal(tmp_path, **extra)
    assert status == 0 and "\x1b[?25l" not in wrote and f"\x1b[{banner.HEIGHT}A" not in wrote
    assert ESCAPE.sub("", wrote).count("\n".join(banner.FRAMES[0])) == 1


def test_the_egg_is_gold_and_the_center_of_its_flower_green(tmp_path):
    _, wrote = _in_terminal(tmp_path, BRAHMA_ANIMATION="0")
    assert re.findall(r"\x1b\[38;5;71m([^\x1b]*)", wrote) == ["q@@p", "@@@P"]
    assert wrote.count("\x1b[38;5;136m") == banner.HEIGHT + 2       # each line, and again after the green


def test_no_color(tmp_path):
    _, wrote = _in_terminal(tmp_path, NO_COLOR="1", BRAHMA_ANIMATION="0")
    assert "\x1b" not in wrote and "\n".join(banner.FRAMES[0]) in wrote


@pytest.mark.parametrize("size", [{"columns": 40}, {"lines": 20}])
def test_a_small_window_gets_the_commands_without_the_egg(tmp_path, size):
    status, wrote = _in_terminal(tmp_path, **size)
    assert status == 0 and "brahma open" in wrote and "OOOO" not in wrote


def test_brahma_alone_in_a_pipe_is_still_an_error(tmp_path):
    r = subprocess.run([sys.executable, "-c", CLI], env=_env(tmp_path), capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and r.stdout == "" and "required: cmd" in r.stderr


@pytest.mark.parametrize("args, egg", [
    (["bot", "find a train"], True), (["code", "run", "spec"], True),
    (["code", "status"], False), (["mcp", "serve"], False)])
def test_which_commands_open_with_the_egg(monkeypatch, args, egg):
    from brahma import cli, controlclient, usage
    drawn, ran = [], []
    monkeypatch.setattr(banner, "show", lambda turns=1: drawn.append(turns))
    monkeypatch.setattr(controlclient, "run_command", lambda a: ran.append(a) or 0)
    monkeypatch.setattr(usage, "bump", lambda *a: None)
    with pytest.raises(SystemExit) as end:
        cli.main(args)
    assert end.value.code == 0 and ran[0][0] == args[0] and drawn == ([1] if egg else [])


def test_brahma_codes_interface_has_the_same_egg():
    egg = (ROOT / "native/dataplane/src/code/tui/egg.rs").read_text(encoding="utf-8")
    rows = re.findall(r'^        r#"(.*)"#,$', egg, re.M)
    assert rows == [line for frame in banner.FRAMES for line in frame]
    assert banner.CAPTION in egg
