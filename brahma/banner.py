# SPDX-License-Identifier: AGPL-3.0-only
"""The golden egg that greets people in a terminal: Brahma's mark, its six blades turning.

Shown by `brahma` on its own, `brahma code run` and `brahma bot`. The README opens with the same egg.

It is drawn only when stdout is a terminal with room for it, so pipes, scripts and services never
see it. It keeps still when BRAHMA_ANIMATION=0 (or "off"/"false"/"no") is set, or when the terminal
can't move its cursor. NO_COLOR (https://no-color.org) turns the color off.
"""
from __future__ import annotations

import os
import shutil
import sys
import time

from . import osplat

CAPTION = "AI that runs on the devices you already have."
FRAME_S = 0.09
_OFF = {"0", "off", "false", "no"}
_GOLD, _GREEN, _PLAIN = "\x1b[38;5;136m", "\x1b[38;5;71m", "\x1b[0m"   # readable on dark and on light
_HUB_ROWS, _HUB = range(7, 9), slice(13, 17)          # the green center of the flower

_TOP = r'''
         _oOOOOOOOOo_
      _OO"          "OO_
    _O"                "O_
   )O`                  `O(
'''
_BOTTOM = r'''
   "O(_                _)O"
      "OOo(________)oOO"
           `'""""'`
'''
# One sixth of a turn, 10 degrees apart: the blades then stand where they began.
_BLADES = (r'''
  )O      qp_      ___    O(
 )O       @@@@, _@@@@      O(
 O\       "@@@@d@@@@"      /O
_O   q@@@@@P q@@p q@@qp_    O_
`O   `"@@@@L @@@P q@@@@@@   O`
 O(      _@@@@pq@@@,       )O
 `O(     @@@@P J@@@@      )O`
''', r'''
  )O       q@p_           O(
 )O        @@@@p _q@@@L    O(
 O\  ______"@@@Pd@@@@P     /O
_O   "@@@@@P q@@p @(__      O_
`O     `"""p @@@P q@@@@@_   O`
 O(     q@@@@pqq@@/""P"""  )O
 `O(   q@@@P" d@@@@       )O`
''', r'''
  )O        _@@p          O(
 )O         @@@@p  ____,   O(
 O\  J@@@@@pJ@@@b@@@@@@`   /O
_O    `@@@@P q@@p @@P`      O_
`O      _q@p @@@P q@@@p_    O`
 O(    q@@@@@qqq@@@@@@@@,  )O
 `O(  "PP""` d@@@@        )O`
''', r'''
  )O          q@@         O(
 )O   _____  q@@@p         O(
 O\   `@@@@@p@@@@Lq@@@@@L  /O
_O      "@@P q@@p @@@@"     O_
`O     _q@@p @@@P q@p_      O`
 O(  _@@@@@@%@qqp@@@@@@_   )O
 `O(        d@@@@  """P"  )O`
''', r'''
  )O           _@@,       O(
 )O    J@@p__ q@@@p        O(
 O\     @@@@@b@@@@__qqp__  /O
_O       _@P q@@p @@@@@@"   O_
`O   _q@@@@p @@@P q@"`      O`
 O(  ""PPP""@@qpq@@@@p     )O
 `O(       q@@@P "P@@@L   )O`
''', r'''
  )O     __      _qp      O(
 )O     `@@@@_ q@@@@       O(
 O\      J@@@@P@@@@"       /O
_O    __qq@P q@@p @@@@@@p   O_
`O   @@@@@@p @@@P J@@PP"    O`
 O(     ``_@@@pq@@@@,      )O
 `O(      @@@@P "@@@@_    )O`
''')

FRAMES = [(_TOP + b[1:] + _BOTTOM[1:]).strip("\n").split("\n") for b in _BLADES]
WIDTH = max(len(line) for line in FRAMES[0])
HEIGHT = len(FRAMES[0])


def in_terminal() -> bool:
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):          # no stdout, or a closed one
        return False


def _escapes() -> bool:
    """This terminal understands ANSI escapes (the older Windows console has to be asked)."""
    if os.environ.get("TERM") == "dumb":
        return False
    if not osplat.WINDOWS:
        return True
    import ctypes
    k = ctypes.windll.kernel32
    out, mode = k.GetStdHandle(-11), ctypes.c_uint32()
    return bool(k.GetConsoleMode(out, ctypes.byref(mode)) and k.SetConsoleMode(out, mode.value | 4))


def _paint(frame: list[str], color: bool) -> str:
    if not color:
        return "\n".join(frame) + "\n"
    rows = []
    for r, line in enumerate(frame):
        if r in _HUB_ROWS:
            line = line[:_HUB.start] + _GREEN + line[_HUB] + _GOLD + line[_HUB.stop:]
        rows.append(_GOLD + line + _PLAIN)
    return "\n".join(rows) + "\n"


def show(turns: int = 1) -> bool:
    """Draw the egg, its blades moving on by `turns` sixths of a circle, and the caption under it.
    -> False, with nothing drawn, when stdout isn't a terminal or the egg doesn't fit in it."""
    size = shutil.get_terminal_size()
    if not in_terminal() or size.columns <= max(WIDTH, len(CAPTION)) or size.lines < HEIGHT + 8:
        return False
    escapes = _escapes()
    color = escapes and not os.environ.get("NO_COLOR")
    moves = escapes and os.environ.get("BRAHMA_ANIMATION", "").strip().lower() not in _OFF
    out = sys.stdout
    out.write("\n" + _paint(FRAMES[0], color))
    if moves:
        out.write("\x1b[?25l")                     # no cursor blinking over the egg
        try:
            for i in range(1, turns * len(FRAMES) + 1):
                out.flush()
                time.sleep(FRAME_S)
                frame = _paint(FRAMES[i % len(FRAMES)], color)
                out.write(f"\x1b[{HEIGHT}A" + frame.replace("\n", "\x1b[K\n"))
        finally:
            out.write("\x1b[?25h")
            out.flush()
    out.write(f"\n{CAPTION}\n\n")
    out.flush()
    return True
