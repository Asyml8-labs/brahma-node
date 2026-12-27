# SPDX-License-Identifier: AGPL-3.0-only
"""`brahma senses eyes doctor | look | watch` (docs/vision.md).

    doctor [--camera]                    model files, load every model and time it (and the camera)
    look [--find WORDS | --read-text]    one scene report, one search, or the text in view
         [--image FILE] [--parts objects people hands text depth] [--repeat N] [--json] [--save-jpeg FILE]
    watch [--seconds N] [--fps N] [--text]   the watcher's change events as JSON lines

`brahma-expertd eyes` does the work (native/dataplane/src/senses/eyes.rs), in a process of its own that
opens the camera only for the command you typed. In chat, the senses host has the camera instead.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .. import controlclient
from . import client
from . import eyes_models as em


def _files() -> bool:
    """Says which model files are here. False when a look can't work without a missing one."""
    print(f"vision-perception files ({em.vp_dir()}):")
    status = em.file_status()
    for k, v in status.items():
        print(f"  {k:<10} {'ok       ' if v['installed'] else 'not added' if k in em.EXTRA else 'MISSING  '} {em.CARDS[k]['name']} ({em.CARDS[k]['license']})"
              f"{'  ' + v['path'] if v['path'] else ''}")
    ok = not em.camera_missing()
    if not all(v["installed"] for v in status.values()):
        print(f"  -> brahma models add {'vision-perception' if ok else 'camera'}")
    print("senses host:", "running" if client.SensesClient(autostart=False).running() else
          "not running (it starts when a chat page turns the camera or voice on)", flush=True)
    return ok


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in ("doctor", "look", "watch"):
        print(__doc__, file=sys.stderr if argv else sys.stdout)
        return 2
    exe = controlclient.find_binary()
    if exe is None:
        print("Brahma's program (brahma-expertd) is not on this computer: run the installer again", file=sys.stderr)
        return 1
    ok = _files() if argv[0] == "doctor" else True
    try:
        rc = subprocess.call([exe, "eyes", *argv], env={**os.environ, **client.launch()["env"]})
    except KeyboardInterrupt:                    # Ctrl-C ends `watch`; the program got it too
        return 0
    return rc or int(not ok)
