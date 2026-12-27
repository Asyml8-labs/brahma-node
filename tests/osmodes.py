# SPDX-License-Identifier: AGPL-3.0-only
"""POSIX permission bits in tests, which Windows does not have.

On Windows a file's mode only says read-only or not; privacy comes from the folder's access list
(the data directory under %LOCALAPPDATA% is the user's own). There `has_mode` checks only that
the path exists, and the 0600/0700 claims are left to the POSIX runs.
"""
import os
import stat
import sys

POSIX_MODES = sys.platform != "win32"


def has_mode(path, want: int) -> bool:
    """The path's permission bits are `want` (POSIX); the path exists (Windows)."""
    if not POSIX_MODES:
        return os.path.exists(path)
    return stat.S_IMODE(os.stat(path).st_mode) == want

def listdir(path) -> list[str]:
    """os.listdir, less the `.private` folder that brahma.privatefile stages secret files in on
    Windows; that folder must hold no temporary left behind."""
    names = os.listdir(path)
    if ".private" in names:
        assert os.listdir(os.path.join(path, ".private")) == []
        names.remove(".private")
    return names

# A short temporary directory for tests that make Unix sockets (paths are limited to ~104 bytes):
# /tmp on macOS and Linux. Windows has no /tmp (and no Unix sockets): the default temp dir there.
SHORT_TMP = "/tmp" if POSIX_MODES else None


def symlink(target, link) -> None:
    """os.symlink, or skip the test where this account may not make links: Windows without
    Developer Mode or admin rights refuses them (WinError 1314)."""
    try:
        os.symlink(target, link, target_is_directory=os.path.isdir(target))   # the flag matters on Windows only
    except OSError as e:
        if getattr(e, "winerror", None) == 1314:
            import pytest
            pytest.skip("creating symlinks on Windows needs Developer Mode or admin rights")
        raise
