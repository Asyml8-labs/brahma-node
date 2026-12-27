# SPDX-License-Identifier: AGPL-3.0-only
"""Writing files that hold secrets (the mesh key, the node's private key, sign-in sessions, tokens).

    write_private(path, data)

The file is written to a temporary name created with O_CREAT | O_EXCL and mode 0600, then renamed
over `path`. So the secret is never in a file that others can read, not even for a moment (an
open() followed by chmod() leaves a window at the umask's mode), and a file or symlink already at
the temporary name is refused instead of being written through.

Windows ignores the mode and checks access only at open, so a temporary file created next to `path`
in a folder others can read could be opened by them before its ACL is set, and that handle would
read the secret later. There (outside %LOCALAPPDATA%) the temporary file is created in `.private\\`
beside `path`, a folder made private once whose ACL new files inherit, then renamed into place
(same volume, so the rename is atomic).
"""
from __future__ import annotations

import os
import secrets
import threading

from .osplat import home, make_private, needs_acl, replace


# Held by each read-modify-write of config.json in a running node (a LAN peer edit, a LAN join's key), so one
# never writes back a copy read before the other's write.
config_lock = threading.RLock()


def brahma_home() -> str:
    """Where this machine's Brahma files live: BRAHMA_HOME, else ~/.brahma (%LOCALAPPDATA%\\Brahma on Windows)."""
    return home()


def write_private(path: str, data: str | bytes, *, dir_mode: int | None = None, fsync: bool = False) -> None:
    """Atomically replace `path` with `data` as a 0600 file. `dir_mode` creates a missing parent
    directory with that mode (0o700 for directories that hold only secrets)."""
    d = os.path.dirname(path) or "."
    if dir_mode is not None:
        os.makedirs(d, mode=dir_mode, exist_ok=True)
    tmp = os.path.join(_staging(d) if needs_acl(d) else d, f".{os.path.basename(path)}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            make_private(tmp)                      # explicit, not inherited: a later change to d's ACL can't reach it
            f.write(data.encode() if isinstance(data, str) else data)
            if fsync:
                f.flush()
                os.fsync(f.fileno())
        replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _staging(d: str) -> str:
    """Windows: `d\\.private`, private before anything is created in it. Made under a temporary name and
    renamed into place once its ACL is set, so it never exists without that ACL."""
    stage = os.path.join(d, ".private")
    if os.path.isdir(stage):
        return stage
    new = f"{stage}.{os.getpid()}.{secrets.token_hex(4)}"
    os.mkdir(new)
    try:
        make_private(new, inherit=True)
        os.rename(new, stage)
    except OSError:
        os.rmdir(new)
        if not os.path.isdir(stage):            # not just another writer having got there first
            raise
    return stage
