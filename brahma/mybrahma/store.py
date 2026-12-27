# SPDX-License-Identifier: AGPL-3.0-only
"""What an activated node keeps about its Mybrahma account, in BRAHMA_HOME/mybrahma/.

    certificate.jws   the node certificate (the mothership-signed JWS)
    state.json        account and key hashes, devices, heartbeat bookkeeping, pending mesh keys
    revocations.json  the last signed revocation list ({"jws": ...})
    directory.json    the last signed directory ({"jws": ...}), for the globe
    notice.json       why this device was unpaired, kept for the activation screen

The directory is 0700 and every file 0600 (privatefile.write_private): the state names the account's
devices and may hold a mesh key waiting to be applied. Unpairing deletes everything but the notice.
"""
from __future__ import annotations

import json
import os
import threading

from .. import osplat
from ..privatefile import write_private

DIR = "mybrahma"
CERT, STATE, REVOCATIONS, DIRECTORY, NOTICE = ("certificate.jws", "state.json", "revocations.json",
                                               "directory.json", "notice.json")


class _StateLock:
    """This process's RLock and, while held at all, an exclusive lock on state.json.lock that the CLI and
    the node share: both read, change and write the state (heartbeat bookkeeping, the mesh key's time).
    `name`: another file's lock instead."""

    def __init__(self, dir_: str, name: str = STATE):
        self._dir, self._name, self._rl, self._depth, self._fd = dir_, name, threading.RLock(), 0, -1

    def __enter__(self):
        self._rl.acquire()
        if self._depth == 0:
            try:
                os.makedirs(self._dir, mode=0o700, exist_ok=True)
                fd = os.open(os.path.join(self._dir, self._name + ".lock"),
                             os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0), 0o600)
                try:
                    osplat.lock(fd)
                except BaseException:
                    os.close(fd)
                    raise
            except BaseException:
                self._rl.release()
                raise
            self._fd = fd
        self._depth += 1            # only the thread holding the RLock gets here
        return self

    def __exit__(self, *exc):
        self._depth -= 1
        if self._depth == 0:
            fd, self._fd = self._fd, -1
            osplat.unlock(fd)       # msvcrt locks are released before closing
            os.close(fd)
        self._rl.release()


_SHARED: dict[tuple[str, str], _StateLock] = {}
_SHARED_GUARD = threading.Lock()


def shared_lock(dir_: str, name: str) -> _StateLock:
    """One lock object per file in this process: a second object on the same lock file would wait on the
    first one's file lock, even in the same thread."""
    key = (os.path.realpath(dir_), name)
    with _SHARED_GUARD:
        return _SHARED.setdefault(key, _StateLock(dir_, name))


class Store:
    def __init__(self, home: str | None = None):
        self.home = home or osplat.home()
        self.dir = os.path.join(self.home, DIR)
        self.lock = _StateLock(self.dir)

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def _write(self, name: str, data: str) -> None:
        write_private(self.path(name), data, dir_mode=0o700)

    def _read(self, name: str) -> str | None:
        try:
            with open(self.path(name), encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None

    def _json(self, name: str) -> dict:
        raw = self._read(name)
        try:
            d = json.loads(raw) if raw else {}
        except ValueError:
            d = {}
        return d if isinstance(d, dict) else {}

    # certificate
    def certificate(self) -> str | None:
        c = (self._read(CERT) or "").strip()
        return c or None

    def save_certificate(self, jws: str) -> None:
        self._write(CERT, jws.strip() + "\n")

    # state
    def state(self) -> dict:
        return self._json(STATE)            # written by an atomic replace: a read needs no lock

    def save_state(self, d: dict) -> None:
        with self.lock:
            self._write(STATE, json.dumps(d, indent=1, sort_keys=True))

    def update(self, **kw) -> dict:
        with self.lock:
            d = self.state()
            d.update(kw)
            self.save_state(d)
            return d

    def activated(self) -> bool:
        """Activation is one-time: a node stays activated (no activation screen) while it has an account,
        even with a lapsed certificate. Only an unpair or evict notice undoes it."""
        return bool(self.state().get("account")) and self.certificate() is not None

    # signed lists
    def signed(self, name: str) -> dict:
        return self._json(name)

    def save_signed(self, name: str, d: dict) -> None:
        self._write(name, json.dumps(d))

    # unpair
    def notice(self) -> dict:
        return self._json(NOTICE)

    def clear(self, notice: dict | None = None, names: tuple = (CERT, STATE, REVOCATIONS, DIRECTORY, NOTICE)) -> None:
        """Delete the certificate and pairing state (spec: an unpaired device returns to activation)."""
        with self.lock:
            for name in names:
                try:
                    os.remove(self.path(name))
                except OSError:
                    pass
            if notice:
                self._write(NOTICE, json.dumps(notice))
