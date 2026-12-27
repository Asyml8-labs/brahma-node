# SPDX-License-Identifier: AGPL-3.0-only
"""Paired devices: $BRAHMA_HOME/devices.json (docs/attach-protocol.md, "Pairing").

    {"secret": "<64 hex chars>", "devices": {"d-0123456789ab": {"name": ..., "created": ..., "revoked": ...}}}

The file holds no device keys. A device key is derived when needed:
`wire.device_key(S, device_id)`, where S is the node's mesh key when it has one and otherwise the
`secret` above (its hex text is the HKDF input). The secret is made on first use. The file is
written atomically with mode 0600, under a lock, so `brahma device pair` and a running node never
see half a file.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import time

from .. import osplat
from . import wire

FILE = "devices.json"
DEVICE_ID = re.compile(r"^d-[0-9a-f]{12}$")
MAX_NAME = 64


def valid_id(device_id: str) -> bool:
    return isinstance(device_id, str) and bool(DEVICE_ID.match(device_id))


class DeviceRegistry:
    """Pair, list, revoke and look up the devices allowed to attach to this node."""

    def __init__(self, home: str, mesh_key: str | None = None):
        self.home = os.path.expanduser(home)
        self.path = os.path.join(self.home, FILE)
        self.mesh_key = mesh_key or None
        self._data: dict | None = None
        self._seen: bytes | None = None  # the file's bytes as last read or written

    # -- file -----------------------------------------------------------------------------------
    @contextlib.contextmanager
    def _locked(self):
        os.makedirs(self.home, mode=0o700, exist_ok=True)
        fd = os.open(self.path + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            osplat.lock(fd)
            yield
        finally:
            osplat.unlock(fd)
            os.close(fd)

    def _read(self) -> dict:
        try:
            with open(self.path) as f:
                d = json.load(f)
        except FileNotFoundError:
            d = {}
        if not isinstance(d, dict):
            raise ValueError(f"{self.path} is not a devices file")
        devices = d.get("devices") if isinstance(d.get("devices"), dict) else {}
        return {"secret": d.get("secret"), "devices": {k: v for k, v in devices.items()
                                                        if valid_id(k) and isinstance(v, dict)}}

    def _write(self, d: dict) -> None:
        from ..privatefile import write_private
        write_private(self.path, json.dumps(d, indent=1, sort_keys=True), fsync=True)

    def _update(self, fn):
        """Read, change and write the file under the lock; -> fn's result."""
        with self._locked():
            d = self._read()
            out = fn(d)
            if not d.get("secret"):
                d["secret"] = secrets.token_hex(32)
            self._write(d)
            self._data, self._seen = d, self._on_disk()
            return out

    def _on_disk(self) -> bytes | None:
        """The file's bytes. Compared, not the mtime: two writes within the filesystem's timestamp
        granularity (a second on some, a clock tick on others) share an mtime."""
        try:
            with open(self.path, "rb") as f:
                return f.read()
        except FileNotFoundError:
            return None

    def load(self) -> dict:
        """The current contents (cached until the file changes). Creates the secret on first use."""
        if self._data is None or self._on_disk() != self._seen:
            with self._locked():
                d = self._read()
                if not d.get("secret"):
                    d["secret"] = secrets.token_hex(32)
                    self._write(d)
                self._data, self._seen = d, self._on_disk()
        return self._data

    def changed(self) -> bool:
        """True when the file changed since it was last read (the hub polls this)."""
        return self._on_disk() != self._seen

    # -- devices --------------------------------------------------------------------------------
    def _root(self, d: dict) -> str:
        return self.mesh_key if self.mesh_key else d["secret"]

    def key_for(self, device_id: str) -> bytes:
        return wire.device_key(self._root(self.load()), device_id)

    def pair(self, name: str = "") -> tuple[str, bytes]:
        """A new device id and its key. -> (device_id, key)."""
        name = " ".join(str(name or "").split())[:MAX_NAME]

        def add(d):
            while True:
                did = "d-" + secrets.token_hex(6)
                if did not in d["devices"]:
                    break
            d["devices"][did] = {"name": name, "created": int(time.time()), "revoked": None}
            return did
        did = self._update(add)
        return did, self.key_for(did)

    def revoke(self, device_id: str) -> bool:
        """Stop a device from attaching. -> False when there is no such (unrevoked) device."""
        def rev(d):
            e = d["devices"].get(device_id)
            if not e or e.get("revoked"):
                return False
            e["revoked"] = int(time.time())
            return True
        return self._update(rev) if valid_id(device_id) else False

    def list(self) -> list[dict]:
        return [{"id": k, "name": v.get("name", ""), "created": v.get("created"), "revoked": v.get("revoked")}
                for k, v in sorted(self.load()["devices"].items(), key=lambda kv: kv[1].get("created") or 0)]

    def lookup(self, device_id: str) -> tuple[bytes, dict] | None:
        """(key, entry) of a paired device that is not revoked, else None."""
        if not valid_id(device_id):
            return None
        d = self.load()
        e = d["devices"].get(device_id)
        if not e or e.get("revoked"):
            return None
        return wire.device_key(self._root(d), device_id), e

    def allowed(self, device_id: str) -> bool:
        e = self.load()["devices"].get(device_id)
        return bool(e) and not e.get("revoked")
