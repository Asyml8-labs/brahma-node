# SPDX-License-Identifier: AGPL-3.0-only
"""How the CLI, the updater and the generation service talk to the senses host, and how it is started.

The client is Rust (native/dataplane/src/senses/client.rs). The node's front has its own, which
serves the chat page and the LAN mesh (web.rs and speech.rs beside it); the node tells it how to
start the host with `launch` (expertd.py push_senses)."""
from __future__ import annotations

import importlib.util
import json
import os

from .. import controlclient, edition
from .._native import SensesClient as _Client
from .._native import SensesError
from ..privatefile import brahma_home
from . import models

__all__ = ["SensesClient", "SensesError", "launch"]


def launch() -> dict:
    """How the host is started: Brahma's program, its arguments, and where the libraries it loads are
    (they come in Python packages, which are beside this interpreter and not always beside the binary)."""
    env = {}
    for var, package, sub in (("BRAHMA_ONNXRUNTIME", "onnxruntime", "capi"), ("BRAHMA_ESPEAK", "espeakng_loader", "")):
        spec = importlib.util.find_spec(package)
        if not os.environ.get(var) and spec and spec.origin:
            env[var] = os.path.join(os.path.dirname(spec.origin), sub).rstrip(os.sep)
    if ears := models.ears_binary():
        env["BRAHMA_EARS_BIN"] = ears
    args: list[str] = []
    if why := edition.excluded("kokoro"):
        args += ["--without-kokoro", why]
    return {"home": os.path.abspath(brahma_home()), "exe": controlclient.find_binary(), "args": args, "env": env}


class SensesClient:
    """One request per connection, so it is safe to share between threads. `autostart`: start a host that
    is not running and wait for it, at most 15 s."""

    def __init__(self, timeout: float = 60.0, autostart: bool = True):
        self.timeout = timeout
        self._c = _Client(json.dumps(launch()), autostart)

    def running(self) -> bool:
        return self._c.running()

    def call(self, op: str, args: dict | None = None, timeout: float | None = None):
        return json.loads(self._c.call(op, json.dumps(args or {}), timeout or self.timeout))

    def events(self):
        """The host's events ({"event": ...}, "tick" for each quiet second) until it is gone."""
        return map(json.loads, self._c.events())

    def plugin(self, name: str, op: str, args: dict | None = None, timeout: float | None = None):
        return self.call("plugin", {"name": name, "op": op, "args": args or {}}, timeout)
