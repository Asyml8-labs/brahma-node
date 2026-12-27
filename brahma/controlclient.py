# SPDX-License-Identifier: AGPL-3.0-only
"""A client of brahma-expertd's control channel (native/dataplane/src/control.rs).

The channel is loopback TCP, JSON lines. Each connection must first prove the start's secret:
the binary sends `{"challenge": <hex>}`, the client answers
`{"auth": HMAC-SHA256(secret, CLIENT_LABEL || challenge)}`, and only then is a request read.

Two ways to the secret:
- the node spawns the binary and writes a fresh secret to its stdin (expertd.ExpertServer);
- a binary started with `--control-file HOME` makes its own secret and publishes
  `{"addr", "pid", "secret"}` in HOME/run/control.json, mode 0600 (controlfile.rs). Any program
  of the same user (the CLI, a sidecar) reaches it with `published(home)`.

This module imports nothing heavy (no torch, no grpc), so the CLI and sidecars can use it.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import shutil
import ssl
import subprocess
import sys

from .privatefile import brahma_home

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = "brahma-expertd.exe" if sys.platform == "win32" else "brahma-expertd"
FAST = "brahma-expertd-fast.exe" if sys.platform == "win32" else "brahma-expertd-fast"

CONTROL_ADDR = "127.0.0.1:0"      # loopback, any port: the binary reports the one it bound
CLIENT_LABEL = b"brahma-expertd control v1 client"   # control.rs
BRIDGE_LABEL = b"brahma-expertd bridge v1"           # bridge.rs
SECRET_BYTES = 32
CONTROL_FILE = "control.json"     # under BRAHMA_HOME/run (controlfile.rs)


def _fast_cpu() -> bool:
    try:
        from . import _native
    except ImportError:
        return False
    return _native.fast_ggml()


def find_binary() -> str | None:
    """BRAHMA_EXPERTD, then the interpreter's own bin directory (bin, or Scripts on Windows: where
    install.sh, install.ps1 and the desktop runtime put it), then the workspace build
    (native/target/release), then PATH. The Mac app starts Python through a link in its data folder
    (desktop/src-tauri/src/pyhost.rs), so sys.executable is not in the runtime there: sys.prefix is.
    The desktop app has a second build beside the first, for processors with newer instructions, which
    are killed by it elsewhere (BRAHMA_GGML_CPU, native/ggml-sys/build.rs): it is used where it runs."""
    env = os.environ.get("BRAHMA_EXPERTD")
    if env:
        return env if os.path.isfile(env) and os.access(env, os.X_OK) else None
    for d in (os.path.dirname(sys.executable), os.path.join(sys.prefix, "bin")):
        here, fast = os.path.join(d, EXE), os.path.join(d, FAST)
        if os.path.isfile(here) and os.access(here, os.X_OK):
            return fast if os.path.isfile(fast) and os.access(fast, os.X_OK) and _fast_cpu() else here
    for sub in ("release", "debug"):
        p = os.path.join(REPO, "native", "target", sub, EXE)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return shutil.which("brahma-expertd")


def child_env() -> dict[str, str]:
    """The environment brahma-expertd runs with. Its own fetches (the team listener's sign-in, a
    plugin's download) trust SSL_CERT_FILE, else a system bundle at a known place
    (native/dataplane/src/auth/net.rs). Give it the bundle this Python trusts, so a machine whose
    CA file is elsewhere (a python.org macOS build) trusts the same roots."""
    env = dict(os.environ)
    if not env.get("SSL_CERT_FILE"):
        ca = ssl.get_default_verify_paths().cafile
        if ca and os.path.isfile(ca):
            env["SSL_CERT_FILE"] = ca
    return env


def run_command(args: list[str]) -> int:
    """One of brahma-expertd's own commands (`plugins`, `connectors`, `bot`, `code`, `mcp`, `review`), with this terminal. -> its exit status."""
    binary = find_binary()
    if binary is None:
        sys.exit(f"brahma {args[0]} needs brahma-expertd (reinstall Brahma, or set BRAHMA_EXPERTD)")
    sys.stdout.flush()
    try:
        return subprocess.run([binary, *args], env={**child_env(), "BRAHMA_HOME": brahma_home()}).returncode
    except KeyboardInterrupt:                         # Ctrl+C reached the command too
        return 130


def bridge_token(secret: bytes) -> str:
    """What every call the binary bridges to Python carries: HMAC-SHA256(secret, BRIDGE_LABEL), hex."""
    return hmac.new(secret, BRIDGE_LABEL, hashlib.sha256).hexdigest()


def answer(secret: bytes, challenge: bytes) -> str:
    """What a client sends for the binary's `challenge`: HMAC-SHA256(secret, CLIENT_LABEL || challenge)."""
    return hmac.new(secret, CLIENT_LABEL + challenge, hashlib.sha256).hexdigest()


async def open_control(addr: str, secret: bytes, timeout: float = 5.0):
    """A connection to the binary's control port that has proved `secret`. -> (reader, writer)."""
    host, port = addr.rsplit(":", 1)
    r, w = await asyncio.wait_for(asyncio.open_connection(host.strip("[]"), int(port), limit=1 << 24), timeout)
    try:
        hello = json.loads(await asyncio.wait_for(r.readline(), timeout) or b"{}")
        challenge = bytes.fromhex(hello["challenge"])
        w.write(json.dumps({"auth": answer(secret, challenge)}).encode() + b"\n")
        await w.drain()
        verdict = json.loads(await asyncio.wait_for(r.readline(), timeout) or b"{}")
        if verdict.get("ok") is not True:
            raise ConnectionError("brahma-expertd refused the control secret")
    except BaseException:
        w.close()
        raise
    return r, w


class Control:
    """JSON lines over the binary's control port. One request at a time per connection, and as many
    connections as requests in flight: a coordinator's move (coordinator.rs) can take minutes, and
    the node's syncs and status reads must not queue behind it."""

    def __init__(self, addr: str, secret: bytes):
        self.addr, self._secret = addr, secret
        self._idle: list = []                        # (reader, writer) with no request in flight

    async def request(self, msg: dict, timeout: float = 30.0) -> dict:
        rw = self._idle.pop() if self._idle else await open_control(self.addr, self._secret)
        r, w = rw
        try:
            w.write(json.dumps(msg).encode() + b"\n")
            await w.drain()
            line = await asyncio.wait_for(r.readline(), timeout)
        except BaseException:
            w.close()
            raise
        if not line:
            w.close()
            raise ConnectionError("expertd closed the control channel")
        self._idle.append(rw)
        return json.loads(line)

    def close(self) -> None:
        for _, w in self._idle:
            w.close()
        self._idle = []


def control_path(home: str) -> str:
    return os.path.join(home, "run", CONTROL_FILE)


def private_home(home: str) -> bool:
    """Whether a control file under `home` can be this user's alone. Windows has no mode bits to
    check, so there only a home inside the user's own profile (USERPROFILE or LOCALAPPDATA, which
    Windows keeps private to that user) counts, as in controlfile.rs. On Unix read_published
    checks the file's owner and mode instead."""
    if sys.platform != "win32":
        return True
    real = os.path.normcase(os.path.realpath(home))
    for var in ("USERPROFILE", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            base = os.path.normcase(os.path.realpath(base))
            if real == base or real.startswith(base.rstrip("\\") + "\\"):
                return True
    return False


def read_published(home: str) -> dict | None:
    """The record a `--control-file` binary wrote {addr, pid, secret}, or None: no binary
    published one here, or the file is not this user's own and private (another user could have
    planted it to collect this user's requests)."""
    if not private_home(home):
        return None
    p = control_path(home)
    try:
        if sys.platform != "win32":
            st = os.stat(p)
            if st.st_uid != os.getuid() or st.st_mode & 0o077:
                return None
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        bytes.fromhex(d["secret"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return d if isinstance(d.get("addr"), str) else None


def published(home: str) -> Control | None:
    """A Control for the binary that published its channel under `home`, or None."""
    d = read_published(home)
    return Control(d["addr"], bytes.fromhex(d["secret"])) if d else None
