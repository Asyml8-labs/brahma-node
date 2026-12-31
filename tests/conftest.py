# SPDX-License-Identifier: AGPL-3.0-only
"""Suite-wide guards. No test may reach a real device: a senses host that a test starts is told to use
camera 99, which no computer has."""
import os

# Before any test module runs `import grpc`: grpcio reads this at import (see brahma/__init__.py).
os.environ.setdefault("GRPC_ENABLE_FORK_SUPPORT", "false")
# Hardware measurements (brahma/hwprobe.py) stay in the test process: never ~/.brahma/hwprobe.json
os.environ.setdefault("BRAHMA_HWPROBE_CACHE", "")
# The CPU kernels, whose bits the suite checks exactly, even on a machine with a GPU; GPU tests
# (test_gpu.py, the Rust gpu_ tests) pick the GPU themselves
os.environ.setdefault("BRAHMA_GPU", "cpu")
os.environ["BRAHMA_EYES_CAMERA"] = "99"
os.environ["BRAHMA_NODE_API"] = ""      # no test asks Mybrahma's server for a public name and certificate
if os.name == "nt":                     # before torch: MKL reads it at load (brahma/__init__.py picks the branch)
    import brahma  # noqa: E402,F401

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def camera_packages(monkeypatch):
    """The suite covers the camera feature with stubs, so it counts as present without its packages."""
    from brahma.capabilities import perception
    monkeypatch.setattr(perception, "VISION_PACKAGES", ())


@pytest.fixture(autouse=True)
def own_settings(tmp_path_factory, monkeypatch):
    """Capability switches (docs/capabilities.md) come from a fresh settings file per test, never
    from ~/.brahma/settings.json: a capability turned off on the developer's machine must not
    change what the suite sees."""
    monkeypatch.setenv("BRAHMA_SETTINGS", str(tmp_path_factory.mktemp("settings") / "settings.json"))
    yield


@pytest.fixture(autouse=True)
def cli_home_stays_put():
    """Tests of the command line reload brahma.cli to give it a BRAHMA_HOME of their own. The next test
    must not read that home's config.json, so HOME and CONFIG go back to what they were."""
    from brahma import cli
    was = cli.HOME, cli.CONFIG
    yield
    cli.HOME, cli.CONFIG = was


@pytest.fixture(autouse=True)
def own_run_dir(tmp_path_factory, monkeypatch):
    """A dashboard a test starts writes its launch key (brahma/auth/local.py) under BRAHMA_HOME/run;
    without a BRAHMA_HOME of the test's own, that is a fresh directory, never ~/.brahma/run."""
    import os
    from brahma.auth import local
    spare = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setattr(local, "run_dir",
                        lambda home=None: os.path.join(home or os.environ.get("BRAHMA_HOME") or spare, "run"))
    from brahma import usage                  # feature-use counts (usage.log) too, never ~/.brahma
    monkeypatch.setattr(usage, "_home", lambda home=None: home or os.environ.get("BRAHMA_HOME") or spare)
    from brahma import phone                  # paired phones (phones.json) too
    monkeypatch.setattr(phone, "_home", lambda: os.environ.get("BRAHMA_HOME") or spare)
    yield
    phone.get().stop()


@pytest.fixture(autouse=True)
def no_production_mothership(monkeypatch):
    """No test reaches the live Mybrahma mothership, and none trusts its CA key: a test that wants one
    starts the mock (tests/mybrahma_mock.py) and passes its address and key in. test_mybrahma_node.py
    checks the built-in values themselves. brahma-expertd's agent (a test node's, or the CLI's) has
    the production address built in: the environment points it at a closed local port instead."""
    from brahma.mybrahma import api, cert
    monkeypatch.setattr(api, "DEFAULT_URL", "")
    monkeypatch.setattr(cert, "NODE_CA_KEYS", ())
    monkeypatch.setenv(api.ENV_URL, "http://127.0.0.1:9")
    yield


# -- no gRPC call may outlive its test's event loop ---------------------------------------------------
# grpc.aio delivers each completion to the event loop that started the call. On Windows its poller
# thread does that with loop.call_soon_threadsafe; for a loop that has closed that raises, the thread
# dies, and every later grpc.aio call in the process waits forever (the suite hung until the CI limit).
# A call still open when a test's asyncio.run ends is enough: the garbage collector cancels it later,
# into the closed loop. So a loop that closes with a call of its own still open fails its test by
# name, and a completion that reaches a closed loop anyway is dropped (and reported) instead of
# taking the poller down, on every platform.

import asyncio  # noqa: E402
import weakref  # noqa: E402
from asyncio import base_events  # noqa: E402

from grpc.aio import _call as _grpc_call  # noqa: E402
from grpc.aio import _server as _grpc_server  # noqa: E402

_current_test = ["(collection)"]
_loop_test: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_grpc_calls: "weakref.WeakSet" = weakref.WeakSet()
grpc_leaks: list[str] = []
_close = base_events.BaseEventLoop.close
_call_soon_threadsafe = base_events.BaseEventLoop.call_soon_threadsafe
_call_init = _grpc_call.Call.__init__


def _tracked_call_init(self, *args, **kw):
    _call_init(self, *args, **kw)
    _grpc_calls.add(self)


def _closing(self):
    if not self.is_closed():
        _loop_test[self] = _current_test[0]
        if any(c._loop is self and not c.done() for c in list(_grpc_calls)):
            grpc_leaks.append(f"{_current_test[0]} (a gRPC call still open when its event loop closed)")
    return _close(self)


def _guarded_call_soon_threadsafe(self, callback, *args, **kw):
    if self.is_closed() and getattr(callback, "__name__", "") == "_handle_callback_wrapper" \
            and getattr(callback, "__module__", "").startswith("grpc."):
        grpc_leaks.append(f"{_loop_test.get(self, 'an earlier test')} (a gRPC call completed after its event "
                          "loop closed)")
        return None
    return _call_soon_threadsafe(self, callback, *args, **kw)


# A server has completions of its own: the calls it was waiting to accept. Its stop() cancels them and
# returns without waiting for grpc's core to hand them back, which it does within a millisecond, so a
# test that ends right after stop() closed its loop first about one time in ten. No test can await
# them; the loop runs a moment longer after each stop instead.
_SERVER_DRAIN_S = 0.05
_server_stop = _grpc_server.Server.stop


async def _drained_stop(self, grace):
    await _server_stop(self, grace)
    await asyncio.sleep(_SERVER_DRAIN_S)


_grpc_server.Server.stop = _drained_stop
_grpc_call.Call.__init__ = _tracked_call_init
base_events.BaseEventLoop.close = _closing
base_events.BaseEventLoop.call_soon_threadsafe = _guarded_call_soon_threadsafe


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    _current_test[0] = item.nodeid


def _grpc_leak_report() -> str:
    found = sorted(set(grpc_leaks))
    grpc_leaks.clear()
    return ("cancel or finish every gRPC call, and await every task in one, before asyncio.run returns "
            "(tests/conftest.py): " + "; ".join(found))


@pytest.fixture(autouse=True)
def no_grpc_call_outlives_its_loop():
    yield
    if grpc_leaks:
        pytest.fail(_grpc_leak_report(), pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    if grpc_leaks:
        session.config.get_terminal_writer().line(_grpc_leak_report(), red=True)
        session.exitstatus = 1


# -- torch thread state guard -----------------------------------------------------------------------

import torch as _torch  # noqa: E402
import brahma.qkern as _qkern  # noqa: E402

thread_state_leaks: list[str] = []


def thread_state() -> tuple[int, int]:
    """Return (torch.get_num_threads(), brahma.qkern.CUT_THREADS)."""
    return (_torch.get_num_threads(), _qkern.CUT_THREADS)


def restore_thread_state(before: tuple[int, int], nodeid: str) -> None:
    """Restore thread state and record nodeid if it changed."""
    after = thread_state()
    if after != before:
        _torch.set_num_threads(before[0])
        _qkern.CUT_THREADS = before[1]
        thread_state_leaks.append(nodeid)


@pytest.fixture(autouse=True)
def _restore_thread_state(request):
    before = thread_state()
    yield
    restore_thread_state(before, request.node.nodeid)


def pytest_terminal_summary(terminalreporter):
    if thread_state_leaks:
        terminalreporter.line(
            "tests that left torch thread state changed: " + ", ".join(thread_state_leaks)
        )


def local_key(port: int) -> dict:
    """The header the CLI sends to a running dashboard: what a test client sends too."""
    from brahma.auth import local
    return local.headers(port)


def publish_launch_key(port: int, home: str | None = None, secret: str | None = None) -> str:
    """A launch record as the dashboard front writes it (native/dataplane/src/auth/local.rs), for
    tests of the clients that read it (the CLI, the MCP server) with no dashboard running. -> secret."""
    import json
    import secrets

    from brahma.auth import local
    from brahma.privatefile import write_private
    secret = secret or secrets.token_urlsafe(32)
    write_private(local.path(port, home), json.dumps({"port": port, "pid": os.getpid(), "secret": secret}),
                  dir_mode=0o700)
    return secret


# -- the developer's models are read-only to the suite ----------------------------------------------

REAL_MODELS = os.path.join(os.path.expanduser(os.environ.get("BRAHMA_HOME", "~/.brahma")), "models")


def models_snapshot(root: str) -> dict:
    """Name, size and mtime of every entry in each model directory under `root`, and of its experts/
    and tokenizer/ directories (a file added, removed or renamed over changes the directory's mtime).
    Cheap enough for a 12,000-expert model: no per-expert stat."""
    out = {}
    try:
        models = sorted(os.listdir(root))
    except OSError:
        return out
    for m in models:
        d = os.path.join(root, m)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            try:
                st = os.stat(os.path.join(d, name))
            except OSError:
                continue
            out[f"{m}/{name}"] = (st.st_size if not os.path.isdir(os.path.join(d, name)) else -1, st.st_mtime_ns)
    return out


@pytest.fixture(scope="session", autouse=True)
def real_models_untouched():
    """No test or benchmark may write under ~/.brahma/models: an installed service (maybe an older
    release) loads those directories. A test that needs a real model reads it, or copies it."""
    before = models_snapshot(REAL_MODELS)
    yield
    after = models_snapshot(REAL_MODELS)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert not changed, f"the test run changed {REAL_MODELS}: {changed[:10]}"
