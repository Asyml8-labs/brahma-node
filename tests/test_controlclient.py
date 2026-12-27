# SPDX-License-Identifier: AGPL-3.0-only
"""brahma-expertd started by no one (`--control-file HOME`): it publishes its control channel in
HOME/run/control.json, and controlclient.published reaches it with no secret handed over."""
import asyncio
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

import pytest

from brahma import controlclient


def binary() -> str:
    path = controlclient.find_binary()
    if path is None:
        pytest.fail("brahma-expertd is not built: cargo build --release -p brahma-dataplane")
    return path


@pytest.fixture
def home(tmp_path):
    """A BRAHMA_HOME a control file is published in. On Windows that is only one in the user's profile,
    and a service account's temp directory (C:\\Windows\\TEMP) is outside it."""
    if sys.platform != "win32":
        yield str(tmp_path)
        return
    path = tempfile.mkdtemp(prefix="brahma-controlclient-", dir=os.environ["USERPROFILE"])
    yield path
    shutil.rmtree(path, ignore_errors=True)


def start(home: str) -> subprocess.Popen:
    p = subprocess.Popen([binary(), "--listen", "127.0.0.1:0", "--control", controlclient.CONTROL_ADDR,
                          "--control-file", home, "--threads", "1"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, env={**os.environ, "BRAHMA_CLUSTER_KEY": ""})
    ready = json.loads(p.stdout.readline())
    assert ready["ready"] is True, ready
    return p


def test_a_binary_nobody_spawned_publishes_its_control_channel(home):
    p = start(home)
    try:
        rec = controlclient.read_published(home)
        assert rec is not None and rec["pid"] == p.pid
        if sys.platform != "win32":
            assert stat.S_IMODE(os.stat(controlclient.control_path(home)).st_mode) == 0o600

        async def ask():
            c = controlclient.published(home)
            try:
                return await c.request({"op": "status"}, timeout=10)
            finally:
                c.close()
        st = asyncio.run(ask())
        assert st.get("ok") is not False, st
        # stdin is closed: an unsupervised binary does not take that as its parent leaving
        time.sleep(0.3)
        assert p.poll() is None
    finally:
        p.terminate()                     # SIGTERM: a clean stop (TerminateProcess on Windows is not)
        p.wait(timeout=10)
    if sys.platform != "win32":
        assert not os.path.exists(controlclient.control_path(home))   # taken back on exit


def test_a_wrong_secret_is_refused(home):
    p = start(home)
    try:
        addr = controlclient.read_published(home)["addr"]
        with pytest.raises(ConnectionError):
            asyncio.run(controlclient.open_control(addr, os.urandom(controlclient.SECRET_BYTES)))
    finally:
        p.terminate()
        p.wait(timeout=10)


@pytest.mark.skipif(sys.platform == "win32", reason="file modes")
def test_a_record_others_can_read_is_not_used(tmp_path):
    home = str(tmp_path)
    os.makedirs(os.path.join(home, "run"), mode=0o700)
    path = controlclient.control_path(home)
    with open(path, "w") as f:
        json.dump({"addr": "127.0.0.1:1", "pid": 1, "secret": "00" * 32}, f)
    os.chmod(path, 0o600)
    assert controlclient.published(home) is not None
    os.chmod(path, 0o644)
    assert controlclient.published(home) is None
    assert controlclient.read_published(str(tmp_path / "nothing")) is None


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows rule")
def test_on_windows_only_a_home_in_the_user_profile_counts(tmp_path):
    assert controlclient.private_home(os.environ["USERPROFILE"])
    assert not controlclient.private_home("C:\\")
    assert controlclient.read_published("C:\\") is None


def test_control_file_needs_control():
    p = subprocess.run([binary(), "--listen", "127.0.0.1:0", "--control-file", "/tmp"],
                       stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    assert p.returncode == 2


@pytest.mark.skipif(sys.platform == "win32", reason="the Mac app's launch: a link outside the runtime")
def test_the_binary_is_found_when_python_runs_through_a_link_outside_the_runtime(tmp_path, monkeypatch):
    """The Mac app starts the node as Application Support/.../bin/mybrahma-python (pyhost.rs): sys.executable
    is that link, and brahma-expertd is in the runtime's bin, which only sys.prefix names."""
    runtime, link = tmp_path / "runtime" / "python", tmp_path / "state" / "bin" / "mybrahma-python"
    front = runtime / "bin" / controlclient.EXE
    front.parent.mkdir(parents=True)
    front.write_text("")
    front.chmod(0o755)
    monkeypatch.delenv("BRAHMA_EXPERTD", raising=False)
    monkeypatch.setattr(controlclient, "REPO", str(tmp_path / "none"))
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", str(link))
    monkeypatch.setattr(sys, "prefix", str(runtime))
    assert controlclient.find_binary() == str(front)


@pytest.mark.parametrize("newer", [False, True])
def test_the_faster_build_starts_only_on_a_processor_that_runs_it(tmp_path, monkeypatch, newer):
    """The desktop app ships two (desktop/runtime/build_runtime.py). On an older processor the fast one is
    killed by its first new instruction."""
    from brahma import _native
    for name in (controlclient.EXE, controlclient.FAST):
        (tmp_path / name).write_text("")
        (tmp_path / name).chmod(0o755)
    monkeypatch.delenv("BRAHMA_EXPERTD", raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(_native, "fast_ggml", lambda: newer)
    assert controlclient.find_binary() == str(tmp_path / (controlclient.FAST if newer else controlclient.EXE))
    (tmp_path / controlclient.FAST).unlink()
    assert controlclient.find_binary() == str(tmp_path / controlclient.EXE)
