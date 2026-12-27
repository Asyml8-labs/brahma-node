# SPDX-License-Identifier: AGPL-3.0-only
"""gRPC's fork handlers stay off in every Brahma process (brahma/__init__.py).

With them on, a child forked by a process running gRPC restarts gRPC's poller threads and can
abort before it execs (macOS: "crashed on child side of fork pre-exec"). grpcio reads the switch
when it is imported, so `import brahma` has to set it before anything imports grpc.
"""
import os
import subprocess
import sys

import pytest


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(code: str, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k != "GRPC_ENABLE_FORK_SUPPORT"}
    e.update(env)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=e, capture_output=True, text=True,
                          timeout=120)


def test_import_brahma_turns_grpc_fork_handlers_off():
    r = _run("import os, brahma; print(os.environ['GRPC_ENABLE_FORK_SUPPORT'])")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "false"


def test_an_explicit_setting_is_kept():
    r = _run("import os, brahma; print(os.environ['GRPC_ENABLE_FORK_SUPPORT'])", GRPC_ENABLE_FORK_SUPPORT="true")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "true"


def test_importing_grpc_first_is_warned_about():
    r = _run("import warnings; warnings.simplefilter('always'); import grpc, brahma")
    assert r.returncode == 0, r.stderr
    assert "grpc was imported before brahma" in r.stderr


def test_brahma_modules_import_grpc_only_after_the_switch():
    r = _run("import os, brahma.rpc, grpc; print(os.environ['GRPC_ENABLE_FORK_SUPPORT'])")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "false" and "imported before brahma" not in r.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX fork")
def test_forked_children_skip_grpc_fork_handlers():
    """A process with a gRPC server and channel running forks children that exec cleanly, and
    gRPC logs no fork-handler work in them (with the handlers on it logs every fork)."""
    code = (
        "import brahma, asyncio, subprocess\n"
        "from grpc import aio\n"
        "async def main():\n"
        "    s = aio.server(); p = s.add_insecure_port('127.0.0.1:0'); await s.start()\n"
        "    ch = aio.insecure_channel(f'127.0.0.1:{p}'); await ch.channel_ready()\n"
        "    loop = asyncio.get_running_loop()\n"
        "    codes = [await loop.run_in_executor(None, lambda: subprocess.run([sys.executable, '-c', 'pass']).returncode)"
        " for _ in range(20)]\n"
        "    await ch.close(); await s.stop(None)\n"
        "    print('codes', sorted(set(codes)))\n"
        "import sys; asyncio.run(main())\n")
    r = _run(code, GRPC_VERBOSITY="INFO")
    assert r.returncode == 0, r.stderr
    assert "codes [0]" in r.stdout
    assert "fork_posix" not in r.stderr and "from fork parent" not in r.stderr
