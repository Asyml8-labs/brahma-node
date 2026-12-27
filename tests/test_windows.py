# SPDX-License-Identifier: AGPL-3.0-only
"""The Windows port (docs/windows.md): brahma/osplat.py, brahma/winservice.py and the platform
branches they feed. Most of these run everywhere, with the Windows branch selected by patching;
the Task Scheduler check at the end runs on Windows only."""
import os
import re
import subprocess
import sys
import threading
import time
import types
import xml.etree.ElementTree as ET

import pytest

from brahma import osplat, ports, profiler, winservice


# -- data directory ----------------------------------------------------------------------------

def test_home_defaults_per_platform_and_brahma_home_wins(monkeypatch, tmp_path):
    monkeypatch.delenv("BRAHMA_HOME", raising=False)
    monkeypatch.setattr(osplat, "WINDOWS", False)
    assert osplat.default_home() == "~/.brahma"
    assert osplat.home() == os.path.expanduser("~/.brahma")
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert osplat.home() == os.path.join(str(tmp_path / "Local"), "Brahma")
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "mine"))
    assert osplat.home() == str(tmp_path / "mine")


SID = "S-1-5-21-1-2-3-1001"


def fake_run(calls, whoami=f'"pc\\me","{SID}"', icacls_rc=0):
    def run(cmd, **kw):
        calls.append(cmd)
        rc = icacls_rc if cmd[0].endswith("icacls.exe") else 0
        if rc:
            raise subprocess.CalledProcessError(rc, cmd)
        return subprocess.CompletedProcess(cmd, 0, whoami if cmd[0].endswith("whoami.exe") else "", "")
    return run


def test_a_secret_written_on_windows_gets_a_0600_acl_before_the_secret_is_in_the_file(monkeypatch, tmp_path):
    from brahma import privatefile
    calls, sizes = [], []
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.setattr(osplat, "_MY_SID", None)
    run = fake_run(calls)
    monkeypatch.setattr(osplat.subprocess, "run", lambda cmd, **kw: (
        sizes.append(os.path.getsize(cmd[1])) if cmd[1].endswith(".tmp") else None, run(cmd, **kw))[1])
    target = tmp_path / "custom" / "config.json"
    target.parent.mkdir()
    privatefile.write_private(str(target), "secret")
    assert target.read_text() == "secret"
    icacls = [c for c in calls if c[0].endswith("icacls.exe")]
    # first a staging folder, private (inherited by new files) before it takes its name, then the temporary
    # file in it, made explicit while it is empty: no other user can open it before its ACL is set
    stage = str(target.parent / ".private")
    assert len(icacls) == 2 and icacls[0][1].startswith(stage + ".") and not os.path.exists(icacls[0][1])
    assert icacls[0][2:] == ["/inheritance:r", "/grant:r", f"*{SID}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F",
                             "*S-1-5-32-544:(OI)(CI)F"]
    assert os.path.dirname(icacls[1][1]) == stage and icacls[1][1].endswith(".tmp") and sizes == [0]
    assert icacls[1][2:] == ["/inheritance:r", "/grant:r", f"*{SID}:F", "*S-1-5-18:F", "*S-1-5-32-544:F"]
    assert os.listdir(stage) == [] and sorted(os.listdir(target.parent)) == [".private", "config.json"]
    assert all(c[0].startswith("C:\\Windows") and "System32" in c[0] for c in calls)   # never the current folder
    privatefile.write_private(str(target), "again")
    assert sum(c[0].endswith("whoami.exe") for c in calls) == 1   # the SID is looked up once
    assert sum(c[0].endswith("icacls.exe") for c in calls) == 3    # the staging folder is made once
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    (tmp_path / "Local" / "Brahma").mkdir(parents=True)
    n = len(calls)
    privatefile.write_private(str(tmp_path / "Local" / "Brahma" / "config.json"), "default home")
    assert len(calls) == n                                     # the default home is private already


def test_a_windows_secret_whose_acl_cannot_be_set_is_not_written(monkeypatch, tmp_path):
    from brahma import privatefile
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    target = tmp_path / "id.key"
    for run in (fake_run([], icacls_rc=5), fake_run([], whoami="nonsense")):
        monkeypatch.setattr(osplat, "_MY_SID", None)
        monkeypatch.setattr(osplat.subprocess, "run", run)
        with pytest.raises(OSError, match="private"):
            privatefile.write_private(str(target), "secret")
        assert not target.exists() and not list(tmp_path.iterdir())   # no temporary file left either


def test_home_creates_nothing_and_secrets_run_no_subprocess_off_windows(monkeypatch, tmp_path):
    from brahma import privatefile
    monkeypatch.setattr(osplat, "WINDOWS", False)
    monkeypatch.setattr(osplat.subprocess, "run", lambda *a, **k: pytest.fail("no subprocess off Windows"))
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "x"))
    assert osplat.home() == str(tmp_path / "x") and not (tmp_path / "x").exists()
    privatefile.write_private(str(tmp_path / "s"), "secret")


def test_every_module_takes_the_data_directory_from_osplat():
    """No module computes the old default itself, which would miss %LOCALAPPDATA%\\Brahma."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "brahma")
    old = 'os.environ.get("BRAHMA_HOME", "~/.brahma")'
    hits = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                with open(p, encoding="utf-8") as fh:
                    if old in fh.read():
                        hits.append(os.path.relpath(p, root))
    assert hits == []


# -- locks and processes -----------------------------------------------------------------------

def test_lock_excludes_a_second_open_of_the_file(tmp_path):
    path = str(tmp_path / "x.lock")
    a = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    b = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    got = []
    try:
        osplat.lock(a)
        t = threading.Thread(target=lambda: (osplat.lock(b), got.append(time.monotonic()), osplat.unlock(b)))
        t.start()
        time.sleep(0.3)
        assert got == []                               # still waiting for a
        released = time.monotonic()
        osplat.unlock(a)
        t.join(5)
        assert got and got[0] >= released
    finally:
        os.close(a)
        os.close(b)


def test_windows_lock_waits_only_while_the_byte_is_held(monkeypatch):
    """The msvcrt branch, loaded here with a fake msvcrt: a held byte (EACCES, EDEADLK) is waited for,
    any other error is raised instead of spinning forever."""
    import errno
    import importlib.util

    class FakeMsvcrt:
        LK_NBLCK, LK_UNLCK = 2, 0

        def __init__(self):
            self.errs, self.calls = [], 0

        def locking(self, fd, mode, n):
            self.calls += 1
            if self.errs:
                raise OSError(self.errs.pop(0), "locking")

    fake = FakeMsvcrt()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake)
    spec = importlib.util.spec_from_file_location("osplat_on_windows", osplat.__file__)
    win = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(win)
    monkeypatch.undo()
    assert win.WINDOWS
    fd = os.open(os.devnull, os.O_RDWR)
    try:
        fake.errs = [errno.EACCES, errno.EDEADLK]
        win.lock(fd)
        assert fake.calls == 3
        fake.errs = [errno.EBADF]
        with pytest.raises(OSError) as e:
            win.lock(fd)
        assert e.value.errno == errno.EBADF and fake.calls == 4
    finally:
        os.close(fd)


def test_pid_alive_probes_without_signalling():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert osplat.pid_alive(p.pid) and osplat.pid_alive(p.pid)   # a probe that killed it would fail here
        assert p.poll() is None
    finally:
        p.kill()
        p.wait()
    assert not osplat.pid_alive(p.pid)
    assert not osplat.pid_alive(0) and not osplat.pid_alive(-1)


def test_ports_never_os_kill_on_windows(monkeypatch):
    """os.kill(pid, 0) is TerminateProcess on Windows: brahma status would kill the node it checks."""
    monkeypatch.setattr(ports.sys, "platform", "win32")
    monkeypatch.setattr(osplat, "win_brahma_process", lambda pid: pid == 4242)

    def no_kill(*a):
        raise AssertionError("os.kill called")
    monkeypatch.setattr(ports.os, "kill", no_kill)
    assert ports._alive(4242) and not ports._alive(4243)


def test_no_module_probes_a_process_with_os_kill():
    """os.kill(pid, 0) is TerminateProcess on Windows (the senses host used it on the node, its parent). Only
    osplat.pid_alive and ports._alive, on their POSIX branch, may call it."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "brahma")
    hits = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                with open(p, encoding="utf-8") as fh:
                    if "os.kill(pid, 0)" in fh.read().replace("# os.kill(pid, 0)", ""):
                        hits.append(os.path.relpath(p, root))
    assert sorted(hits) == ["osplat.py", "ports.py"]


def test_schtasks_runs_by_its_system32_path(monkeypatch):
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    calls = []
    monkeypatch.setattr(winservice.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    winservice.schtasks("/Query", "/TN", "BrahmaNode")
    assert calls[0][0] == os.path.join(r"C:\Windows", "System32", "schtasks.exe")   # not one in the current folder


def test_install_ps1_takes_paths_literally_and_refuses_a_home_another_account_owns():
    """A home like D:\\brahma[1] is no wildcard pattern; the folder's owner can always change its ACL, so one
    owned by another account stops the install before any change."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "install.ps1"),
               encoding="utf-8").read()
    code = [ln for ln in src.splitlines() if not ln.lstrip().startswith("#")]
    loose = [ln.strip() for ln in code for m in re.finditer(
        r"\b(?:Test-Path|Set-Content|Get-Content|Remove-Item|Copy-Item|Get-ChildItem|Push-Location|Get-Acl)\b([^|;{}]*)", ln)
        if "-LiteralPath" not in m.group(1)]
    assert loose == []
    body = "\n".join(code)
    owner = body.index(".GetOwner([Security.Principal.SecurityIdentifier])")
    assert owner < body.index("& icacls $BrahmaHome") and '@($Me, "S-1-5-18", "S-1-5-32-544") -notcontains $Owner' in body


class FakeKernel32:
    """OpenProcess, GetExitCodeProcess, QueryFullProcessImageNameW and CloseHandle for one pid."""
    def __init__(self, image, pid=4242, exit_code=259, opens=True, named=True):
        self.image, self.pid, self.exit_code, self.opens, self.named, self.closed = image, pid, exit_code, opens, named, 0

    def OpenProcess(self, access, inherit, pid):
        assert access == 0x1000                     # PROCESS_QUERY_LIMITED_INFORMATION only
        return 7 if self.opens and pid == self.pid else 0

    def GetExitCodeProcess(self, h, code):
        code.value = self.exit_code
        return 1

    def QueryFullProcessImageNameW(self, h, flags, buf, size):
        if not self.named:
            return 0
        buf.value, size.value = self.image, len(self.image)
        return 1

    def CloseHandle(self, h):
        self.closed += 1


def test_a_leftover_pid_on_windows_counts_only_if_it_is_python_or_brahma():
    """A stale ports.json whose pid now belongs to another program must not block the node's start."""
    ok = lambda **kw: osplat.win_brahma_process(4242, FakeKernel32(**kw))
    assert ok(image="C:\\Users\\a\\AppData\\Local\\Brahma\\venv\\Scripts\\Python.exe")
    assert ok(image="C:\\Program Files\\Brahma\\brahma.exe")
    assert not ok(image="C:\\Program Files\\Brahma\\notepad.exe")     # the folder name does not count
    assert not ok(image="C:\\Windows\\explorer.exe")
    assert not ok(image="C:\\x\\python.exe", opens=False)                # gone, or access denied
    assert not ok(image="C:\\x\\python.exe", named=False)
    assert not ok(image="C:\\x\\python.exe", exit_code=0)               # exited, handle still held
    k = FakeKernel32(image="C:\\x\\python.exe")
    osplat.win_brahma_process(4242, k)
    assert k.closed == 1


class FakeJobKernel32:
    def __init__(self):
        self.info, self.assigned = None, []

    def CreateJobObjectW(self, attrs, name):
        return 99

    def SetInformationJobObject(self, job, cls, info, size):
        assert (job, cls) == (99, 9) and size > 0
        self.info = info
        return 1

    def AssignProcessToJobObject(self, job, handle):
        self.assigned.append((job, handle))
        return 1


def test_a_job_object_that_cannot_be_set_up_closes_its_handle():
    k = FakeJobKernel32()
    k.SetInformationJobObject = lambda *a: 0
    k.closed = []
    k.CloseHandle = k.closed.append
    assert winservice.job_object(256 << 20, k32=k) is None and k.closed == [99]


def test_job_object_caps_each_process_memory_when_asked():
    k = FakeJobKernel32()
    assign = winservice.job_object(256 << 20, k32=k)
    assert k.info.Basic.LimitFlags == 0x2000 | 0x100 and k.info.ProcessMemoryLimit == 256 << 20
    assert assign(1234) and k.assigned == [(99, 1234)]
    k = FakeJobKernel32()
    winservice.job_object(k32=k)                         # the supervisor's: kill on close only
    assert k.info.Basic.LimitFlags == 0x2000 and k.info.ProcessMemoryLimit == 0


def test_request_stop_runs_the_registered_handlers_on_windows(monkeypatch):
    import asyncio
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.setattr(osplat, "_stop_callbacks", [])
    calls = []
    import signal
    monkeypatch.setattr(signal, "signal", lambda sig, fn: calls.append(sig))

    async def main():
        stop = asyncio.Event()
        osplat.on_stop(asyncio.get_running_loop(), stop.set)
        assert osplat.request_stop()
        await asyncio.wait_for(stop.wait(), 2)
    asyncio.run(main())
    assert calls                                       # Ctrl+C and Ctrl+Break got plain handlers
    assert not osplat.request_stop()                   # that loop has closed: nothing left to run


def test_restart_under_the_login_task_exits_75(monkeypatch):
    from brahma import models_api
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.setenv("BRAHMA_SUPERVISED", "1")
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("no exec on Windows"))
    with pytest.raises(SystemExit) as e:
        models_api.reexec()
    assert e.value.code == winservice.RESTART_EXIT


# -- the login task ----------------------------------------------------------------------------

NS = {"t": "http://schemas.microsoft.com/windows/2004/02/mit/task"}


def _parse(xml: str) -> ET.Element:
    return ET.fromstring(xml.split("?>", 1)[1])         # ElementTree refuses the UTF-16 declaration on a str


def test_task_xml_runs_the_supervisor_at_logon(tmp_path):
    home = str(tmp_path / "A & B <home>")
    py = str(tmp_path / "venv" / "Scripts" / "python.exe")
    root = _parse(winservice.task_xml(home, python=py, user="PC\\sunil"))
    assert root.find("t:Triggers/t:LogonTrigger/t:UserId", NS).text == "PC\\sunil"
    assert root.find("t:Principals/t:Principal/t:RunLevel", NS).text == "LeastPrivilege"
    s = root.find("t:Settings", NS)
    assert s.find("t:ExecutionTimeLimit", NS).text == "PT0S"          # runs as long as the session
    assert s.find("t:DisallowStartIfOnBatteries", NS).text == "false"
    assert s.find("t:MultipleInstancesPolicy", NS).text == "IgnoreNew"
    ex = root.find("t:Actions/t:Exec", NS)
    assert ex.find("t:Command", NS).text == py                          # no pythonw.exe beside it here
    assert ex.find("t:Arguments", NS).text == f'-m brahma.winservice "{home}"'
    assert ex.find("t:WorkingDirectory", NS).text == home
    (tmp_path / "venv" / "Scripts").mkdir(parents=True)
    (tmp_path / "venv" / "Scripts" / "pythonw.exe").write_bytes(b"")
    assert winservice.pythonw(py).endswith("pythonw.exe")


def _windows_argv(s: str) -> list[str]:
    """How the Microsoft C runtime splits a command line (backslashes count only before a quote)."""
    args, cur, i, quoted, have = [], [], 0, False, False
    while i < len(s):
        c = s[i]
        if c == "\\":
            n = 0
            while i < len(s) and s[i] == "\\":
                n, i = n + 1, i + 1
            if i < len(s) and s[i] == '"':
                cur.append("\\" * (n // 2))
                if n % 2:
                    cur.append('"')
                    i += 1
            else:
                cur.append("\\" * n)
            have = True
            continue
        if c == '"':
            quoted, have = not quoted, True
        elif c in " \t" and not quoted:
            if have:
                args, cur, have = args + ["".join(cur)], [], False
        else:
            cur.append(c)
            have = True
        i += 1
    return args + ["".join(cur)] if have else args


def test_task_arguments_survive_a_drive_root_spaces_and_a_relative_home(monkeypatch, tmp_path):
    import ntpath
    import types
    monkeypatch.setattr(winservice, "os", types.SimpleNamespace(path=ntpath))     # Windows paths, here too
    for home in ("D:\\", "C:\\Users\\me\\My Brahma\\", "E:\\a&b"):
        ex = _parse(winservice.task_xml(home, python="C:\\Py\\python.exe", user="PC\\me")).find("t:Actions/t:Exec", NS)
        want = ntpath.abspath(home)
        assert _windows_argv(ex.find("t:Arguments", NS).text) == ["-m", "brahma.winservice", want], home
        assert ex.find("t:WorkingDirectory", NS).text == want
    assert _windows_argv('-m brahma.winservice "D:\\"')[-1] == 'D:"'           # what quoting by hand did
    monkeypatch.undo()
    monkeypatch.chdir(tmp_path)
    ex = _parse(winservice.task_xml("rel", python="python.exe", user="me")).find("t:Actions/t:Exec", NS)
    assert _windows_argv(ex.find("t:Arguments", NS).text)[-1] == str(tmp_path / "rel")


def test_supervisor_restarts_after_failure_and_on_request(tmp_path):
    rcs, runs, sleeps = [3, winservice.RESTART_EXIT, 0], [], []

    class P:
        _handle = 7

        def __init__(self, argv, **kw):
            runs.append((argv, kw))

        def wait(self):
            return rcs.pop(0)
    assigned = []
    home = str(tmp_path)
    assert winservice.supervise(home, "py", popen=P, sleep=sleeps.append, assign=assigned.append) == 0
    assert len(runs) == 3 and sleeps == [winservice.RESTART_DELAY_S]  # a failure waits; 75 restarts at once
    argv, kw = runs[0]
    assert argv == ["py", "-m", "brahma.cli", "run"] and kw["cwd"] == home
    assert kw["env"]["BRAHMA_HOME"] == home and kw["env"]["PYTHONUTF8"] == "1"
    assert kw["env"]["BRAHMA_SUPERVISED"] == "1" and assigned == [7, 7, 7]
    assert os.path.isfile(os.path.join(home, "logs", "node.log"))


def test_logs_on_windows_follow_the_same_file(monkeypatch, tmp_path):
    from brahma import cli
    home = tmp_path / "John O'Brien \u2019 $(calc)"           # a space, quotes and $( stay literal
    monkeypatch.setattr(cli, "HOME", str(home))
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    assert cli.logs_argv("win32") is None
    (home / "logs").mkdir(parents=True)
    (home / "logs" / "node.log").write_text("up\n")
    argv = cli.logs_argv("win32")
    quoted = str(home / "logs" / "node.log").replace("'", "''").replace("\u2019", "\u2019\u2019")
    assert argv == [os.path.join(r"C:\Windows", "System32", r"WindowsPowerShell\v1.0\powershell.exe"),
                    "-NoProfile", "-Command", f"Get-Content -Tail 80 -Wait -LiteralPath '{quoted}'"]


def test_a_model_switch_in_a_terminal_restarts_in_the_wrapper_not_a_nested_child(monkeypatch):
    import signal
    from brahma import cli, models_api
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.delenv("BRAHMA_SUPERVISED", raising=False)
    monkeypatch.setenv("BRAHMA_RESTARTER", "1")
    monkeypatch.setattr(subprocess, "call", lambda *a, **k: pytest.fail("no nested node"))
    with pytest.raises(SystemExit) as e:
        models_api.reexec()
    assert e.value.code == winservice.RESTART_EXIT
    # the wrapper starts the command again for each restart, then passes on the last exit code
    monkeypatch.setattr(signal, "signal", lambda *a: None)
    codes, seen = [75, 75, 3], []
    monkeypatch.setattr(subprocess, "call", lambda argv, env: (seen.append((argv[-1], env["BRAHMA_RESTARTER"])),
                                                             codes.pop(0))[1])
    monkeypatch.setattr(sys, "argv", ["brahma", "run"])
    assert cli._utf8_reexec() == 3 and seen == [("run", "1")] * 3


# -- profiling ---------------------------------------------------------------------------------

def test_disk_read_falls_back_honestly_and_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(osplat, "WINDOWS", True)
    monkeypatch.setattr(profiler, "DISK_READ_CACHED", False)

    def refuse(path, buf):
        raise OSError("no unbuffered I/O here")
    monkeypatch.setattr(osplat, "win_read_uncached", refuse)
    assert profiler.disk_benchmark(str(tmp_path), size_mb=4, runs=1) > 0
    assert profiler.DISK_READ_CACHED
    monkeypatch.setattr(profiler, "cpu_benchmark", lambda: 0.1)
    monkeypatch.setattr(profiler, "hardware", lambda: {})
    assert profiler.profile(str(tmp_path), disk_mb=4)["disk_read_cached"] is True


def test_posix_profile_has_no_cache_label(monkeypatch, tmp_path):
    monkeypatch.setattr(profiler, "DISK_READ_CACHED", False)
    monkeypatch.setattr(profiler, "cpu_benchmark", lambda: 0.1)
    monkeypatch.setattr(profiler, "hardware", lambda: {})
    if osplat.WINDOWS:
        pytest.skip("POSIX output only")
    assert "disk_read_cached" not in profiler.profile(str(tmp_path), disk_mb=4)


def test_windows_timezone_maps_to_iana(monkeypatch):
    from brahma import netmap
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(netmap.sys, "platform", "win32")
    monkeypatch.setattr(osplat, "win_registry", lambda key, name: "India Standard Time")
    assert netmap.system_timezone() == "Asia/Calcutta"
    monkeypatch.setattr(osplat, "win_registry", lambda key, name: "Nowhere Standard Time")
    assert netmap.system_timezone() is None


@pytest.mark.skipif(not osplat.WINDOWS, reason="Windows only: Task Scheduler and the Windows API")
def test_task_scheduler_accepts_the_task_and_windows_apis_answer(tmp_path):
    xml = tmp_path / "t.xml"
    xml.write_text(winservice.task_xml(str(tmp_path)), encoding="utf-16")
    name = f"BrahmaTest{os.getpid()}"
    r = winservice.schtasks("/Create", "/TN", name, "/XML", str(xml), "/F")
    try:
        assert r.returncode == 0, r.stderr or r.stdout
        assert winservice.schtasks("/Query", "/TN", name).returncode == 0
    finally:
        winservice.schtasks("/Delete", "/TN", name, "/F")
    total, avail = osplat.win_memory()
    assert total > avail > 0 and profiler.ram_gb() > 0.5
    assert profiler.hardware().get("cpu") and profiler.hardware()["os"].startswith("Windows")
    assert profiler.disk_benchmark(str(tmp_path), size_mb=8, runs=1) > 0


def test_replace_waits_out_a_reader_on_windows(monkeypatch):
    monkeypatch.setattr(osplat, "WINDOWS", True)
    clock = [0.0]
    monkeypatch.setattr(osplat.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(osplat.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    tries = []

    def busy(src, dst):
        tries.append(dst)
        if len(tries) < 3:
            raise PermissionError(13, "in use by another process")
    monkeypatch.setattr(osplat.os, "replace", busy)
    osplat.replace("a", "b")
    assert len(tries) == 3
    tries.clear()
    monkeypatch.setattr(osplat.os, "replace", lambda s, d: (tries.append(d), (_ for _ in ()).throw(PermissionError(13, "x"))))
    with pytest.raises(PermissionError):
        osplat.replace("a", "b")
    assert len(tries) == pytest.approx(21, abs=1)              # a second, every 50 ms
    tries.clear()
    with pytest.raises(PermissionError):
        osplat.replace("a", "b", wait_s=30)
    assert len(tries) > 500


def test_pwrite_without_os_pwrite_puts_each_block_at_its_offset(monkeypatch, tmp_path):
    """The Windows branch (seek and write under a lock), from many threads on one fd."""
    monkeypatch.setattr(osplat, "WINDOWS", True)
    p = tmp_path / "part"
    fd = os.open(p, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
    try:
        os.ftruncate(fd, 64 * 100)
        blocks = [bytes([i]) * 100 for i in range(64)]
        ts = [threading.Thread(target=osplat.pwrite, args=(fd, b, i * 100)) for i, b in enumerate(blocks)]
        for t in reversed(ts):
            t.start()
        for t in ts:
            t.join()
    finally:
        os.close(fd)
    assert p.read_bytes() == b"".join(blocks)


def test_mkl_branch_follows_the_cpus_avx2_support(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    import brahma
    for present, want in ((1, "AVX2,STRICT"), (0, "AUTO,STRICT")):
        k32 = SimpleNamespace(IsProcessorFeaturePresent=lambda f, p=present: p if f == 40 else 0)
        monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=k32), raising=False)
        assert brahma._mkl_cbwr() == want
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert brahma._mkl_cbwr() == "AUTO,STRICT"               # no kernel32 to ask: never pin a branch
