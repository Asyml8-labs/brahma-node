# SPDX-License-Identifier: AGPL-3.0-only
"""The node as a Windows login task: the Task Scheduler counterpart of the launchd agent (macOS)
and the systemd --user unit (Linux) that `brahma service install` writes there.

    brahma service install     registers the task BrahmaNode (at logon of this user, no admin
                               rights, least privilege) and starts it
    brahma start | stop        schtasks /Run | /End
    brahma service restart     /End, then /Run
    brahma service uninstall   /End and delete the task

The task runs `pythonw.exe -m brahma.winservice <BRAHMA_HOME>` (no console window). That
supervisor runs `python -m brahma.cli run` with BRAHMA_HOME set, appends its output to
<BRAHMA_HOME>/logs/node.log as the other platforms do, and starts it again 20 s after a failed
exit (systemd's Restart=on-failure, RestartSec=20; launchd's KeepAlive). Exit code 75 is the
node asking to be started again at once (the chat switched models: models_api.reexec), and
exit 0 is a clean stop. The node runs in a job object that ends it when the supervisor ends, so
`schtasks /End` stops the node too. That stop is immediate, not graceful: peers notice the node
is gone when its leases lapse, as after a power cut.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from xml.sax.saxutils import escape

TASK = "BrahmaNode"
RESTART_EXIT = 75                # the node asks to be started again at once (EX_TEMPFAIL)
RESTART_DELAY_S = 20


def pythonw(python: str = sys.executable) -> str:
    """pythonw.exe next to python.exe (no console window), else python.exe itself."""
    d, name = os.path.split(python)
    w = os.path.join(d, name.lower().replace("python.exe", "pythonw.exe"))
    return w if w != python and os.path.exists(w) else python


def user_id() -> str:
    """This account as DOMAIN\\name, from the process token (GetUserNameExW, NameSamCompatible):
    the environment's USERDOMAIN\\USERNAME names the machine account, not SYSTEM, in a service."""
    if sys.platform == "win32":
        import ctypes
        n = ctypes.c_ulong(512)
        buf = ctypes.create_unicode_buffer(n.value)
        if ctypes.WinDLL("secur32").GetUserNameExW(2, buf, ctypes.byref(n)):
            return buf.value
    dom, user = os.environ.get("USERDOMAIN", ""), os.environ.get("USERNAME", "")
    return f"{dom}\\{user}" if dom and user else user


def task_xml(home: str, python: str = sys.executable, user: str | None = None) -> str:
    """The task definition for schtasks /Create /XML (Task Scheduler schema 1.2)."""
    user = escape(user if user is not None else user_id())
    home = os.path.abspath(home)          # the task starts elsewhere; and "D:\\" quoted by hand would end in \"
    args = escape(subprocess.list2cmdline(["-m", "brahma.winservice", home]))
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Brahma graph-native AI mesh node (brahma service install)</Description>
    <URI>\\{TASK}</URI>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>{user}</UserId>
    </LogonTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{user}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
    <RestartOnFailure>
      <Interval>PT1M</Interval>
      <Count>999</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(pythonw(python))}</Command>
      <Arguments>{args}</Arguments>
      <WorkingDirectory>{escape(home)}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def xml_path(home: str) -> str:
    return os.path.join(home, "service", f"{TASK}.xml")


def schtasks(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    from .osplat import _system32
    return subprocess.run([_system32("schtasks.exe"), *args], capture_output=True, text=True, check=check)


def install(home: str) -> str:
    """Register (or replace) the task and start it. Returns the XML file's path."""
    path = xml_path(home)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-16") as f:
        f.write(task_xml(home))
    r = schtasks("/Create", "/TN", TASK, "/XML", path, "/F")
    if r.returncode:
        raise SystemExit(f"schtasks /Create failed: {(r.stderr or r.stdout).strip()}")
    schtasks("/End", "/TN", TASK)                  # a node running from an older task picks up this one
    start()
    return path


def uninstall(home: str) -> None:
    stop()
    schtasks("/Delete", "/TN", TASK, "/F")
    try:
        os.remove(xml_path(home))
    except OSError:
        pass


def start() -> None:
    r = schtasks("/Run", "/TN", TASK)
    if r.returncode:
        raise SystemExit(f"schtasks /Run failed: {(r.stderr or r.stdout).strip()} "
                         "(install the task first: brahma service install)")


def stop() -> None:
    schtasks("/End", "/TN", TASK)


# -- the supervisor the task runs ---------------------------------------------------------------

def job_object(process_memory: int = 0, k32=None):
    """A job object whose processes end when its last handle closes (this process exiting), each also
    capped at `process_memory` bytes of committed memory when that is set (an allocation past it fails).
    Returns a function that puts a process handle in the job, or None where the job can't be made.
    k32 replaces kernel32 in tests."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    if k32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        k32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(Extended),
                                                wintypes.DWORD)
        k32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.Basic.LimitFlags = 0x2000                 # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if process_memory:
        info.Basic.LimitFlags |= 0x100             # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = process_memory
    # 9: JobObjectExtendedLimitInformation; info goes as the object, argtypes make it a pointer
    if not k32.SetInformationJobObject(job, 9, info, ctypes.sizeof(info)):
        k32.CloseHandle(job)
        return None
    return lambda handle: bool(k32.AssignProcessToJobObject(job, int(handle)))


def supervise(home: str, python: str, popen=subprocess.Popen, sleep=time.sleep, assign=None) -> int:
    """Run the node until it exits cleanly; start it again after a failure or a restart request."""
    logs = os.path.join(home, "logs")
    os.makedirs(logs, exist_ok=True)
    env = dict(os.environ, BRAHMA_HOME=home, PYTHONUNBUFFERED="1", PYTHONUTF8="1", BRAHMA_SUPERVISED="1")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    while True:
        with open(os.path.join(logs, "node.log"), "ab") as log:
            p = popen([python, "-m", "brahma.cli", "run"], cwd=home, env=env, stdin=subprocess.DEVNULL,
                      stdout=log, stderr=log, creationflags=flags)
            if assign is not None:
                assign(p._handle)
            rc = p.wait()
        if rc == 0:
            return 0
        if rc != RESTART_EXIT:
            sleep(RESTART_DELAY_S)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print("usage: pythonw -m brahma.winservice BRAHMA_HOME", file=sys.stderr)
        return 2
    home = os.path.abspath(argv[0])
    # python.exe beside this pythonw.exe: the node's own output then goes to the log file
    exe = sys.executable
    d, name = os.path.split(exe)
    console = os.path.join(d, name.lower().replace("pythonw.exe", "python.exe"))
    python = console if os.path.exists(console) else exe
    try:
        assign = job_object()
    except (OSError, AttributeError):
        assign = None
    return supervise(home, python, assign=assign)


if __name__ == "__main__":
    sys.exit(main())
