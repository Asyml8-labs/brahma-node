# SPDX-License-Identifier: AGPL-3.0-only
"""The few things the node does differently on Windows (docs/windows.md).

Every function here runs the same code as before on macOS and Linux; only `sys.platform ==
"win32"` takes another path.

    home()               BRAHMA_HOME, else ~/.brahma (macOS, Linux) or %LOCALAPPDATA%\\Brahma (Windows)
    make_private(path)   Windows: give one file the ACL of a 0600 file (this user, SYSTEM, Administrators)
    needs_acl(path)      whether make_private does anything there (Windows, outside %LOCALAPPDATA%)
    lock(fd), try_lock(fd), unlock(fd) an exclusive lock on an open file (fcntl.flock; msvcrt.locking on Windows)
    pid_alive(pid)       whether a process exists, without signalling it
    win_brahma_process   Windows: whether a pid is a live python or brahma process of this user
    replace(src, dst)    os.replace, retried briefly on Windows while a reader holds dst open
    pwrite(fd, b, off)   os.pwrite (Windows has none: seek and write under a lock)
    on_stop(loop, fn)    call fn on Ctrl+C or a termination request

On Windows os.kill(pid, 0) is not a probe: it calls TerminateProcess and kills the process it
asks about. Code that only wants to know whether a process runs uses pid_alive.
"""
from __future__ import annotations

import errno
import os
import subprocess
import sys
import threading
import time

WINDOWS = sys.platform == "win32"


def default_home() -> str:
    """The data directory when BRAHMA_HOME is not set (still with ~ on macOS and Linux)."""
    if WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        return os.path.join(base, "Brahma")
    return "~/.brahma"


def home() -> str:
    """BRAHMA_HOME, else the platform default, with ~ expanded."""
    return os.path.expanduser(os.environ.get("BRAHMA_HOME", default_home()))


_MY_SID: str | None = None


def _system32(exe: str) -> str:
    """By full path: Windows looks in the current folder (the node's home) before System32."""
    return os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", exe)


def needs_acl(path: str) -> bool:
    """Whether make_private does anything for `path`: on Windows, outside %LOCALAPPDATA% (this user's alone
    already, so no subprocess per write there)."""
    if not WINDOWS:
        return False
    local = os.environ.get("LOCALAPPDATA")
    return not (local and os.path.normcase(os.path.abspath(path)).startswith(os.path.normcase(os.path.abspath(local)) + os.sep))


def make_private(path: str, *, inherit: bool = False) -> None:
    """Windows: give `path` the ACL a 0600 file has elsewhere: this user, SYSTEM and Administrators (by
    SID: group names are localized), nothing inherited from its folder. Windows ignores 0600, so a
    secret written under a custom BRAHMA_HOME would otherwise take that folder's ACL, which may let
    every local user read it. `inherit` (a folder): files created in it get that ACL from the start.
    Raises OSError when the ACL cannot be set. Does nothing elsewhere."""
    global _MY_SID
    if not needs_acl(path):
        return
    try:
        if _MY_SID is None:
            out = subprocess.run([_system32("whoami.exe"), "/user", "/fo", "csv", "/nh"], capture_output=True, text=True,
                                 timeout=30, check=True).stdout
            sid = out.strip().rsplit(",", 1)[-1].strip().strip('"')
            if not sid.startswith("S-1-"):
                raise OSError(f"no SID in whoami's answer {out!r}")
            _MY_SID = sid
        f = "(OI)(CI)F" if inherit else "F"
        subprocess.run([_system32("icacls.exe"), path, "/inheritance:r", "/grant:r", f"*{_MY_SID}:{f}", f"*S-1-5-18:{f}",
                        f"*S-1-5-32-544:{f}"], capture_output=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError) as e:
        raise OSError(f"could not make {path} private to this user (icacls): {e}") from None


if WINDOWS:
    import msvcrt

    # msvcrt.locking locks a byte range from the current position; every caller locks byte 0 of a
    # file that exists only to be locked, so one byte at offset 0 is the whole lock.
    def lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                return
            except OSError as e:
                if e.errno not in (errno.EACCES, errno.EDEADLK):
                    raise              # a bad descriptor or the like: waiting would never end
                time.sleep(0.01)       # held by another process or thread: wait like flock(LOCK_EX)

    def try_lock(fd: int) -> bool:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass                       # not locked (closing the file releases it too)
else:
    import fcntl

    def lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX)

    def try_lock(fd: int) -> bool:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


def replace(src: str, dst: str, wait_s: float = 1.0) -> None:
    """os.replace. On Windows a target that another process has open (a reader of config.json,
    ports.json, settings.json; an antivirus scan) can't be replaced for that moment: retry for `wait_s`."""
    if not WINDOWS:
        os.replace(src, dst)
        return
    t0 = time.monotonic()
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() - t0 > wait_s:
                raise
            time.sleep(0.05)


_PWRITE_LOCK = threading.Lock()


def pwrite(fd: int, data, offset: int) -> int:
    """os.pwrite. Windows has no positional write: seek and write the whole buffer under one lock,
    since threads writing the same fd share its position. Open the fd with O_BINARY there."""
    if not WINDOWS:
        return os.pwrite(fd, data, offset)
    view, n = memoryview(data), 0
    with _PWRITE_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        while n < len(view):
            n += os.write(fd, view[n:])
    return n


def pid_alive(pid: int) -> bool:
    """True if a process with this pid exists (another user's included on POSIX)."""
    if pid <= 0:
        return False
    if not WINDOWS:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ctypes.get_last_error() == 5        # ERROR_ACCESS_DENIED: it exists, someone else's
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == 259                   # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def win_brahma_process(pid: int, k32=None) -> bool:
    """Windows: True if pid is a running process of this user whose image is python or brahma (a stale
    pid file's pid may belong to anything by now). False when it cannot be opened (gone, or another
    user's: access denied) or its name cannot be read. k32 replaces kernel32 in tests."""
    import ctypes
    from ctypes import wintypes
    if k32 is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        k32.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD))
        k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = wintypes.DWORD()                    # passed as objects: argtypes make them pointers
        if not k32.GetExitCodeProcess(h, code) or code.value != 259:       # STILL_ACTIVE
            return False
        buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        if not k32.QueryFullProcessImageNameW(h, 0, buf, size):
            return False
        import ntpath
        name = ntpath.basename(buf.value).lower()
        return "python" in name or "brahma" in name
    finally:
        k32.CloseHandle(h)


def on_stop(loop, fn) -> None:
    """Call fn() in the event loop on SIGINT or SIGTERM. Windows event loops have no
    add_signal_handler; there Ctrl+C (SIGINT) and Ctrl+Break (SIGBREAK) reach a plain signal
    handler, which hands fn to the loop."""
    import signal
    if not WINDOWS:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, fn)
        return
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(fn))
    _stop_callbacks.append(lambda: loop.call_soon_threadsafe(fn))


_stop_callbacks: list = []


def request_stop() -> bool:
    """Ask this process to stop the way SIGTERM does. On macOS and Linux that is SIGTERM to
    ourselves; on Windows, where os.kill would terminate the process at once, it runs the
    handlers on_stop registered. False when there was nothing to run."""
    if not WINDOWS:
        import signal
        os.kill(os.getpid(), signal.SIGTERM)
        return True
    ran = False
    for cb in list(_stop_callbacks):
        try:
            cb()
            ran = True
        except RuntimeError:           # that event loop has closed
            _stop_callbacks.remove(cb)
    return ran


# -- Windows system information (each returns None off Windows or when the call fails) ----------

def available_gb() -> float:
    """Memory the system can hand out now (free and reclaimable), every app counted; infinite where
    it doesn't say."""
    try:
        if WINDOWS:
            return win_memory()[1] / 2**30
        if sys.platform == "darwin":
            out = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(out.split("page size of ")[1].split()[0])
            pages = {ln.split(":")[0].strip(): int(ln.split(":")[1].strip().rstrip("."))
                     for ln in out.splitlines()[1:] if ":" in ln}
            return page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative")) / 2**30
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:")) / 2**20
    except Exception:
        return float("inf")


def win_memory() -> tuple[int, int] | None:
    """(total, available) physical memory in bytes, from GlobalMemoryStatusEx."""
    if not WINDOWS:
        return None
    import ctypes
    from ctypes import wintypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MemoryStatusEx()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        return None
    return int(m.ullTotalPhys), int(m.ullAvailPhys)


def win_registry(key: str, name: str) -> str | None:
    """A string value under HKEY_LOCAL_MACHINE, or None."""
    if not WINDOWS:
        return None
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
            v, _ = winreg.QueryValueEx(k, name)
        return str(v).strip() or None
    except OSError:
        return None


# Windows time zone ids to IANA names: the territory-"001" rows of CLDR's windowsZones.xml for the
# zones most machines use. An id not listed gives no place (the globe then shows no location).
WINDOWS_TZ = {
    "Dateline Standard Time": "Etc/GMT+12", "Hawaiian Standard Time": "Pacific/Honolulu",
    "Alaskan Standard Time": "America/Anchorage", "Pacific Standard Time": "America/Los_Angeles",
    "US Mountain Standard Time": "America/Phoenix", "Mountain Standard Time": "America/Denver",
    "Central America Standard Time": "America/Guatemala", "Central Standard Time": "America/Chicago",
    "Central Standard Time (Mexico)": "America/Mexico_City", "Canada Central Standard Time": "America/Regina",
    "SA Pacific Standard Time": "America/Bogota", "Eastern Standard Time": "America/New_York",
    "US Eastern Standard Time": "America/Indianapolis", "Venezuela Standard Time": "America/Caracas",
    "Atlantic Standard Time": "America/Halifax", "SA Western Standard Time": "America/La_Paz",
    "Pacific SA Standard Time": "America/Santiago", "Newfoundland Standard Time": "America/St_Johns",
    "E. South America Standard Time": "America/Sao_Paulo", "Argentina Standard Time": "America/Buenos_Aires",
    "SA Eastern Standard Time": "America/Cayenne", "Greenland Standard Time": "America/Godthab",
    "Azores Standard Time": "Atlantic/Azores", "UTC": "Etc/UTC", "GMT Standard Time": "Europe/London",
    "Greenwich Standard Time": "Atlantic/Reykjavik", "W. Europe Standard Time": "Europe/Berlin",
    "Central Europe Standard Time": "Europe/Budapest", "Romance Standard Time": "Europe/Paris",
    "Central European Standard Time": "Europe/Warsaw", "W. Central Africa Standard Time": "Africa/Lagos",
    "GTB Standard Time": "Europe/Bucharest", "Middle East Standard Time": "Asia/Beirut",
    "Egypt Standard Time": "Africa/Cairo", "South Africa Standard Time": "Africa/Johannesburg",
    "FLE Standard Time": "Europe/Kiev", "Israel Standard Time": "Asia/Jerusalem",
    "Turkey Standard Time": "Europe/Istanbul", "Arabic Standard Time": "Asia/Baghdad",
    "Arab Standard Time": "Asia/Riyadh", "Russian Standard Time": "Europe/Moscow",
    "E. Africa Standard Time": "Africa/Nairobi", "Iran Standard Time": "Asia/Tehran",
    "Arabian Standard Time": "Asia/Dubai", "Afghanistan Standard Time": "Asia/Kabul",
    "Pakistan Standard Time": "Asia/Karachi", "India Standard Time": "Asia/Calcutta",
    "Sri Lanka Standard Time": "Asia/Colombo", "Nepal Standard Time": "Asia/Katmandu",
    "Bangladesh Standard Time": "Asia/Dhaka", "Myanmar Standard Time": "Asia/Rangoon",
    "SE Asia Standard Time": "Asia/Bangkok", "China Standard Time": "Asia/Shanghai",
    "Singapore Standard Time": "Asia/Singapore", "Taipei Standard Time": "Asia/Taipei",
    "W. Australia Standard Time": "Australia/Perth", "Tokyo Standard Time": "Asia/Tokyo",
    "Korea Standard Time": "Asia/Seoul", "Cen. Australia Standard Time": "Australia/Adelaide",
    "AUS Central Standard Time": "Australia/Darwin", "E. Australia Standard Time": "Australia/Brisbane",
    "AUS Eastern Standard Time": "Australia/Sydney", "Tasmania Standard Time": "Australia/Hobart",
    "West Pacific Standard Time": "Pacific/Port_Moresby", "New Zealand Standard Time": "Pacific/Auckland",
    "Fiji Standard Time": "Pacific/Fiji", "Morocco Standard Time": "Africa/Casablanca",
    "Jordan Standard Time": "Asia/Amman", "Georgian Standard Time": "Asia/Tbilisi",
    "Ekaterinburg Standard Time": "Asia/Yekaterinburg", "N. Central Asia Standard Time": "Asia/Novosibirsk",
    "North Asia Standard Time": "Asia/Krasnoyarsk", "Vladivostok Standard Time": "Asia/Vladivostok",
}


def win_timezone() -> str | None:
    """This machine's time zone as an IANA name, from the Windows time zone id."""
    tz = win_registry(r"SYSTEM\CurrentControlSet\Control\TimeZoneInformation", "TimeZoneKeyName")
    return WINDOWS_TZ.get(tz or "")


def win_read_uncached(path: str, buf) -> int:
    """Read the whole file at `path` into `buf` (a page-aligned mmap, reused per block) with
    FILE_FLAG_NO_BUFFERING, so the read comes from the disk and not the file cache. Returns the
    bytes read. Raises OSError when the file can't be opened that way."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    k32.ReadFile.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN
    h = k32.CreateFileW(path, 0x80000000, 0x1, None, 3, 0x20000000 | 0x08000000, None)
    if h in (None, 0, ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    total, got = 0, wintypes.DWORD()
    try:
        while True:
            if not k32.ReadFile(h, addr, len(buf), ctypes.byref(got), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if got.value == 0:
                return total
            total += got.value
    finally:
        k32.CloseHandle(h)


def win_process_memory() -> tuple[int, int] | None:
    """(peak working set, committed private bytes) of this process, from GetProcessMemoryInfo:
    Windows' counterparts of ru_maxrss and the address space RLIMIT_AS bounds."""
    if not WINDOWS:
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return int(c.PeakWorkingSetSize), int(c.PagefileUsage)
