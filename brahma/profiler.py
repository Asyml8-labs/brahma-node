# SPDX-License-Identifier: AGPL-3.0-only
"""Boot-time self-profiling and the shard capacity coefficient (Section 15).

Fixes applied:
  #10 No torch.cuda call in the timed region; the disk test bypasses the page
      cache (F_NOCACHE on macOS, O_DIRECT on Linux, FILE_FLAG_NO_BUFFERING on
      Windows), uses a larger file and takes the median of several runs.
  #11 RAM size is measured and folded into the coefficient; the NIC test runs
      against a peer when one is given.
"""
from __future__ import annotations

import hashlib
import mmap
import os
import platform
import socket
import statistics
import sys
import time
from dataclasses import asdict, dataclass

try:
    import torch
except ModuleNotFoundError:  # the fingerprint and config logic don't need a GPU lib
    torch = None

from . import hwprobe, osplat

# Raspberry Pi 5 baselines from the design doc (planning values, fix #12).
PI5_CPU_S = 0.15            # 50 x 512x512 FP32 matmul
PI5_DISK_MB_S = 500.0       # sequential read, PCIe NVMe on CM5
PI5_RAM_GB = 16.0


def cpu_benchmark(runs: int = 5) -> float:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    x = torch.randn(512, 512)
    torch.matmul(x, x)                          # warm-up
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        for _ in range(50):
            torch.matmul(x, x)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def _open_uncached(path: str, write: bool) -> int:
    """Open `path` past the page cache: O_DIRECT (Linux), else F_NOCACHE (macOS). When neither
    takes (a file system without O_DIRECT, such as tmpfs), the file is opened buffered and a read
    sets DISK_READ_CACHED."""
    global DISK_READ_CACHED
    flags = (os.O_WRONLY | os.O_CREAT | os.O_TRUNC) if write else os.O_RDONLY
    flags |= getattr(os, "O_BINARY", 0)          # Windows: no newline translation
    direct = getattr(os, "O_DIRECT", 0) if sys.platform.startswith("linux") else 0
    try:
        fd = os.open(path, flags | direct, 0o600)
    except OSError:
        if not direct:
            raise
        fd, direct = os.open(path, flags, 0o600), 0
    nocache = False
    if sys.platform == "darwin":
        import fcntl
        try:
            fcntl.fcntl(fd, 48, 1)              # F_NOCACHE
            nocache = True
        except OSError:
            pass
    if not write and not (direct or nocache):
        DISK_READ_CACHED = True
    return fd


def host_cpu_bench() -> float:
    """One calibration for every node on this host: the conversion from host time to Pi-5 time
    must not depend on how busy the machine was when each node happened to start.

    Measured once (single thread, best of 3) and shared through BRAHMA_HOST_CPU_BENCH."""
    import os as _os
    v = _os.environ.get("BRAHMA_HOST_CPU_BENCH")
    if v:
        return float(v)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        best = min(cpu_benchmark(runs=3) for _ in range(3))
        _os.environ["BRAHMA_HOST_CPU_BENCH"] = f"{best:.5f}"
        return best
    finally:
        torch.set_num_threads(before)


# Set when the disk test could not bypass the cache (FILE_FLAG_NO_BUFFERING, O_DIRECT or F_NOCACHE
# refused) and read through it instead; profile() then reports "disk_read_cached": true next to the
# rate, and the capacity coefficient counts the disk at 1x a Pi 5 at most (a cache hit measures RAM).
DISK_READ_CACHED = False


def _read_all(path: str, buf) -> int:
    """Read the file at `path` through `buf`, bypassing the page cache; returns the bytes read."""
    global DISK_READ_CACHED
    if osplat.WINDOWS:
        try:
            return osplat.win_read_uncached(path, buf)
        except OSError:
            DISK_READ_CACHED = True              # honest fallback: buffered, so likely a cache hit
            with open(path, "rb", buffering=0) as f:
                total = 0
                while n := f.readinto(buf):
                    total += n
                return total
    fd = _open_uncached(path, write=False)
    total = 0
    try:
        while True:
            n = os.readv(fd, [buf])
            if n <= 0:
                break
            total += n
    finally:
        os.close(fd)
    return total


def disk_benchmark(dir_path: str, size_mb: int = 64, runs: int = 3) -> float:
    """Sequential read MB/s with the page cache bypassed (DISK_READ_CACHED says when it could not be)."""
    global DISK_READ_CACHED
    DISK_READ_CACHED = False
    os.makedirs(dir_path, exist_ok=True)
    path = os.path.join(dir_path, f".profile_{os.getpid()}.bin")
    block = 4 * 1024 * 1024
    buf = mmap.mmap(-1, block)                  # page-aligned buffer for O_DIRECT
    buf.write(os.urandom(block))
    try:
        fd = _open_uncached(path, write=True)
        try:
            for _ in range(max(1, size_mb * 1024 * 1024 // block)):
                os.write(fd, buf)
            os.fsync(fd)
        finally:
            os.close(fd)
        rates = []
        for _ in range(runs):
            t0 = time.perf_counter()
            total = _read_all(path, buf)
            rates.append(total / (1024 * 1024) / max(time.perf_counter() - t0, 1e-6))
        return statistics.median(rates)
    finally:
        buf.close()
        if os.path.exists(path):
            os.remove(path)


def ram_gb() -> float:
    b = hwprobe.ram_bytes()
    return b / 2**30 if b else PI5_RAM_GB


@dataclass(frozen=True)
class HostFingerprint:
    """A hashable identity of this host, that the mesh compares to notice when a host is not the
    host it was. The network name is never kept: only its SHA-256, so a fingerprint carries no MAC
    address and no readable network name. Two fingerprints differ when any of the six fields does."""

    app_version: str
    node_version: str
    network_hash: str      # SHA-256 of the network name; the name itself is never stored
    ram_gb: float
    gpu: str
    os_major: str

    @staticmethod
    def hash_network(network_name: str) -> str:
        """SHA-256 hex of a network name. The name is neither returned nor stored."""
        return hashlib.sha256(str(network_name).encode("utf-8")).hexdigest()

    @classmethod
    def of(cls, *, app_version, node_version, network_name, ram_gb, gpu, os_major) -> "HostFingerprint":
        """Build a fingerprint, hashing the network name so the name is never stored."""
        return cls(
            app_version=str(app_version),
            node_version=str(node_version),
            network_hash=cls.hash_network(network_name),
            ram_gb=float(ram_gb),
            gpu=str(gpu),
            os_major=str(os_major),
        )

    @classmethod
    def capture(cls, *, network_name: str = "") -> "HostFingerprint":
        """A fingerprint of this host from measured hardware and the installed version."""
        from . import version

        return cls.of(
            app_version=getattr(version, "__version__", ""),
            node_version=getattr(version, "PROTOCOL", ""),
            network_name=network_name,
            ram_gb=ram_gb(),
            gpu=hardware().get("gpu", ""),
            os_major=_os_major(),
        )

    def as_dict(self) -> dict:
        return asdict(self)

    def changed(self, other: "HostFingerprint") -> bool:
        """True when any field differs from `other`: the host is not the host it was."""
        return self != other

    def changed_fields(self, other: "HostFingerprint") -> list[str]:
        """The fields that differ from `other` (which thing changed), in declaration order."""
        me, theirs = asdict(self), asdict(other)
        return [f for f in me if me[f] != theirs.get(f)]


def _os_major() -> str:
    """The OS major version: the leading number of the platform's version string."""
    v = platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release()
    return v.split(".")[0] or "0"


def _run(cmd: list[str]) -> str:
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return f.read(256).replace(b"\0", b"").decode("utf-8", "replace").strip()
    except OSError:
        return ""


def hardware() -> dict:
    """What this machine is, for the Live view and the Network page: device, CPU, GPU and OS
    names read from the OS (no benchmark, no network). Each field is a short string or absent."""
    out: dict = {"arch": platform.machine()}
    sysname = platform.system()
    if sysname == "Darwin":
        out["device"] = _run(["sysctl", "-n", "hw.model"])            # e.g. Mac16,7
        out["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])  # e.g. Apple M4 Pro
        if out["cpu"].startswith("Apple"):
            out["gpu"] = out["cpu"] + " GPU"
        out["os"] = "macOS " + platform.mac_ver()[0]
    elif sysname == "Linux":
        board = _read("/proc/device-tree/model")                     # Raspberry Pi, Jetson, other SBCs
        dmi = " ".join(x for x in (_read("/sys/class/dmi/id/sys_vendor"),
                                   _read("/sys/class/dmi/id/product_name")) if x)
        out["device"] = board or dmi
        cpu = ""
        for line in _read_lines("/proc/cpuinfo"):
            k, _, v = line.partition(":")
            if k.strip() in ("model name", "Model", "Hardware", "cpu model") and v.strip():
                cpu = v.strip()
                break
        out["cpu"] = cpu or platform.processor()
        osr = dict(l.split("=", 1) for l in _read_lines("/etc/os-release") if "=" in l)
        out["os"] = osr.get("PRETTY_NAME", "Linux").strip('"')
    elif sysname == "Windows":
        out["device"] = " ".join(x for x in (
            osplat.win_registry(r"HARDWARE\DESCRIPTION\System\BIOS", "SystemManufacturer"),
            osplat.win_registry(r"HARDWARE\DESCRIPTION\System\BIOS", "SystemProductName")) if x)
        out["cpu"] = (osplat.win_registry(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                                          "ProcessorNameString") or platform.processor())
        out["os"] = f"Windows {platform.release()} ({platform.version()})"
    else:
        out["cpu"] = platform.processor()
        out["os"] = f"{sysname} {platform.release()}".strip()
    if "gpu" not in out:
        gpu = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]).splitlines()
        if gpu:
            out["gpu"] = gpu[0] + (f" × {len(gpu)}" if len(gpu) > 1 else "")
    return {k: v[:80] for k, v in out.items() if v}


def _read_lines(path: str) -> list[str]:
    try:
        with open(path, errors="replace") as f:
            return f.read(65536).splitlines()
    except OSError:
        return []


def nic_benchmark(peer: tuple[str, int], seconds: float = 1.0) -> float:
    """MB/s pushed to a peer's sink port (see node `--sink-port`)."""
    payload = b"\0" * (1 << 20)
    with socket.create_connection(peer, timeout=2) as s:
        total, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            s.sendall(payload)
            total += len(payload)
    return total / (1024 * 1024) / (time.perf_counter() - t0)


def capacity_coefficient(cpu_s: float, disk_mb_s: float, ram: float, disk_cached: bool = False) -> float:
    """C_shard normalized to a Pi 5 / CM5 = 1.0.

    Doc formula 0.7*cpu + 0.3*disk, extended with RAM (fix #11):
    0.6*cpu + 0.2*disk + 0.2*ram. Disk is capped at 4x so a fast SSD cannot
    mask a weak CPU, and at 1x when the read went through the cache
    (`disk_cached`), which measured RAM rather than the disk.
    """
    cpu = PI5_CPU_S / max(cpu_s, 1e-4)
    disk = min(disk_mb_s / PI5_DISK_MB_S, 1.0 if disk_cached else 4.0)
    mem = ram / PI5_RAM_GB
    return round(0.6 * cpu + 0.2 * disk + 0.2 * mem, 2)


def _kept_disk_read(nvme_dir: str, disk_mb: int) -> float:
    """disk_benchmark's rate for this directory, timed once per machine and day like the thread knee
    (hwprobe.measured), with DISK_READ_CACHED set as it was when it was timed."""
    global DISK_READ_CACHED

    def timed() -> dict:
        rate = disk_benchmark(nvme_dir, size_mb=disk_mb)
        return {"mb_s": rate, "cached": DISK_READ_CACHED}
    read = hwprobe.measured("disk_read", timed, lambda: {"mb_s": PI5_DISK_MB_S, "cached": True},
                            key=f"{os.path.realpath(nvme_dir)}/{disk_mb}", max_age_s=hwprobe.KNEE_MAX_AGE_S,
                            valid=lambda v: isinstance(v, dict) and isinstance(v.get("mb_s"), (int, float))
                            and v["mb_s"] > 0 and isinstance(v.get("cached"), bool))
    DISK_READ_CACHED = read["cached"]
    return float(read["mb_s"])


def profile(nvme_dir: str, disk_mb: int = 64, peer: tuple[str, int] | None = None) -> dict:
    """The node's self-profile. The CPU and disk timings (about 0.6 s and a 64 MB write) are kept per
    machine for a day (hwprobe.measured), so a restart doesn't time them again before it serves."""
    threads = torch.get_num_threads() if torch is not None else 1
    cpu_s = float(hwprobe.measured("cpu_bench", lambda: cpu_benchmark(), lambda: PI5_CPU_S, key=str(threads),
                                   valid=lambda v: isinstance(v, (int, float)) and v > 0,
                                   max_age_s=hwprobe.KNEE_MAX_AGE_S))
    disk = _kept_disk_read(nvme_dir, disk_mb)
    ram = ram_gb()
    out = {
        "machine": platform.machine(), "system": platform.system(),
        "cpu_threads": os.cpu_count(), "cpu_bench_s": round(cpu_s, 4),
        "disk_read_mb_s": round(disk, 1), "ram_gb": round(ram, 1),
        "capacity": capacity_coefficient(cpu_s, disk, ram, DISK_READ_CACHED),
        "hw": hardware(),
    }
    if DISK_READ_CACHED:
        out["disk_read_cached"] = True
    if peer:
        try:
            out["nic_mb_s"] = round(nic_benchmark(peer), 1)
        except OSError as e:
            out["nic_error"] = str(e)
    return out
