# SPDX-License-Identifier: AGPL-3.0-only
"""Node settings from measured hardware.

A node's automatic settings come from what this machine measures, never from the name of its OS:
two machines with the same measured hardware get the same settings whatever OS they run. The OS
only picks the reader for a measurement (GlobalMemoryStatusEx on Windows, sysconf elsewhere).
run_node times the knee before the node opens a port (node.prime_thread_knee).

What is measured, and what it sets:

- ram_bytes(): installed RAM, or a cgroup's (a container's) memory limit when lower.
  prefix_cache_default_mb() is 2% of it, 256 to 2048 MB (--prefix-cache-mb), and
  context_default_mb() a quarter of it (--context-mb).
- thread_knee(): the thread count past which one FP32 matmul gets no faster, or the performance
  cores where its speed ignores the thread count (node.compute_threads: --torch-threads 0 and --dense-threads 0). Compute slots, the expert pool,
  the queue limit and --max-sessions 0 use the logical cores (node.host_cores).
- kernels.fp32_placement(): whether the Rust FP32 expert kernel or torch's is faster here
  (kernels.NATIVE_DTYPES).

Timed results are kept per CPU fingerprint (fingerprint()) in BRAHMA_HOME/hwprobe.json
(BRAHMA_HWPROBE_CACHE names another file; empty keeps them in this process only), so a machine
times each probe once. A probe that fails gives the setting it had before these probes, and logs
a warning. All of them together take well under 2 s on a first start.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import threading
import time
from typing import Any, Callable

from . import osplat

log = logging.getLogger("brahma.hwprobe")

_LOCK = threading.RLock()
_MEMO: dict[str, Any] = {}
_FINGERPRINT: str | None = None

PREFIX_CACHE_SHARE = 0.02                 # of RAM
PREFIX_CACHE_MIN_MB, PREFIX_CACHE_MAX_MB = 256.0, 2048.0
CONTEXT_SHARE = 0.25                     # of RAM: the most one chat's keys and values take
PREFIX_CACHE_FALLBACK_MB = 512.0          # RAM unreadable: the default before measured RAM
KNEE_SHARE = 0.95                         # the knee: fewest threads within 5% of the fastest
KNEE_BUDGET_S = 0.8                       # stop adding threads past this (very many cores)
KNEE_TARGET_S = 0.02                      # one-thread matmul of about this long
KNEE_FLAT_SPEEDUP = 1.25                  # fastest under this multiple of one thread: the count did nothing
KNEE_MAX_AGE_S = 86_400.0                 # a kept knee is timed again after a day: a noisy timing lasts a day at most


# -- RAM ------------------------------------------------------------------------------------

def ram_bytes() -> int | None:
    """RAM this process may use, in bytes: the installed RAM, or less where a cgroup (a container's
    memory limit) caps it. None when no reader works."""
    total = None
    try:
        if osplat.WINDOWS:
            mem = osplat.win_memory()
            total = int(mem[0]) if mem else None
        else:
            n = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            total = int(n) if n > 0 else None
    except (OSError, ValueError, AttributeError):
        pass
    limit = cgroup_limit()
    if total and limit:
        return min(total, limit)
    return total or limit


def cgroup_limit(root: str = "/sys/fs/cgroup", membership: str = "/proc/self/cgroup") -> int | None:
    """The lowest memory limit, in bytes, on this process's cgroup or any cgroup above it (v2
    memory.max, v1 memory/memory.limit_in_bytes), or None when there is none. The process's cgroup
    comes from `membership`: in a container without its own cgroup namespace the limit sits on a
    nested cgroup (/docker/<id>) while the root says "max"."""
    rel = {"": "/", "memory": "/"}                        # v2 (""), v1 memory controller
    try:
        with open(membership) as f:
            for line in f:
                _, ctrls, path = line.rstrip("\n").split(":", 2)
                if ctrls == "":
                    rel[""] = path or "/"
                elif "memory" in ctrls.split(","):
                    rel["memory"] = path or "/"
    except (OSError, ValueError):
        pass
    limits = []
    for sub, name in (("", "memory.max"), ("memory", "memory.limit_in_bytes")):
        parts = [p for p in rel[sub].split("/") if p and p != ".."]
        for depth in range(len(parts), -1, -1):           # this cgroup, then each one above it
            path = os.path.join(root, sub, *parts[:depth], name)
            try:
                with open(path) as f:
                    v = f.read().strip()
            except OSError:
                continue
            if v.isdigit() and 0 < int(v) < 1 << 60:      # v1 says "no limit" with a near-2^63 value
                limits.append(int(v))
    return min(limits) if limits else None


def prefix_cache_default_mb(ram: int | None = None) -> float:
    """--prefix-cache-mb's default: 2% of RAM, clamped to 256..2048 MB (512 when RAM can't be read)."""
    ram = ram_bytes() if ram is None else ram
    if not ram:
        log.warning("could not read this machine's RAM; prefix cache default %.0f MB", PREFIX_CACHE_FALLBACK_MB)
        return PREFIX_CACHE_FALLBACK_MB
    mb = ram / 2**20 * PREFIX_CACHE_SHARE
    return float(round(min(PREFIX_CACHE_MAX_MB, max(PREFIX_CACHE_MIN_MB, mb))))


def context_default_mb(ram: int | None = None) -> float:
    """--context-mb's default: a quarter of RAM (0, the model's own limit alone, when RAM can't be read)."""
    ram = ram_bytes() if ram is None else ram
    return float(round((ram or 0) / 2**20 * CONTEXT_SHARE))


# -- the cache of timed results -------------------------------------------------------------

def fingerprint() -> str:
    """This CPU and the code that times it: the CPU's identity (qkern._cpu_id: model, features),
    its logical cores and torch's version. A cached result is used only on the same fingerprint."""
    global _FINGERPRINT
    if _FINGERPRINT is None:
        try:
            import torch

            from . import qkern
            parts = [qkern._cpu_id(), str(os.cpu_count()), torch.__version__]
        except Exception as e:                           # still a key, just a less specific one
            log.warning("CPU fingerprint unreadable (%s: %s)", type(e).__name__, e)
            parts = ["unknown", str(os.cpu_count())]
        _FINGERPRINT = hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]
    return _FINGERPRINT


def cache_path() -> str | None:
    p = os.environ.get("BRAHMA_HWPROBE_CACHE")
    if p is not None:
        return p or None
    return os.path.join(osplat.home(), "hwprobe.json")


def _load(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save(path: str, data: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        osplat.replace(tmp, path)
    except OSError as e:
        log.warning("could not keep hardware measurements in %s: %s", path, e)
        try:
            os.remove(tmp)
        except OSError:
            pass


def measured(name: str, measure: Callable[[], Any], fallback: Callable[[], Any], *, key: str = "",
             valid: Callable[[Any], bool] = lambda v: True, max_age_s: float | None = None) -> Any:
    """measure()'s result for this machine, timed once per fingerprint (and `key`) and kept in
    cache_path(); a kept result older than `max_age_s` (or with an unreadable time) is timed again.
    When measure() raises, fallback()'s value, logged, used for the rest of this process and not
    written to cache_path(), so the next start times it again. Processes that start together take
    turns, so one times and the others read its result."""
    k = f"{name}/{fingerprint()}" + (f"/{key}" if key else "")
    with _LOCK:
        if k in _MEMO:
            return _MEMO[k]
        path = cache_path()
        fd = None
        if path:
            try:
                os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
                fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
                osplat.lock(fd)
            except OSError:
                if fd is not None:
                    os.close(fd)
                fd = None
        try:
            data = _load(path) if path else {}
            hit = data.get(k)
            fresh = max_age_s is None or _age(hit) <= max_age_s
            if isinstance(hit, dict) and "value" in hit and valid(hit["value"]) and fresh:
                _MEMO[k] = hit["value"]
                return hit["value"]
            t0 = time.perf_counter()
            try:
                value = measure()
                if not valid(value):
                    raise ValueError(f"measured {value!r}")
            except Exception as e:                       # a probe must never stop the node
                value = fallback()
                log.warning("%s: measurement failed (%s: %s); using %r", name, type(e).__name__, e, value)
                _MEMO[k] = value
                return value
            log.info("%s: measured %r in %.2f s", name, value, time.perf_counter() - t0)
            if path and not busy():
                data[k] = {"value": value, "at": round(time.time())}
                _save(path, data)
            elif path:
                log.info("%s: the machine was busy while timing; the result is kept for this run only", name)
            _MEMO[k] = value
            return value
        finally:
            if fd is not None:
                osplat.unlock(fd)
                os.close(fd)


def _age(hit: Any) -> float:
    """Seconds since a kept result was timed; infinite when its time is missing or unreadable."""
    try:
        return time.time() - float(hit["at"])
    except (TypeError, KeyError, ValueError):
        return float("inf")


def busy() -> bool:
    """More runnable work than cores over the last minute (os.getloadavg, where the system has
    one): a timing taken then is used for this run but not kept for the next."""
    try:
        return os.getloadavg()[0] > (os.cpu_count() or 1)
    except (AttributeError, OSError):
        return False


def forget() -> None:
    """Drop this process's measured values (tests; a changed cache file)."""
    global _FINGERPRINT
    with _LOCK:
        _MEMO.clear()
        _FINGERPRINT = None


# -- the thread knee ------------------------------------------------------------------------

def _best(fn: Callable[[], Any], runs: int = 3) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def knee(rates: dict[int, float], share: float = KNEE_SHARE) -> int:
    """The fewest threads whose rate is within `share` of the fastest rate measured."""
    top = max(rates.values())
    return min(t for t, r in rates.items() if r >= share * top)


def threads_from_rates(rates: dict[int, float], fallback: Callable[[], int]) -> int:
    """knee(rates), unless the timings cannot tell: fewer than two thread counts timed, or no count
    at least KNEE_FLAT_SPEEDUP times as fast as one thread. A flat curve means the matmul ignored
    the thread setting (macOS: torch's FP32 matmul runs in Accelerate, which threads by itself), not
    that one thread is best, so it gives fallback() (the performance cores) instead of 1."""
    if len(rates) >= 2 and max(rates.values()) >= KNEE_FLAT_SPEEDUP * rates[min(rates)]:
        return knee(rates)
    n = fallback()
    log.info("thread_knee: matmul speed did not follow the thread count (%s); using %d threads",
             ", ".join(f"{t}: {r:.1f}/s" for t, r in sorted(rates.items())), n)
    return n


def measure_thread_rates(max_threads: int, budget_s: float = KNEE_BUDGET_S) -> dict[int, float]:
    """Matmuls per second at 1, 2, ... max_threads torch threads (best of 3 each), one FP32
    matmul sized to take about KNEE_TARGET_S on one thread. Stops early past `budget_s`."""
    import torch
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(0)
        a = torch.randn(256, 256, generator=g)
        t = _best(lambda: torch.mm(a, a))
        n = int(256 * (KNEE_TARGET_S / max(t, 1e-6)) ** (1 / 3)) // 64 * 64
        n = min(1536, max(128, n))
        a, b = torch.randn(n, n, generator=g), torch.randn(n, n, generator=g)
        deadline = time.perf_counter() + budget_s
        rates: dict[int, float] = {}
        for threads in range(1, max(1, max_threads) + 1):
            torch.set_num_threads(threads)
            torch.mm(a, b)                               # warm-up: wakes the pool's threads
            rates[threads] = 1.0 / max(_best(lambda: torch.mm(a, b)), 1e-9)
            if time.perf_counter() > deadline:
                break
        return rates
    finally:
        torch.set_num_threads(old)


def perf_cores_or_all() -> int:
    """The thread count nodes used before the knee was measured: on a Mac the performance cores
    (hw.perflevel0.physicalcpu, Apple Silicon) or else the physical cores (hw.physicalcpu, Intel
    Macs, whose hyperthreads add nothing to a matmul); elsewhere every logical core."""
    sysctl = "/usr/sbin/sysctl"
    if os.path.exists(sysctl):
        for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
            try:
                out = subprocess.run([sysctl, "-n", key], capture_output=True, text=True,
                                     timeout=2).stdout.strip()
                if out:
                    return max(1, int(out))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return max(1, os.cpu_count() or 1)


def thread_knee() -> int:
    """Threads one node computes with: the measured knee of one matmul's speed against its thread
    count. On a CPU with performance and efficiency cores that is about the performance cores; with
    SMT, about the physical cores. Where the timing does not follow the thread count at all (macOS
    Accelerate), the performance cores (threads_from_rates). Timed once per machine (measured())."""
    cores = max(1, os.cpu_count() or 1)
    if cores == 1:
        return 1
    return int(measured("thread_knee", lambda: threads_from_rates(measure_thread_rates(cores), perf_cores_or_all),
                        perf_cores_or_all,
                        valid=lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= cores,
                        max_age_s=KNEE_MAX_AGE_S))
