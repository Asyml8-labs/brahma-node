# SPDX-License-Identifier: AGPL-3.0-only
"""The device profile a node reports at activation, pairing and on heartbeat.

Fields and bounds are docs/mybrahma-api.md, "Device profile". The mothership computes the capability score
and tier from it itself (a score from the client is never accepted; tests/mybrahma_mock.py mirrors it):

    score = 0.5*cpu + 0.15*disk + 0.15*ram + 0.1*accel + 0.1*net
    cpu   = min(0.15 / cpu_bench_s, 16)        disk = min(disk_read_mb_s / 500, 4)
    ram   = min(ram_gb / 16, 4)                accel = min(accel_mem_gb / 16, 4) with a GPU or NPU, else 0
    net   = min(up_mbps / 50, 4)
    tier  = gold at >= 4.0, silver from 1.0, else none; none with contribution off, and on iOS and iPadOS

Local IP addresses are never collected.
"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys

STRINGS = ("os", "os_version", "device", "arch", "cpu", "gpu", "npu", "tz")
BOUNDS = {"cores": (1, 1024), "threads": (1, 4096), "ram_gb": (0, 4096), "accel_mem_gb": (0, 4096),
          "disk_free_gb": (0, 10**6), "cpu_bench_s": (0.002, 1000), "disk_read_mb_s": (0, 10**5),
          "down_mbps": (0, 10**5), "up_mbps": (0, 10**5), "rtt_ms": (0, 10**5)}


def platform_name() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform == "win32":
        return "windows"
    return "linux"


def clean(p: dict) -> dict:
    """The profile as the mothership will store it: known keys, strings cut to 80, numbers clamped."""
    out: dict = {}
    for k, v in (p or {}).items():
        if k in STRINGS and isinstance(v, str) and v.strip():
            out[k] = v.strip()[:80]
        elif k in BOUNDS and isinstance(v, (int, float)) and not isinstance(v, bool) and v == v:
            lo, hi = BOUNDS[k]
            out[k] = min(max(v, lo), hi)
        elif k == "battery" and isinstance(v, bool):
            out[k] = v
    return out


def changed(old: dict, new: dict) -> dict:
    """The fields of `new` that differ from `old` (a heartbeat sends changed fields only). Benchmarks and
    speeds count as changed when they move more than 10%."""
    out = {}
    for k, v in new.items():
        o = old.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(o, (int, float)) and o:
            if abs(v - o) / abs(o) > 0.10:
                out[k] = v
        elif v != o:
            out[k] = v
    return out


# -- measuring --------------------------------------------------------------------------------------

def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def battery_powered() -> bool | None:
    try:
        if sys.platform.startswith("linux"):
            base = "/sys/class/power_supply"
            for name in os.listdir(base) if os.path.isdir(base) else []:
                with open(os.path.join(base, name, "type")) as f:
                    if f.read().strip() == "Battery":
                        return True
            return False
        if sys.platform == "darwin":
            out = _run(["pmset", "-g", "batt"])
            return "InternalBattery" in out if out else None
        if sys.platform == "win32":
            import ctypes

            class SPS(ctypes.Structure):
                _fields_ = [("ACLineStatus", ctypes.c_byte), ("BatteryFlag", ctypes.c_byte),
                            ("BatteryLifePercent", ctypes.c_byte), ("SystemStatusFlag", ctypes.c_byte),
                            ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
            s = SPS()
            if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
                return (s.BatteryFlag & 0xFF) not in (128, 255)
    except (OSError, AttributeError, ValueError):
        pass
    return None


def physical_cores() -> int | None:
    if sys.platform == "darwin":
        v = _run(["sysctl", "-n", "hw.physicalcpu"])
        return int(v) if v.isdigit() else None
    if sys.platform.startswith("linux"):
        try:
            pairs = set()
            phys = core = None
            with open("/proc/cpuinfo") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    k = k.strip()
                    if k == "physical id":
                        phys = v.strip()
                    elif k == "core id":
                        core = v.strip()
                    elif not line.strip() and core is not None:
                        pairs.add((phys, core))
                        phys = core = None
            if core is not None:
                pairs.add((phys, core))
            return len(pairs) or None
        except OSError:
            return None
    return None


def accelerator(hw: dict, ram: float) -> dict:
    out = {}
    if hw.get("gpu"):
        out["gpu"] = hw["gpu"]
    mem = _run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]).splitlines()
    try:
        if mem:
            out["accel_mem_gb"] = round(sum(float(m) for m in mem) / 1024, 1)
    except ValueError:
        pass
    if "accel_mem_gb" not in out and str(hw.get("cpu", "")).startswith("Apple") and ram:
        out["accel_mem_gb"] = round(ram * 0.75, 1)       # unified memory: macOS lets the GPU wire about 3/4
    return out


def os_fields() -> dict:
    if sys.platform == "darwin":
        return {"os": "macOS", "os_version": platform.mac_ver()[0]}
    if sys.platform == "win32":
        return {"os": "Windows", "os_version": platform.version()}
    return {"os": "Linux", "os_version": platform.release()}


def collect(home: str, benchmarks: bool = True) -> dict:
    """This machine's profile. `benchmarks` runs the CPU and disk benchmarks (a few seconds)."""
    from .. import profiler
    from ..netmap import geo_off, system_timezone
    hw = profiler.hardware()
    ram = round(profiler.ram_gb(), 1)
    p = {**os_fields(), "device": hw.get("device") or platform.node(), "arch": hw.get("arch") or platform.machine(),
         "cpu": hw.get("cpu"), "threads": os.cpu_count() or 1, "ram_gb": ram, **accelerator(hw, ram)}
    p["cores"] = physical_cores() or p["threads"]
    try:
        p["disk_free_gb"] = round(shutil.disk_usage(home).free / 2**30, 1)
    except OSError:
        pass
    bat = battery_powered()
    if bat is not None:
        p["battery"] = bat
    # with location off the word "off" goes in the timezone's place: a field left out would keep the zone,
    # and so the city, that the mothership has from before
    tz = "off" if geo_off() else system_timezone()
    if tz:
        p["tz"] = tz
    if benchmarks:
        p["cpu_bench_s"] = round(profiler.cpu_benchmark(), 4)
        try:
            p["disk_read_mb_s"] = round(profiler.disk_benchmark(os.path.join(home, "data"), size_mb=64), 1)
        except OSError:
            pass
    return clean(p)
