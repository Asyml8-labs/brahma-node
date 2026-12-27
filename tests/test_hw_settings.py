# SPDX-License-Identifier: AGPL-3.0-only
"""Node settings come from measured hardware only (brahma/hwprobe.py).

The OS picks the reader for a measurement and is never an input to a decision: two machines with
the same measured hardware get the same settings whatever OS they run. Each measured probe falls
back to the setting it had before the probes when it fails, and says so in the log.
"""
import importlib.util
import json
import logging
import os
import platform
import sys
import time
from dataclasses import MISSING, fields
from types import SimpleNamespace

import pytest
import torch

from brahma import config, hfengine, hwprobe, kernels, node, profiler

PLATFORMS = (("darwin", "arm64", "Darwin"), ("linux", "x86_64", "Linux"), ("win32", "AMD64", "Windows"))


@pytest.fixture(autouse=True)
def fresh_measurements():
    hwprobe.forget()
    yield
    hwprobe.forget()


def _as(monkeypatch, plat: str, machine: str, system: str) -> None:
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(platform, "system", lambda: system)


def _fresh_config(monkeypatch):
    """brahma/config.py run again as a new module (the imported one, and every class other modules
    took from it, stay as they are)."""
    name = "brahma._config_under_test"
    spec = importlib.util.spec_from_file_location(name, config.__file__)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "brahma"
    monkeypatch.setitem(sys.modules, name, mod)             # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def _defaults(mod) -> dict:
    return {f.name: f.default for f in fields(mod.NodeConfig) if f.default is not MISSING}


# -- the same measured hardware, any OS name: the same settings ----------------------------

def test_config_defaults_are_the_same_under_every_platform(monkeypatch):
    monkeypatch.setattr(hwprobe, "ram_bytes", lambda: 32 * 2**30)
    seen = []
    for plat in PLATFORMS:
        _as(monkeypatch, *plat)
        mod = _fresh_config(monkeypatch)
        seen.append((_defaults(mod), mod.PERF_FLAGS, mod.PERF_CHOICES))
    assert seen[0] == seen[1] == seen[2]
    d = seen[0][0]
    assert d["prefix_cache_mb"] == 655.0                                          # 2% of 32 GB


@pytest.mark.parametrize("ram_gb,mb", [(2, 256.0), (8, 256.0), (16, 328.0), (64, 1311.0), (128, 2048.0),
                                       (1024, 2048.0)])
def test_prefix_cache_is_two_percent_of_ram_clamped(ram_gb, mb):
    assert hwprobe.prefix_cache_default_mb(ram_gb * 2**30) == mb


def test_one_chat_may_take_a_quarter_of_ram():
    assert hwprobe.context_default_mb(48 * 2**30) == 12288.0


def _sizing_cfg():
    return config.node_config(config.node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1", "--tier", "auto"]))


def test_node_sizing_ignores_the_os_fields_of_the_profile():
    measured = {"cpu_threads": 16, "cpu_bench_s": 0.02, "disk_read_mb_s": 2500.0, "ram_gb": 64.0, "capacity": 9.1}
    out = []
    for plat, machine, system in PLATFORMS:
        prof = {**measured, "machine": machine, "system": system,
                "hw": {"os": f"{system} 1.0", "cpu": "same cpu", "arch": machine}}
        out.append(config.node_sizing(_sizing_cfg(), SimpleNamespace(expert_mb=1.5), prof, lambda: 12))
    assert out[0] == out[1] == out[2]


def test_thread_settings_follow_the_measured_knee_on_every_platform(monkeypatch):
    rates = {t: min(t, 6) * 1.0 for t in range(1, 9)}               # 6 fast cores, then flat
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: dict(rates))
    monkeypatch.setattr(hwprobe, "perf_cores_or_all", lambda: pytest.fail("the knee was measured"))
    got = []
    for plat in PLATFORMS:
        _as(monkeypatch, *plat)
        hwprobe.forget()
        cfg = SimpleNamespace(dense_threads=0, emulate=False, max_sessions=0)
        eng = SimpleNamespace(node=SimpleNamespace(cfg=cfg))
        got.append((node.compute_threads(), node.matmul_threads(), hfengine.prompt_threads(cfg),
                    hfengine.HFEngine.max_sessions(eng), node.host_cores()))
    assert got == [(6, 5, 5, 32, 8)] * 3                # sessions and slots: 4 per logical core


def test_a_low_knee_never_shrinks_slots_pool_or_queue(monkeypatch):
    """Independent experts keep scaling past one matmul's knee: compute slots, the expert pool and
    the queue limit stay on the logical cores."""
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: {t: float(min(t, 4)) for t in range(1, 65)})
    assert node.compute_threads() == 4
    prof = {"cpu_threads": 64, "cpu_bench_s": 0.02, "disk_read_mb_s": 2500.0, "ram_gb": 256.0, "capacity": 20.0}
    cfg = config.node_config(config.node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1", "--tier", "auto", "--no-emulate"]))
    sz = config.node_sizing(cfg, SimpleNamespace(expert_mb=1.5), prof, node.host_cores)
    assert sz["cores"] == 64 and sz["max_queue_depth"] >= 32 * 64


def test_fp32_placement_reads_only_the_timing(monkeypatch):
    fake = SimpleNamespace(__version__="fake")
    for native_faster in (True, False):
        placed = []
        for plat in PLATFORMS:
            _as(monkeypatch, *plat)
            hwprobe.forget()
            own = {"fp16", "bf16", "int8"}
            monkeypatch.setattr(kernels, "NATIVE_DTYPES", own)
            monkeypatch.setattr(kernels, "_MEASURED_DTYPES", own)
            monkeypatch.setattr(kernels, "time_fp32", lambda m, threads=None, f=native_faster: {
                "rows": [1, 128], "torch_ms": [1.0, 2.0], "native_ms": [0.5, 1.0] if f else [2.0, 4.0], "native": f})
            note = kernels.fp32_placement(fake)
            placed.append((frozenset(own), note))
        assert placed[0] == placed[1] == placed[2]
        assert ("fp32" in placed[0][0]) == native_faster


def test_fp32_placement_leaves_a_set_dtype_list_alone(monkeypatch):
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", {"int8"})                # BRAHMA_NATIVE_DTYPES or a test
    monkeypatch.setattr(kernels, "time_fp32", lambda m, threads=None: pytest.fail("timed a set list"))
    assert kernels.fp32_placement(SimpleNamespace(__version__="x")) == "" and kernels.NATIVE_DTYPES == {"int8"}


def test_fp32_ratio_rule():
    """FP32 goes native when the product of the native/torch ratios at 1 and 128 rows is under 1."""
    assert not kernels.fp32_native_faster([0.014, 0.34], [0.084, 3.7])   # M4 Max (kernels.py): torch wins both
    assert kernels.fp32_native_faster([0.05, 1.0], [0.02, 1.5])          # native 2.5x at 1 row, 1.5x slower at 128
    assert not kernels.fp32_native_faster([0.05, 1.0], [0.02, 3.0])


def test_disk_term_is_capped_at_1x_when_the_read_was_cached():
    assert profiler.capacity_coefficient(0.15, 2000.0, 16.0) == round(0.6 + 0.2 * 4.0 + 0.2, 2)
    assert profiler.capacity_coefficient(0.15, 2000.0, 16.0, disk_cached=True) == round(0.6 + 0.2 * 1.0 + 0.2, 2)
    assert profiler.capacity_coefficient(0.15, 250.0, 16.0, disk_cached=True) == round(0.6 + 0.2 * 0.5 + 0.2, 2)


def test_profile_flags_a_cached_read_and_caps_it(monkeypatch, tmp_path):
    def cached_read(path, size_mb=64, runs=3):
        profiler.DISK_READ_CACHED = True
        return 9000.0
    monkeypatch.setattr(profiler, "cpu_benchmark", lambda: 0.15)
    monkeypatch.setattr(profiler, "disk_benchmark", cached_read)
    monkeypatch.setattr(profiler, "ram_gb", lambda: 16.0)
    monkeypatch.setattr(profiler, "hardware", lambda: {})
    monkeypatch.setattr(profiler, "DISK_READ_CACHED", False)
    p = profiler.profile(str(tmp_path))
    assert p["disk_read_cached"] is True and p["capacity"] == round(0.6 + 0.2 + 0.2, 2)


def test_a_restart_reads_the_kept_profile_instead_of_timing_again(monkeypatch, tmp_path):
    """The CPU and disk timings cost a restart about 0.6 s before the node serves: they are kept
    per machine, like the thread knee, with the disk's cached-read flag."""
    def cached_read(path, size_mb=64, runs=3):
        profiler.DISK_READ_CACHED = True
        return 9000.0
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(tmp_path / "hwprobe.json"))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    monkeypatch.setattr(profiler, "cpu_benchmark", lambda: 0.15)
    monkeypatch.setattr(profiler, "disk_benchmark", cached_read)
    monkeypatch.setattr(profiler, "ram_gb", lambda: 16.0)
    monkeypatch.setattr(profiler, "hardware", dict)
    first = profiler.profile(str(tmp_path / "node"))
    hwprobe.forget()                                                      # a new process
    monkeypatch.setattr(profiler, "DISK_READ_CACHED", False)
    monkeypatch.setattr(profiler, "cpu_benchmark", lambda: pytest.fail("CPU timed again"))
    monkeypatch.setattr(profiler, "disk_benchmark", lambda *a, **k: pytest.fail("disk timed again"))
    again = profiler.profile(str(tmp_path / "node"))
    assert again == first and again["disk_read_cached"] is True and again["cpu_bench_s"] == 0.15


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="O_DIRECT is a Linux open flag")
def test_a_refused_direct_open_reads_cached_and_says_so(monkeypatch, tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"x" * 4096)
    real_open = os.open

    def no_direct(path, flags, mode=0o777):
        if flags & os.O_DIRECT:
            raise OSError(22, "Invalid argument")              # tmpfs and some other file systems
        return real_open(path, flags, mode)
    monkeypatch.setattr(os, "open", no_direct)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(profiler, "DISK_READ_CACHED", False)
    os.close(profiler._open_uncached(str(p), write=False))
    assert profiler.DISK_READ_CACHED


# -- the knee -------------------------------------------------------------------------------

@pytest.mark.parametrize("rates,want", [
    ({t: float(min(t, 8)) for t in range(1, 17)}, 8),                     # SMT: flat past the cores
    ({**{t: float(t) for t in range(1, 9)}, **{t: 6.0 for t in range(9, 13)}}, 8),   # E-cores slow it
    ({t: 1.0 for t in range(1, 5)}, 1),                                   # one shared matmul unit
    ({1: 1.0, 2: 1.98, 3: 2.9, 4: 3.6}, 4),
])
def test_knee(rates, want):
    assert hwprobe.knee(rates) == want


@pytest.mark.parametrize("rates", [
    {t: 100.0 for t in range(1, 9)},                                      # macOS Accelerate: every count the same
    {1: 100.0, 2: 101.5, 3: 99.0, 4: 103.0, 5: 98.0, 6: 100.5, 7: 102.0, 8: 99.5},   # ... with timing noise
    {1: 100.0},                                                           # the budget ran out after one count
])
def test_a_flat_thread_curve_gives_the_performance_cores_not_one(monkeypatch, tmp_path, rates):
    """Accelerate ignores torch.set_num_threads, so on a Mac every thread count times the same;
    that says nothing about threads, and must not settle the knee at 1 (or on noise)."""
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(tmp_path / "hwprobe.json"))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: dict(rates))
    monkeypatch.setattr(hwprobe, "perf_cores_or_all", lambda: 6)
    assert hwprobe.thread_knee() == 6
    assert node.compute_threads() == 6
    hwprobe.forget()                                                      # kept: the next start reads it
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: pytest.fail("timed again"))
    assert hwprobe.thread_knee() == 6


def test_a_curve_that_rises_enough_still_gives_its_knee():
    no = lambda: pytest.fail("the curve was not flat")                    # noqa: E731
    assert hwprobe.threads_from_rates({1: 1.0, 2: 1.3, 3: 1.3, 4: 1.3}, no) == 2
    assert hwprobe.threads_from_rates({t: float(min(t, 4)) for t in range(1, 9)}, no) == 4


def test_knee_measurement_is_quick_and_in_range():
    t0 = time.perf_counter()
    rates = hwprobe.measure_thread_rates(os.cpu_count() or 1)
    took = time.perf_counter() - t0
    k = hwprobe.knee(rates)
    assert 1 <= k <= (os.cpu_count() or 1) and took < 2.0, (rates, took)


def test_knee_measurement_restores_the_thread_count():
    before = torch.get_num_threads()
    hwprobe.measure_thread_rates(2, budget_s=0.05)
    assert torch.get_num_threads() == before


# -- each probe falls back to the old default when it fails, and logs it ----------------------

def test_the_knee_is_timed_at_start_and_read_later_without_timing(monkeypatch):
    """run_node times it before its gRPC front starts (prime_thread_knee); prompt_threads at model load
    and matmul_threads then read the kept value and change no thread count."""
    calls = []
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    def rates(n, budget_s=0):
        calls.append(n)
        return {t: float(min(t, 4)) for t in range(1, 9)}
    monkeypatch.setattr(hwprobe, "measure_thread_rates", rates)
    node.prime_thread_knee(SimpleNamespace(emulate=True))
    assert calls == []                                          # emulated nodes never read it
    node.prime_thread_knee(SimpleNamespace(emulate=False))
    assert calls == [8]
    before = torch.get_num_threads()
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: pytest.fail("timed again"))
    assert hfengine.prompt_threads(SimpleNamespace(dense_threads=0, emulate=False)) == 3
    assert node.matmul_threads() == 3 and torch.get_num_threads() == before


def test_run_node_times_the_knee_before_the_server_starts():
    import inspect
    src = inspect.getsource(node.run_node)
    assert src.index("prime_thread_knee(cfg)") < src.index("await front.spawn()")


def test_knee_measurement_restores_the_count_it_found():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        hwprobe.measure_thread_rates(2, budget_s=0.05)
        assert torch.get_num_threads() == 1
    finally:
        torch.set_num_threads(old)


def test_ram_is_capped_by_a_cgroup_limit(monkeypatch, tmp_path):
    v2 = tmp_path / "v2"
    v2.mkdir()
    (v2 / "memory.max").write_text("4294967296\n")
    none = str(tmp_path / "no-membership")
    assert hwprobe.cgroup_limit(str(v2), none) == 4 * 2**30
    (v2 / "memory.max").write_text("max\n")
    assert hwprobe.cgroup_limit(str(v2), none) is None
    v1 = tmp_path / "v1"
    (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")     # v1: no limit
    assert hwprobe.cgroup_limit(str(v1), none) is None
    (v1 / "memory" / "memory.limit_in_bytes").write_text("2147483648\n")
    assert hwprobe.cgroup_limit(str(v1), none) == 2 * 2**30
    assert hwprobe.cgroup_limit(str(tmp_path / "none"), none) is None
    monkeypatch.setattr(hwprobe, "cgroup_limit", lambda: 4 * 2**30)          # a 4 GB container
    assert hwprobe.ram_bytes() <= 4 * 2**30
    assert hwprobe.prefix_cache_default_mb() == 256.0                          # 2% of 4 GB, clamped
    assert profiler.ram_gb() <= 4.0


def test_ram_reads_the_limit_on_a_nested_cgroup_under_an_unlimited_root(tmp_path):
    """A container without its own cgroup namespace: the root says "max", the limit is on the
    process's own cgroup (or one above it), named in /proc/self/cgroup."""
    v2 = tmp_path / "v2"
    (v2 / "system.slice" / "docker-abc.scope").mkdir(parents=True)
    (v2 / "memory.max").write_text("max\n")
    (v2 / "system.slice" / "memory.max").write_text("8589934592\n")
    (v2 / "system.slice" / "docker-abc.scope" / "memory.max").write_text("max\n")
    member = tmp_path / "cgroup"
    member.write_text("0::/system.slice/docker-abc.scope\n")
    assert hwprobe.cgroup_limit(str(v2), str(member)) == 8 * 2**30          # the ancestor's limit
    (v2 / "system.slice" / "docker-abc.scope" / "memory.max").write_text("2147483648\n")
    assert hwprobe.cgroup_limit(str(v2), str(member)) == 2 * 2**30          # the lowest one
    v1 = tmp_path / "v1"
    (v1 / "memory" / "docker" / "abc").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n")
    (v1 / "memory" / "docker" / "abc" / "memory.limit_in_bytes").write_text("1073741824\n")
    member.write_text("12:cpu,cpuacct:/docker/abc\n4:memory:/docker/abc\n")
    assert hwprobe.cgroup_limit(str(v1), str(member)) == 2**30


def test_a_kept_result_with_a_corrupt_time_is_timed_again(monkeypatch, tmp_path):
    path = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(path))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    k = f"probe/{hwprobe.fingerprint()}"
    for at in ("bad", None, [1]):
        path.write_text(json.dumps({k: {"value": 4, "at": at}}))
        hwprobe.forget()
        assert hwprobe.measured("probe", lambda: 7, lambda: 0, max_age_s=60) == 7
        assert json.loads(path.read_text())[k]["value"] == 7


def test_failed_knee_falls_back_to_the_old_core_count(monkeypatch, caplog):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: 1 / 0)
    monkeypatch.setattr(hwprobe, "perf_cores_or_all", lambda: 7)
    with caplog.at_level(logging.WARNING, "brahma.hwprobe"):
        assert node.compute_threads() == 7
    assert "thread_knee: measurement failed (ZeroDivisionError" in caplog.text


def test_old_core_count_without_a_perf_core_reader(monkeypatch):
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert hwprobe.perf_cores_or_all() == 6


def test_failed_fp32_timing_falls_back_to_the_old_placement(monkeypatch, caplog):
    own = {"fp16", "bf16", "int8"}
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", own)
    monkeypatch.setattr(kernels, "_MEASURED_DTYPES", own)
    monkeypatch.setattr(kernels, "time_fp32", lambda m, threads=None: 1 / 0)
    with caplog.at_level(logging.WARNING, "brahma.hwprobe"):
        note = kernels.fp32_placement(SimpleNamespace(__version__="x"))
    assert "fp32_kernel: measurement failed" in caplog.text and note.endswith("(not timed)")
    assert ("fp32" in own) == (sys.platform != "darwin")


def test_unreadable_ram_falls_back_to_512(monkeypatch, caplog):
    monkeypatch.setattr(hwprobe, "ram_bytes", lambda: None)
    with caplog.at_level(logging.WARNING, "brahma.hwprobe"):
        assert hwprobe.prefix_cache_default_mb() == 512.0
    assert "could not read this machine's RAM" in caplog.text
    assert profiler.ram_gb() == profiler.PI5_RAM_GB


def test_ram_is_read_on_this_machine():
    b = hwprobe.ram_bytes()
    assert b and b > 2**28


# -- the cache of timed results ---------------------------------------------------------------

def test_measured_once_per_machine_and_kept(monkeypatch, tmp_path):
    path = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(path))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    calls = []

    def measure():
        calls.append(1)
        return 5
    assert hwprobe.measured("probe", measure, lambda: 1) == 5
    assert hwprobe.measured("probe", measure, lambda: 1) == 5 and len(calls) == 1      # this process
    hwprobe.forget()                                                                    # a new process
    assert hwprobe.measured("probe", measure, lambda: 1) == 5 and len(calls) == 1      # from the file
    data = json.loads(path.read_text())
    (k,) = data
    assert k == f"probe/{hwprobe.fingerprint()}" and data[k]["value"] == 5
    data[k]["value"] = "junk"                                                           # a bad entry
    path.write_text(json.dumps(data))
    hwprobe.forget()
    assert hwprobe.measured("probe", measure, lambda: 1, valid=lambda v: isinstance(v, int)) == 5
    assert len(calls) == 2


def test_a_kept_knee_older_than_a_day_is_timed_again(monkeypatch, tmp_path):
    path = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(path))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: {t: float(min(t, 2)) for t in range(1, 9)})
    assert hwprobe.thread_knee() == 2                           # a noisy timing, kept
    hwprobe.forget()
    monkeypatch.setattr(hwprobe, "measure_thread_rates", lambda n, budget_s=0: {t: float(t) for t in range(1, 9)})
    assert hwprobe.thread_knee() == 2                           # fresh: still the kept value
    data = json.loads(path.read_text())
    (k,) = data
    data[k]["at"] -= hwprobe.KNEE_MAX_AGE_S + 60                # a day and a minute later
    path.write_text(json.dumps(data))
    hwprobe.forget()
    assert hwprobe.thread_knee() == 8                           # timed again
    assert json.loads(path.read_text())[k]["value"] == 8
    # other probes have no age limit
    assert hwprobe.measured("probe", lambda: 1, lambda: 0) == 1
    data = json.loads(path.read_text())
    data[f"probe/{hwprobe.fingerprint()}"]["at"] = 0
    path.write_text(json.dumps(data))
    hwprobe.forget()
    assert hwprobe.measured("probe", lambda: 2, lambda: 0) == 1


def test_another_fingerprint_measures_again(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(tmp_path / "hwprobe.json"))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    assert hwprobe.measured("probe", lambda: 1, lambda: 0) == 1
    hwprobe.forget()
    monkeypatch.setattr(hwprobe, "fingerprint", lambda: "another-cpu")
    assert hwprobe.measured("probe", lambda: 2, lambda: 0) == 2


def test_a_busy_machine_keeps_its_timing_for_this_run_only(monkeypatch, tmp_path):
    path = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(path))
    monkeypatch.setattr(hwprobe, "busy", lambda: True)
    assert hwprobe.measured("probe", lambda: 3, lambda: 0) == 3
    assert not path.exists() or "probe" not in path.read_text()


def test_a_failed_measurement_is_not_kept(monkeypatch, tmp_path):
    path = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(path))
    calls = []

    def fail():
        calls.append(1)
        return 1 / 0
    assert hwprobe.measured("probe", fail, lambda: 9) == 9
    assert hwprobe.measured("probe", fail, lambda: 9) == 9 and len(calls) == 1     # this process only
    assert not path.exists() or "probe" not in path.read_text()
    hwprobe.forget()                                                                # the next start
    assert hwprobe.measured("probe", fail, lambda: 9) == 9 and len(calls) == 2


def test_tests_keep_measurements_in_process():
    assert os.environ.get("BRAHMA_HWPROBE_CACHE") == "" and hwprobe.cache_path() is None


def test_malformed_kept_fp32_timing_is_timed_again(monkeypatch, tmp_path):
    """A kept fp32_kernel entry with a "native" flag but broken timing lists is timed again, not
    read (it raised KeyError in the status line, which turned native kernels off)."""
    cache = tmp_path / "hwprobe.json"
    monkeypatch.setenv("BRAHMA_HWPROBE_CACHE", str(cache))
    monkeypatch.setattr(hwprobe, "busy", lambda: False)
    key = f"fp32_kernel/{hwprobe.fingerprint()}/x/t{kernels._threads()}"
    own = {"fp16", "bf16", "int8"}
    monkeypatch.setattr(kernels, "NATIVE_DTYPES", own)
    monkeypatch.setattr(kernels, "_MEASURED_DTYPES", own)
    timed = {"rows": [1, 128], "torch_ms": [1.0, 2.0], "native_ms": [2.0, 4.0], "native": False}
    monkeypatch.setattr(kernels, "time_fp32", lambda m, threads=None: dict(timed))
    for bad in ({"native": True, "torch_ms": []}, {"native": True, "rows": [1], "torch_ms": [1.0]},
                {"native": True, "rows": [1], "torch_ms": ["a"], "native_ms": [1.0]}):
        hwprobe.forget()
        cache.write_text(json.dumps({key: {"value": bad, "at": round(time.time())}}))
        note = kernels.fp32_placement(SimpleNamespace(__version__="x"))
        assert "fp32" not in own and "1 rows 1.0 against 2.0 ms" in note
        assert json.loads(cache.read_text())[key]["value"] == timed
