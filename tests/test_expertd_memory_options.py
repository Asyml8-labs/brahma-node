# SPDX-License-Identifier: AGPL-3.0-only
import shutil
import subprocess
import pytest


def test_memory_options_cargo_tests():
    if shutil.which("cargo") is None:
        pytest.skip("cargo not found")

    result = subprocess.run(
        ["cargo", "test", "--release", "-p", "brahma-dataplane", "--lib", "memory_defaults"],
        cwd="native/",
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    assert "test result: ok" in result.stdout or "test result: ok" in result.stderr
    assert "test expertd::tests::memory_defaults_on_linux_with_thp ... ok" in result.stdout or "test expertd::tests::memory_defaults_on_linux_with_thp ... ok" in result.stderr
    assert "test expertd::tests::memory_defaults_off_when_thp_never ... ok" in result.stdout or "test expertd::tests::memory_defaults_off_when_thp_never ... ok" in result.stderr
    assert "test expertd::tests::memory_defaults_off_on_macos_and_windows ... ok" in result.stdout or "test expertd::tests::memory_defaults_off_on_macos_and_windows ... ok" in result.stderr
    assert "test expertd::tests::memory_defaults_numa_needs_two_nodes ... ok" in result.stdout or "test expertd::tests::memory_defaults_numa_needs_two_nodes ... ok" in result.stderr
