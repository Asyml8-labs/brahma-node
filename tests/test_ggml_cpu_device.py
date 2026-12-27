# SPDX-License-Identifier: AGPL-3.0-only
"""The ggml-cpu device, exercised through brahma-ggml-sys's Rust tests."""

import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[1] / "native"


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo is not installed")
def test_ggml_cpu_device_cargo_tests():
    result = subprocess.run(
        ["cargo", "test", "--release", "-p", "brahma-ggml-sys", "--lib", "ggml_cpu"],
        cwd=NATIVE,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "test result: ok" in output, output
    for name in (
        "ggml_cpu_is_found_by_name",
        "ggml_cpu_is_never_auto",
        "ggml_cpu_runs_a_small_mul_mat",
    ):
        assert f"test backend::tests::{name} ... ok" in output, output
