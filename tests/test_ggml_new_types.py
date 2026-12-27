# SPDX-License-Identifier: AGPL-3.0-only
import shutil
import subprocess
import pytest


def test_ggml_new_types_cargo_test() -> None:
    if shutil.which("cargo") is None:
        pytest.skip("cargo not found")

    result = subprocess.run(
        ["cargo", "test", "--release", "-p", "brahma-ggml-sys", "--lib", "new_weight_types"],
        cwd="native/",
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert result.returncode == 0, f"cargo test failed: {result.stderr}"
    combined = result.stdout + result.stderr
    assert "test result: ok" in combined
    assert "test tests::new_weight_types_quantize_and_dot ... ok" in combined
