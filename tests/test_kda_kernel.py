# SPDX-License-Identifier: AGPL-3.0-only

import subprocess
import pytest


def test_kda_cargo_tests() -> None:
    """Run KDA kernel tests via cargo."""
    try:
        result = subprocess.run(
            ["cargo", "test", "--release", "-p", "brahma-engine", "--lib", "kda_"],
            cwd="native",
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("cargo not found")

    assert result.returncode == 0, f"cargo test failed: {result.stderr}"
    assert "delta::kda_tests::kda_state_bytes ... ok" in result.stdout
    assert "delta::kda_tests::kda_gates_per_channel ... ok" in result.stdout
