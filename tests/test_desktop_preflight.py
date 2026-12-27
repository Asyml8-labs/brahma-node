# SPDX-License-Identifier: AGPL-3.0-only

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_desktop_preflight_compiles_and_passes_all_tests(tmp_path: Path) -> None:
    if shutil.which("rustc") is None:
        pytest.skip("rustc not found")

    repo_root = Path(__file__).resolve().parent.parent
    preflight_path = repo_root / "desktop" / "src-tauri" / "src" / "preflight.rs"

    # Compile with rustc --test
    t_exe = tmp_path / "t"
    result = subprocess.run(
        ["rustc", "--edition", "2021", "--test", str(preflight_path), "-o", str(t_exe)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"rustc failed: {result.stderr}"

    # Run the compiled test binary
    result = subprocess.run([str(t_exe)], capture_output=True, text=True)
    assert result.returncode == 0, f"tests failed: {result.stdout}\n{result.stderr}"
    assert "test result: ok" in result.stdout

    expected_tests = [
        "disk_passes_with_room",
        "disk_fails_with_the_gb_to_free",
        "os_too_old_names_the_minimum",
        "arch_without_a_build_names_it",
        "slow_network_warns_with_minutes",
        "dead_network_says_so",
        "fast_network_is_quiet",
    ]
    for name in expected_tests:
        assert f"test tests::{name} ... ok" in result.stdout


def test_preflight_uses_only_std_or_super() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    preflight_path = repo_root / "desktop" / "src-tauri" / "src" / "preflight.rs"
    lines = preflight_path.read_text().splitlines()
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("use "):
            assert stripped.startswith("use std") or stripped.startswith("use super"), f"Invalid use: {stripped}"
