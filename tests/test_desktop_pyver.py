# SPDX-License-Identifier: AGPL-3.0-only

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_desktop_pyver_compilation_and_pyhost_integration(tmp_path: Path) -> None:
    """Verify pyver.rs compiles and runs tests, and pyhost.rs integrates correctly."""
    # Skip if rustc is not available
    if shutil.which("rustc") is None:
        pytest.skip("rustc not found")

    repo_root = Path(__file__).resolve().parents[1]

    # Locate exactly one pyver.rs beneath repo root
    pyver_rss = list(repo_root.rglob("pyver.rs"))
    assert len(pyver_rss) == 1, f"Expected exactly one pyver.rs, found: {pyver_rss}"
    pyver_rs = pyver_rss[0]

    # Locate exactly one pyhost.rs beneath repo root
    pyhost_rss = list(repo_root.rglob("pyhost.rs"))
    assert len(pyhost_rss) == 1, f"Expected exactly one pyhost.rs, found: {pyhost_rss}"
    pyhost_rs = pyhost_rss[0]

    # Compile pyver.rs with rustc --edition 2021 --test
    out_dir = tmp_path / "compile"
    out_dir.mkdir()
    binary = out_dir / "pyver_tests"

    compile_proc = subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "--test",
            str(pyver_rs),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert compile_proc.returncode == 0, (
        f"rustc compilation failed:\nstdout:\n{compile_proc.stdout}\nstderr:\n{compile_proc.stderr}"
    )

    # Run binary with --list to get test names
    list_proc = subprocess.run(
        [str(binary), "--list"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert list_proc.returncode == 0, (
        f"binary --list failed:\nstdout:\n{list_proc.stdout}\nstderr:\n{list_proc.stderr}"
    )

    # Parse test names: each line is "<name>: test"; extract the name part
    lines = list_proc.stdout.strip().splitlines()
    test_names = []
    for line in lines:
        # Expected format: "<name>: test" (e.g., "tests::ignores_the_stable_abi_stub_and_others: test")
        if ": test" in line:
            name_part = line.split(": test", 1)[0]
            test_names.append(name_part)

    # Skip summary lines like "4 tests, 0 benchmarks"
    test_names = [name for name in test_names if name and not name.isdigit() and "tests, 0 benchmarks" not in name]

    assert len(test_names) > 0, f"No test names found in --list output:\n{list_proc.stdout}"

    # Run the binary normally
    run_proc = subprocess.run(
        [str(binary)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run_proc.returncode == 0, (
        f"binary execution failed:\nstdout:\n{run_proc.stdout}\nstderr:\n{run_proc.stderr}"
    )

    # Assert 'test result: ok' in stdout
    assert "test result: ok" in run_proc.stdout, (
        f"Expected 'test result: ok' in output:\n{run_proc.stdout}"
    )

    # Assert each test name appears with '... ok'
    ok_lines = [line for line in run_proc.stdout.splitlines() if " ... ok" in line]
    ok_test_names = []
    for line in ok_lines:
        if line.startswith("test ") and " ... ok" in line:
            name_part = line[len("test ") :].split(" ... ok")[0]
            ok_test_names.append(name_part)

    assert set(test_names) == set(ok_test_names), (
        f"Mismatch between listed tests and passed tests:\n"
        f"listed: {test_names}\n"
        f"passed: {ok_test_names}\n"
        f"stdout:\n{run_proc.stdout}"
    )

    # Assert pyhost.rs contains 'pyver::newest_libpython' and lacks 'found.sort();'
    pyhost_content = pyhost_rs.read_text(encoding="utf-8")
    assert "pyver::newest_libpython" in pyhost_content, (
        f"pyhost.rs missing 'pyver::newest_libpython'\nContent:\n{pyhost_content}"
    )
    assert "found.sort();" not in pyhost_content, (
        f"pyhost.rs unexpectedly contains 'found.sort();'\nContent:\n{pyhost_content}"
    )
