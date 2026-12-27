# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for size_report.py."""

import json
import os
import sys
import tempfile
from pathlib import Path
from subprocess import run

import pytest


def create_mock_build_tree(build_dir: Path) -> None:
    """Create a mock build output tree with installers and runtime packs."""
    # Create installers (single files)
    dmg_arm64 = build_dir / "Brahma-1.0.0-macos-arm64.dmg"
    dmg_arm64.write_bytes(b"\x00" * 20 * 1024 * 1024)  # 20 MB
    
    dmg_x86 = build_dir / "Brahma-1.0.0-macos-x86_64.dmg"
    dmg_x86.write_bytes(b"\x00" * 24 * 1024 * 1024)  # 24 MB
    
    exe_x64 = build_dir / "Brahma-1.0.0-windows-x64.exe"
    exe_x64.write_bytes(b"\x00" * 14 * 1024 * 1024)  # 14 MB
    
    appimage_x64 = build_dir / "Brahma-1.0.0-linux-x86_64.AppImage"
    appimage_x64.write_bytes(b"\x00" * 18 * 1024 * 1024)  # 18 MB
    
    appimage_arm64 = build_dir / "Brahma-1.0.0-linux-arm64.AppImage"
    appimage_arm64.write_bytes(b"\x00" * 19 * 1024 * 1024)  # 19 MB
    
    # Create runtime packs (directories with files)
    core_pack_arm64 = build_dir / "core-pack-macos-arm64"
    core_pack_arm64.mkdir()
    for i in range(5):
        (core_pack_arm64 / f"file_{i}.dat").write_bytes(b"\x00" * (40 * 1024 * 1024))
    
    core_pack_x86 = build_dir / "core-pack-macos-x86_64"
    core_pack_x86.mkdir()
    for i in range(6):
        (core_pack_x86 / f"file_{i}.dat").write_bytes(b"\x00" * (35 * 1024 * 1024))
    
    core_pack_win = build_dir / "core-pack-windows-x64"
    core_pack_win.mkdir()
    for i in range(5):
        (core_pack_win / f"file_{i}.dat").write_bytes(b"\x00" * (40 * 1024 * 1024))
    
    core_pack_linux_x64 = build_dir / "core-pack-linux-x86_64"
    core_pack_linux_x64.mkdir()
    for i in range(7):
        (core_pack_linux_x64 / f"file_{i}.dat").write_bytes(b"\x00" * (35 * 1024 * 1024))
    
    core_pack_linux_arm64 = build_dir / "core-pack-linux-arm64"
    core_pack_linux_arm64.mkdir()
    for i in range(7):
        (core_pack_linux_arm64 / f"file_{i}.dat").write_bytes(b"\x00" * (35 * 1024 * 1024))


def create_over_budget_build_tree(build_dir: Path) -> None:
    """Create a mock build output tree with at least one over-budget artifact."""
    # Create an installer that exceeds its budget (25 MB budget, 30 MB file)
    dmg_arm64 = build_dir / "Brahma-1.0.0-macos-arm64.dmg"
    dmg_arm64.write_bytes(b"\x00" * 30 * 1024 * 1024)


def create_budgets_file(budgets_path: Path, over_budget: bool = False) -> None:
    """Create a budgets.toml file."""
    if over_budget:
        budgets_content = """[artifacts]
"Brahma-1.0.0-macos-arm64.dmg" = 26214400  # 25 MB - will be exceeded
"Brahma-1.0.0-macos-x86_64.dmg" = 26214400  # 25 MB
"Brahma-1.0.0-windows-x64.exe" = 15728640  # 15 MB
"Brahma-1.0.0-linux-x86_64.AppImage" = 20971520  # 20 MB
"Brahma-1.0.0-linux-arm64.AppImage" = 20971520  # 20 MB
"core-pack-macos-arm64" = 241172480  # 230 MB - measured-only
"core-pack-macos-x86_64" = 251658240  # 240 MB - measured-only
"core-pack-windows-x64" = 225419264  # 215 MB - measured-only
"core-pack-linux-x86_64" = 293601280  # 280 MB - measured-only
"core-pack-linux-arm64" = 293601280  # 280 MB - measured-only
"""
    else:
        budgets_content = """[artifacts]
"Brahma-1.0.0-macos-arm64.dmg" = 26214400  # 25 MB
"Brahma-1.0.0-macos-x86_64.dmg" = 26214400  # 25 MB
"Brahma-1.0.0-windows-x64.exe" = 15728640  # 15 MB
"Brahma-1.0.0-linux-x86_64.AppImage" = 20971520  # 20 MB
"Brahma-1.0.0-linux-arm64.AppImage" = 20971520  # 20 MB
"core-pack-macos-arm64" = 241172480  # 230 MB - measured-only
"core-pack-macos-x86_64" = 251658240  # 240 MB - measured-only
"core-pack-windows-x64" = 225419264  # 215 MB - measured-only
"core-pack-linux-x86_64" = 293601280  # 280 MB - measured-only
"core-pack-linux-arm64" = 293601280  # 280 MB - measured-only
"""
    budgets_path.write_text(budgets_content)


class TestSizeReport:
    """Tests for size_report.py."""

    def test_valid_json_output_with_required_fields(self, tmp_path: Path) -> None:
        """Test that the tool produces valid JSON with required fields."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        create_mock_build_tree(build_dir)
        
        budgets_path = tmp_path / "budgets.toml"
        create_budgets_file(budgets_path)
        
        output_path = tmp_path / "size-report.json"
        
        # Run the tool
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0, f"Tool failed: {result.stderr}"
        
        # Verify JSON output
        assert output_path.exists()
        with open(output_path) as f:
            report = json.load(f)
        
        assert "artifacts" in report
        assert "generated_at" in report
        
        # Verify each artifact has required fields
        for artifact in report["artifacts"]:
            assert "name" in artifact
            assert "target_triple" in artifact
            assert "compressed_bytes" in artifact
            assert "unpacked_bytes" in artifact
            assert "budget_bytes" in artifact
            assert "contributors" in artifact

    def test_top_20_contributors_sorted_descending(self, tmp_path: Path) -> None:
        """Test that contributors are sorted by size descending and limited to 20."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        # Create a runtime pack with more than 20 files, but small enough to stay under budget
        core_pack = build_dir / "core-pack-macos-arm64"
        core_pack.mkdir()
        for i in range(25):
            (core_pack / f"file_{i}.dat").write_bytes(b"\x00" * (i + 1) * 1024)  # KB instead of MB
        
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"core-pack-macos-arm64" = 241172480  # 230 MB
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        # Run the tool
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        # Find the core-pack-macos-arm64 artifact
        core_pack_artifact = None
        for artifact in report["artifacts"]:
            if artifact["name"] == "core-pack-macos-arm64":
                core_pack_artifact = artifact
                break
        
        assert core_pack_artifact is not None
        
        contributors = core_pack_artifact["contributors"]
        assert len(contributors) <= 20
        
        # Verify sorted descending
        for i in range(len(contributors) - 1):
            assert contributors[i]["bytes"] >= contributors[i + 1]["bytes"]

    def test_non_zero_exit_for_over_budget_artifact(self, tmp_path: Path) -> None:
        """Test that the tool exits non-zero when a budgeted artifact exceeds its budget."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        create_over_budget_build_tree(build_dir)
        
        budgets_path = tmp_path / "budgets.toml"
        create_budgets_file(budgets_path, over_budget=True)
        
        output_path = tmp_path / "size-report.json"
        
        # Run the tool
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode != 0
        assert "exceeds budget" in result.stderr

    def test_zero_exit_for_in_budget_artifacts(self, tmp_path: Path) -> None:
        """Test that the tool exits zero when all budgeted artifacts are within budget."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        create_mock_build_tree(build_dir)
        
        budgets_path = tmp_path / "budgets.toml"
        create_budgets_file(budgets_path)
        
        output_path = tmp_path / "size-report.json"
        
        # Run the tool
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0

    def test_artifacts_without_budget_reported_but_not_failed(self, tmp_path: Path) -> None:
        """Test that artifacts without budgets are reported but don't cause failure."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        # Create an artifact without a budget
        dmg_arm64 = build_dir / "Brahma-1.0.0-macos-arm64.dmg"
        dmg_arm64.write_bytes(b"\x00" * 30 * 1024 * 1024)  # 30 MB, over typical budget
        
        # Create a budgets file without this artifact
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"Brahma-1.0.0-macos-x86_64.dmg" = 26214400  # 25 MB
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        # Run the tool
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        # Should succeed because no budgeted artifacts are over budget
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        # Verify the artifact without budget is still reported
        artifact_names = [a["name"] for a in report["artifacts"]]
        assert "Brahma-1.0.0-macos-arm64.dmg" in artifact_names


class TestSizeReportEdgeCases:
    """Edge case tests for size_report.py."""

    def test_empty_build_directory(self, tmp_path: Path) -> None:
        """Test handling of empty build directory."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        assert report["artifacts"] == []

    def test_unrecognized_artifact_ignored(self, tmp_path: Path) -> None:
        """Test that unrecognized artifacts are ignored."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        # Create a file that doesn't match any target triple pattern
        unknown_file = build_dir / "unknown-artifact.bin"
        unknown_file.write_bytes(b"\x00" * 1024)
        
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        # Unknown artifact should not be in the report
        assert report["artifacts"] == []

    def test_directory_artifact_size_calculation(self, tmp_path: Path) -> None:
        """Test that directory artifacts calculate size correctly."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        # Create a runtime pack with known file sizes
        core_pack = build_dir / "core-pack-macos-arm64"
        core_pack.mkdir()
        (core_pack / "file1.dat").write_bytes(b"\x00" * 100)
        (core_pack / "file2.dat").write_bytes(b"\x00" * 200)
        (core_pack / "file3.dat").write_bytes(b"\x00" * 300)
        
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"core-pack-macos-arm64" = 1000  # 1000 bytes budget
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        core_pack_artifact = None
        for artifact in report["artifacts"]:
            if artifact["name"] == "core-pack-macos-arm64":
                core_pack_artifact = artifact
                break
        
        assert core_pack_artifact is not None
        # Total should be 100 + 200 + 300 = 600 bytes
        assert core_pack_artifact["compressed_bytes"] == 600
        assert core_pack_artifact["unpacked_bytes"] == 600

    def test_contributors_include_directory_names(self, tmp_path: Path) -> None:
        """Test that contributors include directory names when present."""
        build_dir = tmp_path / "build-output"
        build_dir.mkdir()
        
        # Create a runtime pack with subdirectories
        core_pack = build_dir / "core-pack-macos-arm64"
        core_pack.mkdir()
        
        subdir = core_pack / "subdir"
        subdir.mkdir()
        (subdir / "file1.dat").write_bytes(b"\x00" * 500)
        
        (core_pack / "file2.dat").write_bytes(b"\x00" * 300)
        (core_pack / "file3.dat").write_bytes(b"\x00" * 200)
        
        budgets_path = tmp_path / "budgets.toml"
        budgets_content = """[artifacts]
"core-pack-macos-arm64" = 2000
"""
        budgets_path.write_text(budgets_content)
        
        output_path = tmp_path / "size-report.json"
        
        result = run(
            [
                sys.executable,
                "desktop/packaging/size_report.py",
                str(build_dir),
                "--budgets",
                str(budgets_path),
                "--output",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        
        assert result.returncode == 0
        
        with open(output_path) as f:
            report = json.load(f)
        
        core_pack_artifact = None
        for artifact in report["artifacts"]:
            if artifact["name"] == "core-pack-macos-arm64":
                core_pack_artifact = artifact
                break
        
        assert core_pack_artifact is not None
        contributor_names = [c["name"] for c in core_pack_artifact["contributors"]]
        assert "subdir" in contributor_names
        assert "file2.dat" in contributor_names
        assert "file3.dat" in contributor_names
