#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Generate size reports for Brahma installers and runtime packs."""

import argparse
import json
import os
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import tomllib


# Target triple mappings from artifact names
TARGET_TRIPLES = {
    "macos-arm64": "aarch64-apple-darwin",
    "macos-x86_64": "x86_64-apple-darwin",
    "windows-x64": "x86_64-pc-windows-msvc",
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "linux-arm64": "aarch64-unknown-linux-gnu",
}


def detect_target_triple(name: str) -> str | None:
    """Detect target triple from artifact name."""
    for key, triple in TARGET_TRIPLES.items():
        if key in name.lower():
            return triple
    return None


def get_file_size(path: Path) -> int:
    """Get file size in bytes."""
    return path.stat().st_size


def get_directory_size(path: Path) -> int:
    """Get total size of all files in directory recursively."""
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def get_archive_size(path: Path) -> int:
    """Get compressed size of archive (file size)."""
    return get_file_size(path)


def get_archive_unpacked_size(path: Path) -> int:
    """Get unpacked size of archive."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            return sum(info.file_size for info in zf.infolist())
    elif path.suffix in (".tar", ".gz", ".bz2", ".xz"):
        with tarfile.open(path) as tf:
            return sum(member.size for member in tf.getmembers())
    else:
        # Fallback to file size for unknown formats
        return get_file_size(path)


def get_contributors(path: Path, max_contributors: int = 20) -> list[dict[str, Any]]:
    """Get top contributors (files/directories) by size."""
    if path.is_file():
        return [{"name": path.name, "bytes": path.stat().st_size}]
    
    # For directories, get top-level contributors
    contributors = []
    for item in path.iterdir():
        if item.is_file():
            contributors.append({"name": item.name, "bytes": item.stat().st_size})
        elif item.is_dir():
            dir_size = get_directory_size(item)
            contributors.append({"name": item.name, "bytes": dir_size})
    
    # Sort by size descending and take top N
    contributors.sort(key=lambda x: x["bytes"], reverse=True)
    return contributors[:max_contributors]


def process_artifact(artifact_path: Path, budgets: dict[str, int]) -> dict[str, Any] | None:
    """Process a single artifact and return its report."""
    name = artifact_path.name
    
    # Detect target triple
    target_triple = detect_target_triple(name)
    if target_triple is None:
        return None
    
    # Determine artifact type and measure sizes
    if artifact_path.is_file():
        # Installer or archive
        if artifact_path.suffix == ".dmg":
            compressed_bytes = get_file_size(artifact_path)
            unpacked_bytes = compressed_bytes  # DMG size is typically the same
        elif artifact_path.suffix == ".exe":
            compressed_bytes = get_file_size(artifact_path)
            unpacked_bytes = compressed_bytes  # NSIS installer size
        elif artifact_path.suffix == ".AppImage":
            compressed_bytes = get_file_size(artifact_path)
            unpacked_bytes = compressed_bytes  # AppImage size
        elif artifact_path.suffix == ".zip":
            compressed_bytes = get_archive_size(artifact_path)
            unpacked_bytes = get_archive_unpacked_size(artifact_path)
        elif artifact_path.suffix in (".tar", ".gz", ".bz2", ".xz"):
            compressed_bytes = get_archive_size(artifact_path)
            unpacked_bytes = get_archive_unpacked_size(artifact_path)
        else:
            compressed_bytes = get_file_size(artifact_path)
            unpacked_bytes = compressed_bytes
    elif artifact_path.is_dir():
        # Runtime pack directory
        compressed_bytes = get_directory_size(artifact_path)
        unpacked_bytes = compressed_bytes
    else:
        return None
    
    # Get budget (if defined)
    budget_bytes = budgets.get(name)
    
    # Get contributors
    contributors = get_contributors(artifact_path)
    
    return {
        "name": name,
        "target_triple": target_triple,
        "compressed_bytes": compressed_bytes,
        "unpacked_bytes": unpacked_bytes,
        "budget_bytes": budget_bytes,
        "contributors": contributors,
    }


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate size reports for Brahma artifacts")
    parser.add_argument("build_output", type=Path, help="Path to build output directory")
    parser.add_argument("--budgets", type=Path, default=Path("desktop/packaging/budgets.toml"),
                        help="Path to budgets.toml file")
    parser.add_argument("--output", type=Path, default=Path("size-report.json"),
                        help="Path to output JSON file")
    args = parser.parse_args()
    
    # Load budgets
    with open(args.budgets, "rb") as f:
        budgets_data = tomllib.load(f)
    
    budgets = budgets_data.get("artifacts", {})
    
    # Find all artifacts in build output
    artifacts = []
    for item in args.build_output.iterdir():
        if item.is_file() or item.is_dir():
            artifact_report = process_artifact(item, budgets)
            if artifact_report:
                artifacts.append(artifact_report)
    
    # Generate report
    report = {
        "artifacts": artifacts,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    
    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    
    # Check for budget violations
    for artifact in artifacts:
        budget_bytes = artifact.get("budget_bytes")
        if budget_bytes is not None:
            compressed_bytes = artifact["compressed_bytes"]
            if compressed_bytes > budget_bytes:
                print(f"ERROR: {artifact['name']} exceeds budget: {compressed_bytes} > {budget_bytes}",
                      file=sys.stderr)
                return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
