# SPDX-License-Identifier: AGPL-3.0-only
"""Test packaging/metadata.toml structure and content."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = ROOT / "packaging" / "metadata.toml"


def test_packaging_metadata_exists_and_valid_toml() -> None:
    """packaging/metadata.toml exists, parses, and contains all required fields."""
    assert METADATA_PATH.exists(), "packaging/metadata.toml must exist"

    with open(METADATA_PATH, "rb") as f:
        data = tomllib.load(f)

    # Required top-level fields
    assert data["display-name"] == "Mybrahma"
    assert data["publisher"] == "Asyml8 Labs"
    assert "short-description" in data
    assert "long-description" in data
    assert data["homepage"] == "https://mybrahma.com/"
    assert "support-url" in data
    assert data["license"] == "LicenseRef-proprietary"
    assert "privacy-policy-url" in data
    assert "categories" in data

    # Per-store IDs
    stores = data["stores"]
    assert stores["macos"] == "com.asyml8.mybrahma"
    assert stores["desktop"] == "com.asyml8.mybrahma"
    assert stores["homebrew"] == "mybrahma"
    assert stores["winget"] == "Asyml8.Mybrahma"
    assert stores["scoop"] == "mybrahma"
    assert stores["flathub"] == "com.asyml8.mybrahma"
    assert stores["snap"] == "mybrahma"
    assert stores["android"] == "ai.brahma.device"
    assert "apple-bundle-id" in stores
