# SPDX-License-Identifier: AGPL-3.0-only

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_models_extra_transformers_version_constraints():
    """Verify pyproject.toml allows transformers 5.27 and the locked version on non-Intel Macs, and <5 on Intel Macs."""
    pyproject_path = Path("pyproject.toml")
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    models_extra = data["project"]["optional-dependencies"].get("models", [])
    assert isinstance(models_extra, list), "models extra must be a list"

    # Collect all transformers entries
    transformers_entries = [entry for entry in models_extra if entry.startswith("transformers")]

    # Exactly two transformers entries expected: one for non-Intel Macs, one for Intel Macs
    assert len(transformers_entries) == 2, f"Expected exactly 2 transformers entries, found: {transformers_entries}"

    # Check non-Intel Mac entry: must allow transformers 5.27 and the locked version, and include the correct marker
    non_intel_mac_entries = [
        entry for entry in transformers_entries
        if "sys_platform != 'darwin' or platform_machine != 'x86_64'" in entry
    ]
    assert len(non_intel_mac_entries) == 1, "Expected exactly one non-Intel Mac transformers entry"
    non_intel_mac_entry = non_intel_mac_entries[0]
    allowed = Requirement(non_intel_mac_entry).specifier
    locked = re.search(r"^transformers==(\S+)", Path("requirements.lock").read_text(encoding="utf-8"), re.M).group(1)
    assert "5.27.1" in allowed and "4.57.6" not in allowed, non_intel_mac_entry
    assert locked in allowed, f"requirements.lock installs transformers {locked}, which {non_intel_mac_entry} refuses"

    # Check Intel Mac entry: must require transformers<5 and include the correct marker
    intel_mac_entries = [
        entry for entry in transformers_entries
        if "sys_platform == 'darwin' and platform_machine == 'x86_64'" in entry
    ]
    assert len(intel_mac_entries) == 1, "Expected exactly one Intel Mac transformers entry"
    intel_mac_entry = intel_mac_entries[0]
    assert ",<5" in intel_mac_entry, f"Intel Mac entry must constrain transformers<5, found: {intel_mac_entry}"
