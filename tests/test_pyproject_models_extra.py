# SPDX-License-Identifier: AGPL-3.0-only

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_models_extra_transformers_version_constraints():
    """Verify pyproject.toml allows transformers 5.27 and the versions the locks install, on every computer."""
    pyproject_path = Path("pyproject.toml")
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    with open(pyproject_path, "rb") as f:
        data = tomllib.load(f)

    models_extra = data["project"]["optional-dependencies"].get("models", [])
    assert isinstance(models_extra, list), "models extra must be a list"

    # Collect all transformers entries
    transformers_entries = [entry for entry in models_extra if entry.startswith("transformers")]

    assert len(transformers_entries) == 1, f"Expected one transformers entry, found: {transformers_entries}"
    allowed = Requirement(transformers_entries[0]).specifier
    assert "5.27.1" in allowed and "4.57.6" not in allowed, transformers_entries[0]
    for lock in ("requirements.lock", "requirements-intel-mac.lock"):
        locked = re.search(r"^transformers==(\S+)", Path(lock).read_text(encoding="utf-8"), re.M).group(1)
        assert locked in allowed, f"{lock} installs transformers {locked}, which {transformers_entries[0]} refuses"
