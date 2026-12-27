# SPDX-License-Identifier: AGPL-3.0-only
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYHOST_RS = REPO_ROOT / "desktop" / "src-tauri" / "src" / "pyhost.rs"


def test_pyhost_delegates_libpython_selection():
    """
    Prove pyhost.rs wires pyver::newest_libpython and no longer uses string sort.

    Done when:
    - pyhost.rs contains 'pyver::newest_libpython'
    - pyhost.rs contains no 'found.sort();'
    """
    src = PYHOST_RS.read_text(encoding="utf-8")

    assert "pyver::newest_libpython" in src, (
        "pyhost.rs must call pyver::newest_libpython to select the newest libpython."
    )

    assert "found.sort();" not in src, (
        "pyhost.rs must no longer perform lexicographic sorting of libpython candidates."
    )
