# SPDX-License-Identifier: AGPL-3.0-only
"""No file-sync conflict copies ("name 2.py", "result 3.json") are committed.

The working copy can live in a synced folder (iCloud Drive, Dropbox); when two
processes write the same file, the sync client keeps both as "name 2.ext".
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DUP = re.compile(r" \d+(\.[A-Za-z0-9]+)?$")


def test_no_sync_conflict_copies_are_tracked():
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    names = [n for n in out.decode().split("\0") if n]
    dups = [n for n in names if DUP.search(n)]
    assert not dups, f"sync-conflict copies committed: {dups}"
