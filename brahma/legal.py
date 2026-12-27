# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma's license and copyright facts, written once, and the source offer the license asks for.

The copyright holder is named here and in NOTICE at the top of the repository, nowhere else
(tests/test_legal.py keeps the two equal). When the copyright moves to Asyml8, Inc., change
COPYRIGHT_HOLDER here and the line in NOTICE.

source_info() is what GET /source returns and what the "Source" link on the node's pages points
at (native/dataplane/src/pages.rs draws the link from it, brahma/pages.py hands it over): the repository, the commit this node runs, and the license. The commit comes from, in order:

  1. BRAHMA_SOURCE_COMMIT (and BRAHMA_SOURCE_URL, for a node running a modified copy whose
     source lives somewhere else, for example a fork);
  2. git, when the package runs from a checkout (an editable install, `./install.sh --editable`);
  3. BRAHMA_HOME/source.json, which install.sh writes with `python -m brahma.legal record`.

With none of them, the commit is unknown and the link goes to the repository's main page.

The license facts come from brahma/edition.py. In the enterprise build (scripts/build_enterprise.py)
GET /source reports the commercial license and the commit the build was made from, with no
repository link, and the pages link GET /source itself.

    python -m brahma.legal record SRC OUT    write OUT (source.json) for the checkout at SRC
                                               (also reads SRC/.git-archival.txt when SRC has no .git)
    python -m brahma.legal show              print what GET /source returns
"""
from __future__ import annotations

import functools
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from . import edition

COPYRIGHT_HOLDER = "Sunil Madhu"          # moves to "Asyml8, Inc." once the company is incorporated
COPYRIGHT_YEAR = "2026"
COPYRIGHT = f"Copyright (C) {COPYRIGHT_YEAR} {COPYRIGHT_HOLDER}"

LICENSE_SPDX = edition.LICENSE_SPDX
LICENSE_NAME = edition.LICENSE_NAME
LICENSE_URL = edition.LICENSE_URL
# brahma/ee/ has its own license (brahma/ee/LICENSE.md); its files carry this identifier.
EE_LICENSE_SPDX = "LicenseRef-Brahma-Commercial"

REPOSITORY = edition.REPOSITORY
COMMERCIAL_CONTACT = "hello@asyml8.com"

_SHA = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
_URL = re.compile(r"^https://[A-Za-z0-9.-]+(/[A-Za-z0-9._~%/+-]*)?$")


def _git(root: Path, *args: str) -> str | None:
    try:
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def from_checkout(root: str | Path) -> dict | None:
    """{"commit", "modified"} for a git checkout of Brahma at `root`, or None if it isn't one."""
    root = Path(root)
    if not (root / ".git").exists() or not (root / "brahma" / "legal.py").exists():
        return None
    commit = _git(root, "rev-parse", "HEAD")
    if not commit or not _SHA.match(commit):
        return None
    status = _git(root, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "modified": None if status is None else bool(status)}


def _brahma_home() -> Path:
    from . import osplat                     # %LOCALAPPDATA%\Brahma on Windows (docs/windows.md)
    return Path(osplat.home())


@functools.lru_cache(maxsize=1)
def _discover() -> tuple[str | None, bool | None, str]:
    """(commit, modified, how) found once per process."""
    env = os.environ.get("BRAHMA_SOURCE_COMMIT", "").strip().lower()
    if env:
        return (env if _SHA.match(env) else None), None, "BRAHMA_SOURCE_COMMIT"
    got = from_checkout(Path(__file__).resolve().parent.parent)
    if got:
        return got["commit"], got["modified"], "git"
    try:
        rec = json.loads((_brahma_home() / "source.json").read_text())
    except (OSError, ValueError):
        rec = None
    if isinstance(rec, dict) and isinstance(rec.get("commit"), str) and _SHA.match(rec["commit"]):
        mod = rec.get("modified")
        return rec["commit"], mod if isinstance(mod, bool) else None, "source.json"
    return None, None, "unknown"


def source_info() -> dict:
    """What GET /source returns: where this node's source is, at which commit, under which license."""
    from .version import __version__

    if edition.enterprise():
        return _enterprise_info(__version__)
    commit, modified, how = _discover()
    repo = os.environ.get("BRAHMA_SOURCE_URL", "").strip().rstrip("/")
    custom = bool(repo and _URL.match(repo))
    repo = repo if custom else REPOSITORY
    url = f"{repo}/tree/{commit}" if commit else repo
    return {
        "repository": repo,
        "commit": commit,
        "commit_from": how,
        "modified": modified,
        "url": url,
        "version": __version__,
        "license": LICENSE_SPDX,
        "license_name": LICENSE_NAME,
        "license_url": LICENSE_URL,
        "copyright": COPYRIGHT,
        "enterprise": {"path": "brahma/ee/", "license": EE_LICENSE_SPDX, "note": edition.EE_NOTE},
        "commercial_license": {"contact": COMMERCIAL_CONTACT, "terms": f"{REPOSITORY}/blob/main/COMMERCIAL-LICENSE.md"},
    }


def _enterprise_info(version: str) -> dict:
    """GET /source on an enterprise build: its license and the commit it was built from. No
    repository: the build's source is not public, and the node reads no environment for it."""
    return {
        "variant": "enterprise",
        "commit": edition.BUILD_COMMIT,
        "modified": edition.BUILD_MODIFIED,
        "version": version,
        "license": LICENSE_SPDX,
        "license_name": LICENSE_NAME,
        "license_terms": "LICENSE in the build (draft, for counsel review)",
        "copyright": COPYRIGHT,
        "commercial_license": {"contact": COMMERCIAL_CONTACT},
    }


def _archive_commit(root: Path) -> str | None:
    """Commit from root/.git-archival.txt if present and expanded, else None."""
    try:
        text = (root / ".git-archival.txt").read_text(encoding="utf-8", errors="replace").strip()
    except (OSError, UnicodeError):
        return None
    m = re.match(r"^commit:\s*([0-9a-f]{40})\s*$", text)
    return m.group(1) if m else None


def record(src: str, out: str) -> dict:
    """Write `out` (BRAHMA_HOME/source.json) naming the commit of the checkout at `src`.

    When `src` is a git checkout, the commit comes from git. Otherwise, if .git-archival.txt
    exists and contains an expanded 40-hex commit, that commit is used with modified None.
    Otherwise the commit is unknown and modified is None."""
    got = from_checkout(src)
    if not got:
        commit = _archive_commit(Path(src))
        got = {"commit": commit, "modified": None} if commit else {"commit": None, "modified": None}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out).with_suffix(".tmp")
    tmp.write_text(json.dumps(got) + "\n")
    os.replace(tmp, out)
    return got


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "record":
        got = record(argv[1], argv[2])
        if got["commit"]:
            print(f"source: commit {got['commit']}" + (" (modified)" if got.get("modified") else ""))
        else:
            print("source: commit unknown (no .git in SRC: a copy or download without git history; the Source link will go to the repository's main page)")
        return 0
    if argv == ["show"]:
        print(json.dumps(source_info(), indent=2))
        return 0
    print(__doc__.split("\n\n")[-1], file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
