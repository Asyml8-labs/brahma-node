# SPDX-License-Identifier: AGPL-3.0-only
"""Collect the desktop builds of a release into the files published on dl.mybrahma.com.

    python desktop/scripts/release_assets.py ARTIFACTS OUT --tag v0.5.946b --version 0.5.946

ARTIFACTS holds one folder per build target (desktop-aarch64-apple-darwin, desktop-x86_64-unknown-
linux-gnu, ...), each holding what `tauri build` put under bundle/ (dmg/, appimage/, nsis/, ...),
as the desktop workflow uploads them. OUT receives:

  * a copy of every installer under a name without the version (Mybrahma-macos-arm64.dmg,
    Mybrahma-linux-x86_64.AppImage, Mybrahma-windows-x64-setup.exe, ...). They go to
    https://dl.mybrahma.com/mybrahma/<tag>/ and are copied to .../mybrahma/latest/, so mybrahma.com can
    link to https://dl.mybrahma.com/mybrahma/latest/<name> and always get the newest;
  * SHA256SUMS for all of them;
  * nothing for a target whose node did not start: each target folder needs the smoke.json that
    desktop/scripts/smoke_node.py wrote after starting a node from one of that target's installers,
    passing, and naming the installer by its SHA-256. A target without one is refused, not skipped;
  * latest.json, the updater's manifest (tauri-plugin-updater), when the builds carry updater
    signatures (.sig files, made only when the updater key is set). It goes to
    https://dl.mybrahma.com/mybrahma/latest.json, the endpoint built into the app. The app checks each download
    against the public key built into it, so latest.json needs no signature of its own.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

DOWNLOADS = "https://dl.mybrahma.com/mybrahma"

# target -> [(glob in the target's folder, stable name, updater platform or None)]
# The updater looks for its own installer kind first (linux-x86_64-deb), then for the plain platform: an app
# installed from the .deb, .rpm or .msi can only be updated by another one.
LAYOUT: dict[str, list[tuple[str, str, str | None]]] = {
    "aarch64-apple-darwin": [
        ("dmg/*.dmg", "Mybrahma-macos-arm64.dmg", None),
        ("macos/*.app.tar.gz", "Mybrahma-macos-arm64.app.tar.gz", "darwin-aarch64"),
    ],
    "x86_64-apple-darwin": [
        ("dmg/*.dmg", "Mybrahma-macos-x86_64.dmg", None),
        ("macos/*.app.tar.gz", "Mybrahma-macos-x86_64.app.tar.gz", "darwin-x86_64"),
    ],
    "x86_64-unknown-linux-gnu": [
        ("appimage/*.AppImage", "Mybrahma-linux-x86_64.AppImage", "linux-x86_64"),
        ("deb/*.deb", "Mybrahma-linux-x86_64.deb", "linux-x86_64-deb"),
        ("rpm/*.rpm", "Mybrahma-linux-x86_64.rpm", "linux-x86_64-rpm"),
    ],
    "aarch64-unknown-linux-gnu": [
        ("appimage/*.AppImage", "Mybrahma-linux-arm64.AppImage", "linux-aarch64"),
        ("deb/*.deb", "Mybrahma-linux-arm64.deb", "linux-aarch64-deb"),
        ("rpm/*.rpm", "Mybrahma-linux-arm64.rpm", "linux-aarch64-rpm"),
    ],
    "x86_64-pc-windows-msvc": [
        ("nsis/*-setup.exe", "Mybrahma-windows-x64-setup.exe", "windows-x86_64"),
        ("msi/*.msi", "Mybrahma-windows-x64.msi", "windows-x86_64-msi"),
    ],
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_smoke(target: str, bundle: Path, installers: list[Path], version: str) -> None:
    """The node smoke test (smoke_node.py) passed on one of this target's installers, and the app is `version`:
    an app that reports an older one than latest.json would offer the same update for ever."""
    f = bundle / "smoke.json"
    if not f.is_file():
        raise SystemExit(f"{target}: no smoke.json. Start a node from the packaged app first "
                         "(desktop/scripts/smoke_node.py); not publishing an app whose node was never started.")
    r = json.loads(f.read_text())
    if not r.get("ok"):
        raise SystemExit(f"{target}: the node smoke test failed ({r.get('reason')}); not publishing.")
    if r.get("sha256") not in {sha256(p) for p in installers}:
        raise SystemExit(f"{target}: smoke.json tested {r.get('artifact')}, not one of these installers "
                         f"({', '.join(p.name for p in installers)}); test the build being published.")
    if re.sub(r"[a-z].*$", "", r.get("brahma") or "") != version:
        raise SystemExit(f"{target}: the app is version {r.get('brahma')}, not {version}; bump the version "
                         "(scripts/release.py) and build again.")


def collect(artifacts: Path, out: Path, tag: str, version: str, notes: str = "",
            now: float | None = None) -> dict:
    """Copy and rename the installers; write SHA256SUMS and, with signatures, latest.json.
    Returns {"files": [...], "missing": [...], "latest": dict | None}."""
    out.mkdir(parents=True, exist_ok=True)
    files, missing, platforms = [], [], {}
    for target, entries in LAYOUT.items():
        bundle = artifacts / f"desktop-{target}"
        installers = [f for pattern, _, _ in entries for f in (bundle.glob(pattern) if bundle.is_dir() else [])]
        if installers:
            check_smoke(target, bundle, installers, version)
        for pattern, name, platform in entries:
            found = sorted(bundle.glob(pattern)) if bundle.is_dir() else []
            if not found:
                missing.append(f"{target}: {pattern}")
                continue
            if len(found) > 1:
                raise SystemExit(f"{target}: more than one {pattern}: {[f.name for f in found]}")
            src = found[0]
            shutil.copyfile(src, out / name)
            files.append(name)
            sig = src.with_name(src.name + ".sig")
            if platform and sig.is_file():
                shutil.copyfile(sig, out / (name + ".sig"))
                files.append(name + ".sig")
                platforms[platform] = {
                    "signature": sig.read_text().strip(),
                    "url": f"{DOWNLOADS}/{tag}/{name}",
                }
    sums = "".join(f"{sha256(out / f)}  {f}\n" for f in sorted(files) if not f.endswith(".sig"))
    (out / "SHA256SUMS").write_text(sums)
    latest = None
    if platforms:
        latest = {
            "version": version,
            "notes": notes,
            "pub_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            "platforms": dict(sorted(platforms.items())),
        }
        (out / "latest.json").write_text(json.dumps(latest, indent=2) + "\n")
    return {"files": files, "missing": missing, "latest": latest}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("artifacts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--allow-missing", action="store_true", help="publish what was built (a target failed)")
    a = ap.parse_args(argv)
    r = collect(a.artifacts, a.out, a.tag, a.version, a.notes)
    for f in r["files"]:
        print("  ", f)
    if r["missing"]:
        print("Missing:", *r["missing"], sep="\n  ", file=sys.stderr)
        if not a.allow_missing:
            return 1
    print("latest.json:", "written" if r["latest"] else "not written (no updater signatures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
