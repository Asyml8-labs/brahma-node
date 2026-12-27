# SPDX-License-Identifier: AGPL-3.0-only
"""Sign every Mach-O file in the node runtime for notarization (macOS).

    python3 desktop/runtime/sign_runtime.py IDENTITY [RUNTIME]

Notarization refuses an app with any unsigned binary inside, and Tauri signs only the app's own
executable, so the runtime's ~1,000 libraries and executables (CPython, torch, the native kernels)
are signed here first: Developer ID, hardened runtime, secure timestamp. Executables get
python.entitlements (the set Python apps need under the hardened runtime). IDENTITY "-" signs
ad hoc, without a timestamp, to try the hardened runtime on a machine with no certificate.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MACHO = {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca"}
BATCH = 200


def macho_files(root: Path) -> tuple[list[str], list[str]]:
    """(libraries, executables) under root; symlinks skipped (their targets are signed)."""
    libs, exes = [], []
    for dirpath, _, names in os.walk(root):
        for n in names:
            p = os.path.join(dirpath, n)
            if os.path.islink(p):
                continue
            try:
                with open(p, "rb") as f:
                    if f.read(4) not in MACHO:
                        continue
            except OSError:
                continue
            (exes if os.access(p, os.X_OK) and not n.endswith((".so", ".dylib")) else libs).append(p)
    return libs, exes


def sign(identity: str, files: list[str], entitlements: Path | None = None) -> None:
    base = ["codesign", "--force", "--options", "runtime", "--sign", identity]
    if identity != "-":
        base.append("--timestamp")
    if entitlements:
        base += ["--entitlements", str(entitlements)]
    for i in range(0, len(files), BATCH):
        p = subprocess.run(base + files[i:i + BATCH], capture_output=True, text=True)
        if p.returncode:                                   # codesign's per-file chatter only on failure
            sys.exit(p.stderr)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    identity = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "src-tauri" / "runtime"
    libs, exes = macho_files(root)
    if not exes:
        sys.exit(f"no executables under {root}: build the runtime first (desktop/runtime/build-runtime.sh)")
    sign(identity, libs)                                   # libraries before what loads them
    sign(identity, exes, HERE / "python.entitlements")
    bad = subprocess.run(["codesign", "--verify", "--strict", *exes[:5]], capture_output=True, text=True)
    if bad.returncode:
        sys.exit(bad.stderr)
    print(f"signed {len(libs)} libraries and {len(exes)} executables under {root}")


if __name__ == "__main__":
    main()
