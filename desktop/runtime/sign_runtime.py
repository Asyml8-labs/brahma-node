# SPDX-License-Identifier: AGPL-3.0-only
"""Sign the node runtime's Mach-O files (macOS).

    python3 desktop/runtime/sign_runtime.py IDENTITY [RUNTIME]
    python3 desktop/runtime/sign_runtime.py --check RUNTIME      fail if an executable has no valid signature

Notarization refuses an app with any unsigned binary inside, and Tauri signs only the app's own
executable, so the runtime's ~1,000 libraries and executables (CPython, torch, the native kernels)
are signed here first: Developer ID, hardened runtime, secure timestamp. Executables get
python.entitlements (the set Python apps need under the hardened runtime).

IDENTITY "-" is for a build with no certificate (scripts/build_mac.sh). It signs the executables that have
no signature, ad hoc and without the hardened runtime, and leaves the rest as they are. Linkers sign Apple
silicon programs by themselves but not Intel ones, and macOS's firewall cuts every incoming connection to
an unsigned program, even one on its allowed list: other computers and phones then can't reach the node.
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
    base = ["codesign", "--force", "--sign", identity]
    if identity != "-":
        base += ["--options", "runtime", "--timestamp"]
    if entitlements:
        base += ["--entitlements", str(entitlements)]
    for i in range(0, len(files), BATCH):
        p = subprocess.run(base + files[i:i + BATCH], capture_output=True, text=True)
        if p.returncode:                                   # codesign's per-file chatter only on failure
            sys.exit(p.stderr)


def unsigned(files: list[str]) -> list[str]:
    """The files codesign finds no valid signature on."""
    return [f for f in files if subprocess.run(["codesign", "--verify", "--strict", f], capture_output=True).returncode]


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1:] == ["--check"]:
        sys.exit(__doc__)
    identity = sys.argv[1]
    root = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "src-tauri" / "runtime"
    libs, exes = macho_files(root)
    if not exes:
        sys.exit(f"no executables under {root}: build the runtime first (desktop/runtime/build-runtime.sh)")
    if identity == "-":
        todo = unsigned(exes)
        sign(identity, todo)
        print(f"signed {len(todo)} of {len(exes)} executables ad hoc under {root}")
    elif identity != "--check":
        sign(identity, libs)                               # libraries before what loads them
        sign(identity, exes, HERE / "python.entitlements")
        print(f"signed {len(libs)} libraries and {len(exes)} executables under {root}")
    if bad := unsigned(exes):
        sys.exit("no valid signature: " + ", ".join(bad))


if __name__ == "__main__":
    main()
