# SPDX-License-Identifier: AGPL-3.0-only
"""Build the Python runtime the desktop app bundles (docs/desktop.md).

    python desktop/runtime/build_runtime.py                 runtime for this machine, with native kernels
    python desktop/runtime/build_runtime.py --no-native     torch kernels only (no Rust toolchain needed)
    python desktop/runtime/build_runtime.py --out DIR       somewhere else (default desktop/src-tauri/runtime)
    python desktop/runtime/build_runtime.py --starter minicpm5-15b
                                                            with the starter model the app copies on first launch
    python desktop/runtime/build_runtime.py --arch x86_64   an Intel Mac runtime, from an Apple silicon Mac
                                                            (its Python runs under Rosetta to install and check)

desktop/runtime/build-runtime.sh wraps it with the starter model on by default (the macOS DMG workflow).

What it does, the way install.sh and install.ps1 install a node:
  1. downloads the pinned python-build-standalone build for this platform (pins.json) and refuses it
     unless its SHA-256 matches;
  2. installs every dependency from requirements-voice.lock with --require-hashes (CPU torch from the
     PyTorch index on Linux and Windows, as the installers do; on an Intel Mac requirements-intel-mac-voice.lock,
     whose torch is the wheel scripts/intel_mac_torch.py makes, as install.sh does), then Brahma itself without
     dependencies or build isolation;
  3. builds the native (Rust) kernels with the hash-checked maturin from native/maturin.lock and
     installs the wheel, and builds brahma-expertd (the node's gRPC front, which the node will not start
     without) and brahma-hands (computer use, docs/computer-use.md) into the interpreter's own directory,
     where controlclient.find_binary and native/dataplane/src/agents/hands.rs look, unless --no-native
     or no cargo;
  4. with --starter, converts that preset (or copies --starter-from DIR) into runtime/models/<dir>;
  5. adds the tools the connectors run (add_tools): uv, Node.js with npm, the servers of the connectors that are
     always on, and a browser, so that they work on a computer with none of these;
  6. removes what the node never uses (tests, C++ headers, pip, Tk; on Linux, library symbols),
     records the commit (source.json, AGPL section 13), compiles the bytecode of what Brahma imports,
     and writes runtime.json describing what was built.

It builds for the machine it runs on: PyTorch and the native kernels are per platform. CI runs it
once per target (.github/workflows/desktop.yml). Needs uv (https://docs.astral.sh/uv/).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PINS = HERE / "pins.json"
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


INTEL_MAC = "x86_64-apple-darwin"


def host_target(system: str | None = None, machine: str | None = None) -> str:
    """The pins.json key for a platform, e.g. aarch64-apple-darwin."""
    system = (system or platform.system()).lower()
    m = (machine or platform.machine()).lower()
    arch = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}.get(m)
    if arch is None:
        raise SystemExit(f"No Brahma runtime for the CPU type {m!r}.")
    if system == "darwin":
        # Intel Macs: their own torch wheel, from requirements-intel-mac-voice.lock (lock_for)
        return INTEL_MAC if arch == "x86_64" else "aarch64-apple-darwin"
    if system == "linux":
        return f"{arch}-unknown-linux-gnu"
    if system == "windows":
        return f"{arch}-pc-windows-msvc"
    raise SystemExit(f"No Brahma runtime for {system!r}.")


def lock_for(target: str, src: Path) -> Path:
    """The hash-checked lock a target installs from, as in install.sh: requirements-voice.lock (requirements.lock
    plus the voice packages, so the chat's microphone and speaker work), and on Intel Macs their own,
    with their torch wheel and the last onnxruntime built for them (1.23.2)."""
    return src / ("requirements-intel-mac-voice.lock" if target == INTEL_MAC else "requirements-voice.lock")


def cross_target(target: str, machine: str | None = None) -> str | None:
    """The Rust target to build the native kernels for when it is not this machine's (an Intel Mac
    runtime built on Apple silicon), else None."""
    here = host_target(None, machine)
    return target if target != here and "apple-darwin" in target and "apple-darwin" in here else None


def load_pins() -> dict:
    return json.loads(PINS.read_text())


def python_path(runtime: Path, target: str) -> Path:
    if "windows" in target:
        return runtime / "python" / "python.exe"
    return runtime / "python" / "bin" / "python3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, want: str, cache: Path) -> Path:
    """Download url into the cache (once) and return it, or stop if its SHA-256 is not want."""
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / url.rsplit("/", 1)[-1].replace("%2B", "+")
    if not dest.exists() or sha256(dest) != want:
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"==> Downloading {dest.name}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(dest)
    got = sha256(dest)
    if got != want:
        dest.unlink(missing_ok=True)
        raise SystemExit(f"{dest.name} does not match its pinned SHA-256 ({got} != {want}); not using it.")
    return dest


def safe_extract(archive: Path, into: Path) -> None:
    """Unpack a tar.gz, refusing members that would land outside `into` or are device files."""
    root = into.resolve()
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            target = (root / m.name).resolve()
            if root != target and root not in target.parents:
                raise SystemExit(f"{archive.name}: {m.name} would extract outside the runtime")
            if m.isdev():
                raise SystemExit(f"{archive.name}: {m.name} is a device file")
            if m.issym() or m.islnk():
                link = (target.parent / m.linkname).resolve() if m.issym() else (root / m.linkname).resolve()
                if root != link and root not in link.parents:
                    raise SystemExit(f"{archive.name}: {m.name} links outside the runtime")
        t.extractall(root, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(root)


def run(cmd: list, **kw) -> None:
    print("    $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def uv() -> str:
    exe = shutil.which("uv")
    if not exe:
        raise SystemExit("uv is needed: https://docs.astral.sh/uv/ (install.sh installs a pinned one).")
    return exe


def torch_index_args(target: str) -> list[str]:
    """macOS takes torch from PyPI; Linux and Windows take the CPU build (requirements.lock pins
    torch==X+cpu for them), as install.sh and install.ps1 do."""
    if "apple-darwin" in target:
        return []
    return ["--extra-index-url", TORCH_CPU_INDEX, "--index-strategy", "unsafe-best-match"]


def install_brahma(py: Path, target: str, src: Path) -> None:
    lock = lock_for(target, src)
    print(f"==> Installing Brahma's dependencies (hash-checked, {lock.name})", flush=True)
    base = [uv(), "pip", "install", "--quiet", "--python", py, "--break-system-packages"]
    run(base + ["--no-deps", "--require-hashes", *torch_index_args(target), "-r", lock])
    print("==> Installing Brahma", flush=True)
    run(base + ["--no-deps", "--no-build-isolation", "--reinstall-package", "brahma-mesh", src])


def build_native(py: Path, src: Path, cross: str | None = None) -> bool:
    if not shutil.which("cargo"):
        print("==> No cargo: the runtime uses the torch kernels", flush=True)
        return False
    print(f"==> Building the native (Rust) kernels{' for ' + cross if cross else ''}", flush=True)
    if cross and shutil.which("rustup"):
        run(["rustup", "target", "add", cross], cwd=src / "native")     # the toolchain native/ pins
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        venv = tmp / "maturin-venv"
        run([uv(), "venv", "--quiet", "--python", py, venv])
        vpy = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run([uv(), "pip", "install", "--quiet", "--python", vpy, "--require-hashes", "-r", src / "native" / "maturin.lock"])
        maturin = venv / ("Scripts/maturin.exe" if os.name == "nt" else "bin/maturin")
        env = {**os.environ, "PYO3_PYTHON": str(py), "BRAHMA_GGML_CPU": "base"}      # native/ggml-sys/build.rs
        run([maturin, "build", "--quiet", "--release", "-m", src / "native" / "py" / "Cargo.toml",
             "-i", py, *(["--target", cross] if cross else []), "-o", tmp / "wheels"], cwd=src / "native", env=env)
        wheel = next((tmp / "wheels").glob("brahma_native-*.whl"))
        run([uv(), "pip", "install", "--quiet", "--python", py, "--break-system-packages", "--no-deps",
             "--reinstall", wheel])
    check = subprocess.run([str(py), "-I", "-c", "from brahma import _native; ok, msg = _native.self_check(); "
                            "print(msg); raise SystemExit(0 if ok else 1)"], capture_output=True, text=True)
    print("    native kernels:", (check.stdout or check.stderr).strip(), flush=True)
    return check.returncode == 0


def expertd_name(target: str, cpu: str = "base") -> str:
    return ("brahma-expertd" if cpu == "base" else f"brahma-expertd-{cpu}") + (".exe" if "windows" in target else "")


def build_expertd(py: Path, src: Path, target: str, cross: str | None = None) -> bool:
    """brahma-expertd beside the runtime's interpreter (controlclient.find_binary: the interpreter's own directory),
    as install.sh and install.ps1 put it in the virtualenv's bin. The node exits at start without it. Built twice
    (native/ggml-sys/build.rs): `base` runs on every PC and Mac the app supports, and find_binary starts `fast` on
    a processor with newer instructions. Never for the building machine's own: that app crashes on an older one."""
    if not shutil.which("cargo"):
        print("==> No cargo: no brahma-expertd, and a node cannot start without it", flush=True)
        return False
    built = src / "native" / os.environ.get("CARGO_TARGET_DIR", "target")   # cargo resolves a relative one from native/
    built = built / (cross or "") / "release" / expertd_name(target)
    for cpu in ("base",) if target == "x86_64-apple-darwin" else ("base", "fast"):       # Intel Macs stop at AVX2, but for two
        print(f"==> Building brahma-expertd ({cpu}){' for ' + cross if cross else ''}", flush=True)
        run(["cargo", "build", "--quiet", "--release", "-p", "brahma-dataplane", "--bin", "brahma-expertd",
             *(["--target", cross] if cross else [])], cwd=src / "native", env={**os.environ, "BRAHMA_GGML_CPU": cpu})
        if not built.is_file():
            print(f"    no {built}", flush=True)
            return False
        dest = py.parent / expertd_name(target, cpu)
        shutil.copy2(built, dest)
        dest.chmod(0o755)
    return True


def build_hands(py: Path, src: Path, target: str, cross: str | None = None) -> bool:
    """brahma-hands beside the interpreter (agents/hands.rs find_binary): the program that works other apps for
    the chat's agents (docs/computer-use.md). A crate of its own in native/hands, which Linux links to libxkbcommon."""
    if not shutil.which("cargo"):
        return False
    here = src / "native" / "hands"
    exe = "brahma-hands.exe" if "windows" in target else "brahma-hands"
    print(f"==> Building brahma-hands{' for ' + cross if cross else ''}", flush=True)
    run(["cargo", "build", "--quiet", "--release", "--locked", *(["--target", cross] if cross else [])], cwd=here)
    dest = py.parent / exe
    shutil.copy2(here / os.environ.get("CARGO_TARGET_DIR", "target") / (cross or "") / "release" / exe, dest)
    dest.chmod(0o755)
    said = subprocess.run([str(dest)], input='{"id": 1}\n', capture_output=True, text=True, timeout=60)
    if '"id":1' not in said.stdout:              # any answer: a build machine has no desktop to work
        raise SystemExit(f"brahma-hands was built and does not start: {said.stderr[-500:]}")
    return True


def add_vc_runtime(py: Path, target: str) -> None:
    """Microsoft's C++ runtime beside the interpreter. torch and the native kernels load it, a fresh Windows does
    not have it, and the interpreter's own folder is where Windows looks first."""
    if "windows" not in target:
        return
    vswhere = Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    dlls = []
    if vswhere.is_file():
        for part in ("CRT", "OpenMP"):
            found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-find",
                                    rf"VC\Redist\MSVC\*\x64\Microsoft.VC*.{part}\*.dll"],
                                   capture_output=True, text=True, check=True).stdout
            dlls += [Path(line) for line in sorted(found.split("\n")) if line.strip()]
    for dll in dlls:        # sorted by toolset version, so the newest copy of each stays
        shutil.copy2(dll, py.parent / dll.name.lower())
    missing = [n for n in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll") if n not in {d.name.lower() for d in dlls}]
    if missing:
        raise SystemExit(f"No {', '.join(missing)} in Visual Studio's redistributables: the app would not start on a "
                         "fresh Windows. Install the C++ Build Tools with --includeRecommended.")
    print(f"==> Added Microsoft's C++ runtime ({len({d.name.lower() for d in dlls})} files)", flush=True)


# The tools of the connectors, in tools/ beside brahma-expertd, where native/dataplane/src/connectors/bundled.rs
# looks: uv, node, node_modules/ (npm and the npm servers), python/ (the Python servers), browser/, licenses/.
TOOLS = HERE / "tools"          # what is installed into it, each with its lock: servers/ and readability/ (npm), python.in

# Linux: what the browser links that a desktop may lack, copied beside it. NSS also opens the last ones itself.
BROWSER_LIBS = ("libnspr4.so", "libplc4.so", "libplds4.so", "libnss3.so", "libnssutil3.so", "libatk-1.0.so.0",
                "libatk-bridge-2.0.so.0", "libatspi.so.0", "libXcomposite.so.1", "libXdamage.so.1", "libXrandr.so.2",
                "libXrender.so.1", "libXi.so.6", "libasound.so.2",
                "libsoftokn3.so", "libfreebl3.so", "libfreeblpriv3.so",
                "libsqlite3.so.0")                      # libsoftokn3's; a small Ubuntu has none


def unpack(archive: Path, into: Path) -> Path:
    """Unpack a .zip, .whl or tarball and return its one top folder, or `into`."""
    if archive.suffix in (".zip", ".whl"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)          # refuses to leave `into` by itself
            for i in z.infolist():
                if i.external_attr >> 16 & 0o100:
                    (into / i.filename).chmod(0o755)
    else:
        safe_extract(archive, into)
    top = list(into.iterdir())
    return top[0] if len(top) == 1 else into


def add_browser_libs(browser: Path) -> None:
    """Copy BROWSER_LIBS beside the browser and have it look there first."""
    if platform.system() != "Linux":
        return
    listed = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, check=True,
                            env={**os.environ, "PATH": os.environ.get("PATH", "") + ":/sbin:/usr/sbin"}).stdout
    arch = {"x86_64": "x86-64", "aarch64": "AArch64"}[platform.machine()]
    found = {m[1]: m[3] for m in re.finditer(r"^\s*(\S+) \(([^)]*)\) => (\S+)$", listed, re.M) if arch in m[2]}
    beside_nss = Path(found.get("libnss3.so", "/")).resolve().parent
    for name in BROWSER_LIBS:
        at = [p for p in (Path(found.get(name, "/none")), beside_nss / name, beside_nss / "nss" / name) if p.is_file()]
        if not at:
            raise SystemExit(f"{name} is needed to package the browser for Linux: apt-get install libnss3 "
                             "libatk-bridge2.0-0 libxcomposite1 libxdamage1 libxrandr2 libasound2")
        shutil.copy2(at[0].resolve(), browser / name)
    if not shutil.which("patchelf"):
        raise SystemExit("patchelf is needed to package the browser for Linux: apt-get install patchelf")
    for p in [browser / "chrome-headless-shell", *(browser / n for n in BROWSER_LIBS)]:
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", str(p)], check=True)


def add_tools(py: Path, target: str, pins: dict, cache: Path) -> int:
    """Put the connectors' tools beside brahma-expertd. Returns their size in bytes."""
    out, exe = py.parent / "tools", ".exe" if "windows" in target else ""
    print(f"==> Adding uv {pins['uv']['version']}, Node.js {pins['node']['version']} and the connectors' servers", flush=True)
    licenses = out / "licenses"
    licenses.mkdir(parents=True)

    def pinned(what: str, work: str) -> Path:
        pin = pins[what]["targets"][target]
        return unpack(fetch(pin["url"], pin["sha256"], cache), Path(work))

    with tempfile.TemporaryDirectory() as work:
        wheel = pinned("uv", work)
        shutil.copy2(next(wheel.glob(f"*.data/scripts/uv{exe}")), out / f"uv{exe}")
        for f in wheel.glob("*.dist-info/licenses/*"):
            shutil.copy2(f, licenses / f"uv-{f.name}")
    (out / f"uv{exe}").chmod(0o755)
    # The Memory server's package names a licence file and leaves it out
    shutil.copy2(TOOLS / "servers" / "mcp-servers-LICENSE", licenses)
    servers = out / "python"
    run([uv(), "pip", "install", "--quiet", "--python", py, "--no-deps", "--require-hashes", "--only-binary", ":all:",
         "--target", servers, "-r", TOOLS / "python.lock"])
    for scripts in ("bin", "Scripts"):                              # they name this machine's Python
        shutil.rmtree(servers / scripts, ignore_errors=True)
    run([py, "-I", "-m", "compileall", "-q", "--invalidation-mode", "unchecked-hash", servers])
    node = out / f"node{exe}"
    with tempfile.TemporaryDirectory() as work:
        home = pinned("node", work)
        shutil.copy2(home / (f"node{exe}" if exe else "bin/node"), node)
        shutil.copy2(home / "LICENSE", licenses / "node-LICENSE")
        npm = home / ("node_modules" if exe else "lib/node_modules") / "npm"
        # Web Fetch reads pages with Readability.js, and would install it into the app on first use
        for lock, dest in (("servers", out), ("readability", servers / "readabilipy" / "javascript")):
            with tempfile.TemporaryDirectory() as project:
                shutil.copytree(TOOLS / lock, project, dirs_exist_ok=True)
                run([node, npm / "bin" / "npm-cli.js", "ci", "--ignore-scripts", "--omit=dev", "--no-audit", "--no-fund"],
                    cwd=project, env={**os.environ, "PATH": os.pathsep.join([str(out), os.environ.get("PATH", "")])})
                # .bin holds links, which a bundle may not keep
                shutil.copytree(Path(project) / "node_modules", dest / "node_modules", ignore=shutil.ignore_patterns(".bin"))
        shutil.copytree(npm, out / "node_modules" / "npm", ignore=shutil.ignore_patterns("docs", "man"))
    wants = json.loads((out / "node_modules" / "playwright-core" / "browsers.json").read_text())["browsers"]
    wants = next(b["browserVersion"] for b in wants if b["name"] == "chromium-headless-shell")
    if wants != pins["browser"]["version"]:
        raise SystemExit(f"Playwright is made for Chromium {wants}, and pins.json has {pins['browser']['version']}")
    if target in pins["browser"]["targets"]:
        with tempfile.TemporaryDirectory() as work:
            shutil.copytree(pinned("browser", work), out / "browser",       # its own menus, in 100 languages, are never shown
                            ignore=lambda d, names: [n for n in names if d.endswith("locales") and n != "en-US.pak"])
        add_browser_libs(out / "browser")
    return dir_size(out)


# What the node never uses, relative to site-packages. torch's C++ test programs in torch/bin also stop
# linuxdeploy (the AppImage bundler): it resolves every ELF file it finds, and these link against
# libraries by paths it does not follow. torch_shm_manager and protoc in the same folder stay.
# torch/include is the C++ headers for building extensions and torch.compile, which Brahma does neither of;
# pip is unused because the runtime is built and upgraded with uv.
UNUSED = ("torch/bin/test_*", "torch/bin/*Test", "torch/bin/*.ptl", "torch/bin/*.pt", "torch/bin/upgrader_models",
          "torch/test", "torch/include", "pip", "pip-*.dist-info")
TEST_DIRS = ("tests", "test")   # each package's own test suite (sympy, numpy, onnx, networkx, ...)


def site_packages(py: Path) -> Path:
    out = subprocess.run([str(py), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                         capture_output=True, text=True, check=True)
    return Path(out.stdout.strip())


def remove(p: Path) -> int:
    """Delete a file or folder. Returns bytes freed."""
    size = dir_size(p) if p.is_dir() else p.stat().st_size
    shutil.rmtree(p) if p.is_dir() else p.unlink()
    return size


def drop_unused(sp: Path) -> int:
    """Remove from site-packages what the node never uses (UNUSED) and every package's tests.
    Returns bytes freed."""
    freed = sum(remove(p) for pattern in UNUSED for p in sp.glob(pattern) if p.exists())
    for pkg in sp.iterdir():
        if pkg.is_dir() and not pkg.name.endswith((".dist-info", ".libs")):
            for name in TEST_DIRS:
                freed += sum(remove(p) for p in sorted(pkg.rglob(name), key=lambda p: len(p.parts))
                             if p.is_dir() and p.exists())
    return freed


def strip_libraries(sp: Path) -> int:
    """Linux: strip the symbol tables from the shared libraries (torch's alone carries about 85 MB).
    The wheels ship them for debugging, which the app never does. Returns bytes freed.

    Skips wheels that auditwheel repaired (those with a <package>.libs folder, such as numpy): patchelf
    rewrote their libraries, and strip from binutils 2.38 (Ubuntu 22.04) leaves those with load segments
    that are not page-aligned, so they no longer load."""
    if platform.system() != "Linux" or not shutil.which("strip"):
        return 0
    repaired = {d.name.removesuffix(".libs") for d in sp.glob("*.libs") if d.is_dir()}
    freed = 0
    for so in sp.rglob("*.so*"):
        top = so.relative_to(sp).parts[0]
        if top.endswith(".libs") or top in repaired:
            continue
        if so.is_file() and not so.is_symlink():
            before = so.stat().st_size
            if subprocess.run(["strip", "--strip-unneeded", str(so)], capture_output=True).returncode == 0:
                freed += before - so.stat().st_size
    return freed


def link_torchvision(sp: Path) -> None:
    """Linux: let torchvision's libraries find torch's. Their wheels name no path to them, because Python has
    always loaded torch first, but linuxdeploy follows every link and stops the AppImage build at the first
    library it cannot find."""
    folder = sp / "torchvision"
    if platform.system() != "Linux" or not folder.is_dir():
        return
    patchelf = shutil.which("patchelf")
    if not patchelf:
        raise SystemExit("patchelf is needed to package torchvision for Linux: apt-get install patchelf")
    for so in sorted(folder.glob("*.so")):
        subprocess.run([patchelf, "--set-rpath", "$ORIGIN:$ORIGIN/../torchvision.libs:$ORIGIN/../torch/lib", str(so)],
                       check=True)


# What every Linux desktop from 2022 on has. A package once linked the build machine's libtiff.so.5, which Ubuntu
# 24.04 replaced: the build passed, and the camera failed on the person's computer.
SYSTEM_LIBS = {"ld-linux-x86-64.so.2", "ld-linux-aarch64.so.1", "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0",
               "librt.so.1", "libutil.so.1", "libgcc_s.so.1", "libstdc++.so.6",
               "libz.so.1",                                    # Pillow's; manylinux wheels count on it
               "libxkbcommon.so.0",                            # brahma-hands'; the .deb and .rpm depend on it, as GTK does
               "libglib-2.0.so.0", "libgobject-2.0.so.0", "libgio-2.0.so.0", "libdbus-1.so.3", "libudev.so.1",   # the browser's,
               "libX11.so.6", "libXext.so.6", "libXfixes.so.3", "libxcb.so.1", "libgbm.so.1", "libexpat.so.1",   # which GTK links too
               "libcrypt.so.1", "libquadmath.so.0"}            # Python's crypt and torch's Fortran, which Brahma never loads


def check_links(root: Path) -> None:
    """Linux: every library the runtime links is in it or in SYSTEM_LIBS."""
    if platform.system() != "Linux":
        return
    have, need = set(), {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        have.add(p.name)
        with open(p, "rb") as f:
            if p.is_symlink() or f.read(4) != b"\x7fELF":
                continue
        out = subprocess.run(["readelf", "-dW", str(p)], capture_output=True, text=True).stdout
        have.update(re.findall(r"SONAME.*\[(.+?)\]", out))
        for lib in re.findall(r"NEEDED.*\[(.+?)\]", out):
            need.setdefault(os.path.basename(lib), p)
    lost = {lib: p for lib, p in need.items() if lib not in have | SYSTEM_LIBS}
    if lost:
        raise SystemExit("the runtime links libraries that other Linux machines may not have:\n" + "\n".join(
            f"  {lib}: {p.relative_to(root)}" for lib, p in sorted(lost.items())))


# The compiled packages Brahma cannot run without. Checked after the libraries are stripped, because the
# bytecode step below imports Brahma but skips a module that fails to import. The native kernels are absent
# from a --no-native build, so only their absence is allowed.
MUST_IMPORT = ("numpy", "brahma._native")


def check_imports(py: Path) -> None:
    for mod in MUST_IMPORT:
        r = subprocess.run([str(py), "-I", "-c", f"import {mod}"], capture_output=True, text=True)
        absent = f"No module named '{mod}'" in r.stderr
        if r.returncode != 0 and not (mod == "brahma._native" and absent):
            raise SystemExit(f"{mod} no longer imports in the runtime:\n{r.stderr[-2000:]}")


# Imported once at build time so Python writes the bytecode of every module Brahma loads (its own and
# what they import at the top). Modules imported only later (a model family, image generation) compile in
# memory when used. Compiling the whole runtime instead adds about 270 MB, 100 MB of it in the download.
IMPORT_BRAHMA = """
import importlib, pkgutil, brahma
for m in pkgutil.walk_packages(brahma.__path__, "brahma."):
    try:
        importlib.import_module(m.name)
    except Exception:       # a module for another platform or an extra the runtime does not install
        pass
"""


def compile_imported(py: Path, home: Path) -> None:
    subprocess.run([str(py), "-I", "-c", IMPORT_BRAHMA], cwd=home, env={**os.environ, "BRAHMA_HOME": str(home)},
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


# Tk and the programs built on it. The node has no Tk window, and on Linux _tkinter links the Tcl
# library by a path linuxdeploy does not follow, which stops the AppImage build. Globs are relative to
# the runtime's python/ folder and cover the macOS, Linux and Windows layouts.
TK_FILES = (
    "lib/libtcl*", "lib/libtk*", "lib/tcl[0-9]*", "lib/tk[0-9]*", "lib/itcl*", "lib/thread[0-9]*",
    "lib/python3*/tkinter", "lib/python3*/idlelib", "lib/python3*/turtle.py", "lib/python3*/turtledemo",
    "lib/python3*/lib-dynload/_tkinter*",
    "tcl", "Lib/tkinter", "Lib/idlelib", "Lib/turtle.py", "Lib/turtledemo", "DLLs/_tkinter*", "DLLs/tcl*",
    "DLLs/tk*",
)


def drop_tk(runtime: Path) -> int:
    """Remove Tk from the runtime. Returns bytes freed."""
    freed = 0
    for pattern in TK_FILES:
        for p in (runtime / "python").glob(pattern):
            freed += dir_size(p) if p.is_dir() else p.stat().st_size
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    return freed


STARTER_SKIP = ("*.pt", "__pycache__", "*.part")      # old torch.save copies (migrated models), leftovers


def add_starter(py: Path, out: Path, preset: str, source: Path | None, work: Path) -> str:
    """The starter model the app copies into the data directory on first launch (desktop/src-tauri/src/
    models.rs): `preset` converted here (or copied from `source`, a converted copy) into out/models/<dir>.
    Returns <dir>."""
    d = subprocess.run([str(py), "-I", "-c", "import sys; from brahma.cli import PRESETS; print(PRESETS[sys.argv[1]]['dir'])",
                        preset], capture_output=True, text=True)
    if d.returncode:
        raise SystemExit(f"No preset {preset!r}: {d.stderr.strip()[-200:]}")
    name = d.stdout.strip()
    if source is None:
        print(f"==> Starter model: {preset} (download and convert)", flush=True)
        home = work / "home"
        run([py, "-I", "-m", "brahma.cli", "models", "add", preset], cwd=work, env={**os.environ, "BRAHMA_HOME": str(home)})
        source = home / "models" / name
    print(f"==> Starter model: {name} from {source}", flush=True)
    dest = out / "models" / name
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(*STARTER_SKIP), symlinks=False)
    for f in ("arch.json", "dense.safetensors"):
        if not (dest / f).is_file():
            raise SystemExit(f"The starter model is incomplete: no {f} in {source}")
    return name


def dir_size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


MARK = ".brahma-runtime"  # written first into every --out, so a half-built runtime is still ours to delete


def check_out(out: Path, src: Path) -> None:
    """--out is deleted and rebuilt: refuse the checkout, a folder holding it, the home folder, a drive's
    root, and any existing folder this builder did not make (no MARK inside) that holds more than a README."""
    if out == src or out in src.parents or out == Path.home() or out == Path(out.anchor):
        raise SystemExit(f"--out {out} would delete the checkout or your files: name a new folder")
    if out.is_dir() and not (out / MARK).is_file() and any(p.name != "README.md" for p in out.iterdir()):
        raise SystemExit(f"--out {out} holds files that are not a Brahma runtime: name a new folder")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "desktop" / "src-tauri" / "runtime")
    ap.add_argument("--source", type=Path, default=ROOT, help="the Brahma checkout to install")
    ap.add_argument("--no-native", action="store_true", help="skip the Rust kernels")
    ap.add_argument("--require-native", action="store_true", default=os.environ.get("REQUIRE_NATIVE") == "1",
                    help="fail instead of shipping torch kernels only (release builds; REQUIRE_NATIVE=1)")
    ap.add_argument("--arch", choices=["arm64", "aarch64", "x86_64"], default=os.environ.get("ARCH") or None,
                    help="macOS: build for this CPU (x86_64: an Intel Mac runtime from Apple silicon, under "
                         "Rosetta); default this machine's (ARCH)")
    ap.add_argument("--starter", default=os.environ.get("STARTER") or None,
                    help="a preset to include as the starter model (minicpm5-15b); none or unset: no starter")
    ap.add_argument("--starter-from", type=Path, default=os.environ.get("STARTER_FROM") or None,
                    help="a converted copy of the starter to use instead of converting it")
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get("BRAHMA_RUNTIME_CACHE", ROOT / ".build" / "runtime-cache")))
    a = ap.parse_args(argv)

    target = host_target(None, a.arch)
    if a.arch and platform.system() != "Darwin" and target != host_target():
        raise SystemExit("--arch builds another CPU's runtime on a Mac only (Rosetta runs the x86_64 Python).")
    pins = load_pins()
    pin = pins["python"]["targets"].get(target)
    if not pin:
        raise SystemExit(f"No pinned Python for {target} in {PINS}")
    out: Path = a.out.resolve()
    src: Path = a.source.resolve()

    check_out(out, src)
    print(f"==> Brahma runtime for {target} into {out}", flush=True)
    readme = (out / "README.md").read_text() if (out / "README.md").exists() else None
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / MARK).write_text("Built by desktop/runtime/build_runtime.py; rebuilding deletes this folder.\n")
    if readme is not None:
        (out / "README.md").write_text(readme)

    archive = fetch(pin["url"], pin["sha256"], a.cache)
    print(f"==> Unpacking Python {pins['python']['version']}", flush=True)
    safe_extract(archive, out)
    py = python_path(out, target)
    if not py.exists():
        raise SystemExit(f"{archive.name} has no {py.relative_to(out)}")
    # A python-build-standalone install is marked externally managed; this one belongs to the app.
    for marker in out.glob("python/lib/python3*/EXTERNALLY-MANAGED"):
        marker.unlink()

    add_vc_runtime(py, target)
    install_brahma(py, target, src)
    native = False if a.no_native else build_native(py, src, cross_target(target))
    if a.require_native and not native:
        raise SystemExit("The native kernels did not build or failed their check, and --require-native "
                         "(REQUIRE_NATIVE=1) is set: not shipping a runtime without them.")
    expertd = False if a.no_native else build_expertd(py, src, target, cross_target(target))
    if a.require_native and not expertd:
        raise SystemExit("brahma-expertd did not build, and --require-native (REQUIRE_NATIVE=1) is set: "
                         "a node cannot start without it.")
    hands = False if a.no_native else build_hands(py, src, target, cross_target(target))
    if a.require_native and not hands:
        raise SystemExit("brahma-hands did not build, and --require-native (REQUIRE_NATIVE=1) is set: "
                         "an app without it has no computer use.")
    tools = add_tools(py, target, pins, a.cache)
    starter = None
    if a.starter and a.starter != "none":
        with tempfile.TemporaryDirectory() as work:
            starter = add_starter(py, out, a.starter, a.starter_from, Path(work))

    sp = site_packages(py)
    freed = drop_unused(sp) + drop_tk(out) + strip_libraries(sp)
    print(f"==> Removed tests, headers, pip and Tk, and stripped the libraries ({freed / 1e6:.0f} MB)", flush=True)
    link_torchvision(sp)
    check_links(out / "python")
    check_imports(py)
    print("==> Recording the source commit (AGPL section 13)", flush=True)
    run([py, "-I", "-m", "brahma.legal", "record", src, out / "source.json"])

    print("==> Compiling the bytecode of what Brahma imports (the bundle is read-only at run time)", flush=True)
    with tempfile.TemporaryDirectory() as home:
        compile_imported(py, Path(home))
    version = subprocess.run([str(py), "-I", "-c", "from brahma import version; print(version.__version__)"],
                             capture_output=True, text=True, check=True).stdout.strip()
    info = {
        "target": target,
        "python": pins["python"]["version"],
        "python_build": pin["url"].rsplit("/", 1)[-1].replace("%2B", "+"),
        "brahma": version,
        "native_kernels": native,
        "expertd": expertd,
        "hands": hands,
        "tools": {k: pins[k]["version"] for k in ("uv", "node", "browser") if target in pins[k]["targets"]},
        "tools_bytes": tools,
        "lock": lock_for(target, src).name,
        "starter": starter,
        "bytes": dir_size(out),
    }
    (out / "runtime.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"==> Done: Brahma {version}, {info['bytes'] / 1e6:.0f} MB, native kernels "
          f"{'on' if native else 'off'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
