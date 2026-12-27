# SPDX-License-Identifier: AGPL-3.0-only
"""Build the Python runtime the Android app runs the node on (docs/android-node.md, stage 1).

  python3 devices/android/node/build_runtime.py            # build from runtime.lock.json
  python3 devices/android/node/build_runtime.py --lock     # pin the current Termux/PyPI files

Writes devices/android/app/build/node-runtime/{assets/node-runtime.zip, jniLibs/arm64-v8a/libbrahmanode.so},
which the app's Gradle build picks up. Without them the app builds as before (light host only).

What goes in, each file checked against the lock's SHA-256 before use:
  * Termux's aarch64 packages: Python 3.14, torch, numpy, grpcio, cryptography and their libraries.
    Their ELF run paths point at Termux's prefix, so each is rewritten to $ORIGIN-relative paths
    (patchelf) and the files load from the app's own directory.
  * OpenBLAS, rebuilt with USE_LOCKING=1: Termux's single-threaded build gives wrong numbers when
    torch calls it from several threads (measured on a Galaxy S26, stage 0).
  * cffi's backend, cross-compiled with the NDK; protobuf and typing_extensions from PyPI.
  * This checkout's brahma/ package, with brahma._native (native/py: the engine, the tokenizer and
    the chat templates) cross-compiled from this checkout.

Needs: the Android NDK (ANDROID_NDK_HOME, or the newest under ~/Library/Android/sdk/ndk), rustup with
the aarch64-linux-android target, and `pip install maturin patchelf` in the Python that runs this.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LOCK = os.path.join(HERE, "runtime.lock.json")
OUT = os.path.join(ROOT, "devices", "android", "app", "build", "node-runtime")
TERMUX = "https://packages.termux.dev/apt/termux-main/"
PFX = "data/data/com.termux/files/usr/"
PY = "python3.14"
WANT = ["python", "python-torch", "python-numpy", "python-grpcio", "python-cryptography"]
SKIP_PKG = {"python-pip"}                          # nothing runs pip on the phone
WHEELS = {"typing_extensions": "py3-none-any", "protobuf": "py3-none-any"}
SDISTS = ("cffi",)
OPENBLAS = "https://github.com/OpenMathLib/OpenBLAS/releases/download/v{v}/OpenBLAS-{v}.tar.gz"
# Not needed to serve, and large: headers, static libraries and the files to build extensions, executables
# (an app may not exec its files).
DROP = re.compile(r"(^|/)(__pycache__|tests?)(/|$)|^(include|share/(doc|man|info)|bin)/|\.a$|\.o$|/config-3\.\d+-[^/]+/|"
                  rf"^lib/{PY}/site-packages/torch/include/")


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def checked(url: str, sha: str, cache: str) -> bytes:
    """The file at `url`, from `cache` when already there, refused unless its SHA-256 is `sha`."""
    path = os.path.join(cache, sha)
    if os.path.exists(path):
        b = open(path, "rb").read()
    else:
        b = get(url)
    if hashlib.sha256(b).hexdigest() != sha:
        sys.exit(f"{url}: SHA-256 does not match runtime.lock.json")
    open(path, "wb").write(b)
    return b


def termux_index() -> dict:
    b = gzip.decompress(get(TERMUX + "dists/stable/main/binary-aarch64/Packages.gz")).decode()
    pk = {}
    for block in b.split("\n\n"):
        f = dict(re.findall(r"^([A-Za-z0-9-]+): (.*)$", block, re.M))
        if "Package" in f:
            pk[f["Package"]] = f
    return pk


def closure(pk: dict) -> dict:
    todo, got = list(WANT), {}
    while todo:
        n = todo.pop()
        if n in got or n in SKIP_PKG:
            continue
        if n not in pk:
            sys.exit(f"Termux has no package {n}")
        got[n] = pk[n]
        for d in pk[n].get("Depends", "").split(","):
            d = re.sub(r"\(.*?\)", "", d.split("|")[0]).strip()
            if d:
                todo.append(d)
    return got


def pypi(name: str, kind: str, version: str | None = None) -> dict:
    d = json.loads(get(f"https://pypi.org/pypi/{name}/{version + '/' if version else ''}json"))
    for u in d["urls"]:
        if (kind == "sdist" and u["packagetype"] == "sdist") or u["filename"].endswith(f"-{kind}.whl"):
            return {"version": d["info"]["version"], "url": u["url"], "sha256": u["digests"]["sha256"]}
    sys.exit(f"PyPI has no {kind} for {name}")


def make_lock() -> None:
    pk = closure(termux_index())
    termux = {n: {"version": f["Version"], "file": f["Filename"], "sha256": f["SHA256"]} for n, f in sorted(pk.items())}
    blas_v = termux["libopenblas"]["version"].split("-")[0]
    blas = get(OPENBLAS.format(v=blas_v))
    lock = {"termux": termux,
            "wheels": {n: pypi(n, k) for n, k in WHEELS.items()},
            "sdists": {n: pypi(n, "sdist") for n in SDISTS},
            "openblas": {"version": blas_v, "url": OPENBLAS.format(v=blas_v), "sha256": hashlib.sha256(blas).hexdigest()}}
    with open(LOCK, "w") as f:
        json.dump(lock, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {LOCK}: {len(termux)} Termux packages")


def ar_member(deb: bytes, prefix: str) -> bytes:
    if deb[:8] != b"!<arch>\n":
        sys.exit("not a .deb")
    i = 8
    while i < len(deb):
        name, size = deb[i:i + 16].decode().strip().rstrip("/"), int(deb[i + 48:i + 58])
        i += 60
        if name.startswith(prefix):
            return deb[i:i + size]
        i += size + (size & 1)
    sys.exit(f".deb has no {prefix}")


def unpack_deb(deb: bytes, usr: str, keep_include: str | None = None) -> None:
    """The package's files under Termux's prefix into `usr` (relative, nothing outside it). Links
    stay links here and are resolved when zipping. keep_include: also put include/ there."""
    with tarfile.open(fileobj=io.BytesIO(ar_member(deb, "data.tar"))) as t:
        for m in t:
            r = m.name.lstrip("./")
            if not r.startswith(PFX) or ".." in r.split("/"):
                continue
            r = r[len(PFX):]
            if keep_include and r.startswith("include/") and m.isfile():
                d = os.path.join(keep_include, r[len("include/"):])
                os.makedirs(os.path.dirname(d), exist_ok=True)
                with t.extractfile(m) as s, open(d, "wb") as o:
                    shutil.copyfileobj(s, o)
            if not r or DROP.search(r):
                continue
            dst = os.path.join(usr, r)
            if m.isdir():
                os.makedirs(dst, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.lexists(dst):
                os.remove(dst)
            if m.issym():
                link = m.linkname
                if link.startswith("/" + PFX):
                    link = os.path.relpath(link[len(PFX) + 1:], os.path.dirname(r) or ".")
                if not link.startswith("/"):
                    os.symlink(link, dst)
            elif m.islnk():
                shutil.copyfile(os.path.join(usr, m.linkname.lstrip("./")[len(PFX):]), dst)
            elif m.isfile():
                with t.extractfile(m) as s, open(dst, "wb") as o:
                    shutil.copyfileobj(s, o)


def ndk() -> str:
    sdk = os.path.expanduser("~/Library/Android/sdk/ndk")
    home = os.environ.get("ANDROID_NDK_HOME") or max(
        (os.path.join(sdk, d) for d in (os.listdir(sdk) if os.path.isdir(sdk) else [])), default=None)
    if not home:
        sys.exit("no Android NDK: set ANDROID_NDK_HOME")
    host = "darwin-x86_64" if sys.platform == "darwin" else "linux-x86_64"
    return os.path.join(home, "toolchains", "llvm", "prebuilt", host, "bin")


def run(cmd: list, **kw) -> None:
    subprocess.run(cmd, check=True, **kw)


def build_openblas(lock: dict, cache: str, work: str, tc: str, usr: str) -> None:
    b = checked(lock["openblas"]["url"], lock["openblas"]["sha256"], cache)
    with tarfile.open(fileobj=io.BytesIO(b)) as t:
        t.extractall(work, filter="data")
    src = os.path.join(work, f"OpenBLAS-{lock['openblas']['version']}")
    run(["make", f"-j{os.cpu_count()}", "TARGET=ARMV8", "BINARY=64", f"HOSTCC={shutil.which('cc')}",
         f"CC={tc}/aarch64-linux-android24-clang", f"AR={tc}/llvm-ar", f"RANLIB={tc}/llvm-ranlib",
         "NOFORTRAN=1", "C_LAPACK=1", "USE_THREAD=0", "USE_LOCKING=1", "NO_AFFINITY=1", "NO_STATIC=1",
         "libs", "netlib", "shared"], cwd=src, stdout=subprocess.DEVNULL)
    shutil.copyfile(os.path.join(src, "libopenblas.so"), os.path.join(usr, "lib", "libopenblas.so"))


def sdist(lock: dict, name: str, cache: str, work: str) -> str:
    e = lock["sdists"][name]
    with tarfile.open(fileobj=io.BytesIO(checked(e["url"], e["sha256"], cache))) as t:
        t.extractall(work, filter="data")
    return os.path.join(work, f"{name}-{e['version']}")


def build_natives(lock: dict, cache: str, work: str, tc: str, usr: str, inc: str) -> str:
    """Builds the native modules; returns the path of brahma._native for the zip's brahma/."""
    site = os.path.join(usr, "lib", PY, "site-packages")
    ext = next(f for f in os.listdir(os.path.join(site, "numpy", "_core")) if f.startswith("_multiarray_umath"))
    ext = ext[len("_multiarray_umath"):]                      # .cpython-314-aarch64-linux-android.so
    cffi = sdist(lock, "cffi", cache, work)
    run([f"{tc}/aarch64-linux-android24-clang", "-O2", "-fPIC", "-shared", f"-I{inc}", f"-I{inc}/{PY}",
         f"-I{cffi}/src/c", f"{cffi}/src/c/_cffi_backend.c", f"-L{usr}/lib", "-lffi", f"-l{PY}",
         "-o", os.path.join(site, "_cffi_backend" + ext)])
    # the repo's pinned Rust (native/rust-toolchain.toml), with: rustup target add aarch64-linux-android
    rust = re.search(r'channel\s*=\s*"([^"]+)"', open(os.path.join(ROOT, "native", "rust-toolchain.toml")).read())[1]
    toolchain = subprocess.run(["rustup", "which", "--toolchain", rust, "cargo"], capture_output=True, text=True,
                               check=True).stdout
    env = {**os.environ, "PATH": f"{os.path.dirname(toolchain.strip())}:{tc}:{os.environ['PATH']}", "RUSTUP_TOOLCHAIN": rust,
           "CC_aarch64_linux_android": f"{tc}/aarch64-linux-android24-clang",
           "CXX_aarch64_linux_android": f"{tc}/aarch64-linux-android24-clang++",
           "AR_aarch64_linux_android": f"{tc}/llvm-ar",
           "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER": f"{tc}/aarch64-linux-android24-clang",
           "CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS": f"-L {usr}/lib -C link-arg=-l{PY}",
           "PYO3_CROSS_PYTHON_VERSION": PY[len("python"):], "PYO3_CROSS_LIB_DIR": f"{usr}/lib"}
    # for the phone's CPU in general, not this machine's (ggml-sys)
    env["BRAHMA_GGML_CPU"], env["BRAHMA_GGML_GPU"] = "generic", "none"
    whl = os.path.join(work, "native-wheel")
    run([sys.executable, "-m", "maturin", "build", "--release", "--target", "aarch64-linux-android",
         "--skip-auditwheel", "-m", os.path.join(ROOT, "native", "py", "Cargo.toml"), "-o", whl],
        env=env, stdout=subprocess.DEVNULL)
    native = os.path.join(work, "native")
    with zipfile.ZipFile(os.path.join(whl, os.listdir(whl)[0])) as z:
        so = next(n for n in z.namelist() if n.startswith("brahma/_native") and n.endswith(".so"))
        z.extract(so, native)
    for name, e in lock["wheels"].items():
        with zipfile.ZipFile(io.BytesIO(checked(e["url"], e["sha256"], cache))) as z:
            z.extractall(site, [n for n in z.namelist() if ".dist-info/" not in n])
    return os.path.join(native, so)


def is_elf(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(4) == b"\x7fELF"


def fix_runpaths(usr: str) -> int:
    """Termux's run paths name its own prefix. Each shared library gets $ORIGIN-relative paths to
    usr/lib and to torch/lib instead (Termux links torch's libraries into lib/; the zip keeps one copy)."""
    n, dirs = 0, [os.path.join(usr, "lib"), os.path.join(usr, "lib", PY, "site-packages", "torch", "lib")]
    for d, _, files in os.walk(usr):
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p) or ".so" not in f or not is_elf(p):
                continue                    # shared libraries only (no executables ship; .o files have no run path)
            rels = [os.path.relpath(x, d) for x in dirs]
            run(["patchelf", "--set-rpath", ":".join("$ORIGIN" if r == "." else f"$ORIGIN/{r}" for r in rels), p])
            n += 1
    return n


def build_launcher(tc: str, out: str) -> None:
    dst = os.path.join(out, "jniLibs", "arm64-v8a")
    os.makedirs(dst, exist_ok=True)
    run([f"{tc}/aarch64-linux-android29-clang", "-O2", "-fPIC", "-shared", "-Wall", "-Werror",
         os.path.join(HERE, "launcher.c"), "-llog", "-ldl", "-o", os.path.join(dst, "libbrahmanode.so")])


def write_zip(usr: str, native: str, out: str) -> str:
    """usr/ and the brahma package (with `native`, brahma._native built for the phone) as one zip. Links within a directory (sonames: libz.so.1) become
    copies, since zip has none. Links to another directory (Termux's lib/libtorch*.so) are left out:
    a copy would load with its run path relative to the wrong place, and torch's are 150 MB.
    Returns the build id."""
    path = os.path.join(out, "assets", "node-runtime.zip")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    src = os.path.join(ROOT, "brahma")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for base, arc in ((usr, "usr"), (src, "src/brahma")):
            for d, dirs, files in os.walk(base):
                dirs[:] = sorted(x for x in dirs if x != "__pycache__" and not x.endswith(" 2"))
                for f in sorted(files):
                    p = os.path.join(d, f)
                    if f.endswith((".pyc", ".so")) and base == src or re.search(r" \d+(\.\w+)?$", f):
                        continue                    # no host builds; no file-sync copies ("x 2.py")
                    real = os.path.realpath(p)
                    if not os.path.isfile(real) or not real.startswith(os.path.realpath(base) + os.sep):
                        continue
                    if os.path.dirname(real) != os.path.realpath(d):
                        continue
                    z.write(real, os.path.join(arc, os.path.relpath(p, base)))
        z.write(native, os.path.join("src", "brahma", os.path.basename(native)))
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    with open(os.path.join(out, "assets", "node-runtime.json"), "w") as f:
        json.dump({"build": h, "python": PY}, f)
    return h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", action="store_true", help="pin the current package files into runtime.lock.json")
    a = ap.parse_args()
    if a.lock:
        make_lock()
        return
    lock = json.load(open(LOCK))
    for tool in ("patchelf", "rustup", "make"):
        if not shutil.which(tool):
            sys.exit(f"{tool} is not on PATH (see this script's docstring)")
    tc = ndk()
    cache = os.path.join(OUT, "cache")
    os.makedirs(cache, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        usr, inc = os.path.join(work, "usr"), os.path.join(work, "include")
        for name, e in lock["termux"].items():
            unpack_deb(checked(TERMUX + e["file"], e["sha256"], cache), usr,
                       keep_include=inc if name in ("python", "libffi") else None)
        build_openblas(lock, cache, work, tc, usr)
        native = build_natives(lock, cache, work, tc, usr, inc)
        print(f"run paths rewritten in {fix_runpaths(usr)} ELF files")
        build_launcher(tc, OUT)
        h = write_zip(usr, native, OUT)
    print(f"runtime {h}: {OUT}")


if __name__ == "__main__":
    main()
