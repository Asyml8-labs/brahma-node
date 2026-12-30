# /// script
# requires-python = ">=3.11"
# dependencies = ["zstandard>=0.23"]
# ///
# SPDX-License-Identifier: AGPL-3.0-only
"""Build the torch wheel Intel Macs install (requirements-intel-mac.lock).

    uv run scripts/intel_mac_torch.py --out DIR

PyTorch publishes no Intel Mac wheel after 2.2.2, which has known vulnerabilities. conda-forge still
builds current releases for Intel Macs. This downloads the conda packages named in
intel_mac_torch.json, refuses any whose SHA-256 differs, and puts torch and the libraries it loads
into one wheel. The binaries go in unchanged: they look for each other beside themselves
(`@loader_path`), so all of them sit in torch/lib. BLAS is Apple's Accelerate.

To move to a newer torch: change the pins, run this, publish the wheel, then change
requirements-intel-mac.in and compile the lock again (CONTRIBUTING.md).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import struct
import tarfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

PINS = Path(__file__).with_suffix(".json")
CHANNEL = "https://conda.anaconda.org/conda-forge/osx-64/"
SITE = "lib/python3.12/site-packages/"
TAG = "cp312-cp312-macosx_12_0_x86_64"
LEAVE_OUT = re.compile(r"(^|/)__pycache__/|^torch/(include|share|test)/|^torch-[^/]+\.dist-info/")


def fetch(name: str, want: str, cache: Path) -> bytes:
    path = cache / name
    data = path.read_bytes() if path.is_file() else urllib.request.urlopen(CHANNEL + name, timeout=300).read()
    got = hashlib.sha256(data).hexdigest()
    if got != want:
        raise SystemExit(f"{name} does not match its pinned SHA-256 ({got} != {want}); not using it.")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def unpack(conda: bytes) -> tuple[dict[str, tuple[bytes, bool]], dict[str, str]]:
    """A .conda package's files as {path: (bytes, executable)}, and its links as {path: target path}."""
    import zstandard
    files, links = {}, {}
    with zipfile.ZipFile(io.BytesIO(conda)) as z:
        for part in (n for n in z.namelist() if n.endswith(".tar.zst")):
            with z.open(part) as raw, tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(raw), mode="r|") as t:
                for m in t:
                    if m.isfile():
                        files[m.name] = (t.extractfile(m).read(), bool(m.mode & 0o100))
                    elif m.issym():
                        links[m.name] = _join(m.name, m.linkname)
                    elif m.islnk():
                        links[m.name] = m.linkname
    return files, links


def _join(link: str, target: str) -> str:
    out = list(PurePosixPath(link).parent.parts)
    for p in target.split("/"):
        if p == "..":
            out.pop()
        elif p not in ("", "."):
            out.append(p)
    return "/".join(out)


def loads(name: str, macho: bytes) -> list[str]:
    """The libraries a 64-bit x86_64 Mach-O file loads (LC_LOAD_DYLIB and its weak, re-export and lazy forms)."""
    if macho[:4] == b"\xca\xfe\xba\xbe":         # several CPUs in one file (libgcc_s): take this one's part
        for i in range(struct.unpack_from(">I", macho, 4)[0]):
            cpu, _, at, size, _ = struct.unpack_from(">5I", macho, 8 + 20 * i)
            if cpu == 0x01000007:
                macho = macho[at:at + size]
                break
    magic, cpu, _, _, n, _, _, _ = struct.unpack_from("<8I", macho)
    if (magic, cpu) != (0xFEEDFACF, 0x01000007):
        raise SystemExit(f"{name} is not an x86_64 Mach-O file")
    at, out = 32, []
    for _ in range(n):
        cmd, size = struct.unpack_from("<2I", macho, at)
        if cmd in (0xC, 0x80000018, 0x8000001F, 0x20, 0x80000023):
            start = at + struct.unpack_from("<I", macho, at + 8)[0]
            out.append(macho[start:macho.index(b"\0", start)].decode())
        at += size
    return out


def collect(packages: dict[str, tuple[dict, dict]]) -> dict[str, tuple[bytes, bool]]:
    """The wheel's files: torch's Python packages, and in torch/lib every library they load."""
    have: dict[str, tuple[bytes, bool]] = {}
    links: dict[str, str] = {}
    for files, ln in packages.values():
        have |= files
        links |= ln

    def read(path: str) -> tuple[bytes, bool] | None:
        for _ in range(5):
            if path in have:
                return have[path]
            path = links.get(path, "")
        return None

    wheel = {p[len(SITE):]: f for p, f in have.items() if p.startswith(SITE) and not LEAVE_OUT.search(p[len(SITE):])}
    wheel["torch/bin/torch_shm_manager"] = have["bin/torch_shm_manager"]
    todo = ["libtorch_global_deps.dylib"]         # torch/__init__.py opens this one by name
    todo += [d[7:] for p, (data, _) in wheel.items() if p.endswith(".so") or p.startswith("torch/bin/")
             for d in loads(p, data) if d.startswith("@rpath/")]
    while todo:
        name = todo.pop()
        if f"torch/lib/{name}" in wheel:
            continue
        found = read(f"lib/{name}")
        if found is None:
            raise SystemExit(f"no pinned package has {name}")
        wheel[f"torch/lib/{name}"] = found
        for d in loads(name, found[0]):
            if d.startswith("@rpath/"):
                todo.append(d[7:])
            elif not d.startswith(("/usr/lib/", "/System/Library/")):
                raise SystemExit(f"{name} loads {d}, which a Mac does not have")
    return wheel


def dist_info(version: str, packages: dict[str, tuple[dict, dict]], pins: dict) -> dict[str, tuple[bytes, bool]]:
    d = f"torch-{version}.dist-info/"
    meta = next(data for files, _ in packages.values() for p, (data, _) in files.items()
                if p.startswith(SITE + "torch-") and p.endswith(".dist-info/METADATA")).decode()
    out = {d + "METADATA": re.sub(r"^Version: .*$", f"Version: {version}", meta, count=1, flags=re.M).encode(),
           d + "WHEEL": f"Wheel-Version: 1.0\nGenerator: brahma intel_mac_torch\nRoot-Is-Purelib: false\nTag: {TAG}\n".encode(),
           d + "SOURCES.json": json.dumps({"channel": CHANNEL, "packages": pins}, indent=1).encode()}
    for name, (files, _) in packages.items():
        for p, (data, _) in files.items():
            if p.startswith("info/licenses/"):
                out[f"{d}licenses/{name.removesuffix('.conda')}/{p[len('info/licenses/'):]}"] = data
    return {p: (data, False) for p, data in out.items()}


def write_wheel(path: Path, files: dict[str, tuple[bytes, bool]], version: str) -> None:
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    name = f"torch-{version}.dist-info/RECORD"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def put(p: str, data: bytes, exe: bool) -> None:
            info = zipfile.ZipInfo(p, (1980, 1, 1, 0, 0, 0))         # the same pins give the same wheel
            info.external_attr = (0o100755 if exe else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        for p in sorted(files, key=lambda p: (".dist-info/" in p, p)):
            data, exe = files[p]
            put(p, data, exe)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([p, f"sha256={digest}", len(data)])
        rows.writerow([name, "", ""])
        put(name, record.getvalue().encode(), False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("dist"), help="the folder the wheel goes in")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "brahma-intel-mac-torch")
    a = ap.parse_args()
    spec = json.loads(PINS.read_text())
    version, pins = spec["version"], spec["packages"]
    packages = {name: unpack(fetch(name, sha, a.cache)) for name, sha in pins.items()}
    files = collect(packages) | dist_info(version, packages, pins)
    a.out.mkdir(parents=True, exist_ok=True)
    wheel = a.out / f"torch-{version}-{TAG}.whl"
    write_wheel(wheel, files, version)
    print(wheel, wheel.stat().st_size, "bytes")
    print("sha256", hashlib.sha256(wheel.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
