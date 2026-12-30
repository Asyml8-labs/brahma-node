# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/intel_mac_torch.py: the torch wheel Intel Macs install, packed from conda-forge's build."""
import importlib.util
import struct
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "intel_mac_torch.py"
spec = importlib.util.spec_from_file_location("intel_mac_torch", SCRIPT)
imt = sys.modules["intel_mac_torch"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imt)


def macho(*libs: str) -> bytes:
    cmds = b""
    for lib in libs:
        name = lib.encode() + b"\0"
        size = (24 + len(name) + 7) // 8 * 8
        cmds += struct.pack("<6I", 0xC, size, 24, 0, 0, 0) + name.ljust(size - 24, b"\0")
    return struct.pack("<8I", 0xFEEDFACF, 0x01000007, 3, 6, len(libs), len(cmds), 0, 0) + cmds


def packages(**extra: bytes) -> dict:
    s = imt.SITE
    files = {s + "torch/__init__.py": b"", s + "torch/__pycache__/x.pyc": b"", s + "torch/include/a.h": b"",
             s + "torch/_C.cpython-312-darwin.so": macho("@rpath/libtorch_python.dylib", "/usr/lib/libSystem.B.dylib"),
             s + "torch-2.15.0.dist-info/METADATA": b"Name: torch\nVersion: 2.15.0\n",
             "bin/torch_shm_manager": macho("@rpath/libshm.dylib"), "info/licenses/LICENSE": b"BSD",
             "lib/libtorch_global_deps.dylib": macho(), "lib/libshm.dylib": macho(),
             "lib/libtorch_python.dylib": macho("@rpath/libblas.3.dylib"), "lib/unused.dylib": macho()}
    files |= {k.replace("__", "/"): v for k, v in extra.items()}
    blas = {"lib/libaccelerate.dylib": macho("/System/Library/Frameworks/Accelerate.framework/Accelerate")}
    return {"torch.conda": ({k: (v, False) for k, v in files.items()}, {}),
            "blas.conda": ({k: (v, False) for k, v in blas.items()}, {"lib/libblas.3.dylib": "lib/libaccelerate.dylib"})}


def test_every_library_torch_loads_is_in_the_wheel_and_nothing_else(tmp_path):
    p = packages()
    files = imt.collect(p) | imt.dist_info("2.15.0+brahma1", p, {})
    assert {n for n in files if n.startswith("torch/lib/")} == {
        f"torch/lib/lib{n}.dylib" for n in ("torch_global_deps", "shm", "torch_python", "blas.3")}
    assert "torch/__pycache__/x.pyc" not in files and "torch/include/a.h" not in files
    a, b = tmp_path / "a.whl", tmp_path / "b.whl"
    imt.write_wheel(a, files, "2.15.0+brahma1")
    imt.write_wheel(b, files, "2.15.0+brahma1")
    assert a.read_bytes() == b.read_bytes(), "the same pins give the same wheel"
    with zipfile.ZipFile(a) as z:
        info = "torch-2.15.0+brahma1.dist-info/"
        assert b"Version: 2.15.0+brahma1\n" in z.read(info + "METADATA")
        assert info + "licenses/torch/LICENSE" in z.namelist()
        assert len(z.read(info + "RECORD").splitlines()) == len(z.namelist())


@pytest.mark.parametrize("lib, why", [("@rpath/libgone.dylib", "no pinned package has libgone.dylib"),
                                      ("/opt/conda/lib/libx.dylib", "which a Mac does not have")])
def test_a_library_that_would_be_missing_on_the_mac_stops_the_build(lib, why):
    with pytest.raises(SystemExit, match=why):
        imt.collect(packages(**{"lib__libshm.dylib": macho(lib)}))


def test_a_package_with_another_hash_is_refused(tmp_path):
    (tmp_path / "x.conda").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="does not match its pinned SHA-256"):
        imt.fetch("x.conda", "0" * 64, tmp_path)
