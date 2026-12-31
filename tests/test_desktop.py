# SPDX-License-Identifier: AGPL-3.0-only
"""The desktop app's packaging (docs/desktop.md): the runtime pins and builder, the Tauri config
against the node it wraps, the release assets and the release version bump. The CI workflows: test_desktop_ci.py.
The app's own logic has Rust tests (cargo test in desktop/src-tauri)."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import sys
import tarfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DESKTOP = ROOT / "desktop"
CONF = json.loads((DESKTOP / "src-tauri" / "tauri.conf.json").read_text())


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


build_runtime = _load("build_runtime", DESKTOP / "runtime" / "build_runtime.py")
release_assets = _load("release_assets", DESKTOP / "scripts" / "release_assets.py")
release = _load("release_script", ROOT / "scripts" / "release.py")


# -- runtime pins and builder --------------------------------------------------------------------

def test_every_target_has_a_pinned_python():
    pins = build_runtime.load_pins()["python"]
    want = {"aarch64-apple-darwin", "x86_64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu",
            "x86_64-pc-windows-msvc"}
    assert set(pins["targets"]) == want
    for target, pin in pins["targets"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), target
        assert pin["url"] == ("https://github.com/astral-sh/python-build-standalone/releases/download/"
                              f"{pins['release']}/cpython-{pins['version']}%2B{pins['release']}-{target}"
                              "-install_only_stripped.tar.gz")
    assert pins["version"].startswith("3.12."), "the node is tested on Python 3.12 (requirements.lock)"


def test_every_target_has_the_connectors_tools():
    pins = build_runtime.load_pins()
    targets = set(pins["python"]["targets"])
    assert set(pins["uv"]["targets"]) == set(pins["node"]["targets"]) == targets
    assert targets - set(pins["browser"]["targets"]) == {"x86_64-pc-windows-msvc"}, "Windows comes with Edge"
    for what in ("uv", "node", "browser"):
        for target, pin in pins[what]["targets"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]) and pins[what]["version"] in pin["url"], (what, target)
            assert pin["url"].startswith(("https://files.pythonhosted.org/", "https://nodejs.org/dist/",
                                          "https://storage.googleapis.com/chrome-for-testing-public/")), target


def test_the_app_carries_the_servers_that_are_always_on_at_the_catalogs_version():
    """bundled.rs starts a server from the app only at the exact version the catalog names; another one would be
    downloaded on first use, and fail on a computer that is offline."""
    tools = DESKTOP / "runtime" / "tools"
    npm = json.loads((tools / "servers" / "package.json").read_text())["dependencies"]
    lock = json.loads((tools / "servers" / "package-lock.json").read_text())["packages"]
    python = (tools / "python.lock").read_text()
    catalog = json.loads((ROOT / "native/dataplane/src/connectors/catalog.json").read_text())["connectors"]
    launched = {c["id"]: (c["launch"]["command"], c["package"]["name"], c["package"]["version"])
                for c in catalog if c.get("system") and c["transport"] == "stdio" and c["launch"]["command"] != "{brahma}"}
    assert set(launched) == {"fetch", "time", "memory", "playwright"}
    for command, name, version in launched.values():
        if command == "npx":
            assert npm[name] == lock[f"node_modules/{name}"]["version"] == version
        else:
            assert f"\n{name}=={version} " in python
    assert re.search(r"^cryptography==48\.0\.1 ; .*darwin", python, re.M), "the last with an Intel Mac build"


@pytest.mark.parametrize("system,machine,want", [
    ("Darwin", "arm64", "aarch64-apple-darwin"),
    ("Darwin", "x86_64", "x86_64-apple-darwin"),
    ("Linux", "x86_64", "x86_64-unknown-linux-gnu"),
    ("Linux", "aarch64", "aarch64-unknown-linux-gnu"),
    ("Windows", "AMD64", "x86_64-pc-windows-msvc"),
])
def test_host_target(system, machine, want):
    assert build_runtime.host_target(system, machine) == want


def test_intel_macs_install_from_their_own_lock_and_cross_build_the_kernels():
    """An Intel Mac runtime takes requirements-intel-mac-voice.lock (its own torch wheel), as install.sh does on an Intel
    Mac, and built on Apple silicon its native kernels are built for x86_64-apple-darwin."""
    assert build_runtime.lock_for("x86_64-apple-darwin", ROOT) == ROOT / "requirements-intel-mac-voice.lock"
    for t in ("aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"):
        assert build_runtime.lock_for(t, ROOT) == ROOT / "requirements-voice.lock"
    assert (ROOT / "requirements-intel-mac-voice.lock").is_file()
    assert "\ntorch @ https://dl.mybrahma.com/wheels/" in (ROOT / "requirements-intel-mac-voice.lock").read_text()
    assert build_runtime.torch_index_args("x86_64-apple-darwin") == [], "macOS takes torch from PyPI"
    import platform
    if platform.system() == "Darwin":
        assert build_runtime.cross_target("x86_64-apple-darwin", "arm64") == "x86_64-apple-darwin"
        assert build_runtime.cross_target("x86_64-apple-darwin", "x86_64") is None
    assert build_runtime.cross_target("x86_64-unknown-linux-gnu", "x86_64") is None
    with pytest.raises(SystemExit, match="CPU type"):
        build_runtime.host_target("Linux", "riscv64")


def test_install_sh_picks_the_intel_lock_by_the_venvs_python():
    sh = (ROOT / "install.sh").read_text()
    assert "darwin-x86_64" in sh and 'LOCK="$SRC/requirements-intel-mac-voice.lock"' in sh


def test_build_runtime_sh_wraps_the_one_builder_with_the_starter():
    """desktop-macos.yml runs desktop/runtime/build-runtime.sh (as for Mybrahma 0.1.0): a wrapper around
    build_runtime.py, the starter model on unless STARTER=none."""
    import os
    sh = DESKTOP / "runtime" / "build-runtime.sh"
    assert os.access(sh, os.X_OK)
    text = sh.read_text()
    assert 'exec python3 "$HERE/build_runtime.py"' in text and '--starter "${STARTER:-minicpm5-15b}"' in text
    src = (DESKTOP / "runtime" / "build_runtime.py").read_text()
    for env in ('"REQUIRE_NATIVE"', '"ARCH"', '"STARTER"', '"STARTER_FROM"'):
        assert env in src, env


def test_torch_comes_from_the_cpu_index_except_on_macos():
    assert build_runtime.torch_index_args("aarch64-apple-darwin") == []
    for t in ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"):
        assert "https://download.pytorch.org/whl/cpu" in build_runtime.torch_index_args(t)


def test_fetch_refuses_a_file_whose_checksum_does_not_match(tmp_path):
    src = tmp_path / "src" / "python.tar.gz"
    src.parent.mkdir()
    src.write_bytes(b"not the pinned python")
    good = hashlib.sha256(src.read_bytes()).hexdigest()
    cache = tmp_path / "cache"
    assert build_runtime.fetch(src.as_uri(), good, cache).read_bytes() == b"not the pinned python"
    with pytest.raises(SystemExit, match="does not match its pinned SHA-256"):
        build_runtime.fetch(src.as_uri(), "0" * 64, tmp_path / "cache2")
    assert not list((tmp_path / "cache2").glob("python*")), "a mismatching download is not kept"


def _tar(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as t:
        for info, data in members:
            if data is not None:
                info.size = len(data)
            t.addfile(info, io.BytesIO(data) if data is not None else None)
    return path


def test_safe_extract_refuses_paths_and_links_out_of_the_runtime(tmp_path):
    ok = _tar(tmp_path / "ok.tar.gz", [(tarfile.TarInfo("python/bin/python3"), b"#!")])
    build_runtime.safe_extract(ok, tmp_path / "out")
    assert (tmp_path / "out" / "python" / "bin" / "python3").read_bytes() == b"#!"

    bad = _tar(tmp_path / "bad.tar.gz", [(tarfile.TarInfo("../escape"), b"x")])
    with pytest.raises(SystemExit, match="outside the runtime"):
        build_runtime.safe_extract(bad, tmp_path / "out2")
    link = tarfile.TarInfo("python/evil")
    link.type, link.linkname = tarfile.SYMTYPE, "../../etc/passwd"
    with pytest.raises(SystemExit, match="links outside"):
        build_runtime.safe_extract(_tar(tmp_path / "link.tar.gz", [(link, None)]), tmp_path / "out3")


def test_tk_and_torch_test_programs_are_dropped(tmp_path):
    rt = tmp_path / "runtime"
    keep = [rt / "python/lib/python3.12/json/__init__.py", rt / "python/lib/libpython3.12.so"]
    drop = [rt / "python/lib/libtcl9.0.so", rt / "python/lib/tcl9.0/init.tcl",
            rt / "python/lib/python3.12/tkinter/__init__.py",
            rt / "python/lib/python3.12/lib-dynload/_tkinter.cpython-312-x86_64-linux-gnu.so",
            rt / "python/Lib/tkinter/__init__.py", rt / "python/DLLs/_tkinter.pyd", rt / "python/tcl/tk8.6/tk.tcl"]
    for p in keep + drop:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    assert build_runtime.drop_tk(rt) > 0
    assert all(p.exists() for p in keep)
    assert not any(p.exists() for p in drop)


def test_what_the_node_never_uses_is_dropped(tmp_path):
    sp = tmp_path / "site-packages"
    keep = [sp / "torch/bin/torch_shm_manager", sp / "torch/testing/__init__.py", sp / "numpy/testing/__init__.py",
            sp / "sympy/core/basic.py", sp / "sympy-1.14.0.dist-info/RECORD"]
    drop = [sp / "torch/bin/test_api", sp / "torch/test/a.so", sp / "torch/include/c10/c10.h", sp / "pip/__init__.py",
            sp / "pip-25.0.dist-info/RECORD", sp / "sympy/core/tests/test_basic.py", sp / "numpy/_core/tests/t.py",
            sp / "joblib/test/test_a.py", sp / "torch/fx/passes/tests/test_pm.py"]
    for p in keep + drop:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    assert build_runtime.drop_unused(sp) > 0
    assert all(p.exists() for p in keep)
    assert not any(p.exists() for p in drop)


# -- the app's config against the node ----------------------------------------------------------

def test_the_app_is_mybrahma():
    assert CONF["productName"] == "Mybrahma" and CONF["identifier"] == "com.asyml8.mybrahma"
    cargo = (DESKTOP / "src-tauri" / "Cargo.toml").read_text()
    assert 'name = "mybrahma"' in cargo and 'name = "mybrahma_lib"' in cargo
    assert (DESKTOP / "src-tauri" / "rust-toolchain.toml").read_text().count('channel = "1.100.0"') == 1


def test_macos_local_network_text_and_every_bonjour_type_the_node_browses():
    """The node runs as the app (pyhost.rs), so the app's Info.plist must name every mDNS type the
    connectors browse (native/dataplane/src/connectors/discovery.rs), or macOS refuses that browse."""
    import plistlib
    src = (DESKTOP.parent / "native/dataplane/src/connectors/discovery.rs").read_text()
    browsed = set(re.findall(r'"(_[\w-]+\._(?:tcp|udp))', src.split("GENERIC_MDNS", 1)[1].split("];", 1)[0]))
    info = plistlib.loads((DESKTOP / "src-tauri" / "Info.plist").read_bytes())
    assert "Mybrahma" in info["NSLocalNetworkUsageDescription"]
    have = set(info["NSBonjourServices"])
    assert "_brahma._tcp" in have and browsed and browsed <= have, browsed - have


def test_macos_voice_and_camera_are_declared():
    """Chat voice and camera run inside the app (web view getUserMedia, and the node is the app's
    own executable): macOS kills an app that touches the mic or camera without these texts, and the
    hardened runtime refuses both without the device entitlements."""
    import plistlib
    info = plistlib.loads((DESKTOP / "src-tauri" / "Info.plist").read_bytes())
    assert "Mybrahma" in info["NSMicrophoneUsageDescription"]
    assert "Mybrahma" in info["NSCameraUsageDescription"]
    ent = plistlib.loads((DESKTOP / "src-tauri" / CONF["bundle"]["macOS"]["entitlements"]).read_bytes())
    assert ent.get("com.apple.security.device.audio-input") is True
    assert ent.get("com.apple.security.device.camera") is True


def test_the_app_keeps_library_validation_and_the_runtime_is_signed_with_its_entitlements():
    import plistlib
    app = plistlib.loads((DESKTOP / "src-tauri" / CONF["bundle"]["macOS"]["entitlements"]).read_bytes())
    assert app == {"com.apple.security.cs.allow-unsigned-executable-memory": True,
                   "com.apple.security.device.audio-input": True,
                   "com.apple.security.device.camera": True}
    rt = plistlib.loads((DESKTOP / "runtime" / "python.entitlements").read_bytes())
    assert rt["com.apple.security.cs.allow-unsigned-executable-memory"] is True
    assert not (DESKTOP / "scripts" / "sign_macos_runtime.sh").exists(), "one signer: runtime/sign_runtime.py"
    assert "stack_size,0x1000000" in (DESKTOP / "src-tauri" / "build.rs").read_text(), "16 MiB main stack on macOS"


def test_a_mac_build_without_a_certificate_signs_the_programs_that_have_no_signature(tmp_path):
    """macOS's firewall cuts calls to an unsigned program, and the linker leaves Intel ones unsigned."""
    import os
    import subprocess
    import sys
    fake = tmp_path / "bin" / "codesign"                   # a file is signed once it holds SIGNED
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\necho "$@" >> "$LOG"\nfor f; do :; done\n'
                    'case "$1" in --verify) grep -q SIGNED "$f";; *) shift 3; for f; do echo SIGNED >> "$f"; done;; esac\n')
    fake.chmod(0o755)
    rt = tmp_path / "runtime"
    rt.mkdir()
    for name, tail in (("engine", b""), ("python3", b"SIGNED")):
        (rt / name).write_bytes(b"\xcf\xfa\xed\xfe" + tail)
        (rt / name).chmod(0o755)
    (rt / "lib.dylib").write_bytes(b"\xcf\xfa\xed\xfe")
    log = tmp_path / "log"
    env = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", "LOG": str(log)}

    def run(arg):
        return subprocess.run([sys.executable, str(DESKTOP / "runtime" / "sign_runtime.py"), arg, str(rt)],
                              env=env, capture_output=True, text=True)
    before = run("--check")
    assert before.returncode and "engine" in before.stderr and "python3" not in before.stderr
    assert run("-").returncode == 0 and run("--check").returncode == 0
    assert [x for x in log.read_text().splitlines() if "--sign" in x] == [f"--force --sign - {rt / 'engine'}"]
    build = (DESKTOP / "scripts" / "build_mac.sh").read_text()
    assert build.index("build_runtime.py") < build.index("sign_runtime.py -") < build.index("tauri build")
    assert build.index("tauri build") < build.index("sign_runtime.py --check")


def test_deep_link_scheme_is_the_one_the_node_and_mothership_use():
    from brahma import activation_key
    from brahma.mybrahma import api
    assert CONF["plugins"]["deep-link"]["desktop"]["schemes"] == ["mybrahma"]
    assert activation_key.deep_link(activation_key.generate()).startswith("mybrahma://activate?key=")
    assert api.PAIR_LINK.startswith("mybrahma://pair?")


def test_bundled_resources_exist():
    src = DESKTOP / "src-tauri"
    for path in CONF["bundle"]["resources"]:
        assert (src / path).exists(), path
    for icon in CONF["bundle"]["icon"]:
        assert (src / icon).is_file(), icon
    assert (src / CONF["bundle"]["licenseFile"]).is_file()
    assert (src / CONF["bundle"]["macOS"]["entitlements"]).is_file()


def test_node_pages_get_no_ipc():
    """Only the app's own windows have a capability, and none lists remote URLs. Both load the app's own
    pages and nothing else (navigation_allowed in lib.rs)."""
    caps = [json.loads(p.read_text()) for p in (DESKTOP / "src-tauri" / "capabilities").glob("*.json")]
    assert [c["identifier"] for c in caps] == CONF["app"]["security"]["capabilities"]
    for c in caps:
        assert c["windows"] == ["main", "computer"]
        assert "remote" not in c


def test_updater_is_off_until_a_key_is_set_and_reads_the_release():
    up = CONF["plugins"]["updater"]
    assert up["pubkey"] == "", "the key comes from CI (TAURI_UPDATER_PUBKEY), never from this file"
    assert up["endpoints"] == ["https://dl.mybrahma.com/mybrahma/latest.json"]
    assert CONF["bundle"]["createUpdaterArtifacts"] is False


def test_app_version_follows_the_release():
    from brahma import version
    assert release.read_app_version(ROOT) == release.app_version(version.__version__)


def test_release_bumps_the_app_and_its_lock():
    cargo = (DESKTOP / "src-tauri" / "Cargo.toml").read_text()
    lock = (DESKTOP / "src-tauri" / "Cargo.lock").read_text()
    c2, l2 = release.set_app_versions(cargo, lock, "0.6.0b")
    assert re.search(r'^version = "0\.6\.0"$', c2, re.M)
    assert 'name = "mybrahma"\nversion = "0.6.0"' in l2
    assert 'rust-version = "1.85"' in c2, "only the package version changes"
    with pytest.raises(release.ReleaseError):
        release.set_app_versions("[package]\nname = 'x'\n", lock, "0.6.0b")


def test_release_reads_the_app_version_from_a_tree_and_refuses_disagreement(tmp_path):
    """read_app_version on a temporary tree: no desktop app is None, the two files must both exist and agree,
    and a bumped pair reads back as the new version."""
    assert release.read_app_version(tmp_path) is None
    app = tmp_path / "desktop" / "src-tauri"
    app.mkdir(parents=True)
    cargo, lock = (DESKTOP / "src-tauri" / "Cargo.toml").read_text(), (DESKTOP / "src-tauri" / "Cargo.lock").read_text()
    (app / "Cargo.toml").write_text(cargo)
    with pytest.raises(release.ReleaseError, match="go together"):
        release.read_app_version(tmp_path)
    c2, l2 = release.set_app_versions(cargo, lock, "0.6.0b")
    (app / "Cargo.lock").write_text(lock)
    (app / "Cargo.toml").write_text(c2)
    with pytest.raises(release.ReleaseError, match="differs"):
        release.read_app_version(tmp_path)
    (app / "Cargo.lock").write_text(l2)
    assert release.read_app_version(tmp_path) == "0.6.0"


def test_the_node_accepts_the_apps_run_marker(monkeypatch):
    """The app starts its node as `brahma run --mybrahma-node` (lib.rs) so it can tell its own nodes from hand-run
    ones (migrate.rs); the CLI must accept the marker, or the app's node exits at once."""
    from brahma import cli
    lib = (DESKTOP / "src-tauri" / "src" / "lib.rs").read_text()
    assert '["run", "--mybrahma-node"]' in lib
    seen = []
    monkeypatch.setattr(cli, "cmd_run", lambda a: seen.append(a.mybrahma_node))
    cli.main(["run", "--mybrahma-node"])
    cli.main(["run"])
    assert seen == [True, False]


def test_sidecar_flag_gates_the_node_pages(monkeypatch):
    """The app sets BRAHMA_SIDECAR=1 (runtime.rs); the node then sends an unactivated device to
    /activate and keeps its own startup sound quiet."""
    from brahma.mybrahma import web
    rs = (DESKTOP / "src-tauri" / "src" / "runtime.rs").read_text()
    assert '.env("BRAHMA_SIDECAR", "1")' in rs
    monkeypatch.delenv("BRAHMA_SIDECAR", raising=False)
    assert not web.gate_on({})
    monkeypatch.setenv("BRAHMA_SIDECAR", "1")
    assert web.gate_on({})


# -- release assets ------------------------------------------------------------------------------

def _artifacts(root: Path, signed: bool) -> None:
    files = {
        "aarch64-apple-darwin": ["dmg/Mybrahma_0.6.0_aarch64.dmg", "macos/Mybrahma.app.tar.gz"],
        "x86_64-apple-darwin": ["dmg/Mybrahma_0.6.0_x64.dmg", "macos/Mybrahma.app.tar.gz"],
        "x86_64-unknown-linux-gnu": ["appimage/Mybrahma_0.6.0_amd64.AppImage", "deb/Mybrahma_0.6.0_amd64.deb",
                                     "rpm/Mybrahma-0.6.0-1.x86_64.rpm"],
        "aarch64-unknown-linux-gnu": ["appimage/Mybrahma_0.6.0_aarch64.AppImage", "deb/Mybrahma_0.6.0_arm64.deb",
                                      "rpm/Mybrahma-0.6.0-1.aarch64.rpm"],
        "x86_64-pc-windows-msvc": ["nsis/Mybrahma_0.6.0_x64-setup.exe", "msi/Mybrahma_0.6.0_x64_en-US.msi"],
    }
    for target, names in files.items():
        for n in names:
            p = root / f"desktop-{target}" / n
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(n.encode())
            if signed:
                Path(str(p) + ".sig").write_text(f"sig-of-{p.name}\n")
        first = root / f"desktop-{target}" / names[0]
        _smoke(first.parent.parent, first, ok=True)


def _smoke(bundle: Path, installer: Path, ok: bool, brahma: str = "0.6.0b") -> None:
    (bundle / "smoke.json").write_text(json.dumps({"ok": ok, "reason": None if ok else "the node exited (1)",
                                                   "artifact": installer.name, "brahma": brahma,
                                                   "sha256": hashlib.sha256(installer.read_bytes()).hexdigest()}))


def test_release_assets_unsigned(tmp_path):
    _artifacts(tmp_path / "a", signed=False)
    r = release_assets.collect(tmp_path / "a", tmp_path / "out", "v0.6.0b", "0.6.0")
    assert r["missing"] == []
    assert r["latest"] is None and not (tmp_path / "out" / "latest.json").exists()
    assert sorted(r["files"]) == sorted([
        "Mybrahma-macos-arm64.dmg", "Mybrahma-macos-arm64.app.tar.gz", "Mybrahma-macos-x86_64.dmg",
        "Mybrahma-macos-x86_64.app.tar.gz", "Mybrahma-linux-x86_64.AppImage",
        "Mybrahma-linux-x86_64.deb", "Mybrahma-linux-x86_64.rpm", "Mybrahma-linux-arm64.AppImage",
        "Mybrahma-linux-arm64.deb", "Mybrahma-linux-arm64.rpm", "Mybrahma-windows-x64-setup.exe",
        "Mybrahma-windows-x64.msi"])
    sums = (tmp_path / "out" / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == 12
    name = "Mybrahma-linux-x86_64.deb"
    want = hashlib.sha256((tmp_path / "out" / name).read_bytes()).hexdigest()
    assert f"{want}  {name}" in sums


def test_release_assets_signed_write_the_updater_manifest(tmp_path):
    _artifacts(tmp_path / "a", signed=True)
    r = release_assets.collect(tmp_path / "a", tmp_path / "out", "v0.6.0b", "0.6.0", now=0)
    latest = json.loads((tmp_path / "out" / "latest.json").read_text())
    assert latest["version"] == "0.6.0" and latest["pub_date"] == "1970-01-01T00:00:00Z"
    assert set(latest["platforms"]) == {"darwin-aarch64", "darwin-x86_64", "linux-x86_64", "linux-aarch64",
                                        "windows-x86_64", "windows-x86_64-msi", "linux-x86_64-deb", "linux-x86_64-rpm",
                                        "linux-aarch64-deb", "linux-aarch64-rpm"}
    assert latest["platforms"]["linux-x86_64-deb"]["url"].endswith("/Mybrahma-linux-x86_64.deb")
    win = latest["platforms"]["windows-x86_64"]
    assert win == {"signature": "sig-of-Mybrahma_0.6.0_x64-setup.exe",
                   "url": "https://dl.mybrahma.com/mybrahma/v0.6.0b/Mybrahma-windows-x64-setup.exe"}
    assert "Mybrahma-windows-x64-setup.exe.sig" in r["files"]
    assert not any(line.endswith(".sig") for line in (tmp_path / "out" / "SHA256SUMS").read_text().splitlines())


def test_release_assets_report_a_missing_target(tmp_path):
    _artifacts(tmp_path / "a", signed=False)
    for p in (tmp_path / "a" / "desktop-x86_64-pc-windows-msvc").rglob("*.msi"):
        p.unlink()
    r = release_assets.collect(tmp_path / "a", tmp_path / "out", "v0.6.0b", "0.6.0")
    assert r["missing"] == ["x86_64-pc-windows-msvc: msi/*.msi"]
    assert release_assets.main([str(tmp_path / "a"), str(tmp_path / "out2"), "--tag", "v", "--version", "0.6.0"]) == 1


def test_ui_has_no_inline_script_or_style():
    """The app's CSP (tauri.conf.json) allows no inline script or style."""
    html = (DESKTOP / "ui" / "index.html").read_text()
    assert "default-src 'self'" in CONF["app"]["security"]["csp"]
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)
    assert "style=" not in html and "<style" not in html


def test_the_runtime_builder_refuses_an_out_folder_it_would_wrongly_delete(tmp_path):
    src = tmp_path / "brahma"
    (src / "brahma").mkdir(parents=True)
    for bad in (src, tmp_path, Path.home()):
        with pytest.raises(SystemExit):
            build_runtime.check_out(bad, src)
    stuff = tmp_path / "stuff"
    stuff.mkdir()
    (stuff / "notes.txt").write_text("mine")
    with pytest.raises(SystemExit):
        build_runtime.check_out(stuff, src)
    assert (stuff / "notes.txt").exists()
    (stuff / "python").mkdir()                         # a python/ folder alone doesn't make it a runtime
    with pytest.raises(SystemExit):
        build_runtime.check_out(stuff, src)
    old = tmp_path / "runtime"
    (old / "python").mkdir(parents=True)
    (old / build_runtime.MARK).write_text("")
    build_runtime.check_out(old, src)                  # an earlier runtime is rebuilt
    build_runtime.check_out(tmp_path / "new", src)     # so is a folder that doesn't exist yet


def test_the_release_needs_both_desktop_version_files_to_agree(tmp_path):
    cargo, lock = (ROOT / release.APP_CARGO).read_text(), (ROOT / release.APP_LOCK).read_text()
    (tmp_path / release.APP_CARGO).parent.mkdir(parents=True)
    assert release.read_app_version(tmp_path) is None                     # no desktop app: nothing to bump
    (tmp_path / release.APP_CARGO).write_text(cargo)
    with pytest.raises(release.ReleaseError, match="one of them is missing"):
        release.read_app_version(tmp_path)
    c2, l2 = release.set_app_versions(cargo, lock, "0.6.0b")
    (tmp_path / release.APP_LOCK).write_text(l2)                          # the lock moved on, Cargo.toml didn't
    with pytest.raises(release.ReleaseError, match="differs"):
        release.read_app_version(tmp_path)
    (tmp_path / release.APP_CARGO).write_text(c2)
    assert release.read_app_version(tmp_path) == "0.6.0"


@pytest.mark.skipif(sys.platform == "win32", reason="runs part of install.sh in bash (install.ps1 is Windows' installer)")
@pytest.mark.parametrize("flags, init_flag, lan", [([], "", None), (["--local-only"], "--local-only", False),
                                                   (["--lan"], "--lan", True), (["--lan", "--local-only"], "--local-only", False)])
def test_install_sh_passes_its_lan_choice_to_init(flags, init_flag, lan, monkeypatch):
    """install.sh's own argument loop, run for real: no flag leaves the choice to brahma init (the LAN for a new
    node, the configured setting on a re-install), --local-only keeps the node to this machine, and the old --lan
    still works. brahma init's parser reads the flag the way the installer means it."""
    import subprocess
    from brahma import cli
    sh = (ROOT / "install.sh").read_text()
    start = sh.index('MODEL="" LAN=""')
    loop = sh[start:sh.index("\ndone\n", start) + len("\ndone\n")]
    out = subprocess.run(["bash", "-c", loop + 'printf %s "$LAN"', "install.sh", *flags],
                         capture_output=True, text=True, check=True).stdout
    assert out == init_flag
    seen = {}
    monkeypatch.setattr(cli, "cmd_init", lambda a: seen.update(lan=a.lan))
    monkeypatch.setattr(cli.usage, "bump", lambda *a, **k: None)
    cli.main(["init", "--model", "marco-nano", *([out] if out else [])])
    assert seen["lan"] is lan


def test_install_ps1_passes_its_lan_choice_to_init():
    """install.ps1 maps -LocalOnly and the old -Lan to the same init flags as install.sh, -LocalOnly first."""
    ps = (ROOT / "install.ps1").read_text()
    assert ('if ($LocalOnly) { $initArgs += "--local-only" } elseif ($Lan) { $initArgs += "--lan" }') in ps


@pytest.mark.skipif(sys.platform == "win32", reason="runs part of install.sh in bash (install.ps1 is Windows' installer)")
@pytest.mark.parametrize("platform, lock", [("darwin-x86_64", "requirements-intel-mac-voice.lock"),
                                            ("darwin-arm64", "requirements-voice.lock"), ("linux-x86_64", "requirements-voice.lock")])
def test_install_sh_lock_line_follows_the_venvs_python(platform, lock, tmp_path):
    """install.sh's lock choice, run for real with a stand-in for the venv's Python."""
    import subprocess
    sh = (ROOT / "install.sh").read_text()
    start = sh.index('LOCK="$SRC/requirements-voice.lock"')
    lines = sh[start:sh.index("\n", sh.index("\n", start) + 1)]
    py = tmp_path / "python"
    py.write_text(f"#!/bin/sh\necho {platform}\n")
    py.chmod(0o755)
    out = subprocess.run(["bash", "-c", f'SRC=/s PY="{py}"\n{lines}\nprintf %s "$LOCK"'],
                         capture_output=True, text=True, check=True).stdout
    assert out == f"/s/{lock}"


@pytest.mark.skipif(sys.platform == "win32", reason="runs part of install.sh in bash (install.ps1 is Windows' installer)")
@pytest.mark.parametrize("os_, cpu, venv_cpu, python, replaced", [
    ("Darwin", "arm64", "x86_64", "cpython-3.12-macos-aarch64-none", True),    # a venv an Intel uv made
    ("Darwin", "arm64", "arm64", "cpython-3.12-macos-aarch64-none", False),
    ("Darwin", "x86_64", "x86_64", "3.12", False),                              # an Intel Mac
    ("Linux", "x86_64", "x86_64", "3.12", False)])
def test_install_sh_makes_an_arm64_venv_on_apple_silicon(os_, cpu, venv_cpu, python, replaced, tmp_path):
    """install.sh's venv step, run for real with stand-ins for uname, uv and an existing venv's Python: on
    Apple silicon it asks uv for an arm64 Python by name and replaces an x86_64 venv left by an Intel uv."""
    import subprocess
    sh = (ROOT / "install.sh").read_text()
    start = sh.index("VENV_PYTHON=3.12")
    block = sh[start:sh.index("\n", sh.index("uv venv --quiet --allow-existing", start))]
    py = tmp_path / "venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f"#!/bin/sh\necho {venv_cpu}\n")
    py.chmod(0o755)
    stubs = (f'uname() {{ [ "$1" = -m ] && echo {cpu} || echo {os_}; }}\nsay() {{ :; }}\n'
             'uv() { printf "%s " "$@"; }\n')
    out = subprocess.run(["bash", "-c", f'BRAHMA_HOME="{tmp_path}"\n{stubs}{block}'],
                         capture_output=True, text=True, check=True).stdout
    assert out.split() == ["venv", "--quiet", "--allow-existing", "--python", python, f"{tmp_path}/venv"]
    assert py.exists() is not replaced


@pytest.mark.skipif(sys.platform == "win32", reason="runs part of install.sh in bash (install.ps1 is Windows' installer)")
@pytest.mark.parametrize("edit", ["", "-e"])
def test_install_sh_builds_brahma_from_a_local_copy(edit, tmp_path):
    """install.sh's Brahma step, run for real with a stand-in for uv: a regular install builds from a copy
    of the package sources in BRAHMA_HOME, so setuptools never writes build/ or egg-info into the checkout
    (on an exFAT drive that step fails); an editable install points uv at the checkout itself."""
    import subprocess
    sh = (ROOT / "install.sh").read_text()
    start = sh.index('PKG="$SRC"')
    block = sh[start:sh.index("\n", sh.index('then rm -rf "$PKG"; fi', start))]
    home = tmp_path / "home"
    home.mkdir()
    seen = tmp_path / "seen"
    stubs = (f'uv() {{ for a; do :; done; ls -A "$a" | tr "\\n" " " > "{seen}"; printf %s "$a"; }}\n')
    out = subprocess.run(["bash", "-c", f'set -euo pipefail\nSRC="{ROOT}" BRAHMA_HOME="{home}" EDIT="{edit}" '
                          f'PY=python\n{stubs}{block}'], capture_output=True, text=True, check=True).stdout
    if edit:
        assert out == str(ROOT)
    else:
        assert out.startswith(f"{home}/brahma-src.")
        assert sorted(seen.read_text().split()) == ["LICENSE", "NOTICE", "README.md", "brahma", "pyproject.toml"]
        assert not Path(out).exists()                     # the copy is gone once Brahma is installed


def test_install_sh_runs_again_as_arm64_from_a_rosetta_terminal():
    sh = (ROOT / "install.sh").read_text()
    assert 'sysctl -n hw.optional.arm64' in sh and 'exec arch -arm64 /bin/bash "$0" "$@"' in sh
    assert sh.index('exec arch -arm64') < sh.index('while [ $# -gt 0 ]')          # before the arguments are used up


@pytest.mark.skipif(sys.platform == "win32", reason="runs install.sh's Rust step in bash")
@pytest.mark.parametrize("os_, silicon, toolchain, installs, used", [
    ("Darwin", "1", "brahma-x86_64", True, "brahma"),      # a Rosetta-era rustup left in ~/.brahma: replaced
    ("Darwin", "1", "brahma-x86_64-arm64-path", True, "brahma"),  # 'arm64' in the path must not count
    ("Darwin", "1", "brahma-arm64", False, "brahma"),      # a native toolchain: used as it is
    ("Darwin", "1", "brahma-partial", True, "brahma"),     # a cargo with no rustup beside it: replaced
    ("Darwin", "1", "system-x86_64", True, "brahma"),      # an Intel rust on PATH: a private arm64 rustup goes in
    ("Darwin", "1", "system-arm64", False, "system"),
    ("Darwin", "1", "none", True, "brahma"),               # no cargo at all: one is installed, as before
    ("Darwin", "0", "system-x86_64", False, "system"),     # an Intel Mac: x86_64 is native there
    ("Darwin", "0", "brahma-x86_64", False, "brahma"),
    ("Linux", "0", "system-x86_64", False, "system")])
def test_install_sh_builds_the_data_plane_with_a_native_rust_on_apple_silicon(os_, silicon, toolchain,
                                                                               installs, used, tmp_path):
    """install.sh's Rust step, run for real with stand-ins for uname, sysctl, say, file and install_rust:
    on Apple silicon a cargo that is not native arm64 -- an Intel Homebrew rust, or the rustup a Rosetta
    terminal's install left in ~/.brahma before the script ran itself again as arm64 -- must not build
    the data plane. A toolchain the script owns is judged by its rustup binary's architecture and
    replaced; a machine's own non-native cargo is left alone and a private arm64 rustup is installed
    instead. Intel Macs and Linux keep their x86_64."""
    import subprocess
    sh = (ROOT / "install.sh").read_text()
    start = sh.index("export RUSTUP_HOME=")
    block = sh[start:sh.index('say "Building', start)]
    # a home whose path says arm64 checks that only the binary's type is read, not its path
    home = tmp_path / ("brahma-arm64-home" if toolchain.endswith("-arm64-path") else "brahma-home")
    stubbin = tmp_path / "bin"
    home.mkdir()
    stubbin.mkdir()

    def fake_brahma(arch):
        """A toolchain in ~/.brahma: the rustup binary and the cargo shim, both real files whose
        first word the stubbed file() reads as the architecture."""
        for p in (home / "cargo" / "bin" / "cargo", home / "rustup" / "bin" / "rustup"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"{arch}\n")
            p.chmod(0o755)

    def fake_system(arch):
        """A cargo on PATH that answers -vV with the host triple, as cargo does."""
        triple = "aarch64" if arch == "arm64" else arch      # the host triple, not uname's name
        stubbin.joinpath("cargo").write_text(
            f'#!/bin/sh\ncase "$1" in -vV) echo "host: {triple}-apple-darwin" ;; esac\n')
        (stubbin / "cargo").chmod(0o755)

    if toolchain in ("brahma-x86_64", "brahma-arm64", "brahma-x86_64-arm64-path"):
        fake_brahma("arm64" if toolchain == "brahma-arm64" else "x86_64")
    elif toolchain == "brahma-partial":                      # a cargo shim, its rustup gone
        fake_brahma("arm64")
        (home / "rustup" / "bin" / "rustup").unlink()
    elif toolchain.startswith("system-"):
        fake_system(toolchain.split("-")[1])
    stubs = (f"uname() {{ echo {os_}; }}\n"
             f'sysctl() {{ [ "{silicon}" = 1 ] && echo 1; }}\n'
             "say() { :; }\n"
             # as file(1) does: "<path>: <type>", or the type alone with -b
             """file() { if [ "$1" = -b ]; then shift; awk '{printf "Mach-O 64-bit executable %s\\n", $1}' "$1"; """
             """else awk -v p="$1" '{printf "%s: Mach-O 64-bit executable %s\\n", p, $1}' "$1"; fi; }\n"""
             "install_rust() { echo INSTALL_RUST\n"
             '  [ -e "$CARGO_HOME/bin/cargo" ] && echo OLD_CARGO_PRESENT || echo OLD_CARGO_GONE\n'
             '  mkdir -p "$CARGO_HOME/bin" "$RUSTUP_HOME/bin"\n'
             '  printf "arm64\\n" > "$CARGO_HOME/bin/cargo"\n'
             '  printf "arm64\\n" > "$RUSTUP_HOME/bin/rustup"\n'
             '  chmod +x "$CARGO_HOME/bin/cargo" "$RUSTUP_HOME/bin/rustup"\n'
             " }\n")
    env = {"PATH": f"{stubbin}:/usr/bin:/bin", "BRAHMA_HOME": str(home)}
    out = subprocess.run(["bash", "-c", stubs + block + "\ncommand -v cargo\n"],
                         capture_output=True, text=True, check=True, env=env).stdout
    lines = out.split()
    assert ("INSTALL_RUST" in lines) is installs
    if installs and toolchain in ("brahma-x86_64", "brahma-x86_64-arm64-path", "brahma-partial"):
        assert "OLD_CARGO_GONE" in lines                        # the old home went before the reinstall
    want = home / "cargo" / "bin" / "cargo" if used == "brahma" else stubbin / "cargo"
    assert lines[-1] == str(want)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX stand-ins (#!/bin/sh scripts) for the system tools")
@pytest.mark.parametrize("os_, uid, have, missing, hint", [
    ("Linux", 1000, ["curl", "apt-get"], "cc", "sudo apt-get update && sudo apt-get install -y curl build-essential"),
    ("Linux", 0, ["curl", "apt-get"], "cc", "    apt-get update && apt-get install -y curl build-essential"),  # root in a container: no sudo
    ("Linux", 1000, ["cc", "dnf"], "curl", "sudo dnf install -y curl gcc"),
    ("Linux", 1000, ["pacman"], "curl cc", "sudo pacman -S --needed curl base-devel"),
    ("Darwin", 501, ["curl"], "xcode-cli", "xcode-select --install")])
def test_install_sh_stops_before_downloading_when_system_tools_are_missing(os_, uid, have, missing, hint, tmp_path):
    """install.sh, run for real with stand-ins for uname and id, on a PATH that holds only the named tools (and
    the shell's own): a fresh machine without curl or a C compiler gets the one command that installs them (no sudo
    for root), and nothing is downloaded or written to BRAHMA_HOME (a missing `cc` used to fail minutes in, after
    2 GB of downloads, at Rust's linker). On Darwin, xcode-select is absent, so the Command Line Tools count as
    missing."""
    import os
    import shutil
    import subprocess
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for tool in ("bash", "dirname", "mkdir", "cat", "sed"):
        os.symlink(shutil.which(tool), bin_ / tool)
    stubs = {"uname": f"[ \"$1\" = -m ] && echo x86_64 || echo {os_}", "id": f"echo {uid}",
             **{tool: "exit 0" for tool in have}}
    for tool, body in stubs.items():
        (bin_ / tool).write_text(f"#!/bin/sh\n{body}\n")
        (bin_ / tool).chmod(0o755)
    home = tmp_path / "home"
    r = subprocess.run([str(bin_ / "bash"), str(ROOT / "install.sh"), "--no-service"], capture_output=True, text=True,
                       env={"PATH": str(bin_), "HOME": str(home), "BRAHMA_HOME": str(home / ".brahma")})
    assert r.returncode == 1
    assert f"missing: {missing})" in r.stdout and hint in r.stdout
    assert not home.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX stand-ins (#!/bin/sh scripts) for the system tools")
@pytest.mark.parametrize("instances, stops", [([], True), (["C:/BuildTools"], False),
                                              (["C:/VS2026", "C:/BuildTools2022"], False)])
def test_install_ps1_checks_for_the_cpp_build_tools_before_downloading(instances, stops, tmp_path):
    """install.ps1, run for real (pwsh) with a stand-in vswhere: no instance with the C++ tools stops it before any
    download with the winget command; any instance that has them (not only the newest) lets it go on. vswhere
    decides, as it does for Rust: a link.exe on PATH may be GNU coreutils' (Git's Unix tools)."""
    import os
    import shutil
    import subprocess
    pwsh = shutil.which("pwsh")
    if not pwsh:
        pytest.skip("needs PowerShell (pwsh)")
    ps = (ROOT / "install.ps1").read_text()
    assert "Get-Command link.exe" not in ps
    vswhere = tmp_path / "pf86" / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vswhere.parent.mkdir(parents=True)
    vswhere.write_text("#!/bin/sh\n" + "".join(f"echo {i}\n" for i in instances))
    vswhere.chmod(0o755)
    home = tmp_path / "brahma-home"
    env = {**os.environ, "ProgramFiles(x86)": str(tmp_path / "pf86"), "LOCALAPPDATA": str(tmp_path),
           "BRAHMA_HOME": str(home)}
    r = subprocess.run([pwsh, "-NoProfile", "-File", str(ROOT / "install.ps1"), "-NoService"], capture_output=True,
                       text=True, env=env, timeout=60)
    hint = "Microsoft.VisualStudio.Workload.VCTools"
    if stops:
        assert r.returncode == 1 and hint in r.stdout and not home.exists()
    else:
        assert hint not in r.stdout and home.exists()      # past the check (it fails later: no icacls on Linux)


def test_installers_check_the_native_kernels_with_an_isolated_python():
    """The check runs from the checkout, whose brahma/ (without the built _native) would shadow the installed
    package without -I: every clean install printed an ImportError traceback there, though the node had them."""
    for name in ("install.sh", "install.ps1"):
        line = next(l for l in (ROOT / name).read_text().splitlines() if "_native.self_check()" in l)
        assert " -I -c " in line, name


def test_installers_run_a_command_the_package_installs():
    """pyproject.toml renamed `brahma` to `mybrahma` while both installers still ran venv/bin/brahma: a new
    install stopped before `init`, and an upgrade left ~/.local/bin/brahma pointing at nothing."""
    scripts = set(re.findall(r'^([\w-]+) = "brahma\.', (ROOT / "pyproject.toml").read_text(), re.M))
    sh = set(re.findall(r'"\$BRAHMA_HOME/venv/bin/([\w-]+)"', (ROOT / "install.sh").read_text()))
    ps = set(re.findall(r'"venv\\Scripts\\([\w-]+)\.exe"', (ROOT / "install.ps1").read_text()))
    not_ours = {"python", "brahma-expertd"}         # the virtualenv's own, and the one the installer copies there
    assert sh - not_ours and sh - not_ours <= scripts
    assert ps - not_ours and ps - not_ours <= scripts


def test_strip_skips_the_libraries_auditwheel_rewrote(tmp_path, monkeypatch):
    # binutils 2.38 strip leaves patchelf'd libraries unloadable (numpy's openblas, 18 Dec 2026)
    for rel in ("numpy/_core/_multiarray_umath.so", "numpy.libs/libscipy_openblas64_.so",
                "torch/lib/libtorch_cpu.so", "tokenizers/tokenizers.abi3.so"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 10)
    stripped = []
    monkeypatch.setattr(build_runtime.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: "/usr/bin/strip")
    monkeypatch.setattr(build_runtime.subprocess, "run",
                        lambda cmd, **kw: stripped.append(Path(cmd[-1]).relative_to(tmp_path).as_posix())
                        or type("R", (), {"returncode": 0})())
    build_runtime.strip_libraries(tmp_path)
    assert sorted(stripped) == ["tokenizers/tokenizers.abi3.so", "torch/lib/libtorch_cpu.so"]


def test_torchvision_can_find_torch_in_the_linux_app(tmp_path, monkeypatch):
    # linuxdeploy: "Could not find dependency: libc10.so" stopped the 0.5.2683b AppImage (25 Dec 2026)
    monkeypatch.setattr(build_runtime.platform, "system", lambda: "Linux")
    calls = []
    monkeypatch.setattr(build_runtime.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: f"/usr/bin/{name}")
    build_runtime.link_torchvision(tmp_path)        # not installed: nothing to do
    assert calls == []
    (tmp_path / "torchvision").mkdir()
    (tmp_path / "torchvision" / "_C_stable.so").write_bytes(b"x")
    build_runtime.link_torchvision(tmp_path)
    (cmd,) = calls
    assert cmd[:2] == ["/usr/bin/patchelf", "--set-rpath"] and "$ORIGIN/../torch/lib" in cmd[2].split(":")
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="patchelf"):
        build_runtime.link_torchvision(tmp_path)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux libraries")
def test_the_linux_runtime_links_only_what_every_machine_has(tmp_path, monkeypatch):
    # a package linked the build machine's libtiff.so.5, and the camera failed on Ubuntu 24.04
    links = {"pkg.so": "libc.so.6 libz-1a.so", "libz-1a.so": "ld-linux-x86-64.so.2"}
    for name in links:
        (tmp_path / name).write_bytes(b"\x7fELF")
    monkeypatch.setattr(build_runtime.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(stdout="".join(
        f" 0x1 (NEEDED)  Shared library: [{n}]\n" for n in links[Path(cmd[-1]).name].split())))
    build_runtime.check_links(tmp_path)
    links["pkg.so"] += " libtiff.so.5"
    with pytest.raises(SystemExit, match=r"libtiff\.so\.5: pkg\.so"):
        build_runtime.check_links(tmp_path)


def test_the_build_stops_when_a_compiled_package_no_longer_imports(monkeypatch):
    def fake(errors):
        def run(cmd, **kw):
            err = errors.get(cmd[-1].removeprefix("import "), "")
            return type("R", (), {"returncode": 1 if err else 0, "stderr": err})()
        return run
    broken = "ImportError: libscipy_openblas64_.so: ELF load command address/offset not page-aligned"
    for errors, fails in (({"numpy": broken}, "numpy"),
                          ({"numpy": "ModuleNotFoundError: No module named 'numpy'"}, "numpy"),
                          ({"brahma._native": "ModuleNotFoundError: No module named 'grpc'"}, "brahma._native")):
        monkeypatch.setattr(build_runtime.subprocess, "run", fake(errors))
        with pytest.raises(SystemExit, match=f"{fails} no longer imports"):
            build_runtime.check_imports(Path("python3"))
    # a --no-native build has no brahma._native at all
    monkeypatch.setattr(build_runtime.subprocess, "run",
                        fake({"brahma._native": "ModuleNotFoundError: No module named 'brahma._native'"}))
    build_runtime.check_imports(Path("python3"))


@pytest.mark.parametrize("target, cross, py_rel, exe", [
    ("aarch64-apple-darwin", None, "python/bin/python3", "brahma-expertd"),
    ("x86_64-apple-darwin", "x86_64-apple-darwin", "python/bin/python3", "brahma-expertd"),
    ("x86_64-pc-windows-msvc", None, "python/python.exe", "brahma-expertd.exe"),
])
def test_the_runtime_ships_brahma_expertd_where_the_node_looks(target, cross, py_rel, exe, tmp_path, monkeypatch):
    # the node exits at start without its gRPC front (Mac 1, 18 Dec 2026): it must sit beside the interpreter
    src, out = tmp_path / "src", tmp_path / "out"
    py = out / py_rel
    py.parent.mkdir(parents=True)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: "/usr/bin/cargo")
    cmds = []

    def cargo(cmd, **kw):
        cmds.append([str(c) for c in cmd])
        built = src / "native" / "target" / (cross or "") / "release" / exe
        built.parent.mkdir(parents=True, exist_ok=True)
        built.write_text(kw["env"]["BRAHMA_GGML_CPU"])
    monkeypatch.setattr(build_runtime, "run", cargo)
    assert build_runtime.build_expertd(py, src, target, cross)
    # never the building machine's own CPU: 0.5.2523b, built on a server with AVX-512, crashed on a PC without
    assert (py.parent / exe).read_text() == "base"
    fast = py.parent / build_runtime.expertd_name(target, "fast")
    assert fast.name.startswith("brahma-expertd-fast")
    assert fast.exists() == (target != "x86_64-apple-darwin") and (not fast.exists() or fast.read_text() == "fast")
    assert cmds[0][:2] == ["cargo", "build"] and "brahma-expertd" in cmds[0]
    assert ("--target" in cmds[0]) == bool(cross)
    assert build_runtime.expertd_name(target) == exe


@pytest.mark.parametrize("target, cross, py_rel, exe", [
    ("x86_64-apple-darwin", "x86_64-apple-darwin", "python/bin/python3", "brahma-hands"),
    ("x86_64-pc-windows-msvc", None, "python/python.exe", "brahma-hands.exe"),
])
def test_the_runtime_ships_brahma_hands_and_starts_it_once(target, cross, py_rel, exe, tmp_path, monkeypatch):
    src, py = tmp_path / "src", tmp_path / "out" / py_rel
    py.parent.mkdir(parents=True)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: "/usr/bin/cargo")

    def cargo(cmd, cwd):
        assert ("--target" in cmd) == bool(cross) and cwd == src / "native" / "hands"
        built = cwd / "target" / (cross or "") / "release" / exe
        built.parent.mkdir(parents=True, exist_ok=True)
        built.write_text("hands")
    said = ['{"error":"not a request","id":1}', ""]
    monkeypatch.setattr(build_runtime, "run", cargo)
    monkeypatch.setattr(build_runtime.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(stdout=said.pop(0), stderr="no library"))
    assert build_runtime.build_hands(py, src, target, cross) and (py.parent / exe).read_text() == "hands"
    with pytest.raises(SystemExit, match="no library"):        # one that does not start is not shipped
        build_runtime.build_hands(py, src, target, cross)


def test_the_windows_runtime_carries_microsofts_cpp_runtime(tmp_path, monkeypatch):
    # torch could not load c10.dll on a fresh Windows (22 Dec 2026): it has no C++ runtime of its own
    vs = tmp_path / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    vs.parent.mkdir(parents=True)
    vs.touch()
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path))
    py = tmp_path / "python" / "python.exe"
    py.parent.mkdir()
    dlls = []
    for version in ("14.44", "14.29"):
        for name in ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            dll = tmp_path / version / name
            dll.parent.mkdir(exist_ok=True)
            dll.write_text(version)
            dlls.append(str(dll))
    found = {"CRT": dlls}

    def vswhere(cmd, **kw):
        lines = next((v for k, v in found.items() if f".{k}" in cmd[-1]), [])
        return type("R", (), {"stdout": "\n".join(lines) + "\n"})()
    monkeypatch.setattr(build_runtime.subprocess, "run", vswhere)
    build_runtime.add_vc_runtime(py, "x86_64-pc-windows-msvc")
    assert (py.parent / "msvcp140.dll").read_text() == "14.44"
    found["CRT"] = dlls[1:3]
    with pytest.raises(SystemExit, match="No msvcp140.dll"):
        build_runtime.add_vc_runtime(py, "x86_64-pc-windows-msvc")


def test_a_runtime_without_cargo_has_no_expertd(tmp_path, monkeypatch):
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: None)
    assert not build_runtime.build_expertd(tmp_path / "python3", tmp_path, "x86_64-unknown-linux-gnu")


def test_a_relative_cargo_target_dir_is_found_where_cargo_puts_it(tmp_path, monkeypatch):
    src, py = tmp_path / "src", tmp_path / "out" / "python" / "bin" / "python3"
    py.parent.mkdir(parents=True)
    monkeypatch.setenv("CARGO_TARGET_DIR", "tgt")
    monkeypatch.setattr(build_runtime.shutil, "which", lambda name: "/usr/bin/cargo")

    def cargo(cmd, **kw):   # cargo runs in native/, so a relative target dir is native/tgt
        built = src / "native" / "tgt" / "release" / "brahma-expertd"
        built.parent.mkdir(parents=True, exist_ok=True)
        built.write_bytes(b"x")
    monkeypatch.setattr(build_runtime, "run", cargo)
    assert build_runtime.build_expertd(py, src, "x86_64-unknown-linux-gnu")
    assert (py.parent / "brahma-expertd").is_file()


@pytest.mark.parametrize("change, refusal", [
    ("missing", "no smoke.json"),
    ("failed", "smoke test failed"),
    ("other", "not one of these installers"),
    ("not bumped", "version 0.5.1237b, not 0.6.0"),
])
def test_release_assets_refuse_a_target_whose_node_did_not_start(change, refusal, tmp_path):
    # the 18 Dec 2026 builds shipped without brahma-expertd: their node never started, and nothing checked
    _artifacts(tmp_path / "a", signed=True)
    win = tmp_path / "a" / "desktop-x86_64-pc-windows-msvc"
    setup = win / "nsis" / "Mybrahma_0.6.0_x64-setup.exe"
    if change == "missing":
        (win / "smoke.json").unlink()
    elif change == "failed":
        _smoke(win, setup, ok=False)
    elif change == "not bumped":
        _smoke(win, setup, ok=True, brahma="0.5.1237b")
    else:
        other = tmp_path / "older-setup.exe"
        other.write_bytes(b"an older build")
        _smoke(win, other, ok=True)
    with pytest.raises(SystemExit, match=refusal):
        release_assets.collect(tmp_path / "a", tmp_path / "out", "v0.6.0b", "0.6.0")


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in interpreter is a #! script")
@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_smoke_node_fails_a_node_that_exits_and_passes_one_that_serves(tmp_path, monkeypatch, platform):
    smoke_node = _load("smoke_node", DESKTOP / "scripts" / "smoke_node.py")
    monkeypatch.setattr(smoke_node.sys, "platform", platform)
    runtime = tmp_path / "Mybrahma.app" / "Contents" / "Resources" / "runtime"
    (runtime / "python" / "bin").mkdir(parents=True)
    (runtime / "models" / "granite-1b").mkdir(parents=True)
    (runtime / "models" / "granite-1b" / "arch.json").write_text("{}")
    browser = runtime / "python" / "bin" / "tools" / "browser" / "chrome-headless-shell"
    browser.parent.mkdir(parents=True)
    browser.write_text("#!/bin/sh\necho '<p>A golden egg</p>'\n")
    browser.chmod(0o755)
    fake = runtime / "python" / "bin" / "python3"
    # a stand-in interpreter: `init` succeeds, `run` either dies like the 18 Dec node or serves /chat
    fake.write_text(f"""#!{sys.executable}
import json, os, sys, http.server
if "init" in sys.argv:
    port = sys.argv[sys.argv.index("--dashboard-port") + 1]
    open(os.path.join(os.environ["BRAHMA_HOME"], "dash"), "w").write(port)
    sys.exit(0)
if os.environ.get("SMOKE_FAKE") == "exit":
    sys.exit("node 1: no brahma-expertd binary, the node's gRPC front")
port = int(open(os.path.join(os.environ["BRAHMA_HOME"], "dash")).read())
os.makedirs(os.path.join(os.environ["BRAHMA_HOME"], "run"))
open(os.path.join(os.environ["BRAHMA_HOME"], "run", f"dashboard-{{port}}.json"), "w").write('{{"secret": "k"}}')
class Node(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = {{"/chat": b"<html>chat</html>", "/api/info": b'{{"model": "granite-1b"}}',
                "/api/netmap": b'{{"nodes": []}}',
                "/api/models": b'{{"adding": {{"key": "camera", "state": "done"}}}}',
                "/api/capabilities": json.dumps({{"capabilities": [{{"parts": [
                    {{"ref": "perception.hearing"}},
                    {{"ref": "perception.vision", "add": {{"key": "camera"}}}}]}}]}}).encode()}}.get(self.path)
        if self.headers.get("X-Brahma-Local") != "k":
            body = None
        self.send_response(200 if body else 401)
        self.end_headers()
        self.wfile.write(body or b"")
    def do_POST(self):
        fake = os.environ.get("SMOKE_FAKE")
        if self.path in ("/api/senses/say", "/api/senses/listen"):
            self.send_response(503 if fake == "mute" else 200)
            self.end_headers()
            return self.wfile.write(json.dumps({{"error": "the senses host did not start"}} if fake == "mute" else
                                               {{"engine": "stub", "wav_b64": "A" * 20000}}).encode())
        self.send_response(200)
        self.end_headers()
        if self.path == "/api/connectors/call":
            answers = "New_York Example Domain Smoke test: Memory saves. Title: Example Domain"
            return self.wfile.write(json.dumps({{"content": "uvx is not installed" if fake == "bare" else answers}}).encode())
        if self.path in ("/api/models/add", "/api/senses/heartbeat"):
            return self.wfile.write(b'{{"ok": true}}')
        if self.path == "/api/senses/eyes/look":
            errors = {{"model_errors": {{"objects": "no model"}}}} if fake == "blind" else {{}}
            return self.wfile.write(json.dumps({{"report": errors, "summary": "nobody"}}).encode())
        Node.asked = getattr(Node, "asked", 0) + 1
        reply = "" if fake == "empty" or (fake == "crowd" and Node.asked > 12) else "Paris."
        self.wfile.write(b"data: " + json.dumps({{"type": "token", "text": reply}}).encode() + b"\\n\\n")
http.server.ThreadingHTTPServer(("127.0.0.1", port), Node).serve_forever()
""")
    fake.chmod(0o755)
    if platform == "darwin":    # the Mac app runs the node as its own executable, never as the bundled python3
        app = runtime.parent.parent / "MacOS" / "mybrahma"
        app.parent.mkdir()
        fake.rename(app)
        fake.write_text("#!/bin/sh\nexit 9\n")
        fake.chmod(0o755)
    installer = tmp_path / "Mybrahma.AppImage"
    installer.write_bytes(b"app")
    monkeypatch.setenv("SMOKE_FAKE", "exit")
    assert smoke_node.main([str(runtime), "--artifact", str(installer), "--out", str(tmp_path / "s.json"),
                            "--timeout", "30"]) == 1
    r = json.loads((tmp_path / "s.json").read_text())
    assert not r["ok"] and "exited" in r["reason"] and "no brahma-expertd" in r["log"]
    monkeypatch.setenv("SMOKE_FAKE", "empty")
    assert smoke_node.main([str(runtime), "--artifact", str(installer), "--out", str(tmp_path / "s.json"),
                            "--timeout", "60"]) == 1
    assert "wrong reply" in json.loads((tmp_path / "s.json").read_text())["reason"]
    monkeypatch.setenv("SMOKE_FAKE", "serve")
    assert smoke_node.main([str(runtime), "--artifact", str(installer), "--out", str(tmp_path / "s.json"),
                            "--timeout", "60"]) == 0
    r = json.loads((tmp_path / "s.json").read_text())
    assert r["ok"] and r["sha256"] == hashlib.sha256(b"app").hexdigest() and r["rounds"] == 0
    assert r["voice"] == "stub", "Settings > Test voice was pressed"
    assert r["camera"] == "nobody", "the live camera's models were added and looked"
    for fake, why in (("bare", "uvx is not installed"), ("mute", "senses host did not start"), ("blind", "no model")):
        monkeypatch.setenv("SMOKE_FAKE", fake)
        assert smoke_node.main([str(runtime), "--artifact", str(installer), "--out", str(tmp_path / "s.json"),
                                "--timeout", "60"]) == 1
        assert why in json.loads((tmp_path / "s.json").read_text())["reason"]
    for fake, rc in (("serve", 0), ("crowd", 1)):             # crowd: the second round of 8 goes wrong
        monkeypatch.setenv("SMOKE_FAKE", fake)
        assert smoke_node.main([str(runtime), "--artifact", str(installer), "--out", str(tmp_path / "s.json"),
                                "--timeout", "60", "--rounds", "2"]) == rc
    r = json.loads((tmp_path / "s.json").read_text())
    assert not r["ok"] and "8 chats at once failed" in r["reason"] and "round 2" in r["reason"]


def test_smoke_node_draws_different_ports():
    smoke_node = _load("smoke_node", DESKTOP / "scripts" / "smoke_node.py")
    for _ in range(20):
        a, b = smoke_node.free_ports(2)
        assert a != b
