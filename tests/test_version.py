# SPDX-License-Identifier: AGPL-3.0-only
"""Version control: one version source, protocol compatibility on the wire, release tooling."""
import importlib
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

import brahma
from brahma import version

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import release  # noqa: E402


# -- one version, everywhere --------------------------------------------------------------

def test_version_is_consistent_across_pyproject_package_and_changelog():
    py = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert "version" not in py["project"] and "version" in py["project"]["dynamic"]
    assert py["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "brahma.version.__version__"}
    assert brahma.__version__ == version.__version__ == release.read_version(ROOT)
    assert release.RELEASE.fullmatch(version.__version__)              # X.Y.Z, or X.Y.Zb in the beta
    log = (ROOT / "CHANGELOG.md").read_text()
    assert "## [Unreleased]" in log
    assert release.changelog_versions(log)[0] == version.__version__     # newest released section
    assert version.PROTOCOL == f"{version.PROTOCOL_MAJOR}.{version.PROTOCOL_MINOR}"


def test_protocol_check():
    assert version.check(version.PROTOCOL)[0] == "ok"
    assert version.check(f"{version.PROTOCOL_MAJOR}.{version.PROTOCOL_MINOR + 3}")[0] == "ok"   # minors may differ
    assert version.check(None)[0] == "invalid"
    verdict, why = version.check(f"{version.PROTOCOL_MAJOR + 1}.0")
    assert verdict == "major" and "incompatible" in why
    for junk in ("1", "1.0.0", "x.y", "1." + "9" * 40, True, [1], {"a": 1}, -1, version.PROTOCOL_MAJOR):
        assert version.check(junk)[0] == "invalid"
    assert version.clean_software("0.3.0rc1+g1a2b") == "0.3.0rc1+g1a2b"
    for junk in ("\x1b[31mred", "<b>x</b>", "1" * 40, "", 7):
        assert version.clean_software(junk) is None


# LAN beacons of another major: native/dataplane/tests/membership.rs (discovery is in brahma-expertd).

OTHER = f"{version.PROTOCOL_MAJOR + 1}.0"


# -- federation records and the handshake ------------------------------------------------------
# Records carry the versions, and a record or hello of another major (or none, or a junk protocol) is
# refused, counted, and logged only for allowlisted keys: the handshake is in brahma-expertd
# (native/dataplane/tests/federation.rs).


# -- CLI ------------------------------------------------------------------------------------------

def _cli(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    return importlib.reload(cli)


def test_cli_version_and_update(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.strip() == f"brahma {version.__version__} (Brahma protocol {version.PROTOCOL})"
    calls = []
    real_run = cli.subprocess.run
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or real_run(cmd, **kw))
    repo = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))
    monkeypatch.setattr(cli, "_install_kind", lambda: ("source", repo, True))   # not this machine's venv
    cli.main(["update"])
    out = capsys.readouterr().out
    assert out.startswith(f"brahma {version.__version__}") and "running from the source tree" in out
    assert "checkout vX.Y.Z" in out and "service restart" in out
    assert sorted(c[3] for c in calls) == ["describe", "tag"] and ["--list", "v*"] == calls[1][4:6]  # reads only
    monkeypatch.setattr(cli, "_install_kind", lambda: ("copy", "/src/brahma", False))     # what install.sh makes
    import platform
    monkeypatch.setattr(platform, "machine", lambda: "arm64")     # an Intel Mac runner would name its own lock
    cli.main(["update"])
    out = capsys.readouterr().out
    assert "a copy, as install.sh does" in out and "-r '/src/brahma/requirements-voice.lock'" in out
    assert "--no-deps --no-build-isolation --reinstall-package brahma-mesh '/src/brahma'" in out
    assert ("download.pytorch.org/whl/cpu" in out) == (sys.platform != "darwin") and "&&" not in out
    for plat, wants_index in (("linux", True), ("win32", True), ("darwin", False)):
        monkeypatch.setattr(cli.sys, "platform", plat)
        cli.main(["update"])
        out = capsys.readouterr().out
        assert ("--require-hashes --extra-index-url https://download.pytorch.org/whl/cpu" in out) == wants_index
    from brahma import edition                          # the enterprise install.sh installs requirements.lock
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(edition, "EXCLUDED", {"kokoro": "Kokoro is not in this build."})
    cli.main(["update"])
    assert "-r '/src/brahma/requirements.lock'" in capsys.readouterr().out


def test_install_kind_reads_pip_metadata(tmp_path, monkeypatch):
    import importlib.metadata as md
    cli = _cli(tmp_path, monkeypatch)
    here = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))
    src = tmp_path / "checkout"
    (src / ".git").mkdir(parents=True)

    class Dist:
        def __init__(self, direct, location):
            self.direct, self.location = direct, location

        def read_text(self, name):
            return json.dumps(self.direct)

        def locate_file(self, p):
            return self.location
    cases = [({"url": src.as_uri(), "dir_info": {}}, here, ("copy", str(src), True)),          # install.sh
             ({"url": Path(here).as_uri(), "dir_info": {"editable": True}}, "/x", ("editable", here, True)),
             ({"url": "https://files.example/brahma.whl", "archive_info": {}}, here, ("wheel", here, False)),
             ({"url": src.as_uri(), "dir_info": {}}, "/elsewhere", ("source", here, True))]   # another install
    for direct, location, want in cases:
        monkeypatch.setattr(md, "distribution", lambda name, d=Dist(direct, location): d)
        assert cli._install_kind() == want


def test_status_shows_versions_and_refused_peers(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    os.makedirs(cli.HOME)
    cli.save_config({"node_id": 7, "host": "127.0.0.1", "port": 1, "dashboard_port": 2, "model_dir": "/m/granite"})
    minor = f"{version.PROTOCOL_MAJOR}.{version.PROTOCOL_MINOR + 1}"
    pages = {"/api/info": {"nodes": 2, "model": "granite", **version.describe(),
                           "refused_peers": [{"node_id": 9, "host": "10.0.0.9", "protocol": "2.0",
                                              "software": "9.0.0", "reason": "incompatible\x1b[2J"}]},
             "/api/state": {"nodes": [{"node_id": 7, "tier": "mid", "capacity": 1.0, **version.describe()},
                                      {"node_id": 8, "tier": "mid", "capacity": 1.0, "software": "0.2.1",
                                       "protocol": minor}]},
             "/api/graph?status=1": {}}
    looked = []
    monkeypatch.setattr(cli, "dash_port", lambda cfg: looked.append(cfg["dashboard_port"]) or cfg["dashboard_port"])
    monkeypatch.setattr(cli, "_get", lambda port, path, timeout=5: pages[path] if port == 2 else None)
    cli.cmd_status(None)
    out = capsys.readouterr().out
    assert looked == [2] and "http://127.0.0.1:2/chat" in out      # the port looked up once (each lookup runs ps)
    assert f"version {version.__version__} protocol {version.PROTOCOL}" in out
    assert f"version 0.2.1 protocol {minor}" in out
    assert "refused node 9 at 10.0.0.9 (software 9.0.0): incompatible" in out and "\x1b" not in out


# -- scripts/release.py ------------------------------------------------------------------------

LOG = """# Changelog

## [Unreleased]

### Added

- A thing.

## [0.2.0] - 2026-11-10

- First.

[Unreleased]: https://example.org/r/compare/c0777c8...HEAD
[0.2.0]: https://example.org/r/commit/c0777c8
"""


def test_version_and_changelog_rotation():
    assert release.set_version('x = 1\n__version__ = "0.2.0"\n', "0.2.1") == 'x = 1\n__version__ = "0.2.1"\n'
    out = release.rotate_changelog(LOG, "0.2.1", "2026-11-12")
    assert "## [Unreleased]\n\n## [0.2.1] - 2026-11-12\n\n### Added\n\n- A thing." in out
    assert "[Unreleased]: https://example.org/r/compare/v0.2.1...HEAD" in out
    assert "[0.2.1]: https://example.org/r/compare/c0777c8...v0.2.1" in out
    assert release.changelog_versions(out) == ["0.2.1", "0.2.0"]
    with pytest.raises(release.ReleaseError, match="no changes"):
        release.rotate_changelog(out, "0.2.2", "2026-11-13")                 # Unreleased is empty now
    with pytest.raises(release.ReleaseError, match="already"):
        release.rotate_changelog(LOG, "0.2.0", "2026-11-12")
    real = (ROOT / "CHANGELOG.md").read_text()
    if re.search(r"^\s*- ", release.unreleased_body(real), re.M):
        release.rotate_changelog(real, "9.9.9", "2026-01-01")                    # the real file rotates
    else:                    # scripts/release.py runs the suite after rotating, so Unreleased is empty
        assert release.changelog_versions(real)[0] == release.read_version(ROOT)


def _release_key(where, mode=0o600):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()                       # throwaway, in a temp dir, for this test only
    where.mkdir(exist_ok=True)
    path = where / "release.key"
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    path.chmod(mode)
    pub = where / "release.pub"
    pub.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM,
                                                  serialization.PublicFormat.SubjectPublicKeyInfo))
    return str(path), str(pub)


def test_checksums_signature_and_verify(tmp_path):
    out = tmp_path / "dist"
    out.mkdir()
    (out / "brahma_mesh-0.2.1-py3-none-any.whl").write_bytes(b"wheel")
    (out / "brahma_mesh-0.2.1.tar.gz").write_bytes(b"sdist")
    (out / ".gitignore").write_text("*")
    sums = release.write_sums(out).read_text().splitlines()
    assert [s.split("  ")[1] for s in sums] == ["brahma_mesh-0.2.1-py3-none-any.whl", "brahma_mesh-0.2.1.tar.gz"]
    key, pub = _release_key(tmp_path / "keys")
    sig, pub_hex = release.sign_sums(out, key, root=ROOT)
    assert len(sig.read_bytes()) == 64
    assert release.verify(out, pub) == release.verify(out, pub_hex) == release.verify(out, None)
    (out / "brahma_mesh-0.2.1.tar.gz").write_bytes(b"tampered")
    with pytest.raises(release.ReleaseError, match="mismatch"):
        release.verify(out, pub)
    _, other = _release_key(tmp_path / "other")
    with pytest.raises(release.ReleaseError, match="does not verify"):
        release.verify(out, other)
    (out / "SHA256SUMS").write_text("0" * 64 + "  ../../etc/passwd\n")
    with pytest.raises(release.ReleaseError, match="malformed"):
        release.verify(out, None)


def test_release_key_must_be_private_and_outside_the_repo(tmp_path):
    out = tmp_path / "dist"
    out.mkdir()
    (out / "a.whl").write_bytes(b"x")
    release.write_sums(out)
    if sys.platform != "win32":                  # Windows has no group/other bits to refuse a key by
        loose, _ = _release_key(tmp_path / "loose", mode=0o644)
        with pytest.raises(release.ReleaseError, match="readable by other users"):
            release.sign_sums(out, loose, root=ROOT)
    inside, _ = _release_key(tmp_path / "repo")
    with pytest.raises(release.ReleaseError, match="inside the repository"):
        release.sign_sums(out, inside, root=tmp_path)


def _fake_repo(tmp_path, monkeypatch, fail_on=None):
    (tmp_path / "brahma").mkdir()
    (tmp_path / "brahma" / "version.py").write_text('__version__ = "0.2.0"\n')
    (tmp_path / "CHANGELOG.md").write_text(LOG)
    calls = []

    def run(cmd, root, env=None, capture=True):
        calls.append(cmd)
        if fail_on and fail_on in cmd:
            raise release.ReleaseError("boom")
        return ""
    monkeypatch.setattr(release, "run", run)
    return calls


def _args(tmp_path, **kv):
    import argparse
    return argparse.Namespace(**{"root": str(tmp_path), "version": "0.7.1b", "build": 1, "date": "2026-11-12",
                                 "dry_run": False, "skip_tests": False, "skip_build": True, "no_tag": False,
                                 "no_isolation": False, "allow_dirty": False, "mybrahma": None, "no_mybrahma": True,
                                 **kv})


def test_cut_commits_and_tags_without_pushing(tmp_path, monkeypatch):
    calls = _fake_repo(tmp_path, monkeypatch)
    release.cut(_args(tmp_path))
    assert release.read_version(tmp_path) == "0.7.1b"
    assert "## [0.7.1b] - 2026-11-12" in (tmp_path / "CHANGELOG.md").read_text()
    git = [c[1:] for c in calls if c[0] == "git"]
    assert ["status", "--porcelain"] in git and ["tag", "--list", "v0.7.1b"] in git
    assert ["commit", "-q", "-m", "Release v0.7.1b"] in git
    assert any(c[:3] == ["tag", "-a", "v0.7.1b"] for c in git)
    assert not any("push" in c for c in git)
    assert any(c[1:3] == ["-m", "pytest"] for c in calls)                    # tests ran first


def test_cut_signs_the_tag_with_the_release_key_and_refuses_an_unsigned_release_once_keys_are_pinned(tmp_path, monkeypatch):
    from brahma import updater
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    calls = _fake_repo(tmp_path, monkeypatch)
    key, _ = _release_key(tmp_path.parent / (tmp_path.name + "-keys"))          # outside the repository
    monkeypatch.setenv("BRAHMA_RELEASE_KEY", str(key))
    pub = release.public_key_hex(release._load_private_key(str(key), tmp_path))
    monkeypatch.setattr(release, "run", lambda cmd, root, env=None, capture=True:
                        (calls.append(cmd), "c" * 40 + "\n" if cmd[1] == "rev-parse" else "")[1])
    release.cut(_args(tmp_path))
    message = next(c for c in calls if c[:2] == ["git", "tag"] and "-a" in c)[-1]
    sig = updater.SIGNATURE.search(message).group(1)
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub)).verify(bytes.fromhex(sig), updater.statement("v0.7.1b", "c" * 40))

    (tmp_path / "brahma" / "version.py").write_text('__version__ = "0.2.0"\n')
    (tmp_path / "CHANGELOG.md").write_text(LOG)
    (tmp_path / "brahma" / "updater.py").write_text(f'SOFTWARE_KEYS: tuple[str, ...] = ("{"0" * 64}",)\n')
    with pytest.raises(release.ReleaseError, match="pins release keys"):        # this key is not one its nodes accept
        release.cut(_args(tmp_path))
    monkeypatch.delenv("BRAHMA_RELEASE_KEY")
    with pytest.raises(release.ReleaseError, match="pins release keys"):        # and no key at all
        release.cut(_args(tmp_path))
    assert release.read_version(tmp_path) == "0.2.0"                             # refused before anything was written
    (tmp_path / "brahma" / "updater.py").write_text(f'SOFTWARE_KEYS: tuple[str, ...] = (\n    "{pub}",\n)\n')
    monkeypatch.setenv("BRAHMA_RELEASE_KEY", str(key))
    release.cut(_args(tmp_path))
    assert release.pinned_keys(ROOT) == updater.SOFTWARE_KEYS                    # the script reads the real list


def test_cut_restores_files_when_tests_fail(tmp_path, monkeypatch):
    calls = _fake_repo(tmp_path, monkeypatch, fail_on="pytest")
    with pytest.raises(release.ReleaseError):
        release.cut(_args(tmp_path))
    assert release.read_version(tmp_path) == "0.2.0" and (tmp_path / "CHANGELOG.md").read_text() == LOG
    assert not any(c[:2] == ["git", "commit"] for c in calls)


# -- review fixes: null protocols, cross-thread reads ------------------------------------------

def test_install_kind_ignores_egg_info_left_in_the_source_tree(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    import importlib.metadata as md
    repo = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))

    class Dist:
        _path = os.path.join(repo, "brahma_mesh.egg-info")
        def read_text(self, name): return None
        def locate_file(self, p): return repo
    monkeypatch.setattr(md, "distribution", lambda name: Dist())
    assert cli._install_kind()[0] == "source"


def test_update_takes_a_normalized_beta_version_as_the_same_release():
    from brahma.cli import _same_release
    assert _same_release("0.5.946b0", "0.5.946b") and _same_release("0.4.0", "0.4.0")
    assert not _same_release("0.5.946b0", "0.5.1001b") and not _same_release("0.4.0", "0.5.946b")


def test_a_release_cut_without_the_key_is_signed_elsewhere_and_tagged_here(tmp_path, monkeypatch, capsys):
    from brahma import updater
    root = tmp_path / "repo"
    (root / "brahma").mkdir(parents=True)
    key, _ = _release_key(tmp_path / "keys")
    monkeypatch.setenv("BRAHMA_RELEASE_KEY", str(key))
    pub = release.public_key_hex(release._load_private_key(str(key), root))
    (root / "brahma" / "version.py").write_text('__version__ = "0.7.2691b"\n')
    (root / "brahma" / "updater.py").write_text(f'SOFTWARE_KEYS: tuple[str, ...] = ("{pub}",)\n')
    git = ["git", "-c", "user.name=a", "-c", "user.email=a@example.org", "-C", str(root)]
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "Release"]):
        subprocess.run(git + cmd, check=True)
    for name, value in (("GIT_COMMITTER_NAME", "a"), ("GIT_COMMITTER_EMAIL", "a@example.org")):
        monkeypatch.setenv(name, value)
    commit = release.run(["git", "rev-parse", "HEAD"], root)
    release.main(["sign", "v0.7.2691b", commit])
    line = capsys.readouterr().out.strip()
    release.main(["sign", "v0.7.2691b", "0" * 40])                     # signed for another commit
    for bad in (capsys.readouterr().out.strip(), "nonsense", line[:-1]):
        with pytest.raises((release.ReleaseError, SystemExit)):
            release.main(["tag", bad, "--root", str(root)])
    release.main(["tag", line, "--root", str(root)])
    sha = release.run(["git", "rev-parse", "v0.7.2691b"], root)
    assert updater.verify_release(str(root), "v0.7.2691b", sha, (pub,)) == commit
