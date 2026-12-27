#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Cut, check or verify a Brahma release (docs/releases.md).

  python scripts/release.py cut [--mybrahma PATH] [--mybrahma-bot PATH | --no-mybrahma]
                               [--dry-run]
                               [--skip-tests] [--no-tag] [--no-isolation] [--sign-tag]
  python scripts/release.py check [--mybrahma PATH] [--mybrahma-bot PATH | --no-mybrahma]
  python scripts/release.py sign vX.Y.Zb COMMIT
  python scripts/release.py tag SIGNATURE
  python scripts/release.py verify dist/vX.Y.Zb [--pubkey release.pub]

Release numbers are MAJOR.MINOR.BUILD, and while Brahma is in beta every release ends in "b"
(BETA_SUFFIX), for example 0.7.2691b. BUILD comes from the number of commits on main reachable from the
release commit (git rev-list --count), so anyone can check it from the tag. It goes back to 0 every ten
thousand commits, and MINOR goes up: 0.7.9999 is followed by 0.8.0. 1.0.0 follows 0.9.9999 and ends the
beta, so names lose the "b". The script works the whole name out.

Cutting a release, in order; nothing is changed in git until every step before the commit passed:
  1. checks: the version, a clean git tree, a new tag name, a non-empty "## [Unreleased]" in
     CHANGELOG.md, exactly one release marker in every page below, and the mybrahma.com and
     mybrahma.bot checkouts
  2. writes the new version into brahma/version.py, the asyml8.com footers (site/*.html, the docs
     page template, the page generators), the mybrahma.com and mybrahma.bot pages (every page of
     those checkouts with a <span data-release> marker) and the desktop app (desktop/src-tauri/
     Cargo.toml and Cargo.lock, as X.Y.Z: installers take plain semantic versions), and moves
     Unreleased to "## [X.Y.Zb] - date" in CHANGELOG.md
  3. runs the test suite (python -m pytest -q)
  4. builds the sdist and wheel into dist/vX.Y.Z (python -m build if installed, else uv build),
     with SOURCE_DATE_EPOCH set to the last commit time
  5. writes dist/vX.Y.Z/SHA256SUMS and, if BRAHMA_RELEASE_KEY names an Ed25519 private key (PEM),
     signs it to SHA256SUMS.sig (raw 64-byte signature, verifiable with openssl or `verify`)
  6. commits those files ("Release vX.Y.Zb") and creates the annotated tag vX.Y.Zb, whose message
     carries SHA256SUMS and, with BRAHMA_RELEASE_KEY, the release key's signature over the tag name and commit, which
     nodes check before an automatic update (--sign-tag also signs it with the owner's git key); commits the
     pages in each site checkout with the same message (no tag there)
It never pushes, never uploads and never generates or stores a key.
A failure in steps 3 to 5 restores brahma/version.py, CHANGELOG.md, the footers, the desktop app's version
and the site pages.
`sign` and `tag` are for a release cut with --no-tag on a machine without the release key: `sign` runs where the
key is and prints the signature line, `tag` makes the signed tag on HEAD once that line verifies.
`check` runs step 1's marker checks without a new version: every marker must show the current one.
Python packaging normalizes a beta version, so the wheel of 0.5.946b is named 0.5.946b0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = Path("brahma/version.py")
CHANGELOG = Path("CHANGELOG.md")
APP_CARGO = Path("desktop/src-tauri/Cargo.toml")      # the desktop app (docs/desktop.md)
APP_LOCK = Path("desktop/src-tauri/Cargo.lock")
BETA_SUFFIX = "b"                          # every release ends in it until 1.0
RELEASE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(b?)$")      # MAJOR.MINOR.BUILD: 0.4.0 (before the beta) or 0.5.946b
VERSION_LINE = re.compile(r'^__version__ = "([^"]+)"$', re.M)
UNRELEASED = re.compile(r"^## \[Unreleased\][^\n]*\n", re.M)
NEXT_SECTION = re.compile(r"^## \[", re.M)
LINK_UNRELEASED = re.compile(r"^\[Unreleased\]: (\S+)/compare/(\S+)\.\.\.HEAD$", re.M)
SUMS, SIG = "SHA256SUMS", "SHA256SUMS.sig"
# The release shown in the website footers: <span data-release>X.Y.Z</span>
SITE_PAGES = ("site/index.html", "site/about.html", "site/whitepaper.html",
              "site/404.html", "site/issues.html", "site/contact.html", "site/benchmarks.html", "site/models.html", "site/privacy.html", "site/terms.html",
              "scripts/build_site_docs.py", "bench/aws/benchmarks_page.py")
SITE_RELEASE = re.compile(r"(<span data-release>)([^<]*)(</span>)")
# The sites that show the release with the same marker, each in its own repository
# (github.com/Asyml8-labs/<dir>): (name, checkout directory next to this one, cut/check option).
SITES = (("mybrahma.com", "mybrahma", "mybrahma"), ("mybrahma.bot", "mybrahma.bot", "mybrahma_bot"))


class ReleaseError(RuntimeError):
    pass


# -- version and changelog (pure functions, tested) ------------------------------------------

def read_version(root: Path = ROOT) -> str:
    m = VERSION_LINE.search((root / VERSION_FILE).read_text())
    if not m:
        raise ReleaseError(f"no __version__ line in {VERSION_FILE}")
    return m.group(1)


def next_name(old: str, count: int) -> str:
    """The name of the release whose commit count is `count`, which must be newer than `old`. Every ten thousand
    commits MINOR goes up and BUILD starts again from 0: 0.8.0 follows 0.7.9999, and 1.0.0 follows 0.9.9999."""
    o = RELEASE.match(old)
    if not o:
        raise ReleaseError(f"current version {old!r} is not MAJOR.MINOR.BUILD")
    step, build = divmod(count, 10_000)
    major, minor = divmod(7 + step, 10)
    suffix = "" if major else BETA_SUFFIX
    new = f"{major}.{minor}.{build}{suffix}"
    if (major, minor, build) <= tuple(map(int, o.groups()[:3])):
        raise ReleaseError(f"{new} is not newer than the current release {old}")
    return new


def build_number(root: Path, release_branch: bool = False) -> int:
    """The commit count of a release cut now: the commits reachable from HEAD, plus the release commit itself.
    Needs the full history, so a shallow clone is refused. `release_branch` cuts from a branch that main has
    moved past, keeping main's newer commits for a later release."""
    if run(["git", "rev-parse", "--is-shallow-repository"], root).strip() == "true":
        raise ReleaseError("this clone is shallow, so the build number can't be counted; run git fetch --unshallow")
    try:
        run(["git", "merge-base", "--is-ancestor", "origin/main", "HEAD"], root)
    except ReleaseError:
        if not release_branch:
            raise ReleaseError("HEAD does not contain origin/main: fetch, then cut from main or a branch made "
                               "from it, and merge the release with a merge commit so the counted commit is on "
                               "main. To leave main's newer commits out of this release, add --release-branch")
        held = run(["git", "rev-list", "--count", "HEAD..origin/main"], root).strip()
        print(f"warning: --release-branch: {held} commits on origin/main are not in this release", file=sys.stderr)
    return int(run(["git", "rev-list", "--count", "HEAD"], root).strip()) + 1


def site_pages(name: str, where: Path) -> dict[Path, str]:
    """A site's pages that show the release: every .html file with a marker. index.html must be one."""
    if not (where / "index.html").is_file():
        raise ReleaseError(f"{where} is not a {name} checkout (no index.html); pass its path, "
                           "or --no-mybrahma to leave the sites out of this release")
    pages = {p: p.read_text() for p in sorted(where.rglob("*.html"))
             if ".git" not in p.parts and SITE_RELEASE.search(p.read_text())}
    if where / "index.html" not in pages:
        raise ReleaseError(f"{where / 'index.html'} ({name}) has no <span data-release> marker")
    return pages


def site_dirs(a) -> list[tuple[str, Path]]:
    """The site checkouts this run writes or checks: [(name, path)], empty with --no-mybrahma."""
    if getattr(a, "no_mybrahma", False):
        if any(getattr(a, opt, None) for _, _, opt in SITES):
            raise ReleaseError("--no-mybrahma leaves the sites out; don't also give a site checkout")
        print("warning: --no-mybrahma: mybrahma.com and mybrahma.bot keep their old release", file=sys.stderr)
        return []
    return [(name, Path(getattr(a, opt, None) or ROOT.parent / d).expanduser().resolve()) for name, d, opt in SITES]


def set_version(text: str, new: str) -> str:
    out, n = VERSION_LINE.subn(f'__version__ = "{new}"', text)
    if n != 1:
        raise ReleaseError("expected exactly one __version__ line")
    return out


def app_version(version: str) -> str:
    """The desktop app's version for a release: the release without its beta letter (0.5.946b ->
    0.5.946). Installers (MSI, the updater's comparisons) take only plain semantic versions."""
    return re.sub(r"[a-z]+$", "", version)


APP_CARGO_VERSION = re.compile(r'^(\[package\]\n(?:(?!\[)[^\n]*\n)*?version = ")([^"]+)(")', re.M)
APP_LOCK_VERSION = re.compile(r'(\[\[package\]\]\nname = "mybrahma"\nversion = ")([^"]+)(")')


def set_app_versions(cargo: str, lock: str, new: str) -> tuple[str, str]:
    """desktop/src-tauri/Cargo.toml and Cargo.lock with the app's version for release `new`."""
    v = app_version(new)
    cargo2, n = APP_CARGO_VERSION.subn(lambda m: f"{m.group(1)}{v}{m.group(3)}", cargo, count=1)
    lock2, k = APP_LOCK_VERSION.subn(lambda m: f"{m.group(1)}{v}{m.group(3)}", lock, count=1)
    if n != 1 or k != 1:
        raise ReleaseError("expected the [package] version in desktop/src-tauri/Cargo.toml and the "
                           "mybrahma entry in its Cargo.lock")
    return cargo2, lock2


def read_app_version(root: Path) -> str | None:
    """The desktop app's version, which Cargo.toml and Cargo.lock must agree on; None with no desktop app.
    Only one of the two files, a missing version or two different versions is a ReleaseError."""
    cargo, lock = root / APP_CARGO, root / APP_LOCK
    if not cargo.exists() and not lock.exists():
        return None
    if not (cargo.exists() and lock.exists()):
        raise ReleaseError(f"{APP_CARGO} and {APP_LOCK} go together: one of them is missing")
    a, b = APP_CARGO_VERSION.search(cargo.read_text()), APP_LOCK_VERSION.search(lock.read_text())
    if not a or not b or a.group(2) != b.group(2):
        raise ReleaseError(f"the desktop app's version differs between {APP_CARGO} "
                           f"({a and a.group(2)}) and {APP_LOCK} ({b and b.group(2)})")
    return a.group(2)


def set_site_release(text: str, new: str) -> str:
    """The footer release number on one page (or the docs page template)."""
    out, n = SITE_RELEASE.subn(lambda m: f"{m.group(1)}{new}{m.group(3)}", text)
    if n != 1:
        raise ReleaseError(f"expected exactly one footer release marker, found {n}")
    return out


def unreleased_body(changelog: str) -> str:
    m = UNRELEASED.search(changelog)
    if not m:
        raise ReleaseError("CHANGELOG.md has no '## [Unreleased]' section")
    nxt = NEXT_SECTION.search(changelog, m.end())
    end = nxt.start() if nxt else len(changelog)
    links = re.search(r"^\[[^\]]+\]: ", changelog[m.end():end], re.M)       # reference links at the end
    return changelog[m.end(): m.end() + links.start() if links else end].strip()


def rotate_changelog(changelog: str, new: str, date: str) -> str:
    """Move the Unreleased entries under '## [new] - date', leave an empty Unreleased, fix the links."""
    if not re.search(r"^\s*- ", unreleased_body(changelog), re.M):
        raise ReleaseError("the Unreleased section lists no changes; add entries before releasing")
    if re.search(rf"^## \[{re.escape(new)}\]", changelog, re.M):
        raise ReleaseError(f"CHANGELOG.md already has a section for {new}")
    out = UNRELEASED.sub(f"## [Unreleased]\n\n## [{new}] - {date}\n", changelog, count=1)
    link = LINK_UNRELEASED.search(out)
    if link:
        base, since = link.groups()
        out = (out[:link.start()] + f"[Unreleased]: {base}/compare/v{new}...HEAD\n"
               f"[{new}]: {base}/compare/{since}...v{new}" + out[link.end():])
    return out


def changelog_versions(changelog: str) -> list[str]:
    return re.findall(r"^## \[(\d+\.\d+\.\d+b?)\]", changelog, re.M)


# -- checksums and signatures ------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_sums(out: Path) -> Path:
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name not in (SUMS, SIG) and not p.name.startswith("."))
    if not files:
        raise ReleaseError(f"nothing to checksum in {out}")
    (out / SUMS).write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    return out / SUMS


def _load_private_key(path: str, root: Path = ROOT):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    p = Path(path).expanduser().resolve()
    mode = p.stat().st_mode
    # Windows has no group/other bits (every file reads as 0o666): privacy there is the folder's ACL
    if sys.platform != "win32" and mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise ReleaseError(f"{p} is readable by other users; run: chmod 600 {p}")
    if root.resolve() in p.parents:
        raise ReleaseError(f"{p} is inside the repository; keep the release key outside it")
    pw = os.environ.get("BRAHMA_RELEASE_KEY_PASSPHRASE")
    key = serialization.load_pem_private_key(p.read_bytes(), password=pw.encode() if pw else None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ReleaseError("BRAHMA_RELEASE_KEY must be an Ed25519 private key (openssl genpkey -algorithm ed25519)")
    return key


def public_key_hex(key) -> str:
    from cryptography.hazmat.primitives import serialization
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def sign_sums(out: Path, key_path: str, root: Path = ROOT) -> tuple[Path, str]:
    key = _load_private_key(key_path, root)
    (out / SIG).write_bytes(key.sign((out / SUMS).read_bytes()))
    return out / SIG, public_key_hex(key)


def pinned_keys(root: Path = ROOT) -> tuple[str, ...]:
    """The release keys this source tells its nodes to accept (SOFTWARE_KEYS in brahma/updater.py)."""
    import ast
    src = root / "brahma" / "updater.py"
    m = re.search(r"^SOFTWARE_KEYS[^=\n]*= *(\(.*?\))$", src.read_text(), re.M | re.S) if src.exists() else None
    return tuple(ast.literal_eval(m.group(1))) if m else ()


def tag_signature(tag: str, commit: str, key) -> str:
    """The line a release tag's message carries: the release key's signature over the tag name and
    its commit. brahma/updater.py (statement, verify_release) checks the same bytes on every node."""
    return "Release-Signature: ed25519 " + key.sign(f"brahma software release v1\n{tag}\n{commit}\n".encode()).hex()


def _load_public_key(spec: str):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if re.fullmatch(r"[0-9a-fA-F]{64}", spec):
        return Ed25519PublicKey.from_public_bytes(bytes.fromhex(spec))
    key = serialization.load_pem_public_key(Path(spec).expanduser().read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ReleaseError("the release public key must be Ed25519")
    return key


def verify(out: Path, pubkey: str | None) -> list[str]:
    """Check every file named in SHA256SUMS and, with `pubkey`, the signature. Returns the files checked."""
    from cryptography.exceptions import InvalidSignature
    sums = (out / SUMS).read_bytes()
    if pubkey:
        if not (out / SIG).exists():
            raise ReleaseError(f"{SIG} is missing: this release is not signed")
        try:
            _load_public_key(pubkey).verify((out / SIG).read_bytes(), sums)
        except InvalidSignature:
            raise ReleaseError(f"{SIG} does not verify with that key: do not install") from None
    checked = []
    for line in sums.decode().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9._+-]+)", line)
        if not m or m.group(2) in (".", ".."):            # names only: no paths out of the directory
            raise ReleaseError(f"malformed {SUMS} line: {line[:80]!r}")
        if sha256(out / m.group(2)) != m.group(1):
            raise ReleaseError(f"{m.group(2)}: checksum mismatch: do not install")
        checked.append(m.group(2))
    if not checked:
        raise ReleaseError(f"{SUMS} lists no files")
    return checked


# -- git, tests and build ------------------------------------------------------------------------

def run(cmd: list[str], root: Path, env: dict | None = None, capture: bool = True) -> str:
    r = subprocess.run(cmd, cwd=root, env=env, capture_output=capture, text=True)
    if r.returncode:
        detail = (r.stderr or r.stdout or "").strip()[-2000:] if capture else ""
        raise ReleaseError(f"{' '.join(cmd[:4])} failed ({r.returncode}) {detail}")
    return (r.stdout or "").strip() if capture else ""


def builder(no_isolation: bool = False) -> list[str]:
    if importlib.util.find_spec("build"):
        return [sys.executable, "-m", "build", "--sdist", "--wheel"] + (["--no-isolation"] if no_isolation else [])
    uv = shutil.which("uv")
    if uv:
        return [uv, "build", "--python", sys.executable, "--sdist", "--wheel"] + (
            ["--no-build-isolation"] if no_isolation else [])
    raise ReleaseError("neither `python -m build` nor `uv` is available: pip install build")


def build(root: Path, out: Path, no_isolation: bool) -> list[Path]:
    env = dict(os.environ, SOURCE_DATE_EPOCH=run(["git", "log", "-1", "--format=%ct"], root))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cmd = builder(no_isolation)
    run(cmd + (["--outdir", str(out)] if "-m" in cmd else ["--out-dir", str(out)]) + [str(root)], root, env)
    for junk in [p for p in out.iterdir() if p.name.startswith(".")]:     # uv writes an ignore file here
        junk.unlink()
    return sorted(out.iterdir())


def cut(a) -> None:
    root = Path(a.root).resolve()
    old = read_version(root)
    new = next_name(old, getattr(a, "build", None) or build_number(root, getattr(a, "release_branch", False)))
    if a.version and a.version != new:
        raise ReleaseError(f"{a.version} is not the next release name; this release is {new} "
                           "(BUILD is the commit count of the release commit, docs/releases.md)")
    tag = f"v{new}"
    date = a.date or dt.date.today().isoformat()
    log = (root / CHANGELOG).read_text()
    rotated = rotate_changelog(log, new, date)
    vtext = (root / VERSION_FILE).read_text()
    pages = {p: (root / p).read_text() for p in SITE_PAGES if (root / p).exists()}
    bumped = {p: set_site_release(text, new) for p, text in pages.items()}   # check every marker before writing
    sites = [(name, where, site_pages(name, where)) for name, where in site_dirs(a)]
    site_bumped = {p: set_site_release(text, new) for _, _, pages_ in sites for p, text in pages_.items()}
    key_path = os.environ.get("BRAHMA_RELEASE_KEY")
    signer = _load_private_key(key_path, root) if key_path else None
    pinned = pinned_keys(root)
    if pinned and not a.no_tag and (signer is None or public_key_hex(signer) not in pinned):
        raise ReleaseError("this source pins release keys (SOFTWARE_KEYS in brahma/updater.py), so its nodes install only "
                           "a release signed by one of them: set BRAHMA_RELEASE_KEY to that key")
    app = {p: (root / p).read_text() for p in (APP_CARGO, APP_LOCK)} if read_app_version(root) is not None else {}
    app_bumped = dict(zip(app, set_app_versions(app[APP_CARGO], app[APP_LOCK], new))) if app else {}
    print(f"release {old} -> {new} ({tag}, {date})")
    for name, _, pages_ in sites:
        for p in pages_:
            print(f"  {name}: {p}")
    if a.dry_run:
        print(unreleased_body(log))
        return
    if not a.allow_dirty and run(["git", "status", "--porcelain"], root):
        raise ReleaseError("the git tree has uncommitted changes; commit or stash them first")
    if run(["git", "tag", "--list", tag], root):
        raise ReleaseError(f"tag {tag} already exists")
    for name, where, _ in sites:
        if not a.allow_dirty and run(["git", "status", "--porcelain"], where):
            raise ReleaseError(f"the {name} checkout {where} has uncommitted changes; commit or stash them first")
    (root / VERSION_FILE).write_text(set_version(vtext, new))
    (root / CHANGELOG).write_text(rotated)
    for p, text in bumped.items():
        (root / p).write_text(text)
    for p, text in site_bumped.items():
        p.write_text(text)
    for p, text in app_bumped.items():
        (root / p).write_text(text)
    try:
        if not a.skip_tests:
            print("running tests ...", flush=True)
            env = dict(os.environ, PYTHONPATH=str(root))
            run([sys.executable, "-m", "pytest", "-q"], root, env, capture=False)
        out = root / "dist" / tag
        if not a.skip_build:
            print(f"building into {out} ...", flush=True)
            for p in build(root, out, a.no_isolation):
                print(f"  {p.name}")
            print(f"  {write_sums(out).name}")
            key = os.environ.get("BRAHMA_RELEASE_KEY")
            if key:
                sig, pub = sign_sums(out, key, root)
                print(f"  {sig.name} (Ed25519 public key {pub})")
            else:
                print("  not signed: BRAHMA_RELEASE_KEY is not set (docs/releases.md)")
    except BaseException:
        (root / VERSION_FILE).write_text(vtext)
        (root / CHANGELOG).write_text(log)
        for p, text in pages.items():
            (root / p).write_text(text)
        for _, _, pages_ in sites:
            for p, text in pages_.items():
                p.write_text(text)
        for p, text in app.items():
            (root / p).write_text(text)
        print("release aborted; brahma/version.py, CHANGELOG.md, the footers, the desktop app's version and "
              "the site pages restored",
              file=sys.stderr)
        raise
    run(["git", "add", str(VERSION_FILE), str(CHANGELOG), *pages, *map(str, app_bumped)], root)
    run(["git", "commit", "-q", "-m", f"Release {tag}"], root)
    for name, where, pages_ in sites:
        run(["git", "add", *[str(p.relative_to(where)) for p in pages_]], where)
        run(["git", "commit", "-q", "-m", f"Release {tag}"], where)
        print(f"committed Release {tag} in {where} ({name}; push it with the release)")
    if a.no_tag:
        print(f"committed Release {tag}; no tag (--no-tag)")
        return
    sums = (out / SUMS).read_text() if (out / SUMS).exists() else "(not built)\n"
    # -s signs the tag with the owner's git signing key (GPG or SSH, from git config); -a is unsigned
    # The release key signs the tag name and the release commit; a node checks that line before it
    # checks anything out (brahma/updater.py). Without the key the tag is unsigned.
    signed = f"\n{tag_signature(tag, run(['git', 'rev-parse', 'HEAD'], root).strip(), signer)}\n" if signer else ""
    run(["git", "tag", "-s" if getattr(a, "sign_tag", False) else "-a", tag,
         "-m", f"Brahma {tag}\n\nSHA256SUMS:\n{sums}{signed}"], root)
    print(f"tag {tag} is signed with the release key {public_key_hex(signer)}" if signer else
          f"tag {tag} is NOT signed: BRAHMA_RELEASE_KEY is not set (docs/releases.md)")
    print(f"committed and tagged {tag}. Nothing was pushed. To publish:\n"
          f"  git push origin HEAD {tag}\n  then attach dist/{tag}/* to the release")


def sign(a) -> str:
    """Print the signature line for a release commit made on another machine (`tag` takes it)."""
    path = os.environ.get("BRAHMA_RELEASE_KEY")
    if not path:
        raise ReleaseError("set BRAHMA_RELEASE_KEY to the release key")
    if not RELEASE.match(a.tag[1:]) or a.tag[0] != "v" or not re.fullmatch(r"[0-9a-f]{40}", a.commit):
        raise ReleaseError("give the release tag (v0.7.2691b) and its full 40-character commit")
    line = tag_signature(a.tag, a.commit, _load_private_key(path))
    print(line)
    return line


def tag(a) -> None:
    """Tag HEAD, a release cut with --no-tag, with a signature line from `sign` that a pinned key made."""
    from cryptography.exceptions import InvalidSignature
    root = Path(a.root).resolve()
    name, commit = f"v{read_version(root)}", run(["git", "rev-parse", "HEAD"], root).strip()
    m = re.search(r"(?:^|\s)([0-9a-f]{128})\s*$", a.signature)
    for key in pinned_keys(root) if m else ():
        try:
            _load_public_key(key).verify(bytes.fromhex(m.group(1)), f"brahma software release v1\n{name}\n{commit}\n".encode())
            break
        except InvalidSignature:
            pass
    else:
        raise ReleaseError(f"that is not a pinned release key's signature over {name} at {commit}: not tagged")
    run(["git", "tag", "-a", name, "-m", f"Brahma {name}\n\nRelease-Signature: ed25519 {m.group(1)}"], root)
    print(f"tagged {name}, signed with the release key {key}. Nothing was pushed.")


def check(a) -> list[str]:
    """Every release marker shows the current version: the asyml8.com footers, the mybrahma.com and
    mybrahma.bot pages, and the newest CHANGELOG section. Returns the pages checked."""
    root = Path(a.root).resolve()
    cur = read_version(root)
    bad, seen = [], []
    targets = [(root / p, p) for p in SITE_PAGES if (root / p).exists()]
    for name, where in site_dirs(a):
        targets += [(p, f"{name}/{p.relative_to(where)}") for p in site_pages(name, where)]
    for path, name in targets:
        found = SITE_RELEASE.findall(path.read_text())
        seen.append(name)
        if [f[1] for f in found] != [cur]:
            bad.append(f"{name}: {[f[1] for f in found]}")
    app_v = read_app_version(root)
    if app_v is not None and app_v != app_version(cur):
        bad.append(f"{APP_CARGO}: {app_v}")
    top = changelog_versions((root / CHANGELOG).read_text())
    if not top or top[0] != cur:
        bad.append(f"CHANGELOG.md: newest section {top[:1]}")
    if bad:
        raise ReleaseError(f"release markers differ from {cur}:\n  " + "\n  ".join(bad))
    print(f"release {cur}: {len(seen)} pages and CHANGELOG.md agree")
    return seen


def _site_args(p) -> None:
    p.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    for name, d, opt in SITES:
        p.add_argument("--" + opt.replace("_", "-"), dest=opt, default=None, metavar="PATH",
                       help=f"the {name} checkout (default {ROOT.parent / d})")
    p.add_argument("--no-mybrahma", action="store_true",
                   help="leave mybrahma.com and mybrahma.bot out (not for releases)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cut", help=f"cut the next release, MAJOR.MINOR.BUILD{BETA_SUFFIX} (for example 0.7.2691{BETA_SUFFIX})")
    p.add_argument("version", nargs="?", default=None,
                   help="optional: the expected name, refused if it is not the one the script works out")
    p.set_defaults(fn=cut)
    _site_args(p)
    p.add_argument("--release-branch", action="store_true",
                   help="cut although origin/main has newer commits, and leave them for a later release")
    p.add_argument("--date", default=None, help="release date (default today)")
    p.add_argument("--dry-run", action="store_true", help="show the new version and entries, change nothing")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--skip-build", action="store_true")
    p.add_argument("--no-tag", action="store_true", help="commit the bump but do not tag")
    p.add_argument("--no-isolation", action="store_true", help="build with the installed setuptools (offline)")
    p.add_argument("--sign-tag", action="store_true", help="sign the tag with your git signing key (git tag -s)")
    p.add_argument("--allow-dirty", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("check", help="check that every release marker shows the current version")
    _site_args(p)
    p.set_defaults(fn=check)
    p = sub.add_parser("sign", help="print the release key's signature line for a release commit")
    p.add_argument("tag", help="the release tag, for example v0.7.2691b")
    p.add_argument("commit", help="the release commit, all 40 characters")
    p.set_defaults(fn=sign)
    p = sub.add_parser("tag", help="tag HEAD, cut with --no-tag, with a signature line from `sign`")
    p.add_argument("signature")
    p.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    p.set_defaults(fn=tag)
    p = sub.add_parser("verify", help="check a release directory's SHA256SUMS (and signature)")
    p.add_argument("dir")
    p.add_argument("--pubkey", default=None, help="release public key: PEM file or 64 hex characters")
    p.add_argument("--checksums-only", action="store_true",
                   help="check SHA256SUMS without the signature (proves nothing about who made the files)")

    def _verify_cmd(a):
        if not a.pubkey and not a.checksums_only:
            raise ReleaseError("give the release public key (--pubkey): checksums alone come from the same place "
                               "as the files, so they prove nothing. --checksums-only checks them anyway.")
        print("\n".join(f"OK  {n}" for n in verify(Path(a.dir), a.pubkey))
              + ("\nsignature OK" if a.pubkey else "\nchecksums OK; NOT signature-checked (--checksums-only)"))
    p.set_defaults(fn=_verify_cmd)
    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except ReleaseError as e:
        sys.exit(f"release: {e}")


if __name__ == "__main__":
    main()
