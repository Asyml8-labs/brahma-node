# SPDX-License-Identifier: AGPL-3.0-only
"""Automatic software updates (docs/releases.md, "Automatic updates").

A node started by `brahma run` asks its release source for a newer release twice a day, in the
morning and at night (local time), once nobody uses it (in_use), unless Settings > Updates is off.
A check that fails (no internet, the source unreachable) is retried until it gets through, so a machine
that was asleep or offline updates as soon as it is back online (after 8 failures in a row it waits for
the next morning or night check).
A newer release is installed with its own `install.sh --upgrade`, checked to start in a fresh
process, and the node restarts itself once it is idle again.

The release source is the `origin` remote of the git checkout the node was installed from, and a
release is a tag `vMAJOR.MINOR.BUILD[b]` there. Only a newer release is ever installed (no
downgrades), from that remote only. A developer install (editable, or run from a source tree) is
checked and told about a release, never changed.

A release is signed by its tag (scripts/release.py, BRAHMA_RELEASE_KEY). A node whose code pins
release keys (SOFTWARE_KEYS) installs only a release signed by one of them.
The tag installed is the object the check saw, so a tag moved in between is refused.
# shortcut: the upgrade installs into the running virtualenv. After a failed install, or a release
# that does not start, the release this node runs is installed again over it; until that finishes,
# and if it fails too, the virtualenv is not one the node can start from. Build a second virtualenv
# and swap it if that ever bites.
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta

from . import version

log = logging.getLogger("brahma.updater")

CHECK_HOURS = (7, 19)                  # local time: morning and night
SPREAD_S = 1800                        # each node adds up to this, so a mesh does not ask all at once
IDLE_S = 300.0                         # no model work and no store use for this long counts as idle
RETRY_S = (60.0, 900.0)                # a failed check is tried again after 1 min, doubling to 15 min
RETRIES = 8                            # in a row; then the source is asked again at the next morning or night check
TAG = re.compile(r"v(\d{1,4})\.(\d{1,4})\.(\d{1,9})(b?)\Z")    # \Z: `$` would let a trailing newline through
STATE = "update.json"                  # in BRAHMA_HOME: {"installed": "vX.Y.Zb", "from": "X.Y.Wb"}
STABLE_BRANCH_WARNING: set[str] = set()      # repo paths where we've warned about missing stable branch
# Ed25519 public keys (64 hex characters) of the people who may sign a software release. They ship
# inside the release a node already runs, so a new release is checked with keys that did not arrive
# with it. This is the Asyml8 release key, the one in seeding/release_keys.json that also signs the model library.
# To rotate, add the new key here in a release signed with the old one, then drop the old one later.
SOFTWARE_KEYS: tuple[str, ...] = ("1227bb138595c1b76b56bc06e0fa0c25314334d4e45c3bc38a22e40cb98015cf",)
SIGNATURE = re.compile(r"^Release-Signature: ed25519 ([0-9a-f]{128})$", re.M)


class CheckFailed(Exception):
    """The release source did not answer: retried."""


class InstallFailed(Exception):
    """A release did not install: tried again at the next scheduled check."""


class Broken(InstallFailed):
    """The installer ran and failed: the virtualenv may hold part of a release."""


def release_key(name: str) -> tuple | None:
    """Sort key of a release tag or version ("v0.5.946b", "0.5.946b"); None if it is not one.
    A beta sorts below the same numbers without the b."""
    m = TAG.match(name if name.startswith("v") else "v" + name)
    return (int(m[1]), int(m[2]), int(m[3]), 0 if m[4] else 1) if m else None


def newest(tags, current: str) -> str | None:
    """The newest release tag strictly newer than `current`, or None."""
    here = release_key(current)
    if here is None:                   # a version this code cannot rank: never guess
        return None
    return max((t for t in tags if (release_key(t) or here) > here), key=release_key, default=None)


def next_check(now: datetime, spread_s: float = 0.0) -> datetime:
    """The next morning or night check after `now` (local time)."""
    day = now.replace(minute=0, second=0, microsecond=0)
    slots = [day.replace(hour=h) + timedelta(days=d, seconds=spread_s) for d in (0, 1) for h in CHECK_HOURS]
    return min(s for s in slots if s > now)


def _git(repo: str, *args: str, timeout: float = 120) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")           # a service has nobody to answer a prompt
    env.setdefault("GIT_SSH_COMMAND", "ssh -oBatchMode=yes")
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise CheckFailed(f"git {args[0]}: {type(e).__name__}") from None
    if r.returncode:
        raise CheckFailed(f"git {args[0]}: {(r.stderr.strip().splitlines() or ['failed'])[-1][:200]}")
    return r.stdout


def remote_tags(repo: str, channel: str | None = None) -> dict[str, str]:
    """Release tags on the checkout's origin, each with its object id. Reads the network; changes nothing.
    
    When channel is 'stable', returns only tags whose commits are reachable from origin/stable.
    If origin has no stable branch, logs one warning and returns all tags."""
    out = _git(repo, "ls-remote", "--tags", "--refs", "origin", "v*")
    tags = {line.rsplit("refs/tags/", 1)[-1]: line.split()[0] for line in out.splitlines() if "refs/tags/" in line}
    
    if channel != "stable":
        return tags
    
    # Try to get stable branch
    try:
        stable_out = _git(repo, "ls-remote", "--refs", "origin", "stable")
        if not stable_out.strip():
            # No stable branch - warn once and return all tags
            if repo not in STABLE_BRANCH_WARNING:
                log.warning("origin has no stable branch; using all tags for stable channel")
                STABLE_BRANCH_WARNING.add(repo)
            return tags
        
        stable_commit = stable_out.split()[0]
        # Filter tags to only those reachable from stable
        result = {}
        for tag, sha in tags.items():
            try:
                # Check if tag's commit is ancestor of stable
                _git(repo, "merge-base", "--is-ancestor", sha, stable_commit)
                result[tag] = sha
            except CheckFailed:
                # merge-base failed - tag not ancestor of stable, skip it
                pass
        return result
    except CheckFailed as e:
        # Stable branch check failed - warn once and return all tags
        if repo not in STABLE_BRANCH_WARNING:
            log.warning("could not check stable branch (%s); using all tags", e)
            STABLE_BRANCH_WARNING.add(repo)
        return tags


def statement(tag: str, commit: str) -> bytes:
    """What a release signature signs: the release's name and the commit it is. scripts/release.py signs the same bytes."""
    return f"brahma software release v1\n{tag}\n{commit}\n".encode()


def verify_release(src: str, tag: str, sha: str, keys=None) -> str:
    """The commit of tag object `sha` in checkout `src`, once its message is found to carry a signature
    by one of the pinned `keys` over this tag name and that commit; InstallFailed otherwise.
    With no pinned key nothing is checked and the commit is returned."""
    keys = SOFTWARE_KEYS if keys is None else keys
    commit = _git(src, "rev-parse", "--verify", sha + "^{commit}").strip()
    if not keys:
        return commit
    if _git(src, "cat-file", "-t", sha).strip() != "tag":
        raise InstallFailed(f"{tag} is not signed with a release key: not installed")
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    message = _git(src, "cat-file", "tag", sha).partition("\n\n")[2]      # after the tag's own header lines
    signatures = SIGNATURE.findall(message)[:8]
    for key in keys:
        for sig in signatures:
            try:
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(bytes.fromhex(sig), statement(tag, commit))
                return commit
            except (InvalidSignature, ValueError):
                pass
    raise InstallFailed(f"{tag} is not signed with a release key: not installed" if not signatures else
                        f"{tag}: its signature is not by a release key this node trusts: not installed")


def install(repo: str, tag: str, home: str, sha: str) -> None:
    """Install release `tag` from `repo`'s origin into this node's virtualenv, if the tag is still
    the object `sha` the check saw: a tag moved since then is not what was chosen, and is refused.

    With release keys pinned (SOFTWARE_KEYS), the tag must carry a signature by one of them over its
    name and commit; an unsigned or wrongly signed release is refused before anything is checked out.

    The release is checked out in the updater's own clone (<home>/src), never in the checkout the
    owner cloned, and installed by that release's `install.sh --upgrade`: dependencies hash-checked
    against its requirements.lock, then Brahma and its native kernels."""
    if not TAG.match(tag):
        raise InstallFailed(f"{tag!r} is not a release tag")
    src = os.path.join(home, "src")
    mark = os.path.join(src, ".git", "brahma-updater")       # written when the updater made this clone
    try:
        if not os.path.isdir(os.path.join(src, ".git")):
            new = src + ".new"              # cloned and marked aside, then renamed: a clone cut short is never <home>/src
            shutil.rmtree(new, ignore_errors=True)
            _git(repo, "clone", "--quiet", "--no-checkout", repo, new, timeout=600)    # local objects: no download
            open(os.path.join(new, ".git", "brahma-updater"), "w").close()
            if os.path.isdir(src):          # an empty folder someone left; anything else stops the rename
                os.rmdir(src)
            os.rename(new, src)
        elif not os.path.exists(mark):      # the forced checkout below would discard the owner's uncommitted work
            raise InstallFailed(f"{src} is your own checkout, not the updater's clone: move it, or update with git pull")
        if os.path.realpath(repo) != os.path.realpath(src):
            # every time: a reinstall from another checkout (a fork) moves the release source with it
            _git(src, "remote", "set-url", "origin", _git(repo, "remote", "get-url", "origin").strip())
        _git(src, "fetch", "--quiet", "--force", "origin", f"refs/tags/{tag}:refs/tags/{tag}", timeout=900)
        got = _git(src, "rev-parse", f"refs/tags/{tag}").strip()
        if got != sha:
            raise InstallFailed(f"{tag} is {got[:12]} on the remote now, not the {sha[:12]} the check saw")
        commit = verify_release(src, tag, sha)          # before any file of the release is checked out or run
        _git(src, "checkout", "--quiet", "--force", "--detach", commit, timeout=300)
    except (CheckFailed, OSError) as e:
        raise InstallFailed(str(e)) from None
    argv = ["bash", os.path.join(src, "install.sh"), "--upgrade"]
    env = dict(os.environ, BRAHMA_HOME=home,
               # the service's PATH is bare: uv lives in ~/.local/bin, and an owner's own Rust in ~/.cargo/bin
               PATH=os.pathsep.join([os.path.expanduser("~/.local/bin"), os.path.expanduser("~/.cargo/bin"),
                                     os.environ.get("PATH", "")]))
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=3600, env=env, cwd=src)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Broken(f"install.sh: {type(e).__name__}") from None
    if r.returncode:
        raise Broken(f"install.sh exited {r.returncode}: " + " | ".join((r.stdout + r.stderr).strip().splitlines()[-4:])[:600])


def check_starts(tag: str) -> None:
    """A fresh interpreter in this virtualenv imports the node and reports release `tag`, or InstallFailed.

    A node restarted into a release that cannot start is restarted by its service for ever, and
    never runs this updater again to fetch the fix: every node following the remote would need a
    repair by hand. Checked first, the node keeps serving from the code it has in memory.
    # shortcut: an import is not a full start: a release whose model no longer loads passes."""
    try:        # -I: the installed package, never a `brahma` folder in the working directory
        r = subprocess.run([sys.executable, "-I", "-c", "import brahma.node, brahma.version as v; print(v.__version__)"],
                           capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise InstallFailed(f"start check: {type(e).__name__}") from None
    if r.returncode:
        raise InstallFailed("the new release does not start: " + " | ".join(r.stderr.strip().splitlines()[-4:])[:600])
    if (r.stdout.strip().splitlines() or [""])[-1] != tag[1:]:
        raise InstallFailed(f"installed, but the virtualenv holds {r.stdout.strip()[-40:]!r}, not {tag[1:]}")


def preload(package: str = "brahma") -> int:
    """Import every module of `package` this process has not loaded yet; returns how many it loaded.

    The install replaces the package's files while this node keeps serving, until it is idle and
    restarts. A module first imported in that time would be the new release's code under the old
    release's (or missing, mid-install). Loaded before the install, every later import is answered
    from memory. A module whose optional dependency is missing stays unloaded, as it was.
    # shortcut: third-party packages the node has not imported yet are not covered; the lock pins
    # them, so they change only when a release changes requirements.lock."""
    import pkgutil
    loaded = 0
    for m in pkgutil.walk_packages(importlib.import_module(package).__path__, package + ".",
                                   onerror=lambda name: None):    # a subpackage that raises on import is skipped, not fatal
        if m.name not in sys.modules and not m.name.endswith("__main__"):
            try:
                importlib.import_module(m.name)
                loaded += 1
            except Exception as e:
                log.debug("not preloaded: %s (%s)", m.name, type(e).__name__)
    return loaded


def stop_helpers() -> None:
    """Stop the node's helper process, the senses host, if it runs.

    The restart keeps this process id, so the senses host (which leaves when its parent's pid is
    gone) would live on with the old release in memory. The node's next request starts it again
    from the new code."""
    try:
        from .senses.client import SensesClient
        SensesClient(timeout=5.0, autostart=False).call("shutdown")
    except Exception as e:                              # not running, or no senses on this node
        log.debug("senses host not stopped: %s", type(e).__name__)


async def in_use(node) -> dict:
    """{idle_s, busy}: the seconds since someone last used this node, and what runs on it now.

    This node's expert work (_idle_for), which linked computers cause too; the chats of
    its engine; the front's requests, chats, agents, pictures and open microphone or camera
    (native/dataplane/src/inuse.rs); a model that downloads and chats being imported."""
    from . import importweb, models_api
    idle, busy = node._idle_for(), []
    if getattr(getattr(node, "engine", None), "_node_busy", lambda: 0)():
        busy.append("chat")                 # its experts may all run on other nodes: _idle_for() misses it
    front = getattr(node, "expertd", None)
    if getattr(front, "ready", False):      # a front that is down serves nobody
        try:
            said = await front.control.request({"op": "in_use"}, timeout=5.0)
        except Exception as e:
            log.debug("the front did not say whether it is used: %s", e)
            busy.append("unknown")
        else:
            if said.get("ok"):              # not ok: it serves no dashboard
                idle = min(idle, said["idle_s"])
                busy += [w for w in said["busy"] if w not in busy]
    if (models_api.adding() or {}).get("state") == "running":
        busy.append("download")
    if (importweb.status()["job"] or {}).get("state") == "running":
        busy.append("import")
    return {"idle_s": round(max(idle, 0.0), 1), "busy": busy}


async def _waits(node) -> bool:
    """Turned off in Settings, or not idle for IDLE_S yet."""
    if getattr(getattr(node, "cfg", None), "auto_update", "on") != "on":
        return True
    now = await in_use(node)
    return bool(now["busy"]) or now["idle_s"] < IDLE_S


def _state(home: str, installed: str | None = None) -> str | None:
    """The release this updater last installed over the version running now; with `installed`,
    record it. A node reinstalled by hand since then runs another version, and is updated again."""
    path = os.path.join(home, STATE)
    if installed is not None:
        with open(path, "w") as f:
            json.dump({"installed": installed, "from": version.__version__}, f)
        return installed
    try:
        with open(path) as f:
            d = json.load(f)
            return d.get("installed") if d.get("from") == version.__version__ else None
    except (OSError, ValueError, AttributeError):
        return None


async def _put_back(found: dict, repo: str, home: str, apply, starts) -> None:
    """Install the release this node runs again, over a release that failed or does not start, so
    that a restart for any other reason (a reboot, `brahma service restart`) still finds a node."""
    back = "v" + version.__version__
    try:
        if back not in found:
            raise InstallFailed(f"{back} is not a release on the remote")
        await asyncio.to_thread(apply, repo, back, home, found[back])
        await asyncio.to_thread(starts, back)
        log.warning("release %s is installed again; this node keeps running it", back)
    except InstallFailed as e:
        log.error("could not install %s again (%s). This node keeps serving, but it may not start again "
                  "until it is reinstalled: run install.sh from a checkout", back, e)


def source(prefix: str | None = None, home: str | None = None) -> tuple[str | None, bool, str]:
    """(git checkout to ask, may this node install from it, what kind of install this is).

    install.sh installs into <home>/venv, so only a node running from that virtualenv is updated by
    it; a copy in a conda env or a project's own .venv is told about a release, like an editable one."""
    from .cli import HOME, _install_kind
    kind, path, checkout = _install_kind()
    ours = os.path.realpath(prefix or sys.prefix) == os.path.realpath(os.path.join(home or HOME, "venv"))
    if kind == "copy" and not ours:
        kind = "copy outside ~/.brahma/venv"
    elif kind == "copy" and sys.platform == "win32":    # the upgrade is install.sh; install.ps1 has no --upgrade yet
        kind = "Windows"
    return (path if checkout else None), kind == "copy", kind


async def run(node, *, home: str | None = None, src=None, tags=remote_tags, apply=install, starts=check_starts, load=preload,
              helpers=stop_helpers,
              restart=None,
              now=datetime.now, tick_s: float = 30.0) -> None:
    """The node's update loop. Returns after it installed a release and asked for a restart, or
    when this install has no release source to ask."""
    if home is None:
        from .cli import HOME as home
    if restart is None:
        from .models_api import request_restart as restart
    repo, can_install, kind = src or source()
    if repo is None:
        log.info("automatic updates: off, this node was not installed from a git checkout (%s install); "
                 "see brahma update", kind)
        return
    log.info("automatic updates: checking %s morning and night%s", repo,
             f" ({kind} install: releases are reported, not installed)" if not can_install else
             "; a release must be signed by a pinned release key" if SOFTWARE_KEYS else
             "; releases are NOT signature-checked (no release key is pinned)")
    spread = random.uniform(0, SPREAD_S)
    due, retry, failed = now(), RETRY_S[0], 0           # first check soon after start: it may have been off for days
    refused = set()                                     # tag objects that installed and did not start
    while True:
        while now() < due or await _waits(node):    # wall clock: a laptop's sleep still counts
            await asyncio.sleep(tick_s)
        try:
            found = await asyncio.to_thread(tags, repo)
            tag = newest(found, version.__version__)
        except CheckFailed as e:
            failed += 1
            if failed >= RETRIES:                       # not a passing outage (a key the service cannot use, say)
                due, retry, failed = next_check(now(), spread), RETRY_S[0], 0
                log.error("update check failed %d times in a row (%s); this node is not updating. "
                          "Trying again at the next scheduled check", RETRIES, e)
            else:
                log.warning("update check failed (%s); trying again in %d s", e, retry)
                due, retry = now() + timedelta(seconds=retry), min(retry * 2, RETRY_S[1])
            continue
        due, retry, failed = next_check(now(), spread), RETRY_S[0], 0
        if tag is None:
            log.info("update check: %s is the newest release", version.__version__)
        elif not can_install:
            log.warning("release %s is available; this node is a %s install, update it yourself (brahma update)",
                        tag, kind)
        elif found[tag] in refused:
            log.error("release %s does not start on this node; waiting for a newer release", tag)
        elif tag == _state(home):
            log.error("release %s was installed but this node still runs %s; not installing it again "
                      "(run install.sh from a new checkout)", tag, version.__version__)
        else:
            log.info("installing release %s (this node runs %s)", tag, version.__version__)
            while await _waits(node):                 # the check took time: work may have arrived since
                await asyncio.sleep(tick_s)
            try:
                await asyncio.to_thread(load)           # before the files change under this process
                await asyncio.to_thread(apply, repo, tag, home, found[tag])
            except InstallFailed as e:
                log.error("release %s did not install (%s); trying again at the next check", tag, e)
                if isinstance(e, Broken):
                    await _put_back(found, repo, home, apply, starts)
                continue
            try:
                await asyncio.to_thread(starts, tag)    # before the restart: a node that cannot start cannot update
            except InstallFailed as e:
                refused.add(found[tag])
                log.error("release %s installed but does not start (%s); not restarting into it", tag, e)
                await _put_back(found, repo, home, apply, starts)
                continue
            _state(home, tag)
            while await _waits(node):                 # work that arrived during the install finishes first
                await asyncio.sleep(tick_s)
            log.info("release %s installed; restarting this node", tag)
            await asyncio.to_thread(helpers)
            restart()
            return
