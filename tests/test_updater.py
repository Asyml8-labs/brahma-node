# SPDX-License-Identifier: AGPL-3.0-only
"""Automatic software updates (brahma/updater.py): the schedule, the retry, and the install."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from brahma import updater, version


def test_newest_picks_only_a_newer_release():
    tags = ["v0.4.0", "v0.5.946b", "v0.5.1002b", "v0.5.1002", "nightly", "v9", "v0.5.x"]
    assert updater.newest(tags, "0.5.946b") == "v0.5.1002"       # the same numbers without b are newer
    assert updater.newest(["v0.4.0", "v0.5.946b"], "0.5.946b") is None
    assert updater.newest(["v0.5.900b"], "0.5.946b") is None     # never a downgrade
    assert updater.newest(["v0.7.9999b", "v0.8.0b"], "0.7.9999b") == "v0.8.0b"    # the build number starts again
    assert updater.newest(tags, "not-a-version") is None
    assert updater.newest(["v9.0.1\n", "v9.0.1; x", " v9.0.1"], "0.5.946b") is None    # nothing but the release name


def test_next_check_is_morning_or_night():
    day = datetime(2026, 11, 27)
    assert updater.next_check(day.replace(hour=6)) == day.replace(hour=7)
    assert updater.next_check(day.replace(hour=7)) == day.replace(hour=19)
    assert updater.next_check(day.replace(hour=20)) == day.replace(hour=7) + timedelta(days=1)
    assert updater.next_check(day.replace(hour=6, minute=59), 600) == day.replace(hour=7, minute=10)


class Node:
    idle = 1e9

    def _idle_for(self):
        return self.idle


class Stop(Exception):
    pass


async def loop(monkeypatch, tmp_path, tags, *, node=None, can_install=True, ticks=5000, apply=None,
               starts=lambda tag: None, on_check=lambda: None, restart=True):
    """Run the update loop on a clock that only sleep() moves. Returns (checks, installs, restarts)."""
    clock = [datetime(2026, 11, 27, 9, 0)]
    calls = {"checks": [], "installs": [], "restarts": 0, "ticks": 0}

    async def sleep(s):
        calls["ticks"] += 1
        if calls["ticks"] > ticks:
            raise Stop
        clock[0] += timedelta(seconds=s)
    monkeypatch.setattr(updater.asyncio, "sleep", sleep)

    def ask(repo):
        calls["checks"].append(clock[0])
        r = tags.pop(0) if len(tags) > 1 else tags[0]
        if isinstance(r, Exception):
            raise r
        on_check()
        return dict.fromkeys(r, "5" * 40)

    def install(repo, tag, home, sha):
        assert sha == "5" * 40                                       # the object the check saw
        calls["installs"].append(tag)
        if apply:
            apply(tag)

    def count():
        calls["restarts"] += 1
    try:
        await updater.run(node or Node(), home=str(tmp_path), load=lambda: calls["installs"].append("preload"),
                          helpers=lambda: calls["installs"].append("helpers stopped"), src=("/repo", can_install, "copy" if can_install else "editable"),
                          tags=ask, apply=install, starts=starts, restart=restart and count, now=lambda: clock[0])
    except Stop:
        pass
    return calls


async def test_a_failed_check_is_retried_then_the_release_is_installed(monkeypatch, tmp_path):
    offline = updater.CheckFailed("no route to host")
    c = await loop(monkeypatch, tmp_path, [offline, offline, offline, ["v99.0.1b"]])
    gaps = [(b - a).total_seconds() for a, b in zip(c["checks"], c["checks"][1:])]
    assert len(c["checks"]) == 4 and all(60 <= g <= 900 + 30 for g in gaps) and gaps == sorted(gaps)
    # modules load before the files change; the helper processes stop before the restart
    assert c["installs"] == ["preload", "v99.0.1b", "helpers stopped"] and c["restarts"] == 1
    assert updater._state(str(tmp_path)) == "v99.0.1b"


async def test_the_restart_waits_for_work_that_arrived_during_the_install(monkeypatch, tmp_path):
    node = Node()

    def chat_starts(tag):
        node.idle = 0.0
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=node, apply=chat_starts, ticks=300)
    assert c["installs"] == ["preload", "v99.0.1b"] and c["restarts"] == 0
    node.idle = 1e9                                              # the chat ended: the same loop would now restart
    assert updater._state(str(tmp_path)) == "v99.0.1b"
    c = await loop(monkeypatch, tmp_path, [["v99.0.2b"]], node=node, on_check=lambda: chat_starts(""), ticks=300)
    assert len(c["checks"]) == 1 and c["installs"] == []         # a chat that began during the check: no install yet
    node.idle = 1e9


async def test_a_chat_whose_experts_run_on_other_nodes_holds_the_check_and_the_restart(monkeypatch, tmp_path):
    class Engine:
        chats = 1

        def _node_busy(self):
            return self.chats
    node = Node()                                                # idle by its own work and store
    node.engine = Engine()
    assert (await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=node, ticks=200))["checks"] == []
    node.engine.chats = 0

    def chat_starts(tag):
        node.engine.chats = 1
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=node, apply=chat_starts, ticks=300)
    assert c["installs"] == ["preload", "v99.0.1b"] and c["restarts"] == 0


class Front:
    """A node's brahma-expertd, asked over its control channel."""
    ready = True

    def __init__(self, said):
        self.said, self.control = said, self

    async def request(self, req, timeout):
        assert req == {"op": "in_use"}
        if isinstance(self.said, Exception):
            raise self.said
        return self.said


async def test_what_the_front_a_download_and_an_import_run_is_use(monkeypatch):
    from brahma import importweb, models_api
    node = Node()
    node.idle = 900.0
    assert await updater.in_use(node) == {"idle_s": 900.0, "busy": []}
    node.expertd = Front({"ok": True, "idle_s": 12.0, "busy": ["agent"]})
    assert await updater.in_use(node) == {"idle_s": 12.0, "busy": ["agent"]}      # whoever used it last
    node.expertd = Front({"ok": False, "error": "the dashboard is not running"})
    assert await updater.in_use(node) == {"idle_s": 900.0, "busy": []}
    node.expertd = Front(TimeoutError())
    assert (await updater.in_use(node))["busy"] == ["unknown"]                    # it runs and did not say
    node.expertd.ready = False
    assert (await updater.in_use(node))["busy"] == []                             # down: nobody uses it
    monkeypatch.setattr(models_api, "adding", lambda: {"key": "qwen", "state": "running", "line": ""})
    monkeypatch.setattr(importweb, "_job", {"from": "claude", "state": "running", "line": ""})
    assert (await updater.in_use(node))["busy"] == ["download", "import"]
    monkeypatch.setattr(models_api, "adding", lambda: {"key": "qwen", "state": "done", "line": ""})
    monkeypatch.setattr(importweb, "_job", {"from": "claude", "state": "done", "line": ""})
    assert (await updater.in_use(node))["busy"] == []


async def test_turning_updates_off_and_on_in_settings_holds_for_the_running_node(monkeypatch, tmp_path):
    from brahma import updateweb
    config = tmp_path / "config.json"
    config.write_text('{"mesh_key": "k"}')
    monkeypatch.setattr(updateweb, "config_path", lambda: str(config))
    monkeypatch.setattr(updater, "source", lambda: ("/repo", True, "copy"))
    monkeypatch.setenv("BRAHMA_RUN", "1")
    node = Node()
    node.cfg = SimpleNamespace(auto_update="on")
    assert updateweb.status(node) == {"on": True, "version": version.__version__, "how": "node"}
    assert updateweb.turn(node, False)["on"] is False
    assert json.loads(config.read_text()) == {"mesh_key": "k", "auto_update": False}
    if os.name == "posix":
        assert config.stat().st_mode & 0o777 == 0o600
    assert (await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=node, ticks=200))["checks"] == []
    updateweb.turn(node, True)
    assert json.loads(config.read_text())["auto_update"] is True
    assert (await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=node))["restarts"] == 1


def test_settings_says_who_updates_this_computer(monkeypatch):
    from brahma import updateweb
    node = SimpleNamespace(cfg=SimpleNamespace(auto_update="on"))
    how = lambda: updateweb.status(node)["how"]        # noqa: E731
    monkeypatch.setattr(updater, "source", lambda: (None, False, "wheel"))      # the app's runtime is no checkout
    for app, says in (("self", "app"), ("offers", "app_offers"), ("", "hand")):
        monkeypatch.setenv("BRAHMA_APP_UPDATES", app)
        assert how() == says


async def test_a_release_that_does_not_start_is_not_restarted_into(monkeypatch, tmp_path):
    mine = "v" + version.__version__

    def broken(tag):
        if tag != mine:
            raise updater.InstallFailed("the new release does not start: ImportError")
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b", mine]], starts=broken)
    # the release this node runs is installed again over it, and the broken one is left alone from then on
    assert c["installs"] == ["preload", "v99.0.1b", mine] and len(c["checks"]) > 1
    assert c["restarts"] == 0 and updater._state(str(tmp_path)) is None      # still serving

    def half_installed(tag):
        if tag != mine:
            raise updater.Broken("install.sh: no space left on device")
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b", mine]], apply=half_installed)
    assert c["installs"][:3] == ["preload", "v99.0.1b", mine] and c["restarts"] == 0
    assert c["installs"].count("v99.0.1b") == len(c["checks"]) > 1           # a failed install is tried again
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b"]], starts=broken, ticks=300)   # no release to go back to
    assert c["installs"] == ["preload", "v99.0.1b"] and c["restarts"] == 0


async def test_an_installed_release_makes_brahma_run_start_itself_again(monkeypatch, tmp_path):
    from brahma import cli, models_api, node
    monkeypatch.setattr(models_api, "stop_for_restart", lambda delay_s=0.4: None)    # would stop this process
    monkeypatch.setattr(models_api, "_restart", models_api.threading.Event())
    await loop(monkeypatch, tmp_path, [["v99.0.1b"]], restart=None)             # the updater's own restart request
    assert models_api.restart_pending()
    ran = []
    monkeypatch.setenv("BRAHMA_RUN", "0")
    monkeypatch.setattr(cli, "load_config", lambda: {"node_id": "n"})
    monkeypatch.setattr(cli, "node_env", lambda cfg: {})
    monkeypatch.setattr(cli, "node_argv", lambda cfg: [])
    monkeypatch.setattr(node, "main", lambda argv: ran.append("node"))
    monkeypatch.setattr(models_api, "reexec", lambda: ran.append("reexec"))
    cli.cmd_run(None)
    assert ran == ["node", "reexec"]


def test_the_start_check_wants_a_clean_import_of_the_new_version(monkeypatch):
    out = SimpleNamespace(returncode=0, stdout="99.0.1b\n", stderr="")
    monkeypatch.setattr(updater.subprocess, "run", lambda argv, **kw: out)
    updater.check_starts("v99.0.1b")
    out.stdout = "noise from an import\n99.0.1b\n"
    updater.check_starts("v99.0.1b")
    out.stdout = "0.5.946b\n"                                    # the install did not take
    with pytest.raises(updater.InstallFailed, match="0.5.946b"):
        updater.check_starts("v99.0.1b")
    out.returncode, out.stderr = 1, "Traceback\nImportError: no module named qkern"
    with pytest.raises(updater.InstallFailed, match="does not start.*qkern"):
        updater.check_starts("v99.0.1b")

    def hangs(argv, **kw):
        raise updater.subprocess.TimeoutExpired(argv, 300)
    monkeypatch.setattr(updater.subprocess, "run", hangs)
    with pytest.raises(updater.InstallFailed, match="TimeoutExpired"):
        updater.check_starts("v99.0.1b")


async def test_a_source_that_never_answers_is_left_until_the_next_scheduled_check(monkeypatch, tmp_path):
    c = await loop(monkeypatch, tmp_path, [updater.CheckFailed("permission denied (publickey)")])
    days = (c["checks"][-1] - c["checks"][0]).total_seconds() / 86400
    assert days > 1 and len(c["checks"]) <= (2 * days + 2) * updater.RETRIES     # not every 15 minutes for ever


async def test_checks_run_twice_a_day_and_only_while_idle(monkeypatch, tmp_path):
    c = await loop(monkeypatch, tmp_path, [[]])                  # up to date: about two days of ticks
    assert c["installs"] == [] and c["restarts"] == 0
    hours = [t.hour for t in c["checks"][1:]]                    # after the first, at start
    assert hours and set(hours) == {7, 19} and len(c["checks"]) <= 5
    busy = Node()
    busy.idle = 10.0
    assert (await loop(monkeypatch, tmp_path, [["v99.0.1b"]], node=busy, ticks=200))["checks"] == []


async def test_a_developer_install_is_told_but_never_changed(monkeypatch, tmp_path):
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b"]], can_install=False)
    assert c["checks"] and c["installs"] == [] and c["restarts"] == 0


async def test_a_release_that_did_not_take_is_not_installed_in_a_loop(monkeypatch, tmp_path):
    updater._state(str(tmp_path), "v99.0.1b")                    # installed before, yet still the old version
    c = await loop(monkeypatch, tmp_path, [["v99.0.1b"]])
    assert c["installs"] == [] and c["restarts"] == 0
    monkeypatch.setattr(version, "__version__", "0.0.1b")       # reinstalled by hand since: update it again
    assert (await loop(monkeypatch, tmp_path, [["v99.0.1b"]]))["restarts"] == 1
    monkeypatch.undo()

    def fail(tag):
        raise updater.InstallFailed("build failed")
    c = await loop(monkeypatch, tmp_path, [["v99.0.2b"]], apply=fail)
    assert len(c["installs"]) == 2 * len(c["checks"]) <= 10 and c["restarts"] == 0   # once per check, not in a spin


def test_a_module_first_imported_after_the_install_is_still_the_old_release(tmp_path, monkeypatch):
    """The node keeps running between the install and its restart; no import in that time may reach
    the new files (or a file the installer has deleted)."""
    import importlib
    import sys

    def package(name):
        d = tmp_path / name
        d.mkdir()
        (d / "__init__.py").write_text("")
        (d / "late.py").write_text("RELEASE = 'old'\n")
        (d / "gone.py").write_text("RELEASE = 'old'\n")
        (d / "needs_extra.py").write_text("import a_package_nobody_has\n")
        importlib.import_module(name)
        return d

    def install_new_release(d):
        (d / "late.py").write_text("RELEASE = 'new, under old code'\n")
        (d / "gone.py").unlink()
        importlib.invalidate_caches()

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        d = package("unprotected")                                # what happens without preload
        install_new_release(d)
        assert importlib.import_module("unprotected.late").RELEASE.startswith("new")
        with pytest.raises(ImportError):
            importlib.import_module("unprotected.gone")

        d = package("protected")
        assert updater.preload("protected") == 2                 # needs_extra stays unloaded, without an error
        install_new_release(d)
        assert importlib.import_module("protected.late").RELEASE == "old"
        assert importlib.import_module("protected.gone").RELEASE == "old"
    finally:
        for m in [m for m in sys.modules if m.split(".")[0] in ("unprotected", "protected")]:
            del sys.modules[m]


def test_preload_leaves_no_brahma_module_for_a_later_import():
    import pkgutil
    import sys

    import brahma
    updater.preload()
    missing = [m.name for m in pkgutil.walk_packages(brahma.__path__, "brahma.")
               if m.name not in sys.modules and not m.name.endswith("__main__")]
    for name in missing:                                         # only modules that cannot load here at all
        with pytest.raises(Exception):
            __import__(name)


def test_the_helper_process_is_stopped_so_it_restarts_on_the_new_release(monkeypatch):
    from brahma.senses import client
    asked = []

    class Native:
        def __init__(self, launch, autostart):
            self.autostart = autostart

        def call(self, op, args, timeout):
            asked.append((op, self.autostart))
            return "{}"
    monkeypatch.setattr(client, "_Client", Native)
    updater.stop_helpers()
    assert asked == [("shutdown", False)]                        # never started just to be stopped

    def down(*a, **k):
        raise ConnectionRefusedError
    monkeypatch.setattr(Native, "call", down)
    updater.stop_helpers()                                       # not running: nothing to do, no error


def git(cwd, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull)
    subprocess.run(["git", "-c", "init.defaultBranch=main", "-C", str(cwd), *args], check=True, capture_output=True, env=env)


@pytest.mark.skipif(sys.platform == "win32", reason="the upgrade runs install.sh; a Windows node only reports a release")
def test_install_checks_the_release_out_in_its_own_clone_and_runs_its_installer(tmp_path, monkeypatch):
    monkeypatch.setattr(updater, "SOFTWARE_KEYS", ())       # the signature check has its own tests below
    origin, mine, home = tmp_path / "origin", tmp_path / "mine", tmp_path / "home"
    origin.mkdir()
    home.mkdir()
    git(origin, "init", "--quiet")
    (origin / "install.sh").write_text('echo "old $@" > "$BRAHMA_HOME/ran"\n')
    git(origin, "add", "-A")
    git(origin, "commit", "--quiet", "-m", "one")
    git(tmp_path, "clone", "--quiet", str(origin), str(mine))
    (origin / "install.sh").write_text('echo "new $@" > "$BRAHMA_HOME/ran"\n')
    git(origin, "commit", "--quiet", "-am", "two")
    git(origin, "tag", "-a", "v99.0.1b", "-m", "release")
    (mine / "notes.txt").write_text("the owner's own work")       # uncommitted, must survive

    (home / "src.new" / ".git").mkdir(parents=True)               # a first clone that was cut short
    seen = updater.remote_tags(str(mine))
    assert list(seen) == ["v99.0.1b"] and updater.newest(seen, version.__version__) == "v99.0.1b"
    with pytest.raises(updater.InstallFailed, match="the check saw"):   # the tag is not the object the check saw
        updater.install(str(mine), "v99.0.1b", str(home), "0" * 40)
    assert not (home / "ran").exists()
    updater.install(str(mine), "v99.0.1b", str(home), seen["v99.0.1b"])
    assert (home / "ran").read_text().startswith("new --upgrade") and not (home / "src.new").exists()
    assert (mine / "install.sh").read_text().startswith('echo "old')       # the owner's checkout did not move
    assert (mine / "notes.txt").exists()

    (origin / "install.sh").write_text("exit 3\n")
    git(origin, "commit", "--quiet", "-am", "three")
    git(origin, "tag", "-a", "v99.0.2b", "-m", "release")
    with pytest.raises(updater.InstallFailed):                   # from the updater's clone now, and a failing installer
        updater.install(str(home / "src"), "v99.0.2b", str(home), updater.remote_tags(str(mine))["v99.0.2b"])
    fork = tmp_path / "fork"                                     # a reinstall from a fork moves the release source
    git(tmp_path, "clone", "--quiet", str(origin), str(fork))
    git(mine, "remote", "set-url", "origin", str(fork))
    with pytest.raises(updater.InstallFailed):
        updater.install(str(mine), "v99.0.2b", str(home), updater.remote_tags(str(mine))["v99.0.2b"])
    assert subprocess.run(["git", "-C", str(home / "src"), "remote", "get-url", "origin"], capture_output=True,
                          text=True).stdout.strip() == str(fork)
    with pytest.raises(updater.InstallFailed):
        updater.install(str(mine), "--upload-pack=x", str(home), "0" * 40)
    with pytest.raises(updater.CheckFailed):
        updater.remote_tags(str(tmp_path / "nowhere"))


def _release_signer():
    """A release key, its pinned public key, and the release script's own signer for a tag."""
    from pathlib import Path

    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import release
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    return key, pub, release.tag_signature


def test_a_release_is_installed_only_when_a_pinned_release_key_signed_it(tmp_path, monkeypatch):
    key, pub, sign = _release_signer()
    other, _, _ = _release_signer()
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "--quiet")
    (repo / "a").write_text("one")
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", "one")

    def rev(name):
        return subprocess.run(["git", "-C", str(repo), "rev-parse", name], capture_output=True, text=True).stdout.strip()
    head = rev("HEAD")
    good = sign("v99.0.1b", head, key)
    git(repo, "tag", "-a", "v99.0.1b", "-m", f"Brahma v99.0.1b\n\nSHA256SUMS:\n(not built)\n\n{good}\n")
    git(repo, "tag", "-a", "v99.0.2b", "-m", "Brahma v99.0.2b, not signed")
    git(repo, "tag", "-a", "v99.0.3b", "-m", f"signed by someone else\n\n{sign('v99.0.3b', head, other)}\n")
    git(repo, "tag", "-a", "v99.0.4b", "-m", f"another release's signature\n\n{good}\n")
    git(repo, "tag", "v99.0.5b")                                                 # a plain tag has no message to sign
    (repo / "a").write_text("two")
    git(repo, "commit", "--quiet", "-am", "two")
    git(repo, "tag", "-a", "v99.0.6b", "-m", f"the signed name on another commit\n\n{sign('v99.0.6b', head, key)}\n")

    assert updater.verify_release(str(repo), "v99.0.1b", rev("v99.0.1b"), (pub,)) == head
    assert updater.verify_release(str(repo), "v99.0.1b", rev("v99.0.1b"), ("0" * 64, pub)) == head   # one of several keys
    for tag, why in (("v99.0.2b", "not signed"), ("v99.0.3b", "trusts"), ("v99.0.4b", "trusts"),
                     ("v99.0.5b", "not signed"), ("v99.0.6b", "trusts")):
        with pytest.raises(updater.InstallFailed, match=why):
            updater.verify_release(str(repo), tag, rev(tag), (pub,))
    assert updater.verify_release(str(repo), "v99.0.2b", rev("v99.0.2b"), ()) == head    # no key pinned: nothing to check
    with pytest.raises(updater.InstallFailed, match="trusts"):                           # Asyml8's key is pinned
        updater.verify_release(str(repo), "v99.0.1b", rev("v99.0.1b"))


def test_the_pinned_key_is_the_one_that_signs_the_model_library():
    import base64
    keys = os.path.join(os.path.dirname(updater.__file__), "..", "native", "dataplane", "src", "seeding", "release_keys.json")
    with open(keys) as f:
        (key,) = json.load(f)["keys"]
    assert updater.SOFTWARE_KEYS == (base64.urlsafe_b64decode(key["x"] + "=").hex(),)


@pytest.mark.skipif(sys.platform == "win32", reason="the upgrade runs install.sh; a Windows node only reports a release")
def test_an_unsigned_release_is_never_checked_out_or_run_once_a_key_is_pinned(tmp_path, monkeypatch):
    key, pub, sign = _release_signer()
    origin, mine, home = tmp_path / "origin", tmp_path / "mine", tmp_path / "home"
    origin.mkdir()
    home.mkdir()
    git(origin, "init", "--quiet")
    (origin / "install.sh").write_text('echo ran >> "$BRAHMA_HOME/ran"\n')
    git(origin, "add", "-A")
    git(origin, "commit", "--quiet", "-m", "one")
    git(tmp_path, "clone", "--quiet", str(origin), str(mine))
    head = subprocess.run(["git", "-C", str(origin), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git(origin, "tag", "-a", "v99.0.1b", "-m", "not signed")
    git(origin, "tag", "-a", "v99.0.2b", "-m", f"signed\n\n{sign('v99.0.2b', head, key)}\n")
    monkeypatch.setattr(updater, "SOFTWARE_KEYS", (pub,))
    seen = updater.remote_tags(str(mine))
    with pytest.raises(updater.InstallFailed, match="not signed"):
        updater.install(str(mine), "v99.0.1b", str(home), seen["v99.0.1b"])
    assert not (home / "ran").exists() and not (home / "src" / "install.sh").exists()    # nothing of it on disk to run
    updater.install(str(mine), "v99.0.2b", str(home), seen["v99.0.2b"])
    assert (home / "ran").read_text() == "ran\n"


@pytest.mark.skipif(sys.platform == "win32", reason="the upgrade runs install.sh; a Windows node only reports a release")
def test_install_leaves_a_checkout_the_owner_made_where_its_clone_goes(tmp_path):
    origin, home = tmp_path / "origin", tmp_path / "home"
    origin.mkdir()
    home.mkdir()
    git(origin, "init", "--quiet")
    (origin / "install.sh").write_text('echo ran > "$BRAHMA_HOME/ran"\n')
    git(origin, "add", "-A")
    git(origin, "commit", "--quiet", "-m", "one")
    git(origin, "tag", "-a", "v99.0.1b", "-m", "release")
    git(tmp_path, "clone", "--quiet", str(origin), str(home / "src"))      # the owner cloned into <home>/src
    (home / "src" / "install.sh").write_text("the owner's uncommitted edit")

    seen = updater.remote_tags(str(home / "src"))
    with pytest.raises(updater.InstallFailed, match="your own checkout"):
        updater.install(str(home / "src"), "v99.0.1b", str(home), seen["v99.0.1b"])
    assert (home / "src" / "install.sh").read_text() == "the owner's uncommitted edit" and not (home / "ran").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="install.sh runs on macOS and Linux")
def test_the_real_installer_upgrades_the_code_and_leaves_the_model_config_and_service(tmp_path):
    """install.sh --upgrade itself, with uv and the virtualenv's python replaced by recorders."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    home, user, tools, log = tmp_path / "brahma", tmp_path / "user", tmp_path / "bin", tmp_path / "log"
    (home / "models" / "granite").mkdir(parents=True)
    (home / "models" / "granite" / "arch.json").write_text("the model")
    (home / "config.json").write_text("the owner's config")
    tools.mkdir()
    user.mkdir()
    # uv records what it is asked to install; `uv venv` makes a python that records its arguments
    (tools / "uv").write_text(f"""#!/bin/sh
echo "uv $@" >> "{log}"
[ -n "$FAIL_PIP" ] && [ "$1" = pip ] && exit 1
if [ "$1" = venv ]; then for a; do d="$a"; done; mkdir -p "$d/bin"
  printf '#!/bin/sh\\necho "python $@" >> "{log}"\\n' > "$d/bin/python"; chmod +x "$d/bin/python"
  printf '#!/bin/sh\\necho "maturin $@" >> "{log}"\\n' > "$d/bin/maturin"; chmod +x "$d/bin/maturin"; fi
""")
    (tools / "uv").chmod(0o755)
    # cargo records the build and leaves a brahma-expertd where install.sh copies it from
    (tools / "cargo").write_text(f"""#!/bin/sh
echo "cargo $@" >> "{log}"
mkdir -p "$CARGO_TARGET_DIR/release" && : > "$CARGO_TARGET_DIR/release/brahma-expertd"
""")
    (tools / "cargo").chmod(0o755)
    # CARGO_HOME and RUSTUP_HOME point into tmp_path so a real cargo on the runner can't stand in for the recorder
    env = dict(os.environ, HOME=str(user), BRAHMA_HOME=str(home), CARGO_TARGET_DIR=str(tmp_path / "target"),
               CARGO_HOME=str(tmp_path / "cargo"), RUSTUP_HOME=str(tmp_path / "rustup"),
               PATH=f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin")

    def upgrade(**more):
        return subprocess.run(["bash", os.path.join(root, "install.sh"), "--upgrade"],
                              capture_output=True, text=True, env=dict(env, **more), cwd=tmp_path)
    r = upgrade()
    said = log.read_text()
    assert r.returncode == 0 and "Upgraded to" in r.stdout, r.stdout + r.stderr
    deps = [line for line in said.splitlines() if line.endswith(f" -r {root}/requirements-voice.lock")]
    assert len(deps) == 1 and " --require-hashes " in deps[0]                     # dependencies, hash-checked
    # Linux takes CPU torch from PyTorch's index; macOS needs no extra index
    assert ("--extra-index-url https://download.pytorch.org/whl/cpu" in deps[0]) == (sys.platform == "linux")
    # the code, again, built from a copy in BRAHMA_HOME so the checkout is never written to
    assert f"--no-deps --no-build-isolation --reinstall-package brahma-mesh {home}/brahma-src." in said
    assert "cargo build --quiet --release -p brahma-dataplane --bin brahma-expertd" in said   # the data plane
    assert (home / "venv" / "bin" / "brahma-expertd").exists()
    for name in ("mybrahma", "brahma"):
        assert os.readlink(user / ".local" / "bin" / name) == str(home / "venv" / "bin" / "mybrahma")
    # it stopped there: no model conversion, no `brahma init` (venv/bin/mybrahma does not even exist), no service
    assert "models add" not in said and "Checking the model" not in r.stdout
    assert (home / "config.json").read_text() == "the owner's config"
    assert (home / "models" / "granite" / "arch.json").read_text() == "the model"
    assert sorted(os.listdir(home)) == ["config.json", "models", "venv"] and not (user / "Library").exists()
    assert not (user / ".config").exists()
    assert upgrade(FAIL_PIP="1").returncode != 0                  # a failed install is an error, not "Upgraded"


def test_config_can_turn_automatic_updates_off():
    from brahma import cli, config
    base = {"node_id": 1, "host": "127.0.0.1", "bind_host": "127.0.0.1", "port": 1, "data_dir": "d",
            "dashboard_port": 2, "model_dir": "m", "cache_mb": 1, "mesh_key": "k"}
    assert "--auto-update" not in cli.node_argv(base)
    argv = cli.node_argv(base | {"auto_update": False})
    assert argv[argv.index("--auto-update") + 1] == "off"
    assert config.node_config(config.node_arg_parser().parse_args(argv)).auto_update == "off"
    assert config.node_config(config.node_arg_parser().parse_args(cli.node_argv(base))).auto_update == "on"
    for guess in ("off", 0, None):                               # a guess must not leave updates on
        with pytest.raises(SystemExit, match="auto_update must be true or false"):
            cli.node_argv(base | {"auto_update": guess})


def test_only_a_node_in_the_installer_virtualenv_installs(monkeypatch, tmp_path):
    from brahma import cli
    monkeypatch.setattr(cli, "_install_kind", lambda: ("copy", "/repo", True))
    monkeypatch.setattr(updater.sys, "platform", "win32")
    assert updater.source(str(tmp_path / "venv"), str(tmp_path)) == ("/repo", False, "Windows")    # no install.ps1 upgrade yet
    monkeypatch.setattr(updater.sys, "platform", "linux")
    assert updater.source(str(tmp_path / "venv"), str(tmp_path)) == ("/repo", True, "copy")
    repo, can_install, kind = updater.source(str(tmp_path / "conda"), str(tmp_path))
    assert repo == "/repo" and not can_install and "outside" in kind


def test_the_coordinators_own_reads_of_the_store_are_not_use():
    """It reads the store every graph_interval_s (2 minutes), so counting them, no node was ever idle for IDLE_S."""
    from brahma.node import ShardNode
    store = {"idle_s": 1.0, "handing_off": False}
    n = SimpleNamespace(inflight=0, last_active=time.time() - 900, _front_status=lambda what: store)
    assert ShardNode._idle_for(n) >= 900
    store["handing_off"] = True
    assert ShardNode._idle_for(n) == 0
    store["handing_off"], n.inflight = False, 1
    assert ShardNode._idle_for(n) == 0
