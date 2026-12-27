# SPDX-License-Identifier: AGPL-3.0-only
"""brahma-hands on a real desktop: a GTK window on a virtual screen, read, typed into and pressed.

Skipped where there is no built program or no desktop to put on the screen. On Ubuntu:

    apt install xvfb openbox at-spi2-core dbus python3-gi gir1.2-gtk-3.0 libxkbcommon-dev
    cargo build --manifest-path native/hands/Cargo.toml
    BRAHMA_HANDS=native/hands/target/debug/brahma-hands pytest tests/test_hands_desktop.py
"""
import base64
import json
import os
import shutil
import subprocess
import time

import pytest

HANDS = os.environ.get("BRAHMA_HANDS", "")
GTK = os.environ.get("BRAHMA_GTK_PYTHON", "/usr/bin/python3")        # the interpreter python3-gi is built for

WINDOWS = '''
import gi
gi.require_version("Gtk", "3.0")
from gi.repository import Gtk, GLib
GLib.set_prgname("shopping")
def window(title):
    w, box = Gtk.Window(title=title), Gtk.Box(orientation=1)
    w.add(box)
    return w, box
def field(box, name, hidden=False):
    e = Gtk.Entry(visibility=not hidden)
    e.get_accessible().set_name(name)
    box.add(e)
    return e
w, box = window("Shopping list")
item, pin = field(box, "Item"), field(box, "PIN", True)
pin.set_text("1234")
note = Gtk.TextView()
note.get_accessible().set_name("Note")
box.add(note)
said = Gtk.Label(label="nothing yet")
box.add(said)
for name in ("Add", "Delete all"):
    b = Gtk.Button(label=name)
    b.connect("clicked", lambda _, n=name: said.set_text(f"{n}: {item.get_text()}"))
    box.add(b)
item.connect("activate", lambda _: said.set_text(f"Entered: {item.get_text()}"))
ours, inside = window("Brahma Chat")
inside.add(Gtk.Button(label="Always allow"))
ours.show_all()
w.show_all()
w.present()
Gtk.main()
'''


def _missing() -> str | None:
    if not HANDS or not os.path.exists(HANDS):
        return "BRAHMA_HANDS is not a built brahma-hands"
    for tool in ("xvfb-run", "dbus-run-session", "openbox"):
        if not shutil.which(tool):
            return f"no {tool}"
    ok = subprocess.run([GTK, "-c", "import gi; gi.require_version('Gtk', '3.0')"], capture_output=True).returncode == 0
    return None if ok else "no GTK for Python"


pytestmark = pytest.mark.skipif(bool(_missing()), reason=_missing() or "")


class Hands:
    def __init__(self, folder):
        (folder / "windows.py").write_text(WINDOWS)
        runtime = folder / "run"
        runtime.mkdir(mode=0o700)
        env = {**os.environ, "XDG_RUNTIME_DIR": str(runtime), "GTK_MODULES": "gail:atk-bridge", "NO_AT_BRIDGE": "0"}
        env.pop("WAYLAND_DISPLAY", None)
        script = 'openbox & sleep 1; "$1" "$2" & "$3"; kill %1 %2'
        self.p = subprocess.Popen(["xvfb-run", "-a", "-s", "-screen 0 1024x768x24", "dbus-run-session", "--", "bash", "-c", script, "-",
                                   GTK, str(folder / "windows.py"), HANDS],
                                  env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def ask(self, **request) -> dict:
        self.p.stdin.write(json.dumps({"id": 1, **request}) + "\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            if line.startswith('{"'):
                return json.loads(line)
        raise AssertionError("brahma-hands ended")

    def plan(self, tool, **args) -> dict:
        return self.ask(op="plan", tool=tool, args=args)

    def go(self, tool, **args) -> dict:
        plan = self.plan(tool, **args)
        assert "ok" in plan, plan
        done = self.ask(op="do", plan=plan["ok"]["plan"])
        assert "ok" in done, done
        return done["ok"]

    def look(self, find="") -> str:
        return self.go("look_at_app", app="shopping", find=find)["text"]

    def ref(self, find) -> str:
        return self.look(find).split()[0]


@pytest.fixture
def hands(tmp_path):
    h = Hands(tmp_path)
    try:
        end = time.time() + 30
        while "shopping" not in h.go("list_apps")["text"]:
            assert time.time() < end, "the window did not open"
            time.sleep(0.3)
        yield h
    finally:
        h.p.stdin.close()
        h.p.wait(20)


def test_an_app_is_read_typed_into_and_pressed(hands):
    seen = hands.look()
    assert 'button "Add"' in seen and "nothing yet" in seen
    assert "1234" not in seen and "only the owner types it" in seen
    assert "Always allow" not in seen, "Brahma's own window is not shown"

    item = hands.ref("item text_field")
    hands.go("type_text", app="shopping", ref=item, text="milk")
    hands.go("press", app="shopping", ref=hands.ref("add button"))
    assert "Add: milk" in hands.look()

    hands.go("press", app="shopping", ref=item)
    enter = hands.plan("press_keys", app="shopping", keys="enter")
    assert enter["ok"]["kind"] == "send"
    assert "ok" in hands.ask(op="do", plan=enter["ok"]["plan"])
    assert "Entered: milk" in hands.look()

    hands.go("type_text", app="shopping", ref=hands.ref("note text_area"), text="one\ntwo")
    assert "one two" in hands.look("note")
    assert hands.plan("press", app="shopping", ref=hands.ref("delete button"))["ok"]["kind"] == "delete"
    assert "password" in hands.plan("type_text", app="shopping", ref=hands.ref("pin text_field"), text="9")["error"]
    assert base64.b64decode(hands.go("picture_of_app", app="shopping")["png"]).startswith(b"\x89PNG")
