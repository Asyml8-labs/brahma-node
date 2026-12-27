# SPDX-License-Identifier: AGPL-3.0-only
"""One chat open in two windows, as on a computer and its paired phone (brahma/phone.py): neither window
loses what the other added. The real page in headless Chrome, a stub model, and the real chat store."""
import json
import threading
import time
from http.server import ThreadingHTTPServer

import pytest
from test_chat_queue import CHROME, _idle, _Node, _say, _wait_got, sync_playwright

from brahma import chats, pages


class _Stored(_Node):
    delay = 0.0                                            # seconds the chat list takes, as over slow Wi-Fi
    down = False                                           # the chat list fails, as when the node restarts

    def _chats(self, f, *args):
        try:
            self._json(f(*args))
        except chats.ChatError as e:
            self._json({"error": str(e)}, e.status)

    def do_GET(self):
        if self.path == "/api/chats":
            time.sleep(self.delay)
            if self.down:
                return self._json({"error": "restarting"}, 503)
            return self._chats(chats.summary)
        if self.path.startswith("/api/chats/"):
            return self._chats(chats.get, self.path.rsplit("/", 1)[-1])
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/chats":
            return super().do_POST()
        return self._chats(chats.apply, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))


@pytest.fixture
def two(tmp_path, monkeypatch):
    """Two windows of the page, each in a browser profile of its own, showing the same saved chat."""
    if not (CHROME and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    _Node.got, _Node.page = [], pages.render("/chat")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stored)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-proxy-server"])
        errs, out = [], []
        for _ in range(2):
            pg = b.new_context().new_page()
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
            pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
            out.append(pg)
            if not _Node.got:
                _say(pg, "one")
                _wait_got(1)
                _idle(pg)
                _saved(2)
            else:
                pg.click("#plist [data-open]")
                pg.wait_for_selector(".msg.asst")
        yield out
        assert errs == [], errs
        b.close()
    srv.shutdown()


def _asked():
    return sorted([m["content"] for m in chats.get(c["id"])["messages"] if m["role"] == "user"]
                  for c in chats.summary()["chats"])


def _saved(n, timeout=15):
    """Wait until the newest chat holds n messages."""
    end = time.time() + timeout
    while not (chats.summary()["chats"] and chats.summary()["chats"][0]["n"] == n):
        assert time.time() < end, chats.summary()
        time.sleep(0.05)


def test_a_window_left_open_goes_on_from_what_the_other_added(two):
    old, phone = two
    _say(phone, "two")
    _wait_got(2)
    _idle(phone)
    _saved(4)
    _say(old, "three")                                     # still showing only "one"
    _wait_got(3)
    _idle(old)
    _saved(6)
    assert _asked() == [["one", "two", "three"]]
    assert _Node.got[-1]["n"] == 5                         # the model read the phone's turn too
    assert old.locator(".msg.user").count() == 3


def test_coming_back_to_a_window_shows_the_newer_messages_and_keeps_the_draft(two):
    old, phone = two
    _say(phone, "two")
    _wait_got(2)
    _idle(phone)
    _saved(4)
    old.fill("#in", "a draft")
    old.evaluate("window.dispatchEvent(new Event('focus'))")
    old.wait_for_function("document.querySelectorAll('.msg').length === 4")
    assert old.input_value("#in") == "a draft"


def test_coming_back_during_a_reply_leaves_it_streaming(two):
    old, _ = two
    _say(old, "slow")
    _wait_got(2)
    old.evaluate("window.dispatchEvent(new Event('focus'))")
    _idle(old)
    _saved(4)
    assert "slow-39" in old.locator(".msg.asst").last.inner_text()
    assert _asked() == [["one", "slow"]]


def test_two_windows_answering_at_once_keep_both(two):
    old, phone = two
    _say(old, "slow a")
    _wait_got(2)
    _say(phone, "slow b")                                  # reads the chat with "slow a" already in it
    _wait_got(3)
    _idle(old)
    _idle(phone)
    old.wait_for_function("document.querySelectorAll('#plist [data-open]').length === 2")
    assert _asked() == [["one", "slow a"], ["one", "slow a", "slow b"]]
    for c in chats.summary()["chats"]:                     # each reply was saved whole
        last = [m["content"] for m in chats.get(c["id"])["messages"] if m["role"] == "assistant"][-1]
        assert "-39" in last


def test_what_is_typed_or_sent_during_the_look_for_newer_messages_is_kept(two, monkeypatch):
    old, _ = two
    monkeypatch.setattr(_Stored, "delay", 1.5)
    _say(old, "two")
    old.wait_for_function("document.getElementById('in').value === ''")
    _say(old, "three")
    old.fill("#in", "a draft")
    assert len(_Node.got) == 1                             # still looking: nothing has been sent yet
    _wait_got(3)
    _idle(old)
    _saved(6)
    assert _asked() == [["one", "two", "three"]] and old.input_value("#in") == "a draft"


def test_a_message_keeps_its_files_and_the_tools_switch_from_when_it_was_sent(two, monkeypatch, tmp_path):
    old, _ = two
    monkeypatch.setattr(_Stored, "delay", 1.5)
    (tmp_path / "n.txt").write_text("a note")
    old.set_input_files("#file", str(tmp_path / "n.txt"))
    old.wait_for_selector("#atts .att")
    _say(old, "with a file")
    old.wait_for_function("!document.querySelector('#atts .att')")
    _say(old, "without")
    _wait_got(3)
    _idle(old)
    assert [(g["q"], g["files"]) for g in _Node.got[1:]] == [("with a file", ["n.txt"]), ("without", [])]
    old.evaluate("AG.here=AG.on=true;AG.auto=false;window.ran=0;agStart=()=>{ran++};0")
    _say(old, "with tools")
    old.wait_for_function("checking")
    old.evaluate("agSet(false)")
    old.wait_for_function("ran === 1")
    assert len(_Node.got) == 3


def test_a_message_is_sent_when_the_look_for_newer_messages_fails(two, monkeypatch):
    old, _ = two
    monkeypatch.setattr(_Stored, "down", True)
    _say(old, "two")
    _wait_got(2)
    _idle(old)
    _saved(4)
    assert _asked() == [["one", "two"]] and old.input_value("#in") == ""


def test_a_reply_that_starts_during_the_look_leaves_the_order_of_what_was_sent(two, monkeypatch):
    old, _ = two
    monkeypatch.setattr(_Stored, "delay", 1.5)
    _say(old, "two")
    old.wait_for_function("checking")
    old.evaluate("setBusy(true)")                          # as Retry does
    _say(old, "three")
    old.wait_for_function("!checking")
    assert old.evaluate("Q.items.map(i => i.q)") == ["two", "three"] and len(_Node.got) == 1
    old.evaluate("setBusy(false);qDrain(true)")
    _wait_got(3)
    _idle(old)
    _saved(6)
    assert _asked() == [["one", "two", "three"]]


def test_a_message_queued_with_tools_off_never_runs_them(two):
    old, _ = two
    old.evaluate("AG.here=AG.auto=true;AG.on=false;AG.id='brahma';window.ran=0;agStart=()=>{ran++};0")
    _say(old, "slow")
    _wait_got(2)
    _say(old, "open my files")
    old.evaluate("AG.on=AG.auto=true")
    assert old.evaluate("agFor('open my files')")          # sent now, it would run tools
    _wait_got(3)
    _idle(old)
    assert _Node.got[-1]["q"] == "open my files" and old.evaluate("ran") == 0
