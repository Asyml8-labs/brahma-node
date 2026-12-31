# SPDX-License-Identifier: AGPL-3.0-only
"""The chat page's queue: a message sent while a reply streams waits and goes when the reply finishes;
Send now stops the reply and sends that message at once; Stop holds the queue. Also the empty chat's
ideas (the starters and the ball), read ahead into the prefix cache once the model is loaded.

Runs the real page (pages.render) in headless Chrome against a stub node whose /api/chat streams
slowly, and checks the order the node received the messages in."""
import base64
import io
import itertools
import json
import os
import re
import shutil
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from brahma import pages
CHROME = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None


INFO = {"model": "Stub MoE", "nodes": 1, "board": 1}
BUSY = {"status": "skipped", "reason": "busy"}


class _Node(BaseHTTPRequestHandler):
    got: ClassVar[list] = []          # the user prompts /api/chat received, in order
    ahead: ClassVar[list] = []        # the /api/read_ahead bodies, with when each arrived and was answered
    info: ClassVar[dict] = INFO
    ahead_reply: ClassVar[dict] = BUSY
    say: ClassVar[tuple] = ({}, 200)  # what api/senses/say answers
    played: ClassVar[list] = []       # the senses routes the page posted to
    linked: ClassVar[int] = 0         # other devices connected now
    no_video: ClassVar[str] = ""      # why live video is not in this install ("" when it is)
    pictures: ClassVar[bool] = True   # a chat here can use a picture
    add_camera: ClassVar[dict | None] = None   # the live camera models to add
    adding: ClassVar[dict] = None
    page = ""

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/chat"):
            b = self.page.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path.startswith("/api/info"):
            self._json(self.info)
        elif self.path.startswith("/api/chats"):
            self._json({"chats": [], "groups": []})
        elif self.path == "/api/capabilities":
            self._json({"capabilities": [{"parts": [{"ref": "perception.vision", "unsupported": self.no_video,
                                                       "add": self.add_camera}]}]})
        elif self.path == "/api/linked":
            self._json({"linked": self.linked})
        elif self.path == "/api/models":
            self._json({"models": [], "available": [], "adding": self.adding, "pictures": self.pictures})
        elif self.path.startswith("/api/plugins"):
            self._json({"band": {}, "plugins": []})
        else:
            self._json({"error": "not here"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path.startswith("/api/chats"):
            return self._json({"chat": {"id": "c1"}, "chats": [], "groups": []})
        if self.path.startswith("/api/senses/"):
            self.played.append(self.path.rsplit("/", 1)[-1])
            return self._json(*(self.say if self.path.endswith("/say") else ({"ok": True}, 200)))
        if self.path == "/api/models/add":
            _Node.adding, _Node.pictures, _Node.add_camera = {"key": body["key"], "state": "done"}, True, None
            return self._json({"ok": True})
        if self.path.startswith("/api/attach/preview"):
            return self._json({"kind": "image", "warnings": [], "text": "", "meta": {}})
        if self.path.startswith("/api/read_ahead"):
            t0 = time.time()
            time.sleep(0.2)
            self._json(self.ahead_reply)
            self.ahead.append({"body": body, "t0": t0, "t1": time.time()})
            return None
        if not self.path.startswith("/api/chat"):
            return self._json({"error": "not here"}, 404)
        q = body["messages"][-1]["content"]
        self.got.append({"q": q, "n": len(body["messages"]),
                         "files": [a["name"] for a in body.get("attachments") or []]}
                        | ({"mode": body["mode"]} if "mode" in body else {}))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        slow = q.startswith("slow")
        try:
            for i in range(40 if slow else 3):
                ev = {"type": "token", "text": f"{q}-{i} ", "ms": 5}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.1 if slow else 0.01)
            self.wfile.write(b'data: {"type":"done","new_tokens":3,"tok_s":1,"ttft_ms":1,"stop":"eos"}\n\n')
        except (BrokenPipeError, ConnectionResetError):
            pass                                           # the page stopped the reply


@pytest.fixture
def page(request):
    """The chat page on the stub node; parametrize indirectly with {"info": ..., "reply": ...} to change
    what api/info says and what api/read_ahead answers."""
    if not (CHROME and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    opts = getattr(request, "param", {})
    _Node.got, _Node.ahead = [], []
    _Node.info = INFO | opts.get("info", {})
    _Node.ahead_reply = opts.get("reply", BUSY)
    _Node.no_video, _Node.pictures, _Node.adding = opts.get("no_video", ""), opts.get("pictures", True), None
    _Node.add_camera, _Node.linked = opts.get("add_camera"), 0
    _Node.page = pages.render("/chat")
    if _Node.no_video:                                     # as served where the camera's packages are missing
        _Node.page = _Node.page.replace('"perception.vision":true', '"perception.vision":false').replace(
            '"perception.vision": true', '"perception.vision": false')
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Node)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-proxy-server", "--use-fake-ui-for-media-stream",
                                                                              "--use-fake-device-for-media-stream"])
        pg = b.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
        pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
        yield pg
        assert errs == [], errs
        b.close()
    srv.shutdown()


def _say(pg, text):
    pg.fill("#in", text)
    pg.press("#in", "Enter")


def _wait_got(n, timeout=15):
    t0 = time.time()
    while len(_Node.got) < n:
        assert time.time() - t0 < timeout, _Node.got
        time.sleep(0.05)


def _idle(pg):
    pg.wait_for_function("!checking && document.querySelector('#send').title.startsWith('Send') && !document.querySelector('.cursor,.think')",
                         timeout=15000)


def test_a_message_typed_mid_reply_waits_then_goes_with_the_reply_in_its_context(page):
    _say(page, "slow first")
    _wait_got(1)
    assert page.get_attribute("#send", "title") == "Stop"
    _say(page, "second")
    assert page.input_value("#in") == "", "the composer is free for the next message"
    assert page.locator(".qi").count() == 1 and "second" in page.text_content(".qi .qt")
    assert "sends when this reply finishes" in page.text_content(".queue .qh")
    page.fill("#in", "draft")
    assert page.get_attribute("#send", "title").startswith("Queue"), "with a draft the button queues, not stops"
    page.fill("#in", "")
    _wait_got(2)
    assert _Node.got[1] == {"q": "second", "n": 3, "files": []}, "sent after the first reply, which it carries"
    assert page.locator(".qi").count() == 0
    _idle(page)
    assert page.locator(".msg.user").count() == 2 and "Stopped" not in page.text_content("#thread")


def test_send_now_stops_the_reply_and_jumps_the_queue(page):
    _say(page, "slow A")
    _wait_got(1)
    _say(page, "slow B")
    _say(page, "C")
    assert page.locator(".qi").count() == 2
    page.locator(".qi", has_text="C").locator(".qnow").click()
    _wait_got(2)
    assert _Node.got[1]["q"] == "C", _Node.got
    assert "Stopped" in page.text_content(".msg.asst >> nth=0"), "the stopped reply keeps what it wrote"
    _wait_got(3)
    assert [g["q"] for g in _Node.got] == ["slow A", "C", "slow B"]
    page.click("#send")                                    # Stop: the last one, nothing waits
    _idle(page)


def test_stop_holds_the_queue_until_send(page):
    _say(page, "slow X")
    _wait_got(1)
    _say(page, "Y")
    page.click("#send")                                    # the composer is empty: this is Stop
    page.wait_for_function("document.querySelector('.queue .qh')?.textContent.includes('held')")
    time.sleep(0.4)
    assert len(_Node.got) == 1, "Stop does not send the next message"
    assert not page.is_disabled("#send")
    page.click("#send")                                    # an empty composer: Send goes on with the queue
    _wait_got(2)
    assert _Node.got[1]["q"] == "Y"
    _idle(page)


def test_edit_puts_a_queued_message_back_in_the_composer(page):
    _say(page, "slow P")
    _wait_got(1)
    _say(page, "fix me")
    page.click(".qi [data-q=edit]")
    assert page.input_value("#in") == "fix me" and page.locator(".qi").count() == 0
    page.fill("#in", "")
    _say(page, "gone")
    page.click(".qi [data-q=del]")
    assert page.locator(".qi").count() == 0
    page.click("#send")
    _idle(page)
    assert len(_Node.got) == 1


def test_a_new_chat_puts_the_queue_back_in_the_composer(page):
    _say(page, "slow R")
    _wait_got(1)
    _say(page, "one")
    _say(page, "two")
    page.click("#new")
    assert page.input_value("#in") == "one\n\ntwo", "nothing queued is lost or sent to the new chat"
    assert page.locator(".qi").count() == 0
    time.sleep(0.3)
    assert len(_Node.got) == 1


def test_an_empty_image_command_in_the_queue_does_not_stall_it(page):
    _say(page, "slow S")
    _wait_got(1)
    _say(page, "/image")
    _say(page, "hi")
    _wait_got(2)
    assert _Node.got[1]["q"] == "hi", "the queue moves past a /image with nothing to make"
    _idle(page)


def test_a_queued_camera_question_takes_its_picture_with_it(page):
    page.evaluate("window.brahmaEyes={look:async()=>({image_b64:'AAAA',report:'a desk'})}")
    _say(page, "slow T")
    _wait_got(1)
    _say(page, "what do you see?")
    _say(page, "slow and then this")
    _wait_got(2)
    assert _Node.got[1]["files"] == ["camera.jpg"] and _Node.got[1]["q"].endswith("what do you see?")
    assert page.locator("#atts .att").count() == 0, "the picture is not left in the message box"
    _wait_got(3)
    assert _Node.got[2]["files"] == []
    page.click("#send")
    _idle(page)


def test_putting_the_queue_back_keeps_to_five_files_a_message(page, tmp_path):
    files = []
    for i in range(6):
        f = tmp_path / f"n{i}.txt"
        f.write_text(f"note {i}")
        files.append(str(f))
    _say(page, "slow U")
    _wait_got(1)
    for part, text in ((files[:3], "first three"), (files[3:], "last three")):
        page.set_input_files("#file", part)
        page.wait_for_function("document.querySelectorAll('#atts .att').length===3")
        _say(page, text)
    assert page.locator(".qi").count() == 2
    page.click("#new")
    assert page.locator("#atts .att").count() == 3 and page.input_value("#in") == "first three"
    assert page.locator(".qi").count() == 1 and "held" in page.text_content(".queue .qh"), \
        "what would make 6 files stays queued"
    page.click(".qi [data-q=edit]")
    assert page.locator(".qi").count() == 1, "edit refuses what would make 6 files in the box"
    assert "more than 5 files" in page.text_content("#note")
    time.sleep(0.3)
    assert len(_Node.got) == 1


IDEAS = json.loads((Path(__file__).parents[1] / "native/dataplane/src/pages/starters.json").read_text(encoding="utf-8"))
STARTERS = [i["ask"] for i in IDEAS["starters"]]
BALL = {i["title"]: i["ask"] for i in IDEAS["ball"]}
STARTED = {"status": "started", "tokens": 40}


def _chip_reads():
    """The read-aheads of an idea: exactly one user message, holding a starter's text or one of the ball's."""
    asks = [*STARTERS, *BALL.values()]
    return [a for a in _Node.ahead if [m["content"] for m in a["body"]["messages"]] in [[q] for q in asks]]


def _asks():
    return [a["body"]["messages"][0]["content"] for a in _chip_reads()]


def _wait_ahead(n, timeout=20):
    t0 = time.time()
    while len(_chip_reads()) < n:
        assert time.time() - t0 < timeout, _Node.ahead
        time.sleep(0.05)


@pytest.mark.parametrize("page", [{"info": {"loaded": True}, "reply": STARTED}], indirect=True)
def test_the_starters_and_the_balls_next_idea_are_read_ahead_one_at_a_time_once_the_model_is_loaded(page):
    assert page.locator(".chips button").all_text_contents() == [i["title"] for i in IDEAS["starters"]]
    _wait_ahead(4)
    reads = _chip_reads()
    assert _asks()[:3] == STARTERS and _asks()[3] in BALL.values()
    assert all(a["body"]["effort"] == page.input_value("#effort") for a in reads), "raSend's body shape"
    assert all(b["t0"] >= a["t1"] for a, b in itertools.pairwise(reads)), "one request at a time"
    time.sleep(1)
    page.evaluate("loadInfo()")                                   # a later poll
    time.sleep(2)
    assert len(_chip_reads()) == 4, "once per page load and model"


@pytest.mark.parametrize("page", [{"info": {"loaded": False}, "reply": STARTED}], indirect=True)
def test_no_idea_is_read_ahead_until_a_poll_says_the_model_is_loaded(page):
    time.sleep(1.5)
    page.evaluate("loadInfo()")
    time.sleep(0.5)
    assert _chip_reads() == [], "the model is not loaded yet"
    _Node.info = INFO | {"loaded": True}
    page.evaluate("loadInfo()")                                   # the next poll: loaded now
    _wait_ahead(4)


@pytest.mark.parametrize("page", [{"info": {"loaded": True}, "reply": STARTED}], indirect=True)
def test_typing_stops_the_ideas_read_ahead(page):
    _wait_ahead(1)
    page.type("#in", "Hello")
    n = len(_chip_reads())
    time.sleep(4)
    assert len(_chip_reads()) <= n + 1 < 4, "at most the request already on its way; the rest are not sent"


@pytest.mark.parametrize("page", [{"info": {"loaded": True}, "reply": STARTED}], indirect=True)
def test_a_starter_sends_its_whole_message(page):
    page.click(".chips button >> nth=1")
    _wait_got(1)
    assert _Node.got[0]["q"] == STARTERS[1]


@pytest.mark.parametrize("page", [{"info": {"loaded": True}, "reply": STARTED}], indirect=True)
def test_the_ball_turns_up_the_idea_that_was_read_ahead_and_reads_the_next(page):
    _wait_ahead(4)
    seen = []
    for n in range(len(BALL)):
        page.click("#ballsay button:last-child" if n else "#ball")     # "Shake again"
        page.wait_for_selector("#ball.up:not([disabled])")
        seen.append(page.text_content("#ballsay b"))
        assert BALL[seen[-1]] == _asks()[3 + n], "ready before the shake"
        _wait_ahead(5 + n)
    assert sorted(seen) == sorted(BALL), "every idea once before any comes round again"
    page.evaluate("AG.on = false")     # one idea asks for a script, which Tools would take to the agent instead of api/chat
    page.click("#ballsay .go")
    _wait_got(1)
    assert _Node.got[0]["q"] == BALL[seen[-1]]
    assert not page.is_visible("#ballsay") and page.is_visible("#ball"), "the ball stays in the message box"


def test_the_ball_sits_beside_the_mic_and_speaker_and_its_card_closes(page):
    mid = {i: (b := page.locator(i).bounding_box())["y"] + b["height"] / 2 for i in ("#micind", "#spk", "#ball")}
    assert max(mid.values()) - min(mid.values()) < 1.5 and page.locator("#ball").bounding_box()["width"] <= 34
    for close in (lambda: page.keyboard.press("Escape"), lambda: page.click("#greet"), lambda: page.click("#ball"),
                  lambda: page.type("#in", "Hi")):
        page.click("#ball")
        page.wait_for_selector("#ballsay.open")
        close()
        assert not page.is_visible("#ballsay") and "up" not in page.get_attribute("#ball", "class")


def _wav():
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(bytes(22050))
    return base64.b64encode(b.getvalue()).decode()


@pytest.mark.parametrize("speak", ["0", "1"])
def test_test_voice_plays_whether_or_not_replies_are_spoken(page, speak):
    page.evaluate("s=>{localStorage.setItem('brahma.speak',s)}", speak)
    page.reload()
    _Node.say, _Node.played = ({"wav_b64": _wav(), "engine": "stub"}, 200), []
    page.click("#cog")
    page.click("#vtest")
    page.wait_for_function("document.getElementById('vmsg').textContent.startsWith('Playing')")
    assert _Node.played[0] == "say" and {"speaking", "play"} & set(_Node.played), "the sound was started"


def test_a_failed_test_voice_says_why_in_settings(page):
    _Node.say = ({"error": "Voice isn't set up on this computer yet."}, 503)
    page.click("#cog")
    page.click("#vtest")
    page.wait_for_function("document.getElementById('vmsg').textContent.includes(\"isn't set up\")")
    assert page.is_visible("#vmsg") and page.is_enabled("#vtest")


@pytest.mark.parametrize("page", [{"no_video": "Live video is not here yet.", "pictures": False}], indirect=True)
def test_the_camera_button_attaches_a_picture_where_live_video_is_missing(page):
    page.click("#cam")
    page.wait_for_function("document.getElementById('shotv').videoWidth > 0")
    page.click("#shot .go")
    page.wait_for_selector("#atts .att img")
    assert not page.is_visible("#shot") and page.evaluate("camS === null"), "the camera is off again"
    page.wait_for_function("document.getElementById('note').textContent.includes('add picture reading in Settings')")
    _say(page, "what is this?")
    _wait_got(1)
    assert _Node.got[0]["files"] == ["camera.jpg"]
    page.click("#cog")
    assert "Live video is not here yet." in page.inner_text("#scam")
    page.click("#padd")
    page.wait_for_function("!document.getElementById('padd')")


def test_the_camera_button_stays_away_when_live_video_is_here(page):
    assert not page.is_visible("#cam")


@pytest.mark.parametrize("page", [{"add_camera": {"key": "camera", "label": "Add live camera (0.4 GB)"}}], indirect=True)
def test_settings_adds_the_live_camera_s_models(page):
    page.evaluate("window.brahmaEyes={setOn(){},setWatch(){},setIncludeFrame(){},paused:true};CAPS['perception.vision']=true")
    page.click("#cog")
    assert page.inner_text("#cadd") == "Add live camera (0.4 GB)"
    page.click("#cadd")
    page.wait_for_function("!document.getElementById('cadd')")
    assert _Node.adding["key"] == "camera" and page.is_visible("#scon")


def test_the_tray_shows_whether_other_devices_are_linked(page):
    page.wait_for_selector("#links.alone")
    assert "Just this device" in page.get_attribute("#links", "title")
    assert page.get_attribute("#links", "href") == "/settings#mb"
    _Node.linked = 2
    page.evaluate("linksPoll()")
    page.wait_for_selector("#links:not(.alone)")
    assert page.get_attribute("#links", "aria-label").startswith("3 devices linked")
    assert page.get_attribute("#links", "href") == "/network"
    _Node.linked = 0                                       # the others dropped off
    page.evaluate("linksPoll()")
    page.wait_for_selector("#links.alone")


def test_a_question_is_asked_in_the_page_not_with_confirm(page):
    """The Mac app's window shows no confirm() or prompt(): both answer "no" at once."""
    page.evaluate("void ask('Delete it?',{ok:'Delete'}).then(v=>window.got=v)")
    page.click("dialog.ask button:has-text('Delete')")
    page.wait_for_function("window.got===true")
    page.evaluate("void ask('Name?',{input:true}).then(v=>window.got=v)")
    page.keyboard.type("Ada")
    page.keyboard.press("Enter")
    page.wait_for_function("window.got==='Ada'")
    page.evaluate("void ask('Sure?').then(v=>window.got=v)")
    page.keyboard.press("Escape")
    page.wait_for_function("window.got===false")
    assert page.locator("dialog.ask").count() == 0


def test_no_page_uses_the_browsers_own_dialogs_or_opens_our_pages_in_a_new_window():
    for path in ("/chat", "/settings", "/connectors", "/network", "/marketplace", "/viz", "/explore", "/graph", "/operator", "/"):
        html = pages.render(path)
        assert not re.search(r"(?<![\w.])(confirm|prompt|alert)\((?!\))", html), path
        # The guide is the exception: it opens in the browser, beside the chat, which goes on.
        assert not re.search(r'href="/(?!help/#)[^"]*" target="_blank"', html), path


@pytest.mark.parametrize("page", [{"info": {"loaded": True}, "reply": {"status": "queued", "tokens": 40}}], indirect=True)
def test_an_idea_queued_behind_another_read_is_asked_for_until_it_starts(page):
    _wait_ahead(2)
    assert _asks()[:2] == STARTERS[:1] * 2, "the next idea would replace it"
    _Node.ahead_reply = STARTED
    _wait_ahead(4)
    assert _asks()[3] == STARTERS[1]


# -- the composer's + menu (chat_page.py): a changed setting shows as a chip beside the + -----------------

@pytest.mark.parametrize("page", [{"info": {"loaded": True, "layers": True}, "reply": STARTED}], indirect=True)
def test_plus_menu_chips_open_the_menu_and_turn_layers_off(page):
    page.click("#cplus")
    assert page.is_visible("#cmenu") and page.is_visible("#attach")
    page.click("#laypick")
    assert page.get_attribute("#laypick", "aria-checked") == "true" and page.is_visible("#cmenu")
    page.click("#c-effort")
    page.click('#csub [aria-checked="false"] >> nth=0')
    assert not page.is_visible("#cmenu")
    assert page.locator("#modes .mode").count() == 2
    page.click('#modes .mode[data-mode="effort"]')
    assert page.is_visible("#cmenu"), "the effort chip opens the + menu and it stays open"
    assert page.inner_text('#csub [aria-checked="true"]').startswith(page.inner_text("#effnow")), "at the effort levels"
    page.keyboard.press("Escape")
    page.click('#modes .mode[data-mode="layers"]')
    assert not page.is_checked("#layers") and page.locator("#modes .mode").count() == 1


def _connect(page):
    """The node has a Files connector, a Notion one, a Linear one whose sign-in ran out, and Brahma's own Time."""
    page.route("**/api/connectors/installed", lambda r: r.fulfill(json=[
        {"id": "notion", "name": "Notion", "title": "Notion"}, {"id": "linear", "name": "Linear", "title": "Linear", "sign_in": "needed"},
        {"id": "time", "name": "Time", "title": "Time", "system": True}]))
    page.reload()
    page.wait_for_function("AG.names.includes('notion')")


def test_plus_menu_lists_open_beside_it_on_hover_and_name_services_not_their_tools(page):
    asked = []
    page.on("request", lambda r: asked.append(r.url) if "/api/connectors/" in r.url else None)
    _connect(page)
    page.click("#cplus")
    page.hover("#c-connectors")
    page.wait_for_selector("#csub:visible >> text=Notion")
    menu, sub = page.locator("#cmenu").bounding_box(), page.locator("#csub").bounding_box()
    assert sub["x"] >= menu["x"] + menu["width"], "beside the menu, not over it"
    assert page.inner_text("#cwarn").endswith("1") and "Sign in again" in page.inner_text("#csub")
    assert "Time" not in page.inner_text("#csub"), "what Brahma brings itself is not a service to pick"
    assert all(u.endswith("/installed") for u in asked), "no connector is started, and no tool is asked for"


def test_picking_a_connector_sends_the_message_where_brahma_can_use_it(page):
    _connect(page)
    runs = []
    page.route("**/api/agent/run", lambda r: (runs.append(r.request.post_data_json), r.fulfill(status=400, json={"error": "stub"})))
    page.fill("#in", "what is due this week?")
    page.click("#cplus")
    page.click("#c-connectors")
    page.click("#csub >> text=Notion")
    assert page.input_value("#in") == "In Notion, what is due this week?" and not page.is_visible("#cmenu")
    with page.expect_response("**/api/agent/run"):
        page.press("#in", "Enter")
    assert runs[0]["messages"][-1]["content"] == "In Notion, what is due this week?" and _Node.got == []


def test_plus_menu_works_from_the_keyboard(page):
    page.focus("#cplus")
    page.keyboard.press("Enter")
    assert page.evaluate("document.activeElement.id") == "attach"
    page.focus("#c-effort")
    page.keyboard.press("ArrowRight")
    assert page.evaluate("document.activeElement.closest('#csub') !== null")
    page.keyboard.press("ArrowLeft")
    assert page.evaluate("document.activeElement.id") == "c-effort" and not page.is_visible("#csub")
    page.keyboard.press("Escape")
    assert page.evaluate("document.activeElement.id") == "cplus" and not page.is_visible("#cmenu")
    with page.expect_file_chooser():
        page.keyboard.press("Control+u")


def test_a_slash_in_an_empty_message_opens_the_plus_menu_and_goes_once_something_is_picked(page):
    page.evaluate("PLUG.cmds=['tidy-review']")
    page.focus("#in")
    page.keyboard.type("/")
    assert page.is_visible("#cmenu") and page.evaluate("document.activeElement.id") == "in"
    page.keyboard.type("ti")
    assert not page.is_visible("#cmenu") and "/tidy-review" in page.inner_text("#pmenu"), "more letters look for a command"
    page.fill("#in", "/")
    page.keyboard.press("ArrowDown")
    page.click("#c-skills")
    page.click("#csub >> text=/tidy-review")
    assert page.input_value("#in") == "/tidy-review "
    page.fill("#in", "/")
    page.click("#c-effort")
    page.click('#csub [aria-checked="true"]')
    assert page.input_value("#in") == ""


def test_on_a_phone_a_list_takes_the_menu_s_place_and_back_returns(page):
    page.set_viewport_size({"width": 390, "height": 844})
    page.click("#cplus")
    page.click("#c-effort")
    assert page.is_visible("#csub") and not page.is_visible("#cmenu")
    page.click("#csub .cback")
    assert page.is_visible("#cmenu") and not page.is_visible("#csub")


@pytest.mark.parametrize("size", [(1280, 800), (1280, 600), (1440, 1000), (390, 844), (390, 600)])
def test_the_whole_plus_menu_and_its_lists_are_on_the_screen(page, size):
    page.set_viewport_size({"width": size[0], "height": size[1]})
    page.click("#cplus")
    for box in ("#cmenu", "#csub"):
        if box == "#csub":
            page.click("#c-effort")
        b = page.locator(box).bounding_box()
        assert b["x"] >= 0 and b["y"] >= 0, (box, b)
        assert b["x"] + b["width"] <= size[0] and b["y"] + b["height"] <= size[1], (box, b)


def test_memory_in_the_plus_menu_is_the_settings_switch(page):
    on = [True]

    def knowledge(route):
        if route.request.method == "POST":
            on[0] = route.request.post_data_json["on"]
        route.fulfill(json={"on": on[0], "facts": 3})
    page.route("**/api/knowledge", knowledge)
    page.click("#cplus")
    page.click('#mempick[aria-checked="true"]')
    page.wait_for_selector('#mempick[aria-checked="false"]')
    assert on == [False]


def test_without_useful_layers_the_switch_is_hidden_and_layer_mode_is_never_sent(page):
    """api/info says layer mode can't change the answer here (no layers.json, knowledge off): no Layers
    row, and a switch left on in this browser from another node does not send layer mode."""
    page.evaluate("localStorage.setItem('brahma.layers','1')")
    page.reload()
    page.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
    page.click("#cplus")
    assert page.is_visible("#attach") and not page.is_visible("#laypick")
    page.keyboard.press("Escape")
    assert page.locator('#modes .mode[data-mode="layers"]').count() == 0
    _say(page, "hi")
    _wait_got(1)
    assert "mode" not in _Node.got[0]
