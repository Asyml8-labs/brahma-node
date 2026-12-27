# SPDX-License-Identifier: AGPL-3.0-only
"""Replies are spoken, an agent's too (docs/voice.md). One click on the orb or the microphone icon stops Brahma
talking: what plays, what waits, and the rest of the reply still being written. The next reply is spoken again,
and hands-free (Ambient) listening goes on. In Direct mode the button is held to talk. What is said in pieces is one message, however long the speaker thinks in between.

Runs the real page (pages.render) in headless Chrome against a stub node whose reply arrives a spoken
sentence at a time. The sound comes from the page or, where the browser may not play it, from the node."""
import base64
import io
import json
import os
import queue
import shutil
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest
from brahma import pages

CHROME = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

SENTENCES = 10
# every sound the page starts, and those still sounding
WATCH = """window.started = 0; window.sounding = new Set();
const P = AudioBufferSourceNode.prototype, start = P.start, stop = P.stop;
P.start = function(...a) {started++; sounding.add(this); this.addEventListener('ended', () => sounding.delete(this)); return start.apply(this, a)};
P.stop = function(...a) {sounding.delete(this); return stop.apply(this, a)};"""
NO_SOUND = "window.started = 0; window.sounding = new Set(); window.AudioContext = window.webkitAudioContext = undefined;"


def _wav(seconds=0.6):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(int(16000 * seconds)))
    return base64.b64encode(b.getvalue()).decode()


class _Node(BaseHTTPRequestHandler):
    page: ClassVar[str] = ""
    posted: ClassVar[list] = []        # the senses routes the page posted to, in order
    paused: ClassVar[bool] = False
    deaf: ClassVar[bool] = False
    events: ClassVar[queue.Queue] = queue.Queue()
    run: ClassVar[dict] = {}           # the last agent run the page asked for
    said: ClassVar[list] = []          # what it had said, piece by piece
    mute: ClassVar[bool] = False       # the voice does not work
    stopped: ClassVar[bool] = False    # the page stopped the run
    asked: ClassVar[list] = []         # the messages of each request for a reply
    think: ClassVar[float] = 0         # seconds before a reply begins
    began: ClassVar[float] = 0         # when the last run started
    listening: ClassVar[bool] = True   # what the host says of itself
    stopped_by: ClassVar[str | None] = None
    down: ClassVar[int] = 0            # how many more calls to listen fail: the host is starting
    beats: ClassVar[list] = []         # when each heartbeat came
    slow: ClassVar[float] = 0          # seconds before the next heartbeat is answered
    tail: ClassVar[list] = []          # what is written down after the button is let go

    def log_message(self, *a):
        pass

    def _send(self, body, kind="application/json", status=200):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _event(self, ev):
        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
        self.wfile.flush()

    def _status(self, **more):
        return {"listening": self.listening, "paused": self.paused and self.listening, "stopped": self.stopped_by,
                "source": "native", "engine": "stub", **more}

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

    def do_GET(self):
        if self.path.startswith("/chat"):
            self._send(self.page.encode(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/info"):
            self._send({"model": "Stub MoE", "nodes": 1, "board": 1})
        elif self.path == "/api/chats/c1":
            self._send({"id": "c1", "messages": [{"role": "user", "content": "Another chat"}]})
        elif self.path.startswith("/api/chats"):
            self._send({"chats": [], "groups": []})
        elif self.path.startswith("/api/senses/events"):
            self._stream()
            try:
                while (ev := self.events.get()) is not None:
                    self._event(ev)
            except OSError:
                pass
        elif self.path.startswith("/api/agent/events"):
            time.sleep(0.2)
            if time.time() < self.began + self.think and not self.stopped:
                return self._send({"events": [], "next": 0, "done": False})
            after = int(self.path.rsplit("=", 1)[-1])
            i, n = after // 3, after + 1                   # a tool step after each sentence, and the whole text at the end
            evs = [{"n": n, "type": "text", "delta": f"Sentence {i}. "}, {"n": n + 1, "type": "say", "text": f"Sentence {i}."},
                   {"n": n + 2, "type": "step", "id": f"s{i}", "title": "Read a file", "state": "done"}]
            if done := i >= SENTENCES or self.stopped:
                text = " ".join(f"Sentence {k}." for k in range(i))
                evs = [{"n": n, "type": "done", "text": text, "steps": i, "changed": [], "undo": False, "seconds": 1}]
            self._send({"events": evs, "next": after + len(evs), "done": done})
        else:
            self._send({"error": "not here"}, status=404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/agent/run":
            _Node.run = body
            _Node.stopped, _Node.began = False, time.time()
            self.asked.append(body["messages"])
            return self._send({"run": "r1"})
        if self.path == "/api/agent/stop":
            _Node.stopped = True
            return self._send({"ok": True})
        if self.path.startswith("/api/chats"):
            return self._send({"chat": {"id": "c1"}, "chats": [], "groups": []})
        if self.path.startswith("/api/senses/"):
            op = self.path.rsplit("/", 1)[-1]
            self.posted.append(op)
            if op == "say":
                self.said.append(body["text"])
                return self._send({"error": "no voice"}, status=500) if self.mute else self._send({"wav_b64": WAV})
            if op == "heartbeat":
                self.beats.append(time.time())
                wait, _Node.slow = self.slow, 0
                time.sleep(wait)
            if op == "listen":
                if self.down:
                    _Node.down -= 1
                    return self._send({"error": "unavailable", "message": "starting", "retry_after_s": 0.1}, status=503)
                _Node.listening, _Node.paused = body["on"], False
                _Node.stopped_by = None if body["on"] else "turned off"
            if op == "talk" and self.deaf:
                return self._send({"error": "unavailable"}, status=500)
            if op == "talk":
                was, _Node.paused = self.paused, not body["on"]
                _Node.rests += not body["on"] and not was
                self._send(self._status(finishing=not body["on"] and not was, rest=self.rests))
                if not body["on"] and not was:
                    for ev in self.tail:
                        self.events.put(ev)
                    _Node.tail = []
                    self.events.put({"event": "released", "rest": self.rests})
                return None
            if op in ("pause", "resume"):
                _Node.paused = op == "pause"
            if op in ("play", "stop_playback"):
                self.events.put({"event": "playback", "on": op == "play"})
            return self._send(self._status())
        if self.path != "/api/chat":
            return self._send({"error": "not here"}, status=404)
        self.asked.append(body["messages"])
        self._stream()
        time.sleep(self.think)
        try:
            for i in range(SENTENCES):
                self._event({"type": "token", "text": f"Sentence {i}. ", "ms": 5})
                self._event({"type": "speech", "seq": i, "wav_b64": WAV})
                time.sleep(0.2)
            self._event({"type": "done", "new_tokens": 3, "tok_s": 1, "ttft_ms": 1})
        except OSError:
            pass
        return None


WAV = _wav()


@pytest.fixture(params=["the page plays", "the node plays"])
def page(request):
    if not (CHROME and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    _Node.page, _Node.posted, _Node.paused, _Node.events = pages.render("/chat"), [], False, queue.Queue()
    _Node.run, _Node.said, _Node.mute, _Node.asked, _Node.think = {}, [], False, [], 0
    _Node.listening, _Node.stopped_by, _Node.down, _Node.beats, _Node.slow, _Node.tail, _Node.rests = True, None, 0, [], 0, [], 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Node)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-proxy-server"])
        pg = b.new_page()
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.add_init_script("localStorage.setItem('brahma.speak', '1'); localStorage.setItem('brahma.mode', 'ambient');" + (WATCH if request.param == "the page plays" else NO_SOUND))
        pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
        pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
        pg.evaluate("agSet(false)")
        yield pg
        _Node.events.put(None)
        b.close()
        assert errs == [], errs
    srv.shutdown()


def _sounds(pg):
    """How many sentences were started, by the page or the node."""
    return pg.evaluate("started") + _Node.posted.count("play")


def _ask(pg):
    n = _sounds(pg)
    pg.fill("#in", "Tell me a story")
    pg.press("#in", "Enter")
    t0 = time.time()
    while _sounds(pg) < n + 2:
        assert time.time() - t0 < 10, "the reply is not spoken"
        pg.wait_for_timeout(20)


def _finished(pg):
    pg.wait_for_function("n => document.querySelector('#send').title.startsWith('Send') && "
                         "[...document.querySelectorAll('.msg.asst .txt')].pop().textContent.includes(`Sentence ${n}`)",
                         arg=SENTENCES - 1, timeout=15000)


@pytest.mark.parametrize("tools", [False, True], ids=["chat", "agent"])
@pytest.mark.parametrize("button", ["#orb2", "#micind"])
@pytest.mark.parametrize("hands_free", [False, True], ids=["read aloud", "hands-free"])
def test_one_click_stops_the_talking(page, hands_free, button, tools):
    page.evaluate("on => agSet(on)", tools)
    if hands_free:
        page.click("#micind")
        page.wait_for_function("document.body.dataset.v === 'listening'")
    _ask(page)
    assert page.is_visible("#orb2") and page.get_attribute("#orb2", "aria-label") == "Stop talking"
    assert page.get_attribute("#micind", "title") == "Brahma is talking. Click to stop"
    if page.evaluate("!!window.AudioContext"):
        assert page.evaluate("started") >= 2 and "play" not in _Node.posted, "the page itself plays"
    page.click(button)
    assert page.evaluate("sounding.size") == 0, "it stops at once"
    page.wait_for_timeout(50)
    n = _sounds(page)
    assert "stop_playback" in _Node.posted, "the node drops what it plays and what waits"
    _finished(page)
    assert _sounds(page) == n, "the rest of the reply is written, not spoken"
    assert page.evaluate("document.body.dataset.v") == ("listening" if hands_free else "off")
    assert "pause" not in _Node.posted and _Node.posted.count("listen") == hands_free, "the microphone is as it was"
    assert "Click to stop" not in page.get_attribute("#micind", "title")
    _ask(page)                                             # the next reply is spoken
    page.click(button)


@pytest.mark.parametrize("button", ["#orb2", "#micind"])
def test_a_click_pauses_listening_when_nothing_is_said(page, button):
    page.click("#micind")
    page.wait_for_function("document.body.dataset.v === 'listening'")
    assert page.get_attribute("#orb2", "aria-label") == "Pause or resume listening"
    page.click(button)
    page.wait_for_function("document.body.dataset.v === 'paused'")
    assert "stop_playback" not in _Node.posted


def test_the_orb_goes_when_the_reply_has_been_read(page):
    _ask(page)
    _finished(page)
    page.wait_for_function("document.body.dataset.v === 'off'", timeout=15000)
    assert "stop_playback" not in _Node.posted and not page.is_visible("#orb2")


def test_an_agents_reply_is_read_aloud_in_order(page):
    page.evaluate("agSet(true)")
    _ask(page)
    assert _Node.run["speak"] is True
    _finished(page)
    page.wait_for_function("document.body.dataset.v === 'off'", timeout=15000)
    assert _Node.said == [f"Sentence {i}." for i in range(SENTENCES)] and _sounds(page) == SENTENCES
    assert "stop_playback" not in _Node.posted


def test_an_agent_is_not_asked_to_speak_while_the_speaker_is_off(page):
    page.evaluate("agSet(true)")
    page.click("#spk")
    page.fill("#in", "Tell me a story")
    page.press("#in", "Enter")
    _finished(page)
    assert _Node.run["speak"] is False and _Node.said == [] and _sounds(page) == 0


def test_an_agents_reply_that_cannot_be_spoken_says_so(page):
    page.evaluate("agSet(true)")
    _Node.mute = True
    page.fill("#in", "Tell me a story")
    page.press("#in", "Enter")
    _finished(page)
    assert "Not spoken: no voice" in page.locator(".msg.asst .meta").last.inner_text()
    assert _Node.said == ["Sentence 0."] and page.evaluate("document.body.dataset.v") == "off"


def test_stop_silences_an_agent(page):
    page.evaluate("agSet(true)")
    _ask(page)
    page.click("#send")
    assert page.evaluate("sounding.size") == 0
    page.wait_for_function("document.querySelector('#send').title.startsWith('Send')", timeout=15000)
    n = _sounds(page)
    page.wait_for_timeout(700)
    assert _sounds(page) == n and page.evaluate("document.body.dataset.v") == "off"


@pytest.mark.parametrize("mute", [False, True], ids=["after speech", "after a silent reply"])
def test_the_chat_speaks_once_tools_are_off_again(page, mute):
    page.evaluate("agSet(true)")
    _Node.mute = mute
    page.fill("#in", "Tell me a story")
    page.press("#in", "Enter")
    _finished(page)
    page.click("#agsw")
    _ask(page)                                             # and the speaker button was not touched
    page.click("#orb2")


def _listen(pg, tools):
    pg.evaluate("on => agSet(on)", tools)
    pg.click("#micind")
    pg.wait_for_function("document.body.dataset.v === 'listening'")
    pg.wait_for_function("V.es && V.es.readyState === 1")


def _say(pg, text, then=0.0):
    """One utterance as the node reports it, and `then` seconds of silence."""
    for i in range(1, 3):
        _Node.events.put({"event": "partial", "text": text[:len(text) * i // 2], "speaker": "me"})
        pg.wait_for_timeout(100)
    _Node.events.put({"event": "utterance", "text": text, "speaker": "me", "kind": "prompt", "prompt": text,
                      "owner": pg.evaluate("PAGE")})
    pg.wait_for_timeout(int(then * 1000))


def _until(pg, what, ok, seconds=10.0):
    t0 = time.time()
    while not ok():
        assert time.time() - t0 < seconds, what
        pg.wait_for_timeout(20)


def _bubbles(pg):
    return pg.locator(".msg.user .b").all_inner_texts()


both = pytest.mark.parametrize("tools", [False, True], ids=["chat", "agent"])


@both
def test_a_request_said_with_pauses_is_one_message(page, tools):
    _listen(page, tools)
    _say(page, "Tell me the", 1)
    _say(page, "um", 1)
    _say(page, "easiest way I can take uh Charlie to", 1)
    assert _Node.asked == [] and "Tell me the easiest way" in page.inner_text("#partial2"), "it waits, and shows what it has"
    _say(page, "the park and back.")
    _until(page, "it is sent", lambda: _Node.asked)
    _finished(page)
    whole = "Tell me the easiest way I can take uh Charlie to the park and back."
    assert _Node.asked == [[{"role": "user", "content": whole}]]
    assert _bubbles(page) == [whole] and page.locator(".msg.asst").count() == 1


@both
def test_going_on_before_the_reply_begins_joins_the_message(page, tools):
    _listen(page, tools)
    _Node.think = 30
    _say(page, "Find me a way to the park.")
    _until(page, "a whole sentence is sent soon", lambda: len(_Node.asked) == 1, 3)
    page.wait_for_timeout(300)
    _Node.think = 0
    _say(page, "And I want to take the subway.")
    _until(page, "it is sent again", lambda: len(_Node.asked) == 2)
    _finished(page)
    whole = "Find me a way to the park. And I want to take the subway."
    assert _Node.asked[1] == [{"role": "user", "content": whole}]
    assert _bubbles(page) == [whole] and page.locator(".msg.asst").count() == 1
    assert page.evaluate("history.map(m => m.role).join()") == "user,assistant"


@both
def test_speech_interrupts_a_reply_that_has_begun(page, tools):
    _listen(page, tools)
    _say(page, "Tell me a story.")
    _until(page, "it is spoken", lambda: _sounds(page) >= 2)
    _say(page, "What about the dog?")
    assert page.evaluate("sounding.size") == 0
    _until(page, "the new message is sent", lambda: len(_Node.asked) == 2)
    assert _bubbles(page) == ["Tell me a story.", "What about the dog?"]
    assert [m["role"] for m in _Node.asked[1]] == ["user", "assistant", "user"]
    assert _Node.asked[1][1]["content"].startswith("Sentence 0."), "what it had written is kept"
    _finished(page)


@both
def test_a_stopped_reply_does_not_hide_what_was_asked(page, tools):
    page.evaluate("on => agSet(on)", tools)
    _Node.think = 30
    page.fill("#in", "The dog is called Charlie")
    page.press("#in", "Enter")
    _until(page, "it is sent", lambda: _Node.asked)
    page.wait_for_timeout(300)
    page.click("#send")
    page.wait_for_function("document.querySelector('#send').title.startsWith('Send')")
    _Node.think = 0
    page.fill("#in", "What is the dog called?")
    page.press("#in", "Enter")
    _finished(page)
    assert _Node.asked[1] == [{"role": "user", "content": "The dog is called Charlie\n\nWhat is the dog called?"}]


@both
def test_never_mind_puts_the_words_in_the_message_box(page, tools):
    _listen(page, tools)
    _Node.think = 30
    _say(page, "Book me a table.")
    _until(page, "it is sent", lambda: _Node.asked)
    page.wait_for_timeout(300)
    _say(page, "Never mind.", 3)
    assert page.input_value("#in") == "Book me a table." and len(_Node.asked) == 1 and _bubbles(page) == []


@both
def test_another_chat_does_not_get_the_words(page, tools):
    _listen(page, tools)
    _say(page, "Tell me the")
    _until(page, "it waits", lambda: page.evaluate("V.said") == "Tell me the")
    page.evaluate("pOpen('c1')")
    page.wait_for_function("document.querySelector('#in').value === 'Tell me the'")
    page.wait_for_timeout(2500)
    assert _Node.asked == [] and _bubbles(page) == ["Another chat"]


@both
def test_going_on_right_after_the_reply_begins_joins_too(page, tools):
    page.click("#spk")                                     # not spoken: spoken words would be Brahma's turn
    _listen(page, tools)
    _say(page, "Find me a way.")
    _until(page, "the reply begins", lambda: "Sentence 0" in page.inner_text("#thread"))
    _say(page, "To the park.")
    _until(page, "it is sent again", lambda: len(_Node.asked) == 2)
    if tools:                                              # it has used a tool: what it did is kept, not done twice
        assert [m["role"] for m in _Node.asked[1]] == ["user", "assistant", "user"]
    else:
        assert _Node.asked[1] == [{"role": "user", "content": "Find me a way. To the park."}]
    _finished(page)


ALONE = "no chat page open"


def _host_stops(why=ALONE):
    _Node.listening, _Node.paused, _Node.stopped_by = False, False, why
    _Node.events.put(_Node._status(_Node, event="status", reason=why))


def _host_restarts(pg):
    """The stream of events ends. A new host, which knows of no page, answers when the browser connects again."""
    _Node.listening, _Node.paused, _Node.stopped_by = False, False, None
    _Node.events.put(None)
    pg.wait_for_function("V.es.readyState === 0")
    _Node.events.put(_Node._status(_Node, event="status"))


def _seen(pg, on):
    pg.evaluate("on => {Object.defineProperty(document, 'hidden', {value: !on, configurable: true});"
                "document.dispatchEvent(new Event('visibilitychange'))}", on)


def _hands_free(pg):
    pg.evaluate("V.speak = false")
    pg.click("#micind")
    _listens(pg)


def _listens(pg):
    pg.wait_for_function("V.live && !V.paused && !V.lost && !V.err && document.querySelector('#micind').classList.contains('live')", timeout=15000)
    assert _Node.listening and not _Node.paused


def test_a_long_hands_free_session_needs_one_click(page):
    """The host loses the page in every way it can, again and again. What is said after each is still heard."""
    _hands_free(page)

    def slept():
        _host_stops()

    def hidden():
        _seen(page, False)
        page.wait_for_function("V.paused")
        n = _Node.posted.count("listen")
        _host_stops()
        page.wait_for_function("V.lost")
        page.wait_for_timeout(200)
        assert _Node.posted.count("listen") == n and not _Node.listening, "the microphone stays off out of sight"
        _seen(page, True)

    def unanswered():
        _Node.down = 2
        _host_stops()

    for i, lose in enumerate([slept, hidden, unanswered, lambda: _host_restarts(page)] * 3):
        n = _Node.posted.count("listen")
        lose()
        _until(page, "it asks the host to listen again", lambda n=n: _Node.posted.count("listen") > n)
        _listens(page)
        asked = len(_Node.asked)
        _Node.events.put({"event": "utterance", "kind": "prompt", "prompt": f"Question {i}?", "text": f"Question {i}?",
                          "speaker": "me", "owner": page.evaluate("PAGE")})
        t0 = time.time()
        while len(_Node.asked) == asked:
            assert time.time() - t0 < 10, f"question {i} is not heard"
            page.wait_for_timeout(20)
        assert _Node.asked[-1][-1]["content"] == f"Question {i}?"
        _finished(page)


def test_listening_that_was_paused_or_turned_off_stays_so(page):
    _hands_free(page)
    page.click("#micind")
    page.wait_for_function("document.body.dataset.v === 'paused'")
    _host_stops()
    page.wait_for_function("V.lost")
    _seen(page, False)
    _seen(page, True)
    page.wait_for_timeout(300)
    assert _Node.posted.count("listen") == 1 and page.evaluate("document.body.dataset.v") == "paused"
    page.click("#micind")                                  # one click goes on
    _listens(page)
    _host_stops("turned off")
    page.wait_for_function("!V.want")
    page.wait_for_timeout(300)
    assert _Node.posted.count("listen") == 2 and page.evaluate("document.body.dataset.v") == "off"


def test_a_pause_while_the_microphone_comes_back_counts(page):
    _hands_free(page)
    _Node.down = 3
    _host_stops()
    page.wait_for_function("V.lost")
    page.click("#micind")
    page.wait_for_timeout(800)
    assert page.evaluate("V.paused") and (_Node.paused or not _Node.listening)


def test_a_slow_heartbeat_does_not_lose_the_page(page):
    """The host waits 10 s for a page (host.rs HEARTBEAT_S)."""
    _hands_free(page)
    _Node.slow = 8
    t0 = time.time()
    while len(_Node.beats) < 2:
        assert time.time() - t0 < 10, "no second heartbeat in time"
        page.wait_for_timeout(50)
    page.wait_for_function("V.hbFails === 0")
    assert _Node.beats[1] - t0 < 9


def _hears(pg, text):
    _Node.events.put({"event": "partial", "text": text, "speaker": "me"})
    pg.wait_for_function("t => V.part === t", arg=text)


@pytest.mark.parametrize("how", ["lost", "hidden"])
def test_words_heard_when_listening_stops_are_sent(page, how):
    _hands_free(page)
    _hears(page, "Entanglement does not allow")
    if how == "lost":
        _host_stops()
    else:
        _seen(page, False)
        page.wait_for_function("V.paused")
        _host_stops()
        page.wait_for_function("V.lost")
        _seen(page, True)
    _listens(page)
    t0 = time.time()
    while not _Node.asked:
        assert time.time() - t0 < 10, "the words are not sent"
        page.wait_for_timeout(20)
    assert [m["content"] for m in _Node.asked[0]] == ["Entanglement does not allow"]
    assert page.inner_text("#partial2") == ""


@pytest.mark.parametrize("how", ["a click", "an error", "asleep"])
def test_words_heard_go_to_the_message_box_when_they_may_be_unfinished(page, how):
    _hands_free(page)
    _hears(page, "Entanglement does not allow")
    if how == "a click":
        page.click("#micind")
    elif how == "an error":
        _host_stops("native listener stopped: exited")
    else:
        page.evaluate("V.partAt -= 60000")
        _host_stops()
    page.wait_for_function("document.querySelector('#in').value === 'Entanglement does not allow'")
    page.wait_for_timeout(2500)
    assert _Node.asked == [] and page.inner_text("#partial2") == ""


@pytest.mark.parametrize("ev", [{"event": "duck", "on": True}, {"event": "status", "listening": True, "paused": True,
                                                                  "reason": "voice", "source": "native"}], ids=["its own voice", "stop listening"])
def test_what_was_not_meant_for_brahma_is_not_kept(page, ev):
    _hands_free(page)
    _hears(page, "Brahma, stop listening")
    _Node.events.put(ev)
    page.wait_for_function("!V.part")
    page.wait_for_timeout(200)
    assert page.input_value("#in") == "" and page.evaluate("V.said") == "" and page.inner_text("#partial2") == ""


# -- Direct mode: push to talk --

@pytest.fixture
def direct(page):
    page.evaluate("setMode('direct')")
    return page


def _press(pg, button="#orb2"):
    pg.hover(button)
    pg.mouse.down()
    _listens(pg)


def _heard(pg, text):
    return {"event": "utterance", "text": text, "speaker": "me", "kind": "prompt", "prompt": text, "owner": pg.evaluate("PAGE")}


@both
def test_hold_to_talk_and_let_go_to_send(direct, tools):
    page = direct
    page.evaluate("on => agSet(on)", tools)
    assert "Hold the mic to talk" in page.inner_text("#vst2")
    _press(page)
    assert "Let go to send" in page.inner_text("#vst2")
    _say(page, "Tell me a story.", 2.5)
    assert _Node.asked == [], "nothing is sent while it is held, however long the pause"
    _hears(page, "About a")
    _Node.tail = [_heard(page, "About a dog.")]             # its end is written down after the button is let go
    page.mouse.up()
    _until(page, "it is sent", lambda: _Node.asked, 3)
    assert _Node.paused and "live" not in page.get_attribute("#micind", "class"), "the microphone is off"
    assert _Node.asked == [[{"role": "user", "content": "Tell me a story. About a dog."}]]
    _finished(page)
    page.wait_for_timeout(300)
    assert len(_Node.asked) == 1 and _Node.posted.count("listen") == 1


@both
def test_one_press_interrupts_brahma_and_talks(direct, tools):
    page = direct
    page.evaluate("on => agSet(on)", tools)
    _ask(page)
    page.hover("#orb2")
    page.mouse.down()
    page.wait_for_timeout(100)
    assert page.evaluate("sounding.size") == 0 and "stop_playback" in _Node.posted, "it stops at once"
    _listens(page)
    n = _sounds(page)
    _say(page, "What about the dog?")
    page.mouse.up()
    _until(page, "it is sent", lambda: len(_Node.asked) == 2, 5)
    assert _bubbles(page) == ["Tell me a story", "What about the dog?"]
    _until(page, "the new reply is spoken", lambda: _sounds(page) > n)
    _press(page)
    page.mouse.up()
    page.wait_for_timeout(500)
    assert len(_Node.asked) == 2 and page.evaluate("sounding.size") == 0, "a tap only stops it"


@both
@pytest.mark.parametrize("by", ["mouse", "keyboard"])
def test_the_end_of_the_reply_does_not_let_go_of_the_button(direct, tools, by):
    page = direct
    page.evaluate("on => agSet(on)", tools)
    _ask(page)
    page.hover("#orb2")
    page.focus("#orb2")
    page.mouse.down() if by == "mouse" else page.keyboard.down("Space")
    _listens(page)
    _finished(page)                                         # the reply ends, and would put the cursor in the message box
    page.wait_for_timeout(600)
    assert page.evaluate("V.held") and not _Node.paused and "live" in page.get_attribute("#micind", "class")
    _say(page, "What about the dog?")
    page.mouse.up() if by == "mouse" else page.keyboard.up("Space")
    _until(page, "it is sent", lambda: len(_Node.asked) == 2, 3)
    assert _bubbles(page) == ["Tell me a story", "What about the dog?"]


def test_letting_go_turns_the_microphone_off_even_if_an_upload_hangs(direct):
    page = direct
    _press(page)
    page.evaluate("""() => { window.off = 0; V.sending.add(new Promise(() => {}));
        V.mic = {node: {port: {}, disconnect(){}}, src: {disconnect(){}}, stream: {getTracks: () => [{stop: () => { window.off++ }}]}} }""")
    page.mouse.up()
    page.wait_for_function("window.off === 1 && V.mic === null", timeout=1000)


def test_listening_ends_if_the_host_does_not_hear_of_the_release(direct):
    page = direct
    _press(page)
    _say(page, "Hello.")
    _Node.deaf = True
    try:
        page.mouse.up()
        _until(page, "it is sent", lambda: _Node.asked, 3)
        _until(page, "listening is off", lambda: not _Node.listening)
        assert not page.evaluate("V.want || V.live || !!V.hb")
        _finished(page)
    finally:
        _Node.deaf = False
    _press(page)                                            # and the next press works
    page.mouse.up()


def test_a_microphone_that_starts_after_the_button_was_let_go_goes_off(direct):
    off = direct.evaluate("""async () => {
        let off = 0; const node = {connect(){}, disconnect(){}, port: {}, gain: {}};
        navigator.mediaDevices.getUserMedia = async () => ({getTracks: () => [{stop: () => { off++ }}]});
        window.AudioWorkletNode = function () { return node };
        V.ctx = {sampleRate: 48000, state: 'running', resume(){}, audioWorklet: {addModule: async () => {}},
                 createMediaStreamSource: () => node, createGain: () => node};
        V.want = true; V.paused = false; V.held = true;
        const started = vMicStart(); V.held = false; await started;
        return off === 1 && V.mic === null }""")
    assert off


def test_the_end_of_an_earlier_press_does_not_send_this_one(direct):
    page = direct
    page.evaluate("vEvents()")
    page.wait_for_function("V.es.readyState === 1")
    page.evaluate("V.held = false; V.said = 'Half a'; V.rest = 0; V.ending = setTimeout(() => {}, 60000)")
    n = len(_Node.asked)
    _Node.events.put({"event": "released", "rest": 41})
    page.wait_for_function("V.rested === 41")
    assert page.evaluate("!!V.ending && V.said === 'Half a'") and len(_Node.asked) == n


def test_the_mic_next_to_send_is_a_switch_in_direct_mode(direct):
    page = direct
    pressed = lambda: page.get_attribute("#micind", "aria-pressed")                   # noqa: E731
    assert pressed() == "true" and page.is_visible("#orb2") and not page.is_visible("#micind .slash")
    page.hover("#micind")
    page.mouse.down()
    page.wait_for_timeout(300)
    assert "listen" not in _Node.posted, "holding it does not listen"
    page.mouse.up()
    assert pressed() == "false" and not page.is_visible("#orb2") and page.is_visible("#micind .slash")
    page.reload()
    page.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
    page.evaluate("setMode('direct')")
    assert pressed() == "false" and not page.is_visible("#orb2"), "it is remembered"
    page.click("#micind")
    assert pressed() == "true" and page.is_visible("#orb2") and "listen" not in _Node.posted
    _press(page)
    _say(page, "Hello.")
    page.mouse.up()
    _until(page, "it is sent", lambda: _Node.asked, 3)
    _finished(page)
    page.click("#micind")
    _until(page, "listening ends with it", lambda: not _Node.listening)


def test_a_tap_says_how_to_talk(direct):
    page = direct
    page.click("#orb2")
    page.wait_for_function("document.querySelector('#vst2').textContent.includes('Hold the mic while you talk')")
    page.wait_for_function("V.want && V.paused && !V.starting")
    _until(page, "the microphone is off again", lambda: _Node.paused)
    assert _Node.asked == [] and "live" not in page.get_attribute("#micind", "class")


def test_push_to_talk_by_keyboard_and_screen_reader(direct):
    page = direct
    for q, start, end in [("One?", lambda: page.keyboard.down("Space"), lambda: page.keyboard.up("Space")),
                          ("Two?", lambda: page.evaluate("$('#orb2').click()"), lambda: page.evaluate("$('#orb2').click()"))]:
        page.focus("#orb2")
        start()
        _listens(page)
        _say(page, q)
        n = len(_Node.asked)
        end()
        _until(page, "it is sent", lambda n=n: len(_Node.asked) > n, 3)
        assert _Node.asked[-1][-1]["content"] == q
        _finished(page)


def test_the_button_works_again_after_the_host_lost_the_page(direct):
    page = direct
    for lose in (_host_stops, lambda: _host_restarts(page)) * 2:
        _press(page)
        _say(page, "Hello.")
        n = len(_Node.asked)
        page.mouse.up()
        _until(page, "it is sent", lambda n=n: len(_Node.asked) > n, 3)
        _finished(page)
        lose()
        page.wait_for_function("V.lost")
        _seen(page, False)
        _seen(page, True)
        page.wait_for_timeout(200)
        assert not _Node.listening, "the microphone stays off until it is pressed"


def test_switching_modes_turns_the_microphone_off(page):
    _hands_free(page)
    page.evaluate("setMode('direct')")
    _until(page, "it is off", lambda: not _Node.listening)
    assert page.evaluate("!V.want")


def test_a_second_press_right_after_the_first_goes_on(direct):
    page = direct
    _press(page)
    _say(page, "Tell me")
    page.mouse.up()
    page.wait_for_timeout(60)
    page.mouse.down()
    page.wait_for_timeout(400)
    _listens(page)
    _say(page, "a story.")
    page.mouse.up()
    _until(page, "it is sent", lambda: _Node.asked, 3)
    page.wait_for_timeout(300)
    assert _Node.asked == [[{"role": "user", "content": "Tell me a story."}]] and _Node.paused
