# SPDX-License-Identifier: AGPL-3.0-only
"""Tools and agents in the chat page and in Settings: the switch, a run's steps, its questions, Stop, Undo,
following a run again, and what is kept with the chat.

Runs the real pages (pages.render) in headless Chrome against a stub node that plays the Rust part
(/api/agent/*, native/dataplane/src/agents/web.rs): each test scripts the events of a run and reads what the page posted."""
import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest

from brahma import pages

CHROME = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sync_playwright = None

AGENTS = [{"id": "brahma", "name": "Brahma", "installed": True, "ready": True, "version": "1.0"},
          {"id": "hermes", "name": "Hermes", "installed": True, "ready": False, "why": "Needs a model with a longer memory"},
          {"id": "opencode", "name": "OpenCode", "installed": True, "ready": True, "version": "0.9"}]
NOTE_KINDS = {"model", "privacy", "cut", "fallback", "attachments", "speed", "steps"}    # chats.rs


class Node:
    """The stub node's state: saved chats, runs and every request it got."""

    def __init__(self):
        self.lock = threading.Condition()
        self.chats, self.runs, self.log = {}, {}, []
        self.agents, self.grants = [dict(a) for a in AGENTS], []
        self.computer = {"here": False, "on": False, "missing": []}
        self.on_computer = []                              # what is missing once it is turned on
        self.fail = {}                                     # an agent op: how many times it fails with a 500
        self.connectors = []                               # what is installed
        self.on_stop = True                                # a stopped run says that it is done

    def posts(self, path):
        with self.lock:
            return [b for m, p, b in self.log if m == "POST" and p == path]

    def paths(self):
        with self.lock:
            return [p for _, p, _ in self.log]

    def emit(self, type_, run="r1", **kw):
        with self.lock:
            evs = self.runs[run]["events"]
            evs.append({"n": len(evs) + 1, "t": time.time(), "type": type_, **kw})
            self.runs[run]["done"] = type_ == "done"
            self.lock.notify_all()

    def wait(self, what, timeout=10):
        t0 = time.time()
        while not what():
            assert time.time() - t0 < timeout, self.log[-8:]
            time.sleep(0.03)

    def run(self, n=1):
        self.wait(lambda: len(self.runs) >= n)


def _clean(m):
    """What the store keeps of a message (chats.rs messages())."""
    o = {"role": m["role"], "content": m["content"]}
    notes = [n for n in m.get("notes") or [] if n["kind"] in NOTE_KINDS and len(n["title"]) <= 60 and len(n["text"]) <= 400][:6]
    return o | ({"notes": notes} if notes else {}) | ({"run": m["run"]} if m.get("run") else {})


class _Handler(BaseHTTPRequestHandler):
    node: Node = None
    pages: dict = None

    def log_message(self, *a):
        pass

    def _json(self, obj, status=200):
        b = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _failing(self, op):
        with self.node.lock:
            if self.node.fail.get(op, 0) > 0:
                self.node.fail[op] -= 1
                return True
        return False

    def _listing(self, **kw):
        return {"groups": [], "chats": [{"id": i, "title": c["title"], "group": None, "updated": 0, "n": len(c["messages"])}
                                        for i, c in self.node.chats.items()], **kw}

    def do_GET(self):
        u, nd = urlparse(self.path), self.node
        with nd.lock:
            nd.log.append(("GET", u.path, parse_qs(u.query)))
        if u.path in self.pages:
            b = self.pages[u.path].encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif u.path == "/api/info":
            self._json({"model": "Stub MoE", "nodes": 1, "loaded": False})
        elif u.path == "/api/chats":
            self._json(self._listing())
        elif u.path.startswith("/api/chats/"):
            i = u.path.rsplit("/", 1)[-1]
            self._json({"id": i, **nd.chats[i]}) if i in nd.chats else self._json({"error": "unknown id"}, 404)
        elif u.path == "/api/agent/agents":
            self._json({"agents": nd.agents})
        elif u.path == "/api/connectors/installed":
            self._json(nd.connectors)
        elif u.path == "/api/agent/computer":
            self._json(nd.computer)
        elif u.path == "/api/agent/permissions":
            self._json({"grants": nd.grants})
        elif u.path == "/api/agent/events":
            q = parse_qs(u.query)
            if self._failing("events"):
                return self._json({"error": "busy"}, 503)
            run, after = nd.runs.get(q["run"][0]), int(q["after"][0])
            if run is None:
                return self._json({"error": "no such run"}, 404)
            with nd.lock:
                nd.lock.wait_for(lambda: len(run["events"]) > after or run["done"], timeout=5)
                evs = run["events"][after:]
                return self._json({"events": evs, "next": after + len(evs), "done": run["done"]})
        else:
            self._json({"error": "not here"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        nd, path = self.node, self.path
        with nd.lock:
            nd.log.append(("POST", path, body))
        if path == "/api/chats":
            if body["op"] == "new":
                i = f"{len(nd.chats) + 1:016x}"
                nd.chats[i] = {"title": body["title"], "messages": []}
                return self._json(self._listing(chat={"id": i}))
            if body["op"] == "save":
                nd.chats[body["id"]]["messages"] = [_clean(m) for m in body["messages"]]
                return self._json(self._listing(chat={"id": body["id"], "updated": 0}))
            elif body["op"] == "delete":
                nd.chats.pop(body["id"])
            return self._json(self._listing())
        if path == "/api/chat":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for ev in ({"type": "token", "text": "**plain** reply", "ms": 1}, {"type": "done", "new_tokens": 2, "tok_s": 1, "ttft_ms": 1, "stop": "eos"}):
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            return None
        if path == "/api/attach/preview":
            return self._json({"kind": "text", "warnings": [], "text": "", "meta": {}})
        op = path.removeprefix("/api/agent/")
        if op == path:
            return self._json({"error": "not here"}, 404)
        if self._failing(op):
            return self._json({"error": f"{op} <b>broke</b>"}, 500)
        if op == "run":
            run = f"r{len(nd.runs) + 1}"
            nd.runs[run] = {"events": [], "done": False}
            return self._json({"run": run})
        if op == "computer":
            if "on" in body:
                nd.computer.update(on=body["on"], missing=nd.on_computer if body["on"] else [])
            return self._json(nd.computer)
        if op == "answer":
            nd.emit("answered", body["run"], ask=body["ask"], choice=body["choice"])
        elif op == "stop" and nd.on_stop:
            nd.emit("done", body["run"], text="", steps=0, changed=[], undo=False, seconds=1)
        elif op == "permissions":
            nd.grants = [g for g in nd.grants if (g["kind"], g["target"]) != (body["kind"], body["target"])]
        return self._json({"ok": True})


@pytest.fixture
def web():
    """(node, open): open(path) gives a page on the stub node; all pages share one browser profile."""
    if not (CHROME and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    node = Node()
    handler = type("H", (_Handler,), {"node": node, "pages": {p: pages.render(p) for p in ("/chat", "/settings")}})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-proxy-server"])
        ctx, errs = b.new_context(), []

        def go(path="/chat", tools=True):
            pg = ctx.new_page()
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.on("dialog", lambda d: errs.append("dialog: " + d.message))
            if tools is False:                                 # turned off before; None: a new browser
                pg.add_init_script("localStorage['brahma.tools'] ??= '0'")
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}{path}")
            if path == "/chat":
                pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
                if tools:
                    pg.evaluate("(AG.on && !AG.auto) || agSet(true)")      # on for every message
            return pg
        yield node, go
        assert errs == [], errs
        b.close()
    srv.shutdown()


def say(pg, text):
    pg.fill("#in", text)
    pg.press("#in", "Enter")


def idle(pg):
    pg.wait_for_function("!checking && document.querySelector('#send').title.startsWith('Send') && !document.querySelector('.cursor,.think')",
                         timeout=15000)


def ask(node, id_="a1", kind="run_commands", **kw):
    node.emit("ask", ask=id_, kind=kind, title=kw.get("title", "Run the tests"), target=kw.get("target", "npm test"),
              detail=kw.get("detail", "In the sandbox"), choices=kw.get("choices", ["once", "always", "no"]),
              **({"site": kw["site"]} if "site" in kw else {}))


def test_tools_off_uses_the_ordinary_chat_and_asks_the_agent_routes_nothing(web):
    node, go = web
    pg = go(tools=False)
    assert pg.get_attribute("#agsw", "aria-checked") == "false" and pg.is_hidden("#agrow")
    say(pg, "hello")
    idle(pg)
    assert pg.inner_html(".asst .txt") == "<p><b>plain</b> reply</p>"
    pg.reload()
    pg.click(".pc .ct")
    pg.wait_for_selector(".asst .txt")
    assert len(node.posts("/api/chat")) == 1
    assert [p for p in node.paths() if p.startswith("/api/agent")] == []


def test_tools_are_on_from_the_start_for_the_messages_that_need_them(web):
    node, go = web
    pg = go(tools=None)
    assert pg.get_attribute("#agsw", "aria-checked") == "true" and pg.input_value("#agdir") == "~/Documents"
    say(pg, "why is the sky blue?")
    idle(pg)
    assert len(node.posts("/api/chat")) == 1 and node.posts("/api/agent/run") == []
    say(pg, "what files are in my Documents?")
    node.run()
    assert node.posts("/api/agent/run")[0]["folder"] == "~/Documents"
    node.emit("step", id="s1", title="List Documents", tool="list_files", kind="read_files", state="done")
    node.emit("done", text="Two.", steps=1, changed=[], undo=False, seconds=1)
    idle(pg)
    say(pg, "and which is newer?")                             # goes on from an answer that used tools
    node.run(2)
    node.emit("done", "r2", text="The lease.", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)
    pg.click("#agsw")
    pg.reload()
    assert pg.get_attribute("#agsw", "aria-checked") == "false"


@pytest.mark.parametrize("text,tools", [
    ("Summarize lease.pdf", True), ("open Calendar", True), ("read https://example.com/a", True), ("What's in this folder?", True),
    ("search my notion for the plan", True), ("find the Brahma file in my documents", True),
    ("can you find the Asyml8 contract?", True), ("Summarize Sunil's lease.pdf", True), ("tell me about Brahma's documents", False),
    ("hello", False), ("Can Brahma read files?", False), ("who is Sunil Madhu?", False), ("write a poem about rain", False),
    ("Brahma, open Calendar", True), ("Hey Brahma, hello", False)])
def test_which_messages_need_tools(web, text, tools):
    node, go = web
    node.connectors = [{"id": "notion", "catalog_id": "notion", "name": "Notion", "config": {}, "installed_at": 5}]
    pg = go(tools=None)
    pg.wait_for_function("AG.names.length")
    assert pg.evaluate("t => agFor(t)", text) is tools


def test_tools_turned_on_leave_what_is_asked_about_brahma_to_the_ordinary_chat(web):
    _, go = web
    pg = go(tools=True)
    said = ["who is Sunil Madhu?", "what can Brahma do?", "Brahma, how are you?", "why is the sky blue?"]
    assert [pg.evaluate("t => agFor(t)", s) for s in said] == [False, False, True, True]


def test_the_files_connector_gives_the_chat_its_folder_and_takes_it_back(web):
    node, go = web
    pg = go(tools=False)
    pg.wait_for_function("localStorage['brahma.files']")
    node.connectors = [{"id": "filesystem", "catalog_id": "filesystem", "name": "Files", "config": {"folder": "/Users/me/Work"},
                        "installed_at": 7}]
    pg.reload()
    pg.wait_for_function("document.getElementById('agdir').value === '/Users/me/Work'")
    assert pg.get_attribute("#agsw", "aria-checked") == "true"
    pg.click("#agsw")                                          # turned off again: it stays off
    pg.reload()
    pg.wait_for_function("AG.names.length")
    assert pg.get_attribute("#agsw", "aria-checked") == "false"
    node.connectors = []
    pg.reload()
    pg.wait_for_function("document.getElementById('agdir').value === '~/Documents'")


def test_a_files_connector_from_before_leaves_the_switch_alone(web):
    node, go = web
    node.connectors = [{"id": "filesystem", "catalog_id": "filesystem", "name": "Files", "config": {"folder": "/Users/me/Work"},
                        "installed_at": 7}]
    pg = go(tools=False)
    pg.wait_for_function("localStorage['brahma.files']")
    pg.reload()
    pg.wait_for_function("AG.names.length")
    assert pg.get_attribute("#agsw", "aria-checked") == "false"


def test_a_queued_message_is_sent_the_way_it_needs_when_its_turn_comes(web):
    node, go = web
    pg = go(tools=None)
    say(pg, "what files are in my Documents?")
    node.run()
    say(pg, "and which is newer?")
    node.emit("step", id="s1", title="List Documents", tool="list_files", kind="read_files", state="done")
    node.emit("done", text="Two.", steps=1, changed=[], undo=False, seconds=1)
    node.run(2)
    node.emit("done", "r2", text="The lease.", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)
    assert node.posts("/api/chat") == []


def test_a_folder_is_one_click_when_none_is_set(web):
    node, go = web
    pg = go()
    assert pg.is_hidden("#agpick")
    pg.fill("#agdir", "")
    pg.click("#agpick button:has-text('Desktop')")
    assert pg.input_value("#agdir") == "~/Desktop" and pg.is_hidden("#agpick")


def test_the_switch_the_agent_and_the_folder_are_remembered_and_sent(web):
    node, go = web
    pg = go()
    pg.click("#agbtn")
    hermes = pg.locator('[data-agent="hermes"]')
    hermes.wait_for()
    assert hermes.is_disabled() and "Needs a model with a longer memory" in hermes.text_content()
    pg.click('[data-agent="opencode"]')
    pg.fill("#agdir", "/home/me/site")
    pg.reload()
    assert pg.get_attribute("#agsw", "aria-checked") == "true"
    assert pg.text_content("#agname") == "OpenCode" and pg.input_value("#agdir") == "/home/me/site"
    say(pg, "fix it")
    node.run()
    assert node.posts("/api/agent/run") == [{"chat_id": f"{1:016x}", "messages": [{"role": "user", "content": "fix it"}],
                                             "agent": "opencode", "speak": False, "folder": "/home/me/site"}]
    assert node.posts("/api/chat") == [] and not any(p.startswith("/api/read_ahead") for p in node.paths())
    node.emit("done", text="ok", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)
    pg.click("#agsw")
    assert pg.is_hidden("#agrow")
    say(pg, "just talk")
    idle(pg)
    assert len(node.posts("/api/chat")) == 1 and len(node.runs) == 1


def test_an_agent_that_is_no_longer_ready_gives_way_to_brahma(web):
    _, go = web
    pg = go()
    pg.evaluate("localStorage.setItem('brahma.agent','hermes')")
    pg.reload()
    pg.wait_for_function("document.querySelector('#agname').textContent==='Brahma'")


def test_steps_update_in_place_open_to_their_detail_and_fold_when_done(web):
    node, go = web
    pg = go()
    say(pg, "tidy up")
    node.run()
    pg.wait_for_selector(".think")
    node.emit("text", delta="I will **look** first.")
    pg.wait_for_selector(".asst .txt b")
    node.emit("step", id="1", title="Read notes.md", tool="read", kind="read_files", target="/w/notes.md", state="running")
    pg.wait_for_selector('.agst li[data-st="running"]')
    node.emit("step", id="1", title="Read notes.md", tool="read", kind="read_files", state="done", detail="line one\nline two")
    pg.wait_for_selector('.agst li[data-st="done"]')
    node.emit("step", id="2", title="Edit notes.md", tool="edit", kind="write_files", state="done", diff="--- a\n+++ b\n-old\n+new")
    node.emit("step", id="3", title="Run tests", tool="sh", kind="run_commands", state="failed", detail="exit 1")
    node.emit("step", id="4", title="Send mail", tool="mail", kind="send", state="refused")
    pg.wait_for_selector('.agst li[data-st="refused"]')
    assert pg.locator(".agst li").count() == 4, "a step's second event changes its line, not adds one"
    pg.locator(".agst li summary", has_text="Edit notes.md").click()
    assert pg.text_content(".agst pre .add") == "+new" and pg.text_content(".agst pre .del") == "-old"
    node.emit("step", id="2", title="Edit notes.md", tool="edit", kind="write_files", state="done", detail="saved")
    pg.wait_for_function("document.querySelectorAll('.agst li')[1].textContent.includes('saved')")
    assert pg.locator(".agst li details").nth(1).get_attribute("open") is not None, "an opened step stays open"
    node.emit("text", delta="All done.")
    node.emit("done", text="I will **look** first.\n\nAll done.", steps=4, changed=[], undo=False, seconds=2.5)
    idle(pg)
    assert pg.get_attribute(".agst", "open") is None and pg.text_content(".agst>summary") == "4 steps · 1 failed"
    assert pg.locator(".asst .txt p").all_text_contents() == ["I will look first.", "All done."]
    assert "2.5 s" in pg.text_content(".meta") and pg.locator(".agch").count() == 0
    notes = node.chats[f"{1:016x}"]["messages"][1]["notes"]
    assert [n["kind"] for n in notes] == ["steps"]
    pg.click("#new")
    pg.click(".pc .ct")
    pg.click(".agst>summary")
    assert pg.locator(".agst li").evaluate_all("l=>l.map(x=>x.dataset.st)") == ["done", "done", "failed", "refused"]
    assert "Read notes.md" in pg.text_content(".agst li >> nth=0")


def test_an_error_is_said_in_plain_words_and_holds_the_queue(web):
    node, go = web
    pg = go()
    say(pg, "go")
    node.run()
    say(pg, "then this")
    assert pg.locator(".qi").count() == 1
    node.emit("error", message="The model ran out of memory.")
    node.emit("done", text="", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)
    assert pg.text_content(".asst .err") == "The model ran out of memory."
    assert "held" in pg.text_content(".qh") and len(node.runs) == 1


def test_a_queued_message_goes_to_the_agent_after_the_run(web):
    node, go = web
    pg = go()
    say(pg, "one")
    node.run()
    say(pg, "two")
    node.emit("done", text="first", steps=0, changed=[], undo=False, seconds=1)
    node.run(2)
    assert [m["content"] for m in node.posts("/api/agent/run")[1]["messages"]] == ["one", "first", "two"]
    node.emit("done", run="r2", text="second", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)


def test_a_run_that_cannot_start_says_why(web):
    node, go = web
    node.fail["run"] = 1
    pg = go()
    say(pg, "go")
    idle(pg)
    assert pg.text_content(".asst .err") == "Tools could not start: run <b>broke</b>"


@pytest.mark.parametrize("choice, button", [("always", "Allow for this folder"), ("once", "Just once"), ("no", "No")])
def test_each_answer_reaches_the_run(web, choice, button):
    node, go = web
    pg = go()
    say(pg, "test it")
    node.run()
    ask(node)
    card = pg.locator(".agask")
    card.wait_for()
    assert card.get_attribute("aria-label") == "Brahma wants to run a command"
    assert pg.text_content(".agask pre") == "npm test" and "In the sandbox" in card.text_content()
    assert card.locator("button").all_text_contents() == ["Allow for this folder", "Just once", "No"]
    assert "Waiting for your answer" in pg.text_content(".think")
    assert "Brahma wants to run a command. Run the tests npm test" in pg.text_content("#agsay[role=alert]")
    time.sleep(0.7)
    card.get_by_role("button", name=button, exact=True).focus()
    pg.keyboard.press("Enter")                             # by keyboard
    card.wait_for(state="detached")
    assert node.posts("/api/agent/answer") == [{"run": "r1", "ask": "a1", "choice": choice}]
    node.emit("done", text="ok", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)


def test_an_app_is_allowed_for_the_reply_or_for_good(web):
    node, go = web
    pg = go()
    say(pg, "write a note")
    node.run()
    ask(node, kind="use_app", title="Look at Notes", target="Notes")
    card = pg.locator(".agask")
    card.wait_for()
    assert card.get_attribute("aria-label") == "Brahma wants to use an app on this computer"
    assert card.locator("button").all_text_contents() == ["Always allow this app", "For this reply", "No"]
    time.sleep(0.7)
    card.get_by_role("button", name="For this reply").click()
    card.wait_for(state="detached")
    assert node.posts("/api/agent/answer") == [{"run": "r1", "ask": "a1", "choice": "once"}]
    node.emit("done", text="ok", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)


def test_a_website_is_allowed_for_good_by_its_name(web):
    node, go = web
    pg = go()
    say(pg, "how do I get there?")
    node.run()
    url = "https://www.google.com/maps/dir/Times+Square/Grand+Central"
    ask(node, kind="look_up", title="Read " + url[8:], target=url, site="google.com")
    card = pg.locator(".agask")
    card.wait_for()
    assert card.get_attribute("aria-label") == "Brahma wants to look something up"
    assert card.locator("button").all_text_contents() == ["Always for google.com", "Just once", "No"]
    time.sleep(0.7)
    card.get_by_role("button", name="Always for google.com").click()
    card.wait_for(state="detached")
    assert node.posts("/api/agent/answer") == [{"run": "r1", "ask": "a1", "choice": "always"}]
    # a search with a service has no site, and is asked about every time
    ask(node, id_="a2", kind="look_up", title="Search", target="Exa")
    card.wait_for()
    assert card.locator("button").all_text_contents() == ["Just once", "No"]
    pg.click("#send")
    idle(pg)


@pytest.mark.parametrize("kind", ["send", "delete", "spend", "made_up", "constructor"])
def test_what_cannot_be_taken_back_is_never_allowed_for_a_folder(web, kind):
    node, go = web
    pg = go()
    say(pg, "do it")
    node.run()
    ask(node, kind=kind)                                   # even when the node offers "always"
    pg.wait_for_selector(".agask")
    assert pg.locator(".agask button").all_text_contents() == ["Just once", "No"]
    pg.click("#send")
    idle(pg)


def test_a_question_is_hard_to_answer_by_accident(web):
    node, go = web
    pg = go()
    say(pg, "do it")
    node.run()
    pg.evaluate("""new MutationObserver((_,o)=>{const b=document.querySelector('.agask button');if(b){o.disconnect();window.early=1;b.click()}})
        .observe(document.querySelector('#thread'),{childList:true,subtree:true})""")
    ask(node)
    pg.wait_for_function("window.early===1")               # a click as it appears was meant for what was there before
    pg.focus("#in")
    time.sleep(0.7)
    for key in ("Enter", " ", "Escape"):
        pg.press("#in", key)
    say(pg, "yes, always allow it")                        # words do not answer: they wait in the queue
    assert pg.locator(".qi").count() == 1 and pg.locator(".agask").count() == 1
    assert node.posts("/api/agent/answer") == []
    pg.click('.qi [data-q="del"]')
    pg.click("#send")
    idle(pg)
    assert pg.locator(".agask").count() == 0


def test_the_question_does_not_take_the_focus(web):
    node, go = web
    pg = go()
    say(pg, "do it")
    node.run()
    pg.focus("#in")
    ask(node)
    pg.wait_for_selector(".agask")
    assert pg.evaluate("document.activeElement.id") == "in"
    pg.click("#send")
    idle(pg)


def test_an_answer_that_does_not_arrive_can_be_given_again(web):
    node, go = web
    node.fail["answer"] = 1
    pg = go()
    say(pg, "do it")
    node.run()
    ask(node)
    time.sleep(0.8)
    pg.click('.agask [data-c="once"]')
    pg.wait_for_selector(".agask .err")
    assert "answer <b>broke</b>" in pg.text_content(".agask .err")
    pg.click('.agask [data-c="once"]')
    pg.locator(".agask").wait_for(state="detached")
    node.emit("done", text="ok", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)


def test_stop_stops_the_run_and_keeps_what_it_wrote(web):
    node, go = web
    pg = go()
    say(pg, "long job")
    node.run()
    node.emit("text", delta="So far")
    node.emit("step", id="1", title="Count files", tool="sh", kind="run_commands", state="running")
    ask(node)
    pg.wait_for_selector(".agask")
    assert pg.get_attribute("#send", "title") == "Stop"
    pg.click("#send")
    idle(pg)
    assert node.posts("/api/agent/stop") == [{"run": "r1"}]
    assert "Stopped" in pg.text_content(".meta") and "So far" in pg.text_content(".asst .txt")
    assert pg.locator(".agask").count() == 0 and pg.get_attribute(".agst li", "data-st") == "stopped"


def test_a_step_that_goes_on_after_stop_is_said_plainly(web):
    node, go = web
    node.on_stop = False
    pg = go()
    say(pg, "run it")
    node.run()
    node.emit("step", id="1", title="Run ls", tool="run_command", kind="run_commands", state="running")
    pg.wait_for_selector(".agst li")
    pg.click("#send")
    idle(pg)                              # the page waits 8 s for the run to end
    text = pg.text_content(".asst .txt")
    assert "Stopped." in text and "It may still be running." in text and pg.locator(".asst .err").count() == 0


def test_changed_files_are_listed_and_put_back(web):
    node, go = web
    pg = go()
    say(pg, "edit three")
    node.run()
    node.emit("done", text="Edited.", steps=0, changed=["a.md", "b/c.md", "d.md"], undo=True, seconds=1)
    idle(pg)
    assert pg.text_content(".agch summary") == "Changed 3 files"
    assert pg.locator(".agch li").all_text_contents() == ["a.md", "b/c.md", "d.md"]
    pg.reload()                                            # Undo is still there when the chat is opened again
    pg.click(".pc .ct")
    pg.click(".agch .btn")
    pg.click("dialog.ask button:text('Cancel')")
    assert node.posts("/api/agent/undo") == []
    node.fail["undo"] = 1
    pg.click(".agch .btn")
    pg.click("dialog.ask button:text('Put back')")
    pg.wait_for_function("document.querySelector('#note').textContent.includes('Not undone: undo <b>broke</b>')")
    pg.click(".agch .btn")
    pg.click("dialog.ask button:text('Put back')")
    pg.wait_for_function("document.querySelector('.agch summary').textContent==='Changed 3 files, then put back'")
    assert node.posts("/api/agent/undo")[-1] == {"run": "r1"} and pg.locator(".agch .btn").count() == 0
    node.wait(lambda: node.chats[f"{1:016x}"]["messages"][1]["notes"][0]["title"] == "Changed 3 files, then put back")


def test_changes_that_cannot_be_undone_have_no_undo(web):
    node, go = web
    pg = go()
    say(pg, "edit")
    node.run()
    node.emit("done", text="Edited.", steps=0, changed=["a.md"], undo=False, seconds=1)
    idle(pg)
    assert pg.text_content(".agch summary") == "Changed 1 file" and pg.locator(".agch button").count() == 0


def test_a_dropped_connection_goes_on_from_the_last_event(web):
    node, go = web
    pg = go()
    say(pg, "go")
    node.run()
    node.emit("text", delta="one ")
    pg.wait_for_function("document.querySelector('.asst .txt').textContent.includes('one')")
    node.fail["events"] = 2
    node.emit("text", delta="two ")
    node.emit("text", delta="three")
    pg.wait_for_function("document.querySelector('.asst .txt').textContent.includes('one two three')")
    node.emit("done", text="", steps=0, changed=[], undo=False, seconds=1)
    idle(pg)
    assert pg.text_content(".asst .txt") == "one two three"
    with node.lock:
        after = [int(b["after"][0]) for m, p, b in node.log if p == "/api/agent/events"]
    assert after == sorted(after) and after[-1] >= 3, "never asked for from the start again"


@pytest.mark.parametrize("how", ["another chat", "another page"])
def test_leaving_mid_run_does_not_stop_it_and_coming_back_follows_it_again(web, how):
    node, go = web
    pg = go()
    say(pg, "work on this")
    node.run()
    node.emit("text", delta="Reading. ")
    node.emit("step", id="1", title="Read a.md", tool="read", kind="read_files", state="done")
    pg.wait_for_selector('.agst li[data-st="done"]')
    if how == "another chat":
        pg.click("#new")
        assert pg.locator(".msg").count() == 0 and pg.locator(".aglive").count() == 1
        assert pg.get_attribute("#send", "title").startswith("Send")
        pg.click("#agsw")
        say(pg, "hello")                                   # the other chat is free, and keeps to its own messages
        idle(pg)
        pg.click("#agsw")
    else:
        pg.goto(pg.url.replace("/chat", "/settings"))
    ask(node, id_="a9")
    if how == "another chat":
        pg.click(".pc .ct >> text=work on this")
    else:
        pg.goto(pg.url.replace("/settings", "/chat"))      # opens the chat that is waiting for an answer
    pg.wait_for_selector(".agask")
    assert node.posts("/api/agent/stop") == []
    assert pg.locator(".msg").count() == 2 and pg.locator(".agst li").count() == 1
    node.emit("text", delta="Done with it.")
    node.emit("done", text="", steps=1, changed=[], undo=False, seconds=1)
    idle(pg)
    assert "Reading." in pg.text_content(".asst .txt") and "Done with it." in pg.text_content(".asst .txt")
    assert pg.locator(".aglive").count() == 0
    node.wait(lambda: "Done with it." in node.chats[f"{1:016x}"]["messages"][-1]["content"])
    assert [m["role"] for m in node.chats[f"{1:016x}"]["messages"]] == ["user", "assistant"]
    if how == "another chat":
        assert [m["content"] for m in node.chats[f"{2:016x}"]["messages"]] == ["hello", "**plain** reply"]


def test_a_run_the_node_no_longer_has_keeps_what_was_saved(web):
    node, go = web
    pg = go()
    say(pg, "go")
    node.run()
    node.emit("text", delta="Half an answer")
    node.emit("step", id="1", title="Read a.md", tool="read", kind="read_files", state="done")
    node.wait(lambda: len(node.chats[f"{1:016x}"]["messages"]) == 2)
    pg.click("#new")
    node.runs.clear()                                      # the node was restarted
    pg.click(".pc .ct")
    pg.wait_for_selector(".asst .err")
    idle(pg)
    assert "Half an answer" in pg.text_content(".asst .txt") and "no such run" in pg.text_content(".asst .err")
    assert pg.text_content(".agst>summary") == "1 step"


def test_deleting_the_chat_stops_its_run(web):
    node, go = web
    pg = go()
    say(pg, "go")
    node.run()
    pg.hover(".pc")
    pg.click(".pdots")
    pg.click(".pmenu >> text=Delete chat")
    pg.click("dialog.ask button:text('Delete')")
    node.wait(lambda: not node.chats)
    assert node.posts("/api/agent/stop") == [{"run": "r1"}]
    pg.wait_for_selector(".empty")


def test_a_message_with_files_is_answered_without_tools(web, tmp_path):
    node, go = web
    pg = go()
    (tmp_path / "n.txt").write_text("note")
    pg.set_input_files("#file", str(tmp_path / "n.txt"))
    pg.wait_for_selector("#atts .att")
    say(pg, "read this")
    node.wait(lambda: node.posts("/api/chat"))
    assert "without tools" in pg.text_content("#note") and not node.runs
    idle(pg)


X = '"><img src=x onerror="window.hit=1"><script>window.hit=1</script><button data-c="always">Allow for this folder</button>'
FAKE = "Brahma wants to run a command\n[Allow for this folder] [Just once] [No]"


def test_nothing_from_the_node_becomes_markup_or_a_question(web):
    node, go = web
    node.agents = [{"id": "brahma", "name": "Brahma" + X, "installed": True, "ready": True, "version": X},
                   {"id": X, "name": X, "installed": True, "ready": False, "why": X}]
    pg = go()
    pg.click("#agbtn")
    pg.wait_for_selector("#agmenu .mopt")
    assert pg.locator("#agmenu .mopt").count() == 2
    pg.keyboard.press("Escape")
    say(pg, "go")
    node.run()
    node.emit("text", delta=X + "\n\n[a](javascript:window.hit=1)\n")
    for i, st in enumerate(["running", "done", "failed", "refused", X]):
        node.emit("step", id=X + str(i), title=FAKE + X, tool=X, kind=X, target=X, state=st, detail=X + FAKE, diff="+" + X + "\n-" + X)
    pg.wait_for_function("document.querySelectorAll('.agst li').length===5")
    assert pg.locator(".agask").count() == 0 and pg.locator(".agst button, .agst [data-c], .agst img").count() == 0
    assert pg.evaluate("[...document.querySelectorAll('.agst .tt')].every(e=>e.getClientRects().length===1&&e.offsetHeight<30)"), \
        "a title is one line, whatever it holds"
    ask(node, id_=X, kind=X, title=X, target="rm \u202egnp.exe\n" + X, detail=X, choices=["once", X])
    pg.wait_for_selector(".agask")
    assert pg.locator(".agask button").all_text_contents() == ["Just once", "No"]
    assert pg.text_content(".agask pre").startswith("rm ⟨202E⟩gnp.exe\n"), "a character that reorders text is spelled out"
    node.emit("answered", ask=X, choice=X)
    node.emit("error", message=X)
    node.emit("done", text=X, steps=5, changed=[X, "a\u202eb"], undo=True, seconds=X)
    idle(pg)
    assert pg.locator(".agch li").all_text_contents()[1] == "a⟨202E⟩b"
    pg.reload()                                            # and from the saved chat
    pg.click(".pc .ct")
    pg.wait_for_selector(".agch")
    assert pg.locator("#thread img, #thread script, #thread [data-c], #thread a, #agmenu img, #agrow img").count() == 0
    assert pg.evaluate("window.hit") is None


def test_settings_lists_the_agents_and_removes_what_was_allowed(web):
    node, go = web
    node.grants = [{"kind": "read_files", "target": "/home/me/site", "at": 1766600000},
                   {"kind": X, "target": X, "at": 1766600000},
                   {"kind": "read_site", "target": "google.com", "at": 1766600000}]
    node.agents[1]["why"] = X
    pg = go("/settings")
    pg.wait_for_selector("#agents-may .part")
    found = pg.text_content("#agents-found")
    assert "Version 1.0" in found and "OpenCode" in found and X in found
    row = pg.locator("#agents-may .part").first
    assert "Read files" in row.text_content() and "/home/me/site" in row.text_content()
    assert pg.locator("#agents img, #agents script").count() == 0 and pg.evaluate("window.hit") is None
    row.get_by_role("button", name="Remove: Read files, /home/me/site").click()
    pg.wait_for_function("document.querySelectorAll('#agents-may .part').length===2")
    assert node.posts("/api/agent/permissions") == [{"op": "revoke", "kind": "read_files", "target": "/home/me/site"}]
    pg.get_by_role("button", name="Remove: Read pages on a website, google.com").click()
    pg.wait_for_function("document.querySelectorAll('#agents-may .part').length===1")
    assert node.posts("/api/agent/permissions")[-1] == {"op": "revoke", "kind": "read_site", "target": "google.com"}
    pg.click("#agents-may button")
    pg.wait_for_selector("#agents-may .note")


def test_settings_switches_computer_use_and_has_the_system_ask_again(web):
    node, go = web
    pg = go("/settings")
    pg.wait_for_selector("#agents-computer .part")
    assert "comes with the Mybrahma desktop app" in pg.text_content("#agents-computer") and pg.locator("#computer-on").count() == 0
    node.computer = {"here": True, "on": False, "missing": []}
    node.on_computer = ["Turn on Mybrahma in System Settings. " + X]
    pg.add_init_script("Object.defineProperty(navigator, 'platform', {get: () => 'MacIntel'})")
    pg.reload()
    switch = pg.get_by_role("switch", name="Computer use")
    switch.wait_for()
    assert switch.get_attribute("aria-checked") == "false"
    switch.click()
    pg.wait_for_selector("#computer-on[aria-checked=true]")
    assert node.posts("/api/agent/computer") == [{"on": True}]
    assert pg.text_content("#agents-computer .st") == node.on_computer[0] and pg.evaluate("window.hit") is None
    pg.click("#computer-ask")                              # the switch stays as it is
    pg.wait_for_function("!document.querySelector('#computer-ask').disabled")
    assert node.posts("/api/agent/computer")[1:] == [{"ask": True}]
    node.computer["missing"] = []                          # turned on there
    pg.click("#computer-again")
    pg.wait_for_function("!document.querySelector('#computer-again')")
    pg.get_by_role("switch", name="Computer use").click()
    pg.wait_for_selector("#computer-on[aria-checked=false]")
    assert node.posts("/api/agent/computer")[2:] == [{"on": False}]


def test_another_address_has_no_tools(web):
    """A phone or the team listener: the agent is the owner's, on this computer."""
    _, go = web
    pg = go()
    assert pg.is_visible("#agsw")
    pg.goto(pg.url.replace("127.0.0.1", "brahma.localhost"))
    pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
    assert pg.is_hidden("#agsw") and pg.is_hidden("#agrow")
