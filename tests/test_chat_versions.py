# SPDX-License-Identifier: AGPL-3.0-only
"""Edit, retry and delete on the chat page's messages, and the versions they keep: the real page in headless Chrome, the
real chat store, and a stub model that numbers its replies."""
import json
import threading
from http.server import ThreadingHTTPServer
from typing import ClassVar

import pytest
from test_chat_queue import CHROME, _idle, _Node, _say, sync_playwright
from test_chat_two_windows import _Stored

from brahma import chats, pages


class _Model(_Stored):
    told: ClassVar[list] = []         # the messages of each /api/chat request, as [role, content]
    files: ClassVar[list] = []        # and the names of its files
    looks: ClassVar[bool] = False     # the model looks at pictures itself

    def do_POST(self):
        if self.path != "/api/chat":
            return super().do_POST()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        names = [a["name"] for a in body.get("attachments") or []]
        self.told.append([[m["role"], m["content"]] for m in body["messages"]])
        self.files.append(names)
        q = body["messages"][-1]["content"]
        evs = []
        if names and self.looks:
            evs.append({"type": "attachments", "items": [{"name": n, "kind": "image", "warnings": [], "meta": {}, "text": ""} for n in names], "context": ""})
        elif names:
            evs.append({"type": "attachments", "items": [{"name": n, "kind": "text", "warnings": [], "meta": {}, "text": "x"} for n in names],
                        "context": "Files:\n\n" + "\n\n".join(f'<attachment name="{n}" kind="text">\ntext of {n}\n</attachment>'
                                                              for n in names) + (f"\n\n{q}" if q else "")})
        if "fail" not in q or len(self.told) > 1:
            evs += [{"type": "token", "text": f"Answer {len(self.told)}.", "ms": 1},
                    {"type": "done", "new_tokens": 2, "tok_s": 1, "ttft_ms": 1}]
        else:
            evs.append({"type": "error", "error": "out of memory"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write("".join(f"data: {json.dumps(e)}\n\n" for e in evs).encode())


@pytest.fixture
def open_page(tmp_path, monkeypatch):
    """Opens windows of the page, each in a browser profile of its own."""
    if not (CHROME and sync_playwright):
        pytest.skip("needs Python Playwright and Google Chrome")
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    _Node.page = pages.render("/chat")
    _Model.told, _Model.files, _Model.looks = [], [], False
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    errs = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-proxy-server"])

        def new(**ctx):
            pg = b.new_context(**ctx).new_page()
            pg.set_default_timeout(8000)
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
            pg.wait_for_function("document.getElementById('mname').textContent.includes('Stub')")
            return pg
        yield new
        assert errs == [], errs
        b.close()
    srv.shutdown()


@pytest.fixture
def pg(open_page):
    return open_page()


def _ask(pg, *qs):
    for q in qs:
        n = pg.locator(".msg.asst").count()
        _say(pg, q)
        pg.wait_for_function("n => document.querySelectorAll('.msg.asst').length > n", arg=n)
        _idle(pg)


def _texts(pg):
    return [e.inner_text().strip() for e in pg.locator("#thread .msg :is(.b, .txt)").all()]


def _do(pg, i, what):
    """An item of message i's menu; what it says after the note is waited for by the caller."""
    pg.locator("#thread > .msg").nth(i).locator(".mm").click()
    pg.locator(".pmenu:not(#pmenu) [role=menuitem]", has_text=what).first.click()


def _go(pg, i, way):
    pg.locator("#thread > .msg").nth(i).locator(f"[data-ma={way}]").click()


def _edit(pg, i, text):
    _do(pg, i, "Edit")
    pg.fill(".med textarea", text)
    pg.keyboard.press("Enter")


def _wait(pg, *texts):
    pg.wait_for_function("t => !busy && [...document.querySelectorAll('#thread .msg :is(.b,.txt)')].map(e => e.innerText.trim())"
                         ".join('|') === t", arg="|".join(texts))


def _stored(pg):
    """The newest chat, once every save has landed."""
    pg.evaluate("saving")
    return chats.get(chats.summary()["chats"][0]["id"])


def _said(ms):
    return [m["content"] for m in ms]


def test_retry_asks_again_and_keeps_both_replies(pg):
    _ask(pg, "one", "two")
    pg.locator("#thread > .msg").nth(1).hover()
    _go(pg, 1, "retry")
    _wait(pg, "one", "Answer 3.")
    assert _Model.told[-1] == [["user", "one"]], "the reply it had, and what came after it, are not told"
    assert pg.inner_text(".vs").strip() == "2 / 2"
    ms = _stored(pg)["messages"]
    assert _said(ms) == ["one", "Answer 3."]
    assert ms[1]["versions"]["at"] == 1 and [_said(t) for t in ms[1]["versions"]["tails"]] == [["Answer 1.", "two", "Answer 2."]]
    _go(pg, 1, "prev")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.")
    _ask(pg, "three")
    assert _Model.told[-1] == [["user", "one"], ["assistant", "Answer 1."], ["user", "two"], ["assistant", "Answer 2."],
                               ["user", "three"]], "the chat goes on from the version on show"
    _go(pg, 1, "next")
    _wait(pg, "one", "Answer 3.")
    _go(pg, 1, "prev")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.", "three", "Answer 4.")


def test_retry_on_a_message_asks_it_again(pg):
    _ask(pg, "one")
    _do(pg, 0, "Retry")
    _wait(pg, "one", "Answer 2.")
    _do(pg, 0, "Retry")
    _wait(pg, "one", "Answer 3.")
    assert pg.locator(".vs").count() == 1 and pg.inner_text(".vs").strip() == "3 / 3"
    assert [_said(t) for t in _stored(pg)["messages"][1]["versions"]["tails"]] == [["Answer 1."], ["Answer 2."]]


def test_edit_sends_the_new_words_and_the_arrows_bring_back_the_old(open_page):
    pg = open_page()
    _ask(pg, "one", "two", "three")
    _edit(pg, 2, "two, but better")
    _wait(pg, "one", "Answer 1.", "two, but better", "Answer 4.")
    assert _Model.told[-1] == [["user", "one"], ["assistant", "Answer 1."], ["user", "two, but better"]]
    assert pg.evaluate("document.querySelectorAll('#thread>.msg')[2].querySelector('.vs').innerText.trim()") == "2 / 2"
    again = open_page()                                    # another device has the versions too
    again.click("#plist [data-open]")
    _wait(again, "one", "Answer 1.", "two, but better", "Answer 4.")
    _go(again, 2, "prev")
    _wait(again, "one", "Answer 1.", "two", "Answer 2.", "three", "Answer 3.")
    pg.evaluate("saving")
    again.evaluate("saving")
    pg.evaluate("cFresh()")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.", "three", "Answer 3.")


def test_versions_inside_versions(pg):
    _ask(pg, "one", "two")
    _edit(pg, 2, "two b")
    _wait(pg, "one", "Answer 1.", "two b", "Answer 3.")
    _edit(pg, 0, "one b")
    _wait(pg, "one b", "Answer 4.")
    _go(pg, 0, "prev")
    _wait(pg, "one", "Answer 1.", "two b", "Answer 3.")
    _go(pg, 2, "prev")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.")
    _go(pg, 0, "next")
    _wait(pg, "one b", "Answer 4.")
    _go(pg, 0, "prev")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.")
    pg.reload()
    pg.click("#plist [data-open]")
    _go(pg, 2, "next")
    _wait(pg, "one", "Answer 1.", "two b", "Answer 3.")


def test_escape_and_cancel_leave_the_message_as_it_was(pg):
    _ask(pg, "one")
    for leave in (lambda: pg.keyboard.press("Escape"), lambda: pg.click(".med [data-e=no]")):
        _do(pg, 0, "Edit")
        assert pg.input_value(".med textarea") == "one"
        assert pg.evaluate("document.activeElement.closest('.med') !== null")
        pg.fill(".med textarea", "")
        assert pg.is_disabled(".med .go"), "nothing to send"
        pg.keyboard.press("Shift+Enter")
        pg.keyboard.type("x")
        leave()
        _wait(pg, "one", "Answer 1.")
        assert pg.locator(".med").count() == 0 and pg.is_visible(".msg.user .b")
    assert len(_Model.told) == 1


def test_delete_takes_one_message_out_of_the_chat_and_of_what_the_model_is_told(pg):
    _ask(pg, "one", "two")
    _do(pg, 1, "Delete")
    _wait(pg, "one", "two", "Answer 2.")
    assert "Message deleted." in pg.inner_text(".gone")
    c = _stored(pg)
    assert _said(c["messages"]) == ["one", "two", "Answer 2."] and "Answer 1." not in json.dumps(c)
    pg.click(".gone button")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.")
    assert _said(_stored(pg)["messages"]) == ["one", "Answer 1.", "two", "Answer 2."] and pg.locator(".gone").count() == 0
    _do(pg, 1, "Delete")
    _wait(pg, "one", "two", "Answer 2.")
    _ask(pg, "three")
    assert pg.locator(".gone").count() == 0, "Undo goes once the chat goes on"
    assert _Model.told[-1] == [["user", "one\n\ntwo"], ["assistant", "Answer 2."], ["user", "three"]]


def test_a_chat_that_starts_with_a_reply_is_told_from_a_question_on(pg):
    _ask(pg, "a secret", "two")
    assert _stored(pg)["title"] == "a secret"
    _do(pg, 0, "Delete")
    _wait(pg, "Answer 1.", "two", "Answer 2.")
    c = _stored(pg)
    assert c["title"] == "two" and "secret" not in json.dumps(chats.summary()) + json.dumps(c), "nor is it left in the title"
    _do(pg, 0, "Retry")
    pg.wait_for_selector(".mmnote >> text=was deleted")
    _ask(pg, "three")
    assert [r for r, _ in _Model.told[-1]] == ["user", "assistant", "user", "assistant", "user"]
    assert "secret" not in json.dumps(_Model.told[-1])


def test_every_message_can_be_deleted_and_the_chat_is_empty_then(pg):
    _ask(pg, "one")
    _do(pg, 0, "Delete")
    _wait(pg, "Answer 1.")
    _do(pg, 0, "Delete")
    _wait(pg, "")
    c = _stored(pg)
    assert c["messages"] == [] and c["title"] == "New chat"
    pg.click(".gone button")
    _wait(pg, "Answer 1.")
    _do(pg, 0, "Delete")
    _wait(pg, "")
    _ask(pg, "again")
    _wait(pg, "again", "Answer 2.")
    assert len(chats.summary()["chats"]) == 1


def test_deleting_one_version_or_every_one(pg):
    _ask(pg, "one", "two")
    _edit(pg, 0, "one b")
    _wait(pg, "one b", "Answer 3.")
    _edit(pg, 0, "one c")
    _wait(pg, "one c", "Answer 4.")
    _go(pg, 0, "prev")
    _wait(pg, "one b", "Answer 3.")
    _do(pg, 0, "Delete this version")
    _wait(pg, "one c", "Answer 4.")
    assert pg.inner_text(".vs").strip() == "2 / 2" and "with the message after it" in pg.inner_text(".gone")
    assert "one b" not in json.dumps(_stored(pg))
    pg.click(".gone button")
    _wait(pg, "one b", "Answer 3.")
    assert pg.inner_text(".vs").strip() == "2 / 3"
    _go(pg, 0, "next")
    _wait(pg, "one c", "Answer 4.")
    _do(pg, 0, "Delete every version")
    _wait(pg, "Answer 4.")
    c = _stored(pg)
    assert _said(c["messages"]) == ["Answer 4."] and "one" not in json.dumps(c)
    pg.click(".gone button")
    _wait(pg, "one c", "Answer 4.")
    _go(pg, 0, "prev")
    _go(pg, 0, "prev")
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.")


def test_the_last_other_version_goes_and_the_arrows_with_it(pg):
    _ask(pg, "one")
    _do(pg, 1, "Retry")
    _wait(pg, "one", "Answer 2.")
    _do(pg, 1, "Delete this version")
    _wait(pg, "one", "Answer 1.")
    assert pg.locator(".vs").count() == 0 and "versions" not in json.dumps(_stored(pg))
    pg.click(".gone button")
    _wait(pg, "one", "Answer 2.")
    assert pg.inner_text(".vs").strip() == "2 / 2"


def test_files_stay_with_a_message_that_is_retried_or_edited(pg, tmp_path):
    (tmp_path / "n.txt").write_text("a note")
    pg.set_input_files("#file", str(tmp_path / "n.txt"))
    pg.wait_for_selector("#atts .att")
    _ask(pg, "what is this?")
    folded = _stored(pg)["messages"][0]["content"]
    assert folded.endswith("</attachment>\n\nwhat is this?")
    _do(pg, 1, "Retry")
    _wait(pg, "what is this?", "Answer 2.")
    assert _Model.told[-1] == [["user", folded]] and _Model.files == [["n.txt"], []], "its text is already in the chat"
    _do(pg, 0, "Edit")
    assert pg.input_value(".med textarea") == "what is this?", "only what was typed"
    assert "files stay" in pg.inner_text(".med .hint")
    pg.fill(".med textarea", "and in short?")
    pg.keyboard.press("Enter")
    _wait(pg, "and in short?", "Answer 3.")
    assert _Model.told[-1] == [["user", folded.replace("what is this?", "and in short?")]]
    assert _stored(pg)["messages"][0]["display"] == "and in short?"
    assert "n.txt" in pg.inner_text(".msg.user .atts")


def test_a_picture_the_model_looked_at_is_sent_again_or_said_to_be_gone(pg, tmp_path):
    _Model.looks = True
    (tmp_path / "cat.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    pg.set_input_files("#file", str(tmp_path / "cat.png"))
    pg.wait_for_selector("#atts .att")
    _ask(pg, "what is this?")
    assert _stored(pg)["messages"][0]["pictures"] == ["cat.png"]
    _do(pg, 1, "Retry")
    _wait(pg, "what is this?", "Answer 2.")
    assert _Model.files == [["cat.png"], ["cat.png"]]
    pg.reload()
    pg.click("#plist [data-open]")
    _wait(pg, "what is this?", "Answer 2.")
    _do(pg, 1, "Retry")
    assert "“cat.png” is not kept" in pg.inner_text("dialog.ask")
    pg.click("dialog.ask button:has-text('Cancel')")
    assert len(_Model.told) == 2
    _do(pg, 1, "Retry")
    pg.click("dialog.ask button:has-text('Go on')")
    _wait(pg, "what is this?", "Answer 3.")
    assert _Model.files[-1] == []


def test_a_reply_that_failed_is_not_kept_as_a_version(pg):
    _ask(pg, "fail once")
    assert pg.locator(".msg.asst .err").count() == 1
    _go(pg, 1, "retry")
    _wait(pg, "fail once", "Answer 2.")
    assert pg.locator(".vs").count() == 0 and _said(_stored(pg)["messages"]) == ["fail once", "Answer 2."]


def test_nothing_changes_while_a_reply_is_written(pg):
    _ask(pg, "one")
    pg.evaluate("setBusy(true)")
    for what, i in (("Retry", 1), ("Edit", 0), ("Delete", 0)):
        _do(pg, i, what)
        pg.wait_for_selector(".mmnote >> text=Wait for the reply")
        pg.wait_for_function("!document.querySelector('.mmnote')")
    pg.evaluate("setBusy(false)")
    _wait(pg, "one", "Answer 1.")
    assert len(_Model.told) == 1


def test_a_chat_that_went_on_elsewhere_is_shown_first(open_page):
    a = open_page()
    _ask(a, "one", "two")
    b = open_page()
    b.click("#plist [data-open]")
    _wait(b, "one", "Answer 1.", "two", "Answer 2.")
    _do(b, 3, "Delete")                                    # the reply that the first window is about to ask for again
    _wait(b, "one", "Answer 1.", "two")
    b.evaluate("saving")
    _do(a, 3, "Retry")
    a.wait_for_function("document.querySelector('#note').textContent.includes('went on in another window')")
    _wait(a, "one", "Answer 1.", "two")
    _edit(a, 0, "one b")                                   # a message that is still there can be edited at once
    _wait(a, "one b", "Answer 3.")
    assert len(chats.summary()["chats"]) == 1


def test_a_reply_that_used_tools_asks_before_it_is_tried_again(pg):
    _ask(pg, "one")
    pg.evaluate("history[1].notes = [{kind: 'steps', title: '1 step', text: 'done Sent an email'}]")
    _do(pg, 1, "Retry")
    assert "used Tools" in pg.inner_text("dialog.ask")
    pg.click("dialog.ask button:has-text('Cancel')")
    assert len(_Model.told) == 1
    _do(pg, 0, "Edit")
    assert "What Tools changed stays changed." in pg.inner_text(".med .hint")


def test_versions_stop_at_the_depth_the_store_takes(pg):
    _ask(pg, "one")
    pg.evaluate("""() => { let t = [{role: 'assistant', content: 'deep'}];
        for (let i = 0; i < 20; i++) t = [{role: 'assistant', content: 'x'}, {role: 'user', content: 'u', versions: {at: 1, tails: [[{role: 'user', content: 'v'}, ...t]]}}];
        history.push(...t.slice(1)); }""")
    _do(pg, 1, "Retry")
    pg.wait_for_function("document.querySelector('#note').textContent.includes('too many versions')")
    assert len(_Model.told) == 1


def test_on_a_phone_every_button_is_on_the_screen(open_page):
    pg = open_page(viewport={"width": 360, "height": 740}, has_touch=True, is_mobile=True)
    _ask(pg, "one")
    _do(pg, 1, "Retry")
    _wait(pg, "one", "Answer 2.")
    _edit(pg, 0, "one b")
    _wait(pg, "one b", "Answer 3.")
    _go(pg, 0, "prev")
    _wait(pg, "one", "Answer 2.")
    out = pg.evaluate("""() => [...document.querySelectorAll('#thread .rx')].map(e => e.getBoundingClientRect())
        .filter(r => r.left < 0 || r.right > innerWidth).length""")
    assert out == 0
