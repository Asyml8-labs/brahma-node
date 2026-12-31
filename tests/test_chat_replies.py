# SPDX-License-Identifier: AGPL-3.0-only
"""Reply on the chat page: a message quotes an earlier one, for the reader and for the model. The real page in headless
Chrome, the real chat store, and the stub model of tests/test_chat_versions.py."""
from test_chat_versions import _ask, _do, _edit, _go, _Model, _stored, _texts, _wait, open_page, pg  # noqa: F401

STRIP = "#reply-strip"
QUOTE = "#thread > .msg > .rq"


def _reply(pg, i, text):
    _do(pg, i, "Reply")
    _ask(pg, text)


def _reopen(pg):
    """The saved chat, in a page that has nothing else of it."""
    pg.evaluate("saving")
    pg.reload()
    pg.locator("#plist [data-open]").first.click()


def test_a_reply_quotes_the_message_for_the_reader_the_model_and_the_store(pg):
    _ask(pg, "one", "two")
    _do(pg, 1, "Reply")
    assert pg.inner_text(STRIP).startswith("Replying to Brahma: Answer 1.")
    assert pg.evaluate("document.activeElement === input"), "ready to type"
    _ask(pg, "why?")
    assert pg.locator(STRIP).count() == 0
    assert _Model.told[-1][-1] == ["user", "> Answer 1.\n\nwhy?"]
    assert _texts(pg)[-2] == "why?" and pg.inner_text(QUOTE) == "Answer 1."
    m = _stored(pg)["messages"][4]
    assert (m["content"], m["reply_to"]) == ("why?", {"index": 1, "excerpt": "Answer 1."})

    _reopen(pg)
    _wait(pg, "one", "Answer 1.", "two", "Answer 2.", "why?", "Answer 3.")
    assert pg.inner_text(QUOTE) == "Answer 1."
    _ask(pg, "and?")
    assert _Model.told[-1][-3] == ["user", "> Answer 1.\n\nwhy?"], "the quote is still sent after a reload"
    assert _stored(pg)["messages"][4]["reply_to"] == {"index": 1, "excerpt": "Answer 1."}


def test_a_reply_can_be_cancelled_and_what_was_typed_stays(pg):
    _ask(pg, "one")
    for cancel in (lambda: pg.click(f"{STRIP} .cancel"), lambda: pg.keyboard.press("Escape")):
        _do(pg, 0, "Reply")
        assert "Replying to yourself: one" in pg.inner_text(STRIP)
        pg.fill("#in", "two")
        cancel()
        assert pg.locator(STRIP).count() == 0 and pg.input_value("#in") == "two"
    pg.fill("#in", "")
    _ask(pg, "two")
    assert _Model.told[-1][-1] == ["user", "two"] and "reply_to" not in _stored(pg)["messages"][2]


def test_the_excerpt_is_cut_quoted_line_by_line_and_never_becomes_html(pg):
    long = '# <img src=x onerror="window.hit=1">\nsecond **line**\n' + "x" * 300
    _ask(pg, long)
    _reply(pg, 0, "what?")
    sent = _Model.told[-1][-1][1]
    assert sent == "> " + long[:200].replace("\n", "\n> ") + "\n\nwhat?"
    assert pg.inner_text(QUOTE) == '<img src=x onerror="window.hit=1">', "the first line, without Markdown's marks"
    assert pg.evaluate("window.hit") is None and pg.locator("#thread .rq img").count() == 0


def test_the_quote_goes_to_the_message_it_is_from(pg):
    _ask(pg, "one\n" * 40, "two\n" * 40)
    _reply(pg, 0, "again")
    first = "document.querySelector('#thread > .msg')"
    assert pg.evaluate(f"{first}.getBoundingClientRect().bottom") < 0
    pg.click(QUOTE)
    pg.wait_for_function(f"{first}.classList.contains('found') && {first}.getBoundingClientRect().bottom > 0")
    pg.wait_for_function(f"!{first}.classList.contains('found')")


def test_deleting_a_message_takes_its_quotes_along_and_undo_brings_them_back(pg):
    _ask(pg, "one", "two")
    _reply(pg, 1, "why?")
    _do(pg, 0, "Delete")
    _wait(pg, "Answer 1.", "two", "Answer 2.", "why?", "Answer 3.")
    assert _stored(pg)["messages"][3]["reply_to"] == {"index": 0, "excerpt": "Answer 1."}, "the place moves with it"
    _do(pg, 0, "Delete")
    _wait(pg, "two", "Answer 2.", "why?", "Answer 3.")
    assert pg.locator(QUOTE).count() == 0 and "Answer 1." not in str(_stored(pg))
    pg.click(".gone button")
    _wait(pg, "Answer 1.", "two", "Answer 2.", "why?", "Answer 3.")
    assert pg.inner_text(QUOTE) == "Answer 1." and _stored(pg)["messages"][3]["reply_to"]["index"] == 0


def test_an_edited_or_retried_reply_keeps_its_quote_in_every_version(pg):
    _ask(pg, "one")
    _reply(pg, 1, "why?")
    _edit(pg, 2, "how?")
    _wait(pg, "one", "Answer 1.", "how?", "Answer 3.")
    assert _Model.told[-1][-1] == ["user", "> Answer 1.\n\nhow?"] and pg.inner_text(QUOTE) == "Answer 1."
    _edit(pg, 0, "uno")                               # another version of all of it: the quoted message is in the old one
    _wait(pg, "uno", "Answer 4.")
    old = _stored(pg)["messages"][0]["versions"]["tails"][0]
    assert old[2]["reply_to"]["index"] == 1 and old[2]["versions"]["tails"][0][0]["reply_to"]["index"] == 1
    _reopen(pg)
    _wait(pg, "uno", "Answer 4.")
    _go(pg, 0, "prev")
    _wait(pg, "one", "Answer 1.", "how?", "Answer 3.")
    _go(pg, 2, "prev")
    _wait(pg, "one", "Answer 1.", "why?", "Answer 2.")
    assert pg.inner_text(QUOTE) == "Answer 1."
    _ask(pg, "so?")
    assert _Model.told[-1][2] == ["user", "> Answer 1.\n\nwhy?"]


def test_a_queued_reply_keeps_its_quote_and_editing_it_brings_it_back(pg):
    _ask(pg, "one")
    pg.evaluate("setBusy(true)")
    _do(pg, 0, "Reply")
    pg.fill("#in", "later")
    pg.keyboard.press("Enter")
    assert pg.locator(STRIP).count() == 0 and "later" in pg.inner_text("#queue")
    pg.click("#queue [data-q=edit]")
    assert "Replying to yourself: one" in pg.inner_text(STRIP) and pg.input_value("#in") == "later"
    pg.keyboard.press("Enter")
    pg.evaluate("setBusy(false)")
    pg.click("#queue [data-q=now]")
    _wait(pg, "one", "Answer 1.", "later", "Answer 2.")
    assert _Model.told[-1][-1] == ["user", "> one\n\nlater"]


def test_a_reply_to_a_message_that_another_window_deleted_is_sent_and_says_so(open_page):  # noqa: F811
    a = open_page()
    _ask(a, "one", "two")
    b = open_page()
    b.locator("#plist [data-open]").first.click()
    _wait(b, "one", "Answer 1.", "two", "Answer 2.")
    _do(a, 1, "Reply")
    a.fill("#in", "why?")
    _do(b, 1, "Delete")
    _wait(b, "one", "two", "Answer 2.")
    b.evaluate("saving")
    a.keyboard.press("Enter")
    _wait(a, "one", "two", "Answer 2.", "why?", "Answer 3.")
    assert _Model.told[-1][-1] == ["user", "why?"]


def test_the_strip_and_the_quote_fit_a_phone(open_page):  # noqa: F811
    p = open_page(viewport={"width": 360, "height": 740}, has_touch=True)
    _ask(p, "a long question " * 20)
    _reply(p, 0, "short")
    _do(p, 0, "Reply")
    assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
    for sel in (STRIP, QUOTE):
        r = p.locator(sel).bounding_box()
        assert r["x"] >= 0 and r["x"] + r["width"] <= 360 and r["height"] < 45
