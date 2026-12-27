# SPDX-License-Identifier: AGPL-3.0-only
"""Reactions on chat messages (like, love, dislike), and that messages stay still under the pointer.

The store keeps one known reaction per message (native/dataplane/src/chats.rs). The page tests run the real chat page in
headless Chrome against stand-in APIs, and check that what the model is sent has no reactions;
without Chrome or Playwright they skip.
"""
import asyncio
import json
import shutil

import pytest

from brahma import pages

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
try:
    import playwright.async_api  # noqa: F401
    HAVE_PW = True
except ImportError:
    HAVE_PW = False
needs_chrome = pytest.mark.skipif(not (CHROME and HAVE_PW), reason="needs google-chrome and playwright")

SAVED = {"id": "a" * 16, "title": "Cats", "group": None, "updated": 1, "messages": [
    {"role": "user", "content": "Do cats purr?"},
    {"role": "assistant", "content": "Yes, when they are content.", "reaction": "love"}]}


async def _page(saves, asks=None):
    from playwright.async_api import async_playwright
    PAGE = pages.render("/chat")
    pw = await async_playwright().start()
    b = await pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
    p = await b.new_page()

    async def api(route):
        r = route.request
        path = r.url.split("brahma.test/", 1)[1].split("?")[0]
        if path == "chat":
            return await route.fulfill(content_type="text/html", body=PAGE)
        if path == "api/chats" and r.method == "POST":
            body = json.loads(r.post_data)
            saves.append(body)
            return await route.fulfill(json={"groups": [], "chats": [], "chat": {"id": "b" * 16, "title": "t"}})
        if path == "api/chats":
            return await route.fulfill(json={"groups": [], "chats": [
                {k: SAVED[k] for k in ("id", "title", "group", "updated")} | {"n": 2}]})
        if path == "api/chats/" + SAVED["id"]:
            return await route.fulfill(json=SAVED)
        if path == "api/chat":
            if asks is not None:
                asks.append(json.loads(r.post_data))
            ev = [{"type": "token", "text": "Purr.", "ms": 5}, {"type": "done", "new_tokens": 1}]
            return await route.fulfill(content_type="text/event-stream",
                                       body="".join(f"data: {json.dumps(e)}\n\n" for e in ev))
        if path == "api/info":
            return await route.fulfill(json={"board": "test"})
        return await route.fulfill(status=404, json={"error": "not in this test"})

    await p.route("http://brahma.test/**", api)
    await p.goto("http://brahma.test/chat")
    return pw, b, p


def _run(coro):
    return asyncio.run(coro)


@needs_chrome
def test_react_to_a_new_reply_and_it_is_saved():
    async def go():
        saves, asks = [], []
        pw, b, p = await _page(saves, asks)
        try:
            await p.fill("#in", "Do cats purr?")
            await p.keyboard.press("Enter")
            await p.wait_for_function("document.querySelector('.msg.asst .txt').textContent.includes('Purr.')")
            await p.wait_for_function("!document.querySelector('#send svg rect')")      # the reply is done
            bars = p.locator("#thread > .msg > .rx")
            assert await bars.count() == 2, "both the question and the reply get a reaction bar"
            await p.hover(".msg.asst")
            await p.click(".msg.asst .rx [data-rx=like]")
            assert await p.get_attribute(".msg.asst .rx [data-rx=like]", "aria-pressed") == "true"
            assert "set" in await p.get_attribute(".msg.asst .rx", "class"), "a chosen reaction stays shown"
            await asyncio.sleep(0.3)
            last = [s for s in saves if s["op"] == "save"][-1]["messages"]
            assert last[1] == {"role": "assistant", "content": "Purr.", "reaction": "like"}
            await p.click(".msg.asst .rx [data-rx=dislike]")           # another reaction replaces it
            await p.click(".msg.asst .rx [data-rx=dislike]")           # the same one again clears it
            await asyncio.sleep(0.3)
            last = [s for s in saves if s["op"] == "save"][-1]["messages"]
            assert "reaction" not in last[1]
            assert await p.get_attribute(".msg.asst .rx", "class") == "rx"
            await p.click(".msg.user .rx [data-rx=love]")
            await p.fill("#in", "And dogs?")
            await p.keyboard.press("Enter")
            await p.wait_for_function("document.querySelectorAll('.msg.asst').length===2 && !document.querySelector('#send svg rect')")
            assert len(asks) == 2 and asks[1]["messages"][0]["content"] == "Do cats purr?"
            assert all(set(m) == {"role", "content"} for a in asks for m in a["messages"]), \
                "reactions stay in the saved chat; the model only gets role and content"
        finally:
            await b.close()
            await pw.stop()
    _run(go())


@needs_chrome
def test_a_reopened_chat_shows_its_reactions():
    async def go():
        saves = []
        pw, b, p = await _page(saves)
        try:
            await p.click(f'[data-open="{SAVED["id"]}"]', force=True)
            await p.wait_for_selector(".msg.asst .rx.set")
            assert await p.get_attribute(".msg.asst .rx [data-rx=love]", "aria-pressed") == "true"
            assert await p.get_attribute(".msg.user .rx", "class") == "rx"
        finally:
            await b.close()
            await pw.stop()
    _run(go())


@needs_chrome
def test_message_text_stays_still_when_the_mouse_moves_over_it():
    async def go():
        saves = []
        pw, b, p = await _page(saves)
        try:
            await p.click(f'[data-open="{SAVED["id"]}"]', force=True)
            await p.wait_for_selector(".msg.asst .rx.set")
            for sel in (".msg.user .b", ".msg.asst .txt"):
                box = await p.locator(sel).bounding_box()
                for i in range(12):
                    await p.mouse.move(box["x"] + 5 + 3 * i, box["y"] + 5 + i % 3)
                    await asyncio.sleep(0.02)
                    assert await p.locator(sel).bounding_box() == box, f"{sel} moved under the pointer"
        finally:
            await b.close()
            await pw.stop()
    _run(go())
