# SPDX-License-Identifier: AGPL-3.0-only
"""The message menu on the chat page (brahma/chat_page.py): Copy, Select text, Reply, Edit, Retry and Delete for one message.
What Reply does is in tests/test_chat_replies.py, and the last three in tests/test_chat_versions.py.

It opens from a message's "..." button, a right click, or a long press on a touch screen. The tests run
the real chat page in headless Chrome against stand-in APIs, as tests/test_chat_reactions.py does; without
Chrome or Playwright they skip. The page is served from localhost, a secure context, so the clipboard
API is there; one test takes it away to check the plain-http fallback.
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

BASE = "http://localhost:8765/"
REPLY = "**Yes**, when they are *content*.\n\n- purr\n- knead"
SAVED = {"id": "a" * 16, "title": "Cats", "group": None, "updated": 1, "messages": [
    {"role": "user", "content": "Do cats purr?"},
    {"role": "assistant", "content": REPLY}]}


async def _page(**ctx):
    from playwright.async_api import async_playwright
    PAGE = pages.render("/chat")
    pw = await async_playwright().start()
    b = await pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
    c = await b.new_context(**ctx)
    p = await c.new_page()

    async def api(route):
        r = route.request
        path = r.url.split(BASE, 1)[1].split("?")[0]
        if path == "chat":
            return await route.fulfill(content_type="text/html", body=PAGE)
        if path == "api/chats" and r.method == "POST":
            return await route.fulfill(json={"groups": [], "chats": [], "chat": {"id": "b" * 16, "title": "t"}})
        if path == "api/chats":
            return await route.fulfill(json={"groups": [], "chats": [
                {k: SAVED[k] for k in ("id", "title", "group", "updated")} | {"n": 2}]})
        if path == "api/chats/" + SAVED["id"]:
            return await route.fulfill(json=SAVED)
        if path == "api/info":
            return await route.fulfill(json={"board": "test"})
        return await route.fulfill(status=404, json={"error": "not in this test"})

    await p.route(BASE + "**", api)
    await p.goto(BASE + "chat")
    await p.click(f'[data-open="{SAVED["id"]}"]', force=True)
    await p.wait_for_selector(".msg.asst .rx .mm")
    return pw, b, p


def _run(test, **ctx):
    async def go():
        pw, b, p = await _page(**ctx)
        try:
            await test(p)
        finally:
            await b.close()
            await pw.stop()
    asyncio.run(go())


ITEMS = "[...document.querySelectorAll('.pmenu:not(#pmenu) [role=menuitem]')].map(b => b.textContent)"
FOCUSED = "document.activeElement.textContent"


@needs_chrome
def test_a_right_click_opens_the_menu():
    async def t(p):
        assert await p.locator(".msg .rx .mm").count() == 2, "each message has a ... button"
        assert await p.get_attribute(".msg.asst .mm", "aria-label") == "Message options"
        await p.click(".msg.asst .txt", button="right")
        assert await p.evaluate(ITEMS) == ["Copy", "Select text", "Reply", "Retry", "Delete"]
        assert await p.get_attribute(".msg.asst .mm", "aria-expanded") == "true"
        assert await p.evaluate(FOCUSED) == "Copy"
        await p.keyboard.press("Escape")
        await p.evaluate("""() => {const a = document.createElement('a'); a.href = 'https://example.org'; a.textContent = 'a link';
            document.querySelector('.msg.asst .txt').appendChild(a)}""")
        await p.click(".msg.asst .txt a", button="right")
        assert await p.locator(".pmenu:not(#pmenu)").count() == 0, "a link keeps the browser's own menu"
    _run(t)


@needs_chrome
def test_the_button_opens_it_by_keyboard_and_arrows_and_escape_work():
    async def t(p):
        await p.focus(".msg.asst .mm")
        await p.keyboard.press("Enter")
        assert await p.evaluate(ITEMS) == ["Copy", "Select text", "Reply", "Retry", "Delete"]
        assert await p.evaluate(FOCUSED) == "Copy"
        await p.keyboard.press("ArrowDown")
        assert await p.evaluate(FOCUSED) == "Select text"
        await p.keyboard.press("ArrowUp")
        await p.keyboard.press("ArrowUp")
        assert await p.evaluate(FOCUSED) == "Delete", "the arrows wrap around"
        await p.keyboard.press("Escape")
        assert await p.locator(".pmenu:not(#pmenu)").count() == 0
        assert await p.evaluate("document.activeElement === document.querySelector('.msg.asst .mm')"), \
            "Escape gives focus back to the ... button"
        assert await p.get_attribute(".msg.asst .mm", "aria-expanded") == "false"
        await p.keyboard.press("Enter")
        await p.keyboard.press("ArrowDown")
        await p.keyboard.press("Enter")                       # Select text, by keyboard
        assert await p.evaluate("document.activeElement === document.querySelector('.msg.asst .mm')"), \
            "choosing an item gives focus back to the ... button"
        assert await p.evaluate("getSelection().toString().length") > 0, "and keeps the selection"
        await p.click(".msg.asst .mm")
        await p.click(".msg.asst .mm")
        assert await p.locator(".pmenu:not(#pmenu)").count() == 0, "the button toggles the menu"
    _run(t)


@needs_chrome
def test_copy_puts_the_markdown_source_on_the_clipboard():
    async def t(p):
        await p.click(".msg.asst .txt", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Copy")
        await p.wait_for_selector(".msg.asst .mmnote")
        assert await p.text_content(".msg.asst .mmnote") == "Copied"
        assert await p.evaluate("navigator.clipboard.readText()") == REPLY, "the source, not the rendered text"
        await p.click(".msg.user .b", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Copy")
        await p.wait_for_selector(".msg.user .mmnote")
        assert await p.evaluate("navigator.clipboard.readText()") == "Do cats purr?"
        await p.wait_for_function("!document.querySelector('.mmnote')")      # the note goes away on its own
        await p.wait_for_function("!document.querySelector('.mmnote')")
        await p.evaluate("busy = true")                         # the last reply is still being written
        await p.evaluate("navigator.clipboard.writeText('kept')")
        await p.click(".msg.asst .txt", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Copy")
        await p.wait_for_selector(".msg.asst .mmnote")
        assert await p.text_content(".msg.asst .mmnote") == "Still writing…"
        assert await p.evaluate("navigator.clipboard.readText()") == "kept", "the clipboard is left alone"
    _run(t, permissions=["clipboard-read", "clipboard-write"])


@needs_chrome
def test_copy_without_the_clipboard_api_falls_back():
    async def t(p):
        await p.evaluate("""() => {Object.defineProperty(navigator, 'clipboard', {value: undefined});
            window.copied = null; document.execCommand = cmd => {
                if (cmd !== 'copy') return false; window.copied = document.activeElement.value; return true}}""")
        await p.click(".msg.asst .txt", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Copy")
        await p.wait_for_selector(".msg.asst .mmnote")
        assert await p.evaluate("window.copied") == REPLY
        assert await p.text_content(".msg.asst .mmnote") == "Copied"
        assert await p.locator("body > textarea").count() == 0, "the helper textarea is removed"
    _run(t)


@needs_chrome
def test_select_text_selects_exactly_that_message():
    async def t(p):
        await p.click(".msg.asst .txt", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Select text")
        got = await p.evaluate("""() => {const s = getSelection(), r = s.getRangeAt(0), el = document.querySelector('.msg.asst .txt');
            return [s.toString() === r.toString(), r.toString() === el.textContent,
                    r.startContainer === el && r.endContainer === el, r.endOffset === el.childNodes.length]}""")
        assert got == [True, True, True, True]
        await p.click(".msg.user .b", button="right")
        await p.click(".pmenu:not(#pmenu) >> text=Select text")
        assert await p.evaluate("getSelection().toString()") == "Do cats purr?"
    _run(t)


FIRE = """([sel, how]) => {const el = document.querySelector(sel), r = el.getBoundingClientRect();
    const at = (x, y) => new Touch({identifier: 1, target: el, clientX: x, clientY: y});
    const t = at(r.x + 5, r.y + 5);
    el.dispatchEvent(new TouchEvent('touchstart', {touches: [t], targetTouches: [t], bubbles: true}));
    if (how === 'scroll') {const s = document.querySelector('#scroll'); s.scrollTop += 200; s.dispatchEvent(new Event('scroll'))}
    if (how === 'move') {const m = at(r.x + 5, r.y + 40);
        el.dispatchEvent(new TouchEvent('touchmove', {touches: [m], targetTouches: [m], bubbles: true}))}
    if (how === 'lift') el.dispatchEvent(new TouchEvent('touchend', {touches: [], bubbles: true}))}"""


@needs_chrome
def test_a_long_press_opens_the_menu_and_a_scroll_or_move_does_not():
    async def t(p):
        await p.evaluate("document.querySelector('#thread').style.paddingBottom = '3000px'")
        for how in ("scroll", "move", "lift"):
            await p.evaluate(FIRE, [".msg.user .b", how])
            await asyncio.sleep(0.7)
            assert await p.locator(".pmenu:not(#pmenu)").count() == 0, f"a touch that does '{how}' opens nothing"
        await p.evaluate("""() => {const i = document.createElement('img'); i.alt = 'a picture'; i.width = i.height = 40;
            document.querySelector('.msg.asst .txt').appendChild(i)}""")
        await p.evaluate(FIRE, [".msg.asst .txt img", "hold"])
        await asyncio.sleep(0.7)
        assert await p.locator(".pmenu:not(#pmenu)").count() == 0, "a long press on a picture keeps the phone's own menu"
        await p.evaluate(FIRE, [".msg.user .b", "hold"])
        await asyncio.sleep(0.2)
        assert await p.locator(".pmenu:not(#pmenu)").count() == 0, "not before the press is long enough"
        await asyncio.sleep(0.5)
        assert await p.evaluate(ITEMS) == ["Copy", "Select text", "Reply", "Edit", "Retry", "Delete"]
        assert await p.get_attribute(".msg.user .mm", "aria-expanded") == "true", "the user message's menu"
    _run(t, has_touch=True)
