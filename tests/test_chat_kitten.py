# SPDX-License-Identifier: AGPL-3.0-only
"""The kitten on top of the chat's prompt bar (native/dataplane/src/pages/kitten.js): asleep while nothing
runs, playing while a reply is on its way, and never over the chat's text. The real page runs in headless
Chrome against stand-in APIs, as in tests/test_chat_message_menu.py; without Chrome or Playwright these skip.
"""
import asyncio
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
POSE = "document.querySelector('.kit').dataset.pose"
SHIFT = "new DOMMatrix(getComputedStyle(document.querySelector('.kit')).transform).m41"


def _run(test, **ctx):
    """Runs test(page, reply): /api/chat answers once `reply` is set."""
    async def go():
        from playwright.async_api import async_playwright
        html, reply, errors = pages.render("/chat"), asyncio.Event(), []

        async def api(route):
            path = route.request.url.split(BASE, 1)[1].split("?")[0]
            if path == "chat":
                return await route.fulfill(content_type="text/html", body=html)
            if path == "api/info":
                return await route.fulfill(json={"model": "Test", "nodes": 1})
            if path == "api/chats":
                return await route.fulfill(json={"groups": [], "chats": [], "chat": {"id": "b" * 16, "title": "t"}})
            if path == "api/chat":
                await reply.wait()
                return await route.fulfill(content_type="text/event-stream",
                                           body='data: {"type":"token","text":"Purr.","ms":1}\n\n'
                                                'data: {"type":"done","fixed":true}\n\n')
            return await route.fulfill(status=404, json={"error": "not in this test"})

        async with async_playwright() as pw:
            b = await pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
            p = await (await b.new_context(**ctx)).new_page()
            p.on("pageerror", lambda e: errors.append(str(e)))
            await p.route(BASE + "**", api)
            await p.goto(BASE + "chat")
            await p.wait_for_selector(".empty")
            try:
                await test(p, reply)
            finally:
                reply.set()
                await b.close()
        assert not errors
    asyncio.run(go())


async def _ask(p):
    await p.fill("#in", "Do cats purr?")
    await p.press("#in", "Enter")
    await p.wait_for_function("busy")


@needs_chrome
def test_it_sleeps_plays_while_a_reply_is_written_and_goes_back_to_sleep():
    async def t(p, reply):
        assert await p.evaluate(POSE) == "nap"
        spot = await p.evaluate(SHIFT)
        await _ask(p)
        for pose in ("crouch", "walk", "pounce"):
            await p.wait_for_function(f"{POSE}==='{pose}'", timeout=10000)
        reply.set()
        await p.wait_for_function("!busy")
        assert await p.evaluate(POSE) != "nap", "the chase under way ends first"
        await p.wait_for_function(f"{POSE}==='nap'", timeout=20000)
        assert abs(await p.evaluate(SHIFT) - spot) < 1, "and it is back at its spot"
        assert await p.evaluate("[...document.querySelectorAll('.ktoy')].every(t=>t.style.opacity==='0')")
    _run(t)


@needs_chrome
@pytest.mark.parametrize("size", [(1280, 800), (390, 844)])
def test_its_strip_is_above_the_bar_and_below_the_text(size):
    async def t(p, reply):
        async def free():
            return await p.evaluate("""() => {const r = q => document.querySelector(q).getBoundingClientRect(), s = r('.kstage');
                return s.height > 0 && s.top >= r('#scroll').bottom && Math.abs(s.bottom - r('.composer').top) <= 1.5
                  && getComputedStyle(document.querySelector('.kstage')).pointerEvents === 'none'
                  && document.documentElement.scrollWidth <= innerWidth}""")
        assert await free(), "an empty chat"
        await _ask(p)
        assert await free(), "a chat with messages"
        await p.click("#cplus")
        assert await p.evaluate("""() => {const r = document.querySelector('#cmenu').getBoundingClientRect();
            return !!document.elementFromPoint(r.left + 20, r.bottom - 12).closest('#cmenu')}"""), "a menu opens over it"
    _run(t, viewport={"width": size[0], "height": size[1]})


@needs_chrome
def test_it_leaves_when_a_phones_keyboard_takes_the_room_and_comes_back():
    async def t(p, reply):
        await _ask(p)
        await p.set_viewport_size({"width": 390, "height": 420})
        assert await p.evaluate("document.querySelector('.kstage').offsetHeight") == 0
        await p.set_viewport_size({"width": 390, "height": 844})
        await p.wait_for_function(f"{POSE}==='walk'", timeout=10000)
        reply.set()
        await p.wait_for_function(f"{POSE}==='nap'", timeout=20000)
    _run(t, viewport={"width": 390, "height": 844})


@needs_chrome
def test_reduced_motion_shows_still_pictures():
    async def t(p, reply):
        moving = "document.querySelector('.kstage').getAnimations({subtree:true}).filter(a=>a.playState==='running').length"
        letters = "[...document.querySelectorAll('.kz')].map(z=>getComputedStyle(z).opacity)"
        assert await p.evaluate(POSE) == "nap" and await p.evaluate(moving) == 0
        assert await p.evaluate(letters) == ["0.8", "0.8"]
        await _ask(p)
        await p.wait_for_timeout(1500)
        assert await p.evaluate(POSE) == "sit" and await p.evaluate(moving) == 0
        assert await p.evaluate(letters) == ["0", "0"], "no z while it is awake"
        reply.set()
        await p.wait_for_function(f"{POSE}==='nap'")
    _run(t, reduced_motion="reduce")
