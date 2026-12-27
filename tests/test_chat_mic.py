# SPDX-License-Identifier: AGPL-3.0-only
"""Browser microphone fallback in chat (docs/voice.md).

When the node's listen reply says the browser must capture the microphone, an insecure page
or a denied permission keeps the orb and explains how to type instead. Like
tests/test_chat_reactions.py, these tests run the real page in headless Chromium and skip
without Chrome or Playwright.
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


async def _page(secure=False):
    from playwright.async_api import async_playwright
    PAGE = pages.render("/chat")
    pw = await async_playwright().start()
    args = ["--no-sandbox"]
    if secure:
        args.append("--unsafely-treat-insecure-origin-as-secure=http://brahma.test")
    b = await pw.chromium.launch(executable_path=CHROME, headless=True, args=args)
    p = await b.new_page()
    if secure:
        await p.add_init_script("""
Object.defineProperty(window, 'isSecureContext', {configurable: true, get: () => true});
const md = {getUserMedia: () => Promise.reject(Object.assign(new Error('denied'), {name: 'NotAllowedError'}))};
Object.defineProperty(navigator, 'mediaDevices', {configurable: true, get: () => md});
""")
    else:
        await p.add_init_script(
            "Object.defineProperty(window,'isSecureContext',{configurable:true,get:()=>false})")
    listens = []

    async def api(route):
        r = route.request
        path = r.url.split("brahma.test/", 1)[1].split("?")[0]
        if path == "chat":
            return await route.fulfill(content_type="text/html", body=PAGE)
        if path == "api/senses/listen":
            body = json.loads(r.post_data or "{}")
            listens.append(body)
            if body.get("on"):
                return await route.fulfill(json={"listening": True, "paused": False,
                                                 "source": "browser", "engine": "test"})
            return await route.fulfill(json={"listening": False, "paused": False, "source": "browser"})
        if path == "api/chats" and r.method == "POST":
            return await route.fulfill(json={"groups": [], "chats": [],
                                             "chat": {"id": "b" * 16, "title": "t"}})
        if path == "api/chats":
            return await route.fulfill(json={"groups": [], "chats": []})
        if path == "api/info":
            return await route.fulfill(json={"board": "test"})
        if path == "api/senses/events":
            return await route.fulfill(content_type="text/event-stream", body="")
        if path == "api/senses/page_closed":
            return await route.fulfill(status=204)
        return await route.fulfill(status=404, json={"error": "not in this test"})

    await p.route("http://brahma.test/**", api)
    await p.goto("http://brahma.test/chat")
    return pw, b, p, listens


async def _fallback(p, reason):
    await p.wait_for_function("""reason => {
        const f = document.querySelector('#firstrun');
        const d = document.querySelector('#vdock');
        return f && f.textContent.includes(reason) && d && getComputedStyle(d).display !== 'none'
            && d.textContent.includes(reason) && document.activeElement === document.querySelector('#in');
    }""", arg=reason)
    card = await p.locator("#firstrun").inner_text()
    heading = await p.locator(".empty h1").inner_text()
    assert reason in card
    assert "Talk to Brahma" not in heading and "Type" in heading, "the heading stops promising voice"
    assert await p.locator("#micind").is_visible(), "the composer's mic stays visible"
    body = await p.locator("body").inner_text()
    assert "undefined is not an object" not in body
    assert "TypeError" not in body
    return card


def _run(coro):
    return asyncio.run(coro)


@needs_chrome
def test_insecure_browser_capture_explains_typing_fallback():
    async def go():
        pw, b, p, listens = await _page()
        try:
            await p.click("#orb2")
            card = await _fallback(p, "Voice needs a secure page.")
            assert "https://brahma.test" in card
            assert "http://localhost:8000" in card, "the explanation carries the port"
        finally:
            await b.close()
            await pw.stop()
    _run(go())


@needs_chrome
def test_secure_browser_capture_permission_denied_explains_typing_fallback():
    async def go():
        pw, b, p, listens = await _page(secure=True)
        try:
            await p.click("#orb2")
            await _fallback(p, "Permission denied: allow the microphone for this site in the browser's settings.")
        finally:
            await b.close()
            await pw.stop()
    _run(go())
