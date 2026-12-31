# SPDX-License-Identifier: AGPL-3.0-only
"""The chat's Brahma Code button: shown only in the desktop app, whose window says which address opens the
coding agent (desktop/src-tauri/src/lib.rs, CODE_LINK). In a browser and on a phone there is none. The real page
runs in headless Chrome, as in tests/test_chat_kitten.py; without Chrome or Playwright these skip.
"""
import re

import pytest

from brahma import pages
from test_chat_kitten import BASE, CHROME, needs_chrome
from test_desktop import DESKTOP


def _link():
    return re.search(r'const CODE_LINK: &str = "([^"]+)"', (DESKTOP / "src-tauri/src/lib.rs").read_text()).group(1)


@needs_chrome
@pytest.mark.parametrize("app", [True, False])
def test_the_button_is_the_apps_only_and_goes_to_its_address(app):
    from playwright.sync_api import sync_playwright
    link, went = _link(), []
    with sync_playwright() as pw:
        b = pw.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
        p = b.new_page()
        if app:
            p.add_init_script(f"window.__BRAHMA_CODE__='{link}'")
        p.route(BASE + "**", lambda r: r.fulfill(content_type="text/html", body=pages.render("/chat"))
                if r.request.url == BASE + "chat" else r.fulfill(status=404, json={"error": "not in this test"}))
        p.goto(BASE + "chat")
        p.wait_for_selector(".empty")
        assert p.locator("#codeopen").is_visible() is app
        if app:
            cdp = p.context.new_cdp_session(p)
            cdp.on("Page.frameRequestedNavigation", lambda e: went.append(e["url"]))
            cdp.send("Page.enable")
            p.click("#codeopen")
            p.wait_for_timeout(300)
            assert went == [link] and p.url == BASE + "chat"
        b.close()
