# SPDX-License-Identifier: AGPL-3.0-only
"""Settings is a view of the chat page, beside the chats pane: one click on the cog opens it, every link to
/settings lands there, and the chat it covers goes on. Real pages in headless Chrome on test_chat_agents's stub node."""
import re

import pytest
from brahma import pages
from test_chat_agents import idle, say, web  # noqa: F401  (web is a fixture)

SECTIONS = ["dm", "svoicesec", "scam", "ph", "mb", "lan", "apps", "agents", "import", "know", "devs", "caps"]
path = "location.pathname+location.hash"


def test_one_click_opens_every_setting_beside_the_chats(web):  # noqa: F811
    node, go = web
    node.chats["a" * 16] = {"title": "Boats", "messages": [{"role": "user", "content": "about boats"}]}
    pg = go()
    pg.click("#cog")
    assert pg.is_visible("#pane") and pg.is_visible("#settings") and not pg.is_visible("#in")
    for s in SECTIONS:
        assert pg.is_visible(f"#{s}") or s == "caps", s
    assert pg.evaluate(path) == "/settings" and pg.get_attribute("#cog", "aria-current") == "page"
    assert pg.locator("#settings a[href='/settings']").count() == 0        # no second Settings behind it
    pg.click(".pc .ct >> text=Boats")                                      # the pane works from here
    pg.wait_for_selector(".msg.user >> text=about boats")
    assert not pg.is_visible("#settings") and pg.evaluate(path) == "/chat"
    pg.go_back()
    assert pg.is_visible("#settings")
    pg.go_forward()
    assert pg.is_visible(".msg.user")                                      # the same chat, never loaded again
    pg.click("#cog")
    pg.click("#new")
    assert pg.is_visible("#in") and not pg.is_visible("#settings")
    for close in (lambda: pg.click("#sclose"), lambda: pg.keyboard.press("Escape")):
        pg.click("#cog")
        close()
        assert pg.is_visible("#in") and pg.evaluate("document.activeElement.id") == "cog"


def test_a_link_to_a_section_opens_settings_there_and_a_reload_keeps_it(web):  # noqa: F811
    _, go = web
    pg = go()
    pg.set_viewport_size({"width": 1280, "height": 600})
    top = "document.getElementById('{}').getBoundingClientRect().top"
    pg.evaluate("bringHTML; thread.innerHTML='<a id=t href=\"/settings#lan\">x</a>'")
    pg.click("#t")
    assert pg.evaluate(path) == "/settings#lan" and abs(pg.evaluate(top.format("lan"))) < 80
    pg.reload()
    pg.wait_for_function(f"Math.abs({top.format('lan')})<80")
    assert pg.is_visible("#pane") and pg.is_visible("#settings")
    other = go("/settings#import-claude")
    other.wait_for_selector("#import-pick")


def test_a_reply_goes_on_while_settings_is_open(web):  # noqa: F811
    _, go = web
    pg = go(tools=False)
    say(pg, "hello")
    pg.click("#cog")
    idle(pg)
    pg.click("#sclose")
    assert "plain" in pg.text_content(".msg.asst .txt")


def test_switching_a_capability_loads_the_page_again_on_the_same_chat(web):  # noqa: F811
    node, go = web
    node.chats["a" * 16] = {"title": "Boats", "messages": [{"role": "user", "content": "about boats"}]}
    pg = go()
    caps = {"capabilities": [{"id": "perception", "title": "Camera and voice", "summary": "", "builtin": True, "enabled": True, "parts": []}]}
    pg.route("**/api/capabilities", lambda r: r.fulfill(json=caps))
    pg.click(".pc .ct >> text=Boats")
    pg.wait_for_selector(".msg.user")
    pg.fill("#in", "half a thought")
    pg.click("#cog")
    with pg.expect_navigation():
        pg.click(".sw[data-ref=perception]")
    assert pg.is_visible("#settings")
    pg.click("#sclose")
    pg.wait_for_selector(".msg.user >> text=about boats")
    assert pg.input_value("#in") == "half a thought"


@pytest.mark.parametrize("who", ["phone", "member"])
def test_a_phone_and_a_member_have_the_chats_own_settings_only(web, who):  # noqa: F811
    import json

    from brahma import _native
    _, go = web
    f = pages.facts("/chat", {"role": "member"} if who == "member" else None, phone=who == "phone")
    html = _native.render_page("/chat", json.dumps({"facts": f}))[2].decode()
    pg = go()
    pg.route(re.compile(r"/chat$"), lambda r: r.fulfill(body=html, content_type="text/html"))
    pg.set_viewport_size({"width": 390, "height": 844})
    pg.reload()
    pg.click("#popen")
    pg.click("#cog")
    assert pg.is_visible("#settings") and pg.is_visible("#sh-look") and pg.is_visible("#smodel")
    assert pg.evaluate(path) == "/chat" and pg.locator("#dm, #mb, #caps").count() == 0
    assert not pg.is_visible("#pane") and pg.evaluate("document.documentElement.scrollWidth<=innerWidth")
    pg.click("#sclose")
    assert pg.is_visible("#in")
