# SPDX-License-Identifier: AGPL-3.0-only
"""Settings is a view of the chat page, beside the chats pane: one click on the cog opens it, every link to
/settings lands there, and the chat it covers goes on. Real pages in headless Chrome on test_chat_agents's stub node."""
import re

import pytest
from brahma import pages
from test_chat_agents import idle, say, web  # noqa: F401  (web is a fixture)

SECTIONS = ["dm", "svoicesec", "scam", "ph", "mb", "lan", "apps", "agents", "import", "know", "devs", "upd", "caps"]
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
    pg.wait_for_selector("#smodel :visible")  # the models arrive a moment after the view opens
    assert pg.is_visible("#settings") and pg.is_visible("#sh-look")
    assert pg.evaluate(path) == "/chat" and pg.locator("#dm, #mb, #caps").count() == 0
    assert not pg.is_visible("#pane") and pg.evaluate("document.documentElement.scrollWidth<=innerWidth")
    pg.click("#sclose")
    assert pg.is_visible("#in")


def test_each_model_shows_its_lights_what_it_is_good_at_and_its_leaderboard_page(web):  # noqa: F811
    from brahma import model_about
    _, go = web
    m = {"ram_gb": 12, "fit": "ram", "short_gb": 0, "running": False, "active": False}
    a = {"ram_gb": 21, "fit": "ram", "short_gb": 0, "hosted": True, "disk_gb": 20, "disk_ok": True}
    listing = {"profile": {"ram_gb": 32, "disk_free_gb": 200}, "linked": [{"node_id": 2}], "mesh_ram_gb": 96, "can_switch": True,
               "models": [{**m, "id": "a", "name": "Active", "active": True, "running": True, "about": model_about.about("minicpm5-15b")},
                          {**m, "id": "b", "name": "Kept", "about": None},
                          {**m, "id": "c", "name": "Both", "running": True, "fit": "mesh", "about": None}],
               "available": [{**a, "key": "qwen3", "name": "New", "about": model_about.about("qwen3")},
                             {**a, "key": "ergo", "name": "Huge", "fit": "assist", "short_gb": 500, "about": model_about.about("ergo")}]}
    pg = go()
    pg.route("**/api/models", lambda r: r.fulfill(json=listing))
    pg.click("#cog")
    pg.wait_for_selector("#dm-body .part")
    row = lambda name: pg.locator("#dm-body .part", has=pg.locator(f"h3:has-text('{name}')"))  # noqa: E731
    lights = lambda name: [(e.get_attribute("class"), e.evaluate("e=>e.parentElement.textContent"))  # noqa: E731
                           for e in row(name).locator(".led").all()]
    assert lights("Active") == [("led on", "Downloaded and active")]
    assert lights("Kept") == [("led here", "Downloaded, not active")]
    assert lights("Both") == [("led on", "Downloaded and active"), ("led split", "Runs split across this device and 1 linked device")]
    assert lights("New") == [("led ", "Not downloaded")]
    assert lights("Huge") == [("led ", "Not downloaded"), ("led split", "Will run split, once you link more devices")]
    glow = "e=>[getComputedStyle(e).animationName,getComputedStyle(e).boxShadow!=='none']"
    on, kept = row("Active").locator(".led"), row("Kept").locator(".led")
    assert on.evaluate(glow) == ["led", True] and kept.evaluate(glow) == ["none", False]
    pg.emulate_media(reduced_motion="reduce")
    assert on.evaluate(glow) == ["none", True]                             # it still glows, without moving
    assert model_about.ABOUT["qwen3"]["good"] in row("New").text_content()
    link = row("New").get_by_role("link", name="New on the leaderboard")
    assert link.get_attribute("href") == "https://mybrahma.com/m/qwen3" and link.get_attribute("target") == "_blank"
    assert row("Kept").locator(".lb").count() == 0                         # not a catalog model: no page to open
    pg.set_viewport_size({"width": 390, "height": 844})
    assert pg.evaluate("document.documentElement.scrollWidth<=innerWidth")


def test_the_switch_for_updates_says_what_happens_and_stays_as_it_was_if_the_node_refuses(web):  # noqa: F811
    _, go = web
    pg, node = go(), {"on": True, "version": "0.7.4000b", "how": "app"}
    sent = []

    def api(r):
        if r.request.method == "POST":
            sent.append(r.request.post_data_json)
            if len(sent) == 3:
                return r.fulfill(status=500, json={"message": "the disk is full"})
            node.update(sent[-1])
        return r.fulfill(json=node)
    pg.route("**/api/updates", api)
    pg.click("#cog")
    sw, how = pg.locator("#upd-on"), pg.locator("#upd-how")
    pg.wait_for_selector("#upd-on[aria-checked=true]")
    assert "0.7.4000b" in how.text_content()
    on = how.text_content()
    sw.click()
    pg.wait_for_selector("#upd-on[aria-checked=false]")
    assert how.text_content() != on
    sw.click()
    pg.wait_for_selector("#upd-on[aria-checked=true]")
    sw.click()                                                             # refused
    pg.wait_for_selector("#upd-err >> text=the disk is full")
    assert sw.get_attribute("aria-checked") == "true" and sent == [{"on": False}, {"on": True}, {"on": False}]
    node["how"] = "app_offers"                                             # a Linux package: nothing to switch
    pg.reload()
    pg.wait_for_function("document.getElementById('upd-how').textContent.includes('0.7.4000b')")
    assert not sw.is_visible()


def test_a_model_that_needs_the_linked_computers_says_which_restart(web):  # noqa: F811
    _, go = web
    m = {"ram_gb": 12, "short_gb": 0, "running": False, "active": False, "about": None}
    listing = {"profile": {"ram_gb": 16, "disk_free_gb": 200}, "mesh_ram_gb": 88, "can_switch": True, "available": [], "active": "a",
               "linked": [{"node_id": 12602, "title": "Io (12602)"}, {"node_id": 20482, "title": "Studio (20482)"}],
               "models": [{**m, "id": "a", "name": "Small", "fit": "ram", "active": True, "running": True},
                          {**m, "id": "b", "name": "Big", "fit": "mesh", "ram_gb": 60}, {**m, "id": "c", "name": "Other", "fit": "ram"}]}
    why = "Big needs more than one of your computers, and not enough of them can run it now. Io (12602) didn't answer. No model was changed."
    pg = go()
    pg.route("**/api/models", lambda r: r.fulfill(json=listing))
    pg.route("**/api/models/switch", lambda r: r.fulfill(status=409, json={"error": why}))
    pg.click("#model")
    pg.click("#mmenu [data-model='c']")
    assert "more than one of your computers" not in pg.text_content("#mmenu .mconf")
    pg.click("#mmenu [data-model='b']")
    said = "This model needs more than one of your computers, so Io (12602) and Studio (20482) switch to it and restart too."
    assert said in pg.text_content("#mmenu .mconf")
    pg.click("#mmenu [data-mgo]")
    pg.wait_for_selector("#mmenu [role=alert]")
    assert why in pg.text_content("#mmenu [role=alert]")
    pg.keyboard.press("Escape")
    pg.click("#cog")
    pg.click("#dm-body .dm-use[data-id='b']")
    assert "these switch to it and restart too: Io (12602), Studio (20482)." in pg.text_content("dialog[open]")
