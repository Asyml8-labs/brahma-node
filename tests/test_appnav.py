# SPDX-License-Identifier: AGPL-3.0-only
"""The node's owner pages share one nav and wear the Brahma stylebook (native/dataplane/src/pages.rs;
its own tests check the tokens' contrast and the nav's order there)."""
import pathlib
import re

from brahma import _native, pages

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAV = ["/chat", "/settings", "/viz", "/network", "/explore", "/graph", "/marketplace", "/operator", "/"]


def _pages():
    return {p: pages.render(p.split("#")[0]) for p in
            ("/viz", "/network", "/explore", "/graph", "/marketplace", "/connectors#/marketplace",
             "/operator", "/")}


def test_every_owner_page_links_the_same_pages_in_the_same_order():
    for path, html in _pages().items():
        assert "<!--APPNAV-->" not in html and "/*APPNAV_CSS*/" not in html, path
        nav = re.search(r'<ul class="appnav">(.*?)</ul>', html, re.S)
        assert nav, f"{path} has no shared nav"
        assert re.findall(r'href="([^"]*)"', nav.group(1)) == NAV, path
        current = path.split("#")[-1] if "#" in path else path
        assert re.findall(r'href="([^"]*)" aria-current="page"', nav.group(1)) == [current], path


def test_the_chat_lists_the_same_pages_under_settings():
    chat = pages.render("/chat")
    links = re.search(r'<div class="links">(.*?)</div>', chat, re.S)
    assert re.findall(r'href="([^"]*)"', links.group(1)) == [p for p in NAV if p not in ("/chat", "/settings")]
    assert "<!--OWNER_LINKS-->" not in chat


def test_network_page_uses_the_stylebook_tokens_in_both_themes():
    page = pages.render("/network")
    for token in ("--bg:#faf9f5", "--panel:#ffffff", "--fg:#28261f", "--mut:#6f6c62", "--line:#e7e4da",   # light app-*
                  "--bg:#262624", "--panel:#30302e", "--fg:#ecebe4", "--mut:#a3a197", "--line:#3d3d3a",   # dark app-*
                  "--accent:#7c4f2c", "--accent:#c8905f", "--focus:#2c6482"):
        assert token in page, token
    assert ":root[data-theme=\"dark\"]" in page and "brahma.theme" in page
    for old in ("#03060d", "rgba(140,170,230", "backdrop-filter", "box-shadow"):
        assert old not in page, old
    assert "theme,kinds" in page and "setTheme" in page        # the globe draws in the page's colours


def test_globe_draws_flat_with_a_theme_and_unchanged_without():
    js = _native.page_file("/netmap/globe.js")[1].decode()
    assert "TH = opts.theme || null" in js and "setTheme:" in js
    assert '"#0b1426"' in js and "rgba(80,150,255,0.30)" in js     # the night sky is still the default
    assert "hidden or not laid out yet" in js                    # a hidden canvas draws nothing, no error


def test_every_owner_page_wears_the_stylebook_theme():
    head = re.search(r"<script>try\{const t=localStorage.*?<meta name=\"theme-color\"[^>]*dark\)\">",
                     pages.render("/viz"), re.S).group(0)
    for path, html in {**_pages(), "/chat": pages.render("/chat")}.items():
        if path == "/network":
            continue                                             # its own stylebook tokens, checked above
        assert "<!--APPTHEME-->" not in html, path
        assert html.count(head) == 1, f"{path} has no shared theme"
        assert html.index(head) < html.index("<style>", html.index(head) + len(head)), path
        for old in ("#c96442", "linear-gradient", "radial-gradient", "conic-gradient", "backdrop-filter"):
            assert old not in html, (path, old)


def test_no_page_still_has_the_old_accent():
    files = [*(ROOT / "brahma").rglob("*.py"), *(ROOT / "native/dataplane/src/pages").rglob("*.*")]
    hits = [str(p) for p in files if p.suffix != ".png" and "#c96442" in p.read_text(errors="replace")]
    assert not hits, hits


def test_appearance_hint_says_where_the_saved_theme_applies():
    hint = "Saved in this browser for the chat and the node pages under More."
    member_hint = "Saved in this browser for this chat page."
    owner, here = pages.render("/chat", {"role": "owner"}), pages.render("/chat")
    member = pages.render("/chat", {"role": "member"})
    for page in (owner, here):
        assert hint in page and member_hint not in page
    assert member_hint in member and hint not in member
    assert "Applies to this chat page" not in owner
