# SPDX-License-Identifier: AGPL-3.0-only
"""The guide in the app (native/dataplane/src/pages/help/) covers every command, and opens with no key
(pages_tests.rs checks the help icons, the pictures and the links)."""
import contextlib
import io
import re

import pytest

from brahma import _native, cli

GUIDE = _native.page_file("/help/")[1].decode()
# not commands an owner needs: the workings of partner meshes and of the mothership, and what `run`,
# `service`, `peer` and `join` say about these
ELSEWHERE = {"meshlink", "probe-server", "start", "stop", "logs", "key", "id", "license"}


def _help(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        cli.main([*args, "--help"])
    return out.getvalue()


def _section(name):
    m = re.search(rf'<section class="entry" id="cli-{name}".*?</section>', GUIDE, re.S)
    assert m, f"the guide has no section about `brahma {name}`"
    return m[0]


def test_every_command_and_option_is_in_the_guide(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    commands = re.search(r"\{([^}]+)\}", _help())[1].split(",")
    for c in set(commands) - ELSEWHERE:
        text = _section(c)
        for option in re.findall(r"^  (?:-\w, )?(--[\w-]+)", _help(c), re.M):
            assert option in text or option == "--help", f"brahma {c} {option}"


def test_the_guide_names_no_command_that_does_not_exist():
    commands = set(re.search(r"\{([^}]+)\}", _help())[1].split(","))
    assert {i for i in re.findall(r'id="cli-([\w-]+)"', GUIDE)} <= commands


def test_the_website_copy_keeps_its_own_head_and_links_to_itself():
    import importlib.util
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("site_guide", root / "scripts/site_guide.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    site = '<head>site</head><p>The pictures are from version 0.7.1b, the one</p><form >old</form></main><footer>'
    page = m.site_page(site, GUIDE, "0.7.2b")
    assert page.startswith("<head>site</head>") and page.endswith("</main><footer>") and ">old<" not in page
    assert "from version 0.7.2b," in page and "Brahma 0.7.2b" in page
    assert "/help/" not in page and 'href="/download/"' in page and "/img/guide/reply.webp" in page
