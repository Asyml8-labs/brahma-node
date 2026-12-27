# SPDX-License-Identifier: AGPL-3.0-only
"""Plugins (skill packs) as the Python parts of the app see them (docs/plugins.md). The plugins
themselves are Rust: native/dataplane/src/plugins, tested in its tests.rs."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import urllib.error
import urllib.request

import pytest
from conftest import local_key

from brahma import _native, controlclient, pages

HERE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "native", "dataplane", "src", "plugins")
needs_binary = pytest.mark.skipif(controlclient.find_binary() is None, reason="brahma-expertd is not built")


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("BRAHMA_PLUGINS", str(tmp_path / "home" / "plugins.json"))
    return tmp_path / "home"


def _state(home, **doc):
    home.mkdir(exist_ok=True)
    (home / "plugins.json").write_text(json.dumps(doc))


def test_catalog_matches_schema():
    jsonschema = pytest.importorskip("jsonschema")
    with open(os.path.join(HERE, "catalog.json"), encoding="utf-8") as f:
        data = json.load(f)
    with open(os.path.join(HERE, "catalog.schema.json"), encoding="utf-8") as f:
        jsonschema.validate(data, json.load(f))
    ids = [p["id"] for p in data["plugins"]]
    assert len(ids) == len(set(ids))


def test_what_python_reads_follows_the_state_file(home):
    assert _native.plugin_modes(str(home), "chat") == []
    _state(home, surfaces={"ponytail": {"chat": True}}, level={"ponytail": "ultra"})
    (mode,) = _native.plugin_modes(str(home), "chat")
    assert mode.startswith('<plugin-mode id="ponytail">\nLevel: ultra')


@needs_binary
def test_the_commands_run_the_binary(home, tmp_path):
    def brahma(*args):
        return subprocess.run([sys.executable, "-m", "brahma.cli", *args], capture_output=True, encoding="utf-8",
                              cwd=os.path.dirname(os.path.dirname(__file__)))
    r = brahma("plugins")
    assert r.returncode == 0 and "Ponytail 5.3.3" in r.stdout and "on in: bot, code" in r.stdout, r.stderr
    r = brahma("plugins", "level", "ponytail", "max")
    assert r.returncode == 1 and "lite, full, ultra" in r.stderr
    r = brahma("review", "--diff", str(tmp_path / "missing.patch"))
    assert r.returncode == 3 and "missing.patch" in r.stderr         # no review: not a verdict
    r = brahma("code", "new", "Bad_Name", "--repo", str(tmp_path))
    assert r.returncode == 1 and "Bad_Name" in r.stderr, r.stderr
    r = brahma("code", "lint", "band-test-errors")
    assert r.returncode == 0 and "band-test-errors: no findings" in r.stdout, r.stderr


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_the_front_serves_the_api_and_read_ahead_has_the_chats_modes(home):
    from test_effort import _Coord

    from brahma.dashboard import Dashboard
    seen = []
    coord = _Coord()

    async def read_ahead(messages, **kw):
        seen.append(messages)
        return {"status": "ok"}
    coord.node.engine.read_ahead = read_ahead
    port = _free_port()
    dash = Dashboard(coord, port)

    def call(path, body=None, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body and json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None
    await dash.start()
    try:
        key = local_key(port)
        on = {"id": "ponytail", "surface": "chat", "on": True}
        assert (await asyncio.to_thread(call, "/api/plugins/set", on))[0] in (401, 403)          # no key
        for other in ({"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
            assert (await asyncio.to_thread(call, "/api/plugins/set", on, **key, **other))[0] == 403
        code, r = await asyncio.to_thread(call, "/api/plugins/set", on, **key)
        assert code == 200 and r["plugins"][0]["surfaces"] == {"chat": True, "bot": True, "code": True}
        assert (await asyncio.to_thread(call, "/api/plugins", **key)) == (200, r)
        draft = {"messages": [{"role": "user", "content": "draft"}]}
        assert (await asyncio.to_thread(call, "/api/read_ahead", draft, **key))[0] == 200
        for _ in range(500):                       # it may start after the answer
            if seen:
                break
            await asyncio.sleep(0.02)
        assert seen[0][0]["role"] == "system" and seen[0][0]["content"].startswith('<plugin-mode id="ponytail">')
    finally:
        await dash.stop()


# -- pages ------------------------------------------------------------------------------------------

def test_marketplace_pages_link_each_other():
    assert '<a href="/marketplace" aria-current="page">Plugins</a>' in pages.render("/marketplace")
    assert '<a href="/connectors" aria-current="page">Connectors</a>' in pages.render("/connectors")
    for page in (pages.render("/marketplace"), pages.render("/connectors")):
        assert "<!--TABS-->" not in page and "/*TABS_CSS*/" not in page


def test_the_chat_page_names_its_source():
    assert "const req={messages:msgs,source:'chat'," in pages.render("/chat")


def test_the_marketplace_waits_for_activation_like_the_other_pages():
    from brahma.mybrahma import web as mb_web
    assert "/marketplace" in mb_web.GATED


def test_both_marketplace_tabs_draw_the_badge_and_the_locked_pill():
    for page in (pages.render("/marketplace"), pages.render("/connectors")):
        assert "/*PILL_JS*/" not in page and 'aria-disabled=\\"true\\"' not in page
        assert "const pill=" in page and ">Recommended</span>" in page and ".pill{" in page
    assert "p.locked.includes(s)" in pages.render("/marketplace")
    assert "i.system?'':' <button class=\"ghost\" data-remove>Disconnect</button>'" in pages.render("/connectors")
