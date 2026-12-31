# SPDX-License-Identifier: AGPL-3.0-only
"""Abliterated variants (variants.py): shown only once published, off until the owner accepts the
terms, downloaded against pinned hashes, and run only on the base model they were made for."""
import hashlib
import json
import os
import shutil
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from brahma import library, models_api, overlayfiles, pages, variants

VID = "qwen4-35b-abliterated-sc117"
MANIFEST = '{"source": "Qwen/Qwen4-35B-A3B", "converted": "2026-12-23T01:39:31"}'


@pytest.fixture
def node(tmp_path, monkeypatch):
    """A node on Qwen4 with one variant published; `node.served` is what the library holds."""
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    d = tmp_path / "models" / "qwen4-35b-a3b"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(MANIFEST)      # a library model has no release.json
    served = {"overlay.safetensors": b"factors",
              "overlay.json": json.dumps({"base": overlayfiles.base_digest(str(d))}).encode()}
    monkeypatch.setitem(variants.VARIANTS, VID, {**variants.VARIANTS[VID], "files": {
        n: hashlib.sha256(b).hexdigest() for n, b in served.items()}})
    got = []

    def get(url, **k):
        if url.endswith("/variants/index.json"):
            if isinstance(served["index"], Exception):
                raise served["index"]
            return served["index"]
        got.append(url)
        return served[url.rsplit("/", 1)[1]]
    monkeypatch.setattr(library, "_get", get)
    served["index"] = json.dumps({"live": [VID]}).encode()
    monkeypatch.setitem(variants._live, "ids", frozenset())
    monkeypatch.setitem(variants._live, "until", 0.0)
    return types.SimpleNamespace(spec=types.SimpleNamespace(source_dir=str(d), name="Qwen4"), members={},
                                 served=served, got=got)


def _offered(node):
    return [(x["id"], x["accepted"]) for x in models_api.listing(node)["experimental"] if not x["why"]]


def _model(d, manifest):
    """A chat model as models_api.installed knows one."""
    d.mkdir(parents=True, exist_ok=True)
    for name, text in (("manifest.json", manifest), ("arch.json", json.dumps({"name": d.name})), ("dense.safetensors", "")):
        (d / name).write_text(text)


@pytest.fixture
def three(node, tmp_path, monkeypatch):
    """The node of a home with both Qwen4 folders and another model, two linked computers, and a config it can change."""
    for name in ("qwen4-35b-a3b", "qwen4-35b-a3b-v2"):
        _model(tmp_path / "models" / name, MANIFEST)
    _model(tmp_path / "models" / "minicpm5", '{"source": "x/y"}')
    (tmp_path / "config.json").write_text(json.dumps({"model_dir": node.spec.source_dir}))
    monkeypatch.setenv(models_api.RUN_ENV, "1")
    monkeypatch.setattr(models_api, "ram_gb", lambda: 48.0)
    node.members = {1: {}, 2: {}, 3: {}}

    def switch(to):
        """The switch, and the restart that follows it."""
        out = models_api.switch(node, to)
        if out[1].get("restarting"):
            node.spec.source_dir = json.loads((tmp_path / "config.json").read_text())["model_dir"]
            models_api._restart.clear()
        return out
    node.switch = switch
    yield node
    models_api._restart.clear()


def _why(node):
    return next(x["why"] for x in models_api.listing(node)["experimental"] if x["id"] == VID)


def test_nothing_is_offered_before_it_is_published(node, monkeypatch):
    ask = {"id": VID, "accept": True, "terms": variants.TERMS_VERSION}
    for index in (library.LibraryError("404"), library.Offline("no network"), b"<html>", b"[]", b'{"live": 1}',
                  b'{"live": ["other"]}'):
        node.served["index"] = index
        monkeypatch.setitem(variants._live, "until", 0.0)
        assert _offered(node) == [] and models_api.variant(node, ask)[0] == 404, index
        assert ("can't be reached" if isinstance(index, library.Offline) else "not offering") in _why(node), index
    assert node.got == []
    for v in variants.VARIANTS.values():               # credit and licence are there from the start
        assert v["author"] and v["license"] == "Apache-2.0" and v["source"].startswith("https://huggingface.co/")


def test_a_variant_needs_the_terms_and_records_them(node):
    src = node.spec.source_dir
    listed = models_api.listing(node)
    assert _offered(node) == [(VID, False)] and listed["variant_terms"] == variants.terms()
    assert variants.for_front(src) == [] and node.got == []
    for body, status in (({"id": VID, "accept": True}, 409), ({"id": VID, "accept": True, "terms": 0}, 409),
                         ({"id": VID, "accept": "yes", "terms": 1}, 400), ({"id": "x", "accept": True}, 404), (None, 404)):
        assert models_api.variant(node, body)[0] == status, body
    assert node.got == [] and not os.path.exists(variants._state_path())
    ok = {"id": VID, "accept": True, "terms": variants.TERMS_VERSION}
    assert models_api.variant(node, ok)[0] == 200
    with open(variants._state_path()) as f:
        rec = json.load(f)[VID]
    assert rec["terms"] == variants.TERMS_VERSION and rec["accepted_at"].endswith("Z")
    assert variants.for_front(src) == [{"id": VID, "dir": variants.folder(VID)}] and _offered(node) == [(VID, True)]
    assert models_api.variant(node, {"id": VID, "accept": False})[0] == 200
    assert variants.for_front(src) == [] and not os.path.exists(variants.folder(VID)) and _offered(node) == [(VID, False)]


def test_an_accepted_variant_runs_offline_and_after_it_is_withdrawn(node, monkeypatch):
    src = node.spec.source_dir
    assert variants.choose(VID, True, variants.TERMS_VERSION, src)[0] == 200
    node.served["index"] = library.Offline("no network")
    monkeypatch.setitem(variants._live, "until", 0.0)
    assert variants.live() == {VID}                     # the last answer holds
    node.served["index"] = b'{"live": []}'
    monkeypatch.setitem(variants._live, "until", 0.0)
    assert variants.for_front(src) and _offered(node) == [(VID, True)]
    assert variants.choose(VID, False, None, src)[0] == 200 and _offered(node) == []


def test_new_terms_ask_again(node, monkeypatch):
    assert variants.choose(VID, True, variants.TERMS_VERSION, node.spec.source_dir)[0] == 200
    monkeypatch.setattr(variants, "TERMS_VERSION", variants.TERMS_VERSION + 1)
    assert variants.for_front(node.spec.source_dir) == [] and _offered(node) == [(VID, False)]


def test_a_changed_file_or_another_base_never_runs(node, monkeypatch):
    src = node.spec.source_dir
    good, node.served["overlay.safetensors"] = node.served["overlay.safetensors"], b"other"
    assert variants.choose(VID, True, 1, src)[0] == 502 and not variants.accepted(VID)
    node.served["overlay.safetensors"] = good
    assert variants.choose(VID, True, 1, src)[0] == 200
    with open(os.path.join(variants.folder(VID), "overlay.safetensors"), "wb") as f:
        f.write(b"swapped")
    assert variants.for_front(src) == [] and "not the published file" in _why(node)
    assert variants.choose(VID, True, 1, src)[0] == 200 and variants.for_front(src)     # accepting again repairs it
    manifest = os.path.join(src, "manifest.json")
    with open(manifest, "w") as f:
        f.write(MANIFEST.replace("2026", "2027"))
    assert variants.for_front(src) == [] and variants.choose(VID, True, 1, src)[0] == 409
    os.remove(manifest)
    assert variants.for_front(src) == []
    assert all(x["why"] for x in variants.listing("/models/granite")) and variants.choose(VID, True, 1, "/models/granite")[0] == 404


def test_a_variant_follows_the_model_not_its_folder_name(node, tmp_path):
    """Qwen4 with its prediction head is in the library as qwen4-35b-a3b-v2, with the same manifest.json."""
    assert variants.choose(VID, True, 1, node.spec.source_dir)[0] == 200
    new, other = tmp_path / "models" / "qwen4-35b-a3b-v2", tmp_path / "other" / "qwen4-35b-a3b"
    for d, manifest in ((new, MANIFEST), (other, MANIFEST.replace("Qwen4", "Qwen3"))):
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(manifest)
    assert variants.for_front(str(new)) == variants.for_front(node.spec.source_dir) == [{"id": VID, "dir": variants.folder(VID)}]
    assert variants.for_front(str(other)) == [] and all(x["why"] for x in variants.listing(str(other)))
    for text in ("[]", "{}", "not JSON"):
        (other / "manifest.json").write_text(text)
        assert all(x["why"] for x in variants.listing(str(other))), text


def test_every_variant_stays_in_the_list_whatever_model_runs(node, tmp_path):
    """On another model all three are still named, with the reason and the model to switch to."""
    assert variants.choose(VID, True, 1, node.spec.source_dir)[0] == 200
    qwen, node.spec.source_dir = node.spec.source_dir, str(tmp_path / "models" / "other")
    rows = models_api.listing(node)["experimental"]
    assert [x["id"] for x in rows] == list(variants.VARIANTS)
    assert {(x["why"], x["switch_to"]) for x in rows} == {("Needs Qwen4-35B-A3B, which is not on this node yet.", None)}
    for f in ("arch.json", "dense.safetensors"):        # now it is a chat model this node has
        with open(os.path.join(qwen, f), "w") as o:
            o.write("{}")
    rows = models_api.listing(node)["experimental"]
    assert {(x["why"], x["switch_to"]) for x in rows} == {("Needs Qwen4-35B-A3B, which is not the model in use.", "qwen4-35b-a3b")}
    assert models_api.variant(node, {"id": VID, "accept": False})[0] == 200 and not variants.accepted(VID)


@pytest.fixture
def chat(three):
    """The chat page in Chrome over `three`: (page, the models its chats named, the models it switched to). After a
    switch the model never finishes loading."""
    node, hold = three, threading.Event()
    sync = pytest.importorskip("playwright.sync_api")
    chrome = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if not chrome:
        pytest.skip("needs Google Chrome")
    page, asked, switched = pages.render("/chat"), [], []

    class Node(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", status=200):
            b = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path.startswith("/chat"):
                return self._send(page, "text/html; charset=utf-8")
            if self.path.startswith("/api/models"):
                return self._send(json.dumps(models_api.listing(node)))
            if self.path.startswith("/api/info"):
                return self._send(json.dumps({"model": "Qwen4", "nodes": 1, "board": 1,
                                              "model_id": os.path.basename(node.spec.source_dir)}))
            if not self.path.startswith("/api/"):
                return self._send("", "text/plain", 404)
            self._send(json.dumps({"chats": [], "groups": [], "band": {}, "plugins": []}))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/models/variant":
                status, res = models_api.variant(node, body)
                return self._send(json.dumps(res), status=status)
            if self.path == "/api/models/switch":
                switched.append(body["id"])
                status, res = node.switch(body["id"])
                return self._send(json.dumps(res), status=status)
            if self.path == "/api/models/warm":
                hold.wait(60)
            if self.path == "/api/chat":
                asked.append(body.get("model"))
                return self._send('data: {"type":"token","text":"hi","ms":5}\n\n'
                                  'data: {"type":"done","new_tokens":1,"tok_s":1,"ttft_ms":1}\n\n', "text/event-stream")
            self._send(json.dumps({"chat": {"id": "c1"}, "chats": [], "groups": []}))

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Node)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with sync.sync_playwright() as pw:
            b = pw.chromium.launch(executable_path=chrome, headless=True, args=["--no-proxy-server"])
            pg = b.new_page(device_scale_factor=2)
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/chat")
            pg.wait_for_function("document.getElementById('mname').textContent.includes('Qwen4')")
            yield pg, asked, switched
            assert errs == []
            b.close()
    finally:
        hold.set()
        srv.shutdown()


def test_the_picker_asks_before_first_use(chat):
    pg, asked, _ = chat
    pg.click("#model")
    assert not pg.locator(f"#mmenu [data-xmodel='{VID}']").count()        # behind the switch
    pg.click("#mmenu [data-xtoggle]")
    pg.click(f"#mmenu [data-xmodel='{VID}']")
    assert pg.locator("#mmenu .vterms li").all_text_contents() == list(variants.TERMS)
    assert pg.locator("#mmenu [data-vgo]").is_disabled() and not variants.accepted(VID)
    if shot := os.environ.get("VARIANT_SHOT"):
        pg.screenshot(path=shot)
    pg.click("#mmenu [data-mcancel]")
    assert not pg.locator("#mmenu .vterms").count()
    pg.click(f"#mmenu [data-xmodel='{VID}']")
    pg.check("#mmenu #vagree")
    pg.click("#mmenu [data-vgo]")
    pg.wait_for_selector("#mmenu [data-vdrop]")
    assert variants.accepted(VID) and "SC117" in pg.text_content("#mname")
    pg.keyboard.press("Escape")
    pg.mouse.click(620, 8)
    pg.fill("#in", "summarise the files in my documents folder")        # one the agent would take
    pg.press("#in", "Enter")
    pg.wait_for_function("document.querySelector('.msg.asst .txt')?.textContent.includes('hi')")
    assert asked == [VID]
    pg.click("#model")
    pg.click("#mmenu [data-vdrop]")
    pg.wait_for_function("document.getElementById('mname').textContent === 'Qwen4'")
    assert not variants.accepted(VID)


def test_the_picker_offers_the_switch_a_variant_needs(three, chat):
    """On another model the variants are listed with the reason; a click asks to switch to their model."""
    pg, _, switched = chat
    three.switch("minicpm5")
    pg.click("#model")
    pg.click("#mmenu [data-xtoggle]")
    rows = pg.locator("#mmenu [data-xmodel]")
    assert rows.count() == 3 and all("not the model in use" in t for t in rows.all_text_contents())
    if shot := os.environ.get("VARIANT_SHOT"):
        rows.last.scroll_into_view_if_needed()
        pg.screenshot(path=shot)
    pg.click(f"#mmenu [data-xmodel='{VID}']")
    assert not pg.locator("#mmenu .vterms").count() and switched == []
    pg.click("#mmenu [data-mgo]")
    pg.wait_for_function("document.getElementById('mname').textContent.startsWith('Loading')")
    assert switched == ["qwen4-35b-a3b"]


def test_every_model_can_be_picked_again_after_version_2(three):
    """0.7.3096b, 28 Dec: on Qwen4 version 2 no other model could be picked. Linked computers don't stop a switch, and
    the variants stay usable on both versions."""
    home = ["minicpm5", "qwen4-35b-a3b", "qwen4-35b-a3b-v2"]
    for a in home:
        for b in home:
            for to in (a, b):
                status, res = three.switch(to)
                assert status == 200, (a, b, res)
            listed = models_api.listing(three)
            assert listed["active"] == b and listed["can_switch"] and listed["why_not"] is None
            assert (_why(three) is None) == b.startswith("qwen4"), b


def test_another_model_can_be_picked_while_one_loads(chat):
    pg, _, switched = chat
    for to in ("qwen4-35b-a3b-v2", "minicpm5", "qwen4-35b-a3b"):
        pg.click("#model")
        pg.click(f"#mmenu [data-model='{to}']")
        pg.click("#mmenu [data-mgo]")
        pg.wait_for_function(f"document.getElementById('mname').textContent === 'Loading {to}…'")
    assert switched == ["qwen4-35b-a3b-v2", "minicpm5", "qwen4-35b-a3b"]


def test_every_variant_names_a_catalog_model():
    from brahma.cli import PRESETS
    assert len(variants.VARIANTS) == 3
    for vid, v in variants.VARIANTS.items():
        assert PRESETS[v["base"]]["hub"] == json.loads(MANIFEST)["source"], vid
        assert set(v["files"]) == set(variants._FILES), vid


def test_what_stops_a_downloaded_variant(node):
    """Each answer of `_problem`, and what the list makes of it."""
    d = node.spec.source_dir
    assert variants._problem(VID, d) == "overlay.safetensors is missing"            # nothing downloaded
    assert variants.choose(VID, True, variants.TERMS_VERSION, d)[0] == 200
    assert variants._problem(VID, d) is None and _why(node) is None
    path = os.path.join(variants.folder(VID), "overlay.safetensors")
    with open(path, "ab") as f:
        f.write(b"x")
    assert _why(node) == "Can't run: overlay.safetensors is not the published file. Remove it, then accept it again."
    os.remove(path)
    assert _why(node) == "Can't run: overlay.safetensors is missing. Remove it, then accept it again."
    assert variants.for_front(d) == []
    assert variants.choose(VID, False, None, d)[0] == 200 and variants.choose(VID, True, variants.TERMS_VERSION, d)[0] == 200
    assert _why(node) is None and [x["id"] for x in variants.for_front(d)] == [VID]     # the advice works
    with open(os.path.join(d, "manifest.json"), "w") as f:
        f.write(MANIFEST.replace("2026-12-23", "2027-01-01"))
    assert _why(node) == "Can't run: it was made for another version of the base model."
