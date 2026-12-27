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


@pytest.fixture
def node(tmp_path, monkeypatch):
    """A node on Qwen4 with one variant published; `node.served` is what the library holds."""
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    d = tmp_path / "models" / "qwen4-35b-a3b"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text('{"converted": "2026-12-23T01:39:31"}')      # a library model has no release.json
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
    return [(x["id"], x["accepted"]) for x in models_api.listing(node)["experimental"]]


def test_nothing_is_offered_before_it_is_published(node, monkeypatch):
    ask = {"id": VID, "accept": True, "terms": variants.TERMS_VERSION}
    for index in (library.LibraryError("404"), library.Offline("no network"), b"<html>", b"[]", b'{"live": 1}',
                  b'{"live": ["other"]}'):
        node.served["index"] = index
        monkeypatch.setitem(variants._live, "until", 0.0)
        assert _offered(node) == [] and models_api.variant(node, ask)[0] == 404, index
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
    assert variants.for_front(src) == []
    assert variants.choose(VID, True, 1, src)[0] == 200 and variants.for_front(src)     # accepting again repairs it
    manifest = os.path.join(src, "manifest.json")
    with open(manifest, "w") as f:
        f.write('{"converted": "2027-01-01T00:00:00"}')
    assert variants.for_front(src) == [] and variants.choose(VID, True, 1, src)[0] == 409
    os.remove(manifest)
    assert variants.for_front(src) == []
    assert variants.listing("/models/granite") == [] and variants.choose(VID, True, 1, "/models/granite")[0] == 404


def test_the_picker_asks_before_first_use(node):
    sync = pytest.importorskip("playwright.sync_api")
    chrome = os.environ.get("BRAHMA_CHROME") or shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if not chrome:
        pytest.skip("needs Google Chrome")
    page, asked = pages.render("/chat"), []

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
                return self._send(json.dumps({"model": "Qwen4", "nodes": 1, "board": 1}))
            if not self.path.startswith("/api/"):
                return self._send("", "text/plain", 404)
            self._send(json.dumps({"chats": [], "groups": [], "band": {}, "plugins": []}))

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if self.path == "/api/models/variant":
                status, res = models_api.variant(node, body)
                return self._send(json.dumps(res), status=status)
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
            assert not variants.accepted(VID) and errs == []
            b.close()
    finally:
        srv.shutdown()
