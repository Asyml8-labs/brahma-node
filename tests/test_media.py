# SPDX-License-Identifier: AGPL-3.0-only
"""Chat attachments, the Python side: the two optional models' files, and pictures handed to a model with
a vision tower. The files are read in Rust: native/media, native/dataplane/tests/media.rs (the parser
process) and native/dataplane/tests/chatapi.rs (the chat, the preview and the read-ahead)."""
import asyncio
import base64
import pathlib
import re

import pytest

from brahma import attachment_models, models_api

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _install(home, kind):
    for f in attachment_models.MODELS[kind]["files"]:
        p = home / "models" / kind / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_the_model_files_are_the_ones_the_reader_opens():
    rs = (ROOT / "native/media/src/models.rs").read_text(encoding="utf-8")
    for kind, m in attachment_models.MODELS.items():
        body = re.search(rf"pub const {kind.upper()}: \[&str; \d+\] = \[(.*?)\];", rs, re.S).group(1)
        assert re.findall(r'"([^"]+)"', body) == m["files"], kind
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), "a commit, so the weights can't change"


def test_a_model_is_installed_once_all_its_files_are_there(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    assert not attachment_models.installed("vision")
    _install(tmp_path, "vision")
    assert attachment_models.installed("vision") and not attachment_models.installed("audio")
    (tmp_path / "models/vision/tokenizer.json").unlink()
    assert not attachment_models.installed("vision")


def test_models_add_downloads_only_those_files_at_the_pinned_commit(tmp_path, monkeypatch, capsys):
    import types
    from brahma import cli
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    got = []
    hub = types.SimpleNamespace(snapshot_download=lambda repo, **kw: got.append((repo, kw)))
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", hub)
    cli.cmd_models(types.SimpleNamespace(action="add", name="audio"))
    m = attachment_models.MODELS["audio"]
    assert got == [(m["hub"], {"local_dir": str(tmp_path / "models/audio"), "allow_patterns": m["files"],
                               "revision": m["revision"]})]
    assert "transcribes speech" in capsys.readouterr().out


def test_the_picker_says_whether_a_chat_can_use_a_picture(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from brahma import capabilities
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    node = SimpleNamespace(members={}, engine=None, spec=None)
    assert models_api.listing(node)["pictures"] is False
    _install(tmp_path, "vision")
    assert models_api.listing(node)["pictures"] is True
    capabilities.set_enabled("attachments.photos", False)
    assert models_api.listing(node)["pictures"] is False


# -- dashboard ------------------------------------------------------------------------------

class FakeEngine:
    def __init__(self):
        self.seen = None

    async def generate(self, messages=None, on_event=None, **kw):
        self.seen = messages
        await on_event({"type": "token", "text": "ok", "id": 1, "step": 0, "ms": 1.0, "calls": []})
        return {"text": "ok", "new_tokens": 1, "prompt_tokens": 3, "ttft_s": 0.01, "token_latency_s": [],
                "node": 1, "stop": "eos"}


class FakeCoord:
    def __init__(self):
        class N:
            members = {}
        self.node = N()
        self.node.engine = FakeEngine()
        self.mgraph = {}


def test_dashboard_rejects_oversize_body():
    import http.client
    import socket
    from brahma.dashboard import MAX_BODY_BYTES, Dashboard

    async def main():
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        dash = Dashboard(FakeCoord(), port)
        await dash.start()

        def call():
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.putrequest("POST", "/api/chat")
            c.putheader("Content-Length", str(MAX_BODY_BYTES + 1))   # refused from the header alone
            c.putheader("X-Brahma-Local", dash.local.secret)
            c.endheaders()
            return c.getresponse().status
        try:
            return await asyncio.to_thread(call)
        finally:
            await dash.stop()
    assert asyncio.run(main()) == 413


def test_the_engine_sends_images_to_the_front_as_pixels(tmp_path):
    """HFEngine.generate with images, on a model with a vision tower: the front's request carries
    them as {width, height, rgb}; a model without one refuses them before asking the front."""
    from types import SimpleNamespace
    from PIL import Image
    from brahma.hfengine import HFEngine
    sent = []

    async def front(req, timeout):
        sent.append(req)
        return {"ok": True, "result": {"text": "a red square", "prompt_tokens": 9, "new_tokens": 3,
                                       "cached_tokens": 0}}

    async def loaded():
        return None

    def engine(vision):
        node = SimpleNamespace(cfg=SimpleNamespace(max_sessions=4), node_id=1, engine=None, load_fallback=None)
        spec = SimpleNamespace(name="vl", source_dir=str(tmp_path), arch=SimpleNamespace(vision=vision))
        eng = HFEngine(node, spec)
        eng.loaded, eng.load, eng._front = True, loaded, front
        return eng

    im = Image.new("RGB", (4, 2), (200, 30, 30))
    eng = engine({"image_token": 7})
    assert eng.native_images()
    r = asyncio.run(eng.generate(messages=[{"role": "user", "content": "what is it"}], images=[im],
                                 max_new=3, temperature=0, privacy_mode="private"))
    assert r["text"] == "a red square" and sent[0]["op"] == "generate"
    assert sent[0]["images"] == [{"width": 4, "height": 2, "rgb": base64.b64encode(im.tobytes()).decode()}]
    plain = engine({})
    assert not plain.native_images()
    with pytest.raises(ValueError, match="captioner"):
        asyncio.run(plain.generate(messages=[{"role": "user", "content": "x"}], images=[im], max_new=3))
    assert len(sent) == 1
