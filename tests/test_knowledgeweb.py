# SPDX-License-Identifier: AGPL-3.0-only
"""Settings > What Brahma learns from your chats (brahma/knowledgeweb.py): on or off now and at the next
start, how many facts are kept, Forget all, and who may ask. Reading and forgetting themselves run in the
node's front: native/dataplane/tests/orchestra.rs and chatnode.rs."""
import asyncio
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from brahma import expertd, knowledge as kn, knowledgeweb, phone


class _Front:
    """brahma-expertd's answers to op `knowledge`."""
    def __init__(self, db):
        self.db, self.on, self.error, self.sent = db, True, None, []

    async def request(self, req, timeout=0):
        self.sent.append(req)
        if "on" in req:
            self.on = req["on"]
            if req["forget"]:
                self.db.unlink(missing_ok=True)
        return {"ok": True, "on": self.on, "error": self.error}


class _H:
    def __init__(self, body=None, user=None, **headers):
        raw = json.dumps(body).encode()
        self.path, self.rfile, self.wfile, self.auth_user = "/api/knowledge", io.BytesIO(raw), io.BytesIO(), user
        self.headers = {"Host": "127.0.0.1:7070", "Content-Length": str(len(raw)), "Content-Type": "application/json", **headers}

    def send_response(self, code, *a): self.code = code
    def send_header(self, *a): pass
    def end_headers(self): pass


@pytest.fixture
def node(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"mesh_key": "k"}))
    srv = expertd.ExpertServer.__new__(expertd.ExpertServer)
    srv.cfg, srv.control = SimpleNamespace(knowledge="on"), _Front(tmp_path / kn.DB_NAME)
    return SimpleNamespace(cfg=srv.cfg, expertd=srv, dir=str(tmp_path))


@pytest.fixture
def ask(node):
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()

    def call(body=None, **kw):
        h = _H(body, **kw)
        assert knowledgeweb.route(h, "get" if body is None else "post", node, loop)
        return h.code, json.loads(h.wfile.getvalue())
    yield call
    loop.call_soon_threadsafe(loop.stop)


def _facts(node, *names):
    st = kn.KnowledgeStore(str(Path(node.dir) / kn.DB_NAME))
    for scope in ("owner", ""):
        st.add(scope, [kn.Fact(n, "rdf:type", "city") for n in names])
    st.close()


def _saved(node):
    return json.loads((Path(node.dir) / "config.json").read_text())


def test_the_switch_works_now_and_for_the_next_start(node, ask):
    assert ask() == (200, {"on": True, "facts": 0, "error": None})
    assert not (Path(node.dir) / kn.DB_NAME).exists()                      # looking makes no file
    _facts(node, "lisbon", "porto")
    assert ask() == (200, {"on": True, "facts": 4, "error": None})
    assert ask({"on": False}) == (200, {"on": False, "facts": 4, "error": None})
    assert node.expertd.control.sent[-2] == {"op": "knowledge", "on": False, "forget": False}
    assert _saved(node) == {"mesh_key": "k", "knowledge": "off"}
    assert ask({"on": True})[1]["on"] is True and _saved(node)["knowledge"] == "on"


def test_forget_all_leaves_the_switch_as_it_was(node, ask):
    for on in (True, False):
        node.cfg.knowledge = "on" if on else "off"
        _facts(node, "lisbon")
        assert ask({"forget": True}) == (200, {"on": on, "facts": 0, "error": None})
        assert node.expertd.control.sent[-2] == {"op": "knowledge", "on": on, "forget": True}
    assert _saved(node) == {"mesh_key": "k"}


def test_a_store_that_cannot_be_read_is_said(node, ask):
    (Path(node.dir) / kn.DB_NAME).write_bytes(b"not a database, whatever its name says" * 9)
    code, got = ask()
    assert code == 200 and got["on"] and got["facts"] is None and "not a database" in got["error"]
    node.expertd.control.error = "bad.rules: line 1"
    assert ask()[1]["error"] == "bad.rules: line 1"


def test_only_the_owner_on_this_computer_may_ask(node, ask):
    _facts(node, "lisbon")
    for kw in ({"user": {"role": "member"}}, {"Host": "192.168.1.9:7070"}, {"Origin": "https://example.com"},
               {"Sec-Fetch-Site": "cross-site"}):
        assert ask(**kw)[0] == 403 and ask({"forget": True}, **kw)[0] == 403, kw
    assert node.expertd.control.sent == [] and _saved(node) == {"mesh_key": "k"}
    assert ask({"on": "yes"})[0] == 400 and ask({})[0] == 400


def test_the_phone_pages_do_not_reach_it():
    assert not phone.allowed("get", "/api/knowledge") and not phone.allowed("post", "/api/knowledge")
