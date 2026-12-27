# SPDX-License-Identifier: AGPL-3.0-only
"""ChatGPT's data export into the saved chats (chatgpt_import.py), and the app's import of either export
(importweb.py): the upload in pieces, the job, the facts kept, and what a new node takes itself to be for."""
import io
import json
import os
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from brahma import blueprint, chatgpt_import as cg, chats, claude_import as ci, cli, importweb, knowledge
from osmodes import has_mode


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "brahma"))
    monkeypatch.setattr(importweb, "_job", None)
    return tmp_path / "brahma"


def _msg(role, text, at=0, *, kind="text", **kw):
    parts = {"parts": text if isinstance(text, list) else [text]} if kind != "code" else {"text": text}
    return {"author": {"role": role}, "content": {"content_type": kind, **parts}, "create_time": at,
            "metadata": kw.pop("metadata", {}), **kw}


def _conv(ident, title, *msgs, branch=None, **kw):
    """A conversation whose messages follow each other; `branch` hangs off the first one instead."""
    nodes = {"root": {"message": None, "parent": None, "children": ["0"]}}
    for i, m in enumerate(msgs):
        nodes[str(i)] = {"message": m, "parent": str(i - 1) if i else "root", "children": [str(i + 1)] if i + 1 < len(msgs) else []}
    if branch:
        nodes["b"] = {"message": branch, "parent": "0", "children": []}
        nodes["0"]["children"].append("b")
    return {"id": ident, "conversation_id": ident, "title": title, "create_time": 1.76e9, "update_time": 1.761e9,
            "mapping": nodes, "current_node": str(len(msgs) - 1), **kw}


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for n, v in files.items():
            z.writestr(n, json.dumps(v))
    return str(path)


def test_the_branch_shown_is_imported_without_reasoning_tools_or_hidden_messages(home, tmp_path):
    conv = _conv("c1", "Trip",
                 _msg("system", "", metadata={"is_visually_hidden_from_conversation": True}),
                 {"author": {"role": "user"}, "metadata": {"is_visually_hidden_from_conversation": True},
                  "content": {"content_type": "user_editable_context", "user_profile": "I live in Porto.",
                              "user_instructions": "Be brief."}},
                 _msg("user", "Plan Lisbon", metadata={"attachments": [{"name": "map.png"}]}),
                 _msg("assistant", "search('lisbon')", kind="code", recipient="web"),
                 _msg("tool", "results"),
                 _msg("assistant", "hm", kind="thoughts"),
                 _msg("assistant", "Lisbon is a city.\ue200cite\ue202turn0search1\ue201 Go\u30104\u2020source\u3011.", recipient="all"),
                 _msg("user", [{"content_type": "audio_transcription", "text": "Thanks"}, {"content_type": "image_asset_pointer"}],
                      kind="multimodal_text"),
                 branch=_msg("assistant", "an answer asked for again"))
    b = cg.read_chatgpt(_zip(tmp_path / "e.zip", {"conversations-000.json": [conv], "user.json": {"email": "x"},
                                                  "conversations-001.json": [_conv("c2", "", _msg("user", "Hi"), _msg("assistant", "Yes"))]}))
    trip, hi = b.conversations
    assert trip.source == "chatgpt:c1" and hi.title == "Hi"
    assert trip.messages == [
        {"role": "user", "content": "Plan Lisbon\n\n[Files not imported: map.png]"},
        {"role": "assistant", "content": "Lisbon is a city. Go."},
        {"role": "user", "content": "Thanks\n\n[Files not imported: 1]"}]
    assert b.context == {"custom-instructions.md": "# ChatGPT custom instructions\n\nI live in Porto.\n\nBe brief.\n"}

    r = ci.bring_in(b, "ChatGPT", into="chatgpt")
    assert (r["added"], r["updated"]) == (2, 0)
    assert ci.bring_in(b, "ChatGPT", into="chatgpt")["added"] == 0, "importing again adds no copies"
    kept = next((home / "imports" / "chatgpt" / "chats" / "chatgpt").glob("Trip-*.md"))
    assert "## ChatGPT" in kept.read_text(encoding="utf-8") and has_mode(kept, 0o600)
    assert not (home / "imports" / "claude").exists()


def test_a_conversation_without_a_current_node_and_a_file_that_is_no_export(tmp_path):
    c = _conv("c", "T", _msg("user", "a", 1), _msg("assistant", "newest", 9), branch=_msg("assistant", "older", 5))
    del c["current_node"]
    b = cg.read_chatgpt(_zip(tmp_path / "e.zip", {"conversations.json": [c, {"id": "empty", "mapping": {}}, 7]}))
    assert [m["content"] for m in b.conversations[0].messages] == ["a", "newest"] and len(b.conversations) == 1
    with pytest.raises(ValueError, match="no conversations.json"):
        cg.read_chatgpt(_zip(tmp_path / "x.zip", {"a.json": []}))


def test_the_command_takes_a_chatgpt_export_only_as_a_file(home, tmp_path, capsys):
    p = _zip(tmp_path / "e.zip", {"conversations.json": [_conv("c", "T", _msg("user", "a"), _msg("assistant", "b"))]})
    a = SimpleNamespace(what="chatgpt", export=p, code=False, claude_dir=None, no_chats=False, dry_run=True)
    cli.cmd_import(a)
    assert "ChatGPT export: 1 conversations" in capsys.readouterr().out
    a.export = None
    with pytest.raises(SystemExit, match="import chatgpt EXPORT.zip"):
        cli.cmd_import(a)


class _H:
    def __init__(self, path, body=b"", ctype="application/json", user=None):
        self.path, self.rfile, self.wfile, self.auth_user = path, io.BytesIO(body), io.BytesIO(), user
        self.headers = {"Content-Length": str(len(body)), "Content-Type": ctype}

    def send_response(self, code, *a): self.code = code
    def send_error(self, code, *a): self.code = code
    def send_header(self, *a): pass
    def end_headers(self): pass


def _call(node, method, path, body=b"", **kw):
    h = _H(path, body if isinstance(body, bytes) else json.dumps(body).encode(), **kw)
    assert importweb.route(h, method, node)
    return h.code, json.loads(h.wfile.getvalue() or b"{}")


def _upload(node, data, step):
    for at in range(0, len(data), step):
        r = _call(node, "post", f"/api/import/upload?offset={at}&total={len(data)}", data[at:at + step],
                  ctype="application/octet-stream")
    return r


def _finished():
    for _ in range(200):
        s = importweb.status()
        if s["job"]["state"] != "running":
            return s
        time.sleep(0.05)
    raise AssertionError("the import did not end")


def test_the_app_imports_an_uploaded_export_and_keeps_its_facts(home, tmp_path):
    node = SimpleNamespace(dir=str(tmp_path / "node"), cfg=SimpleNamespace(knowledge="on"))
    Path(node.dir).mkdir()
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"node_id": 1}))
    assert _call(node, "get", "/api/import") == (200, {"asked": False, "job": None})
    data = Path(_zip(tmp_path / "e.zip", {"conversations.json": [
        _conv("c", "T", _msg("user", "Mybrahma is a desktop app."), _msg("assistant", "Lisbon is a city."))]})).read_bytes()
    assert _upload(node, data, 100) == (200, {"received": len(data)})
    assert _call(node, "post", "/api/import", {"from": "nowhere"})[0] == 400
    assert _call(node, "post", "/api/import", {"from": "chatgpt"})[0] == 200
    s = _finished()
    assert s["asked"] and {k: s["job"][k] for k in ("state", "added", "updated", "full", "facts")} == {
        "state": "done", "added": 1, "updated": 0, "full": 0, "facts": 2}
    assert not (home / "imports" / "upload.part").exists(), "the copy is deleted"
    assert [c["title"] for c in chats.summary()["chats"]] == ["T"]
    st = knowledge.KnowledgeStore(str(Path(node.dir) / knowledge.DB_NAME))
    assert {(f["s"], f["p"], f["o"], f["source"]) for f in st.query("")} == {
        ("mybrahma", "rdf:type", "desktop app", "document"), ("lisbon", "rdf:type", "city", "reply")}
    st.close()
    assert json.loads((home / "config.json").read_text()) == {"node_id": 1}


def test_an_import_keeps_no_facts_while_the_knowledge_store_is_off(home, tmp_path):
    node = SimpleNamespace(dir=str(tmp_path / "node"), cfg=SimpleNamespace(knowledge="off"))
    Path(node.dir).mkdir()
    _upload(node, Path(_zip(tmp_path / "e.zip", {"conversations.json": [
        _conv("c", "T", _msg("user", "Lisbon is a city."))]})).read_bytes(), 1000)
    _call(node, "post", "/api/import", {"from": "chatgpt"})
    job = _finished()["job"]
    assert job["state"] == "done" and job["added"] == 1 and "facts" not in job
    assert not (Path(node.dir) / knowledge.DB_NAME).exists()


def test_an_import_that_cannot_be_read_says_so_and_the_question_can_be_put_off(home, tmp_path):
    node = SimpleNamespace(dir=str(tmp_path), cfg=SimpleNamespace(knowledge="on"))
    assert _call(node, "post", "/api/import", {"from": "claude"})[0] == 409, "nothing uploaded"
    _upload(node, b"not a zip", 100)
    _call(node, "post", "/api/import", {"from": "claude"})
    s = _finished()
    assert s["job"]["state"] == "failed" and "isn't a .zip file" in s["job"]["line"] and not s["asked"]
    assert _call(node, "post", "/api/import/upload?offset=5&total=9", b"1234")[0] == 409, "a piece out of order"
    assert _call(node, "post", "/api/import/upload?offset=0&total=2", b"1234")[0] == 400
    assert _call(node, "get", "/api/import", user={"role": "member"})[0] == 403
    assert _call(node, "post", "/api/import/skip", {})[1]["asked"] is True


def test_an_import_ends_only_once_its_upload_is_gone(home, tmp_path, monkeypatch):
    node = SimpleNamespace(dir=str(tmp_path), cfg=SimpleNamespace(knowledge="on"))
    _upload(node, b"not a zip", 100)
    states, unlink = [], os.unlink
    monkeypatch.setattr(importweb.os, "unlink", lambda p: (states.append(importweb.status()["job"]["state"]), unlink(p)))
    _call(node, "post", "/api/import", {"from": "claude"})
    assert _finished()["job"]["state"] == "failed" and states == ["running"]


def test_a_new_node_loads_the_coding_ideas_experts_first():
    from brahma._native import load_routing_profile
    for p in Path(blueprint.DIR).glob("*.json"):
        d = json.loads(p.read_text())
        assert "coding" in d["concepts"][0]["concept"]
        first = blueprint.coding_first(load_routing_profile(str(p)), str(p))
        n = sum(bin(int(m, 16)).count("1") for m in d["concepts"][0]["experts"])
        order = sorted(first, key=first.get, reverse=True)
        masks = [int(m, 16) for m in d["concepts"][0]["experts"]]
        assert all(masks[int(k.split(".")[0])] >> int(k.split(".")[1]) & 1 for k in order[:n]) and 0 < n < len(order)


def test_the_newest_chats_custom_instructions_win_and_cleared_ones_stay_out(tmp_path):
    def said(text, **times):
        m = {"author": {"role": "user"}, "content": {"content_type": "user_editable_context", "user_instructions": text}}
        return {**_conv(text or "cleared", text, m, _msg("user", "a")), **times}
    b = cg.read_chatgpt(_zip(tmp_path / "e.zip", {"conversations.json": [
        said("verbose", create_time=2, update_time=2), said("terse", create_time=1, update_time=3)]}))
    assert "verbose" in b.context["custom-instructions.md"]
    b = cg.read_chatgpt(_zip(tmp_path / "f.zip", {"conversations.json": [
        said("terse", create_time=1, update_time=3), said("", create_time=2, update_time=2)]}))
    assert not b.context
