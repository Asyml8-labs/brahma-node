# SPDX-License-Identifier: AGPL-3.0-only
"""`brahma import claude`: the claude.ai export and Claude Code transcripts into chats.json and the
context/archive folder (claude_import.py, chats.import_chats)."""
import json
import zipfile

import pytest

from brahma import chats, claude_import as ci, cli
from osmodes import has_mode, listdir


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "brahma"))
    return tmp_path / "brahma"


def _export(tmp_path, convs, projects=(), memories=None, as_zip=True):
    files = {"conversations.json": list(convs), "projects.json": list(projects),
             "users.json": [{"email_address": "someone@example.com"}]}
    if memories is not None:
        files["memories.json"] = memories
    if not as_zip:
        d = tmp_path / "export"
        d.mkdir()
        for n, v in files.items():
            (d / n).write_text(json.dumps(v))
        return str(d)
    p = tmp_path / "data-2026-11-19.zip"
    with zipfile.ZipFile(p, "w") as z:
        for n, v in files.items():
            z.writestr(f"data-2026-11-19/{n}", json.dumps(v))
    return str(p)


def _conv(uuid, name, msgs, updated="2026-10-02T10:00:00Z"):
    return {"uuid": uuid, "name": name, "created_at": "2026-10-01T09:00:00.000Z", "updated_at": updated,
            "chat_messages": msgs}


def _human(text, **kw):
    return {"sender": "human", "text": text, "content": [{"type": "text", "text": text}], **kw}


def _ai(text):
    return {"sender": "assistant", "text": "", "content": [{"type": "thinking", "thinking": "hmm"},
                                                           {"type": "text", "text": text},
                                                           {"type": "tool_use", "name": "web_search", "input": {}}]}


def test_claude_ai_export_into_chats_context_and_archive(home, tmp_path):
    convs = [_conv("u1", "Trip plan", [_human("Plan Lisbon", attachments=[{"file_name": "notes.txt",
                                                                           "extracted_content": "day 1: Alfama"}],
                                              files=[{"file_name": "map.png"}]),
                                       _ai("Here is a plan."), _human("Thanks")]),
             _conv("u2", "", [_human("What is 2+2?\nquick"), _ai("4")], updated="2026-10-05T10:00:00Z"),
             _conv("u3", "empty", [])]
    projects = [{"uuid": "p-1234567890", "name": "Brahma launch", "description": "Go-to-market",
                 "prompt_template": "Be terse.", "docs": [{"filename": "plan.md", "content": "# Plan\nship"}]},
                {"uuid": "p-starter", "name": "How to use Claude", "is_starter_project": True, "docs": []}]
    memories = [{"conversations_memory": "Works on Brahma.", "project_memories": {"p-1234567890": "Launch in Q1."}}]
    r = ci.bring_in(ci.read_claude_ai(_export(tmp_path, convs, projects, memories)), "Claude")
    assert (r["conversations"], r["added"], r["updated"], r["full"]) == (2, 2, 0, 0)

    s = chats.summary()
    assert [c["title"] for c in s["chats"]] == ["What is 2+2?", "Trip plan"]        # newest first, title from text
    assert s["groups"][0]["name"] == "Claude" and all(c["group"] == s["groups"][0]["id"] for c in s["chats"])
    trip = chats.get(s["chats"][1]["id"])
    assert trip["source"] == "claude.ai:u1" and trip["created"] < trip["updated"]
    first, reply = trip["messages"][:2]
    assert first["display"].startswith("Plan Lisbon") and "[Files not imported: map.png]" in first["display"]
    assert "[Attached file: notes.txt]\nday 1: Alfama" in first["content"]
    assert reply == {"role": "assistant", "content": "Here is a plan."}            # no thinking, no tool use

    ctx = home / "imports" / "claude" / "context"
    proj = ctx / "projects" / listdir(ctx / "projects")[0]
    assert proj.name.startswith("Brahma-launch-") and "Be terse." in (proj / "project.md").read_text()
    assert (proj / "docs" / "plan.md").read_text() == "# Plan\nship"
    assert len(listdir(ctx / "projects")) == 1                                        # starter project skipped
    mem = (ctx / "memories.md").read_text()
    assert "Works on Brahma." in mem and "## Brahma launch\n\nLaunch in Q1." in mem
    assert has_mode(ctx / "memories.md", 0o600) and has_mode(ctx, 0o700)
    arch_dir = home / "imports" / "claude" / "chats" / "claude.ai"
    arch = [arch_dir / n for n in listdir(arch_dir)]
    assert len(arch) == 2 and all(has_mode(p, 0o600) for p in arch)
    assert not any("someone@example.com" in p.read_text() for p in home.rglob("*.md"))   # users.json not read


def test_reimport_updates_instead_of_duplicating_and_keeps_user_moves(home, tmp_path):
    exp = _export(tmp_path, [_conv("u1", "One", [_human("hi"), _ai("hello")])], as_zip=False)
    ci.bring_in(ci.read_claude_ai(exp), "Claude")
    cid = chats.summary()["chats"][0]["id"]
    g = chats.apply({"op": "group_new", "name": "Mine"})["group"]
    chats.apply({"op": "move", "id": cid, "group": g["id"]})
    (tmp_path / "export" / "conversations.json").write_text(json.dumps(
        [_conv("u1", "One, renamed", [_human("hi"), _ai("hello"), _human("more")], updated="2026-11-01T00:00:00Z")]))
    r = ci.bring_in(ci.read_claude_ai(exp), "Claude")
    assert (r["added"], r["updated"]) == (0, 1)
    c = chats.get(cid)
    assert c["title"] == "One, renamed" and len(c["messages"]) == 3 and c["group"] == g["id"]
    assert len(chats.summary()["chats"]) == 1
    assert listdir(home / "imports" / "claude" / "chats" / "claude.ai") == ["One-renamed-u1.md"]


def test_reimport_keeps_a_chat_continued_here(home, tmp_path):
    exp = _export(tmp_path, [_conv("u1", "One", [_human("hi"), _ai("hello")])])
    ci.bring_in(ci.read_claude_ai(exp), "Claude")
    c = chats.get(chats.summary()["chats"][0]["id"])
    mine = c["messages"] + [{"role": "user", "content": "more"}, {"role": "assistant", "content": "a local reply"}]
    chats.apply({"op": "save", "id": c["id"], "messages": mine})
    r = ci.bring_in(ci.read_claude_ai(exp), "Claude")
    assert (r["added"], r["updated"]) == (0, 0) and chats.get(c["id"])["messages"] == mine


def test_a_huge_non_ascii_message_still_fits_the_store_and_joined_turns_show_all_typed_text(home):
    big = ci.Conversation("x:big", "Big", 1.0, 2.0, [{"role": "user", "content": "漢" * 390_000},
                                                     {"role": "assistant", "content": "ok"}])
    r = chats.import_chats(ci.split(big), "Claude")
    assert r["added"] == 1 and "characters cut" in chats.get(chats.summary()["chats"][0]["id"])["messages"][0]["content"]
    [m] = ci._merge([{"role": "user", "content": "hello"},
                     {"role": "user", "content": "see file\n\n[Attached file: a]\nbody", "display": "see file"}])
    assert m["display"] == "hello\n\nsee file" and m["content"].startswith("hello\n\nsee file\n\n[Attached")


def test_long_conversations_split_into_parts_and_stale_parts_go(home, tmp_path, monkeypatch):
    long = [m for i in range(450) for m in (_human(f"q{i}"), _ai(f"a{i}"))]
    exp = _export(tmp_path, [_conv("big", "Big", long)], as_zip=False)
    r = ci.bring_in(ci.read_claude_ai(exp), "Claude")
    titles = [c["title"] for c in chats.summary()["chats"]]
    assert r["split"] == 1 and titles == ["Big (part 3 of 3)", "Big (part 2 of 3)", "Big (part 1 of 3)"]
    assert sum(chats.get(c["id"])["messages"].__len__() for c in chats.summary()["chats"]) == 900
    (tmp_path / "export" / "conversations.json").write_text(json.dumps([_conv("big", "Big", long[:10])]))
    r = ci.bring_in(ci.read_claude_ai(exp), "Claude")
    assert r["removed"] == 3 and [c["title"] for c in chats.summary()["chats"]] == ["Big"]

    monkeypatch.setattr(ci, "MAX_MESSAGE_CHARS", 1000)
    huge = ci.Conversation("x:1", "Huge", 1.0, 2.0, [{"role": "user", "content": "z" * 5000}])
    [item] = ci.split(huge)
    assert len(item["messages"][0]["content"]) < 1200 and "4000 characters cut" in item["messages"][0]["content"]


def test_dry_run_writes_nothing(home, tmp_path):
    r = ci.bring_in(ci.read_claude_ai(_export(tmp_path, [_conv("u1", "a", [_human("x")])])), "Claude", dry_run=True)
    assert r["conversations"] == 1 and "added" not in r and not home.exists()


def test_not_an_export(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("nope")
    with pytest.raises(ValueError, match="Export data"):
        ci.read_claude_ai(str(f))


def _code_home(tmp_path):
    root = tmp_path / "claude"
    pd = root / "projects" / "-Users-me-proj"
    (pd / "memory").mkdir(parents=True)
    (pd / "memory" / "MEMORY.md").write_text("- [Speed](speed.md)")
    (root / "CLAUDE.md").write_text("global rules")
    work = tmp_path / "proj"
    work.mkdir()
    (work / "CLAUDE.md").write_text("project rules")
    big = "x" * (ci.BIG_TOOL_LINE + 10)
    rec = lambda t, content, **kw: {"type": t, "timestamp": kw.pop("ts", "2026-11-01T10:00:00Z"), "cwd": str(work),
                                     "sessionId": "s1", "message": {"role": t, "content": content}, **kw}
    lines = [
        {"type": "permission-mode", "permissionMode": "auto"},
        rec("user", "<command-name>/init</command-name><command-args>fast</command-args>"),
        rec("user", "<local-command-stdout>done</local-command-stdout>"),
        rec("user", "Fix the bug<system-reminder>secret context</system-reminder>", ts="2026-11-01T10:00:05Z"),
        rec("user", [{"type": "text", "text": "Caveat"}], isMeta=True),
        rec("assistant", [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "Looking."}]),
        rec("assistant", [{"type": "tool_use", "name": "Bash", "input": {"command": "cat .env"}}]),
        rec("user", [{"type": "tool_result", "content": "API_KEY=abc123"}]),
        rec("user", [{"type": "tool_result", "content": big}]),
        rec("assistant", [{"type": "text", "text": "Fixed it."}], ts="2026-11-01T11:00:00Z"),
        rec("assistant", [{"type": "text", "text": "side quest"}], isSidechain=True),
        {"type": "ai-title", "aiTitle": "Bug fix", "sessionId": "s1"},
        {"type": "custom-title", "customTitle": "The bug", "sessionId": "s1"},
    ]
    (pd / "s1.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\nnot json\n")
    (pd / "s2.jsonl").write_text(json.dumps(rec("assistant", [{"type": "text", "text": "no user turn"}])) + "\n")
    return root, work


def test_claude_code_sessions_text_only(home, tmp_path):
    root, work = _code_home(tmp_path)
    b = ci.read_claude_code(str(root))
    [c] = b.conversations                                    # s2 has no user turn
    assert c.source == "claude-code:s1" and c.title == "The bug" and c.where == str(work)
    assert c.messages == [{"role": "user", "content": "/init fast\n\nFix the bug"},
                          {"role": "assistant", "content": "Looking.\n\nFixed it."}]
    assert c.updated - c.created == 3600
    assert b.context == {"code-memory/Users-me-proj/MEMORY.md": "- [Speed](speed.md)",
                         "claude-md/CLAUDE.md": "global rules",
                         f"claude-md/{ci._folder(str(work))}/CLAUDE.md": "project rules"}
    r = ci.bring_in(b, "Claude Code")
    assert r["added"] == 1 and chats.summary()["groups"][0]["name"] == "Claude Code"
    import gzip
    blob = "".join(gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
                   for p in home.rglob("*") if p.is_file())
    assert "abc123" not in blob and "secret context" not in blob


def test_long_paths_get_short_folder_names_of_their_own():
    a, b = ("/Users/me/" + "deep/" * 30 + x for x in "ab")
    assert ci._folder(a) != ci._folder(b) and max(len(ci._folder(x)) for x in (a, b)) < 60
    assert ci._folder("/Users/me/proj") == "Users-me-proj"


def test_cli_import(home, tmp_path, capsys):
    root, _ = _code_home(tmp_path)
    exp = _export(tmp_path, [_conv("u1", "a", [_human("x")])])
    cli.main(["import", "claude", exp, "--code", "--claude-dir", str(root)])
    out = capsys.readouterr().out
    assert "claude.ai export: 1 conversations" in out and "Claude Code: 1 conversations" in out
    assert len(chats.summary()["chats"]) == 2
    with pytest.raises(SystemExit, match="Export data"):
        cli.main(["import", "claude"])
