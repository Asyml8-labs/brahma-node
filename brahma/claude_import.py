# SPDX-License-Identifier: AGPL-3.0-only
"""Bring your Claude history into Brahma: ``brahma import claude [EXPORT] [--code] [--dry-run]``.

Sources (both are read on this machine; nothing is sent anywhere):

  claude.ai and the Claude apps   the data export: claude.ai > Settings > Privacy > Export data
                                  mails a link to a .zip; pass the .zip or its unpacked folder.
                                  Read: conversations.json, projects.json, memories.json.
  Claude Code (--code)            this machine's transcripts, ~/.claude/projects/*/*.jsonl, its
                                  memory files (projects/*/memory/*.md), ~/.claude/CLAUDE.md and
                                  the CLAUDE.md of each folder a session ran in.

Where it goes (BRAHMA_HOME, default ~/.brahma):

  chats                 chats.json (chats.import_chats), in the groups "Claude" and "Claude Code".
                        Importing again updates the same chats instead of adding copies.
  context               imports/claude/context/: project instructions and documents, memories,
                        CLAUDE.md and Code memory files, as Markdown. Brahma has no memory store,
                        so attach these to a chat (the paperclip) to give it that context.
  archive               imports/claude/chats/: every conversation in full as Markdown, also those
                        split into parts or left out because the chat store is full (500 chats).

Files are written 0600 in 0700 folders (privatefile.write_private). Only text is imported: tool
calls, tool results, thinking and file bytes are not (a Code transcript's tool results hold file
contents and command output, which can hold secrets). Text that claude.ai extracted from an
attachment is kept, folded into the user's message as the chat page does.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime

from . import chats
from .privatefile import write_private
from .privatefile import brahma_home

MAX_MEMBER_BYTES = 4 << 30          # a conversations.json larger than this is refused, not read
PART_BYTES = chats.MAX_CHAT_BYTES - (64 << 10)
MAX_MESSAGE_CHARS = 400_000         # one message longer than this is cut in the chat (kept in the archive)
BIG_TOOL_LINE = 20_000              # Code transcript lines with a tool result longer than this are skipped unparsed
EXPORT_HOWTO = ("claude.ai > Settings > Privacy > Export data. Claude mails a download link; pass the .zip "
                "(or the folder it unpacks to) to: brahma import claude PATH")


@dataclass
class Conversation:
    source: str                     # "claude.ai:<uuid>" or "claude-code:<session id>"
    title: str
    created: float
    updated: float
    messages: list[dict]            # [{role, content, display?}]
    where: str = ""                 # Code: the folder the session ran in


@dataclass
class Bundle:
    conversations: list[Conversation] = field(default_factory=list)
    context: dict[str, str] = field(default_factory=dict)     # relative path under context/ -> Markdown
    notes: list[str] = field(default_factory=list)


# -- small helpers ------------------------------------------------------------------------------

def _ts(v) -> float:
    if isinstance(v, (int, float)):
        return float(v / 1000 if v > 1e11 else v)
    if isinstance(v, str) and v:
        try:
            return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _slug(s: str, n: int = 60) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", s or "").strip("-.")[:n]
    return s or "untitled"


def _folder(path: str) -> str:
    """A folder name for `path`. A long one is cut and gets a hash: Windows refuses paths over 259 characters."""
    s = _slug(path, 1000)
    return s if len(s) <= 60 else f"{s[:50]}-{hashlib.sha256(path.encode(errors='replace')).hexdigest()[:8]}"


def _merge(msgs: list[dict]) -> list[dict]:
    """Join consecutive turns of one role (a Code reply arrives as several records)."""
    out: list[dict] = []
    for m in msgs:
        if not m["content"].strip():
            continue
        if out and out[-1]["role"] == m["role"]:
            prev = out[-1]
            if "display" in prev or "display" in m:
                prev["display"] = (prev.get("display", prev["content"]) + "\n\n" + m.get("display", m["content"])).strip()
            prev["content"] += "\n\n" + m["content"]
        else:
            out.append(dict(m))
    return out


def _first_user_line(msgs: list[dict]) -> str:
    for m in msgs:
        if m["role"] == "user":
            t = (m.get("display") or m["content"]).strip().splitlines()
            if t:
                return t[0][:80]
    return "Untitled"


# -- claude.ai export ---------------------------------------------------------------------------

def open_export(path: str, wanted, howto: str) -> dict:
    """{name: loader} for the export's files whose name `wanted` accepts, from a .zip or a folder."""
    path = os.path.expanduser(path)
    if os.path.isdir(path):
        def load(n):
            p = os.path.join(path, n)
            if os.path.getsize(p) > MAX_MEMBER_BYTES:
                raise ValueError(f"{n} is over {MAX_MEMBER_BYTES >> 30} GB; not read")
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        return {n: (lambda n=n: load(n)) for n in sorted(os.listdir(path))
                if wanted(n) and os.path.isfile(os.path.join(path, n))}
    if zipfile.is_zipfile(path):
        zf = zipfile.ZipFile(path)
        members = {os.path.basename(i.filename): i for i in zf.infolist()
                   if not i.is_dir() and wanted(os.path.basename(i.filename))}

        def load(n):
            i = members[n]
            if i.file_size > MAX_MEMBER_BYTES:
                raise ValueError(f"{n} is over {MAX_MEMBER_BYTES >> 30} GB; not read")
            with zf.open(i) as f:
                return json.load(f)
        return {n: (lambda n=n: load(n)) for n in sorted(members)}
    raise ValueError(f"{path} is neither a .zip nor a folder. Get the export at {howto}")


def _ai_text(m: dict) -> str:
    blocks = m.get("content")
    if isinstance(blocks, list):
        parts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        if any(p.strip() for p in parts):
            return "\n\n".join(p for p in parts if p)
    return m.get("text") if isinstance(m.get("text"), str) else ""


def _ai_message(m: dict) -> dict | None:
    role = {"human": "user", "user": "user", "assistant": "assistant"}.get(m.get("sender"))
    if role is None:
        return None
    text = _ai_text(m)
    if role == "assistant":
        return {"role": role, "content": text}
    files = []
    for a in m.get("attachments") or []:
        if isinstance(a, dict) and isinstance(a.get("extracted_content"), str) and a["extracted_content"].strip():
            files.append(f"[Attached file: {a.get('file_name') or 'file'}]\n{a['extracted_content']}")
    names = [f.get("file_name") for f in (m.get("files") or []) if isinstance(f, dict) and f.get("file_name")]
    if names:
        text = (text + "\n\n" if text else "") + "[Files not imported: " + ", ".join(names) + "]"
    if not files:
        return {"role": role, "content": text}
    return {"role": role, "content": (text + "\n\n" if text else "") + "\n\n".join(files), "display": text}


def read_claude_ai(path: str) -> Bundle:
    b = Bundle()
    files = {n: load() for n, load in open_export(
        path, ("conversations.json", "projects.json", "memories.json").__contains__, EXPORT_HOWTO).items()}
    convs = files.get("conversations.json")
    if convs is None:
        b.notes.append("no conversations.json in the export")
        convs = []
    for c in convs if isinstance(convs, list) else []:
        if not isinstance(c, dict) or not c.get("uuid"):
            continue
        msgs = [x for x in (_ai_message(m) for m in c.get("chat_messages") or [] if isinstance(m, dict)) if x]
        msgs = _merge(msgs)
        if not msgs:
            continue
        cr, up = _ts(c.get("created_at")), _ts(c.get("updated_at"))
        b.conversations.append(Conversation(f"claude.ai:{c['uuid']}", (c.get("name") or "").strip()
                                            or _first_user_line(msgs), cr, max(up, cr), msgs))
    projects = files.get("projects.json") or []
    for p in projects if isinstance(projects, list) else []:
        if not isinstance(p, dict) or p.get("is_starter_project"):
            continue
        name = p.get("name") or "Project"
        d = f"projects/{_slug(name)}-{str(p.get('uuid', ''))[:8]}"
        head = [f"# {name}", ""]
        if p.get("description"):
            head += [p["description"], ""]
        if p.get("prompt_template"):
            head += ["## Project instructions", "", p["prompt_template"], ""]
        b.context[f"{d}/project.md"] = "\n".join(head)
        for doc in p.get("docs") or []:
            if isinstance(doc, dict) and isinstance(doc.get("content"), str):
                fn = _slug(doc.get("filename") or "document", 80)
                b.context[f"{d}/docs/{fn if fn.endswith('.md') else fn + '.md'}"] = doc["content"]
    mems = files.get("memories.json")
    if mems:
        b.context["memories.md"] = "# Claude memories\n\n" + _memories_md(mems, projects)
    return b


def _memories_md(mems, projects) -> str:
    """memories.json's shape is not documented; render every text in it, naming project uuids."""
    names = {p.get("uuid"): p.get("name") for p in projects if isinstance(p, dict)} if isinstance(projects, list) else {}
    out: list[str] = []

    def walk(v, label):
        if isinstance(v, str):
            if v.strip():
                out.append(f"## {label}\n\n{v.strip()}\n" if label else v.strip() + "\n")
        elif isinstance(v, dict):
            for k, x in v.items():
                if k in ("uuid", "account_uuid", "created_at", "updated_at"):
                    continue
                walk(x, names.get(k) or k.replace("_", " "))
        elif isinstance(v, list):
            for x in v:
                walk(x, label)
    walk(mems, "")
    return "\n".join(out)


# -- Claude Code ----------------------------------------------------------------------------------

_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
_TAG = re.compile(r"<(command-name|command-args|command-message)>(.*?)</\1>", re.S)
_SKIP_USER = ("<local-command-stdout>", "<local-command-stderr>", "<local-command-caveat>",
              "<bash-stdout>", "<bash-stderr>", "<task-notification>", "[Request interrupted")


def _code_user_text(c) -> str:
    if isinstance(c, list):
        c = "\n\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    if not isinstance(c, str):
        return ""
    c = _REMINDER.sub("", c).strip()
    if c.startswith(_SKIP_USER):
        return ""
    if "<command-name>" in c:
        tags = {k: v.strip() for k, v in _TAG.findall(c)}
        c = (tags.get("command-name", "") + " " + tags.get("command-args", "")).strip()
    return c


def read_session(path: str) -> Conversation | None:
    msgs: list[dict] = []
    title = ai_title = ""
    first = last = 0.0
    cwd = ""
    sid = os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if len(line) > BIG_TOOL_LINE and '"type":"tool_result"' in line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d.get("type")
            if t == "custom-title" and isinstance(d.get("customTitle"), str):
                title = d["customTitle"]
                continue
            if t == "ai-title" and isinstance(d.get("aiTitle"), str):
                ai_title = d["aiTitle"]
                continue
            if t not in ("user", "assistant") or d.get("isSidechain") or d.get("isMeta") or d.get("isApiErrorMessage"):
                continue
            m = d.get("message") or {}
            if t == "user":
                text = _code_user_text(m.get("content"))
            else:
                c = m.get("content")
                text = "\n\n".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text") \
                    if isinstance(c, list) else (c if isinstance(c, str) else "")
            if not text.strip():
                continue
            ts = _ts(d.get("timestamp"))
            first = first or ts
            last = max(last, ts)
            cwd = cwd or d.get("cwd") or ""
            msgs.append({"role": t, "content": text})
    msgs = _merge(msgs)
    if not any(m["role"] == "user" for m in msgs):
        return None
    return Conversation(f"claude-code:{sid}", title or ai_title or _first_user_line(msgs), first, max(last, first),
                        msgs, cwd)


def claude_dir() -> str:
    return os.path.expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "~/.claude")


def read_claude_code(root: str | None = None) -> Bundle:
    root = root or claude_dir()
    b = Bundle()
    proj = os.path.join(root, "projects")
    if not os.path.isdir(proj):
        b.notes.append(f"no Claude Code transcripts in {proj}")
        return b
    cwds = set()
    for d in sorted(os.listdir(proj)):
        pd = os.path.join(proj, d)
        if not os.path.isdir(pd):
            continue
        for fn in sorted(os.listdir(pd)):
            if fn.endswith(".jsonl"):
                c = read_session(os.path.join(pd, fn))
                if c:
                    b.conversations.append(c)
                    if c.where:
                        cwds.add(c.where)
        mem = os.path.join(pd, "memory")
        if os.path.isdir(mem):
            for fn in sorted(os.listdir(mem)):
                if fn.endswith(".md") and os.path.isfile(os.path.join(mem, fn)):
                    with open(os.path.join(mem, fn), encoding="utf-8", errors="replace") as f:
                        b.context[f"code-memory/{_folder(d)}/{fn}"] = f.read()
    for p, name in [(os.path.join(root, "CLAUDE.md"), "CLAUDE.md")] + \
            [(os.path.join(c, n), f"{_folder(c)}/{n}") for c in sorted(cwds) for n in ("CLAUDE.md", "CLAUDE.local.md")]:
        if os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                b.context[f"claude-md/{name}"] = f.read()
    return b


# -- into Brahma --------------------------------------------------------------------------------

def split(c: Conversation) -> list[dict]:
    """The chat-store items for one conversation: parts of at most MAX_MESSAGES messages and
    PART_BYTES, with any single message over MAX_MESSAGE_CHARS cut (the archive keeps it whole)."""
    def fit(m):
        full, keep, out = m["content"], MAX_MESSAGE_CHARS, m
        while True:
            if keep < len(full):
                out = m | {"content": full[:keep] + f"\n\n[{len(full) - keep} characters cut; the whole text is "
                           f"in BRAHMA_HOME/imports/{origin(c.source)}/chats]"}
            # the store limits the saved JSON, where one non-ASCII character takes 6 bytes
            if not keep or len(json.dumps(out)) + 3 <= PART_BYTES:
                return out
            keep = min(keep, len(full)) // 2
    parts, cur, size = [], [], 2
    for m in map(fit, c.messages):
        n = len(json.dumps(m)) + 1
        if cur and (len(cur) >= chats.MAX_MESSAGES or size + n > PART_BYTES):
            parts.append(cur)
            cur, size = [], 2
        cur.append(m)
        size += n
    if cur:
        parts.append(cur)
    if len(parts) == 1:
        return [{"source": c.source, "title": c.title, "created": c.created, "updated": c.updated,
                 "messages": parts[0]}]
    return [{"source": f"{c.source}#{i}", "title": f"{c.title} (part {i} of {len(parts)})", "created": c.created,
             "updated": c.updated - (len(parts) - i) * 0.001, "messages": p} for i, p in enumerate(parts, 1)]


def origin(source: str) -> str:
    """The folder under imports/ a conversation belongs to: "chatgpt", or "claude" for both of Claude's sources."""
    return "chatgpt" if source.startswith("chatgpt:") else "claude"


def _archive_md(c: Conversation) -> str:
    when = datetime.fromtimestamp(c.created).isoformat(timespec="minutes") if c.created else "unknown"
    who = {"chatgpt": "ChatGPT", "claude": "Claude"}[origin(c.source)]
    out = [f"# {c.title}", "", f"- source: {c.source}", f"- started: {when}"]
    if c.where:
        out.append(f"- folder: {c.where}")
    out.append("")
    for m in c.messages:
        out += [f"## {'You' if m['role'] == 'user' else who}", "", m["content"], ""]
    return "\n".join(out)


def import_dir(kind: str = "claude") -> str:
    return os.path.join(brahma_home(), "imports", kind)


def _write(kind: str, rel: str, text: str) -> None:
    base = import_dir(kind)
    p = os.path.normpath(os.path.join(base, rel))
    if not p.startswith(base + os.sep):
        raise ValueError(f"refusing to write outside {base}: {rel}")
    d, todo = os.path.dirname(p), []
    while not os.path.isdir(d):            # every folder this makes is 0700 (makedirs gives parents 0777 & ~umask)
        todo.append(d)
        d = os.path.dirname(d)
    for d in reversed(todo):
        os.mkdir(d, 0o700)
    write_private(p, text)


def bring_in(bundle: Bundle, group: str, *, into: str = "claude", chats_too: bool = True, dry_run: bool = False) -> dict:
    items = [it for c in bundle.conversations for it in split(c)]
    report = {"conversations": len(bundle.conversations), "chat_items": len(items),
              "split": sum(1 for c in bundle.conversations if len(split(c)) > 1),
              "context_files": len(bundle.context), "notes": bundle.notes}
    if dry_run:
        return report
    for c in bundle.conversations:
        kind, _, ident = c.source.partition(":")
        name = f"{_slug(c.title, 50)}-{_slug(ident, 40)}.md"
        for old in glob.glob(os.path.join(glob.escape(os.path.join(import_dir(into), "chats", kind)), f"*-{_slug(ident, 40)}.md")):
            if os.path.basename(old) != name:                  # this conversation under an earlier title
                os.unlink(old)
        _write(into, f"chats/{kind}/{name}", _archive_md(c))
    for rel, text in bundle.context.items():
        _write(into, f"context/{rel}", text)
    if chats_too and items:
        report |= chats.import_chats(items, group)
    report["folder"] = import_dir(into)
    return report
