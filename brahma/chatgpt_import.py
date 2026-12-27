# SPDX-License-Identifier: AGPL-3.0-only
"""Bring your ChatGPT history into Brahma: ``brahma import chatgpt EXPORT [--dry-run]``.

The data export: ChatGPT > Settings > Data controls > Export data mails a link to a .zip. Pass the
.zip or its unpacked folder. It is read on this machine; nothing is sent anywhere. Read:
conversations.json, or conversations-000.json, -001 and so on in a large export.

A conversation is a tree there: editing a message or asking again adds a branch. The branch ChatGPT
shows (`current_node` and its parents) is the one imported. Only what the two of you wrote is: not
the model's reasoning, tool calls and their results, hidden messages, or files (their names are
listed). Custom instructions go to imports/chatgpt/context/custom-instructions.md. Everything else
is as for Claude (claude_import.py): the chats in the group "ChatGPT", an archive under
imports/chatgpt/chats/.
"""
from __future__ import annotations

import re

from .claude_import import Bundle, Conversation, _first_user_line, _merge, _ts, open_export

EXPORT_HOWTO = ("ChatGPT > Settings > Data controls > Export data. OpenAI mails a download link; pass the .zip "
                "(or the folder it unpacks to) to: brahma import chatgpt PATH")
_SHARD = re.compile(r"conversations(-\d+)?\.json")
# where a web answer cites its sources: private-use marks around ids that mean nothing outside ChatGPT
_CITES = re.compile("\ue200.*?\ue201|\u3010[^\u3010\u3011]*\u2020[^\u3010\u3011]*\u3011", re.S)


def _branch(conv: dict) -> list[dict]:
    """The messages ChatGPT shows, oldest first: from `current_node` up to the root."""
    nodes = conv.get("mapping")
    if not isinstance(nodes, dict):
        return []
    at = conv.get("current_node")
    if at not in nodes:                              # the newest message with nothing after it
        leaves = [k for k, n in nodes.items() if isinstance(n, dict) and n.get("message") and not n.get("children")]
        at = max(leaves, key=lambda k: _ts(nodes[k]["message"].get("create_time")), default=None)
    out, seen = [], set()
    while at in nodes and at not in seen and isinstance(nodes[at], dict):
        seen.add(at)
        if isinstance(nodes[at].get("message"), dict):
            out.append(nodes[at]["message"])
        at = nodes[at].get("parent")
    return out[::-1]


def _message(m: dict) -> dict | None:
    role = (m.get("author") or {}).get("role")
    meta, content = m.get("metadata") or {}, m.get("content") or {}
    if role not in ("user", "assistant") or meta.get("is_visually_hidden_from_conversation"):
        return None
    if m.get("recipient") not in (None, "all") or content.get("content_type") not in ("text", "multimodal_text"):
        return None                                  # a tool call, or reasoning
    parts, media = [], 0
    for p in content.get("parts") or []:
        if isinstance(p, dict):                      # a voice message carries what was said as text
            media += not isinstance(p.get("text"), str)
            p = p.get("text")
        if isinstance(p, str) and p.strip():
            parts.append(p)
    text = _CITES.sub("", "\n\n".join(parts)).strip()
    names = [a["name"] for a in meta.get("attachments") or [] if isinstance(a, dict) and isinstance(a.get("name"), str)]
    if names or media:
        text = (text + "\n\n" if text else "") + f"[Files not imported: {', '.join(names) or media}]"
    return {"role": role, "content": text}


def _instructions(m: dict) -> str | None:
    """The custom instructions a message carries, "" once they were cleared; None for any other message."""
    c = m.get("content") or {}
    if c.get("content_type") != "user_editable_context":
        return None
    return "\n\n".join(v.strip() for v in (c.get("user_profile"), c.get("user_instructions")) if isinstance(v, str) and v.strip())


def read_chatgpt(path: str) -> Bundle:
    b = Bundle()
    shards = open_export(path, _SHARD.fullmatch, EXPORT_HOWTO)
    if not shards:
        raise ValueError(f"no conversations.json in {path}. Get the export at {EXPORT_HOWTO}")
    newest, instructions = 0.0, ""
    for load in shards.values():
        convs = load()
        for c in convs if isinstance(convs, list) else []:
            ident = isinstance(c, dict) and (c.get("conversation_id") or c.get("id"))
            if not ident:
                continue
            branch = _branch(c)
            cr, up = _ts(c.get("create_time")), _ts(c.get("update_time"))
            said = next((s for m in branch if (s := _instructions(m)) is not None), None)
            if said is not None and cr >= newest:                # a chat keeps the ones it began with: take the newest chat's
                newest, instructions = cr, said
            msgs = _merge([x for x in map(_message, branch) if x])
            if msgs:
                b.conversations.append(Conversation(f"chatgpt:{ident}", (c.get("title") or "").strip()
                                                    or _first_user_line(msgs), cr, max(up, cr), msgs))
    if instructions:
        b.context["custom-instructions.md"] = "# ChatGPT custom instructions\n\n" + instructions + "\n"
    return b
