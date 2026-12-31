# SPDX-License-Identifier: AGPL-3.0-only
"""Saved chats and their groups, kept on this machine, one file per chat (mode 0600):

    BRAHMA_HOME/chats/index.json     {version: 2, groups: [{id, name, collapsed}],
                                      chats: [{id, title, group, created, updated, n, source?}]}
    BRAHMA_HOME/chats/<id>.json.gz   one chat in Brahma's chat format: {version: 2, id, title, group,
                                      created, updated, source?, messages: [{role, content, display?,
                                      privacy?, reaction?, versions?}]}, compact JSON, gzip-compressed

The store accepts and retains one of like, love, dislike, done, laugh, thanks, ship per message; any other
value is dropped. A message may also carry a `reply_to`, {index, excerpt}, pointing at an earlier message.

The index is the authority for titles, groups and order; each chat file also carries them, so a
chat file stands on its own (it can be copied or backed up as is). Listing reads only the index,
and opening or saving a chat touches only its own file, so a large history stays fast. A chat
file is written before the index names it, and the index drops a chat before its file goes.

The chat page's left pane lists them. Nothing here leaves the machine: the files are written by
the node's dashboard, which answers only this machine's own pages (dashboard.same_machine). On a
node served to a team (the team listener, teamfront.rs), each signed-in account has its own folder,
BRAHMA_HOME/users/<account id>/chats/, and no one else's chats are visible to it.

An older store, one chats.json holding everything (version 1), is moved into this layout the
first time it is read, and kept as chats.json.v1 beside it. A chats.json that appears again (a
process still running the old code saved a chat) is merged in the same way on the next read.

    GET  /api/chats            {groups: [{id, name, collapsed}], chats: [{id, title, group, updated, n}]}
    GET  /api/chats/<id>       one chat with its messages
    POST /api/chats            {"op": ..., ...} (ops below); answers with the listing, or the chat

Ops: new {title?, group?} · save {id, messages, title?, seen?} · rename {id, title} · move {id, group|null}
· delete {id} · group_new {name, icon?} · group_rename {id, name} · group_icon {id, icon|null}
· group_collapse {id, collapsed} · group_delete {id} (its chats become ungrouped).
A save whose `seen` (the chat's `updated` when the page last read or saved it) is out of date is
refused (409), so a window left open never writes over what a phone or another window added.
Ids are made here; titles, names, message counts and sizes are capped. A message may carry a
`reaction` (one of REACTIONS); any other value is dropped. A message may also carry a
`reply_to`, {index, excerpt}, pointing at an earlier message: a reply_to whose index is not an int
at an earlier place (0 <= index < position), or whose excerpt is not text, is dropped, and the
excerpt is trimmed to 200 characters. An edited message, or a reply asked for again, carries its other
versions as `versions`, {at, tails} (native/dataplane/src/chats.rs).

`import_chats` (used by `brahma import`, claude_import.py) adds or updates chats in one locked
write, keeping their own times and a `source` key, so importing again updates the same chats.
Writes take a file lock (chats/.lock), because request threads, the CLI and the node's dashboard
all write the same store.

The store itself is Rust (native/dataplane/src/chats.rs, through brahma._native.Chats); this
module is its Python face: it picks the account (set_scope) and BRAHMA_HOME, passes values across
as JSON, and turns the store's refusals into ChatError with the same message and HTTP status.
"""
from __future__ import annotations

import json
import re
import threading

from . import _native
from .privatefile import brahma_home

MAX_CHATS = _native.CHAT_MAX_CHATS          # the index lists every chat; chats themselves are separate files
MAX_GROUPS = _native.CHAT_MAX_GROUPS
MAX_MESSAGES = _native.CHAT_MAX_MESSAGES
MAX_CHAT_BYTES = _native.CHAT_MAX_BYTES
MAX_TITLE = _native.CHAT_MAX_TITLE
REACTIONS = tuple(_native.CHAT_REACTIONS)   # one per message, set from the chat page
GROUP_ICONS = tuple(_native.CHAT_GROUP_ICONS)
ID_RE = re.compile(r"[a-f0-9]{16}")                # used with fullmatch: no trailing newline


class ChatError(ValueError):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


_scope = threading.local()


def set_scope(uid: str | None) -> None:
    """Whose chats this request thread reads and writes. None (127.0.0.1) is the machine's own
    file; an account signed in over the team listener (teamfront.rs) gets its own."""
    _scope.uid = uid if isinstance(uid, str) and ID_RE.fullmatch(uid) else None


def _store() -> _native.Chats:
    return _native.Chats(brahma_home(), getattr(_scope, "uid", None))


def _call(f, *args):
    try:
        return f(*args)
    except _native.ChatStoreError as e:
        raise ChatError(*e.args) from None


def _dumps(v) -> str:
    try:
        return json.dumps(v, allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ChatError(f"not JSON: {e}") from None


def store_dir() -> str:
    return str(_store().dir())


def path() -> str:
    """The index of this account's chats."""
    return str(_store().index_path())


def summary() -> dict:
    """{groups, file, chats: [{id, title, group, updated, n}]}, newest first; `file` (the store's
    folder) only for the machine's own pages."""
    return json.loads(_call(_store().summary))


def get(chat_id: str) -> dict:
    """One chat with its messages. Writes are atomic renames, so reading takes no lock."""
    return json.loads(_call(_store().get, chat_id if isinstance(chat_id, str) else ""))


def apply(body: dict) -> dict:
    """One change to the store. Returns the listing, plus the chat for new/save."""
    return json.loads(_call(_store().apply, _dumps(body)))


def import_chats(items: list[dict], group_name: str) -> dict:
    """Add or update imported chats in one write. Each item is {source, title, created, updated,
    messages}; `source` (text, at most 200 characters) identifies it, and "<base>#<n>" marks part n
    of one source split into parts. A chat already imported with the same source gets the new
    title, messages and time, and stays in whatever group the user moved it to (a chat saved here
    after the item's `updated` is left as it is); parts of a base that are no longer sent are
    removed. New chats go into the group `group_name` (made if missing), newest first, until
    MAX_CHATS; the rest are counted in `full`. Returns {added, updated, removed, full, group}."""
    return json.loads(_call(_store().import_chats, _dumps(items), str(group_name)))


def heal() -> dict:
    """Under the store lock, remove what an interrupted write left: temporary files and chat files
    the index does not name. Returns {tmp, orphans}."""
    tmp, orphans = _call(_store().heal)
    return {"tmp": tmp, "orphans": orphans}


def all_chats() -> list[dict]:
    """Every chat with its messages, for `brahma personal`. A chat file that cannot be read
    gives no messages; a chat deleted while this runs is left out."""
    return json.loads(_call(_store().all_chats))


def imported_sources(*, read_only: bool = False) -> set[str]:
    """The `source` of every imported chat (parts as "<base>#<n>"). `read_only` (a dry run): the
    index and a chats.json not yet moved (version 1) as they are, without moving it."""
    return set(json.loads(_call(_store().imported_sources, read_only)))


def messages(v) -> list[dict]:
    """A chat's messages checked and cleaned as a save does; ChatError when they are refused."""
    return json.loads(_call(_native.chat_messages, _dumps(v)))


def keep_reactions(old, new: list[dict]) -> list[dict]:
    """`new` with the reactions, notes and reply_to of `old` carried over, message by message, where
    the message at the same place has the same role and content: saving a chat again does not wipe the
    owner's reactions or an assistant message's notes, or drop a reply's link to the message it answers.
    `new` is updated in place and returned."""
    new[:] = json.loads(_call(_native.chat_keep_reactions, _dumps(old if isinstance(old, list) else None),
                              _dumps(new)))
    return new
