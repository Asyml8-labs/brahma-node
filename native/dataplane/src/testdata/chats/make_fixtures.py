# SPDX-License-Identifier: AGPL-3.0-only
"""Writes the chat stores chats_tests.rs reads, with the Python store brahma/chats.py had before it
became a wrapper over the Rust one (as in commit 8b4be743), so the Rust store is checked against
files that store made:

    v2/        BRAHMA_HOME with chats/index.json and <id>.json.gz (gzip level 6), groups with
               icons, an account's store under users/<account>/chats/
    v1/        BRAHMA_HOME with a version 1 chats.json (everything in one file)

To write them again, run it from the root of a checkout of that commit:
PYTHONPATH=. python native/dataplane/src/testdata/chats/make_fixtures.py
(run against today's brahma/chats.py it would only write what the Rust store writes).
"""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
V2, V1 = os.path.join(HERE, "v2"), os.path.join(HERE, "v1")
for d in (V2, V1):
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(V1)
os.environ["BRAHMA_HOME"] = V2

from brahma import chats  # noqa: E402

MESSAGES = [
    {"role": "user", "content": "Caf\u00e9 \u6f22\u5b57 \U0001f600 and a cut emoji \ud83d", "display": "Caf\u00e9?"},
    {"role": "assistant", "content": "Yes.\n\t\"quoted\" \\ back", "privacy": "mesh", "reaction": "love",
     "notes": [{"kind": "model", "title": "Model", "text": "granite"}]},
    {"role": "user", "content": "And then?", "reply_to": {"index": 1, "excerpt": "Yes."}, "reaction": "ship"},
    {"role": "assistant", "content": "lorem ipsum " * 400},
]
chats.import_chats([
    {"source": "claude.ai:one", "title": "  First   chat ", "created": 1700000000.25, "updated": 1700000100.5,
     "messages": MESSAGES},
    {"source": "claude.ai:two#1", "title": "Second (part 1)", "created": 1700000000.0, "updated": 1700000050.0,
     "messages": [{"role": "user", "content": "part one"}]},
], "From Claude")
g = chats.apply({"op": "group_new", "name": "Science", "icon": "\U0001f9ea"})["group"]
two = next(c["id"] for c in chats.summary()["chats"] if c["title"] == "Second (part 1)")
chats.apply({"op": "move", "id": two, "group": g["id"]})
chats.set_scope("a" * 16)
chats.import_chats([{"source": "acct:x", "title": "Mine", "updated": 1700000200.0,
                     "messages": [{"role": "user", "content": "only mine"}]}], "Imported")
chats.set_scope(None)
for root, _, files in os.walk(V2):
    for f in files:
        if f == ".lock":
            os.unlink(os.path.join(root, f))

old = {"version": 1, "groups": [{"id": "1" * 16, "name": "Old group", "collapsed": True}],
       "chats": [{"id": "2" * 16, "title": "Old chat", "group": "1" * 16, "created": 1600000000.0,
                  "updated": 1600000001.5, "source": "claude.ai:old",
                  "messages": [{"role": "user", "content": "na\u00efve \ud800"},
                               {"role": "assistant", "content": "ok", "reaction": "like"}]},
                 {"id": "../escape", "title": "skipped"}]}
with open(os.path.join(V1, "chats.json"), "w") as f:
    json.dump(old, f)
