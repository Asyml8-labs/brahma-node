#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# A stand-in for brahma-hands (tests/agents_outside.rs): it uses no app, and writes down what it was told to do.
import json, os, sys
for line in sys.stdin:
    q = json.loads(line)
    a = q.get("args") or {}
    if q["op"] == "ready": ok = {"control": None, "pictures": None}
    elif q["op"] == "plan":
        ok = {"plan": q["tool"], "kind": "send" if q["tool"] == "press" else "look_up", "title": q["tool"] + " in " + a["app"],
              "detail": "", "app": {"name": a["app"], "path": "/apps/" + a["app"], "remember": True}}
    else:
        with open(os.path.abspath(__file__) + ".log", "a") as f: f.write(q["plan"] + "\n")
        ok = {"text": "a window"}
    print(json.dumps({"id": q["id"], "ok": ok}), flush=True)
