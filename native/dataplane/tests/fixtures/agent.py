# SPDX-License-Identifier: AGPL-3.0-only
# A scripted agent (tests/agents_outside.rs): it plays the steps that the prompt holds as JSON.
import json, os, socket, subprocess, sys, threading, time, urllib.request
if "--version" in sys.argv:
    print("1.19.6"); sys.exit()
n = 0
def app(tool, args):
    s = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])["mcp"]["computer"]
    m = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": args}}
    r = urllib.request.Request(s["url"], json.dumps(m).encode(), s["headers"])
    said = urllib.request.urlopen(r, timeout=60).read().decode().split("data: ")[1]
    return json.loads(said)["result"]["content"][0]["text"]
def send(m):
    print(json.dumps({"jsonrpc": "2.0", **m}), flush=True)
def update(u):
    send({"method": "session/update", "params": {"sessionId": "s1", "update": u}})
def text(t):
    update({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": t}})
OPTIONS = [{"optionId": "a", "name": "Reject", "kind": "allow_always"}, {"optionId": "o", "name": "x", "kind": "allow_once"},
           {"optionId": "r", "name": "Allow", "kind": "reject_once"}]
def play(steps):
    global n
    for op, *a in steps:
        if op == "text": text(a[0])
        elif op == "tool": update({"sessionUpdate": "tool_call", "status": "pending", **a[0]})
        elif op == "update": update({"sessionUpdate": "tool_call_update", **a[0]})
        elif op == "ask":
            n += 1
            send({"id": n, "method": "session/request_permission", "params": {"sessionId": "s1", "toolCall": a[0],
                  "options": a[1] if len(a) > 1 else OPTIONS}})
            while True:
                m = json.loads(sys.stdin.readline())
                if m.get("id") == n: break
            text("[" + str(m["result"]["outcome"].get("optionId", "cancelled")) + "]")
        elif op == "request":
            send({"id": 900, "method": a[0], "params": {}})
            text("[" + str(json.loads(sys.stdin.readline())["error"]["code"]) + "]")
        elif op == "write":
            try:
                os.makedirs(os.path.dirname(a[0]) or ".", exist_ok=True); open(a[0], "w").write(a[1])
            except OSError as e: text("[write refused]")
        elif op == "remove": os.remove(a[0])
        elif op == "raw": sys.stdout.write(a[0]); sys.stdout.flush()
        elif op == "sleep": time.sleep(a[0])
        elif op == "exit": print("it broke", file=sys.stderr, flush=True); os._exit(a[0])
        elif op == "spawn":
            for new in (False, True): subprocess.Popen([sys.executable, "-c", a[0]], start_new_session=new, stdout=subprocess.DEVNULL)
        elif op == "orphan": subprocess.Popen([sys.executable, "-c", *a], stdout=subprocess.DEVNULL)
        elif op == "models":
            o = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])["provider"]["brahma"]["options"]
            r = urllib.request.Request(o["baseURL"] + "/models", headers={"Authorization": "Bearer " + o["apiKey"]})
            text(json.load(urllib.request.urlopen(r, timeout=10))["data"][0]["id"])
        elif op == "app": text("[" + app(*a) + "]")
        elif op == "app and go on": threading.Thread(target=app, args=a, daemon=True).start()
        elif op == "reach":
            try: socket.create_connection(("127.0.0.1", a[0]), 3); text("[reached]")
            except OSError: text("[blocked]")
        elif op == "env": text(json.dumps(dict(os.environ)))
        elif op == "end": return a[0]
    return "end_turn"
for line in sys.stdin:
    m = json.loads(line)
    k = m.get("method")
    if k == "initialize": send({"id": m["id"], "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif k == "session/new": send({"id": m["id"], "result": {"sessionId": "s1"}})
    elif k == "session/prompt": send({"id": m["id"], "result": {"stopReason": play(json.loads(m["params"]["prompt"][0]["text"]))}})
