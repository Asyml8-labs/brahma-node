# SPDX-License-Identifier: AGPL-3.0-only
"""`brahma mcp serve` over real stdio: what `claude mcp add brahma -- brahma mcp serve` starts. The
tools themselves are Rust, tested there (native/dataplane/src/mcpserver.rs)."""
import json
import os
import subprocess
import sys
import threading

import pytest

from brahma import controlclient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.skipif(controlclient.find_binary() is None, reason="needs brahma-expertd")
def test_stdio_end_to_end(tmp_path):
    call = lambda i, name, args: {"jsonrpc": "2.0", "id": i, "method": "tools/call",  # noqa: E731
                                  "params": {"name": name, "arguments": args}}
    p = subprocess.Popen([sys.executable, "-m", "brahma.cli", "mcp", "serve"], text=True, encoding="utf-8",
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         env={**os.environ, "BRAHMA_HOME": str(tmp_path), "PYTHONPATH": ROOT})
    limit = threading.Timer(60, p.kill)                 # a server that stops answering fails the test, not hangs it
    limit.start()

    def ask(message):
        p.stdin.write(json.dumps(message) + "\n")
        p.stdin.flush()
        answer = json.loads(p.stdout.readline())        # nothing but MCP messages on stdout
        assert answer["id"] == message["id"], answer
        return answer["result"]

    try:
        hello = ask({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}})
        assert hello["serverInfo"]["name"] == "brahma" and "tools" in hello["capabilities"]
        p.stdin.write('{"jsonrpc": "2.0", "method": "notifications/initialized"}\n')
        names = sorted(t["name"] for t in ask({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["tools"])
        assert names == ["ask", "get_chat", "save_chat", "save_note", "search_chats"]
        saved = json.loads(ask(call(3, "save_note", {"title": "From stdio", "text": "hello"}))["content"][0]["text"])
        assert saved["status"] == "added"
        found = json.loads(ask(call(4, "search_chats", {"query": ""}))["content"][0]["text"])
        assert found["chats"] == [] and found["untrusted"] is True
        assert ask(call(5, "ask", {"prompt": "hi"}))["isError"] is True          # no node on this machine
        p.stdin.close()                                 # the client quit: the server ends by itself
        assert p.wait(timeout=30) == 0
    finally:
        limit.cancel()
        p.kill()
        p.wait()
        p.stdout.close()
    assert (tmp_path / "imports/claude/context/notes/from-stdio.md").read_text(encoding="utf-8").startswith("# From stdio")
