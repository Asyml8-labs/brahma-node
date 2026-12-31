# SPDX-License-Identifier: AGPL-3.0-only
"""brahma/download.py against a server that hangs up: before the headers, half way, and for good."""
from __future__ import annotations

import hashlib
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from brahma import cli, download

BODY = bytes(range(256)) * 20_000
SHA = hashlib.sha256(BODY).hexdigest()


@pytest.fixture
def site(monkeypatch):
    """`site.plan`: what each request gets, the last for all after it: a status, "hangup", or how many bytes come."""
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            s = self.server
            step = s.plan.pop(0) if len(s.plan) > 1 else s.plan[0]
            s.asked.append(self.headers.get("Range"))
            if step == "hangup":
                return self.connection.close()
            if step in (404, 503):
                return self.send_error(step)
            at = int(s.asked[-1][6:-1]) if s.asked[-1] and s.ranges else 0
            self.send_response(206 if at else 200)
            self.send_header("Content-Length", str(len(BODY) - at))
            self.end_headers()
            self.wfile.write(BODY[at:at + step])

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    srv.plan, srv.asked, srv.ranges = [len(BODY)], [], True
    srv.url = f"http://127.0.0.1:{srv.server_port}/model.onnx"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_a_lost_connection_is_tried_again_and_carries_on(site, tmp_path):
    site.plan = ["hangup", 503, 2_000_000, "hangup", len(BODY)]
    download.fetch(site.url, tmp_path / "m.onnx", SHA, log=lambda _: None)
    assert (tmp_path / "m.onnx").read_bytes() == BODY and os.listdir(tmp_path) == ["m.onnx"]
    assert site.asked == [None, None, None, "bytes=2000000-", "bytes=2000000-"]


def test_a_server_without_ranges_starts_over(site, tmp_path):
    site.plan, site.ranges = [2_000_000, len(BODY)], False
    download.fetch(site.url, tmp_path / "m.onnx", SHA, log=lambda _: None)
    assert (tmp_path / "m.onnx").read_bytes() == BODY


@pytest.mark.parametrize("step, requests", [("hangup", 1 + len(download.WAITS_S)), (1000, 1 + len(download.WAITS_S)), (404, 1)])
def test_it_gives_up_in_plain_words(site, tmp_path, step, requests):
    site.plan, site.ranges = [step], False                 # 1000: the same first bytes each time are no progress
    with pytest.raises(RuntimeError, match=r"127\.0\.0\.1 did not send m\.onnx \(.+\)\. Check the internet connection"):
        download.fetch(site.url, tmp_path / "m.onnx", SHA, log=lambda _: None)
    assert len(site.asked) == requests and not (tmp_path / "m.onnx").exists()


def test_settings_shows_the_reason_and_not_a_traceback(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))

    def fetch(*a):
        raise RuntimeError("huggingface.co did not send it")
    monkeypatch.setattr(download, "fetch", fetch)
    with pytest.raises(SystemExit, match="^huggingface.co did not send it$"):
        cli.main(["models", "add", "camera"])
