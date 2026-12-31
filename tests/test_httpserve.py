# SPDX-License-Identifier: AGPL-3.0-only
"""A caller gets the answer to a request that was refused before its body was read (brahma/httpserve.py)."""
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from brahma import httpserve, meshlink, phone


class Refuses(BaseHTTPRequestHandler):
    def do_POST(self):
        self.send_error(415)

    def log_message(self, *a):
        pass


def _capped():
    return phone.CappedServer(("127.0.0.1", 0), Refuses)


def _mesh_link():
    return meshlink.serve(SimpleNamespace(listen="127.0.0.1:0"), store=None)


@pytest.fixture
def serving():
    started = []

    def start(srv):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return srv.server_address[1]
    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def _post(port, length, content_type="text/plain"):
    c = socket.create_connection(("127.0.0.1", port), timeout=5)
    c.sendall(f"POST {meshlink.DERIVE_PATH} HTTP/1.1\r\nHost: x\r\nContent-Type: {content_type}\r\n"
              f"Content-Length: {length}\r\n\r\n".encode())
    return c


@pytest.mark.parametrize("server", [_capped, _mesh_link])
def test_a_refusal_survives_a_body_that_comes_after_it(serving, server):
    c = _post(serving(server()), length=2)
    time.sleep(0.2)                                 # the refusal is sent by now
    c.sendall(b"{")                                 # to a closed connection, this byte is what resets it
    time.sleep(0.2)
    c.sendall(b"}")                                 # and this one fails on every system
    with c, c.makefile("rb") as answer:
        assert answer.readline().split()[1] == b"415"


@pytest.mark.parametrize("pause, least", [(0.05, 0.5), (0, 0)])
def test_a_caller_that_never_stops_sending_is_cut_off(serving, monkeypatch, pause, least):
    """By time when it is slow, by size when it is fast."""
    monkeypatch.setattr(httpserve, "LINGER_S", 1.0 if pause else 30.0)
    srv = _capped()
    c = _post(serving(srv), length=1 << 30)
    began = time.monotonic()
    with c, pytest.raises(OSError):
        while time.monotonic() - began < 8:
            c.sendall(b"x" * (1 if pause else 8192))
            time.sleep(pause)
    assert least <= time.monotonic() - began < 5     # Windows ticks in 16 ms: a fast cut-off can read 0
    while srv.active and time.monotonic() - began < 8:       # and its place is free again
        time.sleep(0.02)
    assert not srv.active


def test_a_connection_past_the_cap_does_not_hold_up_the_others(serving):
    srv = phone.CappedServer(("127.0.0.1", 0), Refuses, max_per_ip=1)
    port = serving(srv)
    with _post(port, length=2):                     # keeps its place for LINGER_S
        time.sleep(0.2)
        began = time.monotonic()
        for _ in range(20):
            with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                try:
                    assert c.recv(1) == b""
                except ConnectionResetError:
                    pass
        assert srv.refused == 20 and time.monotonic() - began < 0.5
