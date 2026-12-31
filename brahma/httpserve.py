# SPDX-License-Identifier: AGPL-3.0-only
"""The HTTP server the dashboard, the phone listener and mesh links run on.

A request can be answered before its body was read: a refusal (403, 413, 415) needs only the headers.
Closing the connection then, with body bytes unread or still on their way, resets it, and the caller
can lose the answer it was sent (on Windows the reset drops what the caller hadn't read yet). So this
server ends its side first, then reads and drops what the caller still sends until it closes, up to
LINGER_BYTES and LINGER_S.
"""
from __future__ import annotations

import socket
import time
from http.server import ThreadingHTTPServer

LINGER_BYTES = 64 * 1024
LINGER_S = 1.0


class LingeringServer(ThreadingHTTPServer):
    daemon_threads = True

    def finish_request(self, request, client_address):       # in the request's thread, never the accept loop
        super().finish_request(request, client_address)
        try:
            request.shutdown(socket.SHUT_WR)
            left, end = LINGER_BYTES, time.monotonic() + LINGER_S
            while left > 0 and (wait := end - time.monotonic()) > 0:
                request.settimeout(wait)
                got = len(request.recv(min(left, 16384)))
                if not got:
                    return
                left -= got
        except OSError:                                      # the caller is gone, or the time is up
            pass
