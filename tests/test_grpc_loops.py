# SPDX-License-Identifier: AGPL-3.0-only
"""The suite's guard against a gRPC call that outlives its event loop (tests/conftest.py). On
Windows such a call's completion killed grpc.aio's poller thread and hung the rest of the suite."""
import asyncio
import gc
import threading
import time
from concurrent import futures

import conftest
import grpc

METHOD = "/brahma.test.Loops/Stream"


def _server(release: threading.Event):
    def stream(request, ctx):
        yield b"first"
        release.wait(10)                    # holds the call open until the test lets it end

    def unary(request, ctx):
        return request

    server = grpc.server(futures.ThreadPoolExecutor(4))
    server.add_generic_rpc_handlers([grpc.method_handlers_generic_handler("brahma.test.Loops", {
        "Stream": grpc.unary_stream_rpc_method_handler(stream),
        "Echo": grpc.unary_unary_rpc_method_handler(unary)})])
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    return server, port


def test_a_call_left_open_when_its_loop_closes_fails_its_test_by_name(request):
    release = threading.Event()
    server, port = _server(release)
    held = {}
    try:
        async def leave_open():
            held["channel"] = ch = grpc.aio.insecure_channel(f"127.0.0.1:{port}")
            held["call"] = call = ch.unary_stream(METHOD)(b"go", timeout=20)
            assert await call.read() == b"first"           # the stream stays open: the leak
        asyncio.run(leave_open())
        release.set()                                      # the call now completes, into a closed loop

        async def later_test():
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as ch:
                assert await ch.unary_unary("/brahma.test.Loops/Echo")(b"ping", timeout=10) == b"ping"
                t0 = time.monotonic()
                while len(conftest.grpc_leaks) < 2 and time.monotonic() - t0 < 10:
                    await asyncio.sleep(0.05)
                # without the guard, on Windows, this call never returns
                assert await ch.unary_unary("/brahma.test.Loops/Echo")(b"again", timeout=10) == b"again"
        asyncio.run(later_test())
        leaks = list(conftest.grpc_leaks)
        conftest.grpc_leaks.clear()
        me = request.node.nodeid
        assert leaks == [f"{me} (a gRPC call still open when its event loop closed)",
                         f"{me} (a gRPC call completed after its event loop closed)"]
    finally:
        release.set()
        held.clear()
        gc.collect()
        server.stop(0).wait(5)
    assert not conftest.grpc_leaks
