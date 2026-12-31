# SPDX-License-Identifier: AGPL-3.0-only
"""The installable app (native/dataplane/src/pages.rs): every page links the manifest, and the
manifest and its icons are answered without the launch key while everything else still needs it."""
import asyncio
import http.client
import json
import socket
import struct

from brahma import _native, pages
from brahma.dashboard import Dashboard
from test_media import FakeCoord

FILES = {"/app/manifest.webmanifest": "application/manifest+json", "/app/icon-192.png": "image/png",
         "/app/icon-512.png": "image/png"}


def test_pages_link_the_manifest_and_its_icons_exist():
    for page in (pages.render("/"), pages.render("/chat")):
        assert 'rel="manifest" href="/app/manifest.webmanifest"' in page and "apple-touch-icon" in page
    ctype, manifest = _native.page_file("/app/manifest.webmanifest")
    assert ctype == FILES["/app/manifest.webmanifest"]
    m = json.loads(manifest)
    assert m["display"] == "standalone" and m["start_url"] == "/chat"
    for icon in m["icons"]:
        ctype, png = _native.page_file(icon["src"])
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert "%dx%d" % struct.unpack(">II", png[16:24]) == icon["sizes"]       # IHDR width, height
        assert ctype == icon["type"] == FILES[icon["src"]]


async def test_app_files_need_no_key_and_nothing_else_opens():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    dash = Dashboard(FakeCoord(), port)
    await dash.start()

    def get_sync(path, host="127.0.0.1"):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.putrequest("GET", path, skip_host=True)
        c.putheader("Host", f"{host}:{port}")
        c.endheaders()
        r = c.getresponse()
        return r.status, r.getheader("Content-Type"), r.read()

    async def get(*a, **k):
        return await asyncio.to_thread(get_sync, *a, **k)
    try:
        for path, ctype in FILES.items():
            assert (await get(path))[:2] == (200, ctype)
        assert (await get("/app/manifest.webmanifest"))[2] == _native.page_file("/app/manifest.webmanifest")[1]
        assert (await get("/app/manifest.webmanifest", host="rebind.example"))[0] == 403    # the Host rule still applies
        # the guide too: the app opens it in the browser, which has no key
        for path, ctype in (("/help/", "text/html; charset=utf-8"), ("/help/guide.js", "text/javascript; charset=utf-8"),
                            ("/help/img/reply.webp", "image/webp"), ("/help/img/mac-1-done.svg", "image/svg+xml")):
            assert (await get(path))[:2] == (200, ctype)
        for locked in ("/help/../api/state", "/help/img/nope.webp", "/app/../api/state", "/app/icon-999.png", "/api/state", "/chat"):
            assert (await get(locked))[0] == 401
    finally:
        await dash.stop()
