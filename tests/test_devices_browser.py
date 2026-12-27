# SPDX-License-Identifier: AGPL-3.0-only
"""The browser device (brahma/devices/browser, docs/devices.md "Browser"): attach.js against the golden
vectors, the JS client against a real parent (brahma-expertd's devices hub), the page served on the
attach port, and the browser address printed by `brahma device pair`.

The JS runs in Node 22 or later (it has a WebSocket client) or, when Node is older or missing, in Deno.
Without either the JS tests skip."""
import asyncio
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from fnmatch import fnmatch
from urllib.parse import unquote

import pytest
import torch

pytest.importorskip("websockets")

from brahma import quant, verify  # noqa: E402
from brahma.devices import wire  # noqa: E402
from brahma.generated import attach_pb2 as apb  # noqa: E402
from brahma.generated import cluster_mesh_pb2 as pb  # noqa: E402
from test_dataplane import H, needs_bin  # noqa: E402
from test_devices import EIDS, REL_L2, Parent, until  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
BROWSER = ROOT / "brahma" / "devices" / "browser"
HUB_RS = ROOT / "native" / "dataplane" / "src" / "devices" / "hub.rs"


def page_files() -> set[str]:
    """The files the hub serves: its PAGE_FILES table."""
    return set(re.findall(r'\(\s*"/brahma/host[^"]*",\s*"([^"]+)",\s*"', HUB_RS.read_text()))


def _runtime():
    """The JS runtime: Node 22+ (WebSocket is global from 22), else Deno, else None."""
    node = shutil.which("node")
    if node:
        v = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
        if v and int(v.split(".")[0]) >= 22:
            return [node]
    deno = shutil.which("deno")
    if deno:
        return [deno, "run", "--quiet", "--allow-read", "--allow-net"]
    return None


RUNTIME = _runtime()
needs_js = pytest.mark.skipif(RUNTIME is None, reason="needs Node 22+ or Deno for the browser device's JS")


def js_argv(script, *args):
    return [*RUNTIME, str(ROOT / "tests" / "js" / script), *args]


@needs_js
def test_attach_js_matches_the_golden_vectors():
    p = subprocess.run(js_argv("attach_conformance.mjs"), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    m = re.search(r"(\d+) checks passed", p.stdout)
    assert m and int(m.group(1)) >= 170, p.stdout[-2000:]
    # u64 call ids above 2^53: the Result the JS writes is the one Python protobuf writes
    echoed = re.findall(r"^u64 result (\d+) ([0-9a-f]+)$", p.stdout, re.M)
    assert len(echoed) == 2
    for call_id, got in echoed:
        assert int(call_id) > 2**53
        assert got == apb.Frame(result=apb.Result(call_id=int(call_id))).SerializeToString().hex()


class JsDevice:
    """tests/js/device_run.mjs as a child process."""

    def __init__(self, link, budget_mb=1.0, backend="js"):
        self.argv = js_argv("device_run.mjs", link.url(), str(budget_mb), backend)
        self.lines = []

    async def __aenter__(self):
        self.proc = await asyncio.create_subprocess_exec(*self.argv, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.STDOUT)
        self.reader = asyncio.ensure_future(self._read())
        return self

    async def _read(self):
        async for line in self.proc.stdout:
            self.lines.append(line.decode().strip())

    def status(self):
        out = []
        for line in self.lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out

    async def wait(self, timeout=15.0):
        rc = await asyncio.wait_for(self.proc.wait(), timeout)
        await self.reader
        return rc

    async def __aexit__(self, *exc):
        if self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        await self.reader


@needs_bin
@needs_js
@pytest.mark.parametrize("backend", ["js", "subtle"])
def test_js_device_serves_calls_like_the_parent(tmp_path, backend):
    """The page's client attaches, loads every expert (SHA-256 checked), and its answers match the
    node's own for all four encodings, within the conformance bounds. An expert the node stops hosting
    is released from the device and no longer routed to it."""
    async def run():
        async with Parent(tmp_path) as p:
            link = p.link("browser tab")
            async with JsDevice(link, backend=backend) as d:
                async def loaded():
                    s = await p.device(link.device_id)
                    return s is not None and s["experts"] == len(EIDS) and s["loading"] == 0
                await until(loaded, timeout=30)
                s = await p.device(link.device_id)
                assert s["platform"] == "browser" and s["app_version"] == "test"
                eids = ["L0.E0", "L0.E3", "L1.E2"]
                for enc in (quant.FP32, quant.FP16, quant.INT8, quant.INT4):
                    msg, xs = p.batch(eids, enc, seed=enc)
                    got = await p.call_on_device(msg)
                    for eid, x, r in zip(eids, xs, got.items):
                        assert r.status == pb.OK and r.output.encoding == enc and list(r.output.shape) == [3, H]
                        y = quant.from_proto(r.output)
                        ref = p.reference(eid, quant.decode(quant.encode(x, enc), enc, tuple(x.shape)))
                        assert verify.compare(ref, y, enc) < REL_L2[enc]
                        if enc == quant.FP32:
                            assert torch.allclose(y, ref, atol=1e-5, rtol=1e-4)
                        if enc == quant.FP16:
                            assert (y - ref).abs().max() < 2e-3 * ref.abs().max() + 1e-3
                st = await p.device(link.device_id)
                # every item was answered on the device (call_on_device); at most the first call in each
                # of the 4 encodings outran the cold timeout, and only those late calls fell back
                assert st["ok"] >= 12 and st["timeouts"] <= 4 and st["fallbacks"] == len(eids) * st["timeouts"]
                await until(lambda: any(x.get("state") == "serving" and x.get("experts") == len(EIDS) for x in d.status()))
                last = [x for x in d.status() if "crypto" in x][-1]
                assert last["crypto"] == backend and last["held_bytes"] > 0
                # the node stops hosting an expert: the device drops it and the hub stops routing it
                p.node.hosted.pop("L0.E1")
                p.srv.kick.set()

                async def dropped():
                    return (await p.stats())["experts"] == len(EIDS) - 1
                await until(dropped, timeout=10)
                await until(lambda: any(x.get("experts") == len(EIDS) - 1 for x in d.status()), timeout=10)

            async def gone():
                return await p.device(link.device_id) is None
            await until(gone)
    asyncio.run(run())


@needs_bin
@needs_js
def test_js_device_stops_on_a_wrong_key_unknown_id_and_revocation(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            good = p.link("tab")
            bad = wire.Link(good.host, good.port, good.device_id, bytes(32), good.node_id, good.name)
            async with JsDevice(bad) as d:
                assert await d.wait() == 4                          # the parent's proof does not verify
                assert d.status()[-1]["exit"] == "AuthError"
            unknown = wire.Link(good.host, good.port, "d-0123456789ab", b"\x01" * 32, good.node_id)
            async with JsDevice(unknown) as d:
                assert await d.wait() == 3                          # Error in the clear: not paired
                assert d.status()[-1]["exit"] == "Refused"
            assert await p.device(good.device_id) is None
            async with JsDevice(good) as d:
                async def loaded():
                    s = await p.device(good.device_id)
                    return s is not None and s["experts"] > 0
                await until(loaded, timeout=30)
                p.reg.revoke(good.device_id)
                assert await d.wait() == 3                          # sealed Error "revoked": it stops
                assert d.status()[-1] == {"exit": "Refused", "message": "revoked"}
            assert (await p.stats())["experts"] == 0
            async with JsDevice(good) as d:                         # and is refused at the next handshake
                assert await d.wait() == 3
    asyncio.run(run())


@needs_bin
@needs_js
@pytest.mark.skipif(sys.platform == "win32", reason="terminate() is TerminateProcess on Windows: no SIGTERM reaches "
                    "device_run.mjs to say Goodbye")
def test_stopping_the_js_device_says_goodbye_and_frees_its_experts(tmp_path):
    """What the page does when the tab is hidden or the owner presses Stop: Goodbye, then close."""
    async def run():
        async with Parent(tmp_path) as p:
            link = p.link("tab")
            async with JsDevice(link) as d:
                async def loaded():
                    s = await p.device(link.device_id)
                    return s is not None and s["experts"] == len(EIDS)
                await until(loaded, timeout=30)
                d.proc.terminate()                                  # device_run.mjs: stop("test done")
                assert await d.wait() == 0

                async def freed():
                    st = await p.stats()
                    return st["connected"] == 0 and st["experts"] == 0
                await until(freed, timeout=5)
    asyncio.run(run())


def _get(url, host=None):
    req = urllib.request.Request(url, headers={"Host": host} if host else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


@needs_bin
def test_the_attach_port_serves_the_page_and_nothing_else(tmp_path):
    async def run():
        async with Parent(tmp_path) as p:
            base = f"http://127.0.0.1:{p.port}"
            get = lambda path, host=None: asyncio.to_thread(_get, base + path, host)   # noqa: E731
            code, h, body = await get("/brahma/host")
            from brahma import version
            assert code == 200 and h["Content-Type"].startswith("text/html")
            assert f'data-version="{version.__version__}"'.encode() in body and b"__BRAHMA_VERSION__" not in body
            csp = h["Content-Security-Policy"]
            assert "default-src 'none'" in csp and "script-src 'self'" in csp and "worker-src 'self'" in csp
            assert f"connect-src 'self' ws://127.0.0.1:{p.port};" in csp and "frame-ancestors 'none'" in csp
            assert "img-src 'self' data:" in csp and "unsafe" not in csp
            assert h["X-Content-Type-Options"] == "nosniff" and h["X-Frame-Options"] == "DENY"
            assert h["Referrer-Policy"] == "no-referrer" and h["Cache-Control"] == "no-store"
            # nothing inline, which the CSP would block: no inline script or style, no event handlers
            assert re.search(rb"<script(?![^>]*\bsrc=)[^>]*>", body) is None and b"<style" not in body
            assert re.search(rb"\sstyle=|\son[a-z]+=", body) is None
            assert b'<link rel="icon" href="data:,">' in body           # no /favicon.ico request, no 404 in the console
            for f in ("host.js", "worker.js", "client.js", "attach.js", "host.css"):
                code, h, body = await get("/brahma/host/" + f)
                assert code == 200 and body == (BROWSER / f).read_bytes(), f
                assert h["Content-Type"].startswith("text/css" if f.endswith(".css") else "text/javascript")
                assert h["Content-Security-Policy"] == csp
            assert (await get("/brahma/host/"))[0] == 200 and (await get("/brahma/host?x=1"))[0] == 200
            for path in ("/", "/favicon.ico", "/brahma/host/../hub.py", "/brahma/host/%2e%2e/hub.py", "/brahma/host/hub.py",
                         "/brahma/host/x.js", "/brahma/host/attach.js/x", "/brahma/host/HOST.JS", "/brahma/attach",
                         "/brahma/attach/v2"):
                assert (await get(path))[0] == 404, path
            # a Host header that is not host[:port] could break out of the CSP: 404 instead
            for host in ("evil host'; script-src *", "a;b", "x:1:2"):
                assert (await get("/brahma/host", host))[0] == 404, host
            assert (await get(wire.PATH))[0] in (400, 426)             # the attach path wants a WebSocket upgrade
            st = await p.stats()
            assert st["connected"] == 0 and st["refused_handshakes"] == 0   # plain HTTP never reaches the handshake
    asyncio.run(run())


def test_the_page_files_ship_in_the_package():
    """Every file the hub serves exists, is matched by the package data globs in pyproject.toml, and
    every module the page imports is one the hub serves."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["brahma.devices"]
    served = page_files()
    assert "host.html" in served and "attach.js" in served
    for f in served:
        assert (BROWSER / f).is_file(), f
        assert any(fnmatch(f"browser/{f}", g) for g in data), f
    for f in BROWSER.iterdir():
        if f.suffix in (".js", ".html", ".css"):
            assert f.name in served, f"{f.name} ships but is not served"
            for dep in re.findall(r'(?:from|import)\s*\(?\s*"(?:\./|/brahma/host/)([^"]+)"', f.read_text()):
                assert dep in served, (f.name, dep)
    assert 'new Worker("/brahma/host/worker.js"' in (BROWSER / "host.js").read_text()


def test_pair_prints_the_browser_address(tmp_path, monkeypatch, capsys):
    import importlib
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    os.makedirs(tmp_path / "home")
    cli.save_config({"node_id": 7, "mesh_key": "m-key", "host": "192.168.1.30", "lan": True})
    cli.main(["device", "pair", "--name", "Kitchen iPad"])
    out = capsys.readouterr().out.splitlines()
    link = next(line for line in out if line.startswith("brahma-attach://"))
    web = next(line for line in out if line.startswith("http://"))
    prefix = f"http://192.168.1.30:{cli.DEVICES_PORT}/brahma/host#link="
    assert web.startswith(prefix) and unquote(web[len(prefix):]) == link
    assert web == wire.browser_url(wire.parse_link(link))
    assert wire.parse_link(link).name == "Kitchen iPad"


def test_browser_url_brackets_ipv6():
    v6 = wire.Link("fe80::1", 47180, "d-0123456789ab", b"\x01" * 32, 3, "My phone")
    url = wire.browser_url(v6)
    assert url.startswith("http://[fe80::1]:47180/brahma/host#link=")
    assert unquote(url.split("#link=", 1)[1]) == v6.url()
    assert "&" not in url.split("#link=", 1)[1]                    # one fragment parameter: the link, URL-encoded
