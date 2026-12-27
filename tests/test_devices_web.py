# SPDX-License-Identifier: AGPL-3.0-only
"""Pairing a phone or tablet from the Settings page (brahma/devices/web.py): the QR code, the devices port
opened on the running node, the list and Remove; and the QR code `brahma device pair` prints."""
import asyncio
import io
import json
import os
from urllib.parse import unquote

import pytest

pytest.importorskip("websockets")

from brahma.devices import wire  # noqa: E402
from brahma.devices import web as dweb  # noqa: E402
from brahma.devices.registry import DeviceRegistry  # noqa: E402
from test_dataplane import KEY, needs_bin  # noqa: E402
from test_devices import Parent, until  # noqa: E402
from brahma import pages  # noqa: E402


class FakeHandler:
    def __init__(self, path, body=None, user=None):
        self.path = path
        raw = json.dumps(body).encode() if body is not None else b""
        self.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
        self.rfile, self.wfile = io.BytesIO(raw), io.BytesIO()
        self.status, self.close_connection = None, False
        if user is not None:
            self.auth_user = user

    def send_response(self, s):
        self.status = s

    def send_header(self, k, v):
        pass

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue())


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("BRAHMA_HOME", str(h))
    (h / "config.json").write_text(json.dumps({"node_id": 1, "lan": True}))
    return h


def _call(loop, node, path, body=None, method="post", user=None):
    h = FakeHandler(path, body, user)
    assert dweb.route(h, method, node, loop)
    return h


@needs_bin
def test_pair_opens_the_port_on_the_running_node_and_shows_a_qr_code(tmp_path, home):
    async def run():
        async with Parent(tmp_path, open=False) as p:                # a node started without --devices-port
            loop, node = asyncio.get_running_loop(), p.node
            assert node.devices_stats() is None
            port = p.port
            node.cfg.devices_port, node.cfg.host = port, "192.168.1.30"

            h = await asyncio.to_thread(_call, loop, node, "/api/devices/pair", {"name": "Kitchen iPad"})
            assert h.status == 200, h.json()
            j = h.json()
            assert json.loads((home / "config.json").read_text())["devices_port"] == port   # opens on every start
            prefix = f"http://192.168.1.30:{port}/brahma/host#link="
            assert j["url"].startswith(prefix)
            assert unquote(j["url"][len(prefix):]) == j["app_link"] and j["secure_url"] is None
            link = wire.parse_link(j["app_link"])
            assert link.device_id == j["id"] and link.name == "Kitchen iPad"
            reg = DeviceRegistry(node.cfg.devices_home, KEY)
            assert reg.lookup(j["id"])[0] == link.key                            # the node accepts this key
            assert j["qr_svg"].lstrip().startswith("<svg")
            await until(lambda: node.devices_stats() is not None)                # the next status round
            assert node.devices_stats()["port"] == port

            again = await asyncio.to_thread(_call, loop, node, "/api/devices/pair", {})
            assert again.status == 200 and wire.parse_link(again.json()["app_link"]).port == port

            s = (await asyncio.to_thread(_call, loop, node, "/api/devices", method="get")).json()
            assert s["on"] and s["port"] == port and s["unusable"] == {}
            assert [d["name"] for d in s["devices"]] == ["Kitchen iPad", ""]
            assert not any(d["connected"] for d in s["devices"])

            r = await asyncio.to_thread(_call, loop, node, "/api/devices/revoke", {"id": j["id"]})
            assert r.json() == {"ok": True} and reg.lookup(j["id"]) is None
    asyncio.run(run())


@needs_bin
def test_a_node_on_this_machine_only_cannot_pair_and_others_than_the_owner_cannot(tmp_path, home):
    async def run():
        async with Parent(tmp_path) as p:
            loop, node = asyncio.get_running_loop(), p.node
            node.cfg.host = "127.0.0.1"
            h = await asyncio.to_thread(_call, loop, node, "/api/devices/pair", {})
            assert h.status == 409 and "this machine only" in h.json()["message"]
            for path in ("/api/devices", "/api/devices/pair"):
                h = await asyncio.to_thread(_call, loop, node, path, {}, "post", {"role": "member"})
                assert h.status == 403
            assert not dweb.route(FakeHandler("/api/lan"), "get", node, loop)
    asyncio.run(run())


def test_settings_page_has_the_default_model_section_first():
    page = pages.render("/settings")
    assert 'id="dm"' in page and page.index('id="dm"') < page.index('id="ph"') and "api/models/switch" in page
    assert "Needs more devices" in page and "Runs on this device" in page


def test_settings_page_has_the_phones_and_tablets_section():
    assert 'id="dev-add"' in pages.render("/settings") and "api/devices/pair" in pages.render("/settings")


def test_pair_prints_a_qr_code_of_the_browser_page(tmp_path, monkeypatch, capsys):
    import importlib
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    cli = importlib.reload(cli)
    os.makedirs(tmp_path / "home")
    cli.save_config({"node_id": 7, "mesh_key": "m-key", "host": "192.168.1.30", "lan": True})
    cli.main(["device", "pair", "--name", "Kitchen iPad"])
    out = capsys.readouterr().out
    assert "\u2580" in out or "\u2584" in out or "\u2588" in out              # the code, in block characters
    web = next(line for line in out.splitlines() if line.startswith("http://"))
    import segno
    assert segno.make(web, error="m").designator                              # the address fits one code
