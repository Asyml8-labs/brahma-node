# SPDX-License-Identifier: AGPL-3.0-only
"""The compatible API's settings: off by default, and brahma-expertd serves it when on
(native/dataplane/src/chatapi; its behaviour is tested in native/dataplane/tests/chatapi.rs)."""
import asyncio
import json
from types import SimpleNamespace

from brahma import expertd
from brahma.config import NodeConfig, node_arg_parser, node_config
from brahma.version import __version__


def test_listener_off_by_default_and_configurable():
    cfg = NodeConfig(node_id=1)
    assert cfg.compat_api == "off"
    assert cfg.compat_port == 11435
    a = node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1"])
    assert node_config(a).compat_api == "off"
    a = node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1", "--compat-api", "on", "--compat-port", "12345"])
    cfg = node_config(a)
    assert cfg.compat_api == "on" and cfg.compat_port == 12345


class _Control:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    async def request(self, msg, timeout=None):
        self.sent.append(msg)
        return self.answer


def _server(tmp_path, *flags):
    a = node_arg_parser().parse_args(["--model-dir", "m", "--node-id", "1", "--host", "127.0.0.1", *flags])
    return expertd.ExpertServer(node_config(a), str(tmp_path), "brahma-expertd", quic=False)


def test_expertd_serves_the_listener_only_when_on(tmp_path):
    srv = _server(tmp_path)
    srv.control = _Control({"ok": True})
    asyncio.run(srv.push_compat())
    assert srv.control.sent[-1]["addr"] is None
    srv = _server(tmp_path, "--compat-api", "on", "--compat-port", "12345")
    srv.control = _Control({"ok": True})
    assert asyncio.run(srv.push_compat()) is None
    sent = srv.control.sent[-1]
    assert sent["addr"] == "127.0.0.1:12345"                # loopback, never a LAN address
    assert sent["version"] == __version__                   # what /api/version reports


def test_a_taken_port_is_said_and_the_node_runs_on(tmp_path):
    srv = _server(tmp_path, "--compat-api", "on")
    srv.control = _Control({"ok": False, "error": "another program is using port 11435"})
    assert "11435" in asyncio.run(srv.push_compat()) and "11435" in srv.compat_error


def test_settings_turns_it_on_now_and_for_the_next_start(tmp_path, monkeypatch):
    import threading

    from brahma import appsweb
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"mesh_key": "k", "model_dir": "m"}))
    srv = _server(tmp_path)
    srv.control = _Control({"ok": True, "models": [{"id": "Marco", "context": 32768}]})
    node = SimpleNamespace(cfg=srv.cfg, expertd=srv)
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        got = appsweb.turn(node, True, loop)
        assert got == {"on": True, "url": "http://127.0.0.1:11435/v1", "model": "Marco", "context": 32768, "error": None}
        assert json.loads((tmp_path / "config.json").read_text()) == {"mesh_key": "k", "model_dir": "m", "compat_api": "on"}
        assert appsweb.turn(node, False, loop)["on"] is False
        assert json.loads((tmp_path / "config.json").read_text())["compat_api"] == "off"
        assert [m["addr"] for m in srv.control.sent if m["op"] == "compat"] == ["127.0.0.1:11435", None]
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_a_saved_choice_reaches_the_next_start():
    from brahma import cli
    assert dict(cli.PERF_FLAGS)["compat_api"] == "--compat-api"
