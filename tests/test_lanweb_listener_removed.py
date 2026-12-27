# SPDX-License-Identifier: AGPL-3.0-only
"""Regression: brahma/lanweb.py must not start an HTTP server.

This test proves that lanweb.py imports no socket/socketserver/http.server,
and defines no HTTPServer, ThreadingHTTPServer, serve_forever, bind, or listen.
It also verifies that retained helpers still behave as expected."""
from __future__ import annotations

import ast
import json
import os
from types import SimpleNamespace

import pytest

from brahma import lanweb, membership


def _info(nid, **kv):
    return {"node_id": nid, "host": "127.0.0.1", "port": 1, "board": 1, "tier": "mid", "capacity": 1.0,
            "coordinator": False, **kv}


class _H:
    """Just enough of BaseHTTPRequestHandler for brahma/lanweb.py."""

    def __init__(self, path, body=None, user=None):
        import io
        raw = json.dumps(body).encode() if body is not None else b""
        self.path, self.auth_user = path, user
        self.headers = {"Content-Length": str(len(raw)), "Content-Type": "application/json"}
        self.rfile, self.wfile = io.BytesIO(raw), io.BytesIO()
        self.status = None

    def send_response(self, code):
        self.status = code

    def send_header(self, *a):
        pass

    def end_headers(self):
        pass

    def json(self):
        return json.loads(self.wfile.getvalue())


def _node(lan_auto="on", host="192.168.1.2", beacon_peers=None):
    from brahma.membership import LanFront, Membership
    node = SimpleNamespace(
        discovery=Membership(_info(1), group="239.255.10.1", port=45007, interface="127.0.0.1"),
        cfg=SimpleNamespace(lan_auto=lan_auto, host=host, beacon_peers=beacon_peers or []),
    )
    node.lanmesh = LanFront(node)
    return node


def test_lanweb_imports_no_http_server():
    import brahma.lanweb as mod
    src = ast.parse(mod.__file__ and open(mod.__file__, "rb").read() or "", mod.__file__ or "<string>")
    forbidden_names = {"socket", "socketserver", "http.server"}
    forbidden_ids = {"HTTPServer", "ThreadingHTTPServer", "serve_forever", "bind", "listen"}
    for node in ast.walk(src):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_names, f"forbidden import {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module in forbidden_names:
                raise AssertionError(f"forbidden import from {node.module}")
            for alias in node.names:
                if alias.name in forbidden_names:
                    raise AssertionError(f"forbidden import from {node.module} {alias.name}")
        elif isinstance(node, ast.Name):
            assert node.id not in forbidden_ids, f"forbidden name {node.id}"
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in forbidden_ids:
                raise AssertionError(f"forbidden attribute {node.value.id}.{node.attr}")
            if node.attr in forbidden_ids:
                raise AssertionError(f"forbidden attribute {node.attr}")
        elif isinstance(node, ast.FunctionDef):
            assert node.name not in forbidden_ids, f"forbidden function {node.name}"


def test_status_reports_lanmesh_state_when_available():
    node = _node(lan_auto="on", host="192.168.1.2", beacon_peers=["10.0.0.9"])
    st = lanweb.status(node)
    assert st["on"] is False and st["peers"] == ["10.0.0.9"]


def test_status_falls_back_to_config_when_lanmesh_is_missing():
    node = SimpleNamespace(
        lanmesh=None,
        cfg=SimpleNamespace(lan_auto="on", host="192.168.1.2", beacon_peers=["10.0.0.9"]),
    )
    st = lanweb.status(node)
    assert st["on"] is False and st["peers"] == ["10.0.0.9"] and "could not start" in st["why"]


def test_config_path_points_at_config_json_under_brahma_home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    assert lanweb.config_path() == str(tmp_path / "config.json")


def test_edit_peer_adds_and_removes_via_membership_edit_peers(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"node_id": 3, "beacon_peers": ["10.0.0.3"]}))
    node = SimpleNamespace(
        cfg=SimpleNamespace(beacon_peers=[], host=""),
        set_lan_peers=lambda p: None,
    )
    # add
    lanweb.edit_peer(node, "add", "192.168.1.9")
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["beacon_peers"] == ["10.0.0.3", "192.168.1.9"]
    # remove
    lanweb.edit_peer(node, "remove", "10.0.0.3")
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["beacon_peers"] == ["192.168.1.9"]


def test_edit_peer_raises_PeerError_for_refused_edits(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"node_id": 3, "beacon_peers": []}))
    node = SimpleNamespace(
        cfg=SimpleNamespace(beacon_peers=[], host=""),
        set_lan_peers=lambda p: None,
    )
    with pytest.raises(membership.PeerError):
        lanweb.edit_peer(node, "add", "8.8.8.8")


def test_edit_peer_persists_beacon_peers_when_config_exists(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"node_id": 3, "beacon_peers": []}))
    node = SimpleNamespace(
        cfg=SimpleNamespace(beacon_peers=[], host=""),
        set_lan_peers=lambda p: None,
    )
    lanweb.edit_peer(node, "add", "192.168.1.9")
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["beacon_peers"] == ["192.168.1.9"]


def test_edit_peer_no_persistence_without_config(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    node = SimpleNamespace(
        cfg=SimpleNamespace(beacon_peers=[], host=""),
        set_lan_peers=lambda p: None,
    )
    lanweb.edit_peer(node, "add", "192.168.1.9")
    assert not (tmp_path / "config.json").exists()
