# SPDX-License-Identifier: AGPL-3.0-only
"""The Python dashboard serves GET /api/state, behind brahma-expertd's dashboard front, until the
front serves it natively. The page, explore, viz and `brahma status` all read it."""
from __future__ import annotations

import asyncio
import http.client
import json

from brahma import dashboard


class _Node:
    node_id = "test-node"
    on_changed = ()
    members = {}


class _Coordinator:
    def __init__(self) -> None:
        self.node = _Node()
        self.snapshot = {"nodes": []}
        self.mgraph = {}

    async def handle(self, op, payload=None):
        return {}


def _get(port: int, path: str, headers: dict) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


async def test_python_dashboard_serves_state_api(monkeypatch):
    from conftest import local_key
    from brahma import startup_sound
    monkeypatch.setattr(startup_sound, "play_startup_sound", lambda: None)
    dash = dashboard.Dashboard(_Coordinator(), 0)
    await dash.start()
    try:
        status, body = await asyncio.to_thread(_get, dash.port, "/api/state", local_key(dash.port))
    finally:
        await dash.stop()
    assert status == 200, f"GET /api/state answered HTTP {status}"
    assert json.loads(body) == {"nodes": [], "names": {}}
