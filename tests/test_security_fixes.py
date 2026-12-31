# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for the 2026-11-15 security audit: peer data rendered on the dashboard, the
dashboard's response headers, dense.pt loading, peer capacity claims, LAN-port authentication,
untrusted coordinators, route updates, hexastore table names, the release-verify CLI."""
import argparse
import asyncio
import http.client
import importlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict

import pytest
import torch
from brahma import pages

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# -- C1: peer telemetry on the dashboard ------------------------------------------------------

def test_dashboard_escapes_every_value_from_api_state():
    PAGE = pages.render("/")
    script = PAGE[PAGE.index("</main><script>"):]
    assert "=>`<" not in script and "return `<" not in script      # every HTML template is H`...`
    if not shutil.which("node"):
        pytest.skip("node not available to run the page's escaping helper")
    helpers = "\n".join(l for l in script.splitlines() if l.startswith(("const E=", "const H=")))
    js = helpers + "\nconst n={status:'<img src=x onerror=alert(1)>',tier:'\"><script>'};" \
                   "\nprocess.stdout.write(H`<td>${n.status}</td><td class=\"${n.tier}\">`)"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30, check=True).stdout
    assert "<img" not in out and "<script>" not in out and "&lt;img src=x onerror=alert(1)&gt;" in out
    assert out.startswith("<td>")                                     # the template's own markup stays


def test_viz_escapes_peer_reported_tier_and_errors():
    PAGE = pages.render("/viz")
    # every peer-reported value the drawing shows (names, hardware names, ids, latencies) goes through X()
    assert "${X(trim((isT?'token node · ':'')+n.title" in PAGE and "<title>${X(n.title+" in PAGE
    assert not any(s in PAGE for s in ("${hwName(n)}", "${n.hw", "${n.title", "${nameOf("))
    assert "+X(ev.error)" in PAGE


# -- M4: framing and CSP headers, negative Content-Length --------------------------------------

async def test_dashboard_sends_frame_and_csp_headers_and_refuses_negative_length():
    from brahma.dashboard import Dashboard
    from test_media import FakeCoord
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    dash = Dashboard(FakeCoord(), port)
    await dash.start()

    def get(method, path, headers, body=b""):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.putrequest(method, path, skip_host=True)
        for k, v in {"Host": f"127.0.0.1:{port}", "X-Brahma-Local": dash.local.secret, **headers}.items():
            c.putheader(k, v)
        c.endheaders(body)
        r = c.getresponse()
        return r.status, r.headers, r.read()   # names as sent: the front sends them in lower case
    try:
        st, h, _ = await asyncio.to_thread(get, "GET", "/settings", {"Sec-Fetch-Site": "cross-site"})
        assert h.get("X-Frame-Options") == "DENY"
        assert "frame-ancestors 'none'" in h.get("Content-Security-Policy", "")
        assert "connect-src 'self'" in h["Content-Security-Policy"]
        st, _, _ = await asyncio.to_thread(get, "POST", "/api/connectors/install", {"Content-Length": "-1"}, b"{}")
        assert st == 400
    finally:
        await dash.stop()


# -- H2: dense.pt never unpickles code ---------------------------------------------------------

class _Boom:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


def test_dense_pt_with_a_pickle_payload_is_refused(tmp_path):
    from brahma import hfmoe
    marker = tmp_path / "pwned"
    d = tmp_path / "model"
    d.mkdir()
    # A valid arch.json, so loading gets as far as the weights (no downloaded model needed).
    (d / "arch.json").write_text(json.dumps(asdict(hfmoe.Arch(
        model_type="granitemoe", hidden=8, layers=1, heads=2, kv_heads=2, head_dim=4, vocab=16,
        experts=2, top_k=1, ffn=8, rms_eps=1e-6, router="topk_softmax"))))
    torch.save({"embed": torch.zeros(1), "evil": _Boom(str(marker))}, d / "dense.pt", pickle_protocol=2)
    from brahma import weights
    for opens in (hfmoe.load,):
        with pytest.raises(weights.WeightsError, match="holds torch.save weights"):
            opens(str(d))
    assert not marker.exists()


# -- H4: capacity claims ---------------------------------------------------------------------------

def test_capacity_claims_are_bounded():
    """A record's claims are bounded in the front (federation.rs check_claims, cargo tests); the ring
    bounds what reaches it all the same."""
    from brahma._native import HashRing
    r = HashRing()
    assert r.vnode_count(float("inf")) == r.vnode_count(float("nan")) == r.min_vnodes
    assert r.vnode_count(1e9) == 128 * 1000
    r.set_nodes({1: 1.0, 2: float("inf")})                            # must not hang or raise
    assert math.isclose(sum(r.ownership().values()), 1.0)


# -- H1: the LAN port needs the mesh key -------------------------------------------------------

def _cli(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path / "home"))
    import brahma.cli as cli
    return importlib.reload(cli)


def test_lan_port_stays_on_loopback_on_a_public_address_and_federation_port_opens(tmp_path, monkeypatch):
    cli = _cli(tmp_path, monkeypatch)
    model = tmp_path / "m"
    model.mkdir()
    (model / "arch.json").write_text("{}")
    monkeypatch.setattr(cli, "lan_ip", lambda: "203.0.114.7")         # a VPS
    cli.cmd_init(argparse.Namespace(model=str(model), lan=True, key="Jq3vX9pL2mZk8RtW4nYc7HbE", port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off", public=None, seed=None, relay_via=None))
    cfg = json.load(open(cli.CONFIG))
    assert cfg["bind_host"] == "127.0.0.1"
    cfg["peers"] = {"a" * 43 + "=": "198.51.100.2:47102"}
    cfg["release_keys"] = ["b" * 43 + "="]
    argv = cli.node_argv(cfg)
    assert argv[argv.index("--federation-bind") + 1] == "0.0.0.0"
    assert argv[argv.index("--release-key") + 1] == "b" * 43 + "="


# -- M2 / M3: route updates (hexastore permutation names: native/dataplane/src/triplestore.rs tests) ----------

def test_route_broadcasts_cannot_leap_ahead():
    from brahma.routing import RoutingClient
    rc = RoutingClient(1)
    assert not rc.invalidate("L0.E0", 1 << 62, [666])                 # implausible version, uncached
    assert rc.invalidate("L0.E0", 5, [2])
    assert not rc.invalidate("L0.E0", 5 + (1 << 20), [666])           # implausible jump
    assert rc.invalidate("L0.E0", 6, [3]) and rc.hosts("L0.E0") == [3]


# -- M5: release verify needs a key --------------------------------------------------------------

def test_release_verify_without_a_key_is_refused(tmp_path):
    (tmp_path / "SHA256SUMS").write_text("")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "release.py"), "verify", str(tmp_path)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "--pubkey" in (r.stderr + r.stdout)
