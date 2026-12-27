# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma capabilities (docs/capabilities.md): settings, defaults, extensions, and Brahma
Perception's switches enforced in the dashboard, the node, the senses host, the camera gate,
the graph, the chat page and the CLI."""
from __future__ import annotations

import json
import os
import threading
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from brahma import capabilities as caps
from brahma.capabilities import Capability, CapabilityOff, Part
from osmodes import has_mode
from brahma import pages


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    monkeypatch.delenv("BRAHMA_SETTINGS", raising=False)
    caps._reset_for_tests()
    yield tmp_path
    caps._reset_for_tests()


def test_perception_is_on_by_default_with_vision_and_hearing(home):
    assert caps.enabled("perception") and caps.enabled("perception.vision") and caps.enabled("perception.hearing")
    st = caps.state("perception")
    assert st["title"] == "Camera and voice" and st["builtin"] and st["default"]
    assert [p["ref"] for p in st["parts"]] == ["perception.vision", "perception.hearing"]
    assert not os.path.exists(caps.settings_path()), "reading the defaults writes nothing"
    assert not caps.enabled("nope") and not caps.enabled("perception.smell")


def test_switches_persist_in_settings_json_0600(home):
    caps.set_enabled("perception.vision", False)
    assert not caps.enabled("perception.vision") and caps.enabled("perception.hearing") and caps.enabled("perception")
    path = caps.settings_path()
    assert path == str(home / "settings.json") and has_mode(path, 0o600)
    assert json.load(open(path)) == {"capabilities": {"perception": {"parts": {"vision": False}}}}
    caps.set_enabled("perception", False)
    assert not caps.enabled("perception.hearing"), "a part is on only while its capability is on"
    caps.set_enabled("perception.hearing", True)
    assert caps.enabled("perception") and caps.enabled("perception.hearing"), "turning a part on turns its capability on"
    assert not caps.enabled("perception.vision"), "the other part keeps its own switch"
    with pytest.raises(KeyError):
        caps.set_enabled("perception.smell", True)


def test_hearing_is_off_and_locked_on_intel_macs(home, monkeypatch):
    from brahma.capabilities import perception
    monkeypatch.setattr(perception.sys, "platform", "darwin")
    monkeypatch.setattr(perception.platform, "machine", lambda: "x86_64")
    assert not caps.enabled("perception.hearing") and caps.enabled("perception.vision")
    with pytest.raises(ValueError, match="Intel Macs"):
        caps.set_enabled("perception.hearing", True)
    hearing = caps.state("perception")["parts"][1]
    assert hearing["unsupported"].startswith("Voice is not available") and not hearing["enabled"]
    monkeypatch.setattr(perception.platform, "machine", lambda: "arm64")
    assert caps.enabled("perception.hearing"), "Apple silicon keeps voice"


def test_change_by_another_process_shows_at_once(home):
    assert caps.enabled("perception.vision")
    (home / "settings.json").write_text(json.dumps({"capabilities": {"perception": False}}))
    assert not caps.enabled("perception") and not caps.enabled("perception.vision")


def test_unreadable_settings_fail_closed(home):
    (home / "settings.json").write_text("{not json")
    assert not caps.enabled("perception") and not caps.enabled("perception.vision")
    assert caps.state("perception")["settings_broken"]
    with pytest.raises(ValueError):
        caps.set_enabled("perception", True)


def test_installed_extension_starts_off_and_cannot_claim_a_taken_surface(home, monkeypatch):
    caps.all_capabilities()
    ext = Capability(id="weather", title="Weather", summary="local forecast", default=True,
                     parts=(Part("radar", "Radar"),), routes={"/api/weather/": "radar"},
                     control_ops={"weather_get": ""})
    caps.register(ext)
    assert not caps.enabled("weather"), "an installed extension is off until the user turns it on"
    assert caps.route_owner("/api/weather/now") == "weather.radar" and caps.op_owner("weather_get") == "weather"
    caps.set_enabled("weather", True)
    assert caps.enabled("weather") and caps.enabled("weather.radar")
    with pytest.raises(ValueError):
        caps.register(Capability(id="thief", title="T", summary="", host_plugins={"eyes": ""}))
    with pytest.raises(ValueError):
        caps.register(Capability(id="weather", title="W2", summary=""))
    with pytest.raises(ValueError):
        caps.register(Capability(id="Bad-Id", title="x", summary=""))
    with pytest.raises(ValueError):
        caps.register(Capability(id="odd", title="x", summary="", routes={"/x": "ghost"}))


def test_entry_point_extensions_load_and_bad_ones_are_skipped(home, monkeypatch):
    good = Capability(id="extra", title="Extra", summary="from a package")
    eps = [types.SimpleNamespace(name="extra", value="pkg:CAP", load=lambda: good),
           types.SimpleNamespace(name="broken", value="pkg:BAD", load=lambda: 42)]
    import importlib.metadata as md
    monkeypatch.setattr(md, "entry_points", lambda group=None: eps if group == caps.ENTRY_POINT_GROUP else [])
    ids = [c.id for c in caps.all_capabilities()]
    assert ids == ["perception", "attachments", "extra"] and not caps.get("extra").builtin and not caps.enabled("extra")


def test_photos_and_recordings_offer_their_model_until_it_is_here(home):
    from brahma.attachment_models import MODELS
    st = caps.state("attachments")
    assert st["enabled"] and [p["add"]["key"] for p in st["parts"]] == ["vision", "audio"]
    for f in MODELS["audio"]["files"]:
        p = home / "models" / "audio" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    photos, recordings = caps.state("attachments")["parts"]
    assert recordings["status"] == "Ready" and not recordings.get("add") and photos.get("add")


def test_surfaces_of_perception():
    assert caps.route_owner("/chat") is None and caps.route_owner("/api/chat") is None
    assert caps.op_owner("ping") is None and caps.plugin_owner("eyes") == "perception.vision"
    caps.set_enabled("perception.vision", False)
    with pytest.raises(CapabilityOff) as e:
        caps.require(caps.plugin_owner("eyes"))
    assert isinstance(e.value, PermissionError) and "brahma capabilities enable perception.vision" in str(e.value)
    caps.require_op("ping")


def test_chat_page_follows_the_switches():
    import re

    on = pages.render("/chat")
    assert '<script src="senses/eyes.js"' in on and '<body class="">' in on
    assert json.loads(re.search(r"const CAPS=(\{.*?\});", on).group(1))["perception.hearing"] is True
    caps.set_enabled("perception.vision", False)
    caps.set_enabled("perception.hearing", False)
    off = pages.render("/chat")
    assert "senses/eyes.js" not in off.split("</script>")[-2] + off.split("</script>")[-1]
    assert '<body class="nohear">' in off and "body.nohear #micind" in off
    st = json.loads(re.search(r"const CAPS=(\{.*?\});", off).group(1))
    assert {k: v for k, v in st.items() if k.startswith("perception")} == {
        "perception": True, "perception.vision": False, "perception.hearing": False}
    assert "CAPS['perception.hearing']===false" in off and '<a href="/settings#caps"' in off


def test_graph_facts_leave_when_a_part_is_off(monkeypatch):
    from brahma.senses import eyes_graph
    from brahma.senses import graph as sg
    monkeypatch.setattr(eyes_graph, "cached_vision_facts", lambda nid: {("vision:look@node:1", "rdf:type", "bm:x")})
    monkeypatch.setattr(sg, "placement_facts", lambda state: {("speech:stt@node:1", "rdf:type", "bm:y")})
    assert len(caps.graph_facts(1, {"nodes": []})) == 2
    caps.set_enabled("perception.vision", False)
    assert caps.graph_facts(1, {}) == {("speech:stt@node:1", "rdf:type", "bm:y")}
    caps.set_enabled("perception", False)
    assert caps.graph_facts(1, {}) == set()


# -- dashboard routes ---------------------------------------------------------------------

@pytest.fixture
def dash():
    from brahma import dashboard

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _err(self, code, msg):
            body = json.dumps({"error": msg}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not dashboard._capability_route(self, "get", 8077):
                self.send_error(404)

        def do_POST(self):
            if not dashboard.same_machine(self.headers, post=True):
                return self._err(403, "refused")
            if not dashboard._capability_route(self, "post", 8077):
                self.send_error(404)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _req(url, body=None, headers=None):
    h = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=h,
                                 method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}") if "json" in r.headers.get("Content-Type", "") else r.read()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_dashboard_refuses_routes_of_a_part_that_is_off(dash):
    """The camera's and the voice's own routes are the front's (native senses/eyes_web.rs and web.rs)."""
    served = []

    def http(h, method, port):
        served.append(h.path)
        h._send(b"{}", "application/json")
        return True
    caps.register(Capability(id="weather", title="Weather", summary="", parts=(Part("radar", "Radar"),),
                             routes={"/api/weather/": "radar"}, http=http))
    code, j = _req(dash + "/api/weather/now")
    assert code == 403 and j["error"] == "capability_off" and j["capability"] == "weather.radar" and not served
    assert _req(dash + "/api/capabilities", {"ref": "weather", "enabled": True})[0] == 200
    assert _req(dash + "/api/weather/now")[0] == 200 and served == ["/api/weather/now"]
    code, j = _req(dash + "/api/capabilities", {"ref": "perception.vision", "enabled": False})
    assert code == 200 and not next(p for c in j["capabilities"] for p in c["parts"] if p["id"] == "vision")["enabled"]


def test_capabilities_api_checks_input_and_origin(dash):
    code, j = _req(dash + "/api/capabilities")
    assert code == 200 and j["capabilities"][0]["id"] == "perception" and j["settings"].endswith("settings.json")
    assert _req(dash + "/api/capabilities", {"ref": "perception"})[0] == 400
    assert _req(dash + "/api/capabilities", {"ref": "perception", "enabled": "no"})[0] == 400
    assert _req(dash + "/api/capabilities", {"ref": "ghost", "enabled": True})[0] == 404
    assert _req(dash + "/api/capabilities", {"ref": "perception", "enabled": False},
                {"Origin": "https://evil.example"})[0] == 403
    assert _req(dash + "/api/capabilities", {"ref": "perception", "enabled": False},
                {"Content-Type": "text/plain"})[0] == 415
    assert caps.enabled("perception"), "no refused request changed anything"
    body = pages.render("/settings")
    assert "Brahma Settings" in body and 'role="switch"' in body


def test_cli_lists_and_switches(capsys):
    from brahma import cli
    cli.main(["capabilities"])
    out = capsys.readouterr().out
    assert "Camera and voice (perception): on" in out and "perception.vision" in out
    cli.main(["capabilities", "disable", "perception.hearing"])
    out = capsys.readouterr().out
    assert "perception.hearing is now off" in out and not caps.enabled("perception.hearing")
    with pytest.raises(SystemExit) as e:
        cli.main(["senses", "say", "hello"])
    assert "brahma capabilities enable perception.hearing" in str(e.value)
    cli.main(["capabilities", "enable", "perception.hearing"])
    assert caps.enabled("perception.hearing")
    with pytest.raises(SystemExit):
        cli.main(["capabilities", "enable", "perception.smell"])


def test_settings_offers_the_voice_models_until_they_are_here(monkeypatch):
    from brahma.senses import models as speech
    monkeypatch.setattr(speech, "missing", lambda: ["stt", "tts"])
    hearing = caps.state("perception")["parts"][1]
    assert hearing["add"] == {"key": "voice", "label": "Add voice (0.8 GB)"} and "download" in hearing["status"]
    monkeypatch.setattr(speech, "missing", lambda: [])
    hearing = caps.state("perception")["parts"][1]
    assert hearing["add"] is None and hearing["status"] == "Ready"


def test_settings_offers_the_camera_models_until_they_are_here(monkeypatch):
    from brahma.capabilities import perception
    from brahma.senses import eyes_models as em
    monkeypatch.setattr(perception, "VISION_PACKAGES", ("json",))
    have = {k: {"installed": k == "ocr"} for k in em.CARDS}
    monkeypatch.setattr(em, "file_status", lambda: have)
    vision = caps.state("perception")["parts"][0]
    assert vision["enabled"] and vision["add"] == {"key": "camera", "label": "Add live camera (0.2 GB)"}
    for k in ("detector", "hands", "pose", "faces"):
        have[k]["installed"] = True
    vision = caps.state("perception")["parts"][0]                 # finding by name and distance stay optional
    assert vision["add"] is None and vision["status"] == "Ready"
    monkeypatch.setattr(perception, "VISION_PACKAGES", ("no_such_package",))
    vision = caps.state("perception")["parts"][0]
    assert not vision["enabled"] and "not part of this install" in vision["unsupported"]
