# SPDX-License-Identifier: AGPL-3.0-only
"""Voice: the senses host as Python reaches it, speech graph facts and the voice-first chat page. The
client, the dashboard's voice routes and the mesh's speech ops are tested in Rust, beside them
(native/dataplane/src/senses). No microphone is used: audio is synthetic or comes from files.

Tests that need the downloaded models (brahma models add stt|tts|vad) skip when they are missing.
"""
import base64
import os
import shutil
import tempfile

import pytest

from brahma.senses import graph as sg
from brahma.senses import models
from osmodes import SHORT_TMP, has_mode
from brahma import pages

REAL_HOME = os.path.expanduser("~/.brahma")
need = lambda key: pytest.mark.skipif(  # noqa: E731
    not all(os.path.isfile(os.path.join(REAL_HOME, "models", models.SPEECH_MODELS[key]["dir"], f))
            for f in models.SPEECH_MODELS[key]["need"]), reason=f"brahma models add {key} not run")


@pytest.fixture
def home(monkeypatch):
    """A short BRAHMA_HOME (Unix socket paths are limited to ~104 bytes) with the real models linked in."""
    d = tempfile.mkdtemp(dir=SHORT_TMP, prefix="bv")
    os.makedirs(os.path.join(d, "models"))
    for m in models.SPEECH_MODELS.values():
        src = os.path.join(REAL_HOME, "models", m["dir"])
        if os.path.isdir(src):
            os.symlink(src, os.path.join(d, "models", m["dir"]))
    monkeypatch.setenv("BRAHMA_HOME", d)
    yield d
    shutil.rmtree(d, ignore_errors=True)


# -- the senses host (native/dataplane/src/senses, whose own tests cover its ops) ------------------

@pytest.fixture
def host(home, monkeypatch):
    """The real thing: `brahma-expertd senses` in its own process, as on the first voice request."""
    from brahma.senses import client
    c = client.SensesClient(timeout=120)
    st = c.call("status")
    assert st["listening"] is False and st["pid"] != os.getpid() and st["plugins"] == ["eyes"]
    yield c
    c.call("shutdown")


def test_the_client_starts_the_host_and_reaches_it(host, home):
    from brahma.senses import port_path, run_dir, socket_path, token_path
    from brahma import senses
    from brahma.senses.client import SensesError
    assert has_mode(run_dir(), 0o700) and has_mode(token_path(), 0o600)
    assert has_mode(socket_path() if senses.UNIX_SOCKET else port_path(), 0o600)
    with pytest.raises(SensesError, match="consent"):
        host.call("listen", {"on": True, "call_capture": "zoom"})
    if not models.installed("stt") and not models.apple_stt_available():
        with pytest.raises(SensesError, match="Add it in Settings"):
            host.call("listen", {"on": True, "page": "p1"})


@pytest.mark.skipif(os.name == "nt", reason="Windows has no modes: write_private sets an ACL")
def test_client_refuses_a_token_file_others_can_read(host):
    from brahma.senses import token_path
    from brahma.senses.client import SensesClient, SensesError
    os.chmod(token_path(), 0o644)
    with pytest.raises(SensesError, match="0600"):
        SensesClient(autostart=False).call("status")
    os.chmod(token_path(), 0o600)


def test_the_host_runs_the_camera(host, home):
    """An op goes there and back, and a switch in Settings holds."""
    from brahma import capabilities
    from brahma.senses.client import SensesError
    from test_eyes import jpeg_b64
    assert "gate" not in (host.call("heartbeat", {"page": "p"}).get("eyes") or {})          # the voice page: no `want`
    assert host.plugin("eyes", "status")["camera_live"] is False
    with pytest.raises(SensesError, match="camera is off"):
        host.plugin("eyes", "look")
    r = host.plugin("eyes", "look", {"image_jpeg_b64": jpeg_b64()})             # no models here: it says so
    assert r["source"] == "image" and set(r["report"]["model_errors"]) == {"objects", "faces", "pose", "hands"}
    assert "Settings, under Camera" in r["seen"]
    capabilities.set_enabled("perception.vision", False)
    with pytest.raises(SensesError, match="turned off"):
        host.plugin("eyes", "look")


def test_the_cameras_commands(home, tmp_path, capfd):
    from brahma.senses import eyes_cli
    from test_eyes import jpeg_b64
    photo = tmp_path / "a.jpg"
    photo.write_bytes(base64.b64decode(jpeg_b64()))
    assert eyes_cli.main(["look", "--image", str(photo), "--parts", "hands"]) == 1          # its model isn't here
    out = capfd.readouterr().out
    assert "960x400 px" in out and "Hands: not checked." in out
    assert eyes_cli.main(["look", "--image", str(tmp_path / "none.jpg")]) == 1
    assert eyes_cli.main(["doctor"]) == 1
    out = capfd.readouterr().out
    assert "MISSING   RF-DETR Medium" in out and "brahma models add camera" in out
    assert eyes_cli.main(["dance"]) == 2


@need("tts")
def test_generated_speech_is_kokoros_and_hearing_does_not_gate_it(host):
    from types import SimpleNamespace
    from brahma import capabilities
    from brahma.generate.pipelines import KokoroSpeech
    capabilities.set_enabled("perception.hearing", False)
    r = KokoroSpeech("kokoro-82m", "", "cpu").run(SimpleNamespace(prompt="Hello.", voice="af_heart", speed=1.0))
    assert r["sr"] == 24000 and 0.3 * 24000 < r["samples"].shape[1] < 4 * 24000 and abs(r["samples"]).max() > 0.05


# -- graph facts for the speech models and services ----------------------------------------------

def test_speech_graph_facts_types_licenses_and_placement():
    from brahma.model_graph import ontology, reasoner_for
    avail = {"stt": True, "tts": True, "vad": True, "sounds": True, "apple_stt": True, "say": True}
    asserted = sg.static_facts(avail, with_tensors=False)
    r, abox = reasoner_for(ontology() + asserted)
    facts, _ = r.materialize(abox)
    assert not r.clashes(facts)
    F = set(facts)
    assert ("speech:parakeet-tdt-0.6b-v3", "rdf:type", "bm:SpeechToText") in F
    assert ("speech:parakeet-tdt-0.6b-v3", "rdf:type", "bm:Model") in F                 # inferred
    assert ("speech:kokoro-82m", "bm:license", '"Apache-2.0"') in F
    assert ("speech:parakeet-tdt-0.6b-v3", "bm:license", '"CC-BY-4.0"') in F
    assert ("speech:silero-vad", "rdf:type", "bm:VoiceActivity") in F
    assert ("speech:ced-tiny", "rdf:type", "bm:SpeechModel") in F                       # inferred
    assert ("speech:stt", "bm:providedBy", "speech:apple-speechanalyzer") in F
    assert ("speech:tts", "rdf:type", "bm:ServiceVertex") in F                             # inferred
    assert ("speech:kokoro-82m/synthesizer", "bm:partOf", "speech:kokoro-82m") in F
    state = {"nodes": [{"node_id": 1, "senses": {**avail, "devices": {"microphone": "MacBook Pro Microphone",
                                                                     "speaker": "MacBook Pro Speakers"}}},
                       {"node_id": 2, "senses": {"tts": False, "say": False, "stt": True}}, {"node_id": 3}]}
    P = sg.placement_facts(state)
    assert ("speech:tts", "bm:hostedOn", "node:1") in P and ("speech:tts", "bm:hostedOn", "node:2") not in P
    assert ("speech:stt", "bm:hostedOn", "node:2") in P and ("speech:kokoro-82m", "bm:hostedOn", "node:1") in P
    assert ("node:1", "bm:hasDevice", "device:1:microphone") in P
    assert ("device:1:microphone", "rdf:type", "bm:Microphone") in P
    assert not any(t[2] == "node:3" for t in P)
    # A speech service hosted on a node is not mistaken for a routed expert (bm:hostedOn's domain is bm:Hostable).
    r2, abox2 = reasoner_for(ontology() + asserted + sorted(P))
    f2, _ = r2.materialize(abox2)
    assert ("speech:tts", "rdf:type", "bm:RoutedExpert") not in set(f2) and not r2.clashes(f2)


@pytest.mark.skipif(not os.path.isfile(os.path.join(REAL_HOME, "models", "tts-kokoro", "manifest.json")),
                    reason="no Kokoro manifest (brahma models add tts)")
def test_speech_graph_tensors_from_manifest(home):
    f = sg.model_facts("tts")
    tensors = [s for s, p, o in f if p == "rdf:type" and o == "bm:WeightTensor"]
    assert len(tensors) > 100
    assert any(p == "bm:storedElements" and s == "speech:kokoro-82m" for s, p, o in f)
    shapes = {s: o for s, p, o in f if p == "bm:shape"}
    assert all(shapes[t] for t in tensors)


# -- the voice-first chat page (its routes: native/dataplane/src/senses/web_tests.rs) -------------------------------------------------------

def test_chat_page_is_voice_first():
    PAGE = pages.render("/chat")                      # as served, with Brahma Perception on (the default)
    for needle in ['id="orb2"', 'id="micind"', 'class="iconbtn micind', "border-radius:50%;background:var(--ok);display:none}", 'name="smode"',
                   'id="spk"', '<div id="eyes-slot" data-compact></div>', '<script src="senses/eyes.js" defer onerror="this.remove()">',
                   "Brahma, stop listening", "audio never leaves it", "vapi('heartbeat'", "visibilitychange",
                   "brahmaEyes.look", "getUserMedia", "What Brahma ${", 'id="attach"', "class=\"think\""]:
        assert needle in PAGE, needle
    comp = PAGE[PAGE.index('<div class="composer">'):PAGE.index('</footer>')]
    assert '<div id="eyes-slot" data-compact></div>' in comp and 'id="micind"' in comp, "voice lives in the composer"
    assert 'id="orb1"' not in PAGE, "no big orb: the empty chat is a greeting over the composer"


def test_chat_page_senses_pill_holds_camera_mic_and_speaker():
    """One pill beside Send in the composer: the camera (eyes plugin, compact), the microphone and the
    speaker, as icon buttons; the listening mode is in Settings."""
    PAGE = pages.render("/chat")
    head = PAGE[PAGE.index('id="apill"'):PAGE.index('<button id="send"')]
    assert PAGE.index('<div class="composer">') < PAGE.index('id="apill"'), "the pill is in the composer, not the top bar"
    for needle in ('<div id="eyes-slot" data-compact></div>', 'id="micind"', 'id="spk"'):
        assert needle in head, needle
    assert head.index('eyes-slot') < head.index('id="micind"') < head.index('id="spk"')
    assert 'id="mDirect"' not in PAGE and 'id="mAmbient"' not in PAGE and 'class="seg"' not in head
    assert 'aria-pressed="false"' in head[head.index('id="micind"'):head.index('id="spk"')]
    assert head.index('id="cam"') < head.index('id="micind"') and head.index('id="spk"') < head.index('id="ball"')


def test_chat_page_does_not_speak_replies_by_default():
    PAGE = pages.render("/chat")
    assert "speak:ls.get('brahma.speak')==='1'" in PAGE, "only a stored 'on' choice speaks replies"
    assert 'id="spk" class="iconbtn" type="button" aria-pressed="false"' in PAGE


def test_the_enterprise_build_has_no_kokoro(tmp_path, monkeypatch):
    """The enterprise build (brahma/edition.py there) leaves Kokoro out: eSpeak NG is GPL. The voice model looks absent even when its files are there, `brahma models add tts`
    refuses with the reason, and spoken replies fall back to macOS `say` or stay off."""
    from brahma import edition
    from brahma.senses import client
    d = tmp_path / "models" / models.SPEECH_MODELS["tts"]["dir"]
    d.mkdir(parents=True)
    for f in models.SPEECH_MODELS["tts"]["need"]:
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_bytes(b"x")
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    assert models.installed("tts") and models.excluded("tts") is None          # community build
    monkeypatch.setattr(edition, "EXCLUDED", {"kokoro": "Kokoro is not in this build."})
    assert models.excluded("tts") == "Kokoro is not in this build." and models.excluded("stt") is None
    assert not models.installed("tts") and models.available()["tts"] is False
    with pytest.raises(RuntimeError, match="not in this build"):
        models.download("tts")
    assert client.launch()["args"][-2:] == ["--without-kokoro", "Kokoro is not in this build."]
