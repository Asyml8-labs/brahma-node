# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma's eyes (docs/vision.md): the models' downloads, the chat page's camera script and the graph
facts. The rest is Rust and is tested there: the camera, its models and the scene report
(native/vision/src/tests.rs), and its routes, saved looks and mesh use (native/dataplane/src/senses/)."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import re
from pathlib import Path

import pytest

from brahma import download, pages
from brahma.senses import eyes_graph
from brahma.senses import eyes_models as em

EYES_JS = (Path(__file__).parents[1] / "native/dataplane/src/pages/eyes.js").read_text(encoding="utf-8")


def test_add_camera_fetches_only_the_scene_report_s_models(tmp_path, monkeypatch):
    """`brahma models add camera`: checked files, and neither Grounding DINO nor Depth Anything."""
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    asked = []

    def urlopen(req, timeout):
        asked.append(req.full_url)
        r = io.BytesIO(b"x" * 1_000_001)
        r.headers = {}
        return r
    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="does not match the reviewed copy"):
        em.install(log=lambda _: None, everything=False)
    assert not [p for p in tmp_path.rglob("*") if p.is_file()] and len(em.camera_missing()) == 5
    sha = hashlib.sha256(b"x" * 1_000_001).hexdigest()
    monkeypatch.setattr(em, "FILES", {k: {f: (u, sha) for f, (u, _) in v.items()} for k, v in em.FILES.items()})
    asked.clear()
    em.install(log=lambda _: None, everything=False)
    assert asked == [u for k, v in em.FILES.items() if k not in em.EXTRA for u, _ in v.values()]
    assert em.camera_missing() == [] and not em.file_status()["depth"]["installed"]
    asked.clear()
    first = next(iter(em.FILES["detector"]))
    (em.vp_dir() / first).write_bytes(b"")
    assert em.camera_missing() == ["detector"]
    em.install(log=lambda _: None, everything=False)
    assert asked == [em.FILES["detector"][first][0]] and em.camera_missing() == [], "an empty file is fetched again"
    asked.clear()
    em.install(log=lambda _: None)
    assert asked == [u for k in em.EXTRA for u, _ in em.FILES[k].values()], "what is here is not fetched again"
    assert all(v["installed"] for v in em.file_status().values())
    for key, (_, name) in em.GRAPHS.items():
        weights = Path(next(iter(em.FILES[key]))).name
        assert weights.encode() in (em.vp_dir() / name).read_bytes(), "our graph points at the publisher's weights"


def test_the_senses_host_looks_for_the_files_the_installer_writes():
    src = (Path(__file__).parents[1] / "native" / "vision" / "src" / "models.rs").read_text()
    table = src[src.index("const FILES"):src.index("];\n", src.index("const FILES"))]
    wanted = set(re.findall(r'"([\w./-]+\.(?:onnx|task|tflite|yml|json|safetensors))"', table))
    assert re.search(r"EXTRA[^=]*= \[(.*?)\]", src).group(1) == ", ".join(f'"{k}"' for k in em.EXTRA)
    assert wanted <= {f for v in em.FILES.values() for f in v} | {g for _, g in em.GRAPHS.values()} and len(wanted) == 12


def jpeg_b64(size=(960, 400), quality=92) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, (238, 236, 230)).save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


# -- the chat page's camera button (its routes: native/dataplane/src/senses/eyes_web_tests.rs) ----

def test_eyes_js_has_the_slot_logic():
    js = EYES_JS
    for needle in ("eyes-slot", "window.brahmaEyes", "api/senses/heartbeat", "getUserMedia", "Turn on", "Turn off",
                   "forPrompt", "api/senses/eyes/preview", "pagehide", "Let Brahma watch"):
        assert needle in js, needle
    # the compact form for the chat's senses pill: one icon button, named by its state
    for needle in ("data-compact", "be-c", "Turn the camera on", "Turn the camera off", "be-slash"):
        assert needle in js, needle
    compact = js[js.index("slot.innerHTML=compact?"):js.index("`:`", js.index("slot.innerHTML=compact?"))]
    for cls in ("be-pv", "be-lbl", "be-pause", "be-look", "be-rm", "be-watch", "be-frame", "be-ev"):
        assert cls in compact, f"the compact chip lacks .{cls}, which the script looks up"
    PAGE = pages.render("/chat")                      # as served, with Brahma Perception on (the default)
    assert '<div id="eyes-slot" data-compact></div>' in PAGE and "senses/eyes.js" in PAGE and "forPrompt" in PAGE


def test_a_message_with_the_camera_off_names_the_state():
    """An explicit request always; a message that only may be about the camera, when it sounds so."""
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("needs node")
    js = EYES_JS
    look = js[js.index("const LOOK_RE="):]
    part = js[js.index("const SEES="):js.index("function noteRemote")]
    prog = ("const E={paused:true},render=()=>{},toast=()=>{};" + look[:look.index("/i;") + 3] + part
            + "(async()=>{const o=[];for(const t of ['look at me','how do I look?','what is two plus two?'])"
              "o.push(await forPrompt(t));E.armed=true;o.push(await forPrompt('hello'));"
              "process.stdout.write(JSON.stringify(o))})()")
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    off = {"state": "off"}
    assert json.loads(out.stdout or "null") == [off, off, None, off], out.stderr


def test_every_message_gets_a_look_while_the_camera_is_on():
    """With why it looked, so a message about anything is not answered with the view."""
    import shutil
    import subprocess
    if not shutil.which("node"):
        pytest.skip("needs node")
    js = EYES_JS
    look = js[js.index("const LOOK_RE="):]
    part = js[js.index("const SEES="):js.index("function noteRemote")]
    prog = ("const E={active:true,mode:'native',includeFrame:true,letWatch:false},said=[],render=()=>{},toast=t=>said.push(t);"
            "let broken=false;const look=async()=>{if(broken)throw new Error('no');return {look_id:'l1'}};"
            + look[:look.index("/i;") + 3] + part
            + "(async()=>{const o=[];o.push(await forPrompt('what is two plus two?'),await forPrompt('look at me'),"
              "await forPrompt('(Camera) Left hand: pinch.',{event:true}));"
              "broken=true;o.push(await forPrompt('hello'),said.length,await forPrompt('look at me'),said.length);"
              "E.active=false;E.paused=true;o.push(await forPrompt('hello',{had:true}),await forPrompt('hello',{had:false}));"
              "E.paused=false;E.mode='starting';o.push(await forPrompt('hello',{had:true}));"
              "process.stdout.write(JSON.stringify(o))})()")
    out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
    seen = [{"look_id": "l1", "include_frame": why == "asked", "why": why} for why in ("along", "asked", "event")]
    assert json.loads(out.stdout or "null") == seen + [{"state": "missed"}, 0, {"state": "error"}, 1, {"state": "gone"}, None,
                                                         {"state": "missed"}], \
        out.stderr


# -- the words that ask for a look ----------------------------------------------------------------

LOOKS = ["what do you see?", "What can you see right now", "look at me", "Look at this!", "take a look at my desk",
         "can you see me?", "do you see my hand", "what am I holding?", "what does this say?", "read this sign",
         "use the camera", "what's in front of me", "what do you see",
         "can you see me now?", "Can you see me with the video on?", "are you able to see me",
         "do you see me right now?", "can you see?", "Can you see me and my dog?", "why can't you see me?",
         "you can't see me?", "can you actually see me", "You should be able to see me", "Hey, are you looking at me?",
         "is the camera on?", "I turned on the video", "how do I look?", "How many fingers am I holding up?",
         "am I in the frame?", "what am I holding up right now?"]
NOT_LOOKS = ["look at this function", "Let me look at the logs", "look into it", "what do you see as the main risk?",
             "can you see what's wrong with this code", "what am I doing wrong here in the loop",
             "what does this say about our design", "looking forward to it", "see this PR",
             "look at this code and fix it", "do you see the bug", "hello", "do you see me as a friend",
             "how do I look up a word", "what do I look for in a laptop", "can you see the error",
             "can you see if this compiles", "is the video on YouTube any good", "I have the video file",
             "turn on the lights", "how many fingers does a sloth have"]


def test_look_words_need_a_camera_request_and_stay_in_sync():
    PAGE = pages.render("/chat")
    js = re.search(r"const LOOK_RE=/(.*?)/i;", EYES_JS).group(1)
    page = re.search(r"const EYES_RE=/(.*?)/i;", PAGE).group(1)
    assert js == page, "the look-word rule has two copies; they must be the same"
    look = re.compile(js, re.I)
    for t in LOOKS:
        assert look.search(t), t
    for t in NOT_LOOKS:
        assert not look.search(t), t
    import shutil
    import subprocess
    if shutil.which("node"):                     # the browser's regex engine agrees with Python's
        prog = ("const re=/%s/i;const y=%s,n=%s;process.stdout.write(JSON.stringify("
                "[y.filter(t=>!re.test(t)),n.filter(t=>re.test(t))]))") % (js, json.dumps(LOOKS), json.dumps(NOT_LOOKS))
        out = subprocess.run(["node", "-e", prog], capture_output=True, text=True, timeout=30)
        assert json.loads(out.stdout) == [[], []], out.stdout + out.stderr


def test_camera_is_off_until_the_user_turns_it_on():
    js = EYES_JS
    assert "paused:store.get('paused')!=='0'" in js, "no stored choice means the camera stays off"
    assert "heartbeat',{want:!E.paused}" in js
    assert "store.set('paused','0')" in js.split("async function turnOn")[1].split("}")[0]


# -- graph facts and the mesh -----------------------------------------------------------------

def test_graph_facts_for_vision_models_and_services():
    from brahma.reasoner import Reasoner
    all_in = {k: {"installed": True, "path": "x"} for k in em.CARDS}
    f = eyes_graph.vision_facts(7, files=all_in, policy="private")
    det = eyes_graph.model_entity("detector")
    assert det == "vision:model/rf-detr-medium"
    assert (det, "rdf:type", "bm:ObjectDetector") in f and (det, "bm:hostedOn", "node:7") in f
    assert (det, "bm:license", '"Apache-2.0"') in f
    assert (eyes_graph.model_entity("depth"), "rdf:type", "bm:DepthEstimator") in f
    assert (eyes_graph.model_entity("ocr"), "rdf:type", "bm:TextReader") in f
    assert (eyes_graph.model_entity("pose"), "rdf:type", "bm:PoseEstimator") in f
    assert ("node:7", "bm:hasDevice", "device:7/camera0") in f
    look = "vision:look@node:7"
    assert (look, "rdf:type", "bm:ServiceVertex") in f and (look, "bm:access", '"private"') in f
    assert (look, "bm:usesModel", det) in f and (look, "bm:returnsFramesToRemote", '"false"') in f
    assert (eyes_graph.model_entity("faces"), "bm:identifiesPeople", '"false"') in f
    r, abox = Reasoner.from_triples(eyes_graph.ontology() + sorted(f))
    facts, _ = r.materialize(abox)
    assert not r.clashes(facts)
    assert eyes_graph.vision_facts(7, files={k: {"installed": False, "path": None} for k in em.CARDS}) == set()
    some = dict(all_in, grounding={"installed": False, "path": None})
    f2 = eyes_graph.vision_facts(7, files=some)
    assert not any(s == "vision:find@node:7" for s, _, _ in f2), "no service vertex without its model"


def test_the_facts_say_that_mesh_sharing_is_off_by_default(monkeypatch):
    monkeypatch.delenv("BRAHMA_EYES_MESH", raising=False)
    assert eyes_graph.service_policy() == "local"
    monkeypatch.setenv("BRAHMA_EYES_MESH", "private")
    assert eyes_graph.service_policy() == "private"


def test_the_page_shows_that_another_node_used_the_camera():
    """What such a node may do is tested where it is decided (native/dataplane/src/senses/eyes_mesh_tests.rs and
    `remote_caller` in native/vision/src/tests.rs)."""
    js = EYES_JS
    assert "noteRemote(s.remote_last)" in js and "of your mesh" in js


# -- the live view beside the camera button --------------------------------------------------------

def test_live_view_script():
    js = EYES_JS
    compact = js[js.index("slot.innerHTML=compact?"):js.index("`:`", js.index("slot.innerHTML=compact?"))]
    assert compact.index("be-tv") < compact.index("be-pause"), "the live view stands left of the camera button"
    assert "brahmaEyes.busy=b" in pages.render("/chat"), "the live view slows down while a reply is written"
