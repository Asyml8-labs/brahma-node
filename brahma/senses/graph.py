# SPDX-License-Identifier: AGPL-3.0-only
"""Speech (and vision) models and services as facts in Brahma's graph.

The language model is decomposed into vertices that compute on their own shards (model_graph.py).
The speech models are not: each one runs whole inside one senses host. In the graph they are

  * model entities (`speech:parakeet-tdt-0.6b-v3`, ...) typed bm:SpeechToText, bm:TextToSpeech or
    bm:VoiceActivity, with license, runtime and source, their ONNX graphs as components and the
    weight tensors of those graphs (name, shape, stored elements; tensors under MIN_TENSOR elements
    are only counted);
  * service vertices (`speech:stt`, `speech:tts`, `speech:vad`, typed bm:SpeechService) that a node
    calls over the mesh (native senses/speech.rs). A service vertex is `bm:providedBy` a model and `bm:hostedOn`
    every node that serves it, like an expert is hosted on its nodes;
  * devices: `node:N bm:hasDevice device:N:microphone` (bm:Microphone) and `...:speaker`.

Decomposing the speech models into per-head vertices, as the language model is, is future work.
"""
from __future__ import annotations

from ..model_graph import HOSTED_ON, PART_OF, lit
from ..reasoner import DISJOINT, DOMAIN, RANGE, RDF_TYPE, SUBCLASS, Triple
from . import models

MIN_TENSOR = 1024                 # smaller tensors (biases of tiny layers, constants) are counted, not listed
SERVICES = {
    "stt": {"ent": "speech:stt", "op": "speech_stt", "limit": "30 s of 16 kHz mono PCM per call"},
    "tts": {"ent": "speech:tts", "op": "speech_tts", "limit": "1000 characters per call"},
    "vad": {"ent": "speech:vad", "op": None, "limit": "used inside the senses host only"},
}


def ontology() -> list[Triple]:
    sub = [("bm:SpeechModel", "bm:Model"), ("bm:SpeechToText", "bm:SpeechModel"),
           ("bm:TextToSpeech", "bm:SpeechModel"), ("bm:VoiceActivity", "bm:SpeechModel"),
           ("bm:AudioTagging", "bm:SpeechModel"),
           ("bm:VisionModel", "bm:Model"), ("bm:OnnxGraph", "bm:Component"),
           ("bm:ServiceVertex", "bm:Vertex"), ("bm:SpeechService", "bm:ServiceVertex"),
           ("bm:VisionService", "bm:ServiceVertex"), ("bm:Microphone", "bm:Device"),
           ("bm:Speaker", "bm:Device"), ("bm:Camera", "bm:Device"),
           ("bm:Model", "bm:Hostable"), ("bm:ServiceVertex", "bm:Hostable")]
    t: list[Triple] = [(a, SUBCLASS, b) for a, b in sub]
    t += [("bm:providedBy", DOMAIN, "bm:ServiceVertex"), ("bm:providedBy", RANGE, "bm:Model"),
          ("bm:hasDevice", DOMAIN, "bm:ComputeNode"), ("bm:hasDevice", RANGE, "bm:Device"),
          ("bm:Device", DISJOINT, "bm:ComputeNode"), ("bm:ServiceVertex", DISJOINT, "bm:Component")]
    return t


def model_entity(key: str) -> str:
    return f"speech:{models.SPEECH_MODELS[key]['id']}" if key in models.SPEECH_MODELS else f"speech:{key}"


def _model(ent: str, m: dict) -> list[Triple]:
    f = [(ent, RDF_TYPE, m["kind"]), (ent, "bm:name", lit(m["name"])), (ent, "bm:license", lit(m["license"])),
         (ent, "bm:runtime", lit(m["runtime"]))]
    if m.get("upstream"):
        f.append((ent, "bm:upstream", lit(m["upstream"])))
    if m.get("hub"):
        f.append((ent, "bm:sourceRepo", lit(m["hub"])))
    if m.get("attribution"):
        f.append((ent, "bm:attribution", lit(m["attribution"])))
    return f


def model_facts(key: str, with_tensors: bool = True) -> list[Triple]:
    """Facts for one installed speech model, its ONNX graphs and their weight tensors."""
    m = models.SPEECH_MODELS[key]
    ent = model_entity(key)
    f = _model(ent, m)
    man = models.manifest(key) if with_tensors else None
    if man:
        f.append((ent, "bm:storedElements", lit(man["params"])))
    for comp, rel in m["graphs"].items():
        c = f"{ent}/{comp}"
        f += [(c, RDF_TYPE, "bm:OnnxGraph"), (c, PART_OF, ent), (c, "bm:storedIn", lit(rel))]
        info = (man or {}).get("components", {}).get(comp)
        if not info:
            continue
        f += [(c, "bm:onnxNodes", lit(info["nodes"])), (c, "bm:bytes", lit(info["bytes"])),
              (c, "bm:storedElements", lit(info["params"]))]
        small = 0
        for t in info["tensors"]:
            if t["params"] < MIN_TENSOR:
                small += 1
                continue
            te = f"{c}/{t['name']}"
            f += [(te, RDF_TYPE, "bm:WeightTensor"), (te, PART_OF, c),
                  (te, "bm:shape", lit("x".join(str(s) for s in t["shape"]) or "scalar")),
                  (te, "bm:params", lit(t["params"])), (te, "bm:dtype", lit(t["dtype"]))]
        f.append((c, "bm:smallTensors", lit(small)))
    return f


def service_facts(avail: dict) -> list[Triple]:
    """The service vertices and which models provide them, for what this machine has."""
    f: list[Triple] = []
    for key, s in SERVICES.items():
        f += [(s["ent"], RDF_TYPE, "bm:SpeechService"), (s["ent"], "bm:limit", lit(s["limit"])),
              (s["ent"], "bm:access", lit("private: this machine and its LAN mesh only, never federated peers"))]
        if s["op"]:
            f.append((s["ent"], "bm:controlOp", lit(s["op"])))
    if avail.get("stt"):
        f.append(("speech:stt", "bm:providedBy", model_entity("stt")))
    if avail.get("apple_stt"):
        f += _model("speech:apple-speechanalyzer", models.APPLE_STT)
        f.append(("speech:stt", "bm:providedBy", "speech:apple-speechanalyzer"))
    if avail.get("tts"):
        f.append(("speech:tts", "bm:providedBy", model_entity("tts")))
    if avail.get("pocket"):
        f.append(("speech:tts", "bm:providedBy", model_entity("pocket")))
    if avail.get("say"):
        f += _model("speech:macos-say", models.SAY_TTS)
        f.append(("speech:tts", "bm:providedBy", "speech:macos-say"))
    if avail.get("vad"):
        f.append(("speech:vad", "bm:providedBy", model_entity("vad")))
    return f


def static_facts(avail: dict | None = None, with_tensors: bool = True) -> list[Triple]:
    """Ontology, the installed models and the service vertices: asserted facts for the reasoner."""
    avail = avail if avail is not None else models.available()
    f = ontology()
    for key in models.SPEECH_MODELS:
        if avail.get(key):
            f += model_facts(key, with_tensors)
    return f + service_facts(avail)


def placement_facts(state: dict) -> set[Triple]:
    """Which node serves which speech service and model, and its audio devices, from telemetry.
    Already materialized (types included), like model_graph.placement_facts."""
    f: set[Triple] = set()
    for n in state.get("nodes", []):
        s = n.get("senses") or {}
        if not s:
            continue
        N = f"node:{n['node_id']}"
        serves = {"stt": s.get("stt") or s.get("apple_stt"), "tts": s.get("tts") or s.get("pocket") or s.get("say"),
                  "vad": s.get("vad")}
        for key, on in serves.items():
            if on:
                ent = SERVICES[key]["ent"]
                f |= {(ent, HOSTED_ON, N), (ent, RDF_TYPE, "bm:SpeechService"), (ent, RDF_TYPE, "bm:Hostable")}
        for key in models.SPEECH_MODELS:
            if s.get(key):
                f.add((model_entity(key), HOSTED_ON, N))
        if s.get("apple_stt"):
            f.add(("speech:apple-speechanalyzer", HOSTED_ON, N))
        if s.get("say"):
            f.add(("speech:macos-say", HOSTED_ON, N))
        for kind, cls in (("microphone", "bm:Microphone"), ("speaker", "bm:Speaker")):
            name = (s.get("devices") or {}).get(kind)
            if name:
                d = f"device:{n['node_id']}:{kind}"
                f |= {(N, "bm:hasDevice", d), (d, RDF_TYPE, cls), (d, RDF_TYPE, "bm:Device"), (d, "bm:name", lit(name))}
    return f
