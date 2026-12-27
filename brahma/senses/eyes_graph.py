# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma's eyes in the graph: vision models as entities and `vision:*` as service vertices.

Two kinds of facts, written next to the placement facts (coordinator.sync_placement_facts):

* Model entities, one per perception model installed on this node, with the model_graph
  conventions: `rdf:type` (bm:ObjectDetector, bm:DepthEstimator, bm:TextReader,
  bm:PoseEstimator, bm:FaceDetector; all bm:VisionModel), name, hub id, license, task, device,
  and placement `bm:hostedOn node:<id>`. The node gets `bm:hasDevice` its camera.
* Service vertices `vision:look`, `vision:find`, `vision:read_text`, `vision:watch` on this node.
  A service vertex is one callable unit of work with bounded input and output; it is NOT a
  decomposition of the vision models into per-head or per-neuron vertices the way language
  models are decomposed (model_graph.decompose). The vision models run whole, in the senses
  host on the camera's machine.

Who may call a service vertex over the mesh (Control op `vision_call`) is decided where it is
served, native/dataplane/src/senses/eyes_mesh.rs; the facts here say what it decides: by default
nobody else ("local"), and with BRAHMA_EYES_MESH=private this mesh's own members.
"""
from __future__ import annotations

import os
import time

from ..model_graph import HOSTED_ON, lit
from ..reasoner import DISJOINT, DOMAIN, RANGE, RDF_TYPE, SUBCLASS, Triple

SERVICES = {
    "look": {"uses": ["detector", "pose", "faces", "hands"],
             "doc": "scene report: objects, people (counted, never identified), hands and gestures"},
    "find": {"uses": ["grounding"], "doc": "open-vocabulary search for a text query"},
    "read_text": {"uses": ["ocr"], "doc": "text read in the scene, in reading order"},
    "watch": {"uses": ["detector", "hands"], "doc": "batched change events while watching"},
}
MAX_REQUEST_BYTES = 4096          # eyes_mesh.rs MAX_REQUEST
MAX_RESPONSE_BYTES = 64 * 1024    # and MAX_REPLY
POLICIES = ("off", "local", "private")
DEFAULT_POLICY = "local"          # other nodes may not use this camera unless the owner opts in


def service_policy() -> str:
    p = os.environ.get("BRAHMA_EYES_MESH", DEFAULT_POLICY).strip().lower()
    return p if p in POLICIES else DEFAULT_POLICY


def share_frames() -> bool:
    return os.environ.get("BRAHMA_EYES_SHARE_FRAMES", "") == "1"


def ontology() -> list[Triple]:
    sub = [("bm:ObjectDetector", "bm:VisionModel"), ("bm:DepthEstimator", "bm:VisionModel"),
           ("bm:TextReader", "bm:VisionModel"), ("bm:PoseEstimator", "bm:VisionModel"),
           ("bm:FaceDetector", "bm:VisionModel"), ("bm:Camera", "bm:Device"),
           ("bm:VisionService", "bm:ServiceVertex")]
    t: list[Triple] = [(a, SUBCLASS, b) for a, b in sub]
    t += [("bm:hasDevice", DOMAIN, "bm:ComputeNode"), ("bm:hasDevice", RANGE, "bm:Device"),
          ("bm:usesModel", DOMAIN, "bm:ServiceVertex"), ("bm:usesModel", RANGE, "bm:VisionModel"),
          ("bm:readsDevice", DOMAIN, "bm:ServiceVertex"), ("bm:readsDevice", RANGE, "bm:Device"),
          ("bm:VisionModel", DISJOINT, "bm:ComputeNode"), ("bm:ServiceVertex", DISJOINT, "bm:VisionModel")]
    return t


def model_entity(key: str) -> str:
    from .eyes_models import CARDS
    return "vision:model/" + CARDS[key]["name"].lower().replace(" ", "-").replace("(", "").replace(")", "")


def vision_facts(node_id: int, files: dict | None = None, policy: str | None = None) -> set[Triple]:
    """Facts for the vision models installed on this node and its service vertices.
    `files` is eyes_models.file_status() (passed in by tests); nothing here loads a model."""
    from .eyes_models import CARDS, file_status
    files = file_status() if files is None else files
    policy = policy or service_policy()
    N, cam = f"node:{node_id}", f"device:{node_id}/camera0"
    f: set[Triple] = set()
    installed = [k for k, v in files.items() if v.get("installed") and k in CARDS]
    if not installed:
        return f
    f |= {(N, "bm:hasDevice", cam), (cam, RDF_TYPE, "bm:Camera"),
          (cam, "bm:liveOnlyWhile", lit("a chat page on this node is open and not paused"))}
    for k in installed:
        c, E = CARDS[k], model_entity(k)
        f |= {(E, RDF_TYPE, c["type"]), (E, RDF_TYPE, "bm:VisionModel"), (E, "bm:name", lit(c["name"])),
              (E, "bm:hub", lit(c["hub"])), (E, "bm:license", lit(c["license"])), (E, "bm:task", lit(c["task"])),
              (E, "bm:device", lit("cpu")), (E, HOSTED_ON, N)}
        if k == "faces":
            f.add((E, "bm:identifiesPeople", lit("false")))
    for name, s in SERVICES.items():
        if not all(u in installed for u in s["uses"]):
            continue
        S = f"vision:{name}@node:{node_id}"
        f |= {(S, RDF_TYPE, "bm:VisionService"), (S, RDF_TYPE, "bm:ServiceVertex"), (S, "bm:service", lit(f"vision:{name}")),
              (S, HOSTED_ON, N), (S, "bm:readsDevice", cam), (S, "bm:access", lit(policy)),
              (S, "bm:maxRequestBytes", lit(MAX_REQUEST_BYTES)), (S, "bm:maxResponseBytes", lit(MAX_RESPONSE_BYTES)),
              (S, "bm:returnsFramesToRemote", lit(str(share_frames()).lower())), (S, "bm:doc", lit(s["doc"]))}
        f |= {(S, "bm:usesModel", model_entity(u)) for u in s["uses"]}
    return f


_cache: dict = {}
CACHE_S = 60.0


def cached_vision_facts(node_id: int) -> set[Triple]:
    """vision_facts, re-checked at most every CACHE_S (the coordinator syncs every 5 s). Never raises:
    a broken vision install must not stop placement sync."""
    now = time.time()
    hit = _cache.get(node_id)
    if hit and now - hit[0] < CACHE_S:
        return hit[1]
    try:
        facts = vision_facts(node_id)
    except Exception:
        facts = set()
    _cache[node_id] = (now, facts)
    return facts
