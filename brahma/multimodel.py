# SPDX-License-Identifier: AGPL-3.0-only
"""Several models on one node and one mesh (docs/architecture.md, "Several models").

A node loads its primary model (--model-dir) and any number of extra models (--extra-model DIR,
repeatable; config.json "extra_models"). Each model gets its own token engine (hfengine.HFEngine:
dense weights, tokenizer, prefix cache, decode batcher), and all of them share the node's expert
cache and RAM budget (lru.LRUExpertCache weighs each expert by its size).

Expert ids carry their model. The primary model keeps bare ids, `L3.E7`, exactly as before, so a
mesh of one model sends the same bytes on the wire and stores the same files. An extra model's
experts are `<model>:L3.E7`, with <model> the model's slug (model_graph.slug: lower case, digits and
dashes, as the model graph's `m:L3.E7` facts name them). Routes, leases, placement, telemetry and
the expert cache are all keyed by expert id, so all of them are per model without knowing it.

Who serves what: a member advertises the models it hosts ("models" in its LAN beacon and its signed
federation record, primary first). The coordinator places a model's experts only on members that
advertise it; a member that advertises nothing serves the primary model only. Extra models' experts
go only to members this mesh trusts (LAN members and trusted peers): the release checks and spot
checks that make an untrusted host's answers safe to use are still the primary model's. Nodes that
share experts share the primary model; extra models are added per node.

A one-model node names its model too (["<slug>"]). A coordinator leaves a member whose primary is
another model out of its own primary model's placement (Coordinator.other_model): a Granite node
that joined a Qwen mesh is given no Qwen experts.

Which model a member runs. Bare ids say nothing about the model, so every node states its primary
model's identity (`model_identity`) as "model_id" in its LAN beacon, view entry and federation record.
A member that states any other is foreign: it is a member of the mesh (membership, the graph store,
services), but no experts are placed on it or fetched from it, its routes are not followed, no calls
go to it and its calls are refused (ShardNode.foreign, expert_ring).
Nodes of one mesh on different models each serve their own.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re

log = logging.getLogger("brahma.multimodel")

SEP = ":"
# A model slug: what model_graph.slug makes of a model name, at most 64 characters.
_SLUG = r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?"
# An expert id: "L<layer>.E<index>", optionally after "<model slug>:". Peers send ids, and an id
# names a file under a node's expert directory: never a path.
EXPERT_ID = re.compile(rf"(?:{_SLUG}{SEP})?L\d{{1,5}}\.E\d{{1,6}}")


MODEL_ID = re.compile(r"[0-9a-f]{16}")


def stat_key(path: str) -> str:
    """A file's size, change times and inode: changes whenever its bytes may have (brahma writers rename a
    new file over the old, so a rewrite is a new inode)."""
    st = os.stat(path)
    return f"{st.st_size}|{st.st_mtime_ns}|{st.st_ctime_ns}|{st.st_ino}"


_DIGESTS: dict[str, list] = {}         # path -> [stat_key, digest] this process computed or loaded


DOWNLOADED = ".digests.json"            # in a model folder: file name -> [stat_key, digest], see keep_digests


def keep_digests(model_dir: str, digests: dict[str, str]) -> None:
    """Leave the digests of a model's expert files (file name -> digest) beside them, taken while the files
    were downloaded, so the node's first start does not read the whole model again to get them."""
    from . import weights
    d = os.path.join(model_dir, "experts")
    weights.write_atomic(os.path.join(model_dir, DOWNLOADED), json.dumps(
        {n: [stat_key(os.path.join(d, n)), v] for n, v in digests.items()}).encode())


def _downloaded(model_dir: str) -> dict[str, list]:
    """keep_digests' file as path -> [stat_key, digest]; empty when there is none or it is damaged."""
    try:
        with open(os.path.join(model_dir, DOWNLOADED)) as f:
            return {os.path.join(model_dir, "experts", n): v for n, v in json.load(f).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def file_digests(paths: dict[str, str], cache: str | None = None,
                 known: dict[str, list] | None = None) -> dict[str, str]:
    """name -> release digest (weights.digest_bytes) of each file in `paths` (name -> path), every byte
    read by up to 8 workers, each holding one file (memory: 8 expert files). A file whose stat_key is unchanged
    is not read again: this process remembers each digest, and `cache` is a JSON file of
    path -> [stat_key, digest] that keeps them across restarts; `known` holds more of the same.
    Raises when a file cannot be read or is not an expert file."""
    from . import weights
    stored: dict = {}
    if cache:
        try:
            with open(cache) as f:
                stored = json.load(f).get("files") or {}
        except (OSError, ValueError, AttributeError):
            stored = {}
        if not isinstance(stored, dict):            # a damaged cache is read again, not trusted
            stored = {}
    old = {**(known or {}), **stored, **_DIGESTS} if known or stored else _DIGESTS
    keys = {n: stat_key(p) for n, p in paths.items()}
    out, todo = {}, []
    for n, p in paths.items():
        c = old.get(p)
        if isinstance(c, list) and len(c) == 2 and c[0] == keys[n] and isinstance(c[1], str):
            out[n] = c[1]
        else:
            todo.append(n)
    if todo:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:     # hashlib and reads release the GIL
            for n, d in zip(todo, ex.map(lambda n: weights.digest_bytes(weights.read_bytes(paths[n])), todo)):
                out[n] = d
    now = {paths[n]: [keys[n], out[n]] for n in paths}
    _DIGESTS.update(now)
    if cache and any(stored.get(p) != v for p, v in now.items()):
        try:
            weights.write_atomic(cache, json.dumps({"files": now}).encode())
        except OSError as e:
            log.warning("expert digests not cached in %s: %s", cache, e)
    return out


def expert_digests(spec, cache: str | None = None) -> dict[str, str]:
    """eid -> release digest of the model directory's file for each of the spec's experts (file_digests)."""
    from . import weights
    d = os.path.join(spec.source_dir, "experts")
    return file_digests({eid: weights.expert_path(d, eid) for eid in spec.expert_ids}, cache,
                        _downloaded(spec.source_dir))


def model_identity(spec, cache: str | None = None) -> str:
    """Which model's experts a spec's bare ids name: 16 hex digits over the model's shape and the release
    digest (verify.expert_digest: sha256 over every byte) of every expert file. Content only, so every copy
    of a model gives the same identity on every build, platform and path, and checkpoints that differ in
    any byte of any expert differ. The dense weights are not in it, by design: an expert's answer depends
    only on its own weights and the row it is sent, so nodes whose experts are identical compute the same
    answers whatever their dense weights, and copies that share their experts (brahma models rebalance)
    can share hosts. `cache` (file_digests): a restart reads only expert files that changed.
    Raises when the expert files cannot be read."""
    ids = list(spec.expert_ids)
    parts = ["brahma model identity 3", spec.hidden, spec.layers, spec.experts_per_layer, len(ids)]
    digests = expert_digests(spec, cache)
    parts.append([[eid, digests[eid]] for eid in ids])
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def expert_shape(spec) -> tuple[int, int] | None:
    """(hidden, ffn) of a spec's experts, None on a stand-in without them."""
    ffn = getattr(getattr(spec, "arch", None), "ffn", None) or getattr(spec, "ffn", None)
    hidden = getattr(spec, "hidden", None)
    return (int(hidden), int(ffn)) if hidden and ffn else None


def clean_model_id(v) -> str | None:
    """A peer's model identity, None for anything that is not one."""
    return v if isinstance(v, str) and MODEL_ID.fullmatch(v) else None


def foreign_of(node) -> frozenset:
    """Members that run another primary model than `node` (ShardNode.foreign; none on a stand-in node)."""
    return getattr(node, "foreign", frozenset())


def slug(name: str) -> str:
    """model_graph.slug (kept here so the id helpers import nothing heavy)."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "model"


def model_slug(name) -> str:
    """The namespace of a model name (or of a slug, unchanged)."""
    return slug(str(name or ""))[:64].strip("-") or "model"


def split_eid(eid: str) -> tuple[str, str]:
    """("model slug" or "", bare id) of an expert id."""
    ns, sep, bare = eid.rpartition(SEP)
    return (ns, bare) if sep else ("", eid)


def ns_of(eid: str) -> str:
    return split_eid(eid)[0]


def bare(eid: str) -> str:
    return split_eid(eid)[1]


def advertised(member: dict) -> list[str] | None:
    """The model slugs a member says it hosts, primary first, or None when it says nothing (a
    one-model node: it hosts the mesh's primary model only)."""
    ms = member.get("models") if isinstance(member, dict) else None
    if not isinstance(ms, (list, tuple)):
        return None
    out = []
    for m in ms[:32]:
        if isinstance(m, str) and m:
            s = model_slug(m)
            if s not in out:
                out.append(s)
    return out


def serves(member: dict, ns: str, primary: str) -> bool:
    """Does `member` host model `ns` ("" = the mesh's primary model, whose slug is `primary`)?
    A member that advertises nothing hosts the primary only; one that advertises models hosts those.
    A namespace equal to the primary's slug is the primary."""
    have = advertised(member)
    if not ns or ns == primary:
        return have is None or not have or primary in have
    return have is not None and ns in have


class ModelSet:
    """The models a node hosts: slug -> spec and slug -> engine, the primary first."""

    def __init__(self, primary_spec, primary_engine):
        self.primary = model_slug(primary_spec.name)
        self.specs = {self.primary: primary_spec}
        self.engines = {self.primary: primary_engine}

    def add(self, spec, engine) -> str:
        s = model_slug(spec.name)
        if s in self.specs:
            raise ValueError(f"model {spec.name!r} is loaded twice")
        self.specs[s], self.engines[s] = spec, engine
        return s

    def expert_ids(self) -> list[str]:
        """Every loaded model's expert ids, each extra model's under its namespace."""
        return [f"{ns}:{e}" if (ns := self.ns(slug)) else e
                for slug, spec in self.specs.items() for e in spec.expert_ids]

    def ns(self, name) -> str:
        """The id namespace of a model name or slug: "" for the primary."""
        s = model_slug(name)
        return "" if s == self.primary else s

    def resolve(self, model) -> str:
        """The slug of a model a request names (its name, slug or directory basename); the primary
        for None or "". KeyError for a model this node does not host."""
        if model is None or model == "":
            return self.primary
        s = model_slug(model)
        if s in self.engines:
            return s
        for k, spec in self.specs.items():
            src = getattr(spec, "source_dir", None) or ""
            if model in (getattr(spec, "name", None), src) or (src and model_slug(src.rstrip("/").rsplit("/", 1)[-1]) == s):
                return k
        raise KeyError(f"this node does not host model {str(model)[:80]!r} (it hosts {', '.join(self.names())})")

    def engine_for(self, model):
        return self.engines[self.resolve(model)]

    def names(self) -> list[str]:
        return list(self.specs)

    def describe(self) -> list[dict]:
        """What a node says about its models (telemetry, /api/models)."""
        out = []
        for s, spec in self.specs.items():
            a = getattr(spec, "arch", None)
            out.append({"slug": s, "name": getattr(spec, "name", s), "primary": s == self.primary,
                        "layers": getattr(spec, "layers", None), "experts": getattr(spec, "experts_per_layer", None),
                        "vision": bool(getattr(a, "vision", None)) if a is not None else False,
                        "expert_mb": round(float(getattr(spec, "expert_mb", 0.0) or 0.0), 3)})
        return out

    def __len__(self) -> int:
        return len(self.specs)
