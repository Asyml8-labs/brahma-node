# SPDX-License-Identifier: AGPL-3.0-only
"""The models catalog: every model Brahma has converted, tested and supports, with the numbers
its conversion and its graph produce.

One record per model, built from what is on disk, never typed in by hand:

  * arch.json and manifest.json of a converted model (the converter, Asyml8-labs/converter): architecture, source and
    revision, the date it was converted, the placement plan and the conversion check
    (`--verify`: next-token logits against transformers);
  * the model's graph, counted offline with the same code a node ingests it with
    (model_graph.build_facts): vertices, facts asserted and inferred, edges by predicate. The counts
    are cached next to the model in graph_stats.json, keyed by a fingerprint of the model and the
    ontology, so they are recomputed only when either changes. A node that ingests the model adds
    its own capability facts (speech, eyes, placement) and records that ingest there too;
  * benchmark results (bench/aws/results): runs that produced text, by preset;
  * cli.PRESETS: the models `install.sh --model` and `brahma models add` set up.

`scripts/models_page.py` writes the catalog to site/models.json and renders site/models.html from
it; `brahma models catalog` refreshes the cached graph counts of this machine's models.

Public by design: a record holds names, numbers, dates and outcomes. It holds no local paths, file
names or command-line flags, and runs of private experiments are left out (PRIVATE_RUNS).
"""
from __future__ import annotations

import datetime as dt
import glob
import hashlib
import json
import os
import re
import time

SCHEMA = 1
GRAPH_STATS = "graph_stats.json"
GRAPH_FIELDS = ("vertices", "entities", "facts", "asserted", "inferred", "vocab_facts", "edges", "edges_by_type",
                "attributes", "clashes", "seconds", "computed", "computed_on", "source")      # published from the counts
PRIVATE_RUNS = re.compile(r"mother", re.I)       # result files of private experiments: never published
# Settings that can change the text a model writes (a cheaper number format for the dense layers or
# the experts). Runs with them are published as best case, apart from the exact best.
BEST_CASE = re.compile(r"--(?:dense|expert)-precision[ =](?:bf16|bfloat16|fp16|float16|int8|int4)\b")

# Readable names for the graph's predicates (the page shows these, not the IRIs).
EDGE_LABELS = {"bm:partOf": "part of", "rdf:type": "is a", "bm:inLayer": "in layer", "bm:routedBy": "routed by",
               "bm:readsKV": "reads KV head", "bm:precedes": "precedes", "rdfs:subClassOf": "subclass of",
               "bm:tiedTo": "tied to", "rdfs:subPropertyOf": "subproperty of", "bm:hostedOn": "hosted on",
               "bm:onBoard": "on board", "bm:attentionOn": "attention on", "bm:release": "release"}


# -- reading a converted model ---------------------------------------------------------

def _json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def model_dirs(roots: list[str]) -> list[str]:
    """Converted models (a directory with arch.json) under each root."""
    out = []
    for root in roots:
        for a in sorted(glob.glob(os.path.join(os.path.expanduser(root), "*", "arch.json"))):
            out.append(os.path.dirname(a))
    return out


def _files(model_dir: str) -> dict[str, int]:
    """Bytes of the files a converted model runs from (stray copies next to them don't count)."""
    from . import weights
    sizes = {"dense": 0, "experts": 0, "tokenizer": 0}
    p = os.path.join(model_dir, weights.DENSE_FILE)
    if os.path.isfile(p):
        sizes["dense"] = os.path.getsize(p)
    for p in glob.glob(os.path.join(model_dir, "experts", "*" + weights.EXPERT_EXT)):
        sizes["experts"] += os.path.getsize(p)
    for p in glob.glob(os.path.join(model_dir, "tokenizer", "**", "*"), recursive=True):
        if os.path.isfile(p):
            sizes["tokenizer"] += os.path.getsize(p)
    return sizes


def fingerprint(model_dir: str) -> str:
    """Changes when the model or the ontology changes: when cached graph counts are stale."""
    from . import model_graph as mg
    h = hashlib.sha256()
    with open(os.path.join(model_dir, "arch.json"), "rb") as f:
        h.update(f.read())
    h.update(json.dumps(_files(model_dir), sort_keys=True).encode())
    h.update(json.dumps(sorted(mg.ontology() + mg.vertex_ontology())).encode())
    from .verify import RELEASE_FILE
    h.update(str(os.path.exists(os.path.join(model_dir, RELEASE_FILE))).encode())
    return h.hexdigest()[:16]


def _vocab_facts(model_dir: str, vocab: int) -> int | None:
    """One bm:surface fact per token the tokenizer names (model_graph.vocabulary_facts)."""
    try:
        from ._native import Tokenizer
        tok = Tokenizer(os.path.join(model_dir, "tokenizer"))
    except Exception:
        return None
    n = min(vocab, len(tok))
    return sum(t is not None for t in tok.convert_ids_to_tokens(list(range(n))))


def _arch(model_dir: str):
    from .hfmoe import Arch
    return Arch(**_json(os.path.join(model_dir, "arch.json")))


def compute_graph(model_dir: str) -> dict:
    """Count the model's graph the way a node builds it, without a mesh: the dense state is mapped,
    not read (only tensor shapes are used), so this runs beside a serving node."""
    from . import model_graph as mg
    from . import weights
    t0 = time.perf_counter()
    arch = _arch(model_dir)
    dense = weights.read_dense(model_dir, mmap=True)
    m = mg.slug(arch.name or os.path.basename(model_dir.rstrip("/")))
    built = mg.build_facts(arch, dense, m, model_dir)
    total = next((int(o.strip('"')) for s, p, o in built["asserted"] if p == "bm:totalParams"), None)
    out = mg.graph_summary(built, _vocab_facts(model_dir, arch.vocab))
    out.update(model=m, total_params=total, seconds=round(time.perf_counter() - t0, 1),
               computed=dt.date.today().isoformat())
    try:
        from .profiler import hardware
        out["computed_on"] = hardware().get("cpu") or None
    except Exception:
        out["computed_on"] = None
    return out


def graph_stats(model_dir: str, compute: bool = True, recompute: bool = False) -> dict | None:
    """The model's cached graph counts, computed (and cached) when missing or stale."""
    path = os.path.join(model_dir, GRAPH_STATS)
    cached = _json(path)
    fp = fingerprint(model_dir)
    if cached.get("model_graph") and cached.get("fingerprint") == fp and not recompute:
        return cached["model_graph"]
    if not compute:
        return None
    stats = compute_graph(model_dir)
    cached.update(fingerprint=fp, model_graph=stats)
    _write(path, cached)
    return stats


def record_ingest(model_dir: str, result: dict, capability_facts: int, software: str | None = None) -> None:
    """A node ingested this model (coordinator.ingest_model_graph): keep its totals with the counts.
    `capability_facts`: the extra facts asserted with the model; when the model's own count is cached,
    the difference of the totals is kept instead (it includes the facts inferred from them)."""
    if not model_dir or not os.path.isfile(os.path.join(model_dir, "arch.json")):
        return
    path = os.path.join(model_dir, GRAPH_STATS)
    cached = _json(path)
    own = (cached.get("model_graph") or {}).get("facts")
    if own is not None and result.get("facts") is not None and result.get("vertices") == cached["model_graph"].get("vertices"):
        capability_facts = result["facts"] - own        # the capability facts and what the reasoner adds from them
    cached["node_ingest"] = {"facts": result.get("facts"), "inferred": result.get("inferred"),
                             "vertices": result.get("vertices"), "vocab_facts": result.get("vocab_facts"),
                             "capability_facts": capability_facts, "seconds": result.get("seconds"),
                             "date": dt.date.today().isoformat(), "software": software}
    _write(path, cached)


def _write(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except OSError:                             # a read-only model directory: counts just aren't cached
        pass


# -- presets and results ----------------------------------------------------------------

# Amazon's Ergo. The library's copy has Q4_K experts, 622 GB in all. ram_gb and dense_gb are worked out from
# its files at the default FP32 dense layers (INT8 dense needs 568 GB, and was run). The full commit is pinned:
# conversions and catalog records must not follow a moving branch.
ERGO_REVISION = "6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
ERGO_PRESET = {
    "hub": "Amazon-FMR/Ergo",
    "dir": "ergo-4bit",
    "ram_gb": 625, "dense_gb": 86, "disk_gb": 622,
    "license": "Amazon Ergo Open-Weights License",
    "terms": f"https://huggingface.co/Amazon-FMR/Ergo/blob/{ERGO_REVISION}/LICENSE.md",
    "terms_note": "It limits some uses, and the model is not for people under 18.",
    "revision": ERGO_REVISION,
}


def presets() -> dict:
    from .cli import PRESETS
    out = dict(PRESETS)
    # The CLI may already carry Ergo; the catalog entry is always the pinned record.
    out["ergo"] = {**(out.get("ergo") or {}), **ERGO_PRESET}
    return out


def precisions() -> dict:
    """The number formats the engine runs a converted model's experts and dense layers in."""
    from dataclasses import fields

    from .config import NodeConfig
    ch = {f.name: f.metadata["cli"]["choices"] for f in fields(NodeConfig) if "cli" in f.metadata}
    return {"experts": [c for c in ch["expert_precision"] if not c.startswith("auto")],
            "dense": [c for c in ch["dense_precision"] if c != "auto"]}


def _levels(d: dict) -> list[dict]:
    """The load levels a run recorded: one chat or N at once from one entry (c1, c4, ...), and chats
    started at every machine (spread), and a round 9 run's mixed load (summary)."""
    keys = sorted((k for k in d if re.fullmatch(r"c\d+", k) and isinstance(d[k], dict)), key=lambda k: int(k[1:]))
    levels = [d[k] for k in keys] + ([d["spread"]] if isinstance(d.get("spread"), dict) and "tokens" in d["spread"] else [])
    sm = d.get("summary")                     # round 9 runs (bench/aws/scale.py): one mixed-load level
    if isinstance(sm, dict) and "new_tokens" in sm:
        levels.append({"tokens": sm["new_tokens"], "tok_s": sm.get("decode_tok_s")})
    return levels


def bench_runs(results_dir: str) -> dict[str, list[dict]]:
    """Mesh benchmark runs by preset name. A run counts as passed when every load level it recorded
    produced tokens. Comparison runs of other runtimes and private experiments are skipped."""
    out: dict[str, list[dict]] = {}
    for f in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        name = os.path.basename(f)
        if PRIVATE_RUNS.search(name) or name.startswith("ollama"):
            continue
        d = _json(f)
        setup = d.get("setup") if isinstance(d.get("setup"), dict) else {}
        if setup.get("changes_outputs"):          # round 9 settings that change replies never set a best speed
            continue
        model = setup.get("model")
        levels = _levels(d)
        for k in ("measure", "alone"):            # chat5b and device runs keep the mesh's numbers one level down
            if not levels and isinstance(d.get(k), dict):
                d, levels = d[k], _levels(d[k])
        if not model or not levels:
            continue
        tok_s = [lv.get("tok_s") or 0 for lv in levels]
        one = d["c1"] if isinstance(d.get("c1"), dict) else {}
        types: dict = {}
        for i in setup.get("instances") or []:
            types[i.get("type")] = types.get(i.get("type"), 0) + 1
        out.setdefault(model, []).append({
            "date": (setup.get("started") or "")[:10] or None, "machines": setup.get("nodes"),
            "passed": all((lv.get("tokens") or 0) > 0 for lv in levels),
            "best_tok_s": max(tok_s), "commit": setup.get("commit"),
            "best_case": bool(BEST_CASE.search(str(setup.get("extra") or ""))),
            # one chat alone, for the per-model tables on the benchmarks page
            "one_tok_s": one.get("tok_s"), "one_p50_ms": one.get("p50_ms"), "one_ttft_ms": one.get("ttft_p50_ms"),
            "hosts": " + ".join(f"{c} x {t}" for t, c in sorted(types.items(), key=lambda tc: (tc[1], str(tc[0]))))})
    return out


def _bench_test(runs: list[dict], link: str | None) -> dict:
    ok = [r for r in runs if r["passed"]]
    dates = sorted(r["date"] for r in runs if r["date"])
    exact = max((r["best_tok_s"] for r in ok if not r["best_case"]), default=None)
    best_case = max((r["best_tok_s"] for r in ok if r["best_case"]), default=None)
    return {"suite": "AWS mesh benchmark", "passed": bool(ok), "runs": len(runs), "passed_runs": len(ok),
            "first": dates[0] if dates else None, "last": dates[-1] if dates else None,
            "max_machines": max((r["machines"] or 0) for r in ok) if ok else None,
            "best_tok_s": exact,
            "best_case_tok_s": best_case if best_case and (exact is None or best_case > exact) else None,
            "link": link}


# -- one record -------------------------------------------------------------------------

def _hub_id(source: str | None, model_dir: str, preset: dict | None) -> str:
    """The Hugging Face id: the manifest's source when it is one, else the matching preset's."""
    if source and re.fullmatch(r"[\w.-]+/[\w.-]+", source) and not source.startswith(("models/", ".")):
        return source
    if preset:
        return preset["hub"]
    return os.path.basename((source or model_dir).rstrip("/"))


def _preset_for(model_dir: str, source: str | None) -> str | None:
    base = os.path.basename(model_dir.rstrip("/"))
    tail = (source or "").rstrip("/").split("/")[-1].lower()
    for k, p in presets().items():
        if p["dir"] == base or p["hub"].split("/")[-1].lower() == tail:
            return k
    return None


def params(arch, total: int | None) -> dict:
    """Total parameters (embeddings included) and those active per token."""
    if total is None:
        return {"total": None, "active": None}
    if arch.router == "dense":                  # every MLP slice runs for every token
        return {"total": total, "active": total}
    per_expert = 3 * arch.hidden * arch.ffn
    idle = (len(arch.expert_ids) - arch.top_k * len(arch.moe_layers)) * per_expert
    return {"total": total, "active": total - idle}


def local_record(model_dir: str, compute: bool = True, recompute: bool = False) -> dict:
    """The catalog record of one converted model on this machine."""
    arch = _arch(model_dir)
    man = _json(os.path.join(model_dir, "manifest.json"))
    key = _preset_for(model_dir, man.get("source"))
    preset = presets().get(key) if key else None
    g = graph_stats(model_dir, compute=compute, recompute=recompute)
    ingest = _json(os.path.join(model_dir, GRAPH_STATS)).get("node_ingest")
    sizes = _files(model_dir)
    plan = man.get("plan") or {}
    ver = man.get("verification") or {}
    tests = []
    if ver:
        tests.append({"suite": "conversion check", "passed": bool(ver.get("passed")),
                      "date": (man.get("converted") or "")[:10] or None,
                      "detail": {k: ver.get(k) for k in ("reference_dtype", "max_abs_logit_diff", "same_next_token",
                                                        "top5_overlap") if k in ver}})
    gb = lambda b: round(b / 2**30, 2)
    rec = {
        "id": _hub_id(man.get("source"), model_dir, preset),
        "revision": man.get("revision"),
        "family": arch.model_type,
        "kind": "dense" if arch.router == "dense" else "mixture-of-experts",
        "architecture": _arch_fields(arch),
        "params": params(arch, (g or {}).get("total_params")),
        "size": {"disk_gb": gb(sum(sizes.values())), "experts_gb": gb(sizes["experts"]), "dense_gb": gb(sizes["dense"]),
                 "ram_gb": preset.get("ram_gb") if preset else None,
                 "token_node_gb": plan.get("token_node_dense_gb_fp32")},
        "precisions": {"stored": "FP16 experts", **precisions()},
        "graph": {k: v for k, v in (g or {}).items() if k in GRAPH_FIELDS} or None,
        "node_graph": ingest or None,
        "conversion": {"date": (man.get("converted") or "")[:10] or None, "commit": man.get("brahma_commit"),
                       "seconds": man.get("convert_seconds"), "host": man.get("host")},
        "status": {"converted": True, "tests": tests,
                   "supported": {"preset": key, "revision": preset.get("revision")} if preset else None},
    }
    return rec


def _arch_fields(arch) -> dict:
    return {"layers": arch.layers, "hidden": arch.hidden, "heads": arch.heads, "kv_heads": arch.kv_heads,
            "vocab": arch.vocab, "experts": arch.experts if arch.router != "dense" else None,
            "top_k": arch.top_k if arch.router != "dense" else None, "expert_width": arch.ffn,
            "moe_layers": len(arch.moe_layers), "shared_expert": bool(arch.shared),
            "expert_nodes": len(arch.expert_ids)}


def preset_record(key: str) -> dict:
    """A supported model with no conversion on this machine: what the preset says."""
    p = presets()[key]
    return {"id": p["hub"], "revision": p.get("revision"), "family": None, "kind": None, "architecture": None,
            "params": {"total": None, "active": None},
            "size": {"disk_gb": None, "experts_gb": None, "dense_gb": None, "ram_gb": p.get("ram_gb"),
                     "token_node_gb": None},
            "precisions": None, "graph": None, "node_graph": None,
            "conversion": {"date": None, "commit": None, "seconds": None, "host": None},
            "status": {"converted": False, "tests": [], "supported": {"preset": key, "revision": p.get("revision")}}}


# -- the catalog ------------------------------------------------------------------------

def collect(roots: list[str], results_dir: str | None = None, existing: dict | None = None,
            compute: bool = True, recompute: bool = False, links: dict[str, str] | None = None) -> dict:
    """Records for this machine's converted models, merged into `existing` (a previous catalog,
    which keeps models converted elsewhere), with benchmark runs and preset support refreshed."""
    models = {m["id"]: m for m in (existing or {}).get("models", [])}
    for d in model_dirs(roots):
        r = local_record(d, compute=compute, recompute=recompute)
        prev = models.get(r["id"])
        if prev and prev.get("graph") and not r.get("graph"):
            r["graph"] = prev["graph"]
        models[r["id"]] = r
    by_hub = {p["hub"]: k for k, p in presets().items()}
    for key, p in presets().items():
        if p["hub"] not in models:
            models[p["hub"]] = preset_record(key)
    runs = bench_runs(results_dir) if results_dir else {}
    for m in models.values():
        st = m["status"]
        key = by_hub.get(m["id"])
        st["supported"] = {"preset": key, "revision": presets()[key].get("revision")} if key else None
        st["tests"] = [t for t in st.get("tests", []) if t["suite"] != "AWS mesh benchmark"]
        if key and runs.get(key):
            st["tests"].append(_bench_test(runs[key], (links or {}).get(key)))
            st["converted"] = True                 # a mesh ran it, so it was converted (on those hosts)
    order = list(presets())
    rank = lambda m: (order.index(by_hub[m["id"]]) if m["id"] in by_hub else len(order), m["id"].lower())
    return {"schema": SCHEMA, "models": sorted(models.values(), key=rank)}


def tested(m: dict) -> bool:
    return any(t.get("passed") for t in m["status"].get("tests", []))
