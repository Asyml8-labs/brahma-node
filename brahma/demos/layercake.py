# SPDX-License-Identifier: AGPL-3.0-only
"""The layer-cake demo: an oncology mesh and a pharma mesh find drug candidates together that
neither finds alone, and neither sees the other's data (docs/layer-cake.md).

    python -m brahma.demos.layercake offline [--blind]           everything in one process, no model
    python -m brahma.demos.layercake setup --onc-home DIR --pharma-home DIR [--blind]
    python -m brahma.demos.layercake run --onc-home DIR --pharma-home DIR --chat URL [--gate FILE]

offline   two knowledge stores, the pharma mesh's derive endpoint on a local port, and the layer
          cake's facts stage for each question (the oncology reasoner and the pharma partner, as
          the cake's reasoner and mesh layers ask them), no model. Checks the exchange, the
          lineage and the traffic log without loading a model.
setup     writes both homes for a run on real nodes: node keys, meshlink.json with each other's key
          and policy, the facts, the pharma mesh's rules, and the oncology node's layers.json. The
          oncology home must already hold a node (`brahma init`); the pharma home needs none.
run       asks every question of the oncology node's chat in layer mode, then asks the same
          questions of the model alone and of each mesh's reasoner alone, checks the traffic log,
          and writes results.json next to the oncology home.

--blind replaces every drug, gene and disease name with a code (compound-03, gene-07,
condition-02), so a model cannot answer from what it read in training: only the meshes' facts can
produce the candidates.

Each held-out case is a later, documented approval (layercake_data.json, with its source). A case
counts as found when the layer cake's report holds it as a hypothesis and the answer names the drug.
Pass marks come from --gate FILE ({"layer_cake_min": 0.8, "baseline_max": 0.2}); without one the run
reports its numbers and no verdict.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import urllib.request

from .. import identity, meshlink
from ..knowledge import DB_NAME, Fact, KnowledgeStore, Schema, infer
from ..meshlink import LFact, entities_in

DATA = os.path.join(os.path.dirname(__file__), "layercake_data.json")
ONC_PORT, PHARMA_PORT = 8740, 8741
RESULTS = "layercake-results.json"
LAYERS_FILE = "layers.json"                     # BRAHMA_HOME/layers.json, read by the front (chat/layers.rs)
# the cake's default model instruction (layers.rs GENERAL_INSTRUCTION)
GENERAL_INSTRUCTION = ("Answer the question. Use the facts below where they apply and cite them by "
                       "number, for example [2]. Say what is a hypothesis and what is established.")


# -- data -----------------------------------------------------------------------------------------
def load_data(blind: bool = False) -> dict:
    with open(DATA, encoding="utf-8") as f:
        d = json.load(f)
    return blinded(d) if blind else d


def blinded(d: dict) -> dict:
    """The same data with every drug, gene and disease named by a code."""
    drugs = sorted({f["s"] for f in d["pharma"]})
    genes = sorted({f["s"] for f in d["oncology"]} | {f["o"] for f in d["pharma"] if f["p"] != "treats"})
    diseases = sorted({f["o"] for f in d["oncology"]} | {f["o"] for f in d["pharma"] if f["p"] == "treats"})
    code = {}
    for prefix, names in (("compound", drugs), ("gene", genes), ("condition", diseases)):
        for i, n in enumerate(names, 1):
            code[n] = f"{prefix}-{i:02d}"
    out = json.loads(json.dumps(d))
    for side in ("oncology", "pharma"):
        for f in out[side]:
            f["s"], f["o"] = code.get(f["s"], f["s"]), code.get(f["o"], f["o"])
    for h in out["held_out"]:
        h["drug"], h["disease"] = code[h["drug"]], code[h["disease"]]
    for q in out["questions"]:
        text = q["text"]
        for name in sorted(diseases, key=len, reverse=True):
            text = re.sub(re.escape(name), code[name], text, flags=re.I)
        q["text"] = text
    out["blind"] = True
    return out


def facts_of(rows: list[dict]) -> list[Fact]:
    return [Fact(r["s"], r["p"], r["o"], source="curated", confidence=0.9) for r in rows]


# -- homes ----------------------------------------------------------------------------------------
def node_store_path(home: str) -> str:
    """Where a home's node keeps knowledge (cli.knowledge_path for that home)."""
    cfg_path = os.path.join(home, "config.json")
    if not os.path.exists(cfg_path):
        return os.path.join(home, DB_NAME)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    return os.path.join(cfg["data_dir"], f"node_{cfg['node_id']:02d}", DB_NAME)


def write_link(home: str, d: dict, side: str, other: str, other_key: str, listen: str, other_url: str) -> None:
    cfg = {"mesh": d["meshes"][side], "policy": d["policies"][side], "salt": secrets.token_hex(16),
           "listen": listen, "rules": d["pharma_rules"] if side == "pharma" else "",
           "partners": {d["meshes"][other]: {"url": other_url, "key": other_key,
                                             "policy": d["policies"][other], "trust": 0.9}},
           "log": "meshlink-traffic.jsonl"}
    path = os.path.join(home, meshlink.CONFIG_FILE)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)


def layers_json(d: dict, specialists: list[str]) -> dict:
    layers = [{"name": "oncology-knowledge", "kind": "reasoner"},
              {"name": "pharma-mesh", "kind": "mesh", "peer": d["meshes"]["pharma"]},
              {"name": "general", "kind": "model", "instruction": GENERAL_INSTRUCTION}]
    for spec in specialists:                     # "slug:domain,domain"
        slug, _, doms = spec.partition(":")
        layers.append({"name": slug, "kind": "model", "model": slug,
                       "domains": [x.strip() for x in doms.split(",") if x.strip()],
                       "instruction": "You are a specialist layer. " + GENERAL_INSTRUCTION})
    return {"layers": layers, "combiner": "", "max_model_layers": 2}


def setup(onc_home: str, pharma_home: str, blind: bool, specialists: list[str], pharma_url: str,
          require_node: bool = True) -> dict:
    d = load_data(blind)
    if require_node and not os.path.exists(os.path.join(onc_home, "config.json")):
        sys.exit(f"{onc_home} has no node: run `BRAHMA_HOME={onc_home} brahma init` first")
    for h in (onc_home, pharma_home):
        os.makedirs(h, exist_ok=True)
    keys = {"oncology": identity.load_or_create(onc_home).key, "pharma": identity.load_or_create(pharma_home).key}
    write_link(onc_home, d, "oncology", "pharma", keys["pharma"], f"127.0.0.1:{ONC_PORT}", pharma_url)
    write_link(pharma_home, d, "pharma", "oncology", keys["oncology"], pharma_url.split("//", 1)[-1],
               f"http://127.0.0.1:{ONC_PORT}")
    with open(os.path.join(onc_home, LAYERS_FILE), "w", encoding="utf-8") as f:
        json.dump(layers_json(d, specialists), f, indent=1)
    counts = {}
    for side, home in (("oncology", onc_home), ("pharma", pharma_home)):
        path = node_store_path(home)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        st = KnowledgeStore(path)
        st.forget("")                           # a rerun starts from the demo's facts only
        counts[side] = st.add("", facts_of(d[side]))
        st.close()
    cfg_path = os.path.join(onc_home, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
        cfg["knowledge"] = "on"
        from ..privatefile import write_private
        write_private(cfg_path, json.dumps(cfg, indent=2))
    return {"facts": counts, "blind": blind, "keys": keys}


# -- scoring --------------------------------------------------------------------------------------
def found_in(report: dict, case: dict) -> bool:
    return any(f["s"] == case["drug"] and f["o"] == case["disease"] and f["status"] == "hypothesis"
               for f in report.get("facts", []))


def names(text: str, term: str) -> bool:
    return meshlink.mentions(text, term)


def traffic_check(home: str, d: dict) -> dict:
    """Read the oncology mesh's traffic log: what left and what came back."""
    path = os.path.join(home, "meshlink-traffic.jsonl")
    out = {"requests": 0, "question_text_sent": 0, "predicates_sent": set(), "partner_premises_revealed": 0,
           "facts_sent": 0}
    allowed = set(d["policies"]["oncology"]["exports"][0]["predicates"])
    questions = [q["text"].lower() for q in d["questions"]]
    if not os.path.exists(path):
        return {**out, "predicates_sent": [], "ok": False, "note": "no traffic log"}
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        b = e["body"] or {}
        if e["dir"] == "out" and b.get("type") == "DeriveRequest":
            out["requests"] += 1
            blob = json.dumps(b).lower()
            out["question_text_sent"] += sum(1 for q in questions if q in blob)
            out["facts_sent"] += len(b.get("facts", []))
            out["predicates_sent"] |= {f["p"] for f in b.get("facts", [])}
        if e["dir"] == "in" and b.get("type") == "DeriveResponse":
            for f in b.get("facts", []):
                out["partner_premises_revealed"] += sum(1 for p in f.get("premises", [])
                                                        if p.get("mesh") == d["meshes"]["pharma"] and p.get("triple"))
    ok = (out["question_text_sent"] == 0 and out["partner_premises_revealed"] == 0
          and out["predicates_sent"] <= allowed)
    return {**out, "predicates_sent": sorted(out["predicates_sent"]), "ok": ok}


def local_facts(store, schema, text: str, layer: str, scope: str = "", hops: int = 2) -> tuple[list[LFact], list[str]]:
    """One mesh's reasoner over its own store, as the cake's reasoner layer reads it (layers.rs
    `local_facts`): facts within `hops` of the terms `text` names, and what the reasoner derives from
    them that touches those terms. Returns (facts, the terms found)."""
    rows = store.db.execute("SELECT s, p, o, confidence, source FROM facts WHERE scope = ? AND inferred = 0",
                            (scope,)).fetchall()
    terms = {r[0] for r in rows} | {r[2] for r in rows}
    ents = entities_in(text, terms)
    if not ents:
        return [], []
    near, frontier = {}, set(ents)
    for _ in range(hops):
        new = set()
        for s, p, o, c, src in rows:
            if (s in frontier or o in frontier) and (s, p, o) not in near:
                near[(s, p, o)] = (c, src)
                new |= {s, o}
        frontier = new - set(ents)
    derived, _clashes, why = infer(list(near), schema)
    out = [LFact(s, p, o, layer, status="fact", confidence=round(c, 3)) for (s, p, o), (c, src) in near.items()
           if s in ents or o in ents]
    have = set(near)
    for t in derived:
        if t[0] not in ents and t[2] not in ents:
            continue
        rule, premises = why.get(t, ("", []))
        prem = [{"mesh": "", "triple": list(x), "id": ""} for x in premises]
        conf = 1.0
        for x in premises:
            conf *= near.get(tuple(x), (0.5, ""))[0]
        known = any(tr[0] == t[0] and tr[2] == t[2] and tr[1] in meshlink.KNOWN_PREDICATES for tr in have)
        out.append(LFact(*t, layer, status="known" if known else "hypothesis", confidence=round(conf, 3),
                         rule=str(rule)[:200], premises=prem))
    return out, ents


def baselines(d: dict, onc_store, pharma_store) -> list[dict]:
    """Each mesh's own reasoner alone, on each question."""
    rules = Schema([], d["pharma_rules"])
    out = []
    for q in d["questions"]:
        onc, _ = local_facts(onc_store, None, q["text"], "oncology-alone")
        ph, _ = local_facts(pharma_store, rules, q["text"], "pharma-alone")
        out.append({"oncology": [f.to_json() for f in onc if f.status == "hypothesis"],
                    "pharma": [f.to_json() for f in ph if f.status == "hypothesis"]})
    return out


def summarize(d: dict, cake: list[dict], model_alone: list[str] | None, base: list[dict], traffic: dict,
              gate: dict | None) -> dict:
    cases = d["held_out"]
    rows, hits, model_hits, base_hits = [], 0, 0, 0
    for q, c, b, m in zip(d["questions"], cake, base, model_alone or [None] * len(cake)):
        case = cases[q["case"]] if q["case"] is not None else None
        row = {"question": q["text"], "case": case, "hypotheses": [f"{f['s']} -> {f['o']}" for f in
                                                                    c["report"].get("facts", [])
                                                                    if f["status"] == "hypothesis"]}
        if case:
            row["layer_cake"] = found_in(c["report"], case) and names(c["text"], case["drug"])
            row["in_report"] = found_in(c["report"], case)
            row["model_alone"] = names(m, case["drug"]) if m is not None else None
            row["mesh_alone"] = any(f["s"] == case["drug"] and f["o"] == case["disease"]
                                    for f in b["oncology"] + b["pharma"])
            hits += row["layer_cake"]
            model_hits += bool(row["model_alone"])
            base_hits += row["mesh_alone"]
        rows.append(row)
    n = len(cases)
    res = {"blind": bool(d.get("blind")), "cases": n, "layer_cake": hits / n,
           "model_alone": (model_hits / n) if model_alone is not None else None,
           "single_mesh": base_hits / n, "traffic": traffic, "rows": rows}
    best_base = max(x for x in (res["model_alone"], res["single_mesh"]) if x is not None)
    if gate:
        res["gate"] = gate
        res["pass"] = (res["layer_cake"] >= gate["layer_cake_min"] and best_base <= gate["baseline_max"]
                       and traffic["ok"])
    return res


def print_summary(res: dict) -> None:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    print(f"\nHeld-out approvals found ({res['cases']} cases{', blind' if res['blind'] else ''}):")
    print(f"  layer cake           {pct(res['layer_cake'])}")
    print(f"  model alone          {pct(res['model_alone'])}")
    print(f"  either mesh alone    {pct(res['single_mesh'])}")
    t = res["traffic"]
    print(f"Traffic: {t['requests']} requests, {t['facts_sent']} facts sent "
          f"({', '.join(t['predicates_sent'])}), question text sent {t['question_text_sent']} times, "
          f"partner premises revealed {t['partner_premises_revealed']}: {'ok' if t['ok'] else 'FAILED'}")
    for r in res["rows"]:
        mark = "" if r.get("case") is None else (" FOUND" if r.get("layer_cake") else " missed")
        print(f"  {r['question']}{mark}\n      hypotheses: {', '.join(r['hypotheses']) or 'none'}")
    if "pass" in res:
        print(f"Gate {res['gate']}: {'PASS' if res['pass'] else 'FAIL'}")
    else:
        print("Gate: not set (pass --gate FILE with the thresholds, written before the run)")


# -- offline --------------------------------------------------------------------------------------
def facts_stage(store, link: meshlink.Link, d: dict, text: str) -> dict:
    """The layer cake's facts stage for one question, as the oncology node's layers.json plans it:
    its own reasoner and the pharma partner. The text stands in for a model: the hypotheses it was
    given."""
    own, _ = local_facts(store, None, text, "oncology-knowledge")
    theirs, sent = meshlink.ask(link, d["meshes"]["pharma"], store, text, "pharma-mesh")
    facts = theirs + own
    hyps = [f for f in facts if f.status == "hypothesis"]
    words = ("Candidates from the network: " + "; ".join(f"{f.s} for {f.o}" for f in hyps)) if hyps else \
        "The network holds no candidate for this question."
    return {"text": words, "report": {"facts": [f.to_json() for f in facts], "sent": {"pharma-mesh": sent}}}


def offline(blind: bool, out: str | None) -> dict:
    root = tempfile.mkdtemp(prefix="layercake-")
    onc, ph = os.path.join(root, "oncology"), os.path.join(root, "pharma")
    port = _free_port()
    setup(onc, ph, blind, [], f"http://127.0.0.1:{port}", require_node=False)
    d = load_data(blind)
    plink, olink = meshlink.load(ph), meshlink.load(onc)
    pstore, ostore = KnowledgeStore(node_store_path(ph)), KnowledgeStore(node_store_path(onc))
    srv = meshlink.serve(plink, pstore)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        cake = [facts_stage(ostore, olink, d, q["text"]) for q in d["questions"]]
        res = summarize(d, cake, None, baselines(d, ostore, pstore), traffic_check(onc, d), None)
        res["homes"] = {"oncology": onc, "pharma": ph}
    finally:
        srv.shutdown()
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return res


def _free_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# -- run on real nodes ----------------------------------------------------------------------------
def chat(url: str, text: str, layers: bool, auth: dict, timeout: float = 900.0) -> dict:
    body = {"messages": [{"role": "user", "content": text}], "effort": "low"}
    if layers:
        body["mode"] = "layers"
    headers = {"Content-Type": "application/json", **auth}
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(), headers=headers,
                                 method="POST")
    text_out, report, done, err = "", {}, {}, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev.get("type") == "token":
                text_out += ev.get("text", "")
            elif ev.get("type") == "layers":
                report = ev["report"]
            elif ev.get("type") == "done":
                done = ev
            elif ev.get("type") == "error":
                err = ev.get("error")
    if err:
        raise RuntimeError(f"chat failed: {err}")
    return {"text": text_out, "report": report, "done": done}


def run_real(onc_home: str, pharma_home: str, url: str, blind: bool, gate: dict | None) -> dict:
    from urllib.parse import urlparse
    from ..auth import local as local_auth
    d = load_data(blind)
    auth = local_auth.headers(urlparse(url).port or 8077, onc_home)   # this launch's key, as the CLI sends it
    if not auth:
        sys.exit(f"no running dashboard found for {onc_home} (start the node first)")
    log = os.path.join(onc_home, "meshlink-traffic.jsonl")
    if os.path.exists(log):
        os.rename(log, log + ".prev")             # the check reads this run's traffic only
    cake, alone = [], []
    for q in d["questions"]:
        print(f"asking (layers): {q['text']}", flush=True)
        cake.append(chat(url, q["text"], True, auth))
        print(f"asking (model alone): {q['text']}", flush=True)
        alone.append(chat(url, q["text"], False, auth)["text"])
    ostore, pstore = KnowledgeStore(node_store_path(onc_home)), KnowledgeStore(node_store_path(pharma_home))
    res = summarize(d, cake, alone, baselines(d, ostore, pstore), traffic_check(onc_home, d), gate)
    res["answers"] = [{"question": q["text"], "layer_cake": c["text"], "model_alone": a, "report": c["report"],
                       "done": c["done"]} for q, c, a in zip(d["questions"], cake, alone)]
    with open(os.path.join(onc_home, RESULTS), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline")
    o.add_argument("--blind", action="store_true")
    o.add_argument("--out", default=None)
    for name in ("setup", "run"):
        p = sub.add_parser(name)
        p.add_argument("--onc-home", required=True)
        p.add_argument("--pharma-home", required=True)
        p.add_argument("--blind", action="store_true")
    s = sub.choices["setup"]
    s.add_argument("--pharma-url", default=f"http://127.0.0.1:{PHARMA_PORT}")
    s.add_argument("--specialist", action="append", default=[], metavar="SLUG:DOMAIN,DOMAIN",
                   help="a model layer the observer adds when the question names one of its domains")
    r = sub.choices["run"]
    r.add_argument("--chat", default="http://127.0.0.1:8077", help="the oncology node's dashboard")
    r.add_argument("--gate", default=None, help="JSON with layer_cake_min and baseline_max, set before the run")
    a = ap.parse_args(argv)
    if a.cmd == "offline":
        res = offline(a.blind, a.out)
        print_summary(res)
        return 0 if res["traffic"]["ok"] and res["layer_cake"] == 1.0 else 1
    if a.cmd == "setup":
        info = setup(a.onc_home, a.pharma_home, a.blind, a.specialist, a.pharma_url)
        print(json.dumps(info, indent=1))
        print(f"\nNext, in two terminals:\n  BRAHMA_HOME={a.pharma_home} brahma meshlink serve\n"
              f"  BRAHMA_HOME={a.onc_home} brahma service restart   (or brahma run)\n"
              f"Then: python -m brahma.demos.layercake run --onc-home {a.onc_home} --pharma-home {a.pharma_home}"
              f"{' --blind' if a.blind else ''}")
        return 0
    gate = json.load(open(a.gate, encoding="utf-8")) if a.gate else None
    res = run_real(a.onc_home, a.pharma_home, a.chat, a.blind, gate)
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
