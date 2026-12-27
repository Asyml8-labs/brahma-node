# SPDX-License-Identifier: AGPL-3.0-only
"""The mesh link (brahma/meshlink.py) and the two-mesh demo (brahma/demos/layercake.py), with a real
derive server on loopback. The layer cake itself runs in the node's front (chat/layers.rs): its
tests are native/dataplane/tests/orchestra.rs."""
import json
import threading
import time

import pytest

from brahma import identity, meshlink
from brahma.demos import layercake as demo
from brahma.knowledge import DB_NAME, Fact, KnowledgeStore, Schema
from brahma import pages

DATA = demo.load_data()
ONC, PHARMA = DATA["meshes"]["oncology"], DATA["meshes"]["pharma"]


def test_mentions_matches_whole_terms_only():
    assert meshlink.mentions("Is KIT mutated?", "kit") and not meshlink.mentions("starter kits", "kit")
    assert meshlink.mentions("HER2-positive gastric cancer?", "her2-positive gastric cancer")
    assert not meshlink.mentions("non-her2-positive gastric cancer", "her2-positive gastric cancer")


def test_the_dashboard_offers_layers_only_where_they_change_the_answer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from brahma import dashboard
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    node = lambda k: SimpleNamespace(cfg=SimpleNamespace(knowledge=k), dir=str(tmp_path))  # noqa: E731
    assert not dashboard._layers_useful(node("off"))          # the primary model alone: a plain chat
    assert not dashboard._layers_useful(node("on"))            # no facts yet
    st = KnowledgeStore(str(tmp_path / DB_NAME))
    st.add("owner", [Fact("lisbon", "rdf:type", "city")])
    assert not dashboard._layers_useful(node("on"))            # facts from chats: layer mode doesn't read them
    st.add("", [Fact("kit", "mutated_in", "gist", "curated")])
    st.close()
    assert dashboard._layers_useful(node("on"))                # the reasoner adds imported facts
    assert not dashboard._layers_useful(node("off"))
    (tmp_path / dashboard.LAYERS_FILE).write_text('{"layers": [{"name": "a", "kind": "model"}, '
                                                  '{"name": "b", "kind": "model"}]}')
    assert dashboard._layers_useful(node("off"))
    for broken in ("{not json", "[]", '{"layers": [{"kind": "model"}, {"kind": "model"}]}'):
        (tmp_path / dashboard.LAYERS_FILE).write_text(broken)
        assert not dashboard._layers_useful(node("on")), broken


# -- the reasoner layer ---------------------------------------------------------------------------
def store_with(tmp_path, name, rows):
    st = KnowledgeStore(str(tmp_path / f"{name}.db"))
    st.add("", demo.facts_of(rows))
    return st


def test_local_facts_derive_with_lineage_and_mark_known_conclusions(tmp_path):
    rows = DATA["pharma"] + DATA["oncology"]            # one node holding both: what the meshes keep apart
    st = store_with(tmp_path, "both", rows)
    rules = Schema([], DATA["pharma_rules"])
    facts, ents = demo.local_facts(st, rules, "Which existing drugs could treat gastrointestinal stromal tumor?", "k")
    assert ents == ["gastrointestinal stromal tumor"]
    hyp = [f for f in facts if f.p == "candidate_for"]
    assert [(f.s, f.status) for f in hyp] == [("imatinib", "hypothesis")]
    assert {tuple(p["triple"]) for p in hyp[0].premises} == {("imatinib", "inhibits", "kit"),
                                                             ("kit", "mutated_in", "gastrointestinal stromal tumor")}
    known, _ = demo.local_facts(st, rules, "What is used for chronic myeloid leukemia?", "k")
    assert [(f.s, f.status) for f in known if f.p == "candidate_for"] == [("imatinib", "known")]


# -- the mesh link --------------------------------------------------------------------------------
@pytest.fixture()
def meshes(tmp_path):
    """Both demo meshes set up as the demo does, the pharma mesh's derive served on a free port."""
    port = demo._free_port()
    onc, ph = str(tmp_path / "onc"), str(tmp_path / "pharma")
    demo.setup(onc, ph, False, [], f"http://127.0.0.1:{port}", require_node=False)
    plink, olink = meshlink.load(ph), meshlink.load(onc)
    pstore, ostore = KnowledgeStore(demo.node_store_path(ph)), KnowledgeStore(demo.node_store_path(onc))
    srv = meshlink.serve(plink, pstore)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {"onc": olink, "pharma": plink, "ostore": ostore, "pstore": pstore, "onc_home": onc}
    srv.shutdown()


def test_the_partner_derives_and_returns_conclusions_not_its_facts(meshes):
    facts, sent = meshlink.ask(meshes["onc"], PHARMA, meshes["ostore"],
                               "Which existing drugs could treat gastrointestinal stromal tumor?")
    assert sent["terms"] == ["gastrointestinal stromal tumor"] and sent["question_text_sent"] is False
    [f] = facts
    assert (f.s, f.p, f.o, f.status, f.mesh) == ("imatinib", "candidate_for", "gastrointestinal stromal tumor",
                                                 "hypothesis", PHARMA)
    theirs = [p for p in f.premises if p["mesh"] == PHARMA]
    ours = [p for p in f.premises if p["mesh"] == ONC]
    assert theirs[0]["triple"] is None and len(theirs[0]["id"]) == 16            # reshare: none
    assert ours[0]["triple"] == ["kit", "mutated_in", "gastrointestinal stromal tumor"]
    assert f.confidence == pytest.approx(0.729)                                 # 0.9 x 0.9 x trust 0.9
    assert f.terms["reshare"] == "none" and f.terms["derive"] == "notify"        # the stricter of each
    assert f.terms["purpose"] == ["DUO:0000007"] and f.terms["retention_days"] == 180


def test_the_traffic_log_holds_no_question_text_and_no_partner_premise(meshes):
    for q in DATA["questions"]:
        meshlink.ask(meshes["onc"], PHARMA, meshes["ostore"], q["text"])
    t = demo.traffic_check(meshes["onc_home"], DATA)
    assert t["ok"] and t["requests"] == len(DATA["questions"]) and t["question_text_sent"] == 0
    assert set(t["predicates_sent"]) <= {"mutated_in", "overexpressed_in", "rearranged_in", "subtype_of"}


def test_only_facts_our_export_allows_are_sent(meshes):
    meshes["ostore"].add("", [Fact("gastrointestinal stromal tumor", "treated_at", "clinic 4", source="curated",
                                   confidence=0.9),
                              Fact("kit", "mutated_in", "gastrointestinal stromal tumor", source="reply",
                                   confidence=0.95)])
    body = meshlink.request_for(meshes["onc"], PHARMA, meshes["ostore"], "gastrointestinal stromal tumor?")
    assert [(f["p"], f["source"]) for f in body["facts"]] == [("mutated_in", "curated")]
    assert "gastrointestinal stromal tumor?" not in json.dumps(body)


def test_a_partner_refuses_strangers_bad_signatures_replays_and_stale_requests(meshes):
    olink, plink, store = meshes["onc"], meshes["pharma"], meshes["pstore"]
    body = meshlink.request_for(olink, PHARMA, meshes["ostore"], "gastrointestinal stromal tumor")
    nonces = meshlink.Nonces()
    env = meshlink.sign(olink, body)
    assert meshlink.derive(plink, store, None, env, nonces)["facts"]
    with pytest.raises(meshlink.LinkError, match="replayed"):
        meshlink.derive(plink, store, None, env, nonces)
    stale = meshlink.sign(olink, {**body, "nonce": "n2", "ts": time.time() - 3600})
    with pytest.raises(meshlink.LinkError, match="stale"):
        meshlink.derive(plink, store, None, stale, nonces)
    forged = {**meshlink.sign(olink, {**body, "nonce": "n3"}), "body": {**body, "nonce": "n3", "terms": ["x"]}}
    with pytest.raises(meshlink.LinkError, match="signature"):
        meshlink.derive(plink, store, None, forged, nonces)
    stranger = identity.Identity(identity.ed25519.Ed25519PrivateKey.generate())
    other = meshlink.Link(home=olink.home, mesh=ONC, policy=olink.policy, salt="", identity=stranger)
    with pytest.raises(meshlink.LinkError, match="signature"):
        meshlink.derive(plink, store, None, meshlink.sign(other, {**body, "nonce": "n4"}), nonces)
    with pytest.raises(meshlink.LinkError, match="not a partner"):
        meshlink.derive(plink, store, None, meshlink.sign(olink, {**body, "from": "ed25519:nobody", "nonce": "n5"}),
                        nonces)


def test_the_provider_ignores_sent_facts_its_import_does_not_take(meshes):
    olink, plink = meshes["onc"], meshes["pharma"]
    body = {"bmp": "0.1", "type": "DeriveRequest", "from": ONC, "to": PHARMA, "ts": time.time(), "nonce": "x1",
            "terms": ["glioma"], "facts": [
                {"s": "kit", "p": "drives", "o": "glioma", "confidence": 0.9, "source": "curated"},     # predicate
                {"s": "kit", "p": "mutated_in", "o": "glioma", "confidence": 0.5, "source": "curated"},  # confidence
                {"s": "braf", "p": "mutated_in", "o": "glioma", "confidence": 0.9, "source": "reply"}]}  # source
    out = meshlink.derive(plink, meshes["pstore"], None, meshlink.sign(olink, body), meshlink.Nonces())
    assert out["facts"] == []                       # each is outside the terms the agreement lets in
    ok = {**body, "nonce": "x2", "facts": [{"s": "kit", "p": "mutated_in", "o": "glioma", "confidence": 0.9,
                                            "source": "curated"}]}
    out = meshlink.derive(plink, meshes["pstore"], None, meshlink.sign(olink, ok), meshlink.Nonces())
    assert [(f["s"], f["o"]) for f in out["facts"]] == [("imatinib", "glioma")]   # the same fact inside them


def test_a_policy_that_forbids_derivation_yields_nothing(meshes, tmp_path):
    plink = meshes["pharma"]
    pol = json.loads(json.dumps(plink.policy))
    pol["exports"][0]["derive"] = "forbidden"
    strict = meshlink.Link(**{**plink.__dict__, "policy": pol})
    body = meshlink.request_for(meshes["onc"], PHARMA, meshes["ostore"], "gastrointestinal stromal tumor")
    out = meshlink.derive(strict, meshes["pstore"], None, meshlink.sign(meshes["onc"], body), meshlink.Nonces())
    assert out["facts"] == []


def test_a_reply_signed_by_someone_else_is_rejected(meshes, monkeypatch):
    olink = meshes["onc"]
    fake = identity.Identity(identity.ed25519.Ed25519PrivateKey.generate())
    monkeypatch.setattr(meshlink, "_post", lambda url, env, t: {"body": {"type": "DeriveResponse"}, "key": fake.key,
                                                                 "sig": fake.sign(b"x")})
    with pytest.raises(meshlink.LinkError, match="signature"):
        meshlink.ask(olink, PHARMA, meshes["ostore"], "gastrointestinal stromal tumor")


# -- the demo -------------------------------------------------------------------------------------
@pytest.mark.parametrize("blind", [False, True])
def test_the_offline_demo_finds_every_held_out_case_and_no_single_mesh_does(blind):
    # the cake's facts stage: the oncology reasoner and the pharma partner, no model
    res = demo.offline(blind, None)
    assert res["layer_cake"] == 1.0 and res["single_mesh"] == 0.0 and res["traffic"]["ok"]
    glioma = [r for r in res["rows"] if "glioma" in r["question"] or (blind and r["case"] is None)]
    assert glioma and all(not r["hypotheses"] for r in glioma)


def test_blind_mode_leaves_no_real_name_in_the_data():
    d = demo.load_data(blind=True)
    names = {f["s"] for f in DATA["pharma"]} | {f["o"] for f in DATA["oncology"]}
    blob = json.dumps({k: d[k] for k in ("oncology", "pharma", "held_out", "questions")}).lower()
    assert not [n for n in names if f'"{n}"' in blob or n in json.dumps([q["text"].lower() for q in d["questions"]])]


def test_every_demo_fact_and_case_names_its_source():
    for side in ("oncology", "pharma"):
        assert all(f["ref"].startswith("https://") for f in DATA[side])
    assert all(h["ref"].startswith("https://") for h in DATA["held_out"])


def test_the_gate_needs_thresholds_and_a_clean_traffic_log():
    cake = [{"text": "imatinib", "report": {"facts": [{"s": "imatinib", "o": "gastrointestinal stromal tumor",
                                                         "status": "hypothesis"}]}}]
    d = {**DATA, "questions": [DATA["questions"][0]], "held_out": DATA["held_out"]}
    base = [{"oncology": [], "pharma": []}]
    res = demo.summarize({**d, "held_out": [DATA["held_out"][0]]}, cake, ["no idea"], base, {"ok": True}, None)
    assert "pass" not in res and res["layer_cake"] == 1.0 and res["model_alone"] == 0.0
    gate = {"layer_cake_min": 0.8, "baseline_max": 0.2}
    assert demo.summarize({**d, "held_out": [DATA["held_out"][0]]}, cake, ["no idea"], base, {"ok": True}, gate)["pass"]
    assert not demo.summarize({**d, "held_out": [DATA["held_out"][0]]}, cake, ["no idea"], base, {"ok": False},
                              gate)["pass"]


def test_a_system_message_in_the_chat_is_kept_after_the_modes_instruction():
    from brahma import dashboard
    out = dashboard._with_system([{"role": "system", "content": "be brief"}, {"role": "user", "content": "q"}], "MODE")
    assert out[0]["content"] == "MODE\n\nbe brief" and len(out) == 2


def test_knowledge_import_reads_tsv_and_json(tmp_path):
    from brahma import cli
    st = KnowledgeStore(str(tmp_path / "k.db"))
    tsv = tmp_path / "f.tsv"
    tsv.write_text("# comment\nImatinib\tinhibits\tKIT\n")
    js = tmp_path / "f.json"
    js.write_text(json.dumps({"facts": [{"s": "KIT", "p": "mutated_in", "o": "GIST"}]}))
    assert cli.import_facts(str(tsv), st, "curated", 0.9) == 1 and cli.import_facts(str(js), st, "curated", 0.9) == 1
    rows = st.query("")
    assert {(r["s"], r["p"], r["o"], r["source"]) for r in rows} == {("imatinib", "inhibits", "kit", "curated"),
                                                                     ("kit", "mutated_in", "gist", "curated")}


def test_the_chat_page_offers_layer_mode_and_renders_the_report():
    assert 'id="layers"' in pages.render("/chat") and "req.mode='layers'" in pages.render("/chat")
    assert "function layersHTML(" in pages.render("/chat") and "ev.type==='layers'" in pages.render("/chat")


# -- layer and multiplexed chats: the front runs them (chat/layers.rs, chat/mux.rs and their tests) --
def test_the_chat_page_has_the_experimental_switch_the_model_and_the_wipe():
    import types
    from brahma import models_api
    page = pages.render("/chat")
    for s in ('role="switch"', "data-xtoggle", "data-xmodel", "req.model=M.x", "&&(!cont||xv))req.model=M.x",
              "budget=null,muxed=false;", "turn.content=out;cSave()}", "turn.content=out;cSave();thinking",
              "ev.type==='revise'", "await wipe(txt,out,ev.text)", "function muxHTML("):
        assert s in page, s
    node = types.SimpleNamespace(spec=types.SimpleNamespace(source_dir=None, name="x"), members={})
    assert models_api.listing(node)["experimental"] == []       # one model: nothing to multiplex, no switch
    assert "function mExp(L){if(!(L.experimental||[]).length)return ''" in page
    models = types.SimpleNamespace(describe=lambda: [
        {"slug": "big", "layers": 48, "experts": 128, "expert_mb": 9.0},
        {"slug": "tiny", "layers": 24, "experts": 32, "expert_mb": 1.5}])
    assert models_api.mux_tiers(models) == ["tiny", "big"]
    ex = models_api.experimental(types.SimpleNamespace(models=models))[0]
    assert ex["id"] == models_api.MUX_MODEL and "tiny → big" in ex["note"]
