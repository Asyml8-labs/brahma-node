# SPDX-License-Identifier: AGPL-3.0-only
"""The knowledge store as the Python side reads it (brahma/knowledge.py: `brahma knowledge`, the mesh
link, the demo). Reading facts out of chats, compact context and the store's writer run in the
node's front: native/dataplane/tests/orchestra.rs."""
from brahma import config, expertd, knowledge as kn
from brahma.reasoner import RDF_TYPE, SUBCLASS
from osmodes import has_mode


def test_terms_are_normalized_and_bounded():
    assert kn.normalize('  "The  TCP   protocol". ') == "the tcp protocol"
    assert kn.normalize("x" * (kn.MAX_TERM + 1)) is None
    assert kn.normalize("<script>") is None and kn.normalize(None) is None and kn.normalize("  .. ") is None


def test_the_store_keeps_scopes_apart_and_files_private(tmp_path):
    path = str(tmp_path / kn.DB_NAME)
    st = kn.KnowledgeStore(path)
    assert has_mode(path, 0o600)
    f = kn.Fact("tcp", RDF_TYPE, "protocol", source="document", confidence=0.7)
    assert st.add("alice", [f], "private", "granite") == 1
    assert st.add("alice", [f]) == 0                                       # the same fact again: seen twice
    row = st.query("alice", s="TCP")[0]
    assert row["seen"] == 2 and abs(row["confidence"] - 0.8) < 1e-9
    assert st.query("bob") == [] and st.query("alice", o="protocol")[0]["model"] == "granite"
    assert st.stats("alice")["facts"] == 1 and st.stats()["scopes"] == 1
    assert st.forget("alice") == 1 and st.query("alice") == []
    st.close()


def test_inference_adds_types_chains_and_symmetric_facts_and_reports_clashes():
    facts = [("socrates", RDF_TYPE, "human"), ("human", SUBCLASS, "mortal"),
             ("wheel", "part of", "car"), ("car", "part of", "fleet"), ("tcp", "related to", "ip")]
    derived, clashes, _ = kn.infer(facts)
    assert ("socrates", RDF_TYPE, "mortal") in derived and ("wheel", "part of", "fleet") in derived
    assert ("ip", "related to", "tcp") in derived and not clashes
    _, clashes, _ = kn.infer([("x", RDF_TYPE, "cat"), ("x", RDF_TYPE, "dog"), ("cat", "owl:disjointWith", "dog")])
    assert clashes                                                         # reported, never stored


def test_on_by_default_with_the_patterns_extractor_and_answers_left_alone():
    defaults = {f.name: f.default for f in config.fields(config.NodeConfig)}
    assert defaults["knowledge"] == "on" and defaults["knowledge_extractor"] == "patterns"
    assert defaults["knowledge_inject"] == "off"
    assert "knowledge" in config.PERF_ON_OFF


def test_the_front_runs_the_knowledge_layer_with_the_nodes_options(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    cfg = SimpleNamespace(knowledge="off", data_dir=str(tmp_path / "runs"), node_id=3)
    assert expertd.knowledge_args(cfg) == [                  # the store's file is named: Settings can turn it on
        "--home", str(tmp_path), "--knowledge-db", str(tmp_path / "runs" / "node_03" / kn.DB_NAME),
        "--knowledge", "off", "--knowledge-extractor", "patterns", "--knowledge-schema", str(tmp_path / "knowledge"),
        "--knowledge-inject", "off"]
    cfg = SimpleNamespace(knowledge="on", data_dir=str(tmp_path / "runs"), node_id=3, knowledge_extractor="model",
                          knowledge_schema="", knowledge_inject="on")
    assert expertd.knowledge_args(cfg) == [
        "--home", str(tmp_path), "--knowledge-db", str(tmp_path / "runs" / "node_03" / kn.DB_NAME),
        "--knowledge", "on", "--knowledge-extractor", "model", "--knowledge-schema", str(tmp_path / "knowledge"),
        "--knowledge-inject", "on"]


def test_a_mesh_schema_folder_is_read_and_a_bad_file_is_refused(tmp_path):
    import pytest
    from brahma.rules import RuleError
    folder = tmp_path / "k"
    folder.mkdir()
    (folder / "ontology.tsv").write_text("# genes and drugs\nkinase inhibitor\trdfs:subClassOf\tdrug\n")
    (folder / "x.rules").write_text("[c] candidate_for(?d, ?t) :- inhibits(?d, ?g), overexpressed_in(?g, ?t).\n")
    s = kn.Schema.load(str(folder))
    assert s.axioms == [("kinase inhibitor", "rdfs:subClassOf", "drug")] and "candidate_for" in s.rules_text
    derived, _, why = kn.infer([("l", "inhibits", "e"), ("e", "overexpressed_in", "b")], s)
    assert ("l", "candidate_for", "b") in derived and why[("l", "candidate_for", "b")][0] == "c"
    (folder / "bad.rules").write_text("p(?x, ?y) :- q(?x, ?z).\n")
    with pytest.raises(RuleError, match="bad.rules"):
        kn.Schema.load(str(folder))
    (folder / "bad.rules").unlink()
    (folder / "ontology.tsv").write_text("only two\tcolumns\n")
    with pytest.raises(ValueError, match="ontology.tsv:1"):
        kn.Schema.load(str(folder))
