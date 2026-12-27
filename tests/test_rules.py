# SPDX-License-Identifier: AGPL-3.0-only
"""Datalog / SWRL-style rules and OWL 2 property chains (brahma/rules.py, reasoner.py)."""
import pytest

from brahma import rules as R
from brahma.reasoner import RDF_TYPE, SUBCLASS, TRANSITIVE, Reasoner, TBox


def _run(rule_text, facts, tbox_triples=()):
    tb = TBox.from_triples(tbox_triples)
    tb.add_rules(rule_text)
    r = Reasoner(tb)
    full, new = r.materialize(facts)
    return full, new, r


def test_the_cancer_and_pharma_example_derives_a_candidate_with_its_premises():
    full, new, r = _run("[candidate] candidate_for(?d, ?t) :- inhibits(?d, ?g), overexpressed_in(?g, ?t).",
                        [("lapatinib", "inhibits", "erbb2"), ("erbb2", "overexpressed_in", "her2+ breast cancer"),
                         ("aspirin", "inhibits", "cox1")])
    assert ("lapatinib", "candidate_for", "her2+ breast cancer") in new
    assert not any(t[0] == "aspirin" and t[1] == "candidate_for" for t in full)
    rule, premises = r.why[("lapatinib", "candidate_for", "her2+ breast cancer")]
    assert rule == "candidate" and premises == [("lapatinib", "inhibits", "erbb2"),
                                                ("erbb2", "overexpressed_in", "her2+ breast cancer")]


def test_property_chains_with_inverse_links():
    tb = TBox()
    tb.chain("uncle_of", ["brother_of", "parent_of"])
    tb.chain("sibling_of", ["^parent_of", "parent_of"])          # x's parent is y's parent
    full, _ = Reasoner(tb).materialize([("bob", "brother_of", "ann"), ("ann", "parent_of", "cy"),
                                        ("ann", "parent_of", "di")])
    assert ("bob", "uncle_of", "cy") in full and ("bob", "uncle_of", "di") in full
    assert ("cy", "sibling_of", "di") in full and ("di", "sibling_of", "cy") in full
    assert R.parse_chain("chain treats := candidate_for o subtype_of").head[0].p == "treats"


def test_rules_and_axioms_feed_each_other_to_a_fixpoint():
    # a rule's conclusion gets a type, the type climbs subClassOf, and a second rule reads that type
    text = '''rdf:type(?x, inhibitor) :- inhibits(?x, ?g).
              flagged(?x, "review") :- rdf:type(?x, agent).'''
    full, _, _ = _run(text, [("d1", "inhibits", "g1")], [("inhibitor", SUBCLASS, "agent")])
    assert ("d1", RDF_TYPE, "agent") in full and ("d1", "flagged", "review") in full


def test_recursive_rules_terminate_and_tests_filter():
    text = '''reach(?a, ?b) :- link(?a, ?b).
              reach(?a, ?c) :- reach(?a, ?b), link(?b, ?c), ?a != ?c.'''
    links = [(f"n{i}", "link", f"n{(i + 1) % 30}") for i in range(30)]          # a 30-node cycle
    full, _, _ = _run(text, links)
    reach = {(s, o) for s, p, o in full if p == "reach"}
    assert len(reach) == 30 * 29 and ("n0", "n0") not in reach


def test_swrl_arrow_multi_head_quoted_terms_and_variable_predicates():
    rs = R.parse('''# comments are skipped
        inhibits(?d, ?g), "expressed in"(?g, ?t) -> candidate_for(?d, ?t), studied_in(?g, ?t).
        same_value(?x, ?y) :- ?p(?x, ?v), ?p(?y, ?v), ?x != ?y.''')
    assert len(rs) == 2 and len(rs[0].head) == 2 and rs[0].body[1].p == "expressed in"
    tb = TBox()
    tb.rules.extend(rs)
    full, _ = Reasoner(tb).materialize([("d", "inhibits", "g"), ("g", "expressed in", "t"),
                                        ("a", "color", "red"), ("b", "color", "red")])
    assert {("d", "candidate_for", "t"), ("g", "studied_in", "t"), ("a", "same_value", "b")} <= full


def test_unsafe_and_malformed_rules_are_refused():
    for bad in ["p(?x, ?y) :- q(?x, ?z).",               # ?y never bound
                "p(?x, ?x) :- .",                        # empty body
                "p(?x) :- q(?x, ?y).",                   # one argument
                "p(?x, ?y), q(?y, ?x)",                  # no arrow
                "p(?x, ?y) :- q(?x, ?y), ?z != ?x."]:    # test on an unbound variable
        with pytest.raises(R.RuleError):
            R.parse(bad if bad.endswith(".") else bad + ".")
    with pytest.raises(R.RuleError):
        R.parse("p(?x, ?y) :- q(?x, ?y)")                # no closing period


def test_rules_mix_with_owl_transitivity():
    full, _, _ = _run("contains(?b, ?a) :- part_of(?a, ?b).",
                      [("wheel", "part_of", "car"), ("car", "part_of", "fleet")],
                      [("part_of", RDF_TYPE, TRANSITIVE)])
    assert ("fleet", "contains", "wheel") in full               # from the transitive closure


def test_transitive_closure_of_a_random_graph_is_the_reachability_relation():
    """part_of over a random graph with cycles closes to exactly the pairs joined by a path (the
    reasoner looks pairs up by subject and object; a whole-relation scan made this quadratic)."""
    import random
    rng = random.Random(3)
    nodes = [f"n{i}" for i in range(60)]
    edges = {(rng.choice(nodes), rng.choice(nodes)) for _ in range(90)}
    r, abox = Reasoner.from_triples([("part_of", RDF_TYPE, TRANSITIVE)] + [(a, "part_of", b) for a, b in edges])
    facts, _ = r.materialize(abox)
    reach = set(edges)
    while True:
        more = {(a, d) for a, b in reach for c, d in reach if b == c} - reach
        if not more:
            break
        reach |= more
    assert {(s, o) for s, p, o in facts if p == "part_of"} == reach
