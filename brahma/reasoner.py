# SPDX-License-Identifier: AGPL-3.0-only
"""OWL/RDFS materialization and Description Logic validation (Section 6).

The prototype materializes entailments before ingestion (the doc's
recommended default): the reasoner computes every implied triple, and the
result is written into the transposed indexes like any other fact.

Supported:
  RDFS   subClassOf / subPropertyOf transitivity, type inheritance (rdfs9),
         property inheritance (rdfs7), domain (rdfs2), range (rdfs3)
  OWL    TransitiveProperty, SymmetricProperty, inverseOf, equivalentClass,
         disjointWith (consistency check), and defined classes
         C ≡ A ⊓ B ⊓ ∃R.D  (TBox.define)
  OWL 2  property chains p ⊒ p1 ∘ ... ∘ pn, with inverse links (TBox.chain; rules.py)
  Rules  Datalog / SWRL-style rules (TBox.rules, rules.py): safe, monotonic, evaluated
         semi-naively together with the axioms above until nothing new follows. A fact a rule
         derived records the rule and its premises (Reasoner.why).
  DL     `prove(individual, cls)` returns a tableau-style refutation trace:
         assume ¬C(a), expand, and report the clash that closes the branch.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

RDF_TYPE = "rdf:type"
SUBCLASS = "rdfs:subClassOf"
SUBPROP = "rdfs:subPropertyOf"
DOMAIN = "rdfs:domain"
RANGE = "rdfs:range"
TRANSITIVE = "owl:TransitiveProperty"
SYMMETRIC = "owl:SymmetricProperty"
INVERSE = "owl:inverseOf"
EQUIV = "owl:equivalentClass"
DISJOINT = "owl:disjointWith"

SCHEMA_PREDICATES = {SUBCLASS, SUBPROP, DOMAIN, RANGE, INVERSE, EQUIV, DISJOINT}

Triple = tuple[str, str, str]


@dataclass
class DefinedClass:
    """name ≡ all_of[0] ⊓ ... ⊓ ∃prop.filler ... (filler is a class, or an individual for hasValue)."""
    name: str
    all_of: list[str] = field(default_factory=list)
    some: list[tuple[str, str]] = field(default_factory=list)


class TBox:
    def __init__(self) -> None:
        self.sub: dict[str, set[str]] = defaultdict(set)        # class -> direct supers
        self.subprop: dict[str, set[str]] = defaultdict(set)
        self.domain: dict[str, set[str]] = defaultdict(set)
        self.range: dict[str, set[str]] = defaultdict(set)
        self.inverse: dict[str, set[str]] = defaultdict(set)
        self.transitive: set[str] = set()
        self.symmetric: set[str] = set()
        self.disjoint: set[frozenset[str]] = set()
        self.defined: list[DefinedClass] = []
        self.rules: list = []                   # rules.Rule: Datalog / SWRL-style, and compiled chains

    def chain(self, prop: str, links: list[str]) -> None:
        """OWL 2 property chain axiom: prop ⊒ links[0] ∘ ... ∘ links[-1] (a link ^q is q's inverse)."""
        from .rules import chain_rule
        self.rules.append(chain_rule(prop, links))

    def add_rules(self, text: str) -> int:
        """Rules and chains in rules.py's syntax -> how many were added (RuleError on a bad one)."""
        from .rules import parse
        rs = parse(text)
        self.rules.extend(rs)
        return len(rs)

    @classmethod
    def from_triples(cls, triples) -> "TBox":
        t = cls()
        for s, p, o in triples:
            t.add(s, p, o)
        return t

    def add(self, s: str, p: str, o: str) -> bool:
        """Absorb a schema triple. Returns True if it was schema."""
        if p == SUBCLASS:
            self.sub[s].add(o)
        elif p == EQUIV:
            self.sub[s].add(o)
            self.sub[o].add(s)
        elif p == SUBPROP:
            self.subprop[s].add(o)
        elif p == DOMAIN:
            self.domain[s].add(o)
        elif p == RANGE:
            self.range[s].add(o)
        elif p == INVERSE:
            self.inverse[s].add(o)
            self.inverse[o].add(s)
        elif p == DISJOINT:
            self.disjoint.add(frozenset((s, o)))
        elif p == RDF_TYPE and o == TRANSITIVE:
            self.transitive.add(s)
        elif p == RDF_TYPE and o == SYMMETRIC:
            self.symmetric.add(s)
        else:
            return False
        return True

    def define(self, name: str, all_of: list[str] | None = None,
               some: list[tuple[str, str]] | None = None) -> None:
        self.defined.append(DefinedClass(name, all_of or [], some or []))
        for a in all_of or []:
            self.sub[name].add(a)      # C ≡ A ⊓ ... implies C ⊑ A

    @staticmethod
    def _closure(graph: dict[str, set[str]], start: str) -> set[str]:
        seen, todo = set(), deque([start])
        while todo:
            for nxt in graph.get(todo.popleft(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        seen.discard(start)
        return seen

    def supers(self, cls: str) -> set[str]:
        return self._closure(self.sub, cls)

    def superprops(self, prop: str) -> set[str]:
        return self._closure(self.subprop, prop)

    def path_to(self, cls: str, target: str) -> list[str] | None:
        """Shortest subClassOf chain cls -> ... -> target."""
        prev, todo = {cls: None}, deque([cls])
        while todo:
            c = todo.popleft()
            if c == target:
                chain = [c]
                while prev[chain[-1]] is not None:
                    chain.append(prev[chain[-1]])
                return chain[::-1]
            for s in self.sub.get(c, ()):
                if s not in prev:
                    prev[s] = c
                    todo.append(s)
        return None


class Reasoner:
    def __init__(self, tbox: TBox):
        self.tbox = tbox
        self.why: dict = {}                     # fact -> (rule, premises), for rule-derived facts

    @classmethod
    def from_triples(cls, triples) -> tuple["Reasoner", list[Triple]]:
        """Split schema from data. Returns (reasoner, abox triples)."""
        tbox, abox = TBox(), []
        for t in triples:
            if not tbox.add(*t):
                abox.append(t)
            elif t[1] == RDF_TYPE:
                abox.append(t)    # keep owl:TransitiveProperty typing visible
        return cls(tbox), abox

    # -- materialization ------------------------------------------------------
    def materialize(self, abox) -> tuple[set[Triple], set[Triple]]:
        """Forward-chain to a fixpoint. Returns (all facts, newly inferred)."""
        tb = self.tbox
        facts: set[Triple] = set(abox)
        # Schema closure is materialized too, so subClassOf queries need no traversal.
        for c in list(tb.sub):
            for s in tb.supers(c):
                facts.add((c, SUBCLASS, s))
        base = set(facts)
        types: dict[str, set[str]] = defaultdict(set)
        # each predicate's pairs, from the subject and from the object (the transitive rule and
        # defined classes look pairs up by one end; a scan of every pair made them quadratic)
        out_of: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        into: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

        def pair(s: str, p: str, o: str) -> None:
            out_of[p][s].add(o)
            into[p][o].add(s)
        for s, p, o in facts:
            if p == RDF_TYPE:
                types[s].add(o)
            else:
                pair(s, p, o)

        delta = deque(facts)
        unruled: set[Triple] = set(facts)       # facts the rules have not seen yet
        while delta:
            s, p, o = delta.popleft()
            new: list[Triple] = []
            if p == RDF_TYPE:
                new += [(s, RDF_TYPE, sup) for sup in tb.supers(o)]
            elif p not in SCHEMA_PREDICATES:
                new += [(s, sp, o) for sp in tb.superprops(p)]
                new += [(s, RDF_TYPE, d) for d in tb.domain.get(p, ())]
                new += [(o, RDF_TYPE, r) for r in tb.range.get(p, ())]
                new += [(o, inv, s) for inv in tb.inverse.get(p, ())]
                if p in tb.symmetric:
                    new.append((o, p, s))
                if p in tb.transitive:
                    new += [(s, p, o2) for o2 in list(out_of[p].get(o, ()))]
                    new += [(s0, p, o) for s0 in list(into[p].get(s, ()))]
            for t in new:
                if t not in facts:
                    facts.add(t)
                    delta.append(t)
                    unruled.add(t)
                    if t[1] == RDF_TYPE:
                        types[t[0]].add(t[2])
                    else:
                        pair(*t)
            if not delta:
                # Defined classes need the whole picture; re-run until stable.
                for t in self._classify(types, out_of):
                    if t not in facts:
                        facts.add(t)
                        delta.append(t)
                        unruled.add(t)
                        types[t[0]].add(t[2])
            if not delta and tb.rules and unruled:
                # Rules and chains next, on what is new since they last ran; what they derive goes
                # back through the axioms above, and round again, until nothing new follows.
                from .rules import evaluate
                derived, why = evaluate(tb.rules, facts, unruled)
                unruled = set()
                self.why.update(why)
                for t in derived:
                    delta.append(t)
                    if t[1] == RDF_TYPE:
                        types[t[0]].add(t[2])
                    else:
                        pair(*t)
        return facts, facts - base

    def _classify(self, types, out_of) -> list[Triple]:
        out = []
        for d in self.tbox.defined:
            for ind, ts in list(types.items()):
                if d.name in ts or not all(a in ts for a in d.all_of):
                    continue
                if all(any(f in types.get(o, ()) or o == f for o in out_of[r].get(ind, ()))
                       for r, f in d.some):
                    out.append((ind, RDF_TYPE, d.name))
        return out

    # -- validation -----------------------------------------------------------
    def clashes(self, facts) -> list[dict]:
        """Individuals that belong to two disjoint classes (unsatisfiable ABox)."""
        types: dict[str, set[str]] = defaultdict(set)
        for s, p, o in facts:
            if p == RDF_TYPE:
                types[s].add(o)
        out = []
        for ind, ts in types.items():
            for pair in self.tbox.disjoint:
                a, b = tuple(pair)
                if a in ts and b in ts:
                    out.append({"individual": ind, "classes": sorted(pair)})
        return out

    def prove(self, abox, individual: str, cls: str) -> dict:
        """Tableau-style refutation: assume ¬cls(individual) and look for a clash.

        Pass the *asserted* ABox, so the trace shows the derivation rather
        than a previously materialized shortcut.
        """
        steps = [f"Assume negation: ¬{cls}({individual})"]
        asserted = sorted((o for s, p, o in abox if s == individual and p == RDF_TYPE),
                          key=lambda c: c == cls)    # prefer an informative chain
        for a in asserted:
            chain = self.tbox.path_to(a, cls)
            if chain:
                steps.append(f"ABox fact: {a}({individual})")
                for x, y in zip(chain, chain[1:]):
                    steps.append(f"TBox rule: {x} ⊑ {y}")
                steps.append(f"Expand: {' → '.join(chain)}")
                steps.append(f"Clash: {cls}({individual}) ∧ ¬{cls}({individual})")
                return {"proven": True, "steps": steps,
                        "result": f"{individual} rdf:type {cls} is entailed; materialize it."}
        for d in self.tbox.defined:
            if d.name == cls:
                steps.append(f"Unfold definition: {cls} ≡ " + " ⊓ ".join(
                    d.all_of + [f"∃{r}.{f}" for r, f in d.some]))
        steps.append("No clash: branch stays open")
        return {"proven": False, "steps": steps,
                "result": f"{individual} rdf:type {cls} is not entailed (open world: unknown, not false)."}


def socrates_ontology() -> list[Triple]:
    """The running example from Sections 3.4 and 6.1."""
    return [
        (":Human", SUBCLASS, ":Mammal"),
        (":Mammal", SUBCLASS, ":Animal"),
        (":Animal", SUBCLASS, ":LivingThing"),
        (":AcyclicGraph", DISJOINT, ":CyclicGraph"),
        (":knowsLanguage", DOMAIN, ":Human"),
        (":ancestorOf", RDF_TYPE, TRANSITIVE),
        (":parentOf", SUBPROP, ":ancestorOf"),
        (":marriedTo", RDF_TYPE, SYMMETRIC),
        (":Socrates", RDF_TYPE, ":Human"),
        (":Socrates", ":knowsLanguage", ":Python"),
        (":Python", RDF_TYPE, ":ProgrammingLanguage"),
        (":Sophroniscus", ":parentOf", ":Socrates"),
        (":Socrates", ":parentOf", ":Lamprocles"),
        (":Socrates", ":marriedTo", ":Xanthippe"),
    ]
