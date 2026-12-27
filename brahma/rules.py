# SPDX-License-Identifier: AGPL-3.0-only
"""Datalog / SWRL-style rules over (subject, predicate, object) facts, with OWL 2 property chains.

A rule derives head facts wherever its body matches:

    candidate_for(?d, ?t) :- inhibits(?d, ?g), overexpressed_in(?g, ?t).
    rdf:type(?x, "inhibitor") :- inhibits(?x, ?g).
    "part of"(?a, ?c) :- "part of"(?a, ?b), "part of"(?b, ?c), ?a != ?c.

Syntax: `head :- body.` (`←` and `->` also work: `body -> head.` is SWRL's direction). Atoms are
`predicate(subject, object)`. `?name` is a variable; anything else is a constant, quoted with "..."
when it has spaces, commas or parentheses. `?x != ?y` and `?x == ?y` are built-in tests.
A head may list several atoms (`a(?x, ?y), b(?y, ?x) :- ...`). Lines starting with # are
comments, and a name for the rule can go in front: `[candidate] head :- body.`

Property chains (OWL 2 owl:propertyChainAxiom): `chain p := p1 o p2 o ... o pn` means
p ⊒ p1 ∘ ... ∘ pn. `^p` in a chain is the inverse of p (OWL 2 ObjectInverseOf). A chain is
compiled to the rule p(?x0, ?xn) :- p1(?x0, ?x1), ..., pn(?xn-1, ?xn).

Guarantees:
* Safe (range-restricted): every head variable must appear in the body, so rules never invent
  constants and evaluation always terminates (the facts are a finite set of known terms).
* Monotonic: no negation, so adding facts never retracts a conclusion.
* Semi-naive: each round joins only the facts new in the last round against everything known.
* Provenance: every derived fact records the rule and the exact premises that produced it
  first.
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

Triple = tuple[str, str, str]
MAX_RULES = 2000
MAX_BODY = 12


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Atom:
    p: str
    s: str
    o: str

    def vars(self) -> set[str]:
        return {t for t in (self.p, self.s, self.o) if is_var(t)}


@dataclass
class Rule:
    head: list[Atom]
    body: list[Atom]
    tests: list[tuple[str, str, str]] = field(default_factory=list)   # (left, op, right), op in != ==
    name: str = ""

    def __post_init__(self):
        if not self.body:
            raise RuleError(f"rule {self.name or self.text()}: an empty body would assert its head unconditionally")
        if len(self.body) > MAX_BODY:
            raise RuleError(f"rule {self.name or self.text()}: more than {MAX_BODY} body atoms")
        bound = set().union(*(a.vars() for a in self.body))
        free = set().union(*(a.vars() for a in self.head)) - bound
        free |= {t for left, _, right in self.tests for t in (left, right) if is_var(t)} - bound
        if free:
            raise RuleError(f"rule {self.name or self.text()}: {', '.join(sorted(free))} not bound in the body "
                            "(every head variable must appear in the body)")

    def text(self) -> str:
        f = lambda a: f"{_q(a.p)}({_q(a.s)}, {_q(a.o)})"
        tests = [f"{a} {op} {b}" for a, op, b in self.tests]
        return ", ".join(map(f, self.head)) + " :- " + ", ".join([*map(f, self.body), *tests]) + "."


def is_var(t: str) -> bool:
    return t.startswith("?") and len(t) > 1


def _q(t: str) -> str:
    return t if is_var(t) or re.fullmatch(r"[\w:.\-^]+", t) else '"' + t.replace('"', '\\"') + '"'


# -- parsing ----------------------------------------------------------------------------------
_TOKEN = re.compile(r'\s*(?:"((?:[^"\\]|\\.)*)"|(:-|<-|←|->|→|!=|==|\(|\)|,|\.(?=\s|$)|\[|\])|([^\s(),"\[\]]+?)(?=[\s(),\[\]]|\.(?:\s|$)|$))')


def _tokens(text: str) -> list[tuple[str, str]]:
    out, i = [], 0
    while i < len(text):
        m = _TOKEN.match(text, i)
        if not m or m.end() == i:
            if text[i:].strip() == "":
                break
            raise RuleError(f"cannot read the rule at: {text[i:i + 30]!r}")
        if m.group(1) is not None:
            out.append(("term", m.group(1).replace('\\"', '"')))
        elif m.group(2) is not None:
            out.append(("op", m.group(2)))
        elif m.group(3) is not None:
            out.append(("term", m.group(3)))
        i = m.end()
    return out


def _atoms(tok: list, i: int, stop: set[str]) -> tuple[list[Atom], list[tuple], int]:
    atoms, tests = [], []
    while i < len(tok) and not (tok[i][0] == "op" and tok[i][1] in stop):
        if tok[i][0] != "term":
            raise RuleError(f"expected an atom, found {tok[i][1]!r}")
        if i + 1 < len(tok) and tok[i + 1] == ("op", "("):
            if not (i + 5 < len(tok) and tok[i + 2][0] == "term" and tok[i + 3] == ("op", ",")
                    and tok[i + 4][0] == "term" and tok[i + 5] == ("op", ")")):
                raise RuleError(f"atom {tok[i][1]}(...) must have exactly two arguments")
            atoms.append(Atom(tok[i][1], tok[i + 2][1], tok[i + 4][1]))
            i += 6
        elif i + 2 < len(tok) and tok[i + 1][0] == "op" and tok[i + 1][1] in ("!=", "==") and tok[i + 2][0] == "term":
            tests.append((tok[i][1], tok[i + 1][1], tok[i + 2][1]))
            i += 3
        else:
            raise RuleError(f"expected predicate(subject, object) or a test, found {tok[i][1]!r}")
        if i < len(tok) and tok[i] == ("op", ","):
            i += 1
    return atoms, tests, i


def parse_rule(text: str, name: str = "") -> Rule:
    tok = _tokens(text.strip())
    if tok and tok[0] == ("op", "["):
        if len(tok) < 3 or tok[2] != ("op", "]"):
            raise RuleError("a rule name is written [name] in front of the rule")
        name, tok = tok[1][1], tok[3:]
    if tok and tok[-1] == ("op", "."):
        tok = tok[:-1]
    arrows = [k for k, t in enumerate(tok) if t[0] == "op" and t[1] in (":-", "<-", "←", "->", "→")]
    if len(arrows) != 1:
        raise RuleError("a rule has exactly one ':-' (head :- body) or '->' (body -> head)")
    k = arrows[0]
    left, ltests, _ = _atoms(tok[:k], 0, set())
    right, rtests, _ = _atoms(tok[k + 1:], 0, set())
    if tok[k][1] in ("->", "→"):
        left, right, ltests, rtests = right, left, rtests, ltests
    if ltests:
        raise RuleError("tests (!=, ==) go in the body, not the head")
    if not left:
        raise RuleError("a rule needs at least one head atom")
    return Rule(left, right, rtests, name)


def parse_chain(text: str) -> Rule:
    """`chain p := p1 o p2 o ... o pn` (or `p := ...`) -> the rule it stands for."""
    body = text.strip()
    if body.startswith("chain "):
        body = body[6:]
    head, sep, rest = body.partition(":=")
    if not sep:
        raise RuleError("a property chain is written: chain p := p1 o p2 o ... o pn")
    p = _strip_quotes(head.strip())
    links = [_strip_quotes(x.strip()) for x in re.split(r"\s+o\s+|∘", rest.strip()) if x.strip()]
    if len(links) < 2:
        raise RuleError("a property chain needs at least two properties")
    return chain_rule(p, links)


def _strip_quotes(t: str) -> str:
    return t[1:-1] if len(t) >= 2 and t[0] == t[-1] == '"' else t


def chain_rule(p: str, links: list[str]) -> Rule:
    """p ⊒ links[0] ∘ ... ∘ links[-1]; a link written ^q is q's inverse."""
    body = []
    for i, q in enumerate(links):
        a, b = f"?x{i}", f"?x{i + 1}"
        body.append(Atom(q[1:], b, a) if q.startswith("^") else Atom(q, a, b))
    return Rule([Atom(p, "?x0", f"?x{len(links)}")], body, name=f"chain {p} := {' o '.join(links)}")


def parse(text: str) -> list[Rule]:
    """Every rule and chain in a rules file (one per line; a rule may continue on following lines
    until its closing period)."""
    rules, buf = [], ""
    for line in text.splitlines():
        line = line.split("#", 1)[0].rstrip() if not line.lstrip().startswith('"') else line.rstrip()
        if not line.strip():
            continue
        if not buf and (line.lstrip().startswith("chain ") or (":=" in line and ":-" not in line)):
            rules.append(parse_chain(line))
            continue
        buf = f"{buf} {line.strip()}".strip()
        if buf.endswith("."):
            rules.append(parse_rule(buf))
            buf = ""
        if len(rules) > MAX_RULES:
            raise RuleError(f"more than {MAX_RULES} rules")
    if buf:
        raise RuleError(f"unfinished rule (no closing period): {buf[:60]!r}")
    return rules


# -- evaluation -------------------------------------------------------------------------------
class _Index:
    def __init__(self):
        self.by_p: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.by_ps: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.by_po: dict[tuple[str, str], set[str]] = defaultdict(set)

    def add(self, t: Triple) -> None:
        s, p, o = t
        self.by_p[p].add((s, o))
        self.by_ps[(p, s)].add(o)
        self.by_po[(p, o)].add(s)

    def match(self, a: Atom, env: dict) -> list[dict]:
        p = env.get(a.p, a.p) if is_var(a.p) else a.p
        s = env.get(a.s, a.s) if is_var(a.s) else a.s
        o = env.get(a.o, a.o) if is_var(a.o) else a.o
        out = []
        if is_var(p):                                    # a variable predicate: scan every predicate
            for pp, pairs in self.by_p.items():
                out += [e for e in (_bind(env, (a.p, a.s, a.o), (pp, ss, oo)) for ss, oo in pairs) if e is not None]
            return out
        if not is_var(s) and not is_var(o):
            return [env] if o in self.by_ps.get((p, s), ()) else []
        if not is_var(s):
            return [{**env, o: v} for v in self.by_ps.get((p, s), ())]
        if not is_var(o):
            return [{**env, s: v} for v in self.by_po.get((p, o), ())]
        if s == o:
            return [{**env, s: x} for x, y in self.by_p.get(p, ()) if x == y]
        return [{**env, s: x, o: y} for x, y in self.by_p.get(p, ())]


def _bind(env: dict, pattern, values) -> dict | None:
    e = dict(env)
    for k, v in zip(pattern, values):
        if is_var(k):
            if k in e and e[k] != v:
                return None
            e[k] = v
        elif k != v:
            return None
    return e


def _ground(a: Atom, env: dict) -> Triple:
    return (env.get(a.s, a.s), env.get(a.p, a.p), env.get(a.o, a.o))


def _tests_hold(tests, env) -> bool:
    for left, op, right in tests:
        x, y = env.get(left, left), env.get(right, right)
        if (op == "!=" and x == y) or (op == "==" and x != y):
            return False
    return True


def evaluate(rules: list[Rule], facts: set[Triple], delta: set[Triple] | None = None,
             max_rounds: int = 10_000) -> tuple[set[Triple], dict[Triple, tuple[str, list[Triple]]]]:
    """Semi-naive fixpoint of `rules` over `facts` (which it extends in place).

    `delta`: the facts that are new since the last evaluation (all of `facts` when None).
    -> (facts derived here, {derived fact: (rule, premises)} for the first derivation of each)."""
    idx = _Index()
    for t in facts:
        idx.add(t)
    new_all: set[Triple] = set()
    why: dict[Triple, tuple[str, list[Triple]]] = {}
    delta = set(facts if delta is None else delta)
    rounds = 0
    while delta and rounds < max_rounds:
        rounds += 1
        didx = _Index()
        for t in delta:
            didx.add(t)
        found: set[Triple] = set()
        for r in rules:
            for i, first in enumerate(r.body):          # the atom matched against the delta
                envs = didx.match(first, {})
                for j, a in enumerate(r.body):
                    if j == i or not envs:
                        continue
                    envs = [e2 for e in envs for e2 in idx.match(a, e)]
                for env in envs:
                    if not _tests_hold(r.tests, env):
                        continue
                    for h in r.head:
                        t = _ground(h, env)
                        if any(is_var(x) for x in t) or t in facts or t in found:
                            continue
                        found.add(t)
                        why[t] = (r.name or r.text(), [_ground(a, env) for a in r.body])
        for t in found:
            facts.add(t)
            idx.add(t)
        new_all |= found
        delta = found
    return new_all, why
