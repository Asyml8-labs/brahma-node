# SPDX-License-Identifier: AGPL-3.0-only
"""The node's knowledge store as the Python side reads it: `brahma knowledge` (stats, query,
forget, import), the mesh link's derive endpoint (meshlink.py) and the layer-cake demo.

Facts are read out of finished chats by the node's front, brahma-expertd
(native/dataplane/src/chat/knowledge.rs, unless --knowledge is off): it compacts attached documents
before a reply and reads the reply and the prompt's documents for facts after it, one pass at a
time while no chat runs. It writes the same SQLite file this module opens (the node's data dir,
knowledge.db, mode 0600), with the same schema, so a store from either side reads on the other:

  scope      who asked (the chat's cache scope: "owner" for this machine's owner, else an account
             id; "" for imported chats and facts, which the reasoner layer and the mesh link read)
  mode       the request's privacy mode
  model      the model whose reply or reading produced the fact
  source     "document", "reply", "curated" (imported) or "inferred"
  confidence 0..1; a fact seen again gains SEEN_AGAIN (capped at 0.95)
  inferred   1 when the reasoner derived it, with the rule and the facts it rests on

Inference (reasoner.py, rules.py; chat/reason.rs in the front): a small built-in schema makes
"part of" and "located in" transitive and "related to" symmetric. The mesh's own schema extends it
from a folder (`--knowledge-schema`, default BRAHMA_HOME/knowledge):

  ontology.tsv   axioms, one per line: subject <tab> predicate <tab> object
  *.rules        Datalog / SWRL-style rules and OWL 2 property chains (rules.py syntax)

Contradictions (disjoint classes) are reported by `infer`, never stored.
"""
from __future__ import annotations

import os
import re
import sqlite3
import time
from dataclasses import dataclass

from .reasoner import RDF_TYPE, SYMMETRIC, TRANSITIVE, Reasoner

DB_NAME = "knowledge.db"
MAX_TERM = 120                     # characters of a subject or object
MAX_TERM_WORDS = 6                 # a longer "term" is a clause, not an entity
MAX_PREDICATE = 48
MAX_INFER_FACTS = 20000            # facts of one scope the reasoner reads at once
SEEN_AGAIN = 0.1                   # confidence gained each time a fact is read again (capped at 0.95)
TRANSITIVE_PREDICATES = ("part of", "located in", "contained in", "depends on")
SYMMETRIC_PREDICATES = ("related to", "same as", "connected to")


@dataclass
class Fact:
    s: str
    p: str
    o: str
    source: str = "reply"
    confidence: float = 0.5
    inferred: int = 0
    rule: str = ""
    support: str = ""             # what an inferred fact rests on ("reasoner over scope" today)


# -- terms ------------------------------------------------------------------------------------
_SPACE = re.compile(r"\s+")
_EDGE = re.compile(r"^[\s\"'`*.,;:()\[\]{}-]+|[\s\"'`*.,;:()\[\]{}-]+$")


def normalize(term, limit: int = MAX_TERM) -> str | None:
    """A term as stored: one line, trimmed of quotes and punctuation, lowercased, bounded."""
    if not isinstance(term, str):
        return None
    t = _EDGE.sub("", _SPACE.sub(" ", term)).strip().lower()
    if not t or len(t) > limit or "<" in t or ">" in t or len(t.split()) > MAX_TERM_WORDS:
        return None
    return t


# -- inference --------------------------------------------------------------------------------
def schema_triples() -> list[tuple[str, str, str]]:
    tr = [(p, RDF_TYPE, TRANSITIVE) for p in TRANSITIVE_PREDICATES]
    tr += [(p, RDF_TYPE, SYMMETRIC) for p in SYMMETRIC_PREDICATES]
    return tr


@dataclass
class Schema:
    """A mesh's own ontology and rules, added to the built-in schema."""
    axioms: list
    rules_text: str = ""

    @classmethod
    def load(cls, folder: str | None) -> "Schema":
        """ontology.tsv and *.rules from `folder` (missing folder or files: nothing added).
        A bad line raises (rules.RuleError or ValueError) naming the file, so a typo is seen at
        start, not silently ignored."""
        if not folder or not os.path.isdir(folder):
            return cls([])
        axioms, rules_text = [], []
        path = os.path.join(folder, "ontology.tsv")
        if os.path.exists(path):
            for n, line in enumerate(open(path, encoding="utf-8"), 1):
                line = line.rstrip("\n")
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) != 3 or not all(x.strip() for x in parts):
                    raise ValueError(f"{path}:{n}: expected subject<TAB>predicate<TAB>object")
                axioms.append(tuple(x.strip() for x in parts))
        for name in sorted(os.listdir(folder)):
            if name.endswith(".rules"):
                text = open(os.path.join(folder, name), encoding="utf-8").read()
                from .rules import RuleError, parse
                try:
                    parse(text)
                except RuleError as e:
                    raise RuleError(f"{os.path.join(folder, name)}: {e}") from None
                rules_text.append(text)
        return cls(axioms, "\n".join(rules_text))


def infer(facts: list[tuple[str, str, str]], schema: "Schema | None" = None
          ) -> tuple[list[tuple[str, str, str]], list[dict], dict]:
    """(derived triples not already among `facts`, clashes, {derived: (rule, premises)}) from the
    built-in schema, the mesh's `schema`, and the scope's own subclass and disjointness facts."""
    schema = schema or Schema([])
    r, abox = Reasoner.from_triples(schema_triples() + list(schema.axioms) + list(facts))
    if schema.rules_text:
        r.tbox.add_rules(schema.rules_text)
    full, inferred = r.materialize(abox)
    have = set(facts)
    derived = sorted(t for t in inferred if t not in have and t[0] != t[2])
    return derived, r.clashes(full), r.why


# -- the store --------------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
  id INTEGER PRIMARY KEY,
  scope TEXT NOT NULL, s TEXT NOT NULL, p TEXT NOT NULL, o TEXT NOT NULL,
  mode TEXT NOT NULL DEFAULT '', model TEXT NOT NULL DEFAULT '', source TEXT NOT NULL,
  confidence REAL NOT NULL, seen INTEGER NOT NULL DEFAULT 1,
  inferred INTEGER NOT NULL DEFAULT 0, rule TEXT NOT NULL DEFAULT '', support TEXT NOT NULL DEFAULT '',
  created REAL NOT NULL, updated REAL NOT NULL,
  UNIQUE (scope, s, p, o, source, inferred)
);
CREATE INDEX IF NOT EXISTS facts_sp ON facts (scope, s, p);
CREATE INDEX IF NOT EXISTS facts_po ON facts (scope, p, o);
CREATE INDEX IF NOT EXISTS facts_o ON facts (scope, o);
CREATE TABLE IF NOT EXISTS read_docs (scope TEXT NOT NULL, digest TEXT NOT NULL, at REAL NOT NULL,
  PRIMARY KEY (scope, digest));
CREATE TABLE IF NOT EXISTS doc_facts (scope TEXT NOT NULL, mode TEXT NOT NULL, digest TEXT NOT NULL,
  s TEXT NOT NULL, p TEXT NOT NULL, o TEXT NOT NULL, PRIMARY KEY (scope, mode, digest, s, p, o));
"""


class KnowledgeStore:
    """Facts on disk, one file per node (0600). Call from one thread at a time."""

    def __init__(self, path: str):
        new = not os.path.exists(path)
        if new:
            os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))     # never readable by others
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def add(self, scope: str, facts: list[Fact], mode: str = "", model: str = "") -> int:
        """Insert new facts; a fact already kept (same scope, triple, source) gains confidence."""
        now, added = time.time(), 0
        with self.db:
            for f in facts:
                cur = self.db.execute(
                    "INSERT OR IGNORE INTO facts (scope,s,p,o,mode,model,source,confidence,inferred,rule,support,"
                    "created,updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (scope, f.s, f.p, f.o, mode, model, f.source, f.confidence, f.inferred, f.rule, f.support,
                     now, now))
                if cur.rowcount:
                    added += 1
                elif not f.inferred:
                    self.db.execute(
                        "UPDATE facts SET seen = seen + 1, confidence = MIN(0.95, confidence + ?), updated = ? "
                        "WHERE scope=? AND s=? AND p=? AND o=? AND source=? AND inferred=0",
                        (SEEN_AGAIN, now, scope, f.s, f.p, f.o, f.source))
        return added

    def query(self, scope: str, s: str | None = None, p: str | None = None, o: str | None = None,
              min_confidence: float = 0.0, limit: int = 100) -> list[dict]:
        where, args = ["scope = ?", "confidence >= ?"], [scope, float(min_confidence)]
        for col, v in (("s", s), ("p", p), ("o", o)):
            if v is not None:
                where.append(f"{col} = ?")
                args.append(normalize(v, MAX_PREDICATE if col == "p" else MAX_TERM) or v)
        rows = self.db.execute(
            "SELECT id,s,p,o,source,model,confidence,seen,inferred,rule,support FROM facts WHERE "
            + " AND ".join(where) + " ORDER BY confidence DESC, id LIMIT ?", (*args, int(limit))).fetchall()
        keys = ("id", "s", "p", "o", "source", "model", "confidence", "seen", "inferred", "rule", "support")
        return [dict(zip(keys, r)) for r in rows]

    def triples(self, scope: str, limit: int = MAX_INFER_FACTS) -> list[tuple[str, str, str]]:
        return [tuple(r) for r in self.db.execute(
            "SELECT DISTINCT s,p,o FROM facts WHERE scope = ? LIMIT ?", (scope, limit))]

    def stats(self, scope: str | None = None) -> dict:
        w, a = ("WHERE scope = ?", (scope,)) if scope is not None else ("", ())
        rows = self.db.execute(f"SELECT source, inferred, COUNT(*) FROM facts {w} GROUP BY source, inferred", a)
        by = {f"{src}{'_inferred' if inf else ''}": n for src, inf, n in rows}
        n = sum(by.values())
        scopes = self.db.execute("SELECT COUNT(DISTINCT scope) FROM facts").fetchone()[0]
        docs = self.db.execute(f"SELECT COUNT(*) FROM read_docs {w}", a).fetchone()[0]
        return {"facts": n, "by_source": by, "scopes": scopes, "documents_read": docs}

    def forget(self, scope: str) -> int:
        with self.db:
            n = self.db.execute("DELETE FROM facts WHERE scope = ?", (scope,)).rowcount
            self.db.execute("DELETE FROM read_docs WHERE scope = ?", (scope,))
            self.db.execute("DELETE FROM doc_facts WHERE scope = ?", (scope,))
        return n

    def close(self) -> None:
        self.db.close()


def has_facts(path: str, scope: str | None = None) -> bool:
    """Whether the store at `path` holds facts (of `scope`). A missing or unreadable store holds none."""
    if not os.path.exists(path):
        return False
    try:
        st = KnowledgeStore(path)
        try:
            return st.stats(scope)["facts"] > 0
        finally:
            st.close()
    except sqlite3.Error:
        return False
