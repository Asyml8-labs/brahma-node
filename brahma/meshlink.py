# SPDX-License-Identifier: AGPL-3.0-only
"""Mesh link: one mesh asks another to derive over its knowledge, under a Brahma Mesh Policy
agreement, and gets conclusions back, not the other mesh's facts (docs/mesh-policy.md §5, §6, §8;
docs/layer-cake.md). Prototype transport: signed JSON over HTTP.

The asker (ask):
  1. finds the terms its question names in its own knowledge store;
  2. picks the facts near those terms that the agreement lets it send (meshpolicy.agreement, our
     export to the partner: predicates, minimum confidence, sources);
  3. sends the partner the terms and those facts, never the question's text, signed with this
     node's key (identity.py), and writes the exact body to the traffic log;
  4. checks the reply's signature against the partner's key in meshlink.json.

The provider (derive, served by `brahma meshlink serve`):
  1. checks the signature, the clock and the nonce, and that the caller is a partner;
  2. keeps the sent facts the agreement lets it take in (the partner's export to us);
  3. runs its reasoner over its own facts near the terms plus those, with its rules;
  4. returns each derived fact that touches a sent term and that the premises' terms let it derive
     (meshpolicy.derived_terms), as a hypothesis (or "known" when its own record already has it),
     with lineage: the asker's own premises in full, its own premises as ids the asker cannot
     dereference unless its export allows resharing, and confidence from meshpolicy.derived_confidence.

meshlink.json, in BRAHMA_HOME:

  {"mesh": "ed25519:onc-research-mesh",          this mesh's id in BMP documents
   "policy": {...},                              this mesh's BMP 0.1 policy
   "salt": "<hex>",                              makes premise ids unlinkable across meshes
   "listen": "127.0.0.1:8740",                   where `brahma meshlink serve` listens
   "rules": "candidate_for(?d, ?t) :- ...",      extra rules for derive (on top of the schema's)
   "partners": {"ed25519:pharma-mesh": {"url": "http://127.0.0.1:8741", "key": "<ed25519 hex>",
                                        "policy": {...}, "trust": 0.9}},
   "log": "meshlink-traffic.jsonl"}              every body sent and received, one JSON per line
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import threading
import time
import urllib.request
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler

from . import identity, meshpolicy
from .httpserve import LingeringServer

CONFIG_FILE = "meshlink.json"
CLOCK_SKEW_S = 300
NONCES_MAX = 4096
MAX_BODY = 1 << 20
MAX_TERMS = 32
MAX_SENT_FACTS = 200
TIMEOUT_S = 30.0
DERIVE_PATH = "/bmp/derive"
KNOWN_PREDICATES = ("treats", "indicated for")      # a conclusion already on record is "known"


# -- facts with lineage (the layer cake's LFact; chat/layers.rs reads them as JSON) ---------------
@dataclass
class LFact:
    """A fact a layer contributed, with where it came from."""
    s: str
    p: str
    o: str
    layer: str
    mesh: str = ""                      # the mesh that holds or derived it ("" = this node)
    status: str = "fact"                # fact | hypothesis | known (a derived fact already on record)
    confidence: float = 0.0
    rule: str = ""
    premises: list[dict] = field(default_factory=list)   # [{mesh, triple | None, id}]
    terms: dict | None = None           # BMP terms the fact carries (meshpolicy.derived_terms)

    def key(self) -> tuple:
        return (self.s, self.p, self.o)

    def to_json(self) -> dict:
        return asdict(self)


def mentions(text: str, term: str) -> bool:
    """Whether `term` appears in `text` as whole words, ignoring case (layers.rs `mentions`)."""
    term = " ".join(term.lower().split())
    if not term:
        return False
    return re.search(r"(?<![\w-])" + re.escape(term) + r"(?![\w-])", " ".join(text.lower().split())) is not None


def entities_in(text: str, terms) -> list[str]:
    """The known terms `text` mentions, longest first, each once (a term inside a longer one found
    in the same place is dropped)."""
    found = sorted({t for t in terms if t and len(t) > 2 and mentions(text, t)}, key=len, reverse=True)
    out = []
    for t in found:
        if not any(mentions(o, t) for o in out):
            out.append(t)
    return out


class LinkError(Exception):
    pass


@dataclass
class Link:
    home: str
    mesh: str
    policy: dict
    salt: str
    identity: identity.Identity
    partners: dict = field(default_factory=dict)
    listen: str = "127.0.0.1:8740"
    rules: str = ""
    log: str = ""

    def partner(self, mesh: str) -> dict:
        p = self.partners.get(mesh)
        if not p:
            raise LinkError(f"{mesh} is not a partner in meshlink.json")
        return p

    def agreement(self, partner: str) -> dict:
        """The agreement with `partner`: our policy first, so a_to_b is what we send it."""
        return meshpolicy.agreement(self.policy, self.partner(partner)["policy"])

    def record(self, direction: str, peer: str, body: dict) -> None:
        if not self.log:
            return
        path = self.log if os.path.isabs(self.log) else os.path.join(self.home, self.log)
        with open(os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", encoding="utf-8") as f:
            os.chmod(path, 0o600)                    # one made before this was 0644
            f.write(json.dumps({"at": time.time(), "dir": direction, "peer": peer, "body": body}) + "\n")


def load(home: str | None) -> Link:
    path = os.path.join(home or "", CONFIG_FILE)
    if not home or not os.path.exists(path):
        raise LinkError(f"no {CONFIG_FILE} in {home!r}: this node has no mesh partners")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    for k in ("mesh", "policy"):
        if not d.get(k):
            raise LinkError(f"{path}: {k} is required")
    return Link(home=home, mesh=d["mesh"], policy=d["policy"], salt=d.get("salt") or "",
                identity=identity.load_or_create(home), partners=d.get("partners", {}),
                listen=d.get("listen", "127.0.0.1:8740"), rules=d.get("rules", ""),
                log=d.get("log", "meshlink-traffic.jsonl"))


# -- terms applied to facts ---------------------------------------------------------------------
def allowed(fact: dict, terms: dict | None) -> bool:
    """Whether a fact may flow under `terms` (predicates, minimum confidence, sources)."""
    if not terms:
        return False
    preds, srcs = terms.get("predicates", ["*"]), terms.get("sources", ["*"])
    return ((meshpolicy.ANY in preds or fact["p"] in preds)
            and float(fact.get("confidence", 0)) >= float(terms.get("min_confidence", 0))
            and (meshpolicy.ANY in srcs or fact.get("source") in srcs))


def _rows(store, scope: str = "") -> list[dict]:
    return [{"s": s, "p": p, "o": o, "confidence": c, "source": src} for s, p, o, c, src in store.db.execute(
        "SELECT s, p, o, confidence, source FROM facts WHERE scope = ? AND inferred = 0", (scope,)).fetchall()]


def _near(rows: list[dict], terms: set[str]) -> list[dict]:
    return [r for r in rows if r["s"] in terms or r["o"] in terms]


# -- signing ------------------------------------------------------------------------------------
def sign(link: Link, body: dict) -> dict:
    return {"body": body, "key": link.identity.key, "sig": link.identity.sign(identity.canonical(body))}


def check_signed(env: dict, key: str) -> dict:
    if not isinstance(env, dict) or not isinstance(env.get("body"), dict):
        raise LinkError("not a signed BMP message")
    if env.get("key") != key or not identity.verify(key, str(env.get("sig", "")), identity.canonical(env["body"])):
        raise LinkError("bad signature, or a key other than the partner's")
    return env["body"]


# -- the asker ----------------------------------------------------------------------------------
def request_for(link: Link, partner: str, store, text: str) -> dict:
    """The derive request we would send `partner` for a question: the terms it names and the facts
    near them that our export allows. The question's text is not in it."""
    terms = link.agreement(partner)["a_to_b"]
    rows = _rows(store)
    ents = entities_in(text, {r["s"] for r in rows} | {r["o"] for r in rows})[:MAX_TERMS]
    sent = [r for r in _near(rows, set(ents)) if allowed(r, terms)][:MAX_SENT_FACTS]
    return {"bmp": meshpolicy.VERSION, "type": "DeriveRequest", "from": link.mesh, "to": partner,
            "ts": time.time(), "nonce": secrets.token_hex(12), "terms": ents, "facts": sent}


def _post(url: str, env: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + DERIVE_PATH, data=json.dumps(env).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read(MAX_BODY))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read(MAX_BODY)).get("error", "")
        except ValueError:
            msg = ""
        raise LinkError(f"{url} refused: HTTP {e.code} {msg}".strip()) from None


def ask(link: Link, partner: str, store, text: str, layer: str = "mesh",
        timeout: float = TIMEOUT_S) -> tuple[list[LFact], dict]:
    """Ask `partner` to derive for the question `text`. Returns (facts with lineage, what was sent)."""
    p = link.partner(partner)
    body = request_for(link, partner, store, text)
    if not body["terms"]:
        return [], {"terms": [], "facts": 0, "note": "the question names no term in this node's knowledge"}
    link.record("out", partner, body)
    reply = _post(p["url"], sign(link, body), timeout)
    out = check_signed(reply, p["key"])
    link.record("in", partner, out)
    if out.get("type") != "DeriveResponse" or out.get("to") != link.mesh or out.get("nonce") != body["nonce"]:
        raise LinkError("a reply that does not answer this request")
    facts = [LFact(f["s"], f["p"], f["o"], layer, mesh=partner, status=f.get("status", "hypothesis"),
                   confidence=float(f.get("confidence", 0)), rule=f.get("rule", ""),
                   premises=f.get("premises", []), terms=f.get("terms")) for f in out.get("facts", [])]
    return facts, {"terms": body["terms"], "facts": len(body["facts"]), "predicates":
                   sorted({f["p"] for f in body["facts"]}), "question_text_sent": False}


# -- the provider -------------------------------------------------------------------------------
class Nonces:
    def __init__(self, cap: int = NONCES_MAX):
        self.seen: OrderedDict = OrderedDict()
        self.cap = cap
        self.lock = threading.Lock()

    def fresh(self, nonce: str) -> bool:
        with self.lock:
            if nonce in self.seen:
                return False
            self.seen[nonce] = True
            while len(self.seen) > self.cap:
                self.seen.popitem(last=False)
            return True


def premise_id(link: Link, triple) -> str:
    return hashlib.sha256((link.salt + "|" + "|".join(triple)).encode()).hexdigest()[:16]


def derive(link: Link, store, schema, env: dict, nonces: Nonces, now: float | None = None) -> dict:
    """Answer a signed DeriveRequest (see the module docstring). Raises LinkError to refuse."""
    from .knowledge import Schema, infer
    caller = (env.get("body") or {}).get("from", "") if isinstance(env, dict) else ""
    p = link.partner(caller)
    req = check_signed(env, p["key"])
    now = time.time() if now is None else now
    if req.get("type") != "DeriveRequest" or req.get("to") != link.mesh:
        raise LinkError("not a DeriveRequest for this mesh")
    if abs(now - float(req.get("ts", 0))) > CLOCK_SKEW_S or not nonces.fresh(str(req.get("nonce", ""))):
        raise LinkError("stale or replayed request")
    agr = link.agreement(caller)
    ours, theirs = agr["a_to_b"], agr["b_to_a"]     # what we may give them; what they may give us
    if theirs is None:
        raise LinkError("our agreement takes no facts from this mesh")
    terms = [t for t in req.get("terms", []) if isinstance(t, str)][:MAX_TERMS]
    incoming = [f for f in req.get("facts", [])[:MAX_SENT_FACTS] if isinstance(f, dict)
                and all(isinstance(f.get(k), str) for k in ("s", "p", "o")) and allowed(f, theirs)]
    rows = _rows(store)
    focus = set(terms) | {f["s"] for f in incoming} | {f["o"] for f in incoming}
    own = {(r["s"], r["p"], r["o"]): r for r in _near(rows, focus)}
    imported = {(f["s"], f["p"], f["o"]): f for f in incoming}
    trust = float(p.get("trust", 1.0))
    sch = schema or Schema([])
    if link.rules:
        sch = Schema(list(sch.axioms), (sch.rules_text + "\n" + link.rules).strip())
    derived, _clashes, why = infer(list(own) + [t for t in imported if t not in own], sch)
    record = {(r["s"], r["p"], r["o"]) for r in rows}
    out = []
    for t in derived:
        if t[0] not in focus and t[2] not in focus:
            continue
        rule, premises = why.get(t, ("", []))
        premises = [tuple(x) for x in premises]
        if not premises:
            continue
        pterms, conf, lineage = [], [], []
        for x in premises:
            if x in imported:
                pterms.append(theirs)
                conf.append((float(imported[x].get("confidence", 0)), trust))
                lineage.append({"mesh": caller, "triple": list(x), "id": ""})
            elif x in own:
                pterms.append(ours or {"purpose": [], "derive": "forbidden"})
                conf.append((float(own[x]["confidence"]), 1.0))
                share = (ours or {}).get("reshare", "none") != "none" and allowed(own[x], ours)
                lineage.append({"mesh": link.mesh, "triple": list(x) if share else None, "id": premise_id(link, x)})
            else:
                pterms = []
                break
        if not pterms or not any(x in imported for x in premises):
            continue                                # only conclusions the caller's facts took part in
        dt = meshpolicy.derived_terms(pterms)
        if dt is None:
            continue
        known = any((t[0], k, t[2]) in record for k in KNOWN_PREDICATES)
        out.append({"s": t[0], "p": t[1], "o": t[2], "status": "known" if known else "hypothesis",
                    "confidence": meshpolicy.derived_confidence(conf), "rule": str(rule)[:200],
                    "premises": lineage, "terms": dt})
    return {"bmp": meshpolicy.VERSION, "type": "DeriveResponse", "from": link.mesh, "to": caller,
            "nonce": req.get("nonce"), "ts": now, "facts": out,
            "notified": [f"{caller}: {f['s']} {f['p']} {f['o']}" for f in out
                         if "notify_on_derivation" in (f["terms"] or {}).get("duties", [])]}


def serve(link: Link, store, schema=None, ready=None) -> LingeringServer:
    """Serve DERIVE_PATH on link.listen until stopped (server.shutdown())."""
    nonces = Nonces()
    lock = threading.Lock()                         # one sqlite connection: one query at a time

    class Handler(BaseHTTPRequestHandler):
        timeout = 30                                # a caller that stalls mid-request gives its thread back

        def log_message(self, *a):
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if self.path != DERIVE_PATH:
                return self._send(404, {"error": "not found"})
            if self.headers.get_content_type() != "application/json":   # a web page can't send this cross-site
                return self._send(415, {"error": "application/json only"})
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "body too large or empty"})
            try:
                env = json.loads(self.rfile.read(n))
                with lock:
                    out = derive(link, store, schema, env, nonces)
                link.record("in", out["to"], env["body"])     # checked first: a stranger's body never reaches the disk
                link.record("out", out["to"], out)
                self._send(200, sign(link, out))
            except (LinkError, meshpolicy.PolicyError, ValueError, KeyError) as e:
                self._send(403, {"error": str(e)[:300]})

    host, port = link.listen.rsplit(":", 1)
    srv = LingeringServer((host, int(port)), Handler)
    if ready is not None:
        ready(srv)
    return srv
