# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma Mesh Policy (BMP) 0.1, reference code: agreements between two meshes, and the terms a
derived fact inherits from its premises (docs/mesh-policy.md, sections 4.4 and 6).

Pure functions over the JSON documents the standard defines; nothing here touches the network.

  agreement(policy_a, policy_b) -> {"a_to_b": Terms | None, "b_to_a": Terms | None}
  derived_terms([terms of each premise]) -> Terms | None (None: the fact may not be derived)

Terms combine to the stricter value of each field: the higher min_confidence, the lower max_hops
and retention_days, the smaller reshare (none < attributed < open), the stricter derive
(forbidden > notify > allowed), the intersection of purpose, sources and predicates, and the
union of exclude_classes and duties. An empty purpose intersection means nothing may flow (or be
derived) at all.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VERSION = "0.1"
RESHARE = ("none", "attributed", "open")              # least to most permissive
DERIVE = ("forbidden", "notify", "allowed")
ANY = "*"


class PolicyError(ValueError):
    pass


@dataclass
class Terms:
    purpose: list[str]
    predicates: list[str] = field(default_factory=lambda: [ANY])
    min_confidence: float = 0.0
    sources: list[str] = field(default_factory=lambda: [ANY])
    exclude_classes: list[str] = field(default_factory=list)
    reshare: str = "none"
    max_hops: int = 1
    retention_days: int = 365
    derive: str = "notify"
    duties: list[str] = field(default_factory=lambda: ["attribute"])

    def to_json(self) -> dict:
        return asdict(self)


def _meet(a: list[str], b: list[str]) -> list[str]:
    """Intersection, where "*" means anything."""
    if ANY in a:
        return sorted(b)
    if ANY in b:
        return sorted(a)
    return sorted(set(a) & set(b))


# An export leaves unstated fields at the strict defaults; an import leaves them neutral (it adds
# no limit of its own), so an importer that says nothing about reshare doesn't tighten the flow.
STRICT = {"reshare": "none", "max_hops": 1, "retention_days": 365, "derive": "notify", "duties": ["attribute"]}
NEUTRAL = {"reshare": "open", "max_hops": 1 << 30, "retention_days": 1 << 30, "derive": "allowed", "duties": []}


def _terms(d: dict, defaults: dict = STRICT) -> Terms:
    try:
        t = Terms(purpose=list(d["purpose"]),
                  predicates=list(d.get("predicates", [ANY])),
                  min_confidence=float(d.get("min_confidence", 0.0)),
                  sources=list(d.get("sources", [ANY])),
                  exclude_classes=list(d.get("exclude_classes", [])),
                  reshare=d.get("reshare", defaults["reshare"]), max_hops=int(d.get("max_hops", defaults["max_hops"])),
                  retention_days=int(d.get("retention_days", defaults["retention_days"])),
                  derive=d.get("derive", defaults["derive"]), duties=list(d.get("duties", defaults["duties"])))
    except (KeyError, TypeError, ValueError) as e:
        raise PolicyError(f"bad terms {d!r}: {e}") from None
    if t.reshare not in RESHARE or t.derive not in DERIVE:
        raise PolicyError(f"reshare must be one of {RESHARE} and derive one of {DERIVE}")
    if not 0.0 <= t.min_confidence <= 1.0 or t.max_hops < 1 or t.retention_days < 0:
        raise PolicyError("min_confidence in [0, 1], max_hops >= 1, retention_days >= 0")
    return t


def combine(terms: list[Terms]) -> Terms | None:
    """The strictest combination of several terms; None when no purpose is common to all."""
    if not terms:
        raise PolicyError("nothing to combine")
    out = Terms(**{k: (list(v) if isinstance(v, list) else v) for k, v in asdict(terms[0]).items()})
    for t in terms[1:]:
        out.purpose = _meet(out.purpose, t.purpose)
        out.predicates = _meet(out.predicates, t.predicates)
        out.sources = _meet(out.sources, t.sources)
        out.min_confidence = max(out.min_confidence, t.min_confidence)
        out.exclude_classes = sorted(set(out.exclude_classes) | set(t.exclude_classes))
        out.reshare = RESHARE[min(RESHARE.index(out.reshare), RESHARE.index(t.reshare))]
        out.derive = DERIVE[min(DERIVE.index(out.derive), DERIVE.index(t.derive))]
        out.max_hops = min(out.max_hops, t.max_hops)
        out.retention_days = min(out.retention_days, t.retention_days)
        out.duties = sorted(set(out.duties) | set(t.duties))
    if not out.purpose or not out.predicates or not out.sources:
        return None
    return out


def _direction(exporter: dict, importer: dict) -> Terms | None:
    """What `exporter` sends `importer`: its export to that mesh, met with the importer's import
    from it, both as Terms. None when either side doesn't allow the flow."""
    a, b = exporter["mesh"], importer["mesh"]
    exp = [e for e in exporter.get("exports", []) if ANY in e.get("to", []) or b in e.get("to", [])]
    imp = [i for i in importer.get("imports", []) if i.get("from") in (a, ANY)]
    if not exp or not imp:
        return None
    best = None
    for e in exp:
        for i in imp:
            t = combine([_terms(e), _terms({**i, "purpose": i.get("purpose", [ANY])}, NEUTRAL)])
            if t is not None and (best is None or len(t.predicates) > len(best.predicates)):
                best = t
    return best


def agreement(policy_a: dict, policy_b: dict) -> dict:
    """The agreement two meshes' policies allow (docs/mesh-policy.md §4.4), each direction's
    Terms as JSON or None."""
    for p in (policy_a, policy_b):
        if p.get("bmp") != VERSION or p.get("type") != "Policy" or not p.get("mesh"):
            raise PolicyError("not a BMP 0.1 policy (bmp, type and mesh are required)")
    ab, ba = _direction(policy_a, policy_b), _direction(policy_b, policy_a)
    return {"bmp": VERSION, "type": "Agreement", "meshes": [policy_a["mesh"], policy_b["mesh"]],
            "a_to_b": ab.to_json() if ab else None, "b_to_a": ba.to_json() if ba else None}


def derived_terms(premise_terms: list[dict]) -> dict | None:
    """Terms for a fact derived from premises carrying these terms (§6), or None when it may not
    be derived: a premise forbids derivation, or no purpose is common to all of them."""
    ts = [_terms(t) for t in premise_terms]
    if any(t.derive == "forbidden" for t in ts):
        return None
    for t in ts:
        # predicates and sources pick which facts may flow; they are not terms a conclusion inherits
        # (its premises are different facts, so their predicate filters never overlap)
        t.predicates, t.sources = [ANY], [ANY]
    c = combine(ts)
    return c.to_json() if c else None


def derived_confidence(premises: list[tuple[float, float]]) -> float:
    """Product over premises of (confidence × the importer's trust in its source mesh)."""
    out = 1.0
    for conf, trust in premises:
        out *= max(0.0, min(1.0, conf)) * max(0.0, min(1.0, trust))
    return round(out, 6)
