# Brahma Mesh Policy (BMP) 0.1

Status: draft for comment. BMP proposes an open, interoperable way for knowledge meshes run by
different organisations to decide what knowledge flows between them, on what terms, and what
happens to knowledge that is *derived* when their graphs meet. It is for implementers and for
stewards who write policies, and any system, not only Brahma, can implement it.

Brahma implements parts of BMP today (see [Status](#11-status)). The rest is design. The
documents validate against [mesh-policy.schema.json](mesh-policy.schema.json), and
[mesh-policy.example.json](mesh-policy.example.json) holds the worked example of §10.

## 1. The problem

A research group studying one cancer keeps a graph of genes, pathways, tumour subtypes and
findings. A pharmaceutical team keeps a graph of compounds, targets and assay results. Each is
valuable alone. Joined, a reasoner can derive facts neither holds. For example: *compound D
inhibits gene G*, *G is overexpressed in tumour subtype T*, therefore *D is a candidate for T*.

Today that join needs one side to hand its data to the other, or both to pour it into a third
party. Existing standards each cover part of what a join needs:

| Standard | What it gives | What it doesn't |
|---|---|---|
| W3C ODRL 2.2 | permissions, prohibitions, duties on assets | what happens to conclusions *derived* from permitted assets |
| W3C PROV-O | lineage: what came from what | the terms that should travel with the lineage |
| W3C SKOS, OWL 2 | mapping and aligning vocabularies | who may use a mapping, and how far a join may reach |
| GA4GH DUO | machine-readable data-use purposes (e.g. disease-specific research) | knowledge graphs and inference |
| W3C VC 2.0, Data Integrity | signed, verifiable statements | policy semantics |
| SPARQL federation, Solid | querying data across sources | negotiated terms, derivation rules |

BMP ties these together and adds one new idea: a derived fact inherits the most restrictive
terms of everything it was derived from. So knowledge that two meshes create together can only
be used in ways both allowed.

## 2. Terms

| Term | Meaning |
|---|---|
| Mesh | A set of machines under one steward that holds a knowledge graph. In Brahma, a mesh is identified by its Ed25519 key. |
| Steward | The organisation or person responsible for a mesh and its policy |
| Knowledge item | A fact (subject, predicate, object), a schema axiom, or a rule |
| Export, import | Items leaving or entering a mesh |
| Agreement | What two meshes' policies allow between them, computed when they connect and signed by both |
| Derived fact | A fact a reasoner concluded from premises, some of which came from another mesh |

## 3. Principles

| # | Principle | What it means |
|---|---|---|
| 1 | Deny by default | Nothing is exported unless a policy permits it. |
| 2 | Least disclosure | Prefer sharing conclusions over sharing data (see §8, compute-to-data). |
| 3 | Provenance always travels | Every exported item carries where it came from and its confidence. |
| 4 | Derived knowledge inherits the strictest terms | A derived fact carries the strictest terms of its premises (§6). |
| 5 | Machine-checkable | Policies are data, validated against a schema, and enforced in code, not only in contracts. |
| 6 | Built on existing standards | BMP reuses ODRL actions and constraints, PROV-O lineage, SKOS mappings, DUO purposes and VC signatures, and adds only what they lack. |

## 4. Documents

All documents are JSON (JSON-LD compatible) and validate against
[mesh-policy.schema.json](mesh-policy.schema.json).

### 4.1 Manifest

A mesh describes itself in a signed manifest:

```json
{
  "bmp": "0.1",
  "type": "Manifest",
  "mesh": "ed25519:9f2c…",
  "name": "Oncology Research Mesh",
  "steward": {"name": "Example Cancer Institute", "contact": "kg@example.org"},
  "domains": ["http://purl.obolibrary.org/obo/ncit.owl"],
  "vocabularies": {"hgnc": "https://identifiers.org/hgnc:", "ncit": "http://purl.obolibrary.org/obo/NCIT_"},
  "rulesets": [{"id": "onc-core", "version": "3", "sha256": "…"}],
  "policy": "onc-policy-7",
  "issued": "2026-11-20T00:00:00Z",
  "expires": "2027-11-20T00:00:00Z",
  "proof": {"type": "DataIntegrityProof", "cryptosuite": "eddsa-jcs-2022", "proofValue": "…"}
}
```

### 4.2 Policy

A policy lists what a mesh will export (`exports`) and what it will accept (`imports`).

Each export is an ODRL-style permission:

| Field | Meaning |
|---|---|
| `items` | What may leave: `classes` (subjects of these types), `predicates`, or `rulesets` |
| `to` | Which meshes: keys, or `"credential"` requirements (e.g. consortium membership), written as strings that start with `credential:` |
| `purpose` | Allowed uses, as GA4GH DUO codes or IRIs (e.g. `DUO:0000007`, disease-specific research) |
| `min_confidence` | Facts below this are not exported |
| `sources` | Which provenance kinds may leave: `document`, `curated`, `reply`, `inferred` |
| `exclude_classes` | Never exported, whatever else matches (personal data, patient records) |
| `aggregate_min` | For counts and statistics: the smallest group that may be reported (k-anonymity) |
| `reshare` | `none`, `attributed` (onward sharing with attribution) or `open` |
| `max_hops` | How many meshes away an item may travel (1 = only the direct partner) |
| `retention_days` | How long the importer may keep it |
| `derive` | Whether the importer may use it as a premise (`allowed`, `notify`, `forbidden`) |
| `duties` | Obligations: `attribute`, `notify_on_derivation`, `report_usage`, `delete_on_revoke` |

Each import has these fields:

| Field | Meaning |
|---|---|
| `from` | The source mesh |
| `classes` | The classes accepted |
| `trust` | A weight (0 to 1) that multiplies imported confidence |
| `quarantine` | Whether items wait in quarantine until reviewed |

### 4.3 Alignment

Vocabularies can differ: one mesh says `HER2`, the other `hgnc:3430`, which is `ERBB2`. A signed
alignment then lists SKOS mappings (`exactMatch`, `closeMatch`, `broadMatch`) and OWL
equivalences, with who authored each and its version.

Only `exactMatch` and `owl:equivalentClass` join facts by default. Looser matches need an
explicit opt-in, because a near-match can derive a wrong conclusion with full confidence.

### 4.4 Agreement

When two meshes connect, each computes the agreement from both policies, and both sign it.

For each direction, the agreement covers the items one side exports **to** the other **and** the
other imports. Constraints combine to the stricter value:

| Constraint | Combined as |
|---|---|
| `min_confidence` | the higher value |
| `max_hops`, `retention_days` | the lower value |
| `reshare` | the smaller value (`none` < `attributed` < `open`) |
| `derive` | the stricter value (`forbidden` > `notify` > `allowed`) |
| `purpose`, `sources` | the intersection |
| `exclude_classes`, `duties` | the union |

An empty purpose intersection means nothing flows in that direction.

An agreement has an id, both signatures and an expiry. Either side can revoke it. A revocation
triggers the importer's `delete_on_revoke` duty.

## 5. Exchange

Exchange runs over Brahma's federation (pinned Ed25519 keys and least-privilege sessions), or
any transport with mutual authentication:

1. Exchange manifests and verify their proofs.
2. Exchange policies. Each side computes the agreement (§4.4), and they compare digests.
3. Both sign the agreement.
4. Items flow in signed batches. Each item carries its provenance (PROV-O: source mesh,
   `wasDerivedFrom`, rule, confidence) and the agreement id.
5. Both sides log signed receipts of what was sent and received, so either can later prove what
   was exchanged.
6. On revocation or expiry, flows stop and the importer deletes what its duties require.

## 6. Derived knowledge

When a reasoner derives a fact from premises, the fact gets the following:

| Property | What the derived fact gets |
|---|---|
| Lineage | `wasDerivedFrom` every premise, each with its source mesh, plus the rule's id and version |
| Terms | The strictest combination of every premise's terms, exactly as agreements combine them (§4.4). A conclusion that rests on a fact with `reshare: none` cannot be reshared. A conclusion whose premises allow no common purpose cannot be used at all. |
| Gate | If any premise has `derive: forbidden`, the fact is not derived. If any has `derive: notify`, its source mesh is told the conclusion, its rule and the premise ids, never the other side's premises. |
| Confidence | The product of the premises' confidences, each multiplied by its import trust |
| Status | `hypothesis` until validated. A validation is a separate signed statement (an assay, a trial, a curator's review) that links to the fact and may raise its confidence. |
| Attribution | The list of meshes whose premises it used, which `attribute` duties require to travel with it |

This is the core of BMP. Without it, two meshes that each allow narrow use of their data can
jointly produce conclusions that escape both policies.

## 7. Trust

Confidence is not truth. BMP keeps three separate signals, and consumers filter on all three:

* the source kind (curated database, supplied document, model reply, inference);
* the importer's trust in the source mesh;
* validation events.

Model-extracted facts should start low. In Brahma's own measurement, a small model's triples
were 0 of 8 correct where plain pattern facts were 5 of 5 ([knowledge.md](knowledge.md)).

## 8. Privacy

* Classes a mesh's ontology marks as personal (patients, participants, clinicians) are in
  `exclude_classes` by default and never leave.
* Statistics leave only over groups of at least `aggregate_min`.
* Compute-to-data: a mesh may answer a partner's rule or query with conclusions only, without
  exporting the facts it used. The conclusion carries lineage to premise ids that the partner
  cannot dereference. This is how two meshes can find candidates together while neither sees
  the other's raw data.
* Later versions may add differential privacy for statistics and secure enclaves for joint
  evaluation.

## 9. Conformance

| Level | A conforming mesh can |
|---|---|
| L1 | read, write and validate manifests, policies and alignments |
| L2 | compute agreements and enforce them on export |
| L3 | carry provenance and derive terms for derived facts (§6) |
| L4 | sign receipts, honour revocation and deletion duties |

## 10. Example: the oncology and pharma meshes

The two meshes export these facts to each other:

| Mesh | Exports | Purpose | Other terms |
|---|---|---|---|
| Oncology | gene–tumour facts | disease-specific research (`DUO:0000007`) | confidence 0.7 or more, curated sources only, `reshare: attributed`, `derive: notify` |
| Pharma | compound–target facts | the same purpose | `reshare: none`, `derive: allowed` |

Their agreement allows both flows for `DUO:0000007`. The pharma mesh's reasoner runs:

```text
[candidate] candidate_for(?d, ?t) :- inhibits(?d, ?g), overexpressed_in(?g, ?t).
```

It derives *compound D candidate_for tumour subtype T* with:

* lineage to *D inhibits ERBB2* (pharma) and *ERBB2 overexpressed_in T* (oncology);
* terms: purpose `DUO:0000007`, `reshare: none` (the stricter of the two), `derive: notify`;
* a notice to the oncology mesh of the conclusion and the rule, as its `derive: notify` duty
  requires;
* status `hypothesis`. The pharma premise is at confidence 0.8 (its own, trust 1.0) and the
  oncology premise at 0.9, imported at trust 0.9, so confidence is 0.8 × 0.9 × 0.9 = 0.648;
* retention 180 days and duties `attribute`, `notify_on_derivation` and `delete_on_revoke`: the
  shorter retention, and both meshes' duties together.

The worked policies are in [mesh-policy.example.json](mesh-policy.example.json).
`brahma/meshpolicy.py` computes this agreement and the derived terms.

## 11. Status

| Piece | State |
|---|---|
| Facts with provenance, confidence and scope; local only (`brahma/knowledge.py`) | built, on by default |
| RDFS, OWL, OWL 2 property chains and Datalog/SWRL-style rules, with premises recorded | built |
| Mesh identity: Ed25519 keys, pinned TLS, signed records, signed receipts | built (federation) |
| Policy and agreement schema, agreement and derived-terms computation (`brahma/meshpolicy.py`) | reference code, used by the mesh link |
| Compute-to-data between two meshes: signed derive requests, export and import terms enforced, conclusions with lineage and inherited terms (`brahma/meshlink.py`, [layer-cake.md](layer-cake.md)) | prototype, over HTTP |
| Alignment, `exclude_classes`, `aggregate_min`, revocation and deletion duties, the federation channel | design |

## 12. Open questions

* Hosting a stable JSON-LD context and DUO mapping for BMP terms, and who maintains the standard.
* Whether derived-terms combination should be configurable per field, or always strictest.
* How to express SHACL shapes for `items`, so a policy can name "facts about human genes with an
  assay id" rather than only classes and predicates.
* Rate and volume limits on exports, to stop a partner reconstructing excluded data from many
  permitted conclusions (inference attacks).
