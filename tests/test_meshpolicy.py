# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma Mesh Policy 0.1 (docs/mesh-policy.md): the schema, agreements and derived terms."""
import json
from pathlib import Path

import jsonschema
import pytest

from brahma import meshpolicy as mp

DOCS = Path(__file__).resolve().parent.parent / "docs"
SCHEMA = json.loads((DOCS / "mesh-policy.schema.json").read_text())
EXAMPLE = json.loads((DOCS / "mesh-policy.example.json").read_text())


def test_the_examples_validate_and_bad_documents_do_not():
    for name in ("oncology", "pharma"):
        jsonschema.validate(EXAMPLE[name], SCHEMA)
    bad = json.loads(json.dumps(EXAMPLE["pharma"]))
    bad["exports"][0]["reshare"] = "everyone"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, SCHEMA)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"bmp": "0.1", "type": "Policy", "mesh": "not-a-key"}, SCHEMA)


def test_the_oncology_and_pharma_agreement():
    ag = mp.agreement(EXAMPLE["oncology"], EXAMPLE["pharma"])
    onc_to_pharma, pharma_to_onc = ag["a_to_b"], ag["b_to_a"]
    assert onc_to_pharma["predicates"] == ["overexpressed_in", "subtype_of"]   # what both sides named
    assert onc_to_pharma["purpose"] == ["DUO:0000007"] and onc_to_pharma["derive"] == "notify"
    assert onc_to_pharma["reshare"] == "attributed"          # the importer added no limit of its own
    assert "patient" in onc_to_pharma["exclude_classes"]
    assert pharma_to_onc["purpose"] == ["DUO:0000007"]       # DUO:0000006 isn't one the importer accepts
    assert pharma_to_onc["reshare"] == "none" and pharma_to_onc["retention_days"] == 180


def test_a_derived_fact_inherits_the_strictest_terms_of_its_premises():
    ag = mp.agreement(EXAMPLE["oncology"], EXAMPLE["pharma"])
    d = mp.derived_terms([EXAMPLE["pharma"]["exports"][0], ag["a_to_b"]])
    assert d["purpose"] == ["DUO:0000007"] and d["reshare"] == "none" and d["derive"] == "notify"
    assert d["retention_days"] == 180 and "notify_on_derivation" in d["duties"]
    forbid = {**ag["a_to_b"], "derive": "forbidden"}
    assert mp.derived_terms([EXAMPLE["pharma"]["exports"][0], forbid]) is None     # not derived at all
    other = {**ag["a_to_b"], "purpose": ["DUO:0000042"]}
    assert mp.derived_terms([EXAMPLE["pharma"]["exports"][0], other]) is None      # no common purpose
    assert mp.derived_confidence([(0.8, 1.0), (0.9, 0.9)]) == 0.648


def test_no_flow_without_an_export_and_an_import():
    onc = json.loads(json.dumps(EXAMPLE["oncology"]))
    onc["exports"] = []
    assert mp.agreement(onc, EXAMPLE["pharma"])["a_to_b"] is None
    pharma = json.loads(json.dumps(EXAMPLE["pharma"]))
    pharma["imports"] = [{**pharma["imports"][0], "from": "ed25519:someone-else"}]
    assert mp.agreement(EXAMPLE["oncology"], pharma)["a_to_b"] is None
    with pytest.raises(mp.PolicyError):
        mp.agreement({"bmp": "0.2", "type": "Policy", "mesh": "x"}, EXAMPLE["pharma"])
