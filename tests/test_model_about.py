# SPDX-License-Identifier: AGPL-3.0-only
"""What Settings says about each catalog model (brahma/model_about.py), and which installed model it says it about."""
import json
import types

from brahma import model_about, models_api
from brahma.cli import PRESETS
from brahma.multimodel import ModelSet


def _model(root, name, **manifest):
    d = root / "models" / name
    d.mkdir(parents=True)
    (d / "arch.json").write_text(json.dumps({"name": name}))
    (d / "dense.safetensors").write_bytes(b"")
    (d / "manifest.json").write_text(json.dumps(manifest))
    return str(d)


def test_every_catalog_model_is_explained():
    assert set(model_about.ABOUT) == set(PRESETS)
    for key in PRESETS:
        a = model_about.about(key)
        assert a["good"] and a["weak"] and a["link"] == f"https://mybrahma.com/m/{key}"
    assert model_about.about(None) is None and model_about.about("someone-elses") is None


def test_the_listing_explains_catalog_models_and_marks_every_model_running(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAHMA_HOME", str(tmp_path))
    first = _model(tmp_path, "minicpm5-15b-a2.5b")
    second = _model(tmp_path, "any-name", source="Qwen/Qwen3-30B-A3B")
    _model(tmp_path, "my-own", source="me/my-own")
    _model(tmp_path, "qwen4-35b-a3b", source="alice/Qwen4-35B-A3B")       # its folder is named like the catalog's
    _model(tmp_path, "mine-personal", source="Qwen/Qwen3-30B-A3B", personal={"source": "x"})
    spec = lambda d, name: types.SimpleNamespace(source_dir=d, name=name)  # noqa: E731
    served = ModelSet(spec(first, "First"), None)
    served.add(spec(second, "Second"), None)
    node = types.SimpleNamespace(spec=spec(first, "First"), members={}, models=served)
    j = models_api.listing(node)
    got = {m["id"]: (m["active"], m["running"], (m["about"] or {}).get("link")) for m in j["models"]}
    assert got == {"minicpm5-15b-a2.5b": (True, True, "https://mybrahma.com/m/minicpm5-15b"),
                   "any-name": (False, True, "https://mybrahma.com/m/qwen3"),
                   "my-own": (False, False, None), "qwen4-35b-a3b": (False, False, None),
                   "mine-personal": (False, False, None)}
    assert all(a["about"] == model_about.about(a["key"]) for a in j["available"])
    assert "qwen3" not in {a["key"] for a in j["available"]}              # installed, in a folder of another name
