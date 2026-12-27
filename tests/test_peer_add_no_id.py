# SPDX-License-Identifier: AGPL-3.0-only
"""Regression coverage for peer add without IDs: legacy peer_ids cleanup and id-free list output."""
import argparse
import json
import os
import sys
from pathlib import Path

import pytest

from brahma import identity
from test_federation_node import _cli


def test_peer_add_without_ids_rejects_3_args_and_cleans_legacy_peer_ids(tmp_path, monkeypatch, capsys):
    cli = _cli(tmp_path, monkeypatch)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "arch.json").write_text("{}")
    cli.cmd_init(argparse.Namespace(model=str(tmp_path / "m"), lan=True, key=None, port=47101, dashboard_port=8077,
                                    cache_pct=25, model_graph="off", federation_port=0, public_host="mesh.example",
                                    zone="home"))
    peer = identity.load_or_create(str(tmp_path / "peer")).key

    # 3-arg add should raise SystemExit
    with pytest.raises(SystemExit):
        cli.main(["peer", "add", "198.51.100.7:47102", peer, "31337"])

    # Save config with legacy peer_ids
    saved = {**cli.load_config(), "peer_ids": {peer: 5}}
    with open(cli.CONFIG, "w") as f:
        json.dump(saved, f)

    # 2-arg add should succeed and remove peer_ids
    cli.main(["peer", "add", "198.51.100.7:47102", peer])
    reloaded = cli.load_config()
    assert "peer_ids" not in reloaded

    # peer list output should contain no " id "
    capsys.readouterr()
    cli.main(["peer", "list"])
    out = capsys.readouterr().out
    assert " id " not in out

    # brahma/cli.py text contains `peer_ids` only on the cfg.pop line
    cli_py = (Path(__file__).parent.parent / "brahma" / "cli.py").read_text()
    lines_with_peer_ids = [line for line in cli_py.splitlines() if "peer_ids" in line]
    assert len(lines_with_peer_ids) == 1
    assert "cfg.pop" in lines_with_peer_ids[0]
