# SPDX-License-Identifier: AGPL-3.0-only
"""Fixes from the 19 November re-audit: Explorer escaping and member records, the capacity an
untrusted peer may claim, calls without a session that never send, replayed beacons, and the
prompt reader's limits. (Replayed beacons: native/dataplane/tests/membership.rs.)"""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace


from brahma import config
from brahma import membership as federation
from brahma.node import ShardNode

MARKUP = '<img src=x onerror="alert(1)">'


def test_explorer_escapes_the_host_and_board_of_an_expert():
    src = (Path(__file__).resolve().parent.parent / "native/dataplane/src/pages/explore.html").read_text()
    line = next(l for l in src.splitlines() if "board ${" in l)
    assert "${hh==null?'?':esc(nodeName(hh))}" in line and "${esc(bb??'?')}" in line
    # no other value from /api/state or a trace reaches innerHTML unescaped on that line
    assert not re.search(r"\$\{(hh|bb)\?\?|\$\{nodeName", line)


def test_member_records_are_cleaned_before_anything_reads_them():
    m = federation.clean_member({"node_id": 7, "board": MARKUP, "tier": MARKUP, "zone": MARKUP,
                                 "host": MARKUP, "capacity": 1e9, "key": "k"})
    assert m["board"] == config.INTERNET_BOARD and m["tier"] == "mid"
    assert m["zone"] is None and m["host"] is None
    assert m["capacity"] == federation.MAX_CAPACITY
    ok = federation.clean_member({"board": 2, "tier": "high", "zone": "us-east-1a", "host": "10.0.0.2",
                                  "capacity": 4.0})
    assert (ok["board"], ok["tier"], ok["zone"], ok["host"], ok["capacity"]) == (2, "high", "us-east-1a",
                                                                                "10.0.0.2", 4.0)
    for cap in (float("inf"), float("nan"), 0, -1, "x", None):
        assert federation.clean_member({"board": 1, "capacity": cap}) is None
    assert federation.clean_member({"board": True, "capacity": 1.0})["board"] == config.INTERNET_BOARD
    assert federation.clean_member("not a record") is None


# A peer's record cannot carry markup in tier or zone: federation.rs member_info
# (native/dataplane/tests/federation.rs).


def _node(capacity=1.0, members=None, federated=None, trusted=()):
    return SimpleNamespace(capacity=capacity, members=members or {}, federated=federated or {},
                           trust=SimpleNamespace(keys=lambda: set(trusted)))


def test_an_untrusted_peer_weighs_no_more_than_the_owners_largest_machine():
    node = _node(1.0, members={1: {"board": 1, "capacity": 1.0}, 2: {"board": 1, "capacity": 4.0},
                               9: {"board": config.INTERNET_BOARD, "capacity": 900.0}})
    info = {"key": "stranger", "capacity": 1000.0}
    ShardNode._bound_capacity(node, info)
    assert info["capacity"] == 4.0 and info["claimed_capacity"] == 1000.0   # 900 on board 99 doesn't count
    small = {"key": "stranger", "capacity": 0.5}
    ShardNode._bound_capacity(node, small)
    assert small == {"key": "stranger", "capacity": 0.5}                     # an honest claim is kept as is
    node = _node(1.0, federated={8: {"key": "friend", "capacity": 24.5}}, trusted={"friend"})
    info = {"key": "stranger", "capacity": 1000.0}
    ShardNode._bound_capacity(node, info)
    assert info["capacity"] == 24.5                                          # a trusted peer's size counts
