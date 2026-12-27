# SPDX-License-Identifier: AGPL-3.0-only
"""Two rules from the latency spec (architecture/latency-prefill-spec.md, rules 1 and 3):

* a prompt pass (prefill) never reaches an untrusted host, in any privacy mode (privacy.py,
  "Prompt passes"), and a vertex owner, which computes the prompt and keeps its K/V, is never
  untrusted;
* a decode step never sends an expert across a WAN link, layer by layer (--decode-wan never):
  an expert with no copy in the token node's zone runs on the token node.
"""
import types

from brahma.node import ShardNode

from test_privacy import MeshStub

# -- decode steps never cross a WAN link ----------------------------------------------------------

def _wan_stub(hosts, rtts: dict, hosting, threshold=5.0, decode_wan="never"):
    """Every member trusted; `rtts` makes some of them federated peers (a key and a round trip)."""
    node = MeshStub(hosts, untrusted=set(), hosting=hosting)
    for h, ms in rtts.items():
        node.members[h].update(key=f"{h:064x}", rtt_ms=ms)
    node.trust._member_trusted = lambda nid, m, keys: True
    node.cfg.zone_rtt_ms, node.cfg.decode_wan = threshold, decode_wan
    node.crosses_wan = types.MethodType(ShardNode.crosses_wan, node)
    return node


def test_crosses_wan_is_a_federated_peer_past_the_zone_round_trip():
    node = _wan_stub([1, 2, 3, 4, 5], {3: 2.0, 4: 40.0, 5: None}, {})
    assert not node.crosses_wan(1)                     # this node
    assert not node.crosses_wan(2)                     # a LAN member
    assert not node.crosses_wan(3)                     # federated, 2 ms: same zone
    assert node.crosses_wan(4)                         # federated, 40 ms
    assert node.crosses_wan(5)                         # federated, never measured
    assert not node.crosses_wan(99)                    # unknown: no record to route to anyway
    node.cfg.zone_rtt_ms = 50.0
    assert not node.crosses_wan(4)
