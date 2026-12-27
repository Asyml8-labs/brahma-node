# SPDX-License-Identifier: AGPL-3.0-only
"""The learned path-latency model at the node: trained from the Router's own call latencies and pushed
into it (brahma._native.NetTwin), and what routing and hedging do with it. The model itself (topology,
accuracy guard, gating, trust) is native/dataplane/src/nettwin.rs (its tests)."""
import random

from brahma import _native
from brahma.hedging import Hedger
from brahma.node import ShardNode
from brahma.routing import RoutingClient


def mesh(groups=4, per=10, seed=7, frac=0.6):
    """A LAN mesh whose true call latency is a sum over links (this node's switch, a trunk per other
    board, a slower access link on low-capacity hosts), `frac` of it called by node 0's Router."""
    rng = random.Random(seed)
    sw = {g: rng.uniform(0.3, 1.5) for g in range(groups)}
    trunk = {g: rng.uniform(2, 25) for g in range(1, groups)}
    members, truth, nid = {0: {"board": 1, "capacity": 1.0}}, {}, 1
    for g in range(groups):
        for _ in range(per):
            cap = rng.choice([0.22, 1.0, 4.0])
            members[nid] = {"board": g + 1, "capacity": cap}
            truth[nid] = (0.2 + sw[0] + 0.3 + 1.2 / cap + (trunk[g] + sw[g] if g else 0.0)) * rng.uniform(0.9, 1.1)
            nid += 1
    ids = sorted(truth)
    rng.shuffle(ids)
    measured = set(ids[:int(len(ids) * frac)])
    rc = RoutingClient(0)
    for h in measured:
        for _ in range(6):
            rc.observe_call(h, truth[h])
    return members, truth, rc, measured


class _Node:
    """The ShardNode methods that train and publish the model, on a plain object (no sockets)."""
    _sync_twin = ShardNode._sync_twin

    def __init__(self, members, routing, mode="on"):
        self.node_id, self.members, self.routing = 0, members, routing
        self.twin = _native.NetTwin(mode, 1)


def test_the_node_trains_from_its_router_and_routes_with_the_predictions():
    members, truth, rc, measured = mesh()
    node = _Node(members, rc)
    for _ in range(10):
        assert node.twin.train(0, members, rc)
    node._sync_twin()
    assert node.twin.active and node.twin.stats()["rounds"] == 10
    un = sorted(h for h in truth if h not in measured)
    errs = sorted(abs(rc.twin_prior(h)[0] - truth[h]) / truth[h] for h in un)
    assert errs[len(errs) // 2] < 0.25
    assert rc.twin_prior(un[0]) == node.twin.predict(un[0])
    node.twin.mode = "off"                       # the model not in use: routing back on its constants
    node._sync_twin()
    assert rc.twin_prior(un[0]) is None


def test_a_small_mesh_trains_nothing_in_auto():
    members, _, rc, _ = mesh(groups=2, per=5)
    node = _Node(members, rc, mode="auto")
    assert not node.twin.wanted(len(members)) and _native.NETTWIN_MIN_NODES == 24
    assert not node.twin.train(0, members, rc)
    node._sync_twin()
    assert not node.twin.active and node.twin.rounds == 0 and rc.twin_prior(1) is None


def test_routing_uses_lan_latency_when_given_and_constants_otherwise():
    rc = RoutingClient(1)
    rc.set_hosts([(n, 1 if n < 5 else 2, 1.0, None, True, None, 0, 1.0, False) for n in (1, 2, 3, 6)])
    rc.set_twin(True, [(2, 1.0, 0.0), (3, 30.0, 0.0)])
    assert rc.link_penalty(2) == 1.0           # fast: never below the same-board constant
    assert rc.link_penalty(3) == 12.0          # 30 ms x RTT_PENALTY_PER_MS
    assert rc.link_penalty(6) == 4.0           # nothing known: inter-board constant
    rc.set_twin(True, [(3, float("nan"), 0.0)])
    assert rc.link_penalty(3) == 1.0           # garbage: constants
    rc.set_twin(False, [(3, 30.0, 0.0)])
    assert rc.link_penalty(3) == 1.0           # model not in use: constants
    for _ in range(5):
        rc.observe_call(3, 50.0)
    rc.set_twin(True, [(3, 30.0, 0.0)])
    assert rc.link_penalty(3) == 20.0          # this node's own live estimate comes first


def test_hedger_uses_the_prediction_only_until_it_has_a_reply_history():
    rc = RoutingClient(0)
    h = Hedger(min_ms=2.0, router=rc)
    assert h.deadline_ms(7) is None
    rc.set_twin(True, [(7, 10.0, 1.5)])
    assert h.deadline_ms(7) == 13.0 and h.deadline_ms(8) is None
    h.observe(7, 40.0)
    ms, jitter = h.reply(7)
    assert h.deadline_ms(7) == ms + 2 * jitter == 80.0  # its own history wins
    assert h.stats()["prior_deadlines"] == 1
    rc.set_twin(False, [(8, 10.0, 1.5)])
    assert h.deadline_ms(8) is None                     # the model not in use: no prediction
