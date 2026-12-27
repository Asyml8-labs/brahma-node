# SPDX-License-Identifier: AGPL-3.0-only
"""Two-level placement on links that change: link watching (linkwatch.py), the layer-to-zone plan
following the link factors (the front's policy: native/dataplane/tests/placement.rs has the plan's
own link, RAM and encoding-class tests), and the coordinator's zone moves (graph_plan level 1)."""
import json
import random



# -- outputs: a layer moved between zones gives the same text ---------------------------------------

def test_call_latency_floor_ignores_queueing_but_follows_the_link():
    from brahma.routing import RoutingClient
    live = RoutingClient(1)
    rng = random.Random(5)
    for i in range(300):                         # 3 ms link, calls queue up to +30 ms under load
        live._advance(0.1)
        live.observe_call(7, 3.0 + (rng.random() ** 3) * 30)
    assert live.floor(7) < 3.5 < live.estimate(7)
    for i in range(300, 600):                    # the link itself slows to 12 ms
        live._advance(0.1)
        live.observe_call(7, 12.0 + (rng.random() ** 3) * 30)
    assert 12.0 <= live.floor(7) < 13.0
