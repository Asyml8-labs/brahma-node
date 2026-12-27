# SPDX-License-Identifier: AGPL-3.0-only
"""Routing statistics on the node (_native.RoutingStats; the recorder, its bounded memory, sampled
top-k sets and export are tested in native/dataplane/tests/routestats_recorder.rs): which models
record."""
from types import SimpleNamespace

import numpy as np
import torch

from brahma._native import RoutingStats


def test_the_recorder_takes_tensors_arrays_and_lists():
    st = RoutingStats(3, 4, seed=0)
    for ids in (torch.tensor([[0, 1], [0, 2]]), np.array([[0, 1], [0, 2]], dtype=np.int32), [[0, 1], [0, 2]],
                torch.tensor([[0, 1, 0, 2]]).view(2, 2).t().contiguous().t()):       # a strided view too
        rec = st.recorder()
        rec.on_layer(0, ids)
        rec.on_layer(2, [3, 1] if isinstance(ids, list) else torch.tensor([[3, 1], [3, 0]]))
        rec.done()
    st.flush()
    # three passes of two tokens; the list pass had a one-token layer 2: another shape, not recorded
    assert st.seen == 6 and st.summary()["on"] and st.summary()["cross_layer"]
    d = st.export()
    assert d["act"][0][:3] == [6.0, 3.0, 3.0] and d["layers"] == 3 and set(d["edges"]) == {"0", "2"}
    assert RoutingStats(3, 4, enabled=False).recorder() is None


def test_routestats_off_dense_router_and_full_top_k_are_not_recorded():
    from brahma.node import make_routestats
    on = SimpleNamespace(routing_stats="on", routing_stats_mb=32.0)
    moe = SimpleNamespace(layers=4, experts_per_layer=8, top_k=2)
    assert make_routestats(moe, on) is not None
    assert make_routestats(moe, SimpleNamespace(routing_stats="off")) is None
    dense = SimpleNamespace(layers=4, experts_per_layer=8, top_k=8, arch=SimpleNamespace(router="dense"))
    assert make_routestats(dense, on) is None
    assert make_routestats(SimpleNamespace(layers=4, experts_per_layer=8, top_k=8), on) is None

