# SPDX-License-Identifier: AGPL-3.0-only
"""scripts/apple_graphs.py: the graph for Apple's GPU answers as the published one does."""
import sys
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import apple_graphs  # noqa: E402


def model(nodes, shape, consts):
    graph = helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.array(v, np.int64), k) for k, v in consts.items()])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_six_dimensions_become_five_with_the_same_answer():
    m = model([helper.make_node("Unsqueeze", ["x", "two"], ["wide"]),
               helper.make_node("Add", ["wide", "wide"], ["sum"]),
               helper.make_node("Transpose", ["sum"], ["turned"], perm=[0, 3, 1, 2, 5, 4]),
               helper.make_node("Slice", ["turned", "zero", "one", "last"], ["cut"]),
               helper.make_node("Squeeze", ["cut", "last"], ["y"])],
              [1, 2, 3, 4, 5], {"zero": [0], "one": [1], "two": [2], "last": [-1]})
    x = np.random.default_rng(0).random((1, 2, 3, 4, 5), np.float32)
    want = ReferenceEvaluator(m).run(None, {"x": x})[0]
    made = apple_graphs.fit(m)
    assert max(len(s) for s in apple_graphs.Graph(made).shape.values()) == 5
    np.testing.assert_array_equal(ReferenceEvaluator(made).run(None, {"x": x})[0], want)


@pytest.mark.parametrize("op", ["Squeeze", "Unsqueeze", "Slice"])
def test_the_first_of_six_dimensions_is_refused(op):
    more = ["zero", "one", "zero"] if op == "Slice" else ["zero"]
    m = model([helper.make_node(op, ["x", *more], ["y"])], [2, 3, 4, 5, 6] if op == "Unsqueeze" else [1, 2, 3, 4, 5, 6],
              {"zero": [0], "one": [1]})
    with pytest.raises(SystemExit, match="first of six"):
        apple_graphs.fit(m)
