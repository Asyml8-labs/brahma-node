# SPDX-License-Identifier: AGPL-3.0-only
"""Writes step.onnx, the model tests/run.rs runs (python make.py; needs the onnx package)."""
import os

from onnx import TensorProto as T
from onnx import checker, helper, save

# A decoder step in miniature: a cache that grows by one row per run, a switch, and one output per
# element type the crate reads.
graph = helper.make_graph(
    [helper.make_node("Concat", ["past", "row"], ["present"], axis=1),
     helper.make_node("ReduceSum", ["present", "axes"], ["sum"], keepdims=0),
     helper.make_node("Neg", ["sum"], ["negative"]),
     helper.make_node("Where", ["flip", "negative", "sum"], ["total"]),
     helper.make_node("Cast", ["total"], ["half"], to=T.FLOAT16),
     helper.make_node("Cast", ["total"], ["whole"], to=T.INT64),
     helper.make_node("Greater", ["total", "zero"], ["positive"])],
    "step",
    [helper.make_tensor_value_info("past", T.FLOAT, [1, "n", 2]),
     helper.make_tensor_value_info("row", T.FLOAT, [1, 1, 2]),
     helper.make_tensor_value_info("flip", T.BOOL, [])],
    [helper.make_tensor_value_info("present", T.FLOAT, [1, "m", 2]),
     helper.make_tensor_value_info("total", T.FLOAT, [1]),
     helper.make_tensor_value_info("half", T.FLOAT16, [1]),
     helper.make_tensor_value_info("whole", T.INT64, [1]),
     helper.make_tensor_value_info("positive", T.BOOL, [1])],
    [helper.make_tensor("axes", T.INT64, [2], [1, 2]), helper.make_tensor("zero", T.FLOAT, [], [0.0])])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
# ReduceSum takes its axes as an input from opset 13.
checker.check_model(model)
save(model, os.path.join(os.path.dirname(os.path.abspath(__file__)), "step.onnx"))
