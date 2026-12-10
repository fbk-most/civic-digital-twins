"""group_sum in models: per-entity values added up into the members of a declared axis."""

# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pytest
from scipy import stats

from civic_digital_twins.dt_model import (
    ConstIndex,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    GenericIndex,
    Index,
    Model,
    Scenario,
    define,
    graph,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.axes import DomainAxis, SetType

LABELS = ("a", "b", "c", "d")
NODE = DomainAxis("node", type=SetType(labels=LABELS))
EDGE = DomainAxis("edge", type=SetType(length=3))
MODE = DomainAxis("mode", type=SetType(labels=("car", "bike")))
TARGET = np.array(["b", "c", "b"])
FLOW = np.array([[10.0, 1.0], [20.0, 2.0], [5.0, 3.0]])
# Inflow per node (rows) and mode (columns): a and d receive nothing.
INFLOW = np.array([[0.0, 0.0], [15.0, 4.0], [20.0, 2.0], [0.0, 0.0]])


@define("GroupSumHolder")
class _Holder(Model):
    """Model wrapping an arbitrary list of indexes."""

    @inputs
    class Inputs:
        indexes: list[GenericIndex]

    @outputs
    class Outputs:
        pass

    def compute(self, inputs: Inputs) -> Outputs:
        """Expose nothing; the indexes are reached through the model."""
        return _Holder.Outputs()


def _model(*indexes: GenericIndex) -> Model:
    return _Holder(inputs=_Holder.Inputs(indexes=list(indexes)))


def _inputs():
    target = ConstIndex("target", TARGET, axes=(EDGE,))
    flow = ConstIndex("flow", FLOW, axes=(EDGE, MODE))
    return target, flow


def test_sum_equals_the_one_hot_sum():
    """The group sum gives what the one-hot product summed over the entities gives."""
    target, flow = _inputs()
    one_hot = ConstIndex("one hot", (TARGET[:, None] == np.array(LABELS)[None, :]).astype(float), axes=(EDGE, NODE))
    by_group = Index("by group", flow.group_sum(target, axis=NODE), axes=(NODE, MODE))
    by_sum = Index("by sum", (one_hot * flow).sum(axis=EDGE), axes=(NODE, MODE))
    result = Evaluation(Scenario(_model(target, flow, one_hot, by_group, by_sum))).evaluate()
    np.testing.assert_array_equal(result.expected(by_group, axes=("node", "mode")).values, INFLOW)
    np.testing.assert_array_equal(
        result.expected(by_group, axes=("node", "mode")).values, result.expected(by_sum, axes=("node", "mode")).values
    )


def test_take_then_group_sum():
    """Take reads a node value onto each edge; group_sum adds edge values back into the nodes."""
    target, _ = _inputs()
    weight = ConstIndex("weight", np.array([1.0, 2.0, 3.0, 4.0]), axes=(NODE,))
    on_edges = Index("on edges", weight.take(target, axis=NODE), axes=(EDGE,))
    back = Index("back", on_edges.group_sum(target, axis=NODE), axes=(NODE,))
    result = Evaluation(Scenario(_model(target, weight, on_edges, back))).evaluate()
    np.testing.assert_array_equal(result.expected(back).values, [0.0, 4.0, 3.0, 0.0])


def test_count_and_inferred_axes_without_warning():
    """graph.group_sum(1, codes, axis) counts the entities per member; the axes are inferred without a warning."""
    target, _ = _inputs()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        count = Index("count", graph.group_sum(1, target, NODE))
    assert count.output_axes == (NODE,)
    result = Evaluation(Scenario(_model(target, count))).evaluate()
    np.testing.assert_array_equal(result.expected(count).values, [0, 2, 1, 0])


def test_codes_over_two_axes():
    """Codes varying along the edges and the modes, added up along the edges only: the result keeps the modes."""
    flow = ConstIndex("flow", FLOW, axes=(EDGE, MODE))
    target = ConstIndex("target", np.array([["b", "a"], ["c", "a"], ["b", "d"]]), axes=(EDGE, MODE))
    inflow = Index("inflow", flow.group_sum(target, axis=NODE, over=EDGE), axes=(NODE, MODE))
    result = Evaluation(Scenario(_model(flow, target, inflow))).evaluate()
    expected = np.array([[0.0, 3.0], [15.0, 0.0], [20.0, 0.0], [0.0, 3.0]])
    np.testing.assert_array_equal(result.expected(inflow, axes=("node", "mode")).values, expected)


def test_uncertain_values():
    """Flows sampled per edge: each ensemble member adds up its own sample."""
    target, _ = _inputs()
    flow = DistributionIndex("flow", stats.uniform, {"loc": 0.0, "scale": 1.0}, axes=(EDGE,), shape=(3,))
    inflow = Index("inflow", flow.group_sum(target, axis=NODE), axes=(NODE,))
    scenario = Scenario(_model(target, flow, inflow))
    result = Evaluation(scenario).evaluate(
        ensemble=DistributionEnsemble(scenario, size=5, rng=np.random.default_rng(0))
    )
    flows = result.samples(flow, axes=("_ensemble", "edge")).values
    inflows = result.samples(inflow, axes=("_ensemble", "node")).values
    np.testing.assert_allclose(inflows[:, 1], flows[:, 0] + flows[:, 2])
    np.testing.assert_allclose(inflows[:, 2], flows[:, 1])
    np.testing.assert_array_equal(inflows[:, [0, 3]], 0.0)


def test_codes_depending_on_a_parameter():
    """Codes computed from a swept parameter are checked and added up in each parameter slice."""
    target, flow = _inputs()
    factor = Index("factor", None)
    all_d = ConstIndex("all d", np.full(3, "d"), axes=(EDGE,))
    routed = Index("routed", graph.where(factor > 1.5, all_d, target), axes=(EDGE,))
    inflow = Index("inflow", flow.group_sum(routed, axis=NODE), axes=(NODE, MODE))
    result = Evaluation(Scenario(_model(target, flow, factor, all_d, routed, inflow))).evaluate(
        parameters={factor: np.array([1.0, 2.0])}
    )
    values = result.expected(inflow, axes=("factor", "node", "mode")).values
    np.testing.assert_array_equal(values[0], INFLOW)
    np.testing.assert_array_equal(values[1][3], FLOW.sum(axis=0))


def test_invalid_codes_raise_when_evaluated():
    """Codes that are not constant are checked during the evaluation."""
    target, flow = _inputs()
    factor = Index("factor", None)
    unknown = ConstIndex("unknown", np.full(3, "z"), axes=(EDGE,))
    routed = Index("routed", graph.where(factor > 1.5, unknown, target), axes=(EDGE,))
    inflow = Index("inflow", flow.group_sum(routed, axis=NODE), axes=(NODE, MODE))
    with pytest.raises(ValueError, match=r"group_sum: codes \['z'\] are not labels of axis 'node'"):
        Evaluation(Scenario(_model(target, flow, factor, unknown, routed, inflow))).evaluate(
            parameters={factor: np.array([1.0, 2.0])}
        )


def test_no_entities():
    """With no edges, every node gets 0."""
    none = DomainAxis("edge", type=SetType(length=0))
    target = ConstIndex("target", np.array([], dtype=str), axes=(none,))
    flow = ConstIndex("flow", np.array([]), axes=(none,))
    inflow = Index("inflow", flow.group_sum(target, axis=NODE), axes=(NODE,))
    result = Evaluation(Scenario(_model(target, flow, inflow))).evaluate()
    np.testing.assert_array_equal(result.expected(inflow).values, np.zeros(4))
