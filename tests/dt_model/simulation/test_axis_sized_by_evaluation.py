"""group_sum, take and positions on a generic axis: the evaluation gives its length and labels."""

# SPDX-License-Identifier: Apache-2.0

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
NODE = DomainAxis("node", type=SetType())  # as a reusable model declares it
LABELLED = DomainAxis("node", type=SetType(labels=LABELS))  # as the data declares it
EDGE = DomainAxis("edge", type=SetType(length=3))
FLOW = np.array([10.0, 20.0, 5.0])
TARGET = np.array(["b", "c", "b"])
INFLOW = np.array([0.0, 15.0, 20.0, 0.0])


@define("SizedHolder")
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


def _evaluate(*indexes: GenericIndex, **kwargs):
    scenario = Scenario(_Holder(inputs=_Holder.Inputs(indexes=list(indexes))))
    ensemble = kwargs.pop("ensemble", None)
    if ensemble is not None:
        kwargs["ensemble"] = ensemble(scenario)
    return Evaluation(scenario).evaluate(**kwargs)


def _data():
    """Return a value over the labelled axis, as a model's input data would carry it."""
    return ConstIndex("capacity", np.array([1.0, 2.0, 3.0, 4.0]), axes=(LABELLED,))


class TestGroupSum:
    """group_sum onto a generic axis."""

    def test_label_codes_give_the_same_result_as_the_labelled_axis(self):
        """With the data carrying the labels, a generic axis gives what the labelled one gives."""
        flow = ConstIndex("flow", FLOW, axes=(EDGE,))
        target = ConstIndex("target", TARGET, axes=(EDGE,))
        generic = Index("generic", flow.group_sum(target, axis=NODE))
        labelled = Index("labelled", flow.group_sum(target, axis=LABELLED))
        assert generic.output_axes == (NODE,)
        result = _evaluate(_data(), flow, target, generic, labelled)
        np.testing.assert_array_equal(result.expected(generic).values, INFLOW)
        np.testing.assert_array_equal(result.expected(generic).values, result.expected(labelled).values)
        assert float(result.expected(generic).sel(node="c").values) == 20.0

    def test_integer_codes_with_a_sized_axis_elsewhere(self):
        """Integer codes on a generic axis whose length another value declares."""
        flow = ConstIndex("flow", FLOW, axes=(EDGE,))
        target = ConstIndex("target", np.array([1, 2, 1]), axes=(EDGE,))
        inflow = Index("inflow", flow.group_sum(target, axis=NODE))
        sized = ConstIndex("sized", np.zeros(4), axes=(DomainAxis("node", type=SetType(length=4)),))
        np.testing.assert_array_equal(_evaluate(sized, flow, target, inflow).expected(inflow).values, INFLOW)

    def test_no_value_declares_the_length(self):
        """Neither the axis passed nor any value sizes the axis: ValueError at evaluation."""
        flow = ConstIndex("flow", FLOW, axes=(EDGE,))
        target = ConstIndex("target", np.array([1, 2, 1]), axes=(EDGE,))
        inflow = Index("inflow", flow.group_sum(target, axis=NODE))
        with pytest.raises(ValueError, match=r"DOMAIN axis 'node' has no length: .* group_sum or positions"):
            _evaluate(flow, target, inflow)

    def test_codes_sampled_per_ensemble_member(self):
        """Integer codes drawn per sample, onto a generic axis another value sizes: each member counts its own."""
        target = DistributionIndex("target", stats.randint, {"low": 0, "high": 4}, axes=(EDGE,), shape=(3,))
        inflow = Index("inflow", graph.group_sum(1, target, NODE))
        sized = ConstIndex("sized", np.zeros(4), axes=(DomainAxis("node", type=SetType(length=4)),))
        result = _evaluate(
            sized, target, inflow, ensemble=lambda s: DistributionEnsemble(s, size=6, rng=np.random.default_rng(1))
        )
        codes = result.samples(target, axes=("_ensemble", "edge")).values.astype(int)
        counts = result.samples(inflow, axes=("_ensemble", "node")).values
        np.testing.assert_array_equal(counts, (codes[:, :, None] == np.arange(4)).sum(axis=1))

    def test_unknown_constant_label_raises_at_evaluation(self):
        """On a generic axis a constant label code is checked by the evaluation's labels."""
        flow = ConstIndex("flow", FLOW, axes=(EDGE,))
        target = ConstIndex("target", np.array(["b", "z", "b"]), axes=(EDGE,))
        inflow = Index("inflow", flow.group_sum(target, axis=NODE))
        with pytest.raises(ValueError, match=r"group_sum: codes \['z'\] are not labels of axis 'node'"):
            _evaluate(_data(), flow, target, inflow)

    def test_length_passed_disagreeing_with_the_data(self):
        """An axis passed with a length other than the data's raises at evaluation."""
        flow = ConstIndex("flow", FLOW, axes=(EDGE,))
        target = ConstIndex("target", np.array([1, 2, 1]), axes=(EDGE,))
        inflow = Index("inflow", flow.group_sum(target, axis=DomainAxis("node", type=SetType(length=3))))
        with pytest.raises(ValueError, match=r"length 4 against length 3"):
            _evaluate(_data(), flow, target, inflow)


class TestPositions:
    """graph.positions(axis) in models."""

    def test_value_and_dtype(self):
        """0 to n-1 over the axis, integers, at the length the data gives."""
        position = Index("position", graph.positions(NODE))
        values = _evaluate(_data(), position).expected(position).values
        np.testing.assert_array_equal(values, [0, 1, 2, 3])
        assert values.dtype.kind == "i"

    def test_label_codes_to_positions(self):
        """Take on positions turns each entity's label code into a position."""
        target = ConstIndex("target", TARGET, axes=(EDGE,))
        position = Index("position", graph.positions(NODE).take(target, axis=NODE))
        np.testing.assert_array_equal(_evaluate(_data(), target, position).expected(position).values, [1, 2, 1])

    def test_constant_across_the_ensemble(self):
        """In an ensemble evaluation, every member sees the same positions."""
        noise = DistributionIndex("noise", stats.norm, {"loc": 0.0, "scale": 1.0})
        position = Index("position", graph.positions(NODE))
        shifted = Index("shifted", position + noise)
        result = _evaluate(
            _data(),
            noise,
            position,
            shifted,
            ensemble=lambda s: DistributionEnsemble(s, size=3, rng=np.random.default_rng(0)),
        )
        np.testing.assert_array_equal(result.expected(position).values, [0, 1, 2, 3])

    def test_no_value_declares_the_length(self):
        """Without a length for the axis, ValueError at evaluation."""
        position = Index("position", graph.positions(NODE))
        with pytest.raises(ValueError, match=r"DOMAIN axis 'node' has no length"):
            _evaluate(position)


class TestEvaluatingSomeOutputs:
    """An evaluation of some outputs uses every declaration the model makes of an axis."""

    def test_labels_from_a_value_the_output_does_not_depend_on(self):
        """Evaluating only positions or group_sum still finds the labels another value of the model declares."""
        target = ConstIndex("target", TARGET, axes=(EDGE,))
        position = Index("position", graph.positions(NODE).take(target, axis=NODE))
        count = Index("count", graph.group_sum(1, target, NODE))
        scenario = Scenario(_Holder(inputs=_Holder.Inputs(indexes=[_data(), target, position, count])))
        np.testing.assert_array_equal(Evaluation(scenario).evaluate([position]).expected(position).values, [1, 2, 1])
        np.testing.assert_array_equal(Evaluation(scenario).evaluate([count]).expected(count).values, [0, 2, 1, 0])

    def test_integer_codes_on_a_generic_table_the_model_labels(self):
        """Once a value of the model labels the axis, codes are labels: integer codes raise, in any evaluation."""
        table = ConstIndex("table", np.array([1.0, 2.0, 3.0, 4.0]), axes=(NODE,))
        codes = ConstIndex("codes", np.array([1, 2, 1]), axes=(EDGE,))
        looked_up = Index("looked up", table.take(codes, axis=NODE))
        scenario = Scenario(_Holder(inputs=_Holder.Inputs(indexes=[_data(), table, codes, looked_up])))
        nodes_options: tuple[list[GenericIndex] | None, ...] = (None, [looked_up])
        for nodes in nodes_options:
            with pytest.raises(ValueError, match=r"take: axis 'node' declares labels .* so its codes are labels"):
                Evaluation(scenario).evaluate(nodes)
