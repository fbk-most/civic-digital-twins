"""Evaluation of functions declaring an axis signature (input_axes / output_axes)."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import Evaluation, Index, Model, Scenario, define, inputs, outputs
from civic_digital_twins.dt_model.axes import TIME_AXIS, DomainAxis, SequenceType
from civic_digital_twins.dt_model.engine.frontend import graph
from civic_digital_twins.dt_model.engine.numpybackend.executor import InvalidFunctionResult, NumpyBackend
from civic_digital_twins.dt_model.model.index import ConstIndex, GenericIndex

# Unsigned function calls warn that their axes are inferred; that is not under test here.
pytestmark = pytest.mark.filterwarnings("ignore::civic_digital_twins.dt_model.AxesInferenceWarning")

# "time" sorts before "zone": the evaluation lays its DOMAIN block out as (time, zone).
ZONE = DomainAxis("zone")
INFLOW = np.arange(12.0).reshape(3, 4)  # (zone, time)


@define("Holder")
class _Holder(Model):
    @inputs
    class Inputs:
        indexes: list[GenericIndex]

    @outputs
    class Outputs:
        pass

    def compute(self, inputs: Inputs) -> Outputs:
        return _Holder.Outputs()


def _evaluate(*indexes: GenericIndex, nodes=None, **kwargs):
    model = _Holder(inputs=_Holder.Inputs(indexes=list(indexes)))
    return Evaluation(Scenario(model)).evaluate(nodes, **kwargs)


def _call(name, fn, *args, at_build=True, **declared):
    """Return (index, functor) for a function_call of *fn* on *args*, declared with *declared*."""
    functor = NumpyBackend.adapt(fn, **declared)
    node = graph.function_call(name, *(a.node for a in args), functor=functor if at_build else None)
    return Index(name, node), functor


def test_arguments_arrive_in_the_declared_order():
    """With input_axes=((zone, time),), axis=-1 is time whatever the evaluation's layout."""
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    peak, fn = _call("peak", lambda v: v.max(axis=-1), inflow, input_axes=((ZONE, TIME_AXIS),), output_axes=(ZONE,))
    result = _evaluate(inflow, peak, functions={"peak": fn})
    np.testing.assert_array_equal(result.expected(peak).values, INFLOW.max(axis=1))


def test_leading_dimensions_come_first():
    """A parameter sweep adds a leading dimension; the declared axes stay last."""
    seen = []

    def peak(v):
        seen.append(v.shape)
        return v.max(axis=-1)

    scale = Index("scale", 1.0)
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    scaled = Index("scaled", scale * inflow, axes=(ZONE, TIME_AXIS))
    result_index, fn = _call("peak", peak, scaled, input_axes=((ZONE, TIME_AXIS),), output_axes=(ZONE,))
    result = _evaluate(scale, inflow, scaled, result_index, functions={"peak": fn}, parameters={scale: [1.0, 2.0]})
    assert seen == [(2, 3, 4)]
    np.testing.assert_array_equal(result.expected(result_index).values, [INFLOW.max(axis=1), 2 * INFLOW.max(axis=1)])


def test_axes_an_argument_does_not_carry_are_removed():
    """An argument over time alone, in a (time, zone) evaluation, arrives as (time,)."""
    seen = []
    series = ConstIndex("series", np.arange(4.0), axes=(TIME_AXIS,))
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    total, fn = _call(
        "total", lambda s: seen.append(s.shape) or s.sum(), series, input_axes=((TIME_AXIS,),), output_axes=()
    )
    result = _evaluate(series, inflow, total, functions={"total": fn})
    assert seen == [(4,)]
    assert result.expected(total).values == 6.0


def test_declared_axes_arrive_at_full_length():
    """A value stored at size 1 along a declared axis arrives at the axis's length."""
    flat = Index("flat", ConstIndex("c", 2.0).node.broadcast(ZONE), axes=(ZONE,))
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    echo, fn = _call("echo", lambda v: v.copy(), flat, input_axes=((ZONE,),))
    result = _evaluate(flat, inflow, echo, functions={"echo": fn})
    np.testing.assert_array_equal(result.expected(echo).values, [2.0, 2.0, 2.0])


def test_output_axis_only_the_function_produces_uses_its_declared_length():
    """An axis carried only by a function's result has the length it declares, whatever is evaluated."""
    target = DomainAxis("target", type=SequenceType(length=3))
    weights = ConstIndex("weights", np.ones(5), axes=(DomainAxis("link"),))
    dist, fn = _call(
        "dist",
        lambda w: np.full((3, 3), w.sum()),
        weights,
        input_axes=((DomainAxis("link"),),),
        output_axes=(ZONE, target),
    )
    zone_values = ConstIndex("zones", np.zeros(3), axes=(ZONE,))
    result = _evaluate(weights, zone_values, dist, nodes=[dist, zone_values], functions={"dist": fn})
    np.testing.assert_array_equal(result.expected(dist).values, np.full((3, 3), 5.0))


def test_result_disagreeing_with_an_axis_length_raises():
    """A declared result of the wrong length raises, naming the function and the axis."""
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    bad, fn = _call(
        "bad", lambda v: np.zeros(v.shape[:-2] + (5,)), inflow, input_axes=((ZONE, TIME_AXIS),), output_axes=(ZONE,)
    )
    with pytest.raises(
        InvalidFunctionResult, match=r"'bad' returned shape \(5,\) .* 5 along 'zone', whose length is 3"
    ):
        _evaluate(inflow, bad, functions={"bad": fn})


def test_signature_declared_at_evaluation_only_applies():
    """A signature on the functor passed at evaluation applies when the graph was built without one."""
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    peak, fn = _call(
        "peak",
        lambda v: v.max(axis=-1, keepdims=True),
        inflow,
        at_build=False,
        input_axes=((ZONE, TIME_AXIS),),
        output_axes=(ZONE, TIME_AXIS),
    )
    result = _evaluate(inflow, peak, functions={"peak": fn})
    np.testing.assert_array_equal(result.expected(peak).values[0], INFLOW.max(axis=1))


def test_signature_at_evaluation_adding_axes_raises():
    """A signature declared only at evaluation cannot add axes the graph was not built for."""
    inflow = ConstIndex("inflow", INFLOW[:, 0], axes=(ZONE,))
    spread, fn = _call(
        "spread",
        lambda v: v[:, None] * np.ones(4),
        inflow,
        at_build=False,
        input_axes=((ZONE,),),
        output_axes=(ZONE, TIME_AXIS),
    )
    series = ConstIndex("series", np.zeros(4), axes=(TIME_AXIS,))
    with pytest.raises(ValueError, match=r"declares output_axes=\(zone, time\), but the graph was built for \(zone,\)"):
        _evaluate(inflow, series, spread, functions={"spread": fn})


def test_signatures_at_build_and_evaluation_must_agree():
    """A functor at evaluation declaring another signature than the one the graph was built with raises."""
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    peak, _ = _call("peak", lambda v: v.max(axis=-1), inflow, input_axes=((ZONE, TIME_AXIS),), output_axes=(ZONE,))
    other = NumpyBackend.adapt(lambda v: v.max(axis=-1), input_axes=((TIME_AXIS, ZONE),), output_axes=(TIME_AXIS,))
    with pytest.raises(ValueError, match=r"'peak' declares the signature .* but the graph was built for"):
        _evaluate(inflow, peak, functions={"peak": other})


def test_unsigned_result_with_extra_dimensions_raises():
    """An unsigned function returning more leading dimensions than its arguments have raises."""
    inflow = ConstIndex("inflow", INFLOW, axes=(ZONE, TIME_AXIS))
    call = Index("grow", graph.function_call("grow", inflow.node))
    with pytest.raises(InvalidFunctionResult, match=r"'grow' returned shape \(2, 4, 3\), which has the dimensions"):
        _evaluate(inflow, call, functions={"grow": NumpyBackend.adapt(lambda v: np.stack([v, v]))})
