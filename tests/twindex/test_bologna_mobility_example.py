"""The Bologna Mobility example: a single-scenario Twindex model, evaluated as-is and what-if."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from bologna_mobility_twindex import model as bologna  # noqa: E402

from civic_digital_twins.dt_model import DomainAxis, Evaluation, Scenario  # noqa: E402

_P50_COST = np.array([4.5, 6.0, 9.0])  # fixed values of the one random input


def _evaluate(model):
    return Evaluation(Scenario(model)).evaluate(
        parameters={model.inputs.i_b_p50_cost: _P50_COST}, functions=bologna.FUNCTIONS
    )


def test_declared_axes_sort_before_time():
    """The numpy functions see time as the last dimension only while every other axis name sorts before it."""
    axes = [v for v in bologna.model_module().values() if isinstance(v, DomainAxis) and v.name != "time"]
    assert axes
    assert all(axis.name < "time" for axis in axes)


def test_as_is_has_no_behavioural_response():
    """With everyone exempted and no charge nobody pays, shifts or is lost, whatever the cost threshold."""
    as_is = bologna.as_is_model()
    result = _evaluate(as_is)
    for field in ("total_paying", "total_paid", "total_time_shifted", "total_mode_shifted", "total_lost"):
        np.testing.assert_array_equal(result[getattr(as_is.outputs, field)], 0.0)
    total_inflow = np.asarray(result[as_is.outputs.total_inflow])
    assert np.ptp(total_inflow) == 0.0


@pytest.mark.parametrize("induced_demand", ["none", "elem_relief"])
def test_what_if_reduces_inflow_and_collects_fees(induced_demand):
    """The default charge lowers the daily inflow and collects fees; induced demand needs the as-is traffic."""
    as_is = bologna.as_is_model()
    as_is_result = _evaluate(as_is)
    # one row per fixed cost threshold, all equal: the as-is does not depend on it
    reference = as_is_result.expected(as_is.outputs.traffic).values[0]
    what_if = bologna.what_if_model(induced_demand=induced_demand, reference_traffic=reference)
    result = _evaluate(what_if)
    assert np.all(result[what_if.outputs.total_inflow] < as_is_result.expected(as_is.outputs.total_inflow).values)
    assert np.all(result[what_if.outputs.total_paying] > 0)


def test_induced_demand_without_reference_traffic_is_rejected():
    """Induced demand compares with the as-is traffic, which must be supplied."""
    with pytest.raises(ValueError, match="needs reference_traffic"):
        bologna.what_if_model(induced_demand="elem_relief")
