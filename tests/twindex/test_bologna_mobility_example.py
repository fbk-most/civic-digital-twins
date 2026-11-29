"""The Bologna Mobility example: a single-scenario Twindex model, evaluated as-is and what-if.

``fixtures/bologna_mobility_reference.csv`` holds reference KPIs computed with
the original Python model, for the as-is and for what-if scenarios covering
both modal-shift and both induced-demand options.
"""

# SPDX-License-Identifier: Apache-2.0

import csv
from pathlib import Path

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


_REFERENCE = Path(__file__).parent / "fixtures" / "bologna_mobility_reference.csv"
_SERIES = ("inflow", "traffic", "emissions")
_SCALARS = (
    "avg_cost",
    "total_paid",
    "total_inflow",
    "max_traffic",
    "total_emissions",
    "total_paying",
    "total_time_shifted",
    "total_mode_shifted",
    "total_lost",
    "total_time_shifted_inside",
    "total_mode_shifted_inside",
    "total_lost_inside",
)
# scenario name in the reference file -> what_if_model keyword arguments
_WHAT_IF = {
    "tpm/none": {"modal_shift": "tpm", "induced_demand": "none"},
    "tpm/elem_relief": {"modal_shift": "tpm", "induced_demand": "elem_relief"},
    "no/none": {"modal_shift": "no", "induced_demand": "none"},
    "no/elem_relief": {"modal_shift": "no", "induced_demand": "elem_relief"},
    "tpm/elem_relief/p50_induced_demand=1000": {
        "modal_shift": "tpm",
        "induced_demand": "elem_relief",
        "behaviour": {"p50_induced_demand": 1000.0},
    },
}


def _reference(scenario: str) -> dict[str, np.ndarray]:
    """Read *scenario*'s columns from the reference file, one value per fixed cost threshold."""
    with _REFERENCE.open() as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith("#")) if r["scenario"] == scenario]
    assert [float(r["p50_cost"]) for r in rows] == list(_P50_COST)
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0] if key != "scenario"}


def _kpis(model, result) -> dict[str, np.ndarray]:
    """Compute the reference file's columns from *result*, one value per fixed cost threshold."""
    kpis = {}
    for name in _SERIES:
        q = np.broadcast_to(
            np.squeeze(np.asarray(result[getattr(model.outputs, name)], dtype=float)), (len(_P50_COST), 288)
        )
        kpis[f"{name}_sum"] = q.sum(axis=1)
        kpis[f"{name}_max"] = q.max(axis=1)
        kpis[f"{name}_moment"] = (np.arange(288) / 288 * q).sum(axis=1)
    for name in _SCALARS:
        kpis[name] = np.broadcast_to(
            np.squeeze(np.asarray(result[getattr(model.outputs, name)], dtype=float)), len(_P50_COST)
        )
    return kpis


def _assert_matches_reference(model, result, scenario: str) -> None:
    reference = _reference(scenario)
    for key, value in _kpis(model, result).items():
        np.testing.assert_allclose(value, reference[key], rtol=1e-9, atol=1e-9, err_msg=f"{scenario}: {key}")


@pytest.fixture(scope="module")
def as_is_evaluation():
    """Evaluate the as-is once; every what-if takes its traffic as reference."""
    as_is = bologna.as_is_model()
    return as_is, _evaluate(as_is)


def test_as_is_matches_reference(as_is_evaluation):
    """The as-is outputs are the original model's baseline outputs."""
    as_is, as_is_result = as_is_evaluation
    _assert_matches_reference(as_is, as_is_result, "as-is")


@pytest.mark.parametrize("scenario", list(_WHAT_IF))
def test_what_if_matches_reference(as_is_evaluation, scenario):
    """Each what-if, fed with the as-is traffic, reproduces the original model's policy outputs."""
    as_is, as_is_result = as_is_evaluation
    reference_traffic = as_is_result.expected(as_is.outputs.traffic).values[0]
    what_if = bologna.what_if_model(**_WHAT_IF[scenario], reference_traffic=reference_traffic)
    _assert_matches_reference(what_if, _evaluate(what_if), scenario)
