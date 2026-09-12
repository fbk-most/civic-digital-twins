"""Acceptance tests: compile the real, unelided target models, not trimmed fixtures.

test_codegen.py's golden tests compare against small hand-transcribed models.
These tests go one step further and compare against the actual
``TrafficModel``/``InflowModel`` classes as they exist in
``examples/mobility_bologna/bologna_model.py`` — same field names, same
formulas, same real input data — so a change to codegen that happens to keep
the small fixtures passing but drifts from a real production model is still
caught here.
"""

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mobility_bologna.bologna_data import vehicle_inflow, vehicle_starting
from mobility_bologna.bologna_model import InflowModel, TrafficModel, _ts_solve

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Index, NumpyBackend, Scenario, TimeseriesIndex  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402

_FIXTURES = Path(__file__).parent / "fixtures"


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


# ---------------------------------------------------------------------------
# bologna_traffic_model.twx vs. the real TrafficModel
# ---------------------------------------------------------------------------


def test_traffic_model_matches_the_real_bologna_model() -> None:
    """Twindex's `.sum()` and two `call`s reproduce the real TrafficModel's ratios/totals."""
    generated_source = compile_source((_FIXTURES / "bologna_traffic_model.twx").read_text())
    GeneratedTrafficModel = _exec_module(generated_source)["BolognaTrafficModel"]

    ts_inflow = TimeseriesIndex("inflow", vehicle_inflow)
    ts_starting = TimeseriesIndex("starting", vehicle_starting)
    modified_inflow = TimeseriesIndex("modified inflow", vehicle_inflow * 0.9)
    modified_starting = TimeseriesIndex("modified starting", vehicle_starting * 0.9)
    functor = NumpyBackend.adapt(_ts_solve)

    generated = GeneratedTrafficModel(
        inputs=GeneratedTrafficModel.Inputs(
            ts_inflow=ts_inflow,
            ts_starting=ts_starting,
            modified_inflow=modified_inflow,
            modified_starting=modified_starting,
        ),
        fns=GeneratedTrafficModel.Functions(ts_solve=functor),
    )
    real = TrafficModel(
        inputs=TrafficModel.Inputs(
            ts_inflow=ts_inflow,
            ts_starting=ts_starting,
            modified_inflow=modified_inflow,
            modified_starting=modified_starting,
        ),
        fns=TrafficModel.Functions(ts_solve=functor),
    )

    generated_result = Evaluation(Scenario(generated)).evaluate(functions={"ts_solve": functor})
    real_result = Evaluation(Scenario(real)).evaluate(functions={"ts_solve": functor})

    for field in (
        "traffic",
        "modified_traffic",
        "total_modified_traffic",
        "inflow_ratio",
        "starting_ratio",
        "traffic_ratio",
    ):
        np.testing.assert_allclose(
            generated_result[getattr(generated.outputs, field)], real_result[getattr(real.outputs, field)]
        )


# ---------------------------------------------------------------------------
# bologna_inflow_model.twx vs. the real InflowModel
# ---------------------------------------------------------------------------


def _make_inflow_inputs(cls):
    ts = TimeseriesIndex(
        "time range",
        np.array(
            [
                (t - pd.Timestamp("00:00:00")).total_seconds()
                for t in pd.date_range(start="00:00:00", periods=12 * 24, freq="5min")
            ]
        ),
    )
    return cls(
        ts_inflow=TimeseriesIndex("inflow", vehicle_inflow),
        ts_starting=TimeseriesIndex("starting", vehicle_starting),
        ts=ts,
        i_p_start_time=Index("start time", (pd.Timestamp("07:30:00") - pd.Timestamp("00:00:00")).total_seconds()),
        i_p_end_time=Index("end time", (pd.Timestamp("19:30:00") - pd.Timestamp("00:00:00")).total_seconds()),
        i_p_cost=[Index(f"cost euro {e}", 5.00 - e * 0.25) for e in range(7)],
        i_p_fraction_exempted=Index("exempted vehicles %", 0.15),
        # A concrete value, not stats.uniform's real DistributionIndex: Evaluation()
        # with no ensemble requires every abstract (distribution-backed) index to be
        # covered by an ensemble/parameters, which is beside the point of this test —
        # it's checking codegen fidelity, not distribution sampling.
        i_b_p50_cost=Index("cost 50% threshold", 5.5),
        i_b_p50_anticipating=Index("anticipation 50% likelihood", 0.5),
        i_b_p50_anticipation=Index("anticipation distribution 50% threshold", 0.25),
        i_b_p50_postponing=Index("postponement 50% likelihood", 0.8),
        i_b_p50_postponement=Index("postponement distribution 50% threshold", 0.50),
        i_b_starting_modified_factor=Index("starting modified factor", 1.00),
    )


_INFLOW_OUTPUTS = (
    "modified_inflow",
    "modified_starting",
    "total_base_inflow",
    "total_modified_inflow",
    "fraction_rigid",
    "number_paying",
    "total_paying",
    "avg_cost",
    "total_paid",
    "total_shifted",
)
_INFLOW_EXPOSE = (
    "i_delta_from_start",
    "i_fraction_anticipating",
    "i_number_anticipating",
    "i_delta_to_end",
    "i_fraction_postponing",
    "i_number_postponing",
    "i_total_anticipating",
    "i_total_postponing",
    "i_delta_before_start",
    "i_number_anticipated",
    "i_delta_after_end",
    "i_number_postponed",
    "i_number_shifted",
    "i_total_anticipated",
    "i_total_postponed",
)


def test_inflow_model_matches_the_real_bologna_model() -> None:
    """Twindex's literal constant tables/piecewise/`.sum()` reproduce InflowModel exactly."""
    generated_source = compile_source((_FIXTURES / "bologna_inflow_model.twx").read_text())
    GeneratedInflowModel = _exec_module(generated_source)["BolognaInflowModel"]

    generated = GeneratedInflowModel(inputs=_make_inflow_inputs(GeneratedInflowModel.Inputs))
    real = InflowModel(inputs=_make_inflow_inputs(InflowModel.Inputs))

    generated_result = Evaluation(Scenario(generated)).evaluate()
    real_result = Evaluation(Scenario(real)).evaluate()

    for field in _INFLOW_OUTPUTS:
        np.testing.assert_allclose(
            generated_result[getattr(generated.outputs, field)], real_result[getattr(real.outputs, field)]
        )
    np.testing.assert_allclose(
        [generated_result[idx] for idx in generated.outputs.modified_euro_class_split],
        [real_result[idx] for idx in real.outputs.modified_euro_class_split],
    )
    for field in _INFLOW_EXPOSE:
        np.testing.assert_allclose(
            generated_result[getattr(generated.expose, field)], real_result[getattr(real.expose, field)]
        )
    np.testing.assert_allclose(
        [generated_result[idx] for idx in generated.expose.i_fraction_rigid_euro],
        [real_result[idx] for idx in real.expose.i_fraction_rigid_euro],
    )
