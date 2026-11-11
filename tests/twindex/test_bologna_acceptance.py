"""Acceptance tests: compile the real, unelided target models, not trimmed fixtures.

test_codegen.py's golden tests compare against small hand-transcribed models.
These tests go one step further and compare against the actual
``TrafficModel``/``InflowModel`` classes as they exist in
``examples/mobility_bologna/bologna_model.py`` — same field names, same
formulas, same real input data — so a change to codegen that happens to keep
the small fixtures passing but drifts from a real production model is still
caught here.

Two more models check the axis features on the same real data: the inflow
model rewritten over a Euro-class set axis is compared with its unrolled
``Index[7]`` version, and an inflow split over a zone x time shape is
compared with the equivalent numpy computation.
"""

# SPDX-License-Identifier: Apache-2.0

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mobility_bologna.bologna_data import euro_class_split, vehicle_inflow, vehicle_starting
from mobility_bologna.bologna_model import BolognaModel, InflowModel, TrafficModel, _ts_solve

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    TIME_AXIS,
    ConstIndex,
    Evaluation,
    Index,
    NumpyBackend,
    Scenario,
    TimeseriesIndex,
)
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
    """Twindex's `.sum(axis=axes.time)` and two `call`s reproduce the real TrafficModel's ratios/totals."""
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


def _inflow_input_values() -> dict:
    ts = TimeseriesIndex(
        "time range",
        np.array(
            [
                (t - pd.Timestamp("00:00:00")).total_seconds()
                for t in pd.date_range(start="00:00:00", periods=12 * 24, freq="5min")
            ]
        ),
    )
    return dict(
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


def _make_inflow_inputs(cls):
    return cls(**_inflow_input_values())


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
    """Twindex's literal constant tables/piecewise/`.sum(axis=axes.time)` reproduce InflowModel exactly."""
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


# ---------------------------------------------------------------------------
# bologna_inflow_euro_model.twx (a Euro-class set axis) vs. the unrolled model
# ---------------------------------------------------------------------------


def test_inflow_model_over_a_euro_axis_matches_the_unrolled_model() -> None:
    """Indexes over a `euro` set axis, reduced along it, reproduce the Index[7] lists and unrolled loops."""
    unrolled_module = _exec_module(compile_source((_FIXTURES / "bologna_inflow_model.twx").read_text()))
    euro_module = _exec_module(compile_source((_FIXTURES / "bologna_inflow_euro_model.twx").read_text()))
    UnrolledModel, EuroModel = unrolled_module["BolognaInflowModel"], euro_module["BolognaInflowEuroModel"]
    euro = euro_module["EURO_AXIS"]
    assert euro.type.labels == tuple(euro_class_split)

    values = _inflow_input_values()
    euro_values = {
        **values,
        "i_p_cost": Index("cost", np.array([5.00 - e * 0.25 for e in range(7)]), axes=(euro,)),
        "euro_class_split": ConstIndex("euro class split", np.array(list(euro_class_split.values())), axes=(euro,)),
    }
    unrolled = UnrolledModel(inputs=UnrolledModel.Inputs(**values))
    over_euro = EuroModel(inputs=EuroModel.Inputs(**euro_values))

    unrolled_result = Evaluation(Scenario(unrolled)).evaluate()
    euro_result = Evaluation(Scenario(over_euro)).evaluate()

    def euro_values_of(index):
        return euro_result.expected(index).values

    def unrolled_values_of(index):
        return unrolled_result.expected(index).values

    for field in _INFLOW_OUTPUTS:
        np.testing.assert_allclose(
            euro_values_of(getattr(over_euro.outputs, field)), unrolled_values_of(getattr(unrolled.outputs, field))
        )
    for field in _INFLOW_EXPOSE:
        np.testing.assert_allclose(
            euro_values_of(getattr(over_euro.expose, field)), unrolled_values_of(getattr(unrolled.expose, field))
        )
    for per_class, elements in (
        (over_euro.outputs.modified_euro_class_split, unrolled.outputs.modified_euro_class_split),
        (over_euro.expose.i_fraction_rigid_euro, unrolled.expose.i_fraction_rigid_euro),
    ):
        np.testing.assert_allclose(euro_values_of(per_class), [unrolled_values_of(idx) for idx in elements])


# ---------------------------------------------------------------------------
# bologna_zones_model.twx (a zone x time shape) vs. numpy
# ---------------------------------------------------------------------------


def test_zones_model_over_a_zone_time_shape_matches_numpy() -> None:
    """The real inflow, split across zones in a zone x time shape, reduces along each axis like numpy."""
    module = _exec_module(compile_source((_FIXTURES / "bologna_zones_model.twx").read_text()))
    ZonesModel, zone = module["BolognaZonesModel"], module["ZONE_AXIS"]

    values = _inflow_input_values()
    share = np.array([0.5, 0.3, 0.2])
    rigid = np.array([0.6, 0.8, 0.9])
    model = ZonesModel(
        inputs=ZonesModel.Inputs(
            ts=values["ts"],
            ts_inflow=values["ts_inflow"],
            i_p_start_time=values["i_p_start_time"],
            i_p_end_time=values["i_p_end_time"],
            zone_share=ConstIndex("zone share", share, axes=(zone,)),
            zone_fraction_rigid=Index("zone fraction rigid", rigid, axes=(zone,)),
        )
    )
    result = Evaluation(Scenario(model)).evaluate()

    seconds = np.arange(12 * 24) * 300.0  # the 5-minute steps of values["ts"]
    in_window = (seconds >= 7.5 * 3600) & (seconds <= 19.5 * 3600)
    zone_inflow = share[:, None] * vehicle_inflow[None, :]
    modified = np.where(in_window[None, :], rigid[:, None] * zone_inflow, zone_inflow)

    def values_of(index, *axes):
        return result.expected(index, axes=axes).values if axes else result.expected(index).values

    np.testing.assert_allclose(values_of(model.outputs.zone_inflow, zone, TIME_AXIS), zone_inflow)
    np.testing.assert_allclose(values_of(model.outputs.modified_zone_inflow, zone, TIME_AXIS), modified)
    np.testing.assert_allclose(values_of(model.outputs.zone_total), zone_inflow.sum(axis=1))
    np.testing.assert_allclose(values_of(model.outputs.modified_zone_total), modified.sum(axis=1))
    np.testing.assert_allclose(values_of(model.outputs.busiest_zone_inflow), modified.max(axis=0))
    np.testing.assert_allclose(values_of(model.outputs.total_modified_inflow), modified.sum())


# ---------------------------------------------------------------------------
# bologna_composite.twx vs. the real BolognaModel
# ---------------------------------------------------------------------------

# The real BolognaModel builds `ts`/`ts_inflow`/`ts_starting` inside its own
# compute() from a pandas date range and the raw bologna_data arrays — date
# arithmetic Twindex has no expressions for, and arrays far too large to
# inline as literals. bologna_composite.twx instead declares them as
# ordinary Const-wrapped inputs (a model-designer choice Twindex already
# supports for external data); this test builds the identical values the
# real class would have built internally and feeds them to both sides, so
# the comparison still checks the wiring/formulas, not this one gap.
_COMPOSITE_OUTPUTS = (
    "total_base_inflow",
    "total_modified_inflow",
    "total_shifted",
    "total_paying",
    "avg_cost",
    "total_paid",
    "total_emissions",
    "total_modified_emissions",
)
_COMPOSITE_EXPOSE = ("ts_inflow", "modified_inflow", "traffic", "modified_traffic", "emissions", "modified_emissions")


def test_bologna_composite_matches_the_real_bologna_model() -> None:
    """Twindex's multi-model files and SubModel(...) wiring reproduce BolognaModel's InflowModel->Traffic->Emissions."""
    generated_source = compile_source((_FIXTURES / "bologna_composite.twx").read_text())
    GeneratedComposite = _exec_module(generated_source)["BolognaComposite"]

    ts = TimeseriesIndex(
        "time range",
        np.array(
            [
                (t - pd.Timestamp("00:00:00")).total_seconds()
                for t in pd.date_range(start="00:00:00", periods=12 * 24, freq="5min")
            ]
        ),
    )
    ts_inflow = TimeseriesIndex("inflow", vehicle_inflow)
    ts_starting = TimeseriesIndex("starting", vehicle_starting)
    functor = NumpyBackend.adapt(_ts_solve)

    # Same concrete-value substitution for i_b_p50_cost as the leaf-model
    # acceptance tests above: a real DistributionIndex needs an ensemble to
    # evaluate, which is beside the point of a codegen-fidelity check.
    real_inputs = dataclasses.replace(BolognaModel.default_inputs(), i_b_p50_cost=Index("cost 50% threshold", 5.5))

    generated = GeneratedComposite(
        inputs=GeneratedComposite.Inputs(
            ts=ts,
            ts_inflow=ts_inflow,
            ts_starting=ts_starting,
            i_p_start_time=real_inputs.i_p_start_time,
            i_p_end_time=real_inputs.i_p_end_time,
            i_p_cost=real_inputs.i_p_cost,
            i_p_fraction_exempted=real_inputs.i_p_fraction_exempted,
            i_b_p50_cost=real_inputs.i_b_p50_cost,
            i_b_p50_anticipating=real_inputs.i_b_p50_anticipating,
            i_b_p50_anticipation=real_inputs.i_b_p50_anticipation,
            i_b_p50_postponing=real_inputs.i_b_p50_postponing,
            i_b_p50_postponement=real_inputs.i_b_p50_postponement,
            i_b_starting_modified_factor=real_inputs.i_b_starting_modified_factor,
        ),
        fns=GeneratedComposite.Functions(ts_solve=functor),
    )
    real = BolognaModel(inputs=real_inputs, fns=BolognaModel.Functions(ts_solve=functor))

    generated_result = Evaluation(Scenario(generated)).evaluate(functions={"ts_solve": functor})
    real_result = Evaluation(Scenario(real)).evaluate(functions={"ts_solve": functor})

    for field in _COMPOSITE_OUTPUTS:
        np.testing.assert_allclose(
            generated_result[getattr(generated.outputs, field)], real_result[getattr(real.outputs, field)]
        )
    for field in _COMPOSITE_EXPOSE:
        np.testing.assert_allclose(
            generated_result[getattr(generated.expose, field)], real_result[getattr(real.expose, field)]
        )
