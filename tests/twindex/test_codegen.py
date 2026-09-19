"""Behavioral golden tests: compile a fixture, exec it, compare against a hand-written equivalent.

String-diffing the generated source would be too brittle (ruff formatting,
temp-name choices), so equivalence is checked by *running* both the
generated and the hand-written model and comparing outputs.
"""

# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    DistributionIndex,
    Evaluation,
    Functor,
    Index,
    Model,
    NumpyBackend,
    Scenario,
    TimeseriesIndex,
    config,
    define,
    expose,
    functions,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.engine.frontend import graph  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402

_FIXTURES = Path(__file__).parent / "fixtures"


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


# ---------------------------------------------------------------------------
# routing_model.twx — construction-time @config branching
# ---------------------------------------------------------------------------


@define("Routing")
class _HandWrittenRoutingModel(Model):
    """Transcribed verbatim from the @config docstring example (contracts.py)."""

    @inputs
    class Inputs:
        demand: Index

    @config
    class Config:
        policy: str = "shortest_path"

    @outputs
    class Outputs:
        cost: Index

    def compute(self, inputs: Inputs, *, config: Config) -> Outputs:
        cost = Index("cost", inputs.demand * (2.0 if config.policy == "shortest_path" else 1.0))
        return _HandWrittenRoutingModel.Outputs(cost=cost)


@pytest.mark.parametrize("policy", ["shortest_path", "other"])
def test_routing_model_matches_hand_written_equivalent(policy: str):
    """Twindex's if/else over @config compiles to the same result as the hand-written branch."""
    generated_source = compile_source((_FIXTURES / "routing_model.twx").read_text())
    RoutingModel = _exec_module(generated_source)["RoutingModel"]

    demand = Index("demand", 10.0)
    generated = RoutingModel(inputs=RoutingModel.Inputs(demand=demand), config=RoutingModel.Config(policy=policy))
    hand_written = _HandWrittenRoutingModel(
        inputs=_HandWrittenRoutingModel.Inputs(demand=demand),
        config=_HandWrittenRoutingModel.Config(policy=policy),
    )

    generated_result = Evaluation(Scenario(generated)).evaluate()
    hand_written_result = Evaluation(Scenario(hand_written)).evaluate()
    assert generated_result[generated.outputs.cost] == hand_written_result[hand_written.outputs.cost]


# ---------------------------------------------------------------------------
# traffic_model.twx — the `call` function-call escape hatch
# ---------------------------------------------------------------------------


def _ts_solve_double(ts: np.ndarray) -> np.ndarray:
    return ts * 2


@define("Traffic")
class _HandWrittenTrafficModel(Model):
    """Transcribed from the @functions docstring example (contracts.py), targeting @define."""

    @inputs
    class Inputs:
        ts_inflow: TimeseriesIndex
        ts_starting: TimeseriesIndex

    @functions
    class Functions:
        ts_solve: Functor

    @outputs
    class Outputs:
        traffic: TimeseriesIndex

    def compute(self, inputs: Inputs, *, fns: Functions) -> Outputs:
        traffic = TimeseriesIndex("traffic", graph.function_call("ts_solve", inputs.ts_inflow + inputs.ts_starting))
        return _HandWrittenTrafficModel.Outputs(traffic=traffic)


def test_traffic_model_matches_hand_written_equivalent():
    """Twindex's `call` primitive compiles to the same graph.function_call() wiring."""
    generated_source = compile_source((_FIXTURES / "traffic_model.twx").read_text())
    TrafficModel = _exec_module(generated_source)["TrafficModel"]

    ts_inflow = TimeseriesIndex("ts_inflow", np.array([1.0, 2.0, 3.0]))
    ts_starting = TimeseriesIndex("ts_starting", np.array([0.5, 0.5, 0.5]))
    functor = NumpyBackend.adapt(_ts_solve_double)

    generated = TrafficModel(
        inputs=TrafficModel.Inputs(ts_inflow=ts_inflow, ts_starting=ts_starting),
        fns=TrafficModel.Functions(ts_solve=functor),
    )
    hand_written = _HandWrittenTrafficModel(
        inputs=_HandWrittenTrafficModel.Inputs(ts_inflow=ts_inflow, ts_starting=ts_starting),
        fns=_HandWrittenTrafficModel.Functions(ts_solve=functor),
    )

    generated_result = Evaluation(Scenario(generated)).evaluate(functions={"ts_solve": functor})
    hand_written_result = Evaluation(Scenario(hand_written)).evaluate(functions={"ts_solve": functor})
    np.testing.assert_allclose(
        generated_result[generated.outputs.traffic], hand_written_result[hand_written.outputs.traffic]
    )


def test_generated_functions_class_rejects_an_undeclared_functor():
    """Generated `@functions` classes use `extra="forbid"` — Twindex's `functions:` block is exhaustive."""
    generated_source = compile_source((_FIXTURES / "traffic_model.twx").read_text())
    TrafficModel = _exec_module(generated_source)["TrafficModel"]

    with pytest.raises(TypeError):
        TrafficModel.Functions(ts_solve=NumpyBackend.adapt(_ts_solve_double), not_declared=lambda x: x)


# ---------------------------------------------------------------------------
# inflow_smoke.twx — fixed-size unrolling, sum(...), piecewise
# ---------------------------------------------------------------------------


@define("InflowSmokeHandWritten")
class _HandWrittenInflowSmoke(Model):
    """Hand-written equivalent of the trimmed InflowModel-shaped smoke fixture."""

    @inputs
    class Inputs:
        i_p_cost: list[Index]
        euro_class_split: list[Index]
        i_p_fraction_exempted: Index
        i_b_p50_cost: DistributionIndex
        ts_inflow: TimeseriesIndex
        ts: TimeseriesIndex
        i_p_start_time: Index
        i_p_end_time: Index

    @outputs
    class Outputs:
        avg_cost: Index
        fraction_rigid: Index
        modified_inflow: Index

    @expose
    class Expose:
        i_fraction_rigid_euro: list[Index]

    def compute(self, inputs: Inputs) -> tuple[Outputs, Expose]:
        avg_cost = Index(
            "avg_cost",
            inputs.i_p_cost[0] * inputs.euro_class_split[0]
            + inputs.i_p_cost[1] * inputs.euro_class_split[1]
            + inputs.i_p_cost[2] * inputs.euro_class_split[2],
        )
        i_fraction_rigid_euro = [
            Index(
                f"i_fraction_rigid_euro_{e}",
                (1 - inputs.i_p_fraction_exempted) * graph.exp(inputs.i_p_cost[e] / inputs.i_b_p50_cost),
            )
            for e in range(3)
        ]
        fraction_rigid = Index(
            "fraction_rigid",
            i_fraction_rigid_euro[0] * inputs.euro_class_split[0]
            + i_fraction_rigid_euro[1] * inputs.euro_class_split[1]
            + i_fraction_rigid_euro[2] * inputs.euro_class_split[2],
        )
        modified_inflow = Index(
            "modified_inflow",
            graph.piecewise(
                (
                    inputs.i_p_fraction_exempted * inputs.ts_inflow,
                    (inputs.ts >= inputs.i_p_start_time) & (inputs.ts <= inputs.i_p_end_time),
                ),
                (inputs.ts_inflow, True),
            ),
        )
        return (
            _HandWrittenInflowSmoke.Outputs(
                avg_cost=avg_cost, fraction_rigid=fraction_rigid, modified_inflow=modified_inflow
            ),
            _HandWrittenInflowSmoke.Expose(i_fraction_rigid_euro=i_fraction_rigid_euro),
        )


def _make_inflow_inputs(cls):
    return cls(
        i_p_cost=[Index("c0", 1.0), Index("c1", 2.0), Index("c2", 3.0)],
        euro_class_split=[Index("s0", 0.2), Index("s1", 0.3), Index("s2", 0.5)],
        i_p_fraction_exempted=Index("exempt", 0.1),
        i_b_p50_cost=Index("p50", 5.0),
        ts_inflow=TimeseriesIndex("ts_inflow", np.array([10.0, 20.0, 30.0])),
        ts=TimeseriesIndex("ts", np.array([0.0, 1.0, 2.0])),
        i_p_start_time=Index("start", 0.5),
        i_p_end_time=Index("end", 1.5),
    )


def test_inflow_smoke_matches_hand_written_equivalent():
    """Unrolled Index[N] fields, sum(...), and piecewise all compile to equivalent numeric output."""
    generated_source = compile_source((_FIXTURES / "inflow_smoke.twx").read_text())
    InflowSmoke = _exec_module(generated_source)["InflowSmoke"]

    generated = InflowSmoke(inputs=_make_inflow_inputs(InflowSmoke.Inputs))
    hand_written = _HandWrittenInflowSmoke(inputs=_make_inflow_inputs(_HandWrittenInflowSmoke.Inputs))

    generated_result = Evaluation(Scenario(generated)).evaluate()
    hand_written_result = Evaluation(Scenario(hand_written)).evaluate()

    assert generated_result[generated.outputs.avg_cost] == hand_written_result[hand_written.outputs.avg_cost]
    assert (
        generated_result[generated.outputs.fraction_rigid] == hand_written_result[hand_written.outputs.fraction_rigid]
    )
    np.testing.assert_allclose(
        [generated_result[idx] for idx in generated.expose.i_fraction_rigid_euro],
        [hand_written_result[idx] for idx in hand_written.expose.i_fraction_rigid_euro],
    )
    np.testing.assert_allclose(
        generated_result[generated.outputs.modified_inflow], hand_written_result[hand_written.outputs.modified_inflow]
    )


def test_generated_source_is_ruff_format_clean():
    """Generated source needs no further reformatting — codegen already piped it through ruff format."""
    import subprocess

    source = compile_source((_FIXTURES / "routing_model.twx").read_text())
    proc = subprocess.run(["ruff", "format", "--diff", "-"], input=source, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout
    assert proc.stdout == ""
