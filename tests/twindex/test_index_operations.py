"""Tests for every GenericIndex reduction/axis-op postfix method, along the built-in `time` axis."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Scenario, TimeseriesIndex  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402

_VALUES = np.array([1.0, 2.0, 3.0])


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def _make_model(method_call: str, result_type: str) -> type:
    source = (
        "model M:\n"
        "    inputs:\n        ts: Timeseries\n"
        f"    outputs:\n        result: {result_type}\n"
        f"    compute:\n        outputs.result = inputs.ts.{method_call}\n"
    )
    return _exec_module(compile_source(source))["M"]


@pytest.mark.parametrize(
    "method,expected",
    [
        ("sum(axis=axes.time)", np.sum(_VALUES)),
        ("mean(axis=axes.time)", np.mean(_VALUES)),
        ("min(axis=axes.time)", np.min(_VALUES)),
        ("max(axis=axes.time)", np.max(_VALUES)),
        ("std(axis=axes.time)", np.std(_VALUES)),
        ("var(axis=axes.time)", np.var(_VALUES)),
        ("median(axis=axes.time)", np.median(_VALUES)),
        ("prod(axis=axes.time)", np.prod(_VALUES)),
        ("any(axis=axes.time)", np.any(_VALUES)),
        ("all(axis=axes.time)", np.all(_VALUES)),
        ("count_nonzero(axis=axes.time)", np.count_nonzero(_VALUES)),
        ("quantile(0.5, axis=axes.time)", np.quantile(_VALUES, 0.5)),
    ],
)
def test_reduction_methods_match_numpy(method, expected):
    """Every GenericIndex reduction postfix method compiles and matches its numpy equivalent."""
    M = _make_model(method, "Index")
    m = M(inputs=M.Inputs(ts=TimeseriesIndex("ts", _VALUES)))
    result = Evaluation(Scenario(m)).evaluate()
    np.testing.assert_allclose(result[m.outputs.result], expected)


@pytest.mark.parametrize(
    "method,expected",
    [
        ("shift(axis=axes.time)", np.array([0.0, 1.0, 2.0])),
        ("roll(axis=axes.time)", np.array([3.0, 1.0, 2.0])),
        ("diff(axis=axes.time)", np.array([1.0, 1.0, 1.0])),
        ("cumulative(axis=axes.time)", np.array([1.0, 3.0, 6.0])),
    ],
)
def test_axis_op_methods_match_expected_arrays(method, expected):
    """Every GenericIndex per-axis shape-preserving postfix method compiles and matches expected output."""
    M = _make_model(method, "Timeseries")
    m = M(inputs=M.Inputs(ts=TimeseriesIndex("ts", _VALUES)))
    result = Evaluation(Scenario(m)).evaluate()
    np.testing.assert_allclose(result[m.outputs.result], expected)
