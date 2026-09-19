"""Tests for GenericIndex reduction/axis-op postfix methods beyond `.sum()` (already covered elsewhere)."""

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
        ("sum()", np.sum(_VALUES)),
        ("mean()", np.mean(_VALUES)),
        ("min()", np.min(_VALUES)),
        ("max()", np.max(_VALUES)),
        ("std()", np.std(_VALUES)),
        ("var()", np.var(_VALUES)),
        ("median()", np.median(_VALUES)),
        ("prod()", np.prod(_VALUES)),
        ("any()", np.any(_VALUES)),
        ("all()", np.all(_VALUES)),
        ("count_nonzero()", np.count_nonzero(_VALUES)),
        ("quantile(0.5)", np.quantile(_VALUES, 0.5)),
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
        ("shift()", np.array([0.0, 1.0, 2.0])),
        ("roll()", np.array([3.0, 1.0, 2.0])),
        ("diff()", np.array([1.0, 1.0, 1.0])),
        ("cumulative()", np.array([1.0, 3.0, 6.0])),
    ],
)
def test_axis_op_methods_match_expected_arrays(method, expected):
    """Every GenericIndex per-axis shape-preserving postfix method compiles and matches expected output."""
    M = _make_model(method, "Timeseries")
    m = M(inputs=M.Inputs(ts=TimeseriesIndex("ts", _VALUES)))
    result = Evaluation(Scenario(m)).evaluate()
    np.testing.assert_allclose(result[m.outputs.result], expected)
