"""Reductions and per-axis operators name their axis: ``x.sum(axis=axes.zone)``.

Behavioral cases exec the generated module and compare against numpy,
on fields, expressions and scratch locals alike; error cases check the
compile-time diagnostics.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import TIME_AXIS, Evaluation, Index, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_GRID = np.arange(12.0).reshape(3, 4)  # (zone=3, time=4)


def _evaluate(compute: str, *, outputs: str = "b: Index") -> np.ndarray:
    """Compile a one-input model over (zone, time) with *compute*, evaluate it, return output ``b``."""
    source = (
        "axis zone: Set(length=3)\n"
        "model M:\n"
        "    inputs:\n        a: Index<zone, time>\n"
        f"    outputs:\n        {outputs}\n"
        f"    compute:\n        {compute}\n"
    )
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    model = namespace["M"](inputs=namespace["M"].Inputs(a=Index("a", _GRID, axes=(namespace["ZONE_AXIS"], TIME_AXIS))))
    result = Evaluation(Scenario(model)).evaluate()
    if "<zone, time>" in outputs:  # read in the same (zone, time) layout as _GRID
        return result.expected(model.outputs.b, axes=(namespace["ZONE_AXIS"], TIME_AXIS)).values
    return result.expected(model.outputs.b).values


@pytest.mark.parametrize(
    ("compute", "outputs", "expected"),
    [
        ("outputs.b = inputs.a.sum(axis=axes.zone)", "b: Index<time>", _GRID.sum(axis=0)),
        ("outputs.b = inputs.a.mean(axis=axes.time)", "b: Index<zone>", _GRID.mean(axis=1)),
        ("outputs.b = inputs.a.sum(axis=axes.zone).max(axis=axes.time)", "b: Index", _GRID.sum(axis=0).max()),
    ],
)
def test_reduction_over_a_declared_axis(compute, outputs, expected):
    """Reductions collapse exactly the named axis, and chain."""
    np.testing.assert_allclose(_evaluate(compute, outputs=outputs), expected)


def test_reduction_on_an_expression():
    """A reduction applies to any expression, not only to a field."""
    np.testing.assert_allclose(
        _evaluate("outputs.b = (inputs.a * 2).sum(axis=axes.zone)", outputs="b: Index<time>"),
        2 * _GRID.sum(axis=0),
    )


def test_reduction_on_a_scratch_local():
    """A method call on a bare scratch local parses and evaluates."""
    np.testing.assert_allclose(
        _evaluate("x = inputs.a * 2\n        outputs.b = x.sum(axis=axes.zone)", outputs="b: Index<time>"),
        2 * _GRID.sum(axis=0),
    )


def test_quantile_takes_q_and_the_axis():
    """``quantile(q, axis=...)`` works on a field and on an expression (whose parameter order differs)."""
    np.testing.assert_allclose(
        _evaluate("outputs.b = inputs.a.quantile(0.5, axis=axes.time)", outputs="b: Index<zone>"),
        np.quantile(_GRID, 0.5, axis=1),
    )
    np.testing.assert_allclose(
        _evaluate("outputs.b = (inputs.a * 1).quantile(0.25, axis=axes.zone)", outputs="b: Index<time>"),
        np.quantile(_GRID, 0.25, axis=0),
    )


def test_per_axis_operator_on_an_expression():
    """``shift`` along a named axis works on an expression too (whose parameter order differs)."""
    expected = np.concatenate([np.zeros((3, 1)), _GRID[:, :-1]], axis=1)
    np.testing.assert_allclose(
        _evaluate("outputs.b = (inputs.a * 1).shift(axis=axes.time)", outputs="b: Index<zone, time>"), expected
    )


_MODEL = "model M:\n    inputs:\n        a: Index<zone, time>\n    outputs:\n        b: Index\n    compute:\n"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "axis zone: Set\n" + _MODEL + "        outputs.b = inputs.a.sum()\n",
            r"model 'M': \.sum\(\) needs the axis it works along, e\.g\. \.sum\(axis=axes\.time\)",
        ),
        (
            "axis zone: Set\n" + _MODEL + "        outputs.b = inputs.a.quantile(0.5)\n",
            r"\.quantile\(\) needs the axis it works along, e\.g\. \.quantile\(q, axis=axes\.time\)",
        ),
        (
            "axis zone: Set\n" + _MODEL + "        outputs.b = inputs.a.sum(axis=axes.road)\n",
            "'road' is not an axis declared before this point",
        ),
        (
            "axis zone: Set\nshape ZoneTime = <zone, time>\n"
            + _MODEL
            + "        outputs.b = inputs.a.sum(axis=axes.ZoneTime)\n",
            "'ZoneTime' is a shape, not an axis",
        ),
        (
            "axis zone: Set\n"
            + _MODEL.replace("a: Index<zone, time>", "a: Index<zone>")
            + "        outputs.b = inputs.a.sum(axis=axes.late)\naxis late: Set\n",
            "'late' is not an axis declared before this point",
        ),
        (
            "axis zone: Set\n" + _MODEL + "        outputs.b = (inputs.a * 2).outputs.c\n",
            r"'\.outputs\.c' can only be read off a submodule instance",
        ),
    ],
)
def test_malformed_axis_argument_is_a_compile_error(source, message):
    """A missing, unknown, later or shape-valued axis is rejected, as is a submodule read off an expression."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(source)
