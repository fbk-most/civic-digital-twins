"""Values computed in formulas: boolean operators, ``if`` conditions and computed submodule bindings.

``and``/``or``/``not`` follow their operands: Python's operators when every
operand is known when the model is built (literals, ``config.*``, loop
variables), elementwise ``&``/``|``/``~`` as soon as one reads an index.
An input binding computed by an expression is wrapped in the target
field's class, as an assignment to that field would be.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    TIME_AXIS,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    Index,
    Scenario,
)
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


_TS = np.arange(6.0)


def _evaluate_window(compute: str, *, config: str = "") -> np.ndarray:
    """Evaluate a one-output model over a 6-step timeseries ``t`` and return output ``w``."""
    source = (
        "model M:\n    inputs:\n        t: Timeseries\n"
        + (f"    config:\n{config}" if config else "")
        + "    outputs:\n        w: Timeseries\n"
        + f"    compute:\n{compute}"
    )
    M = _exec_module(source)["M"]
    kwargs = {"config": M.Config()} if config else {}
    m = M(inputs=M.Inputs(t=Index("t", _TS, axes=(TIME_AXIS,))), **kwargs)
    return Evaluation(Scenario(m)).evaluate().expected(m.outputs.w).values


def test_and_or_not_on_indexes_in_an_assignment_are_elementwise():
    """A condition kept in a scratch local combines elementwise, not with Python's always-truthy ``and``."""
    window = _evaluate_window(
        "        in_window = inputs.t >= 2 and inputs.t <= 3\n"
        "        outside = not in_window or inputs.t == 4\n"
        "        outputs.w = piecewise(1.0 if in_window, 2.0 if outside, 0.0 otherwise)\n"
    )
    np.testing.assert_array_equal(window, [2, 2, 1, 1, 2, 2])


def test_not_on_a_config_value_inside_a_piecewise_condition_stays_python():
    """``not config.flag`` is a Python bool; mixing it with an index condition still selects correctly."""
    window = _evaluate_window(
        "        outputs.w = piecewise(1.0 if not config.flag and inputs.t > 3, 0.0 otherwise)\n",
        config="        flag: bool = False\n",
    )
    np.testing.assert_array_equal(window, [0, 0, 0, 0, 1, 1])


def test_loop_variables_are_static_operands():
    """In an unrolled assignment the loop variable is known at build time; the index operand is not."""
    source = (
        "model M:\n    inputs:\n        t: Timeseries\n    outputs:\n        w: Timeseries[3]\n"
        "    compute:\n"
        "        outputs.w[i] = piecewise(1.0 if i > 0 and inputs.t > i, 0.0 otherwise) for i in 0..3\n"
    )
    M = _exec_module(source)["M"]
    m = M(inputs=M.Inputs(t=Index("t", _TS, axes=(TIME_AXIS,))))
    result = Evaluation(Scenario(m)).evaluate()
    np.testing.assert_array_equal(
        [result.expected(w).values for w in m.outputs.w], [[0] * 6, [0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]]
    )


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("config.n + 1 > 2 and not config.flag", 3.0),
        ("config.n < inf or config.flag", 3.0),
        ("-config.n > 0", 6.0),
        ("config.flag or (config.n > 1 and config.n < 3)", 3.0),
    ],
)
def test_if_conditions_on_config_and_literals_compile(condition, expected):
    """Arithmetic, comparisons, ``inf`` and boolean operators on config fields are build-time conditions."""
    source = (
        "model M:\n    inputs:\n        a: Index\n"
        "    config:\n        n: int = 2\n        flag: bool = False\n"
        "    outputs:\n        b: Index\n"
        "    compute:\n"
        f"        if {condition}:\n            outputs.b = inputs.a\n"
        "        else:\n            outputs.b = inputs.a * 2\n        end\n"
    )
    M = _exec_module(source)["M"]
    m = M(inputs=M.Inputs(a=Index("a", 3.0)), config=M.Config())
    assert Evaluation(Scenario(m)).evaluate()[m.outputs.b] == expected


@pytest.mark.parametrize("condition", ["inputs.a > 0", "x > 0", "config.n > 0 and inputs.a > 0", "abs(config.n) > 0"])
def test_if_condition_reading_values_is_a_compile_error(condition):
    """A Python ``if`` on an index (fields, locals, function results) would always take the first branch."""
    source = (
        "model M:\n    inputs:\n        a: Index\n    config:\n        n: int = 2\n"
        "    outputs:\n        b: Index\n"
        "    compute:\n        x = inputs.a * 2\n"
        f"        if {condition}:\n            outputs.b = inputs.a\n"
        "        else:\n            outputs.b = x\n        end\n"
    )
    with pytest.raises(TwindexCompileError, match=r"an 'if' condition is decided when the model is built"):
        compile_source(source)


_SUB = (
    "axis zone: Set(length=2)\n"
    "model Sub:\n"
    "    inputs:\n"
    "        x: Index\n        s: Timeseries\n        z: Index<zone>\n"
    "        xs: Index[2]\n        d: Distribution\n"
    "    outputs:\n        y: Timeseries\n"
    "    compute:\n"
    "        outputs.y = (inputs.x + inputs.s) * inputs.z.sum(axis=axes.zone)\n"
    "            + inputs.xs[0] + inputs.xs[1] + inputs.d\n"
)


def test_computed_input_bindings_are_wrapped_in_the_field_class():
    """Literals and expressions bound to Index-like inputs become indexes; lists and distributions pass through."""
    source = (
        _SUB + "model Top:\n"
        "    inputs:\n        a: Index\n        t: Timeseries\n        z: Index<zone>\n        d: Distribution\n"
        "    outputs:\n        y: Timeseries\n"
        "    compute:\n"
        "        xs[i] = inputs.a * i for i in 0..2\n"
        "        dist = inputs.d\n"
        "        sub = Sub(inputs: {x = 2.0, s = inputs.t * 10, z = inputs.z * inputs.a, xs = xs, d = dist})\n"
        "        outputs.y = sub.outputs.y\n"
    )
    ns = _exec_module(source)
    Top, zone = ns["Top"], ns["ZONE_AXIS"]
    top = Top(
        inputs=Top.Inputs(
            a=Index("a", 3.0),
            t=Index("t", _TS, axes=(TIME_AXIS,)),
            z=Index("z", np.array([1.0, 2.0]), axes=(zone,)),
            d=DistributionIndex("d", stats.uniform, {"loc": 1.0, "scale": 1e-9}),
        )
    )
    scenario = Scenario(top)
    result = Evaluation(scenario).evaluate(ensemble=DistributionEnsemble(scenario, size=2))
    # (2 + 10 t) * (3 * (1 + 2)) + (0 + 3) + 1
    np.testing.assert_allclose(result.expected(top.outputs.y).values, (2 + 10 * _TS) * 9 + 4)
