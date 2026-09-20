"""Tests for the `**` power operator, the math-function vocabulary, and the `xor` boolean operator."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Index, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def _make_model(expr: str) -> type:
    source = (
        "model M:\n"
        "    inputs:\n        a, b: Index\n"
        "    outputs:\n        result: Index\n"
        f"    compute:\n        outputs.result = {expr}\n"
    )
    return _exec_module(compile_source(source))["M"]


def _evaluate(expr: str, a: float, b: float = 0.0) -> np.ndarray:
    M = _make_model(expr)
    m = M(inputs=M.Inputs(a=Index("a", a), b=Index("b", b)))
    result = Evaluation(Scenario(m)).evaluate()
    return result[m.outputs.result]


@pytest.mark.parametrize(
    "a,b",
    [(2.0, 3.0), (4.0, 0.5), (2.0, -2.0)],
)
def test_power_operator_matches_numpy(a: float, b: float):
    """`a ** b` compiles to `graph.power`, matching `a ** b` computed directly."""
    np.testing.assert_allclose(_evaluate("inputs.a ** inputs.b", a, b), a**b)


def test_power_binds_tighter_than_unary_minus():
    """`-a ** 2` parses as `-(a ** 2)`, matching Python's own precedence."""
    np.testing.assert_allclose(_evaluate("-inputs.a ** 2", 3.0), -(3.0**2))


def test_power_allows_a_unary_minus_exponent():
    """`a ** -2` parses fine — the exponent itself may start with a unary minus."""
    np.testing.assert_allclose(_evaluate("inputs.a ** -2", 4.0), 4.0**-2)


@pytest.mark.parametrize(
    "func,value,expected",
    [
        ("sqrt", 9.0, np.sqrt(9.0)),
        ("abs", -5.0, np.abs(-5.0)),
        ("sign", -3.0, np.sign(-3.0)),
        ("floor", 2.7, np.floor(2.7)),
        ("ceil", 2.1, np.ceil(2.1)),
        ("round", 2.5, np.round(2.5)),
        ("log", 2.0, np.log(2.0)),
    ],
)
def test_unary_math_functions_match_numpy(func: str, value: float, expected: float):
    """Every unary math builtin (`sqrt`/`abs`/`sign`/`floor`/`ceil`/`round`/`log`) matches its numpy equivalent."""
    np.testing.assert_allclose(_evaluate(f"{func}(inputs.a)", value), expected)


@pytest.mark.parametrize(
    "func,a,b,expected",
    [
        ("maximum", 2.0, 5.0, np.maximum(2.0, 5.0)),
        ("minimum", 2.0, 5.0, np.minimum(2.0, 5.0)),
        ("modulo", 7.0, 3.0, np.mod(7.0, 3.0)),
    ],
)
def test_binary_math_functions_match_numpy(func: str, a: float, b: float, expected: float):
    """Every two-argument math builtin (`maximum`/`minimum`/`modulo`) matches its numpy equivalent."""
    np.testing.assert_allclose(_evaluate(f"{func}(inputs.a, inputs.b)", a, b), expected)


@pytest.mark.parametrize(
    "a,b,c,d,expected",
    [
        (1.0, 1.0, 1.0, 2.0, True),  # (a>=b)=True, (c>=d)=False -> xor True
        (1.0, 1.0, 2.0, 1.0, False),  # both True -> xor False
        (1.0, 2.0, 1.0, 2.0, False),  # both False -> xor False
    ],
)
def test_xor_used_directly_in_an_output_expression(a: float, b: float, c: float, d: float, expected: bool):
    """`xor` works outside a `piecewise` condition too — a plain boolean-valued output expression."""
    source = (
        "model M:\n"
        "    inputs:\n        a, b, c, d: Index\n"
        "    outputs:\n        flag: Index\n"
        "    compute:\n"
        "        outputs.flag = (inputs.a >= inputs.b) xor (inputs.c >= inputs.d)\n"
    )
    M = _exec_module(compile_source(source))["M"]
    m = M(inputs=M.Inputs(a=Index("a", a), b=Index("b", b), c=Index("c", c), d=Index("d", d)))
    result = Evaluation(Scenario(m)).evaluate()
    assert bool(result[m.outputs.flag]) == expected


def test_xor_used_in_a_piecewise_condition():
    """`xor` compiles to a bitwise `^` inside a `piecewise` condition too, same as `and`/`or`."""
    source = (
        "model M:\n"
        "    inputs:\n        a, b: Index\n"
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        "        outputs.result = piecewise(inputs.a if (inputs.a >= 0) xor (inputs.b >= 0), inputs.b otherwise)\n"
    )
    M = _exec_module(compile_source(source))["M"]
    # a>=0 True, b>=0 False -> xor True -> takes `a`.
    m = M(inputs=M.Inputs(a=Index("a", 5.0), b=Index("b", -3.0)))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 5.0
