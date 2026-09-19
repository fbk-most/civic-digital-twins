"""Coverage for codegen/transformer edge cases not exercised by the golden or namespace tests.

Behavioral cases (exec the generated module, check the numeric result) for
paths that produce a value; pytest.raises cases for paths that are a
compile-time error. See test_codegen.py's docstring for why behavioral
checks are preferred over string-diffing generated source.
"""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Index, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def test_calling_an_undeclared_function_is_a_compile_error():
    """`call bar(...)` where only `foo` is declared is a compile error, not a runtime FunctionNotFound."""
    source = (
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n"
        "    functions:\n        foo\n    compute:\n        outputs.b = call bar(inputs.a)\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared function"):
        compile_source(source)


def test_empty_sum_range_is_a_compile_error():
    """`sum(... for e in 3..3)` has no terms to add — a compile error, not a silent empty sum."""
    source = (
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n"
        "    compute:\n        outputs.b = sum(inputs.a for e in 3..3)\n"
    )
    with pytest.raises(TwindexCompileError, match="is empty"):
        compile_source(source)


def test_unbound_name_used_as_a_subscript_key_is_a_compile_error():
    """`a[q]` where `q` is neither an int literal nor a bound loop variable is a compile error."""
    source = (
        "model M:\n    inputs:\n        a: Index[3]\n    outputs:\n        b: Index\n"
        "    compute:\n        outputs.b = inputs.a[q]\n"
    )
    with pytest.raises(TwindexCompileError, match="not a bound loop variable"):
        compile_source(source)


def test_literal_integer_subscript_key():
    """`a[0]` — a literal int key, not a loop variable — indexes the right element."""
    source = (
        "model M:\n    inputs:\n        a: Index[3]\n    outputs:\n        first: Index\n"
        "    compute:\n        outputs.first = inputs.a[0]\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a = [Index("a0", 1.0), Index("a1", 2.0), Index("a2", 3.0)]
    m = M(inputs=M.Inputs(a=a))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.first] == result[a[0]]


def test_model_with_no_inputs_block_is_constructible_with_no_inputs_argument():
    """A model declaring no `inputs:` block at all still compiles, with `inputs=` optional at construction."""
    source = "model M:\n    outputs:\n        total: Index\n    compute:\n        outputs.total = 1.0 + 2.0\n"
    M = _exec_module(compile_source(source))["M"]
    m = M()
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.total] == 3.0


def test_bare_loop_variable_as_value_in_sum():
    """`sum(e for e in 0..3)` — the loop variable itself as the summed value, not just a subscript key."""
    source = (
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        total: Index\n"
        "    compute:\n        outputs.total = sum(e for e in 0..3) * inputs.a\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a = Index("a", 10.0)
    m = M(inputs=M.Inputs(a=a))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.total] == (0 + 1 + 2) * 10.0


def test_bare_loop_variable_as_value_in_unrolled_assign():
    """`name[e] = e for e in 0..3` — the loop variable as the unrolled element's own value."""
    source = (
        "model M:\n    inputs:\n        a: Index\n    outputs:\n        raw: Index[3]\n"
        "    compute:\n        outputs.raw[e] = e * inputs.a for e in 0..3\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a = Index("a", 2.0)
    m = M(inputs=M.Inputs(a=a))
    result = Evaluation(Scenario(m)).evaluate()
    assert [result[idx] for idx in m.outputs.raw] == [0.0, 2.0, 4.0]


def test_not_operator_negates_a_piecewise_condition():
    """`not (a >= b)` compiles to a bitwise invert, not Python's non-overloadable `not`."""
    source = (
        "model M:\n    inputs:\n        a, b: Index\n    outputs:\n        result: Index\n"
        "    compute:\n"
        "        outputs.result = piecewise(inputs.a if not (inputs.a >= inputs.b), inputs.b otherwise)\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a, b = Index("a", 1.0), Index("b", 5.0)
    m = M(inputs=M.Inputs(a=a, b=b))
    result = Evaluation(Scenario(m)).evaluate()
    # a=1 < b=5, so `not (a >= b)` is true -> the first clause (a) is taken.
    assert result[m.outputs.result] == 1.0


def test_literal_true_false_as_piecewise_conditions():
    """A literal `True`/`False` condition — not just the implicit `otherwise` fallback — compiles correctly."""
    source = (
        "model M:\n    inputs:\n        a, b: Index\n    outputs:\n        always_a: Index\n        never_b: Index\n"
        "    compute:\n"
        "        outputs.always_a = piecewise(inputs.a if True, inputs.b otherwise)\n"
        "        outputs.never_b = piecewise(inputs.b if False, inputs.a otherwise)\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a, b = Index("a", 1.0), Index("b", 2.0)
    m = M(inputs=M.Inputs(a=a, b=b))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.always_a] == 1.0
    assert result[m.outputs.never_b] == 1.0


def test_config_field_scalar_types_other_than_str():
    """`config:` fields of type float/int/bool (not just str) get the right annotation and default."""
    source = (
        "model M:\n    inputs:\n        a: Index\n"
        "    config:\n        scale: float = 2.5\n        count: int = 3\n        enabled: bool = True\n"
        "    outputs:\n        b: Index\n"
        "    compute:\n        outputs.b = inputs.a * config.scale\n"
    )
    M = _exec_module(compile_source(source))["M"]
    config = M.Config()
    assert config.scale == 2.5
    assert config.count == 3
    assert config.enabled is True
    a = Index("a", 10.0)
    m = M(inputs=M.Inputs(a=a), config=config)
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.b] == 25.0


def test_and_in_a_construction_time_if_condition():
    """`if config.x == ... and config.y == ...` compiles to Python's plain `and` (construction-time, not graph)."""
    source = (
        "model M:\n    inputs:\n        a: Index\n"
        '    config:\n        x: str = "p"\n        y: str = "q"\n'
        "    outputs:\n        b: Index\n"
        "    compute:\n"
        '        if config.x == "p" and config.y == "q":\n'
        "            outputs.b = inputs.a\n"
        "        else:\n"
        "            outputs.b = inputs.a * 2\n"
        "        end\n"
    )
    M = _exec_module(compile_source(source))["M"]
    a = Index("a", 3.0)
    m = M(inputs=M.Inputs(a=a), config=M.Config(x="p", y="q"))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.b] == 3.0
