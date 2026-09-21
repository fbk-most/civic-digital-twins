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


@pytest.mark.parametrize("mode,factor", [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)])
def test_if_elif_elif_else_chain_selects_the_right_branch(mode: str, factor: float):
    """A 4-way `if`/`elif`/`elif`/`else` chain selects the matching branch, same as nested `if`/`else` would."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            outputs.result = inputs.a * 1.0\n"
        '        elif config.mode == "b":\n'
        "            outputs.result = inputs.a * 2.0\n"
        '        elif config.mode == "c":\n'
        "            outputs.result = inputs.a * 3.0\n"
        "        else:\n"
        "            outputs.result = inputs.a * 4.0\n"
        "        end\n"
    )
    M = _exec_module(compile_source(source))["M"]
    m = M(inputs=M.Inputs(a=Index("a", 10.0)), config=M.Config(mode=mode))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 10.0 * factor


def test_elif_chain_with_no_final_else():
    """The trailing `else:` is optional after an `elif` chain too, same as with plain `if`/`else`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        "        val = inputs.a\n"
        '        if config.mode == "b":\n'
        "            val = inputs.a * 2.0\n"
        '        elif config.mode == "c":\n'
        "            val = inputs.a * 3.0\n"
        "        end\n"
        "        outputs.result = val\n"
    )
    M = _exec_module(compile_source(source))["M"]
    m = M(inputs=M.Inputs(a=Index("a", 10.0)), config=M.Config(mode="z"))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 10.0


def test_elif_chain_of_submodule_selection_matches_hand_computed_values():
    """`if`/`elif`/`elif`/`else` choosing between 3 submodule types works the same as a binary `if`/`else` would."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 1.0\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 2.0\n"
        "model C:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x * 3.0\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        '        elif config.mode == "b":\n'
        "            sub = B(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = C(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    M = _exec_module(compile_source(source))["Composite"]
    for mode, factor in [("a", 1.0), ("b", 2.0), ("z", 3.0)]:
        m = M(inputs=M.Inputs(x=Index("x", 5.0)), config=M.Config(mode=mode))
        result = Evaluation(Scenario(m)).evaluate()
        assert result[m.outputs.result] == 5.0 * factor


def test_local_assigned_before_an_if_and_untouched_by_either_branch_stays_usable_after():
    """A local bound before an `if`, touched by neither arm, keeps its pre-`if` binding afterward."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        "        val = inputs.a\n"
        '        if config.mode == "b":\n'
        "            outputs.result = inputs.a * 2.0\n"
        "        else:\n"
        "            outputs.result = inputs.a * 3.0\n"
        "        end\n"
        "        outputs.result = val\n"
    )
    M = _exec_module(compile_source(source))["M"]
    m = M(inputs=M.Inputs(a=Index("a", 10.0)), config=M.Config(mode="a"))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 10.0


def test_local_assigned_only_inside_an_if_with_no_else_is_a_compile_error():
    """A scratch local bound only in an `if` with no `else` might not exist on the other path — caught."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        b: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            tmp = inputs.a\n"
        "        end\n"
        "        outputs.b = tmp\n"
    )
    with pytest.raises(TwindexCompileError, match="only assigned on some branches"):
        compile_source(source)


def test_local_assigned_only_in_some_arms_of_an_elif_chain_is_a_compile_error():
    """Same check across a full `elif` chain with no final `else`, not just a binary `if`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        b: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            tmp = inputs.a\n"
        '        elif config.mode == "b":\n'
        "            tmp = inputs.a * 2.0\n"
        "        end\n"
        "        outputs.b = tmp\n"
    )
    with pytest.raises(TwindexCompileError, match="only assigned on some branches"):
        compile_source(source)


def test_output_field_assigned_only_inside_an_if_with_no_else_is_a_compile_error():
    """An `outputs.` field assigned only in an `if` with no `else` — caught before the implicit `return`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        y: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            outputs.y = inputs.a\n"
        "        end\n"
    )
    with pytest.raises(TwindexCompileError, match="only assigned on some branches"):
        compile_source(source)


def test_expose_field_assigned_only_inside_an_if_with_no_else_is_a_compile_error():
    """Same check for an `expose.` field, not just `outputs.`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        y: Index\n"
        "    expose:\n        z: Index\n"
        "    compute:\n"
        "        outputs.y = inputs.a\n"
        '        if config.mode == "a":\n'
        "            expose.z = inputs.a\n"
        "        end\n"
    )
    with pytest.raises(TwindexCompileError, match="only assigned on some branches"):
        compile_source(source)


def test_local_assigned_in_one_branch_is_not_visible_in_the_sibling_branch():
    """A name bound only in the `then` arm must not leak into the `else` arm of the *same* `if`."""
    source = (
        "model M:\n"
        "    inputs:\n        a: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        y: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            tmp = inputs.a\n"
        "        else:\n"
        "            outputs.y = tmp\n"
        "        end\n"
    )
    with pytest.raises(TwindexCompileError, match="only assigned on some branches"):
        compile_source(source)


def test_elif_chain_of_submodule_selection_still_rejects_a_field_missing_from_one_branch():
    """The cross-branch submodule field check still fires across an `elif` chain, not just a binary `if`/`else`."""
    source = (
        "model A:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x\n"
        "model B:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n        outputs.y = inputs.x\n"
        "model C:\n"
        "    inputs:\n        x: Index\n    outputs:\n        z: Index\n"
        "    compute:\n        outputs.z = inputs.x\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        '    config:\n        mode: str = "a"\n'
        "    outputs:\n        result: Index\n"
        "    compute:\n"
        '        if config.mode == "a":\n'
        "            sub = A(inputs: {x = inputs.x})\n"
        '        elif config.mode == "b":\n'
        "            sub = B(inputs: {x = inputs.x})\n"
        "        else:\n"
        "            sub = C(inputs: {x = inputs.x})\n"
        "        end\n"
        "        outputs.result = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared output field"):
        compile_source(source)
