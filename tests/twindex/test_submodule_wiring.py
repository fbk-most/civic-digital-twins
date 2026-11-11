"""Tests for composite submodule wiring: multi-model files, SubModel(...), sub.outputs.x/sub.expose.x, fns.x.

A submodule instantiation is an ordinary `compute:` expression, validated
at compile time against the referenced model's own declared shape — the
same compile-time guarantee namespace-qualified reads already give a
model's own fields.
"""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import Evaluation, Index, NumpyBackend, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


_SUB = (
    "model Sub:\n"
    "    inputs:\n        x: Index\n"
    "    config:\n        scale: float = 2.0\n"
    "    outputs:\n        y: Index\n"
    "    expose:\n        doubled_x: Index\n"
    "    compute:\n"
    "        outputs.y = inputs.x * config.scale\n"
    "        expose.doubled_x = inputs.x * 2\n"
)


def test_composite_referencing_a_submodule_matches_hand_computed_values():
    """Construct a submodule instance, then read both its outputs and its expose fields."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        result: Index\n"
        + "    expose:\n        inner_doubled: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {x = inputs.x}, config: {scale = 3.0})\n"
        + "        outputs.result = sub.outputs.y + 1\n"
        + "        expose.inner_doubled = sub.expose.doubled_x\n"
    )
    namespace = _exec_module(compile_source(source))
    Composite = namespace["Composite"]
    x = Index("x", 5.0)
    m = Composite(inputs=Composite.Inputs(x=x))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.result] == 5.0 * 3.0 + 1
    assert result[m.expose.inner_doubled] == 10.0


def test_fns_forwarded_from_composite_to_submodule():
    """`fns: {f = fns.f}` forwards the composite's own Functor to the submodule."""
    source = (
        "model Sub:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        y: Index\n"
        "    functions:\n        f\n"
        "    compute:\n        outputs.y = call f(inputs.x)\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        y: Index\n"
        "    functions:\n        f\n"
        "    compute:\n"
        "        sub = Sub(inputs: {x = inputs.x}, fns: {f = fns.f})\n"
        "        outputs.y = sub.outputs.y\n"
    )
    namespace = _exec_module(compile_source(source))
    Composite = namespace["Composite"]
    functor = NumpyBackend.adapt(lambda arr: arr * 10)
    x = Index("x", 4.0)
    m = Composite(inputs=Composite.Inputs(x=x), fns=Composite.Functions(f=functor))
    result = Evaluation(Scenario(m)).evaluate(functions={"f": functor})
    assert result[m.outputs.y] == 40.0


def test_const_timeseries_output_avoids_orphaned_placeholder_when_composed():
    """A submodule output built from a pure literal array needs ConstTimeseries, not Timeseries, to compose."""
    source = (
        "model Sub:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        c: ConstTimeseries\n"
        "    compute:\n        outputs.c = [1.0, 2.0, 3.0]\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        total: Index\n"
        "    compute:\n"
        "        sub = Sub(inputs: {x = inputs.x})\n"
        "        outputs.total = sub.outputs.c.sum(axis=axes.time)\n"
    )
    namespace = _exec_module(compile_source(source))
    Composite = namespace["Composite"]
    m = Composite(inputs=Composite.Inputs(x=Index("x", 1.0)))
    result = Evaluation(Scenario(m)).evaluate()
    assert result[m.outputs.total] == 6.0


def test_referencing_an_undefined_model_is_a_compile_error():
    """`SubModel(...)` where no `model SubModel:` exists anywhere is a compile error."""
    source = (
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        y: Index\n"
        "    compute:\n        sub = Ghost(inputs: {x = inputs.x})\n        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="is not defined"):
        compile_source(source)


def test_referencing_a_model_defined_later_is_a_compile_error():
    """A model may only reference one defined *earlier* in the same compilation unit, never later."""
    source = (
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        y: Index\n"
        "    compute:\n        sub = Sub(inputs: {x = inputs.x})\n        outputs.y = sub.outputs.y\n" + _SUB
    )
    with pytest.raises(TwindexCompileError, match="is not defined"):
        compile_source(source)


def test_missing_required_input_field_is_a_compile_error():
    """Omitting a submodule's required input field is caught at compile time, not left to a runtime TypeError."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n        sub = Sub(inputs: {})\n        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="missing required field"):
        compile_source(source)


def test_unknown_input_field_name_is_a_compile_error():
    """A typo'd field name in a submodule's `inputs: {...}` group is caught at compile time."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {wrong = inputs.x})\n"
        + "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="does not declare field"):
        compile_source(source)


def test_config_group_for_a_model_without_a_config_block_is_a_compile_error():
    """`config: {...}` for a submodule that declares no `config:` block is a compile error."""
    source = (
        "model Sub:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    compute:\n        outputs.y = inputs.x\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n"
        "    compute:\n"
        '        sub = Sub(inputs: {x = inputs.x}, config: {policy = "x"})\n'
        "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="does not declare a config"):
        compile_source(source)


def test_fns_group_for_a_model_without_a_functions_block_is_a_compile_error():
    """`fns: {...}` for a submodule that declares no `functions:` block is a compile error."""
    source = (
        "model Sub:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    compute:\n        outputs.y = inputs.x\n"
        "model Composite:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    functions:\n        f\n"
        "    compute:\n"
        "        sub = Sub(inputs: {x = inputs.x}, fns: {f = fns.f})\n"
        "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="does not declare a functions"):
        compile_source(source)


def test_reading_an_undeclared_submodule_output_field_is_a_compile_error():
    """`sub.outputs.wrong` — a typo'd or nonexistent field of the submodule's own Outputs — is caught."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {x = inputs.x})\n"
        + "        outputs.y = sub.outputs.wrong\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared output field of Sub"):
        compile_source(source)


def test_reading_outputs_off_a_non_submodule_name_is_a_compile_error():
    """`x.outputs.y` where `x` isn't a submodule instance (it's a bare input) is caught."""
    source = (
        "model Composite:\n"
        "    inputs:\n        x: Index\n"
        "    outputs:\n        y: Index\n"
        "    compute:\n        z = inputs.x\n        outputs.y = z.outputs.z\n"
    )
    with pytest.raises(TwindexCompileError, match="not a submodule instance"):
        compile_source(source)


def test_reading_a_submodule_bound_only_inside_an_if_with_no_else_is_a_compile_error():
    """`sub` assigned only in an `if` with no `else` might not exist on the other path — reading it after is caught."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + '    config:\n        mode: str = "a"\n'
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + '        if config.mode == "a":\n'
        + "            sub = Sub(inputs: {x = inputs.x})\n"
        + "        end\n"
        + "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="not a submodule instance"):
        compile_source(source)


def test_local_reassigned_to_a_submodule_in_only_one_branch_is_not_tracked_as_a_submodule_after():
    """A local bound to a value, then a submodule in only one arm of an `if`, stays bound — but not as a submodule."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + '    config:\n        mode: str = "a"\n'
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        v = inputs.x\n"
        + '        if config.mode == "a":\n'
        + "            v = Sub(inputs: {x = inputs.x})\n"
        + "        end\n"
        + "        outputs.y = v.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="not a submodule instance"):
        compile_source(source)


def test_only_outputs_and_expose_can_be_read_off_a_submodule():
    """`sub.inputs.x` / `sub.config.x` — only `.outputs`/`.expose` are legal off a submodule instance."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {x = inputs.x})\n"
        + "        outputs.y = sub.inputs.x\n"
    )
    with pytest.raises(TwindexCompileError, match="only '.outputs.' or '.expose.' can be read"):
        compile_source(source)


def test_duplicate_argument_group_is_a_compile_error():
    """`SubModel(inputs: {...}, inputs: {...})` — the same group given twice — is caught."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {x = inputs.x}, inputs: {x = inputs.x})\n"
        + "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="given more than once"):
        compile_source(source)


def test_outputs_as_a_submodule_argument_group_is_a_compile_error():
    """`SubModel(outputs: {...})` — `outputs`/`expose` are valid NAMESPACE tokens but not valid call groups."""
    source = (
        _SUB
        + "model Composite:\n"
        + "    inputs:\n        x: Index\n"
        + "    outputs:\n        y: Index\n"
        + "    compute:\n"
        + "        sub = Sub(inputs: {x = inputs.x}, outputs: {y = inputs.x})\n"
        + "        outputs.y = sub.outputs.y\n"
    )
    with pytest.raises(TwindexCompileError, match="not a valid submodule argument group"):
        compile_source(source)


def test_reading_an_undeclared_function_via_fns_is_a_compile_error():
    """`fns.wrong` — a typo'd or nonexistent required function — is a compile error."""
    source = (
        "model M:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    functions:\n        f\n"
        "    compute:\n        outputs.y = call f(fns.wrong)\n"
    )
    with pytest.raises(TwindexCompileError, match="not a declared function field"):
        compile_source(source)


def test_assigning_to_fns_is_rejected():
    """`fns.*` is read-only, same as `inputs.*`/`config.*`."""
    source = (
        "model M:\n"
        "    inputs:\n        x: Index\n    outputs:\n        y: Index\n    functions:\n        f\n"
        "    compute:\n        fns.f = 1\n        outputs.y = inputs.x\n"
    )
    with pytest.raises(TwindexCompileError, match="read-only"):
        compile_source(source)
