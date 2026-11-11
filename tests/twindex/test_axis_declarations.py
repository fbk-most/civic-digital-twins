"""File-level ``axis NAME: Type(...)`` declarations.

Behavioral cases exec the generated module and compare each axis against
the ``DomainAxis`` a hand-written model would build; error cases check the
compile-time diagnostics.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    Constant,
    ConstIndex,
    Dirichlet,
    DomainAxis,
    Evaluation,
    Index,
    Linear,
    Nearest,
    Neumann,
    Reflect,
    Scenario,
    SequenceType,
    SetType,
    SpaceType,
    TimeType,
    Wrap,
)
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_MODEL = (
    "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n"
    "    compute:\n        outputs.b = inputs.a * 2\n"
)


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


@pytest.mark.parametrize(
    ("declaration", "expected_type"),
    [
        ('Set(labels=["centre", "north", "south"])', SetType(labels=("centre", "north", "south"))),
        ("Set(labels=[])", SetType(labels=())),
        ("Set(length=3)", SetType(length=3)),
        ('Set(length=2, labels=["a", "b"])', SetType(labels=("a", "b"))),
        ("Set", SetType()),
        ("Sequence", SequenceType()),
        ("Sequence()", SequenceType()),
        ("Sequence(length=0)", SequenceType(length=0)),
        ("Time(length=24)", TimeType(length=24)),
        ("Space(spacing=0.5, length=20)", SpaceType(spacing=0.5, length=20)),
        ("Space(spacing=2)", SpaceType(spacing=2)),
    ],
)
def test_axis_compiles_to_the_matching_domain_axis(declaration, expected_type):
    """Each axis type and its parameters compile to the equivalent ``DomainAxis(..., type=...)``."""
    ns = _exec_module(f"axis zone: {declaration}\n{_MODEL}")
    axis = ns["ZONE_AXIS"]
    assert axis == DomainAxis("zone", type=expected_type)
    assert axis.type == expected_type


@pytest.mark.parametrize(
    ("boundary", "expected"),
    [
        ("Reflect", Reflect),
        ("Wrap", Wrap()),
        ("Nearest", Nearest()),
        ("Linear", Linear()),
        ("Constant(2.5)", Constant(2.5)),
        ("Dirichlet(1)", Dirichlet(1)),
        ("Neumann(-1.5)", Neumann(-1.5)),
    ],
)
def test_space_axis_boundary_conditions(boundary, expected):
    """Every dt_model boundary condition is spellable, bare or with its value (negative values included)."""
    ns = _exec_module(f"axis x: Space(boundary={boundary})\n{_MODEL}")
    assert ns["X_AXIS"].type.boundary == expected


def test_axes_and_models_interleave_in_source_order():
    """Axes may come before, between and after models; each keeps its place and the models still evaluate."""
    source = f"axis zone: Set(length=3)\n{_MODEL}axis hour: Time(length=24)\n"
    generated = compile_source(source)
    assert generated.index("ZONE_AXIS =") < generated.index("class M(") < generated.index("HOUR_AXIS =")

    ns = _exec_module(source)
    model = ns["M"](inputs=ns["M"].Inputs(a=Index("a", 3.0)))
    result = Evaluation(Scenario(model)).evaluate()
    assert result.expected(model.outputs.b).values == pytest.approx(6.0)
    assert ns["HOUR_AXIS"].type == TimeType(length=24)


def test_declared_labels_constrain_values_built_on_the_axis():
    """The generated axis is what callers build inputs with, and its declared length is enforced."""
    ns = _exec_module(f'axis zone: Set(labels=["centre", "north", "south"])\n{_MODEL}')
    zone = ns["ZONE_AXIS"]
    ConstIndex("ok", np.ones(3), axes=(zone,))
    with pytest.raises(ValueError, match="declares length=3"):
        ConstIndex("wrong", np.ones(4), axes=(zone,))


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        ("Grid(length=3)", "unknown axis type 'Grid'"),
        ("Set(spacing=1.0)", "Set takes no parameter 'spacing'"),
        ("Time(labels=[])", "Time takes no parameter 'labels'"),
        ("Sequence(length=2, length=3)", "parameter 'length' given more than once"),
        ("Sequence(length=-1)", "length must be a non-negative integer"),
        ("Sequence(length=2.5)", "length must be a non-negative integer"),
        ('Set(length=["a"])', "length must be a non-negative integer"),
        ("Set(labels=3)", "labels must be a list of strings"),
        ('Set(labels=["a", ""])', "labels must be non-empty strings"),
        ('Set(labels=["a", "b", "a"])', "labels must be distinct; duplicated: a"),
        ('Set(length=3, labels=["a", "b"])', "length=3 does not match the 2 labels given"),
        ("Space(spacing=Wrap)", "spacing must be a number"),
        ("Space(boundary=3)", "boundary must be a boundary condition"),
        ("Space(boundary=Periodic)", "unknown boundary 'Periodic'"),
        ("Space(boundary=Wrap(1.0))", "boundary Wrap takes no value"),
        ("Space(boundary=Neumann)", r"boundary Neumann needs a value, e.g. Neumann\(0.0\)"),
    ],
)
def test_malformed_axis_declaration_is_a_compile_error(declaration, message):
    """Unknown types, parameters or boundaries, and ill-typed values, are rejected at compile time."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(f"axis zone: {declaration}\n{_MODEL}")


def test_axis_declared_twice_is_a_compile_error():
    """Two declarations of the same axis are rejected, even with identical types."""
    with pytest.raises(TwindexCompileError, match="axis 'zone' is declared more than once"):
        compile_source(f"axis zone: Set\naxis zone: Set\n{_MODEL}")


def test_time_can_only_be_refined_with_time():
    """``time`` is built in; a file may refine it, but only as a ``Time`` axis."""
    with pytest.raises(TwindexCompileError, match=r"'time' axis can only be refined with Time\(\.\.\.\)"):
        compile_source(f"axis time: Set(length=24)\n{_MODEL}")


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (f"axis zone: Set\naxis ZONE: Set\n{_MODEL}", "axis 'ZONE' compiles to the Python name 'ZONE_AXIS'"),
        ("axis Time: Set\n" + _MODEL, "'TIME_AXIS', already used by a built-in name"),
        ("axis m: Set\n" + _MODEL.replace("model M:", "model M_AXIS:"), "model 'M_AXIS' compiles to the Python name"),
    ],
)
def test_colliding_generated_names_are_a_compile_error(source, message):
    """Two declarations that would bind the same module-level Python name are rejected."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(source)
