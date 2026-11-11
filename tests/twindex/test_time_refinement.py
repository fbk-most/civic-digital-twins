"""Refining the built-in ``time`` axis: ``axis time: Time(length=N)``.

``time`` is built in, as if declared ``axis time: Time()`` in a file every
compilation unit imports (dt_model's ``TIME_AXIS``). A unit that refines it
treats ``time`` like any axis it declares: the generated module binds its own
``TIME_AXIS``, time-carrying fields use classes over it, and inputs must be
built on it.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    TIME_AXIS,
    ConstIndex,
    Evaluation,
    Index,
    Scenario,
    TimeseriesIndex,
    TimeType,
)
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_REFINED = (
    "axis time: Time(length=4)\n"
    'axis zone: Set(labels=["a", "b", "c"])\n'
    "shape Day = <zone, time>\n"
    "model M:\n"
    "    inputs:\n"
    "        flow: Timeseries\n"
    "        grid: Index<Day>\n"
    "        k: Const<time>\n"
    "    outputs:\n"
    "        total: Index\n"
    "        by_zone: Index<zone>\n"
    "        doubled: Timeseries\n"
    "    compute:\n"
    "        outputs.total = inputs.flow.sum(axis=axes.time)\n"
    "        outputs.by_zone = inputs.grid.sum(axis=axes.time)\n"
    "        outputs.doubled = inputs.flow * inputs.k\n"
)


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def _inputs(ns: dict, *, flow: Index | None = None):
    time, zone = ns["TIME_AXIS"], ns["ZONE_AXIS"]
    return ns["M"].Inputs(
        flow=flow if flow is not None else Index("flow", np.arange(4.0), axes=(time,)),
        grid=Index("grid", np.ones((3, 4)), axes=(zone, time)),
        k=ConstIndex("k", np.full(4, 2.0), axes=(time,)),
    )


def test_refined_time_is_the_modules_own_time_axis():
    """The generated module binds ``TIME_AXIS`` to the refined axis instead of importing dt_model's."""
    ns = _exec_module(_REFINED)
    assert ns["TIME_AXIS"] is not TIME_AXIS
    assert ns["TIME_AXIS"] == TIME_AXIS  # same axis (name and role), refined type
    assert ns["TIME_AXIS"].type == TimeType(length=4)


def test_time_carrying_fields_use_the_refined_axis():
    """``Timeseries``, ``Index<time>``/``Const<time>`` and shapes over ``time`` all carry the refined axis."""
    ns = _exec_module(_REFINED)
    inputs = ns["M"].Inputs.__annotations__
    assert inputs["flow"] is not TimeseriesIndex
    for name in ("flow", "k"):
        (axis,) = inputs[name].FIXED_AXES
        assert axis.type == TimeType(length=4)
    assert TimeType(length=4) in {axis.type for axis in inputs["grid"].FIXED_AXES}
    assert ns["M"].Outputs.__annotations__["doubled"] is inputs["flow"]  # Timeseries = Index<time>


def test_refined_model_evaluates():
    """Inputs built on the module's ``TIME_AXIS`` flow through reductions along ``axes.time``."""
    ns = _exec_module(_REFINED)
    model = ns["M"](inputs=_inputs(ns))
    result = Evaluation(Scenario(model)).evaluate()
    assert result.expected(model.outputs.total).values == pytest.approx(6.0)
    np.testing.assert_allclose(result.expected(model.outputs.by_zone).values, [4.0, 4.0, 4.0])
    np.testing.assert_allclose(result.expected(model.outputs.doubled).values, 2 * np.arange(4.0))


def test_declared_length_is_checked_when_inputs_are_built():
    """A value of the wrong length cannot be built on the refined axis."""
    ns = _exec_module(_REFINED)
    with pytest.raises(ValueError, match="declares length=4"):
        Index("flow", np.ones(5), axes=(ns["TIME_AXIS"],))


def test_values_on_the_built_in_time_axis_are_rejected():
    """Like any declared axis, a refined ``time`` requires inputs built on it, not on dt_model's ``TIME_AXIS``."""
    ns = _exec_module(_REFINED)
    with pytest.raises(ValueError, match=r"requires axis 'time' typed TimeType\(length=4\)"):
        ns["M"](inputs=_inputs(ns, flow=TimeseriesIndex("flow", np.arange(4.0))))


def test_unrefined_time_keeps_the_dt_model_classes():
    """Without a refinement, ``time`` is dt_model's ``TIME_AXIS`` and ``Timeseries`` is ``TimeseriesIndex``."""
    ns = _exec_module(
        "model M:\n    inputs:\n        a: Timeseries\n    outputs:\n        b: Index\n"
        "    compute:\n        outputs.b = inputs.a.sum(axis=axes.time)\n"
    )
    assert ns["TIME_AXIS"] is TIME_AXIS
    assert ns["M"].Inputs.__annotations__["a"] is TimeseriesIndex


def test_bare_time_refinement_is_allowed():
    """``axis time: Time`` declares the same type as the built-in axis, now owned by the module."""
    ns = _exec_module(
        "axis time: Time\nmodel M:\n    inputs:\n        a: Timeseries\n    outputs:\n        b: Index\n"
        "    compute:\n        outputs.b = inputs.a.sum(axis=axes.time)\n"
    )
    assert ns["TIME_AXIS"].type == TimeType()
    model = ns["M"](inputs=ns["M"].Inputs(a=TimeseriesIndex("a", np.arange(3.0))))
    assert Evaluation(Scenario(model)).evaluate().expected(model.outputs.b).values == pytest.approx(3.0)


_MODEL = (
    "model M:\n    inputs:\n        a: Index\n    outputs:\n        b: Index\n    compute:\n        outputs.b = 1\n"
)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("axis time: Time(length=4)\naxis time: Time(length=4)\n" + _MODEL, "axis 'time' is declared more than once"),
        (_MODEL + "axis time: Time(length=4)\n", "axis 'time' must be declared before any shape or model"),
        (
            "axis zone: Set\nshape Z = <zone>\naxis time: Time(length=4)\n" + _MODEL,
            "axis 'time' must be declared before any shape or model",
        ),
        ("axis time: Space(spacing=1.0)\n" + _MODEL, r"can only be refined with Time\(\.\.\.\)"),
    ],
)
def test_malformed_time_refinement_is_a_compile_error(source, message):
    """A refinement must be unique, come before any shape or model, and be a ``Time`` axis."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(source)
