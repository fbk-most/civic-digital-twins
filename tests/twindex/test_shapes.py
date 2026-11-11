"""Shapes (``shape NAME = <...>``) and axis-carrying field types (``Index<zone, time>``).

Behavioral cases exec the generated module and check which class each
field resolves to, then build and evaluate models with axis-shaped values;
error cases check the compile-time diagnostics.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("lark")

from civic_digital_twins.dt_model import (  # noqa: E402
    TIME_AXIS,
    ConstIndex,
    ConstTimeseriesIndex,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    Index,
    Scenario,
    TimeseriesIndex,
)
from civic_digital_twins.twindex import compile_source  # noqa: E402
from civic_digital_twins.twindex.errors import TwindexCompileError  # noqa: E402

_AXES = 'axis zone: Set(labels=["centre", "north", "south"])\naxis euro: Set(labels=["E0", "E1"])\n'


_SPACES = "shape ZoneTime = <zone, time>\nshape Fleet = <zone, euro>\n"


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(compile_source(source), "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def _model(inputs: str, outputs: str = "b: Index", compute: str = "outputs.b = 1") -> str:
    return f"model M:\n    inputs:\n{inputs}\n    outputs:\n        {outputs}\n    compute:\n        {compute}\n"


def _field_axes(cls: type) -> set[str]:
    return {axis.name for axis in cls.FIXED_AXES}


def test_shape_compiles_to_named_shape_classes():
    """A declared shape becomes the plain/const/distribution trio, named after the shape."""
    ns = _exec_module(_AXES + "shape ZoneTime = <zone, time>\n" + _model("        a: Index<ZoneTime>"))
    for name in ("ZoneTimeIndex", "ConstZoneTimeIndex", "DistributionZoneTimeIndex"):
        assert _field_axes(ns[name]) == {"zone", "time"}
    assert ns["M"].Inputs.__annotations__["a"] is ns["ZoneTimeIndex"]


def test_two_shapes_may_name_the_same_axes():
    """Shapes name concepts: two shapes over the same axes get distinct classes."""
    ns = _exec_module(
        _AXES
        + "shape Pollution = <zone, time>\nshape Traffic = <time, zone>\n"
        + _model("        p: Index<Pollution>\n        t: Index<Traffic>")
    )
    annotations = ns["M"].Inputs.__annotations__
    assert annotations["p"] is ns["PollutionIndex"]
    assert annotations["t"] is ns["TrafficIndex"]
    assert ns["PollutionIndex"] is not ns["TrafficIndex"]
    assert _field_axes(ns["PollutionIndex"]) == _field_axes(ns["TrafficIndex"]) == {"zone", "time"}


def test_shapes_with_the_same_axes_are_interchangeable_at_runtime():
    """dt_model's contracts compare axis sets, so a value of one shape satisfies a field of the other."""
    ns = _exec_module(
        _AXES
        + "shape Pollution = <zone, time>\nshape Traffic = <zone, time>\n"
        + _model("        t: Index<Traffic>", outputs="b: Index<Traffic>", compute="outputs.b = inputs.t * 2")
    )
    value = ns["PollutionIndex"]("pollution", np.ones((3, 4)))
    model = ns["M"](inputs=ns["M"].Inputs(t=value))
    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_allclose(result.expected(model.outputs.b).values, 2.0)


def test_inline_list_never_borrows_a_shape_name():
    """``Index<time, zone>`` is anonymous even when a shape has those axes; ``Index<ZoneTime>`` uses the shape."""
    ns = _exec_module(
        _AXES
        + "shape ZoneTime = <zone, time>\n"
        + _model("        a: Index<time, zone>\n        c: Const<zone, time>\n        d: Distribution<ZoneTime>")
    )
    annotations = ns["M"].Inputs.__annotations__
    assert annotations["a"] is ns["_TimeZoneIndex"]
    assert annotations["c"] is ns["_ConstTimeZoneIndex"]
    assert annotations["d"] is ns["DistributionZoneTimeIndex"]
    assert _field_axes(ns["_TimeZoneIndex"]) == {"zone", "time"}


def test_shapes_extend_shapes():
    """Shape and axis names mix inside the brackets; the result carries all their axes."""
    ns = _exec_module(
        _AXES
        + "shape ZoneTime = <zone, time>\nshape Fleet = <zone, euro>\nshape All = <ZoneTime, euro>\n"
        + _model("        a: Index<Fleet, time>")
    )
    assert _field_axes(ns["AllIndex"]) == {"zone", "time", "euro"}
    # A combination written inline is anonymous, like any other inline list.
    assert ns["M"].Inputs.__annotations__["a"] is ns["_EuroTimeZoneIndex"]
    assert _field_axes(ns["_EuroTimeZoneIndex"]) == {"zone", "time", "euro"}


def test_a_shape_may_name_the_time_axis_alone():
    """``shape Hourly = <time>`` is its own named space, distinct from the built-in timeseries classes."""
    ns = _exec_module("shape Hourly = <time>\n" + _model("        h: Index<Hourly>\n        t: Index<time>"))
    annotations = ns["M"].Inputs.__annotations__
    assert annotations["h"] is ns["HourlyIndex"]
    assert annotations["t"] is TimeseriesIndex
    assert _field_axes(ns["HourlyIndex"]) == {"time"}


def test_time_maps_to_the_dt_model_timeseries_classes():
    """``Index<time>``/``Const<time>`` reuse the timeseries classes; ``Distribution<time>`` is generated."""
    ns = _exec_module(_model("        a: Index<time>\n        c: Const<time>\n        d: Distribution<time>"))
    annotations = ns["M"].Inputs.__annotations__
    assert annotations["a"] is TimeseriesIndex
    assert annotations["c"] is ConstTimeseriesIndex
    assert _field_axes(annotations["d"]) == {"time"}
    assert issubclass(annotations["d"], DistributionIndex)


def test_inline_axis_set_without_a_shape_gets_private_classes():
    """An axis set no shape names compiles to its own private trio, reused by every field with that set."""
    ns = _exec_module(_AXES + _model("        a: Index<zone>\n        c: Const<zone>", outputs="b: Index<zone>"))
    assert ns["M"].Inputs.__annotations__["a"] is ns["_ZoneIndex"]
    assert ns["M"].Inputs.__annotations__["c"] is ns["_ConstZoneIndex"]
    assert ns["M"].Outputs.__annotations__["b"] is ns["_ZoneIndex"]
    assert _field_axes(ns["_ZoneIndex"]) == {"zone"}


_EMISSIONS = (
    _AXES
    + "shape ZoneTime = <zone, time>\n"
    + "model Emissions:\n"
    + "    inputs:\n"
    + "        inflow: Index<ZoneTime>\n"
    + "        factor: Const<euro>\n"
    + "        threshold: Distribution<zone>\n"
    + "    outputs:\n"
    + "        doubled: Index<ZoneTime>\n"
    + "        noisy: Index<zone>\n"
    + "    compute:\n"
    + "        outputs.doubled = inputs.inflow * 2\n"
    + "        noise: Index<zone> = inputs.threshold * 1\n"
    + "        outputs.noisy = noise + 1\n"
)


def _emissions_inputs(ns: dict, inflow: Index | None = None):
    zone, euro = ns["ZONE_AXIS"], ns["EURO_AXIS"]
    return ns["Emissions"].Inputs(
        inflow=inflow if inflow is not None else Index("inflow", np.arange(12.0).reshape(3, 4), axes=(zone, TIME_AXIS)),
        factor=ConstIndex("factor", np.ones(2), axes=(euro,)),
        threshold=DistributionIndex("threshold", stats.uniform, {"loc": 0.0, "scale": 1.0}, axes=(zone,), shape=(3,)),
    )


def test_shaped_model_evaluates():
    """Values built on the generated axes flow through shaped inputs, scratch locals and outputs."""
    ns = _exec_module(_EMISSIONS)
    zone = ns["ZONE_AXIS"]
    model = ns["Emissions"](inputs=_emissions_inputs(ns))
    scenario = Scenario(model)
    result = Evaluation(scenario).evaluate(ensemble=DistributionEnsemble(scenario, size=20))
    doubled = result.expected(model.outputs.doubled, axes=(zone, TIME_AXIS)).values
    np.testing.assert_allclose(doubled, 2 * np.arange(12.0).reshape(3, 4))
    noisy = result.expected(model.outputs.noisy).values
    assert noisy.shape == (3,)
    assert np.all((noisy >= 1.0) & (noisy <= 2.0))


def test_input_with_the_wrong_axes_is_rejected_at_construction():
    """A value whose axes differ from the field's shape fails when the model is built."""
    ns = _exec_module(_EMISSIONS)
    wrong = Index("inflow", np.ones(3), axes=(ns["ZONE_AXIS"],))
    with pytest.raises(ValueError, match="declared axes"):
        ns["Emissions"](inputs=_emissions_inputs(ns, inflow=wrong))


def test_output_formula_with_the_wrong_axes_is_rejected_at_construction():
    """An output declared ``Index<zone>`` but computed over (zone, time) fails when the model is built."""
    source = _AXES + _model(
        "        a: Index<zone, time>", outputs="b: Index<zone>", compute="outputs.b = inputs.a * 2"
    )
    ns = _exec_module(source)
    value = Index("a", np.ones((3, 4)), axes=(ns["ZONE_AXIS"], TIME_AXIS))
    with pytest.raises(ValueError, match="do not match"):
        ns["M"](inputs=ns["M"].Inputs(a=value))


def test_derived_classes_are_defined_before_the_first_model_using_them():
    """Private classes for an inline set come just before the model that first needs them, and are reused."""
    source = (
        _AXES
        + _model("        a: Index")
        + "shape Fleet = <zone, euro>\n"
        + _model("        a: Index<zone>\n        f: Index<Fleet>").replace("model M:", "model N:")
        + _model("        a: Index<zone>").replace("model M:", "model P:")
    )
    generated = compile_source(source)
    assert generated.index("class M(") < generated.index("_ZoneIndex, ") < generated.index("class N(")
    assert generated.count("named_shape(") == 2  # Fleet and the inline {zone}
    ns = _exec_module(source)
    assert ns["P"].Inputs.__annotations__["a"] is ns["_ZoneIndex"]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (_model("        a: Index<zone>"), r"field 'a': 'zone' is not an axis or shape declared before this point"),
        (
            "shape S = <zone>\n" + _AXES + _model("        a: Index"),
            r"shape 'S': 'zone' is not an axis or shape declared before this point",
        ),
        (_AXES + _model("        a: Index<S>") + "shape S = <zone>\n", "'S' is not an axis or shape declared"),
        (_AXES + _model("        a: Index<zone, zone>"), "zone listed more than once"),
        (_AXES + "shape S = <zone, euro, zone>\n" + _model("        a: Index"), "zone listed more than once"),
        (
            _AXES + _SPACES + _model("        a: Index<ZoneTime, Fleet>"),
            "ZoneTime and Fleet both contain axis 'zone'; list each axis once, e.g. <ZoneTime, euro>",
        ),
        (
            _AXES + _SPACES + _model("        a: Index<ZoneTime, zone>"),
            "axis 'zone' is already in ZoneTime; list each axis once, e.g. <ZoneTime>",
        ),
        (
            _AXES + _SPACES + _model("        a: Index<zone, ZoneTime>"),
            "ZoneTime contains axis 'zone', already listed; list each axis once, e.g. <ZoneTime>",
        ),
        (
            _AXES
            + "shape Origin = <zone>\nshape Destination = <zone>\nshape Trips = <Origin, Destination>\n"
            + _model("        a: Index"),
            "Origin and Destination both contain axis 'zone', and Destination adds no other axis",
        ),
        (_AXES + _model("        a: Categorical<zone>"), "categorical values cannot carry axes yet"),
        (_AXES + "shape S = <zone>\nshape S = <euro>\n" + _model("        a: Index"), "shape 'S' is declared more"),
        (_AXES + "shape zone = <euro>\n" + _model("        a: Index"), "shape 'zone' has the same name as an axis"),
        ("shape time = <time>\n" + _model("        a: Index"), "shape 'time' has the same name as an axis"),
        (
            _AXES + "shape S = <euro>\naxis S: Set\n" + _model("        a: Index"),
            "axis 'S' has the same name as a shape",
        ),
        (
            "shape Timeseries = <time>\n" + _model("        a: Index"),
            "shape 'Timeseries' compiles to the Python name 'TimeseriesIndex', already used by a built-in name",
        ),
        (
            _AXES
            + "shape Fleet = <zone, euro>\n"
            + _model("        a: Index").replace("model M:", "model FleetIndex:"),
            "model 'FleetIndex' compiles to the Python name 'FleetIndex', already used by shape 'Fleet'",
        ),
    ],
)
def test_malformed_shape_or_shaped_type_is_a_compile_error(source, message):
    """Unknown or forward names, duplicates, name clashes and categorical axes are compile-time errors."""
    with pytest.raises(TwindexCompileError, match=message):
        compile_source(source)
