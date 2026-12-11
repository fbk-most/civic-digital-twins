"""Tests for the @inputs, @outputs, @expose, and @config contract decorators."""

# SPDX-License-Identifier: Apache-2.0

import dataclasses
import warnings
from typing import Annotated

import numpy as np
import pytest

from civic_digital_twins.dt_model import config, define, expose, inputs, outputs
from civic_digital_twins.dt_model.axes import DOMAIN, TIME_AXIS, Axis, DomainAxis, SequenceType, SetType, TimeType
from civic_digital_twins.dt_model.model.index import Axes, ConstIndex, DistributionIndex, Index, TimeseriesIndex
from civic_digital_twins.dt_model.model.model import Model

# ---------------------------------------------------------------------------
# @inputs
# ---------------------------------------------------------------------------


def test_inputs_decorator_applies_dataclass():
    """@inputs applies @dataclass so the class becomes a dataclass."""

    @inputs
    class Inputs:
        x: Index

    assert dataclasses.is_dataclass(Inputs)


def test_inputs_decorator_stamps_marker():
    """@inputs sets _is_inputs = True on the decorated class."""

    @inputs
    class Inputs:
        x: Index

    assert getattr(Inputs, "_is_inputs", False) is True


def test_inputs_accepts_scalar_index():
    """A scalar GenericIndex field is accepted without error."""

    @inputs
    class Inputs:
        x: Index

    idx = Index("x", 1.0)
    inst = Inputs(x=idx)
    assert inst.x is idx


def test_inputs_accepts_list_of_indexes():
    """A list[GenericIndex] field is accepted without error."""

    @inputs
    class Inputs:
        xs: list

    idxs = [Index("a", 1.0), Index("b", 2.0)]
    inst = Inputs(xs=idxs)
    assert inst.xs is idxs


def test_inputs_accepts_dict_of_indexes():
    """A dict[str, GenericIndex] field is accepted without error."""

    @inputs
    class Inputs:
        xs: dict

    d = {"a": Index("a", 1.0)}
    inst = Inputs(xs=d)
    assert inst.xs is d


def test_inputs_rejects_scalar_non_index():
    """A non-GenericIndex scalar value raises TypeError."""

    @inputs
    class Inputs:
        x: Index

    with pytest.raises(TypeError, match="expected GenericIndex"):
        Inputs(x="not_an_index")  # type: ignore[arg-type]


def test_inputs_rejects_list_with_non_index_element():
    """A list containing a non-GenericIndex element raises TypeError with field[i] context."""

    @inputs
    class Inputs:
        xs: list

    with pytest.raises(TypeError, match=r"xs\[0\].*expected GenericIndex"):
        Inputs(xs=["bad"])  # type: ignore[arg-type]


def test_inputs_rejects_dict_with_non_index_value():
    """A dict with a non-GenericIndex value raises TypeError with field['key'] context."""

    @inputs
    class Inputs:
        xs: dict

    with pytest.raises(TypeError, match=r"xs\['k'\].*expected GenericIndex"):
        Inputs(xs={"k": 42})  # type: ignore[arg-type]


def test_inputs_empty_list_is_valid():
    """An empty list field passes validation."""

    @inputs
    class Inputs:
        xs: list

    assert Inputs(xs=[]).xs == []


def test_inputs_empty_dict_is_valid():
    """An empty dict field passes validation."""

    @inputs
    class Inputs:
        xs: dict

    assert Inputs(xs={}).xs == {}


def test_inputs_timeseries_index_accepted():
    """TimeseriesIndex (a GenericIndex subclass) is accepted by @inputs."""

    @inputs
    class Inputs:
        ts: TimeseriesIndex

    ts = TimeseriesIndex("ts")
    inst = Inputs(ts=ts)
    assert inst.ts is ts


def test_inputs_supports_both_call_forms():
    """@inputs and @inputs() both work."""

    @inputs
    class A:
        x: Index

    @inputs()
    class B:
        x: Index

    idx = Index("x", 1.0)
    assert A(x=idx).x is idx
    assert B(x=idx).x is idx


# ---------------------------------------------------------------------------
# @outputs
# ---------------------------------------------------------------------------


def test_outputs_decorator_stamps_marker():
    """@outputs sets _is_outputs = True on the decorated class."""

    @outputs
    class Outputs:
        y: Index

    assert getattr(Outputs, "_is_outputs", False) is True


def test_outputs_validates_fields():
    """@outputs validates that field values are GenericIndex instances."""

    @outputs
    class Outputs:
        y: Index

    with pytest.raises(TypeError, match="expected GenericIndex"):
        Outputs(y=99)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# @expose
# ---------------------------------------------------------------------------


def test_expose_decorator_stamps_marker():
    """@expose sets _is_expose = True on the decorated class."""

    @expose
    class Expose:
        z: Index

    assert getattr(Expose, "_is_expose", False) is True


def test_expose_validates_fields():
    """@expose validates that field values are GenericIndex instances."""

    @expose
    class Expose:
        z: Index

    with pytest.raises(TypeError, match="expected GenericIndex"):
        Expose(z="bad")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# @config
# ---------------------------------------------------------------------------


def test_config_decorator_applies_dataclass():
    """@config applies @dataclass so the class becomes a dataclass."""

    @config
    class Config:
        policy: str = "default"

    assert dataclasses.is_dataclass(Config)


def test_config_decorator_stamps_marker():
    """@config sets _is_config = True on the decorated class."""

    @config
    class Config:
        policy: str = "default"

    assert getattr(Config, "_is_config", False) is True


def test_config_accepts_plain_values():
    """Plain, non-Index values (str, dict, list) are accepted without error."""

    @config
    class Config:
        policy: str
        lookup: dict
        selectors: list

    c = Config(policy="peak", lookup={"a": 1}, selectors=["x", "y"])
    assert c.policy == "peak"
    assert c.lookup == {"a": 1}
    assert c.selectors == ["x", "y"]


def test_config_supports_default_values():
    """A Config field with a default value can be omitted at construction time.

    @config wraps @dataclass, so ordinary dataclass default-value semantics
    apply: declaring `policy: str = "default"` makes `policy` optional.
    """

    @config
    class Config:
        policy: str = "default"
        retries: int = 3

    assert Config().policy == "default"
    assert Config().retries == 3
    assert Config(policy="peak").policy == "peak"
    assert Config(policy="peak").retries == 3  # untouched fields keep their default


def test_config_rejects_generic_index_field():
    """A Config field holding a GenericIndex raises TypeError.

    This is the opposite validation direction from @inputs/@outputs/@expose,
    which require a GenericIndex: @config fields are graph-inert and must
    never become a side channel into the graph.
    """

    @config
    class Config:
        x: Index

    with pytest.raises(TypeError, match="must not hold a GenericIndex"):
        Config(x=Index("x", 1.0))  # type: ignore[arg-type]


def test_config_rejects_generic_index_in_list_field():
    """A Config list field containing a GenericIndex raises TypeError with field[i] context."""

    @config
    class Config:
        xs: list

    with pytest.raises(TypeError, match=r"xs\[0\].*must not hold a GenericIndex"):
        Config(xs=[Index("x", 1.0)])  # type: ignore[arg-type]


def test_config_rejects_generic_index_in_dict_field():
    """A Config dict field containing a GenericIndex raises TypeError with field['key'] context."""

    @config
    class Config:
        xs: dict

    with pytest.raises(TypeError, match=r"xs\['k'\].*must not hold a GenericIndex"):
        Config(xs={"k": Index("x", 1.0)})  # type: ignore[arg-type]


def test_config_rejects_generic_index_nested_in_raw_outputs_dataclass():
    """A Config field holding a raw @outputs dataclass with a GenericIndex field raises TypeError.

    @config's own GenericIndex check must recurse into nested @outputs/@expose
    dataclass values, not just check the field's own direct value — mirroring
    the recursion @inputs/@outputs/@expose already perform in the opposite
    direction (accepting, rather than rejecting, a GenericIndex).
    """

    @outputs
    class Inner:
        a: Index

    @config
    class Config:
        inner: Inner  # type: ignore[arg-type]  # deliberately wrong: nests a GenericIndex

    a = Index("a", 1.0)
    with pytest.raises(TypeError, match="must not hold a GenericIndex"):
        Config(inner=Inner(a=a))


def test_config_rejects_generic_index_nested_in_outputs_proxy():
    """A Config field holding an IOProxy wrapping @outputs with a GenericIndex raises TypeError."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        def compute(self, inp: Inputs) -> Outputs:
            return LeafModel.Outputs(y=Index("y", inp.x))

    @config
    class Config:
        leaf_out: LeafModel.Outputs  # type: ignore[arg-type]  # IOProxy wrapping @outputs

    x = Index("x", 1.0)
    leaf = LeafModel(inputs=LeafModel.Inputs(x=x))
    with pytest.raises(TypeError, match="must not hold a GenericIndex"):
        Config(leaf_out=leaf.outputs)


def test_config_rejects_generic_index_in_list_nested_inside_outputs_dataclass():
    """A GenericIndex hidden in a list field of a nested @outputs dataclass is still caught.

    Exercises the recursive helper's own list-handling branch (reached only
    when recursing into a nested dataclass's field, as opposed to the
    top-level list check @config already performed directly).
    """

    @outputs
    class Inner:
        items: list

    @config
    class Config:
        inner: Inner  # type: ignore[arg-type]  # nested @outputs dataclass with a list field

    a = Index("a", 1.0)
    with pytest.raises(TypeError, match="must not hold a GenericIndex"):
        Config(inner=Inner(items=[a]))


def test_config_rejects_generic_index_in_dict_nested_inside_outputs_dataclass():
    """A GenericIndex hidden in a dict field of a nested @outputs dataclass is still caught.

    Exercises the recursive helper's own dict-handling branch (reached only
    when recursing into a nested dataclass's field, as opposed to the
    top-level dict check @config already performed directly).
    """

    @outputs
    class Inner:
        items: dict

    @config
    class Config:
        inner: Inner  # type: ignore[arg-type]  # nested @outputs dataclass with a dict field

    a = Index("a", 1.0)
    with pytest.raises(TypeError, match="must not hold a GenericIndex"):
        Config(inner=Inner(items={"k": a}))


def test_config_rejects_generic_index_nested_in_plain_dataclass():
    """A Config field holding a plain (undecorated) nested dataclass with a GenericIndex raises TypeError.

    The recursion isn't limited to @outputs/@expose-marked dataclasses —
    any nested dataclass instance is walked, since a GenericIndex smuggled
    inside one would be just as invisible to Scenario/inspection.
    """

    @dataclasses.dataclass
    class PlainInner:
        a: Index

    @config
    class Config:
        inner: PlainInner  # type: ignore[arg-type]  # deliberately wrong: nests a GenericIndex

    with pytest.raises(TypeError, match=r"inner\.a.*must not hold a GenericIndex"):
        Config(inner=PlainInner(a=Index("a", 1.0)))


def test_config_accepts_plain_dataclass_without_generic_index():
    """A Config field holding a plain nested dataclass with no GenericIndex is accepted."""

    @dataclasses.dataclass
    class PlainInner:
        threshold: float
        tag: str

    @config
    class Config:
        inner: PlainInner

    c = Config(inner=PlainInner(threshold=0.5, tag="x"))
    assert c.inner.threshold == 0.5
    assert c.inner.tag == "x"


def test_config_rejects_generic_index_error_names_the_nested_path():
    """The raised error identifies the exact nested field, not just the outer Config field."""

    @outputs
    class Inner:
        a: Index

    @config
    class Config:
        inner: Inner  # type: ignore[arg-type]

    with pytest.raises(TypeError, match=r"Config\.inner\.a: Config fields must not hold a GenericIndex"):
        Config(inner=Inner(a=Index("a", 1.0)))


def test_config_supports_both_call_forms():
    """@config and @config() both work."""

    @config
    class A:
        policy: str

    @config()
    class B:
        policy: str

    assert A(policy="a").policy == "a"
    assert B(policy="b").policy == "b"


# ---------------------------------------------------------------------------
# Deprecation warning for plain @dataclass
# ---------------------------------------------------------------------------


def test_inputs_decorator_no_deprecation_warning():
    """Using @inputs does not trigger any DeprecationWarning."""

    @inputs
    class Inputs:
        x: Index

    x = Index("x", 1.0)

    class M(Model, legacy=True):
        def __init__(self) -> None:
            super().__init__("M", inputs=Inputs(x=x))

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        M()  # must not raise


# ---------------------------------------------------------------------------
# Integration: @inputs / @outputs / @expose with Model
# ---------------------------------------------------------------------------


def test_model_uses_inputs_proxy_from_decorated_class():
    """model.inputs.x and model.outputs.y are accessible after construction."""

    @inputs
    class Inputs:
        x: Index

    @outputs
    class Outputs:
        y: Index

    x = Index("x", 1.0)
    y = Index("y", x.node + x.node)

    class M(Model, legacy=True):
        def __init__(self) -> None:
            super().__init__(
                "M",
                inputs=Inputs(x=x),
                outputs=Outputs(y=y),
            )

    m = M()
    assert m.inputs.x is x
    assert m.outputs.y is y


def test_model_expose_decorated_class():
    """model.expose.internal is accessible when @expose is used."""

    @expose
    class Expose:
        internal: Index

    internal = Index("internal", 3.14)

    class M(Model, legacy=True):
        def __init__(self) -> None:
            super().__init__("M", expose=Expose(internal=internal))

    m = M()
    assert m.expose.internal is internal


# ---------------------------------------------------------------------------
# Nested expose: IOProxy wrapping @expose (sub-model diagnostics)
# ---------------------------------------------------------------------------


def test_expose_accepts_nested_expose_proxy():
    """@expose fields may hold an IOProxy wrapping an @expose dataclass."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        @expose
        class Expose:
            mid: Index

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            mid = Index("mid", inp.x)
            return LeafModel.Outputs(y=mid), LeafModel.Expose(mid=mid)

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf: LeafModel.Expose  # IOProxy wrapping @expose

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf=_leaf.expose)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    assert m.expose.leaf is not None


def test_nested_expose_proxy_attribute_access():
    """m.expose.leaf.mid returns the correct sub-model intermediate index."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        @expose
        class Expose:
            mid: Index

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            mid = Index("mid", inp.x)
            return LeafModel.Outputs(y=mid), LeafModel.Expose(mid=mid)

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf: LeafModel.Expose

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf=_leaf.expose)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    assert m.expose.leaf.mid is m.expose.leaf.mid  # same object each call


def test_nested_expose_proxy_indexes_reachable():
    """Indexes inside a nested expose proxy appear in model.indexes."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        @expose
        class Expose:
            mid: Index

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            mid = Index("mid", inp.x)
            return LeafModel.Outputs(y=mid), LeafModel.Expose(mid=mid)

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf: LeafModel.Expose

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf=_leaf.expose)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    mid = m.expose.leaf.mid
    assert any(idx is mid for idx in m.indexes)


# ---------------------------------------------------------------------------
# Nested expose: IOProxy wrapping @outputs (sub-model outputs for inspection)
# ---------------------------------------------------------------------------


def test_expose_accepts_nested_outputs_proxy():
    """@expose fields may hold an IOProxy wrapping an @outputs dataclass."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        def compute(self, inp: Inputs) -> Outputs:
            return LeafModel.Outputs(y=Index("y", inp.x))

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf_out: LeafModel.Outputs  # IOProxy wrapping @outputs

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf_out=_leaf.outputs)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    assert m.expose.leaf_out is not None


def test_nested_outputs_proxy_attribute_access():
    """m.expose.leaf_out.y returns the same object as the wired root output."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        def compute(self, inp: Inputs) -> Outputs:
            return LeafModel.Outputs(y=Index("y", inp.x))

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf_out: LeafModel.Outputs

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf_out=_leaf.outputs)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    # The inspectable output is the same object as the wired root output
    assert m.expose.leaf_out.y is m.outputs.z


def test_nested_outputs_proxy_indexes_reachable():
    """Indexes inside a nested outputs proxy appear in model.indexes."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        def compute(self, inp: Inputs) -> Outputs:
            return LeafModel.Outputs(y=Index("y", inp.x))

    @define("Root")
    class RootModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            z: Index

        @expose
        class Expose:
            leaf_out: LeafModel.Outputs

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            _leaf = LeafModel(inputs=LeafModel.Inputs(x=inp.x))
            return RootModel.Outputs(z=_leaf.outputs.y), RootModel.Expose(leaf_out=_leaf.outputs)

    x = Index("x", 1.0)
    m = RootModel(inputs=RootModel.Inputs(x=x))
    leaf_y = m.expose.leaf_out.y
    assert any(idx is leaf_y for idx in m.indexes)


# ---------------------------------------------------------------------------
# Nested expose: raw @expose dataclass (direct instantiation)
# ---------------------------------------------------------------------------


def test_expose_accepts_raw_expose_dataclass():
    """@expose fields may hold a raw @expose-decorated dataclass instance."""

    @expose
    class Inner:
        a: Index

    @expose
    class Outer:
        inner: Inner  # raw @expose dataclass, not an IOProxy

    a = Index("a", 7.0)
    outer = Outer(inner=Inner(a=a))  # must not raise
    assert outer.inner.a is a


def test_raw_expose_dataclass_indexes_reachable():
    """Indexes inside a raw nested @expose dataclass appear in model.indexes."""

    @expose
    class Inner:
        a: Index

    @expose
    class Outer:
        inner: Inner

    a = Index("a", 7.0)

    class M(Model, legacy=True):
        def __init__(self) -> None:
            super().__init__("M", expose=Outer(inner=Inner(a=a)))

    m = M()
    assert any(idx is a for idx in m.indexes)


def test_expose_accepts_raw_outputs_dataclass():
    """@expose fields may hold a raw @outputs-decorated dataclass instance."""

    @outputs
    class Inner:
        a: Index

    @expose
    class Outer:
        inner: Inner  # raw @outputs dataclass, not an IOProxy

    a = Index("a", 7.0)
    outer = Outer(inner=Inner(a=a))  # must not raise
    assert outer.inner.a is a


def test_raw_outputs_dataclass_indexes_reachable():
    """Indexes inside a raw nested @outputs dataclass appear in model.indexes."""

    @outputs
    class Inner:
        a: Index

    @expose
    class Outer:
        inner: Inner

    a = Index("a", 7.0)

    class M(Model, legacy=True):
        def __init__(self) -> None:
            super().__init__("M", expose=Outer(inner=Inner(a=a)))

    m = M()
    assert any(idx is a for idx in m.indexes)


# ---------------------------------------------------------------------------
# @outputs must not accept @expose values (the reverse direction is fine)
# ---------------------------------------------------------------------------


def test_outputs_rejects_raw_expose_dataclass():
    """An @outputs field must not hold a raw @expose dataclass instance.

    @outputs is the model's public contract; @expose is for non-contractual,
    internal diagnostics only. Accepting an @expose value here would let
    diagnostic-only data silently leak into the contractual outputs surface.
    """

    @expose
    class Inner:
        a: Index

    @outputs
    class Outer:
        inner: Inner  # type: ignore[arg-type]  # deliberately wrong marker

    a = Index("a", 7.0)
    with pytest.raises(TypeError, match="must not hold an @expose value"):
        Outer(inner=Inner(a=a))


def test_outputs_rejects_nested_expose_proxy():
    """An @outputs field must not hold an IOProxy wrapping an @expose dataclass."""

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        @expose
        class Expose:
            mid: Index

        def compute(self, inp: Inputs) -> tuple[Outputs, Expose]:
            mid = Index("mid", inp.x)
            return LeafModel.Outputs(y=mid), LeafModel.Expose(mid=mid)

    @outputs
    class BadOuter:
        leaf: LeafModel.Expose  # type: ignore[arg-type]  # IOProxy wrapping @expose, disallowed here

    x = Index("x", 1.0)
    leaf = LeafModel(inputs=LeafModel.Inputs(x=x))
    with pytest.raises(TypeError, match="must not hold an IOProxy wrapping an @expose value"):
        BadOuter(leaf=leaf.expose)


def test_expose_still_accepts_nested_outputs_proxy_after_marker_check():
    """The reverse direction — @expose holding an IOProxy wrapping @outputs — remains allowed.

    Regression guard for the #236 fix: adding the @outputs->@expose rejection
    must not affect this pre-existing, still-valid direction.
    """

    @define("Leaf")
    class LeafModel(Model):
        @inputs
        class Inputs:
            x: Index

        @outputs
        class Outputs:
            y: Index

        def compute(self, inp: Inputs) -> Outputs:
            return LeafModel.Outputs(y=Index("y", inp.x))

    @expose
    class Outer:
        leaf_out: LeafModel.Outputs  # IOProxy wrapping @outputs — still fine

    x = Index("x", 1.0)
    leaf = LeafModel(inputs=LeafModel.Inputs(x=x))
    outer = Outer(leaf_out=leaf.outputs)  # must not raise
    assert outer.leaf_out is not None


# ---------------------------------------------------------------------------
# FIXED_AXES shape verification at the contract boundary
# ---------------------------------------------------------------------------


def test_field_with_matching_shape_is_accepted():
    """A TimeseriesIndex value satisfies a field annotated TimeseriesIndex."""

    @inputs
    class Inputs:
        field: TimeseriesIndex

    ts = TimeseriesIndex("ts", np.array([1.0, 2.0, 3.0]))
    inst = Inputs(field=ts)
    assert inst.field is ts


def test_field_with_mismatched_shape_is_rejected():
    """A value whose output_axes disagrees with the field's FIXED_AXES raises.

    Previously silent (pyright-only): field: TimeseriesIndex historically
    carried no runtime check at all, only isinstance(val, GenericIndex).
    """
    x = Axis("x", DOMAIN)

    @inputs
    class Inputs:
        field: TimeseriesIndex

    mismatched = Index("field", np.array([1.0, 2.0]), axes=(x,))
    with pytest.raises(ValueError, match=r"declared axes .* do not match the actual output_axes"):
        Inputs(field=mismatched)  # type: ignore[arg-type]


def test_structurally_equivalent_but_unrelated_class_is_accepted():
    """A value from a *different* class satisfies the field, if its axes match.

    The check is purely structural (output_axes), never isinstance: a
    hand-rolled index type sharing no inheritance with TimeseriesIndex still
    satisfies a field: TimeseriesIndex slot as long as FIXED_AXES agree.
    This is what lets independently-authored components interoperate
    without agreeing on a common class hierarchy for the same shape.
    """

    class TimeIndex(Index):
        FIXED_AXES = (TIME_AXIS,)

        def __init__(self, name: str, value=None) -> None:
            super().__init__(name, value, axes=self.FIXED_AXES)

    @inputs
    class Inputs:
        field: TimeseriesIndex

    ti = TimeIndex("ti", np.array([1.0, 2.0]))
    inst = Inputs(field=ti)  # type: ignore[arg-type]  # pyright can't see the structural match; that's the point
    assert inst.field is ti


def test_field_without_fixed_axes_is_unchecked():
    """A plain Index field (no FIXED_AXES) accepts any shape, same as before this feature."""

    @inputs
    class Inputs:
        field: Index

    x = Axis("x", DOMAIN)
    val = Index("field", np.array([1.0, 2.0]), axes=(x,))
    inst = Inputs(field=val)  # must not raise
    assert inst.field is val


def test_list_field_checks_each_element():
    """list[TimeseriesIndex] verifies every element's shape independently."""

    @inputs
    class Inputs:
        fields: list[TimeseriesIndex]

    good = TimeseriesIndex("good", np.array([1.0, 2.0]))
    bad = Index("bad", np.array([1.0, 2.0]), axes=(Axis("x", DOMAIN),))
    Inputs(fields=[good])  # must not raise
    with pytest.raises(ValueError, match=r"fields\[0\]: declared axes"):
        Inputs(fields=[bad])  # type: ignore[arg-type]


def test_dict_field_checks_each_value():
    """dict[str, TimeseriesIndex] verifies every value's shape independently."""

    @inputs
    class Inputs:
        fields: dict[str, TimeseriesIndex]

    good = TimeseriesIndex("good", np.array([1.0, 2.0]))
    bad = Index("bad", np.array([1.0, 2.0]), axes=(Axis("x", DOMAIN),))
    Inputs(fields={"a": good})  # must not raise
    with pytest.raises(ValueError, match=r"fields\['b'\]: declared axes"):
        Inputs(fields={"b": bad})  # type: ignore[arg-type]


def test_unresolvable_annotation_falls_back_to_no_check():
    """An annotation typing.get_type_hints cannot resolve is treated as having no declared shape.

    Not a special case in the implementation: any GenericIndex is still
    accepted regardless, exactly as for a plain Index field.
    """

    @inputs
    class Inputs:
        field: "NameNotDefinedAnywhere"  # type: ignore[name-defined]  # noqa: F821

    x = Axis("x", DOMAIN)
    val = Index("field", np.array([1.0, 2.0]), axes=(x,))
    inst = Inputs(field=val)  # must not raise despite the unresolvable annotation
    assert inst.field is val


def test_field_requires_the_declared_axis_type():
    """A value whose axis is less specific than the field's FIXED_AXES type is rejected."""

    @inputs
    class Inputs:
        field: TimeseriesIndex

    untyped = Index("untyped", np.array([1.0, 2.0]), axes=(Axis("time", DOMAIN),))
    with pytest.raises(
        ValueError,
        match=r"Inputs\.field: requires axis 'time' typed TimeType\(\), but the value's axis is untyped\. "
        r"Declare the axis type on the value",
    ):
        Inputs(field=untyped)  # type: ignore[arg-type]


def test_field_requires_the_declared_labels():
    """A labelled contract axis rejects a value over a set axis without those labels."""
    zone = DomainAxis("zone", type=SetType(labels=("n", "s")))

    class ZoneIndex(Index, axes=(zone,)): ...

    @inputs
    class Inputs:
        field: ZoneIndex

    sized = Index("sized", np.array([1.0, 2.0]), axes=(DomainAxis("zone", type=SetType(length=2)),))
    with pytest.raises(
        ValueError,
        match=r"requires axis 'zone' typed SetType\(labels=\('n', 's'\)\), "
        r"but the value's axis is typed SetType\(length=2\)",
    ):
        Inputs(field=sized)  # type: ignore[arg-type]


def test_field_accepts_a_more_specific_axis_type():
    """A generic contract axis accepts a value whose axis carries more (e.g. a length)."""
    generic = DomainAxis("hour", type=TimeType())

    class HourIndex(Index, axes=(generic,)): ...

    @inputs
    class Inputs:
        field: HourIndex

    specific = Index("specific", np.zeros(24), axes=(DomainAxis("hour", type=TimeType(length=24)),))
    assert Inputs(field=specific).field is specific  # type: ignore[arg-type]


def test_field_with_conflicting_axis_type_is_rejected():
    """A value whose axis type conflicts with the field's is rejected."""

    @inputs
    class Inputs:
        field: TimeseriesIndex

    other = Index("other", np.array([1.0, 2.0]), axes=(DomainAxis("time", type=SetType()),))
    with pytest.raises(ValueError, match=r"axis 'time' is declared with conflicting types"):
        Inputs(field=other)  # type: ignore[arg-type]


def test_field_rejects_a_value_of_the_base_class():
    """A TimeType field rejects a value whose axis is only a SequenceType: the contract is more specific."""

    @inputs
    class Inputs:
        field: TimeseriesIndex

    other = Index("other", np.array([1.0, 2.0]), axes=(DomainAxis("time", type=SequenceType()),))
    with pytest.raises(ValueError, match=r"requires axis 'time' typed TimeType\(\), but the value's axis is typed"):
        Inputs(field=other)  # type: ignore[arg-type]


def test_field_accepts_a_value_of_a_subclass():
    """A SequenceType field accepts a value whose axis is a TimeType, and a SetType field a SetType subclass."""

    @dataclasses.dataclass(frozen=True)
    class Members(SetType):
        pass

    sequence = DomainAxis("time", type=SequenceType())
    members = DomainAxis("zone", type=SetType())

    class SequenceIndex(Index, axes=(sequence,)): ...

    class MembersIndex(Index, axes=(members,)): ...

    @inputs
    class Inputs:
        series: SequenceIndex
        zones: MembersIndex

    series = Index("series", np.zeros(3), axes=(TIME_AXIS,))
    zones = Index("zones", np.zeros(2), axes=(DomainAxis("zone", type=Members(length=2)),))
    checked = Inputs(series=series, zones=zones)  # type: ignore[arg-type]
    assert checked.series is series
    assert checked.zones is zones


def test_list_and_dict_fields_check_each_element_type():
    """Element-wise contract checks include the axis type."""

    @inputs
    class ListInputs:
        fields: list[TimeseriesIndex]

    @inputs
    class DictInputs:
        fields: dict[str, TimeseriesIndex]

    untyped = Index("untyped", np.array([1.0, 2.0]), axes=(Axis("time", DOMAIN),))
    with pytest.raises(ValueError, match=r"fields\[0\]: requires axis 'time' typed TimeType\(\)"):
        ListInputs(fields=[untyped])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"fields\['a'\]: requires axis 'time' typed TimeType\(\)"):
        DictInputs(fields={"a": untyped})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Inline field shapes: Annotated[Index, Axes(...)]
# ---------------------------------------------------------------------------

_TREE = DomainAxis("tree")
_SPECIES = DomainAxis("species", type=SetType(labels=("oak", "pine")))


def test_annotated_axes_field_checks_the_value():
    """An Annotated[Index, Axes(...)] field is checked like a shape-class field, in any axis order."""

    @inputs
    class Inputs:
        species: Annotated[Index, Axes(_TREE, _SPECIES)]

    matching = Index("species", np.zeros((2, 3)), axes=(_SPECIES, _TREE))
    assert Inputs(species=matching).species is matching
    with pytest.raises(ValueError, match=r"Inputs.species: declared axes .* do not match"):
        Inputs(species=Index("other", np.zeros(3), axes=(_TREE,)))


def test_annotated_axes_field_requires_the_declared_types():
    """The value's axes must carry the declared types, as for a shape-class field."""

    @inputs
    class Inputs:
        species: Annotated[Index, Axes(_SPECIES)]

    unlabelled = Index("species", np.zeros(2), axes=(DomainAxis("species"),))
    with pytest.raises(ValueError, match=r"requires axis 'species' typed SetType\(labels=\('oak', 'pine'\)\)"):
        Inputs(species=unlabelled)


def test_annotated_axes_on_const_and_distribution_fields():
    """Axes(...) annotates a ConstIndex or DistributionIndex field the same way; the base type fixes the kind."""
    from scipy import stats

    @inputs
    class Inputs:
        counts: Annotated[ConstIndex, Axes(_TREE, _SPECIES)]
        growth: Annotated[DistributionIndex, Axes(_TREE)]

    counts = ConstIndex("counts", np.zeros((4, 2)), axes=(_TREE, _SPECIES))
    growth = DistributionIndex("growth", stats.uniform, {"loc": 0.0, "scale": 0.1}, axes=(_TREE,), shape=(4,))
    assert Inputs(counts=counts, growth=growth).growth is growth
    with pytest.raises(ValueError, match=r"Inputs.growth: declared axes .* do not match"):
        Inputs(counts=counts, growth=DistributionIndex("g", stats.uniform, {"loc": 0.0, "scale": 0.1}))


def test_annotated_axes_applies_to_list_and_dict_elements():
    """Axes(...) on the element type of a list or dict field checks each element."""

    @inputs
    class Inputs:
        many: list[Annotated[Index, Axes(_TREE)]]
        named: dict[str, Annotated[Index, Axes(_TREE)]]

    good = Index("g", np.zeros(4), axes=(_TREE,))
    bad = Index("b", 1.0)
    Inputs(many=[good], named={"g": good})
    with pytest.raises(ValueError, match=r"Inputs.many\[1\]: declared axes"):
        Inputs(many=[good, bad], named={})
    with pytest.raises(ValueError, match=r"Inputs.named\['b'\]: declared axes"):
        Inputs(many=[], named={"b": bad})


def test_annotated_without_axes_uses_the_annotated_type():
    """Other Annotated metadata leaves the check to the annotated type (here a shape class)."""

    @inputs
    class Inputs:
        series: Annotated[TimeseriesIndex, "documentation"]
        free: Annotated[Index, "documentation"]

    with pytest.raises(ValueError, match=r"Inputs.series: declared axes"):
        Inputs(series=Index("s", 1.0), free=Index("f", 1.0))  # type: ignore[arg-type]
    Inputs(series=TimeseriesIndex("s", np.zeros(3)), free=Index("f", np.zeros(2), axes=(_TREE,)))


def test_axes_marker():
    """Axes lists distinct axes and compares by them, in order."""
    assert Axes(_TREE, _SPECIES) == Axes(_TREE, _SPECIES)
    assert Axes(_TREE, _SPECIES) != Axes(_SPECIES, _TREE)
    assert Axes(_TREE, _SPECIES) != (_TREE, _SPECIES)
    assert hash(Axes(_TREE)) == hash(Axes(_TREE))
    assert repr(Axes(_TREE)) == f"Axes({_TREE!r})"
    with pytest.raises(ValueError, match=r"Axes\(tree, tree\) lists an axis more than once"):
        Axes(_TREE, _TREE)
