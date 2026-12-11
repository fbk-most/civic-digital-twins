"""Contract decorators for :class:`~.model.Model` subclasses.

``@define``, ``@functions``, ``@config``, ``@inputs``, ``@outputs``, and
``@expose`` extend the bare ``@dataclass`` convention with purpose-specific
decorators that make intent explicit and validate field types at
construction time.
"""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import sys
import typing
from collections.abc import Callable, Iterator
from typing import Any, Literal, TypeVar, dataclass_transform, overload

from ..axes import Axis, _same_type_declaration
from .index import Axes, GenericIndex, _verify_declared_axes
from .model import ConfigTypeMismatchError

__all__ = ["config", "define", "expose", "functions", "inputs", "outputs"]

_T = TypeVar("_T")

_MISSING = object()


# ---------------------------------------------------------------------------
# @functions
# ---------------------------------------------------------------------------


def functions(
    _cls: type | None = None,
    *,
    extra: Literal["allow", "forbid"] = "allow",
) -> Any:
    """Declare an explicit function contract on a :class:`~.model.Model` subclass.

    Annotated fields are **explicit** (declared) functions: the caller must
    supply a :class:`~..engine.numpybackend.executor.Functor` for each one.
    Extra keyword arguments passed to the decorated class constructor go into
    ``_extra`` and are treated as **implicit** functions promoted by the
    caller — they are claimed by :class:`~.model.Model` at construction time
    for any matching :class:`~..engine.frontend.graph.function_call` node in
    the model's own subgraph.

    Parameters
    ----------
    extra:
        ``"allow"`` (default) — undeclared keyword arguments are stored in
        ``_extra`` and used for ancestor-level implicit-function promotion.
        ``"forbid"`` — undeclared keyword arguments raise :class:`TypeError`
        at construction time, enforcing a strict contract.

    Examples
    --------
    Declare and wire an explicit function::

        from civic_digital_twins.dt_model import Model, functions, inputs, outputs, NumpyBackend
        from civic_digital_twins.dt_model.engine.frontend import graph

        class TrafficModel(Model):

            @inputs
            class Inputs:
                ts_inflow: TimeseriesIndex

            @functions
            class Functions:
                ts_solve: Functor     # required explicit function

            def __init__(self, inputs: Inputs, *, fns: Functions) -> None:
                traffic = TimeseriesIndex(
                    "traffic",
                    graph.function_call("ts_solve", inputs.ts_inflow.node),
                )
                super().__init__("Traffic", inputs=inputs, functions=fns)

        model = TrafficModel(
            TrafficModel.Inputs(ts_inflow=ts_inflow),
            fns=TrafficModel.Functions(ts_solve=NumpyBackend.adapt(_ts_solve)),
        )

    Promote an implicit function from a parent::

        class MobilityModel(Model):
            def __init__(self, inputs: TrafficModel.Inputs) -> None:
                self.traffic = TrafficModel(
                    inputs,
                    fns=TrafficModel.Functions(
                        ts_solve=NumpyBackend.adapt(_ts_solve),
                        smooth=NumpyBackend.adapt(_smooth),   # implicit, goes into _extra
                    ),
                )
                super().__init__("Mobility", inputs=inputs)
    """

    def decorator(cls: type) -> type:
        declared: dict[str, Any] = {name: ann for name, ann in cls.__annotations__.items() if not name.startswith("_")}
        extra_mode = extra

        def __init__(self: Any, **kwargs: Any) -> None:
            extra_kw: dict[str, Any] = {}
            for k, v in kwargs.items():
                if k in declared:
                    setattr(self, k, v)
                else:
                    extra_kw[k] = v

            for name in declared:
                if name not in self.__dict__:
                    default = getattr(type(self), name, _MISSING)
                    if default is _MISSING:
                        raise TypeError(f"{cls.__name__}() missing required argument: {name!r}")
                    setattr(self, name, default)

            if extra_mode == "forbid" and extra_kw:
                raise TypeError(f"{cls.__name__}() got unexpected keyword arguments: {sorted(extra_kw)}")
            self._extra = extra_kw

        def items(self: Any) -> Iterator[tuple[str, Any]]:
            """Yield ``(name, functor)`` pairs for declared fields then extra fields."""
            for name in declared:
                yield name, getattr(self, name)
            yield from self._extra.items()

        def __repr__(self: Any) -> str:
            declared_parts = [f"{name}={getattr(self, name)!r}" for name in declared]
            extra_parts = [f"{k}={v!r}" for k, v in self._extra.items()]
            return f"{type(self).__name__}({', '.join(declared_parts + extra_parts)})"

        cls.__init__ = __init__  # type: ignore[assignment]
        cls.items = items  # type: ignore[assignment]
        cls.__repr__ = __repr__  # type: ignore[assignment]
        cls._declared = frozenset(declared)
        cls._extra_mode = extra_mode
        cls._is_functions = True

        return cls

    if _cls is not None:
        return decorator(_cls)
    return decorator


# ---------------------------------------------------------------------------
# @config
# ---------------------------------------------------------------------------


def _validate_config_field(cls_name: str, field_name: str, val: Any) -> None:
    """Raise :class:`TypeError` if *val* holds, wraps, or nests a :class:`~.index.GenericIndex`.

    ``@config`` fields are plain, graph-inert, construction-time-only data —
    the opposite direction from :func:`_validate_index_field`, which
    *requires* a ``GenericIndex``. A ``GenericIndex`` value belongs in
    ``Inputs`` instead, where it can be part of the graph, swept per ensemble
    member, and overridden via ``Scenario``.

    Recurses into an ``IOProxy`` (unwrapped via ``_dc``), any nested
    dataclass instance's own fields, and plain ``list``/``dict`` containers —
    not just a ``GenericIndex`` held directly — so a value smuggled several
    layers down (e.g. a sub-model's ``.outputs``/``.expose`` proxy) is still
    caught, and can't quietly become invisible to ``Scenario``/inspection.
    *field_name* grows a dotted/indexed path as recursion descends, so the
    raised error points at the exact nested location, not just the outer field.
    """
    if isinstance(val, GenericIndex):
        raise TypeError(f"{cls_name}.{field_name}: Config fields must not hold a GenericIndex; use Inputs instead.")
    _dc = getattr(val, "_dc", val)
    if dataclasses.is_dataclass(_dc) and not isinstance(_dc, type):
        for f in dataclasses.fields(_dc):  # type: ignore[arg-type]
            _validate_config_field(cls_name, f"{field_name}.{f.name}", getattr(_dc, f.name))
        return
    if isinstance(val, list):
        for i, item in enumerate(val):
            _validate_config_field(cls_name, f"{field_name}[{i}]", item)
        return
    if isinstance(val, dict):
        for k, item in val.items():
            _validate_config_field(cls_name, f"{field_name}[{k!r}]", item)
        return


@overload
def config(_cls: type[_T]) -> type[_T]: ...
@overload
def config(_cls: None = ...) -> Callable[[type[_T]], type[_T]]: ...
@dataclass_transform(field_specifiers=(dataclasses.field, dataclasses.Field))
def config(_cls: Any = None) -> Any:
    """Declare the ``Config`` contract for construction-time, non-``Index`` data.

    ``@config`` fields are plain, graph-inert data — policy strings, small
    lookup dicts, selector values — consumed once at construction time by
    :meth:`compute` to pick a formula branch or parametrize a nested
    :class:`~.model_variant.ModelVariant`. Unlike ``@functions``, there is no
    declared/``_extra`` split and no promotion logic: ``@config`` wraps
    ``@dataclass`` directly, exactly like ``@inputs``/``@outputs``/``@expose``.

    Unlike those decorators, a ``Config`` field must **not** hold a
    :class:`~.index.GenericIndex` (scalar, list, or dict thereof) — the
    opposite validation direction, enforcing that ``@config`` never becomes a
    side channel into the graph. Values that should be inspectable, ensemble-
    swept, or ``Scenario``-overridable belong in ``Inputs``, not ``Config``.

    ``Config`` is consumed entirely inside the ``__init__`` that ``@define``
    generates and passed to ``compute(inputs, config=...)``; it is never
    forwarded to :class:`~.model.Model.__init__`, never enters
    ``self.indexes``, and never participates in node-function promotion.

    Examples
    --------
    ::

        from civic_digital_twins.dt_model import Model, config, define, inputs, outputs

        @define("Traffic")
        class TrafficModel(Model):

            @inputs
            class Inputs:
                ts_inflow: TimeseriesIndex

            @config
            class Config:
                policy: str = "default"

            @outputs
            class Outputs:
                ts_traffic: TimeseriesIndex

            def compute(self, inputs: Inputs, *, config: Config) -> Outputs:
                ...  # branch on config.policy

        model = TrafficModel(
            inputs=TrafficModel.Inputs(ts_inflow=ts_inflow),
            config=TrafficModel.Config(policy="peak"),
        )
    """

    def decorator(cls: type) -> type:
        cls = dataclasses.dataclass(cls)
        original_init = cls.__init__

        @functools.wraps(original_init)
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            cls_name = type(self).__name__
            for f in dataclasses.fields(self):  # type: ignore[arg-type]
                _validate_config_field(cls_name, f.name, getattr(self, f.name))

        cls.__init__ = __init__  # type: ignore[assignment]
        cls._is_config = True
        return cls

    if _cls is not None:
        return decorator(_cls)
    return decorator


# ---------------------------------------------------------------------------
# @inputs / @outputs / @expose — shared implementation
# ---------------------------------------------------------------------------


def _validate_index_field(cls_name: str, field_name: str, val: Any, container_marker: str) -> None:
    """Raise :class:`TypeError` if *val* is not a valid IO contract field value.

    Valid shapes: a single :class:`~.index.GenericIndex`, a ``list`` of them,
    a ``dict`` mapping strings to them, a nested ``@expose``-decorated dataclass
    instance, or an ``IOProxy`` wrapping an ``@expose`` or ``@outputs`` dataclass
    (for surfacing sub-model diagnostics and outputs for inspection).

    *container_marker* identifies which decorator (``"_is_inputs"``,
    ``"_is_outputs"``, or ``"_is_expose"``) declared the field being
    validated. It is used to reject an ``@expose``-marked value (raw or
    ``IOProxy``-wrapped) inside an ``@outputs`` field: ``Outputs`` is the
    model's public output contract and must not silently absorb a value
    meant only for non-contractual, internal diagnostics. The reverse
    (an ``@outputs``-marked value nested inside ``@expose``) remains
    allowed — surfacing a sub-model's outputs for inspection is exactly
    what ``@expose`` is for.
    """
    if isinstance(val, GenericIndex):
        return
    val_is_expose = getattr(type(val), "_is_expose", False)
    val_is_outputs = getattr(type(val), "_is_outputs", False)
    if val_is_expose and container_marker == "_is_outputs":
        raise TypeError(
            f"{cls_name}.{field_name}: an @outputs field must not hold an @expose value; got {type(val).__name__}."
        )
    if val_is_expose or val_is_outputs:
        return
    # IOProxy wrapping an @expose or @outputs dataclass (model.expose / model.outputs
    # both return IOProxy, not the raw dataclass)
    _dc = getattr(val, "_dc", None)
    if _dc is not None and getattr(type(_dc), "_is_expose", False):
        if container_marker == "_is_outputs":
            raise TypeError(
                f"{cls_name}.{field_name}: an @outputs field must not hold an IOProxy wrapping "
                f"an @expose value; got {type(_dc).__name__}."
            )
        return
    if _dc is not None and getattr(type(_dc), "_is_outputs", False):
        return
    if isinstance(val, list):
        for i, item in enumerate(val):
            if not isinstance(item, GenericIndex):
                raise TypeError(f"{cls_name}.{field_name}[{i}]: expected GenericIndex, got {type(item).__name__}")
        return
    if isinstance(val, dict):
        for k, item in val.items():
            if not isinstance(item, GenericIndex):
                raise TypeError(f"{cls_name}.{field_name}[{k!r}]: expected GenericIndex, got {type(item).__name__}")
        return
    raise TypeError(f"{cls_name}.{field_name}: expected GenericIndex (or list/dict thereof), got {type(val).__name__}")


def _declared_axes(annotation: Any) -> tuple[Axis, ...] | None:
    """Return the axes a field's resolved annotation declares, or ``None``.

    Recognizes a shape class (a class carrying ``FIXED_AXES``, e.g.
    ``TimeseriesIndex``), an ``Annotated[..., Axes(...)]`` annotation, or a
    ``list[...]``/``dict[str, ...]`` whose element type is one of these.
    Returns ``None`` for anything else — a plain ``Index``/``ConstIndex``/
    ``GenericIndex`` annotation, or an annotation that :func:`typing.get_type_hints`
    could not resolve (left as a string) — so no shape check runs there.
    """
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        base, *metadata = typing.get_args(annotation)
        for item in metadata:
            if isinstance(item, Axes):
                return item.axes
        return _declared_axes(base)
    if origin in (list, dict):
        args = typing.get_args(annotation)
        return _declared_axes(args[-1]) if args else None
    return getattr(annotation, "FIXED_AXES", None)


def _verify_index_field_shape(cls_name: str, field_name: str, declared: tuple[Axis, ...], val: Any) -> None:
    """Verify *val* (or each of its elements) carries exactly *declared* axes, with their types.

    Structural, never nominal (see :func:`~.index._verify_declared_axes`):
    compares ``output_axes`` as a set, regardless of which ``Index``
    subclass produced the value. Each axis must also carry the declared
    domain type or a more specific one (see :func:`_verify_contract_axes`).
    Only applies where *val* is (or contains) a
    :class:`~.index.GenericIndex` — nested ``@expose``/``@outputs``
    dataclasses and ``IOProxy`` fields carry no ``output_axes`` and are left
    to :func:`_validate_index_field`'s own checks.
    """
    if isinstance(val, GenericIndex):
        _verify_contract_axes(f"{cls_name}.{field_name}", declared, val)
    elif isinstance(val, list):
        for i, item in enumerate(val):
            if isinstance(item, GenericIndex):
                _verify_contract_axes(f"{cls_name}.{field_name}[{i}]", declared, item)
    elif isinstance(val, dict):
        for k, item in val.items():
            if isinstance(item, GenericIndex):
                _verify_contract_axes(f"{cls_name}.{field_name}[{k!r}]", declared, item)


def _verify_contract_axes(owner: str, declared: tuple[Axis, ...], index: GenericIndex) -> None:
    """Verify *index* carries the contract's *declared* axes, each typed at least as specifically.

    A contract checks a value built elsewhere and cannot attach types to it,
    so a declared type the value does not carry (e.g. ``SpaceType(spacing=10.0)``
    against an untyped ``x``, or labels against an unlabelled set axis) is an
    error. A value more specific than the contract is accepted.
    """
    actual = index.output_axes
    merged = _verify_declared_axes(owner, declared, actual)
    declared_by_axis = {ax: ax for ax in declared}
    for value_axis, merged_axis in zip(actual, merged, strict=True):
        value_type = getattr(value_axis, "type", None)
        if not _same_type_declaration(getattr(merged_axis, "type", None), value_type):
            declared_type = getattr(declared_by_axis[value_axis], "type", None)
            value_desc = "untyped" if value_type is None else f"typed {value_type!r}"
            raise ValueError(
                f"{owner}: requires axis {value_axis.name!r} typed {declared_type!r}, but the value's axis is "
                f"{value_desc}. Declare the axis type on the value (e.g. pass axes= when building it)."
            )


def _make_io_decorator(marker: str):
    """Return a decorator that wraps ``@dataclass`` and validates ``GenericIndex`` fields.

    The return type is intentionally left to inference so that the overloaded,
    ``@dataclass_transform``-marked ``entry_point`` type is preserved for callers
    (annotating it ``Any`` would erase the decorated class to ``Any``).
    """

    def decorator(cls: type) -> type:
        cls = dataclasses.dataclass(cls)
        original_init = cls.__init__

        # Resolve field annotations once, at decoration time, rather than on
        # every instantiation.  typing.get_type_hints() (rather than
        # dataclasses.fields()[i].type, a string under `from __future__ import
        # annotations`) is what lets us actually look at the annotated class
        # and check it for FIXED_AXES; on failure (an annotation that cannot
        # be resolved), fields default to no declared shape, same as today.
        try:
            hints = typing.get_type_hints(
                cls, globalns=vars(sys.modules[cls.__module__]), localns=vars(cls), include_extras=True
            )
        except Exception:
            hints = {}
        field_axes = {name: _declared_axes(hint) for name, hint in hints.items()}

        @functools.wraps(original_init)
        def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
            original_init(self, *args, **kwargs)
            cls_name = type(self).__name__
            for f in dataclasses.fields(self):  # type: ignore[arg-type]
                val = getattr(self, f.name)
                _validate_index_field(cls_name, f.name, val, marker)
                declared = field_axes.get(f.name)
                if declared is not None:
                    _verify_index_field_shape(cls_name, f.name, declared, val)

        cls.__init__ = __init__  # type: ignore[assignment]
        setattr(cls, marker, True)
        return cls

    # @dataclass_transform lets Pyright synthesize the wrapped @dataclass
    # __init__ from the decorated class's own fields, so that constructing an
    # @inputs/@outputs/@expose class (e.g. ``Model.Inputs(x=...)``) is fully
    # type-checked at call sites without ``# type: ignore[call-arg]``.  It is a
    # static-only marker: ``entry_point`` is returned unchanged at runtime.  The
    # overloads keep the identity of the decorated class (``type[_T]``) so that
    # accessing it through a typed model does not collapse to ``Any``.
    @overload
    def entry_point(_cls: type[_T]) -> type[_T]: ...
    @overload
    def entry_point(_cls: None = ...) -> Callable[[type[_T]], type[_T]]: ...
    @dataclass_transform(field_specifiers=(dataclasses.field, dataclasses.Field))
    def entry_point(_cls: Any = None) -> Any:
        if _cls is not None:
            return decorator(_cls)
        return decorator

    return entry_point


inputs = _make_io_decorator("_is_inputs")
inputs.__name__ = "inputs"
inputs.__doc__ = """Decorator for declaring the ``Inputs`` contract on a :class:`~.model.Model` subclass.

Wraps ``@dataclass`` and validates at construction time that every field
holds a :class:`~.index.GenericIndex`, a ``list`` of them, or a ``dict``
mapping strings to them.

Passing a plain ``@dataclass`` instance as ``inputs=`` to
:class:`~.model.Model` is deprecated; use ``@inputs`` instead.

Examples
--------
::

    from civic_digital_twins.dt_model import Model, inputs, outputs

    class MyModel(Model):

        @inputs
        class Inputs:
            inflow: TimeseriesIndex

        @outputs
        class Outputs:
            traffic: TimeseriesIndex

        def __init__(self, inputs: Inputs) -> None:
            ...
            super().__init__("MyModel", inputs=inputs, outputs=...)
"""

outputs = _make_io_decorator("_is_outputs")
outputs.__name__ = "outputs"
outputs.__doc__ = """Decorator for declaring the ``Outputs`` contract on a :class:`~.model.Model` subclass.

Wraps ``@dataclass`` and validates at construction time that every field
holds a :class:`~.index.GenericIndex`, a ``list`` of them, or a ``dict``
mapping strings to them.

Passing a plain ``@dataclass`` instance as ``outputs=`` to
:class:`~.model.Model` is deprecated; use ``@outputs`` instead.
"""

expose = _make_io_decorator("_is_expose")
expose.__name__ = "expose"
expose.__doc__ = """Decorator for declaring inspectable non-contractual indexes on a :class:`~.model.Model` subclass.

Wraps ``@dataclass`` and validates at construction time that every field holds one of:

* a :class:`~.index.GenericIndex` (scalar, list, or dict thereof), or
* an ``IOProxy`` wrapping an ``@expose``-decorated dataclass — to surface a sub-model's
  diagnostics in bulk (``inflow=_inflow.expose``), or
* an ``IOProxy`` wrapping an ``@outputs``-decorated dataclass — to surface a sub-model's
  outputs for inspection in bulk (``inflow_out=_inflow.outputs``).

Passing a plain ``@dataclass`` instance as ``expose=`` to
:class:`~.model.Model` is deprecated; use ``@expose`` instead.
"""


# ---------------------------------------------------------------------------
# @define
# ---------------------------------------------------------------------------


def define(name: str) -> Callable[[type[_T]], type[_T]]:
    """Declare a leaf :class:`~.model.Model` subclass via a ``compute()`` method.

    Generates a typed ``__init__(self, inputs: Inputs)`` (plus ``fns: Functions``
    when a ``@functions`` inner class is declared, and/or ``config: Config`` when
    a ``@config`` inner class is declared) and wires the result of :meth:`compute`
    into ``super().__init__()`` automatically. ``config`` is passed to
    :meth:`compute` only — it is never forwarded to ``super().__init__()``, since
    ``@config`` fields are graph-inert (see :func:`config`).

    Parameters
    ----------
    name:
        Human-readable model name forwarded to
        :class:`~.model.Model.__init__`.

    Usage
    -----
    Leaf model without ``Expose``::

        @define("Parking")
        class ParkingModel(Model):

            @inputs
            class Inputs:
                pv_tourists: ConditionalDistributionIndex

            @outputs
            class Outputs:
                i_u_parking: Index

            def compute(self, inputs: Inputs) -> Outputs:
                i_u_parking = Index("parking_usage", inputs.pv_tourists * ...)
                return ParkingModel.Outputs(i_u_parking=i_u_parking)

    With ``@functions`` and ``Expose``::

        @define("Traffic")
        class TrafficModel(Model):

            @inputs
            class Inputs:
                ts_inflow: TimeseriesIndex

            @functions
            class Functions:
                ts_solve: Functor

            @outputs
            class Outputs:
                ts_traffic: TimeseriesIndex

            @expose
            class Expose:
                ts_raw: TimeseriesIndex

            def compute(self, inputs: Inputs, *, fns: Functions) -> tuple[Outputs, Expose]:
                ts_raw     = TimeseriesIndex("raw", graph.function_call("ts_solve", inputs.ts_inflow))
                ts_traffic = TimeseriesIndex("traffic", ts_raw * ...)
                return (
                    TrafficModel.Outputs(ts_traffic=ts_traffic),
                    TrafficModel.Expose(ts_raw=ts_raw),
                )

    With ``@config`` (construction-time, non-``Index`` data, e.g. a policy
    selector for a nested :class:`~.model_variant.ModelVariant`)::

        @define("Routing")
        class RoutingModel(Model):

            @inputs
            class Inputs:
                demand: Index

            @config
            class Config:
                policy: str = "shortest_path"

            @outputs
            class Outputs:
                cost: Index

            def compute(self, inputs: Inputs, *, config: Config) -> Outputs:
                cost = Index("cost", inputs.demand * (2.0 if config.policy == "shortest_path" else 1.0))
                return RoutingModel.Outputs(cost=cost)

    Composite / root models that assign sub-model attributes before calling
    ``super().__init__()`` can remain on the direct-``__init__`` path by
    declaring ``legacy=True``::

        class CompositeModel(Model, legacy=True):
            def __init__(self) -> None:
                self.leaf = LeafModel(...)
                ...
                super().__init__("composite", ...)

    Raises
    ------
    TypeError
        At decoration time if ``compute()`` is absent, if both ``compute``
        and ``__init__`` are defined, or if an ``@expose Expose`` class is
        declared but the ``compute`` return annotation does not include
        ``Expose``.
    """

    def decorator(cls: Any) -> Any:
        # Validate class structure at decoration time.
        if "compute" not in cls.__dict__:
            raise TypeError(f"@define({name!r}) requires {cls.__name__} to define a compute() method.")
        if "__init__" in cls.__dict__:
            raise TypeError(f"@define class {cls.__name__} must not define __init__. Implement compute() instead.")

        # Detect @functions inner class via its role marker.
        has_functions = "Functions" in cls.__dict__ and getattr(cls.__dict__["Functions"], "_is_functions", False)

        # Detect @config Config inner class via its role marker, the same way.
        has_config = "Config" in cls.__dict__ and getattr(cls.__dict__["Config"], "_is_config", False)

        # Detect @expose Expose inner class declared directly on this class.
        has_expose_cls = "Expose" in cls.__dict__ and getattr(cls.__dict__["Expose"], "_is_expose", False)

        # Resolve compute()'s return annotation.  Using typing.get_type_hints()
        # rather than .__annotations__ handles `from __future__ import annotations`,
        # which otherwise stores all annotations as strings.
        try:
            hints = typing.get_type_hints(
                cls.compute,
                globalns=vars(sys.modules[cls.__module__]),
                localns=vars(cls),
            )
        except Exception:
            hints = getattr(cls.compute, "__annotations__", {})

        return_hint = hints.get("return", None)
        returns_expose = return_hint is not None and getattr(return_hint, "__origin__", None) is tuple

        # Consistency check: @expose declared → must appear in return annotation.
        if has_expose_cls and not returns_expose:
            raise TypeError(
                f"@define class {cls.__name__} declares an @expose Expose inner class "
                f"but compute() return annotation is not tuple[Outputs, Expose]. "
                f"Update the return annotation to include Expose, or remove the Expose declaration."
            )

        # Capture for closure so the generated __init__ uses the right class in
        # super() even if the @define class is later subclassed.
        _cls = cls
        _name = name
        _returns_expose = returns_expose

        # If Inputs has no declared fields it can be auto-constructed, so
        # make the `inputs` parameter optional (default None → Inputs()).
        _inputs_cls = cls.__dict__.get("Inputs")
        _inputs_is_empty = (
            _inputs_cls is not None
            and dataclasses.is_dataclass(_inputs_cls)
            and len(dataclasses.fields(_inputs_cls)) == 0  # type: ignore[arg-type]
        )

        # Config inner class declared directly on this class, if any — used to
        # validate the `config` argument's type below (see has_config).
        _config_cls = cls.__dict__.get("Config")

        # Shared body for every generated __init__ variant below. `fns`/`config`
        # use the module-level `_MISSING` sentinel (rather than `None`, a valid
        # user value) to distinguish "not declared for this class" from "declared
        # and passed". `config` is threaded into `compute()` only — never into
        # `super().__init__()` — because Config fields are graph-inert and must
        # never reach `_build_node_functions_map` or `self.indexes` (see @config).
        def _run_compute(self: Any, inputs: Any, fns: Any = _MISSING, config: Any = _MISSING) -> None:
            if _inputs_is_empty and inputs is None and _inputs_cls is not None:
                inputs = _inputs_cls()  # type: ignore[operator]

            if config is not _MISSING and _config_cls is not None and not isinstance(config, _config_cls):
                raise ConfigTypeMismatchError(
                    f"{type(self).__name__} expected config of type "
                    f"{_config_cls.__qualname__}, got {type(config).__qualname__} instead."
                )

            compute_kwargs: dict[str, Any] = {}
            if fns is not _MISSING:
                compute_kwargs["fns"] = fns
            if config is not _MISSING:
                compute_kwargs["config"] = config

            if _returns_expose:
                out, exp = self.compute(inputs, **compute_kwargs)
            else:
                out = self.compute(inputs, **compute_kwargs)
                exp = _MISSING

            super_kwargs: dict[str, Any] = {"inputs": inputs, "outputs": out}
            if exp is not _MISSING:
                super_kwargs["expose"] = exp
            if fns is not _MISSING:
                super_kwargs["functions"] = fns
            super(_cls, self).__init__(_name, **super_kwargs)  # type: ignore[misc]

        # Use distinct names per branch to avoid Pyright reportRedeclaration.
        if has_functions and has_config:

            def _init_with_fns_config(self: Any, inputs: Any = None, *, fns: Any, config: Any) -> None:
                _run_compute(self, inputs, fns=fns, config=config)

            cls.__init__ = _init_with_fns_config  # type: ignore[assignment]
        elif has_functions:

            def _init_with_fns(self: Any, inputs: Any = None, *, fns: Any) -> None:
                _run_compute(self, inputs, fns=fns)

            cls.__init__ = _init_with_fns  # type: ignore[assignment]
        elif has_config:

            def _init_with_config(self: Any, inputs: Any = None, *, config: Any) -> None:
                _run_compute(self, inputs, config=config)

            cls.__init__ = _init_with_config  # type: ignore[assignment]
        else:

            def _init_no_fns(self: Any, inputs: Any = None) -> None:
                _run_compute(self, inputs)

            cls.__init__ = _init_no_fns  # type: ignore[assignment]

        cls._is_model_decorated = True
        return cls

    return decorator
