"""Axes: roles, the Axis and DomainAxis classes, domain types, and axis operations.

An axis is identified by its name and role (``DOMAIN``, ``PARAMETER``,
``ENSEMBLE``). A ``DomainAxis`` also carries a domain type (``SetType``,
``SequenceType``, ``TimeType``, ``SpaceType``), which gates the per-axis
operators and may declare the axis's ``length`` and ``labels``.
Same-name axes merge by refinement (``refine_axis``);
``replaced_axis`` gives the axis a value carries after moving between axes;
``union_axes`` and ``filter_by_role`` combine and select axis tuples.

This module is the canonical home for the axis vocabulary shared by all
layers (engine, model, simulation).  Always import axis types and utilities
from here; user code can equivalently use the re-exports in the top-level
``civic_digital_twins.dt_model`` package.  (See ``dt_model/README.md`` for
the module-role convention behind this layout.)
"""

# SPDX-License-Identifier: Apache-2.0

import dataclasses
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

__all__ = [
    "AxisRole",
    "DOMAIN",
    "PARAMETER",
    "ENSEMBLE",
    "Axis",
    "DomainAxis",
    "DomainType",
    "SetType",
    "SequenceType",
    "TimeType",
    "SpaceType",
    "BoundaryCondition",
    "Constant",
    "Dirichlet",
    "Neumann",
    "Reflect",
    "Nearest",
    "Wrap",
    "Linear",
    "TIME_AXIS",
    "declared_labels",
    "declared_length",
    "validate_axis_extent",
    "validate_distinct_axes",
    "validate_value_shape",
    "domain_axis_position",
    "filter_by_role",
    "refine_axis",
    "replaced_axis",
    "union_axes",
]

# Open string type alias — users can define additional roles as plain strings
# following the UPPER_CASE convention.
AxisRole = str

# Built-in role constants.
DOMAIN: AxisRole = "DOMAIN"
PARAMETER: AxisRole = "PARAMETER"
ENSEMBLE: AxisRole = "ENSEMBLE"


class Axis:
    """A named, role-tagged axis object with value-based equality.

    Parameters
    ----------
    name:
        Lower-case string; globally unique within an :class:`EvaluationResult`.
        Names starting with ``_`` are reserved for framework use (e.g.
        ``_ensemble`` for the default ENSEMBLE axis created by
        :class:`~civic_digital_twins.dt_model.simulation.ensemble.DistributionEnsemble`).
    role:
        One of the built-in constants :data:`DOMAIN`, :data:`PARAMETER`,
        :data:`ENSEMBLE`, or a user-defined UPPER_CASE string.

    Notes
    -----
    Equality and hashing are value-based on ``(name, role)``.  Two ``Axis``
    objects with the same *name* and *role* are equal regardless of identity.
    This allows ``Axis("time", DOMAIN)`` constructed at graph-build time to
    match the one in ``axis_layout`` constructed at evaluation time, which is
    required for ``output_axes`` comparisons in
    :meth:`~civic_digital_twins.dt_model.simulation.evaluation.EvaluationResult.expected`.
    """

    __slots__ = ("name", "role")

    def __init__(self, name: str, role: AxisRole) -> None:
        self.name = name
        self.role = role

    def __eq__(self, other: object) -> bool:
        """Return True if name and role match."""
        if isinstance(other, Axis):
            return self.name == other.name and self.role == other.role
        return NotImplemented

    def __hash__(self) -> int:
        """Hash based on name and role."""
        return hash((self.name, self.role))

    def __repr__(self) -> str:
        """Return a concise string representation."""
        return f"Axis({self.name!r}, role={self.role!r})"


class DomainAxis(Axis):
    """A DOMAIN axis carrying an optional static domain type.

    ``DomainAxis`` adds exactly one piece of static modeling metadata over
    :class:`Axis`: a :class:`DomainType` describing what operator vocabulary
    the axis supports (unordered set, ordered sequence, time, space, ...).
    Like ``role``, ``type`` is immutable and functionally determined by the
    axis ``name`` — it is not runtime/execution state. In particular concrete
    runtime ``size`` stays off the axis: an axis identifies a dimension, while
    its evaluated extent is a per-result concern that lives in the execution
    layout. Set and sequence-like types may still carry an optional declared
    ``length`` as a static modeling constraint, and name their positions
    with ``labels``.

    Identity is load-bearing and inherited unchanged from :class:`Axis`:
    equality and hashing stay on ``(name, role)`` only. ``type`` is
    deliberately *excluded* from ``__eq__``/``__hash__`` so a ``DomainAxis``
    remains interchangeable with a plain ``Axis(name, DOMAIN)`` — required
    for ``AxisLayout`` lookups, ``union_axes`` dedup, and cross-version
    serialization round-trips (a snapshot saved with an untyped axis must
    still match the live typed singleton).

    Where same-name axes meet (``union_axes``, the axes an evaluation
    collects, the axis passed to an operator), their types are merged by
    :func:`refine_axis`: compatible declarations combine, conflicting ones
    raise.

    Parameters
    ----------
    name:
        See :class:`Axis`.
    type:
        Optional :class:`DomainType` instance (e.g. ``TimeType()``,
        ``SpaceType(spacing=10.0)``). ``None`` means "untyped": an ordered
        axis, as with :class:`SequenceType`.
    """

    __slots__ = ("type",)

    def __init__(self, name: str, *, type: "DomainType | None" = None) -> None:
        super().__init__(name, DOMAIN)
        self.type = type

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return f"DomainAxis({self.name!r}, type={self.type!r})"


class DomainType(Protocol):
    """Capability descriptor a :class:`DomainAxis` carries; operators dispatch on it.

    Reductions and element-wise operations are universal for any domain
    axis. The types form two families:

    - unordered sets, :class:`SetType`: reductions and selection, by label
      when the type declares labels;
    - ordered axes, :class:`SequenceType`: selection as for sets, and
      ``shift``/``roll``/``diff``/``cumulative``, which follow the order of
      the positions and raise on a ``SetType`` axis.
      It is specialised by :class:`TimeType` (calendar time, currently
      a plain marker) and :class:`SpaceType` (a metric and a boundary
      condition, gating ``gradient``/``laplacian``).

    A set is not a sequence, and a sequence is not a set. An untyped
    (``type=None``) :class:`DomainAxis` is ordered, as with
    :class:`SequenceType`.

    The four classes are frozen dataclasses, and can be subclassed, e.g. by
    a library whose set type carries the network its members belong to. A
    subclass is declared with ``@dataclasses.dataclass(frozen=True)`` and
    adds fields, with ``None`` meaning unspecified, passed by keyword; field
    values are immutable and hashable. State derived from the fields goes in
    ``init=False`` fields set in ``__post_init__``; unification ignores them
    and derives them again. Where same-name axes meet, two
    declarations unify (:func:`refine_axis`): the class of the result is the
    more specific of the two (one must be a subclass of the other), and each
    field is unified on its own — an unspecified field takes the other
    side's value, two values must be equal. The result is one of the two
    declarations when it already carries the unified fields, otherwise a
    new instance built with :func:`dataclasses.replace`. With single
    inheritance, unification does not depend on the order of the
    declarations, however many meet. Creating an instance of a subclass not
    declared as a dataclass, or redeclaring a constructor field of a base
    class with ``init=False``, raises ``TypeError``.
    """


def _require_dataclass_subclass(domain_type: object) -> None:
    """Raise ``TypeError`` unless the class of *domain_type* is a dataclass keeping its base's constructor fields.

    Unification (:func:`refine_axis`) reads a type's declaration from its
    constructor fields and builds merged instances with
    :func:`dataclasses.replace`, so a subclass declares what it adds as
    fields, and does not turn a constructor field of any base class into
    derived state.
    """
    cls = type(domain_type)
    base = next(b for b in cls.__mro__ if b.__module__ == __name__)
    if "__dataclass_fields__" not in cls.__dict__:
        raise TypeError(
            f"{cls.__name__} must be declared with @dataclasses.dataclass(frozen=True) to subclass "
            f"{base.__name__}: axis types declare their state as dataclass fields."
        )
    own_init = {field.name for field in dataclasses.fields(cls) if field.init}  # type: ignore[arg-type]
    for ancestor in cls.__mro__[1:]:
        if "__dataclass_fields__" not in ancestor.__dict__:
            continue
        derived = [field.name for field in dataclasses.fields(ancestor) if field.init and field.name not in own_init]
        if derived:
            raise TypeError(
                f"{cls.__name__} declares {', '.join(derived)} with init=False; the constructor fields of "
                f"{ancestor.__name__} stay constructor fields in a subclass, so that declarations can be unified."
            )


def _normalise_length_and_labels(domain_type: "SetType | SequenceType") -> None:
    """Validate the *length* and *labels* fields of *domain_type*, store labels as a tuple and the length they set."""
    name = type(domain_type).__name__
    length, labels = domain_type.length, domain_type.labels
    if labels is not None:
        labels = tuple(labels)
        non_str = [label for label in labels if not isinstance(label, str)]
        if non_str:
            raise TypeError(f"{name} labels must be strings; got {non_str!r}.")
        if "" in labels:
            raise ValueError(f"{name} labels must be non-empty strings; got ''.")
        duplicates = sorted(label for label, count in Counter(labels).items() if count > 1)
        if duplicates:
            raise ValueError(f"{name} labels must be distinct; duplicated: {duplicates!r}.")
        if length is not None and length != len(labels):
            raise ValueError(f"{name} length={length!r} does not match the {len(labels)} labels given.")
        length = len(labels)
    if length is not None and length < 0:
        raise ValueError(f"{name} length must not be negative; got {length!r}.")
    object.__setattr__(domain_type, "length", length)
    object.__setattr__(domain_type, "labels", labels)


def _validate_declared_extent(length: int | None, *, size: int, axis_name: str) -> None:
    """Raise unless *size* is ``1`` or the declared *length* (anything goes when ``None``)."""
    if length is None or size in {1, length}:
        return
    raise ValueError(
        f"axis {axis_name!r} declares length={length}, but got dimension size {size}; expected 1 or {length}."
    )


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class SetType:
    """Unordered domain: reductions and selection only.

    Parameters
    ----------
    length:
        Optional declared axis length. ``None`` leaves the extent unconstrained.
    labels:
        Optional member names, one per position along the axis (e.g.
        ``("centre", "north", "south")``). They declare the length
        (``len(labels)``) and allow results to be selected by label
        (``sel(zone="centre")``). Must be distinct, non-empty strings. An empty
        sequence declares an axis of length 0 (e.g. no entities).

    Raises
    ------
    ValueError
        If *length* is negative, *labels* has duplicates or an empty string,
        or both are given and ``len(labels) != length``.
    TypeError
        If a label is not a string.

    Notes
    -----
    When a length is declared (directly or through *labels*), arrays carrying
    the axis must have that size or ``1`` (a value that does not vary along
    the axis) along it.
    """

    length: int | None = None
    labels: Sequence[str] | None = None

    def __post_init__(self) -> None:
        """Validate the labels and the length, and set the length from the labels."""
        _require_dataclass_subclass(self)
        _normalise_length_and_labels(self)

    def validate_extent(self, *, size: int, axis_name: str) -> None:
        """Validate that *size* is ``1`` or the declared length (when there is one)."""
        _validate_declared_extent(self.length, size=size, axis_name=axis_name)

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        name = type(self).__name__
        if self.labels is not None:
            return f"{name}(labels={self.labels!r})"
        if self.length is not None:
            return f"{name}(length={self.length!r})"
        return f"{name}()"


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class SequenceType:
    """Ordered, 1-D domain: gates ``shift``/``roll``/``diff``/``cumulative``.

    Parameters
    ----------
    length:
        Optional declared axis length, 0 or more (0 declares an empty axis).
        ``None`` leaves the extent unconstrained. When set, evaluators may
        validate that arrays carrying this axis have either this length or
        ``1`` (broadcast singleton) along it.
    labels:
        Optional names of the positions, in order (e.g. ``("2024", "2025",
        "2026")``), as for :class:`SetType`: they declare the length and
        allow results to be selected by label. ``shift``, ``roll``, ``diff``
        and ``cumulative`` move values between positions; the labels name
        the positions and stay in place.

    Raises
    ------
    ValueError
        If *length* is negative, *labels* has duplicates or an empty string,
        or both are given and ``len(labels) != length``.
    TypeError
        If a label is not a string.
    """

    length: int | None = None
    labels: Sequence[str] | None = None

    def __post_init__(self) -> None:
        """Validate the labels and the length, and set the length from the labels."""
        _require_dataclass_subclass(self)
        _normalise_length_and_labels(self)

    def validate_extent(self, *, size: int, axis_name: str) -> None:
        """Validate that *size* is compatible with this axis type.

        Sequence-like axes accept either their declared length or singleton 1
        for broadcasting.
        """
        _validate_declared_extent(self.length, size=size, axis_name=axis_name)

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        name = type(self).__name__
        if self.labels is not None:
            return f"{name}(labels={self.labels!r})"
        return f"{name}()" if self.length is None else f"{name}(length={self.length!r})"


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class TimeType(SequenceType):
    """:class:`SequenceType` specialized for calendar time.

    Parameters
    ----------
    length:
        Optional declared time-axis length.
    labels:
        Optional names of the time steps, in order (e.g. ``("2024", "2025")``).

    Notes
    -----
    Calendar-specific metadata (e.g. a sampling interval) is not represented
    yet.
    """


class Constant:
    """Boundary condition: the field value just outside the domain is fixed to a constant.

    ``field[border+1] = value`` — the ghost point beyond the domain edge is
    pinned to *value*, independent of the field's actual data (the classical
    Dirichlet boundary condition — :data:`Dirichlet` is a plain alias for
    this class, for callers who prefer the PDE-standard term).

    Parameters
    ----------
    value:
        The fixed field value at the border.
    """

    __slots__ = ("value",)

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        """Return True for a ``Constant`` with the same value."""
        if type(other) is not type(self):
            return NotImplemented
        assert isinstance(other, Constant)
        return self.value == other.value

    def __hash__(self) -> int:
        """Hash based on class and value."""
        return hash((type(self), self.value))

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return f"Constant(value={self.value!r})"


Dirichlet = Constant
"""Alias for :class:`Constant` — the classical PDE name for the same boundary condition."""


class Neumann:
    """Boundary condition: the spatial derivative just outside the domain is fixed to a constant.

    On the right border: ``field[N+1] = field[N-1] + 2 * spacing * value``.
    On the left border: ``field[0] = field[2] - 2 * spacing * value``. Each
    ghost point is chosen so the central-difference derivative *at that
    border node* equals *value* exactly. *value*'s sign is the derivative
    in the direction of increasing index — the same on both borders, so a
    field with a genuinely constant slope gets that slope back at both ends
    (the minus sign on the left is not a special case: it falls out of
    solving the same central-difference equation at the left node).
    ``Neumann()`` (``value=0.0``, the zero-flux/"reflecting" case) is
    :class:`SpaceType`'s default boundary — :data:`Reflect` is a plain
    alias for that specific instance, for callers who prefer the
    descriptive name over ``Neumann(0.0)``.

    Parameters
    ----------
    value:
        The fixed spatial derivative at the border, in the direction of
        increasing index.
    """

    __slots__ = ("value",)

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def __eq__(self, other: object) -> bool:
        """Return True for a ``Neumann`` with the same value."""
        if type(other) is not type(self):
            return NotImplemented
        assert isinstance(other, Neumann)
        return self.value == other.value

    def __hash__(self) -> int:
        """Hash based on class and value."""
        return hash((type(self), self.value))

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return f"Neumann(value={self.value!r})"


Reflect = Neumann(0.0)
"""Alias for the zero-flux ``Neumann(0.0)`` instance — :class:`SpaceType`'s default boundary."""


class Nearest:
    """Boundary condition: values just outside the domain repeat the outermost cell.

    ``field[border+1] = field[border]``.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        """Return True for any ``Nearest`` (it has no parameters)."""
        if type(other) is not type(self):
            return NotImplemented
        return True

    def __hash__(self) -> int:
        """Hash based on class."""
        return hash(type(self))

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return "Nearest()"


class Wrap:
    """Boundary condition: opposite borders of the domain connect to each other (periodic).

    ``field[border+1] = field[opposite_border]``.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        """Return True for any ``Wrap`` (it has no parameters)."""
        if type(other) is not type(self):
            return NotImplemented
        return True

    def __hash__(self) -> int:
        """Hash based on class."""
        return hash(type(self))

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return "Wrap()"


class Linear:
    """Boundary condition: values just outside the domain extend the local linear trend.

    ``field[border+1] = 2 * field[border] - field[border-1]``.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        """Return True for any ``Linear`` (it has no parameters)."""
        if type(other) is not type(self):
            return NotImplemented
        return True

    def __hash__(self) -> int:
        """Hash based on class."""
        return hash(type(self))

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        return "Linear()"


BoundaryCondition = Constant | Neumann | Nearest | Wrap | Linear
"""Closed vocabulary of boundary-condition policies for :class:`SpaceType`.

The finite-difference operators that consume this (``gradient``,
``laplacian``) own the runtime semantics; this module only carries the
declared policy and its parameter, if any.
"""


@dataclasses.dataclass(frozen=True, slots=True, repr=False)
class SpaceType(SequenceType):
    """:class:`SequenceType` with a metric (grid spacing) and boundary condition.

    Parameters
    ----------
    spacing:
        Grid spacing used by finite-difference operators (gradient,
        laplacian).
    boundary:
        Boundary-condition policy for neighbourhood operators — a
        :data:`BoundaryCondition` instance. Defaults to :data:`Reflect`
        (``Neumann(0.0)``, zero-flux / "reflecting").
    length:
        Optional declared axis length.
    labels:
        Optional names of the grid points, in order.
    """

    spacing: float = 1.0
    boundary: BoundaryCondition = Reflect
    # Keyword-only, so the positional arguments are spacing and boundary (here and in subclasses).
    length: int | None = dataclasses.field(default=None, kw_only=True)
    labels: Sequence[str] | None = dataclasses.field(default=None, kw_only=True)

    def __repr__(self) -> str:
        """Return a round-trippable string representation."""
        name = type(self).__name__
        head = f"{name}(spacing={self.spacing!r}, boundary={self.boundary!r}"
        if self.labels is not None:
            return f"{head}, labels={self.labels!r})"
        if self.length is None:
            return f"{head})"
        return f"{head}, length={self.length!r})"


def declared_length(axis: Axis) -> int | None:
    """Return the length *axis* declares through its type, or ``None``.

    Only typed axes whose type carries a ``length`` (e.g.
    ``SequenceType(length=24)``, ``SetType(labels=("a", "b"))``) declare one; plain :class:`Axis` objects and
    untyped or length-less :class:`DomainAxis` objects return ``None``.
    """
    return getattr(getattr(axis, "type", None), "length", None)


def declared_labels(axis: Axis) -> tuple[str, ...] | None:
    """Return the member labels *axis* declares through its type, or ``None``.

    Axes typed ``SetType(labels=...)`` or ``SequenceType(labels=...)`` (and
    its subclasses) declare labels.
    """
    return getattr(getattr(axis, "type", None), "labels", None)


def validate_distinct_axes(owner: str, axes: Sequence[Axis]) -> None:
    """Validate that the *axes* a value is declared over are distinct.

    A value carries an axis once. Two dimensions over the same members (the
    origins and the destinations of a trip matrix) are two axes; a value moves
    from one to the other with ``replace_axis``.

    Parameters
    ----------
    owner:
        How the value is named in error messages, e.g. ``"Index 'inflow'"``.
    axes:
        The declared axes.

    Raises
    ------
    ValueError
        If an axis is listed more than once.
    """
    repeated = [ax.name for ax, count in Counter(axes).items() if count > 1]
    if repeated:
        raise ValueError(
            f"{owner}: axes={_axes_repr(axes)} lists axis {repeated[0]!r} more than once. A value carries an "
            f"axis once: for two dimensions over the same members, declare a second axis and move values "
            f"onto it with replace_axis()."
        )


def validate_value_shape(owner: str, axes: Sequence[Axis], shape: tuple[int, ...]) -> None:
    """Validate a concrete value's *shape* against the *axes* it is declared over.

    The axes must be distinct (:func:`validate_distinct_axes`). They are
    matched to the dimensions by position, so the value must have one
    dimension per axis, and each dimension must be ``1`` (a value that does
    not vary along the axis) or the axis's declared length, when it declares
    one.

    Parameters
    ----------
    owner:
        How the value is named in error messages, e.g. ``"Index 'inflow'"``.
    axes:
        The declared axes, in dimension order.
    shape:
        The value's shape.

    Raises
    ------
    ValueError
        If an axis is listed more than once, the rank differs from the
        number of axes, or a dimension is neither 1 nor the declared length
        of its axis.
    """
    validate_distinct_axes(owner, axes)
    if len(shape) != len(axes):
        n = len(axes)
        raise ValueError(
            f"{owner}: axes={_axes_repr(axes)} declares {n} dimension{'s' if n != 1 else ''} "
            f"but the value has shape {shape}."
        )
    for ax, size in zip(axes, shape):
        length = declared_length(ax)
        if length is not None and size not in {1, length}:
            raise ValueError(
                f"{owner}: axis {ax.name!r} declares length={length}, but the value has size {size} "
                f"along it (axes={_axes_repr(axes)} matched to value shape {shape})."
            )


def _axes_repr(axes: Sequence[Axis]) -> str:
    """Format *axes* by name as a tuple, e.g. ``(zone, hour)`` or ``(zone,)``, for error messages."""
    return "(" + ", ".join(ax.name for ax in axes) + ("," if len(axes) == 1 else "") + ")"


def validate_axis_extent(axis: Axis, size: int) -> None:
    """Validate a concrete dimension *size* against *axis* static constraints.

    This dispatches to the axis type object (when it exposes a
    ``validate_extent(size=..., axis_name=...)`` method), keeping executor
    checks centralized in the axis vocabulary.
    """
    validator = getattr(getattr(axis, "type", None), "validate_extent", None)
    if callable(validator):
        validator(size=size, axis_name=axis.name)


TIME_AXIS: DomainAxis = DomainAxis("time", type=TimeType())
"""Singleton for the time DOMAIN axis carried by timeseries nodes.

This is the canonical instance: every module that needs the time axis must
import it from here rather than constructing ``Axis("time", DOMAIN)`` locally.
(Value-based equality makes local copies *work*, but a single singleton keeps
the definition in one place.) It still compares and hashes equal to a plain
``Axis("time", DOMAIN)`` — see :class:`DomainAxis`.
"""


def domain_axis_position(domain_axes: Sequence[Axis], axis: Axis) -> int:
    """Return the numpy dimension index of *axis* within the trailing DOMAIN block.

    CDT lays arrays out as ``(*PARAMETER, *ENSEMBLE, *DOMAIN)``, so the DOMAIN
    axes always occupy the **last** ``len(domain_axes)`` dimensions, in the
    order given.  Because they are trailing, the index is returned as a
    **negative** offset from the end, which stays valid no matter how many
    leading dimensions a particular array happens to carry — arrays are
    right-aligned by numpy broadcasting, and mid-evaluation they have not yet
    been padded to a uniform rank.

    This generalizes the previous hard-coded ``-1``: with a single DOMAIN axis
    the sole axis is at ``-1``, exactly as before.

    Parameters
    ----------
    domain_axes:
        The evaluation's DOMAIN axes in canonical (layout) order.
    axis:
        The axis to locate.

    Returns
    -------
    The negative numpy dimension index of *axis*.

    Raises
    ------
    ValueError:
        If *axis* is not one of *domain_axes*.  Callers translate this into
        whichever "unsupported" error their layer reports.
    """
    try:
        position = list(domain_axes).index(axis)
    except ValueError:
        raise ValueError(f"axis {axis!r} is not one of the DOMAIN axes {[ax.name for ax in domain_axes]}") from None
    return position - len(domain_axes)


def refine_axis(first: Axis, second: Axis) -> Axis:
    """Merge two equal axes (same name and role) into the one carrying both declarations.

    An axis without a type (a plain :class:`Axis`, or a :class:`DomainAxis`
    with ``type=None``) is compatible with any type, which then applies.
    Two typed axes must have types of the same class, or one a subclass of
    the other, whose specified fields agree: ``length`` and ``labels`` may
    be given on one side only, and the merged type carries both
    (``SequenceType()`` and ``SequenceType(length=24)`` give
    ``SequenceType(length=24)``; a ``SetType(length=3)`` and a ``SetType``
    with three labels give the labelled type). Every other field (e.g.
    ``SpaceType``'s ``spacing`` and ``boundary``) must be equal. The merged
    type is of the more specific class (``SequenceType(length=24)`` and
    ``TimeType()`` give ``TimeType(length=24)``); fields a subclass adds are
    unified the same way (see :class:`DomainType`). The result does not
    depend on argument order.

    Returns whichever of *first* and *second* carries the merged declaration,
    or a new :class:`DomainAxis` when neither does (e.g. a subclass instance
    completed with labels its base declares).

    Raises
    ------
    ValueError
        If the axes are not equal, or their types conflict.
    """
    if first is second:
        return first
    if first != second:
        raise ValueError(f"refine_axis: {first!r} and {second!r} are different axes.")
    first_type = getattr(first, "type", None)
    second_type = getattr(second, "type", None)
    if second_type is None:
        return second if first_type is None and isinstance(second, DomainAxis) else first
    if first_type is None:
        return second

    def conflict(reason: str) -> ValueError:
        return ValueError(
            f"axis {first.name!r} is declared with conflicting types {first_type!r} and {second_type!r}: {reason}. "
            f"Axes with the same name are one axis; declare compatible types, or use different names."
        )

    merged = _refine_types(first_type, second_type, conflict)
    if merged is first_type:
        return first
    if merged is second_type:
        return second
    return DomainAxis(first.name, type=merged)


def replaced_axis(source: Axis, target: Axis) -> Axis:
    """Return the axis a value carries after its axis *source* is replaced by *target*.

    The data along *source* becomes the data along *target*, so the two must
    be DOMAIN axes with compatible types, merged as :func:`refine_axis` merges
    same-name axes: the result is *target* carrying, in addition, what
    *source* declares and *target* does not (its type, ``length``,
    ``labels``). For example, replacing ``DomainAxis("local_time",
    type=TimeType(length=24))`` by ``DomainAxis("time", type=TimeType())``
    gives ``DomainAxis("time", type=TimeType(length=24))``.

    Raises
    ------
    ValueError
        If an axis is not a DOMAIN axis, or the types conflict.
    """
    for ax in (source, target):
        if ax.role != DOMAIN:
            raise ValueError(f"replace_axes: only DOMAIN axes can be replaced; {ax!r} is a {ax.role} axis.")
    source_type = getattr(source, "type", None)
    target_type = getattr(target, "type", None)
    if source_type is None:
        return target
    if target_type is None:
        return DomainAxis(target.name, type=source_type)

    def conflict(reason: str) -> ValueError:
        return ValueError(
            f"replace_axes: axis {source.name!r} cannot be replaced by axis {target.name!r}: their types "
            f"{source_type!r} and {target_type!r} conflict ({reason}). The data along one becomes the data "
            f"along the other, so the types must be compatible."
        )

    merged = _refine_types(source_type, target_type, conflict)
    return target if merged is target_type else DomainAxis(target.name, type=merged)


def _refine_types(first: "DomainType", second: "DomainType", conflict: "Callable[[str], ValueError]") -> "DomainType":
    """Unify two domain types (see :func:`refine_axis`), raising ``conflict(reason)`` if they do not unify.

    The class of the result is the more specific of the two classes; each
    field is unified on its own (:func:`_unify_field`). The result is one of
    the inputs when it already carries the unified fields, otherwise a new
    instance built with :func:`dataclasses.replace`, which runs the class's
    constructor.
    """
    if first is second:
        return first
    if not (isinstance(first, _BUILTIN_TYPES) and isinstance(second, _BUILTIN_TYPES)):
        # A type class outside the vocabulary has no known fields to unify.
        if first == second:
            return first
        raise conflict("different declarations")
    if isinstance(second, type(first)):
        specific, general = second, first
    elif isinstance(first, type(second)):
        specific, general = first, second
    else:
        raise conflict("different kinds of axis")
    # Fields set by the constructor; the others are derived from them in __post_init__.
    init_names = [field.name for field in dataclasses.fields(specific) if field.init]  # type: ignore[arg-type]
    unified = {
        name: _unify_field(name, getattr(first, name), getattr(second, name), conflict)
        if hasattr(general, name)
        else getattr(specific, name)
        for name in init_names
    }
    for candidate in (specific, general):
        if type(candidate) is type(specific) and all(getattr(candidate, n) == v for n, v in unified.items()):
            return candidate
    try:
        return dataclasses.replace(specific, **unified)  # type: ignore[type-var]
    except Exception as error:  # a subclass constructor rejecting the unified fields
        raise conflict(str(error)) from None


def _same_type_declaration(first: "DomainType | None", second: "DomainType | None") -> bool:
    """Whether two axis types declare the same: same class and same constructor fields.

    Unlike ``==``, fields declared with ``compare=False`` count too.
    """
    if first is second:
        return True
    if type(first) is not type(second) or not isinstance(first, _BUILTIN_TYPES):
        return first == second
    names = [field.name for field in dataclasses.fields(first) if field.init]  # type: ignore[arg-type]
    return all(getattr(first, n) == getattr(second, n) for n in names)


def _unify_field(name: str, first: object, second: object, conflict: "Callable[[str], ValueError]") -> object:
    """Unify one field: ``None`` (unspecified) gives the other value; two values must be equal."""
    if first is None:
        return second
    if second is None or first == second:
        return first
    if name == "length":
        raise conflict(f"length {first} against length {second}")
    if name in ("spacing", "boundary"):
        raise conflict("different spacing or boundary")
    raise conflict(f"different {name}")


_BUILTIN_TYPES = (SetType, SequenceType)


def union_axes(*seqs: Sequence[Axis]) -> tuple[Axis, ...]:
    """Merge axis sequences, preserving first-seen order and deduplicating.

    Repeated axes are merged with :func:`refine_axis`, so the result carries
    every compatible type declaration whatever the order of the inputs, and
    conflicting declarations raise ``ValueError``.
    """
    position: dict[Axis, int] = {}
    result: list[Axis] = []
    for seq in seqs:
        for ax in seq:
            i = position.get(ax)
            if i is None:
                position[ax] = len(result)
                result.append(ax)
            else:
                result[i] = refine_axis(result[i], ax)
    return tuple(result)


def filter_by_role(axes: Iterable[Axis], role: AxisRole) -> tuple[Axis, ...]:
    """Return the axes whose role equals *role*, preserving input order."""
    return tuple(ax for ax in axes if ax.role == role)
