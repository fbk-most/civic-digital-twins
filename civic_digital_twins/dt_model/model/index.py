"""
Classes representing index variables.

An index variable is a variable that is used to represent a conversion factor or a
parameter that is used to calculate the value of a symbol. The index variable can
be a constant, a distribution, or a symbolic expression.
"""
# SPDX-License-Identifier: Apache-2.0

import types
import warnings
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, ClassVar, Protocol, cast, runtime_checkable

import numpy as np

from ..axes import (
    DOMAIN,
    TIME_AXIS,
    Axis,
    SpaceType,
    filter_by_role,
    refine_axis,
    union_axes,
    validate_distinct_axes,
    validate_value_shape,
)
from ..engine.frontend import graph, linearize


class AxesInferenceWarning(UserWarning):
    """Warns that a formula's inferred axes are unlikely to be what was intended.

    Emitted when an undeclared formula-backed index combines operands in a way
    that broadens the result's axes (see :class:`Index`). The trigger is a
    heuristic, not a contract: silence it for a formula that is deliberately an
    outer product either by declaring ``axes=`` on the index — which states the
    intent and is verified — or by filtering this category.
    """


def _combining_operand_axes(node: graph.Node) -> list[tuple[Axis, ...]] | None:
    """Return each operand's own axes for a combining node, or ``None`` if it is not one.

    "Combining" means a node whose ``output_axes`` is the union of several
    independently axis-carrying operands — ``BinaryOp``, ``where``, and
    ``MultiClauseOp``. Those are the only shapes that can produce the emergent
    outer product :func:`_node_surprising_axes_reason` looks for.
    """
    if isinstance(node, graph.BinaryOp):
        return [node.left.output_axes, node.right.output_axes]
    if isinstance(node, graph.where):
        return [node.condition.output_axes, node.then.output_axes, node.otherwise.output_axes]
    if isinstance(node, graph.MultiClauseOp):
        operand_axes = [ax for cond, val in node.clauses for ax in (cond.output_axes, val.output_axes)]
        operand_axes.append(node.default_value.output_axes)
        return operand_axes
    return None


_FORMULA_INDEX_NODES: "weakref.WeakSet[graph.Node]" = weakref.WeakSet()
"""Nodes of the formula-backed indexes created so far, by identity.

Each was checked by :func:`_surprising_axes_reason` when its index was
created, so a later formula that uses the index stops there.
"""


def _node_surprising_axes_reason(node: graph.Node) -> str | None:
    """Return why *node*'s own inferred axes may be unintended, or ``None``.

    Two independent triggers:

    * **Emergent outer product** — a combining node whose result axes are a
      strict superset of *every* operand's own axes. No operand already
      carried the full result, so the extra axes emerged from combining
      disjoint contributions (``a:(time,) * b:(space,)`` -> ``(time, space)``).
      Broadcasting a scalar, or combining operands that already share the
      result's axes, is not surprising and does not trigger.
    * **Unsigned function_call** — a ``function_call`` with non-empty axes and
      no functor-declared ``output_axes``. Its inference is a conservative
      union, so it over-estimates whenever the function reduces an axis — even
      when only one axis is involved.
    """
    if isinstance(node, graph.function_call):
        if node.output_axes and not node.has_declared_output_axes:
            return "function_call axis inference is a conservative union and may over-estimate"
        return None
    operand_axes = _combining_operand_axes(node)
    if operand_axes is None:
        return None
    result = set(node.output_axes)
    if all(set(operand) != result for operand in operand_axes):
        return "combining operands with disjoint axes produced a result broader than any single operand"
    return None


def _surprising_axes_reason(root: graph.Node) -> str | None:
    """Return why the formula *root*'s inferred axes may be unintended, or ``None`` if they look fine.

    Every node of the formula is checked (:func:`_node_surprising_axes_reason`),
    down to the nodes of other formula-backed indexes, which were checked when
    those indexes were created. A node is reported even if a later reduction
    removes its axes: ``(x * w).sum(axis=zone)`` with ``w`` mislabelled over
    ``district`` is an outer product reduced to ``(district,)``, and only the
    reduction's own axes tell it apart from a deliberate one.
    """
    if root in _FORMULA_INDEX_NODES:
        return None
    for node in linearize.forest(root, boundary=_FORMULA_INDEX_NODES):
        if node is not root and node in _FORMULA_INDEX_NODES:
            continue
        reason = _node_surprising_axes_reason(node)
        if reason is not None:
            return reason
    return None


def _verify_declared_axes(owner: str, declared: tuple[Axis, ...], actual: tuple[Axis, ...]) -> tuple[Axis, ...]:
    """Check that *declared* and *actual* hold the same, type-compatible axes; return them merged.

    Compared as **sets**: for a formula, the order of inferred ``output_axes``
    is an artifact of how ``union_axes`` walked the operands (``a * b`` and
    ``b * a`` order the same result differently), so it carries no meaning to
    assert against. Contrast the injected-value modes, where *axes* is zipped
    positionally against the array's shape and order is load-bearing.

    Same-name axes must also have compatible domain types; the result is
    *actual*'s axes, in *actual*'s order, each merged with its declared
    counterpart (:func:`~..axes.refine_axis`). What a declaration more
    specific than *actual* means is up to the caller: :class:`Index` attaches
    it to a formula, a contract boundary (``model.contracts``, checking a
    field's ``FIXED_AXES`` against a value it cannot modify) rejects it.
    Structural both times: it never asks what type produced *actual*, only
    what axes it carries.

    Raises
    ------
    ValueError
        If the axis sets differ, or same-name axes have conflicting types.
    """
    if set(declared) != set(actual):
        raise ValueError(
            f"{owner}: declared axes {declared!r} do not match the actual "
            f"output_axes {actual!r} (compared as sets, order is not significant). "
            f"Declaring axes verifies the shape, it cannot relabel it — fix whichever "
            f"of the two is wrong."
        )
    return union_axes(actual, declared)


def _check_concrete_value(
    owner: str, value: "graph.Scalar | np.ndarray", axes: tuple[Axis, ...] | None
) -> np.ndarray | None:
    """Check a concrete value against its declared *axes* and return it as an array.

    With *axes* declared, the value is converted to an array and validated by
    :func:`~..axes.validate_value_shape` (one dimension per axis, each 1 or the
    axis's declared length), and the array is returned. Without *axes* (``None``
    or ``()``), the value must be a scalar: an array with dimensions would be
    taken for a scalar placeholder and fail only at evaluation, so it is
    rejected here; ``None`` is returned.

    Raises
    ------
    ValueError
        If the value's shape does not match *axes*, or a non-scalar value is
        given without *axes*.
    """
    if axes:
        arr = np.asarray(value)
        validate_value_shape(owner, axes, arr.shape)
        return arr
    ndim = np.ndim(value)
    if ndim > 0:
        raise ValueError(
            f"{owner}: the value is a {ndim}-D array of shape {np.shape(value)} but no axes= were given; "
            f"pass axes= with one axis per dimension."
        )
    return None


def _warn_if_axes_surprising(owner: str, node: graph.Node) -> None:
    """Emit :class:`AxesInferenceWarning` if *node*'s inferred axes look unintended."""
    reason = _surprising_axes_reason(node)
    if reason is not None:
        warnings.warn(
            f"{owner}: inferred output_axes={node.output_axes!r} — {reason}. "
            f"Pass axes=... to declare the result explicitly (it is verified against "
            f"the formula), or restructure the formula to avoid combining the axes.",
            AxesInferenceWarning,
            stacklevel=3,
        )


def _require_space_type(axis: Axis) -> SpaceType:
    """Return *axis*'s :class:`~..axes.SpaceType`, or raise if it does not carry one.

    Gates ``gradient``/``laplacian`` to axes that actually carry the metric
    (``spacing``) and boundary policy those operators need. An axis's type
    states what operators it supports, so ``isinstance`` against
    ``SpaceType`` (a subclass included) is the check.
    """
    axis_type = getattr(axis, "type", None)
    if not isinstance(axis_type, SpaceType):
        raise ValueError(
            f"gradient/laplacian require a SpaceType axis; {axis!r} does not carry one. "
            f"Construct it as DomainAxis(name, type=SpaceType(spacing=...))."
        )
    return axis_type


@runtime_checkable
class Distribution(Protocol):
    """Protocol for scipy compatible distributions.

    A frozen scipy distribution, continuous or discrete (``stats.norm(loc=0.0,
    scale=1.0)``, ``stats.poisson(mu=3.0)``), satisfies it. Each method takes
    exactly the arguments listed, so an implementation with stricter
    signatures conforms.
    """

    def rvs(self, size: Any = None, random_state: Any = None) -> Any:
        """Draw random variates."""
        ...  # pragma: no cover

    def cdf(self, x: Any, /) -> Any:
        """Cumulative distribution function."""
        ...  # pragma: no cover

    def mean(self) -> Any:
        """Return the mean of the distribution."""
        ...  # pragma: no cover

    def std(self) -> Any:
        """Return the standard deviation of the distribution."""
        ...  # pragma: no cover


DomainValue = float | np.ndarray | Distribution | str | dict[str, float] | list[str]
"""A concrete value assignable to an Index at scenario-evaluation time.

Covers all kinds of domain-level assignment:

- ``float`` — a scalar constant (e.g. a parking cost).
- ``np.ndarray`` — a timeseries or multi-dimensional array.
- :class:`Distribution` — a probability distribution (sampled by the ensemble).
- ``str`` — a categorical outcome pin (for :class:`CategoricalIndex` and
  :class:`ConditionalCategoricalIndex`).
- ``dict[str, float]`` — a probability weight map (for :class:`CategoricalIndex`).
- ``list[str]`` — a restriction list (for :class:`CategoricalIndex` only);
  renormalises the original probabilities over the listed subset at
  :class:`~simulation.scenario.Scenario` construction time.
"""


def _axes_repr(axes: Sequence[Axis]) -> str:
    """Format *axes* by name as a tuple, e.g. ``(zone, hour)``, for error messages."""
    return "(" + ", ".join(ax.name for ax in axes) + ("," if len(axes) == 1 else "") + ")"


class Axes:
    """Declare the axes of a model field inline: ``Annotated[Index, Axes(ZONE, TIME_AXIS)]``.

    For a shape used by one field, where a shape class (see *Shape classes*
    on :class:`Index`) is not worth declaring. The field is checked like one
    annotated with a shape class: the value's axes must be these axes, in any
    order, each typed at least as specifically. Pyright sees the field as
    the annotated type (e.g. :class:`Index`), so any index with these axes is
    accepted, whatever its class. Also applies inside ``list[...]`` and
    ``dict[str, ...]``.
    """

    __slots__ = ("axes",)

    def __init__(self, *axes: Axis) -> None:
        if len(set(axes)) != len(axes):
            raise ValueError(f"Axes{_axes_repr(axes)} lists an axis more than once.")
        self.axes: tuple[Axis, ...] = axes

    def __eq__(self, other: object) -> bool:
        """Return True for an ``Axes`` declaring the same axes in the same order."""
        return isinstance(other, Axes) and self.axes == other.axes

    def __hash__(self) -> int:
        """Hash by the declared axes."""
        return hash(self.axes)

    def __repr__(self) -> str:
        """Return ``Axes(<axis>, ...)``."""
        return f"Axes({', '.join(repr(ax) for ax in self.axes)})"


class GenericIndex(ABC):
    """Abstract base class for all index types.

    Provides arithmetic and comparison operators that delegate to the
    underlying computation graph node, so index objects can participate
    directly in formulas without having to access ``.node`` explicitly.

    Comparison operators return graph nodes rather than booleans (the same
    lazy-evaluation contract as ``graph.Node``).  To keep index objects
    usable as dict keys, ``__hash__`` is intentionally kept identity-based
    — exactly the same approach ``graph.Node`` uses.
    """

    @property
    @abstractmethod
    def node(self) -> graph.Node:
        """The underlying computation graph node."""

    @property
    @abstractmethod
    def name(self) -> str:
        """The human-readable name of this index."""

    @property
    def output_axes(self) -> tuple[Axis, ...]:
        """Semantic domain axes carried by this index's output.

        Delegates to the underlying graph node's :attr:`~graph.Node.output_axes`
        inference so that the axis provenance of any formula is automatically
        tracked without user annotation.
        """
        return self.node.output_axes

    def _node_of(self, other: object) -> graph.Node | graph.Scalar:
        """Unwrap *other* to a graph node when it is a ``GenericIndex``."""
        return other.node if isinstance(other, GenericIndex) else other  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Hashing — must be explicit because we override __eq__ below.
    # Identity-based, matching graph.Node behaviour.
    # ------------------------------------------------------------------

    def __hash__(self) -> int:
        """Return identity-based hash (required because __eq__ is overridden)."""
        return id(self)

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __neg__(self) -> graph.Node:
        """Return a graph node for -self."""
        return graph.negate(self.node)

    def __add__(self, other: object) -> graph.Node:
        """Return a graph node for self + other."""
        return self.node + self._node_of(other)

    def __radd__(self, other: object) -> graph.Node:
        """Return a graph node for other + self."""
        return self._node_of(other) + self.node  # type: ignore[operator]

    def __sub__(self, other: object) -> graph.Node:
        """Return a graph node for self - other."""
        return self.node - self._node_of(other)

    def __rsub__(self, other: object) -> graph.Node:
        """Return a graph node for other - self."""
        return self._node_of(other) - self.node  # type: ignore[operator]

    def __mul__(self, other: object) -> graph.Node:
        """Return a graph node for self * other."""
        return self.node * self._node_of(other)

    def __rmul__(self, other: object) -> graph.Node:
        """Return a graph node for other * self."""
        return self._node_of(other) * self.node  # type: ignore[operator]

    def __truediv__(self, other: object) -> graph.Node:
        """Return a graph node for self / other."""
        return self.node / self._node_of(other)

    def __rtruediv__(self, other: object) -> graph.Node:
        """Return a graph node for other / self."""
        return self._node_of(other) / self.node  # type: ignore[operator]

    def __pow__(self, other: object) -> graph.Node:
        """Return a graph node for self ** other."""
        return self.node ** self._node_of(other)

    def __rpow__(self, other: object) -> graph.Node:
        """Return a graph node for other ** self."""
        return self._node_of(other) ** self.node  # type: ignore[operator]

    # ------------------------------------------------------------------
    # Comparison operators — return graph nodes (lazy evaluation).
    # See __hash__ comment above.
    # ------------------------------------------------------------------

    def __eq__(self, other: object) -> graph.Node:  # type: ignore[override]
        """Return a graph node for self == other (lazy evaluation)."""
        return self.node == self._node_of(other)

    def __ne__(self, other: object) -> graph.Node:  # type: ignore[override]
        """Return a graph node for self != other (lazy evaluation)."""
        return self.node != self._node_of(other)

    def __lt__(self, other: object) -> graph.Node:
        """Return a graph node for self < other (lazy evaluation)."""
        return self.node < self._node_of(other)

    def __le__(self, other: object) -> graph.Node:
        """Return a graph node for self <= other (lazy evaluation)."""
        return self.node <= self._node_of(other)

    def __gt__(self, other: object) -> graph.Node:
        """Return a graph node for self > other (lazy evaluation)."""
        return self.node > self._node_of(other)

    def __ge__(self, other: object) -> graph.Node:
        """Return a graph node for self >= other (lazy evaluation)."""
        return self.node >= self._node_of(other)

    # ------------------------------------------------------------------
    # Logical operators — return graph nodes (lazy, element-wise).
    # ------------------------------------------------------------------

    def __and__(self, other: object) -> graph.Node:
        """Return a graph node for self & other."""
        return self.node & self._node_of(other)

    def __rand__(self, other: object) -> graph.Node:
        """Return a graph node for other & self."""
        return self._node_of(other) & self.node  # type: ignore[operator]

    def __or__(self, other: object) -> graph.Node:
        """Return a graph node for self | other."""
        return self.node | self._node_of(other)

    def __ror__(self, other: object) -> graph.Node:
        """Return a graph node for other | self."""
        return self._node_of(other) | self.node  # type: ignore[operator]

    def __xor__(self, other: object) -> graph.Node:
        """Return a graph node for self ^ other."""
        return self.node ^ self._node_of(other)

    def __rxor__(self, other: object) -> graph.Node:
        """Return a graph node for other ^ self."""
        return self._node_of(other) ^ self.node  # type: ignore[operator]

    def __invert__(self) -> graph.Node:
        """Return a graph node for ~self."""
        return ~self.node

    # ------------------------------------------------------------------
    # Shape operators
    # ------------------------------------------------------------------

    def broadcast(self, *axes: Axis) -> graph.Node:
        """Return a graph node carrying this index's value plus *axes* it doesn't already carry.

        Needed because ``axes=`` on :class:`Index` only *verifies* a
        formula's inferred axes rather than declaring or overriding them —
        there is no way to make a node carry an axis it doesn't
        structurally reference except by referencing it. For example, an
        index that only carries ``(x,)`` can't be wrapped as
        ``axes=(x, y)`` on its own::

            standalone = Index("standalone", ind_x, axes=(x, y))  # ValueError

        ``ind_x.broadcast(y)`` fixes this by making the node itself
        reference ``y``, its value constant along it::

            standalone = Index("standalone", ind_x.broadcast(y), axes=(x, y))

        The result ranges over the full length of ``y``: the length ``y``
        declares (``length=`` or ``labels=``), or else the size of the other
        values carrying ``y`` in the evaluation. Reductions and other
        axis-aware operators along ``y`` see every position, so
        ``ind_x.broadcast(y).sum(axis=y)`` is ``ind_x`` times that length. An
        axis with neither a declared length nor a value carrying it cannot be
        evaluated.

        This is *not* needed just to combine ``ind_x`` with an operand
        that already carries ``y`` — ``ind_x + ind_xy`` already infers
        ``(x, y)`` on its own, since a formula's inferred axes are always
        the union of its operands' axes. Broadcasting only matters when
        nothing else in the formula supplies the axis.

        See :meth:`graph.Node.broadcast` for what this declares and why
        evaluating it is a backend concern rather than a frontend one.
        """
        return self.node.broadcast(*axes)

    def replace_axis(self, old: Axis, new: Axis) -> graph.Node:
        """Return a graph node with this index's value, carried by axis *new* in place of axis *old*.

        The data along *old* becomes the data along *new*; nothing is
        copied. This connects code written over different axes for the same
        dimension: a function library over its own ``time`` axis, used by a
        model over its ``local_time``::

            on_library_time = load.replace_axis(LOCAL_TIME, lib.TIME)
            smoothed = lib.smooth(on_library_time)            # over lib.TIME
            back = Index("smoothed", smoothed.replace_axis(lib.TIME, LOCAL_TIME), axes=(LOCAL_TIME,))

        The two axes must be DOMAIN axes with compatible types; the axis on
        the result is *new*, refined with what *old* declares (e.g. its
        length). They have the same length in an evaluation: if one of them
        declares no length and no value carries it, it takes the other's.
        The index must carry *old*, and must not already carry *new*.

        See :class:`~..engine.frontend.graph.replace_axes`.
        """
        return self.node.replace_axis(old, new)

    def replace_axes(self, mapping: Mapping[Axis, Axis]) -> graph.Node:
        """Return a graph node with this index's value, each axis in *mapping* replaced by the axis it maps to.

        All pairs apply at once, so ``{A: B, B: A}`` swaps two axes. See
        :meth:`replace_axis`.
        """
        return self.node.replace_axes(mapping)

    def take(self, codes: "GenericIndex | graph.Node | graph.Scalar", axis: Axis) -> graph.Node:
        """Return a graph node looking up this index's value along *axis* at the positions *codes* name.

        This index is a table over a category axis; *codes* gives each
        entity's category. The result carries this index's axes with *axis*
        replaced by the axes of *codes*::

            SPECIES = DomainAxis("species", type=SetType(labels=("oak", "pine")))
            maturity_years = ConstIndex("maturity years", np.array([40.0, 25.0]), axes=(SPECIES,))
            species = ConstIndex("species", np.array(["oak", "pine", "oak"]), axes=(TREE,))
            maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(TREE,))

        On an axis that declares labels, the codes are labels; on any other
        axis, integer positions from 0. The labels are the evaluation's, so
        this index may carry the axis generic. Constant codes are checked
        here as far as the evaluation cannot change, and every code when
        evaluated.

        See :class:`~..engine.frontend.graph.take`.
        """
        return self.node.take(codes, axis)

    def group_sum(
        self,
        codes: "GenericIndex | graph.Node | graph.Scalar",
        axis: Axis,
        *,
        over: Axis | Sequence[Axis] | None = None,
    ) -> graph.Node:
        """Return a graph node adding up this index's value into the members of *axis* that *codes* name.

        The mirror of :meth:`take`: this index holds a value per entity, and
        *codes* gives the member of *axis* each entity belongs to. The result
        carries this index's axes and those of *codes*, with the axes in
        *over* replaced by *axis*::

            NODE = DomainAxis("node", type=SetType(labels=("a", "b", "c")))
            EDGE = DomainAxis("edge", type=SetType(length=3))
            flow = ConstIndex("flow", np.array([10.0, 20.0, 5.0]), axes=(EDGE,))
            target = ConstIndex("target", np.array(["b", "c", "b"]), axes=(EDGE,))
            inflow = Index("inflow", flow.group_sum(target, axis=NODE), axes=(NODE,))  # [0, 15, 20]

        A member no code names gets 0. *over* lists the axes of *codes* to
        add up along, and may be omitted when *codes* carries a single
        DOMAIN axis. The length and the labels of *axis* are the
        evaluation's, so *axis* may be passed generic while a value of the
        model declares its labels. On an axis that declares labels, the
        codes are labels; otherwise, integer positions from 0.

        See :class:`~..engine.frontend.graph.group_sum`.
        """
        return self.node.group_sum(codes, axis, over=over)

    # ------------------------------------------------------------------
    # Reduction and per-axis operators
    # ------------------------------------------------------------------

    def _resolve_domain_axis(self, axis: Axis | None) -> Axis:
        """Resolve the axis an operation applies to, defaulting to the index's unique DOMAIN axis.

        Shared by every axis-taking operator on this class — reductions
        (``sum``, ``mean``, ...) and per-axis operators (``shift``, ``roll``,
        ``diff``, ``cumulative``) alike.

        When *axis* is given it is merged with the same-name axis the index
        carries, if any (:func:`~..axes.refine_axis`): the result has both
        type declarations, so ``gradient`` reads the ``SpaceType`` whichever
        side declares it, and conflicting types raise. When it is ``None``:

        * exactly one DOMAIN axis → that axis (a timeseries index has exactly
          one, time, so operations keep defaulting to time as before);
        * any other number → there is no unambiguous default, so an explicit
          ``axis=`` is required and a ``ValueError`` is raised.

        An index carrying *no* DOMAIN axis is included in that second case:
        there is no dimension to operate over, so nothing can be inferred. It
        used to fall back to the time axis, reproducing a "use the last
        dimension" convention from when every array was a timeseries. The
        executor now resolves an axis to the position its name identifies, so
        that fallback would ask it to operate on a time axis the evaluation
        does not carry.
        """
        if axis is not None:
            return self._refine_with_carried(axis)
        domain_axes = filter_by_role(self.node.output_axes, DOMAIN)
        if len(domain_axes) == 1:
            return domain_axes[0]
        if not domain_axes:
            raise ValueError(
                f"{type(self).__name__} needs an explicit axis=: this index carries no "
                f"DOMAIN axis, so there is no dimension to operate over. Declare the index's shape "
                f"with axes=, or pass the axis explicitly."
            )
        raise ValueError(
            f"{type(self).__name__} needs an explicit axis=: this index carries "
            f"{len(domain_axes)} DOMAIN axes {[ax.name for ax in domain_axes]}, "
            f"so there is no unique default axis to operate over."
        )

    def _refine_with_carried(self, axis: Axis) -> Axis:
        """Merge *axis* with the same-name axis this index carries, if any."""
        for carried in self.node.output_axes:
            if carried == axis:
                return refine_axis(carried, axis)
        return axis

    def sum(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that sums this index over the given axis.

        The default axis is the index's sole DOMAIN axis (for a timeseries
        index, ``Axis("time", DOMAIN)``); an index carrying several DOMAIN
        axes must pass ``axis=`` explicitly.  The reduced axis is always
        preserved as size 1,
        ensuring the result broadcasts correctly against both plain timeseries
        ``(T,)`` and ensemble-batched timeseries ``(size, T)``:

        * ``(T,)``      → ``(1,)``      (scalar-like, broadcasts with any T)
        * ``(size, T)`` → ``(size, 1)`` (per-sample scalar in correct shape)
        """
        return self.node.sum(self._resolve_domain_axis(axis))

    def mean(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that averages this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.mean(self._resolve_domain_axis(axis))

    def min(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the minimum of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.min(self._resolve_domain_axis(axis))

    def max(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the maximum of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.max(self._resolve_domain_axis(axis))

    def std(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the standard deviation of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.std(self._resolve_domain_axis(axis))

    def var(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the variance of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.var(self._resolve_domain_axis(axis))

    def median(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the median of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.median(self._resolve_domain_axis(axis))

    def prod(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the product of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.prod(self._resolve_domain_axis(axis))

    def any(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that tests if any elements of this index are True over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.any(self._resolve_domain_axis(axis))

    def all(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that tests if all elements of this index are True over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.all(self._resolve_domain_axis(axis))

    def count_nonzero(self, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that counts non-zero elements of this index over the given axis.

        The default axis is the index's sole DOMAIN axis (time, for a
        timeseries index); an index carrying several DOMAIN axes must pass
        ``axis=`` explicitly. The reduced axis is always preserved as size 1.
        """
        return self.node.count_nonzero(self._resolve_domain_axis(axis))

    def quantile(self, q: float, axis: Axis | None = None) -> graph.Node:
        """Return a graph node that computes the quantile of this index over the given axis.

        Args:
            q: Quantile level in the range [0, 1]. For example, 0.5 for the median,
               0.95 for the 95th percentile.
            axis: Semantic axis along which to compute the quantile. Defaults
                to the index's sole DOMAIN axis (time, for a timeseries
                index); required when the index carries several.
        """
        return self.node.quantile(self._resolve_domain_axis(axis), q)

    def shift(self, periods: int = 1, *, axis: Axis | None = None, fill_value: float = 0.0) -> graph.Node:
        """Return a graph node shifting this index along the given axis, filling exposed positions.

        Positive *periods* moves values towards higher indices; negative
        moves towards lower indices. Positions exposed at the boundary are
        set to *fill_value*. This is the fill (non-circular) counterpart to
        :meth:`roll` — mirroring pandas' and xarray's ``shift``, which never
        wraps; use :meth:`roll` explicitly for circular behavior.

        Args:
            periods: Number of positions to shift by (may be negative).
            axis: Semantic axis along which to shift. Defaults to the
                index's sole DOMAIN axis; required when the index carries
                several.
            fill_value: Value used for positions exposed at the boundary.
        """
        return self.node.shift(self._resolve_domain_axis(axis), periods, fill_value)

    def roll(self, periods: int = 1, *, axis: Axis | None = None) -> graph.Node:
        """Return a graph node circularly shifting this index along the given axis.

        Values shifted past the boundary wrap around to the other end. This
        is the circular counterpart to :meth:`shift` — e.g. the convention
        used by a periodic recurrence such as a circular ``np.roll``-based
        solver.

        Args:
            periods: Number of positions to roll by (may be negative).
            axis: Semantic axis along which to roll. Defaults to the
                index's sole DOMAIN axis; required when the index carries
                several.
        """
        return self.node.roll(self._resolve_domain_axis(axis), periods)

    def diff(self, periods: int = 1, *, axis: Axis | None = None, fill_value: float = 0.0) -> graph.Node:
        """Return a graph node computing the difference between this index and its shifted self.

        Equivalent to ``self - self.shift(periods, axis=axis, fill_value=fill_value)``
        (pandas' and xarray's ``diff``), so the position exposed by the shift
        carries ``value - fill_value`` rather than an undefined result.

        Args:
            periods: Number of positions to look back (may be negative).
            axis: Semantic axis along which to difference. Defaults to the
                index's sole DOMAIN axis; required when the index carries
                several.
            fill_value: Value assumed for positions before the axis start
                (or after its end, for negative *periods*).
        """
        return self.node.diff(self._resolve_domain_axis(axis), periods, fill_value)

    def cumulative(self, *, axis: Axis | None = None) -> graph.Node:
        """Return a graph node computing the cumulative (running) sum of this index along the given axis.

        Args:
            axis: Semantic axis along which to accumulate. Defaults to the
                index's sole DOMAIN axis; required when the index carries
                several.
        """
        return self.node.cumulative(self._resolve_domain_axis(axis))

    def gradient(self, *, axis: Axis | None = None) -> graph.Node:
        """Return a graph node computing the first partial derivative of this index along the given axis.

        The axis must carry :class:`~..axes.SpaceType` metadata (spacing and
        boundary condition) — see :class:`~..axes.DomainAxis`. Computed via
        central differences, honoring the axis's declared
        :class:`~..axes.BoundaryCondition` at the two ends.

        Args:
            axis: Semantic ``SpaceType`` axis along which to differentiate.
                Defaults to the index's sole DOMAIN axis; required when the
                index carries several.
        """
        resolved = self._resolve_domain_axis(axis)
        space_type = _require_space_type(resolved)
        return graph.gradient(self.node, resolved, space_type.spacing, space_type.boundary)

    def laplacian(self, *, axes: tuple[Axis, ...] | None = None) -> graph.Node:
        """Return a graph node computing the Laplacian (sum of second partial derivatives) of this index.

        Each axis must carry :class:`~..axes.SpaceType` metadata (spacing and
        boundary condition) — see :class:`~..axes.DomainAxis`. This is the
        isotropic operator a diffusion process needs: for a 2-D grid it is
        ``d2/dx2 + d2/dy2``.

        Args:
            axes: Semantic ``SpaceType`` axes to sum the second derivative
                over. Defaults to every ``SpaceType`` DOMAIN axis this index
                carries; raises if there are none and *axes* is not given.
        """
        if axes is not None:
            resolved_axes = tuple(self._refine_with_carried(ax) for ax in axes)
        else:
            resolved_axes = self._resolve_space_axes()
        space_types = [_require_space_type(ax) for ax in resolved_axes]
        spacings = tuple(st.spacing for st in space_types)
        boundaries = tuple(st.boundary for st in space_types)
        return graph.laplacian(self.node, resolved_axes, spacings, boundaries)

    def _resolve_space_axes(self) -> tuple[Axis, ...]:
        """Return every ``SpaceType`` DOMAIN axis this index carries, for :meth:`laplacian`'s default.

        Raises ``ValueError`` if there is none — mirroring
        :meth:`_resolve_domain_axis`'s "no unambiguous default" behavior.
        """
        domain_axes = filter_by_role(self.node.output_axes, DOMAIN)
        space_axes = tuple(ax for ax in domain_axes if isinstance(getattr(ax, "type", None), SpaceType))
        if not space_axes:
            raise ValueError(
                f"{type(self).__name__}.laplacian needs an explicit axes=: this index carries no "
                f"SpaceType DOMAIN axis to default to."
            )
        return space_axes


class Index(GenericIndex):
    """Index variable, scalar or domain-carrying.

    An ``Index`` is *any* index. Its shape is **declared** via ``axes=`` when
    the value comes from outside (concrete/placeholder — nothing else can know
    it) and **derived** from the computation graph when the value is computed
    by a formula (the graph already knows it exactly, via
    :attr:`~GenericIndex.output_axes`).

    Immutable after construction: ``name``, ``value``, and ``node`` are
    read-only.  To vary an index value across runs, use
    :class:`~simulation.scenario.Scenario`.

    Value-source modes — orthogonal to the domain signature, so each applies
    with or without ``axes=``:

    * **Concrete** — ``Index("cost", 8.0)`` (scalar; node is a
      ``graph.placeholder``) or ``Index("field", arr, axes=(x, y))`` (node is
      an ``array_placeholder``, per-axis sizes deduced by zipping *axes*
      against the array's shape in declaration order, so the array's rank must
      match the number of axes, and each size must be 1 or the length the axis
      declares, if any; both are checked here, and an array without ``axes=``
      is rejected). The value is a default, injected by Scenario at evaluation
      time.
    * **Placeholder** — ``Index("cost")`` / ``Index("field", axes=(x, y))``:
      no default; value must be supplied via Scenario or ``parameters=``
      before evaluation.
    * **Formula** — ``Index("cost", formula_node)``: computed by the engine;
      no external injection needed. Another :class:`GenericIndex` is also
      accepted here and unwrapped to its underlying ``.node`` (reusing the
      formula), the same unwrapping the arithmetic operators perform.

    In formula mode ``axes=`` is an optional *assertion* about the formula's
    inferred ``output_axes`` — ``None`` declares nothing, ``()`` declares the
    result scalar, ``(x, y)`` declares those axes. It is a **verification, not
    an override**: a mismatch raises ``ValueError``, and there is no mechanism
    to relabel a formula's axes. The comparison is by **set**, since a
    formula's axis order is a traversal artifact rather than something the
    author chose (contrast the injected modes above, where order is zipped
    against the array's shape and does matter).

    The declared axes' domain types must be compatible with the formula's
    (:func:`~..axes.refine_axis`): a conflict raises ``ValueError``. A
    declared type more specific than the formula's (labels, a length, a
    ``SpaceType``) is attached to the index: its node is then
    ``formula.broadcast(*axes)``, which carries the merged types, so later
    formulas and the evaluation see the declaration.

    Declaring ``axes=`` on a formula is also how you state intent: an
    undeclared formula whose inferred axes look accidental — an outer product
    emerging from operands with disjoint axes, or an unsigned ``function_call``
    whose union may over-estimate — raises :class:`AxesInferenceWarning`. Every
    node of the formula is checked, down to the indexes it uses:
    ``Index("x", graph.exp(a * b))`` and ``Index("x", (a * b).sum(axis=B))``
    warn. Declaring the expected axes (``axes=(A,)``) silences the warning and
    verifies the result.

    For distribution-backed indexes use :class:`DistributionIndex`.

    **Shape classes.** A subclass may fix its axes with a class keyword::

        class ZoneTimeIndex(Index, axes=(ZONE, TIME_AXIS)): ...
        class ConstZoneTimeIndex(ConstIndex, ZoneTimeIndex): ...
        class DistributionZoneTimeIndex(DistributionIndex, ZoneTimeIndex): ...

    Its instances take ``axes=`` from :attr:`FIXED_AXES` when it is not
    passed, and a model field annotated with the class checks the value's
    axes (see :attr:`FIXED_AXES`).
    """

    FIXED_AXES: ClassVar[tuple[Axis, ...]]
    """The axes a shape class fixes, set by its ``axes=`` class keyword; absent if it fixes none.

    An instance built without ``axes=`` takes these axes; one built with
    ``axes=`` must list the same axes, in any order (the order an array's
    dimensions follow). A subclass of a shape class inherits its axes, and
    may not declare others.

    Read by ``model.contracts``: an ``Inputs``/``Outputs``/``Expose`` field
    annotated with a class carrying ``FIXED_AXES`` is verified at
    construction time against the actual value's
    :attr:`~GenericIndex.output_axes`, structurally, by comparing axis sets,
    never by ``isinstance``. The value's axes must also carry the declared
    domain types (or more specific ones).
    """

    def __init_subclass__(cls, *, axes: tuple[Axis, ...] | None = None, **kwargs: Any) -> None:
        """Fix the subclass's axes to *axes* (see :attr:`FIXED_AXES`).

        Raises
        ------
        TypeError
            If *axes* lists an axis more than once, or the subclass inherits
            different axes from its bases.
        """
        super().__init_subclass__(**kwargs)
        inherited = {
            frozenset(fixed): fixed
            for base in cls.__bases__
            if (fixed := getattr(base, "FIXED_AXES", None)) is not None
        }
        if axes is not None:
            axes = tuple(axes)
            if len(set(axes)) != len(axes):
                raise TypeError(f"{cls.__name__}: axes={_axes_repr(axes)} lists an axis more than once.")
            inherited.setdefault(frozenset(axes), axes)
            cls.FIXED_AXES = axes
        if len(inherited) > 1:
            listed = " and ".join(_axes_repr(fixed) for fixed in inherited.values())
            raise TypeError(f"{cls.__name__}: a shape class has one set of axes, but it is given {listed}.")

    @classmethod
    def _resolve_axes(cls, name: str, axes: tuple[Axis, ...] | None) -> tuple[Axis, ...] | None:
        """Return *axes*, or :attr:`FIXED_AXES` when *axes* is ``None``; check that they are distinct and agree."""
        if axes is not None:
            validate_distinct_axes(f"{cls.__name__} {name!r}", axes)
        fixed: tuple[Axis, ...] | None = getattr(cls, "FIXED_AXES", None)
        if fixed is None:
            return axes
        if axes is None:
            return fixed
        if set(axes) != set(fixed):
            raise ValueError(
                f"{cls.__name__} {name!r}: axes={_axes_repr(axes)}, but {cls.__name__} fixes the axes "
                f"{_axes_repr(fixed)}. Omit axes=, or list the same axes."
            )
        return axes

    # Instance state, declared once here rather than in whichever __init__
    # branch happens to run first.  Subclasses that deliberately bypass
    # Index.__init__ (ConstIndex and its specializations, which build a
    # constant node instead of a placeholder) must set all five.
    _name: str
    _axes: tuple[Axis, ...] | None
    _value: "graph.Scalar | np.ndarray | graph.Node | None"
    _node: graph.Node
    _sizes: dict[str, int]

    def __init__(
        self,
        name: str,
        value: "graph.Scalar | np.ndarray | graph.Node | GenericIndex | None" = None,
        *,
        axes: tuple[Axis, ...] | None = None,
    ) -> None:
        axes = self._resolve_axes(name, axes)
        self._name = name
        self._axes = axes

        # Unwrap a sibling index to its underlying node so a formula that
        # reuses it (``Index("y", inp.x)``) is treated as formula-backed,
        # matching how the arithmetic operators unwrap indexes via _node_of.
        if isinstance(value, GenericIndex):
            value = value.node

        if isinstance(value, Distribution):
            raise TypeError(
                f"Index {name!r} cannot be initialised with a Distribution. "
                f"Use DistributionIndex for distribution-backed indexes."
            )

        # Formula node: reuse it as this index's node. Any declared *axes* is
        # an assertion about its inferred output_axes, not an override — sizes
        # come from the graph, never from the declaration. A declared type more
        # specific than the formula's is attached through a broadcast_to node.
        if isinstance(value, graph.Node):
            if axes is not None:
                merged = _verify_declared_axes(f"{type(self).__name__} {name!r}", axes, value.output_axes)
                value = value.broadcast(*merged)
            value.maybe_set_name(name)
            self._value = value
            self._node = value
            self._sizes = {}
            if axes is None:
                _warn_if_axes_surprising(f"{type(self).__name__} {name!r}", value)
            _FORMULA_INDEX_NODES.add(value)

        # Concrete value: placeholder injected by Scenario at evaluation time.
        elif value is not None:
            arr = _check_concrete_value(f"{type(self).__name__} {name!r}", value, axes)
            if arr is not None and axes:
                self._value = arr
                self._node = self._make_placeholder_node(name, axes)
                self._sizes = dict(zip((ax.name for ax in axes), arr.shape, strict=True))
            else:
                self._value = value
                self._node = graph.placeholder(name)
                self._sizes = {}

        # Bare placeholder.
        else:
            self._value = None
            self._node = self._make_placeholder_node(name, axes) if axes else graph.placeholder(name)
            self._sizes = {}

    @staticmethod
    def _make_placeholder_node(name: str, axes: tuple[Axis, ...]) -> graph.Node:
        """Build the placeholder node for the concrete/bare-placeholder modes.

        Subclasses fixing a named shape (:class:`TimeseriesIndex`) simply pass
        their *axes*; the node type is the same generic one either way.
        """
        return graph.array_placeholder(name, axes)

    @property
    def name(self) -> str:
        """The human-readable name of the index."""
        return self._name

    @property
    def node(self) -> graph.Node:
        """The underlying computation graph node."""
        return self._node

    @property
    def axes(self) -> tuple[Axis, ...] | None:
        """The domain axes *declared* for this index, in order, or ``None``.

        ``None`` means no declaration was made: for an injected value that
        implies a scalar, and for a formula it means the shape is left to
        graph inference. Read :attr:`~GenericIndex.output_axes` for the axes
        the value actually carries.
        """
        return self._axes

    @property
    def sizes(self) -> dict[str, int]:
        """Per-axis-name sizes deduced from a concrete array; empty otherwise."""
        return dict(self._sizes)

    @property
    def is_abstract(self) -> bool:
        """Whether this index requires an external value before evaluation."""
        return self._value is None

    @property
    def concrete_default(self) -> "graph.Scalar | np.ndarray | None":
        """The index's concrete default, or ``None`` if unset or formula-backed.

        Used by :class:`~simulation.scenario.Scenario` to seed the executor
        state with each index's default before overrides are applied. Most
        model-authoring code should not need this — read values through the
        computation graph (``.node``) instead.
        """
        return None if isinstance(self._value, graph.Node) else self._value

    def __repr__(self) -> str:
        """Return a string representation of the index."""
        if self._axes:
            axes_suffix = f", axes={self._axes!r}"
            if self._value is None:
                return f"idx({self._name!r}, placeholder{axes_suffix})"
            if isinstance(self._value, graph.Node):
                return f"idx({self._name!r}, <formula>{axes_suffix})"
            return f"idx({self._name!r}, {np.asarray(self._value).tolist()!r}{axes_suffix})"
        if self._value is None:
            return f"idx({self._name!r})"
        if isinstance(self._value, graph.Node):
            return f"idx({self._name!r}, <formula>)"
        return f"idx({self._name!r}, {self._value!r})"


class ConstIndex(Index):
    """Index baked into the computation graph as a constant node.

    Whereas a concrete :class:`Index` builds an overwritable placeholder (its
    value is a default a Scenario may replace), a ``ConstIndex`` bakes its
    value into a constant node: it is permanently fixed and cannot be
    overridden per scenario. Choosing between the two is a modeling decision
    about whether the value is a structural constant of the model (e.g. a unit
    conversion factor) or a scenario-varying input.

    Like :class:`Index`, it is scalar by default and domain-carrying when
    ``axes=`` is declared (``ConstIndex("field", arr, axes=(x, y))``, whose
    array is checked like :class:`Index`'s: rank equal to the number of axes,
    each size 1 or the axis's declared length). Immutable after construction.
    """

    def __init__(
        self,
        name: str,
        value: "float | np.ndarray",
        *,
        axes: tuple[Axis, ...] | None = None,
    ) -> None:
        # Bypass Index.__init__: it would create a placeholder node first.
        axes = self._resolve_axes(name, axes)
        self._name = name
        self._axes = axes
        arr = _check_concrete_value(f"{type(self).__name__} {name!r}", value, axes)
        if arr is not None and axes:
            self._value = arr
            self._node = self._make_constant_node(arr, axes, name)
            self._sizes = dict(zip((ax.name for ax in axes), arr.shape, strict=True))
        else:
            self._value = cast(graph.Scalar, value)
            self._node = graph.constant(self._value, name)
            self._sizes = {}

    @staticmethod
    def _make_constant_node(value: np.ndarray, axes: tuple[Axis, ...], name: str) -> graph.Node:
        """Build the constant node for the domain-carrying mode.

        Subclasses fixing a named shape (:class:`ConstTimeseriesIndex`) simply
        pass their *axes*; the node type is the same generic one either way.
        """
        return graph.array_constant(value, axes, name)

    def __repr__(self) -> str:
        """Return a string representation of the constant index."""
        if self._axes:
            return f"const_idx({self._name!r}, {np.asarray(self._value).tolist()!r}, axes={self._axes!r})"
        return f"const_idx({self._value!r})"


class TimeseriesIndex(Index, axes=(TIME_AXIS,)):
    """Time-indexed quantity.

    Shape class of :class:`Index` fixing ``axes=(TIME_AXIS,)`` (see
    *Shape classes* on :class:`Index`): a thin convenience over the generic
    domain-carrying index, not a new concept.  Immutable after
    construction.

    Three modes mirror :class:`Index`:

    * **Fixed array** — ``TimeseriesIndex(name, np.array([...]))``
      Node is an ``array_placeholder`` over ``axes=(TIME_AXIS,)``; the array
      is the default, injected by :class:`~simulation.scenario.Scenario` at
      evaluation time.
    * **Placeholder** — ``TimeseriesIndex(name)``
      Node is an ``array_placeholder`` over ``axes=(TIME_AXIS,)``; value must
      be supplied via Scenario or ``parameters=`` before evaluation.
    * **Formula** — ``TimeseriesIndex(name, formula_node)``
      Node is the formula node directly (wrapped in ``broadcast_to`` when
      the formula's time axis is less specific than :data:`TIME_AXIS`);
      value is computed by the engine.
      Another :class:`TimeseriesIndex` is also accepted here and coerced to
      its underlying ``.node`` (reusing the formula). A sibling type
      carrying a different shape — :class:`Index` — is deliberately *not*
      accepted; mixing shapes this way is almost always a mistake, not a
      formula reuse.
    """

    def __init__(
        self,
        name: str,
        value: "np.ndarray | graph.Node | TimeseriesIndex | None" = None,
    ) -> None:
        super().__init__(name, value, axes=self.FIXED_AXES)

    def __repr__(self) -> str:
        """Return a string representation of the timeseries index."""
        if self._value is None:
            return "timeseries_idx(placeholder)"
        if isinstance(self._value, np.ndarray):
            return f"timeseries_idx({self._value.tolist()!r})"
        return "timeseries_idx(<formula>)"


class ConstTimeseriesIndex(ConstIndex, TimeseriesIndex):
    """ConstIndex baked into the graph as an ``array_constant`` over ``axes=(TIME_AXIS,)``.

    Specialization of :class:`ConstIndex` fixing ``axes=(TIME_AXIS,)`` (via
    the :attr:`~TimeseriesIndex.FIXED_AXES` inherited from
    :class:`TimeseriesIndex`).  Immutable after construction; the node is
    permanently fixed.

    It is *also* a :class:`TimeseriesIndex`, deliberately: that is the type
    that means "time-shaped, whatever the value source", and it is what model
    ``Inputs``/``Outputs`` contracts annotate a time-shaped field with. Only
    :class:`ConstIndex` participates in behavioural dispatch (Scenario refuses
    to override a structural constant before any timeseries-specific
    validation is reached), so the second base is a shape declaration, not a
    behavioural one. Construction resolves to :meth:`ConstIndex.__init__`,
    which builds the node directly.

    Parameters
    ----------
    name:
        Human-readable name for this index.
    value:
        Fixed array of time-step values.  Stored via :func:`numpy.asarray`
        and used to create an ``array_constant`` graph node over
        ``axes=(TIME_AXIS,)``.

    Examples
    --------
    >>> import numpy as np
    >>> ts = ConstTimeseriesIndex("demand", np.array([10.0, 20.0, 30.0]))
    >>> ts
    const_timeseries_idx([10.0, 20.0, 30.0])
    """

    def __init__(self, name: str, value: np.ndarray) -> None:
        super().__init__(name, value, axes=self.FIXED_AXES)

    def __repr__(self) -> str:
        """Return a string representation of the constant timeseries index."""
        assert isinstance(self._value, np.ndarray)
        return f"const_timeseries_idx({self._value.tolist()!r})"


def named_shape(prefix: str, axes: tuple[Axis, ...]) -> tuple[type, type, type]:
    """Build the (Index, ConstIndex, DistributionIndex) shape classes for *axes*.

    Deprecated: declare the shape classes directly (see *Shape classes* on
    :class:`Index`), which Pyright can check::

        class GridIndex(Index, axes=(x, y)): ...
        class ConstGridIndex(ConstIndex, GridIndex): ...
        class DistributionGridIndex(DistributionIndex, GridIndex): ...

    Returns ``({prefix}Index, Const{prefix}Index, Distribution{prefix}Index)``,
    built that way. Emits :class:`DeprecationWarning`.
    """
    warnings.warn(
        "named_shape() is deprecated and will be removed in a future milestone. "
        f"Declare the shape classes directly: class {prefix}Index(Index, axes=...): ..., "
        f"class Const{prefix}Index(ConstIndex, {prefix}Index): ..., "
        f"class Distribution{prefix}Index(DistributionIndex, {prefix}Index): ...",
        DeprecationWarning,
        stacklevel=2,
    )
    plain = types.new_class(f"{prefix}Index", (Index,), {"axes": axes})
    const = types.new_class(f"Const{prefix}Index", (ConstIndex, plain))
    dist = types.new_class(f"Distribution{prefix}Index", (DistributionIndex, plain))
    return plain, const, dist


class DistributionIndex(Index):
    """Index backed by any scipy-compatible distribution.

    Immutable after construction.  The underlying node is a
    ``graph.placeholder`` (same as an abstract :class:`Index`); the ensemble
    samples the frozen distribution and injects the result at evaluation time.
    To replace the distribution across runs use :class:`~simulation.scenario.Scenario`
    with a :class:`Distribution` override.

    Parameters
    ----------
    name:
        Human-readable name for this index.
    distribution:
        A callable (e.g. ``scipy.stats.uniform``) that, when called with
        ``**params``, returns a frozen ``Distribution``-conformant object.
    params:
        Keyword arguments forwarded verbatim to *distribution*.  scipy
        validates the parameter values at construction time.
    axes:
        Keyword-only. The axes of an array-valued index, one per dimension:
        each sample is an array of shape *shape*, the values of one draw
        laid out along *axes*. Given together with *shape*; a shape class
        (see *Shape classes* on :class:`Index`) supplies it.
    shape:
        Keyword-only. The size along each of *axes*, in order: 1, or the
        axis's declared length if it declares one. Given together with
        *axes*, also for a shape class.

    Raises
    ------
    ValueError
        If only one of *axes* and *shape* is given, or *shape* does not fit
        *axes*.

    Examples
    --------
    >>> from scipy import stats
    >>> idx = DistributionIndex("parking capacity", stats.uniform, {"loc": 350.0, "scale": 100.0})

    An array-valued index over two axes, sampled element-wise:

    >>> from civic_digital_twins.dt_model.axes import DomainAxis
    >>> zone, hour = DomainAxis("zone"), DomainAxis("hour")
    >>> demand = DistributionIndex("demand", stats.poisson, {"mu": 20.0}, axes=(zone, hour), shape=(3, 24))
    >>> demand.sample(size=5).shape
    (5, 3, 24)
    """

    def __init__(
        self,
        name: str,
        distribution: Callable[..., Any],
        params: dict[str, Any],
        *,
        axes: tuple[Axis, ...] | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        axes = self._resolve_axes(name, axes)
        if (axes is None) != (shape is None):
            fixed = getattr(self, "FIXED_AXES", None)
            if fixed is not None:
                raise ValueError(
                    f"{type(self).__name__} {name!r}: shape= is required, one size per axis of {_axes_repr(fixed)}."
                )
            raise ValueError(f"DistributionIndex {name!r}: axes and shape must be given together.")
        if axes is not None and shape is not None:
            validate_value_shape(f"{type(self).__name__} {name!r}", axes, tuple(shape))
        self._distribution = distribution
        self._params = dict(params)
        self._frozen: Distribution = cast(Distribution, distribution(**params))
        super().__init__(name, None, axes=axes)  # placeholder; frozen dist stored separately
        if axes is not None and shape is not None:
            self._sizes = dict(zip((ax.name for ax in axes), shape, strict=True))

    @property
    def distribution(self) -> Callable[..., Any]:
        """The callable used to create the frozen distribution."""
        return self._distribution

    @property
    def params(self) -> dict[str, Any]:
        """Copy of the parameters used to create the frozen distribution."""
        return dict(self._params)

    @property
    def frozen_distribution(self) -> Distribution:
        """The frozen distribution instance sampled by the ensemble."""
        return self._frozen

    @property
    def is_abstract(self) -> bool:
        """Always ``True``: a distribution-backed index is always sampled by the ensemble."""
        return True

    @property
    def shape(self) -> tuple[int, ...]:
        """Per-axis sizes, in declared-axes order; ``()`` for a scalar index."""
        return tuple(self._sizes[ax.name] for ax in (self._axes or ()))

    def sample(self, rng: np.random.Generator | None = None, size: int = 1) -> np.ndarray:
        """Draw ``size`` samples from the frozen distribution.

        Parameters
        ----------
        rng:
            Optional :class:`numpy.random.Generator` for reproducibility.
            When ``None``, the global NumPy random state is used.
        size:
            Number of samples to draw. Defaults to 1.

        Returns
        -------
        np.ndarray
            Array of shape ``(size,)`` for a scalar index, or
            ``(size, *shape)`` for a declared ``axes=``/``shape=`` index.
        """
        full_size = (size, *self.shape) if self.shape else size
        return np.asarray(self._frozen.rvs(size=full_size, random_state=rng))

    def __repr__(self) -> str:
        """Return a string representation of the distribution index."""
        dist_name = getattr(self._distribution, "__name__", repr(self._distribution))
        return f"dist_idx({self._name!r}, {dist_name}, {self._params!r})"


class ConditionalDistributionIndex(Index):
    """Distribution-backed index whose distribution depends on resolved parent values.

    Always abstract (placeholder mode): the underlying node is a
    ``graph.placeholder``, like an unconditional abstract :class:`Index`.
    The ensemble resolves parent values first, then calls *factory* to obtain
    the frozen :class:`Distribution` for each joint parent configuration.

    The *factory* is called with keyword arguments keyed by parent names::

        temp_given_weather = ConditionalDistributionIndex(
            "temperature",
            parents=[cv_weather],
            factory=lambda weather: (
                stats.norm(loc=25.0, scale=3.0) if weather == "good"
                else stats.norm(loc=15.0, scale=5.0)
            ),
        )

    Parameters
    ----------
    name:
        Human-readable name.
    parents:
        Ordered list of parent indexes whose resolved values are forwarded to
        *factory* as keyword arguments.  Valid parent types are
        :class:`CategoricalIndex`, :class:`ConditionalCategoricalIndex`,
        :class:`DistributionIndex`, and :class:`ConditionalDistributionIndex`.
    factory:
        Callable ``(**parent_values) -> Distribution``.  Should return a frozen
        scipy-compatible distribution (satisfies :class:`Distribution` protocol).

    Raises
    ------
    TypeError
        If any parent is not of a supported type.
    """

    def __init__(
        self,
        name: str,
        parents: "Sequence[CategoricalIndex | ConditionalCategoricalIndex | DistributionIndex | ConditionalDistributionIndex]",  # noqa: E501
        factory: "Callable[..., Any]",
    ) -> None:
        for p in parents:
            if not isinstance(
                p,
                CategoricalIndex | ConditionalCategoricalIndex | DistributionIndex | ConditionalDistributionIndex,
            ):
                raise TypeError(
                    f"ConditionalDistributionIndex {name!r}: parent {p!r} must be a "
                    "CategoricalIndex, ConditionalCategoricalIndex, DistributionIndex, "
                    "or ConditionalDistributionIndex."
                )
        self._parents: list[
            CategoricalIndex | ConditionalCategoricalIndex | DistributionIndex | ConditionalDistributionIndex
        ] = list(parents)
        self._factory = factory
        super().__init__(name, None)  # placeholder mode — no unconditional distribution

    @property
    def parents(
        self,
    ) -> "list[CategoricalIndex | ConditionalCategoricalIndex | DistributionIndex | ConditionalDistributionIndex]":  # noqa: E501
        """Parent indexes whose values are passed to the factory."""
        return list(self._parents)

    def distribution_for(self, **parent_values: object) -> Distribution:
        """Return the frozen distribution for a given parent configuration.

        Parameters
        ----------
        **parent_values:
            Keyword arguments keyed by parent :attr:`~Index.name`.

        Returns
        -------
        Distribution
            A frozen scipy-compatible distribution.
        """
        return cast(Distribution, self._factory(**parent_values))

    def sample_for(
        self,
        rng: np.random.Generator | None = None,
        size: int = 1,
        **parent_values: str,
    ) -> np.ndarray:
        """Draw ``size`` samples for a given parent configuration.

        Parameters
        ----------
        rng:
            Optional :class:`numpy.random.Generator` for reproducibility.
            When ``None``, the global NumPy random state is used.
        size:
            Number of samples to draw. Defaults to 1.
        **parent_values:
            Keyword arguments keyed by parent :attr:`~Index.name`.

        Returns
        -------
        np.ndarray
            Array of shape ``(size,)`` containing the samples.
        """
        dist = self.distribution_for(**parent_values)
        return np.asarray(dist.rvs(size=size, random_state=rng))

    def __repr__(self) -> str:
        """Return a string representation of the conditional distribution index."""
        return f"ConditionalDistributionIndex({self.name!r}, parents={[p.name for p in self._parents]!r})"


class CategoricalIndex(Index):
    """Index backed by a finite string-keyed probability distribution.

    Always abstract (placeholder mode): the underlying node is a
    ``graph.placeholder``, equivalent to ``Index(name, value=None)``.
    The declared probabilities describe how the index should be sampled;
    they do not affect graph evaluation directly.

    Because :class:`GenericIndex.__eq__` returns a ``graph.equal`` node,
    a ``CategoricalIndex`` can be used as a guard in ``graph.piecewise``::

        mode = CategoricalIndex("mode", {"electric": 0.6, "diesel": 0.4})
        factor = Index("factor", graph.piecewise(
            (0.0,   mode == "electric"),
            (1.2,   True),
        ))

    *outcomes* may also be a bare support set — a ``list[str]`` or other
    ``Iterable[str]`` with no weights — for indexes that are only ever used
    where weights don't matter: guard conditions (``idx == "value"``) and
    deterministic ``parameters=`` grid sweeps::

        mode_param = CategoricalIndex("mode_param", ["bike", "train"])

    Such a *weight-free* index has a ``.support`` but no ``.outcomes``:
    accessing :attr:`outcomes` or calling :meth:`sample` raises
    ``ValueError`` rather than silently assuming uniform weights.

    Parameters
    ----------
    name:
        Human-readable name.
    outcomes:
        Either a ``dict[str, float]`` mapping each outcome key to its
        probability (all values strictly positive, summing to 1.0 within a
        small tolerance), or a non-empty ``Iterable[str]`` of outcome keys
        with no weights (weight-free / support-only).

    Raises
    ------
    ValueError
        If *outcomes* is empty, contains duplicate keys (support-only form),
        any probability is non-positive (weighted form), or the
        probabilities do not sum to 1.0 (weighted form).
    """

    def __init__(self, name: str, outcomes: dict[str, float] | Iterable[str]) -> None:
        if isinstance(outcomes, dict):
            if not outcomes:
                raise ValueError(f"CategoricalIndex {name!r}: 'outcomes' must not be empty.")
            non_positive = [k for k, p in outcomes.items() if p <= 0]
            if non_positive:
                raise ValueError(
                    f"CategoricalIndex {name!r}: all probabilities must be strictly positive; "
                    f"non-positive keys: {non_positive}."
                )
            total = sum(outcomes.values())
            if not np.isclose(total, 1.0):
                raise ValueError(f"CategoricalIndex {name!r}: probabilities must sum to 1.0; got {total}.")
            self._outcomes: dict[str, float] | None = dict(outcomes)
            self._support: list[str] = list(outcomes)
        else:
            support = list(outcomes)
            if not support:
                raise ValueError(f"CategoricalIndex {name!r}: 'outcomes' must not be empty.")
            duplicates = [k for k in dict.fromkeys(support) if support.count(k) > 1]
            if duplicates:
                raise ValueError(f"CategoricalIndex {name!r}: outcome keys must be unique; duplicates: {duplicates}.")
            self._outcomes = None
            self._support = support
        super().__init__(name, None)  # placeholder mode

    @property
    def outcomes(self) -> dict[str, float]:
        """Outcome probabilities, in declaration order.

        Raises
        ------
        ValueError
            If this index was constructed weight-free (support-only) — there
            are no probabilities to return.
        """
        if self._outcomes is None:
            raise ValueError(
                f"CategoricalIndex {self.name!r} was constructed without weights (support-only); "
                "'.outcomes' is unavailable. Pass a dict[str, float] at construction, or a "
                "scenario override, to give it weights before using it probabilistically."
            )
        return dict(self._outcomes)

    @property
    def support(self) -> list[str]:
        """Ordered list of outcome keys."""
        return list(self._support)

    def sample(self, rng: np.random.Generator | None = None, size: int = 1) -> np.ndarray:
        """Draw ``size`` keys proportionally to outcome probabilities.

        Parameters
        ----------
        rng:
            Optional :class:`numpy.random.Generator` for reproducibility.
            When ``None``, the global NumPy random state is used.
        size:
            Number of samples to draw. Defaults to 1.

        Returns
        -------
        np.ndarray
            Object-dtype array of shape ``(size,)`` containing the sampled keys.

        Raises
        ------
        ValueError
            If this index was constructed weight-free (support-only) — there
            are no weights to sample from.
        """
        if self._outcomes is None:
            raise ValueError(
                f"CategoricalIndex {self.name!r} was constructed without weights (support-only); "
                "cannot sample it. Pass a dict[str, float] at construction, or a scenario "
                "override, to give it weights before sampling."
            )
        keys = self.support
        probs = [self._outcomes[k] for k in keys]
        if rng is not None:
            return np.asarray(rng.choice(keys, size=size, p=probs), dtype=object)  # type: ignore[return-value]
        return np.asarray(np.random.choice(keys, size=size, p=probs), dtype=object)  # type: ignore[return-value]

    def __repr__(self) -> str:
        """Return a string representation of the categorical index."""
        payload = self._outcomes if self._outcomes is not None else self._support
        return f"CategoricalIndex({self.name!r}, {payload!r})"


class ConditionalCategoricalIndex(Index):
    """Categorical index whose outcome probabilities depend on resolved parent values.

    Like :class:`CategoricalIndex`, it is always abstract (placeholder mode):
    the underlying node is a ``graph.placeholder``.  The *support* (set of
    possible outcome keys) is fixed at construction time; only the probability
    distribution over that support varies with the parent configuration.

    The *factory* is called by the ensemble once per joint parent configuration
    with keyword arguments keyed by parent names::

        P_weather_given_season = ConditionalCategoricalIndex(
            "weather",
            parents=[cv_season],
            support=["good", "unsettled", "bad"],
            factory=lambda season: {
                "good":      0.6 if season == "summer" else 0.2,
                "unsettled": 0.3 if season == "summer" else 0.3,
                "bad":       0.1 if season == "summer" else 0.5,
            },
        )

    Parameters
    ----------
    name:
        Human-readable name.
    parents:
        Ordered list of :class:`CategoricalIndex` or
        :class:`ConditionalCategoricalIndex` instances whose resolved values
        are forwarded to *factory* as keyword arguments.
    support:
        Fixed, non-empty list of string outcome keys.  The *factory* must
        return a probability dict with exactly these keys.
    factory:
        Callable ``(**parent_values: str) -> dict[str, float]``.  The returned
        dict must have the same keys as *support* with strictly positive values
        summing to 1.0 (validated at each call).

    Raises
    ------
    ValueError
        If *support* is empty, *parents* contains an invalid type, or the
        *factory* return value fails validation.
    """

    def __init__(
        self,
        name: str,
        parents: "Sequence[CategoricalIndex | ConditionalCategoricalIndex]",
        support: list[str],
        factory: "Callable[..., dict[str, float]]",
    ) -> None:
        if not support:
            raise ValueError(f"ConditionalCategoricalIndex {name!r}: 'support' must not be empty.")
        for p in parents:
            if not isinstance(p, CategoricalIndex | ConditionalCategoricalIndex):
                raise TypeError(
                    f"ConditionalCategoricalIndex {name!r}: parent {p!r} must be a "
                    "CategoricalIndex or ConditionalCategoricalIndex."
                )
        self._parents: list[CategoricalIndex | ConditionalCategoricalIndex] = list(parents)
        self._support: list[str] = list(support)
        self._factory = factory
        super().__init__(name, None)  # placeholder mode

    @property
    def parents(self) -> "list[CategoricalIndex | ConditionalCategoricalIndex]":
        """Parent indexes whose values are passed to the factory."""
        return list(self._parents)

    @property
    def support(self) -> list[str]:
        """Fixed ordered list of outcome keys."""
        return list(self._support)

    def outcomes_for(self, **parent_values: str) -> dict[str, float]:
        """Return the outcome probabilities for a given parent configuration.

        Parameters
        ----------
        **parent_values:
            Keyword arguments keyed by parent :attr:`~Index.name`, one per
            parent in :attr:`parents`.

        Returns
        -------
        dict[str, float]
            Outcome probabilities summing to 1.0, with keys matching
            :attr:`support`.

        Raises
        ------
        ValueError
            If the factory returns an invalid distribution.
        """
        outcomes = self._factory(**parent_values)
        keys_ok = set(outcomes) == set(self._support)
        if not keys_ok:
            raise ValueError(
                f"ConditionalCategoricalIndex {self.name!r}: factory returned keys "
                f"{sorted(outcomes)} but support is {self._support}."
            )
        non_positive = [k for k, p in outcomes.items() if p <= 0]
        if non_positive:
            raise ValueError(
                f"ConditionalCategoricalIndex {self.name!r}: factory returned non-positive "
                f"probabilities for keys: {non_positive}."
            )
        total = sum(outcomes.values())
        if not np.isclose(total, 1.0):
            raise ValueError(
                f"ConditionalCategoricalIndex {self.name!r}: factory probabilities sum to {total}, expected 1.0."
            )
        return outcomes

    def sample_for(
        self,
        rng: np.random.Generator | None = None,
        size: int = 1,
        **parent_values: str,
    ) -> np.ndarray:
        """Draw ``size`` outcome keys for a given parent configuration.

        Parameters
        ----------
        rng:
            Optional :class:`numpy.random.Generator` for reproducibility.
            When ``None``, the global NumPy random state is used.
        size:
            Number of samples to draw. Defaults to 1.
        **parent_values:
            Keyword arguments keyed by parent :attr:`~Index.name`.

        Returns
        -------
        np.ndarray
            Object-dtype array of shape ``(size,)`` containing the sampled keys.
        """
        outcomes = self.outcomes_for(**parent_values)
        keys = list(outcomes.keys())
        probs = [outcomes[k] for k in keys]
        if rng is not None:
            return np.asarray(rng.choice(keys, size=size, p=probs), dtype=object)  # type: ignore[return-value]
        return np.asarray(np.random.choice(keys, size=size, p=probs), dtype=object)  # type: ignore[return-value]

    def __repr__(self) -> str:
        """Return a string representation of the conditional categorical index."""
        return (
            f"ConditionalCategoricalIndex({self.name!r}, "
            f"parents={[p.name for p in self._parents]!r}, "
            f"support={self._support!r})"
        )
