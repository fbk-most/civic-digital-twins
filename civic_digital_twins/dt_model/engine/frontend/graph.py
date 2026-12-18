"""Computation Graph Building.

This module allows to build an abstract computation graph using TensorFlow-like
computation primitives and concepts. These primitives and concepts are also similar
to NumPy primitives, albeit with minor naming differences.

This module provides:

1. Basic node types for constants and placeholders
2. Domain-carrying node types (array_constant, array_placeholder), shaped by
   an ``axes=`` tuple — for instance, a timeseries is ``axes=(TIME_AXIS,)``
3. Arithmetic operations (add, subtract, multiply, divide, power, negate)
4. Comparison operations (equal, not_equal, less, less_equal, greater, greater_equal)
5. Logical operations (and, or, xor, not)
6. Mathematical operations (exp, log)
7. Conditional operations (where, MultiClauseOp, multi_clause_where,
   exclusive_multi_clause_where, piecewise)
8. Variant selection (variant_selector)
9. Reduction operations (project_using_sum, project_using_mean, project_using_min,
   project_using_max, project_using_std, project_using_var, project_using_median,
   project_using_prod, project_using_any, project_using_all,
   project_using_count_nonzero, project_using_quantile)
10. Support for user-defined functions.
11. Built-in debug operations (tracepoint, breakpoint)
12. Support for infix and unary operators (e.g., `a + b`, `~a`).

The nodes form a directed acyclic graph (DAG) that represents computations
to be performed. Each node implements a specific operation and stores its
inputs as attributes. The graph can then be evaluated by traversing the nodes
and performing their operations using NumPy, TensorFlow, etc.

Reduction operations project a tensor onto a lower-dimensional space by
reducing it along a named semantic axis.  For example, project_using_sum
computes the sum of tensor elements along the specified axis, collapsing it
to size 1 (keepdims=True) so that results broadcast correctly against the
original shape.

To allow for uniform manipulation, we define the following operation groups:

1. BinaryOp: Operations that take two graph nodes as input
2. UnaryOp: Operations that take one graph node as input
3. ProjectionOp: Operations that take a graph node and a semantic
   :class:`~civic_digital_twins.dt_model.axes.Axis` specification, reducing
   the tensor along that axis using a specific aggregation function.

Here's an example of what you can do with this module:

    >>> from civic_digital_twins.dt_model.engine.frontend import graph
    >>> from civic_digital_twins.dt_model.axes import Axis, DOMAIN
    >>>
    >>> a = graph.placeholder("a", 1.0)
    >>> b = graph.constant(2.0)
    >>> c = a + b
    >>> d = c * c + 1
    >>>
    >>> # Project to a lower-dimensional space by summing over the time axis
    >>> time_axis = Axis("time", DOMAIN)
    >>> ts = graph.array_constant([1.0, 2.0, 3.0], axes=(time_axis,))
    >>> f = graph.project_using_sum(ts, axis=time_axis)

Like TensorFlow, we support placeholders. That is, variables with a given
name that can be filled in at execution time with concrete values. We also
support constants, which must be bool, float, or int scalars.

Because our goal is to *capture* the arguments provided to function invocations
for later evaluation, we are using classes instead of functions. (We could
alternatively have used closures, but it would have been more clumsy.) To keep
the invoked entities names as close as possible to TensorFlow, we named the
classes using snake_case rather than CamelCase. This is a pragmatic and conscious
choice: violating PEP8 to produce code that reads like TensorFlow.

The main type in this module is the `Node`, representing a node in the
computation graph. Each operation (e.g., `add`) is a subclass of the `Node`
capturing the arguments it has been provided on construction.

Design Decisions
----------------

1. Class-based vs Function-based:
   - Classes capture operation arguments naturally
   - Enable visitor pattern for transformations
   - Allow future addition of operation-specific attributes

2. Snake Case Operation Names:
   - Match NumPy/TensorFlow conventions
   - Improve readability in mathematical context

3. Node Identity:
   - Nodes are identified by their instance identity
   - Enables graph traversal and transformation

4. Gradual, Static Typing:
    - Produce static type errors for explicitly-typed nodes
    - No static type errors otherwise

5. Node Representation:
    - The __repr__ of a node emits the Python code that would generate the node
    - Therefore, the __repr__ representation is round-trippable

Gradual, Static Typing
----------------------

The `Node` class is actually `Node[T]`. If you explicitly
assign types using `placeholder` and `constant`, the
type checker will produce type errors for mismatched operations.

If at least a node is untyped, then operations are always
possible without getting static type errors.

`T` names a *quantity kind* — what the node's values mean (a vehicle
count, a currency amount, a probability) — not its array shape. A
node's axes (time, space, ensemble, ...) are tracked separately, at
runtime, by the axis-labeling machinery; two nodes can share a `T`
while carrying different axes, or carry the same axes while
representing unrelated quantities. For example:

    class VehicleCount:
        '''Represents a count of vehicles.'''

    class Currency:
        '''Represents a monetary amount.'''

    a = graph.constant[VehicleCount](14)
    b = graph.constant[Currency](117)
    c = a + b  # This line produces a static type error due to incompatible types

    d = graph.constant[VehicleCount](14)
    e = graph.constant(117)
    f = d + e  # No static type error: untyped nodes default to Unknown

This module's code contains comments explaining how to upgrade
to a stricted version of type checking with Python>=3.13.

Node Representation
-------------------

Given this code:

    a = graph.placeholder("a")
    b = graph.placeholder("b")
    c = a + b

If you print each node, you obtain:

    n1 = graph.placeholder(name="a", default_value=None)
    n2 = graph.placeholder(name="b", default_value=None)
    n3 = graph.add(left=n1, right=n2, name="")

That is, the `__repr__` (and `__str__`) of each node is an SSA representation
where you see the node IDs (the format is `nX` where `X` is the ID) and the
arguments with which they were constructed.

Crucially, if you execute the `__repr__` of each node, you get back the
same graph that you have constructed with the original code.

Node Identity and Equality
--------------------------

Nodes in this module override Python's standard equality operators (`==`, `!=`, etc.)
to create new graph operations rather than test for object equality.

For example:
    x == y   # Creates a graph.equal operation node
    x < y    # Creates a graph.less operation node

When you need to check if two nodes are the same object (identity comparison),
use Python's `is` operator instead:

    x is y   # Tests if x and y are the same object

This behavior impacts code that needs to find nodes in collections like lists:

    # Won't work as expected:
    nodes.index(my_node)  # Uses `==` internally

    # Correct approach:
    next(i for i, n in enumerate(nodes) if n is my_node)
"""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple, Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from ...axes import (
    DOMAIN,
    Axis,
    BoundaryCondition,
    Reflect,
    SetType,
    _same_type_declaration,
    declared_labels,
    declared_length,
    filter_by_role,
    refine_axis,
    replaced_axis,
    union_axes,
    validate_distinct_axes,
)
from .. import atomic, compileflags

Scalar = bool | float | int | str
"""Type alias for supported scalar value types."""


class _cached_output_axes(functools.cached_property):
    """Cached ``output_axes`` that resolves deep graphs iteratively.

    Subclass overrides normally recurse through operand ``output_axes`` and hit
    ``RecursionError`` on long chains. On a cache miss this walks the dependency
    subgraph with an explicit stack and fills every node's cache bottom-up, then
    the override runs with its operand values already cached.
    """

    def __get__(self, instance: Node | None, owner: type | None = None) -> tuple[Axis, ...]:
        if instance is None:
            return self  # type: ignore[return-value]
        cached = instance.__dict__.get("output_axes")
        if cached is not None:
            return cast(tuple[Axis, ...], cached)
        _resolve_output_axes(instance)
        return cast(tuple[Axis, ...], instance.__dict__["output_axes"])


def _output_axes_dependencies(node: Node) -> tuple[Node, ...]:
    """Operands whose ``output_axes`` *node*'s own override reads."""
    if isinstance(node, BinaryOp):
        return (node.left, node.right)
    if isinstance(node, UnaryOp):
        return (node.node,)
    if isinstance(node, where):
        return (node.condition, node.then, node.otherwise)
    if isinstance(node, MultiClauseOp):
        deps: list[Node] = []
        for cond, val in node.clauses:
            deps.append(cond)
            deps.append(val)
        deps.append(node.default_value)
        return tuple(deps)
    if isinstance(node, (ProjectionOp, AxisOp, laplacian, broadcast_to)):
        return (node.node,)
    if isinstance(node, function_call):
        return tuple(node.arguments)
    return ()


def _resolve_output_axes(root: Node) -> None:
    """Fill ``output_axes`` caches for *root*'s subgraph in post-order, without recursion."""
    visiting: set[Node] = set()
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            visiting.discard(node)
            if "output_axes" not in node.__dict__:
                descriptor = None
                for cls in type(node).__mro__:
                    if "output_axes" in cls.__dict__:
                        descriptor = cls.__dict__["output_axes"]
                        break
                if isinstance(descriptor, functools.cached_property):
                    node.__dict__["output_axes"] = descriptor.func(node)
                else:
                    node.__dict__["output_axes"] = node.output_axes
            continue
        if "output_axes" in node.__dict__:
            continue
        if node in visiting:
            raise RecursionError(
                f"cycle detected while resolving output_axes at node {node.name or f'<unnamed node {node.id}>'}"
            )
        visiting.add(node)
        stack.append((node, True))
        for dep in reversed(_output_axes_dependencies(node)):
            if "output_axes" not in dep.__dict__:
                stack.append((dep, False))


NODE_FLAG_TRACE = compileflags.TRACE
"""Inserts a tracepoint at the corresponding graph node."""

NODE_FLAG_BREAK = compileflags.BREAK
"""Inserts a breakpoint at the corresponding graph node."""


_id_generator = atomic.Int()
"""Atomic integer generator for unique node IDs."""

# Evolving the Typing Strategy
# ----------------------------
#
# Node(Generic[T]) enables static type checking: if all participating nodes
# are explicitly typed, Pyright will issue static type errors resulting in
# error squiggles inside IDEs. Otherwise, it behaves like type-less code: fully
# flexible but risking typing errors at runtime.
#
# This behavior is documented in the module docstring. Here, we outline how
# to migrate to stricter type checking once @scc-digitalhub permits it.
#
# We now target Python >= 3.12, so PEP 695 syntax is used throughout this
# module (``class Foo[T]:`` and ``type Alias[T] = ...``).  The next upgrade
# step — once Python >= 3.13 becomes the minimum — would look like this:
#
#   class Erased:
#       """Represents the type-erased dimension."""
#
#   class Node[T = Erased]: ...   # PEP 696 default — requires Python >= 3.13
#   class where[C = Erased, T = Erased](Node[T]): ...   # ditto
#
#   def erase[T](node: Node[T]) -> Node[Erased]:
#       """Explicitly erase the type of a node."""
#       return cast(Node[Erased], node)
#
# With this setup, untyped nodes default to `Node[Erased]` instead of
# `Node[Unknown]`, and type operations like `a + b` are only allowed if
# both operands have the exact same type — including `Erased`.
#
# This allows us to enforce strict typing discipline, while still permitting
# intentional erasure (via `erase(...)`) at evaluation time.
#
# In that world, downstream modules (e.g., `linearize.py`) could be typed
# to accept `Node[Erased]`, effectively forcing the compiler to apply type
# erasure before starting to lower the code.
#
# While we're waiting, would you like play a nice game of chess? If so, my
# suggestion is that we continue on from this historical game:
#
#     a b c d e f g h
#     ---------------
# 8 | r n b . k b n r | 8
# 7 | p . p p . p p p | 7
# 6 | . . . . . . . . | 6
# 5 | . p . . . . . . | 5
# 4 | . . B . P p . q | 4
# 3 | . . . . . . . . | 3
# 2 | P P P P . . P P | 2
# 1 | R N B Q . K N R | 1
#     ---------------
#     a b c d e f g h
#
# Moves so far:
#
# 1. e4   e5
#
# 2. f4   exf4
#
# 3. Bc4  Qh4+
#
# 4. Kf1  b5
#
# I play Kieseritzky (black) and you play Anderssen. Make sure you tag
# me when you want my next move. My ELO is probably 400.
#
# Your move?
#
# Or would you like to play Global Termonuclear War instead?
#
#              -sbs (2025-07-29)

# In the rest of the file, `T` is used as a type parameter for `Node`,
# while `C` is used as a type parameter for boolean conditions.


def ensure_node[T](value: Node[T] | HasNode[T] | Scalar) -> Node[T]:
    """Convert a scalar value to a constant node if necessary.

    If *value* is already a ``Node`` it is returned as-is.  If it implements
    :class:`HasNode` (e.g. any ``GenericIndex`` subclass), its ``.node``
    property is returned directly.  Anything else is wrapped in a
    ``constant`` node.
    """
    if isinstance(value, Node):
        return value
    if isinstance(value, HasNode):
        return value.node
    return constant(value)


class Node[T]:
    """
    Base class for all computation graph nodes.

    Design Notes
    ------------

    1. Identity Semantics:
        - Nodes use identity-based hashing and equality
        - This allows graph traversal algorithms to work correctly
        - Enables use of nodes as dictionary and sets keys

    2. Debug Support:
        - Nodes carry flags for debugging (trace/break)
        - Names for better error reporting
        - Extensible flag system for future debug features
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.flags = 0
        self.id = _id_generator.add(1)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Semantic domain axes carried by this node's output.

        Scalar (non-timeseries, non-spatial) nodes return ``()``.
        Subclasses override this to propagate or remove axes.
        """
        return ()

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Axes this node's operator is given as arguments (e.g. the axis of a reduction).

        An axis argument names an axis of the operand, and its declaration
        (``length=``, ``labels=``) applies to that axis like the operand's
        own; a reduction removes the axis from ``output_axes``, so this is
        where its declaration is found. Nodes without axis arguments return
        ``()``.
        """
        return ()

    def maybe_set_name(self, name: str) -> None:
        """Set the node name unless it has already been set."""
        self.name = self.name if self.name else name

    def __str__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return repr(self)  # subclasses define suitable __repr__

    def __hash__(self) -> int:
        """Override hash to use identity-based hashing.

        We need to do this because we override the `__eq__` method to support lazy equality.
        """
        return id(self)

    # Arithmetic operators
    def __add__(self, other: Node[T] | Scalar) -> Node[T]:
        """Add two nodes or a node and a scalar."""
        return add(self, ensure_node(other))

    def __radd__(self, other: Node[T] | Scalar) -> Node[T]:
        """Add two nodes or a node and a scalar."""
        return add(ensure_node(other), self)

    def __sub__(self, other: Node[T] | Scalar) -> Node[T]:
        """Subtract two nodes or a node and a scalar."""
        return subtract(self, ensure_node(other))

    def __rsub__(self, other: Node[T] | Scalar) -> Node[T]:
        """Subtract two nodes or a node and a scalar."""
        return subtract(ensure_node(other), self)

    def __mul__(self, other: Node[T] | Scalar) -> Node[T]:
        """Multiply two nodes or a node and a scalar."""
        return multiply(self, ensure_node(other))

    def __rmul__(self, other: Node[T] | Scalar) -> Node[T]:
        """Multiply two nodes or a node and a scalar."""
        return multiply(ensure_node(other), self)

    def __truediv__(self, other: Node[T] | Scalar) -> Node[T]:
        """Divide two nodes or a node and a scalar."""
        return divide(self, ensure_node(other))

    def __rtruediv__(self, other: Node[T] | Scalar) -> Node[T]:
        """Divide two nodes or a node and a scalar."""
        return divide(ensure_node(other), self)

    def __pow__(self, other: Node[T] | Scalar) -> Node[T]:
        """Raise a node to the power of another node or scalar."""
        return power(self, ensure_node(other))

    def __rpow__(self, other: Node[T] | Scalar) -> Node[T]:
        """Raise a scalar or node to the power of this node."""
        return power(ensure_node(other), self)

    # Comparison operators
    #
    # See the companion `__hash__` comment.
    def __eq__(self, other: Node[T] | Scalar) -> Node[T]:  # type: ignore
        """Lazily check whether two nodes are equal."""
        return equal(self, ensure_node(other))

    def __ne__(self, other: Node[T] | Scalar) -> Node[T]:  # type: ignore
        """Lazily check whether two nodes are not equal."""
        return not_equal(self, ensure_node(other))

    def __lt__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is less than another."""
        return less(self, ensure_node(other))

    def __le__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is less than or equal to another."""
        return less_equal(self, ensure_node(other))

    def __gt__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is greater than another."""
        return greater(self, ensure_node(other))

    def __ge__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is greater than or equal to another."""
        return greater_equal(self, ensure_node(other))

    # Logical operators
    def __and__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically and with another."""
        return logical_and(self, ensure_node(other))

    def __rand__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically and with another."""
        return logical_and(ensure_node(other), self)

    def __or__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically or with another."""
        return logical_or(self, ensure_node(other))

    def __ror__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically or with another."""
        return logical_or(ensure_node(other), self)

    def __xor__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically xor with another."""
        return logical_xor(self, ensure_node(other))

    def __rxor__(self, other: Node[T] | Scalar) -> Node[T]:
        """Lazily check whether one node is logically xor with another."""
        return logical_xor(ensure_node(other), self)

    def __neg__(self) -> Node[T]:
        """Lazily negate the node element-wise (unary minus)."""
        return negate(self)

    def __invert__(self) -> Node[T]:
        """Lazily check whether one node is logically not."""
        return logical_not(self)

    # ------------------------------------------------------------------
    # Axis-taking operations (reducers and per-axis ops).
    #
    # Unlike GenericIndex's same-named methods (dt_model/model/index.py),
    # axis is always required here: defaulting it from an axis's semantic
    # role (e.g. "the sole DOMAIN axis") is a model-layer concern that this
    # engine layer deliberately does not know about. GenericIndex resolves
    # the default and delegates to these.
    # ------------------------------------------------------------------

    def sum(self, axis: Axis) -> Node[T]:
        """Return a node summing this node's values along axis."""
        return project_using_sum(self, axis)

    def mean(self, axis: Axis) -> Node[T]:
        """Return a node averaging this node's values along axis."""
        return project_using_mean(self, axis)

    def min(self, axis: Axis) -> Node[T]:
        """Return a node computing the minimum of this node's values along axis."""
        return project_using_min(self, axis)

    def max(self, axis: Axis) -> Node[T]:
        """Return a node computing the maximum of this node's values along axis."""
        return project_using_max(self, axis)

    def std(self, axis: Axis) -> Node[T]:
        """Return a node computing the standard deviation of this node's values along axis."""
        return project_using_std(self, axis)

    def var(self, axis: Axis) -> Node[T]:
        """Return a node computing the variance of this node's values along axis."""
        return project_using_var(self, axis)

    def median(self, axis: Axis) -> Node[T]:
        """Return a node computing the median of this node's values along axis."""
        return project_using_median(self, axis)

    def prod(self, axis: Axis) -> Node[T]:
        """Return a node computing the product of this node's values along axis."""
        return project_using_prod(self, axis)

    def any(self, axis: Axis) -> Node[T]:
        """Return a node testing whether any value along axis is truthy."""
        return project_using_any(self, axis)

    def all(self, axis: Axis) -> Node[T]:
        """Return a node testing whether all values along axis are truthy."""
        return project_using_all(self, axis)

    def count_nonzero(self, axis: Axis) -> Node[T]:
        """Return a node counting non-zero values along axis."""
        return project_using_count_nonzero(self, axis)

    def quantile(self, axis: Axis, q: float) -> Node[T]:
        """Return a node computing the q-quantile of this node's values along axis."""
        return project_using_quantile(self, axis, q)

    def shift(self, axis: Axis, periods: int = 1, fill_value: float = 0.0) -> Node[T]:
        """Return a node shifting this node's values along axis, filling exposed positions.

        The axis must be ordered: a ``SetType`` axis raises ``ValueError``.
        """
        return shift(self, axis, periods, fill_value)

    def roll(self, axis: Axis, periods: int = 1) -> Node[T]:
        """Return a node circularly shifting this node's values along axis.

        The axis must be ordered: a ``SetType`` axis raises ``ValueError``.
        """
        return roll(self, axis, periods)

    def cumulative(self, axis: Axis) -> Node[T]:
        """Return a node computing the cumulative (running) sum of this node's values along axis.

        The axis must be ordered: a ``SetType`` axis raises ``ValueError``.
        """
        return cumulative(self, axis)

    def diff(self, axis: Axis, periods: int = 1, fill_value: float = 0.0) -> Node[T]:
        """Return a node computing the difference between this node and its shifted self.

        The axis must be ordered: a ``SetType`` axis raises ``ValueError``.
        """
        _check_axis_arguments(self, (axis,))
        _require_ordered_axis(self, axis, "diff")
        return self - self.shift(axis, periods, fill_value)

    def broadcast(self, *axes: Axis) -> Node[T]:
        """Return a node whose output_axes additionally include *axes*, its value constant along them.

        A structural declaration, not a value transformation: the result
        represents the same values as this node, just considered to
        additionally range over *axes* — see broadcast_to.

        An axis this node already carries is skipped, unless it adds a type
        declaration the carried one lacks (e.g. labels), so that the result
        carries the merged type (:func:`~...axes.refine_axis`). Conflicting
        types raise ``ValueError``.
        """
        carried = {ax: ax for ax in self.output_axes}
        new_axes = tuple(axis for axis in axes if axis not in carried or _refines(carried[axis], axis))
        return broadcast_to(self, new_axes) if new_axes else self

    def replace_axis(self, old: Axis, new: Axis) -> Node[T]:
        """Return a node with this node's value, carried by axis *new* in place of axis *old*.

        See :class:`replace_axes`.
        """
        return replace_axes(self, {old: new})

    def replace_axes(self, mapping: Mapping[Axis, Axis]) -> Node[T]:
        """Return a node with this node's value, each axis in *mapping* replaced by the axis it maps to.

        See :class:`replace_axes`.
        """
        return replace_axes(self, mapping)

    def take(self, codes: Node | HasNode | Scalar, axis: Axis) -> Node[T]:
        """Return a node looking up this node's value along *axis* at the positions *codes* name.

        See :class:`take`.
        """
        return take(self, codes, axis)

    def group_sum(
        self, codes: Node | HasNode | Scalar, axis: Axis, *, over: Axis | Sequence[Axis] | None = None
    ) -> Node[T]:
        """Return a node adding up this node's value into the members of *axis* that *codes* name.

        See :class:`group_sum`.
        """
        return group_sum(self, codes, axis, over=over)


@runtime_checkable
class HasNode[T](Protocol):
    """Protocol for objects that expose a graph node via a ``.node`` property.

    Implemented by all ``GenericIndex`` subclasses in ``dt_model``.  Accepting
    ``HasNode[T]`` alongside ``Node[T]`` in graph-function signatures lets
    callers pass index objects directly without extracting ``.node`` explicitly
    (lexical-scope analogue: the binding is determined by the call site, not by
    the object's internal structure).

    ``ensure_node()`` already handles ``HasNode``-shaped objects at runtime;
    this protocol closes the static-type gap so type checkers accept them too.
    """

    @property
    def node(self) -> Node[T]:
        """The underlying computation graph node."""
        ...  # pragma: no cover


class constant[T](Node[T]):
    """A constant scalar value in the computation graph.

    Args:
        value: The scalar value to store in this node.
    """

    def __init__(self, value: Scalar, name: str = "") -> None:
        super().__init__(name)
        self.value = value

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.constant(value={self.value}, name='{self.name}')"


class placeholder[T](Node[T]):
    """Named placeholder for a value to be provided during evaluation.

    Args:
        name: The name of the placeholder.
        default_value: Optional default scalar value to use when no value
            is provided at evaluation time.
    """

    def __init__(self, name: str, default_value: Scalar | None = None) -> None:
        super().__init__(name)
        self.default_value = default_value

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.placeholder(name='{self.name}', default_value={self.default_value})"


class array_constant[T](Node[T]):
    """A node holding a fixed array of values carrying declared domain axes.

    A timeseries is a common case (``axes=(TIME_AXIS,)``), but time is one
    domain axis among several — a grid or space-time node is no less
    fundamental — so shape lives in ``axes`` rather than in the node type.
    ``values`` is stored as-is.  The executor is responsible for converting it
    to a concrete array when the node is evaluated — consistent with how
    ``constant`` stores its scalar value without conversion.

    Args:
        values: Array-like data carrying the declared *axes*, in order.
        axes: The domain axes carried by ``values``, in declaration order,
            each listed once.
        name: Optional name for the node.

    Raises
    ------
        ValueError: If *axes* lists an axis more than once.
    """

    def __init__(self, values: ArrayLike, axes: tuple[Axis, ...] = (), name: str = "") -> None:
        super().__init__(name)
        validate_distinct_axes(f"array_constant {name!r}" if name else "array_constant", axes)
        self.values: ArrayLike = values
        self._axes = axes

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the declared domain axes for this node."""
        return self._axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.array_constant(values={self.values!r}, axes={self._axes!r}, name={self.name!r})"


class array_placeholder[T](Node[T]):
    """Named placeholder for an array value carrying declared domain axes.

    Args:
        name: The name of the placeholder.
        axes: The domain axes carried by the value provided at evaluation
            time, in declaration order, each listed once.

    Raises
    ------
        ValueError: If *axes* lists an axis more than once.
    """

    def __init__(self, name: str, axes: tuple[Axis, ...] = ()) -> None:
        super().__init__(name)
        validate_distinct_axes(f"array_placeholder {name!r}", axes)
        self._axes = axes

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the declared domain axes for this node."""
        return self._axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.array_placeholder(name={self.name!r}, axes={self._axes!r})"


class BinaryOp[T](Node[T]):
    """Base class for binary operations.

    Args:
        left: First input node; an index or a scalar becomes a node
        right: Second input node; an index or a scalar becomes a node
    """

    def __init__(self, left: Node[T] | HasNode[T] | Scalar, right: Node[T] | HasNode[T] | Scalar, name="") -> None:
        super().__init__(name)
        self.left = ensure_node(left)
        self.right = ensure_node(right)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the union of the left and right operand axes."""
        return union_axes(self.left.output_axes, self.right.output_axes)


class UnaryOp[T](Node[T]):
    """Base class for unary operations.

    Args:
        node: Input node; an index or a scalar becomes a node
    """

    def __init__(self, node: Node[T] | HasNode[T] | Scalar, name="") -> None:
        super().__init__(name)
        self.node = ensure_node(node)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Propagate the operand's axes unchanged."""
        return self.node.output_axes


# Arithmetic operations


class add[T](BinaryOp[T]):
    """Element-wise addition of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.add(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class subtract[T](BinaryOp[T]):
    """Element-wise subtraction of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.subtract(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class multiply[T](BinaryOp[T]):
    """Element-wise multiplication of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.multiply(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class divide[T](BinaryOp[T]):
    """Element-wise division of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.divide(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class power[T](BinaryOp[T]):
    """Element-wise power operation (first tensor raised to power of second)."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.power(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


pow = power
"""Name alias for power, for compatibility with NumPy naming."""


class negate[T](UnaryOp[T]):
    """Element-wise negation of a tensor (unary minus)."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.negate(node=n{self.node.id}, name='{self.name}')"


# Comparison operations


class equal[T](BinaryOp[T]):
    """Element-wise equality comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.equal(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class not_equal[T](BinaryOp[T]):
    """Element-wise inequality comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.not_equal(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class less[T](BinaryOp[T]):
    """Element-wise less-than comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.less(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class less_equal[T](BinaryOp[T]):
    """Element-wise less-than-or-equal comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.less_equal(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class greater[T](BinaryOp[T]):
    """Element-wise greater-than comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.greater(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class greater_equal[T](BinaryOp[T]):
    """Element-wise greater-than-or-equal comparison of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.greater_equal(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


# Logical operations


class logical_and[T](BinaryOp[T]):
    """Element-wise logical AND of two boolean tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.logical_and(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class logical_or[T](BinaryOp[T]):
    """Element-wise logical OR of two boolean tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.logical_or(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class logical_xor[T](BinaryOp[T]):
    """Element-wise logical XOR of two boolean tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.logical_xor(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class logical_not[T](UnaryOp[T]):
    """Element-wise logical NOT of a boolean tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.logical_not(node=n{self.node.id}, name='{self.name}')"


# Math operations


class exp[T](UnaryOp[T]):
    """Element-wise exponential of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.exp(node=n{self.node.id}, name='{self.name}')"


class log[T](UnaryOp[T]):
    """Element-wise natural logarithm of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.log(node=n{self.node.id}, name='{self.name}')"


class maximum[T](BinaryOp[T]):
    """Element-wise maximum of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.maximum(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class minimum[T](BinaryOp[T]):
    """Element-wise minimum of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.minimum(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class modulo[T](BinaryOp[T]):
    """Element-wise modulo of two tensors."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.modulo(left=n{self.left.id}, right=n{self.right.id}, name='{self.name}')"


class sqrt[T](UnaryOp[T]):
    """Element-wise square root of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.sqrt(node=n{self.node.id}, name='{self.name}')"


class abs[T](UnaryOp[T]):  # noqa: A001 (intentionally shadows builtin to mirror NumPy naming)
    """Element-wise absolute value of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.abs(node=n{self.node.id}, name='{self.name}')"


class sign[T](UnaryOp[T]):
    """Element-wise sign of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.sign(node=n{self.node.id}, name='{self.name}')"


class floor[T](UnaryOp[T]):
    """Element-wise floor of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.floor(node=n{self.node.id}, name='{self.name}')"


class ceil[T](UnaryOp[T]):
    """Element-wise ceiling of a tensor."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.ceil(node=n{self.node.id}, name='{self.name}')"


class round[T](UnaryOp[T]):  # noqa: A001 (intentionally shadows builtin to mirror NumPy naming)
    """Element-wise rounding of a tensor to the nearest integer."""

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.round(node=n{self.node.id}, name='{self.name}')"


# Conditional operations


class where[C, T](Node[T]):
    """Selects elements from tensors based on a condition.

    Args:
        condition: Boolean tensor
        then: Values to use where condition is True (a node, an index or a scalar)
        otherwise: Values to use where condition is False (a node, an index or a scalar)
    """

    def __init__(
        self,
        condition: Node[C] | HasNode[C],
        then: Node[T] | HasNode[T] | Scalar,
        otherwise: Node[T] | HasNode[T] | Scalar,
        name="",
    ) -> None:
        super().__init__(name)
        self.condition = ensure_node(condition)
        self.then = ensure_node(then)
        self.otherwise = ensure_node(otherwise)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the union of condition, then, and otherwise axes."""
        return union_axes(self.condition.output_axes, self.then.output_axes, self.otherwise.output_axes)

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.where(condition=n{self.condition.id}, then=n{self.then.id}, otherwise=n{self.otherwise.id}, name='{self.name}')"  # noqa: E501


class MultiClauseOp[C, T](Node[T]):
    """Abstract base class for multi-clause conditional nodes.

    Holds the shared structure — a sequence of ``(condition, value)`` clause
    pairs and a default value.

    Args:
        clauses: Ordered sequence of ``(condition, value)`` pairs evaluated
            left-to-right; the first matching condition selects the value.
        default_value: Value returned when no condition matches.
        name: Optional node name for debugging.
    """

    def __init__(self, clauses: Sequence[tuple[Node[C], Node[T]]], default_value: Node[T], name: str = "") -> None:
        super().__init__(name)
        self.clauses = clauses
        self.default_value = default_value

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the union of all clause condition, clause value, and default axes."""
        clause_seqs = [ax for cond, val in self.clauses for ax in (cond.output_axes, val.output_axes)]
        return union_axes(*clause_seqs, self.default_value.output_axes)


class multi_clause_where[C, T](MultiClauseOp[C, T]):
    """Selects elements from tensors based on multiple conditions.

    Backed by ``np.select``; both branches always evaluated (eager).
    Concrete subclass of :class:`MultiClauseOp`.

    Args:
        clauses: List of ``(condition, value)`` pairs to evaluate.
        default_value: Value to use when no condition matches.
        name: Optional node name for debugging.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        clauses = ", ".join(f"(n{condition.id}, n{then.id})" for condition, then in self.clauses)
        return f"n{self.id} = graph.multi_clause_where(clauses=[{clauses}], default_value=n{self.default_value.id}, name='{self.name}')"  # noqa: E501


class variant_selector(Node):
    """Structural node describing a runtime conditional split over named branches.

    Carries the full split topology — selector, branch output nodes, and merge
    nodes — so that all components of the split are reachable from output nodes
    via normal :func:`~linearize.forest` traversal without side-channel
    attribute reads.

    Listed as a dependency of each companion
    :class:`exclusive_multi_clause_where` node.  ``linearize._get_dependencies``
    returns ``[selector_node] + all branch output nodes``, placing this node
    after shared pre-nodes and branch nodes but before the merge nodes in
    topological order.

    Produces no value at execution time — the executor stores a sentinel
    ``np.array([])`` so the node is marked as evaluated and skipped on any
    subsequent encounter.

    Args:
        selector_node: Node that produces a branch-key string per scenario.
        branch_map: Maps each branch key to the list of that branch's output
            nodes (one per merge field), in field declaration order.
        merge_nodes: The companion :class:`exclusive_multi_clause_where` nodes
            (one per merge field).  May be populated after construction once all
            companion nodes are built.
        name: Optional node name for debugging.
    """

    def __init__(
        self,
        selector_node: Node,
        branch_map: dict[str, list[Node]],
        merge_nodes: list[Node],
        name: str = "",
    ) -> None:
        super().__init__(name)
        self.selector_node = selector_node
        self.branch_map = branch_map
        self.merge_nodes = merge_nodes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        branch_repr = (
            "{"
            + ", ".join(
                f'"{k}": [' + ", ".join(f"n{n.id}" for n in nodes) + "]" for k, nodes in self.branch_map.items()
            )
            + "}"
        )
        merge_repr = "[" + ", ".join(f"n{n.id}" for n in self.merge_nodes) + "]"
        return (
            f"n{self.id} = graph.variant_selector("
            f"selector_node=n{self.selector_node.id}, "
            f"branch_map={branch_repr}, "
            f"merge_nodes={merge_repr}, "
            f"name='{self.name}')"
        )


class exclusive_multi_clause_where[C, T](MultiClauseOp[C, T]):
    """Like :class:`multi_clause_where` but declares branches as mutually exclusive.

    Receives a :class:`variant_selector` companion at construction time and
    lists it as an additional graph dependency so that the companion is
    reachable from output nodes via normal :func:`~linearize.forest` traversal.

    The executor evaluates this node identically to :class:`multi_clause_where`
    (``np.select`` over all branches, eager) — mutual exclusivity is a
    semantic guarantee provided by the caller, not enforced by the executor.

    **Changelog**: user code that performs
    ``isinstance(node, graph.multi_clause_where)`` to detect *any*
    multi-clause node will silently miss ``exclusive_multi_clause_where``
    nodes.  Update such checks to ``isinstance(node, graph.MultiClauseOp)``.

    Args:
        clauses: Ordered list of ``(condition, value)`` pairs.  Conditions
            should be mutually exclusive; the first matching one is selected.
        default_value: Sentinel value used when no condition matches.
        companion: The :class:`variant_selector` node for this split.
        name: Optional node name for debugging.
    """

    def __init__(
        self,
        clauses: Sequence[tuple[Node[C], Node[T]]],
        default_value: Node[T],
        companion: variant_selector,
        name: str = "",
    ) -> None:
        super().__init__(clauses, default_value, name)
        self.companion = companion

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        clauses = ", ".join(f"(n{condition.id}, n{then.id})" for condition, then in self.clauses)
        return (  # noqa: E501
            f"n{self.id} = graph.exclusive_multi_clause_where("
            f"clauses=[{clauses}], "
            f"default_value=n{self.default_value.id}, "
            f"companion=n{self.companion.id}, "
            f"name='{self.name}')"
        )


type Expr[T] = Node[T] | HasNode[T] | Scalar
"""Type alias for piecewise expression operands."""

type Cond[T] = Node[T] | HasNode[T] | Scalar
"""Type alias for piecewise condition operands."""


def piecewise[T](*clauses: tuple[Expr[T], Cond[T]]) -> Node[T]:
    """Build a piecewise function from ``(expression, condition)`` clauses.

    Converts clauses in sympy.Piecewise convention — ``(expression, condition)``
    pairs — into a ``multi_clause_where`` node.  Clauses that follow the first
    unconditional (``True``) clause are discarded.  If the last remaining clause
    has a ``True`` condition it becomes the default value; otherwise the default
    is ``NaN``.

    Args:
        *clauses: ``(expression, condition)`` pairs.  At least one is required.

    Returns
    -------
        A computation node representing the piecewise function.

    Raises
    ------
        ValueError: If no clauses are provided.
    """
    return _piecewise_to_node(_filter_piecewise_clauses(clauses))


def _filter_piecewise_clauses[T](
    clauses: tuple[tuple[Expr[T], Cond[T]], ...],
) -> list[tuple[Expr[T], Cond[T]]]:
    """Discard clauses that follow the first unconditional (``True``) clause."""
    filtered: list[tuple[Expr[T], Cond[T]]] = []
    for expr, cond in clauses:
        filtered.append((expr, cond))
        if cond is True:
            break
    return filtered


def _piecewise_to_node[T](
    clauses: list[tuple[Expr[T], Cond[T]]],
) -> Node[T]:
    if len(clauses) < 1:
        raise ValueError("piecewise: at least one clause is required")

    # Extract the default value from the last True-condition clause, or use NaN.
    default: Expr[T] = float("NaN")
    last_expr, last_cond = clauses[-1]
    if last_cond is True:
        default = last_expr
        clauses = clauses[:-1]
    default_node = ensure_node(default)

    # If filtering consumed all clauses, just return the default.
    if not clauses:
        return default_node

    # Build the (condition, expression) pairs expected by multi_clause_where.
    node_clauses: list[tuple[Node[T], Node[T]]] = [
        (ensure_node(cond), ensure_node(expr))  # type: ignore[arg-type]
        for expr, cond in clauses
    ]

    return multi_clause_where(node_clauses, default_node)  # type: ignore[arg-type]


def _refines(carried: Axis, axis: Axis) -> bool:
    """Whether *axis* adds a type declaration to the same-name *carried* axis (raises on conflict)."""
    return not _same_type_declaration(getattr(refine_axis(carried, axis), "type", None), getattr(carried, "type", None))


def _require_ordered_axis(node: Node, axis: Axis, operation: str) -> None:
    """Raise if *axis*, merged with the same-name axis *node* carries, is a set (unordered) axis.

    ``shift``, ``roll``, ``diff`` and ``cumulative`` follow the order of the
    positions along the axis, which a ``SetType`` axis does not define. An
    untyped axis is ordered.
    """
    carried = tuple(ax for ax in node.output_axes if ax == axis)
    merged_type = getattr(union_axes(carried, (axis,))[0], "type", None)
    if isinstance(merged_type, SetType):
        operand_type = getattr(carried[0], "type", None) if carried else None
        where = "the operand carries it typed" if isinstance(operand_type, SetType) else "it is typed"
        raise ValueError(
            f"{operation} requires an ordered axis, but {where} {merged_type!r}, a set whose members have no "
            f"order (axis {axis.name!r}). Declare the axis with SequenceType, TimeType or SpaceType, or leave it "
            f"untyped."
        )


def _check_axis_arguments(node: Node, axes: tuple[Axis, ...]) -> None:
    """Raise if an operator's *axes* conflict in type with same-name axes *node* carries.

    The operator and its operand name one axis; :func:`~...axes.union_axes`
    merges the two declarations and raises when they conflict.
    """
    union_axes(node.output_axes, axes)


class ProjectionOp[T](Node[T]):
    """Base class for semantic-axis reduction operations.

    Used for all ``project_using_*`` nodes — operations that reduce a
    tensor along a named domain axis (e.g. ``Axis("time", DOMAIN)``).

    Args:
        node: Input tensor.
        axis: The semantic :class:`~civic_digital_twins.dt_model.axes.Axis`
            along which to reduce (e.g. ``Axis("time", DOMAIN)``).
        name: Optional node name for debugging.
    """

    def __init__(self, node: Node[T], axis: Axis, name: str = "") -> None:
        super().__init__(name)
        _check_axis_arguments(node, (axis,))
        self.node = node
        self.axis = axis

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axis being reduced."""
        return (self.axis,)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return input axes minus the axis being reduced."""
        return tuple(ax for ax in self.node.output_axes if ax != self.axis)


class project_using_sum[T](ProjectionOp[T]):
    """Computes sum of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.sum(..., keepdims=True)``), so that the result broadcasts correctly
    against both plain timeseries ``(T,)`` and ensemble-batched timeseries
    ``(size, T)``.

    Args:
        node: Input tensor.
        axis: Semantic :class:`~civic_digital_twins.dt_model.axes.Axis`
            along which to sum (e.g. ``Axis("time", DOMAIN)``).
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_sum(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_mean[T](ProjectionOp[T]):
    """Computes mean of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.mean(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to average.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_mean(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_min[T](ProjectionOp[T]):
    """Computes minimum of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.min(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to find the minimum.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_min(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_max[T](ProjectionOp[T]):
    """Computes maximum of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.max(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to find the maximum.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_max(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_std[T](ProjectionOp[T]):
    """Computes standard deviation of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.std(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the standard deviation.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_std(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_var[T](ProjectionOp[T]):
    """Computes variance of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.var(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the variance.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_var(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_median[T](ProjectionOp[T]):
    """Computes median of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.median(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the median.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_median(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_prod[T](ProjectionOp[T]):
    """Computes product of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.prod(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the product.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_prod(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_any[T](ProjectionOp[T]):
    """Computes logical OR of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.any(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the logical OR.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_any(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_all[T](ProjectionOp[T]):
    """Computes logical AND of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.all(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the logical AND.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.project_using_all(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class project_using_count_nonzero[T](ProjectionOp[T]):
    """Counts non-zero elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.count_nonzero(..., keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to count non-zero elements.
    """

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.project_using_count_nonzero("
            f"node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"
        )


class project_using_quantile[T](ProjectionOp[T]):
    """Computes quantile/percentile of tensor elements along a domain axis, preserving dimensions.

    The reduced axis is always kept as size 1 (equivalent to
    ``np.quantile(..., q, keepdims=True)``).

    Args:
        node: Input tensor.
        axis: Semantic axis along which to compute the quantile.
        q: Quantile level in the range [0, 1]. For example, 0.5 for the median,
           0.95 for the 95th percentile.
    """

    def __init__(self, node: Node[T], axis: Axis, q: float, name: str = "") -> None:
        super().__init__(node, axis, name)
        self.q = q

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.project_using_quantile("
            f"node=n{self.node.id}, q={self.q}, axis={self.axis!r}, name='{self.name}')"
        )


class AxisOp[T](Node[T]):
    """Base class for shape-preserving per-axis operations (shift, roll, cumulative, ...).

    Unlike :class:`ProjectionOp`, the named axis is *not* removed from
    ``output_axes`` — these operations rearrange or accumulate values along
    an axis without reducing it away.

    Args:
        node: Input tensor.
        axis: The semantic :class:`~civic_digital_twins.dt_model.axes.Axis`
            along which to operate (e.g. ``Axis("time", DOMAIN)``).
        name: Optional node name for debugging.
    """

    _requires_order: str | None = None
    """Name of the operation, for operations that follow the order of the positions along the axis."""

    def __init__(self, node: Node[T], axis: Axis, name: str = "") -> None:
        super().__init__(name)
        _check_axis_arguments(node, (axis,))
        if self._requires_order is not None:
            _require_ordered_axis(node, axis, self._requires_order)
        self.node = node
        self.axis = axis

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axis operated along."""
        return (self.axis,)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Propagate the operand's axes unchanged."""
        return self.node.output_axes


class shift[T](AxisOp[T]):
    """Shifts tensor elements along a domain axis, filling exposed positions.

    Positive *periods* shifts values towards higher indices (each value
    moves *forward*); negative *periods* shifts towards lower indices.
    Positions exposed at the boundary are set to *fill_value* — this is the
    fill (non-circular) counterpart to :class:`roll`.

    Args:
        node: Input tensor.
        axis: Semantic axis along which to shift.
        periods: Number of positions to shift by (may be negative).
        fill_value: Value used for positions exposed at the boundary.

    Raises
    ------
        ValueError: If the axis is typed ``SetType``, whose members have no order.
    """

    _requires_order = "shift"

    def __init__(self, node: Node[T], axis: Axis, periods: int = 1, fill_value: float = 0.0, name: str = "") -> None:
        super().__init__(node, axis, name)
        self.periods = periods
        self.fill_value = fill_value

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.shift(node=n{self.node.id}, axis={self.axis!r}, "
            f"periods={self.periods}, fill_value={self.fill_value!r}, name='{self.name}')"
        )


class roll[T](AxisOp[T]):
    """Circularly shifts tensor elements along a domain axis.

    Values shifted past the boundary wrap around to the other end — this is
    the circular counterpart to :class:`shift`. For example, this is the
    convention used by a periodic recurrence such as a circular
    ``np.roll``-based solver.

    Args:
        node: Input tensor.
        axis: Semantic axis along which to roll.
        periods: Number of positions to roll by (may be negative).

    Raises
    ------
        ValueError: If the axis is typed ``SetType``, whose members have no order.
    """

    _requires_order = "roll"

    def __init__(self, node: Node[T], axis: Axis, periods: int = 1, name: str = "") -> None:
        super().__init__(node, axis, name)
        self.periods = periods

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.roll(node=n{self.node.id}, axis={self.axis!r}, "
            f"periods={self.periods}, name='{self.name}')"
        )


class cumulative[T](AxisOp[T]):
    """Computes the cumulative (running) sum of tensor elements along a domain axis.

    Args:
        node: Input tensor.
        axis: Semantic axis along which to accumulate.

    Raises
    ------
        ValueError: If the axis is typed ``SetType``, whose members have no order.
    """

    _requires_order = "cumulative"

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.cumulative(node=n{self.node.id}, axis={self.axis!r}, name='{self.name}')"


class gradient[T](AxisOp[T]):
    """Computes the first partial derivative along a domain axis (central differences).

    *spacing* and *boundary* are plain values carried on the node; this
    class never inspects the axis's own metadata (e.g. a ``SpaceType``) to
    derive them.

    Args:
        node: Input tensor.
        axis: Semantic axis along which to differentiate.
        spacing: Grid spacing between samples along *axis*.
        boundary: Boundary-condition policy at the two ends of *axis*.
            Defaults to ``Reflect`` (``Neumann(0.0)``, zero-flux).
    """

    def __init__(
        self,
        node: Node[T],
        axis: Axis,
        spacing: float = 1.0,
        boundary: BoundaryCondition = Reflect,
        name: str = "",
    ) -> None:
        super().__init__(node, axis, name)
        self.spacing = spacing
        self.boundary = boundary

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.gradient(node=n{self.node.id}, axis={self.axis!r}, "
            f"spacing={self.spacing!r}, boundary={self.boundary!r}, name='{self.name}')"
        )


class laplacian[T](Node[T]):
    """Computes the sum of second partial derivatives over one or more domain axes.

    Unlike :class:`AxisOp`, this operates over *several* named axes at once
    (the isotropic Laplacian a diffusion operator needs), so it does not
    subclass it — but like ``AxisOp`` it is shape-preserving: no axis is
    removed from ``output_axes``. *spacings* and *boundaries* are plain
    values carried on the node, positionally matched to *axes*; this class
    never inspects the axes' own metadata to derive them.

    Args:
        node: Input tensor.
        axes: Semantic axes to sum the second derivative over.
        spacings: Grid spacing for each axis in *axes*, same length and order.
        boundaries: Boundary-condition policy for each axis in *axes*, same
            length and order.
    """

    def __init__(
        self,
        node: Node[T],
        axes: tuple[Axis, ...],
        spacings: tuple[float, ...],
        boundaries: tuple[BoundaryCondition, ...],
        name: str = "",
    ) -> None:
        super().__init__(name)
        _check_axis_arguments(node, axes)
        self.node = node
        self.axes = axes
        self.spacings = spacings
        self.boundaries = boundaries

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axes the Laplacian is taken over."""
        return self.axes

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Propagate the operand's axes unchanged."""
        return self.node.output_axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.laplacian(node=n{self.node.id}, axes={self.axes!r}, "
            f"spacings={self.spacings!r}, boundaries={self.boundaries!r}, name='{self.name}')"
        )


class broadcast_to[T](Node[T]):
    """Declares that a node's output additionally spans some axes it doesn't itself carry.

    Widens ``output_axes`` to include *axes*, the value being constant
    along whichever of them *node* doesn't already carry — the same
    broadcast semantics a ``BinaryOp`` already implies when one operand
    carries an axis the other doesn't. This is a structural declaration,
    not a value transformation: the node represents the same values as
    *node*, just considered to additionally range over *axes*, each over
    its full length (the length the evaluation resolves for it), so an
    operator along one of them sees every position.

    What this buys, regardless of backend: it changes which axes this node
    is considered to carry for downstream purposes — ``axes=`` verification
    on a formula-backed :class:`Index`, default-axis resolution, and
    :class:`AxesInferenceWarning`.

    Args:
        node: Input tensor.
        axes: Additional axes this node's output should be considered to
            carry, alongside whatever *node* already declares.
        name: Optional node name for debugging.
    """

    def __init__(self, node: Node[T], axes: tuple[Axis, ...], name: str = "") -> None:
        super().__init__(name)
        self.node = node
        self.axes = axes

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the union of the operand's own axes and the declared additional axes."""
        return union_axes(self.node.output_axes, self.axes)

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.broadcast_to(node=n{self.node.id}, axes={self.axes!r}, name='{self.name}')"


class replace_axes[T](Node[T]):
    """Carries a node's value by other axes: each source axis is replaced by its target axis.

    The value is unchanged; only the axes it is carried by change. Data along
    a source axis becomes data along its target, which takes the source's
    place in ``output_axes``. For example, a value over a model's
    ``local_time`` can be passed to a library operator over the library's
    ``time``, and its result brought back by the reverse replacement.

    All pairs apply at once, so ``{a: b, b: a}`` swaps two axes. Each pair
    must be two DOMAIN axes with compatible types; the axis on the result is
    the target refined with what the source declares
    (:func:`~...axes.replaced_axis`). A source and its target have the same
    length in an evaluation.

    Args:
        node: Input tensor.
        mapping: Source axis to target axis, as a mapping or as pairs.
        name: Optional node name for debugging.

    Raises
    ------
    ValueError
        If *mapping* is empty, maps an axis to itself, or repeats a target;
        if *node* does not carry a source, or already carries a target that
        is not also a source; if a source conflicts in type with the axis of
        that name *node* carries; or if a pair is not two compatible DOMAIN axes.
    """

    def __init__(
        self, node: Node[T], mapping: Mapping[Axis, Axis] | Iterable[tuple[Axis, Axis]], name: str = ""
    ) -> None:
        super().__init__(name)
        pairs: tuple[tuple[Axis, Axis], ...] = (
            tuple(cast(Mapping[Axis, Axis], mapping).items())
            if isinstance(mapping, Mapping)
            else tuple(cast(Iterable[tuple[Axis, Axis]], mapping))
        )
        if not pairs:
            raise ValueError("replace_axes: no axes to replace.")
        sources = [src for src, _ in pairs]
        targets = [tgt for _, tgt in pairs]
        for label, axes in (("source", sources), ("target", targets)):
            repeated = sorted({ax.name for ax in axes if axes.count(ax) > 1})
            if repeated:
                raise ValueError(f"replace_axes: {label} axes {repeated} appear more than once.")
        carried = node.output_axes
        for src, tgt in pairs:
            if src == tgt:
                raise ValueError(f"replace_axes: axis {src.name!r} is replaced by itself.")
            if src not in carried:
                raise ValueError(
                    f"replace_axes: the value does not carry axis {src.name!r} (it carries "
                    f"{[ax.name for ax in carried]}); to make it constant along {tgt.name!r}, use broadcast."
                )
            if tgt in carried and tgt not in sources:
                raise ValueError(
                    f"replace_axes: the value already carries axis {tgt.name!r}, so {src.name!r} cannot be "
                    f"replaced by it."
                )
        # A source argument and the carried source name one axis: their merged
        # declaration (which raises on a conflict) decides what the target gains.
        merged = union_axes(carried, tuple(sources))
        by_source = {src: replaced_axis(merged[merged.index(src)], tgt) for src, tgt in pairs}
        self.node = node
        self.mapping = pairs
        self._output_axes = tuple(by_source.get(ax, ax) for ax in carried)

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the source and target axes of every pair."""
        return tuple(ax for pair in self.mapping for ax in pair)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the operand's axes, each source replaced by its target."""
        return self._output_axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        mapping = "{" + ", ".join(f"{src!r}: {tgt!r}" for src, tgt in self.mapping) + "}"
        return f"n{self.id} = graph.replace_axes(node=n{self.node.id}, mapping={mapping}, name='{self.name}')"


def take_positions(
    codes: ArrayLike, name: str, labels: Sequence[str] | None, length: int | None, *, operation: str = "take"
) -> np.ndarray:
    """Return the positions along axis *name* that *codes* name, as an integer array of the same shape.

    On an axis that declares *labels* (e.g. ``SetType(labels=...)``), the codes
    are labels; on any other axis (*labels* ``None``), integer positions
    from 0. *length* is the axis's length, when known, to check positions
    against. *operation* names the operator in error messages.

    Raises
    ------
    ValueError
        If the codes are not labels on a labelled axis, or not integers on
        another; if a label is not one of the axis's; or if a position is
        negative or not below *length*.
    """
    arr = np.asarray(codes)
    if labels is not None:
        if arr.size and not all(isinstance(code, str) for code in arr.flat):
            raise ValueError(
                f"{operation}: axis {name!r} declares labels {list(labels)}, so its codes are labels; "
                f"got {arr.dtype} codes."
            )
        unknown = sorted({str(code) for code in arr.flat} - set(labels))
        if unknown:
            raise ValueError(f"{operation}: codes {unknown} are not labels of axis {name!r} (labels: {list(labels)}).")
        index = {label: i for i, label in enumerate(labels)}
        return np.vectorize(index.__getitem__, otypes=[np.intp])(arr) if arr.size else arr.astype(np.intp)
    if arr.size and arr.dtype.kind not in "iu":
        raise ValueError(
            f"{operation}: axis {name!r} declares no labels, so its codes are integer positions; got {arr.dtype} codes."
        )
    outside = sorted({int(code) for code in arr.flat if code < 0 or (length is not None and code >= length)})
    if outside:
        bound = "0 or more" if length is None else "it has no members" if length == 0 else f"0 to {length - 1}"
        raise ValueError(f"{operation}: positions {outside} are outside axis {name!r} ({bound}).")
    return arr.astype(np.intp)


def check_constant_codes(codes: ArrayLike, axis: Axis, *, operation: str) -> None:
    """Check constant *codes* against *axis* when an operator is built, as far as the evaluation cannot change.

    The evaluation merges every declaration of *axis*, so it may add labels
    or a length the declaration passed here lacks. With labels declared, the
    codes are checked in full (:func:`take_positions`). Without, codes that
    are all strings are left to the evaluation, which may declare them as
    labels; other codes must be integer positions within the declared
    length, if any.

    Raises
    ------
    ValueError
        As :func:`take_positions`.
    """
    labels = declared_labels(axis)
    arr = np.asarray(codes)
    if (
        labels is None
        and arr.size
        and (arr.dtype.kind == "U" or (arr.dtype.kind == "O" and all(isinstance(code, str) for code in arr.flat)))
    ):
        return
    take_positions(arr, axis.name, labels, declared_length(axis), operation=operation)


class take[T](Node[T]):
    """Looks up a node's value along an axis at the positions a second node names: a gather.

    The value of each entity is read from a table over a category axis at
    the entity's category. With *node* a table over ``SPECIES`` and *codes*
    the species of each tree, over ``TREE``, the result is over ``TREE``:
    each tree's value is the table's at its species. As ``numpy.take``, the
    result carries *node*'s axes with *axis* replaced by the axes of
    *codes*: a table over ``(SPECIES, TIME)`` gives a result over
    ``(TREE, TIME)``. Other dimensions broadcast as usual.

    On an axis that declares labels (e.g. ``SetType(labels=...)``), the codes are
    labels; on any other axis, integer positions from 0. The labels are
    those of the evaluation, which merges every declaration of the axis, so
    the table may carry the axis generic. Constant codes are checked when
    the node is created as far as the evaluation cannot change
    (:func:`check_constant_codes`), and in full when it is evaluated.

    Args:
        node: The table: a value carrying *axis*.
        codes: The positions along *axis* to read, as labels or integers;
            a value not carrying *axis*.
        axis: The DOMAIN axis to look up along.
        name: Optional node name for debugging.

    Raises
    ------
    ValueError
        If *axis* is not a DOMAIN axis, conflicts in type with the axis of
        that name *node* carries, or is not carried by *node*; if *codes*
        carries *axis*; if the axes of *codes* conflict in type with those of
        *node*; or if constant codes are invalid (:func:`check_constant_codes`).
    """

    def __init__(self, node: Node[T] | HasNode[T], codes: Node | HasNode | Scalar, axis: Axis, name: str = "") -> None:
        super().__init__(name)
        node = ensure_node(node)
        codes = ensure_node(codes)
        if axis.role != DOMAIN:
            raise ValueError(f"take: only DOMAIN axes can be looked up along; {axis!r} is a {axis.role} axis.")
        carried = node.output_axes
        if axis not in carried:
            raise ValueError(
                f"take: the table does not carry axis {axis.name!r} (it carries {[ax.name for ax in carried]})."
            )
        if axis in codes.output_axes:
            raise ValueError(f"take: the codes carry axis {axis.name!r}, which they are positions along.")
        merged = union_axes(carried, (axis,))
        position = merged.index(axis)
        self.node = node
        self.codes = codes
        self.axis = merged[position]
        self._output_axes = union_axes(merged[:position], codes.output_axes, merged[position + 1 :])
        if isinstance(codes, constant):
            check_constant_codes(codes.value, self.axis, operation="take")
        elif isinstance(codes, array_constant):
            check_constant_codes(codes.values, self.axis, operation="take")

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axis looked up along."""
        return (self.axis,)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the table's axes, the looked-up axis replaced by the axes of the codes."""
        return self._output_axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.take(node=n{self.node.id}, codes=n{self.codes.id}, axis={self.axis!r}, "
            f"name='{self.name}')"
        )


class group_sum[T](Node[T]):
    """Adds up a node's value into the members of an axis that a second node names: a segment sum.

    The mirror of :class:`take`: each entity's value is added into the
    member its code names. With *node* the flow on each edge, over
    ``(EDGE, MODE)``, and *codes* the node each edge ends at, over ``EDGE``,
    the result is the inflow of each node, over ``(NODE, MODE)``. A member
    that no code names gets 0.

    The groups are the members of *axis*, declared in advance, not
    discovered from the data: this is not a group-by. Array libraries call
    the operation ``segment_sum`` or ``scatter_add``.

    *over* lists the axes of *codes* to add up along: the entities. It may
    be omitted when *codes* carries a single DOMAIN axis. The result carries
    the axes of *node* and *codes*, with the axes in *over* replaced by
    *axis*; other dimensions broadcast as usual, and a value that does not
    carry an axis in *over* is added once per position along it.

    The length and the labels of *axis* are those of the evaluation, which
    merges every declaration of the axis: *axis* may be passed generic
    (``DomainAxis("node", type=SetType())``) while a value of the model
    declares its labels. On an axis that declares labels, the codes are
    labels; on any other axis, integer positions from 0. Constant codes are
    checked when the node is created as far as the evaluation cannot change
    (:func:`check_constant_codes`), and in full when it is evaluated.

    Args:
        node: The values to add up; a value not carrying *axis*. A scalar
            is added once per entity.
        codes: The member of *axis* each value is added into, as labels or
            integers; a value carrying the axes in *over* and not *axis*.
        axis: The DOMAIN axis whose members receive the sums. Its length
            comes from the evaluation; evaluating raises ``ValueError`` if
            neither this declaration nor any value of the evaluation gives
            one.
        over: The DOMAIN axes of *codes* to add up along.
        name: Optional node name for debugging.

    Raises
    ------
    ValueError
        If *axis* is not a DOMAIN axis, or is carried by *node* or *codes*;
        if *over* is omitted and *codes* does not carry exactly one DOMAIN
        axis; if an axis in *over* is not a DOMAIN axis carried by *codes*,
        or is listed twice; if the axes of *node*, *codes* and *over*
        conflict in type; or if constant codes are invalid
        (:func:`check_constant_codes`).
    """

    def __init__(
        self,
        node: Node[T] | HasNode[T] | Scalar,
        codes: Node | HasNode | Scalar,
        axis: Axis,
        over: Axis | Sequence[Axis] | None = None,
        name: str = "",
    ) -> None:
        super().__init__(name)
        node = ensure_node(node)
        codes = ensure_node(codes)
        if axis.role != DOMAIN:
            raise ValueError(f"group_sum: only DOMAIN axes can receive the sums; {axis!r} is a {axis.role} axis.")
        if axis in node.output_axes:
            raise ValueError(f"group_sum: the values carry axis {axis.name!r}, which they are added up into.")
        if axis in codes.output_axes:
            raise ValueError(f"group_sum: the codes carry axis {axis.name!r}, which they name members of.")
        coded = filter_by_role(codes.output_axes, DOMAIN)
        if over is None:
            if not coded:
                raise ValueError(
                    "group_sum: the codes carry no DOMAIN axis to add up along; "
                    "they must vary along the entities whose values they group."
                )
            if len(coded) != 1:
                raise ValueError(
                    f"group_sum: the codes carry DOMAIN axes {_axis_names(coded)}; "
                    f"name the axes to add up along with over=."
                )
            over = coded
        elif isinstance(over, Axis):
            over = (over,)
        over = tuple(over)
        if not all(isinstance(ax, Axis) for ax in over):
            raise TypeError(f"group_sum: over= takes an axis or a sequence of axes; got {over!r}.")
        if not over:
            raise ValueError("group_sum: over= lists no axis to add up along.")
        if len(set(over)) != len(over):
            raise ValueError(f"group_sum: over={_axis_names(over)} lists an axis more than once.")
        for ax in over:
            if ax.role != DOMAIN:
                raise ValueError(f"group_sum: only DOMAIN axes can be added up along; {ax!r} is a {ax.role} axis.")
            if ax not in codes.output_axes:
                raise ValueError(
                    f"group_sum: the codes do not carry axis {ax.name!r} (they carry {_axis_names(coded)})."
                )
        merged = union_axes(node.output_axes, codes.output_axes, over)
        position = min(merged.index(ax) for ax in over)
        self.node = node
        self.codes = codes
        self.axis = axis
        self.over = tuple(merged[merged.index(ax)] for ax in over)
        kept = [ax for ax in merged if ax not in over]
        kept.insert(sum(1 for ax in merged[:position] if ax not in over), axis)
        self._output_axes = tuple(kept)
        if isinstance(codes, array_constant):
            check_constant_codes(codes.values, axis, operation="group_sum")

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axis receiving the sums and the axes added up along."""
        return (self.axis, *self.over)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the axes of the values and codes, the axes added up along replaced by the receiving axis."""
        return self._output_axes

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return (
            f"n{self.id} = graph.group_sum(node=n{self.node.id}, codes=n{self.codes.id}, axis={self.axis!r}, "
            f"over={self.over!r}, name='{self.name}')"
        )


class positions[T](Node[T]):
    """The positions along an axis, 0 to n-1, as a value over the axis.

    A node with no operand: its value at each member of *axis* is the
    member's position, an integer. It turns label codes into positions
    (``graph.positions(NODE).take(codes, axis=NODE)``) for a function that
    addresses the members of an axis by position.

    The length of *axis* is that of the evaluation, which merges every
    declaration of the axis, so *axis* may be passed generic. The value does
    not vary across parameters or ensemble members.

    Args:
        axis: The DOMAIN axis.
        name: Optional node name for debugging.

    Raises
    ------
    ValueError
        If *axis* is not a DOMAIN axis. Evaluating raises ``ValueError`` if
        neither *axis* nor any value of the evaluation declares its length.
    """

    def __init__(self, axis: Axis, name: str = "") -> None:
        super().__init__(name)
        if axis.role != DOMAIN:
            raise ValueError(f"positions: only DOMAIN axes have positions; {axis!r} is a {axis.role} axis.")
        self.axis = axis

    @property
    def axis_arguments(self) -> tuple[Axis, ...]:
        """Return the axis whose positions this node gives."""
        return (self.axis,)

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the axis."""
        return (self.axis,)

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        return f"n{self.id} = graph.positions(axis={self.axis!r}, name='{self.name}')"


# User-defined functions


def _axis_names(axes: Sequence[Axis]) -> str:
    """Format *axes* by name, e.g. ``(zone, time)``, for error messages."""
    return "(" + ", ".join(ax.name for ax in axes) + ("," if len(axes) == 1 else "") + ")"


def _check_signature_axes(name: str, what: str, axes: tuple[Axis, ...]) -> None:
    """Check that a declared signature entry lists DOMAIN axes, each at most once."""
    not_domain = [ax for ax in axes if ax.role != DOMAIN]
    if not_domain:
        raise ValueError(f"function_call {name!r}: {what} lists {not_domain[0]!r}; a signature lists DOMAIN axes only")
    if len(set(axes)) != len(axes):
        raise ValueError(f"function_call {name!r}: {what}={_axis_names(axes)} lists an axis more than once")


@runtime_checkable
class HasAxisSignature(Protocol):
    """Protocol for objects declaring an axis signature for a user-defined function.

    Matches :class:`~..numpybackend.executor.Functor` structurally, without
    importing it — the frontend must not depend on a specific backend. Any
    object exposing these two attributes (e.g. one returned by
    ``NumpyBackend.adapt(fn, output_axes=..., input_axes=...)``) can be passed
    as ``functor=`` to :class:`function_call`.
    """

    output_axes: tuple[Axis, ...] | None
    input_axes: tuple[tuple[Axis, ...], ...] | None


class FunctionSignature(NamedTuple):
    """The DOMAIN axes of a user-defined function's arguments and result, in the function's order.

    ``inputs`` holds one tuple per argument (positional arguments first, then
    keyword arguments in call order); ``output`` is the result's axes.
    """

    inputs: tuple[tuple[Axis, ...], ...]
    output: tuple[Axis, ...]


class function_call[T](Node[T]):
    """
    Represent calling a user-defined function.

    The function takes in input N nodes and returns a single node.

    When evaluating the DAG, the programmer is responsible for
    providing the corresponding function binding.

    A function may declare an axis signature (``input_axes``, one tuple per
    argument, and ``output_axes``): which DOMAIN axes each argument carries
    and the result carries, in the order the function addresses them.
    Passing the bound ``functor=`` (the same object later supplied at
    evaluation time) checks the signature against the actual arguments
    right here, and makes the declared ``output_axes`` this node's axes. See
    :meth:`signature_of` for the checks and for how a partial declaration
    is completed.

    Without a signature, ``output_axes`` is the conservative union of all
    input axes, which can over-estimate — a function that reduces its input
    still reports the reduced axis.
    """

    def __init__(
        self,
        name: str,
        *args: Node[T] | HasNode[T],
        functor: HasAxisSignature | None = None,
        **kwargs: Node[T] | HasNode[T],
    ) -> None:
        super().__init__(name)
        self.args = tuple(ensure_node(a) for a in args)
        self.kwargs = {k: ensure_node(v) for k, v in kwargs.items()}
        self.signature: FunctionSignature | None = (
            self.signature_of(functor.input_axes, functor.output_axes) if functor is not None else None
        )

    @property
    def arguments(self) -> tuple[Node, ...]:
        """Return the arguments in signature order: positional ones, then keyword ones."""
        return (*self.args, *self.kwargs.values())

    def signature_of(
        self,
        input_axes: tuple[tuple[Axis, ...], ...] | None,
        output_axes: tuple[Axis, ...] | None,
    ) -> FunctionSignature | None:
        """Return the complete signature a functor declaring *input_axes* and *output_axes* has for this call.

        Returns ``None`` when neither is declared. Each declared axis must be
        a DOMAIN axis, listed at most once per tuple. Each argument must carry
        exactly the axes its ``input_axes`` entry lists, in any order (the
        order is the function's); same-name axes must have compatible types.

        A partial declaration is completed only where there is one way to do it:

        * ``input_axes`` alone: every entry must list the same axes in the
          same order, and the result carries them in that order.
        * ``output_axes`` alone: no argument may carry more than one axis,
          and each argument is taken over the axes it carries.

        Raises
        ------
        ValueError
            If the declaration does not match the arguments, or a partial
            declaration cannot be completed.
        """
        if input_axes is None and output_axes is None:
            return None
        actual = self.arguments
        if input_axes is None:
            multi = [i for i, arg in enumerate(actual) if len(arg.output_axes) > 1]
            if multi:
                raise ValueError(
                    f"function_call {self.name!r}: the functor declares output_axes but not input_axes, "
                    f"and argument {multi[0]} carries {_axis_names(actual[multi[0]].output_axes)}: "
                    f"declare input_axes to state the order the function expects."
                )
            input_axes = tuple(arg.output_axes for arg in actual)
        if output_axes is None:
            if not input_axes or any(entry != input_axes[0] for entry in input_axes):
                raise ValueError(
                    f"function_call {self.name!r}: the functor declares input_axes but not output_axes, "
                    f"and the arguments are not all declared over the same axes in the same order: "
                    f"declare output_axes."
                )
            output_axes = input_axes[0]
        for what, axes in (
            *((f"input_axes[{i}]", entry) for i, entry in enumerate(input_axes)),
            ("output_axes", output_axes),
        ):
            _check_signature_axes(self.name, what, axes)
        if len(input_axes) != len(actual):
            raise ValueError(
                f"function_call {self.name!r}: the functor declares input_axes for "
                f"{len(input_axes)} argument(s) but {len(actual)} were provided"
            )
        for position, (arg, expected) in enumerate(zip(actual, input_axes, strict=True)):
            if set(arg.output_axes) != set(expected):
                raise ValueError(
                    f"function_call {self.name!r}: argument {position} carries "
                    f"{_axis_names(arg.output_axes)}, but the functor declares "
                    f"input_axes[{position}]={_axis_names(expected)}"
                )
            union_axes(arg.output_axes, expected)
        return FunctionSignature(tuple(input_axes), tuple(output_axes))

    @_cached_output_axes
    def output_axes(self) -> tuple[Axis, ...]:
        """Return the signature's output axes, else the conservative union of input axes."""
        if self.signature is not None:
            return self.signature.output
        return union_axes(*(a.output_axes for a in self.arguments))

    @property
    def has_declared_output_axes(self) -> bool:
        """Whether a functor declaring an axis signature was supplied at construction."""
        return self.signature is not None

    def __repr__(self) -> str:
        """Return a round-trippable SSA representation of the node."""
        arg_reprs = [f"n{arg.id}" for arg in self.args]
        kwarg_reprs = [f"{k}=n{v.id}" for k, v in self.kwargs.items()]
        all_args = ", ".join([repr(self.name)] + arg_reprs + kwarg_reprs)
        return f"n{self.id} = graph.function_call({all_args})"


# Debug operations


def tracepoint[T](node: Node[T]) -> Node[T]:
    """
    Mark the node as a tracepoint and returns it.

    The tracepoint will take effect while evaluating the node. We will
    print information before evaluating the node, evaluate it, then
    print the result.

    This function acts like the unit in the category with semantic side
    effects depending on the debug operation that is requested.
    """
    node.flags |= NODE_FLAG_TRACE
    return node


def breakpoint[T](node: Node[T]) -> Node[T]:
    """
    Mark the node as a breakpoint and returns it.

    The breakpoint will cause the interpreter to stop before
    evaluating the node.

    This function acts like the unit in the category with semantic side
    effects depending on the debug operation that is requested.
    """
    node.flags |= NODE_FLAG_TRACE | NODE_FLAG_BREAK
    return node
