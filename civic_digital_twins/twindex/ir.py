"""Intermediate representation produced by :mod:`.transformer`, consumed by :mod:`.codegen`."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

# --- Field/block declarations ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class Field:
    """One ``inputs``/``outputs``/``expose`` field: ``name: Type``, ``name: Index[size]`` or ``name: Type<a, b>``."""

    name: str
    type: str  # "Index" | "Timeseries" | "Distribution" | "Categorical" | "Const" | "ConstTimeseries"
    size: int | None = None  # set only for the "Index[N]" fixed-size sugar
    axes: tuple[str, ...] | None = None  # the axis/shape names inside "<...>", as written


@dataclasses.dataclass(frozen=True)
class ConfigField:
    """One ``config`` field: ``name: scalar_type = default``."""

    name: str
    type: str  # "str" | "float" | "int" | "bool"
    default: str | float | int | bool


# --- Expressions -------------------------------------------------------------


class Expr:
    """Base marker for expression IR nodes.

    Number/string/bool literals have no dedicated node type: the transformer
    returns plain Python ``int``/``float``/``str``/``bool`` values directly,
    and :mod:`.codegen` compiles those straight to ``ast.Constant``.
    """


@dataclasses.dataclass(frozen=True)
class NameRef(Expr):
    """A bare identifier, resolved against inputs/locals/loop vars by :mod:`.codegen`."""

    name: str


@dataclasses.dataclass(frozen=True)
class Attr(Expr):
    """``inputs.name`` / ``config.name`` / ``outputs.name`` / ``expose.name``.

    Every declared field is always read through its namespace; a bare
    :class:`NameRef` is always a scratch local with no contractual meaning
    — see :class:`Assign`.
    """

    namespace: str  # "inputs" | "config" | "outputs" | "expose"
    name: str


@dataclasses.dataclass(frozen=True)
class IndexExpr(Expr):
    """``name[e]`` / ``inputs.name[e]`` / ... — a subscript into a fixed-size ``Index[N]`` field."""

    namespace: str | None  # None for a scratch local; "inputs" | "outputs" | "expose" otherwise
    name: str
    key: str | int  # str for a loop variable, int for a literal index


@dataclasses.dataclass(frozen=True)
class UnaryOp(Expr):
    """``-a`` or ``not a``."""

    op: str  # "-" | "not"
    operand: Expr


@dataclasses.dataclass(frozen=True)
class BinOp(Expr):
    """``a <op> b`` for ``+ - * /``."""

    op: str  # "+" | "-" | "*" | "/"
    left: Expr
    right: Expr


@dataclasses.dataclass(frozen=True)
class BoolOp(Expr):
    """``a and b and ...`` or ``a or b or ...``."""

    op: str  # "and" | "or"
    values: tuple[Expr, ...]


@dataclasses.dataclass(frozen=True)
class Compare(Expr):
    """``a <op> b`` for ``== != <= >= < >``."""

    op: str  # "==" | "!=" | "<=" | ">=" | "<" | ">"
    left: Expr
    right: Expr


@dataclasses.dataclass(frozen=True)
class FuncCall(Expr):
    """A named built-in one-argument function, e.g. ``exp(x)`` -> ``graph.exp(x)``."""

    func: str
    arg: Expr


@dataclasses.dataclass(frozen=True)
class BinaryFuncCall(Expr):
    """A named built-in two-argument function, e.g. ``maximum(a, b)`` -> ``graph.maximum(a, b)``."""

    func: str
    left: Expr
    right: Expr


@dataclasses.dataclass(frozen=True)
class SumFor(Expr):
    """``sum(expr for e in start..stop)`` — compile-time unrolled into a ``+`` chain."""

    body: Expr
    var: str
    start: int
    stop: int


@dataclasses.dataclass(frozen=True)
class PiecewiseExpr(Expr):
    """``piecewise(clause, ..., default)``, an evaluation-time branch."""

    clauses: tuple[tuple[Expr, Expr], ...]  # (value, condition) pairs
    default: Expr


@dataclasses.dataclass(frozen=True)
class CallExpr(Expr):
    """``call name(args)`` — the function-call escape hatch."""

    name: str
    args: tuple[Expr, ...]


@dataclasses.dataclass(frozen=True)
class SubmoduleCall(Expr):
    """``SubModel(inputs: {...}, config: {...}, fns: {...})`` — construct a submodule instance."""

    model_name: str
    inputs: tuple[tuple[str, Expr], ...] = ()
    config: tuple[tuple[str, Expr], ...] = ()
    fns: tuple[tuple[str, Expr], ...] = ()


@dataclasses.dataclass(frozen=True)
class SubmoduleAttr(Expr):
    """``sub.outputs.x`` / ``sub.expose.x`` — read a field off a submodule instance."""

    var: str
    namespace: str  # "outputs" | "expose"
    name: str


@dataclasses.dataclass(frozen=True)
class ListLit(Expr):
    """``[a, b, c, ...]`` — a literal constant table, subscripted via :class:`IndexExpr` on a scratch local."""

    items: tuple[Expr, ...]


@dataclasses.dataclass(frozen=True)
class MethodCall(Expr):
    """``expr.method(..., axis=axes.NAME)`` — a ``GenericIndex`` reduction or per-axis operator."""

    value: Expr
    method: str
    args: tuple[Expr, ...] = ()
    axis: str | None = None  # the axes.NAME argument; None when omitted (a compile error)


@dataclasses.dataclass(frozen=True)
class Infinity(Expr):
    """The ``inf`` literal."""


# --- Statements ---------------------------------------------------------------


class Stmt:
    """Base marker for compute-statement IR nodes."""


@dataclasses.dataclass(frozen=True)
class Assign(Stmt):
    """``name = expr`` (scratch local) or ``outputs.name = expr`` / ``expose.name = expr`` (declared field)."""

    namespace: str | None  # None for a scratch local; "outputs" | "expose" otherwise
    name: str
    type: str | None  # explicit inline type, if given ("Index" | "Timeseries" | "Distribution" | ...)
    value: Expr
    axes: tuple[str, ...] | None = None  # the inline type's "<...>" names, as written


@dataclasses.dataclass(frozen=True)
class UnrolledAssign(Stmt):
    """``[outputs./expose.]name[e] = expr for e in start..stop`` — becomes a list comprehension."""

    namespace: str | None  # None for a scratch local; "outputs" | "expose" otherwise
    name: str
    var: str
    start: int
    stop: int
    value: Expr


@dataclasses.dataclass(frozen=True)
class If(Stmt):
    """Construction-time branch: a plain Python ``if``/``else`` in ``compute()``."""

    cond: Expr
    then: tuple[Stmt, ...]
    orelse: tuple[Stmt, ...]


# --- Top-level axis --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Boundary:
    """A ``Space`` axis boundary condition: ``Reflect``/``Wrap``/``Nearest``/``Linear``, or ``Kind(value)``."""

    kind: str  # "Reflect" | "Wrap" | "Nearest" | "Linear" | "Constant" | "Dirichlet" | "Neumann"
    value: int | float | None = None  # set only for the parametric kinds


AxisParam = int | float | tuple[str, ...] | Boundary


@dataclasses.dataclass(frozen=True)
class AxisDef:
    """A file-level ``axis NAME: Type(param=value, ...)`` declaration."""

    name: str
    type: str  # "Set" | "Sequence" | "Time" | "Space"
    params: tuple[tuple[str, AxisParam], ...] = ()  # in source order


@dataclasses.dataclass(frozen=True)
class ShapeDef:
    """A file-level ``shape NAME = <a, b, ...>`` declaration: a named axis set."""

    name: str
    axes: tuple[str, ...]  # axis and shape names, as written


# --- Top-level model -----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ModelDef:
    """A complete ``model NAME: ...`` declaration."""

    name: str
    inputs: tuple[Field, ...] = ()
    outputs: tuple[Field, ...] = ()
    expose: tuple[Field, ...] = ()
    config: tuple[ConfigField, ...] = ()
    functions: tuple[str, ...] = ()
    compute: tuple[Stmt, ...] = ()


TopDecl = AxisDef | ShapeDef | ModelDef
