"""NumPy AST code generator.

Transforms ``graph.Node`` objects into a Python AST that uses NumPy
function calls (e.g. ``graph.add`` → ``np.add``), and unparses the
AST back to Python source code.

The primary use case is debugging: the generated source shows the
exact NumPy calls that would evaluate a computation graph node,
making it easy to inspect and verify graph construction.
"""

# SPDX-License-Identifier: Apache-2.0

import ast
from collections.abc import Sequence

import numpy as np

from ...axes import BoundaryCondition, Constant, Neumann, declared_labels, domain_axis_position, refine_axis
from ..frontend import graph
from .kernels import evaluation_axis as _evaluation_axis
from .kernels import (
    expand_to_extent as _expand_to_extent,  # noqa: F401 (re-exported: generated code calls it by this name)
)
from .kernels import from_signature as _from_signature  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import gradient as _gradient  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import group_sum as _group_sum  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import laplacian as _laplacian  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import positions as _positions  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import replace_axes as _replace_axes  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import shift as _shift  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import take as _take  # noqa: F401 (re-exported: generated code calls it by this name)
from .kernels import to_signature as _to_signature  # noqa: F401 (re-exported: generated code calls it by this name)


class UnsupportedNodeArguments(Exception):
    """Raised when the AST generator does not know how to compile a node's arguments."""


class UnsupportedNodeType(Exception):
    """Raised when the AST generator does not know the NumPy function a node corresponds to."""


class _InternalTestingNode(graph.Node):
    """Node type used for writing tests."""


_operation_names: dict[type[graph.Node], str] = {
    # domain-carrying arrays
    graph.array_constant: "asarray",
    graph.array_placeholder: "asarray",
    # placeholder
    graph.placeholder: "asarray",
    # constant
    graph.constant: "asarray",
    # binary
    graph.add: "add",
    graph.subtract: "subtract",
    graph.multiply: "multiply",
    graph.divide: "divide",
    graph.equal: "equal",
    graph.not_equal: "not_equal",
    graph.less: "less",
    graph.less_equal: "less_equal",
    graph.greater: "greater",
    graph.greater_equal: "greater_equal",
    graph.logical_and: "logical_and",
    graph.logical_or: "logical_or",
    graph.logical_xor: "logical_xor",
    graph.power: "power",
    graph.maximum: "maximum",
    graph.minimum: "minimum",
    graph.modulo: "mod",
    # unary
    graph.negate: "negative",
    graph.logical_not: "logical_not",
    graph.exp: "exp",
    graph.log: "log",
    graph.sqrt: "sqrt",
    graph.abs: "abs",
    graph.sign: "sign",
    graph.floor: "floor",
    graph.ceil: "ceil",
    graph.round: "round",
    # where
    graph.multi_clause_where: "select",
    graph.where: "where",
    # projection operations
    graph.project_using_sum: "sum",
    graph.project_using_mean: "mean",
    graph.project_using_min: "min",
    graph.project_using_max: "max",
    graph.project_using_std: "std",
    graph.project_using_var: "var",
    graph.project_using_median: "median",
    graph.project_using_prod: "prod",
    graph.project_using_any: "any",
    graph.project_using_all: "all",
    graph.project_using_count_nonzero: "count_nonzero",
    graph.project_using_quantile: "quantile",
    # axis operations
    graph.roll: "roll",
    graph.cumulative: "cumsum",
    graph.shift: "shift",
    graph.gradient: "gradient",
    graph.laplacian: "laplacian",
    # broadcast (structural passthrough)
    graph.broadcast_to: "asarray",
    graph.replace_axes: "replace_axes",
    graph.take: "take",
    graph.group_sum: "group_sum",
    graph.positions: "positions",
    # internal
    _InternalTestingNode: "_internal_testing",
}

_BARE_NAME_OPERATIONS: tuple[type[graph.Node], ...] = (
    graph.shift,
    graph.gradient,
    graph.laplacian,
    graph.replace_axes,
    graph.take,
    graph.group_sum,
    graph.positions,
)
"""Node types whose generated call targets a bare, underscore-prefixed name
(``_<name>``) rather than ``np.<name>``.

``shift`` (fill-padded, unlike the circular ``roll``), ``gradient``,
``laplacian`` (finite-difference stencils honoring a boundary condition),
``replace_axes`` (a transposition computed from the axis pairs), ``take``
(a gather at labels or positions, checked) and ``group_sum`` (a scatter-add
at labels or positions, checked) have no single-call NumPy equivalent, so
they render as calls to
:func:`kernels.shift`/:func:`kernels.gradient`/:func:`kernels.laplacian`/
:func:`kernels.replace_axes`/:func:`kernels.take`/:func:`kernels.group_sum`
(imported above as ``_shift``/``_gradient``/``_laplacian``/
``_replace_axes``/``_take``/``_group_sum``) instead —
mirroring how :func:`_graph_function_to_ast_expr` already renders
user-defined functions as bare-name calls. The leading underscore is added
at the call site (see "create function call expr" below), not stored in
``_operation_names``. See ``kernels.py`` for why the underlying logic lives
in one shared module rather than being reimplemented here."""


def _boundary_to_ast_expr(boundary: BoundaryCondition) -> ast.expr:
    """Render a ``BoundaryCondition`` instance as a constructor-call AST expr.

    ``ast.Constant`` only accepts literal values, not arbitrary objects, so
    a boundary condition (a plain object, not a literal) needs its own
    small AST built by hand: a call to its class's bare name, mirroring how
    its ``__repr__`` renders it.
    """
    kwargs: list[ast.keyword] = []
    if isinstance(boundary, (Constant, Neumann)):
        kwargs.append(ast.keyword("value", ast.Constant(value=boundary.value)))
    return ast.Call(func=ast.Name(id=type(boundary).__name__, ctx=ast.Load()), args=[], keywords=kwargs)


def _node_name(node: graph.Node) -> str:
    return f"n{node.id}"


def _np_attr_name(name: str) -> ast.expr:
    return ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr=name, ctx=ast.Load())


def _axis_as_tuple(axis: graph.Axis, domain_axes: Sequence[graph.Axis]) -> tuple[int, ...]:
    try:
        return (domain_axis_position(domain_axes, axis),)
    except ValueError:
        raise UnsupportedNodeArguments(
            f"numpy_ast: numpybackend only supports projection along this evaluation's DOMAIN axes "
            f"{[ax.name for ax in domain_axes]}; got {axis!r}"
        ) from None


def _operand_ast_expr(operand: graph.Node, positions: Sequence[int], domain_extents: Sequence[int]) -> ast.expr:
    """Render the operand of an axis-aware operator.

    With *domain_extents*, the operand is wrapped in a call to
    :func:`kernels.expand_to_extent` (as ``_expand_to_extent``), as the
    executor evaluates it, so that the generated code reproduces the
    executor's result on an operand stored at size 1 along *positions*.
    """
    name = ast.Name(id=_node_name(operand), ctx=ast.Load())
    if not domain_extents:
        return name
    return ast.Call(
        func=ast.Name(id="_expand_to_extent", ctx=ast.Load()),
        args=[name],
        keywords=[
            ast.keyword("axes", ast.Tuple(elts=[ast.Constant(value=p) for p in positions])),
            ast.keyword("domain_extents", ast.Tuple(elts=[ast.Constant(value=e) for e in domain_extents])),
        ],
    )


def _np_ndarray_to_ast_expr(value: graph.Scalar | list) -> ast.expr:
    if isinstance(value, list):
        return ast.List(elts=[_np_ndarray_to_ast_expr(v) for v in value], ctx=ast.Load())
    else:
        return ast.Constant(value=value)


def graph_node_to_ast_stmt(
    node: graph.Node,
    value: np.ndarray | None = None,
    *,
    domain_axes: Sequence[graph.Axis] = (),
    domain_extents: Sequence[int] = (),
    signature: graph.FunctionSignature | None = None,
) -> ast.stmt:
    """Transform a graph.Node to a Python AST assignment statement.

    The value is only required for placeholder nodes (``graph.placeholder``
    and ``graph.array_placeholder``), whose value is known ahead of
    evaluation and is not embedded in the graph.  We verify this invariant
    at runtime.

    With *domain_extents* (the extent of each of *domain_axes*), the
    operand of an axis-aware operator is expanded to full extent along the
    operator's axes, as the executor does.

    A ``function_call`` is rendered with the axis *signature* its function
    is called with (default: the one checked when the node was built): its
    arguments are laid out with ``_to_signature`` and its result with
    ``_from_signature``, as the executor does.

    This function calls ast.fix_missing_locations before returning.
    """
    # 1. distinguish between user-defined functions and other nodes
    if isinstance(node, graph.function_call):
        assert value is None
        expr = _graph_function_to_ast_expr(
            node, signature if signature is not None else node.signature, domain_axes, domain_extents
        )
    else:
        expr = _simple_graph_node_to_ast_expr(node, value, domain_axes, domain_extents)

    # 2. assign the result of the function call
    assign = ast.Assign(
        targets=[ast.Name(id=_node_name(node), ctx=ast.Store())],
        value=expr,
    )

    # 3. Fixup the resulting piece of AST recursively
    ast.fix_missing_locations(assign)
    return assign


def _graph_function_to_ast_expr(
    node: graph.function_call,
    signature: graph.FunctionSignature | None,
    domain_axes: Sequence[graph.Axis],
    domain_extents: Sequence[int],
) -> ast.expr:
    n_domain = ast.keyword("n_domain", ast.Constant(value=len(domain_axes)))

    def positions(axes: Sequence[graph.Axis]) -> list[int]:
        return [domain_axis_position(domain_axes, ax) for ax in axes]

    def positions_keyword(axes: Sequence[graph.Axis]) -> ast.keyword:
        return ast.keyword("axes", ast.Tuple(elts=[ast.Constant(value=p) for p in positions(axes)]))

    # 1. render the arguments, laid out as the signature declares
    arguments: list[ast.expr] = []
    for i, argument in enumerate(node.arguments):
        expr: ast.expr = ast.Name(id=_node_name(argument), ctx=ast.Load())
        if signature is not None:
            axes = signature.inputs[i]
            if axes:
                expr = _operand_ast_expr(argument, positions(axes), domain_extents)
            expr = ast.Call(
                func=ast.Name(id="_to_signature", ctx=ast.Load()),
                args=[expr],
                keywords=[positions_keyword(axes), n_domain],
            )
        arguments.append(expr)

    # 2. split them into positional and keyword arguments
    n_args = len(node.args)
    kwargs = [ast.keyword(key, value) for key, value in zip(node.kwargs, arguments[n_args:], strict=True)]

    # 3. create the function call expr, laying out its result as the signature declares
    call: ast.expr = ast.Call(func=ast.Name(id=node.name, ctx=ast.Load()), args=arguments[:n_args], keywords=kwargs)
    if signature is not None:
        call = ast.Call(
            func=ast.Name(id="_from_signature", ctx=ast.Load()),
            args=[call],
            keywords=[positions_keyword(signature.output), n_domain],
        )
    return call


def _simple_graph_node_to_ast_expr(
    node: graph.Node,
    value: np.ndarray | None = None,
    domain_axes: Sequence[graph.Axis] = (),
    domain_extents: Sequence[int] = (),
) -> ast.expr:
    _placeholders = (graph.placeholder, graph.array_placeholder)

    # 0. ensure value is only given for placeholder nodes
    assert (isinstance(node, _placeholders) and value is not None) or value is None

    # 1. get the operation name
    try:
        opname = _operation_names[type(node)]
    except KeyError:
        raise UnsupportedNodeType(f"numpy_ast: unsupported operation: {type(node)}")

    # 2. prepare for args and kwargs
    posargs: list[ast.expr] = []
    kwargs: list[ast.keyword] = []

    # 3. evaluate timeseries constants (values embedded in the node)
    if isinstance(node, graph.array_constant):
        posargs.append(_np_ndarray_to_ast_expr(np.asarray(node.values).tolist()))

    # 4. evaluate placeholder nodes (value provided externally)
    elif isinstance(node, _placeholders):
        assert value is not None  # make the typechecker really happy
        posargs.append(_np_ndarray_to_ast_expr(value.tolist()))

    # 5. evaluate scalar constants
    elif isinstance(node, graph.constant):
        posargs.append(ast.Constant(value=node.value))

    # 6. evaluate unary operations
    elif isinstance(node, graph.UnaryOp):
        posargs.append(ast.Name(id=_node_name(node.node), ctx=ast.Load()))

    # 7. evaluate binary operations
    elif isinstance(node, graph.BinaryOp):
        posargs.append(ast.Name(id=_node_name(node.left), ctx=ast.Load()))
        posargs.append(ast.Name(id=_node_name(node.right), ctx=ast.Load()))

    # 8. evaluate where operations
    elif isinstance(node, graph.where):
        posargs.append(ast.Name(id=_node_name(node.condition), ctx=ast.Load()))
        posargs.append(ast.Name(id=_node_name(node.then), ctx=ast.Load()))
        posargs.append(ast.Name(id=_node_name(node.otherwise), ctx=ast.Load()))

    # 9. evaluate multi_clause_where
    elif isinstance(node, graph.multi_clause_where):
        condlist: list[ast.expr] = []
        choicelist: list[ast.expr] = []
        for cond, choice in node.clauses:
            condlist.append(ast.Name(id=_node_name(cond), ctx=ast.Load()))
            choicelist.append(ast.Name(id=_node_name(choice), ctx=ast.Load()))
        default: ast.expr = ast.Name(id=_node_name(node.default_value), ctx=ast.Load())
        posargs.extend([ast.List(condlist), ast.List(choicelist), default])

    # 10. evaluate projection operations
    elif isinstance(node, graph.ProjectionOp):
        positions = _axis_as_tuple(node.axis, domain_axes)
        posargs.append(_operand_ast_expr(node.node, positions, domain_extents))
        if isinstance(node, graph.project_using_quantile):
            # np.quantile(a, q, ...): the level follows the operand
            posargs.append(ast.Constant(value=node.q))
        kwargs.append(ast.keyword("axis", ast.Tuple(elts=[ast.Constant(value=x) for x in positions])))
        if isinstance(
            node,
            (
                graph.project_using_sum,
                graph.project_using_mean,
                graph.project_using_min,
                graph.project_using_max,
                graph.project_using_std,
                graph.project_using_var,
                graph.project_using_median,
                graph.project_using_prod,
                graph.project_using_any,
                graph.project_using_all,
                graph.project_using_count_nonzero,
                graph.project_using_quantile,
            ),
        ):
            kwargs.append(ast.keyword("keepdims", ast.Constant(value=True)))

    # 11. evaluate gradient (shape-preserving, boundary-aware)
    elif isinstance(node, graph.gradient):
        (position,) = _axis_as_tuple(node.axis, domain_axes)
        posargs.append(_operand_ast_expr(node.node, (position,), domain_extents))
        kwargs.append(ast.keyword("axis", ast.Constant(value=position)))
        kwargs.append(ast.keyword("spacing", ast.Constant(value=node.spacing)))
        kwargs.append(ast.keyword("boundary", _boundary_to_ast_expr(node.boundary)))

    # 12. evaluate axis operations (shape-preserving)
    elif isinstance(node, graph.AxisOp):
        (position,) = _axis_as_tuple(node.axis, domain_axes)
        posargs.append(_operand_ast_expr(node.node, (position,), domain_extents))
        if isinstance(node, (graph.shift, graph.roll)):
            posargs.append(ast.Constant(value=node.periods))
        kwargs.append(ast.keyword("axis", ast.Constant(value=position)))
        if isinstance(node, graph.shift):
            kwargs.append(ast.keyword("fill_value", ast.Constant(value=node.fill_value)))

    # 13. evaluate laplacian (shape-preserving, multi-axis)
    elif isinstance(node, graph.laplacian):
        positions = tuple(_axis_as_tuple(ax, domain_axes)[0] for ax in node.axes)
        posargs.append(_operand_ast_expr(node.node, positions, domain_extents))
        kwargs.append(ast.keyword("axes", ast.Tuple(elts=[ast.Constant(value=p) for p in positions])))
        kwargs.append(ast.keyword("spacings", ast.Tuple(elts=[ast.Constant(value=s) for s in node.spacings])))
        kwargs.append(ast.keyword("boundaries", ast.Tuple(elts=[_boundary_to_ast_expr(b) for b in node.boundaries])))

    # 14. evaluate replace_axes (moves data between DOMAIN dimensions)
    elif isinstance(node, graph.replace_axes):
        posargs.append(ast.Name(id=_node_name(node.node), ctx=ast.Load()))
        sources = tuple(_axis_as_tuple(src, domain_axes)[0] for src, _ in node.mapping)
        targets = tuple(_axis_as_tuple(tgt, domain_axes)[0] for _, tgt in node.mapping)
        kwargs.append(ast.keyword("sources", ast.Tuple(elts=[ast.Constant(value=p) for p in sources])))
        kwargs.append(ast.keyword("targets", ast.Tuple(elts=[ast.Constant(value=p) for p in targets])))
        kwargs.append(ast.keyword("n_domain", ast.Constant(value=len(domain_axes))))

    # 14b. evaluate take (gather along a DOMAIN dimension)
    elif isinstance(node, graph.take):
        (position,) = _axis_as_tuple(node.axis, domain_axes)
        posargs.append(_operand_ast_expr(node.node, (position,), domain_extents))
        posargs.append(ast.Name(id=_node_name(node.codes), ctx=ast.Load()))
        kwargs.append(ast.keyword("axis", ast.Constant(value=position)))
        labels = declared_labels(refine_axis(domain_axes[position], node.axis))
        kwargs.append(ast.keyword("name", ast.Constant(value=node.axis.name)))
        kwargs.append(
            ast.keyword(
                "labels",
                ast.Tuple(elts=[ast.Constant(value=label) for label in labels])
                if labels is not None
                else ast.Constant(value=None),
            )
        )
        kwargs.append(ast.keyword("n_domain", ast.Constant(value=len(domain_axes))))

    # 14c. evaluate group_sum (scatter-add along a DOMAIN dimension)
    elif isinstance(node, graph.group_sum):
        (position,) = _axis_as_tuple(node.axis, domain_axes)
        over = tuple(p for ax in node.over for p in _axis_as_tuple(ax, domain_axes))
        posargs.append(_operand_ast_expr(node.node, over, domain_extents))
        posargs.append(_operand_ast_expr(node.codes, over, domain_extents))
        kwargs.append(ast.keyword("axis", ast.Constant(value=position)))
        kwargs.append(ast.keyword("over", ast.Tuple(elts=[ast.Constant(value=p) for p in over])))
        length, labels = _evaluation_axis(node.axis, position, domain_axes, domain_extents, operation="group_sum")
        kwargs.append(ast.keyword("length", ast.Constant(value=length)))
        kwargs.append(ast.keyword("name", ast.Constant(value=node.axis.name)))
        kwargs.append(
            ast.keyword(
                "labels",
                ast.Tuple(elts=[ast.Constant(value=label) for label in labels])
                if labels is not None
                else ast.Constant(value=None),
            )
        )
        kwargs.append(ast.keyword("n_domain", ast.Constant(value=len(domain_axes))))

    # 14d. evaluate positions (0 to n-1 along a DOMAIN dimension)
    elif isinstance(node, graph.positions):
        (position,) = _axis_as_tuple(node.axis, domain_axes)
        length, _ = _evaluation_axis(node.axis, position, domain_axes, domain_extents, operation="positions")
        kwargs.append(ast.keyword("axis", ast.Constant(value=position)))
        kwargs.append(ast.keyword("length", ast.Constant(value=length)))
        kwargs.append(ast.keyword("n_domain", ast.Constant(value=len(domain_axes))))

    # 15. evaluate broadcast_to (structural passthrough, no reshape)
    elif isinstance(node, graph.broadcast_to):
        posargs.append(ast.Name(id=_node_name(node.node), ctx=ast.Load()))

    # 16. catch all for not implemented operations
    else:
        raise UnsupportedNodeArguments(f"numpy_ast: unsupported node type: {type(node)}")

    # 17. create function call expr
    is_bare_name = type(node) in _BARE_NAME_OPERATIONS
    func = ast.Name(id=f"_{opname}", ctx=ast.Load()) if is_bare_name else _np_attr_name(opname)
    return ast.Call(func=func, args=posargs, keywords=kwargs)


def graph_node_to_numpy_code(
    node: graph.Node,
    value: np.ndarray | None = None,
    *,
    domain_axes: Sequence[graph.Axis] = (),
    domain_extents: Sequence[int] = (),
    signature: graph.FunctionSignature | None = None,
) -> str:
    """Transform a node to NumPy source code.

    This is mainly useful for debugging: the returned string shows the
    exact NumPy call that would evaluate the given graph node. Pass the
    evaluation's *domain_extents* for the code to expand operands as the
    executor does (see :func:`graph_node_to_ast_stmt`).
    """
    return ast.unparse(
        graph_node_to_ast_stmt(node, value, domain_axes=domain_axes, domain_extents=domain_extents, signature=signature)
    )
