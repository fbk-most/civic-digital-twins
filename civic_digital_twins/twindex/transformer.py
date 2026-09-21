"""Turns a Lark parse tree into the :mod:`.ir` dataclasses."""

# SPDX-License-Identifier: Apache-2.0

import ast as _ast
import typing

import lark

from . import ir
from .errors import TwindexCompileError


def _unescape_string(token: lark.Token) -> str:
    """Strip quotes and resolve escapes from an ESCAPED_STRING token."""
    return _ast.literal_eval(str(token))


class _ElifClause(typing.NamedTuple):
    """One ``elif cond: suite`` clause, a transient parse artifact desugared away in ``if_stmt``."""

    cond: ir.Expr
    body: tuple[ir.Stmt, ...]


class TwindexTransformer(lark.Transformer):
    """Bottom-up transform from parse tree to :class:`~.ir.ModelDef`.

    Each method name matches the Lark grammar rule (or rule alias) it
    receives already-transformed children for — see grammar.lark.
    """

    # -- inputs/outputs/expose field declarations ---------------------------

    def index_array_type(self, children: list) -> tuple[str, int]:
        """Handle the ``Index[N]`` fixed-size sugar."""
        return ("Index", int(children[0]))

    def index_type(self, children: list) -> tuple[str, None]:
        """Handle a bare ``Index`` field type."""
        return ("Index", None)

    def timeseries_type(self, children: list) -> tuple[str, None]:
        """Handle the ``Timeseries`` field type alias for ``TimeseriesIndex``."""
        return ("Timeseries", None)

    def distribution_type(self, children: list) -> tuple[str, None]:
        """Handle the ``Distribution`` field type alias for ``DistributionIndex``."""
        return ("Distribution", None)

    def categorical_type(self, children: list) -> tuple[str, None]:
        """Handle the ``Categorical`` field type alias for ``CategoricalIndex``."""
        return ("Categorical", None)

    def const_type(self, children: list) -> tuple[str, None]:
        """Handle the ``Const`` field type alias for ``ConstIndex``."""
        return ("Const", None)

    def const_timeseries_type(self, children: list) -> tuple[str, None]:
        """Handle the ``ConstTimeseries`` field type alias for ``ConstTimeseriesIndex``."""
        return ("ConstTimeseries", None)

    def field_decl(self, children: list) -> list[ir.Field]:
        """Expand one ``name1, name2: Type`` declaration into one :class:`~.ir.Field` per name."""
        *name_tokens, (type_name, size) = children
        return [ir.Field(name=str(tok), type=type_name, size=size) for tok in name_tokens]

    @staticmethod
    def _flatten_fields(field_decls: list) -> tuple[ir.Field, ...]:
        """Flatten a block's per-declaration field lists into one tuple."""
        return tuple(field for decl in field_decls for field in decl)

    def inputs_block(self, children: list) -> tuple[str, object]:
        """Handle ``inputs:``."""
        return ("inputs", self._flatten_fields(children))

    def outputs_block(self, children: list) -> tuple[str, object]:
        """Handle ``outputs:``."""
        return ("outputs", self._flatten_fields(children))

    def expose_block(self, children: list) -> tuple[str, object]:
        """Handle ``expose:``."""
        return ("expose", self._flatten_fields(children))

    # -- functions ------------------------------------------------------------

    def func_decl(self, children: list) -> list[str]:
        """Handle one comma-separated declaration inside ``functions:``."""
        return [str(tok) for tok in children]

    def functions_block(self, children: list) -> tuple[str, object]:
        """Handle ``functions:``."""
        names = tuple(name for decl in children for name in decl)
        return ("functions", names)

    # -- config -----------------------------------------------------------------

    def str_type(self, children: list) -> str:
        """Handle the ``str`` config scalar type."""
        return "str"

    def float_type(self, children: list) -> str:
        """Handle the ``float`` config scalar type."""
        return "float"

    def int_type(self, children: list) -> str:
        """Handle the ``int`` config scalar type."""
        return "int"

    def bool_type(self, children: list) -> str:
        """Handle the ``bool`` config scalar type."""
        return "bool"

    def number(self, children: list) -> float | int:
        """Handle a NUMBER literal, preferring ``int`` when it round-trips exactly."""
        text = str(children[0])
        value = float(text)
        return int(value) if value.is_integer() and "." not in text and "e" not in text.lower() else value

    def string(self, children: list) -> str:
        """Handle an ESCAPED_STRING literal."""
        return _unescape_string(children[0])

    def true_(self, children: list) -> bool:
        """Handle the ``True`` literal."""
        return True

    def false_(self, children: list) -> bool:
        """Handle the ``False`` literal."""
        return False

    def inf_(self, children: list) -> ir.Expr:
        """Handle the ``inf`` literal."""
        return ir.Infinity()

    def config_decl(self, children: list) -> ir.ConfigField:
        """Handle one ``name: scalar_type = default`` declaration inside ``config:``."""
        name_tok, type_name, default = children
        return ir.ConfigField(name=str(name_tok), type=type_name, default=default)

    def config_block(self, children: list) -> tuple[str, object]:
        """Handle ``config:``."""
        return ("config", tuple(children))

    # -- body statements --------------------------------------------------------

    def range_expr(self, children: list) -> tuple[int, int]:
        """Handle ``start..stop``."""
        start_tok, stop_tok = children
        return (int(start_tok), int(stop_tok))

    def assign_stmt(self, children: list) -> ir.Assign:
        """Handle ``name = expr`` (scratch) and ``outputs./expose.name[: Type] = expr`` (declared field)."""
        namespace_tok, name_tok, *rest = children
        if len(rest) == 2:
            (type_name, _size), value = rest
        else:
            type_name, value = None, rest[0]
        namespace = str(namespace_tok) if namespace_tok is not None else None
        return ir.Assign(namespace=namespace, name=str(name_tok), type=type_name, value=value)

    def unrolled_assign_stmt(self, children: list) -> ir.UnrolledAssign:
        """Handle ``[outputs./expose.]name[e] = expr for e in start..stop``, a fixed-size unrolled assignment."""
        namespace_tok, target, bracket_var, value, loop_var, (start, stop) = children
        if str(bracket_var) != str(loop_var):
            raise TwindexCompileError(
                f"{target}: loop variable {bracket_var!r} in the assignment target "
                f"must match the 'for {loop_var} in ...' variable"
            )
        namespace = str(namespace_tok) if namespace_tok is not None else None
        return ir.UnrolledAssign(
            namespace=namespace, name=str(target), var=str(loop_var), start=start, stop=stop, value=value
        )

    def suite(self, children: list) -> tuple[ir.Stmt, ...]:
        """Handle a ``then``/``else`` statement group inside ``if_stmt``."""
        return tuple(children)

    def elif_clause(self, children: list) -> _ElifClause:
        """Handle one ``elif cond: suite`` clause."""
        cond, body = children
        return _ElifClause(cond=cond, body=body)

    def if_stmt(self, children: list) -> ir.If:
        """Handle a construction-time ``if``/``elif``*/``else`` branch, desugared into nested ``ir.If``."""
        cond = children[0]
        then = children[1]
        rest = children[2:]
        orelse: tuple[ir.Stmt, ...] = ()
        if rest and not isinstance(rest[-1], _ElifClause):
            orelse = rest[-1]
            rest = rest[:-1]
        for clause in reversed(rest):
            orelse = (ir.If(cond=clause.cond, then=clause.body, orelse=orelse),)
        return ir.If(cond=cond, then=then, orelse=orelse)

    def compute_block(self, children: list) -> tuple[str, object]:
        """Handle ``compute:``."""
        return ("compute", tuple(children))

    # -- expressions --------------------------------------------------------------

    def bool_or(self, children: list) -> ir.Expr:
        """Handle ``a or b or ...``."""
        return children[0] if len(children) == 1 else ir.BoolOp(op="or", values=tuple(children))

    def bool_xor(self, children: list) -> ir.Expr:
        """Handle ``a xor b xor ...``."""
        return children[0] if len(children) == 1 else ir.BoolOp(op="xor", values=tuple(children))

    def bool_and(self, children: list) -> ir.Expr:
        """Handle ``a and b and ...``."""
        return children[0] if len(children) == 1 else ir.BoolOp(op="and", values=tuple(children))

    def not_op(self, children: list) -> ir.Expr:
        """Handle ``not a``."""
        return ir.UnaryOp(op="not", operand=children[0])

    def comp_op(self, children: list) -> str:
        """Resolve a comparison operator token to its text."""
        return str(children[0])

    def compare(self, children: list) -> ir.Expr:
        """Handle ``a <op> b`` (or a bare passthrough when no operator is present)."""
        if len(children) == 1:
            return children[0]
        left, op, right = children
        return ir.Compare(op=op, left=left, right=right)

    def add_op(self, children: list) -> str:
        """Resolve a ``+``/``-`` operator token to its text."""
        return str(children[0])

    def mul_op(self, children: list) -> str:
        """Resolve a ``*``/``/`` operator token to its text."""
        return str(children[0])

    def binop(self, children: list) -> ir.Expr:
        """Handle a left-recursive arithmetic application (``+ - * /``)."""
        left, op, right = children
        return ir.BinOp(op=op, left=left, right=right)

    def neg(self, children: list) -> ir.Expr:
        """Handle unary ``-a``."""
        return ir.UnaryOp(op="-", operand=children[0])

    def pow_op(self, children: list) -> ir.Expr:
        """Handle ``a ** b``."""
        left, right = children
        return ir.BinOp(op="**", left=left, right=right)

    def name_ref(self, children: list) -> ir.Expr:
        """Handle a bare identifier."""
        return ir.NameRef(name=str(children[0]))

    def attr_expr(self, children: list) -> ir.Expr:
        """Handle ``inputs.name`` / ``config.name`` / ``outputs.name`` / ``expose.name``."""
        namespace_tok, name_tok = children
        return ir.Attr(namespace=str(namespace_tok), name=str(name_tok))

    def index_var(self, children: list) -> str:
        """Handle a loop-variable subscript key, e.g. the ``e`` in ``i_p_cost[e]``."""
        return str(children[0])

    def index_lit(self, children: list) -> int:
        """Handle a literal-integer subscript key, e.g. the ``0`` in ``i_p_cost[0]``."""
        return int(children[0])

    def index_expr(self, children: list) -> ir.Expr:
        """Handle ``name[key]`` or ``inputs./outputs./expose.name[key]``."""
        namespace_tok, name_tok, key = children
        namespace = str(namespace_tok) if namespace_tok is not None else None
        return ir.IndexExpr(namespace=namespace, name=str(name_tok), key=key)

    def func_call(self, children: list) -> ir.Expr:
        """Handle a built-in one-argument named function call, e.g. ``exp(x)``."""
        func_tok, arg = children
        return ir.FuncCall(func=str(func_tok), arg=arg)

    def binary_func_call(self, children: list) -> ir.Expr:
        """Handle a built-in two-argument named function call, e.g. ``maximum(a, b)``."""
        func_tok, left, right = children
        return ir.BinaryFuncCall(func=str(func_tok), left=left, right=right)

    def sum_expr(self, children: list) -> ir.Expr:
        """Handle ``sum(expr for e in start..stop)``."""
        body, var_tok, (start, stop) = children
        return ir.SumFor(body=body, var=str(var_tok), start=start, stop=stop)

    def piecewise_clause(self, children: list) -> tuple:
        """Handle one ``expr if cond`` clause inside ``piecewise(...)``."""
        value, cond = children
        return (value, cond)

    def piecewise_default(self, children: list) -> ir.Expr:
        """Handle the trailing ``expr otherwise`` clause inside ``piecewise(...)``."""
        return children[0]

    def piecewise_expr(self, children: list) -> ir.Expr:
        """Handle ``piecewise(clause, ..., default)``, an evaluation-time branch."""
        *clauses, default = children
        return ir.PiecewiseExpr(clauses=tuple(clauses), default=default)

    def call_args(self, children: list) -> tuple:
        """Handle the comma-separated argument list of ``call name(args)``."""
        return tuple(children)

    def call_expr(self, children: list) -> ir.Expr:
        """Handle ``call name(args)``, the function-call escape hatch."""
        name_tok = children[0]
        args = children[1] if len(children) > 1 and children[1] is not None else ()
        return ir.CallExpr(name=str(name_tok), args=tuple(args))

    def method_call(self, children: list) -> ir.Expr:
        """Handle any other zero-arg reduction/axis-op, e.g. ``expr.mean()``, ``expr.shift()``."""
        value, method_tok = children
        return ir.MethodCall(value=value, method=str(method_tok))

    def quantile_call(self, children: list) -> ir.Expr:
        """Handle ``expr.quantile(q)``."""
        value, q = children
        return ir.MethodCall(value=value, method="quantile", args=(q,))

    def list_expr(self, children: list) -> ir.Expr:
        """Handle a literal constant table, e.g. ``[0.059, 0.012, ...]``."""
        return ir.ListLit(items=tuple(children))

    # -- composite submodule wiring -------------------------------------------------

    def group_binding(self, children: list) -> tuple[str, ir.Expr]:
        """Handle one ``name = expr`` binding inside a submodule call's argument group."""
        name_tok, value = children
        return (str(name_tok), value)

    def group_bindings(self, children: list) -> tuple[tuple[str, ir.Expr], ...]:
        """Handle the comma-separated bindings inside one ``{...}`` argument group."""
        return tuple(children)

    def submodule_group(self, children: list) -> tuple[str, tuple[tuple[str, ir.Expr], ...]]:
        """Handle one ``inputs: {...}`` / ``config: {...}`` / ``fns: {...}`` argument group."""
        namespace_tok, bindings = children
        return (str(namespace_tok), bindings or ())

    def submodule_groups(self, children: list) -> tuple[tuple[str, tuple], ...]:
        """Handle the comma-separated argument groups of a submodule call."""
        return tuple(children)

    def submodule_call(self, children: list) -> ir.Expr:
        """Handle ``SubModel(inputs: {...}, config: {...}, fns: {...})``."""
        name_tok = children[0]
        groups = children[1] if len(children) > 1 and children[1] is not None else ()
        seen: set[str] = set()
        by_namespace: dict[str, tuple] = {}
        for namespace, bindings in groups:
            if namespace in seen:
                raise TwindexCompileError(f"{name_tok}(...): '{namespace}:' argument group given more than once")
            if namespace not in ("inputs", "config", "fns"):
                raise TwindexCompileError(
                    f"{name_tok}(...): '{namespace}:' is not a valid submodule argument group "
                    f"(expected 'inputs', 'config', or 'fns')"
                )
            seen.add(namespace)
            by_namespace[namespace] = bindings
        return ir.SubmoduleCall(
            model_name=str(name_tok),
            inputs=by_namespace.get("inputs", ()),
            config=by_namespace.get("config", ()),
            fns=by_namespace.get("fns", ()),
        )

    def submodule_attr_expr(self, children: list) -> ir.Expr:
        """Handle ``sub.outputs.x`` / ``sub.expose.x``, a read off a submodule instance."""
        var_tok, namespace_tok, name_tok = children
        namespace = str(namespace_tok)
        if namespace not in ("outputs", "expose"):
            raise TwindexCompileError(
                f"'{var_tok}.{namespace}.{name_tok}' — only '.outputs.' or '.expose.' can be "
                f"read off a submodule instance, not '.{namespace}.'"
            )
        return ir.SubmoduleAttr(var=str(var_tok), namespace=namespace, name=str(name_tok))

    # -- top level ------------------------------------------------------------------

    def model_def(self, children: list) -> ir.ModelDef:
        """Handle ``model NAME: block+`` — assembles one :class:`~.ir.ModelDef`."""
        name_tok, *blocks = children
        inputs: tuple[ir.Field, ...] = ()
        outputs: tuple[ir.Field, ...] = ()
        expose: tuple[ir.Field, ...] = ()
        config: tuple[ir.ConfigField, ...] = ()
        functions: tuple[str, ...] = ()
        compute: tuple[ir.Stmt, ...] = ()
        seen: set[str] = set()
        for tag, value in blocks:
            if tag in seen:
                raise TwindexCompileError(f"{name_tok}: '{tag}:' block declared more than once")
            seen.add(tag)
            if tag == "inputs":
                inputs = typing.cast("tuple[ir.Field, ...]", value)
            elif tag == "outputs":
                outputs = typing.cast("tuple[ir.Field, ...]", value)
            elif tag == "expose":
                expose = typing.cast("tuple[ir.Field, ...]", value)
            elif tag == "config":
                config = typing.cast("tuple[ir.ConfigField, ...]", value)
            elif tag == "functions":
                functions = typing.cast("tuple[str, ...]", value)
            else:
                compute = typing.cast("tuple[ir.Stmt, ...]", value)
        return ir.ModelDef(
            name=str(name_tok),
            inputs=inputs,
            outputs=outputs,
            expose=expose,
            config=config,
            functions=functions,
            compute=compute,
        )

    def start(self, children: list) -> tuple[ir.ModelDef, ...]:
        """Handle a whole compilation unit — one or more ``model_def``s."""
        names_seen: set[str] = set()
        for model in children:
            if model.name in names_seen:
                raise TwindexCompileError(f"model {model.name!r} is defined more than once in this compilation unit")
            names_seen.add(model.name)
        return tuple(children)


def transform(tree: lark.Tree) -> tuple[ir.ModelDef, ...]:
    """Run :class:`TwindexTransformer` on *tree*, unwrapping Lark's ``VisitError``.

    ``lark.Transformer.transform()`` wraps any exception raised inside a
    callback (including :class:`~.errors.TwindexCompileError`, e.g. the
    duplicate-block or loop-variable-mismatch checks above) in
    ``lark.exceptions.VisitError``. Callers should see the original
    Twindex-specific exception, not a Lark internal one.
    """
    try:
        return TwindexTransformer().transform(tree)
    except lark.exceptions.VisitError as exc:
        if isinstance(exc.orig_exc, TwindexCompileError):
            raise exc.orig_exc from exc
        raise
