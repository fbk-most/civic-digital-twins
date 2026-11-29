"""IR -> Python source: build an ``ast`` tree, ``ast.unparse()``, then ``ruff format``."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import subprocess

from . import ir
from .errors import TwindexCompileError

_TYPE_CTOR = {
    "Index": "Index",
    "Timeseries": "TimeseriesIndex",
    "Distribution": "DistributionIndex",
    "Categorical": "CategoricalIndex",
    "Const": "ConstIndex",
    "ConstTimeseries": "ConstTimeseriesIndex",
}
_DT_MODEL_CTORS = frozenset(_TYPE_CTOR.values())  # the field classes imported from dt_model, not generated
# dt_model's own classes for the axis set {time} (there is no DistributionTimeseriesIndex).
_TIMESERIES_CTOR = {"Index": "TimeseriesIndex", "Const": "ConstTimeseriesIndex"}
_SHAPE_MEMBER = {"Index": 0, "Const": 1, "Distribution": 2}  # position in a named_shape(...) trio
# `Timeseries`/`ConstTimeseries` are shorthand for `Index<time>`/`Const<time>`, whichever `time` is in scope.
_TIME_SHORTHAND: dict[str, tuple[str, tuple[str, ...]]] = {
    "Timeseries": ("Index", ("time",)),
    "ConstTimeseries": ("Const", ("time",)),
}
_SCALAR_ANNOTATION = {"str": "str", "float": "float", "int": "int", "bool": "bool"}
_NAMESPACE_LABEL = {"inputs": "input", "config": "config", "outputs": "output", "expose": "expose", "fns": "function"}
_BIN_OPS: dict[str, ast.operator] = {
    "+": ast.Add(),
    "-": ast.Sub(),
    "*": ast.Mult(),
    "/": ast.Div(),
    "**": ast.Pow(),
}
_CMP_OPS: dict[str, ast.cmpop] = {
    "==": ast.Eq(),
    "!=": ast.NotEq(),
    "<=": ast.LtE(),
    ">=": ast.GtE(),
    "<": ast.Lt(),
    ">": ast.Gt(),
}


class _Scope:
    """Tracks which bare names resolve to a scratch local vs. a compile-time-bound loop var.

    Bare names are *never* inputs/config/outputs/expose — every declared
    field is read through its namespace (``inputs.x``, ``outputs.y``, ...),
    so a bare name resolving to nothing here is unambiguously undeclared: a
    :class:`TwindexCompileError`, not a Python ``NameError`` surfacing
    later at model construction.
    """

    def __init__(
        self,
        local_names: set[str],
        loop_vars: frozenset[str] = frozenset(),
        loop_bindings: dict[str, int] | None = None,
        submodule_types: dict[str, frozenset[str]] | None = None,
        ever_assigned_names: set[str] | None = None,
        ever_submodule_names: set[str] | None = None,
    ) -> None:
        # Flow-sensitive: "definitely assigned on every path reaching this point" — isolated into an
        # independent copy on entry to each arm of an if/elif/else (with_isolated_branch_scope) and
        # intersected back on merge, so a name bound in only some arms doesn't survive past the branch,
        # and isn't visible to a sibling arm that can never run at the same time either.
        self.local_names = local_names
        self.loop_vars = loop_vars
        self.loop_bindings = loop_bindings or {}
        # var name -> set of model names it could be bound to at this program point (usually one;
        # more than one once control flow has merged past an if/else assigning different types).
        # Same flow-sensitive isolate-then-intersect treatment as local_names.
        self.submodule_types = submodule_types if submodule_types is not None else {}
        # Monotonic, shared across every arm (never isolated, never shrinks): "was this name ever
        # assigned/bound to a submodule anywhere earlier in compute(), on any branch" — used only to
        # give a more precise error message (assigned on some branches vs. never assigned at all),
        # never to decide whether a read is actually safe.
        self.ever_assigned_names = ever_assigned_names if ever_assigned_names is not None else set()
        self.ever_submodule_names = ever_submodule_names if ever_submodule_names is not None else set()

    def with_loop_var(self, var: str) -> "_Scope":
        return _Scope(
            self.local_names,
            self.loop_vars | {var},
            self.loop_bindings,
            self.submodule_types,
            self.ever_assigned_names,
            self.ever_submodule_names,
        )

    def with_binding(self, var: str, value: int) -> "_Scope":
        bindings = dict(self.loop_bindings)
        bindings[var] = value
        return _Scope(
            self.local_names,
            self.loop_vars,
            bindings,
            self.submodule_types,
            self.ever_assigned_names,
            self.ever_submodule_names,
        )

    def with_isolated_branch_scope(self) -> "_Scope":
        """Build a child scope for one arm of an `if`/`elif`/`else`.

        Independent copies of the flow-sensitive state (`local_names`, `submodule_types`) so one
        arm's assignments are invisible to a sibling arm — the two can never both run — and to code
        after the branch unless every arm agrees. The diagnostic-only `ever_assigned_names`/
        `ever_submodule_names` stay shared by reference, since they accumulate across every arm
        regardless of mutual exclusivity.
        """
        return _Scope(
            set(self.local_names),
            self.loop_vars,
            self.loop_bindings,
            dict(self.submodule_types),
            self.ever_assigned_names,
            self.ever_submodule_names,
        )


class _Spaces:
    """The axes and shapes declared so far in a compilation unit, and the shape classes generated for them.

    A shape names a space of the model: two shapes may carry the same axes
    and still name different concepts, so each declared shape has its own
    ``named_shape(...)`` trio, named after it. A field type naming exactly
    one shape (``Index<Pollution>``) uses that shape's classes. Any other
    angle-bracket list (``Index<zone, time>``, ``Index<Pollution, euro>``)
    is anonymous: it uses a private trio per distinct axis set, emitted
    before the first model that needs it — except the set ``{time}``, which
    maps to dt_model's own ``TimeseriesIndex``/``ConstTimeseriesIndex``.
    The contracts dt_model generates compare axis sets, so values are
    interchangeable at runtime across all of these whenever their axes match.

    ``time`` is dt_model's ``TIME_AXIS`` unless the unit refines it
    (``axis time: Time(length=...)``): then ``time`` is that declared axis,
    bound to the module's own ``TIME_AXIS``, and — like any declared axis —
    no longer matches dt_model's timeseries classes, so ``<time>`` gets
    classes over the refined axis.
    """

    def __init__(self) -> None:
        self._axes: set[str] = {"time"}
        self._shapes: dict[str, tuple[str, ...]] = {}  # shape name -> its axis names, in resolution order
        self._shape_classes: dict[str, tuple[str, str, str]] = {}  # shape name -> (plain, const, dist) names
        self._anonymous: dict[frozenset[str], tuple[str, str, str]] = {}  # axis set -> private trio names
        self._pending: list[ast.stmt] = []
        self._time_refined = False
        self.dt_model_names: set[str] = set()

    def declare_axis(self, name: str) -> None:
        if name == "time":
            self._time_refined = True
        self._axes.add(name)

    def resolve(self, names: tuple[str, ...], where: str) -> tuple[str, ...]:
        """Expand axis and shape *names* into their axis names, in order.

        The names must contribute disjoint axes: ``<ZoneTime, Fleet>`` with
        both containing ``zone``, or ``<ZoneTime, zone>``, is a compile
        error rather than a silent union — combining two spaces that share
        an axis (e.g. an origin and a destination over the same ``zone``)
        rarely means a single shared axis.
        """
        source: dict[str, str] = {}  # axis name -> the listed name that contributed it
        for position, name in enumerate(names):
            if name in self._shapes:
                members = self._shapes[name]
            elif name in self._axes:
                members = (name,)
            else:
                raise TwindexCompileError(f"{where}: {name!r} is not an axis or shape declared before this point")
            shared = [axis for axis in members if axis in source]
            if shared:
                axis = shared[0]
                if source[axis] == axis:  # a bare axis listed earlier, now inside a shape: drop the bare axis
                    problem = f"{name} contains axis {axis!r}, already listed"
                    fixed = [n for n in names if n != axis]
                else:  # replace the later name by the axes it adds
                    if name == axis:
                        problem = f"axis {axis!r} is already in {source[axis]}"
                    else:
                        problem = f"{source[axis]} and {name} both contain axis {axis!r}"
                    rest = [m for m in members if m not in source]
                    if not rest and name != axis:  # e.g. <Origin, Destination>, both over zone
                        raise TwindexCompileError(
                            f"{where}: {problem}, and {name} adds no other axis; a value carries each axis "
                            f"once, so combining both spaces needs distinct axes (e.g. one per role)"
                        )
                    fixed = [*names[:position], *rest, *names[position + 1 :]]
                raise TwindexCompileError(f"{where}: {problem}; list each axis once, e.g. <{', '.join(fixed)}>")
            source.update(dict.fromkeys(members, name))
        return tuple(source)

    def axis_ref(self, name: str, where: str) -> ast.expr:
        """Compile ``axes.NAME`` — a declared axis or the built-in ``time`` — to its Python object."""
        if name in self._shapes:
            raise TwindexCompileError(f"{where}: {name!r} is a shape, not an axis; name one of its axes")
        if name not in self._axes:
            raise TwindexCompileError(f"{where}: {name!r} is not an axis declared before this point")
        return self._axis_ref(name)

    def _axis_ref(self, name: str) -> ast.expr:
        if name == "time" and not self._time_refined:
            self.dt_model_names.add("TIME_AXIS")
        return ast.Name(_axis_variable(name), ctx=ast.Load())

    def _named_shape(self, prefix: str, variables: tuple[str, str, str], axes: tuple[str, ...]) -> ast.stmt:
        self.dt_model_names.add("named_shape")
        return ast.Assign(
            targets=[ast.Tuple(elts=[ast.Name(v, ctx=ast.Store()) for v in variables], ctx=ast.Store())],
            value=ast.Call(
                func=ast.Name("named_shape", ctx=ast.Load()),
                args=[ast.Constant(prefix), ast.Tuple(elts=[self._axis_ref(a) for a in axes], ctx=ast.Load())],
                keywords=[],
            ),
        )

    def declare_shape(self, shape: ir.ShapeDef) -> ast.stmt:
        """Register *shape* and compile it to its ``named_shape(...)`` assignment."""
        axes = self.resolve(shape.axes, f"shape {shape.name!r}")
        variables = _shape_variables(shape.name)
        self._shapes[shape.name] = axes
        self._shape_classes[shape.name] = variables
        return self._named_shape(shape.name, variables, axes)

    def ctor(self, kind: str, names: tuple[str, ...], where: str) -> str:
        """Return the class a ``kind<names>`` field compiles to (``kind``: Index, Const or Distribution)."""
        axes = self.resolve(names, where)
        if len(names) == 1 and names[0] in self._shape_classes:
            return self._shape_classes[names[0]][_SHAPE_MEMBER[kind]]
        key = frozenset(axes)
        if key == {"time"} and kind in _TIMESERIES_CTOR and not self._time_refined:
            return _TIMESERIES_CTOR[kind]
        variables = self._anonymous.get(key)
        if variables is None:
            prefix = "".join(axis[:1].upper() + axis[1:] for axis in sorted(axes))
            plain, const, dist = _shape_variables(prefix)
            variables = (f"_{plain}", f"_{const}", f"_{dist}")
            self._anonymous[key] = variables
            self._pending.append(self._named_shape(prefix, variables, tuple(sorted(axes))))
        return variables[_SHAPE_MEMBER[kind]]

    def take_pending(self) -> list[ast.stmt]:
        """Return (and forget) the derived-shape assignments created since the last call."""
        pending, self._pending = self._pending, []
        return pending


def _type_text(field: ir.Field) -> str:
    """Render a field's type as written in the source, e.g. ``Const<zone>[7]``."""
    axes = "" if field.axes is None else f"<{', '.join(field.axes)}>"
    size = "" if field.size is None else f"[{field.size}]"
    return f"{field.type}{axes}{size}"


def _shape_variables(prefix: str) -> tuple[str, str, str]:
    """Names of the (plain, const, distribution) classes ``named_shape(prefix, ...)`` returns."""
    return (f"{prefix}Index", f"Const{prefix}Index", f"Distribution{prefix}Index")


class _Codegen:
    def __init__(self, model: ir.ModelDef, known_models: dict[str, ir.ModelDef], spaces: _Spaces) -> None:
        self.model = model
        self.known_models = known_models  # models defined earlier in this compilation unit (submodule_call targets)
        self._spaces = spaces
        self._needs_graph = False
        self._used_ctors: set[str] = set()
        self._field_type = {f.name: f for f in (*model.outputs, *model.expose)}
        self._input_names = {f.name for f in model.inputs}
        self._config_names = {f.name for f in model.config}
        self._output_names = {f.name for f in model.outputs}
        self._expose_names = {f.name for f in model.expose}
        self._function_names = set(model.functions)
        overlap = self._output_names & self._expose_names
        if overlap:
            raise TwindexCompileError(
                f"field(s) {sorted(overlap)} declared in both outputs and expose — "
                f"a single computed value can only be one or the other"
            )
        self._declared_names = self._input_names | self._config_names | self._output_names | self._expose_names

    @property
    def needs_graph(self) -> bool:
        return self._needs_graph

    # -- name resolution ------------------------------------------------------

    def _resolve_name(self, name: str, scope: _Scope) -> ast.expr:
        """Resolve a bare (unprefixed) name — always a scratch local or a loop variable."""
        if name in scope.loop_bindings:
            return ast.Constant(scope.loop_bindings[name])
        if name in scope.loop_vars:
            return ast.Name(name, ctx=ast.Load())
        if name in scope.local_names:
            return ast.Name(name, ctx=ast.Load())
        if name in scope.ever_assigned_names:
            raise TwindexCompileError(
                f"{name!r} is not definitely assigned at this point — it's only assigned on some "
                f"branches of an if/elif/else, not all of them"
            )
        raise TwindexCompileError(
            f"{name!r} is not declared — did you mean 'inputs.{name}', 'config.{name}', "
            f"'outputs.{name}', or 'expose.{name}'?"
        )

    def _require_declared(self, namespace: str, name: str, names: set[str]) -> None:
        """Shared "is this name declared in this namespace" check for reads and assignment targets."""
        if name not in names:
            raise TwindexCompileError(f"'{namespace}.{name}' is not a declared {_NAMESPACE_LABEL[namespace]} field")

    def _resolve_attr(self, namespace: str, name: str, scope: _Scope) -> ast.expr:
        """Resolve a namespace-qualified read: ``inputs.x``/``config.x``/``outputs.x``/``expose.x``/``fns.x``."""
        if namespace == "inputs":
            self._require_declared(namespace, name, self._input_names)
            return ast.Attribute(value=ast.Name("inputs", ctx=ast.Load()), attr=name, ctx=ast.Load())
        if namespace == "config":
            self._require_declared(namespace, name, self._config_names)
            return ast.Attribute(value=ast.Name("config", ctx=ast.Load()), attr=name, ctx=ast.Load())
        if namespace == "fns":
            self._require_declared(namespace, name, self._function_names)
            return ast.Attribute(value=ast.Name("fns", ctx=ast.Load()), attr=name, ctx=ast.Load())
        if namespace == "outputs":
            self._require_declared(namespace, name, self._output_names)
        else:  # "expose"
            self._require_declared(namespace, name, self._expose_names)
        # outputs/expose have no namespace object at the Python level — @define's
        # compute() only constructs Outputs(...)/Expose(...) at the return
        # statement, so a declared output/expose field is just the plain local
        # variable it was assigned to (see _compile_stmt's Assign/UnrolledAssign
        # handling, which uses the bare field name as the Python variable name).
        if name not in scope.local_names:
            if name in scope.ever_assigned_names:
                raise TwindexCompileError(
                    f"'{namespace}.{name}' is not definitely assigned at this point — it's only "
                    f"assigned on some branches of an if/elif/else, not all of them"
                )
            raise TwindexCompileError(f"'{namespace}.{name}' is read before being assigned")
        return ast.Name(name, ctx=ast.Load())

    def _resolve_assign_target(self, namespace: str | None, name: str) -> None:
        """Validate an assignment target; raises on misuse. Returns nothing — the Python variable is always *name*."""
        if namespace in ("inputs", "config", "fns"):
            raise TwindexCompileError(f"cannot assign to '{namespace}.{name}' — {namespace} is read-only")
        if namespace == "outputs":
            self._require_declared(namespace, name, self._output_names)
        elif namespace == "expose":
            self._require_declared(namespace, name, self._expose_names)
        elif namespace is None and name in self._declared_names:
            raise TwindexCompileError(
                f"{name!r} collides with a declared field — use 'outputs.{name}' or 'expose.{name}' "
                f"if that's what you mean, or rename this scratch local"
            )

    # -- expressions ------------------------------------------------------------

    def _compile_expr(self, expr: object, scope: _Scope) -> ast.expr:
        if isinstance(expr, bool):
            return ast.Constant(expr)
        if isinstance(expr, (int, float, str)):
            return ast.Constant(expr)
        if isinstance(expr, ir.NameRef):
            return self._resolve_name(expr.name, scope)
        if isinstance(expr, ir.Attr):
            return self._resolve_attr(expr.namespace, expr.name, scope)
        if isinstance(expr, ir.IndexExpr):
            base = (
                self._resolve_name(expr.name, scope)
                if expr.namespace is None
                else self._resolve_attr(expr.namespace, expr.name, scope)
            )
            key = expr.key
            if isinstance(key, int):
                key_node: ast.expr = ast.Constant(key)
            elif key in scope.loop_bindings:
                key_node = ast.Constant(scope.loop_bindings[key])
            elif key in scope.loop_vars:
                key_node = ast.Name(key, ctx=ast.Load())
            else:
                raise TwindexCompileError(f"{key!r} is not a bound loop variable in this context")
            return ast.Subscript(value=base, slice=key_node, ctx=ast.Load())
        if isinstance(expr, ir.UnaryOp):
            operand = self._compile_expr(expr.operand, scope)
            if expr.op == "not":
                op: ast.unaryop = ast.Not() if self._is_static(expr.operand, scope) else ast.Invert()
            else:
                op = ast.USub()
            return ast.UnaryOp(op=op, operand=operand)
        if isinstance(expr, ir.BinOp):
            return ast.BinOp(
                left=self._compile_expr(expr.left, scope),
                op=_BIN_OPS[expr.op],
                right=self._compile_expr(expr.right, scope),
            )
        if isinstance(expr, ir.BoolOp):
            values = [self._compile_expr(v, scope) for v in expr.values]
            if expr.op == "xor":
                # Unlike and/or/not, xor needs no bitwise/non-bitwise split: `^` always
                # dispatches straight to __xor__, never to __bool__ (neither bool nor
                # Index/Node need it to). and/or/not are split precisely because
                # Index/Node has no meaningful __bool__ (falls back to always-truthy),
                # so Python's real `and`/`or`/`not` would silently misbehave on them —
                # a failure mode `^` can't hit either way.
                node = values[0]
                for v in values[1:]:
                    node = ast.BinOp(left=node, op=ast.BitXor(), right=v)
                return node
            if not all(self._is_static(v, scope) for v in expr.values):
                # graph Node conditions need elementwise &/| (Node has no truthy __bool__);
                # left-fold since ast.BinOp is strictly binary, unlike ast.BoolOp.
                bitop: ast.operator = ast.BitAnd() if expr.op == "and" else ast.BitOr()
                node = values[0]
                for v in values[1:]:
                    node = ast.BinOp(left=node, op=bitop, right=v)
                return node
            boolop = ast.And() if expr.op == "and" else ast.Or()
            return ast.BoolOp(op=boolop, values=values)
        if isinstance(expr, ir.Compare):
            # Parenthesization is handled by ast.unparse() based on real operator
            # precedence, which is why this is safe even though & / | bind tighter
            # than comparisons in Python.
            return ast.Compare(
                left=self._compile_expr(expr.left, scope),
                ops=[_CMP_OPS[expr.op]],
                comparators=[self._compile_expr(expr.right, scope)],
            )
        if isinstance(expr, ir.FuncCall):
            self._needs_graph = True
            return ast.Call(
                func=ast.Attribute(value=ast.Name("graph", ctx=ast.Load()), attr=expr.func, ctx=ast.Load()),
                args=[self._compile_expr(expr.arg, scope)],
                keywords=[],
            )
        if isinstance(expr, ir.BinaryFuncCall):
            self._needs_graph = True
            return ast.Call(
                func=ast.Attribute(value=ast.Name("graph", ctx=ast.Load()), attr=expr.func, ctx=ast.Load()),
                args=[
                    self._compile_expr(expr.left, scope),
                    self._compile_expr(expr.right, scope),
                ],
                keywords=[],
            )
        if isinstance(expr, ir.SumFor):
            return self._compile_sum_for(expr, scope)
        if isinstance(expr, ir.PiecewiseExpr):
            return self._compile_piecewise(expr, scope)
        if isinstance(expr, ir.CallExpr):
            if expr.name not in self._function_names:
                raise TwindexCompileError(f"'call {expr.name}(...)' is not a declared function")
            self._needs_graph = True
            args = [ast.Constant(expr.name), *(self._compile_expr(a, scope) for a in expr.args)]
            return ast.Call(
                func=ast.Attribute(value=ast.Name("graph", ctx=ast.Load()), attr="function_call", ctx=ast.Load()),
                args=args,
                keywords=[],
            )
        if isinstance(expr, ir.MethodCall):
            return self._compile_method_call(expr, scope)
        if isinstance(expr, ir.Infinity):
            return ast.Call(func=ast.Name("float", ctx=ast.Load()), args=[ast.Constant("inf")], keywords=[])
        if isinstance(expr, ir.ListLit):
            return ast.List(elts=[self._compile_expr(item, scope) for item in expr.items], ctx=ast.Load())
        if isinstance(expr, ir.SubmoduleCall):
            return self._compile_submodule_call(expr, scope)
        if isinstance(expr, ir.SubmoduleAttr):
            return self._resolve_submodule_attr(expr, scope)
        # Every ir.Expr subtype has a case above; unreachable unless a new one is
        # added without a matching branch here.
        raise TwindexCompileError(f"unsupported expression node: {expr!r}")  # pragma: no cover

    def _compile_method_call(self, expr: ir.MethodCall, scope: _Scope) -> ast.expr:
        """Compile ``x.method(..., axis=axes.NAME)``, every argument passed by keyword.

        Keywords, not positions: ``Index.quantile(q, axis)`` and
        ``graph.Node.quantile(axis, q)`` (likewise ``shift``/``roll``/``diff``)
        order their parameters differently, and the operand may be either.
        """
        where = f"model {self.model.name!r}"
        if expr.axis is None:
            args = "q, " if expr.method == "quantile" else ""
            raise TwindexCompileError(
                f"{where}: .{expr.method}() needs the axis it works along, e.g. .{expr.method}({args}axis=axes.time)"
            )
        keywords = [ast.keyword(arg="q", value=self._compile_expr(a, scope)) for a in expr.args]
        keywords.append(ast.keyword(arg="axis", value=self._spaces.axis_ref(expr.axis, where)))
        return ast.Call(
            func=ast.Attribute(value=self._compile_expr(expr.value, scope), attr=expr.method, ctx=ast.Load()),
            args=[],
            keywords=keywords,
        )

    def _is_static(self, expr: object, scope: _Scope) -> bool:
        """Whether *expr* is known when the model is built: literals, ``config.*`` and loop variables only.

        Static operands of and/or/not compile to Python's ``and``/``or``/``not``; any operand reading
        an index (inputs, outputs, expose, locals, calls) makes them elementwise ``&``/``|``/``~``,
        since an index has no meaningful truth value and ``~`` on a Python bool is an integer.
        """
        if isinstance(expr, (bool, int, float, str, ir.Infinity)):
            return True
        if isinstance(expr, ir.Attr):
            return expr.namespace == "config"
        if isinstance(expr, ir.NameRef):
            return expr.name in scope.loop_bindings or expr.name in scope.loop_vars
        if isinstance(expr, ir.UnaryOp):
            return self._is_static(expr.operand, scope)
        if isinstance(expr, (ir.BinOp, ir.Compare)):
            return self._is_static(expr.left, scope) and self._is_static(expr.right, scope)
        if isinstance(expr, ir.BoolOp):
            return all(self._is_static(v, scope) for v in expr.values)
        return False

    def _compile_sum_for(self, expr: ir.SumFor, scope: _Scope) -> ast.expr:
        if expr.stop <= expr.start:
            raise TwindexCompileError(f"sum(... for {expr.var} in {expr.start}..{expr.stop}) is empty")
        terms = [self._compile_expr(expr.body, scope.with_binding(expr.var, i)) for i in range(expr.start, expr.stop)]
        node = terms[0]
        for term in terms[1:]:
            node = ast.BinOp(left=node, op=ast.Add(), right=term)
        return node

    def _compile_piecewise(self, expr: ir.PiecewiseExpr, scope: _Scope) -> ast.expr:
        self._needs_graph = True
        clauses: list[ast.expr] = [
            ast.Tuple(elts=[self._compile_expr(value, scope), self._compile_expr(cond, scope)], ctx=ast.Load())
            for value, cond in expr.clauses
        ]
        clauses.append(ast.Tuple(elts=[self._compile_expr(expr.default, scope), ast.Constant(True)], ctx=ast.Load()))
        return ast.Call(
            func=ast.Attribute(value=ast.Name("graph", ctx=ast.Load()), attr="piecewise", ctx=ast.Load()),
            args=clauses,
            keywords=[],
        )

    # -- composite submodule wiring -------------------------------------------------

    def _check_submodule_group(
        self, group: str, model_name: str, provided: set[str], declared: set[str], *, required: bool
    ) -> None:
        extra = sorted(provided - declared)
        if extra:
            raise TwindexCompileError(f"{model_name}({group}: {{...}}) does not declare field(s) {extra}")
        if required:
            missing = sorted(declared - provided)
            if missing:
                raise TwindexCompileError(f"{model_name}({group}: {{...}}) is missing required field(s) {missing}")

    def _compile_submodule_group_call(
        self,
        target_name: str,
        class_attr: str,
        bindings: tuple[tuple[str, ir.Expr], ...],
        scope: _Scope,
        fields: dict[str, ir.Field] | None = None,
    ) -> ast.expr:
        keywords = []
        for name, value in bindings:
            value_ast = self._compile_expr(value, scope)
            field = fields.get(name) if fields is not None else None
            if field is not None:
                value_ast = self._wrap_binding(name, field, value, value_ast, scope)
            keywords.append(ast.keyword(arg=name, value=value_ast))
        return ast.Call(
            func=ast.Attribute(value=ast.Name(target_name, ctx=ast.Load()), attr=class_attr, ctx=ast.Load()),
            args=[],
            keywords=keywords,
        )

    def _wrap_binding(self, name: str, field: ir.Field, value: ir.Expr, value_ast: ast.expr, scope: _Scope) -> ast.expr:
        """Wrap a computed input binding in the target field's class, as an assignment to that field would be.

        A value known when the model is built (a literal, ``config.*`` arithmetic) becomes the field's
        constant class, so it is not an overridable parameter. A field read (``inputs.x``,
        ``sub.outputs.y``) is already an index and passes through; so does any binding to a list field,
        or to a ``Distribution``/``Const``/``Categorical`` field, which receive values built outside
        the formula language.
        """
        if isinstance(value, (ir.Attr, ir.SubmoduleAttr)) or field.size is not None:
            return value_ast
        kind, axes = (
            _TIME_SHORTHAND[field.type]
            if field.axes is None and field.type in _TIME_SHORTHAND
            else (field.type, field.axes)
        )
        if kind != "Index":
            return value_ast
        ctor = self._ctor_for("Const" if self._is_static(value, scope) else "Index", axes, name)
        self._used_ctors.add(ctor)
        return ast.Call(func=ast.Name(ctor, ctx=ast.Load()), args=[ast.Constant(name), value_ast], keywords=[])

    def _compile_submodule_call(self, expr: ir.SubmoduleCall, scope: _Scope) -> ast.expr:
        """Compile ``SubModel(inputs: {...}, config: {...}, fns: {...})``, validated against *target*'s own shape."""
        target = self.known_models.get(expr.model_name)
        if target is None:
            raise TwindexCompileError(
                f"model {expr.model_name!r} is not defined — a submodule must be defined earlier "
                f"in the same file (or compilation unit), never later"
            )
        keywords = []

        self._check_submodule_group(
            "inputs", expr.model_name, {n for n, _ in expr.inputs}, {f.name for f in target.inputs}, required=True
        )
        keywords.append(
            ast.keyword(
                arg="inputs",
                value=self._compile_submodule_group_call(
                    expr.model_name, "Inputs", expr.inputs, scope, fields={f.name: f for f in target.inputs}
                ),
            )
        )

        if expr.config and not target.config:
            raise TwindexCompileError(f"model {expr.model_name!r} does not declare a config: block")
        if target.config:
            self._check_submodule_group(
                "config", expr.model_name, {n for n, _ in expr.config}, {f.name for f in target.config}, required=False
            )
            keywords.append(
                ast.keyword(
                    arg="config",
                    value=self._compile_submodule_group_call(expr.model_name, "Config", expr.config, scope),
                )
            )

        if expr.fns and not target.functions:
            raise TwindexCompileError(f"model {expr.model_name!r} does not declare a functions: block")
        if target.functions:
            self._check_submodule_group(
                "fns", expr.model_name, {n for n, _ in expr.fns}, set(target.functions), required=True
            )
            keywords.append(
                ast.keyword(
                    arg="fns", value=self._compile_submodule_group_call(expr.model_name, "Functions", expr.fns, scope)
                )
            )

        return ast.Call(func=ast.Name(expr.model_name, ctx=ast.Load()), args=[], keywords=keywords)

    def _resolve_submodule_attr(self, expr: ir.SubmoduleAttr, scope: _Scope) -> ast.expr:
        """Resolve ``sub.outputs.x`` / ``sub.expose.x``.

        Validated against every submodule type *var* could be bound to at this point:
        usually just one, but more than one if an enclosing ``if``/``else`` assigned different
        submodule types to the same local and this read sits after the branches merge back
        together — the field must be declared on all of them, not just whichever type happens
        to be recorded.
        """
        candidates = scope.submodule_types.get(expr.var)
        if not candidates:
            if expr.var in scope.ever_submodule_names:
                raise TwindexCompileError(
                    f"{expr.var!r} is not a submodule instance at this point — it's only bound to "
                    f"one on some branches of an if/elif/else, not all of them"
                )
            raise TwindexCompileError(f"{expr.var!r} is not a submodule instance")
        label = _NAMESPACE_LABEL[expr.namespace]

        def _declared_names(model_name: str) -> set[str]:
            target = self.known_models[model_name]
            fields = target.outputs if expr.namespace == "outputs" else target.expose
            return {f.name for f in fields}

        missing = [name for name in sorted(candidates) if expr.name not in _declared_names(name)]
        if missing:
            if len(candidates) == 1:
                raise TwindexCompileError(
                    f"'{expr.var}.{expr.namespace}.{expr.name}' is not a declared {label} field of {missing[0]}"
                )
            raise TwindexCompileError(
                f"'{expr.var}.{expr.namespace}.{expr.name}' is not a declared {label} field of {missing} — "
                f"{expr.var!r} may be bound to any of {sorted(candidates)} depending on which branch ran"
            )
        return ast.Attribute(
            value=ast.Attribute(value=ast.Name(expr.var, ctx=ast.Load()), attr=expr.namespace, ctx=ast.Load()),
            attr=expr.name,
            ctx=ast.Load(),
        )

    # -- compute() statements --------------------------------------------------------

    def _ctor_for(self, kind: str, axes: tuple[str, ...] | None, name: str) -> str:
        """Return the class a field of type ``kind`` (``kind<axes>`` when *axes* is given) compiles to."""
        if axes is None and kind in _TIME_SHORTHAND:
            kind, axes = _TIME_SHORTHAND[kind]
        if axes is None:
            return _TYPE_CTOR[kind]
        return self._spaces.ctor(kind, axes, f"model {self.model.name!r}, field {name!r}")

    def _wrap_ctor_for(self, name: str, inline_type: str | None, inline_axes: tuple[str, ...] | None) -> str | None:
        if inline_type is not None:
            return self._ctor_for(inline_type, inline_axes, name)
        field = self._field_type.get(name)
        if field is not None:
            return self._ctor_for(field.type, field.axes, name)
        return None

    def _unrolled_element_ctor(self, stmt: ir.UnrolledAssign) -> str:
        """Return the class each element of an unrolled assignment is wrapped in: the list field's own type."""
        field = self._field_type.get(stmt.name)
        if field is None:  # a scratch local
            return "Index"
        target = f"'{stmt.namespace}.{stmt.name}'"
        if field.size is None:
            raise TwindexCompileError(
                f"model {self.model.name!r}: {target} is a single {_type_text(field)}, not a list; "
                f"assign it with '{stmt.namespace}.{stmt.name} = ...'"
            )
        count = stmt.stop - stmt.start
        if count != field.size:
            raise TwindexCompileError(
                f"model {self.model.name!r}: {target} is a list of {field.size} ({_type_text(field)}), "
                f"but {stmt.start}..{stmt.stop} assigns {count} elements"
            )
        return self._ctor_for(field.type, field.axes, stmt.name)

    def _compile_stmt(self, stmt: ir.Stmt, scope: _Scope) -> ast.stmt:
        if isinstance(stmt, ir.Assign):
            self._resolve_assign_target(stmt.namespace, stmt.name)
            value_ast = self._compile_expr(stmt.value, scope)
            if isinstance(stmt.value, ir.SubmoduleCall):
                scope.submodule_types[stmt.name] = frozenset({stmt.value.model_name})
                scope.ever_submodule_names.add(stmt.name)
            field = self._field_type.get(stmt.name) if stmt.type is None else None
            if field is not None and field.size is not None:
                raise TwindexCompileError(
                    f"model {self.model.name!r}: '{stmt.namespace}.{stmt.name}' is a list of {field.size} "
                    f"({_type_text(field)}); assign its elements with "
                    f"'{stmt.namespace}.{stmt.name}[i] = ... for i in 0..{field.size}'"
                )
            ctor = self._wrap_ctor_for(stmt.name, stmt.type, stmt.axes)
            if ctor is not None:
                self._used_ctors.add(ctor)
                rhs: ast.expr = ast.Call(
                    func=ast.Name(ctor, ctx=ast.Load()), args=[ast.Constant(stmt.name), value_ast], keywords=[]
                )
            else:
                rhs = value_ast
            scope.local_names.add(stmt.name)
            scope.ever_assigned_names.add(stmt.name)
            return ast.Assign(targets=[ast.Name(stmt.name, ctx=ast.Store())], value=rhs)
        if isinstance(stmt, ir.UnrolledAssign):
            self._resolve_assign_target(stmt.namespace, stmt.name)
            elt_ctor = self._unrolled_element_ctor(stmt)
            self._used_ctors.add(elt_ctor)
            sub_scope = scope.with_loop_var(stmt.var)
            elt_value = self._compile_expr(stmt.value, sub_scope)
            label = ast.JoinedStr(
                values=[
                    ast.Constant(f"{stmt.name}_"),
                    ast.FormattedValue(value=ast.Name(stmt.var, ctx=ast.Load()), conversion=-1),
                ]
            )
            wrapped = ast.Call(func=ast.Name(elt_ctor, ctx=ast.Load()), args=[label, elt_value], keywords=[])
            comp = ast.ListComp(
                elt=wrapped,
                generators=[
                    ast.comprehension(
                        target=ast.Name(stmt.var, ctx=ast.Store()),
                        iter=ast.Call(
                            func=ast.Name("range", ctx=ast.Load()),
                            args=[ast.Constant(stmt.start), ast.Constant(stmt.stop)],
                            keywords=[],
                        ),
                        ifs=[],
                        is_async=0,
                    )
                ],
            )
            scope.local_names.add(stmt.name)
            scope.ever_assigned_names.add(stmt.name)
            return ast.Assign(targets=[ast.Name(stmt.name, ctx=ast.Store())], value=comp)
        if isinstance(stmt, ir.If):
            if not self._is_static(stmt.cond, scope):
                raise TwindexCompileError(
                    f"model {self.model.name!r}: an 'if' condition is decided when the model is built, so it "
                    f"can only read config fields and literals; use piecewise(...) for a condition on values"
                )
            test = self._compile_expr(stmt.cond, scope)
            # Each branch starts from the same pre-if bindings but is compiled against its own
            # independent copy of local_names/submodule_types, so a name assigned in one arm isn't
            # visible while compiling the other — the two can never both run. Past the if, a name
            # (scratch local, or output/expose field, since both live in local_names) is definitely
            # assigned only if *every* arm assigned it — one bound only in one arm (e.g. an `if` with
            # no `else`, or an `elif` chain with no final `else`) might not be assigned on the other
            # path — a real UnboundLocalError at runtime — so it's dropped from local_names entirely
            # rather than kept on the strength of one arm. Same treatment, same reasoning, for
            # submodule_types: a local both arms agree is a submodule instance keeps the union of
            # their candidate types (validated per-field by _resolve_submodule_attr); one only some
            # arms treat as a submodule is dropped from submodule_types too, even if it survives in
            # local_names as an ordinarily-typed value — nothing here checks *what* a name that
            # survives in local_names is used consistently as, only that it's bound at all.
            then_scope = scope.with_isolated_branch_scope()
            then_body = [self._compile_stmt(s, then_scope) for s in stmt.then] or [ast.Pass()]
            orelse_scope = scope.with_isolated_branch_scope()
            orelse_body = [self._compile_stmt(s, orelse_scope) for s in stmt.orelse] if stmt.orelse else []

            merged_locals = then_scope.local_names & orelse_scope.local_names
            scope.local_names.clear()
            scope.local_names.update(merged_locals)

            merged_keys = then_scope.submodule_types.keys() & orelse_scope.submodule_types.keys()
            merged_types = {k: then_scope.submodule_types[k] | orelse_scope.submodule_types[k] for k in merged_keys}
            scope.submodule_types.clear()
            scope.submodule_types.update(merged_types)

            return ast.If(test=test, body=then_body, orelse=orelse_body)
        # Every ir.Stmt subtype has a case above; unreachable unless a new one is
        # added without a matching branch here.
        raise TwindexCompileError(f"unsupported statement node: {stmt!r}")  # pragma: no cover

    # -- inner @inputs/@outputs/@expose/@config/@functions classes ------------------

    def _field_classdef(self, class_name: str, decorator: str, fields: tuple[ir.Field, ...]) -> ast.ClassDef:
        body: list[ast.stmt] = []
        for f in fields:
            ctor = self._ctor_for(f.type, f.axes, f.name)
            self._used_ctors.add(ctor)
            annotation: ast.expr
            if f.size is not None:
                annotation = ast.Subscript(
                    value=ast.Name("list", ctx=ast.Load()), slice=ast.Name(ctor, ctx=ast.Load()), ctx=ast.Load()
                )
            else:
                annotation = ast.Name(ctor, ctx=ast.Load())
            body.append(
                ast.AnnAssign(target=ast.Name(f.name, ctx=ast.Store()), annotation=annotation, value=None, simple=1)
            )
        return ast.ClassDef(
            name=class_name,
            bases=[],
            keywords=[],
            body=body or [ast.Pass()],
            decorator_list=[ast.Name(decorator, ctx=ast.Load())],
            type_params=[],
        )

    def _config_classdef(self) -> ast.ClassDef:
        body: list[ast.stmt] = []
        for f in self.model.config:
            annotation = ast.Name(_SCALAR_ANNOTATION[f.type], ctx=ast.Load())
            body.append(
                ast.AnnAssign(
                    target=ast.Name(f.name, ctx=ast.Store()),
                    annotation=annotation,
                    value=ast.Constant(f.default),
                    simple=1,
                )
            )
        return ast.ClassDef(
            name="Config",
            bases=[],
            keywords=[],
            body=body or [ast.Pass()],
            decorator_list=[ast.Name("config", ctx=ast.Load())],
            type_params=[],
        )

    def _functions_classdef(self) -> ast.ClassDef:
        body: list[ast.stmt] = [
            ast.AnnAssign(
                target=ast.Name(name, ctx=ast.Store()),
                annotation=ast.Name("Functor", ctx=ast.Load()),
                value=None,
                simple=1,
            )
            for name in self.model.functions
        ]
        return ast.ClassDef(
            name="Functions",
            bases=[],
            keywords=[],
            body=body or [ast.Pass()],
            # extra="forbid": Twindex's `functions:` block is exhaustive by
            # construction, so a functor name absent from it should never be
            # silently accepted at construction time.
            decorator_list=[
                ast.Call(
                    func=ast.Name("functions", ctx=ast.Load()),
                    args=[],
                    keywords=[ast.keyword(arg="extra", value=ast.Constant("forbid"))],
                )
            ],
            type_params=[],
        )

    # -- compute() ----------------------------------------------------------------

    def _compute_funcdef(self) -> ast.FunctionDef:
        model = self.model
        scope = _Scope(local_names=set())
        stmts = [self._compile_stmt(s, scope) for s in model.compute]

        for f in (*model.outputs, *model.expose):
            if f.name not in scope.local_names:
                if f.name in scope.ever_assigned_names:
                    raise TwindexCompileError(
                        f"output/expose field {f.name!r} is not definitely assigned — it's only "
                        f"assigned on some branches of an if/elif/else, not all of them"
                    )
                raise TwindexCompileError(f"output/expose field {f.name!r} is never assigned in compute")

        outputs_call = ast.Call(
            func=ast.Attribute(value=ast.Name(model.name, ctx=ast.Load()), attr="Outputs", ctx=ast.Load()),
            args=[],
            keywords=[ast.keyword(arg=f.name, value=ast.Name(f.name, ctx=ast.Load())) for f in model.outputs],
        )
        if model.expose:
            expose_call = ast.Call(
                func=ast.Attribute(value=ast.Name(model.name, ctx=ast.Load()), attr="Expose", ctx=ast.Load()),
                args=[],
                keywords=[ast.keyword(arg=f.name, value=ast.Name(f.name, ctx=ast.Load())) for f in model.expose],
            )
            stmts.append(ast.Return(value=ast.Tuple(elts=[outputs_call, expose_call], ctx=ast.Load())))
            returns: ast.expr = ast.Subscript(
                value=ast.Name("tuple", ctx=ast.Load()),
                slice=ast.Tuple(
                    elts=[ast.Name("Outputs", ctx=ast.Load()), ast.Name("Expose", ctx=ast.Load())], ctx=ast.Load()
                ),
                ctx=ast.Load(),
            )
        else:
            stmts.append(ast.Return(value=outputs_call))
            returns = ast.Name("Outputs", ctx=ast.Load())

        args = [ast.arg(arg="self"), ast.arg(arg="inputs", annotation=ast.Name("Inputs", ctx=ast.Load()))]
        kwonlyargs: list[ast.arg] = []
        kw_defaults: list[ast.expr | None] = []
        if model.functions:
            kwonlyargs.append(ast.arg(arg="fns", annotation=ast.Name("Functions", ctx=ast.Load())))
            kw_defaults.append(None)
        if model.config:
            kwonlyargs.append(ast.arg(arg="config", annotation=ast.Name("Config", ctx=ast.Load())))
            kw_defaults.append(None)
        arguments = ast.arguments(
            posonlyargs=[],
            args=args,
            vararg=None,
            kwonlyargs=kwonlyargs,
            kw_defaults=kw_defaults,
            kwarg=None,
            defaults=[],
        )
        return ast.FunctionDef(
            name="compute", args=arguments, body=stmts, decorator_list=[], returns=returns, type_params=[]
        )

    # -- top level ------------------------------------------------------------------

    def build_classdef(self) -> ast.ClassDef:
        model = self.model
        class_body: list[ast.stmt] = [self._field_classdef("Inputs", "inputs", model.inputs)]
        class_body.append(self._field_classdef("Outputs", "outputs", model.outputs))
        if model.expose:
            class_body.append(self._field_classdef("Expose", "expose", model.expose))
        if model.config:
            class_body.append(self._config_classdef())
        if model.functions:
            class_body.append(self._functions_classdef())
        class_body.append(self._compute_funcdef())  # populates self._used_ctors/self._needs_graph

        return ast.ClassDef(
            name=model.name,
            bases=[ast.Name("Model", ctx=ast.Load())],
            keywords=[],
            body=class_body,
            decorator_list=[
                ast.Call(func=ast.Name("define", ctx=ast.Load()), args=[ast.Constant(model.name)], keywords=[])
            ],
            type_params=[],
        )

    def dt_model_import_names(self) -> set[str]:
        """Names to import from ``civic_digital_twins.dt_model`` for this model's class body.

        Call only after :meth:`build_classdef` — relies on ``self._used_ctors``,
        populated as a side effect of compiling ``compute()``.
        """
        model = self.model
        names = {"Model", "define", "inputs", "outputs", *(self._used_ctors & _DT_MODEL_CTORS)}
        if model.expose:
            names.add("expose")
        if model.config:
            names.add("config")
        if model.functions:
            names.add("functions")
            names.add("Functor")
        return names


def _format_with_ruff(source: str) -> str:
    proc = subprocess.run(["ruff", "format", "-"], input=source, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        # codegen only ever builds syntactically valid ast trees; unreachable
        # without a codegen bug producing malformed source.
        raise TwindexCompileError(f"ruff format failed on generated source:\n{proc.stderr}")  # pragma: no cover
    return proc.stdout


_AXIS_TYPE_CTOR = {"Set": "SetType", "Sequence": "SequenceType", "Time": "TimeType", "Space": "SpaceType"}
# Python names the generated module may import from dt_model, which no declaration may rebind.
_RESERVED_MODULE_NAMES = frozenset({"TIME_AXIS", "DomainAxis", "named_shape", *_DT_MODEL_CTORS})


def _axis_variable(name: str) -> str:
    """Return the module-level Python name an axis declared as *name* compiles to (``zone`` -> ``ZONE_AXIS``)."""
    return f"{name.upper()}_AXIS"


def _axis_param_value(value: ir.AxisParam, used: set[str]) -> ast.expr:
    """Compile one axis parameter value, recording any ``dt_model`` name it needs in *used*."""
    if isinstance(value, tuple):
        return ast.Tuple(elts=[ast.Constant(label) for label in value], ctx=ast.Load())
    if isinstance(value, ir.Boundary):
        used.add(value.kind)
        if value.kind == "Reflect":  # a ready-made instance, Neumann(0.0)
            return ast.Name(id="Reflect", ctx=ast.Load())
        args: list[ast.expr] = [] if value.value is None else [ast.Constant(value.value)]
        return ast.Call(func=ast.Name(id=value.kind, ctx=ast.Load()), args=args, keywords=[])
    return ast.Constant(value)


def _axis_assign(axis: ir.AxisDef, used: set[str]) -> ast.stmt:
    """Compile ``axis zone: Set(...)`` to ``ZONE_AXIS = DomainAxis("zone", type=SetType(...))``."""
    type_ctor = _AXIS_TYPE_CTOR[axis.type]
    used |= {"DomainAxis", type_ctor}
    axis_type = ast.Call(
        func=ast.Name(id=type_ctor, ctx=ast.Load()),
        args=[],
        keywords=[ast.keyword(arg=name, value=_axis_param_value(value, used)) for name, value in axis.params],
    )
    return ast.Assign(
        targets=[ast.Name(id=_axis_variable(axis.name), ctx=ast.Store())],
        value=ast.Call(
            func=ast.Name(id="DomainAxis", ctx=ast.Load()),
            args=[ast.Constant(axis.name)],
            keywords=[ast.keyword(arg="type", value=axis_type)],
        ),
    )


def _check_module_names(decls: tuple[ir.TopDecl, ...]) -> None:
    """Raise :class:`TwindexCompileError` if two declarations would bind the same module-level Python name."""
    bound: dict[str, str] = {name: "a built-in name" for name in _RESERVED_MODULE_NAMES}
    for decl in decls:
        if isinstance(decl, ir.AxisDef) and decl.name == "time":
            bound["TIME_AXIS"] = "axis 'time'"  # the unit's refined time axis replaces dt_model's TIME_AXIS
            continue
        if isinstance(decl, ir.AxisDef):
            py_names, what = (_axis_variable(decl.name),), f"axis {decl.name!r}"
        elif isinstance(decl, ir.ShapeDef):
            py_names, what = _shape_variables(decl.name), f"shape {decl.name!r}"
        else:
            py_names, what = (decl.name,), f"model {decl.name!r}"
        for py_name in py_names:
            if py_name in bound:
                raise TwindexCompileError(
                    f"{what} compiles to the Python name {py_name!r}, already used by {bound[py_name]}"
                )
            bound[py_name] = what


def generate(decls: tuple[ir.TopDecl, ...]) -> str:
    """Compile a compilation unit's declarations into one ``ruff format``-ted Python module.

    Declarations compile in order, each seeing only the ones before it — the
    same file (or list of files) is the whole compilation unit, so a
    submodule reference (``SubModel(...)`` in ``compute:``) resolves to an
    ordinary same-module class reference, no import needed. Each axis
    becomes a module-level ``DomainAxis`` (see :func:`_axis_variable`), and
    each shape its ``named_shape(...)`` classes (see :class:`_Spaces`), which
    code building the models' inputs can import alongside the models.
    """
    _check_module_names(decls)
    known_models: dict[str, ir.ModelDef] = {}
    spaces = _Spaces()
    module_decls: list[ast.stmt] = []
    dt_model_names: set[str] = set()
    needs_graph = False
    for decl in decls:
        if isinstance(decl, ir.AxisDef):
            spaces.declare_axis(decl.name)
            module_decls.append(_axis_assign(decl, dt_model_names))
            continue
        if isinstance(decl, ir.ShapeDef):
            module_decls.append(spaces.declare_shape(decl))
            continue
        codegen = _Codegen(decl, known_models, spaces)
        classdef = codegen.build_classdef()
        module_decls.extend(spaces.take_pending())  # derived shapes this model needs, defined just before it
        module_decls.append(classdef)
        dt_model_names |= codegen.dt_model_import_names()
        needs_graph = needs_graph or codegen.needs_graph
        known_models[decl.name] = decl
    dt_model_names |= spaces.dt_model_names

    module_body: list[ast.stmt] = [
        ast.ImportFrom(
            module="civic_digital_twins.dt_model",
            names=[ast.alias(name=n, asname=None) for n in sorted(dt_model_names)],
            level=0,
        )
    ]
    if needs_graph:
        module_body.append(
            ast.ImportFrom(
                module="civic_digital_twins.dt_model.engine.frontend",
                names=[ast.alias(name="graph", asname=None)],
                level=0,
            )
        )
    module_body.extend(module_decls)

    module = ast.Module(body=module_body, type_ignores=[])
    ast.fix_missing_locations(module)
    return _format_with_ruff(ast.unparse(module))
