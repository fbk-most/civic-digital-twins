"""Tests for the civic_digital_twins.dt_model.engine.frontend.graph module."""

# SPDX-License-Identifier: Apache-2.0

import dataclasses
import subprocess
import textwrap
from collections.abc import Iterable

import numpy as np
import pytest

from civic_digital_twins.dt_model.axes import (
    DOMAIN,
    TIME_AXIS,
    Axis,
    DomainAxis,
    Reflect,
    SequenceType,
    SetType,
    SpaceType,
    TimeType,
)
from civic_digital_twins.dt_model.engine import compileflags
from civic_digital_twins.dt_model.engine.frontend import graph


def test_basic_node_creation():
    """Test basic node creation and properties."""
    # Test constants
    c1 = graph.constant(1.0, name="c1")
    assert c1.value == 1.0
    assert c1.name == "c1"

    # Test placeholders
    p1 = graph.placeholder("x", 1.0)
    assert p1.name == "x"
    assert p1.default_value == 1.0

    p2 = graph.placeholder("y")
    assert p2.name == "y"
    assert p2.default_value is None


def test_node_identity():
    """Test that nodes maintain proper identity."""
    a = graph.constant(1.0)
    b = graph.constant(1.0)
    assert hash(a) != hash(b)
    assert a is not b

    # Test identity preservation in operations
    c = graph.add(a, b)
    assert c.left is a
    assert c.right is b


def test_debug_flags():
    """Test debug operation flags."""
    a = graph.constant(1.0)

    # Test tracepoint
    traced = graph.tracepoint(a)
    assert traced.flags & compileflags.TRACE
    assert traced is a  # Should return same node

    # Test breakpoint
    broken = graph.breakpoint(a)
    assert broken.flags & compileflags.BREAK
    assert broken.flags & compileflags.TRACE
    assert broken is a  # Should return same node


def test_complex_arithmetic_graph():
    """Test building a complex arithmetic computation graph."""
    # Build ((a + b) * c)^2 + exp(d)
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    c = graph.placeholder("c")
    d = graph.placeholder("d")

    add_ab = graph.add(a, b)
    mult_c = graph.multiply(add_ab, c)
    square = graph.power(mult_c, graph.constant(2.0))
    exp_d = graph.exp(d)
    result = graph.add(square, exp_d)

    # Verify structure
    assert result.left is square
    assert result.right is exp_d
    assert square.left is mult_c
    assert isinstance(square.right, graph.constant)
    assert square.right.value == 2.0
    assert mult_c.left is add_ab
    assert mult_c.right is c
    assert add_ab.left is a
    assert add_ab.right is b


def test_complex_conditional_graph():
    """Test building a complex conditional computation graph."""
    # Build a multi-clause conditional expression
    x = graph.placeholder("x")
    y = graph.placeholder("y")

    cond1 = graph.less(x, graph.constant(0.0))
    cond2 = graph.greater(x, graph.constant(1.0))

    val1 = graph.multiply(y, graph.constant(-1.0))
    val2 = graph.exp(y)
    default = y

    result = graph.multi_clause_where([(cond1, val1), (cond2, val2)], default)

    # Verify structure
    assert len(result.clauses) == 2
    assert result.clauses[0][0] is cond1
    assert result.clauses[0][1] is val1
    assert result.clauses[1][0] is cond2
    assert result.clauses[1][1] is val2
    assert result.default_value is default


def test_reduction_graph():
    """Test building a graph with reduction operations."""
    x = graph.placeholder("x")
    y = graph.placeholder("y")

    time_axis = Axis("time", DOMAIN)
    batch_axis = Axis("batch", DOMAIN)

    prod = graph.multiply(x, y)
    sum_t = graph.project_using_sum(prod, axis=time_axis)
    result = graph.project_using_mean(sum_t, axis=batch_axis)

    # Verify structure
    assert result.node is sum_t
    assert result.axis == batch_axis
    assert sum_t.node is prod
    assert sum_t.axis == time_axis
    assert prod.left is x
    assert prod.right is y


def test_name_propagation():
    """Test name handling across operations."""
    # Test explicit naming
    a = graph.placeholder("input_a", 1.0)
    b = graph.constant(2.0, name="const_b")
    c = graph.add(a, b)

    assert a.name == "input_a"
    assert b.name == "const_b"
    assert c.name == ""  # Operations don't get automatic names


def test_name_uniqueness():
    """Test that nodes with same names remain distinct."""
    a1 = graph.placeholder("x", 1.0)
    a2 = graph.placeholder("x", 2.0)

    assert a1.name == a2.name == "x"
    assert a1 is not a2
    assert hash(a1) != hash(a2)


def test_debug_operations_name_preservation():
    """Test that debug operations preserve names."""
    a = graph.placeholder("debug_node", 1.0)

    traced = graph.tracepoint(a)
    assert traced.name == "debug_node"
    assert traced is a

    breakpointed = graph.breakpoint(traced)
    assert breakpointed.name == "debug_node"
    assert breakpointed is a


def test_where_operation():
    """Test the where operation."""
    condition = graph.placeholder("condition")
    then = graph.constant(1.0)
    otherwise = graph.constant(0.0)

    result = graph.where(condition, then, otherwise)

    assert result.condition is condition
    assert result.then is then
    assert result.otherwise is otherwise


def test_node_id_generation():
    """Test that nodes receive unique, incrementing IDs."""
    # Create multiple nodes of different types
    nodes = [
        graph.Node(),
        graph.constant(1.0),
        graph.placeholder("x"),
        graph.Node(),
    ]

    # Check that IDs exist and are unique
    ids = [node.id for node in nodes]
    assert len(set(ids)) == len(ids)  # All IDs should be unique

    # Verify IDs are increasing
    for i in range(1, len(ids)):
        assert ids[i] > ids[i - 1]


def test_node_id_persistence():
    """Test that node IDs remain stable across operations."""
    a = graph.placeholder("a")
    id_a = a.id

    # Perform operations that use the node
    traced_a = graph.tracepoint(a)

    # Verify node identity is preserved and ID remains the same
    assert traced_a is a
    assert traced_a.id == id_a


def test_binary_op_node_ids():
    """Test that binary operation nodes get unique IDs."""
    a = graph.placeholder("a")
    b = graph.placeholder("b")

    op1 = graph.add(a, b)
    op2 = graph.subtract(a, b)

    assert hasattr(op1, "id")
    assert hasattr(op2, "id")
    assert op1.id != op2.id
    assert op1.id != a.id
    assert op1.id != b.id


def test_infix_arithmetic_operations():
    """Test infix arithmetic operations between nodes."""
    a = graph.placeholder("a")
    b = graph.placeholder("b")

    # Test operator overloading
    add1 = a + b
    assert isinstance(add1, graph.add)
    assert add1.left is a
    assert add1.right is b

    # Test scalar operations
    add2 = a + 2.0
    assert isinstance(add2, graph.add)
    assert add2.left is a
    assert isinstance(add2.right, graph.constant)
    assert add2.right.value == 2.0

    # Test reverse operations
    add3 = 2.0 + a
    assert isinstance(add3, graph.add)
    assert isinstance(add3.left, graph.constant)
    assert add3.left.value == 2.0
    assert add3.right is a

    # Test other arithmetic operations
    sub = a - b
    assert isinstance(sub, graph.subtract)
    assert sub.left is a
    assert sub.right is b

    mul = a * b
    assert isinstance(mul, graph.multiply)
    assert mul.left is a
    assert mul.right is b

    div = a / b
    assert isinstance(div, graph.divide)
    assert div.left is a
    assert div.right is b

    pw = a**b
    assert isinstance(pw, graph.power)
    assert pw.left is a
    assert pw.right is b

    pw_scalar = a**2.0
    assert isinstance(pw_scalar, graph.power)
    assert pw_scalar.left is a
    assert isinstance(pw_scalar.right, graph.constant)
    assert pw_scalar.right.value == 2.0

    rpw = 2.0**a
    assert isinstance(rpw, graph.power)
    assert isinstance(rpw.left, graph.constant)
    assert rpw.left.value == 2.0
    assert rpw.right is a


def test_infix_comparison_operations():
    """Test infix comparison operations between nodes."""
    a = graph.placeholder("a")
    b = graph.placeholder("b")

    # Test all comparison operators
    eq = a == b
    assert isinstance(eq, graph.equal)
    assert eq.left is a
    assert eq.right is b

    ne = a != b
    assert isinstance(ne, graph.not_equal)
    assert ne.left is a
    assert ne.right is b

    lt = a < b
    assert isinstance(lt, graph.less)
    assert lt.left is a
    assert lt.right is b

    le = a <= b
    assert isinstance(le, graph.less_equal)
    assert le.left is a
    assert le.right is b

    gt = a > b
    assert isinstance(gt, graph.greater)
    assert gt.left is a
    assert gt.right is b

    ge = a >= b
    assert isinstance(ge, graph.greater_equal)
    assert ge.left is a
    assert ge.right is b


def test_infix_logical_operations():
    """Test infix logical operations between nodes."""
    a = graph.placeholder("a")
    b = graph.placeholder("b")

    # Test logical operators
    and_op = a & b
    assert isinstance(and_op, graph.logical_and)
    assert and_op.left is a
    assert and_op.right is b

    or_op = a | b
    assert isinstance(or_op, graph.logical_or)
    assert or_op.left is a
    assert or_op.right is b

    xor_op = a ^ b
    assert isinstance(xor_op, graph.logical_xor)
    assert xor_op.left is a
    assert xor_op.right is b

    not_op = ~a
    assert isinstance(not_op, graph.logical_not)
    assert not_op.node is a


def test_infix_reverse_operations():
    """Test reverse infix operations with scalar values."""
    a = graph.placeholder("a")

    # Test reverse operations with scalars
    rsub = 2.0 - a
    assert isinstance(rsub, graph.subtract)
    assert isinstance(rsub.left, graph.constant)
    assert rsub.left.value == 2.0
    assert rsub.right is a

    rmul = 2.0 * a
    assert isinstance(rmul, graph.multiply)
    assert isinstance(rmul.left, graph.constant)
    assert rmul.left.value == 2.0
    assert rmul.right is a

    rdiv = 2.0 / a
    assert isinstance(rdiv, graph.divide)
    assert isinstance(rdiv.left, graph.constant)
    assert rdiv.left.value == 2.0
    assert rdiv.right is a

    # Test reverse logical operations
    rand = True & a
    assert isinstance(rand, graph.logical_and)
    assert isinstance(rand.left, graph.constant)
    assert rand.left.value is True
    assert rand.right is a

    ror = True | a
    assert isinstance(ror, graph.logical_or)
    assert isinstance(ror.left, graph.constant)
    assert ror.left.value is True
    assert ror.right is a

    rxor = True ^ a
    assert isinstance(rxor, graph.logical_xor)
    assert isinstance(rxor.left, graph.constant)
    assert rxor.left.value is True
    assert rxor.right is a


def test_complex_infix_expressions():
    """Test complex expressions using infix operations."""
    a = graph.placeholder("a")
    b = graph.placeholder("b")
    c = graph.placeholder("c")

    # Test complex expression: (a + b) * (c - 2.0)
    expr = (a + b) * (c - 2.0)

    assert isinstance(expr, graph.multiply)
    assert isinstance(expr.left, graph.add)
    assert expr.left.left is a
    assert expr.left.right is b
    assert isinstance(expr.right, graph.subtract)
    assert expr.right.left is c
    assert isinstance(expr.right.right, graph.constant)
    assert expr.right.right.value == 2.0

    # Test complex logical expression: (a & b) | (~c)
    logical_expr = (a & b) | (~c)

    assert isinstance(logical_expr, graph.logical_or)
    assert isinstance(logical_expr.left, graph.logical_and)
    assert logical_expr.left.left is a
    assert logical_expr.left.right is b
    assert isinstance(logical_expr.right, graph.logical_not)
    assert logical_expr.right.node is c


def test_ensure_node_function():
    """Test the ensure_node function that converts scalars to constants."""
    # Test with node input
    node = graph.placeholder("test")
    result = graph.ensure_node(node)
    assert result is node  # Should return the same node

    # Test with scalar inputs
    result_float = graph.ensure_node(3.14)
    assert isinstance(result_float, graph.constant)
    assert result_float.value == 3.14

    result_int = graph.ensure_node(42)
    assert isinstance(result_int, graph.constant)
    assert result_int.value == 42

    result_bool = graph.ensure_node(True)
    assert isinstance(result_bool, graph.constant)
    assert result_bool.value is True


def test_static_type_checking_success(tmp_path):
    """Test type-checking is okay on success."""
    test_file = tmp_path / "success.py"
    test_file.write_text(
        textwrap.dedent("""
        from civic_digital_twins.dt_model.engine.frontend import graph

        class Dim: pass

        a = graph.placeholder[Dim]("a")
        b = graph.placeholder[Dim]("b")
        c = a + b  # should type check
    """)
    )

    result = subprocess.run(["pyright", str(test_file)], capture_output=True, text=True)
    print(result.stdout)  # for debugging

    assert result.returncode == 0, f"Unexpected pyright failure:\n{result.stdout}"


def test_static_type_checking_failure(tmp_path):
    """Test type-checking fails with mismatched types."""
    test_file = tmp_path / "failure.py"
    test_file.write_text(
        textwrap.dedent("""
        from civic_digital_twins.dt_model.engine.frontend import graph

        class DimA: pass
        class DimB: pass

        a = graph.placeholder[DimA]("a")
        b = graph.placeholder[DimB]("b")
        c = a + b  # should fail type check
    """)
    )

    result = subprocess.run(["pyright", str(test_file)], capture_output=True, text=True)
    print(result.stdout)  # for debugging

    assert result.returncode != 0, "Pyright unexpectedly passed a known type error"


def test_repr():
    """Test we get the correct node __repr__ for each node that has a __repr__."""
    a = graph.constant(114, name="a")
    assert str(a) == f"n{a.id} = graph.constant(value=114, name='a')"

    b = graph.placeholder("b", default_value=11)
    assert str(b) == f"n{b.id} = graph.placeholder(name='b', default_value=11)"

    c = a + b
    assert str(c) == f"n{c.id} = graph.add(left=n{a.id}, right=n{b.id}, name='')"

    d = a - b
    assert str(d) == f"n{d.id} = graph.subtract(left=n{a.id}, right=n{b.id}, name='')"

    e = a * b
    assert str(e) == f"n{e.id} = graph.multiply(left=n{a.id}, right=n{b.id}, name='')"

    f = a / b
    assert str(f) == f"n{f.id} = graph.divide(left=n{a.id}, right=n{b.id}, name='')"

    g = a == b
    assert str(g) == f"n{g.id} = graph.equal(left=n{a.id}, right=n{b.id}, name='')"

    h = a != b
    assert str(h) == f"n{h.id} = graph.not_equal(left=n{a.id}, right=n{b.id}, name='')"

    i = a < b
    assert str(i) == f"n{i.id} = graph.less(left=n{a.id}, right=n{b.id}, name='')"

    j = a <= b
    assert str(j) == f"n{j.id} = graph.less_equal(left=n{a.id}, right=n{b.id}, name='')"

    k = a > b
    assert str(k) == f"n{k.id} = graph.greater(left=n{a.id}, right=n{b.id}, name='')"

    out = a >= b
    assert str(out) == f"n{out.id} = graph.greater_equal(left=n{a.id}, right=n{b.id}, name='')"

    m = a & b
    assert str(m) == f"n{m.id} = graph.logical_and(left=n{a.id}, right=n{b.id}, name='')"

    n = a | b
    assert str(n) == f"n{n.id} = graph.logical_or(left=n{a.id}, right=n{b.id}, name='')"

    o = a ^ b
    assert str(o) == f"n{o.id} = graph.logical_xor(left=n{a.id}, right=n{b.id}, name='')"

    p = ~a
    assert str(p) == f"n{p.id} = graph.logical_not(node=n{a.id}, name='')"

    q = graph.exp(a)
    assert str(q) == f"n{q.id} = graph.exp(node=n{a.id}, name='')"

    r = graph.power(a, b)
    assert str(r) == f"n{r.id} = graph.power(left=n{a.id}, right=n{b.id}, name='')"

    s = graph.log(a)
    assert str(s) == f"n{s.id} = graph.log(node=n{a.id}, name='')"

    t = graph.maximum(a, b)
    assert str(t) == f"n{t.id} = graph.maximum(left=n{a.id}, right=n{b.id}, name='')"

    u1 = graph.minimum(a, b)
    assert str(u1) == f"n{u1.id} = graph.minimum(left=n{a.id}, right=n{b.id}, name='')"

    u2 = graph.modulo(a, b)
    assert str(u2) == f"n{u2.id} = graph.modulo(left=n{a.id}, right=n{b.id}, name='')"

    u3 = graph.sqrt(a)
    assert str(u3) == f"n{u3.id} = graph.sqrt(node=n{a.id}, name='')"

    u4 = graph.abs(a)
    assert str(u4) == f"n{u4.id} = graph.abs(node=n{a.id}, name='')"

    u5 = graph.sign(a)
    assert str(u5) == f"n{u5.id} = graph.sign(node=n{a.id}, name='')"

    u6 = graph.floor(a)
    assert str(u6) == f"n{u6.id} = graph.floor(node=n{a.id}, name='')"

    u7 = graph.ceil(a)
    assert str(u7) == f"n{u7.id} = graph.ceil(node=n{a.id}, name='')"

    u8 = graph.round(a)
    assert str(u8) == f"n{u8.id} = graph.round(node=n{a.id}, name='')"

    condition = graph.placeholder("condition")
    u = graph.where(condition, a, b)
    assert str(u) == f"n{u.id} = graph.where(condition=n{condition.id}, then=n{a.id}, otherwise=n{b.id}, name='')"

    other_cond = graph.placeholder("other_cond")
    defval = graph.placeholder("defval")
    uu = graph.multi_clause_where([(condition, a), (other_cond, b)], defval)
    assert (
        str(uu)
        == f"n{uu.id} = graph.multi_clause_where(clauses=[(n{condition.id}, n{a.id}), (n{other_cond.id}, n{b.id})], default_value=n{defval.id}, name='')"  # noqa: E501
    )

    time_axis = Axis("time", DOMAIN)

    x = graph.project_using_sum(a, time_axis)
    assert str(x) == f"n{x.id} = graph.project_using_sum(node=n{a.id}, axis=Axis('time', role='DOMAIN'), name='')"

    y = graph.project_using_mean(a, time_axis)
    assert str(y) == f"n{y.id} = graph.project_using_mean(node=n{a.id}, axis=Axis('time', role='DOMAIN'), name='')"

    z = graph.function_call("jarjar", x, y, u)
    assert str(z) == f"n{z.id} = graph.function_call('jarjar', n{x.id}, n{y.id}, n{u.id})"


def test_maybe_set_name():
    """Ensure that Node.maybe_set_name works as intended."""
    # When there is already a name
    n1 = graph.placeholder("a")
    n1.maybe_set_name("x")
    assert n1.name == "a"

    # When there is no name
    n2 = graph.constant(177114)
    n2.maybe_set_name("x")
    assert n2.name == "x"


def test_function_creation():
    """Test creation of a user-defined function."""
    n1 = graph.placeholder("a")
    n2 = graph.placeholder("b")
    n3 = graph.placeholder("c")
    n4 = graph.placeholder("d")
    n5 = graph.function_call("fx", n1, n2, c=n3, d=n4)

    assert n5.name == "fx"
    assert len(n5.args) == 2
    assert len(n5.kwargs) == 2
    assert n5.args[0] is n1
    assert n5.args[1] is n2
    assert n5.kwargs["c"] is n3
    assert n5.kwargs["d"] is n4


# ---------------------------------------------------------------------------
# Generic array_constant / array_placeholder nodes
# ---------------------------------------------------------------------------


def test_array_constant_output_axes():
    """array_constant.output_axes returns the declared axes tuple, in order."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    node = graph.array_constant([[1.0, 2.0], [3.0, 4.0]], axes=(x, y), name="grid")
    assert node.output_axes == (x, y)
    assert isinstance(node.values, Iterable)
    assert list(node.values) == [[1.0, 2.0], [3.0, 4.0]]


def test_array_constant_no_axes():
    """array_constant with no declared axes has empty output_axes (scalar-like)."""
    node = graph.array_constant(1.0)
    assert node.output_axes == ()


def test_array_placeholder_output_axes():
    """array_placeholder.output_axes returns the declared axes tuple, in order."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    node = graph.array_placeholder("field", axes=(x, y))
    assert node.name == "field"
    assert node.output_axes == (x, y)


def test_array_placeholder_no_axes():
    """array_placeholder with no declared axes has empty output_axes."""
    node = graph.array_placeholder("scalar_ph")
    assert node.output_axes == ()


def test_negate_creation():
    """Test creation of a negate node."""
    n = graph.constant(3.0)
    result = graph.negate(n)
    assert isinstance(result, graph.negate)
    assert result.node is n


def test_negate_repr():
    """Test the __repr__ of a negate node."""
    n = graph.constant(3.0, name="x")
    result = graph.negate(n, name="neg_x")
    assert str(result) == f"n{result.id} = graph.negate(node=n{n.id}, name='neg_x')"


def test_neg_operator_on_node():
    """Test that -node produces a negate node."""
    n = graph.constant(3.0)
    result = -n
    assert isinstance(result, graph.negate)
    assert result.node is n


def test_piecewise_returns_multi_clause_where():
    """Ensure that piecewise with non-trivial clauses returns a multi_clause_where node."""
    cond = graph.placeholder("cond")
    expr1 = graph.constant(1.0)
    expr2 = graph.constant(2.0)
    result = graph.piecewise((expr1, cond), (expr2, True))
    assert isinstance(result, graph.multi_clause_where)


def test_piecewise_only_default_returns_constant():
    """Ensure that piecewise with a single True clause returns the default value directly."""
    expr = graph.constant(42.0)
    result = graph.piecewise((expr, True))
    assert result is expr


def test_piecewise_scalar_clauses():
    """Ensure that piecewise wraps scalar expressions and conditions in constant nodes."""
    result = graph.piecewise((1.0, False), (2.0, True))
    # (1.0, False) is a real clause (condition wraps to constant(False));
    # (2.0, True) becomes the default — overall result is a multi_clause_where.
    assert isinstance(result, graph.multi_clause_where)


def test_piecewise_filters_after_true():
    """Test that clauses after the first True condition are discarded."""
    expr_a = graph.constant(1.0)
    expr_b = graph.constant(2.0)
    expr_c = graph.constant(3.0)
    # (expr_c, True) and anything after should be ignored
    result_a = graph.piecewise((expr_a, False), (expr_b, True), (expr_c, True))
    result_b = graph.piecewise((expr_a, False), (expr_b, True))
    # Both should produce the same graph structure (a multi_clause_where
    # with expr_b as default) — verify by checking the default value node.
    assert isinstance(result_a, graph.multi_clause_where)
    assert isinstance(result_b, graph.multi_clause_where)
    assert result_a.default_value is result_b.default_value


def test_piecewise_empty_raises():
    """Ensure that piecewise with no clauses raises ValueError."""
    import pytest

    with pytest.raises(ValueError):
        graph.piecewise()


# ===========================================================================
# variant_selector and exclusive_multi_clause_where repr
# ===========================================================================


def test_variant_selector_repr():
    """variant_selector.__repr__ includes the class name and references all node ids."""
    sel_node = graph.placeholder("mode")
    branch_a = graph.constant(1.0)
    branch_b = graph.constant(2.0)
    merge_a = graph.placeholder("out_a")
    vs = graph.variant_selector(
        selector_node=sel_node,
        branch_map={"a": [branch_a], "b": [branch_b]},
        merge_nodes=[merge_a],
        name="vs:test",
    )
    r = repr(vs)
    assert "variant_selector" in r
    assert f"n{sel_node.id}" in r
    assert f"n{branch_a.id}" in r
    assert f"n{branch_b.id}" in r
    assert f"n{merge_a.id}" in r


def test_exclusive_multi_clause_where_repr():
    """exclusive_multi_clause_where.__repr__ includes the class name and references all node ids."""
    sel_node = graph.placeholder("mode")
    branch_a = graph.constant(1.0)
    branch_b = graph.constant(2.0)
    cond_a = graph.equal(sel_node, graph.constant("a"))
    cond_b = graph.equal(sel_node, graph.constant("b"))
    default = graph.constant(float("nan"))
    vs = graph.variant_selector(
        selector_node=sel_node,
        branch_map={"a": [branch_a], "b": [branch_b]},
        merge_nodes=[],
        name="vs:test",
    )
    mcw = graph.exclusive_multi_clause_where(
        clauses=[(cond_a, branch_a), (cond_b, branch_b)],
        default_value=default,
        companion=vs,
        name="mcw:test",
    )
    r = repr(mcw)
    assert "exclusive_multi_clause_where" in r
    assert f"n{cond_a.id}" in r
    assert f"n{cond_b.id}" in r
    assert f"n{default.id}" in r
    assert f"n{vs.id}" in r


def test_variant_selector_repr_after_merge_nodes_populated():
    """variant_selector repr is stable after merge_nodes is set post-construction."""
    sel_node = graph.placeholder("mode")
    branch_a = graph.constant(1.0)
    branch_b = graph.constant(2.0)
    cond_a = graph.equal(sel_node, graph.constant("a"))
    cond_b = graph.equal(sel_node, graph.constant("b"))
    default = graph.constant(float("nan"))
    vs = graph.variant_selector(
        selector_node=sel_node,
        branch_map={"a": [branch_a], "b": [branch_b]},
        merge_nodes=[],
        name="vs:test",
    )
    mcw = graph.exclusive_multi_clause_where(
        clauses=[(cond_a, branch_a), (cond_b, branch_b)],
        default_value=default,
        companion=vs,
        name="mcw:test",
    )
    vs.merge_nodes = [mcw]  # type: ignore[list-item]  # populate as done in real construction

    r = repr(vs)
    assert f"n{mcw.id}" in r
    # The companion back-reference creates a cross-reference, not a cycle in repr.
    assert f"n{vs.id}" in repr(mcw)


# ---------------------------------------------------------------------------
# HasNode protocol
# ---------------------------------------------------------------------------


class _FakeIndex:
    """Minimal HasNode implementation for testing."""

    def __init__(self, node: graph.Node) -> None:
        self._node = node

    @property
    def node(self) -> graph.Node:
        return self._node


def test_hasnode_isinstance():
    """HasNode is runtime-checkable: any object with a .node Node property qualifies."""
    n = graph.constant(1.0)
    idx = _FakeIndex(n)
    assert isinstance(idx, graph.HasNode)
    assert not isinstance(n, graph.HasNode)
    assert not isinstance(1.0, graph.HasNode)


def test_ensure_node_accepts_hasnode():
    """ensure_node extracts the inner Node from a HasNode object."""
    n = graph.constant(42.0)
    idx = _FakeIndex(n)
    result = graph.ensure_node(idx)
    assert result is n


def test_binary_op_accepts_hasnode():
    """BinaryOp.__init__ (e.g. graph.add) unwraps HasNode operands via ensure_node."""
    left_n = graph.constant(1.0)
    right_n = graph.constant(2.0)
    node = graph.add(_FakeIndex(left_n), _FakeIndex(right_n))
    assert node.left is left_n
    assert node.right is right_n


def test_unary_op_accepts_hasnode():
    """UnaryOp.__init__ (e.g. graph.exp) unwraps a HasNode operand via ensure_node.

    Regression test: previously UnaryOp/BinaryOp stored their constructor
    arguments verbatim, so passing a HasNode object (e.g. a GenericIndex)
    directly — rather than its .node — silently built a node whose .node/.left/
    .right pointed at the HasNode wrapper instead of a real graph.Node, which
    only surfaced as a confusing failure much later during linearize/evaluate.
    """
    inner_n = graph.constant(3.0)
    node = graph.exp(_FakeIndex(inner_n))
    assert node.node is inner_n


def test_function_call_accepts_hasnode_args():
    """function_call.__init__ accepts HasNode in *args and **kwargs."""
    n = graph.constant(1.0)
    idx = _FakeIndex(n)
    fc = graph.function_call("f", idx)
    assert len(fc.args) == 1
    assert fc.args[0] is n


def test_function_call_accepts_hasnode_kwargs():
    """HasNode in kwargs position is unwrapped to its underlying node."""
    n = graph.constant(2.0)
    idx = _FakeIndex(n)
    fc = graph.function_call("g", x=idx)
    assert fc.kwargs["x"] is n


def test_where_accepts_hasnode():
    """where.__init__ accepts HasNode for condition, then, and otherwise."""
    cond_n = graph.constant(True)
    then_n = graph.constant(1.0)
    else_n = graph.constant(0.0)
    w = graph.where(condition=_FakeIndex(cond_n), then=_FakeIndex(then_n), otherwise=_FakeIndex(else_n))
    assert w.condition is cond_n
    assert w.then is then_n
    assert w.otherwise is else_n


def test_piecewise_accepts_hasnode():
    """Piecewise accepts HasNode in expression position; literal True still works as fallback."""
    expr_n = graph.constant(10.0)
    # HasNode in expression position, plain Python True as the unconditional fallback
    result = graph.piecewise((_FakeIndex(expr_n), True))
    # single True-condition clause: ensure_node(HasNode) → inner node returned as default
    assert result is expr_n


def test_piecewise_accepts_hasnode_condition():
    """Piecewise accepts HasNode in condition position for non-unconditional clauses."""
    expr_n = graph.constant(10.0)
    cond_n = graph.placeholder("c")
    default_n = graph.constant(0.0)
    result = graph.piecewise((_FakeIndex(expr_n), _FakeIndex(cond_n)), (default_n, True))
    # result is a multi_clause_where; check the clause contains the unwrapped nodes
    assert isinstance(result, graph.multi_clause_where)
    assert result.clauses[0][0] is cond_n  # condition unwrapped
    assert result.clauses[0][1] is expr_n  # expression unwrapped


def test_axis_eq_returns_not_implemented_for_non_axis():
    """Axis.__eq__ returns NotImplemented when compared to a non-Axis object."""
    ax = Axis("time", DOMAIN)
    result = ax.__eq__("time")
    assert result is NotImplemented


_ARG_X = Axis("x", DOMAIN)
_ARG_Y = Axis("y", DOMAIN)


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(lambda v: graph.constant(1.0), (), id="no-axis-argument"),
        pytest.param(lambda v: graph.project_using_sum(v, _ARG_X), (_ARG_X,), id="projection"),
        pytest.param(lambda v: graph.cumulative(v, _ARG_Y), (_ARG_Y,), id="axis-op"),
        pytest.param(
            lambda v: graph.laplacian(v, (_ARG_X, _ARG_Y), (1.0, 1.0), (Reflect, Reflect)),
            (_ARG_X, _ARG_Y),
            id="laplacian",
        ),
        pytest.param(
            lambda v: v.replace_axis(_ARG_X, Axis("z", DOMAIN)), (_ARG_X, Axis("z", DOMAIN)), id="replace-axes"
        ),
    ],
)
def test_axis_arguments(build, expected):
    """axis_arguments lists the axes an operator is given, even those it removes from output_axes."""
    v = graph.placeholder("v").broadcast(_ARG_X, _ARG_Y)
    assert build(v).axis_arguments == expected


def test_where_output_axes_propagates_time_axis():
    """where.output_axes returns the union of condition, then, and otherwise axes."""
    time_axis = Axis("time", DOMAIN)
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    cond = graph.greater(ts, graph.constant(0.0))
    default = graph.constant(0.0)
    w = graph.where(cond, ts, default)
    assert time_axis in w.output_axes


def test_output_axes_is_memoized_on_reconvergent_dag(monkeypatch):
    """output_axes is cached per node, so a DAG with heavy reconvergence costs linear (not exponential) work.

    Each node in this chain takes the previous *two* nodes as its operands
    (Fibonacci-style sharing), so a node N layers deep is reachable from the
    root via exponentially many paths. A naive, uncached ``output_axes``
    would re-walk the whole shared ancestry on every access — the same
    blowup as naive recursive Fibonacci — costing O(fib(depth)) calls to
    ``union_axes``. With memoization each node's ``output_axes`` is computed
    exactly once, so the call count scales linearly with depth instead.
    """
    calls = 0
    original_union_axes = graph.union_axes

    def counting_union_axes(*args):
        nonlocal calls
        calls += 1
        return original_union_axes(*args)

    monkeypatch.setattr(graph, "union_axes", counting_union_axes)

    depth = 30
    leaf = graph.array_constant([1.0], axes=(TIME_AXIS,), name="leaf")
    prev2, prev1 = leaf, leaf
    for _ in range(depth):
        prev2, prev1 = prev1, graph.add(prev1, prev2)

    assert prev1.output_axes == (TIME_AXIS,)
    # Without memoization this would be on the order of fib(depth) (~1.3M for
    # depth=30); with memoization it is bounded by the number of nodes built.
    assert calls <= depth * 2


# ---------------------------------------------------------------------------
# function_call functor axis signature
# ---------------------------------------------------------------------------


class _SignedFunctor:
    """Minimal stand-in for executor.Functor exposing a declared axis signature."""

    def __init__(self, output_axes=None, input_axes=None):
        self.output_axes = output_axes
        self.input_axes = input_axes

    def __call__(self, *args, **kwargs):
        raise NotImplementedError


def test_function_call_without_functor_falls_back_to_conservative_union():
    """With no functor, output_axes stays the conservative union of the input axes."""
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    fc = graph.function_call("reduce", ts)
    assert fc.output_axes == ts.output_axes
    assert fc.has_declared_output_axes is False


def test_function_call_functor_output_axes_replaces_the_union():
    """A functor declaring output_axes makes the inference exact instead of conservative."""
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    fc = graph.function_call("reduce", ts, functor=_SignedFunctor(output_axes=()))
    assert fc.output_axes == ()
    assert fc.has_declared_output_axes is True


def test_function_call_functor_input_axes_verified_at_build_time():
    """A declared input_axes that contradicts the actual arguments raises at graph-build time."""
    time_axis = Axis("time", DOMAIN)
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    # The functor claims a scalar input, but ts carries the time axis.
    with pytest.raises(ValueError, match="input_axes"):
        graph.function_call("reduce", ts, functor=_SignedFunctor(input_axes=((),)))
    # A matching signature is accepted.
    graph.function_call("reduce", ts, functor=_SignedFunctor(input_axes=((time_axis,),)))


def test_function_call_functor_input_axes_covers_keyword_arguments():
    """input_axes entries line up with positional arguments first, then keyword ones."""
    time_axis = Axis("time", DOMAIN)
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    scalar = graph.constant(1.0)
    functor = _SignedFunctor(input_axes=((time_axis,), ()), output_axes=(time_axis,))
    graph.function_call("blend", ts, weight=scalar, functor=functor)
    with pytest.raises(ValueError, match="input_axes"):
        graph.function_call("blend", scalar, weight=ts, functor=functor)


def test_function_call_functor_input_axes_arity_mismatch_raises():
    """A declared input_axes with the wrong number of entries raises ValueError."""
    ts = graph.array_constant([1.0, 2.0], axes=(TIME_AXIS,), name="ts")
    with pytest.raises(ValueError, match="input_axes"):
        graph.function_call("reduce", ts, functor=_SignedFunctor(input_axes=((), ())))


_ZONE = Axis("zone", DOMAIN)
_TIME = Axis("time", DOMAIN)


def test_function_call_input_axes_are_compared_as_sets():
    """An argument may carry its axes in any order; the declared order is the function's."""
    v = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="v")
    fc = graph.function_call("f", v, functor=_SignedFunctor(input_axes=((_ZONE, _TIME),), output_axes=(_ZONE,)))
    assert fc.signature == graph.FunctionSignature(((_ZONE, _TIME),), (_ZONE,))
    assert fc.output_axes == (_ZONE,)


def test_function_call_signature_without_a_functor_is_none():
    """Neither half declared: no signature."""
    v = graph.array_constant(np.zeros(2), axes=(_TIME,), name="v")
    fc = graph.function_call("f", v)
    assert fc.signature is None
    assert fc.signature_of(None, None) is None


def test_function_call_input_axes_alone_give_the_common_output():
    """input_axes alone, all entries equal: the result carries those axes in that order."""
    a = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="a")
    b = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="b")
    fc = graph.function_call("f", a, b, functor=_SignedFunctor(input_axes=((_ZONE, _TIME), (_ZONE, _TIME))))
    assert fc.output_axes == (_ZONE, _TIME)


@pytest.mark.parametrize(
    "input_axes",
    [
        pytest.param(((_ZONE, _TIME), (_TIME, _ZONE)), id="different-order"),
        pytest.param(((_ZONE, _TIME), (_ZONE,)), id="different-axes"),
    ],
)
def test_function_call_input_axes_alone_must_agree(input_axes):
    """input_axes alone, with entries that differ: output_axes must be declared."""
    a = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="a")
    b = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="b")
    with pytest.raises(ValueError, match=r"declares input_axes but not output_axes"):
        graph.function_call("f", a, b, functor=_SignedFunctor(input_axes=input_axes))


def test_function_call_output_axes_alone_with_single_axis_arguments():
    """output_axes alone: each argument with at most one axis is taken over the axis it carries."""
    t = graph.array_constant(np.zeros(2), axes=(_TIME,), name="t")
    fc = graph.function_call("f", t, graph.constant(1.0), functor=_SignedFunctor(output_axes=()))
    assert fc.signature == graph.FunctionSignature(((_TIME,), ()), ())


def test_function_call_output_axes_alone_with_a_multi_axis_argument_raises():
    """output_axes alone: an argument with two axes leaves the order undecided."""
    v = graph.array_constant(np.zeros((2, 3)), axes=(_TIME, _ZONE), name="v")
    with pytest.raises(ValueError, match=r"argument 0 carries \(time, zone\): declare input_axes"):
        graph.function_call("f", v, functor=_SignedFunctor(output_axes=()))


@pytest.mark.parametrize(
    ("declared", "match"),
    [
        pytest.param({"output_axes": (Axis("p", "PARAMETER"),)}, r"lists Axis\('p'.*DOMAIN axes only", id="role"),
        pytest.param({"output_axes": (_ZONE, _ZONE)}, r"output_axes=\(zone, zone\) lists an axis more", id="dup"),
    ],
)
def test_function_call_signature_axes_are_distinct_domain_axes(declared, match):
    """A signature lists DOMAIN axes, each at most once."""
    with pytest.raises(ValueError, match=match):
        graph.function_call("f", functor=_SignedFunctor(input_axes=(), **declared))


def test_function_call_signature_types_must_be_compatible():
    """A declared axis with a type conflicting with the argument's raises."""
    labelled = DomainAxis("zone", type=SetType(labels=("a", "b")))
    v = graph.array_constant(np.zeros(2), axes=(labelled,), name="v")
    declared = DomainAxis("zone", type=SequenceType())
    with pytest.raises(ValueError, match=r"conflicting types"):
        graph.function_call("f", v, functor=_SignedFunctor(input_axes=((declared,),), output_axes=()))


# ---------------------------------------------------------------------------
# Node axis-taking methods (sum, mean, ..., shift, roll, cumulative, diff)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method_name,expected_type",
    [
        ("sum", graph.project_using_sum),
        ("mean", graph.project_using_mean),
        ("min", graph.project_using_min),
        ("max", graph.project_using_max),
        ("std", graph.project_using_std),
        ("var", graph.project_using_var),
        ("median", graph.project_using_median),
        ("prod", graph.project_using_prod),
        ("any", graph.project_using_any),
        ("all", graph.project_using_all),
        ("count_nonzero", graph.project_using_count_nonzero),
        ("shift", graph.shift),
        ("roll", graph.roll),
        ("cumulative", graph.cumulative),
    ],
)
def test_node_axis_methods_wire_node_and_axis(method_name, expected_type):
    """Each axis-taking Node method builds the matching graph node, wired to self and axis."""
    time_axis = Axis("time", DOMAIN)
    node = graph.array_constant([1.0, 2.0, 3.0], axes=(time_axis,), name="values")
    result = getattr(node, method_name)(time_axis)
    assert isinstance(result, expected_type)
    assert result.node is node
    assert result.axis is time_axis


def test_node_quantile_method_wires_node_axis_and_q():
    """Node.quantile builds project_using_quantile, wired to self, axis, and q."""
    time_axis = Axis("time", DOMAIN)
    node = graph.array_constant([1.0, 2.0, 3.0], axes=(time_axis,), name="values")
    result = node.quantile(time_axis, 0.5)
    assert isinstance(result, graph.project_using_quantile)
    assert result.node is node
    assert result.axis is time_axis
    assert result.q == 0.5


def test_node_diff_method_is_self_minus_shifted_self():
    """Node.diff is self - self.shift(...), matching GenericIndex.diff's documented semantics."""
    time_axis = Axis("time", DOMAIN)
    node = graph.array_constant([1.0, 2.0, 3.0], axes=(time_axis,), name="values")
    result = node.diff(time_axis)
    assert isinstance(result, graph.subtract)
    assert result.left is node
    assert isinstance(result.right, graph.shift)
    assert result.right.node is node
    assert result.right.axis is time_axis


def test_node_axis_methods_require_axis_explicit():
    """Unlike GenericIndex, Node's axis-taking methods have no default — axis is required."""
    node = graph.constant(1.0)
    with pytest.raises(TypeError):
        node.sum()  # type: ignore[call-arg]


def test_multiply_result_supports_sum_without_wrapping():
    """A bare Node produced by arithmetic (e.g. ``a * b``) can call ``.sum(axis)`` directly.

    This is the AreaVerde regression: GenericIndex's arithmetic dunders unwrap to a bare
    graph.Node, which previously had no axis-taking methods at all, so
    ``(index_a * index_b).sum(axis=...)`` raised AttributeError even though
    ``Index("t", index_a * index_b).sum(axis=...)`` worked.
    """
    time_axis = Axis("time", DOMAIN)
    a = graph.array_constant([1.0, 2.0, 3.0], axes=(time_axis,), name="a")
    b = graph.array_constant([4.0, 5.0, 6.0], axes=(time_axis,), name="b")
    raw = a * b
    assert isinstance(raw, graph.multiply)
    result = raw.sum(time_axis)
    assert isinstance(result, graph.project_using_sum)
    assert result.node is raw
    assert result.axis is time_axis


# ---------------------------------------------------------------------------
# Node.broadcast() / graph.broadcast_to
# ---------------------------------------------------------------------------


def test_broadcast_to_repr():
    """graph.broadcast_to has a round-trippable SSA repr."""
    x_axis = Axis("x", DOMAIN)
    y_axis = Axis("y", DOMAIN)
    node = graph.array_constant([1.0, 2.0], axes=(x_axis,), name="values")
    result = graph.broadcast_to(node, (y_axis,))
    assert str(result) == f"n{result.id} = graph.broadcast_to(node=n{node.id}, axes=({y_axis!r},), name='')"


def test_node_broadcast_adds_missing_axes():
    """Node.broadcast(*axes) wraps in graph.broadcast_to, output_axes widened to the union."""
    x_axis = Axis("x", DOMAIN)
    y_axis = Axis("y", DOMAIN)
    node = graph.array_constant([1.0, 2.0], axes=(x_axis,), name="values")
    result = node.broadcast(y_axis)
    assert isinstance(result, graph.broadcast_to)
    assert result.node is node
    assert result.axes == (y_axis,)
    assert set(result.output_axes) == {x_axis, y_axis}


def test_node_broadcast_already_present_axis_is_a_noop():
    """Node.broadcast() returns the same node, unchanged, when every axis is already carried."""
    x_axis = Axis("x", DOMAIN)
    node = graph.array_constant([1.0, 2.0], axes=(x_axis,), name="values")
    assert node.broadcast(x_axis) is node


def test_node_broadcast_no_axes_is_a_noop():
    """Node.broadcast() with no arguments returns the same node, unchanged."""
    x_axis = Axis("x", DOMAIN)
    node = graph.array_constant([1.0, 2.0], axes=(x_axis,), name="values")
    assert node.broadcast() is node


def test_node_broadcast_mixed_present_and_missing_axes():
    """Node.broadcast(x, y) only adds the axes not already carried."""
    x_axis = Axis("x", DOMAIN)
    y_axis = Axis("y", DOMAIN)
    node = graph.array_constant([1.0, 2.0], axes=(x_axis,), name="values")
    result = node.broadcast(x_axis, y_axis)
    assert isinstance(result, graph.broadcast_to)
    assert result.axes == (y_axis,)


def test_operator_axis_conflicting_with_the_operand_raises():
    """A reduction, axis operator or laplacian over a same-name axis of a conflicting type is rejected."""
    zone = DomainAxis("zone", type=SetType(labels=("n", "s")))
    other = DomainAxis("zone", type=SetType(labels=("s", "n")))
    node = graph.array_placeholder("load", axes=(zone,))
    with pytest.raises(ValueError, match=r"axis 'zone' is declared with conflicting types"):
        node.sum(other)
    with pytest.raises(ValueError, match=r"axis 'zone' is declared with conflicting types"):
        node.cumulative(other)
    with pytest.raises(ValueError, match=r"axis 'zone' is declared with conflicting types"):
        graph.laplacian(node, (other,), (1.0,), (Reflect,))


def test_operator_axis_compatible_with_the_operand_is_accepted():
    """An untyped or less specific operator axis names the operand's axis."""
    year = DomainAxis("year", type=SequenceType(labels=("2025", "2026")))
    node = graph.array_placeholder("load", axes=(year,))
    assert node.sum(Axis("year", DOMAIN)).output_axes == ()
    assert node.shift(DomainAxis("year", type=SequenceType(length=2))).output_axes == (year,)


def test_binary_op_merges_same_name_axis_types_whatever_the_order():
    """Combining an untyped and a labelled same-name axis keeps the labelled one, in either operand order."""
    labelled = DomainAxis("zone", type=SetType(labels=("n", "s")))
    a = graph.array_placeholder("a", axes=(labelled,))
    b = graph.array_placeholder("b", axes=(DomainAxis("zone"),))
    assert (a + b).output_axes[0] is labelled
    assert (b + a).output_axes[0] is labelled


def test_node_broadcast_refines_a_carried_axis():
    """Broadcasting over a carried axis with a more specific type wraps the node, so it carries that type."""
    labelled = DomainAxis("zone", type=SetType(labels=("n", "s")))
    node = graph.array_constant([1.0, 2.0], axes=(DomainAxis("zone"),), name="values")
    result = node.broadcast(labelled)
    assert isinstance(result, graph.broadcast_to)
    assert result.output_axes[0] is labelled
    assert result.broadcast(DomainAxis("zone")) is result


def test_node_broadcast_conflicting_carried_axis_raises():
    """Broadcasting over a carried axis of a conflicting type raises instead of being skipped."""
    node = graph.array_constant([1.0, 2.0], axes=(DomainAxis("t", type=TimeType(length=2)),), name="values")
    with pytest.raises(ValueError, match=r"axis 't' is declared with conflicting types"):
        node.broadcast(DomainAxis("t", type=TimeType(length=3)))


def test_array_leaf_nodes_reject_repeated_axes():
    """array_constant and array_placeholder list each of their axes once."""
    row = DomainAxis("row")
    with pytest.raises(ValueError, match=r"array_constant 'm': axes=\(row, row\) lists axis 'row' more than once"):
        graph.array_constant(np.ones((2, 2)), axes=(row, row), name="m")
    with pytest.raises(ValueError, match=r"array_constant: axes=\(row, row\) lists axis 'row' more than once"):
        graph.array_constant(np.ones((2, 2)), axes=(row, row))
    with pytest.raises(ValueError, match=r"array_placeholder 'm': axes=\(row, row\) lists axis 'row' more than once"):
        graph.array_placeholder("m", axes=(row, row))


class TestOrderedAxisOperators:
    """shift, roll, diff and cumulative require an ordered axis."""

    ZONE = DomainAxis("zone", type=SetType(length=2))

    @pytest.mark.parametrize(
        ("operation", "call"),
        [
            ("shift", lambda node, axis: node.shift(axis)),
            ("roll", lambda node, axis: node.roll(axis)),
            ("diff", lambda node, axis: node.diff(axis)),
            ("cumulative", lambda node, axis: node.cumulative(axis)),
        ],
    )
    def test_set_axis_raises(self, operation, call):
        """A SetType axis raises, naming the operation and the axis."""
        node = graph.array_placeholder("load", axes=(self.ZONE,))
        with pytest.raises(
            ValueError, match=rf"{operation} requires an ordered axis, but the operand carries it typed SetType"
        ):
            call(node, self.ZONE)

    def test_set_type_carried_by_the_operand(self):
        """An untyped axis argument naming a set axis the operand carries raises."""
        node = graph.array_placeholder("load", axes=(self.ZONE,))
        with pytest.raises(
            ValueError, match=r"shift requires an ordered axis, but the operand carries it typed SetType"
        ):
            node.shift(Axis("zone", DOMAIN))

    def test_set_type_given_by_the_argument(self):
        """A set-typed argument naming an untyped axis of the operand raises, naming the argument's type."""
        node = graph.array_placeholder("load", axes=(Axis("zone", DOMAIN),))
        with pytest.raises(ValueError, match=r"cumulative requires an ordered axis, but it is typed SetType"):
            node.cumulative(self.ZONE)

    def test_broadcast_keeps_fields_excluded_from_equality(self):
        """.broadcast() attaches a declaration differing only in a compare=False field."""

        @dataclasses.dataclass(frozen=True)
        class Noted(SetType):
            note: str | None = dataclasses.field(default=None, compare=False)

        node = graph.array_placeholder("p", axes=(DomainAxis("z", type=Noted()),))
        widened = node.broadcast(DomainAxis("z", type=Noted(note="x")))
        assert widened.output_axes[0].type.note == "x"  # type: ignore[attr-defined]

    @pytest.mark.parametrize("node_class", [graph.shift, graph.roll, graph.cumulative])
    def test_node_classes_check_too(self, node_class):
        """Building the nodes directly goes through the same check."""
        node = graph.array_placeholder("load", axes=(self.ZONE,))
        with pytest.raises(ValueError, match=r"requires an ordered axis"):
            node_class(node, self.ZONE)

    def test_set_subclass_raises(self):
        """A subclass of SetType is a set axis too."""

        @dataclasses.dataclass(frozen=True)
        class Members(SetType):
            pass

        zone = DomainAxis("zone", type=Members())
        with pytest.raises(ValueError, match=r"roll requires an ordered axis"):
            graph.array_placeholder("load", axes=(zone,)).roll(zone)

    @pytest.mark.parametrize(
        "axis",
        [
            Axis("t", DOMAIN),
            DomainAxis("t"),
            DomainAxis("t", type=SequenceType()),
            DomainAxis("t", type=TimeType()),
            DomainAxis("t", type=SpaceType()),
        ],
    )
    def test_ordered_axes_accepted(self, axis):
        """Untyped axes and the SequenceType family are ordered."""
        node = graph.array_placeholder("load", axes=(axis,))
        assert node.cumulative(axis).output_axes == (axis,)
        assert node.diff(axis).output_axes == (axis,)


def test_deep_chain_output_axes_does_not_hit_recursion_limit():
    """output_axes resolves deep operand chains iteratively (issue #301)."""
    cell = Axis("cell", DOMAIN)
    node = graph.array_placeholder("field", axes=(cell,))
    for _ in range(1500):
        node = graph.add(node, graph.constant(1.0))

    assert node.output_axes == (cell,)
    assert node.left.output_axes == (cell,)
