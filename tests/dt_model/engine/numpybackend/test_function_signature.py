"""Calling functions that declare an axis signature (input_axes / output_axes).

The executor lays each argument out with its declared axes last, in the
declared order, and lays the result out on the DOMAIN block from its
declared output axes. The printed NumPy code does the same.
"""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model.axes import DOMAIN, Axis
from civic_digital_twins.dt_model.engine import compileflags
from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor, kernels, numpy_ast

X = Axis("x", DOMAIN)
Y = Axis("y", DOMAIN)
EXTENTS = (4, 3)  # x, y
VALUE = np.arange(12.0).reshape(4, 3)  # (x, y)


def _call(fn, *args, at_build=True, **declared):
    functor = executor.NumpyBackend.adapt(fn, **declared)
    return graph.function_call("f", *args, functor=functor if at_build else None), functor


def _run(node, functor, values=None, **state_kwargs):
    state = executor.State(
        values or {}, functions={"f": functor}, domain_axes=(X, Y), domain_extents=EXTENTS, **state_kwargs
    )
    executor.evaluate_nodes(state, *linearize.forest(node))
    return state.values[node]


def test_to_signature_moves_the_declared_axes_last():
    """Leading dimensions stay first; the declared DOMAIN dimensions follow, in the declared order."""
    x = np.arange(2 * 3 * 1 * 4).reshape(2, 3, 1, 4)
    assert kernels.to_signature(x, (-1, -3), 3).shape == (2, 4, 3)
    np.testing.assert_array_equal(kernels.to_signature(x, (-1, -3), 3), np.moveaxis(x[:, :, 0, :], 1, 2))


def test_to_signature_rejects_a_removed_dimension_that_varies():
    """A value varying along an axis it is not declared over cannot be passed."""
    with pytest.raises(ValueError, match=r"varies along an axis it is not declared over"):
        kernels.to_signature(VALUE, (-1,), 2)


def test_from_signature_inverts_to_signature():
    """The result laid out from the declared order is the original value."""
    x = np.arange(2 * 3 * 1 * 4).reshape(2, 3, 1, 4)
    np.testing.assert_array_equal(kernels.from_signature(kernels.to_signature(x, (-1, -3), 3), (-1, -3), 3), x)


def test_from_signature_rejects_too_few_dimensions():
    """A result with fewer dimensions than declared output axes cannot be laid out."""
    with pytest.raises(ValueError, match=r"fewer dimensions than the 2 declared output axes"):
        kernels.from_signature(np.zeros(3), (-1, -2), 2)


def test_function_receives_and_returns_its_declared_order():
    """Declared (y, x): the function sees the transpose and returns in that order."""
    seen = []
    node, functor = _call(
        lambda v: seen.append(v.copy()) or v * 10.0,
        graph.array_constant(VALUE, axes=(X, Y)),
        input_axes=((Y, X),),
        output_axes=(Y, X),
    )
    np.testing.assert_array_equal(_run(node, functor), VALUE * 10.0)
    np.testing.assert_array_equal(seen[0], VALUE.T)


def test_keyword_arguments_follow_the_positional_ones():
    """input_axes lists positional arguments first, then keyword ones."""
    a = graph.array_constant(VALUE, axes=(X, Y))
    w = graph.array_constant(np.array([1.0, 2.0, 3.0]), axes=(Y,))
    functor = executor.NumpyBackend.adapt(lambda a, w: a @ w, input_axes=((X, Y), (Y,)), output_axes=(X,))
    node = graph.function_call("f", a, w=w, functor=functor)
    np.testing.assert_array_equal(_run(node, functor)[:, 0], VALUE @ np.array([1.0, 2.0, 3.0]))


def test_argument_varying_along_an_undeclared_axis_raises():
    """A value varying along an axis its node does not carry is rejected, naming the argument."""
    p = graph.placeholder("p")
    node, functor = _call(lambda v: v, p, input_axes=((),), output_axes=())
    with pytest.raises(ValueError, match=r"argument 0 of function 'f', declared over \(\): the value has shape"):
        _run(node, functor, {p: VALUE})


def test_signature_axis_outside_the_evaluation_raises():
    """A signature naming an axis the evaluation does not carry cannot be laid out."""
    z = Axis("z", DOMAIN)
    node, functor = _call(lambda: np.zeros(2), output_axes=(z,))
    state = executor.State({}, functions={"f": functor}, domain_axes=(X, Y), domain_extents=EXTENTS)
    with pytest.raises(executor.UnsupportedOperation, match=r"declares the axis 'z', which is not among"):
        executor.evaluate_nodes(state, node)


def test_invalid_signature_at_evaluation_raises():
    """A functor at evaluation whose signature does not match the arguments raises."""
    node, functor = _call(lambda v: v, graph.array_constant(VALUE, axes=(X, Y)), at_build=False, input_axes=((X,),))
    with pytest.raises(ValueError, match=r"executor: function_call 'f': argument 0 carries \(x, y\)"):
        _run(node, functor)


def test_result_with_too_few_dimensions_raises():
    """A result with fewer dimensions than its declared output axes raises."""
    node, functor = _call(lambda v: v.sum(), graph.array_constant(VALUE, axes=(X, Y)), input_axes=((X, Y),))
    with pytest.raises(executor.InvalidFunctionResult, match=r"declared output_axes=\(x, y\): the result has shape"):
        _run(node, functor)


def test_unsigned_result_of_the_wrong_length_raises():
    """An unsigned function's result must have each axis's length, or size 1."""
    node = graph.function_call("f", graph.array_constant(VALUE, axes=(X, Y)))
    functor = executor.NumpyBackend.adapt(lambda v: np.zeros((4, 5)))
    with pytest.raises(executor.InvalidFunctionResult, match=r"with 5 along 'y' .* the length of 'y' is 3"):
        _run(node, functor)


def test_generated_code_reproduces_the_evaluation():
    """The printed NumPy code, run with the function, gives the executor's result."""
    a = graph.array_constant(np.array([1.0, 2.0, 3.0]), axes=(Y,))
    b = graph.array_constant(VALUE, axes=(X, Y))
    fn = lambda a, b: a[:, None] * b  # noqa: E731
    node, functor = _call(fn, a, b, input_axes=((Y,), (Y, X)), output_axes=(Y, X))
    expected = _run(node, functor)
    namespace = {**vars(numpy_ast), "f": fn}
    state = executor.State({}, domain_axes=(X, Y), domain_extents=EXTENTS)
    for leaf in (a, b):
        namespace[f"n{leaf.id}"] = executor.evaluate_single_node(state, leaf)
    exec(numpy_ast.graph_node_to_numpy_code(node, domain_axes=(X, Y), domain_extents=EXTENTS), namespace)
    np.testing.assert_array_equal(namespace[f"n{node.id}"], expected)


def test_trace_prints_the_signature_declared_at_evaluation(capsys):
    """The trace renders the signature the function is called with, even if declared only at evaluation."""
    a = graph.array_constant(VALUE, axes=(X, Y))
    node, functor = _call(lambda v: v, a, at_build=False, input_axes=((Y, X),), output_axes=(Y, X))
    _run(node, functor, flags=compileflags.TRACE)
    out = capsys.readouterr().out
    assert f"_from_signature(f(_to_signature(_expand_to_extent(n{a.id}, axes=(-1, -2)" in out
    assert "axes=(-1, -2), n_domain=2)" in out


def test_result_with_other_leading_dimensions_raises():
    """A result's leading dimensions must broadcast to its arguments'."""
    p = graph.placeholder("p")
    node = graph.function_call("f", p)
    functor = executor.NumpyBackend.adapt(lambda v: np.zeros((3, 1, 1)))
    with pytest.raises(executor.InvalidFunctionResult, match=r"the dimensions \(3,\) .* its arguments have \(2,\)"):
        _run(node, functor, {p: np.zeros((2, 1, 1))})
