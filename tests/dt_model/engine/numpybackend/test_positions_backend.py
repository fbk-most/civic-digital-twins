"""Evaluating positions, and the length and labels of an axis taken from the evaluation."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import axes
from civic_digital_twins.dt_model.axes import DOMAIN, PARAMETER, Axis, DomainAxis, SetType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor, kernels, numpy_ast

LABELS = ("a", "b", "c", "d")
NODE = DomainAxis("node", type=SetType(labels=LABELS))
GENERIC = DomainAxis("node", type=SetType())
EDGE = Axis("edge", DOMAIN)
# DOMAIN block in evaluation order: edge (3), node (4).
DOMAIN_AXES = (EDGE, NODE)
EXTENTS = (3, 4)


class TestFrontend:
    """Building positions nodes."""

    def test_output_axes_and_dependencies(self):
        """The node carries the axis, as passed, and has no operand."""
        node = graph.positions(GENERIC)
        assert node.output_axes == (GENERIC,)
        assert node.axis_arguments == (GENERIC,)
        assert linearize.forest(node) == [node]

    def test_axis_must_be_domain(self):
        """A PARAMETER axis has no positions."""
        with pytest.raises(ValueError, match=r"positions: only DOMAIN axes have positions; .* PARAMETER axis"):
            graph.positions(Axis("p", PARAMETER))


class TestKernel:
    """kernels.positions and kernels.evaluation_axis on their own."""

    def test_positions(self):
        """0 to n-1 along the axis, size 1 along the others."""
        out = kernels.positions(axis=-1, length=4, n_domain=2)
        np.testing.assert_array_equal(out, [[0, 1, 2, 3]])
        assert out.shape == (1, 4)
        assert out.dtype.kind == "i"

    def test_evaluation_axis_merges_the_declarations(self):
        """The evaluation's axis gives the labels a generic axis lacks; its length is the resolved one."""
        assert kernels.evaluation_axis(GENERIC, -1, DOMAIN_AXES, EXTENTS, operation="op") == (4, LABELS)

    def test_evaluation_axis_without_extents(self):
        """Without resolved lengths, the merged declaration gives the length."""
        assert kernels.evaluation_axis(GENERIC, -1, DOMAIN_AXES, (), operation="op") == (4, LABELS)

    def test_evaluation_axis_without_a_length(self):
        """No resolved length and no declared one: an error naming the operation and the axis."""
        with pytest.raises(ValueError, match=r"op: axis 'node' has no length in this evaluation"):
            kernels.evaluation_axis(GENERIC, -1, (EDGE, GENERIC), (), operation="op")


def _run(node, domain_axes=DOMAIN_AXES, extents=EXTENTS, values=None):
    state = executor.State(values or {}, domain_axes=domain_axes, domain_extents=extents)
    executor.evaluate_nodes(state, *linearize.forest(node))
    return state


class TestExecutor:
    """The executor sizes positions and group_sum by the evaluation."""

    def test_positions_at_the_evaluation_length(self):
        """A generic axis takes the evaluation's length."""
        node = graph.positions(GENERIC)
        np.testing.assert_array_equal(_run(node).values[node], [[0, 1, 2, 3]])

    def test_positions_without_a_length(self):
        """No length anywhere: ValueError at evaluation."""
        with pytest.raises(ValueError, match=r"positions: axis 'node' has no length"):
            _run(graph.positions(GENERIC), domain_axes=(EDGE, GENERIC), extents=())

    def test_positions_along_an_axis_outside_the_evaluation(self):
        """An axis the evaluation does not declare raises."""
        with pytest.raises(executor.UnsupportedOperation, match=r"got DomainAxis\('node'"):
            _run(graph.positions(GENERIC), domain_axes=(EDGE,), extents=(3,))

    def test_group_sum_onto_a_generic_axis(self):
        """Label codes and the length come from the evaluation's axis."""
        values, codes = graph.placeholder("values"), graph.placeholder("codes")
        node = values.broadcast(EDGE).group_sum(codes.broadcast(EDGE), GENERIC)
        state = _run(
            node, values={values: np.array([10.0, 20.0, 5.0]).reshape(3, 1), codes: np.array([["b"], ["c"], ["b"]])}
        )
        np.testing.assert_array_equal(state.values[node], [[0.0, 15.0, 20.0, 0.0]])

    def test_take_from_a_generic_table(self):
        """Take reads label codes by the evaluation's labels, though the table carries the axis generic."""
        codes = graph.placeholder("codes")
        node = graph.positions(GENERIC).take(codes.broadcast(EDGE), GENERIC)
        state = _run(node, values={codes: np.array([["d"], ["a"], ["b"]])})
        np.testing.assert_array_equal(state.values[node], [[3], [0], [1]])

    @pytest.mark.parametrize("make", [lambda: graph.positions(GENERIC), None], ids=["positions", "group_sum"])
    def test_generated_code_reproduces_the_evaluation(self, make):
        """The printed code takes the evaluation's length and labels, as the executor does."""
        values, codes = graph.placeholder("values"), graph.placeholder("codes")
        node = make() if make else values.broadcast(EDGE).group_sum(codes.broadcast(EDGE), GENERIC)
        inputs = {values: np.array([1.0, 2.0, 3.0]).reshape(3, 1), codes: np.array([["d"], ["a"], ["d"]])}
        state = _run(node, values=inputs)
        namespace = {**vars(numpy_ast), **vars(axes), **{f"n{n.id}": v for n, v in inputs.items()}}
        for n in linearize.forest(node):
            if n not in inputs:
                exec(numpy_ast.graph_node_to_numpy_code(n, domain_axes=DOMAIN_AXES, domain_extents=EXTENTS), namespace)
        np.testing.assert_array_equal(namespace[f"n{node.id}"], state.values[node])

    def test_generated_positions_call(self):
        """The printed call passes the evaluation's length of the axis."""
        code = numpy_ast.graph_node_to_numpy_code(
            graph.positions(GENERIC), domain_axes=DOMAIN_AXES, domain_extents=EXTENTS
        )
        assert "_positions(axis=-1, length=4, n_domain=2)" in code
