"""Evaluating take: the table is read along its axis at the positions the codes name."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import axes
from civic_digital_twins.dt_model.axes import DOMAIN, Axis, DomainAxis, SetType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor, kernels, numpy_ast

LABELS = ("oak", "pine", "lime")
SPECIES = DomainAxis("species", type=SetType(labels=LABELS))
TREE = Axis("tree", DOMAIN)
TIME = Axis("time", DOMAIN)
# DOMAIN block in evaluation order: species (3), time (2), tree (4).
DOMAIN_AXES = (SPECIES, TIME, TREE)
EXTENTS = (3, 2, 4)

# The table varies along species and time; size 1 along tree.
TABLE = np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]]).reshape(3, 2, 1)
CODES = np.array(["pine", "oak", "pine", "lime"]).reshape(1, 1, 4)
EXPECTED = np.array([[20.0, 10.0, 20.0, 30.0], [21.0, 11.0, 21.0, 31.0]]).reshape(1, 2, 4)


class TestKernel:
    """kernels.take on its own."""

    def test_labels(self):
        """Each tree reads its species' row; the species dimension is left with size 1."""
        out = kernels.take(TABLE, CODES, axis=-3, name="species", labels=LABELS, n_domain=3)
        np.testing.assert_array_equal(out, EXPECTED)

    def test_positions(self):
        """Without labels, the codes are integer positions."""
        out = kernels.take(
            TABLE, np.array([1, 0, 1, 2]).reshape(1, 1, 4), axis=-3, name="kind", labels=None, n_domain=3
        )
        np.testing.assert_array_equal(out, EXPECTED)

    def test_leading_dimensions_broadcast(self):
        """A table varying along a leading (ensemble) dimension, codes varying along another (parameter) one."""
        table = np.stack([TABLE, 2 * TABLE])[:, None]  # (2, 1, 3, 2, 1)
        codes = np.stack([CODES, np.full_like(CODES, "oak")])  # (2, 1, 1, 4)
        out = kernels.take(table, codes, axis=-3, name="species", labels=LABELS, n_domain=3)
        assert out.shape == (2, 2, 1, 2, 4)
        np.testing.assert_array_equal(out[1, 0], 2 * EXPECTED)
        np.testing.assert_array_equal(out[0, 1, 0, :, :], np.repeat(TABLE[0, :, :], 4, axis=1))

    def test_no_codes(self):
        """No trees: an empty result."""
        out = kernels.take(
            TABLE, np.array([], dtype=str).reshape(1, 1, 0), axis=-3, name="species", labels=LABELS, n_domain=3
        )
        assert out.shape == (1, 2, 0)

    def test_position_beyond_the_table(self):
        """Positions are checked against the table's extent."""
        with pytest.raises(ValueError, match=r"positions \[3\] are outside axis 'kind' \(0 to 2\)"):
            kernels.take(TABLE, np.array([3]).reshape(1, 1, 1), axis=-3, name="kind", labels=None, n_domain=3)


def _evaluate(table_value, codes_value, *, table_axes=(SPECIES, TIME)):
    """Evaluate a take of placeholder table and codes; return the two placeholders, the result and the state."""
    table = graph.placeholder("table")
    codes = graph.placeholder("codes")
    result = table.broadcast(*table_axes).take(codes.broadcast(TREE), SPECIES)
    state = executor.State({table: table_value, codes: codes_value}, domain_axes=DOMAIN_AXES, domain_extents=EXTENTS)
    executor.evaluate_nodes(state, *linearize.forest(result))
    return table, codes, result, state


class TestExecutor:
    """The executor evaluates take nodes through the kernel."""

    def test_take(self):
        """Labels read from the table; the codes are checked when evaluated."""
        _, _, result, state = _evaluate(TABLE, CODES)
        np.testing.assert_array_equal(state.values[result], EXPECTED)

    def test_table_constant_along_the_axis(self):
        """A table stored with size 1 along the axis is expanded first: every code reads the same value."""
        _, _, result, state = _evaluate(np.array([5.0, 6.0]).reshape(1, 2, 1), CODES)
        np.testing.assert_array_equal(state.values[result], np.array([5.0, 6.0]).reshape(1, 2, 1) * np.ones((1, 1, 4)))

    def test_unknown_label_at_evaluation(self):
        """Codes that are not constant are checked when evaluated."""
        with pytest.raises(ValueError, match=r"codes \['elm'\] are not labels of axis 'species'"):
            _evaluate(TABLE, np.array(["oak", "elm", "oak", "oak"]).reshape(1, 1, 4))

    def test_generated_code_reproduces_the_evaluation(self):
        """The printed code calls the same kernel and gives the executor's result."""
        table, codes, result, state = _evaluate(TABLE, CODES)
        namespace = {**vars(numpy_ast), **vars(axes), f"n{table.id}": TABLE, f"n{codes.id}": CODES}
        for node in linearize.forest(result):
            if node is not table and node is not codes:
                code = numpy_ast.graph_node_to_numpy_code(node, domain_axes=DOMAIN_AXES, domain_extents=EXTENTS)
                exec(code, namespace)
        assert "_take(" in numpy_ast.graph_node_to_numpy_code(result, domain_axes=DOMAIN_AXES)
        np.testing.assert_array_equal(namespace[f"n{result.id}"], state.values[result])

    def test_generated_code_on_an_unlabelled_axis(self):
        """Without labels, the generated call passes labels=None."""
        kind = Axis("kind", DOMAIN)
        node = graph.placeholder("table").broadcast(kind).take(graph.placeholder("codes").broadcast(TREE), kind)
        assert "labels=None" in numpy_ast.graph_node_to_numpy_code(node, domain_axes=(kind, TREE))

    def test_axis_outside_the_evaluation(self):
        """Looking up along an axis the evaluation does not declare raises."""
        table = graph.placeholder("table")
        codes = graph.placeholder("codes")
        result = table.broadcast(SPECIES).take(codes.broadcast(TREE), SPECIES)
        state = executor.State({table: TABLE[:, 0, 0], codes: CODES[0, 0]}, domain_axes=(TREE,), domain_extents=(4,))
        with pytest.raises(executor.UnsupportedOperation, match=r"got DomainAxis\('species'"):
            executor.evaluate_nodes(state, *linearize.forest(result))
