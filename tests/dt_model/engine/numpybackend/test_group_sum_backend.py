"""Evaluating group_sum: the values are added up into the positions the codes name."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import axes
from civic_digital_twins.dt_model.axes import DOMAIN, Axis, DomainAxis, SetType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor, kernels, numpy_ast

LABELS = ("a", "b", "c", "d")
NODE = DomainAxis("node", type=SetType(labels=LABELS))
EDGE = Axis("edge", DOMAIN)
MODE = Axis("mode", DOMAIN)
# DOMAIN block in evaluation order: edge (3), mode (2), node (4).
DOMAIN_AXES = (EDGE, MODE, NODE)
EXTENTS = (3, 2, 4)

# The values vary along edge and mode; size 1 along node.
VALUES = np.array([[10.0, 1.0], [20.0, 2.0], [5.0, 3.0]]).reshape(3, 2, 1)
CODES = np.array(["b", "c", "b"]).reshape(3, 1, 1)
# Node a and d receive nothing; b gets edges 0 and 2, c gets edge 1.
EXPECTED = np.array([[0.0, 15.0, 20.0, 0.0], [0.0, 4.0, 2.0, 0.0]]).reshape(1, 2, 4)


def _kernel(values, codes, labels=LABELS):
    return kernels.group_sum(values, codes, axis=-1, over=(-3,), length=4, name="node", labels=labels, n_domain=3)


class TestKernel:
    """kernels.group_sum on its own."""

    def test_labels(self):
        """Each edge's value is added into its node; the edge dimension is left with size 1."""
        np.testing.assert_array_equal(_kernel(VALUES, CODES), EXPECTED)

    def test_positions(self):
        """Without labels, the codes are integer positions."""
        out = _kernel(VALUES, np.array([1, 2, 1]).reshape(3, 1, 1), labels=None)
        np.testing.assert_array_equal(out, EXPECTED)

    def test_matches_the_one_hot_sum(self):
        """The result equals the sum over the entities of the values times a one-hot mask."""
        rng = np.random.default_rng(0)
        values = rng.normal(size=(3, 2, 1))
        codes = rng.integers(0, 4, size=(3, 1, 1))
        mask = codes == np.arange(4).reshape(1, 1, 4)
        np.testing.assert_allclose(_kernel(values, codes, labels=None), (values * mask).sum(axis=0, keepdims=True))

    def test_leading_dimensions_broadcast(self):
        """Values varying along a leading (ensemble) dimension, codes varying along another (parameter) one."""
        values = np.stack([VALUES, 2 * VALUES])[:, None]  # (2, 1, 3, 2, 1)
        codes = np.stack([CODES, np.full_like(CODES, "a")])  # (2, 3, 1, 1)
        out = _kernel(values, codes)
        assert out.shape == (2, 2, 1, 2, 4)
        np.testing.assert_array_equal(out[1, 0], 2 * EXPECTED)
        np.testing.assert_array_equal(out[0, 1, 0, :, 0], VALUES.sum(axis=0)[:, 0])

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (np.bool_, np.int64),
            (np.int32, np.int64),
            (np.float32, np.float32),
            (np.float64, np.float64),
            (object, object),
        ],
    )
    def test_dtype_of_the_sum(self, dtype, expected):
        """The result has the dtype numpy.sum gives: booleans are counted as integers."""
        out = _kernel(np.ones((3, 1, 1), dtype=dtype), CODES)
        assert out.dtype == np.dtype(expected)
        np.testing.assert_array_equal(out[0, 0], [0, 2, 1, 0])

    def test_no_entities(self):
        """No edges: every node gets 0."""
        out = _kernel(np.zeros((0, 2, 1)), np.array([], dtype=str).reshape(0, 1, 1))
        np.testing.assert_array_equal(out, np.zeros((1, 2, 4)))

    def test_values_varying_along_the_axis(self):
        """Values with more than one entry along the receiving axis raise rather than being added up wrongly."""
        with pytest.raises(ValueError, match=r"group_sum: the values or the codes have size 4 along axis 'node'"):
            _kernel(np.ones((3, 2, 4)), CODES)

    def test_position_beyond_the_axis(self):
        """Positions are checked against the axis's length."""
        with pytest.raises(ValueError, match=r"group_sum: positions \[4\] are outside axis 'node' \(0 to 3\)"):
            _kernel(VALUES, np.array([4, 0, 0]).reshape(3, 1, 1), labels=None)


def _evaluate(values_value, codes_value, *, values_axes=(EDGE, MODE)):
    """Evaluate a group_sum of placeholder values and codes; return the two placeholders, the result and the state."""
    values = graph.placeholder("values")
    codes = graph.placeholder("codes")
    result = values.broadcast(*values_axes).group_sum(codes.broadcast(EDGE), NODE)
    state = executor.State({values: values_value, codes: codes_value}, domain_axes=DOMAIN_AXES, domain_extents=EXTENTS)
    executor.evaluate_nodes(state, *linearize.forest(result))
    return values, codes, result, state


class TestExecutor:
    """The executor evaluates group_sum nodes through the kernel."""

    def test_group_sum(self):
        """Labels name the receiving nodes; the codes are checked when evaluated."""
        _, _, result, state = _evaluate(VALUES, CODES)
        np.testing.assert_array_equal(state.values[result], EXPECTED)

    def test_values_constant_along_the_entities(self):
        """Values stored with size 1 along the edges are expanded first: each edge adds the value once."""
        _, _, result, state = _evaluate(np.array([1.0, 2.0]).reshape(1, 2, 1), CODES)
        np.testing.assert_array_equal(state.values[result], np.array([[0, 2, 1, 0], [0, 4, 2, 0]]).reshape(1, 2, 4))

    def test_codes_constant_along_the_entities(self):
        """Codes stored with size 1 along the edges are expanded too: every edge goes to the same node."""
        _, _, result, state = _evaluate(VALUES, np.array("d").reshape(1, 1, 1))
        np.testing.assert_array_equal(state.values[result][0, :, 3], VALUES.sum(axis=0)[:, 0])

    def test_unknown_label_at_evaluation(self):
        """Codes that are not constant are checked when evaluated."""
        with pytest.raises(ValueError, match=r"group_sum: codes \['z'\] are not labels of axis 'node'"):
            _evaluate(VALUES, np.array(["a", "z", "a"]).reshape(3, 1, 1))

    def test_generated_code_reproduces_the_evaluation(self):
        """The printed code calls the same kernel and gives the executor's result."""
        values, codes, result, state = _evaluate(VALUES, CODES)
        namespace = {**vars(numpy_ast), **vars(axes), f"n{values.id}": VALUES, f"n{codes.id}": CODES}
        for node in linearize.forest(result):
            if node is not values and node is not codes:
                code = numpy_ast.graph_node_to_numpy_code(node, domain_axes=DOMAIN_AXES, domain_extents=EXTENTS)
                exec(code, namespace)
        assert "_group_sum(" in numpy_ast.graph_node_to_numpy_code(result, domain_axes=DOMAIN_AXES)
        np.testing.assert_array_equal(namespace[f"n{result.id}"], state.values[result])

    def test_generated_code_on_an_unlabelled_axis(self):
        """Without labels, the generated call passes labels=None."""
        sized = DomainAxis("sized", type=SetType(length=4))
        node = graph.placeholder("values").broadcast(EDGE).group_sum(graph.placeholder("codes").broadcast(EDGE), sized)
        assert "labels=None" in numpy_ast.graph_node_to_numpy_code(node, domain_axes=(EDGE, sized))

    def test_axis_outside_the_evaluation(self):
        """Adding up into an axis the evaluation does not declare raises."""
        values = graph.placeholder("values")
        codes = graph.placeholder("codes")
        result = values.broadcast(EDGE).group_sum(codes.broadcast(EDGE), NODE)
        state = executor.State(
            {values: VALUES[:, 0, 0], codes: CODES[:, 0, 0]}, domain_axes=(EDGE,), domain_extents=(3,)
        )
        with pytest.raises(executor.UnsupportedOperation, match=r"got \(DomainAxis\('node'"):
            executor.evaluate_nodes(state, *linearize.forest(result))
