"""The public graph helpers (``civic_digital_twins.dt_model.graph``) on indexes and scalars."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from civic_digital_twins.dt_model import ConstIndex, graph
from civic_digital_twins.dt_model.axes import DomainAxis
from civic_digital_twins.dt_model.engine.frontend import linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor

T = DomainAxis("t")
VALUES = np.array([-1.0, 0.25, 0.5, 2.0])
X = ConstIndex("x", VALUES, axes=(T,))


def _evaluate(node: graph.Node) -> np.ndarray:
    state = executor.State({}, domain_axes=(T,), domain_extents=(len(VALUES),))
    executor.evaluate_nodes(state, *linearize.forest(node))
    return state.values[node]


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        pytest.param(lambda: graph.minimum(graph.maximum(X, 0.0), 1.0), np.clip(VALUES, 0.0, 1.0), id="clamp"),
        pytest.param(lambda: graph.minimum(1.0, X), np.minimum(1.0, VALUES), id="minimum-scalar-first"),
        pytest.param(lambda: graph.logical_and(X > 0.0, X < 1.0), (VALUES > 0) & (VALUES < 1), id="and"),
        pytest.param(lambda: graph.logical_or(X < 0.0, X > 1.0), (VALUES < 0) | (VALUES > 1), id="or"),
        pytest.param(lambda: graph.logical_xor(X > 0.0, X > 1.0), (VALUES > 0) ^ (VALUES > 1), id="xor"),
        pytest.param(lambda: graph.logical_not(X > 0.0), ~(VALUES > 0), id="not"),
        pytest.param(lambda: graph.where(X < 0.0, 0.0, X), np.where(VALUES < 0, 0.0, VALUES), id="where-scalar"),
        pytest.param(lambda: graph.exp(0.0) * X, VALUES, id="unary-scalar"),
        pytest.param(lambda: graph.sqrt(graph.abs(X)), np.sqrt(np.abs(VALUES)), id="sqrt-abs"),
        pytest.param(lambda: graph.sign(X), np.sign(VALUES), id="sign"),
        pytest.param(lambda: graph.floor(X), np.floor(VALUES), id="floor"),
        pytest.param(lambda: graph.ceil(X), np.ceil(VALUES), id="ceil"),
        pytest.param(lambda: graph.round(X * 2.0), np.round(VALUES * 2.0), id="round"),
    ],
)
def test_helpers_take_indexes_and_scalars(build, expected):
    """Each helper mirrors its NumPy namesake; indexes and scalars are accepted as operands."""
    np.testing.assert_array_equal(_evaluate(build()), expected)
