"""Tests for GenericIndex, Index, and TimeseriesIndex."""

# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
from scipy import stats

from civic_digital_twins.dt_model import (
    AxesInferenceWarning,
    ConstIndex,
    ConstTimeseriesIndex,
    GenericIndex,
    Index,
    TimeseriesIndex,
    inputs,
)
from civic_digital_twins.dt_model.axes import DOMAIN, TIME_AXIS, Axis, DomainAxis, SetType, TimeType
from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor
from civic_digital_twins.dt_model.model.index import (
    CategoricalIndex,
    ConditionalCategoricalIndex,
    Distribution,
    DistributionIndex,
    named_shape,
)


def test_timeseries_index_construction():
    """Test basic construction of a TimeseriesIndex — node is an array_placeholder over axes=(TIME_AXIS,)."""
    values = np.array([1.0, 2.0, 3.0])
    idx = TimeseriesIndex("cap", values)
    assert idx.name == "cap"
    assert isinstance(idx.node, graph.array_placeholder)
    assert idx.node.output_axes == (TIME_AXIS,)
    default = idx.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, values)


def test_timeseries_index_value_attribute():
    """Test that concrete_default holds the numpy array."""
    values = np.array([10.0, 20.0, 30.0])
    idx = TimeseriesIndex("cap", values)
    default = idx.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, values)


def test_timeseries_index_evaluation():
    """Test that the TimeseriesIndex node evaluates to its values when state is provided."""
    values = np.array([10.0, 20.0, 30.0])
    idx = TimeseriesIndex("cap", values)
    plan = linearize.forest(idx.node)
    state = executor.State({idx.node: values})
    executor.evaluate_nodes(state, *plan)
    assert np.array_equal(state.values[idx.node], values)


def test_timeseries_index_str():
    """Test the string representation of a TimeseriesIndex."""
    idx = TimeseriesIndex("cap", np.array([1.0, 2.0]))
    assert str(idx) == "timeseries_idx([1.0, 2.0])"


def test_timeseries_index_in_arithmetic():
    """Test that a TimeseriesIndex node participates correctly in formulas (state provided)."""
    values = np.array([10.0, 20.0, 30.0])
    idx = TimeseriesIndex("cap", values)
    halved = idx.node * graph.constant(0.5)
    plan = linearize.forest(halved)
    state = executor.State({idx.node: values})
    executor.evaluate_nodes(state, *plan)
    assert np.allclose(state.values[halved], [5.0, 10.0, 15.0])


# ---------------------------------------------------------------------------
# TimeseriesIndex — placeholder (no values)
# ---------------------------------------------------------------------------


def test_timeseries_index_no_values():
    """Test construction of a TimeseriesIndex with no values (placeholder mode)."""
    idx = TimeseriesIndex("inflow")
    assert isinstance(idx.node, graph.array_placeholder)
    assert idx.node.output_axes == (TIME_AXIS,)
    assert idx.is_abstract


def test_timeseries_index_placeholder_raises_without_state():
    """Test that evaluating a value-less TimeseriesIndex without a state entry raises."""
    idx = TimeseriesIndex("inflow")
    plan = linearize.forest(idx.node)
    state = executor.State({})
    with pytest.raises(executor.PlaceholderValueNotProvided):
        executor.evaluate_nodes(state, *plan)


def test_timeseries_index_placeholder_evaluates_with_state():
    """Test that a value-less TimeseriesIndex evaluates correctly when state is provided."""
    idx = TimeseriesIndex("inflow")
    values = np.array([1.0, 2.0, 3.0])
    plan = linearize.forest(idx.node)
    state = executor.State({idx.node: values})
    executor.evaluate_nodes(state, *plan)
    assert np.array_equal(state.values[idx.node], values)


def test_timeseries_index_str_placeholder():
    """Test the string representation of a placeholder TimeseriesIndex."""
    idx = TimeseriesIndex("inflow")
    assert str(idx) == "timeseries_idx(placeholder)"


# ---------------------------------------------------------------------------
# TimeseriesIndex — formula mode (graph.Node as value)
# ---------------------------------------------------------------------------


def test_timeseries_index_formula_construction():
    """TimeseriesIndex accepts a graph.Node and reuses it directly as its node."""
    ts = TimeseriesIndex("inflow")
    formula = ts.node * ts.node
    result = TimeseriesIndex("outflow", formula)
    assert isinstance(result.node, graph.multiply)
    assert result.node is formula


def test_timeseries_index_formula_str():
    """String representation in formula mode."""
    ts = TimeseriesIndex("inflow")
    result = TimeseriesIndex("outflow", ts.node * ts.node)
    assert str(result).startswith("timeseries_idx(")


def test_timeseries_index_formula_evaluation():
    """TimeseriesIndex in formula mode evaluates correctly."""
    ts = TimeseriesIndex("inflow")
    result = TimeseriesIndex("outflow", ts.node * ts.node)
    plan = linearize.forest(result.node)
    values = np.array([2.0, 3.0, 4.0])
    state = executor.State({ts.node: values})
    executor.evaluate_nodes(state, *plan)
    assert np.allclose(state.values[result.node], values**2)


def test_timeseries_index_formula_mode():
    """TimeseriesIndex in formula mode wraps the given graph node."""
    ts = TimeseriesIndex("inflow")
    result = TimeseriesIndex("outflow", ts.node * graph.constant(2.0))
    assert result.node is not None


def test_timeseries_index_formula_via_operators():
    """TimeseriesIndex formula mode works with GenericIndex operators."""
    ts = TimeseriesIndex("inflow")
    result = TimeseriesIndex("outflow", ts * ts)
    plan = linearize.forest(result.node)
    values = np.array([2.0, 3.0, 4.0])
    state = executor.State({ts.node: values})
    executor.evaluate_nodes(state, *plan)
    assert np.allclose(state.values[result.node], values**2)


# ---------------------------------------------------------------------------
# GenericIndex arithmetic operators
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Placeholder-based node behavior tests
# ---------------------------------------------------------------------------


def test_index_scalar_creates_placeholder():
    """Index(scalar) creates a graph.placeholder node (value lives in model layer)."""
    idx = Index("cost", 8.0)
    assert isinstance(idx.node, graph.placeholder)
    assert idx.concrete_default == 8.0


def test_const_index_scalar_creates_constant():
    """ConstIndex always creates a graph.constant node regardless of the argument type."""
    idx = ConstIndex("cost", 8.0)
    assert isinstance(idx.node, graph.constant)
    assert idx.concrete_default == 8.0


def test_timeseries_index_array_creates_array_placeholder():
    """TimeseriesIndex(arr) creates an array_placeholder node over axes=(TIME_AXIS,)."""
    arr = np.array([1.0, 2.0, 3.0])
    idx = TimeseriesIndex("ts", arr)
    assert isinstance(idx.node, graph.array_placeholder)
    assert idx.node.output_axes == (TIME_AXIS,)
    default = idx.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, arr)


def test_const_timeseries_index_creates_array_constant():
    """ConstTimeseriesIndex always creates an array_constant node over axes=(TIME_AXIS,)."""
    arr = np.array([1.0, 2.0, 3.0])
    idx = ConstTimeseriesIndex("ts", arr)
    assert isinstance(idx.node, graph.array_constant)
    assert idx.node.output_axes == (TIME_AXIS,)


# ---------------------------------------------------------------------------
# TimeseriesIndex / ConstTimeseriesIndex as Index specializations
#
# Regression suite for time-only parity: the timeseries types are thin
# ``axes=(TIME_AXIS,)`` specializations of Index / ConstIndex, but their
# public API/behaviour must be unchanged.
# ---------------------------------------------------------------------------


def test_timeseries_index_is_index_specialization():
    """TimeseriesIndex is an Index fixing axes=(TIME_AXIS,)."""
    assert issubclass(TimeseriesIndex, Index)
    ts = TimeseriesIndex("ts", np.array([1.0]))
    assert isinstance(ts, Index)
    assert ts.axes == (TIME_AXIS,)


def test_timeseries_index_output_axes_is_time_axis():
    """TimeseriesIndex.output_axes is exactly (TIME_AXIS,) in every mode."""
    from civic_digital_twins.dt_model.axes import TIME_AXIS

    placeholder_idx = TimeseriesIndex("inflow")
    array_idx = TimeseriesIndex("cap", np.array([1.0, 2.0, 3.0]))
    formula_idx = TimeseriesIndex("outflow", array_idx.node * graph.constant(2.0))
    const_idx = ConstTimeseriesIndex("demand", np.array([1.0, 2.0]))

    assert placeholder_idx.output_axes == (TIME_AXIS,)
    assert array_idx.output_axes == (TIME_AXIS,)
    assert formula_idx.output_axes == (TIME_AXIS,)
    assert const_idx.output_axes == (TIME_AXIS,)


def test_timeseries_index_repr_unchanged():
    """TimeseriesIndex/ConstTimeseriesIndex __repr__ strings are unchanged."""
    assert str(TimeseriesIndex("inflow")) == "timeseries_idx(placeholder)"
    assert str(TimeseriesIndex("cap", np.array([1.0, 2.0]))) == "timeseries_idx([1.0, 2.0])"
    assert str(ConstTimeseriesIndex("demand", np.array([10.0, 20.0]))) == "const_timeseries_idx([10.0, 20.0])"


def test_const_timeseries_index_node_exact_type_is_array_constant():
    """ConstTimeseriesIndex.node's exact type is unchanged (executor dispatch relies on this)."""
    idx = ConstTimeseriesIndex("demand", np.array([1.0, 2.0, 3.0]))
    assert type(idx.node) is graph.array_constant


# ---------------------------------------------------------------------------
# Index(axes=...) — the domain-carrying mode of the unified index
# ---------------------------------------------------------------------------


def test_index_fixed_array_creates_array_placeholder_and_deduces_sizes():
    """Index(array, axes=...) creates an array_placeholder and deduces per-axis sizes."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    idx = Index("field", arr, axes=(x, y))
    assert idx.name == "field"
    assert type(idx.node) is graph.array_placeholder
    assert idx.output_axes == (x, y)
    assert idx.axes == (x, y)
    assert idx.sizes == {"x": 2, "y": 3}
    default = idx.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, arr)
    assert idx.is_abstract is False


def test_index_bare_placeholder_with_axes():
    """Index(axes=...) with no value is a bare domain-carrying placeholder (abstract)."""
    x = Axis("x", DOMAIN)
    idx = Index("field", axes=(x,))
    assert type(idx.node) is graph.array_placeholder
    assert idx.output_axes == (x,)
    assert idx.is_abstract is True
    assert idx.concrete_default is None
    assert idx.sizes == {}


def test_index_array_rank_must_match_declared_axes():
    """A concrete array's rank must match the number of declared axes."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    with pytest.raises(ValueError):
        Index("field", np.array([1.0, 2.0]), axes=(x, y))


def test_index_axes_declaration_is_three_valued():
    """axes= distinguishes 'undeclared' (None) from 'declared scalar' (())."""
    x = Axis("x", DOMAIN)
    assert Index("scalar", 5.0).axes is None
    assert Index("scalar", 5.0, axes=()).axes == ()
    # An empty declaration is scalar: node is a plain placeholder, not an array one.
    assert type(Index("scalar", 5.0, axes=()).node) is graph.placeholder
    assert Index("scalar", 5.0, axes=()).output_axes == ()
    assert Index("field", axes=(x,)).axes == (x,)


def test_index_formula_mode_with_axes():
    """Index(formula_node, axes=...) reuses the formula node directly."""
    x = Axis("x", DOMAIN)
    base = Index("base", np.array([1.0, 2.0]), axes=(x,))
    formula = Index("derived", base.node * graph.constant(2.0), axes=(x,))
    assert formula.node is not base.node
    assert isinstance(formula.node, graph.multiply)
    assert formula.is_abstract is False
    assert formula.concrete_default is None
    assert formula.sizes == {}


def test_index_repr_covers_all_domain_carrying_modes():
    """Index repr distinguishes placeholder, fixed-array, and formula modes when axes are declared."""
    x = Axis("x", DOMAIN)
    axes_repr = f"axes={(x,)!r}"
    assert repr(Index("f", axes=(x,))) == f"idx('f', placeholder, {axes_repr})"
    assert repr(Index("f", np.array([1.0, 2.0]), axes=(x,))) == f"idx('f', [1.0, 2.0], {axes_repr})"
    formula = Index("f", Index("b", np.array([1.0]), axes=(x,)).node + graph.constant(1.0), axes=(x,))
    assert repr(formula) == f"idx('f', <formula>, {axes_repr})"


def test_index_with_axes_is_generic_index():
    """A domain-carrying Index is an ordinary GenericIndex."""
    idx = Index("field", axes=(Axis("x", DOMAIN),))
    assert isinstance(idx, GenericIndex)
    assert isinstance(idx, Index)


def test_index_with_axes_evaluation():
    """A fixed-array domain-carrying Index evaluates to its provided values."""
    x = Axis("x", DOMAIN)
    arr = np.array([1.0, 2.0, 3.0])
    idx = Index("field", arr, axes=(x,))
    plan = linearize.forest(idx.node)
    state = executor.State({idx.node: arr})
    executor.evaluate_nodes(state, *plan)
    assert np.array_equal(state.values[idx.node], arr)


def test_index_unwraps_any_generic_index_to_its_node():
    """Index(name, other_index) reuses the other index's node, whatever its shape."""
    ts = TimeseriesIndex("ts", np.array([1.0, 2.0]))
    reused = Index("reused", ts)
    assert reused.node is ts.node
    assert reused.output_axes == (TIME_AXIS,)


# ---------------------------------------------------------------------------
# Formula-mode axes= verification (verify, never override)
# ---------------------------------------------------------------------------


def test_index_formula_axes_mismatch_raises():
    """A declared axes= that contradicts the formula's inferred axes raises ValueError."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    base = Index("base", np.array([1.0, 2.0]), axes=(x,))
    with pytest.raises(ValueError, match="do not match"):
        Index("derived", base.node * graph.constant(2.0), axes=(y,))


def test_index_formula_axes_compared_as_a_set():
    """Declared axes are matched as a set — inferred order is a traversal artifact."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    a = Index("a", np.array([1.0, 2.0]), axes=(x,))
    b = Index("b", np.array([1.0, 2.0, 3.0]), axes=(y,))
    formula = a.node * b.node
    assert formula.output_axes == (x, y)
    # The reversed declaration is equally valid: the formula could as easily
    # have been written b * a, which infers (y, x) for the same value.
    idx = Index("outer", formula, axes=(y, x))
    assert idx.axes == (y, x)
    assert idx.output_axes == (x, y)


def test_index_formula_empty_axes_asserts_scalar():
    """axes=() on a formula asserts the result is scalar, and fails when it is not."""
    x = Axis("x", DOMAIN)
    scalar = Index("scalar", graph.constant(1.0) + graph.constant(2.0), axes=())
    assert scalar.output_axes == ()
    base = Index("base", np.array([1.0, 2.0]), axes=(x,))
    with pytest.raises(ValueError, match="do not match"):
        Index("not_scalar", base.node * graph.constant(2.0), axes=())


def test_index_formula_undeclared_axes_are_not_verified():
    """axes=None declares nothing: the formula's inferred axes are accepted as-is."""
    x = Axis("x", DOMAIN)
    base = Index("base", np.array([1.0, 2.0]), axes=(x,))
    derived = Index("derived", base.node * graph.constant(2.0))
    assert derived.axes is None
    assert derived.output_axes == (x,)


def test_timeseries_index_formula_verifies_the_time_axis():
    """TimeseriesIndex fixes axes=(TIME_AXIS,), so a non-time formula is rejected."""
    ts = TimeseriesIndex("ts", np.array([1.0, 2.0]))
    TimeseriesIndex("scaled", ts.node * graph.constant(2.0))
    with pytest.raises(ValueError, match="do not match"):
        TimeseriesIndex("collapsed", graph.constant(1.0) + graph.constant(2.0))


# ---------------------------------------------------------------------------
# Surprising-inference warning on undeclared formulas
# ---------------------------------------------------------------------------


def test_index_warns_on_emergent_outer_product():
    """Combining operands with disjoint axes broadens the result and warns."""
    space = Axis("space", DOMAIN)
    time_series = TimeseriesIndex("a", np.array([1.0, 2.0]))
    field = Index("b", np.array([1.0, 2.0, 3.0]), axes=(space,))
    with pytest.warns(AxesInferenceWarning, match="broader than any single operand"):
        Index("c", time_series.node * field.node)


def test_index_declared_axes_suppress_the_warning(recwarn):
    """Declaring axes= states the intent, so the outer product is no longer surprising."""
    space = Axis("space", DOMAIN)
    time_series = TimeseriesIndex("a", np.array([1.0, 2.0]))
    field = Index("b", np.array([1.0, 2.0, 3.0]), axes=(space,))
    Index("c", time_series.node * field.node, axes=(TIME_AXIS, space))
    assert len(recwarn) == 0


def test_index_shared_axes_do_not_warn(recwarn):
    """Operands that already carry the result's axes produce nothing new to flag."""
    a = TimeseriesIndex("a", np.array([1.0, 2.0]))
    b = TimeseriesIndex("b", np.array([3.0, 4.0]))
    Index("c", a.node + b.node)
    assert len(recwarn) == 0


def test_index_scalar_broadcast_does_not_warn(recwarn):
    """Broadcasting a scalar against a domain-carrying operand introduces no new axis."""
    a = TimeseriesIndex("a", np.array([1.0, 2.0]))
    Index("c", a.node + graph.constant(5.0))
    assert len(recwarn) == 0


def test_index_warns_on_emergent_outer_product_in_a_where():
    """The warning covers where(), not just binary operators."""
    space = Axis("space", DOMAIN)
    time_series = TimeseriesIndex("a", np.array([1.0, 2.0]))
    field = Index("b", np.array([1.0, 2.0, 3.0]), axes=(space,))
    cond = graph.greater(time_series.node, graph.constant(0.0))
    with pytest.warns(AxesInferenceWarning):
        Index("c", graph.where(cond, field.node, graph.constant(0.0)))


def test_index_warns_on_emergent_outer_product_in_a_piecewise():
    """The warning covers multi-clause nodes such as graph.piecewise."""
    space = Axis("space", DOMAIN)
    time_series = TimeseriesIndex("a", np.array([1.0, 2.0]))
    field = Index("b", np.array([1.0, 2.0, 3.0]), axes=(space,))
    with pytest.warns(AxesInferenceWarning):
        Index("c", graph.piecewise((field.node, time_series.node > 0.0), (0.0, True)))


def test_index_piecewise_over_one_axis_does_not_warn(recwarn):
    """A piecewise whose clauses all live on the same axis introduces nothing new."""
    time_series = TimeseriesIndex("a", np.array([1.0, 2.0]))
    Index("c", graph.piecewise((time_series.node, time_series.node > 0.0), (0.0, True)))
    assert len(recwarn) == 0


def test_index_unsigned_function_call_warns():
    """A function_call's union may over-estimate, so an unsigned one always warns."""
    a = TimeseriesIndex("a", np.array([1.0, 2.0]))
    with pytest.warns(AxesInferenceWarning, match="function_call"):
        Index("r", graph.function_call("reduce", a.node))


def test_index_scalar_function_call_does_not_warn(recwarn):
    """A function_call over scalar arguments has an empty union: nothing to over-estimate."""
    Index("r", graph.function_call("scale", graph.constant(2.0)))
    assert len(recwarn) == 0


def test_index_signed_function_call_does_not_warn(recwarn):
    """A functor declaring output_axes makes the inference exact, so no warning."""
    a = TimeseriesIndex("a", np.array([1.0, 2.0]))
    functor = executor.NumpyBackend.adapt(lambda x: x.sum(axis=-1), output_axes=())
    reduced = Index("r", graph.function_call("reduce", a.node, functor=functor))
    assert reduced.output_axes == ()
    assert len(recwarn) == 0


_SPACE = Axis("space", DOMAIN)


def _disjoint_operands() -> tuple[TimeseriesIndex, Index]:
    return TimeseriesIndex("a", np.array([1.0, 2.0])), Index("b", np.array([1.0, 2.0, 3.0]), axes=(_SPACE,))


@pytest.mark.parametrize(
    "wrap",
    [
        pytest.param(lambda n: graph.exp(n), id="exp"),
        pytest.param(lambda n: n + 1.0, id="plus-scalar"),
        pytest.param(lambda n: -n, id="negate"),
        pytest.param(lambda n: graph.where(n > 0.0, n, 0.0), id="where"),
    ],
)
def test_index_warns_on_an_outer_product_inside_the_formula(wrap):
    """An outer product anywhere in the formula warns, not only at its root."""
    a, b = _disjoint_operands()
    with pytest.warns(AxesInferenceWarning, match="broader than any single operand"):
        Index("c", wrap(a * b))


def test_index_warns_on_an_unsigned_function_call_inside_the_formula():
    """An unsigned function_call anywhere in the formula warns."""
    a, _ = _disjoint_operands()
    with pytest.warns(AxesInferenceWarning, match="function_call"):
        Index("r", graph.function_call("smooth", a.node) * 2.0)


def test_index_outer_product_reduced_along_one_of_its_axes_warns(recwarn):
    """An outer product warns even when a reduction removes its axes; declaring the result's axes silences it."""
    a, b = _disjoint_operands()
    with pytest.warns(AxesInferenceWarning, match="broader than any single operand"):
        Index("c", (a * b).sum(axis=_SPACE))
    recwarn.clear()
    Index("d", (a * b).sum(axis=_SPACE), axes=(TIME_AXIS,))
    assert len(recwarn) == 0


def test_index_formula_stops_at_other_formula_indexes(recwarn):
    """An index built from a formula was checked when created: using it later does not warn again."""
    a, b = _disjoint_operands()
    product = Index("ab", a * b, axes=(TIME_AXIS, _SPACE))
    Index("c", graph.exp(product) + 1.0)
    Index("d", product)
    assert len(recwarn) == 0


# ---------------------------------------------------------------------------
# Reduction-axis default resolution
# ---------------------------------------------------------------------------


def test_reduction_defaults_to_unique_non_time_domain_axis():
    """On a single-DOMAIN-axis index, a no-axis reduction defaults to that axis, not time."""
    x = Axis("x", DOMAIN)
    idx = Index("field", np.array([1.0, 2.0, 3.0]), axes=(x,))
    node = idx.sum()
    assert isinstance(node, graph.project_using_sum)
    assert node.axis == x


def test_reduction_requires_explicit_axis_when_multiple_domain_axes():
    """On a multi-DOMAIN-axis index, a no-axis reduction is ambiguous and raises."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    idx = Index("field", np.array([[1.0, 2.0], [3.0, 4.0]]), axes=(x, y))
    with pytest.raises(ValueError, match="explicit axis="):
        idx.sum()
    # An explicit axis resolves the ambiguity.
    node = idx.sum(axis=y)
    assert isinstance(node, graph.project_using_sum)
    assert node.axis == y


def test_reduction_without_a_domain_axis_requires_an_explicit_axis():
    """A scalar index has no dimension to reduce, so no default can be inferred.

    It used to fall back to the time axis, reproducing a "reduce the last
    dimension" convention from when every array was a timeseries.  The executor
    now reduces the dimension an axis *names*, so that fallback would ask it to
    reduce a time axis the evaluation need not carry.
    """
    idx = Index("scalar", 5.0)
    with pytest.raises(ValueError, match="carries no DOMAIN axis"):
        idx.sum()


# ---------------------------------------------------------------------------
# ConstIndex(axes=...) — value baked into the graph as an array_constant
# ---------------------------------------------------------------------------


def test_const_index_with_axes_creates_array_constant():
    """ConstIndex(axes=...) bakes its values into an array_constant node carrying its axes."""
    x = Axis("x", DOMAIN)
    y = Axis("y", DOMAIN)
    arr = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    idx = ConstIndex("field", arr, axes=(x, y))
    assert type(idx.node) is graph.array_constant
    assert idx.output_axes == (x, y)
    assert idx.axes == (x, y)
    assert idx.sizes == {"x": 2, "y": 3}
    assert idx.is_abstract is False


def test_const_index_without_axes_is_scalar_constant():
    """ConstIndex with no declared axes keeps building a plain scalar constant."""
    idx = ConstIndex("factor", 2.5)
    assert type(idx.node) is graph.constant
    assert idx.output_axes == ()
    assert idx.axes is None
    assert idx.sizes == {}


def test_const_index_with_axes_repr_roundtrips_axes():
    """ConstIndex repr surfaces name, values, and declared axes when domain-carrying."""
    x = Axis("x", DOMAIN)
    idx = ConstIndex("field", np.array([1.0, 2.0]), axes=(x,))
    assert repr(idx) == f"const_idx('field', [1.0, 2.0], axes={(x,)!r})"


# ---------------------------------------------------------------------------
# GenericIndex arithmetic operators (original section)
# ---------------------------------------------------------------------------


def _eval(node: graph.Node) -> np.ndarray:
    """Evaluate a graph node with no external placeholder values."""
    state = executor.State({})
    executor.evaluate_nodes(state, *linearize.forest(node))
    return state.values[node]


def test_generic_index_is_abstract():
    """GenericIndex cannot be instantiated directly."""
    with pytest.raises(TypeError):
        GenericIndex()  # type: ignore[abstract]


def test_index_is_generic_index():
    """Index is a subclass of GenericIndex."""
    assert issubclass(Index, GenericIndex)
    assert isinstance(Index("x", 1.0), GenericIndex)


def test_timeseries_index_is_generic_index():
    """TimeseriesIndex is a subclass of GenericIndex."""
    assert isinstance(TimeseriesIndex("ts", np.array([1.0])), GenericIndex)


def test_index_add_scalar():
    """Index + scalar produces an add node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = idx + 2.0
    assert isinstance(node, graph.add)
    assert np.isclose(_eval(node), 5.0)


def test_index_radd_scalar():
    """Scalar + index produces an add node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = 2.0 + idx
    assert isinstance(node, graph.add)
    assert np.isclose(_eval(node), 5.0)


def test_index_sub():
    """Index - scalar produces a subtract node with the correct value."""
    idx = ConstIndex("a", 5.0)
    node = idx - 2.0
    assert isinstance(node, graph.subtract)
    assert np.isclose(_eval(node), 3.0)


def test_index_rsub():
    """Scalar - index produces a subtract node with the correct value."""
    idx = ConstIndex("a", 2.0)
    node = 5.0 - idx
    assert isinstance(node, graph.subtract)
    assert np.isclose(_eval(node), 3.0)


def test_index_mul_scalar():
    """Index * scalar produces a multiply node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = idx * 4.0
    assert isinstance(node, graph.multiply)
    assert np.isclose(_eval(node), 12.0)


def test_index_rmul_scalar():
    """Scalar * index produces a multiply node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = 4.0 * idx
    assert isinstance(node, graph.multiply)
    assert np.isclose(_eval(node), 12.0)


def test_index_truediv():
    """Index / scalar produces a divide node with the correct value."""
    idx = ConstIndex("a", 6.0)
    node = idx / 2.0
    assert isinstance(node, graph.divide)
    assert np.isclose(_eval(node), 3.0)


def test_index_rtruediv():
    """Scalar / index produces a divide node with the correct value."""
    idx = ConstIndex("a", 2.0)
    node = 6.0 / idx
    assert isinstance(node, graph.divide)
    assert np.isclose(_eval(node), 3.0)


def test_index_pow():
    """Index ** scalar produces a power node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = idx**2.0
    assert isinstance(node, graph.power)
    assert np.isclose(_eval(node), 9.0)


def test_index_rpow():
    """Scalar ** index produces a power node with the correct value."""
    idx = ConstIndex("a", 3.0)
    node = 2.0**idx
    assert isinstance(node, graph.power)
    assert np.isclose(_eval(node), 8.0)


def test_index_add_index():
    """Two Index objects can be combined with operators directly."""
    a = ConstIndex("a", 3.0)
    b = ConstIndex("b", 4.0)
    node = a + b
    assert isinstance(node, graph.add)
    assert np.isclose(_eval(node), 7.0)


def test_index_mul_index():
    """Two Index objects multiplied together produce a multiply node."""
    a = ConstIndex("a", 3.0)
    b = ConstIndex("b", 4.0)
    node = a * b
    assert isinstance(node, graph.multiply)
    assert np.isclose(_eval(node), 12.0)


def test_timeseries_index_arithmetic():
    """TimeseriesIndex participates in formulas without .node access (state provided)."""
    arr = np.array([1.0, 2.0, 3.0])
    ts = TimeseriesIndex("ts", arr)
    node = ts * 2.0
    assert isinstance(node, graph.multiply)
    plan = linearize.forest(node)
    state = executor.State({ts.node: arr})
    executor.evaluate_nodes(state, *plan)
    assert np.allclose(state.values[node], [2.0, 4.0, 6.0])


def test_index_comparison_operators():
    """Comparison operators return graph nodes (lazy evaluation)."""
    a = ConstIndex("a", 3.0)
    b = ConstIndex("b", 5.0)

    assert isinstance(a == b, graph.equal)
    assert isinstance(a != b, graph.not_equal)
    assert isinstance(a < b, graph.less)
    assert isinstance(a <= b, graph.less_equal)
    assert isinstance(a > b, graph.greater)
    assert isinstance(a >= b, graph.greater_equal)


def test_index_eq_evaluates_correctly():
    """== returns True when both operands have the same value."""
    node = ConstIndex("a", 3.0) == ConstIndex("b", 3.0)
    assert bool(_eval(node))


def test_index_lt_evaluates_correctly():
    """< returns True when the left operand is smaller."""
    node = ConstIndex("a", 2.0) < ConstIndex("b", 5.0)
    assert bool(_eval(node))


def test_index_hash_is_identity_based():
    """Index objects remain usable as dict keys despite overriding __eq__."""
    a = ConstIndex("a", 1.0)
    b = ConstIndex("b", 1.0)
    d = {a: "x", b: "y"}
    assert d[a] == "x"
    assert d[b] == "y"
    assert a in d
    assert b in d


# ---------------------------------------------------------------------------
# GenericIndex logical operators
# ---------------------------------------------------------------------------


def test_index_logical_operators():
    """Logical operators return graph nodes (lazy, element-wise evaluation)."""
    a = ConstIndex("a", True)
    b = ConstIndex("b", False)

    assert isinstance(a & b, graph.logical_and)
    assert isinstance(a | b, graph.logical_or)
    assert isinstance(a ^ b, graph.logical_xor)
    assert isinstance(~a, graph.logical_not)


def test_index_and_evaluates_correctly():
    """& evaluates to the element-wise logical AND of both operands."""
    node = ConstIndex("a", True) & ConstIndex("b", False)
    assert not bool(_eval(node))


def test_index_or_evaluates_correctly():
    """| evaluates to the element-wise logical OR of both operands."""
    node = ConstIndex("a", True) | ConstIndex("b", False)
    assert bool(_eval(node))


def test_index_invert_evaluates_correctly():
    """~ evaluates to the element-wise logical NOT of the operand."""
    node = ~ConstIndex("a", False)
    assert bool(_eval(node))


def test_index_rand_scalar():
    """Scalar & Index dispatches through __rand__, same result as Index & scalar."""
    idx = ConstIndex("a", True)
    node = True & idx
    assert isinstance(node, graph.logical_and)
    assert bool(_eval(node))


def test_index_ror_scalar():
    """Scalar | Index dispatches through __ror__, same result as Index | scalar."""
    idx = ConstIndex("a", False)
    node = True | idx
    assert isinstance(node, graph.logical_or)
    assert bool(_eval(node))


def test_index_rxor_scalar():
    """Scalar ^ Index dispatches through __rxor__, same result as Index ^ scalar."""
    idx = ConstIndex("a", True)
    node = True ^ idx
    assert isinstance(node, graph.logical_xor)
    assert not bool(_eval(node))


# ---------------------------------------------------------------------------
# GenericIndex.__neg__
# ---------------------------------------------------------------------------


def test_index_neg_returns_negate_node():
    """__neg__ returns a negate graph node wrapping the index's node."""
    ts = TimeseriesIndex("ts", np.array([1.0, 2.0, 3.0]))
    result = -ts
    assert isinstance(result, graph.negate)
    assert result.node is ts.node


def test_index_neg_evaluates_correctly():
    """__neg__ evaluates to the element-wise negation of the index values (state provided)."""
    arr = np.array([1.0, -2.0, 3.0])
    ts = TimeseriesIndex("ts", arr)
    neg_node = -ts
    plan = linearize.forest(neg_node)
    state = executor.State({ts.node: arr})
    executor.evaluate_nodes(state, *plan)
    assert np.allclose(state.values[neg_node], [-1.0, 2.0, -3.0])


# ---------------------------------------------------------------------------
# Index reduction methods (sum, mean, min, max, etc.) are comprehensively tested in
# tests/dt_model/symbols/test_index_reduction_methods.py


# ---------------------------------------------------------------------------
# DistributionIndex — properties and params setter
# ---------------------------------------------------------------------------


def test_frozen_scipy_distributions_are_distributions():
    """Frozen scipy distributions, continuous and discrete, satisfy Distribution for Pyright and at run time."""
    continuous: Distribution = stats.norm(loc=2.0, scale=0.1)
    discrete: Distribution = stats.poisson(mu=3.0)
    assert isinstance(continuous, Distribution)
    assert isinstance(discrete, Distribution)


def test_distribution_index_distribution_property():
    """DistributionIndex.distribution returns the callable used at construction."""
    from scipy import stats

    from civic_digital_twins.dt_model import DistributionIndex

    idx = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 1.0})
    assert idx.distribution is stats.uniform


def test_distribution_index_params_property_returns_copy():
    """DistributionIndex.params returns a copy of the params dict."""
    from scipy import stats

    from civic_digital_twins.dt_model import DistributionIndex

    idx = DistributionIndex("x", stats.uniform, {"loc": 1.0, "scale": 2.0})
    p = idx.params
    assert p == {"loc": 1.0, "scale": 2.0}
    # Mutating the returned copy must not affect the stored params.
    p["loc"] = 99.0
    assert idx.params["loc"] == 1.0


# ---------------------------------------------------------------------------
# ConstIndex
# ---------------------------------------------------------------------------


def test_const_index_value():
    """ConstIndex.concrete_default returns the constant value."""
    idx = ConstIndex("c", 42.0)
    assert idx.concrete_default == 42.0


def test_const_index_str():
    """ConstIndex.__repr__ returns the expected representation."""
    idx = ConstIndex("c", 5.0)
    assert str(idx) == "const_idx(5.0)"


# ---------------------------------------------------------------------------
# ConstTimeseriesIndex — construction, values property, setter, str, hierarchy
# ---------------------------------------------------------------------------


def test_const_timeseries_index_construction():
    """ConstTimeseriesIndex holds a concrete array backed by an array_constant."""
    arr = np.array([1.0, 2.0, 3.0])
    ts = ConstTimeseriesIndex("demand", arr)
    assert ts.name == "demand"
    default = ts.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, arr)
    assert isinstance(ts.node, graph.array_constant)
    assert ts.node.output_axes == (TIME_AXIS,)


def test_const_timeseries_index_is_both_const_index_and_timeseries_index():
    """ConstTimeseriesIndex specializes ConstIndex and stays a TimeseriesIndex.

    ``ConstIndex`` carries the const behaviour (Scenario refuses to override
    it); ``TimeseriesIndex`` is the shape declaration that model
    ``Inputs``/``Outputs`` contracts annotate a time-shaped field with, so a
    const timeseries must remain assignable to it.
    """
    ts = ConstTimeseriesIndex("demand", np.array([1.0]))
    assert isinstance(ts, ConstIndex)
    assert isinstance(ts, TimeseriesIndex)
    assert isinstance(ts, Index)
    assert isinstance(ts, GenericIndex)
    assert ts.axes == (TIME_AXIS,)


def test_const_timeseries_index_mro_resolves_construction_to_const_index():
    """The ConstIndex base wins for construction, so the node is baked, not a placeholder."""
    ts = ConstTimeseriesIndex("demand", np.array([1.0, 2.0]))
    assert type(ts.node) is graph.array_constant
    assert ts.is_abstract is False
    assert ConstTimeseriesIndex.__mro__.index(ConstIndex) < ConstTimeseriesIndex.__mro__.index(TimeseriesIndex)


def test_const_timeseries_index_evaluates_correctly():
    """ConstTimeseriesIndex node evaluates to its stored array."""
    arr = np.array([10.0, 20.0, 30.0])
    ts = ConstTimeseriesIndex("demand", arr)
    state = executor.State({}, domain_axes=(TIME_AXIS,))
    executor.evaluate_nodes(state, *linearize.forest(ts.node))
    assert np.array_equal(state.values[ts.node], arr)


def test_const_timeseries_index_str():
    """ConstTimeseriesIndex.__str__ uses the const_timeseries_idx prefix."""
    ts = ConstTimeseriesIndex("demand", np.array([1.0, 2.0]))
    assert str(ts) == "const_timeseries_idx([1.0, 2.0])"


def test_index_rejects_distribution():
    """Index cannot be initialised directly with a Distribution; raises TypeError."""
    dist = stats.norm(loc=0, scale=1)
    with pytest.raises(TypeError, match="DistributionIndex"):
        Index("x", dist)  # type: ignore[arg-type]


def test_index_unwraps_nested_index():
    """Index(name, other_index) shares other_index's node instead of orphaning a new one."""
    base = Index("base", None)
    copy = Index("copy", base)
    assert copy.node is base.node


def test_timeseries_index_unwraps_nested_timeseries_index():
    """TimeseriesIndex(name, other_ts_index) shares other's node instead of orphaning a new one.

    Regression test for https://github.com/fbk-most/civic-digital-twins/issues/223: before the
    fix, TimeseriesIndex.__init__ had no unwrap logic for a nested GenericIndex, so passing
    another TimeseriesIndex (instead of its .node) fell through to np.asarray(other_index),
    which silently wrapped the whole object in a 0-d dtype=object array and minted a brand-new,
    disconnected timeseries_placeholder node.
    """
    ts_base = TimeseriesIndex("ts_base")
    ts_copy = TimeseriesIndex("ts_copy", ts_base)
    assert ts_copy.node is ts_base.node
    assert ts_copy.concrete_default is None


def test_timeseries_index_unwraps_nested_timeseries_index_with_default():
    """The unwrap also covers a base index that carries a concrete default array."""
    ts_base = TimeseriesIndex("ts_base", np.array([1.0, 2.0, 3.0]))
    ts_copy = TimeseriesIndex("ts_copy", ts_base)
    assert ts_copy.node is ts_base.node


def test_index_repr_formula_mode():
    """Index repr shows '<formula>' when the value is a graph node."""
    n = graph.constant(42.0)
    idx = Index("r", n)
    assert repr(idx) == "idx('r', <formula>)"


def test_distribution_index_sample():
    """DistributionIndex.sample() returns an array of the requested size."""
    idx = DistributionIndex("x", stats.norm, {"loc": 0.0, "scale": 1.0})
    rng = np.random.default_rng(0)
    samples = idx.sample(rng=rng, size=10)
    assert samples.shape == (10,)


# ---------------------------------------------------------------------------
# DistributionIndex — shaped (axes=/shape=)
# ---------------------------------------------------------------------------


def test_distribution_index_axes_without_shape_raises():
    """axes= without shape= raises ValueError."""
    row_axis = Axis("row", DOMAIN)
    with pytest.raises(ValueError, match="axes and shape must be given together"):
        DistributionIndex("x", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(row_axis,))


def test_distribution_index_shape_without_axes_raises():
    """shape= without axes= raises ValueError."""
    with pytest.raises(ValueError, match="axes and shape must be given together"):
        DistributionIndex("x", stats.norm, {"loc": 0.0, "scale": 1.0}, shape=(3,))


def test_distribution_index_output_axes_reports_declared_axes():
    """A shaped DistributionIndex's output_axes matches the declared axes."""
    row_axis = Axis("row", DOMAIN)
    col_axis = Axis("col", DOMAIN)
    idx = DistributionIndex("m", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(row_axis, col_axis), shape=(2, 3))
    assert idx.output_axes == (row_axis, col_axis)


def test_distribution_index_shape_property():
    """DistributionIndex.shape returns the declared per-axis sizes, () for scalar."""
    row_axis = Axis("row", DOMAIN)
    col_axis = Axis("col", DOMAIN)
    shaped = DistributionIndex("m", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(row_axis, col_axis), shape=(2, 3))
    assert shaped.shape == (2, 3)

    scalar = DistributionIndex("x", stats.norm, {"loc": 0.0, "scale": 1.0})
    assert scalar.shape == ()


def test_distribution_index_sample_shaped():
    """A shaped DistributionIndex.sample() returns shape (size, *shape)."""
    row_axis = Axis("row", DOMAIN)
    col_axis = Axis("col", DOMAIN)
    idx = DistributionIndex("m", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(row_axis, col_axis), shape=(2, 3))
    rng = np.random.default_rng(0)
    samples = idx.sample(rng=rng, size=10)
    assert samples.shape == (10, 2, 3)


def test_distribution_index_sample_scalar_unaffected():
    """A scalar DistributionIndex.sample() still returns shape (size,) — regression."""
    idx = DistributionIndex("x", stats.norm, {"loc": 0.0, "scale": 1.0})
    rng = np.random.default_rng(0)
    samples = idx.sample(rng=rng, size=5)
    assert samples.shape == (5,)


def test_distribution_index_scalar_construction_unaffected():
    """A scalar DistributionIndex built without axes=/shape= behaves exactly as before."""
    idx = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 1.0})
    assert idx.axes is None
    assert idx.shape == ()
    assert idx.is_abstract is True
    assert isinstance(idx.node, graph.placeholder)


def test_conditional_categorical_sample_for_no_rng():
    """ConditionalCategoricalIndex.sample_for without rng uses global numpy random state."""
    parent = CategoricalIndex("season", {"summer": 0.5, "winter": 0.5})
    idx = ConditionalCategoricalIndex(
        "temp_band",
        parents=[parent],
        support=["hot", "cold"],
        factory=lambda season: {"hot": 0.99, "cold": 0.01} if season == "summer" else {"hot": 0.01, "cold": 0.99},
    )
    np.random.seed(0)
    samples = idx.sample_for(size=100, season="summer")
    assert "hot" in samples


# ===========================================================================
# CategoricalIndex — weight-free (support-only) construction
# ===========================================================================


def test_categorical_index_weight_free_construction_from_list():
    """A bare list[str] constructs a weight-free CategoricalIndex with the given support."""
    idx = CategoricalIndex("mode_param", ["bike", "train"])
    assert idx.support == ["bike", "train"]
    assert idx.is_abstract
    assert isinstance(idx.node, graph.placeholder)


def test_categorical_index_weight_free_construction_from_generic_iterable():
    """Any Iterable[str] (not just list) is accepted for the support-only form."""
    idx = CategoricalIndex("mode_param", (m for m in ("bike", "train", "bus")))
    assert idx.support == ["bike", "train", "bus"]


def test_categorical_index_weight_free_empty_raises():
    """An empty support-only iterable raises ValueError, same as an empty dict."""
    with pytest.raises(ValueError, match="must not be empty"):
        CategoricalIndex("mode_param", [])


def test_categorical_index_weight_free_duplicate_keys_raise():
    """Duplicate outcome keys in the support-only form raise ValueError."""
    with pytest.raises(ValueError, match="unique"):
        CategoricalIndex("mode_param", ["bike", "train", "bike"])


def test_categorical_index_weight_free_outcomes_raises():
    """Accessing .outcomes on a weight-free CategoricalIndex raises a clear ValueError."""
    idx = CategoricalIndex("mode_param", ["bike", "train"])
    with pytest.raises(ValueError, match="support-only"):
        _ = idx.outcomes


def test_categorical_index_weight_free_sample_raises():
    """Calling .sample() on a weight-free CategoricalIndex raises a clear ValueError."""
    idx = CategoricalIndex("mode_param", ["bike", "train"])
    with pytest.raises(ValueError, match="support-only"):
        idx.sample(size=1)


def test_categorical_index_weight_free_equality_creates_graph_node():
    """A weight-free CategoricalIndex still works as a guard: __eq__ returns a graph Node."""
    idx = CategoricalIndex("mode_param", ["bike", "train"])
    result = idx == "bike"
    assert isinstance(result, graph.Node)


def test_categorical_index_weight_free_used_as_piecewise_guard():
    """A weight-free CategoricalIndex drives a graph.piecewise guard, like the weighted form.

    Mirrors the deterministic ``parameters=`` sweep pattern: the index's own
    placeholder node is fed concrete values directly (bypassing .outcomes
    entirely), and the guard comparison selects the matching branch.
    """
    mode_param = CategoricalIndex("mode_param", ["bike", "train"])
    factor = Index(
        "factor",
        graph.piecewise(
            (0.0, mode_param == "bike"),
            (1.0, True),
        ),
    )
    plan = linearize.forest(factor.node)

    state_bike = executor.State({mode_param.node: np.asarray("bike", dtype=object)})
    executor.evaluate_nodes(state_bike, *plan)
    assert state_bike.get_node_value(factor.node) == 0.0

    state_train = executor.State({mode_param.node: np.asarray("train", dtype=object)})
    executor.evaluate_nodes(state_train, *plan)
    assert state_train.get_node_value(factor.node) == 1.0


def test_categorical_index_weight_free_repr_shows_support():
    """Repr of a weight-free CategoricalIndex shows the support list, not outcomes."""
    idx = CategoricalIndex("mode_param", ["bike", "train"])
    r = repr(idx)
    assert "CategoricalIndex" in r
    assert "bike" in r and "train" in r


# ---------------------------------------------------------------------------
# Shape classes: Index subclasses fixing their axes with the axes= class keyword
# ---------------------------------------------------------------------------

_ROW = Axis("row", DOMAIN)
_COL = Axis("col", DOMAIN)


class MatrixIndex(Index, axes=(_ROW, _COL)):
    """A shape class over (row, col)."""


class ConstMatrixIndex(ConstIndex, MatrixIndex):
    """The constant variant of MatrixIndex."""


class DistributionMatrixIndex(DistributionIndex, MatrixIndex):
    """The distribution variant of MatrixIndex."""


def test_shape_class_fixes_its_axes():
    """The axes= class keyword sets FIXED_AXES; the variants inherit it."""
    assert MatrixIndex.FIXED_AXES == (_ROW, _COL)
    assert ConstMatrixIndex.FIXED_AXES == (_ROW, _COL)
    assert DistributionMatrixIndex.FIXED_AXES == (_ROW, _COL)
    assert TimeseriesIndex.FIXED_AXES == (TIME_AXIS,)
    assert not hasattr(Index, "FIXED_AXES")


def test_shape_class_plain_index_construction():
    """The plain shape class builds an array_placeholder over its axes."""
    arr = np.arange(6.0).reshape(2, 3)
    idx = MatrixIndex("m", arr)
    assert idx.axes == (_ROW, _COL)
    assert isinstance(idx.node, graph.array_placeholder)
    assert idx.node.output_axes == (_ROW, _COL)
    default = idx.concrete_default
    assert isinstance(default, np.ndarray)
    assert np.array_equal(default, arr)
    assert MatrixIndex("p").node.output_axes == (_ROW, _COL)


def test_shape_class_const_index_construction():
    """The ConstIndex base decides the behaviour: the node is baked, not a placeholder."""
    idx = ConstMatrixIndex("m", np.arange(6.0).reshape(2, 3))
    assert idx.axes == (_ROW, _COL)
    assert type(idx.node) is graph.array_constant
    assert idx.is_abstract is False
    assert isinstance(idx, MatrixIndex)
    assert ConstMatrixIndex.__mro__.index(ConstIndex) < ConstMatrixIndex.__mro__.index(MatrixIndex)


def test_shape_class_distribution_index_construction():
    """The DistributionIndex variant takes its axes from the shape class and needs shape=."""
    idx = DistributionMatrixIndex("m", stats.norm, {"loc": 0.0, "scale": 1.0}, shape=(2, 3))
    assert idx.axes == (_ROW, _COL)
    assert idx.shape == (2, 3)
    assert isinstance(idx, MatrixIndex)
    assert idx.sample(rng=np.random.default_rng(0), size=5).shape == (5, 2, 3)
    with pytest.raises(ValueError, match=r"^DistributionMatrixIndex 'n': shape= is required, one size per axis of"):
        DistributionMatrixIndex("n", stats.norm, {"loc": 0.0, "scale": 1.0})


def test_shape_class_formula_is_checked_against_its_axes():
    """A formula given to a shape class is checked against its axes."""
    total = MatrixIndex("a", np.zeros((2, 3))) + 1.0
    assert MatrixIndex("b", total).output_axes == total.output_axes
    with pytest.raises(ValueError, match=r"declared axes .* do not match"):
        MatrixIndex("c", TimeseriesIndex("t", np.zeros(2)))  # type: ignore[arg-type]


def test_shape_class_variants_fit_a_shape_class_field():
    """Each variant fits a field annotated with the shape class; others are rejected by their axes."""

    @inputs
    class Inputs:
        field: MatrixIndex

    for value in (
        MatrixIndex("p", np.zeros((2, 3))),
        ConstMatrixIndex("c", np.zeros((2, 3))),
        DistributionMatrixIndex("d", stats.norm, {"loc": 0.0, "scale": 1.0}, shape=(2, 3)),
    ):
        assert Inputs(field=value).field is value

    mismatched = Index("field", np.zeros((2,)), axes=(Axis("other", DOMAIN),))
    with pytest.raises(ValueError, match=r"declared axes .* do not match the actual output_axes"):
        Inputs(field=mismatched)  # type: ignore[arg-type]


def test_shape_class_accepts_its_axes_in_another_order():
    """An explicit axes= with the same axes in another order lays the array out in that order."""
    idx = MatrixIndex("m", np.zeros((3, 2)), axes=(_COL, _ROW))
    assert idx.axes == (_COL, _ROW)
    assert idx.sizes == {"col": 3, "row": 2}


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda axes: MatrixIndex("m", np.zeros(2), axes=axes), id="index"),
        pytest.param(lambda axes: ConstMatrixIndex("m", np.zeros(2), axes=axes), id="const"),
        pytest.param(
            lambda axes: DistributionMatrixIndex("m", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=axes, shape=(2,)),
            id="distribution",
        ),
    ],
)
def test_shape_class_rejects_other_axes(build):
    """An explicit axes= naming other axes than the shape class's raises."""
    with pytest.raises(ValueError, match=r"'m': axes=\(row,\), but \w+ fixes the axes \(row, col\)"):
        build((_ROW,))


def test_variant_may_declare_the_axes_itself():
    """A variant may declare the axes with the class keyword instead of inheriting the shape class."""

    class ConstRowIndex(ConstIndex, axes=(_ROW,)): ...

    idx = ConstRowIndex("r", np.zeros(2))
    assert idx.output_axes == (_ROW,)
    assert not isinstance(idx, MatrixIndex)


def test_shape_class_cannot_change_inherited_axes():
    """A subclass of a shape class may repeat its axes, but not declare others."""

    class SameMatrixIndex(MatrixIndex, axes=(_COL, _ROW)): ...

    assert SameMatrixIndex.FIXED_AXES == (_COL, _ROW)
    with pytest.raises(TypeError, match=r"OtherIndex: a shape class has one set of axes, but it is given"):

        class OtherIndex(MatrixIndex, axes=(_ROW,)): ...


def test_shape_class_cannot_combine_shapes():
    """Two shape classes with different axes cannot be combined."""
    with pytest.raises(
        TypeError, match=r"MixedIndex: a shape class has one set of axes, but it is given \(row, col\) and \(time,\)"
    ):

        class MixedIndex(MatrixIndex, TimeseriesIndex): ...


def test_shape_class_rejects_repeated_axes():
    """A shape class lists each axis once."""
    with pytest.raises(TypeError, match=r"RepeatedIndex: axes=\(row, row\) lists an axis more than once"):

        class RepeatedIndex(Index, axes=(_ROW, _ROW)): ...


def test_shape_class_conforms_to_timeseries_index():
    """A shape class over TIME_AXIS behaves like TimeseriesIndex."""

    class TimeIndex(Index, axes=(TIME_AXIS,)): ...

    arr = np.array([1.0, 2.0, 3.0])
    assert TimeIndex("t", arr).output_axes == TimeseriesIndex("t", arr).output_axes
    assert (TimeIndex("t", arr) + 1.0).output_axes == (TimeseriesIndex("t", arr) + 1.0).output_axes


def test_named_shape_is_deprecated():
    """named_shape() warns and returns the three shape classes, built with the class keyword."""
    with pytest.warns(DeprecationWarning, match=r"named_shape\(\) is deprecated .* class GridIndex\(Index, axes=...\)"):
        GridIndex, ConstGridIndex, DistributionGridIndex = named_shape("Grid", (_ROW, _COL))
    assert GridIndex.FIXED_AXES == (_ROW, _COL)
    assert issubclass(ConstGridIndex, ConstIndex) and issubclass(ConstGridIndex, GridIndex)
    assert issubclass(DistributionGridIndex, DistributionIndex) and issubclass(DistributionGridIndex, GridIndex)
    assert ConstGridIndex("g", np.zeros((2, 3))).output_axes == (_ROW, _COL)


# ---------------------------------------------------------------------------
# Construction-time shape checks: rank against axes=, sizes against declared lengths
# ---------------------------------------------------------------------------

_ZONE = DomainAxis("zone", type=SetType())
_HOUR = DomainAxis("hour", type=TimeType(length=24))


@pytest.mark.parametrize("cls", [Index, ConstIndex])
def test_array_without_axes_is_rejected_at_construction(cls):
    """An array without axes= is not taken for a scalar: it fails at the constructor, naming the shape."""
    with pytest.raises(
        ValueError,
        match=rf"^{cls.__name__} 'u': the value is a 1-D array of shape \(4,\) but no axes= were given",
    ):
        cls("u", np.arange(4.0))


@pytest.mark.parametrize("cls", [Index, ConstIndex])
def test_array_with_empty_axes_is_rejected_at_construction(cls):
    """axes=() declares a scalar, so an array with dimensions is rejected too."""
    with pytest.raises(ValueError, match=r"2-D array of shape \(2, 3\) but no axes= were given"):
        cls("u", np.zeros((2, 3)), axes=())


@pytest.mark.parametrize("cls", [Index, ConstIndex])
def test_scalar_values_without_axes_are_accepted(cls):
    """Python scalars and 0-d arrays remain valid scalar values."""
    assert cls("a", 3.0).output_axes == ()
    assert cls("b", np.float64(3.0)).output_axes == ()
    assert cls("c", np.array(3.0)).output_axes == ()


@pytest.mark.parametrize("cls", [Index, ConstIndex])
@pytest.mark.parametrize(
    ("value", "message"),
    [
        pytest.param(
            np.zeros((2, 3)), r"axes=\(zone,\) declares 1 dimension but the value has shape \(2, 3\)", id="too-many"
        ),
        pytest.param(3.0, r"axes=\(zone,\) declares 1 dimension but the value has shape \(\)", id="scalar"),
    ],
)
def test_rank_mismatch_with_axes_is_rejected_at_construction(cls, value, message):
    """The array's rank must equal len(axes); the error names the index, the axes and the shape."""
    with pytest.raises(ValueError, match=rf"^{cls.__name__} 'v': " + message):
        cls("v", value, axes=(_ZONE,))


@pytest.mark.parametrize("cls", [Index, ConstIndex])
def test_transposed_array_is_rejected_against_a_declared_length(cls):
    """A (24, 3) array declared over (zone, hour) with hour of length 24 fails at the constructor."""
    with pytest.raises(
        ValueError,
        match=rf"^{cls.__name__} 'inflow': axis 'hour' declares length=24, but the value has size 3 along it",
    ):
        cls("inflow", np.zeros((24, 3)), axes=(_ZONE, _HOUR))


@pytest.mark.parametrize("cls", [Index, ConstIndex])
def test_size_one_and_declared_length_are_accepted(cls):
    """Each dimension may be 1 (constant along the axis) or the declared length."""
    assert cls("full", np.zeros((3, 24)), axes=(_ZONE, _HOUR)).sizes == {"zone": 3, "hour": 24}
    assert cls("flat", np.zeros((3, 1)), axes=(_ZONE, _HOUR)).sizes == {"zone": 3, "hour": 1}


def test_timeseries_index_checks_its_fixed_axis():
    """TimeseriesIndex fixes axes=(time,), so a 2-D array is a rank mismatch."""
    with pytest.raises(ValueError, match=r"^TimeseriesIndex 'ts': axes=\(time,\) declares 1 dimension"):
        TimeseriesIndex("ts", np.zeros((2, 2)))


class ZoneHourIndex(Index, axes=(_ZONE, _HOUR)):
    """A shape class over (zone, hour), hour of length 24."""


class ConstZoneHourIndex(ConstIndex, ZoneHourIndex):
    """The constant variant of ZoneHourIndex."""


def test_shape_class_checks_values_against_its_axes():
    """A shape class checks values against its fixed axes, lengths included."""
    with pytest.raises(ValueError, match=r"^ZoneHourIndex 'x': axis 'hour' declares length=24"):
        ZoneHourIndex("x", np.zeros((3, 5)))
    with pytest.raises(ValueError, match=r"^ConstZoneHourIndex 'y': axes=\(zone, hour\) declares 2 dimensions"):
        ConstZoneHourIndex("y", np.zeros(3))


def test_shaped_distribution_index_checks_shape_against_axes():
    """shape= gets the same checks as a concrete array: rank and declared lengths."""
    with pytest.raises(
        ValueError,
        match=r"^DistributionIndex 'd': axes=\(zone,\) declares 1 dimension but the value has shape \(2, 3\)",
    ):
        DistributionIndex("d", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(_ZONE,), shape=(2, 3))
    with pytest.raises(
        ValueError, match=r"^DistributionIndex 'e': axis 'hour' declares length=24, but the value has size 12"
    ):
        DistributionIndex("e", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(_HOUR,), shape=(12,))


def test_formula_axes_must_have_types_compatible_with_the_formula():
    """A formula's declared axes= with a conflicting same-name type is rejected, not just compared by name."""
    hourly = Index("hourly", np.zeros(24), axes=(_HOUR,))
    with pytest.raises(ValueError, match=r"axis 'hour' is declared with conflicting types"):
        Index("scaled", hourly * 2.0, axes=(DomainAxis("hour", type=TimeType(length=12)),))
    compatible = Index("scaled", hourly * 2.0, axes=(DomainAxis("hour", type=TimeType()),))
    assert compatible.output_axes == (_HOUR,)


def test_formula_combining_conflicting_same_name_axes_raises():
    """Combining values whose same-name axes have conflicting types fails where the formula is built."""
    a = Index("a", np.zeros(24), axes=(_HOUR,))
    b = Index("b", np.zeros(24), axes=(DomainAxis("hour", type=SetType(length=24)),))
    with pytest.raises(ValueError, match=r"axis 'hour' is declared with conflicting types .*different kinds of axis"):
        Index("c", a + b)


_LABELLED_ZONE = DomainAxis("zone", type=SetType(labels=("n", "s")))


def test_formula_axes_equal_to_the_formula_keep_the_formula_node():
    """Declaring exactly the formula's axes reuses the formula node."""
    a = Index("a", np.zeros(2), axes=(_LABELLED_ZONE,))
    formula = a.node * 2.0
    assert Index("scaled", formula, axes=(_LABELLED_ZONE,)).node is formula


def test_formula_axes_less_specific_than_the_formula_keep_the_formula_node():
    """A generic declaration on a more specific formula adds nothing: the node and its types are the formula's."""
    a = Index("a", np.zeros(2), axes=(_LABELLED_ZONE,))
    formula = a.node * 2.0
    idx = Index("scaled", formula, axes=(DomainAxis("zone"),))
    assert idx.node is formula
    assert idx.output_axes[0] is _LABELLED_ZONE


def test_formula_axes_more_specific_than_the_formula_are_attached():
    """A more specific declaration wraps the formula, so the index carries the declared type."""
    a = Index("a", np.zeros(2), axes=(DomainAxis("zone"),))
    formula = a.node * 2.0
    idx = Index("scaled", formula, axes=(_LABELLED_ZONE,))
    assert isinstance(idx.node, graph.broadcast_to)
    assert idx.node.node is formula
    assert idx.node.name == "scaled"
    assert idx.output_axes[0] is _LABELLED_ZONE


def test_conflicting_declarations_on_one_formula_are_detected_when_combined():
    """Two indexes declaring conflicting labels over one untyped formula cannot be combined."""
    a = Index("a", np.zeros(2), axes=(DomainAxis("zone"),))
    y1 = Index("y1", a * 2.0, axes=(_LABELLED_ZONE,))
    y2 = Index("y2", a * 3.0, axes=(DomainAxis("zone", type=SetType(labels=("s", "n"))),))
    with pytest.raises(ValueError, match=r"axis 'zone' is declared with conflicting types .*different labels"):
        Index("total", y1 + y2)


def test_timeseries_formula_over_an_untyped_time_axis_carries_time_axis():
    """A TimeseriesIndex formula over a plain time axis carries TIME_AXIS's TimeType."""
    plain = Index("plain", np.zeros(3), axes=(Axis("time", DOMAIN),))
    ts = TimeseriesIndex("ts", plain * 2.0)
    assert ts.output_axes[0] is TIME_AXIS


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: Index("twice", np.ones((2, 2)), axes=(_ROW, _ROW)), id="value"),
        pytest.param(lambda: Index("twice", None, axes=(_ROW, _ROW)), id="placeholder"),
        pytest.param(lambda: ConstIndex("twice", np.ones((2, 2)), axes=(_ROW, _ROW)), id="constant"),
        pytest.param(
            lambda: Index("twice", ConstIndex("row", np.ones(2), axes=(_ROW,)) * 2.0, axes=(_ROW, _ROW)), id="formula"
        ),
        pytest.param(
            lambda: DistributionIndex("twice", stats.norm, {"loc": 0.0, "scale": 1.0}, axes=(_ROW, _ROW), shape=(2, 2)),
            id="distribution",
        ),
    ],
)
def test_index_rejects_repeated_axes(build):
    """An index lists each of its axes once, however its value is given."""
    with pytest.raises(ValueError, match=r"'twice': axes=\(row, row\) lists axis 'row' more than once"):
        build()


def test_ordered_axis_operators_reject_a_set_axis():
    """Index.shift/roll/diff/cumulative go through the same check as the graph nodes."""
    zone = DomainAxis("zone", type=SetType(labels=("n", "s")))
    load = ConstIndex("load", np.array([1.0, 2.0]), axes=(zone,))
    for call in (load.shift, load.roll, load.diff, load.cumulative):
        with pytest.raises(ValueError, match=r"requires an ordered axis"):
            call(axis=zone)
