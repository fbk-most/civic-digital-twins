"""Result readers by categorical outcome: EvaluationResult.expected(by=) and probabilities()."""

# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pytest

from civic_digital_twins.dt_model import (
    CategoricalIndex,
    CategoricalSamplingWarning,
    ConstIndex,
    CrossProductEnsemble,
    DistributionEnsemble,
    EnsembleAxisSpec,
    Evaluation,
    GenericIndex,
    Index,
    Model,
    PartitionedEnsemble,
    Scenario,
    define,
    graph,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.axes import DOMAIN, DomainAxis, SetType

ZONE = DomainAxis("zone", type=SetType(labels=("centre", "north")))

# y over the four branches of cat1 x cat2, with probabilities 0.792 / 0.198 / 0.008 / 0.002.
Y = {("a", "p"): 1.0, ("a", "q"): 10.0, ("b", "p"): 1000.0, ("b", "q"): 10000.0}
P = {("a", "p"): 0.792, ("a", "q"): 0.198, ("b", "p"): 0.008, ("b", "q"): 0.002}


@define("ByHolder")
class _Holder(Model):
    """Model wrapping an arbitrary list of indexes."""

    @inputs
    class Inputs:
        indexes: list[GenericIndex]

    @outputs
    class Outputs:
        pass

    def compute(self, inputs: Inputs) -> Outputs:
        """Expose nothing; the indexes are reached through the model."""
        return _Holder.Outputs()


def _setup(zone: bool = False):
    """Return (model, cat1, cat2, y, factor, y_zone): two skewed categoricals and outputs depending on both.

    With *zone*, the model also has y_zone, y times a swept factor over ZONE.
    """
    cat1 = CategoricalIndex("cat1", {"a": 0.99, "b": 0.01})
    cat2 = CategoricalIndex("cat2", {"p": 0.8, "q": 0.2})
    y = Index("y", graph.where(cat1 == "a", 1.0, 1000.0) * graph.where(cat2 == "p", 1.0, 10.0))
    factor = Index("factor", None)
    grid = ConstIndex("grid", np.array([1.0, 2.0]), axes=(ZONE,))
    y_zone = Index("y zone", y * factor * grid, axes=(ZONE,))
    indexes = [cat1, cat2, y, factor, y_zone] if zone else [cat1, cat2, y]
    model = _Holder(inputs=_Holder.Inputs(indexes=indexes))
    return model, cat1, cat2, y, factor, y_zone


def _cross_product_result(overrides=None, zone: bool = False, **ensemble_kwargs):
    model, cat1, cat2, y, factor, y_zone = _setup(zone)
    scenario = Scenario(model, overrides={({"cat1": cat1, "cat2": cat2}[k]): v for k, v in (overrides or {}).items()})
    ensemble = CrossProductEnsemble(scenario, **ensemble_kwargs)
    parameters: dict[GenericIndex, np.ndarray] | None = {factor: np.array([1.0, 2.0, 3.0])} if zone else None
    result = Evaluation(scenario).evaluate(ensemble=ensemble, parameters=parameters)
    return result, cat1, cat2, y, y_zone


# ---------------------------------------------------------------------------
# Exact values from CrossProductEnsemble
# ---------------------------------------------------------------------------


def test_joint_probabilities_and_expected_values():
    """Each branch's probability and its expected value, exact."""
    result, cat1, cat2, y, _ = _cross_product_result(n_samples_per_combo=3)
    probabilities = result.probabilities(by=[cat1, cat2])
    expected = result.expected(y, by=[cat1, cat2])
    assert [ax.name for ax in probabilities.axes] == ["cat1", "cat2"]
    assert probabilities.labels == {"cat1": ("a", "b"), "cat2": ("p", "q")}
    for (o1, o2), p in P.items():
        assert float(probabilities.sel(cat1=o1, cat2=o2).values) == pytest.approx(p)
        assert float(expected.sel(cat1=o1, cat2=o2).values) == pytest.approx(Y[(o1, o2)])


def test_marginal_renormalises_the_weights_of_the_branches():
    """E[y | cat1 = b] weighs b's sub-branches by probability; the unweighted mean of its samples does not."""
    result, cat1, _, y, _ = _cross_product_result(n_samples_per_combo=3)
    expected_b = float(result.expected(y, by=[cat1]).sel(cat1="b").values)
    assert expected_b == pytest.approx(0.8 * 1000.0 + 0.2 * 10000.0)
    unweighted = result.samples(y).values[result.samples(cat1).values == "b"].mean()
    assert unweighted == pytest.approx(0.5 * 1000.0 + 0.5 * 10000.0)


@pytest.mark.parametrize("by", [["cat1"], ["cat2"], ["cat1", "cat2"]])
def test_law_of_total_expectation(by):
    """The probability-weighted expected values over the branches give the unconditional expected value."""
    result, cat1, cat2, y, _ = _cross_product_result()
    indexes = [{"cat1": cat1, "cat2": cat2}[name] for name in by]
    total = (result.probabilities(by=indexes).values * result.expected(y, by=indexes).values).sum()
    assert total == pytest.approx(float(result.expected(y).values))
    assert result.probabilities(by=indexes).values.sum() == pytest.approx(1.0)


def test_empty_by_is_the_unconditional_expected_value():
    """by=[] conditions on nothing."""
    result, _, _, y, _ = _cross_product_result()
    assert float(result.expected(y, by=[]).values) == float(result.expected(y).values)


def test_by_axes_come_between_parameter_and_domain_axes():
    """The by axes follow the PARAMETER axes and precede the DOMAIN axes of the index; axes= reorders them."""
    result, cat1, _, _, y_zone = _cross_product_result(zone=True)
    expected = result.expected(y_zone, by=[cat1])
    names = [ax.name for ax in expected.axes]
    assert names[1:] == ["cat1", "zone"]
    assert expected.axes[1].role == DOMAIN
    assert expected.values.shape == (3, 2, 2)
    by_cat = 0.8 * 1.0 + 0.2 * 10.0, 0.8 * 1000.0 + 0.2 * 10000.0
    np.testing.assert_allclose(
        expected.values, np.array([1.0, 2.0, 3.0])[:, None, None] * np.array(by_cat)[:, None] * [1.0, 2.0]
    )
    reordered = result.expected(y_zone, by=[cat1], axes=["zone", "cat1", names[0]])
    np.testing.assert_array_equal(reordered.values, expected.values.transpose(2, 1, 0))


# ---------------------------------------------------------------------------
# Branches without probability: 0 and NaN, without warnings
# ---------------------------------------------------------------------------


def test_fixed_categorical_has_one_branch():
    """A fixed categorical's other outcomes have probability 0 and expected value NaN, without warnings."""
    result, cat1, _, y, _ = _cross_product_result({"cat1": "b"})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(result.probabilities(by=[cat1]).values, [0.0, 1.0])
        expected = result.expected(y, by=[cat1]).values
    assert np.isnan(expected[0])
    assert expected[1] == pytest.approx(0.8 * 1000.0 + 0.2 * 10000.0)


def test_list_restriction_leaves_excluded_outcomes_empty():
    """Outcomes excluded by a list override have probability 0 and expected value NaN."""
    result, cat1, cat2, y, _ = _cross_product_result({"cat2": ["q"]})
    probabilities = result.probabilities(by=[cat1, cat2])
    np.testing.assert_allclose(probabilities.sel(cat2="p").values, [0.0, 0.0])
    np.testing.assert_allclose(probabilities.sel(cat2="q").values, [0.99, 0.01])
    assert np.isnan(result.expected(y, by=[cat2]).sel(cat2="p").values)


def test_outcome_never_drawn_has_no_probability():
    """A sampled categorical's outcomes that no draw picks get probability 0 and expected value NaN."""
    with pytest.warns(CategoricalSamplingWarning):
        result, cat1, _, y, _ = _cross_product_result(max_categorical_size=1, rng=np.random.default_rng(0))
    probabilities = result.probabilities(by=[cat1]).values
    assert sorted(probabilities) == [0.0, 1.0]
    assert np.isnan(result.expected(y, by=[cat1]).values[probabilities == 0.0]).all()


def test_without_ensemble():
    """With every categorical fixed and no ensemble, the one branch has probability 1."""
    model, cat1, cat2, y, _, _ = _setup()
    scenario = Scenario(model, overrides={cat1: "a", cat2: "q"})
    result = Evaluation(scenario).evaluate()
    np.testing.assert_array_equal(result.probabilities(by=[cat1, cat2]).values, [[0.0, 1.0], [0.0, 0.0]])
    assert float(result.expected(y, by=[cat2]).sel(cat2="q").values) == 10.0


# ---------------------------------------------------------------------------
# Sampling ensembles: estimates, the weighted mean of the matching samples
# ---------------------------------------------------------------------------


def _manual(result, y, by, outcomes):
    """Return the weighted mean of y over the samples with the given outcomes, and their total weight."""
    mask = np.ones(result.weights.shape, dtype=bool)
    for index, outcome in zip(by, outcomes):
        mask &= result.samples(index).values == outcome
    w = result.weights * mask
    return float((w * result.samples(y).values).sum() / w.sum()), float(w.sum())


@pytest.mark.parametrize("kind", ["distribution", "partitioned"])
def test_sampling_ensembles(kind):
    """With independent or partitioned samples, the readers give the weighted mean of the matching samples."""
    model, cat1, cat2, y, _, _ = _setup()
    scenario = Scenario(model, overrides={cat1: {"a": 0.6, "b": 0.4}})
    rng = np.random.default_rng(0)
    if kind == "distribution":
        ensemble = DistributionEnsemble(scenario, size=500, rng=rng)
    else:
        ensemble = PartitionedEnsemble(
            scenario, [EnsembleAxisSpec("first", [cat1], 40), EnsembleAxisSpec("second", [cat2], 30)], rng=rng
        )
    result = Evaluation(scenario).evaluate(ensemble=ensemble)
    expected = result.expected(y, by=[cat1, cat2])
    probabilities = result.probabilities(by=[cat1, cat2])
    for o1, o2 in P:
        mean, weight = _manual(result, y, [cat1, cat2], [o1, o2])
        assert float(expected.sel(cat1=o1, cat2=o2).values) == pytest.approx(mean)
        assert float(probabilities.sel(cat1=o1, cat2=o2).values) == pytest.approx(weight)


# ---------------------------------------------------------------------------
# Invalid by=
# ---------------------------------------------------------------------------


def test_invalid_by():
    """by= takes distinct categoricals of the result; probabilities() needs at least one."""
    result, cat1, _, y, _ = _cross_product_result()
    with pytest.raises(ValueError, match=r"by= takes categoricals .* got Index 'y'"):
        result.expected(y, by=[y])  # type: ignore[list-item]
    with pytest.raises(ValueError, match=r"by= repeats 'cat1'"):
        result.probabilities(by=[cat1, cat1])
    with pytest.raises(ValueError, match=r"by= needs at least one categorical"):
        result.probabilities(by=[])
    other = CategoricalIndex("other", {"x": 1.0})
    with pytest.raises(ValueError, match=r"'other' is not part of this result"):
        result.probabilities(by=[other])


def test_by_names_must_be_distinct_from_each_other_and_from_the_result_axes():
    """The by axes are named after their categoricals, so the names must not clash."""
    model, cat1, _, _, factor, y_zone = _setup(zone=True)
    zone = CategoricalIndex("zone", {"centre": 0.5, "north": 0.5})
    namesake = CategoricalIndex("cat1", {"a": 0.5, "b": 0.5})
    holder = _Holder(inputs=_Holder.Inputs(indexes=[*model.inputs.indexes, zone, namesake]))
    scenario = Scenario(holder)
    result = Evaluation(scenario).evaluate(
        ensemble=CrossProductEnsemble(scenario), parameters={factor: np.array([1.0])}
    )
    with pytest.raises(ValueError, match=r"named after axes of the result"):
        result.expected(y_zone, by=[zone])
    with pytest.raises(ValueError, match=r"several categoricals named \['cat1'\]"):
        result.probabilities(by=[cat1, namesake])


def test_categorical_swept_as_a_parameter_raises():
    """A categorical swept along a PARAMETER axis has no outcome per sample."""
    model, cat1, cat2, y, _, _ = _setup()
    scenario = Scenario(model, parameter_axes=[cat1])
    result = Evaluation(scenario).evaluate(
        ensemble=CrossProductEnsemble(scenario), parameters={cat1: np.array(["a", "b"], dtype=object)}
    )
    with pytest.raises(ValueError, match=r"'cat1' varies along the PARAMETER axis"):
        result.expected(y, by=[cat1, cat2])
