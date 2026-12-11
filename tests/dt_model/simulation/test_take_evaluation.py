"""take in models: per-entity values looked up in a table over a category axis."""

# SPDX-License-Identifier: Apache-2.0

import warnings

import numpy as np
import pytest
from scipy import stats

from civic_digital_twins.dt_model import (
    ConstIndex,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    GenericIndex,
    Index,
    Model,
    Scenario,
    define,
    graph,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.axes import TIME_AXIS, DomainAxis, SetType

LABELS = ("oak", "pine", "lime")
SPECIES = DomainAxis("species", type=SetType(labels=LABELS))
TREE = DomainAxis("tree", type=SetType(length=4))
CODES = np.array(["pine", "oak", "pine", "lime"])
MATURITY = np.array([40.0, 25.0, 30.0])
EXPECTED = np.array([25.0, 40.0, 25.0, 30.0])


@define("TakeHolder")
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


def _model(*indexes: GenericIndex) -> Model:
    return _Holder(inputs=_Holder.Inputs(indexes=list(indexes)))


def _inputs():
    species = ConstIndex("species", CODES, axes=(TREE,))
    maturity_years = ConstIndex("maturity years", MATURITY, axes=(SPECIES,))
    return species, maturity_years


def test_lookup_equals_the_one_hot_sum():
    """The lookup gives what the one-hot product summed over the category axis gives."""
    species, maturity_years = _inputs()
    one_hot = ConstIndex("one hot", (CODES[:, None] == np.array(LABELS)[None, :]).astype(float), axes=(TREE, SPECIES))
    by_take = Index("by take", maturity_years.take(species, axis=SPECIES), axes=(TREE,))
    by_sum = Index("by sum", (one_hot * maturity_years).sum(axis=SPECIES), axes=(TREE,))
    result = Evaluation(Scenario(_model(species, maturity_years, one_hot, by_take, by_sum))).evaluate()
    np.testing.assert_array_equal(result.expected(by_take).values, EXPECTED)
    np.testing.assert_array_equal(result.expected(by_take).values, result.expected(by_sum).values)


def test_inferred_axes_without_warning():
    """The result's axes are inferred from the table's and the codes' without an AxesInferenceWarning."""
    species, _ = _inputs()
    table = ConstIndex("table", np.arange(6.0).reshape(3, 2), axes=(SPECIES, TIME_AXIS))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        looked_up = Index("looked up", 2.0 * table.take(species, axis=SPECIES) + 1.0)
    assert set(looked_up.output_axes) == {TREE, TIME_AXIS}
    result = Evaluation(Scenario(_model(species, table, looked_up))).evaluate()
    positions = [LABELS.index(code) for code in CODES]
    expected = 2.0 * np.arange(6.0).reshape(3, 2)[positions] + 1.0
    np.testing.assert_array_equal(result.expected(looked_up, axes=("tree", "time")).values, expected)


def test_graph_facade():
    """graph.take(table, codes, axis) is the same lookup."""
    species, maturity_years = _inputs()
    looked_up = Index("looked up", graph.take(maturity_years, species, SPECIES), axes=(TREE,))
    result = Evaluation(Scenario(_model(species, maturity_years, looked_up))).evaluate()
    np.testing.assert_array_equal(result.expected(looked_up).values, EXPECTED)


def test_uncertain_table():
    """A table sampled per species: each tree reads its species' sample, in every ensemble member."""
    species, _ = _inputs()
    price = DistributionIndex("price", stats.uniform, {"loc": 0.0, "scale": 1.0}, axes=(SPECIES,), shape=(3,))
    cost = Index("cost", price.take(species, axis=SPECIES), axes=(TREE,))
    scenario = Scenario(_model(species, price, cost))
    result = Evaluation(scenario).evaluate(
        ensemble=DistributionEnsemble(scenario, size=5, rng=np.random.default_rng(0))
    )
    prices = result.samples(price, axes=("_ensemble", "species")).values
    costs = result.samples(cost, axes=("_ensemble", "tree")).values
    np.testing.assert_array_equal(costs, prices[:, [LABELS.index(code) for code in CODES]])


def test_codes_depending_on_a_parameter():
    """Codes computed from a swept parameter are checked and looked up in each parameter slice."""
    _, maturity_years = _inputs()
    factor = Index("factor", None)
    all_oak = ConstIndex("all oak", np.full(4, "oak"), axes=(TREE,))
    as_coded = ConstIndex("as coded", CODES, axes=(TREE,))
    species = Index("species", graph.where(factor > 1.5, all_oak, as_coded), axes=(TREE,))
    maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(TREE,))
    result = Evaluation(Scenario(_model(maturity_years, factor, all_oak, as_coded, species, maturity))).evaluate(
        parameters={factor: np.array([1.0, 2.0])}
    )
    np.testing.assert_array_equal(result.expected(maturity).values, [EXPECTED, np.full(4, 40.0)])


def test_invalid_codes_raise_when_evaluated():
    """Codes that are not constant are checked during the evaluation."""
    _, maturity_years = _inputs()
    factor = Index("factor", None)
    elm = ConstIndex("elm", np.full(4, "elm"), axes=(TREE,))
    as_coded = ConstIndex("as coded", CODES, axes=(TREE,))
    species = Index("species", graph.where(factor > 1.5, elm, as_coded), axes=(TREE,))
    maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(TREE,))
    with pytest.raises(ValueError, match=r"codes \['elm'\] are not labels of axis 'species'"):
        Evaluation(Scenario(_model(maturity_years, factor, elm, as_coded, species, maturity))).evaluate(
            parameters={factor: np.array([1.0, 2.0])}
        )


def test_no_entities():
    """With no trees, the result is empty."""
    none = DomainAxis("tree", type=SetType(length=0))
    species = ConstIndex("species", np.array([], dtype=str), axes=(none,))
    _, maturity_years = _inputs()
    maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(none,))
    result = Evaluation(Scenario(_model(species, maturity_years, maturity))).evaluate()
    assert result.expected(maturity).values.shape == (0,)
