"""Categorical overrides in a Scenario: evidence (str, list) conditions the joint distribution.

The scenario's distribution is the model's, after its model changes (dict
overrides), conditioned on its evidence (str and list overrides). The tests
compare CrossProductEnsemble's weights with the conditioned joint distribution
computed by brute force over every combination of outcomes.
"""

# SPDX-License-Identifier: Apache-2.0

import itertools

import numpy as np
import pytest
from scipy import stats

from civic_digital_twins.dt_model import (
    CategoricalIndex,
    CategoricalSamplingWarning,
    ConditionalCategoricalIndex,
    ConditionalDistributionIndex,
    CrossProductEnsemble,
    DistributionEnsemble,
    DistributionIndex,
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
    sample_across,
)


@define("Holder")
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


# season -> weather -> crowd, with P(rainy | july) = 0.3 and P(rainy | august) = 0.2.
SEASON = {"july": 0.5, "august": 0.5}
WEATHER = {
    "july": {"good": 0.5, "cloudy": 0.2, "rainy": 0.3},
    "august": {"good": 0.6, "cloudy": 0.2, "rainy": 0.2},
}
CROWD = {
    "good": {"high": 0.9, "low": 0.1},
    "cloudy": {"high": 0.5, "low": 0.5},
    "rainy": {"high": 0.2, "low": 0.8},
}


def _chain():
    """Return (season, weather, crowd): a three-level chain of categoricals."""
    season = CategoricalIndex("season", SEASON)
    weather = ConditionalCategoricalIndex(
        "weather", [season], ["good", "cloudy", "rainy"], lambda season: WEATHER[season]
    )
    crowd = ConditionalCategoricalIndex("crowd", [weather], ["high", "low"], lambda weather: CROWD[weather])
    return season, weather, crowd


def _joint(evidence: dict[str, set[str]], weather_table=None) -> dict[tuple[str, str, str], float]:
    """Brute force: P(season, weather, crowd | evidence), each event a set of allowed outcomes."""
    weather_table = weather_table or WEATHER
    joint = {}
    for s, w, c in itertools.product(SEASON, ["good", "cloudy", "rainy"], ["high", "low"]):
        values = {"season": s, "weather": w, "crowd": c}
        if all(values[name] in allowed for name, allowed in evidence.items()):
            joint[(s, w, c)] = SEASON[s] * weather_table[s][w] * CROWD[w][c]
    total = sum(joint.values())
    return {k: p / total for k, p in joint.items()}


def _ensemble_joint(ens: CrossProductEnsemble, season, weather, crowd) -> dict[tuple[str, str, str], float]:
    """Aggregate the ensemble's weights by (season, weather, crowd)."""
    a = ens.assignments()
    out: dict[tuple[str, str, str], float] = {}
    for s, w, c, p in zip(a[season], a[weather], a[crowd], ens.ensemble_weights[0]):
        out[(s, w, c)] = out.get((s, w, c), 0.0) + float(p)
    return out


def _assert_joint(actual: dict, expected: dict) -> None:
    assert set(actual) == set(expected)
    for key, p in expected.items():
        assert actual[key] == pytest.approx(p), key


# ---------------------------------------------------------------------------
# Conditioning: the ensemble enumerates the conditioned joint distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "evidence"),
    [
        pytest.param({}, {}, id="no-evidence"),
        pytest.param({"season": "july"}, {"season": {"july"}}, id="root-fixed"),
        pytest.param({"weather": "rainy"}, {"weather": {"rainy"}}, id="middle-fixed"),
        pytest.param({"crowd": "low"}, {"crowd": {"low"}}, id="leaf-fixed"),
        pytest.param({"weather": ["cloudy", "rainy"]}, {"weather": {"cloudy", "rainy"}}, id="middle-restricted"),
        pytest.param({"crowd": ["high", "low"]}, {}, id="leaf-full-support"),
        pytest.param(
            {"season": "august", "crowd": "low"}, {"season": {"august"}, "crowd": {"low"}}, id="root-and-leaf-fixed"
        ),
        pytest.param(
            {"season": ["july"], "weather": ["good", "rainy"], "crowd": "high"},
            {"season": {"july"}, "weather": {"good", "rainy"}, "crowd": {"high"}},
            id="evidence-everywhere",
        ),
    ],
)
def test_ensemble_weights_are_the_conditioned_joint(overrides, evidence):
    """Every combination's weight is its probability given the scenario's evidence, by Bayes' rule."""
    season, weather, crowd = _chain()
    by_name = {"season": season, "weather": weather, "crowd": crowd}
    scenario = Scenario(_model(season, weather, crowd), overrides={by_name[k]: v for k, v in overrides.items()})
    ens = CrossProductEnsemble(scenario)
    _assert_joint(_ensemble_joint(ens, season, weather, crowd), _joint(evidence))


def test_fixing_a_child_updates_its_parent_by_bayes_rule():
    """P(july | rainy) = 0.5 · 0.3 / (0.5 · 0.3 + 0.5 · 0.2) = 0.6: conditioning, not intervention."""
    season, weather, crowd = _chain()
    ens = CrossProductEnsemble(Scenario(_model(season, weather, crowd), overrides={weather: "rainy"}))
    a = ens.assignments()
    p_july = ens.ensemble_weights[0][a[season] == "july"].sum()
    assert p_july == pytest.approx(0.6)
    assert set(a[weather]) == {"rainy"}


def test_one_element_list_is_the_fixed_value():
    """A list with one outcome is the same evidence as that outcome."""
    season, weather, crowd = _chain()
    model = _model(season, weather, crowd)
    fixed = CrossProductEnsemble(Scenario(model, overrides={weather: "rainy"}))
    listed = CrossProductEnsemble(Scenario(model, overrides={weather: ["rainy"]}))
    _assert_joint(_ensemble_joint(listed, season, weather, crowd), _ensemble_joint(fixed, season, weather, crowd))


def test_dict_on_a_conditional_categorical_replaces_its_probabilities_for_every_parent():
    """A dict is a model change: weather no longer depends on season, and season keeps its prior."""
    season, weather, crowd = _chain()
    new = {"good": 0.1, "cloudy": 0.1, "rainy": 0.8}
    scenario = Scenario(_model(season, weather, crowd), overrides={weather: new})
    ens = CrossProductEnsemble(scenario)
    table = {s: new for s in SEASON}
    _assert_joint(_ensemble_joint(ens, season, weather, crowd), _joint({}, weather_table=table))


def test_dict_change_then_evidence_on_a_descendant():
    """The model change applies first, then the evidence conditions the changed model."""
    season, weather, crowd = _chain()
    new = {"good": 0.1, "cloudy": 0.1, "rainy": 0.8}
    scenario = Scenario(_model(season, weather, crowd), overrides={weather: new, crowd: "high"})
    ens = CrossProductEnsemble(scenario)
    table = {s: new for s in SEASON}
    _assert_joint(_ensemble_joint(ens, season, weather, crowd), _joint({"crowd": {"high"}}, weather_table=table))


def test_fixed_categoricals_are_in_the_assignments():
    """A fixed categorical is enumerated with its one outcome, so its children and sample_across find it."""
    season, weather, crowd = _chain()
    ens = CrossProductEnsemble(Scenario(_model(season, weather, crowd), overrides={season: "july"}))
    assert set(ens.assignments()[season]) == {"july"}


def test_fixed_weight_free_categorical():
    """A weight-free categorical (support only) can be fixed: it is the only outcome."""
    mode = CategoricalIndex("mode", ["bike", "train"])
    ens = CrossProductEnsemble(Scenario(_model(mode), overrides={mode: "train"}))
    assert ens.assignments()[mode].tolist() == ["train"]
    np.testing.assert_array_equal(ens.ensemble_weights[0], [1.0])


def test_sampled_categorical_keeps_the_probability_of_the_evidence():
    """Sampling a restricted conditional categorical still weights each parent by P(evidence | parent).

    weather has 4 outcomes, restricted to 3 (more than the limit of 2, so sampled; season, with 2, is
    enumerated). Each draw carries P(weather ∈ {b, c, d} | season) / 2, so the seasons' total weights
    are their exact posterior probabilities: P(july | S) = 0.5 · 0.6 / (0.5 · 0.6 + 0.5 · 0.9) = 0.4.
    """
    season = CategoricalIndex("season", SEASON)
    table = {"july": {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1}, "august": {"a": 0.1, "b": 0.2, "c": 0.3, "d": 0.4}}
    weather = ConditionalCategoricalIndex("weather", [season], ["a", "b", "c", "d"], lambda season: table[season])
    scenario = Scenario(_model(season, weather), overrides={weather: ["b", "c", "d"]})
    with pytest.warns(CategoricalSamplingWarning, match=r"'weather' has 3 outcomes"):
        ens = CrossProductEnsemble(scenario, max_categorical_size=2, rng=np.random.default_rng(0))
    a = ens.assignments()
    assert set(a[weather]) <= {"b", "c", "d"}
    p_july = ens.ensemble_weights[0][a[season] == "july"].sum()
    assert p_july == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Cross-check: scenario evidence equals conditioning the unrestricted result
# ---------------------------------------------------------------------------


def _score(season, weather, crowd) -> Index:
    """Return a deterministic output depending on all three categoricals."""
    return Index(
        "score",
        graph.where(season == "july", 100.0, 200.0)
        + graph.where(weather == "rainy", 10.0, graph.where(weather == "cloudy", 20.0, 30.0))
        + graph.where(crowd == "high", 1.0, 2.0),
    )


@pytest.mark.parametrize(
    "evidence",
    [
        pytest.param({"weather": ["rainy"]}, id="weather-rainy"),
        pytest.param({"crowd": ["low"]}, id="crowd-low"),
        pytest.param({"weather": ["cloudy", "rainy"], "crowd": ["high"]}, id="two-events"),
    ],
)
def test_scenario_evidence_equals_conditioning_the_unrestricted_result(evidence):
    """E[y | evidence] from a scenario equals the weighted mean of y over the matching samples of the full ensemble."""
    season, weather, crowd = _chain()
    y = _score(season, weather, crowd)
    model = _model(season, weather, crowd, y)
    by_name = {"season": season, "weather": weather, "crowd": crowd}

    full = Scenario(model)
    full_result = Evaluation(full).evaluate(ensemble=CrossProductEnsemble(full))
    mask = np.ones(full_result.weights.shape, dtype=bool)
    for name, allowed in evidence.items():
        mask &= np.isin(full_result.samples(by_name[name]).values, allowed)
    w = full_result.weights * mask
    conditioned = float((w * full_result.samples(y).values).sum() / w.sum())

    restricted = Scenario(model, overrides={by_name[k]: v for k, v in evidence.items()})
    restricted_result = Evaluation(restricted).evaluate(ensemble=CrossProductEnsemble(restricted))
    assert float(restricted_result.expected(y).values) == pytest.approx(conditioned)


# ---------------------------------------------------------------------------
# The issue's model: fixed categoricals through ensemble, draw_batch, evaluation and sample_across
# ---------------------------------------------------------------------------


def _presence_stats(season, weather):
    return stats.norm(loc=(1000 if season == "july" else 1500) * (1.0 if weather == "good" else 0.6), scale=1.0)


def _issue_model(conditional_weather: bool = True):
    season = CategoricalIndex("season", {"july": 0.5, "august": 0.5})
    if conditional_weather:
        weather = ConditionalCategoricalIndex(
            "weather",
            parents=[season],
            support=["good", "rainy"],
            factory=lambda season: {"good": 0.7, "rainy": 0.3} if season == "july" else {"good": 0.8, "rainy": 0.2},
        )
    else:
        weather = CategoricalIndex("weather", {"good": 0.75, "rainy": 0.25})
    presence = ConditionalDistributionIndex("presence", [season, weather], _presence_stats)
    usage = Index("usage", presence * 2.0)
    return _model(season, weather, presence, usage), season, weather, presence


ISSUE_CASES = [
    pytest.param(True, {}, id="nothing-fixed"),
    pytest.param(True, {"season": "july"}, id="season-fixed"),
    pytest.param(True, {"weather": "rainy"}, id="weather-fixed"),
    pytest.param(True, {"season": "july", "weather": "rainy"}, id="both-fixed"),
    pytest.param(True, {"season": ["july"]}, id="season-list"),
    pytest.param(True, {"weather": ["rainy"]}, id="weather-list"),
    pytest.param(True, {"season": ["july"], "weather": ["rainy"]}, id="both-lists"),
    pytest.param(False, {"weather": "rainy"}, id="plain-weather-fixed"),
    pytest.param(False, {"weather": ["rainy"]}, id="plain-weather-list"),
]


@pytest.mark.parametrize(("conditional", "overrides"), ISSUE_CASES)
def test_issue_cases_run_end_to_end(conditional, overrides):
    """Every scenario of the issue builds, draws batches, evaluates and samples across the ensemble."""
    model, season, weather, presence = _issue_model(conditional)
    by_name = {"season": season, "weather": weather}
    scenario = Scenario(model, overrides={by_name[k]: v for k, v in overrides.items()}, parameter_axes=[presence])
    ensemble = CrossProductEnsemble(scenario, rng=np.random.default_rng(0))
    ensemble.draw_batch(2, np.random.default_rng(1))
    Evaluation(scenario).evaluate(ensemble=ensemble, parameters={presence: np.linspace(0, 2000, 5)})
    samples = sample_across(ensemble, [presence], total=200, rng=np.random.default_rng(1))
    assert samples[presence].size > 0


def test_sample_across_draws_in_proportion_to_the_conditioned_weights():
    """With weather fixed to rainy, July days are 60% of the samples (P(july | rainy) = 0.6)."""
    model, season, weather, presence = _issue_model()
    scenario = Scenario(model, overrides={weather: "rainy"}, parameter_axes=[presence])
    ensemble = CrossProductEnsemble(scenario)
    samples = sample_across(ensemble, [presence], total=200, rng=np.random.default_rng(0))[presence]
    # July rainy presence is around 600, August rainy around 900.
    assert np.count_nonzero(samples < 750) == 120
    assert np.count_nonzero(samples >= 750) == 80


def test_draw_batch_with_a_fixed_parent_of_a_conditional_distribution():
    """draw_batch samples a conditional distribution whose categorical parent is fixed."""
    model, season, weather, presence = _issue_model()
    ensemble = CrossProductEnsemble(Scenario(model, overrides={season: "july"}), n_samples_per_combo=2)
    batch = ensemble.draw_batch(3, np.random.default_rng(0))
    assert batch.assignments()[presence].shape == (6,)
    assert set(batch.assignments()[season]) == {"july"}


# ---------------------------------------------------------------------------
# Parents the ensemble cannot provide
# ---------------------------------------------------------------------------


def test_categorical_parent_declared_as_a_parameter_axis_raises():
    """A conditional categorical's parent must be enumerated, not swept as a parameter axis."""
    season, weather, crowd = _chain()
    scenario = Scenario(_model(season, weather, crowd), parameter_axes=[season])
    with pytest.raises(ValueError, match=r"'weather' depends on 'season', which the ensemble neither enumerates"):
        CrossProductEnsemble(scenario)


def test_distribution_parent_declared_as_a_parameter_axis_raises():
    """A conditional distribution's distribution parent must be sampled, not swept as a parameter axis."""
    capacity = DistributionIndex("capacity", stats.norm, {"loc": 10.0, "scale": 1.0})
    load = ConditionalDistributionIndex("load", [capacity], lambda capacity: stats.norm(loc=capacity, scale=1.0))
    scenario = Scenario(_model(capacity, load), parameter_axes=[capacity])
    with pytest.raises(ValueError, match=r"'load' depends on 'capacity'"):
        CrossProductEnsemble(scenario)


# ---------------------------------------------------------------------------
# Fixed categoricals whose parents are parameter axes
# ---------------------------------------------------------------------------


def test_fixed_child_of_a_parameter_axis_keeps_its_value():
    """Within a parameter slice, a fixed child of a parameter axis has one probability: nothing to condition."""
    season, weather, crowd = _chain()
    scenario = Scenario(_model(season, weather, crowd), overrides={weather: "rainy"}, parameter_axes=[season])
    ensemble = CrossProductEnsemble(scenario)
    assignments = ensemble.assignments()
    assert weather not in assignments
    weights = dict(zip(assignments[crowd], ensemble.ensemble_weights[0]))
    assert weights == pytest.approx(CROWD["rainy"])


def test_fixed_child_of_a_parameter_axis_is_a_parent_of_a_conditional_distribution():
    """A conditional distribution reads the fixed value of its categorical parent, in the ensemble and in draw_batch."""
    season, weather, _ = _chain()
    level = ConditionalDistributionIndex(
        "level", [weather], lambda weather: stats.norm(loc=1.0 if weather == "rainy" else 0.0, scale=1e-9)
    )
    scenario = Scenario(_model(season, weather, level), overrides={weather: "rainy"}, parameter_axes=[season])
    ensemble = CrossProductEnsemble(scenario, n_samples_per_combo=3)
    np.testing.assert_allclose(ensemble.assignments()[level], 1.0)
    np.testing.assert_allclose(ensemble.draw_batch(2, np.random.default_rng(0)).assignments()[level], 1.0)


def test_fixed_child_of_a_parameter_axis_with_fixed_other_parents():
    """Fixed parents of a fixed child of a parameter axis are values, not outcomes to condition on."""
    season = CategoricalIndex("season", SEASON)
    region = CategoricalIndex("region", {"north": 0.5, "south": 0.5})
    weather = ConditionalCategoricalIndex(
        "weather", [season, region], ["good", "rainy"], lambda season, region: {"good": 0.5, "rainy": 0.5}
    )
    scenario = Scenario(
        _model(season, region, weather), overrides={region: "north", weather: "rainy"}, parameter_axes=[season]
    )
    assert set(CrossProductEnsemble(scenario).assignments()[region]) == {"north"}


def test_fixed_child_of_a_parameter_axis_and_of_an_enumerated_categorical_raises():
    """Conditioning a random parent on it would need different weights for each parameter value."""
    season = CategoricalIndex("season", SEASON)
    region = CategoricalIndex("region", {"north": 0.5, "south": 0.5})
    weather = ConditionalCategoricalIndex(
        "weather", [season, region], ["good", "rainy"], lambda season, region: {"good": 0.5, "rainy": 0.5}
    )
    scenario = Scenario(_model(season, region, weather), overrides={weather: "rainy"}, parameter_axes=[season])
    with pytest.raises(
        ValueError,
        match=r"'weather' is fixed to 'rainy' and depends both on the parameter axis 'season' and on 'region'",
    ):
        CrossProductEnsemble(scenario)


# ---------------------------------------------------------------------------
# Ensembles that sample independently cannot condition on evidence
# ---------------------------------------------------------------------------


def _independent_ensembles():
    return [
        pytest.param(lambda scenario: DistributionEnsemble(scenario, size=10), "DistributionEnsemble", id="dist"),
        pytest.param(
            lambda scenario: PartitionedEnsemble(scenario, [], default_axis=EnsembleAxisSpec("all", [], 10)),
            "PartitionedEnsemble",
            id="partitioned",
        ),
    ]


@pytest.mark.parametrize(("build", "name"), _independent_ensembles())
def test_independent_ensembles_reject_evidence_on_a_sampled_parent(build, name):
    """Fixing weather would condition season, which these ensembles sample from its prior."""
    season, weather, _ = _chain()
    scenario = Scenario(_model(season, weather), overrides={weather: "rainy"})
    with pytest.raises(ValueError, match=rf"{name}: 'weather' is fixed to 'rainy' and depends on 'season'"):
        build(scenario)


@pytest.mark.parametrize(("build", "name"), _independent_ensembles())
def test_independent_ensembles_accept_evidence_on_a_fixed_parent(build, name):
    """With season fixed as well, there is nothing left to condition."""
    season, weather, _ = _chain()
    region = CategoricalIndex("region", {"north": 0.5, "south": 0.5})
    scenario = Scenario(_model(season, weather, region), overrides={season: "july", weather: "rainy"})
    assert set(build(scenario).assignments()) == {region}


def test_distribution_ensemble_accepts_evidence_on_an_excluded_parent():
    """A parent excluded from the ensemble (a parameter at evaluation time) is not sampled."""
    season, weather, _ = _chain()
    scenario = Scenario(_model(season, weather), overrides={weather: "rainy"})
    assert dict(DistributionEnsemble(scenario, size=3, exclude=frozenset({season})).assignments()) == {}


# ---------------------------------------------------------------------------
# Override validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "error", "message"),
    [
        pytest.param([], ValueError, r"must not be empty", id="empty-list"),
        pytest.param(["rainy", "snowy"], ValueError, r"outside its support .* \['snowy'\]", id="list-outside"),
        pytest.param(["rainy", "rainy"], ValueError, r"repeats outcomes: \['rainy'\]", id="list-repeated"),
        pytest.param({}, ValueError, r"must not be empty", id="empty-dict"),
        pytest.param({"snowy": 1.0}, ValueError, r"keys outside its support", id="dict-outside"),
        pytest.param({"good": 1.0, "rainy": 0.0}, ValueError, r"strictly positive", id="dict-zero"),
        pytest.param({"good": 0.5, "rainy": 0.4}, ValueError, r"must sum to 1.0", id="dict-sum"),
        pytest.param("snowy", ValueError, r"not in the support", id="str-outside"),
        pytest.param(0.5, TypeError, r"must be a str", id="float"),
    ],
)
def test_conditional_categorical_override_validation(value, error, message):
    """Overrides of a conditional categorical are checked when the scenario is created."""
    season, weather, crowd = _chain()
    with pytest.raises(error, match=message):
        Scenario(_model(season, weather, crowd), overrides={weather: value})


def test_repeated_outcomes_in_a_plain_categorical_list_raise():
    """A list override must not repeat outcomes, for a plain categorical as well."""
    season, _, _ = _chain()
    with pytest.raises(ValueError, match=r"repeats outcomes: \['july'\]"):
        Scenario(_model(season), overrides={season: ["july", "july"]})


def test_scenario_outcomes_report_unnormalised_probabilities():
    """Scenario._outcomes_for keeps the allowed outcomes with their probabilities given the parents, unnormalised."""
    season, weather, crowd = _chain()
    scenario = Scenario(_model(season, weather, crowd), overrides={weather: ["cloudy", "rainy"]})
    assert scenario._outcomes_for(weather, season="july") == {"cloudy": 0.2, "rainy": 0.3}
    assert scenario._outcomes_for(season) == SEASON
    pinned = Scenario(_model(season, weather, crowd), overrides={season: "august", crowd: "low"})
    assert pinned._outcomes_for(season) == {"august": 1.0}
    assert pinned._outcomes_for(crowd, weather="good") == {"low": 0.1}


# ---------------------------------------------------------------------------
# Independent ensembles sample a categorical from its scenario probabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("override", "share_of_a"),
    [
        pytest.param({"a": 0.9, "b": 0.1}, 0.9, id="dict"),
        pytest.param(["a"], 1.0, id="list"),
    ],
)
def test_distribution_ensemble_honours_categorical_overrides(override, share_of_a):
    """Dict and list overrides change the probabilities DistributionEnsemble and PartitionedEnsemble sample from."""
    c = CategoricalIndex("c", {"a": 0.5, "b": 0.5})
    scenario = Scenario(_model(c), overrides={c: override})
    rng = np.random.default_rng(0)
    ens = DistributionEnsemble(scenario, size=4000, rng=rng)
    assert np.mean(ens.assignments()[c] == "a") == pytest.approx(share_of_a, abs=0.02)
    assert np.mean([assignment[c][0] == "a" for _, assignment in ens]) == pytest.approx(share_of_a, abs=0.02)
    assert np.mean(ens.draw_batch(4000, rng).assignments()[c] == "a") == pytest.approx(share_of_a, abs=0.02)
    partitioned = PartitionedEnsemble(scenario, [EnsembleAxisSpec("all", [c], 4000)], rng=rng)
    assert np.mean(partitioned.assignments()[c] == "a") == pytest.approx(share_of_a, abs=0.02)
    assert np.mean(partitioned.draw_batch(4000, rng).assignments()[c] == "a") == pytest.approx(share_of_a, abs=0.02)
