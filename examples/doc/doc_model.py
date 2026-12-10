"""Runnable snippets from docs/design/dd-cdt-model.md."""
# SPDX-License-Identifier: Apache-2.0

import sys
import warnings
from pathlib import Path

# Add examples/ to sys.path so overtourism_molveno can be imported.
_examples_dir = Path(__file__).parent.parent
if str(_examples_dir) not in sys.path:
    sys.path.insert(0, str(_examples_dir))

from civic_digital_twins.dt_model import ConstIndex, Model  # noqa: E402

# ---------------------------------------------------------------------------
# Block 00: dd-cdt-model.md — Index Types: Index modes
# ---------------------------------------------------------------------------


def _demo_00_index_modes() -> None:
    """Block 00: Index modes."""
    from scipy import stats

    from civic_digital_twins.dt_model import ConstIndex, DistributionIndex, Index

    # Distribution-backed (abstract — must be resolved in each scenario)
    # Pass any scipy-compatible distribution callable and a params dict:
    cap_dist = DistributionIndex("capacity", stats.uniform, {"loc": 400.0, "scale": 200.0})

    mu = DistributionIndex("mu", stats.norm, {"loc": 0.5, "scale": 0.1})

    # Constant
    cap = ConstIndex("capacity", 500.0)

    # Formula referencing other indexes
    load = Index("load", mu * cap)

    # Explicit placeholder (resolved by the caller)
    demand = Index("demand", None)

    assert cap_dist.frozen_distribution is not None
    assert mu.frozen_distribution is not None
    assert cap.concrete_default == 500.0
    assert demand.is_abstract
    _ = load

    from civic_digital_twins.dt_model.axes import DOMAIN, Axis

    row, col = Axis("row", DOMAIN), Axis("col", DOMAIN)
    grid = DistributionIndex("m", stats.randint, {"low": 1, "high": 4}, axes=(row, col), shape=(2, 2))

    assert grid.shape == (2, 2)
    assert grid.output_axes == (row, col)


# ---------------------------------------------------------------------------
# Block 01: dd-cdt-model.md — Index Types: CategoricalIndex
# ---------------------------------------------------------------------------


def _demo_01_categorical_index() -> None:
    """Block 01: CategoricalIndex placeholder."""
    from civic_digital_twins.dt_model import CategoricalIndex

    mode = CategoricalIndex("mode", {"bike": 0.3, "train": 0.7})

    assert mode.is_abstract
    assert mode.support == ["bike", "train"]


# ---------------------------------------------------------------------------
# Block 02: dd-cdt-model.md — CategoricalIndex: weight-free form
# ---------------------------------------------------------------------------


def _demo_02_categorical_index_weight_free() -> None:
    """Block 02: CategoricalIndex weight-free (support-only) form."""
    from civic_digital_twins.dt_model import CategoricalIndex

    mode_param = CategoricalIndex("mode_param", ["bike", "train"])

    assert mode_param.support == ["bike", "train"]
    try:
        mode_param.outcomes
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# Block 03: dd-cdt-model.md — ConditionalCategoricalIndex
# ---------------------------------------------------------------------------


def _demo_03_conditional_categorical_index() -> None:
    """Block 03: ConditionalCategoricalIndex."""
    from civic_digital_twins.dt_model import CategoricalIndex, ConditionalCategoricalIndex

    cv_season = CategoricalIndex("season", {"low": 0.6, "high": 0.4})

    def weekend_probs(season):
        return {"yes": 0.4, "no": 0.6} if season == "low" else {"yes": 0.3, "no": 0.7}

    cv_weekend = ConditionalCategoricalIndex("weekend", [cv_season], ["yes", "no"], weekend_probs)

    assert cv_weekend.is_abstract  # abstract


# ---------------------------------------------------------------------------
# Block 04: dd-cdt-model.md — ConditionalDistributionIndex
# ---------------------------------------------------------------------------


def _demo_04_conditional_distribution_index() -> None:
    """Block 04: ConditionalDistributionIndex."""
    from scipy import stats

    from civic_digital_twins.dt_model import CategoricalIndex, ConditionalDistributionIndex

    cv_weather = CategoricalIndex("weather", {"good": 0.5, "bad": 0.5})

    def load_dist(weather):
        if weather == "good":
            return stats.uniform(loc=100.0, scale=200.0)
        return stats.uniform(loc=50.0, scale=100.0)

    pv_load = ConditionalDistributionIndex("load", [cv_weather], load_dist)

    assert pv_load.is_abstract  # abstract — resolved per-scenario by the ensemble


# ---------------------------------------------------------------------------
# Block 02: dd-cdt-model.md — TimeseriesIndex
# ---------------------------------------------------------------------------


def _demo_02_timeseries_index() -> None:
    """Block 02: TimeseriesIndex."""
    import numpy as np

    from civic_digital_twins.dt_model import TimeseriesIndex

    # Fixed time series
    flow = TimeseriesIndex("flow", np.array([10.0, 20.0, 30.0]))

    # Placeholder (externally supplied)
    demand_ts = TimeseriesIndex("demand_ts")

    assert flow.concrete_default is not None
    assert demand_ts.is_abstract


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Shape classes
# ---------------------------------------------------------------------------


def _demo_shape_classes() -> None:
    """Block: shape classes (GridIndex/ConstGridIndex/DistributionGridIndex)."""
    import numpy as np
    from scipy import stats

    from civic_digital_twins.dt_model import ConstIndex, DistributionIndex, Index
    from civic_digital_twins.dt_model.axes import DomainAxis, SpaceType

    x = DomainAxis("x", type=SpaceType(spacing=1.0))
    y = DomainAxis("y", type=SpaceType(spacing=1.0))

    class GridIndex(Index, axes=(x, y)): ...

    class ConstGridIndex(ConstIndex, GridIndex): ...

    class DistributionGridIndex(DistributionIndex, GridIndex): ...

    grid = GridIndex("grid", np.ones((2, 2)))
    const_grid = ConstGridIndex("const_grid", np.zeros((2, 2)))
    noise = DistributionGridIndex("noise", stats.norm, {"loc": 0.0, "scale": 1.0}, shape=(2, 2))

    assert grid.output_axes == (x, y)
    assert const_grid.output_axes == (x, y)
    assert noise.output_axes == (x, y)
    assert isinstance(noise, GridIndex)


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Shape classes: inline shapes
# ---------------------------------------------------------------------------


def _demo_inline_shapes() -> None:
    """Block: Annotated[Index, Axes(...)] and Annotated[DistributionIndex, Axes(...)] fields."""
    from typing import Annotated

    import numpy as np
    from scipy import stats

    from civic_digital_twins.dt_model import Axes, DistributionIndex, Index, inputs
    from civic_digital_twins.dt_model.axes import DomainAxis, SetType

    tree = DomainAxis("tree")
    species = DomainAxis("species", type=SetType(labels=("oak", "pine")))

    @inputs
    class ForestInputs:
        composition: Annotated[Index, Axes(tree, species)]
        growth: Annotated[DistributionIndex, Axes(tree)]

    forest = ForestInputs(
        composition=Index("composition", np.zeros((4, 2)), axes=(tree, species)),
        growth=DistributionIndex("growth", stats.uniform, {"loc": 0.0, "scale": 0.1}, axes=(tree,), shape=(4,)),
    )

    assert forest.composition.output_axes == (tree, species)
    assert forest.growth.output_axes == (tree,)


# ---------------------------------------------------------------------------
# Block 05: dd-cdt-model.md — Model: Recommended API abstract_indexes / is_instantiated
# ---------------------------------------------------------------------------


def _demo_05_recommended_api() -> None:
    """Block 05: Recommended API — abstract_indexes / is_instantiated."""
    from scipy import stats

    from civic_digital_twins.dt_model import DistributionIndex, Index, Model, define, inputs, outputs

    @define("Demo")
    class DemoModel(Model):

        @inputs
        class Inputs:
            x: DistributionIndex
            y: DistributionIndex

        @outputs
        class Outputs:
            z: Index

        def compute(self, inputs: Inputs) -> Outputs:
            z = Index("z", inputs.x + inputs.y)
            return DemoModel.Outputs(z=z)

    x = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 10.0})
    y = DistributionIndex("y", stats.uniform, {"loc": 0.0, "scale": 10.0})
    m = DemoModel(inputs=DemoModel.Inputs(x=x, y=y))
    assert len(m.abstract_indexes()) == 2
    assert any(idx is x for idx in m.abstract_indexes())
    assert any(idx is y for idx in m.abstract_indexes())
    assert m.is_instantiated() is False


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — @config: RoutingModel example
# ---------------------------------------------------------------------------


def _demo_config_routing() -> None:
    """Block: @config — RoutingModel example."""
    from civic_digital_twins.dt_model import Index, Model, config, define, inputs, outputs

    @define("Routing")
    class RoutingModel(Model):

        @inputs
        class Inputs:
            demand: Index

        @config
        class Config:
            policy: str = "shortest_path"

        @outputs
        class Outputs:
            cost: Index

        def compute(self, inputs: Inputs, *, config: Config) -> Outputs:
            factor = 2.0 if config.policy == "shortest_path" else 1.0
            return RoutingModel.Outputs(cost=Index("cost", inputs.demand * factor))

    demand = Index("demand", None)
    m = RoutingModel(inputs=RoutingModel.Inputs(demand=demand), config=RoutingModel.Config(policy="shortest_path"))
    assert m.outputs.cost is not None


# ---------------------------------------------------------------------------
# Block 06: dd-cdt-model.md — Scenario: what-if overrides
# ---------------------------------------------------------------------------


def _demo_06_scenario_overrides() -> None:
    """Block 06: Scenario what-if overrides."""
    from civic_digital_twins.dt_model import Index, Model, Scenario, define, inputs, outputs

    @define("Parking")
    class ParkingModel(Model):

        @inputs
        class Inputs:
            cost: Index

        @outputs
        class Outputs:
            cost: Index

        def compute(self, inputs: Inputs) -> Outputs:
            return ParkingModel.Outputs(cost=inputs.cost)

    cost = Index("cost", 8.0)
    model = ParkingModel(inputs=ParkingModel.Inputs(cost=cost))
    base = Scenario(model)  # uses the model's own value
    expensive = Scenario(model, overrides={cost: 12.0})  # what-if: cost = 12.0

    assert base.overrides == {}
    assert expensive.overrides == {cost: 12.0}


# ---------------------------------------------------------------------------
# Block 08: dd-cdt-model.md — Contract Warnings: filterwarnings
# ---------------------------------------------------------------------------


def _demo_08_contract_warnings() -> None:
    """Block 08: Contract warnings — filterwarnings."""
    import warnings

    from civic_digital_twins.dt_model import ModelContractWarning

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ModelContractWarning)
        # All ModelContractWarning subclasses are now raised as hard errors.


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Contract Violations: BadModel/GoodModel InputsContractError
# ---------------------------------------------------------------------------


def _demo_contract_violations_bad_good_model() -> None:
    """Block: Contract Violations — BadModel/GoodModel InputsContractError example."""
    from scipy import stats

    from civic_digital_twins.dt_model import DistributionIndex, Index, InputsContractError, Model, outputs

    class BadModel(Model, legacy=True):

        @outputs
        class Outputs:
            z: Index

        def __init__(self, x: DistributionIndex) -> None:
            # x is a GenericIndex parameter but not in Inputs — raises!
            z = Index("z", x + x)
            super().__init__("bad", outputs=BadModel.Outputs(z=z))

    from civic_digital_twins.dt_model import inputs

    class GoodModel(Model, legacy=True):

        @inputs
        class Inputs:
            x: DistributionIndex

        @outputs
        class Outputs:
            z: Index

        def __init__(self, x: DistributionIndex) -> None:
            z = Index("z", x + x)
            super().__init__(
                "good",
                inputs=GoodModel.Inputs(x=x),
                outputs=GoodModel.Outputs(z=z),
            )

    x = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 10.0})

    try:
        BadModel(x)
        raise AssertionError("Expected InputsContractError when a GenericIndex parameter is absent from Inputs")
    except InputsContractError:
        pass

    good = GoodModel(x)
    assert good.outputs.z is not None


# ---------------------------------------------------------------------------
# Block 12: dd-cdt-model.md — DistributionEnsemble
# ---------------------------------------------------------------------------


def _demo_12_distribution_ensemble() -> None:
    """Block 12: DistributionEnsemble."""
    from scipy import stats

    from civic_digital_twins.dt_model import (
        DistributionEnsemble, DistributionIndex, Index, Model, Scenario, define, inputs, outputs,
    )

    @define("Demo12")
    class DemoModel(Model):

        @inputs
        class Inputs:
            x: DistributionIndex
            y: DistributionIndex

        @outputs
        class Outputs:
            z: Index

        def compute(self, inputs: Inputs) -> Outputs:
            z = Index("z", inputs.x + inputs.y)
            return DemoModel.Outputs(z=z)

    x = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 10.0})
    y = DistributionIndex("y", stats.uniform, {"loc": 0.0, "scale": 10.0})
    model = DemoModel(inputs=DemoModel.Inputs(x=x, y=y))

    scenario = Scenario(model)
    ensemble = DistributionEnsemble(scenario, size=100)

    assert len(ensemble.ensemble_weights[0]) == 100
    weight = ensemble.ensemble_weights[0][0]
    assert abs(weight - 0.01) < 1e-12
    assignments = ensemble.assignments()
    assert x in assignments
    assert y in assignments


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Categorical overrides: conditioning, not intervention
# ---------------------------------------------------------------------------


def _demo_categorical_conditioning() -> None:
    """Block: fixing a conditional categorical conditions its parent by Bayes' rule."""
    from civic_digital_twins.dt_model import (
        CategoricalIndex, ConditionalCategoricalIndex, CrossProductEnsemble, Model, Scenario, define, inputs,
        outputs,
    )

    season = CategoricalIndex("season", {"july": 0.5, "august": 0.5})
    weather = ConditionalCategoricalIndex(
        "weather", [season], ["good", "rainy"],
        lambda season: {"good": 0.7, "rainy": 0.3} if season == "july" else {"good": 0.8, "rainy": 0.2},
    )

    @define("DemoConditioning")
    class DemoModel(Model):

        @inputs
        class Inputs:
            season: CategoricalIndex
            weather: ConditionalCategoricalIndex

        @outputs
        class Outputs:
            pass

        def compute(self, inputs: Inputs) -> Outputs:
            return DemoModel.Outputs()

    model = DemoModel(inputs=DemoModel.Inputs(season=season, weather=weather))
    rainy = Scenario(model, overrides={weather: "rainy"})
    ensemble = CrossProductEnsemble(rainy)
    p_july = ensemble.ensemble_weights[0][ensemble.assignments()[season] == "july"].sum()   # 0.6
    assert abs(p_july - 0.6) < 1e-12


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Reading results by categorical outcome
# ---------------------------------------------------------------------------


def _demo_reading_by_outcome() -> None:
    """Block: probabilities() and expected(by=) read a result branch by branch."""
    from civic_digital_twins.dt_model import (
        CategoricalIndex, ConditionalCategoricalIndex, CrossProductEnsemble, Evaluation, Index, Model, Scenario,
        define, graph, inputs, outputs,
    )

    season = CategoricalIndex("season", {"july": 0.5, "august": 0.5})
    weather = ConditionalCategoricalIndex(
        "weather", [season], ["good", "rainy"],
        lambda season: {"good": 0.7, "rainy": 0.3} if season == "july" else {"good": 0.8, "rainy": 0.2},
    )

    @define("DemoByOutcome")
    class DemoModel(Model):

        @inputs
        class Inputs:
            season: CategoricalIndex
            weather: ConditionalCategoricalIndex

        @outputs
        class Outputs:
            visitors: Index

        def compute(self, inputs: Inputs) -> Outputs:
            visitors = Index(
                "visitors",
                graph.where(inputs.season == "july", 1000.0, 1500.0)
                * graph.where(inputs.weather == "good", 1.0, 0.6),
            )
            return DemoModel.Outputs(visitors=visitors)

    model = DemoModel(inputs=DemoModel.Inputs(season=season, weather=weather))
    scenario = Scenario(model)
    result = Evaluation(scenario).evaluate(ensemble=CrossProductEnsemble(scenario))

    p = result.probabilities(by=[season, weather])  # season × weather, summing to 1
    print(p.sel(season="july", weather="rainy").values)  # 0.15
    by_weather = result.expected(model.outputs.visitors, by=[weather])
    print(by_weather.sel(weather="rainy").values)  # 720.0 = E[visitors | rainy]
    assert abs(float(p.sel(season="july", weather="rainy").values) - 0.15) < 1e-12
    assert abs(float(by_weather.sel(weather="rainy").values) - 720.0) < 1e-9


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — CrossProductEnsemble: filtering CategoricalSamplingWarning
# ---------------------------------------------------------------------------


def _demo_categorical_sampling_warning() -> None:
    """Block: a sampled categorical warns; the warning category can be filtered."""
    import warnings

    import numpy as np

    from civic_digital_twins.dt_model import (
        CategoricalIndex, CategoricalSamplingWarning, CrossProductEnsemble, Model, Scenario, define, inputs, outputs,
    )

    @define("DemoSampling")
    class DemoModel(Model):

        @inputs
        class Inputs:
            hour: CategoricalIndex

        @outputs
        class Outputs:
            pass

        def compute(self, inputs: Inputs) -> Outputs:
            return DemoModel.Outputs()

    hour = CategoricalIndex("hour", {f"h{i:02d}": 1 / 24 for i in range(24)})
    scenario = Scenario(DemoModel(inputs=DemoModel.Inputs(hour=hour)))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CrossProductEnsemble(scenario, max_categorical_size=12, rng=np.random.default_rng(0))
    assert [w.category for w in caught] == [CategoricalSamplingWarning]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=CategoricalSamplingWarning)
        ensemble = CrossProductEnsemble(scenario, max_categorical_size=12, rng=np.random.default_rng(0))
    assert caught == []
    assert len(ensemble) == 12


# ---------------------------------------------------------------------------
# Blocks 14 + 15: dd-cdt-model.md — Grid mode marginalize + End-to-End (1-D)
# ---------------------------------------------------------------------------


def _demo_14_15_end_to_end() -> None:
    """Blocks 14+15: Grid-mode marginalize + End-to-End Example (1-D mode)."""
    from scipy import stats

    from civic_digital_twins.dt_model import (
        DistributionEnsemble, DistributionIndex, Evaluation, Index, Model, Scenario, define, inputs, outputs,
    )

    @define("Demo")
    class DemoModel(Model):

        @inputs
        class Inputs:
            x: DistributionIndex
            y: DistributionIndex

        @outputs
        class Outputs:
            z: Index

        def compute(self, inputs: Inputs) -> Outputs:
            z = Index("z", inputs.x + inputs.y)
            return DemoModel.Outputs(z=z)

    # Define the model
    x = DistributionIndex("x", stats.uniform, {"loc": 0.0, "scale": 10.0})
    y = DistributionIndex("y", stats.uniform, {"loc": 0.0, "scale": 10.0})
    model = DemoModel(inputs=DemoModel.Inputs(x=x, y=y))
    scenario = Scenario(model)

    # Build an ensemble of 200 scenarios
    ensemble = DistributionEnsemble(scenario, size=200)

    # Evaluate
    result = Evaluation(scenario).evaluate(ensemble=ensemble)

    # Weighted mean of z across all scenarios
    print(result.expected(model.outputs.z).values)  # ≈ 10.0

    # shape (N₀, N₁, …, S) → (N₀, N₁, …)
    idx = model.outputs.z
    marginalised = result.expected(idx).values
    assert 7.0 < marginalised < 13.0, f"Expected ~10, got {marginalised}"


# ---------------------------------------------------------------------------
# Block 17: dd-cdt-model.md — Constraint dataclass
# ---------------------------------------------------------------------------


def _demo_17_constraint() -> None:
    """Block 17: Constraint dataclass definition."""
    from dataclasses import dataclass

    from civic_digital_twins.dt_model import Index

    @dataclass(eq=False)
    class Constraint:
        name: str
        usage: Index  # formula-mode index for usage
        capacity: Index  # constant or distribution-backed capacity

    usage = Index("usage_demo", 1.0)
    cap = ConstIndex("cap_demo", 100.0)
    c = Constraint("demo", usage, cap)
    assert c.name == "demo"


# ---------------------------------------------------------------------------
# Blocks 18 + 19: dd-cdt-model.md — CrossProductEnsemble + Grid Evaluation
# ---------------------------------------------------------------------------


def _demo_18_19_overtourism() -> None:
    """Blocks 18+19: CrossProductEnsemble + Grid Evaluation."""
    import numpy as np
    from overtourism_molveno.molveno_model import Constraint
    from scipy import stats

    from civic_digital_twins.dt_model import (
        CategoricalIndex,
        ConditionalDistributionIndex,
        ConstIndex,
        CrossProductEnsemble,
        DistributionIndex,
        Evaluation,
        GenericIndex,
        Index,
        Model,
        Scenario,
        inputs,
        outputs,
    )

    CV_weather = CategoricalIndex(
        "weather",
        {"good": 0.5, "unsettled": 0.3, "bad": 0.2},
    )

    def tourist_dist(w):
        del w
        return stats.uniform(loc=4000.0, scale=2000.0)

    def excursionist_dist(w):
        del w
        return stats.uniform(loc=2500.0, scale=1000.0)

    PV_tourists = ConditionalDistributionIndex("tourists", [CV_weather], tourist_dist)
    PV_excursionists = ConditionalDistributionIndex("excursionists", [CV_weather], excursionist_dist)

    usage_idx = Index("usage", PV_tourists + PV_excursionists)
    capacity_idx = ConstIndex("capacity_idx", 100_000.0)
    c_beach = Constraint("beach", usage_idx, capacity_idx)

    class _MinimalModel(Model, legacy=True):
        @inputs
        class Inputs:
            cvs: list[CategoricalIndex]
            pvs: list[ConditionalDistributionIndex]
            capacities: list[GenericIndex]

        @outputs
        class Outputs:
            usage_indexes: list[GenericIndex]

        def __init__(self, cvs, pvs, capacities, constraints):
            super().__init__(
                "demo",
                inputs=self.Inputs(cvs=cvs, pvs=pvs, capacities=capacities),
                outputs=self.Outputs(usage_indexes=[c.usage for c in constraints]),
            )
            self.cvs = cvs
            self.pvs = pvs
            self.constraints = constraints

    model = _MinimalModel(
        cvs=[CV_weather],
        pvs=[PV_tourists, PV_excursionists],
        capacities=[capacity_idx],
        constraints=[c_beach],
    )

    # Block 18 — CrossProductEnsemble
    scenario = Scenario(
        model,
        overrides={CV_weather: ["good", "unsettled", "bad"]},
        parameter_axes=[PV_tourists, PV_excursionists],
    )
    ensemble = CrossProductEnsemble(scenario)

    # Block 19 — Grid Evaluation with CrossProductEnsemble
    tt = np.linspace(0, 50_000, 101)  # tourist presence axis
    ee = np.linspace(0, 50_000, 101)  # excursionist presence axis

    result = Evaluation(scenario).evaluate(
        ensemble=ensemble,
        parameters={PV_tourists: tt, PV_excursionists: ee},
    )

    # Compute sustainability field per constraint
    field = np.ones((tt.size, ee.size))
    for c in model.constraints:
        usage = np.broadcast_to(result[c.usage], result.full_shape)
        if isinstance(c.capacity, DistributionIndex):
            mask = 1.0 - c.capacity.frozen_distribution.cdf(usage)
        else:
            cap = np.broadcast_to(result[c.capacity], result.full_shape)
            mask = (usage <= cap).astype(float)
        field *= np.tensordot(mask, result.weights, axes=([-1], [0]))

    assert field.shape == (tt.size, ee.size)


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Axes: Moving a value between axes
# ---------------------------------------------------------------------------


def _demo_replace_axis() -> None:
    """Block: replace_axis round trip through a library axis."""
    import numpy as np

    from civic_digital_twins.dt_model import Evaluation, Index, Scenario, define, inputs, outputs
    from civic_digital_twins.dt_model.axes import DomainAxis, TimeType

    local_time = DomainAxis("local_time", type=TimeType(length=4))
    lib_time = DomainAxis("time", type=TimeType())

    @define("Running")
    class Running(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            running_load: Index

        def compute(self, inputs: Inputs) -> Outputs:
            load = ConstIndex("load", np.array([1.0, 2.0, 3.0, 4.0]), axes=(local_time,))
            running = load.replace_axis(local_time, lib_time).cumulative(axis=lib_time)
            running_load = Index("running load", running.replace_axis(lib_time, local_time), axes=(local_time,))
            return Running.Outputs(running_load=running_load)

    model = Running(inputs=Running.Inputs())
    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_array_equal(result.expected(model.outputs.running_load).values, [1.0, 3.0, 6.0, 10.0])


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Axes: Looking up a table at each entity's category
# ---------------------------------------------------------------------------


def _demo_custom_axis_type() -> None:
    """Block: a library's own set type, unified with generic declarations."""
    import dataclasses

    from civic_digital_twins.dt_model.axes import DomainAxis, SetType, refine_axis

    @dataclasses.dataclass(frozen=True)
    class NodeSet(SetType):
        network: str | None = None

    node = DomainAxis("node", type=NodeSet(labels=("a", "b", "c"), network="roads"))

    # A model declaring a generic set axis accepts it, keeping the NodeSet
    assert refine_axis(DomainAxis("node", type=SetType()), node) is node

    # A NodeSet without network or labels unifies with it
    assert refine_axis(DomainAxis("node", type=NodeSet()), node) is node


def _demo_take() -> None:
    """Block: take reads a table over a category axis at each tree's species."""
    import numpy as np

    from civic_digital_twins.dt_model import Evaluation, Index, Scenario, define, inputs, outputs
    from civic_digital_twins.dt_model.axes import DomainAxis, SetType

    SPECIES = DomainAxis("species", type=SetType(labels=("oak", "pine", "lime")))
    TREE = DomainAxis("tree", type=SetType(length=4))

    @define("Trees")
    class Trees(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            maturity: Index

        def compute(self, inputs: Inputs) -> Outputs:
            maturity_years = ConstIndex("maturity years", np.array([40.0, 25.0, 30.0]), axes=(SPECIES,))
            species = ConstIndex("species", np.array(["pine", "oak", "pine", "lime"]), axes=(TREE,))
            maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(TREE,))
            return Trees.Outputs(maturity=maturity)

    model = Trees(inputs=Trees.Inputs())
    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_array_equal(result.expected(model.outputs.maturity).values, [25.0, 40.0, 25.0, 30.0])


def _demo_group_sum() -> None:
    """Block: group_sum adds up each edge's flow into the node it ends at."""
    import numpy as np

    from civic_digital_twins.dt_model import Evaluation, Index, Scenario, define, inputs, outputs
    from civic_digital_twins.dt_model.axes import DomainAxis, SetType

    NODE = DomainAxis("node", type=SetType(labels=("a", "b", "c", "d")))
    EDGE = DomainAxis("edge", type=SetType(length=3))
    MODE = DomainAxis("mode", type=SetType(labels=("car", "bike")))

    @define("Network")
    class Network(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            inflow: Index

        def compute(self, inputs: Inputs) -> Outputs:
            flow = ConstIndex("flow", np.array([[10.0, 1.0], [20.0, 2.0], [5.0, 3.0]]), axes=(EDGE, MODE))
            target = ConstIndex("target", np.array(["b", "c", "b"]), axes=(EDGE,))
            inflow = Index("inflow", flow.group_sum(target, axis=NODE), axes=(NODE, MODE))
            return Network.Outputs(inflow=inflow)

    model = Network(inputs=Network.Inputs())
    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_array_equal(
        result.expected(model.outputs.inflow, axes=("node", "mode")).values,
        [[0.0, 0.0], [15.0, 4.0], [20.0, 2.0], [0.0, 0.0]],
    )


def _demo_positions() -> None:
    """Block: positions turns label codes into positions on an axis the data labels."""
    import numpy as np

    from civic_digital_twins.dt_model import Evaluation, Index, Scenario, define, graph, inputs, outputs
    from civic_digital_twins.dt_model.axes import DomainAxis, SetType

    NODE = DomainAxis("node", type=SetType())
    DATA_NODE = DomainAxis("node", type=SetType(labels=("a", "b", "c", "d")))
    EDGE = DomainAxis("edge", type=SetType(length=3))

    @define("Positions")
    class Positions(Model):
        @inputs
        class Inputs:
            pass

        @outputs
        class Outputs:
            capacity: Index
            target_position: Index

        def compute(self, inputs: Inputs) -> Outputs:
            capacity = ConstIndex("capacity", np.array([5.0, 8.0, 2.0, 4.0]), axes=(DATA_NODE,))
            target = ConstIndex("target", np.array(["b", "c", "b"]), axes=(EDGE,))
            target_position = Index("target position", graph.positions(NODE).take(target, axis=NODE), axes=(EDGE,))
            return Positions.Outputs(capacity=capacity, target_position=target_position)

    model = Positions(inputs=Positions.Inputs())
    result = Evaluation(Scenario(model)).evaluate()
    np.testing.assert_array_equal(result.expected(model.outputs.target_position).values, [1, 2, 1])


# ---------------------------------------------------------------------------
# Block: dd-cdt-model.md — Evaluation: Reading results
# ---------------------------------------------------------------------------


def _demo_reading_results() -> None:
    """Block: expected() and samples() as LabeledArray, with axes=, sel/isel/transpose."""
    import numpy as np
    from scipy import stats

    from civic_digital_twins.dt_model import (
        DistributionEnsemble,
        DistributionIndex,
        Evaluation,
        Index,
        Scenario,
        define,
        inputs,
        outputs,
    )
    from civic_digital_twins.dt_model.axes import TIME_AXIS, DomainAxis, SetType

    zone = DomainAxis("zone", type=SetType(labels=("centre", "north", "south")))

    @define("Load")
    class LoadModel(Model):
        @inputs
        class Inputs:
            scale: DistributionIndex

        @outputs
        class Outputs:
            load: Index

        def compute(self, inputs: Inputs) -> Outputs:
            profile = ConstIndex("profile", np.arange(12.0).reshape(3, 4), axes=(zone, TIME_AXIS))
            return LoadModel.Outputs(load=Index("load", profile * inputs.scale, axes=(zone, TIME_AXIS)))

    scale = DistributionIndex("scale", stats.norm, {"loc": 1.0, "scale": 0.1})
    model = LoadModel(inputs=LoadModel.Inputs(scale=scale))
    scenario = Scenario(model)
    result = Evaluation(scenario).evaluate(ensemble=DistributionEnsemble(scenario, size=5))

    load = result.expected(model.outputs.load, axes=("zone", "time"))
    print(load.sizes)  # (3, 4)
    print(load.sel(zone="north").values)  # the north zone, over time
    print(load.isel(time=0).values)  # every zone, at the first hour
    print(load.transpose("time", "zone").sizes)  # (4, 3)

    samples = result.samples(model.outputs.load)
    print([ax.name for ax in samples.axes])  # ['_ensemble', 'time', 'zone']

    assert load.sizes == (3, 4)
    assert load.transpose("time", "zone").sizes == (4, 3)
    assert [ax.name for ax in samples.axes] == ["_ensemble", "time", "zone"]


# ---------------------------------------------------------------------------
# Run all demos
# ---------------------------------------------------------------------------

_demo_00_index_modes()
_demo_01_categorical_index()
_demo_02_categorical_index_weight_free()
_demo_03_conditional_categorical_index()
_demo_04_conditional_distribution_index()
_demo_02_timeseries_index()
_demo_shape_classes()
_demo_inline_shapes()
_demo_replace_axis()
_demo_take()
_demo_group_sum()
_demo_positions()
_demo_custom_axis_type()
_demo_05_recommended_api()
_demo_config_routing()
_demo_06_scenario_overrides()
_demo_08_contract_warnings()
_demo_contract_violations_bad_good_model()
_demo_12_distribution_ensemble()
_demo_categorical_conditioning()
_demo_reading_by_outcome()
_demo_categorical_sampling_warning()
_demo_14_15_end_to_end()
_demo_reading_results()
_demo_17_constraint()
_demo_18_19_overtourism()

if __name__ == "__main__":
    print("doc_model.py: all snippets OK")
