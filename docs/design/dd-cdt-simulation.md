<!-- SPDX-License-Identifier: Apache-2.0 -->

# Scenario Evaluation

|              | Document data                                  |
|--------------| ---------------------------------------------- |
| Author       | [@pistore](https://github.com/pistore)         |
| Last-Updated | 2026-12-08                                     |
| Status       | Draft                                          |
| Approved-By  | N/A                                            |

This guide covers the simulation layer of the civic-digital-twins framework: how to wrap a `Model`
in a `Scenario`, run Monte Carlo evaluations, grow results incrementally with `EvaluationHandle`
or the higher-level `IncrementalRun`, structure execution with `EvaluationPlan`, and build
application-level evaluators with `ModelEvaluator` and `ModelOutput`.

See [dd-cdt-model.md](dd-cdt-model.md) for the `Model`, `ModelVariant`, and index reference.
See [dd-cdt-modularity.md](dd-cdt-modularity.md) for the `@define` / `compute()` pattern.

---

## TL;DR

A `Scenario` wraps a model with optional value overrides and declares which abstract indexes are
PARAMETER axes (deterministic sweep) rather than ENSEMBLE axes (Monte Carlo).  `Evaluation` runs
the model; `EvaluationHandle` lets you grow the ensemble incrementally.

```python
@define("Concentration")
class ConcentrationModel(Model):

    @inputs
    class Inputs:
        variability:  DistributionIndex   # uncertain multiplier (sampled per scenario)
        base_level:   Index               # concrete baseline, overridable via Scenario
        traffic_load: Index               # abstract (None) → supplied as PARAMETER axis

    @outputs
    class Outputs:
        concentration: Index

    def compute(self, inputs: Inputs) -> Outputs:
        load          = Index("load", inputs.traffic_load * inputs.variability)
        concentration = Index("concentration", inputs.base_level + load)
        return ConcentrationModel.Outputs(concentration=concentration)


variability  = DistributionIndex("variability", stats.norm, {"loc": 1.0, "scale": 0.2})
base_level   = Index("base_level", 15.0)
traffic_load = Index("traffic_load", None)    # value=None → abstract index

model = ConcentrationModel(inputs=ConcentrationModel.Inputs(
    variability=variability,
    base_level=base_level,
    traffic_load=traffic_load,
))
```

Run a basic Monte Carlo sweep over three traffic levels:

```python
traffic_grid = np.array([50.0, 100.0, 200.0])
scenario = Scenario(model, parameter_axes=[model.inputs.traffic_load])
ens = DistributionEnsemble(scenario, 100)

result = Evaluation(scenario).evaluate(
    ensemble=ens,
    parameters={model.inputs.traffic_load: traffic_grid},
)

mean_conc = result.expected(model.outputs.concentration).values
```

`mean_conc` has shape `(3,)` — one expected concentration per traffic level, marginalising
over the 100 Monte Carlo samples of `variability`.

---

## Scenario

A `Scenario` is the canonical first argument to `Evaluation` and all ensemble classes.  It wraps
a model with two optional modifications:

* **Overrides** — shadow one or more index values for a what-if run.
* **Parameter axes** — declare abstract indexes that will be supplied externally as a deterministic
  sweep rather than sampled by the ensemble.

### Overrides

```python
scenario_hi = Scenario(
    model,
    overrides={model.inputs.base_level: 25.0},
)
```

Override compatibility depends on index kind:

```text
Index type                   │ float  str  ndarray  Distribution  dict[str,float]  list[str]
─────────────────────────────┼──────────────────────────────────────────────────────────────
Index (no axes=)             │  ✓     ✗      ✗         ✗              ✗               ✗
Index(axes=...) / Timeseries │  ✗     ✗      ✓†        ✗              ✗               ✗
ConstIndex / ConstTimeseries │  ✗     ✗      ✗         ✗              ✗               ✗
DistributionIndex            │  ✗     ✗      ✗         ✓              ✗               ✗
ConditionalDistributionIndex │  ✗     ✗      ✗         ✗              ✗               ✗
CategoricalIndex             │  ✗     ✓*     ✗         ✗              ✓**             ✓***
ConditionalCategoricalIndex  │  ✗     ✓*     ✗         ✗              ✓**             ✓***

† an array with one dimension per declared axis, in declaration order
  (1-D for a TimeseriesIndex, 2-D for an index over (zone, time)); along
  each, size 1 or the axis's declared length
* str must be in idx.support
** dict keys must be a non-empty subset of idx.support, positive probs summing to 1.0
*** list must be a non-empty subset of idx.support, without repetitions
```

A `str` or `list` override of a categorical is evidence: the scenario's
distribution is the model's conditioned on it, the probabilities of the
index's ancestors included. A `dict` override replaces the index's
probabilities (for a `ConditionalCategoricalIndex`, under every outcome of
its parents). See "Categorical overrides: conditioning, not intervention" in
[dd-cdt-model.md](dd-cdt-model.md).

`ConstIndex` and `ConstTimeseriesIndex` cannot be overridden.
`ConditionalDistributionIndex` cannot be overridden either — the conditional
mapping lives in the model's factory; use a `ModelVariant` with a different
factory instead.

### Parameter axes

Mark abstract indexes that will be provided as a PARAMETER sweep — they are excluded from
`abstract_indexes()` and therefore not sampled by `DistributionEnsemble`:

```python
scenario_param = Scenario(
    model,
    parameter_axes=[model.inputs.traffic_load],
)
```

Supply the PARAMETER axis values explicitly when calling `evaluate()`:

```python
result = Evaluation(scenario).evaluate(
    ensemble=ens,
    parameters={model.inputs.traffic_load: traffic_grid},
)
```

The result has an additional PARAMETER dimension: `result.expected(idx).values` returns a
`(len(traffic_grid),)` array, one entry per traffic level.

### Combining overrides and parameter axes

```python
scenario_combined = Scenario(
    model,
    overrides={model.inputs.base_level: 20.0},
    parameter_axes=[model.inputs.traffic_load],
)
```

---

## EvaluationHandle: Incremental Evaluation

`EvaluationHandle` is the go-to API when you want to build up a result across multiple
Monte Carlo batches — either to check convergence, to add new parameter values in a
later session, or to avoid allocating a large ensemble up front.

Obtain a handle via the `EvaluationHandle.evaluate()` factory, which builds the plan and
runs the initial ensemble in one call:

```python
scenario = Scenario(model, parameter_axes=[model.inputs.traffic_load])
ev = Evaluation(scenario)

handle = EvaluationHandle.evaluate(
    ev, 100,
    parameters={model.inputs.traffic_load: traffic_grid},
)
```

`handle.result` is the current accumulated `EvaluationResult`.

### Growing the ensemble

Draw additional Monte Carlo samples and merge them with the accumulated result:

```python
handle.extend(50)
```

### Extending the parameter grid

Re-run the **same** frozen sample draws at new PARAMETER values and append the slices:

```python
handle.extend(
    extra_parameters={model.inputs.traffic_load: np.array([300.0, 400.0])},
)
```

After this call `handle.result.expected(model.outputs.concentration).values` has shape `(5,)`.

### Combined extension

Grow both the ensemble and the parameter grid in a single call:

```python
handle.extend(
    20,
    extra_parameters={model.inputs.traffic_load: np.array([500.0])},
)
```

---

## AsyncEvaluationHandle

`AsyncEvaluationHandle` runs the engine evaluation in a background thread.  Construction and the
API otherwise mirror `EvaluationHandle.evaluate()`:

```python
async_handle = AsyncEvaluationHandle.evaluate(
    ev, 100,
    parameters={model.inputs.traffic_load: traffic_grid},
)

poll_state = async_handle.poll()    # (True, result) if done; (False, None) still running
result = async_handle.get()         # blocks until complete
```

`.poll()` returns `(True, result)` if the evaluation has finished, or `(False, None)` if it is
still running.  `.get()` always blocks until the result is available.

---

## EvaluationPlan

An `EvaluationPlan` captures the compiled computation structure that `EvaluationHandle` reuses
across all `.extend()` calls.  Build one explicitly when you need to inspect it or pass it to
`execute_plan()` directly:

```python
plan = ev.build_plan(strategy="monolithic")
scoped = plan.scoped_abstract_indexes(scenario)
```

`build_plan()` accepts two strategies:

* `"monolithic"` (default) — a single region containing all nodes.
* `"regional"` — splits at `ModelVariant` selector boundaries; enables per-scope sampling in
  `DistributionEnsemble`, aligning the Monte Carlo budget with branch probabilities.

`scoped_abstract_indexes(scenario)` returns a dict mapping each region's guard chain to the
abstract indexes scoped to that region.  For a monolithic plan with no `ModelVariant`, the
result has one entry: `{(): {variability_index}}`.

---

## FrozenEnsemble and BatchDrawable

> **Advanced.** This section covers low-level ensemble mechanics.  Skip it unless you need
> fine-grained control over sample draws or are building custom evaluation pipelines.

`BatchDrawable` is the protocol implemented by live ensemble recipes (`DistributionEnsemble`,
`CrossProductEnsemble`, `PartitionedEnsemble`).  Its single method `draw_batch(size, rng)` returns
a `FrozenEnsemble` — an immutable snapshot of pre-drawn samples that can be replayed without
advancing the RNG.

```python
recipe: BatchDrawable = DistributionEnsemble(scenario, 100)

frozen_a: FrozenEnsemble = recipe.draw_batch(100, rng)
frozen_b: FrozenEnsemble = recipe.draw_batch(50, rng)

merged = frozen_a.concat(frozen_b)
```

`FrozenEnsemble` satisfies the `AxisEnsemble` protocol and can be passed directly to
`execute_plan()`.  It cannot draw new samples — calling `draw_batch()` on it raises `TypeError`:

```python
try:
    frozen_a.draw_batch(10, rng)
    assert False, "should have raised TypeError"
except TypeError:
    pass
```

`EvaluationHandle` stores the frozen snapshot internally so that PARAMETER extension (`.extend(extra_parameters=…)`) can replay the same scenarios without consuming more RNG state — the common-random-numbers guarantee.

---

## ModelOutput and ModelEvaluator

`ModelOutput` and `ModelEvaluator` are abstract base classes that define a stable interface for
scenario evaluation at the application layer.  A domain package subclasses both and wires together
model construction, ensemble setup, post-processing, and persistence.

### ModelOutput

Subclass `ModelOutput` as a `@dataclass` and call `super().__init__()` from `__post_init__`:

```python
@dataclasses.dataclass
class ConcentrationOutput(ModelOutput):
    """Domain output: expected concentration (scalar or 1-D array)."""

    mean_conc: np.ndarray

    def __post_init__(self) -> None:
        super().__init__()
```

The base class provides two serialisation methods:

* `to_dict()` — summary layer (always) + resume payload (when `is_resumable`).
* `to_snapshot()` — summary layer only; suitable for API responses.
* `from_dict(data)` — reconstructs an instance; restores `is_resumable` when the payload is present.

### ModelEvaluator

Subclass `ModelEvaluator[ModelT, OutputT]` and implement `post_process()` and `input_schema()`.
The base class template for `evaluate()` calls `make_ensemble()`, runs `Evaluation`, and delegates
to `post_process()`.  The returned output is **not resumable** — `is_resumable` is always `False`
from `evaluate()`.  Use `start()` (below) for resumable incremental runs:

```python
class ConcentrationEvaluator(ModelEvaluator[ConcentrationModel, ConcentrationOutput]):

    def post_process(
        self,
        scenario: Scenario,
        result: EvaluationResult,
    ) -> ConcentrationOutput:
        return ConcentrationOutput(
            mean_conc=result.expected(self._model.outputs.concentration).values,
        )

    def input_schema(self) -> dict[str, ParameterMeta]:
        return {
            "base_level": ParameterMeta(name="base_level", kind="scalar", default=15.0),
            "traffic_load": ParameterMeta(name="traffic_load", kind="scalar", default=100.0),
        }
```

Override `evaluate()` when the model requires a parameter grid or a non-default ensemble type.
Override `make_ensemble()` for a different ensemble type without changing the rest of the template.

### ParameterMeta and build_scenario

`input_schema()` returns a `dict[str, ParameterMeta]` — structural metadata for each tunable
index: `kind` (`"scalar"`, `"categorical"`, or `"distribution"`), and, depending on `kind`,
`support`, `default`/`default_category`, or `distribution_family`/`distribution_fixed_params`.
`ParameterMeta` is deliberately minimal — everything needed to validate or reconstruct a
submitted override, nothing that only affects how a widget renders it.  Presentation-only fields
(label, description, unit, UI ranges, …) belong on a subclass built via plain dataclass
inheritance, not on the base class.

`build_scenario()` is the other side of that round trip: given the `index_map`/`spec_map`
derived from `input_schema()` and a string-keyed `param_overrides` mapping submitted by a client
(a scenario-creation UI, an API request body, …), it resolves each override into the value shape
`Scenario` expects:

```python
scenario = build_scenario(
    model,
    param_overrides={"base_level": 20.0, "traffic_load": 150.0},
    index_map={idx.name: idx for idx in model.indexes},
    spec_map=evaluator.input_schema(),
)
```

Dispatch is on `spec_map[name].kind`:

* `"scalar"` — the value is coerced to `float` and used directly.
* `"categorical"` — the value is coerced to `str` and used directly; `Scenario` validates it
  against the index's `support`.
* `"distribution"` — the value is a `(lo, hi)` pair rather than a `Distribution` object.
  `build_scenario` reconstructs a frozen `scipy.stats` distribution from it via
  `ParameterMeta.distribution_family`/`.distribution_fixed_params`, using the convention
  `loc=lo, scale=hi-lo`.  That `(lo, hi)` → `loc`/`scale` convention belongs to the caller
  producing endpoint pairs (e.g. a range-slider UI), not to `DistributionIndex` itself —
  `distribution_fixed_params` carries any other shape parameters the family needs (e.g.
  `truncnorm`'s `a`/`b` truncation bounds, expressed *before* the `loc`/`scale` shift).

Keys absent from `param_overrides`, or present but missing from `index_map`/`spec_map`, are left
unoverridden — model defaults apply.

### Evaluation lifecycle

`EvaluationConfig` also accepts an optional `ensemble_seed` — converted into a
`np.random.Generator` by the default `make_ensemble()` for reproducible sampling — and
`n_samples_per_combo`, read by evaluators that build their own `CrossProductEnsemble` instead
of relying on the default template; neither is consumed by `make_ensemble()` itself.

**One-shot evaluation** (no resume payload):

```python
evaluator = ConcentrationEvaluator(model)
config = EvaluationConfig(ensemble_size=200)

output = evaluator.evaluate(scenario_fixed, config)
assert not output.is_resumable
```

**Incremental evaluation** with `start()` / `resume()`:

```python
# Initial run — draws config.ensemble_size samples
run = evaluator.start(scenario_fixed, config)

# Optionally grow the ensemble before snapshotting
run.extend(100)          # draw 100 more samples (explicit)
run.extend()             # draw config.ensemble_size more (default)

# Non-resumable snapshot — for display / analysis only
output = run.snapshot()
assert not output.is_resumable

# Resumable snapshot — embeds the full result for later resume
output = run.snapshot(resumable=True)
assert output.is_resumable

# Save and reload via to_dict / from_dict
data = output.to_dict()
output2 = ConcentrationOutput.from_dict(data)

# Resume from saved output — picks up where the previous run left off
run2 = evaluator.resume(scenario_fixed, output2, config)
run2.extend()            # draw more samples; config.ensemble_size is the default
output3 = run2.snapshot(resumable=True)
```

`evaluator.start()` returns an `IncrementalRun` seeded with the first batch.
`evaluator.resume()` returns an `IncrementalRun` seeded with the saved result.
`run.snapshot(resumable=True)` attaches the full resume payload so the run can be
continued in a later session.

---

## ModelRunHandle: Async Application Evaluation

`evaluator.run_async()` submits the evaluation to a background thread and immediately returns a
`ModelRunHandle`.  Like `evaluate()`, it is a **one-shot** path — the returned output is not
resumable (`is_resumable` is `False`).

```python
run_handle: ModelRunHandle[ConcentrationOutput] = evaluator.run_async(scenario_fixed, config)
poll_state = run_handle.poll()      # (True, output) if done; (False, None) still running
output = run_handle.get()           # blocks until complete
assert not output.is_resumable
```

---

## IncompatibleResultError

`evaluator.resume()` raises `IncompatibleResultError` when the saved output has no resume payload
(e.g. it was produced by an incompatible library version or saved with `to_snapshot()` only):

```python
try:
    evaluator.resume(scenario_fixed, output_stripped, config)
    assert False, "should have raised IncompatibleResultError"
except IncompatibleResultError:
    pass
```

The summary layer (KPIs, timeseries, parameter grids) is still fully readable via the output
fields; only ensemble extension is blocked.

---

## API Reference

### `Scenario`

```python
class Scenario:
    def __init__(
        self,
        model: Model | ModelVariant,
        overrides: dict[GenericIndex, DomainValue] | None = None,
        parameter_axes: Iterable[GenericIndex] | None = None,
    ) -> None: ...

    def abstract_indexes(self) -> list[GenericIndex]: ...
    def base_substitutions(self) -> dict[graph.Node, np.ndarray]: ...
    def effective_distribution(self, idx: GenericIndex) -> Distribution | None: ...
    def effective_outcomes(
        self, idx: CategoricalIndex | ConditionalCategoricalIndex
    ) -> dict[str, float] | None: ...
```

### `EvaluationResult`

Returned by `Evaluation.evaluate()` / `Evaluation.execute_plan()`, and exposed as
`EvaluationHandle.result` / `IncrementalRun.result`.  See
[`EvaluationResult`](dd-cdt-model.md#evaluationresult) in dd-cdt-model.md for the full
reference (`result[idx]`, `expected()`, `samples()`, `weights`, `factorized_weights`,
`parameter_values`, `full_shape`, `layout`).  `layout` exposes the `AxisLayout` that
enforces the canonical `(*PARAMETER, *ENSEMBLE, *DOMAIN)` dimension ordering used
throughout this document — see the
[AxisLayout glossary entry](dd-cdt-model.md#glossary) there.

### `EvaluationHandle`

```python
class EvaluationHandle:
    @classmethod
    def evaluate(
        cls,
        evaluation: Evaluation,
        initial_ensemble_size: int,
        nodes_of_interest: list[GenericIndex] | None = None,
        *,
        ensemble_recipe: BatchDrawable | None = None,
        parameters: dict[GenericIndex, Any] | None = None,
        parameter_axes: dict[str, np.ndarray] | None = None,
        strategy: str = "monolithic",
        rng: np.random.Generator | None = None,
        functions: dict[str, executor.Functor] | None = None,
        backend: type[executor.NumpyBackend] = executor.NumpyBackend,
    ) -> EvaluationHandle: ...

    @property
    def result(self) -> EvaluationResult: ...

    def extend(
        self,
        ensemble_size: int = 0,
        *,
        extra_ensemble: dict[str, int] | None = None,
        extra_parameters: dict[GenericIndex, np.ndarray] | None = None,
    ) -> EvaluationResult: ...
```

### `FrozenEnsemble`

```python
class FrozenEnsemble:
    def draw_batch(self, size: int, rng: np.random.Generator, *, axis: str | None = None) -> FrozenEnsemble: ...
    def concat(self, other: FrozenEnsemble) -> FrozenEnsemble: ...
    def concat_along(self, axis_name: str, other: FrozenEnsemble) -> FrozenEnsemble: ...
    def with_replaced_axis(self, axis_name: str, other: FrozenEnsemble) -> FrozenEnsemble: ...
```

### `ModelOutput`

```python
class ModelOutput(ABC):
    def to_dict(self) -> dict[str, Any]: ...
    def to_snapshot(self) -> dict[str, Any]: ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self: ...

    @property
    def is_resumable(self) -> bool: ...
```

### `IncrementalRun`

```python
class IncrementalRun(Generic[OutputT]):
    @property
    def result(self) -> EvaluationResult: ...

    def extend(self, n: int | None = None) -> None: ...
    # n=None → uses config.ensemble_size passed to start() / resume()

    def snapshot(self, *, resumable: bool = False) -> OutputT: ...
    # resumable=False → is_resumable is False on the returned output
    # resumable=True  → attaches full resume payload; is_resumable is True
```

### `ModelEvaluator`

```python
class ModelEvaluator(ABC, Generic[ModelT, OutputT]):
    @abstractmethod
    def input_schema(self) -> dict[str, ParameterMeta]: ...

    def post_process(self, scenario: Scenario, result: EvaluationResult) -> OutputT: ...
    def make_ensemble(self, scenario: Scenario, config: EvaluationConfig) -> Any: ...

    # One-shot (not resumable):
    def evaluate(self, scenario: Scenario, config: EvaluationConfig) -> OutputT: ...
    def run_async(self, scenario: Scenario, config: EvaluationConfig) -> ModelRunHandle[OutputT]: ...

    # Incremental (resumable via snapshot(resumable=True)):
    def start(
        self, scenario: Scenario, config: EvaluationConfig, *, rng: np.random.Generator | None = None
    ) -> IncrementalRun[OutputT]: ...
    def resume(
        self, scenario: Scenario, output: OutputT, config: EvaluationConfig, *, rng: np.random.Generator | None = None
    ) -> IncrementalRun[OutputT]: ...

    # Advanced: encode result into output as resume payload
    def attach_resume(self, output: ModelOutput, result: EvaluationResult) -> None: ...
```

### `ParameterMeta`

```python
# === dataclass — structural metadata for one model parameter ===
@dataclasses.dataclass
class ParameterMeta:
    name: str
    kind: str  # "scalar" | "categorical" | "distribution"
    distribution_family: str | None = None
    distribution_fixed_params: dict[str, Any] | None = None
    support: list[str] = dataclasses.field(default_factory=list)
    default: float | None = None
    default_category: str | None = None
```

### `build_scenario`

```python
# === function — resolves string-keyed overrides into a Scenario ===
def build_scenario(
    model: Model | ModelVariant,
    param_overrides: Mapping[str, Any],
    index_map: Mapping[str, GenericIndex],
    spec_map: Mapping[str, ParameterMeta],
    parameter_axes: list[GenericIndex] | None = None,
) -> Scenario: ...
```

### `EvaluationConfig`

```python
# === dataclass — controls Monte Carlo budget and RNG seeding for ModelEvaluator ===
@dataclasses.dataclass
class EvaluationConfig:
    ensemble_size: int
    ensemble_seed: int | None = None
    n_samples_per_combo: int = 1
```
