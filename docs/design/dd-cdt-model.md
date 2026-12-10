<!-- SPDX-License-Identifier: Apache-2.0 -->

# Model / Simulation Layer

|              | Document data                                  |
|--------------| ---------------------------------------------- |
| Author       | [@pistore](https://github.com/pistore)         |
| Last-Updated | 2026-12-08                                     |
| Status       | Draft                                          |
| Approved-By  | N/A                                            |

The [dt_model](../../civic_digital_twins/dt_model) package provides
a model/simulation layer built on top of the
[engine](dd-cdt-engine.md).  Where the engine deals with raw DAG nodes
and NumPy arrays, this layer offers named, typed index variables, a
uniform model abstraction, a what-if `Scenario` wrapper, and a generic
evaluation pipeline that wires batched ensembles to the engine.

(See the [Appendix](#appendix) for a glossary.)

## TL;DR

**Index.** An *index* is a named wrapper around a computation graph node.
It can be a constant, a probability distribution (sampled at evaluation
time), a fixed formula referencing other indexes, or an unbound
placeholder.  Indexes can be used directly in formulas with Python
arithmetic operators (`+`, `*`, `/`, …) without unwrapping the underlying
node.

**Model.** A *model* is a named collection of indexes.  A model is
*abstract* when it contains at least one distribution-backed or
placeholder index whose value must be supplied externally before the
model can be evaluated.  It is *instantiated* when all indexes are
fully concrete.

**Scenario.** A *scenario* wraps a model (or model variant) with optional
*value overrides* that shadow the model's own index values — a concrete
scalar, array, distribution, or restricted categorical support, depending
on the index kind.  It is the canonical first argument to every ensemble
class and to `Evaluation`: `model → Scenario(model, overrides={…}) → ensemble + Evaluation(scenario)`.  Ensembles 
sample `scenario.abstract_indexes()`, not the model's own, so an override can turn
an abstract index concrete (removing it from sampling) or replace its
distribution/support.

**Conditional indexes.** `ConditionalCategoricalIndex` and
`ConditionalDistributionIndex` are indexes whose distribution or probability
table depends on the resolved values of *parent* indexes.  They are used
for context-dependent quantities such as visitor counts that vary by season
and weather.

**AxisEnsemble.** The bridge from abstract to instantiated is an
*ensemble*: a batched object that assigns concrete arrays to every abstract
index.  `DistributionEnsemble`, `PartitionedEnsemble`, and
`CrossProductEnsemble` implement the `AxisEnsemble` protocol, which exposes
named ENSEMBLE axes with factorized weight vectors.  `CrossProductEnsemble`
is purpose-built for models with categorical context variables: it enumerates
all category combinations and pre-samples stochastic capacities.

**Evaluation.** `Evaluation(scenario).evaluate(ensemble=…, parameters=…)`
consumes an ensemble, builds the engine substitution dictionary from the
batched assignments, runs `executor.evaluate_nodes`, and returns an
`EvaluationResult`.  The result provides typed access to node arrays and
weighted marginalisation over ENSEMBLE and PARAMETER axes.

**Grid mode.** `evaluate(ensemble=…, parameters={idx: array, …})` extends
ensemble evaluation to multi-dimensional parameter grids.  PARAMETER
indexes are swept over a dense grid; abstract indexes are handled by the
ensemble.  Result arrays have canonical shape `(*PARAMETER, *ENSEMBLE)`
where each PARAMETER size is `Nᵢ` and the ENSEMBLE size is `S`.

## Index Types

The module [`model/index.py`](../../civic_digital_twins/dt_model/model/index.py)
defines all index types.  The class hierarchy is:

```
GenericIndex  (ABC)
├── Index
│   ├── ConstIndex
│   ├── DistributionIndex
│   ├── ConditionalDistributionIndex
│   ├── CategoricalIndex
│   └── ConditionalCategoricalIndex
└── TimeseriesIndex
    └── ConstTimeseriesIndex
```

### GenericIndex

`GenericIndex` is the abstract base class.  It exposes:

- **`.node`** — the underlying `graph.Node`; all arithmetic, comparison,
  and logical (`&`, `|`, `^`, `~`) operators on a `GenericIndex` delegate
  here, returning a new `graph.Node`.
- **Axis reduction methods** — convenience wrappers for axis reduction operators:
  `.sum(axis=...)`, `.mean(axis=...)`, `.min(axis=...)`, `.max(axis=...)`,
  `.std(axis=...)`, `.var(axis=...)`, `.median(axis=...)`, `.prod(axis=...)`,
  `.any(axis=...)`, `.all(axis=...)`, `.count_nonzero(axis=...)`,
  and `.quantile(q, axis=...)`. `axis` defaults to the index's unique DOMAIN
  axis; an index carrying several requires it explicitly. Once resolved,
  these delegate to the same-named method on the underlying `graph.Node`
  (§ [Axis Reduction Operators](dd-cdt-engine.md#axis-reduction-operators)),
  where `axis` is always required — the DOMAIN-axis defaulting is a
  model-layer convenience the engine layer deliberately does not know about.
- **Domain-typed per-axis operators**, gated by the axis's `DomainType`
  (§ [TimeseriesIndex](#timeseriesindex) below covers `TIME_AXIS`'s
  `TimeType`; § [Axes](#axes) describes the types):
  - An ordered DOMAIN axis — untyped, or typed `SequenceType`, `TimeType` or
    `SpaceType` — supports `.shift(periods=1, *, axis=..., fill_value=0.0)`
    (fill-padded), `.roll(periods=1, *, axis=...)` (circular — two distinct
    methods reading no axis metadata, matching xarray's own `shift`/`roll`
    split), `.diff(periods=1, *, axis=..., fill_value=0.0)`
    (`self - self.shift(...)`), and `.cumulative(*, axis=...)` (running sum).
    On a `SetType` axis, whose members have no order, they raise
    `ValueError`. The check uses the axis the operand carries where the
    operator is applied, merged with the operator's axis argument.
    Every domain type may declare a static `length` (a `SetType` also
    through `labels=`); see [Axes](#axes).
  - A `SpaceType` DOMAIN axis additionally supports `.gradient(*, axis=...)`
    (first derivative, central differences) and `.laplacian(*, axes=...)`
    (sum of second derivatives over one or more `SpaceType` axes — the
    isotropic operator a diffusion process needs). Both read the axis's
    `spacing` *and* `boundary` — a `BoundaryCondition` (`Constant`, aliased
    as `Dirichlet` for the PDE-standard name; `Neumann`, whose `value=0.0`
    default is aliased as `Reflect`; `Nearest`; `Wrap`; or `Linear`; see
    `axes.py`) honored at the two ends of the axis via a shared
    ghost-padding stencil, so a formula combining several `SpaceType` axes
    gets consistent edge behavior from both operators. Calling either on a
    non-`SpaceType` axis raises
    `ValueError`.
- **`.broadcast(*axes)`** — returns a `graph.Node` considered to also carry
  each axis in *axes* not already present, via `graph.broadcast_to`
  (§ [Broadcasting](dd-cdt-engine.md#broadcasting)). Needed because `axes=`
  on `Index` only verifies a formula's inferred axes rather than declaring
  them — there is no other way to make a formula carry an axis it doesn't
  already reference. The value is constant along each added axis, over the
  axis's full length: `ind_x.broadcast(y).sum(axis=y)` is `ind_x` times the
  length of `y`. Delegates to the same-named method on the underlying
  `graph.Node`, exactly like the axis reduction methods above.
- **`.replace_axis(old, new)`** / **`.replace_axes({old: new, ...})`** —
  returns a `graph.Node` with the same value, carried by other DOMAIN axes
  (§ [Moving a value between axes](#moving-a-value-between-axes)).
- **`.take(codes, axis)`** — returns a `graph.Node` reading this index, a
  table over a category axis, at each entity's category
  (§ [Looking up a table at each entity's category](#looking-up-a-table-at-each-entitys-category)).
- **Identity-based `__hash__`** — because `__eq__` is overridden to
  return a graph node (lazy evaluation), `__hash__` must be kept
  identity-based so that `GenericIndex` objects can be used as
  dictionary keys.  *Never use `in` to test membership in a list of
  `GenericIndex` objects* — use `any(idx is item for item in collection)`
  instead.

### Index

`Index(name, value)` is the base concrete index class.  In most cases you will use one of the
dedicated subclasses (`DistributionIndex`, `ConstIndex`, `CategoricalIndex`) rather than
`Index` directly.  `Index` itself is appropriate when passing a pre-frozen distribution or a
`graph.Node` formula as the value:

```python
from scipy import stats

from civic_digital_twins.dt_model import ConstIndex, DistributionIndex, Index

# Distribution-backed (abstract — must be resolved in each scenario)
# Pass any scipy-compatible distribution callable and a params dict:
cap_dist = DistributionIndex("capacity", stats.uniform, {"loc": 400.0, "scale": 200.0})
mu       = DistributionIndex("mu",       stats.norm,    {"loc": 0.5,   "scale": 0.1})

# Constant
cap = ConstIndex("capacity", 500.0)

# Formula referencing other indexes
load = Index("load", mu * cap)

# Explicit placeholder (resolved by the caller)
demand = Index("demand", None)
```

Passing another `Index` (or one of its subclasses, e.g. `ConstIndex`) as
`value` reuses its underlying `graph.Node` as a formula, exactly like
`Index("load", mu * cap)` above — `Index("y", x)` and `Index("y", x.node)`
are equivalent. Passing a differently-shaped `GenericIndex` sibling
instead — e.g. a `TimeseriesIndex`, whose values don't share `Index`'s
scalar shape — raises `TypeError`.

Formulas combine indexes with Python's arithmetic, comparison and logical
operators, and with the element-wise helpers of the public `graph` module
(`from civic_digital_twins.dt_model import graph`), which take indexes,
graph nodes or scalars and mirror their NumPy namesakes: `maximum`,
`minimum`, `exp`, `log`, `sqrt`, `abs`, `sign`, `floor`, `ceil`, `round`,
`logical_and`, `logical_or`, `logical_xor`, `logical_not`. `where` and
`piecewise` select between values, `take` looks up a table (§ [Looking up a
table at each entity's category](#looking-up-a-table-at-each-entitys-category)),
and `function_call` calls a user-defined function. `graph.abs` and
`graph.round` shadow the built-ins if imported by name.

`DistributionIndex(name, distribution, params)` accepts any callable that
returns a `Distribution`-conformant object (e.g. any `scipy.stats`
distribution) plus a `params` dict forwarded verbatim.  The `params`
property supports full replacement (`idx.params = {...}`) and partial
update via the Python dict-merge operator (`idx.params |= {"loc": 200}`).

`DistributionIndex` also accepts `axes=`/`shape=` (keyword-only, given
together — omitting one raises `ValueError`) to declare a domain-shaped
grid of independent draws, every cell resampled fresh per ensemble sample:

```python
from civic_digital_twins.dt_model.axes import DOMAIN, Axis

row, col = Axis("row", DOMAIN), Axis("col", DOMAIN)
grid = DistributionIndex("m", stats.randint, {"low": 1, "high": 4}, axes=(row, col), shape=(2, 2))
```

Unlike `Index`/`ConstIndex`, there is no concrete array to deduce `shape`
from — a `DistributionIndex` never carries a default value — so it must be
given explicitly. `grid.sample(size=N)` then returns shape `(N, *shape)`
instead of the scalar case's `(N,)`.

`ConstIndex` is a convenience wrapper that accepts a scalar constant and
passes it to `Index.__init__`.

### ConditionalDistributionIndex

`ConditionalDistributionIndex(name, parents, factory)` is always abstract
(placeholder mode).  The `factory` is called with the current parent values as
keyword arguments and must return a frozen scipy distribution.  The ensemble
calls the factory per-scenario to obtain the distribution; during grid evaluation
the index is supplied as a PARAMETER axis and is not resolved per-scenario.

```python
from scipy import stats

from civic_digital_twins.dt_model import CategoricalIndex, ConditionalDistributionIndex

cv_weather = CategoricalIndex("weather", {"good": 0.5, "bad": 0.5})

def load_dist(weather):
    if weather == "good":
        return stats.uniform(loc=100.0, scale=200.0)
    return stats.uniform(loc=50.0, scale=100.0)

pv_load = ConditionalDistributionIndex("load", [cv_weather], load_dist)

assert pv_load.is_abstract  # abstract — resolved per-scenario by the ensemble
```

The factory receives string values for `CategoricalIndex` parents and float values
for `DistributionIndex` parents, matching the types stored in `ensemble.assignments()`.

### CategoricalIndex

`CategoricalIndex(name, outcomes)` is a placeholder `Index` whose per-scenario values are strings
drawn from a finite named set.  It extends `Index` with `value=None`, so it is automatically
abstract and must be resolved in every scenario.

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | `str` | Human-readable name. |
| `outcomes` | `dict[str, float] \| Iterable[str]` | A weighted mapping from outcome key to probability (positive, summing to 1.0), or a bare, weight-free set of outcome keys — see below. |

```python
from civic_digital_twins.dt_model import CategoricalIndex

mode = CategoricalIndex("mode", {"bike": 0.3, "train": 0.7})
```

Because the full `GenericIndex` algebra protocol is inherited, `mode == "bike"` produces a
`graph.equal` node usable in formulas and `graph.piecewise` guards.

`outcomes` may also be a bare `Iterable[str]` with no weights, for indexes only ever used
where weights don't matter — guard conditions and deterministic `parameters=` grid sweeps:

```python
mode_param = CategoricalIndex("mode_param", ["bike", "train"])
```

Such a *weight-free* index has `.support` but no `.outcomes`: accessing `.outcomes` or calling
`.sample()` raises `ValueError` rather than silently assuming uniform weights.

For the usage pattern and integration with `ModelVariant`, see
[`dd-cdt-modularity.md`](dd-cdt-modularity.md#runtime-variant-selection).

### ConditionalCategoricalIndex

`ConditionalCategoricalIndex(name, parents, support, factory)` is a `CategoricalIndex`
whose per-outcome probabilities depend on the resolved values of *parent* indexes.
The `support` list declares all possible outcome strings.  The `factory` is called
with parent values as keyword arguments and must return a `dict[str, float]` mapping
each support value to its probability (must sum to 1.0).

```python
from civic_digital_twins.dt_model import CategoricalIndex, ConditionalCategoricalIndex

cv_season = CategoricalIndex("season", {"low": 0.6, "high": 0.4})

def weekend_probs(season):
    return {"yes": 0.4, "no": 0.6} if season == "low" else {"yes": 0.3, "no": 0.7}

cv_weekend = ConditionalCategoricalIndex("weekend", [cv_season], ["yes", "no"], weekend_probs)

assert cv_weekend.is_abstract  # abstract
```

Like `CategoricalIndex`, `cv_weekend == "yes"` returns a `graph.equal` node usable
in `graph.piecewise` guards.

### TimeseriesIndex

`TimeseriesIndex(name, values)` wraps a time-indexed quantity.

| `values` type | Mode | graph node created |
| ------------- | ---- | ------------------ |
| `np.ndarray` | fixed array | `graph.array_placeholder` over `axes=(TIME_AXIS,)`; the array is the default, seeded via `Index.concrete_default` and overridable by Scenario |
| `graph.Node` | formula | the node itself |
| `None` (default) | placeholder | `graph.array_placeholder` over `axes=(TIME_AXIS,)` |

```python
import numpy as np

from civic_digital_twins.dt_model import TimeseriesIndex

# Fixed time series
flow = TimeseriesIndex("flow", np.array([10.0, 20.0, 30.0]))

# Placeholder (externally supplied)
demand_ts = TimeseriesIndex("demand_ts")
```

### Shape classes

`TimeseriesIndex` is not special-cased by the engine or the model layer — it
is the first instance of a general pattern for giving a recurring shape a
name. A subclass of `Index` fixes its axes with the `axes=` class keyword.
This buys two things: no `axes=` at every call site, and (see below) a
checked `Inputs`/`Outputs`/`Expose` field annotation, which Pyright also
understands.

```python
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
```

Each variant lists the kind of index first and the shape class second. The
kind decides the behaviour (a placeholder, a constant baked into the graph,
a sampled distribution); the shape class adds the axes, and makes every
variant a `GridIndex`.

An instance takes the class's axes when `axes=` is not passed. An explicit
`axes=` must list the same axes, in any order: the order the dimensions of
the array follow. `DistributionGridIndex` still needs `shape=` per
instance: the class fixes the axes, not the sizes, just as `GridIndex` does
not fix how long an injected array is. A subclass of a shape class keeps its
axes; declaring others raises `TypeError`.

**Contract-boundary verification.** An `Inputs`/`Outputs`/`Expose` field
annotated with a shape class — `GridIndex` above, `TimeseriesIndex`, or
`list[...]`/`dict[str, ...]` of either — has the *actual* value's
`output_axes` checked against it at construction time, raising `ValueError`
on a mismatch. A plain `Index`/`ConstIndex`/`GenericIndex` annotation is
unchecked.

The check is **structural, never nominal**: it compares axis sets, and never
asks `isinstance`. A value built by an unrelated class — even one sharing no
inheritance with `GridIndex` at all — satisfies a `field: GridIndex`
annotation as long as its `output_axes` matches `GridIndex.FIXED_AXES`. This
is deliberate: it is what lets independently-authored components interoperate
around the same shape without agreeing on a common class hierarchy for it,
the same way a plain `Axis("x", DOMAIN)` compares equal to a
`DomainAxis("x", type=SpaceType(...))` sharing its name. The axes' types
take part through refinement: a value whose axis is less specifically typed
than `FIXED_AXES` is rejected (§ [Same-name axes](#same-name-axes)).

**Inline shapes.** A shape used by one field does not need a class of its
own. `Annotated[Index, Axes(...)]` declares the axes on the field, checked
the same structural way; Pyright sees the field as an `Index`, so a value of
any index class is accepted, as by the run-time check. A narrower base type
also fixes the kind of index: `Annotated[ConstIndex, Axes(...)]` accepts
constants only, `Annotated[DistributionIndex, Axes(...)]` distributions only.
The marker checks the field; each value still passes its own `axes=` (and
`shape=`, for a distribution). It also applies to the elements of a
`list[...]` or `dict[str, ...]` field.

```python
from typing import Annotated

from scipy import stats

from civic_digital_twins.dt_model import Axes, DistributionIndex, inputs
from civic_digital_twins.dt_model.axes import SetType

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
```

`named_shape(prefix, axes)`, which builds the three classes of a shape at
run time, is deprecated: Pyright cannot check its classes. Declare the
classes as above.

## Axes

A DOMAIN axis is identified by its name and role. A `DomainAxis` also
carries a domain `type` (see `axes.py`), which gates the per-axis operators
and may declare facts about the axis: its length, the labels of its
positions, the spacing and boundary of a spatial grid (`SpaceType`), and
any field a custom type adds (§ [Custom axis types](#custom-axis-types)).
The types form two families: unordered sets (`SetType`), and ordered axes
(`SequenceType`, specialised by `TimeType` and `SpaceType`). A set is not a
sequence, and a sequence is not a set; an untyped axis is ordered.

| Type | Describes | Enables |
| ---- | --------- | ------- |
| `SetType(length=None, labels=None)` | an unordered set of members (zones, trees, cost items); `labels` names them, one per position, and sets the length | selection by label in results |
| `SequenceType(length=None, labels=None)` | an ordered axis (an untyped axis behaves as one); `labels` names the positions, in order | `shift`, `roll`, `diff`, `cumulative`; selection by label in results |
| `TimeType(length=None, labels=None)` | calendar time, a `SequenceType` | as `SequenceType` |
| `SpaceType(spacing, boundary, length=None, labels=None)` | a regular spatial grid, a `SequenceType` | as `SequenceType`, plus `gradient`, `laplacian` |

Labels on an ordered axis name its positions: `shift`, `roll`, `diff` and
`cumulative` move values between positions, and the labels stay in place.
Two declarations of the axis must give the same labels in the same order.

### Lengths

**One length per axis per evaluation.** A value that does not vary along an
axis it carries may be stored with size 1 there (a constant, or a value
added to the axis with `.broadcast()`); it still ranges over the axis's full
length. Reductions and per-axis operators along the axis see every
position: the sum of a constant 10 over an axis of length 4 is 40, its
cumulative sum is `[10, 20, 30, 40]`. Results are read at the full length too
(§ [Reading results](#reading-results)).

The length of each DOMAIN axis is resolved before an evaluation runs, in
this order:

1. the length the axis declares (`length=`, or the number of `labels=`);
2. otherwise the common size of the values carrying it, other than 1;
3. otherwise 1, if some value carries it.

Values carrying an axis with different sizes (other than 1) raise
`ValueError` naming them. An axis reached only through `.broadcast()` (or a
function's declared output axes), with no declared length, has no length and
raises `ValueError` suggesting a declaration.

**Checks at construction.** An array value (`Index`, `ConstIndex`, a
`Scenario` override) needs `axes=` with one axis per dimension, and its size
along each axis must be 1 or the axis's declared length; `ValueError`
otherwise, naming the index, the axes and the shape. `axes=` lists each axis
once: two dimensions over the same members (the origins and destinations of
a trip matrix) are two axes
(§ [Moving a value between axes](#moving-a-value-between-axes)).

**Length 0.** A DOMAIN axis may be empty (`SequenceType(length=0)`,
`SetType(labels=())`, or values of size 0): an entity axis with no entities.
Reductions with an identity give it — `sum` and `count_nonzero` 0, `prod` 1,
`any` `False`, `all` `True`; `mean`, `std`, `var` and `median` give NaN with
NumPy's warning; `min`, `max` and `quantile` raise `ValueError` naming the
axis. Shape-preserving operators give an empty result. PARAMETER and
ENSEMBLE axes have a positive size.

### Same-name axes

Axes with the same name and role are one axis. When they come with different
types — a library declaring a generic `TimeType()`, a model the same axis
with `TimeType(length=24)` — they merge by refinement:

- an untyped axis (a plain `Axis`, or `DomainAxis` without `type`) takes the
  other side's type;
- two types must be of the same class, or one a subclass of the other, and
  agree on every field both declare; `length` and `labels` declared on one
  side only apply to the merged axis (`SequenceType()` and
  `SequenceType(length=24)` give `SequenceType(length=24)`); `SpaceType`'s
  `spacing` and `boundary` must be equal. The merged type is of the more
  specific class: `SequenceType(length=24)` and `TimeType()` give
  `TimeType(length=24)`, so a contract declaring a `SequenceType` axis
  accepts a `TimeType` value. Types of unrelated classes (`SetType` and
  `SequenceType`, `TimeType` and `SpaceType`) conflict.

Merging happens wherever axes meet — operands of a formula, an operator's
axis argument, `.broadcast()`, the axes of an evaluation — and does not
depend on the order of the operands. Conflicting types raise `ValueError`
naming the axis and both types. An evaluation merges every declaration the
model makes of each axis it evaluates, also when it evaluates only some of
the outputs: `evaluate([output])` sees the labels a value declares though
`output` does not depend on it.

Declarations follow the same rule. A formula's `axes=` more specific than
the formula (e.g. labels on an axis the formula carries untyped) is attached
to the formula, so its value carries the declared type. A contract field
whose `FIXED_AXES` is more specific than the value raises `ValueError`: a
contract checks a value it cannot modify, so a value over a plain
`Axis("time", DOMAIN)` does not satisfy a `TimeseriesIndex` field. A value
more specific than the contract is accepted.

### Custom axis types

The four axis types are frozen dataclasses. A library can define its own by
subclassing one of them with `@dataclasses.dataclass(frozen=True)` and
adding fields, `None` meaning unspecified — for example a set of network
nodes that also carries the network they belong to:

```python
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
```

Pass the fields a subclass adds by keyword: the base class's fields come
first in the generated constructor. Field values are immutable and
hashable, as for any frozen dataclass. State derived from the fields goes in
fields declared with `init=False`, set in `__post_init__` (calling the base
class's `__post_init__` first); unification ignores them and derives them
again.

Where same-name axes meet, two declarations *unify*
(§ [Same-name axes](#same-name-axes)):

- the class of the result is the more specific of the two classes; if
  neither is a subclass of the other, they conflict;
- each field is unified on its own: an unspecified field takes the other
  side's value, and two values must be equal (`NodeSet(network="roads")` and
  `NodeSet(network="rail")` conflict);
- the result is one of the two declarations when it already carries the
  unified fields, otherwise a new instance built with
  `dataclasses.replace`, so `__post_init__` runs on it.

With single inheritance, the result does not depend on the order of the
declarations, however many meet. With multiple inheritance, two classes
neither of which derives from the other conflict even if a third class
derives from both.

A subclass must be declared as a dataclass, and keep the constructor fields
of its base classes (`length`, `labels`, ...) as constructor fields:
creating an instance of one that is not, or that redeclares such a field
with `init=False`, raises `TypeError`. The check runs in the base class's
`__post_init__`, so a subclass defining `__init__` or `__post_init__` calls
the base class's.

### Inferred axes and `AxesInferenceWarning`

A formula's axes are inferred from its operands: the union of the axes they
carry. `Index(name, formula, axes=...)` checks the inference instead of
declaring it, and raises `ValueError` if the two differ.

When an index is created from a formula without `axes=`, every node of the
formula is checked, and `AxesInferenceWarning` (a `UserWarning`) is emitted
if one of them looks unintended:

- an outer product — operands over different axes combined into a result
  broader than any of them, such as `demand * weight` with `demand` over
  `time` and `weight` over `zone`, giving `(time, zone)`. This includes an
  outer product that a reduction removes again: `(x * w).sum(axis=ZONE)`
  with `w` declared over `district` by mistake gives `(district,)`, which
  only the outer product reveals;
- a `function_call` without declared `output_axes`, whose inferred axes are
  the union of its arguments' and over-estimate whenever the function
  reduces an axis.

The nodes of other formula-backed indexes are not checked again. Combining
operands over the same axes, or with a scalar, does not warn. For an
intended outer product, declare `axes=` on the index: the declaration is
checked, and states the intent. The warning can also be filtered with
`warnings.filterwarnings("ignore", category=AxesInferenceWarning)`.

### Moving a value between axes

`.replace_axis(old, new)` returns the same value carried by another DOMAIN
axis: the data along `old` becomes the data along `new`, with nothing
copied. It connects code written over different axes for the same
dimension, e.g. a model's `local_time` and a library's `time`:

```python
local_time = DomainAxis("local_time", type=TimeType(length=4))
lib_time = DomainAxis("time", type=TimeType())

load = ConstIndex("load", np.array([1.0, 2.0, 3.0, 4.0]), axes=(local_time,))
running = load.replace_axis(local_time, lib_time).cumulative(axis=lib_time)
running_load = Index("running load", running.replace_axis(lib_time, local_time), axes=(local_time,))
```

- The two axes must be DOMAIN axes with compatible types; the axis on the
  result is `new` refined with what `old` declares (here `time` with length
  4; a generic set axis would gain a labelled axis's labels).
- The value must carry `old`, and must not already carry `new`;
  `.broadcast()` is the way to add an axis.
- `.replace_axes({a: b, c: d})` replaces several axes at once; all pairs
  apply together, so `{a: b, b: a}` swaps two axes.
- An axis and its replacement have one length in an evaluation: if one of
  them declares none and no value carries it, it takes the other's; values
  along the two must agree.

### Looking up a table at each entity's category

`table.take(codes, axis=...)` reads a table over a category axis at each
entity's category. Here each tree's maturity comes from its species:

```python
SPECIES = DomainAxis("species", type=SetType(labels=("oak", "pine", "lime")))
TREE = DomainAxis("tree", type=SetType(length=4))

maturity_years = ConstIndex("maturity years", np.array([40.0, 25.0, 30.0]), axes=(SPECIES,))
species = ConstIndex("species", np.array(["pine", "oak", "pine", "lime"]), axes=(TREE,))
maturity = Index("maturity", maturity_years.take(species, axis=SPECIES), axes=(TREE,))
```

- As `numpy.take`, the result carries the table's axes with `axis`
  replaced by the axes of the codes: a table over `(species, time)` gives a
  result over `(tree, time)`. Other dimensions broadcast as usual, so a
  table that varies along the ensemble (an uncertain price per species) or
  codes that depend on a parameter work.
- On an axis that declares labels (`SetType(labels=...)`), the codes are
  labels; on any other axis, integer positions from 0. Labels on an
  unlabelled axis, or integers on a labelled one, raise `ValueError`, as do
  unknown labels and positions outside the axis.
- The labels are those of the evaluation, which merges every declaration
  of the axis in the model: a table that carries the axis generic
  (`SetType()`) reads label codes once a value of the model declares the
  labels, and integer codes then raise.
- Constant codes are checked when `take` is called, as far as the
  evaluation cannot change: with labels declared, in full; without, codes
  that are not all strings must be integer positions within any declared
  length. All codes are checked in full when evaluated.
- The table must carry `axis`, a DOMAIN axis; the codes must not.
- The same values come from a one-hot index over `(tree, species)`,
  multiplied by the table and summed over `species`; `take` needs no one-hot
  input and no extra axis.
- `graph.take(table, codes, axis)` is the same operation in the `graph`
  helpers.

### Adding up entity values into the members of an axis

`values.group_sum(codes, axis=...)` goes the other way: it adds up each
entity's value into the member of `axis` its code names. Here the flow on
each edge, per mode, is added up into the node the edge ends at:

```python
NODE = DomainAxis("node", type=SetType(labels=("a", "b", "c", "d")))
EDGE = DomainAxis("edge", type=SetType(length=3))
MODE = DomainAxis("mode", type=SetType(labels=("car", "bike")))

flow = ConstIndex("flow", np.array([[10.0, 1.0], [20.0, 2.0], [5.0, 3.0]]), axes=(EDGE, MODE))
target = ConstIndex("target", np.array(["b", "c", "b"]), axes=(EDGE,))
inflow = Index("inflow", flow.group_sum(target, axis=NODE), axes=(NODE, MODE))
```

- The result carries the axes of the values and of the codes, with the
  axes added up along replaced by `axis`: flows over `(edge, mode)` give
  inflows over `(node, mode)`. A member no code names gets 0.
- `over=` lists the axes of the codes to add up along. It may be omitted
  when the codes carry a single DOMAIN axis, as above. Codes over
  `(edge, time)` with `over=EDGE` give a result that varies along `time`.
- The length and the labels of `axis` are those of the evaluation, which
  merges every declaration of the axis. A model may pass the axis generic
  (`DomainAxis("node", type=SetType())`) while its input data declares the
  labels; the result carries the axis as passed, and its evaluated value is
  read by label. If neither `axis` nor any value of the evaluation gives a
  length, the evaluation raises `ValueError`. The values and the codes must
  not carry `axis`.
- The codes follow the rules of `take`: labels on an axis that declares
  labels, integer positions otherwise, checked as for `take`. Values and
  codes broadcast as elsewhere, so values or codes that vary along the
  ensemble or a parameter work.
- A value that does not vary along the entities is added once per entity:
  `graph.group_sum(1, target, NODE)` counts the edges ending at each node.
  The sum has the dtype `numpy.sum` gives (booleans add up to integers).
- The groups are the members of a declared axis, not discovered from the
  data: this is not a group-by. Array libraries call the operation
  `segment_sum` or `scatter_add`. The same values come from a one-hot index
  over `(edge, node)`, multiplied by the values and summed over `edge`;
  `group_sum` needs no one-hot input.
- `graph.group_sum(values, codes, axis, over=...)` is the same operation in
  the `graph` helpers.

### Positions along an axis

`graph.positions(axis)` is a value over `axis` whose value at each member is
its position, 0 to n-1. With `take`, it turns label codes into positions,
for a function that addresses the members of an axis by position:

```python
NODE = DomainAxis("node", type=SetType())
DATA_NODE = DomainAxis("node", type=SetType(labels=("a", "b", "c", "d")))
EDGE = DomainAxis("edge", type=SetType(length=3))

capacity = ConstIndex("capacity", np.array([5.0, 8.0, 2.0, 4.0]), axes=(DATA_NODE,))
target = ConstIndex("target", np.array(["b", "c", "b"]), axes=(EDGE,))
target_position = Index("target position", graph.positions(NODE).take(target, axis=NODE), axes=(EDGE,))
```

- The length of `axis` is the evaluation's, as for `group_sum`: here the
  model declares `NODE` generic and `capacity`, over the same axis as the
  data declares it (`DATA_NODE`), gives its labels; the
  positions are `[1, 2, 1]`. If no value gives a length, the evaluation
  raises `ValueError`.
- The value is integers, and does not vary across parameters or ensemble
  members.

## Model

[`model/model.py`](../../civic_digital_twins/dt_model/model/model.py)

```python
class Model:
    def __init__(
        self,
        name: str,
        *,
        inputs:    Any | None = None,   # dataclass instance
        outputs:   Any | None = None,   # dataclass instance
        expose:    Any | None = None,   # dataclass instance
        functions: Any | None = None,   # @functions-decorated class instance
    ) -> None: ...
    def abstract_indexes(self) -> list[GenericIndex]: ...
    def is_instantiated(self) -> bool: ...
```

`Model` is a plain container.  It does not build the graph — that is
done by constructing `Index` and `TimeseriesIndex` objects beforehand.
The model merely collects them so that `Evaluation` and ensemble classes
can inspect which indexes are abstract.

`abstract_indexes()` returns indexes whose `is_abstract` property is `True`
(a bare placeholder, or a `DistributionIndex`).  All other indexes (constants
and formulas) are concrete and are not returned.

### Recommended API: `@define` + `compute()`

The `@define` decorator generates `__init__` from a `compute()` method — the
recommended way to build all leaf models.  Declare `Inputs`, `Outputs`, and
optionally `Expose` as inner classes decorated with `@inputs`, `@outputs`, and
`@expose`.  `model.indexes` is derived automatically from those inner classes — no
manual list needed.

**Three access levels** define the visibility contract:

1. `model.outputs.<field>` / `model.inputs.<field>` — **contractual,
   stable**: these are the primary wiring points between models and the
   evaluation layer.
2. `model.expose.<field>` — **inspectable, not contracted**: useful for
   debugging or visualisation, but `Expose` fields MUST NOT be used to
   wire indexes between models.
3. Local variables inside `compute()` — **internal, not accessible**
   outside the method.

**Inputs contract convention**: every `GenericIndex` that is an external input must
be declared as a field in `Inputs`.  If a `GenericIndex` value is used but absent
from `Inputs`, `InputsContractError` is raised naming the offending field (see
[Contract Violations](#contract-violations)).

```python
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
print(m.abstract_indexes())   # [x, y]  — derived automatically
print(m.is_instantiated())    # False
```

This is enough to define a single leaf model. For advanced topics not
covered here — `@expose`, `@functions`, `default_inputs()`, and composite
("root") models that wire several sub-models together — see the full
`@define`/`compute()` guide in [dd-cdt-modularity.md](dd-cdt-modularity.md).

**`@config`** carries construction-time, non-`Index` data — policy strings,
small lookup dicts, selector values — that `compute()` needs to pick a
formula branch or parametrize a nested `ModelVariant`, but that has no
business being wrapped as an `Index`:

```python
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

m = RoutingModel(inputs=RoutingModel.Inputs(demand=demand), config=RoutingModel.Config(policy="shortest_path"))
```

Three boundaries keep `@config` from becoming a second, ad hoc channel next to
`Inputs`/`Outputs`/`Expose`:

* **`Config` never enters the graph.** A `Config` field is baked in once at
  construction — never `Scenario`-overridable, never swept per ensemble
  member, never added to `self.indexes`. `@config` rejects any field holding
  a `GenericIndex` (the opposite validation direction from `@inputs`, which
  requires one) — values that need to be inspectable, swept, or overridden
  belong in `Inputs`, not `Config`.
* **I/O still doesn't belong in `compute()`.** `@config` could technically
  carry a file path or external ID to parametrize a lookup, but disk reads
  and external computation pipelines stay out of `compute()` regardless —
  this is contract-level guidance, not something `@config` changes.
* **`Outputs`/`Expose` remain the only output surface.** `@config` is
  input-side only; there is no symmetric "raw output" escape hatch (no ad
  hoc `self.foo = bar` during `compute()`).

A model that declares `@config` typically provides a matching `default_config()` class method, the
same idiom as `default_inputs()`/`default_fns()` — see
[dd-cdt-modularity.md](dd-cdt-modularity.md) for the full convention.

### Direct subclassing with `legacy=True`

For composite models that wire sub-models together, or any model that cannot be expressed
with `compute()`, define `__init__` directly and pass `legacy=True` to opt in.  A subclass
that defines `__init__` directly without `legacy=True` raises `TypeError` at class-definition
time; `legacy=True` itself is deprecated (emits a `DeprecationWarning`) and staged for
removal in a future milestone:

```python
class CompositeModel(Model, legacy=True):
    ...
```

See [dd-cdt-modularity.md § Worked Example: Bologna Mobility Model](dd-cdt-modularity.md#worked-example-bologna-mobility-model)
for a worked example.

Models can be subclassed to add domain-specific structure (labeled
subsets of indexes, constraint lists, etc.) while preserving the
core contract.

## ModelVariant

[`model/model_variant.py`](../../civic_digital_twins/dt_model/model/model_variant.py)

```python
class ModelVariant:
    def __init__(
        self,
        name: str,
        variants: Mapping[str, Model | ModelVariant],
        selector: str | CategoricalIndex | graph.Node,
    ) -> None: ...

    @staticmethod
    def guards_to_selector(
        guards: list[tuple[str, graph.Node | bool]],
    ) -> graph.Node: ...
```

`ModelVariant` selects among pre-constructed `Model` instances that share the same `outputs` field
names.  A variant may itself be a `ModelVariant`, enabling nested/recursive composition — see
[`dd-cdt-modularity.md`](dd-cdt-modularity.md) for that case.  It operates in two modes:

**Static mode** (`selector: str`) — the active variant is resolved once at construction time.
`ModelVariant` acts as a fully transparent proxy for the active variant; all attribute access
delegates to it.  `outputs` field names must be identical across all variants.

**Runtime mode** (`selector: CategoricalIndex | graph.Node`) — the active variant is determined
per scenario at evaluation time.  `ModelVariant` builds a merged computation graph at construction:
`mv.outputs.x` is a real `Index` backed by a `exclusive_multi_clause_where` node, usable in parent
model formulas.  `inputs` may differ across variants (they are surfaced as a union); `outputs`
names must be identical.  See [`dd-cdt-modularity.md`](dd-cdt-modularity.md#runtime-variant-selection)
for full usage documentation.

`ModelVariant` is exported from `civic_digital_twins.dt_model`.

```python
from civic_digital_twins.dt_model import CategoricalIndex, ModelVariant

# Static
mv = ModelVariant("T", variants={"bike": BikeModel(), "train": TrainModel()}, selector="bike")

# Runtime — probabilistic
mode = CategoricalIndex("mode", {"bike": 0.3, "train": 0.7})
mv = ModelVariant("T", variants={"bike": BikeModel(), "train": TrainModel()}, selector=mode)
```

## Scenario

[`simulation/scenario.py`](../../civic_digital_twins/dt_model/simulation/scenario.py)

```python
class Scenario:
    def __init__(
        self,
        model: Model | ModelVariant,
        overrides: dict[GenericIndex, DomainValue] | None = None,
        parameter_axes: Iterable[GenericIndex] | None = None,
    ) -> None: ...
    def abstract_indexes(self) -> list[GenericIndex]: ...
    def effective_distribution(self, idx: GenericIndex) -> Distribution | None: ...
    def effective_outcomes(self, idx: CategoricalIndex | ConditionalCategoricalIndex) -> dict[str, float] | None: ...
```

A `Scenario` wraps a `Model` (or `ModelVariant`) and optionally carries
*value overrides* that shadow the model's own index values at evaluation
time.  It is the canonical first step for both ensembles and `Evaluation` —
the full chain is:

```text
model → Scenario(model, overrides={…}) → {DistributionEnsemble | CrossProductEnsemble
                                           | PartitionedEnsemble} + Evaluation(scenario)
```

`Scenario.abstract_indexes()` — not the model's own `abstract_indexes()` —
is what an ensemble actually samples: a model-abstract index (`None`-valued
or distribution-backed) that is *not* concretely overridden.  Indexes
declared in `parameter_axes=` are always excluded, since they are instead
swept via `parameters=` at evaluation time (see [Grid mode](#grid-mode));
`CrossProductEnsemble` skips them automatically and `evaluate()` raises
`ValueError` if a declared parameter axis is missing from `parameters=`.

**Override compatibility** — the accepted override type depends on the
index kind:

| Index kind | Accepted override |
| --- | --- |
| `Index` without `axes=` | `float` |
| `Index` with `axes=`, `TimeseriesIndex` | `np.ndarray` with one dimension per declared axis, in declaration order; along each, size 1 or the axis's declared length |
| `DistributionIndex` | `Distribution` |
| `CategoricalIndex` | `str` (one outcome), `list[str]` (a set of outcomes), or `dict[str, float]` (new probabilities, keys a subset of the support) |
| `ConditionalCategoricalIndex` | `str` (one outcome), `list[str]` (a set of outcomes), or `dict[str, float]` (new probabilities, the same for every outcome of the parents) |
| `ConstIndex`, `ConstTimeseriesIndex`, `ConditionalDistributionIndex` | not overridable |

Overrides are matched by object identity, not name — always pass the same
index objects the model was built with.  See the `Scenario` class
docstring for the full per-method override-handling table.

```python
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
base = Scenario(model)                               # uses the model's own value
expensive = Scenario(model, overrides={cost: 12.0})   # what-if: cost = 12.0
```

### Categorical overrides: conditioning, not intervention

The categoricals of a model define a joint distribution, a
`ConditionalCategoricalIndex` through its probabilities given its parents.
Their overrides are of two kinds:

- **Evidence.** A `str` is the event that the index takes that outcome, a
  `list[str]` that it takes one of those outcomes. The scenario's
  distribution is the model's **conditioned** on all its evidence: every
  categorical is updated by Bayes' rule, the ancestors of the overridden
  index included. Several events are conditioned on together, whatever their
  order.
- **Model changes.** A `dict[str, float]` replaces the index's probabilities
  before any conditioning. On a `ConditionalCategoricalIndex` the same
  probabilities apply under every outcome of its parents, so the index does
  not depend on them.

Conditioning differs from an **intervention**, which would force the outcome
and leave the probabilities of the ancestors unchanged. With
`P(july) = P(august) = 0.5`, `P(rainy | july) = 0.3` and
`P(rainy | august) = 0.2`, fixing the weather to `"rainy"` gives
`P(july | rainy) = 0.5 · 0.3 / (0.5 · 0.3 + 0.5 · 0.2) = 0.6`: rainy days are
more often in July. An intervention would keep July at 0.5. The two coincide
for a categorical without parents, which has no ancestors to update: fixing
or restricting it only restricts and renormalises its own probabilities.

```python
season = CategoricalIndex("season", {"july": 0.5, "august": 0.5})
weather = ConditionalCategoricalIndex(
    "weather", [season], ["good", "rainy"],
    lambda season: {"good": 0.7, "rainy": 0.3} if season == "july" else {"good": 0.8, "rainy": 0.2},
)
rainy = Scenario(model, overrides={weather: "rainy"})
ensemble = CrossProductEnsemble(rainy)
p_july = ensemble.ensemble_weights[0][ensemble.assignments()[season] == "july"].sum()   # 0.6
```

`CrossProductEnsemble` enumerates the conditioned distribution: an
overridden categorical is enumerated over its allowed outcomes, each weighted
by its probability given its parents (not renormalised: for evidence, their
sum is the probability of the evidence given the parents), and normalising the weights of all combinations conditions
them on the evidence. A categorical fixed to one outcome is enumerated with
that outcome, so it appears in the ensemble's `assignments()` and its
children and `sample_across` find its value.

A parameter axis is not random: each of its values is evaluated separately,
with the same ensemble weights. A categorical fixed to one outcome whose
parent is a parameter axis keeps its value and is not enumerated: within a
parameter slice its probability is the same for every combination, so there
is nothing to condition. If it also depends on a categorical the ensemble
enumerates, conditioning that categorical would need different weights for
each parameter value, and `CrossProductEnsemble` raises a `ValueError`.

`DistributionEnsemble` and `PartitionedEnsemble` sample each index
independently, so they cannot condition one index on another. They raise a
`ValueError` when the scenario fixes a `ConditionalCategoricalIndex` whose
parent they sample; their `dict` and `list` overrides of a `CategoricalIndex`
change the probabilities they sample from.

## Contract Violations

[`model/model.py`](../../civic_digital_twins/dt_model/model/model.py)

All contract-violation classes are exported from `civic_digital_twins.dt_model`.

**`ModelContractViolation(Exception)`** — common base for any contract
violation, soft or hard.  It inherits from `Exception` (rather than being a
bare marker) solely so it is itself a valid `except` target; it is never
raised or emitted directly.  Catch it to handle any contract violation
regardless of severity:

```python
try:
    SomeModel(...)
except ModelContractViolation:
    ...
```

**`ModelContractWarning(ModelContractViolation, UserWarning)`** — base class
for *soft* Model I/O contract warnings, filterable via
`warnings.filterwarnings`.  It currently has no concrete members — both
`InputsContractError` and `AbstractIndexNotInInputsError` (below) are hard
errors — but remains the extension point for any future contract violation
that should stay soft rather than fatal.

**`ModelContractError(ModelContractViolation)`** — base class for all *hard*
Model I/O contract errors.  `ModelContractWarning` and `ModelContractError`
are siblings, not parent/child: a hard error is not a stricter kind of soft
warning, it is a different thing that happens to share a family lineage.

**`InputsContractError(ModelContractError)`** — raised when a
`GenericIndex` constructor parameter is absent from the declared
`Inputs` dataclass.  The message names the offending
parameter precisely so it can be located and added to `Inputs`.

**`AbstractIndexNotInInputsError(ModelContractError)`** — raised when an
abstract index (one whose value is `None` or a `Distribution`) is not
reachable via `self.inputs`.  Abstract indexes receive their values from
outside the model and are therefore inputs by definition.  

**`InputsTypeMismatchError(ModelContractError)`** — raised when the
`inputs` passed to a model's constructor is a valid `Inputs`-shaped
dataclass instance, but belongs to a *different* model — including a
same-shaped sibling that Python's structural typing can't tell apart.
Unlike the two errors above, this doesn't reflect a missing declaration;
it catches wiring mistakes such as passing `OtherModel.Inputs(...)` where
`ThisModel.Inputs(...)` was meant.

**`FunctionsTypeMismatchError(ModelContractError)`** — the same check for
`@functions`: raised when the `fns` value passed at construction is not
an instance of the model's own declared `Functions` class.

Both mismatch checks are always on and need no annotation — see
[Static checking with Pyright](#static-checking-with-pyright) below for
how they relate to what a type checker can catch ahead of time.

Example — the following model raises `InputsContractError`
because `x` is a `GenericIndex` constructor parameter but is not
declared in `Inputs`:

```python
from civic_digital_twins.dt_model import DistributionIndex, Index, Model, outputs

class BadModel(Model, legacy=True):

    @outputs
    class Outputs:
        z: Index

    def __init__(self, x: DistributionIndex) -> None:
        # x is a GenericIndex parameter but not in Inputs — raises!
        z = Index("z", x + x)
        super().__init__("bad", outputs=BadModel.Outputs(z=z))
```

Declare an `Inputs` dataclass and pass an instance to avoid the error:

```python
from civic_digital_twins.dt_model import DistributionIndex, Index, Model, inputs, outputs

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
```

### Static checking with Pyright

Everything above happens at *runtime* — the moment a model is constructed,
with no setup required. Pyright can catch some of the same mistakes
*before* the code even runs, but with a caveat: `@define` generates
`__init__` at runtime from `compute()`'s signature, so Pyright cannot see
it from the class's own annotations. To keep `@define` + `compute()`
free of extra typing boilerplate, `Model` instead exposes a permissive
constructor "floor" to the type checker: `DemoModel(inputs=...)`
type-checks by default, with no per-model annotation needed.

This floor already catches most mistakes statically — an unknown keyword
argument, or passing something that isn't a dataclass at all. The one
thing it *can't* tell apart is one model's `Inputs` from another's, since
both are equally valid dataclasses to the type checker. That's exactly
the gap `InputsTypeMismatchError`/`FunctionsTypeMismatchError` close at
runtime (above), so nothing is silently missed — the floor just trades
that one static check for zero authoring burden, in the spirit of
Python's gradual typing.

If a particular model's constructor is important enough to warrant a
compile-time guarantee too, add a `TYPE_CHECKING`-guarded `__init__`
matching `compute()`'s signature:

```python
from typing import TYPE_CHECKING

@define("Demo")
class DemoModel(Model):
    # ... Inputs / Outputs as before ...

    # Optional: opt in to full static constructor checking.
    if TYPE_CHECKING:
        def __init__(self, inputs: Inputs) -> None: ...

    # ... compute() as before ...
```

This block is invisible at runtime — `@define`'s generated `__init__`
still runs — and only informs Pyright, overriding the permissive floor
with the model's exact `Inputs` type. Add it where a compile-time
guarantee earns its keep; leave it off everywhere else and rely on the
runtime check.

## Ensemble

[`simulation/ensemble.py`](../../civic_digital_twins/dt_model/simulation/ensemble.py)

The canonical ensemble type is `AxisEnsemble`:

```python
class AxisEnsemble(Protocol):
    @property
    def ensemble_axes(self) -> tuple[Axis, ...]: ...
    @property
    def ensemble_weights(self) -> tuple[np.ndarray, ...]: ...
    def assignments(self) -> Mapping[GenericIndex, np.ndarray]: ...
```

Each `Axis` in `ensemble_axes` names one ENSEMBLE dimension.
`ensemble_weights` provides the per-axis weight vector (sums to 1).
`assignments()` returns batched arrays — one array per abstract index,
with ENSEMBLE dimensions at the positions declared by the axes.

### DistributionEnsemble

`DistributionEnsemble(scenario, size, rng=None)` is the standard ensemble
for models whose abstract indexes are all distribution-backed.  It draws
`size` independent samples from each distribution into a single ENSEMBLE
axis with uniform weights (`1/size` each).

```python
from civic_digital_twins.dt_model import DistributionEnsemble, Scenario

scenario = Scenario(model)
ensemble = DistributionEnsemble(scenario, size=100)
# ensemble.ensemble_axes   → (Axis("x", ENSEMBLE), …)
# ensemble.ensemble_weights[0]  → array of 100 weights summing to 1
assignments = ensemble.assignments()
# assignments[x]  → shape (100,) array of sampled values
```

`DistributionEnsemble` also handles `CategoricalIndex` abstract indexes automatically —
each categorical index is sampled proportional to its outcome weights.

A `ValueError` is raised at construction if any abstract index is neither
distribution-backed nor a `CategoricalIndex`.

### PartitionedEnsemble

`PartitionedEnsemble(scenario, axes, default_axis=None, rng=None)` creates
N independent ENSEMBLE axes, each covering a disjoint subset of the
scenario's abstract indexes.  Each `EnsembleAxisSpec` names the axis and
lists the indexes it covers:

```python
from civic_digital_twins.dt_model import EnsembleAxisSpec, PartitionedEnsemble

ens = PartitionedEnsemble(
    scenario,
    axes=[
        EnsembleAxisSpec("demand", indexes=[demand_idx], size=50),
        EnsembleAxisSpec("capacity", indexes=[cap_idx], size=20),
    ],
)
# Result arrays have shape (*PARAMETER, 50, 20) — two independent ENSEMBLE dims.
```

### CrossProductEnsemble

`CrossProductEnsemble(scenario, max_categorical_size, n_samples_per_combo, rng)` implements
`AxisEnsemble`.  It materialises a batched ENSEMBLE axis by:

1. Discovering the scenario's abstract indexes via `scenario.abstract_indexes()`,
   plus the categoricals the scenario fixes to one outcome.
2. Enumerating all combinations of `CategoricalIndex` /
   `ConditionalCategoricalIndex` values; a combination's weight is the
   product of its outcomes' probabilities given their parents, normalised
   over all combinations, which conditions them on the scenario's evidence
   (see [Categorical overrides](#categorical-overrides-conditioning-not-intervention)).
3. Pre-sampling `n_samples_per_combo` independent values per distribution-backed
   abstract index (e.g. stochastic capacities) for each categorical combination.
   Total ensemble size is `|categorical cross-product| × n_samples_per_combo`.
   The default `n_samples_per_combo=1` draws one sample per combination;
   increase it to reduce Monte Carlo variance when distribution-backed indexes
   are retained in the ensemble.

Indexes declared as `parameter_axes` on the `Scenario` are skipped in steps
2–3 — they are provided as PARAMETER axes at evaluation time instead.  See
[Domain Modeling Pattern](#domain-modeling-pattern) for a worked example.

`max_categorical_size` limits the number of outcomes a categorical may have
and still be enumerated. With the default `None` there is no limit: every
outcome of every categorical is enumerated, so the ensemble's size is the
product of the support sizes (times `n_samples_per_combo`). With an integer
`n`, a categorical with more than `n` outcomes is sampled instead: `n` draws
with replacement, each of weight `1 / n`, so an outcome drawn `k` times has
total weight `k / n`, an estimate of its probability. With evidence on the
categorical, the draws are from its allowed outcomes, and their weight is
also multiplied by the probability of the evidence before normalisation.
Sampled branch weights depend on `rng`, and rare outcomes may get no row.

The limit applies to each categorical separately, not to the ensemble's size.
Categoricals with at most `n` outcomes are still enumerated, and a
conditional categorical gets its `n` draws under each outcome of its parents:
with `n = 3`, a 2-outcome season and a 5-outcome weather give 2 × 3 = 6
combinations. Each sampled categorical emits a `CategoricalSamplingWarning`
naming it. When the sampling is
intended, filter the warning like any other category:

```python
import warnings

from civic_digital_twins.dt_model import CategoricalSamplingWarning

warnings.filterwarnings("ignore", category=CategoricalSamplingWarning)
```

or, for a test suite, in `pyproject.toml`:

```toml
[tool.pytest.ini_options]
filterwarnings = ["ignore::civic_digital_twins.dt_model.CategoricalSamplingWarning"]
```

```python
class CrossProductEnsemble:
    def __init__(
        self,
        scenario: Scenario,
        max_categorical_size: int | None = None,
        n_samples_per_combo: int = 1,
        rng: np.random.Generator | None = None,
    ) -> None: ...
    def __len__(self) -> int: ...
```

`sample_across(ensemble, indexes, total=200, rng=None)` draws weighted samples
from `ConditionalDistributionIndex` indexes across all scenarios — useful for
scatter-plot visualisation of presence variables against the sustainability field.

## Evaluation

[`simulation/evaluation.py`](../../civic_digital_twins/dt_model/simulation/evaluation.py)

```python
class Evaluation:
    def __init__(self, scenario: Scenario) -> None: ...

    def evaluate(
        self,
        nodes_of_interest: list[GenericIndex] | None = None,
        *,
        parameters: dict[GenericIndex, Any] | None = None,
        parameter_axes: dict[str, np.ndarray] | None = None,
        ensemble: AxisEnsemble | None = None,
        functions: dict[str, executor.Functor] | None = None,
    ) -> EvaluationResult: ...
```

### Ensemble mode

When `parameters` is `None`, `evaluate` operates in *ensemble mode*: the
`AxisEnsemble.assignments()` arrays are used as ENSEMBLE substitutions and
evaluated in a single batched pass.

For a model with abstract indexes `[x, y]` and ENSEMBLE size `S`:

1. `ensemble.assignments()` returns `{x: arr_x, y: arr_y}` where each
   `arr` has shape `(S,)` (or `(S, T)` for timeseries-shaped values).
2. Shapes are normalised to `(*PARAMETER, *ENSEMBLE)` canonical form.
3. Run `executor.evaluate_nodes` once.

Result arrays have shape `(S,)` for scalar formulas (plus any trailing
DOMAIN dims, e.g. `(S, T)` for timeseries).

### Grid mode

When `parameters={pv₀: arr₀, pv₁: arr₁, …}` is provided alongside an
ensemble, `evaluate` operates in *grid mode*:

- Each PARAMETER index at position `i` contributes a substitution of shape
  `(1, …, Nᵢ, …, 1)` where `Nᵢ = arrᵢ.size`.
- ENSEMBLE indexes get shapes `(1, …, 1, S, 1)` — broadcast-compatible
  with all PARAMETER dimensions.
- Result arrays have canonical shape `(*PARAMETER, *ENSEMBLE)`.

Use `result.expected(idx).values` to contract all ENSEMBLE dimensions
(§ [Reading results](#reading-results)):

```python
# shape (*PARAMETER, *ENSEMBLE) → (*PARAMETER)
marginalised = result.expected(idx).values
```

Grid mode is the standard way to compute sustainability fields in
overtourism models, where the two presence variables define the parameter
grid.

### EvaluationResult

`EvaluationResult` wraps the executor state and provides:

| API | Description |
| --- | ----------- |
| `result[idx]` | Raw array for `idx` as stored: canonical `(*PARAMETER, *ENSEMBLE, *DOMAIN)` layout, size 1 along the axes it does not vary on. |
| `result.expected(idx, by=None, axes=None)` | Expected value over the ensemble, as a `LabeledArray` over PARAMETER axes and the DOMAIN axes `idx` carries, at full size (§ [Reading results](#reading-results)); with `by=`, given the outcomes of those categoricals (§ [Reading results by categorical outcome](#reading-results-by-categorical-outcome)). |
| `result.probabilities(by=..., axes=None)` | Joint probabilities of the outcomes of the categoricals in `by`, as a `LabeledArray` summing to 1. |
| `result.samples(idx, axes=None)` | The ensemble's samples, as a `LabeledArray` that also keeps the ENSEMBLE axes. |
| `result.layout_of(idx)` | The `AxisLayout` of `result.expected(idx)`. |
| `result.weights` | Joint weight array (outer product of per-axis weights). |
| `result.factorized_weights` | Per-ENSEMBLE-axis weight vectors, keyed by `Axis` (`result.weights` is their outer product). |
| `result.parameter_values` | The `parameters=` dict passed to `evaluate`. |
| `result.full_shape` | `(*PARAMETER, *ENSEMBLE)` sizes in axis-layout order. |
| `result.layout` | The `AxisLayout` mapping each `Axis` to its numpy dimension position and size. |

`result.expected_value(idx)` (the expected value as a plain array, at the
size it is stored) and `result.labeled(idx)` are deprecated in favour of
`result.expected(idx).values` and `result.expected(idx)`.

### Reading results

`result.expected(idx)` and `result.samples(idx)` return a `LabeledArray`: the
array (`.values`, a read-only view) with the axes naming its dimensions
(`.axes`, `.sizes`). Every axis is at the full size of the evaluation — a
value constant along an axis is repeated along it, and in `samples()` a
deterministic index is repeated along the ENSEMBLE axes. DOMAIN axes the
index does not carry are dropped. `samples()` returns the samples this
evaluation computed; their weights are `result.factorized_weights`.

```python
load = result.expected(model.outputs.load, axes=("zone", "time"))
print(load.sizes)  # (3, 4)
print(load.sel(zone="north").values)  # the north zone, over time
print(load.isel(time=0).values)  # every zone, at the first hour
print(load.transpose("time", "zone").sizes)  # (4, 3)

samples = result.samples(model.outputs.load)
print([ax.name for ax in samples.axes])  # ['_ensemble', 'time', 'zone']
```

- `axes=` gives the result's axes in the order wanted (axis objects or
  names), all of them, each once; without it, the result follows the
  evaluation's layout, whose order of the DOMAIN axes is not part of the
  API: pass `axes=` whenever the code depends on the order.
- `.isel(axis=position)` selects by position (an integer, including NumPy
  integers such as `np.argmax`'s, or a slice); `.sel(axis=label)` by label,
  on axes whose type declares labels, or a list of labels to keep several
  members in the given order. An integer or a label drops the axis; a slice
  or a list keeps it.
- `.transpose(*axes)` changes the order of an existing array's axes.
- `.labels` gives the labels of the labelled axes; `.to_xarray()` converts to
  an `xarray.DataArray`, with labels as coordinates.

`LabeledArray.dims` (the axis names) is deprecated in favour of `.axes`, and
selecting by position through `.sel()` in favour of `.isel()`.

### Reading results by categorical outcome

`result.probabilities(by=...)` and `result.expected(idx, by=...)` read a result
branch by branch, for the categoricals in `by` (index objects):

```python
p = result.probabilities(by=[season, weather])  # season × weather, summing to 1
print(p.sel(season="july", weather="rainy").values)  # 0.15
by_weather = result.expected(model.outputs.visitors, by=[weather])
print(by_weather.sel(weather="rainy").values)  # 720.0 = E[visitors | rainy]
```

- Each categorical in `by` gives a DOMAIN axis named after it and labelled
  with its support, so `.sel(weather="rainy")` selects an outcome. In
  `expected`, these axes come after the PARAMETER axes and before the DOMAIN
  axes of `idx`.
- An entry of `expected` is the weighted average of `idx` over the samples
  with those outcomes, with their weights renormalised: `E[idx | outcomes]`.
  Categoricals not in `by` are marginalised with their probabilities. This
  differs from the plain mean of the matching samples whenever their weights
  differ, e.g. when the samples of a marginal come from branches of
  different probability.
- An entry of `probabilities` is the total weight of the samples with those
  outcomes. An outcome without samples (excluded by an override, or never
  drawn) has probability 0 and expected value NaN.
- The values are exact for `CrossProductEnsemble`, which enumerates the
  categoricals, and estimates for an ensemble that samples them.
- `by` takes `CategoricalIndex` and `ConditionalCategoricalIndex` objects,
  each once, whose names differ from each other and from the axes of `idx`.
  A categorical swept as a parameter has no outcome per sample: select on
  its PARAMETER axis instead.

Reading a scenario's result by outcome is conditioning: with the season and
weather of
[Categorical overrides](#categorical-overrides-conditioning-not-intervention),
`result.expected(visitors, by=[weather]).sel(weather="rainy")` on the full
scenario equals `expected(visitors)` on the scenario that fixes the weather
to `"rainy"`.

### End-to-End Example

```python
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
```

## Domain Modeling Pattern

Many real applications share a common shape:

- the system has **categorical scenario factors** outside the modeller's
  control (season, weather, day type, …);
- one or more quantities of interest have **distributions that depend on
  those factors** (e.g. visitor counts that depend on season and weather);
- the modeller wants to know, for every value of those quantities, the
  **probability that all domain constraints are satisfied** under the
  weighted population of scenarios.

The library supports this shape directly.  The categorical factors are
`CategoricalIndex` instances (called *context variables* — CVs); the
quantities of interest are `ConditionalDistributionIndex` instances (called
*presence variables* — PVs); `CrossProductEnsemble` enumerates the CV
combinations into weighted scenarios; `Evaluation.evaluate(parameters=…)`
sweeps each PV across a numerical axis.  The remaining ingredient — pairing
each output with an admissibility limit — is domain-specific and described
below.

The sections that follow walk through the four steps of the pattern,
using overtourism as the running example.  For an end-to-end walkthrough
with concrete CV/PV definitions and plotting code, see the
[overtourism getting-started guide](../../examples/overtourism_molveno/overtourism-getting-started.md).

### Step 1 — Constraints (domain-defined)

A *constraint* pairs a usage formula with a capacity limit; the system is
considered admissible when usage stays below capacity.  Each domain defines
its own `Constraint` dataclass inline — the core library provides no base
class, since the fields a domain needs (extra metadata, units, severity)
vary:

```python
from dataclasses import dataclass

from civic_digital_twins.dt_model import Index


@dataclass(eq=False)
class Constraint:
    name: str
    usage: Index     # formula-mode index — typically PV × per-CV usage factor
    capacity: Index  # constant or distribution-backed capacity
```

`eq=False` preserves identity-based `__hash__` so that `Constraint`
objects can be used as dictionary keys, matching the convention of
`graph.Node` and `GenericIndex`.

### Step 2 — Ensemble (CV cross-product)

`CrossProductEnsemble` enumerates the joint support of a `Scenario`'s
`CategoricalIndex` instances into weighted scenarios.  Each categorical
combination also draws `n_samples_per_combo` independent Monte-Carlo samples
of every distribution-backed abstract index that is not a *parameter* index
(indexes declared as `parameter_axes` on the `Scenario` are swept on the grid
in step 3 instead).
The default `n_samples_per_combo=1` gives one sample per combination; increase
it to reduce variance when stochastic capacities are retained in the ensemble:

```python
from civic_digital_twins.dt_model import CrossProductEnsemble, Scenario

scenario = Scenario(
    model,
    overrides={CV_weather: ["good", "unsettled", "bad"]},
    parameter_axes=[PV_tourists, PV_excursionists],
)
ensemble = CrossProductEnsemble(scenario)
```

### Step 3 — Grid evaluation (PV sweep)

PVs are not resolved per-scenario; they define the **grid axes** along
which the sustainability field is computed.  `Evaluation` sweeps each PV
across the supplied numerical axis, returning result arrays with one
parameter axis per PV plus the trailing scenario axis `S`:

```python
import numpy as np

from civic_digital_twins.dt_model import Evaluation

tt = np.linspace(0, 50_000, 101)   # tourist presence axis
ee = np.linspace(0, 50_000, 101)   # excursionist presence axis

result = Evaluation(scenario).evaluate(
    ensemble=ensemble,
    parameters={PV_tourists: tt, PV_excursionists: ee},
)
# result[c.usage] has shape (tt.size, ee.size, S)
```

### Step 4 — Sustainability field

For each scenario and each grid point, every constraint produces a
*satisfaction mask* — `1.0` where usage ≤ capacity, `0.0` otherwise (or
the analytic survival probability when the capacity is itself a
distribution).  Marginalising the mask over the scenario axis with the
ensemble weights yields, per grid point, the **probability that the
constraint is satisfied** under the weighted scenario population.
Multiplying the per-constraint probabilities gives the joint
*sustainability field* over the grid:

```python
from civic_digital_twins.dt_model import DistributionIndex

field = np.ones((tt.size, ee.size))
for c in model.constraints:
    usage = np.broadcast_to(result[c.usage], result.full_shape)
    if isinstance(c.capacity, DistributionIndex):
        mask = 1.0 - c.capacity.frozen_distribution.cdf(usage)  # P(usage ≤ capacity)
    else:
        cap = np.broadcast_to(result[c.capacity], result.full_shape)
        mask = (usage <= cap).astype(float)
    field *= np.tensordot(mask, result.weights, axes=([-1], [0]))

# field[i, j] ∈ [0, 1] — joint sustainability score at (tt[i], ee[j])
```

The product across constraints assumes per-constraint independence given
the scenario; if a domain needs joint constraints, it can build a single
combined mask before marginalising instead.

## Design Rationale

### Why a single `Model` class?

Earlier versions had separate `AbstractModel` and `InstantiatedModel`
classes.  The distinction is now expressed through `abstract_indexes()`
and `is_instantiated()`, and the concrete-value binding is done at the
`Evaluation` call site via weighted scenarios.  This eliminates
mutation-based model instantiation and makes the data flow explicit.

The three-level access model (`inputs` / `outputs` / `expose`) was added
in v0.8.0 to make the inter-model data-flow contract explicit.  The
original flat-list `indexes=` constructor API was removed in v0.11.0;
`inputs` / `outputs` / `expose` are now the sole way to declare a
model's indexes.

### Why `ModelVariant` rather than subclassing?

A subclass would fix the implementation at class-definition time.
`ModelVariant` lets the same parent model choose among pre-constructed
instances at construction time — the selector is a plain string.  This
keeps variant switching visible at the call site and avoids deep
inheritance hierarchies.

### Why a structural `AxisEnsemble` Protocol?

Making `AxisEnsemble` a structural `Protocol` (rather than a base class)
means that any class exposing `ensemble_axes`, `ensemble_weights`, and
`assignments()` satisfies the contract without inheritance.
`DistributionEnsemble`, `PartitionedEnsemble`, and domain-specific
ensemble classes (e.g. `CrossProductEnsemble`) all work transparently.

### Why `GenericIndex.__hash__` is identity-based

`GenericIndex.__eq__` returns a `graph.Node` (lazy evaluation) rather
than `bool`.  This is intentional — it allows writing formulas such as
`graph.piecewise((expr, cv == "good"), …)`.  But it means `__hash__`
must not call `__eq__`; identity-based hashing is the standard Python
fallback and is exactly what `graph.Node` itself uses.

### Why domain `Constraint` uses `@dataclass(eq=False)`

The `@dataclass` decorator normally generates `__eq__` (and suppresses
`__hash__`).  Since `Constraint` objects are used as dict keys in the
domain field computation, `@dataclass(eq=False)` suppresses the
generated `__eq__` and preserves the identity-based `__hash__` inherited
from `object`.

## Appendix

### Glossary

**Abstract index**: an `Index` whose `value` is `None` or a
`Distribution`; it needs an external value before the model can be
evaluated.

**Concrete index**: an `Index` whose `value` is a scalar constant or a
`graph.Node` formula; it can be evaluated without external input.

**Axis**: a named dimension with a role: DOMAIN (the dimensions of the
modelled world: time, zones, entities), PARAMETER (a grid sweep, see *Grid
mode*) or ENSEMBLE (the ensemble's samples).  Two axes are the same axis
when name and role match.  See [Axes](#axes).

**AxisEnsemble**: the canonical batched ensemble protocol.  Exposes named
ENSEMBLE `Axis` objects, per-axis weight vectors, and a batched
`assignments()` mapping.  `DistributionEnsemble`, `PartitionedEnsemble`
and `CrossProductEnsemble` implement this protocol.

**AxisLayout**: maps each semantic `Axis` to its numpy dimension position
and size in a result array, enforcing the canonical
`(*PARAMETER, *ENSEMBLE, *DOMAIN)` dimension ordering.  Exposed as
`EvaluationResult.layout`; the single source of truth for axis layout
consumed by `Evaluation`, `EvaluationHandle`'s merge logic, and
`ModelEvaluator` resume serialization.

**DomainAxis**: a DOMAIN `Axis` carrying a domain type (`SetType`,
`SequenceType`, `TimeType`, `SpaceType`), which gates the per-axis
operators and may declare the axis's length and, for a `SetType`, the
labels of its members.  See [Axes](#axes).

**Ensemble**: a structural `Protocol` for iterables that yield
`WeightedScenario` tuples.  Used as a common type for ensemble
generators; not directly accepted by `evaluate()`, which requires an
`AxisEnsemble`.

**Expose**: optional inner `@dataclass` on a `Model` subclass that
holds inspectable but non-contractual intermediate indexes.  `Expose`
fields are intended for debugging and visualisation only; they MUST NOT
be used to wire indexes between models.

**Grid mode**: the `parameters=` keyword of `Evaluation.evaluate`; sweeps
PARAMETER indexes over a dense grid while the ensemble provides the
ENSEMBLE abstract index values.

**InputsContractError**: a `ModelContractError` raised when a
`GenericIndex` constructor parameter is absent from the declared
`Inputs` dataclass; a hard error naming the offending parameter.

**Inputs**: inner `@dataclass` on a `Model` subclass that declares the
model's contractual constructor inputs (i.e., the `GenericIndex`
instances passed in from outside).

**Instantiated model**: a model in which `is_instantiated()` returns
`True` — all indexes are concrete.

**LabeledArray**: the array returned by `EvaluationResult.expected()`,
`samples()` and `probabilities()`, carrying its `Axis` objects: selection
by position (`isel`) or by label (`sel`), `transpose`, and conversion with
`to_xarray()`.  See [Reading results](#reading-results).

**Marginalize**: contract all ENSEMBLE axes by computing the weighted
average over each ENSEMBLE dimension using the factorized per-axis weights.
Result shape is `(*PARAMETER, *DOMAIN)`.

**ModelVariant**: a transparent proxy that selects among pre-constructed
`Model` instances sharing the same I/O contract (`Inputs` / `Outputs`
field names).  The active instance is chosen by a plain string
`selector` at construction time, or at evaluation time by a
`CategoricalIndex` or graph node (runtime dispatch).  See
[ModelVariant](#modelvariant).

**Outputs**: inner `@dataclass` on a `Model` subclass that declares the
model's contractual outputs — the indexes that downstream models or the
evaluation layer may read.

**Scenario**: a what-if wrapper around a `Model` (or `ModelVariant`)
carrying optional value overrides.  The canonical first argument to every
ensemble class and to `Evaluation`.  See [Scenario](#scenario).

**Domain modeling pattern**: the pattern of subclassing `Model` with
`Inputs` / `Outputs` dataclasses and composing core index types
(`CategoricalIndex`, `ConditionalDistributionIndex`, etc.) to add domain
semantics without modifying the core library.  See
[Domain Modeling Pattern](#domain-modeling-pattern).

**Shape class**: an `Index` subclass declared with the `axes=` class
keyword, e.g. `class ZoneTimeIndex(Index, axes=(ZONE, TIME_AXIS))`; its
instances and variants carry those axes, and contract fields annotated with
it are checked by axes.  See [Shape classes](#shape-classes).

**WeightedScenario**: `tuple[float, dict[GenericIndex, Any]]` — a
probability weight paired with an assignment dict.  Used by the `Ensemble`
protocol; not directly accepted by `evaluate()`, which requires an
`AxisEnsemble`.
