<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `docs/network-axes.md` — a tutorial on defining axes, built on a road
  network: node and edge axis types and a network object that declares both
  axes, axes declared once and built from the data, shape classes, the
  structure of the network as constants and its state as inputs, `take`
  from nodes to edges, `group_sum` from edges to nodes, a shortest-path
  function with an axis signature that receives the topology as arguments,
  what-if scenarios, an origin–destination matrix with `replace_axis`,
  results by label. Its snippets run in `examples/doc/doc_network_axes.py`.

## [0.13.0] - 2026-12-10

### Upgrading from 0.12.0

The breaking changes, by what they affect; each is described under Changed.

- **Reductions and per-axis operators** over a value constant along the axis
  (a constant, or a value added with `.broadcast()`) range over the axis's
  full length: the sum of a constant 10 over an axis of length 4 is 40
  (*Axis lengths*).
- **Axes without a length** raise at evaluation: declare `length=` or
  `labels=` on an axis reached only through `.broadcast()` or a function's
  output axes (*Axis lengths*).
- **Array values** need `axes=` with one axis per dimension, and a size of 1
  or the axis's length along each (*Axis lengths*).
- **Same-name axes with different types** merge by refinement or raise;
  contract fields reject values whose axes are less specifically typed than
  the field's (*Same-name axes*).
- **`shift`, `roll`, `diff` and `cumulative`** raise on an axis typed
  `SetType`, whose members have no order (*Axis types*).
- **Axis types** (`SetType`, `SequenceType`, `TimeType`, `SpaceType`) are
  immutable, and subclasses must be frozen dataclasses (*Axis types*).
- **Functions declaring `input_axes`/`output_axes`** receive and return
  their declared axes last, in the declared order, and address them from the
  end (`axis=-1`); their results are checked (*Function axis signatures*).
- **Shape classes given an explicit `axes=`** must list the class's axes
  (*Shape classes*).
- **`CrossProductEnsemble`** enumerates every categorical by default; `str`
  and `list[str]` overrides of a categorical condition its ancestors;
  `DistributionEnsemble` and `PartitionedEnsemble` raise when the scenario
  fixes a categorical whose parent they sample (*Categorical ensembles*).

The APIs replaced in this release keep working with a `DeprecationWarning`
(see Deprecated); Python 3.12 emits a `FutureWarning`.

### Added

**Axis lengths**

- Every domain type declares an optional `length` and optional `labels`:
  `SetType(length=, labels=)`, `SequenceType(length=, labels=)`,
  `TimeType(length=, labels=)`, and
  `SpaceType(spacing, boundary, length=, labels=)`. `labels` names the
  positions of the axis, in order (distinct, non-empty strings), and sets
  its length; results can be selected by label on such an axis (see
  *Result readers*). On an ordered axis, `shift`, `roll`, `diff` and
  `cumulative` move values between positions and the labels stay in place.
  Arrays carrying an axis with a declared length must have that size or 1
  along it.
- **One length per axis per evaluation**, resolved before the evaluation
  runs: the axis's declared length, otherwise the common size of the values
  carrying it (other than 1), otherwise 1. `executor.State.domain_extents`
  holds the lengths, in the order of `State.domain_axes`.
- **DOMAIN axes of length 0** — an entity axis with no entities:
  `SequenceType(length=0)`, `SetType(labels=())`, or values of size 0.
  `AxisLayout` accepts size 0 for DOMAIN axes (PARAMETER and ENSEMBLE axes
  keep a positive size). Over an empty axis, `sum` and `count_nonzero` give
  0, `prod` 1, `any` `False`, `all` `True`; `mean`, `std`, `var` and `median`
  give NaN with NumPy's warning; `min`, `max` and `quantile` raise
  `ValueError` naming the node and the axis; shape-preserving operators give
  an empty result.

**Axis types**

- `SetType`, `SequenceType`, `TimeType` and `SpaceType` are frozen
  dataclasses, and a library can subclass them with
  `@dataclasses.dataclass(frozen=True)`, adding fields (`None` meaning
  unspecified), e.g. a set type carrying the network its members belong to.
  Same-name declarations unify (see *Same-name axes* under Changed): the
  result is of the more specific class, and each field, added ones
  included, is unified on its own — an unspecified field takes the other
  side's value, two values must be equal. The result is one of the
  declarations or a new instance built with `dataclasses.replace`, and, with
  single inheritance, does not depend on the order of the declarations,
  however many meet. Creating an instance of a subclass not declared as a
  dataclass, or redeclaring a constructor field of a base class with
  `init=False`, raises `TypeError`.

**Shape classes**

- An `Index` subclass fixes its axes with the `axes=` class keyword, and
  its variants inherit them:
  `class ZoneTimeIndex(Index, axes=(ZONE, TIME_AXIS)): ...`,
  `class ConstZoneTimeIndex(ConstIndex, ZoneTimeIndex): ...`,
  `class DistributionZoneTimeIndex(DistributionIndex, ZoneTimeIndex): ...`.
  Instances take the class's axes when `axes=` is not passed (a
  `DistributionIndex` variant still takes `shape=`). Pyright accepts each
  variant in a field annotated with the shape class, which the run-time
  contract check verifies by axes, as for `TimeseriesIndex`.
- `Annotated[Index, Axes(...)]` declares a field's axes inline, checked like
  a shape-class field, also as the element type of a `list[...]` or
  `dict[str, ...]` field. `Annotated[ConstIndex, Axes(...)]` and
  `Annotated[DistributionIndex, Axes(...)]` also fix the kind of index.
  `Axes` is exported from `civic_digital_twins.dt_model`.

**Result readers**

- `EvaluationResult.expected(index, axes=None)` — the expected value over
  the ensemble, as a `LabeledArray` over the PARAMETER axes and the DOMAIN
  axes `index` carries. `EvaluationResult.samples(index, axes=None)` — the
  ensemble's samples, as a `LabeledArray` that also keeps the ENSEMBLE axes;
  their weights are `factorized_weights`. Both return every axis at the
  evaluation's full size (a value constant along an axis is repeated along
  it, a deterministic index along the ENSEMBLE axes), as a read-only view.
  `axes=` gives the result's axes in the order wanted, by object or by name.
- `LabeledArray`: `.axes` (the `Axis` objects) and `.sizes`; `.isel()`
  selects by position (Python or NumPy integers, slices); `.sel()` selects by
  label or by a list of labels (kept in the given order; lists on several
  axes cross); `.transpose(*axes)` changes the order of the axes, across
  roles; `.labels` gives the labels of the labelled axes, which `.to_xarray()`
  passes as coordinates. The constructor accepts an `AxisLayout` or any
  `(axis, size)` pairs; `.layout` is available while the axes are grouped by
  role.

**Categorical ensembles**

- `CategoricalSamplingWarning` — a `UserWarning` subclass, exported from
  `civic_digital_twins.dt_model`, emitted once per categorical that
  `CrossProductEnsemble` samples instead of enumerating, naming it, its
  number of outcomes and the limit. Filter it with
  `warnings.filterwarnings("ignore", category=CategoricalSamplingWarning)`.
- A `ConditionalCategoricalIndex` accepts `list[str]` overrides (a set of
  allowed outcomes) and `dict[str, float]` overrides (new probabilities, the
  same under every outcome of its parents), like a `CategoricalIndex`.
- `EvaluationResult.probabilities(by=...)` and `EvaluationResult.expected(idx, by=...)`
  read a result by categorical outcome: the joint probabilities of the
  outcomes of the categoricals in `by`, and the expected value of `idx` given
  them, with the weights renormalised and the other categoricals
  marginalised. Each categorical gives a DOMAIN axis named after it and
  labelled with its support (`.sel(weather="rainy")`). An outcome without
  samples has probability 0 and expected value NaN. Exact for
  `CrossProductEnsemble`, estimates for sampling ensembles.

**Moving a value between axes**

- `replace_axis(old, new)` and `replace_axes({old: new, ...})` on
  `GenericIndex` and `graph.Node` — the same value carried by other DOMAIN
  axes, so that code written over different axes for one dimension (a
  model's `local_time`, a library's `time`) can exchange values. The axis on
  the result is the target refined with what the source declares
  (`axes.replaced_axis`); all pairs apply at once, so `{a: b, b: a}` swaps
  two axes. The value must carry every source, and no target that is not
  also a source; types must merge by refinement. A source and its target
  have one length in an evaluation: either takes the other's when it has
  none. The graph node is `graph.replace_axes`; the NumPy backend evaluates
  it as a transposed view (`kernels.replace_axes`).

**Per-entity lookup and group sums**

- `take(codes, axis)` on `GenericIndex` and `graph.Node`, and
  `graph.take(table, codes, axis)` — reads a table over a category axis at
  each entity's category: `table.take(codes, axis=CATEGORY)`, with `table`
  over `CATEGORY` and `codes` over `ENTITY`, gives one value per entity: the
  table's value at that entity's category. As `numpy.take`, the result carries
  the table's axes with `axis` replaced by the axes of the codes. On an axis
  with labels the codes are labels, otherwise integer positions; the labels
  are the evaluation's, so the table may carry the axis generic. Unknown
  labels and positions outside the axis raise `ValueError`: constant codes
  when `take` is called, as far as the evaluation cannot change them, and
  every code when evaluated. The graph node is `graph.take`; the NumPy backend
  evaluates it with `np.take_along_axis` (`kernels.take`).
- `group_sum(codes, axis, over=...)` on `GenericIndex` and `graph.Node`, and
  `graph.group_sum(values, codes, axis, over=...)` — adds up each entity's
  value into the member of `axis` its code names:
  `flow.group_sum(target, axis=NODE)`, with `flow` over `(EDGE, MODE)` and
  `target` over `EDGE`, gives the inflow of each node over `(NODE, MODE)`.
  A member no code names gets 0. `over=` lists the axes of the codes to add
  up along, and may be omitted when the codes carry one DOMAIN axis. The
  length and the labels of `axis` are the evaluation's, so a model may pass
  the axis generic (`SetType()`) while its input data declares the labels.
  Codes follow the rules of `take`. The graph node is `graph.group_sum`;
  the NumPy backend evaluates it with `np.add.at` (`kernels.group_sum`).
- `graph.positions(axis)` — the position of each member of `axis`, 0 to
  n-1, at the length the evaluation gives the axis:
  `graph.positions(NODE).take(codes, axis=NODE)` turns label codes into
  positions, for a function that addresses members by position.

**Other additions**

- `axes.refine_axis(first, second)` — merges two same-name axes into the one
  carrying both type declarations (see *Same-name axes* under Changed).
  Domain types and boundary conditions compare and hash by value.
- `numpy_ast.graph_node_to_numpy_code(..., domain_extents=)` — with the
  evaluation's lengths, the generated code expands operands as the executor
  does (`kernels.expand_to_extent`), so `DTMODEL_ENGINE_FLAGS=trace` output
  replays to the printed values.
- `engine.frontend.graph.FunctionSignature`, `function_call.signature` and
  `function_call.signature_of(input_axes, output_axes)` — the complete axis
  signature of a call (see *Function axis signatures* under Changed).
  `kernels.to_signature` and `kernels.from_signature` lay out a function's
  arguments and result; `numpy_ast.graph_node_to_numpy_code(..., signature=)`
  renders them, so trace output replays a signed function as the executor
  calls it.
- The public `graph` module exports `minimum`, `logical_and`, `logical_or`,
  `logical_xor`, `logical_not`, `sqrt`, `abs`, `sign`, `floor`, `ceil` and
  `round`, mirroring NumPy:
  `graph.minimum(graph.maximum(x, 0.0), 1.0)` clamps `x` to `[0, 1]`.
  Element-wise operations and `where` accept scalar operands for Pyright
  as well as at run time.

### Changed

**Axis lengths**

- **Breaking:** reductions (`sum`, `mean`, … `quantile`) and per-axis
  operators (`shift`, `roll`, `cumulative`, `diff`, `gradient`, `laplacian`)
  range over the axis's full length, including where a value is stored with
  size 1 along it — a constant, or a value added to the axis with
  `.broadcast()`. The sum of a constant 10 over an axis of length 4 is 40,
  where 0.12.0 gave 10; its cumulative sum is `[10, 20, 30, 40]`. Results of
  `sum`, `prod`, `count_nonzero`, `cumulative`, `shift`, `diff`, `gradient`
  and `laplacian` on such values change without an error; `mean`, `std`,
  `var`, `median`, `min`, `max` and `quantile` of a constant, and its `roll`,
  are unchanged.
- **Breaking:** an axis with no length — reached only through `.broadcast()`
  or a function's declared output axes, with no declared length — raises
  `ValueError` at evaluation, suggesting `length=` or `labels=`; 0.12.0
  evaluated it at size 1. Values carrying one axis with different sizes
  (other than 1) raise `ValueError` naming the values and their sizes.
- **Breaking:** an array value (`Index`, `ConstIndex`, shaped
  `DistributionIndex`, `Scenario` overrides) needs `axes=` with one axis per
  dimension, and its size along each axis must be 1 or the axis's declared
  length. `ValueError` otherwise, naming the index, the axes and the shape;
  0.12.0 accepted an array without `axes=` as a scalar-shaped value, and
  reported a rank mismatch as an unrelated `zip()` error.

**Same-name axes**

- **Breaking:** axes with the same name and role, declared with different
  types, merge by refinement wherever they meet (operands of a formula, an
  operator's axis argument, `.broadcast()`, the axes of an evaluation): an
  untyped axis takes the other's type; two types must be of the same class,
  or one a subclass of the other, and agree on every field both declare,
  `length` and `labels` declared on one side applying to both. The merged
  type is of the more specific class: `SequenceType(length=24)` and
  `TimeType()` give `TimeType(length=24)`, so a contract declaring a
  `SequenceType` axis accepts a `TimeType` value. Types of unrelated classes
  (`SetType` and `SequenceType`, `TimeType` and `SpaceType`) conflict. An
  evaluation merges every declaration the model makes of each axis it
  evaluates, also when it evaluates only some of the outputs.
  Conflicting types raise `ValueError` naming the
  axis and both types. The merge does not depend on operand order; in 0.12.0
  one of the types was kept, depending on the order of the operands.
- **Breaking:** an `Inputs`/`Outputs`/`Expose` field whose `FIXED_AXES` is
  more specifically typed than the value's axes rejects the value: for
  example, a value over a plain `Axis("time", DOMAIN)` in a
  `TimeseriesIndex` field. A value more specific than the contract is
  accepted.
- A formula's `axes=` more specific than the formula (e.g. labels on an axis
  the formula carries untyped) is attached to the formula through
  `broadcast_to`, so its value carries the declared type.

**Axis types**

- **Breaking:** `shift`, `roll`, `diff` and `cumulative` raise `ValueError`
  on an axis typed `SetType` (or a subclass), whose members have no order:
  they follow the order of the positions along the axis. Untyped axes and
  the `SequenceType` family (`TimeType`, `SpaceType`) are ordered. In 0.12.0
  they ran on any axis.
- **Breaking:** `SetType`, `SequenceType`, `TimeType` and `SpaceType`
  instances are immutable: assigning an attribute raises
  `dataclasses.FrozenInstanceError`.

**Function axis signatures**

- **Breaking:** a function declaring `input_axes`/`output_axes`
  (`NumpyBackend.adapt`) receives each argument with the parameter and
  ensemble dimensions first, then the argument's declared axes in the
  declared order, each at the axis's full length, without the other DOMAIN
  axes; it returns the leading dimensions followed by `output_axes` in the
  declared order, and the executor places the result in the evaluation's
  layout. In 0.12.0 it received each argument in the evaluation's layout, with
  the DOMAIN axes sorted by name and size 1 along the axes the argument does
  not carry. A signed function addresses its declared axes from the end
  (`axis=-1`, `v[..., 0]`).
- **Breaking:** each argument must carry the axes its `input_axes` entry
  lists, in any order, with compatible types; 0.12.0 required the same order.
  A partial declaration is completed only where there is one way to do it:
  `input_axes` alone when every entry lists the same axes in the same order,
  `output_axes` alone when no argument carries more than one axis. Otherwise
  `ValueError` asks for the missing half.
- **Breaking:** the signature of the functor supplied at evaluation applies.
  If the call was also built with `functor=`, the two must be equal; a
  signature declared only at evaluation must not add output axes to the
  call's. `ValueError` otherwise, naming the function.
- **Breaking:** every function result is checked against the evaluation's
  layout. Dimensions before the DOMAIN axes that do not broadcast to the
  arguments', or a size other than 1 or the axis's length (or other than 1
  along an axis the call does not carry), raise `InvalidFunctionResult`
  naming the function and the axis. `InvalidFunctionResult`
  (`engine.numpybackend.executor`) is a `ValueError`.

**Shape classes**

- **Breaking:** an index of a class carrying `FIXED_AXES` (e.g. one built
  by `named_shape`) given an explicit `axes=` must list the class's axes, in
  any order; other axes raise `ValueError`. A `named_shape` class in 0.12.0
  used the explicit axes. A class combining two shape classes with
  different axes, or redeclaring its base's axes as others, raises
  `TypeError`.
- The `DistributionIndex` variant built by `named_shape` is a subclass of
  the plain shape class, like the `ConstIndex` variant.

**Result readers**

- `EvaluationResult.layout_of(index)` describes the `LabeledArray` returned
  by `expected(index)`, each axis at the evaluation's full size.
- `LabeledArray`'s `repr` shows the axis names as `axes=`.

**Categorical ensembles**

- **Breaking:** `CrossProductEnsemble`'s `max_categorical_size` defaults to
  `None`: every categorical is enumerated, with exact branch weights, whatever
  its number of outcomes. A categorical with more than 20 outcomes, sampled
  by default in 0.12.0, is enumerated: the ensemble is larger and its
  results do not depend on the seed. `max_categorical_size=n` is a limit on
  each categorical separately: those with more than `n` outcomes are sampled
  (`n` draws), each with a `CategoricalSamplingWarning`, the others are still
  enumerated; a value below 1 raises `ValueError`.
- **Breaking:** a `str` or `list[str]` override of a categorical is evidence:
  the scenario's distribution is the model's conditioned on it, and every
  categorical is updated by Bayes' rule. Fixing or restricting a
  `ConditionalCategoricalIndex` changes the probabilities of its ancestors:
  with `P(rainy | july) = 0.3` and `P(rainy | august) = 0.2`, fixing the
  weather to `"rainy"` gives `P(july) = 0.6` instead of the prior 0.5. A
  `dict[str, float]` override is a model change, applied before
  conditioning. Overrides of categoricals without parents behave as before.
- **Breaking:** a `list[str]` override that repeats an outcome raises
  `ValueError`.
- **Breaking:** `DistributionEnsemble` and `PartitionedEnsemble` raise
  `ValueError` when the scenario fixes a `ConditionalCategoricalIndex` whose
  parent they sample: they sample each index independently and cannot
  condition the parent on it. Use `CrossProductEnsemble`, or make the parent
  a parameter axis.
- `CrossProductEnsemble` enumerates a categorical fixed to one outcome, so it
  appears in `assignments()`. A fixed categorical whose parent is a
  parameter axis of the scenario keeps its value; if it also depends on an
  enumerated categorical, `CrossProductEnsemble` raises `ValueError`, since
  conditioning would need different weights for each parameter value.

**Python versions**

- Python 3.15 is supported and tested, alongside 3.12, 3.13 and 3.14. The
  lock file pins versions with Python 3.15 wheels: numpy 2.5.5, scipy
  1.18.1, pandas 3.1.2, matplotlib 3.11.2 (with contourpy 1.4.0 and
  kiwisolver 1.5.1), and Pillow 13.0.0.

### Deprecated

- Python 3.12 — importing `civic_digital_twins` on Python 3.12 emits a
  `FutureWarning`; support will be removed in a future milestone. Upgrade to
  Python 3.13 or later.
- `named_shape(prefix, axes)` — declare the shape classes directly (see
  *Shape classes* under Added), which Pyright can check. Emits
  `DeprecationWarning` and will be removed in a future milestone.
- `EvaluationResult.expected_value(index)` — use `expected(index).values`
  instead.  `expected_value()` returns the array at the size it is stored, so
  `expected(index).values` can be larger along the axes a value is constant
  on (e.g. `(24, 3)` instead of `(1, 3)`).  Emits `DeprecationWarning` and will be removed in a future milestone.
- `EvaluationResult.labeled(index)` — use `expected(index)` instead.  Emits
  `DeprecationWarning` and will be removed in a future milestone.
- `LabeledArray.dims` — use `LabeledArray.axes` instead (`[ax.name for ax in
  la.axes]` for the names).  Emits `DeprecationWarning` and will be removed
  in a future milestone.
- Selecting by position through `LabeledArray.sel()` (an integer or a slice)
  — use `LabeledArray.isel()` instead.  Emits `DeprecationWarning`; once
  removed, in a future milestone, `sel()` selects by label only.

### Fixed

- `EvaluationResult.labeled()` (deprecated for `expected()`) on an output
  whose axis comes only from `.broadcast()` returned a value whose shape
  disagreed with `layout_of()`, and raised; `expected()` reads it at the
  axis's full length.
- Selecting a `LabeledArray` with a NumPy integer (e.g. the result of
  `np.argmax`) failed with an unrelated `zip()` error; `isel()` (and the
  deprecated positional `sel()`) accept NumPy integers.
- `numpy_ast` rendered `project_using_quantile` as `np.quantile(q, x, ...)`,
  computing the quantile of the scalar `q`; it renders `np.quantile(x, q, ...)`.
- A function result that did not fit the evaluation's layout raised
  `AssertionError` after the evaluation, and under `python -O` the evaluation
  completed with the wrong axis length; it raises `InvalidFunctionResult`
  when the function returns.
- `AxesInferenceWarning` checked only the outermost node of a formula:
  `Index("x", graph.exp(a * b))` or `Index("x", (a * b) + 1)` did not warn
  about the outer product. Every node of the formula is checked, down to the
  indexes it uses, including an outer product that a reduction removes
  again (`(a * b).sum(axis=B)`): declare `axes=` on the result to state it.
  An unsigned `function_call` inside a formula also warns.
- Pyright rejected frozen scipy distributions as a `Distribution`, e.g. in
  `Scenario(model, overrides={x: stats.norm(loc=2.0, scale=0.1)})`. The
  `Distribution` protocol lists `rvs(size=None, random_state=None)`,
  `cdf(x)`, `mean()` and `std()`, which frozen scipy distributions satisfy.
- Fixing a categorical in a `Scenario` broke `CrossProductEnsemble` or
  `sample_across`: a fixed parent of a `ConditionalCategoricalIndex` raised
  `KeyError`, `draw_batch` raised `KeyError` for a fixed parent of a
  `ConditionalDistributionIndex`, and `sample_across` did not find fixed
  categoricals. The ensemble enumerates them, and a parent it can neither
  enumerate nor sample (a parameter axis) raises `ValueError` naming it.
- `DistributionEnsemble` (including its iteration interface) and
  `PartitionedEnsemble` sampled a `CategoricalIndex` from the model's
  probabilities, ignoring the scenario's `dict` and `list` overrides; they
  sample from the scenario's.
- Merging two declarations of an axis typed with a `SetType` subclass, one
  without a length and one with, raised a bare `AssertionError`, and a
  `SequenceType` or `SpaceType` subclass lost its added state; declarations
  unify field by field (see *Axis types* under Added).
- An index or array node whose `axes=` listed an axis twice
  (`Index("m", np.ones((4, 4)), axes=(NODE, NODE))`) was accepted, and its
  evaluation failed with an unrelated NumPy error. It raises `ValueError`
  at construction, naming the axis and pointing to `replace_axis`
  (`axes.validate_distinct_axes`).

## [0.12.0] - 2026-09-23

### Added

**Multi-domain axes**

- `DomainAxis` — an `Axis` carrying a static domain `type` from the new
  `DomainType` lattice (`SetType` ⊂ `SequenceType` ⊂ `TimeType`/`SpaceType`).
  `type` is metadata only: axis identity stays `(name, role)`, so a typed axis
  still compares and hashes equal to a plain `Axis` with the same name and
  role (serialization round-trips unaffected).  `TIME_AXIS` is now
  `DomainAxis("time", type=TimeType())`.
- `graph.array_placeholder` / `graph.array_constant` — generic
  domain-carrying graph nodes that mint their declared `output_axes`.  Until
  now only `timeseries_placeholder`/`timeseries_constant` minted an axis, and
  always `TIME_AXIS`; a non-time DOMAIN axis was not constructible.
- `Index` and `ConstIndex` accept an optional `axes=` tuple of DOMAIN axes,
  making them domain-carrying:
  `Index("field", arr, axes=(x, y))`, `ConstIndex("field", arr, axes=(x, y))`.
  Per-axis sizes are deduced by zipping `axes` against the array's shape, so
  the array's rank must match the number of axes.  `Index.axes`,
  `Index.sizes`, and `ConstIndex.sizes` are new read-only accessors.
  `Index` is now documented as *any* index, scalar or domain-carrying — its
  shape is **declared** via `axes=` when the value is injected (concrete or
  placeholder) and **derived** from the graph when the value is a formula.
- `NumpyBackend.adapt(fn, output_axes=..., input_axes=...)` — an optional
  declared axis signature for a user-defined function, surfaced as the new
  `Functor.output_axes`/`Functor.input_axes` attributes.  Pass the bound
  functor to `graph.function_call(..., functor=...)` to use it: `output_axes`
  replaces that node's conservative axis-union inference (which over-estimates
  whenever the function reduces an axis), and `input_axes` is verified against
  the actual arguments, so a shape mismatch raises `ValueError` at graph-build
  time instead of surfacing at evaluation.  `graph.function_call` also gains
  `has_declared_output_axes`, and `graph.HasAxisSignature` is the structural
  protocol the `functor=` argument accepts.
- `axes.domain_axis_position(domain_axes, axis)` — maps a named DOMAIN axis to
  its numpy dimension.  CDT lays arrays out as `(*PARAMETER, *ENSEMBLE,
  *DOMAIN)`, so DOMAIN axes are trailing and the index is returned as a
  *negative* offset, which stays valid whatever leading dimensions an array
  carries mid-evaluation (arrays are right-aligned by broadcasting and are not
  padded to a uniform rank until after execution).
- `executor.State.domain_axes` — the DOMAIN axes an evaluation carries, in
  canonical layout order; defaults to `()`.  Projections now resolve their
  *named* axis against it instead of hard-coding numpy axis `-1`, so a model
  can reduce along a non-time DOMAIN axis, and one carrying several reduces
  the dimension its axis actually names.  Reducing an axis the evaluation does
  not carry raises `UnsupportedOperation` rather than silently reducing the
  wrong dimension.  `numpy_ast.graph_node_to_ast_stmt` and
  `graph_node_to_numpy_code` take a matching `domain_axes=` keyword, so the
  generated debug source agrees with what the executor does.  Constructing a
  `State` directly to evaluate a time-carrying node (a reduction, or an
  `array_constant`/`array_placeholder` leaf) requires passing
  `domain_axes=(TIME_AXIS,)` explicitly; values already present in
  `State.values` are unaffected, since they never go through domain-axis
  alignment.
- **Models can now carry several DOMAIN axes end to end.** A model built from
  `Index`/`ConstIndex` with `axes=(x, y)` evaluates, reduces, and reports a
  result layout naming every dimension — previously such a model could be
  constructed but not evaluated (a non-time array node had no executor
  evaluator, and the pipeline reserved at most one trailing DOMAIN dimension).
  Reductions target the axis they *name* rather than the last dimension, and
  `Scenario` accepts an override for a domain-carrying index as an ndarray
  whose rank matches its declared axes.
- `executor.align_to_domain_block(arr, node_axes, domain_axes)` — pads a value
  to the evaluation's full DOMAIN block (size 1 for axes it does not carry) and
  permutes the axes it does carry into canonical order.  Needed because numpy
  right-aligns operands: without it an `(x,)`-shaped value in an `(x, y)` model
  would broadcast onto `y`.  Only leaves need aligning; broadcasting then
  preserves positions for every computed node.
- `AxesInferenceWarning` (a `UserWarning`) — raised when an undeclared
  formula-backed index has inferred axes that are unlikely to be intended:
  an outer product emerging from operands with *disjoint* axes
  (`a:(time,) * b:(space,)` → `(time, space)`, over `BinaryOp`, `where`, and
  multi-clause nodes), or an unsigned `function_call` whose union may
  over-estimate.  Broadcasting a scalar, or combining operands that already
  share the result's axes, does not trigger it.  Declaring `axes=` states the
  intent and silences the warning; so does filtering the category.
- `EvaluationResult.layout_of(index)` — the `AxisLayout` of the array
  `expected_value(index)` returns, mirroring `result.layout` (which describes
  the *raw*, pre-marginalization array).  With several DOMAIN axes, position
  alone no longer identifies a dimension after ENSEMBLE contraction and
  stray-DOMAIN dropping — different outputs of the same model can carry
  different DOMAIN axes and therefore end up with different marginalized
  shapes — so this is how a caller finds out which axis is which.
- `LabeledArray` and `EvaluationResult.labeled(index)` — an optional,
  additive self-describing wrapper pairing `expected_value(index)` with
  `layout_of(index)`: `.dims` (axis names, in order), `.sel(name=...)`
  (integer or slice selection by axis name instead of position), and
  `.to_xarray()` for interop with the xarray ecosystem.  `result[index]` and
  `expected_value(index)` are unaffected and keep returning plain
  `np.ndarray`.  `xarray` is not a dependency of this library — `.to_xarray()`
  imports it lazily and raises `ImportError` if it is not installed.
- **`FIXED_AXES`** — a `ClassVar[tuple[Axis, ...]]` convention for `Index`/
  `ConstIndex` subclasses that fix a shape (`TimeseriesIndex` is the first,
  refactored, instance: `FIXED_AXES = (TIME_AXIS,)`).  An `Inputs`/
  `Outputs`/`Expose` field annotated with such a class (or a `list[...]`/
  `dict[str, ...]` of one) is now verified at construction time: the actual
  value's `output_axes` must match `FIXED_AXES`, raising `ValueError`
  otherwise.  A plain `Index`/`ConstIndex`/`GenericIndex` annotation stays
  unchecked, exactly as before.  The check is structural, never `isinstance`
  — a value built by an unrelated class satisfies the annotation as long as
  its `output_axes` matches, which is what lets independently-authored
  components interoperate around the same shape without sharing a class
  hierarchy for it.
- **Domain-typed operator vocabulary.** `GenericIndex` gains `shift`,
  `roll`, `diff`, and `cumulative` (gated by `SequenceType`, the type any
  untyped DOMAIN axis behaves as) and `gradient`/`laplacian` (gated by
  `SpaceType`, checked via `isinstance(axis.type, SpaceType)`, since axis
  capability is a genuine type lattice). `shift`/`roll` are two explicit
  methods reading no axis metadata — matching xarray's own `shift` (fill, a
  plain `fill_value`) vs. `roll` (circular) split. `diff` composes as
  `self - self.shift(...)`, so it needs no new graph node. `gradient`
  (first derivative) and `laplacian` (sum of second derivatives, isotropic,
  over one or more axes) are both padded finite-difference stencils
  honoring each axis's declared `SpaceType.boundary` at its two ends, via
  shared ghost-padding logic in `numpybackend/kernels.py`. They read their
  axis's `spacing`/`boundary` once at graph-construction
  time and bake the resolved values onto the new
  `graph.shift`/`graph.roll`/`graph.cumulative`/`graph.gradient`/
  `graph.laplacian` nodes — axis `type` is not reliably available at
  evaluation time, since `DomainAxis` equality and hashing deliberately
  exclude it. `numpy_ast`'s debug codegen renders `roll`/`cumulative` as
  direct `np.*` calls and `shift`/`gradient`/`laplacian` (which have no
  single-call NumPy equivalent) as calls to a small local helper, mirroring
  how it already renders user-defined functions as bare-name calls.
- **`BoundaryCondition` vocabulary.** `SpaceType.boundary` is a closed set
  of typed classes — `Constant(value=0.0)` (field value fixed at the
  border; `Dirichlet` is a plain alias for the same class, for callers who
  prefer the PDE-standard term), `Neumann(value=0.0)` (spatial derivative
  fixed at the border; `SpaceType`'s default is `Reflect`, a plain alias
  for the `Neumann(0.0)` singleton, the classical zero-flux/"reflecting"
  case), `Nearest()` (repeats the outermost cell), `Wrap()` (periodic,
  opposite borders connect), and `Linear()` (extends the local linear
  trend). `Constant`, `Dirichlet`, `Neumann`, `Reflect`, `Nearest`, `Wrap`,
  `Linear`, and `BoundaryCondition` are all exported from
  `civic_digital_twins.dt_model`.
- **Shaped `DistributionIndex`.** `DistributionIndex` accepts `axes=`/`shape=`
  (given together) — a domain-shaped grid of independent draws, every cell
  resampled fresh per ensemble sample. Threaded through `DistributionEnsemble`,
  `PartitionedEnsemble`, and `CrossProductEnsemble`'s non-conditional branch
  (`ConditionalDistributionIndex` and `sample_across` remain out of scope —
  the distribution itself varies per replicate there). `named_shape(prefix,
  axes)` generalizes the hand-written `TimeseriesIndex`/`ConstTimeseriesIndex`
  "named shape" recipe (subclass, fix `FIXED_AXES`, thread `axes=` through
  `__init__`) into one call producing all three index kinds at once:
  `{prefix}Index`, `Const{prefix}Index`, `Distribution{prefix}Index`.
- **Axis-taking methods promoted to `graph.Node`.** The 16 axis-taking
  convenience methods (`sum`/`mean`/…/`shift`/`roll`/`cumulative`/`diff`)
  previously existed only on `GenericIndex`; they're now on `graph.Node`
  itself, each requiring `axis` explicitly with no DOMAIN-role defaulting
  (that stays a model-layer convenience). `GenericIndex`'s own methods now
  delegate to `self.node.<method>(resolved_axis)` instead of duplicating the
  `graph.project_using_*` calls.
- **`graph.Node.broadcast(*axes)`** (backed by a new `graph.broadcast_to`
  node) — returns a node considered to also carry each axis in `*axes` it
  doesn't already carry, with implicit size-1 extent there. Needed because
  `axes=` on `Index(...)` only *verifies* a formula's inferred axes rather
  than declaring or overriding them. Purely structural — never touches data;
  the numpy backend evaluates it as a pure passthrough, since every node's
  evaluated array is already padded to the evaluation's full DOMAIN-axis
  block regardless of what `output_axes` declares. `GenericIndex.broadcast(*axes)`
  delegates to the same-named `graph.Node` method.

**Operator vocabulary expansion**

- `graph.sqrt`/`abs`/`minimum`/`modulo`/`floor`/`ceil`/`round`/`sign` — eight
  new math operators, following the existing `exp`/`log`/`maximum` pattern.
- `Index`/`GenericIndex` gain the logical dunders `&`/`|`/`^`/`~`
  (`__and__`/`__rand__`/`__or__`/`__ror__`/`__xor__`/`__rxor__`/`__invert__`),
  mirroring `graph.Node`'s existing ones.

**Construction-time configuration (`@config`)**

- `@config` decorator and a model's `Config` inner class — construction-time,
  non-`Index` data (policy strings, small lookup dicts, selector values) that
  `compute()` needs to pick a formula branch or parametrize a nested
  `ModelVariant`, but that has no business being wrapped as an `Index`. A
  `Config` field is baked in once at construction — never `Scenario`-
  overridable, never swept per ensemble member, never added to
  `self.indexes`. `@config` rejects any field holding a `GenericIndex` (the
  opposite direction from `@inputs`, which requires one), recursing into any
  nested dataclass field at any depth and naming the full nested field path
  in the error. `config=` is type-checked against the declared `Config`
  class at the model boundary, raising `ConfigTypeMismatchError` (sibling of
  `InputsTypeMismatchError`) on mismatch.
- `default_config()` — the same `default_inputs()`/`default_fns()` class-method
  idiom, returning a pre-populated `Config` instance for the reference
  scenario. 

**Typed parameter schema and scenario builder**

- `ParameterMeta` — typed replacement for `ModelEvaluator.input_schema()`'s
  return shape (previously untyped `dict[str, dict[str, Any]]`), giving each
  tunable parameter's kind, default, and (for distribution-backed
  parameters) enough metadata to reconstruct a frozen `scipy.stats`
  distribution. `build_scenario()` is the round-trip counterpart: resolves a
  string-keyed `param_overrides` dict — the shape a frontend submits — into
  a `Scenario`, dispatching on `ParameterMeta.kind`. Lives in
  `simulation/runner.py`, to avoid a circular import back into `scenario.py`.
  `EvaluationConfig` gained `ensemble_seed` (converted to an
  `np.random.Generator` by `ModelEvaluator.make_ensemble()`'s default) and
  `n_samples_per_combo`, read by evaluators that build their own
  `CrossProductEnsemble`.

**Other additions**

- `CategoricalIndex(name, outcomes)` now also accepts a bare `Iterable[str]`
  of outcome keys with no weights, for indexes only ever used where weights
  don't matter (guard conditions, deterministic `parameters=` grid sweeps).
  Such a weight-free index has `.support` but no `.outcomes`: accessing
  `.outcomes` or calling `.sample()` raises `ValueError` rather than
  silently assuming uniform weights.

### Changed

**`ModelVariant` outputs/inputs/expose semantics**

- **Breaking:** `ModelVariant.expose` now returns the field-name
  **intersection** across all declared variants, in both static and runtime
  mode — static mode was previously a full, unchecked passthrough to the
  active variant, so which fields were accessible silently depended on
  which variant happened to be selected.
- **Breaking:** `ModelVariant.inputs` is now a **disjoint union**
  (`dict[str, IOProxy]` keyed by variant), never merged by field name in
  either mode — the previous runtime-mode "first-seen-wins" union could
  silently return one variant's value for a field name that coincidentally
  matched another variant's.
- `ModelVariant.outputs`/`.expose` can now be nested as a bulk field inside a
  parent model's own `@outputs`/`@expose`, matching what already worked for
  a plain `Model`.

- `Node[T]`'s documentation (`dd-cdt-engine.md`, `graph.py`'s module
  docstring, `doc_engine.py`) no longer frames `T` around array dimensions
  (`TimeDimension`/`EnsembleDimension`) — that reads as a second, competing
  shape-typing mechanism now that axes carry shape. `T` names a *quantity
  kind* (a vehicle count, a currency amount); a node's axes are unrelated
  and tracked separately, at runtime, by the axis-labeling machinery.
- **Breaking: removed `graph.timeseries_constant` and
  `graph.timeseries_placeholder`.** They were reduced to thin factory
  functions building an `array_constant` / `array_placeholder` with
  `axes=(TIME_AXIS,)`, and are now gone entirely: construct the generic node
  with `axes=(TIME_AXIS,)` directly. `graph.py` itself no longer imports
  `TIME_AXIS` — the engine frontend carries no axis-specific knowledge. Time
  is one domain axis among several, so shape belongs in `axes` rather than
  in a factory (or class) per shape.
- **Breaking: removed `numpy_ast.DEFAULT_DOMAIN_AXES`.**
  `graph_node_to_ast_stmt` and `graph_node_to_numpy_code`'s `domain_axes=`
  keyword now defaults to `()` instead of `(TIME_AXIS,)`; callers tracing a
  time-only graph must pass `domain_axes=(TIME_AXIS,)` explicitly.
- **Breaking:** `GenericIndex` reductions (`.sum()`, `.mean()`, …) no longer
  default to the time axis unconditionally. The default is now the index's
  **unique** DOMAIN axis when it carries exactly one (time-only models are
  unaffected); an index carrying **several** DOMAIN axes, or **none**, must
  now pass `axis=` explicitly, raising `ValueError` otherwise. Carrying none
  used to silently fall back to the time axis, reproducing a "reduce the
  last dimension" convention from when every array was a timeseries; the
  executor now resolves an axis to the position its name identifies, so
  that fallback would have asked for a time axis the evaluation need not
  carry. Declare the index's shape with `axes=`, or pass `axis=` explicitly.
- The model contract's dropped-index check now also covers domain-carrying
  placeholders.  An `Index(axes=(x,))` created inside `compute()` but never
  surfaced via `Inputs`/`Outputs`/`Expose` was previously not reported, and
  surfaced much later as an opaque missing-value error during evaluation.
- **Breaking:** an `@expose`-marked value can no longer be smuggled into an
  `@outputs` field — `Model.__init__`'s contract validators now check the
  declaring field's own direction and raise `TypeError`. The reverse (an
  `@outputs`-marked value inside `@expose`) stays allowed, since that is the
  intended way to surface a sub-model's outputs for inspection.
- **Breaking:** an `Inputs`/`Outputs`/`Expose` field annotated with a
  `FIXED_AXES`-bearing class (e.g. `TimeseriesIndex`; see `FIXED_AXES` under
  Added) is now verified at construction time: the actual value's
  `output_axes` must match `FIXED_AXES`, raising `ValueError` otherwise.
  Since every existing `TimeseriesIndex`/`ConstTimeseriesIndex` instance
  already carries `(TIME_AXIS,)` by construction, this can only newly
  reject a value that was already a latent contract violation invisible to
  anything but Pyright.
- Multi-domain graphs can be traced: `numpy_ast` had no entry for the generic
  array nodes, so `DTMODEL_ENGINE_FLAGS=trace` raised `UnsupportedNodeType` on
  any model carrying a non-time DOMAIN axis.
- **Breaking:** `Region.has_timeseries: bool` is now `Region.domain_axes:
  tuple[Axis, ...]`, and `RegionArrayOps(..., has_timeseries=)` is now
  `domain_axes=`.  A boolean could only express "zero or one trailing
  DOMAIN dimension"; the layout needs to know *which* axes, in what order.
  DOMAIN axes are ordered canonically by axis name — deriving the order
  from graph traversal would make a result's dimension order depend on how
  a formula happened to be written, so commuting a multiplication would
  reshuffle it.
- The `Scenario` override check for a domain-carrying index reports the
  declared rank and axis names (`must be a 2-D ndarray over axes (x, y)`)
  instead of the `TimeseriesIndex`-specific "must be a 1-D ndarray".
- **Breaking:** formula-mode `axes=` on `Index` (and therefore the
  `axes=(TIME_AXIS,)` that `TimeseriesIndex` fixes) is **verified** against
  the formula's inferred `output_axes`; a mismatch raises `ValueError`.  It
  is a verification, not an override: there is no mechanism to relabel a
  formula's axes.  The comparison is by **set** — a formula's axis order is
  an artifact of how the inference walked the operands (`a * b` and `b * a`
  order the same result differently), so it carries no intent to assert
  against.  Injected values are unaffected: there `axes=` stays ordered,
  since it is zipped against the array's shape.  A `TimeseriesIndex`
  wrapping a formula that does not carry the time axis now raises where it
  was previously silently accepted.
- **Breaking:** the `Functor` protocol gained the `output_axes`/`input_axes`
  attributes, so a *hand-rolled* functor (one not produced by
  `NumpyBackend.adapt`) must now declare them — set both to `None` to keep
  the previous behaviour.  Runtime is unaffected; nothing checks the
  protocol at runtime.
- **Breaking:** `TimeseriesIndex` is now a specialization of `Index` fixing
  `axes=(TIME_AXIS,)` (previously a sibling class).  `isinstance(ts, Index)`
  is therefore `True` where it used to be `False`.  Its constructor, node
  types, `repr`, and behaviour are unchanged.
- `Index(name, other_index)` now unwraps **any** `GenericIndex` to its
  underlying `.node`, reusing the formula.  Previously passing a
  `TimeseriesIndex` raised `TypeError`.  The old guard inspected the wrapper
  class rather than the value's shape, so it rejected the explicit case while
  admitting the equivalent implicit one (`Index("y", ts_a / ts_b)`).
- **Breaking:** `ConstTimeseriesIndex` now derives from `ConstIndex` as well
  as `TimeseriesIndex` — it is `ConstIndex(axes=(TIME_AXIS,))`, so the const
  and non-const hierarchies are parallel.  `isinstance(cts, ConstIndex)` and
  `isinstance(cts, Index)` are now `True`; `isinstance(cts, TimeseriesIndex)`
  remains `True`, keeping `TimeseriesIndex` usable as the "time-shaped,
  whatever the value source" annotation in model `Inputs`/`Outputs`
  contracts.  Its constructor, node type, and `repr` are unchanged.

### Fixed

- **Engine**: `graph.Node.output_axes` is now memoized
  (`functools.cached_property`) instead of recomputed on every access. Fixes
  a real-world model (~6,000 `Index`/`TimeseriesIndex` objects) that took
  4m30s to build instead of ~6s, from repeatedly recomputing `output_axes`
  for DAG subgraphs shared by many downstream nodes. Purely a performance
  fix — output identical before and after.
- **`ModelVariant`**: `expose` in runtime mode now dispatches **per
  scenario**, via the same merged-node machinery `outputs` already uses,
  instead of reading one arbitrary variant's own field directly (whose
  value therefore never actually varied by scenario regardless of which
  variant the selector picked). The merged expose nodes are wired into
  `variant_selector.branch_map` so the "regional" evaluation-plan strategy
  partitions them correctly, and `mv.indexes` (runtime mode) now includes
  them.
- **Operator vocabulary**: `UnaryOp`/`BinaryOp` constructors now call
  `ensure_node()`, like every other `Node`-argument-taking constructor
  already did. Previously `graph.exp(some_index)` — passing an `Index`
  directly instead of `.node` — silently built a corrupt node, surfacing
  only as a confusing `TypeError` deep inside `linearize`/`executor`, not at
  the call site.
- **Model contract**: the "undeclared index" error message no longer
  reports the same orphaned placeholder name twice when it's reachable via
  two incoming edges in the formula DAG (e.g. the same index used twice in
  an expression).

## [0.11.1] - 2026-08-20

### Fixed

- **Executor**: a `NumpyBackend`-adapted function returning a `graph.Node`
  (or any other non-numeric value) instead of a concrete number now raises
  `executor.InvalidFunctionResult` immediately, instead of silently storing
  the `Node` as the node's evaluated value and letting every downstream
  computation go symbolic without warning — e.g. when a closure accidentally
  captures `Index` objects instead of plain floats (#222).
- **`TimeseriesIndex`**: initializing from another `TimeseriesIndex` now
  correctly shares the underlying graph node instead of silently minting a
  disconnected, orphaned placeholder node; initializing from a
  differently-shaped sibling (`Index`) now raises `TypeError` instead of
  silently misbehaving (#223). `Index` already had this behavior.
- **`Evaluation`**: `_execute_plan`'s shape-normalisation pass no longer
  double-processes a graph node that is legitimately shared by two
  different `Index`/`TimeseriesIndex` wrappers, which previously could
  raise a spurious `AssertionError` ("unexpected ndim=2") (#224).

## [0.11.0] - 2026-07-24

### Added

**Axis layout centralization**

- `AxisLayout` (`civic_digital_twins.dt_model.simulation.axis_layout`) —
  centralizes the axis-to-numpy-dimension mapping previously duplicated
  across `evaluation.py`, `handle.py`, and `runner.py`: canonical
  PARAMETER→ENSEMBLE→DOMAIN dimension ordering enforced at construction,
  role queries, merge-signature comparison, `with_grown_axis()`, and dict
  serialization.  Exported from `civic_digital_twins.dt_model`.
- `EvaluationResult.layout` and `EvaluationResult.factorized_weights` —
  public accessors replacing direct access to the private
  `_axis_layout`/`_axis_sizes`/`_factorized_weights` attributes that
  `handle.py` and `runner.py` previously reached into (the first two are
  now removed entirely; see below).
- `TIME_AXIS` — canonical singleton for the time `DOMAIN` axis, replacing
  five independent `Axis("time", DOMAIN)` constructions across the engine,
  model, and simulation layers.  Exported from `civic_digital_twins.dt_model`
  and `civic_digital_twins.dt_model.axes`.
- `union_axes()` and `filter_by_role()` in `civic_digital_twins.dt_model.axes`
  — axis-tuple set operations, consolidating a duplicate `_union_axes()` that
  previously lived in `engine.frontend.graph`.

**Index value-access refactor**

- `Index.is_abstract` / `TimeseriesIndex.is_abstract` — read-only property
  replacing ad-hoc `value is None` checks; `DistributionIndex` overrides it
  to always return `True`. `Model.abstract_indexes()` now delegates to it.
- `Index.concrete_default` / `TimeseriesIndex.concrete_default` — read-only
  property returning the concrete scalar/array default, or `None` when the
  index is a bare placeholder or formula-backed. Replaces `Scenario`'s direct
  use of `.value` when seeding the executor state.
- `DistributionIndex.frozen_distribution` — the frozen distribution instance,
  replacing `DistributionIndex.value` (see below).

**Model contract violation hierarchy**

- `ModelContractViolation` — common base for any `Model` I/O contract
  violation, soft or hard.  `ModelContractWarning` (soft) and the new
  `ModelContractError` (hard) are now siblings under it, so a single
  `except ModelContractViolation` catches either severity.  Exported from
  `civic_digital_twins.dt_model`.
- `ModelContractError` — base class for hard contract-violation errors,
  sibling to `ModelContractWarning`.  `InputsContractError` (see below) is
  its first member.
- `InputsTypeMismatchError` / `FunctionsTypeMismatchError` — new
  `ModelContractError` subclasses raised by `Model.__init__` whenever a
  constructor's `inputs`/`fns` value is a valid dataclass/`Functions`
  instance but belongs to a different model than the one being
  constructed (including same-shaped siblings — previously a silent
  miswiring with no signal at all).

**Pyright-checked `@define` constructors**

- `@define`, `@inputs`, `@outputs`, and `@expose` are now
  identity-preserving decorators (previously annotated `-> Any`, which
  erased every decorated model to `Any` and disabled all Pyright
  checking on construction). `Model.Inputs`/`.Outputs`/`.Expose` keep
  their real type and are checked at call sites. `Model` itself carries
  a permissive `TYPE_CHECKING` constructor floor so `Model(inputs=...)`
  type-checks by default with no per-model annotation required; a model
  that wants full static argument checking can add its own `TYPE_CHECKING`
  `__init__` stub to override the floor.

### Changed

**CI and tooling**

- Split CI into `ci-dev.yml` (fast: 3.12 only) and `ci-release.yml` (full:
  all Python versions, doc/domain examples, SPDX, audit, build smoke test).
  Added `+dev` version-marker checks to both workflows.
- Upgraded GitHub Actions to Node.js 24-compatible versions.
- Added `codecov.yml` with regression-based coverage gate (project: auto ±1%,
  patch: ≥90%). Coverage is uploaded from `main` pushes only.
- Updated `README.md` and `AGENTS.md` to document the explicit `dev` branch
  model and the two-step development/release process.

**Model contract enforcement**

- **Breaking:** A `Model` subclass that defines `__init__` directly without
  passing `legacy=True` now raises `TypeError` at class-definition time
  (previously emitted `DeprecationWarning` and continued).  Passing
  `legacy=True` still works but now itself emits `DeprecationWarning` — the
  escape hatch is staged for removal in a future milestone.
- **Breaking:** `InputsContractWarning` is renamed to `InputsContractError`
  and is now raised directly by `Model.__init__` instead of emitted via
  `warnings.warn` — a constructor parameter holding a `GenericIndex` absent
  from the declared `Inputs` is a hard error and can no longer be silenced
  with `warnings.filterwarnings`.  It is no longer a subclass of
  `ModelContractWarning` (a hard error is not a stricter kind of soft
  warning); catch `ModelContractError` or the shared `ModelContractViolation`
  base instead.
- **Breaking:** `AbstractIndexNotInInputsWarning` is renamed to
  `AbstractIndexNotInInputsError` and is now raised directly by
  `Model.__init__` instead of emitted via `warnings.warn` — an abstract
  index absent from the declared `Inputs` is a hard error and can no longer
  be silenced with `warnings.filterwarnings`.  It is no longer a subclass of
  `ModelContractWarning`; catch `ModelContractError` or the shared
  `ModelContractViolation` base instead.
- `ModelContractWarning` currently has no concrete members but remains
  available for future soft violations.

### Removed

Milestone-hygiene cleanup: every API deprecated across v0.8.0–v0.10.0 is now
removed outright (deprecation warnings for these were introduced over the
prior three releases; see their respective `### Deprecated` sections below).

- **Breaking:** `Model.__init__(indexes=[...])` — the flat positional
  index-list constructor.  Use `@define` + `compute()`, or the
  `inputs=`/`outputs=`/`expose=` keyword API.
- **Breaking:** Plain (undecorated) `@dataclass` inner classes on `Model`
  subclasses.  Decorate `Inputs`/`Outputs`/`Expose` with
  `@inputs`/`@outputs`/`@expose`.
- **Breaking:** Passing a bare `Model` or `ModelVariant` directly to
  `DistributionEnsemble`, `PartitionedEnsemble`, `CrossProductEnsemble`, or
  `Evaluation` — all four now require a `Scenario` and raise `TypeError` for
  any other type.  Wrap with `Scenario(model)` first.
- **Breaking:** `CrossProductEnsemble.restrictions=` — use
  `Scenario(model, overrides={idx: [...]})` instead.
- **Breaking:** `CrossProductEnsemble.exclude=` — declare parameter axes on
  the `Scenario` instead: `Scenario(model, parameter_axes=[idx, ...])`.
- **Breaking:** `Evaluation.evaluate(scenarios, ...)` positional argument —
  use `ensemble=` with an `AxisEnsemble`.
- **Breaking:** `Evaluation.evaluate(axes=...)` keyword — use `parameters=`
  instead.
- **Breaking:** Passing an `Iterable[WeightedScenario]` (the legacy
  `Ensemble` protocol) to `Evaluation.evaluate(ensemble=...)` — pass an
  `AxisEnsemble` (e.g. `DistributionEnsemble`) instead.  The `Ensemble`
  protocol and `WeightedScenario` type remain available for custom ensemble
  generators; they are just no longer accepted directly by `evaluate()`.
- **Breaking:** `EvaluationResult.axes` property — use
  `EvaluationResult.parameter_values` instead.
- **Breaking:** `EvaluationResult.marginalize()` — use
  `EvaluationResult.expected_value()` instead.
- **Breaking:** `LambdaAdapter` — use `NumpyBackend.adapt()` instead.

Removed without a prior deprecation cycle:

- **Breaking:** `civic_digital_twins.dt_model.model.axis` module — the
  re-export shim over `civic_digital_twins.dt_model.axes` was never the
  documented import path (the top-level `civic_digital_twins.dt_model`
  re-exports already served as the stable one).  Import `Axis`, `AxisRole`,
  `DOMAIN`, `PARAMETER`, `ENSEMBLE` from `civic_digital_twins.dt_model`
  (recommended) or `civic_digital_twins.dt_model.axes` instead.
- **Breaking:** `EvaluationResult(axis_layout=<dict>, axis_sizes=<dict>)` —
  the transitional `dict[Axis, int]` + `axis_sizes=` constructor form is
  gone; `axis_layout=` now requires an `AxisLayout` instance.  Only relevant
  to code constructing `EvaluationResult` directly, which is not the
  documented flow (results come from `Evaluation.evaluate()`,
  `EvaluationHandle`, or `ModelEvaluator.resume()`).
- **Breaking:** `Index.value` / `TimeseriesIndex.value` / `DistributionIndex.value`
  — the raw scalar/node/`None`/`Distribution` union getter is gone. Its
  ambiguity invited pattern-matching on the runtime type inside `compute()`
  bodies instead of building a graph formula (found in the wild: an index
  silently degrading to an unresolved placeholder whenever its input hadn't
  concretely resolved yet). Use `is_abstract`, `concrete_default`, or
  `DistributionIndex.frozen_distribution` instead (see above).

### Fixed

- `Index(name, value)` — passing another `Index` (or subclass, e.g.
  `ConstIndex`) as `value` now correctly reuses its underlying `.node` as
  a formula (matching how the arithmetic operators already unwrap
  indexes); previously it was silently stored as an opaque "concrete
  scalar" default, producing a bare, unrelated placeholder node instead
  of the intended formula. A differently-shaped `GenericIndex` sibling
  (e.g. `TimeseriesIndex`) passed the same way is now rejected with
  `TypeError` rather than silently mismatching shapes.


## [0.10.0] - 2026-06-21

### Added

**Model definition decorators**

- `@define` decorator — declare a leaf `Model` subclass via a `compute()`
  method instead of a hand-written `__init__`.  `@define("Name")` generates
  `__init__(self, inputs: Inputs)` (plus `fns: Functions` when a `@functions`
  inner class is declared), calls `compute()`, and wires the result into
  `super().__init__()` automatically.  `compute()` returns `Outputs` for the
  common case, or `tuple[Outputs, Expose]` when an `@expose` inner class is
  also declared — the decorator detects the form from the return annotation
  at decoration time.  `Model.__init_subclass__` now emits `DeprecationWarning`
  for subclasses that define `__init__` directly; composite models that cannot
  use `compute()` opt out with `legacy=True`.  Exported from
  `civic_digital_twins.dt_model` (closing #190).
- `@define` auto-constructs `Inputs()` when the declared `Inputs` class has
  no fields, so `Model()` can be called with no arguments in that case.
- `@functions` decorator — declare the custom functions a `Model` subclass
  requires as part of its typed signature.  Each annotated field is a required
  `Functor`; pass the completed `Functions` instance to `super().__init__()` at
  construction time, and the model automatically routes each functor to the
  correct `function_call` graph node.  Two sub-models that share the same
  function name each receive an independent functor — no name collisions even
  within a composite model.  `ModelVariant` branches are also handled: each
  branch gets its own functor map.  Use `extra="forbid"` to enforce a strict
  contract.  Exported from `civic_digital_twins.dt_model`.
- `@inputs`, `@outputs`, `@expose` decorators — replace bare `@dataclass` on
  `Model` inner classes to make the inter-model interface explicit and
  machine-checkable.  Each validates that fields hold `GenericIndex` instances
  (or lists/dicts thereof) at construction time, catching wiring errors early.
  `@expose` fields additionally accept an `IOProxy` wrapping an `@expose`- or
  `@outputs`-decorated dataclass, allowing a root model to bulk-surface a
  sub-model's diagnostics or outputs without re-declaring each index individually
  (e.g. `inflow=inflow.expose`, `traffic=traffic.outputs`); nested indexes are
  included in `model.indexes` automatically.
  Passing a plain `@dataclass` now emits `DeprecationWarning`.  Exported from
  `civic_digital_twins.dt_model`.
- All example models migrated to `@define` + `compute()`.  `BolognaModel` gains
  `default_inputs() → Inputs` and `default_fns() → Functions` classmethods;
  callers use `BolognaModel(inputs=BolognaModel.default_inputs(),
  fns=BolognaModel.default_fns())` with `dataclasses.replace()` for
  per-scenario overrides.  `MolvenoModel` exposes all domain parameters as
  named `Inputs` fields (CVs, PVs, distribution-backed uncertainty
  parameters, per-concern formula parameters, presence-transformation
  parameters); `default_inputs()` supplies the defaults; `compute()` is pure
  wiring with no local index construction.
- `BolognaModel` now declares its solver as a typed `@functions` contract,
  replacing the previous evaluation-time `functions={"ts_solve": ...}` dict.
  A custom solver can be injected at construction time via
  `BolognaModel(…, functions=BolognaModel.Functions(ts_solve=my_functor))`;
  the default numpy implementation is used when `functions=` is omitted.

**`Scenario` — what-if scenario wrapper**

- `Scenario(model, overrides={idx: value})` in `simulation/scenario.py` — the
  canonical what-if wrapper around a `Model` or `ModelVariant`.  Accepted override
  types per index kind: `float` for `Index`; `np.ndarray` for `TimeseriesIndex`;
  `Distribution` for `DistributionIndex`; `str` (concrete pin) or `dict[str, float]`
  (new probability weights, subset of support) for `CategoricalIndex`; `str` only
  for `ConditionalCategoricalIndex`.  `ConstIndex`, `ConstTimeseriesIndex`, and
  `ConditionalDistributionIndex` do not accept overrides.
  `Scenario.abstract_indexes()` returns indexes that still require ensemble sampling.
  `Scenario.base_substitutions()` returns concrete values ready for engine injection.
  `Scenario.effective_distribution(idx)` returns the active distribution (override if
  present, else `idx.value`).
  `Scenario.effective_outcomes(idx)` returns the active outcome-probability map for
  categorical indexes (`{pin: 1.0}` for a concrete pin, override dict or `idx.outcomes`
  for `CategoricalIndex`, `None` for an unresolved `ConditionalCategoricalIndex`).
- `Scenario` accepts `parameter_axes: list[GenericIndex]` (closing #165).  Indexes
  declared here are excluded from `Scenario.abstract_indexes()` —
  `CrossProductEnsemble` skips them automatically without any `exclude=` argument.
  `Evaluation.evaluate()` raises `ValueError` when a declared parameter axis is
  missing from `parameters=`, turning the previously silent two-place duplication
  into a checked invariant.
- `Scenario` accepts `list[str]` overrides for `CategoricalIndex` (closing #187).
  Passing a list restricts sampling to that subset and renormalises the model's
  original probabilities over the listed outcomes at construction time (validated:
  unknown outcomes or an empty list raise `ValueError`).  The renormalised
  distribution is stored internally as `dict[str, float]` so all existing downstream
  code works unchanged.  `DomainValue` now includes `list[str]`.
- `Scenario.overrides` — public read-only property returning the active override mapping.

**Parameter sweeps**

- `parameter_axes=` kwarg on `Evaluation.evaluate()`, `execute_plan()`,
  `EvaluationHandle.evaluate()`, and `AsyncEvaluationHandle.evaluate()` —
  declares named PARAMETER axes for correlated parameter sweeps (closing #154).
  Maps axis name to a 1-D numpy array.  Callable values in `parameters=` are now
  supported: each callable receives axis arrays by name from its signature and
  computes the substitution value for the corresponding model index (e.g.
  `lambda base, gradient, e=e: base - gradient * e`).  Parameters with defaults
  whose names are not axis names are ignored (the `e=e` closure idiom).
  Array-valued `parameters=` entries retain their existing behaviour.
- `EvaluationResult.named_axis_values` — dict mapping each named axis name to
  its raw 1-D input array (from `parameter_axes=`).  Results for callable-backed
  indexes are accessed via `result[idx]` or `result.expected_value(idx)`.
- `CategoricalIndex` selector can be passed as a `parameters=` axis to
  `Evaluation.evaluate()` to sweep over variant outcomes deterministically
  (no ensemble required), including in combination with numeric PARAMETER axes
  for multi-dimensional grids.  Tests and documentation added; no implementation
  change was needed (closing #134).

**Evaluation infrastructure**

- `EvaluationPlan`, `Region`, `RegionGuard` in `simulation/plan.py` — frozen
  dataclasses encoding the evaluation structure as a topologically-ordered DAG
  of computation regions.  `build_plan(strategy="monolithic" | "regional")`
  on `Evaluation` builds a plan once; `execute_plan(plan, ensemble, *,
  parameters, ...)` reuses it across multiple calls.  The `"regional"` strategy
  partitions the graph at `variant_selector` boundaries: a shared pre-selector
  region, per-branch guarded regions (evaluated only for matching leading-axis
  coordinates via gather/scatter over the flattened leading layout), and a merge
  region.  The guard mask spans the full `(*PARAMETER, *ENSEMBLE)` shape, so
  selectors that vary along PARAMETER axes and multi-axis ensembles
  (`PartitionedEnsemble`, `CrossProductEnsemble`) are supported.  Nested
  `ModelVariant`s are supported via recursive partitioning: each nesting level
  adds one guard to `Region.guards`, and the executor ANDs all guards into a
  compound mask (closing #136, #177, #178, #179).
- `EvaluationPlan.scoped_abstract_indexes(scenario)` — groups the model's
  abstract indexes by region of the plan, returning a dict from guard chain
  to the indexes that belong to that scope.  Used internally by per-scope
  sampling; raises an error if an index would appear in more than one
  region (closing #137).
- `EvaluationHandle` in `simulation/handle.py` — incremental evaluation handle.
  `EvaluationHandle.evaluate(evaluation, initial_ensemble_size, ...)` builds a
  plan, runs the first batch, and returns a handle for checkpoint-style ensemble
  extension without discarding prior results (closing #168).
  `extend(ensemble_size=N)` draws *N* new Monte Carlo samples via the stored
  `BatchDrawable` recipe, executes the plan, and merges via `_merge_results`.
  `extend(extra_ensemble={"axis": N})` extends a named ENSEMBLE axis of a
  multi-axis recipe (e.g. `PartitionedEnsemble`) by *N* samples (closing #175).
  `extend(extra_parameters={idx: vals})` re-runs the stored frozen ensemble at
  new parameter values and merges along the PARAMETER axis (closing #174).
  All three forms can be combined in one call.  Two calls from the same seed
  reproduce the same sequence as one call of the combined size.
- `AsyncEvaluationHandle(EvaluationHandle)` in `simulation/handle.py` —
  non-blocking variant backed by `concurrent.futures.Future`; exposes
  `poll() → (bool, EvaluationResult | None)` and `get() → EvaluationResult`;
  `extend()` delegates to the base class once the future resolves (closing #169).
  `AsyncEvaluationHandle.evaluate(evaluation, initial_ensemble_size, ..., pool=)` —
  submits the initial `execute_plan` call to a `concurrent.futures.Executor`
  (defaults to a lazily-created module-level `ThreadPoolExecutor`) and returns an
  `AsyncEvaluationHandle` immediately.
- `FrozenEnsemble` — public class in `simulation/ensemble.py` holding
  pre-drawn sample arrays for one or more ENSEMBLE axes.  Produced by
  `BatchDrawable.draw_batch`; held by `EvaluationHandle` as the accumulated
  sample store.  Supports multi-axis ensembles via `concat_along` and
  `with_replaced_axis`.  Exported from `civic_digital_twins.dt_model`.
- `BatchDrawable` — `@runtime_checkable` protocol in `simulation/ensemble.py`;
  `draw_batch(size, rng, *, axis=None) → FrozenEnsemble` implemented by
  `DistributionEnsemble`, `CrossProductEnsemble`, and `PartitionedEnsemble`
  (closing #199).  Decouples `EvaluationHandle` from any concrete ensemble
  type: any `BatchDrawable` recipe can serve as the extension sampler.
  Exported from `civic_digital_twins.dt_model`.

**`ModelEvaluator` — stable application protocol**

- `ModelEvaluator` / `ModelOutput` / `EvaluationConfig` — stable protocol
  layer between `dt_model` and application code (web APIs, CLIs, UIs).
  Domain packages subclass `ModelEvaluator` and `ModelOutput` to expose a
  uniform evaluation lifecycle: blocking `evaluate()`, incremental
  `start() → IncrementalRun`, optional non-blocking `run_async()` returning a
  `ModelRunHandle`, `get_index_diffs()` and `get_model_values()` for scenario
  introspection, and `structure()` for scenario-creation UIs.
- `IncrementalRun[OutputT]` — application-level incremental handle returned by
  `ModelEvaluator.start()` and `ModelEvaluator.resume()`.
  `extend(n)` draws *n* more samples and merges; `snapshot(resumable=True)`
  captures the current output with an optional resume payload.
  Exported from `civic_digital_twins.dt_model`.
- `ModelEvaluator.resume()` — reconstruct an `EvaluationHandle` from a
  previously saved `ModelOutput` and extend the ensemble across sessions.
  `ModelOutput.is_resumable` and `IncompatibleResultError` form the
  corresponding save/load contract.
- `BolognaOutput` / `BolognaEvaluator` and `MolvenoOutput` / `MolvenoEvaluator`
  — concrete `ModelEvaluator` implementations for the Bologna and Molveno
  examples, replacing the previous ad-hoc module-level evaluation functions.

**Engine and index improvements**

- `dt_model/axes.py` — shared module owning `Axis`, `AxisRole`, and the built-in
  role constants `DOMAIN`, `PARAMETER`, `ENSEMBLE`.  Breaking the former
  engine→model import dependency: the engine layer now imports axis types from
  this module rather than from `model.axis`.
- `GenericIndex.output_axes` — ordered tuple of `Axis` objects describing the
  dimensions of the index's result array (`*PARAMETER, *ENSEMBLE, *DOMAIN`
  convention).
- `EvaluationResult.expected_value(idx)` — canonical weighted expectation over
  the ensemble and parameter dimensions, replacing `marginalize()`.  Uses
  `GenericIndex.output_axes` to determine which dimensions are DOMAIN (kept) vs
  ENSEMBLE/PARAMETER (contracted); correctly handles T=1 timeseries that were
  previously indistinguishable from scalars.
- `HasNode[T]` protocol in `engine.frontend.graph` — structural protocol satisfied
  by any object with a `.node: Node[T]` property (e.g. `GenericIndex`).  Re-exported
  from `civic_digital_twins.dt_model`.  `function_call`, `piecewise`, and `where`
  now accept `HasNode` in all node positions, eliminating the need for explicit
  `.node` at call sites (closing #161).
- `NumpyBackend` class in `engine.numpybackend.executor` — user-facing binding
  point for the numpy backend.  `NumpyBackend.adapt(fn)` wraps a callable as a
  `Functor` bound to the numpy convention; `Evaluation.evaluate()` accepts
  `backend=NumpyBackend` (default, currently the only supported backend).
  `Functor`, `NumpyBackend`, and `LambdaAdapter` are re-exported from
  `civic_digital_twins.dt_model` (closing #162).
- `ConstTimeseriesIndex(name, array)` — companion to `ConstIndex`: a structural
  constant backed by a `timeseries_constant` graph node whose values are fixed at
  model-construction time and cannot be overridden in a `Scenario`.  Exported from
  `civic_digital_twins.dt_model`.

**Ensemble improvements**

- `CrossProductEnsemble`: new `n_samples_per_combo: int = 1` constructor
  parameter.  When `> 1`, each categorical combination is replicated
  `n_samples_per_combo` times with independently drawn distribution samples;
  total ensemble size becomes `|categorical cross-product| × n_samples_per_combo`
  and each replicate carries weight `w_combo / n_samples_per_combo`, so ensemble
  weights still sum to 1.0.  Decouples the categorical enumeration budget from
  the distribution sampling budget, reducing Monte Carlo variance for models
  that retain distribution-backed indexes in the ensemble (closing #192).
  Default `n_samples_per_combo=1` preserves existing behaviour exactly.
- `DistributionEnsemble(plan=...)` — when a plan is supplied, per-branch
  indexes are sampled only at branch positions and the rest is filled with
  placeholders that the executor never reads.  The output is statistically
  equivalent to the unsampled-everywhere path, but uses fewer draws on
  regional plans.  Existing callers that don't pass a plan see no change
  (closing #173).

**Validation**

- `Scenario.__init__` now raises `ValueError` when an override key is not in
  the model's `indexes` list.  Previously such overrides were silently dropped
  by `base_substitutions()` (closing #195).
- `Evaluation._execute_plan` now raises `ValueError` when a `parameters=` key's
  node is not reachable in the plan's computation graph.  Previously such
  parameters would allocate a PARAMETER axis in the result while having no
  effect on the computation (closing #195).  Indexes referenced only in
  selector formulas (not in `model.indexes`) remain valid `parameters=` keys.
- `Model.__init__` now raises `ValueError` at construction time when any
  `graph.placeholder` or `graph.timeseries_placeholder` node is reachable in
  the computation graph from the model's internally-built formula outputs but
  has no corresponding entry in the model's `indexes` list.  This catches both
  the sub-model pattern (composite model omits sub-model concrete parameters
  from `Expose`) and the single-model pattern (``Index(name, 0.2)`` used in a
  formula but absent from `Outputs` / `Expose`).  Formula-backed input nodes
  are excluded from the traversal boundary, so composed models where sub-model
  output formulas are wired as inputs to sibling models are not affected.
  `graph.placeholder` nodes with an explicit `default_value` are also exempt
  (the executor already has a fallback).  `Scenario.base_substitutions()`
  iterates `model.indexes` to inject concrete values; absent entries caused a
  cryptic `PlaceholderValueNotProvided` deep inside the executor — now
  surfaced early with a clear error message (closing #195).

### Changed

- **Breaking: `project_using_*` nodes now accept `axis: Axis`** instead of a
  raw integer.  Pass `Axis("time", DOMAIN)` for the time axis.  The numpy backend
  raises `UnsupportedOperation` at evaluation time if any other axis is supplied.
- **Breaking: `TimeseriesIndex` is no longer a subclass of `Index`.**  Both are now
  direct subclasses of `GenericIndex`.  Code that relied on
  `isinstance(idx, Index)` matching timeseries indexes must be updated to also
  check `isinstance(idx, TimeseriesIndex)`.
- **Breaking: `Index(scalar)` and `TimeseriesIndex(array)` now produce placeholder
  graph nodes** instead of constant nodes.  The default value is stored on the index
  object (`Index.value`, `TimeseriesIndex.values`) and injected at evaluation time
  by the base `Scenario`.  Use `ConstIndex(v)` / `ConstTimeseriesIndex(array)` to
  retain constant-node semantics for values that must never be overridden.
- **Breaking: Assigning a `Distribution` directly to `Index` now raises `TypeError`.**
  Use `DistributionIndex` instead.

### Deprecated

- `Evaluation(model)` and all `Ensemble(model, ...)` constructors — pass a
  `Scenario(model)` instead.  These constructors now auto-wrap the model in a
  base `Scenario` and emit `DeprecationWarning`.  The canonical chain is
  `Model → Scenario → {DistributionEnsemble | CrossProductEnsemble |
  PartitionedEnsemble} + Evaluation`.
- Mutable index setters `ConstIndex.v`, `ConstTimeseriesIndex.values`,
  `TimeseriesIndex.values`, and `DistributionIndex.params` — vary index values
  via `Scenario(model, overrides={idx: new_value})` instead.  **Correction:**
  these setters were in fact already removed outright by the `Scenario`
  introduction earlier in this release (#185); they were never actually
  reachable in v0.10.0 and did not emit `DeprecationWarning` as originally
  stated here.
- `EvaluationResult.marginalize()` — use `EvaluationResult.expected_value()`
  instead.  `marginalize()` now emits `DeprecationWarning` and will be removed
  in a future release.
- `CrossProductEnsemble.restrictions=` — use `Scenario(model, overrides={idx: [...]})` instead.
  Emits `DeprecationWarning` at construction time.
- `CrossProductEnsemble.exclude=` — declare parameter axes on the `Scenario` instead:
  `Scenario(model, parameter_axes=[idx, ...])`.  Emits `DeprecationWarning` at construction time.
- `LambdaAdapter` — use `NumpyBackend.adapt()` instead.  `LambdaAdapter` now
  emits a `DeprecationWarning` on construction and will be removed in a future
  release (closing #162).

### Removed

- `graph.expand_dims` and `graph.squeeze` — axis management nodes removed; no
  replacement (these were never used in production code).
- `graph.AxisOp` — abstract base class for the removed axis management nodes.
- `graph.NpAxis` — numpy axis type alias; was an implementation detail of the
  former integer-axis interface.

### Fixed

- `_merge_results` — size-proportional weight mixing now correctly preserves
  non-uniform weight schemes (e.g. `CrossProductEnsemble`).  Previously the
  merged weights were recomputed as uniform over the combined ensemble,
  discarding the original per-scenario weights (closing #176).

## [0.9.0] - 2026-05-02

### Added

- `Axis(name, role)` and `AxisRole` (`PARAMETER`, `ENSEMBLE`, `DOMAIN`) — explicit
  named dimensions for result arrays; exported from `civic_digital_twins.dt_model`.
- `AxisEnsemble` protocol — batched ensemble interface exposing `ensemble_axes`,
  `ensemble_weights`, and `assignments()`.  `DistributionEnsemble` now implements
  it natively; the legacy `Iterable[WeightedScenario]` path is still accepted via a
  deprecation adapter.
- `PartitionedEnsemble(model, axes, default_axis, rng)` — N-on-M independent ENSEMBLE
  axes; each `EnsembleAxisSpec` covers a disjoint subset of abstract indexes with its
  own sample budget.  Validates unique axis names and full index coverage.
- `Evaluation.evaluate()` — new `ensemble=` and `parameters=` keyword arguments
  (canonical names replacing the deprecated `scenarios=` / `axes=`).  Accepts any
  `AxisEnsemble`; a single batched evaluation pass replaces the old per-scenario loop.
- `EvaluationResult.parameter_values` — replaces the deprecated `result.axes`.
- Every result array is guaranteed to carry explicit ENSEMBLE singleton dims for
  nodes not downstream of ENSEMBLE substitutions, eliminating the `S == T` shape
  ambiguity (#142).
- `ConditionalCategoricalIndex(name, parents, probs_fn)` — categorical index
  whose per-outcome probabilities depend on the resolved values of parent
  indexes; exported from `civic_digital_twins.dt_model`.
- `ConditionalDistributionIndex(name, parents, dist_fn)` — distribution-backed
  index whose scipy distribution factory depends on resolved parent values;
  replaces `PresenceVariable` in the overtourism example and is available to
  any domain model.  Exported from `civic_digital_twins.dt_model`.
- `CrossProductEnsemble(model, restrictions, max_categorical_size, exclude, rng)`
  — ensemble that enumerates (or samples) the full cross-product of
  `CategoricalIndex` / `ConditionalCategoricalIndex` values discovered via
  model dependency analysis; replaces `OvertourismEnsemble`.  Indexes listed
  in `exclude` are treated as PARAMETER axes rather than ENSEMBLE axes.
- `sample_across(index, ensemble, n, rng)` — draw `n` samples from a
  `ConditionalDistributionIndex` across all scenarios of an `AxisEnsemble`,
  returning a weighted array aligned with the ensemble axis.
- `scipy-stubs` added to dev dependencies for improved type checking.
- Pyright now checks `examples/` directory (previously only `civic_digital_twins` and `tests`).
- `tests/test_doc_sync.py` — automated snippet-alignment test that compares
  every Python code block in the design docs and guides against its paired
  runnable example script in `examples/doc/`.  Run without arguments for a
  compact per-pair summary (`= OK` / `~ OK` / `~ Warn` / `✗ Fail`); pass a
  doc-name fragment for a verbose block-by-block report.  Stub and
  reference-only blocks are detected and skipped automatically.
  `= OK` now requires 100% score and all per-line ratios ≥ 0.99; any `~ OK`
  or `~ Warn` block fails the test unless listed in `_EXPECTED_NEAR_VERBATIM`.
- `examples/doc/doc_readme.py` — new script covering the two README code
  snippets (engine layer and model/simulation layer).
- `civic_digital_twins.dt_model.graph` shim — `graph` is now importable
  directly from the top-level `dt_model` package (`from
  civic_digital_twins.dt_model import graph`), closing #123.
- SPDX-License-Identifier headers added to all tracked Python and Markdown
  files; pre-release verification step added to README checklist.

### Changed

- **Python 3.11 dropped** — minimum supported version is now Python 3.12.
  The CI matrix, `pyproject.toml` classifiers, ruff `target-version`, and
  `pyrightconfig.json` are updated accordingly. (#122)
- **Breaking: `ContextVariable` hierarchy removed (closing #139).**
  `ContextVariable`, `CategoricalContextVariable`,
  `UniformCategoricalContextVariable`, and `ContinuousContextVariable` deleted.
  Context variables are now ordinary `CategoricalIndex` instances.
- **Breaking: `PresenceVariable` removed.** Presence variables are now
  `ConditionalDistributionIndex` instances from the core library.
- **Breaking: `OvertourismEnsemble` removed.** Replaced by `CrossProductEnsemble`
  (see Added), which handles enumerate-vs-sample, subset restriction, and
  weight renormalisation for any model using `CategoricalIndex` CVs.
- **Breaking: `overtourism_metamodel.py` removed.** `Constraint` (the only
  remaining class) is now defined directly in `molveno_model.py`.
- **Overtourism metamodel modernization (#152):** `OvertourismModel` removed;
  `MolvenoModel` now subclasses `Model` directly with its own
  `Inputs`/`Outputs` dataclasses; `PresenceModel` dissolved into `MolvenoModel`.
- PEP 695 generic syntax adopted throughout: `~30` generic classes in
  `graph.py` converted to `class Foo[T]`; `TypeAlias` declarations in
  `executor.py` and `IOProxy` in `model.py` converted to `type X = ...`.
  `from __future__ import annotations` removed from five modules; `Callable`
  and `Iterator` migrated from `typing` to `collections.abc` where
  applicable. (#114)
- `numpy` floor raised to `>=2.3.2`; `pandas` moved from runtime to `dev`
  dependencies (used only by example models, not the library itself). Both
  floors now guarantee pre-compiled wheels for Python 3.12, 3.13, and 3.14,
  eliminating source-compilation delays in CI. (#122)
- **Molveno example slim-down:** module-level aliases removed; modal-line
  regression replaced by orthogonal regression (SVD); miscellaneous dead code
  removed.
- Plotting in `overtourism_molveno` example now uses the same pattern as
  `mobility_bologna`: non-interactive backend (`Agg`), functions return
  `fig` objects, main execution wrapped in `if __name__ == "__main__":`.
  Plots are saved to an `output/` directory.

### Fixed

- `EvaluationResult.marginalize()` raised `IndexError` on constant nodes in
  grid+ensemble mode (two or more PARAMETER axes plus at least one ENSEMBLE axis)
  (#155).
- `Evaluation.evaluate()` raised `ValueError` (numpy broadcast failure) in
  grid+ensemble+timeseries mode when the ENSEMBLE size differed from the timeseries
  length (#156).  Also fixed for pure-PARAMETER+timeseries mode (no ensemble).
- `EvaluationResult.marginalize()` contracted the wrong axis when `S == T` (#142);
  PARAMETER dims and non-trivial DOMAIN dims are now preserved.
- The all-axes invariant (`*PARAMETER, *ENSEMBLE, *domain` shape on every result
  array) is now enforced for all axis combinations, including pure-PARAMETER mode.
  Post-normalisation assertions verify the invariant at debug time.
- **Breaking shape change (scalar ENSEMBLE results, no timeseries)** — in
  pure-ENSEMBLE mode with no PARAMETER axes and no timeseries nodes, scalar
  result arrays now have shape `(S,)` instead of `(S, 1)`.  `marginalize()`
  output is identical; only direct `result[idx].shape` comparisons are affected.
- Dependabot vulnerability alerts resolved: `fonttools` bumped to `>=4.60.2`
  (moderate) and `pillow` to `>=12.1.1` (high) via lockfile regeneration. (#132)
- Documents and `examples/doc/` scripts updated so that the scripts no longer emit
  warnings at runtime.

### Deprecated

- `evaluate(scenarios, …)` positional argument — use `ensemble=` instead.
- `evaluate(axes={…})` keyword — use `parameters=` instead.
- `result.axes` property — use `result.parameter_values` instead.
- Passing `Iterable[WeightedScenario]` to `evaluate()` — use an `AxisEnsemble`
  (e.g. `DistributionEnsemble`) instead.

## [0.8.1] - 2026-04-02

### Fixed

- `EvaluationResult.marginalize()` raised a shape mismatch when called on an
  index whose value does not depend on any scenario-varying input (e.g. a
  constant index or a timeseries whose sum collapses to shape `(1,)` regardless
  of the number of scenarios).  The fix detects arrays with no scenario
  dimension and broadcasts one in before contracting with the weights.
  A shape heuristic is used (`arr.shape[0] != S`); the known fragility when
  `S == T` is documented and tracked in #142.

### Added

**`CategoricalIndex` — probabilistic runtime model selection**

- `CategoricalIndex(name, outcomes)` — a new `Index` subclass backed by a
  finite string-keyed probability distribution.  Always abstract (placeholder
  mode).
  Raises `ValueError` at construction if `outcomes` is empty, any probability
  is non-positive, or the probabilities do not sum to 1.0.
  - `support` — ordered list of outcome keys.
  - `outcomes` — dict copy of the probability mapping.
  - `sample(rng=None)` — draw one key proportional to declared probabilities.
  - Exported from `civic_digital_twins.dt_model`.

**`ModelVariant` — runtime mode**

- `ModelVariant` now supports two additional selector types:
  - **`CategoricalIndex` selector** — all variants are preserved in the graph.
    A `variant_selector` node and one `exclusive_multi_clause_where` node per
    output field are built at construction time.  The ensemble samples the
    `CategoricalIndex` per scenario; the executor selects the correct branch
    value via `numpy.select`.
  - **`graph.Node` selector** — arbitrary boolean guard expression built with
    `ModelVariant.guards_to_selector([(key, condition), ...])`, which wraps
    `graph.piecewise`.  Guards are evaluated left-to-right; place the most
    specific guard first.
- `mv.outputs.<field>` in runtime mode returns an `Index` backed by an
  `exclusive_multi_clause_where` node.
- `mv.inputs` in runtime mode returns fields whose names appear in
  **any** variants' inputs (union by field name).
- `mv.expose` in runtime mode returns only fields whose names appear in
  **all** variants' expose proxies (intersection by field name).
- `mv._selector_index` — thin `Index` wrapping `_selector_node`; use
  `result[mv._selector_index]` from an `EvaluationResult` to retrieve a
  `(S, 1)` string array of the active variant key per scenario.

**Engine layer — `MultiClauseOp`, `variant_selector`, `exclusive_multi_clause_where`**

- `MultiClauseOp(Generic[C, T], Node[T])` — new abstract base class for
  multi-clause conditional nodes, following the `BinaryOp` / `UnaryOp` pattern.
  `multi_clause_where` is now a thin subclass.

  > **Note**: the `multi_clause_where` class hierarchy changed.  Code that
  > checks `isinstance(node, graph.multi_clause_where)` still works; code that
  > relied on `multi_clause_where` being a direct `Node` subclass may need to
  > be updated.

- `variant_selector(selector_node, branch_map, merge_nodes)` — first-class
  graph node carrying structural metadata for the runtime variant dispatch.
  Listed as a dependency of `exclusive_multi_clause_where` so it is reached by
  `linearize.forest` via normal graph traversal.  Evaluated as a no-op (empty
  sentinel array) by the executor.

- `exclusive_multi_clause_where(MultiClauseOp)` — peer of `multi_clause_where`
  under `MultiClauseOp`.  Has an additional `companion: variant_selector` field
  listed as a graph dependency.  Semantics: branches are mutually exclusive by
  construction (one per variant key); in v0.8.x evaluation is still eager
  (same as `multi_clause_where`).

**`AbstractIndexNotInInputsWarning`**

- `AbstractIndexNotInInputsWarning(ModelContractWarning)` — new soft warning
  emitted at `Model` construction (dataclass-based path only) when an abstract
  index returned by `abstract_indexes()` is not declared in `Inputs`.  Abstract
  indexes receive their values from outside the model and are semantically inputs.
  Exported from `civic_digital_twins.dt_model`.

**`DistributionEnsemble` — `CategoricalIndex` support**

- `DistributionEnsemble` now accepts models whose abstract indexes are a mix of
  `Distribution`-backed `Index` values and `CategoricalIndex` objects.
  `CategoricalIndex` entries are sampled via `CategoricalIndex.sample(rng)` and
  stored as `(S, 1)` object arrays of string keys, matching the stacking
  convention used for scalar index samples.

### Changed

**`multi_clause_where`**

- `multi_clause_where` is now a subclass of `MultiClauseOp` rather than a
  direct subclass of `Node`.  `isinstance(node, graph.multi_clause_where)` is
  unaffected; `isinstance(node, graph.MultiClauseOp)` is now the preferred
  check for code that handles both conditional node types.

**`ModelVariant` input contract**

- `ModelVariant` no longer requires variants to share identical `inputs` field
  names.  Only `outputs` field names must be identical (required to build the
  merge graph).  `inputs` may differ across variants; `mv.inputs` exposes their
  union.

**`BolognaModel` — structured inputs and direct `EvaluationResult`**

- `BolognaModel` now declares all policy (`i_p_*`) and behavioural (`i_b_*`)
  parameters in an `Inputs` dataclass, following the same constructor-argument
  pattern as its sub-models.
- `evaluate()` returns `EvaluationResult` directly instead of a normalised
  `subs` dict; `compute_kpis()` uses `result.marginalize()`.
- `__main__` demonstrates a second (stricter pricing) scenario; plots are saved
  to `examples/mobility_bologna/output/` (directory is `.gitignore`d).

## [0.8.0] - 2026-03-21

### Added

**Model I/O contract**

- `Model.__init__` accepts `inputs=`, `outputs=`, and `expose=` keyword
  arguments.  Each is an instance of an inner `@dataclass` (`Inputs`, `Outputs`,
  `Expose`) declared on the subclass with typed fields.  `Model` inspects them
  via `dataclasses.fields()` to build the proxies and derive `indexes`
  automatically — no flat index list required.
- **Three access levels**:
  1. `model.outputs.<field>` / `model.inputs.<field>` — contractual interface,
     declared via `Outputs` / `Inputs` inner dataclasses.  Stable across versions.
  2. `model.expose.<field>` — inspectable but not contractual, declared via the
     optional `Expose` inner dataclass.  `Expose` is for diagnostics
     only and must not be used to wire indexes into sibling or parent models.
  3. Local variables inside `__init__` — internal to the engine graph only;
     not accessible from outside.
- **List and dict field values**: dataclass fields may hold a single
  `GenericIndex`, a `list[GenericIndex]`, or a `dict[str, GenericIndex]`.
  Iteration, `len()`, and `in` flatten these to scalar indexes only.
  Field access returns the raw value.
- **`indexes` derived automatically**: the flat `model.indexes` list is built by
  collecting and deduplicating all scalar `GenericIndex` values from `inputs`,
  `outputs`, and `expose` (first-seen order).
- **Construction-time validation**: every entry in `inputs` and `outputs` must
  appear in `indexes`; a descriptive `ValueError` is raised on violation.
- **`IOProxy`** — read-only proxy exposing declared fields via attribute access,
  iteration, `len()`, and `in` membership.  `IOProxy` is generic (`IOProxy[DC]`);
  `__getattr__` returns `Any` so typed field access flows through without `cast()`.
- **Inputs contract convention and warnings**: every `GenericIndex` received as
  a constructor parameter must be declared in `Inputs`.  Two new warning classes,
  both exported from `civic_digital_twins.dt_model`, enforce this softly at
  construction time:
  - `ModelContractWarning` — `UserWarning` base for all Model I/O contract
    warnings.  Use `warnings.filterwarnings("error", category=ModelContractWarning)`
    to turn the whole family into errors; each subclass is independently filterable.
  - `InputsContractWarning(ModelContractWarning)` — emitted when a constructor
    parameter holds a `GenericIndex` (scalar, list, or dict) that is absent from
    the declared `Inputs` dataclass.  Names the offending parameter precisely.
- **Legacy `indexes=` path deprecated**: passing `indexes` explicitly emits a
  `DeprecationWarning`.  The legacy path will be removed in a future version.

**`ModelVariant` — switching between Model implementations**

- `ModelVariant(name, variants, selector)` — selects among pre-constructed
  `Model` instances that share the same I/O contract.  The active variant is
  resolved once at construction time via a plain string key, and `ModelVariant`
  then acts as a fully transparent proxy for it, usable anywhere a `Model` is
  expected.
- `inputs`, `outputs`, `expose`, `indexes`, `abstract_indexes()`,
  `is_instantiated()`, and arbitrary attribute access all delegate to the active
  variant.  Internal indexes of inactive variants are not visible through
  `model_variant.indexes`; they remain accessible via
  `model_variant.variants["key"].*`.
- **Construction-time I/O contract validation**: `inputs` and `outputs` field
  names must be identical across all declared variants; a descriptive `ValueError`
  is raised if they differ.
- Static mode only in this release; runtime selection via `CategoricalIndex` or
  `graph.Node` selector was added in the subsequent unreleased version.
- `ModelVariant` exported from `civic_digital_twins.dt_model`.

**Bologna mobility example — modular rewrite**

- `mobility_bologna.py` decomposed into three sub-models with explicit typed
  interfaces:
  - `InflowModel` — policy-modified inflow and payment statistics.
  - `TrafficModel` — baseline and modified circulating traffic.
  - `EmissionsModel` — baseline and modified NOx emissions.
- `BolognaModel` wires the three sub-models via constructor arguments; `Expose`
  collects all sub-model indexes for the engine plus named timeseries fields for
  plotting.
- `compute_kpis` updated to use `m.outputs.*`.
- `__main__` updated to use `m.expose.*` for plot data; graphs saved via
  `fig.savefig()` (headless-safe).

**Molveno overtourism example — modular rewrite**

- `molveno_model.py` decomposed into five concern sub-models with explicit typed
  interfaces: `PresenceModel` (CVs and PVs as `Outputs`), `ParkingModel`,
  `BeachModel`, `AccommodationModel`, `FoodModel`.
- Every `i_*` parameter — including uncertain `DistributionIndex` values — is an
  `Input` to the sub-model that uses it; default values are created by
  `MolvenoModel` and passed via constructors.
- `MolvenoModel` wires the five sub-models and subclasses `OvertourismModel` so
  that `OvertourismEnsemble` and `evaluate_scenario` work without modification.
- All original module-level names (`M_Base`, `CV_*`, `PV_*`, `I_P_*`) preserved
  as aliases — `overtourism_molveno.py` requires no changes.

**Model modularity documentation**

- New concept guide `docs/design/dd-cdt-modularity.md` — three-level access
  model, constructor wiring, `Inputs` contract convention, `ModelVariant`,
  decomposition axes, annotated Bologna worked example, API reference, and
  design rationale.
- `docs/design/dd-cdt-model.md` updated with dataclass-based `Model` API,
  `ModelVariant`, and `InputsContractWarning` sections.
- `docs/getting-started.md` and `README.md` updated.
- New `examples/doc/doc_modularity.py` — runnable validation for the
  modularity guide.

**Python versions**

- Python 3.14 added to the CI test matrix and PyPI classifiers.

### Deprecated

- **`indexes=` argument to `Model.__init__`**: passing a flat index list
  explicitly emits a `DeprecationWarning`.  Use the dataclass-based
  `inputs=` / `outputs=` / `expose=` API instead.  The legacy path will
  be removed in a future version.

## [0.7.0] - 2026-03-15

### Added

**Distribution indexes**

- `DistributionIndex(name, distribution, params)` — a single, distribution-agnostic
  index class that replaces the three distribution-specific classes removed below.
  `distribution` is any callable (e.g. a `scipy.stats` frozen-distribution factory)
  that accepts `**params` and returns a `Distribution`-conformant object; `params` is
  a `dict[str, Any]` forwarded verbatim to it, so scipy validates the values at
  construction time.  `DistributionIndex.params` supports full replacement
  (`idx.params = {"loc": 0, "scale": 1}`) and partial update via the Python
  dict-merge operator (`idx.params |= {"loc": 200}`).

**Engine layer — axis reduction operators**

- `project_using_min(node, axis)` — minimum value reduction along an axis.
- `project_using_max(node, axis)` — maximum value reduction along an axis.
- `project_using_std(node, axis)` — standard deviation reduction along an axis.
- `project_using_var(node, axis)` — variance reduction along an axis.
- `project_using_median(node, axis)` — median reduction along an axis.
- `project_using_prod(node, axis)` — product reduction along an axis.
- `project_using_any(node, axis)` — logical OR reduction along an axis.
- `project_using_all(node, axis)` — logical AND reduction along an axis.
- `project_using_count_nonzero(node, axis)` — count non-zero elements along an axis.
- `project_using_quantile(node, q, axis)` — quantile/percentile reduction along an axis;
  requires a quantile level `q` in the range [0, 1].

**Model layer — convenience methods**

All new axis reduction operators have corresponding convenience methods on `GenericIndex`:
- `GenericIndex.min(axis=-1)`, `GenericIndex.max(axis=-1)`, `GenericIndex.std(axis=-1)`,
  `GenericIndex.var(axis=-1)`, `GenericIndex.median(axis=-1)`, `GenericIndex.prod(axis=-1)`,
  `GenericIndex.any(axis=-1)`, `GenericIndex.all(axis=-1)`, `GenericIndex.count_nonzero(axis=-1)`,
  and `GenericIndex.quantile(q, axis=-1)`.

### Deprecated

**Python versions**

- Python 3.11 is deprecated and will be removed in a future version. Please upgrade to Python 3.12 or later.

### Removed

**Distribution indexes - Breaking changes**

- `UniformDistIndex` — use `DistributionIndex("x", scipy.stats.uniform, {"loc": 0, "scale": 1})`.
- `LognormDistIndex` — use `DistributionIndex("x", scipy.stats.lognorm, {"loc": 0, "scale": 1, "s": 0.5})`.
- `TriangDistIndex` — use `DistributionIndex("x", scipy.stats.triang, {"loc": 0, "scale": 1, "c": 0.5})`.

**Engine layer — breaking changes**

- `executor.evaluate` — use `executor.evaluate_single_node` or `executor.evaluate_nodes` as appropriate.

## [0.6.0] - 2026-03-01

### Added

**Model / simulation layer**

- `Model(name, indexes)` — replaces `AbstractModel` / `InstantiatedModel`.
  `Model.abstract_indexes()` returns indexes that require external values;
  `Model.is_instantiated()` returns `True` when all indexes are concrete.
- `Evaluation(model)` — generic evaluation bridge.
  `.evaluate(scenarios, nodes_of_interest=None, *, axes=None, functions=None)`
  consumes an `Ensemble`, builds the engine substitution dict, and returns an
  `EvaluationResult`.
- `EvaluationResult` — typed wrapper for evaluation output.
  `result[idx]` returns the raw array; `result.marginalize(idx)` computes the
  weighted expectation over the scenario dimension.  Properties: `weights`,
  `axes`, `full_shape`.
- `Evaluation.evaluate(axes=…)` grid mode — sweeps axis indexes over dense
  arrays while the ensemble provides non-axis index values.  Result arrays
  have shape `(N₀, …, Nₖ, S)`.
- `WeightedScenario = tuple[float, dict[GenericIndex, Any]]` — canonical type
  alias for a weighted model instantiation.
- `Ensemble` (Protocol) — structural protocol satisfied by any iterable of
  `WeightedScenario` tuples.
- `DistributionEnsemble(model, size, rng=None)` — samples each
  distribution-backed abstract index independently and yields `size`
  equally-weighted scenarios.  Raises `ValueError` if any abstract index is
  not distribution-backed.

**Engine layer**

- `TimeseriesIndex(name, values)` — time-indexed quantity supporting fixed
  array, placeholder, and formula modes.
- `graph.timeseries_constant(values, name)` and
  `graph.timeseries_placeholder(name)` graph nodes.
- `graph.piecewise(*clauses)` — conditional expression node; each clause is
  `(expr, cond)`.  Replaces `sympyke.Piecewise`.
- `graph.negate(node)` — unary negation node; supports `GenericIndex.__neg__`.
- `graph.expand_dims(node, axis)` and `graph.squeeze(node, axis)` — axis
  management nodes.
- `graph.project_using_sum(node, axis=-1)` and
  `graph.project_using_mean(node, axis=-1)` — axis reduction nodes that
  always preserve the reduced axis as size 1.

**Examples and documentation**

- `examples/mobility_bologna/` — Bologna mobility example using the direct
  pattern (`DistributionEnsemble` + `Evaluation`).
- `examples/overtourism_molveno/` — Molveno overtourism example using the
  vertical extension pattern (`OvertourismModel`, `OvertourismEnsemble`, grid
  evaluation, sustainability field).
- `docs/getting-started.md` — step-by-step tutorial covering both usage patterns.
- `docs/design/dd-cdt-engine.md` — design document for the engine layer.
- `docs/design/dd-cdt-model.md` — design document for the model/simulation layer.

### Changed

- `graph.project_using_sum` / `graph.project_using_mean` now **always**
  preserve the reduced axis as a size-1 dimension (keepdims semantics).
  Previously the axis was collapsed (e.g. shape `(3, 3)` reduced to `(3,)`
  along axis 0); now the result shape is `(1, 3)`.
- `Index(name, value)` — `cvs` keyword argument removed (was unused metadata).
- `TimeseriesIndex(name, values)` — `cvs` keyword argument removed.
- `examples/` restructured into two sub-packages:
  `examples/mobility_bologna/` and `examples/overtourism_molveno/`.
- Design document renamed from `dd-000-engine.md` to `dd-cdt-engine.md`.

### Removed

**Model / simulation layer — breaking changes**

- `AbstractModel` — use `Model`.
- `InstantiatedModel` — use `WeightedScenario`-based `Evaluation.evaluate()`.
- `Evaluation` (old signature `Evaluation(inst, ensemble)` with
  `evaluate_grid()` / `evaluate_usage()`) — use `Evaluation(model).evaluate(scenarios, axes=…)`.
- `SustainabilityEvaluation` — sustainability field is now computed as
  explicit post-processing in `examples/overtourism_molveno/overtourism_molveno.py`.
- `dt_model.ensemble` shim package.
- `SymIndex` — use formula-mode `Index(name, node)` instead.
- `ContextVariable`, `CategoricalContextVariable`,
  `UniformCategoricalContextVariable`, `ContinuousContextVariable`,
  `PresenceVariable`, `Constraint` — moved from the core library to
  `examples/overtourism_molveno/overtourism_metamodel.py`.
- `sympyke` module (`dt_model.internal.sympyke`) — removed entirely.
  Use `graph.piecewise()` and `GenericIndex.__eq__` directly.
- `dt_model.symbols` subpackage — index types now live in `dt_model.model.index`.
- `dt_model.internal` subpackage — removed.

**Engine layer — breaking changes**

- `graph.reduce_sum` / `graph.reduce_mean` — use
  `graph.project_using_sum` / `graph.project_using_mean`.
- `graph.function` alias — use `graph.function_call`.
- `graph.timeseries_constant.times` attribute.
- `executor.evaluate_dag`, `executor.evaluate_trees`,
  `executor.evaluate_single_tree` — use `executor.evaluate_nodes`.
- `engine/frontend/forest.py` and `engine/frontend/ir.py` — moved to the
  experimental JIT branch; no longer part of the public surface.
- `numpybackend/jit.py` — renamed to `numpybackend/numpy_ast.py`
  (internal; experimental, unmerged).

## [0.5.0] - 2025-07-14

[Unreleased]: https://github.com/fbk-most/civic-digital-twins/compare/v0.13.0...HEAD
[0.13.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/fbk-most/civic-digital-twins/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/fbk-most/civic-digital-twins/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/fbk-most/civic-digital-twins/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/fbk-most/civic-digital-twins/releases/tag/v0.5.0
