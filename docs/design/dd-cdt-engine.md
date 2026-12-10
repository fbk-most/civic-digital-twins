<!-- SPDX-License-Identifier: Apache-2.0 -->

# DSL Compiler Engine

|              | Document data                                  |
|--------------|------------------------------------------------|
| Author       | [@bassosimone](https://github.com/bassosimone) |
| Co-authors   | [@pistore](https://github.com/pistore)         |
| Last-Updated | 2026-12-08                                     |
| Status       | Draft                                          |
| Approved-By  | N/A                                            |

The [dt_model](../../civic_digital_twins/dt_model) package includes
[engine](../../civic_digital_twins/dt_model/engine):
a compiler for an embedded domain specific language (DSL). We use this
DSL to represent computations required to evaluate the satisfiability
of civic-digital-twin models constraints.

(See the [Appendix](#appendix) for a glossary.)

## TL;DR

This section provides a compact introduction to the compiler design
and architecture. Subsequent sections provide a more gentle
introduction to the topic — along with examples — and explain
the design rationale more in detail.

**DSL.** The programmer writes DSL code, either directly or indirectly, i.e.,
using classes defined in the [dt_model](../../civic_digital_twins/dt_model)
package. Each operation in the DSL defines a *node*. The programmer may
add explicit type annotation to nodes. In such a case, a static type
checker, such as [pyright](https://github.com/microsoft/pyright), will
produce static type checking errors when trying to mix nodes having
incompatible types. The errors will be rendered in visual editors as
red error squiggles. Type annotation is optional and gradual. Any unannotated node
is implicitly annotated with the `Unknown` type. Operations involving
nodes using the `Unknown` type *are not* type checked. This allows untyped
DSL code to be written quickly, but disables static checking on
operations involving those nodes.

**Placeholders and Constants.** The DSL allows the programmer to include
scalar constant values (including strings, numbers, and bools) and
placeholders. A placeholder represents a value that will be provided
by the programmer at evaluation time.

**User-Defined Functions.** The DSL allows the programmer to include
nodes representing user-defined functions. Each user-defined function
takes in input an arbitrary number of nodes and produces in output
a single node. When lowering the code to [NumPy](https://github.com/numpy/numpy),
user defined functions are transformed into concrete functions taking
in input zero or more `np.ndarray` and returning a `np.ndarray`.

**DAG.** The written DSL code is as a [directed acyclic graph](
https://en.wikipedia.org/wiki/Directed_acyclic_graph) (DAG).

**Support for Multiple Backends.** The DAG may be evaluated by distinct
backends. Currently, we only implement a [NumPy](https://github.com/numpy/numpy)
backend. However, the code can easily be extended to support other
backends, such as [TensorFlow](https://github.com/tensorflow/tensorflow).
Because of this possibility, the compiler is conceptually split into
a backend-agnostic *frontend* and specific *backends*.

**NumPy Evaluation.** To evaluate a DAG we evaluate its topologically
sorted nodes. The evaluation uses a *State* data structure (functionally
equivalent to a dictionary mapping a node to the `np.ndarray` result of
its evaluation). The evaluation algorithm uses a Python-based interpreter
that maps nodes to the corresponding NumPy operations, reads required node
values from the State, and writes results back to the State. Each node is
evaluated at most once. An experimental JIT compilation strategy using
[Numba](https://github.com/numba/numba) is explored on the
`experimental/jit` branch; see draft [#109](https://github.com/fbk-most/civic-digital-twins/pull/109).
There is no active work on this track at the moment.

## End-To-End Example

```python
import numpy as np

from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor


# Define a quantity kind, so a type checker rejects accidentally
# mixing this node's values with an unrelated quantity
class VehicleCount:
    """Represents a count of vehicles."""


# Define a type-aware DAG
a = graph.placeholder[VehicleCount]("a")
b = graph.placeholder[VehicleCount]("b")
k0 = graph.constant(3, name="k0")
c = a + b * k0
c1 = graph.function_call("reduce", c)
d = a * k0 - b
d1 = graph.function_call("reduce", d)

# Obtain a topological ordering for the nodes of interest
nodes = linearize.forest(c1, d1)

# Setup initial state including placeholder values
# and the user-defined function `reduce`
state = executor.State(
    values={
        a: np.asarray([100, 10, 1]),
        b: np.asarray([200, 20, 2]),
    },
    functions={
        "reduce": executor.NumpyBackend.adapt(
            lambda n: np.divide(n, np.asarray(5)),
        ),
    },
)

# Evaluate nodes in topological order
executor.evaluate_nodes(state, *nodes)

# Print the results
print(state.get_node_value(c1))
print(state.get_node_value(d1))
```

To observe the program running, save it as `examples/complete.py`
then execute the following commands:

```bash
export DTMODEL_ENGINE_FLAGS=trace
uv run python examples/complete.py
```

This command will trace the evaluation of each node in the
graph using NumPy and produce the computation results. We will
provide more information on the compiler and the tracing
format in the subsequent sections.

## Architecture

The compiler is logically split into a *frontend* and *backends*
specific to the computational library to use. As of 2025-07-30, the
compiler architecture consists of:

1. a [frontend](../../civic_digital_twins/dt_model/engine/frontend)
that deals with a directed acyclic graph (DAG) representing the
computation through Python classes that resembles
[NumPy](https://github.com/numpy/numpy)'s API.

2. a [numpybackend](../../civic_digital_twins/dt_model/engine/numpybackend)
that evaluates the DAG using [NumPy](https://github.com/numpy/numpy).

Additional backends will take the `<backend>backend` name. For example:
`tensorflowbackend`, `jaxbackend`.

## Main Modules: a Quick Reference

| Module | Responsibility |
| ------ | -------------- |
| [`atomic/__init__.py`](../../civic_digital_twins/dt_model/engine/atomic/__init__.py) | Atomic counters. |
| [`compileflags/__init__.py`](../../civic_digital_twins/dt_model/engine/compileflags/__init__.py) | Compile flags definition. |
| [`frontend/graph.py`](../../civic_digital_twins/dt_model/engine/frontend/graph.py) | Node types and gradually-typed DSL. |
| [`frontend/linearize.py`](../../civic_digital_twins/dt_model/engine/frontend/linearize.py) | Topological sorting. |
| [`numpybackend/executor.py`](../../civic_digital_twins/dt_model/engine/numpybackend/executor.py) | Main executor interface. |
| [`numpybackend/kernels.py`](../../civic_digital_twins/dt_model/engine/numpybackend/kernels.py) | NumPy implementations of the operators that are not plain NumPy calls, shared by the executor and the generated code. |
| [`numpybackend/numpy_ast.py`](../../civic_digital_twins/dt_model/engine/numpybackend/numpy_ast.py) | Graph-to-NumPy AST translation (debugging). |

## Overall Data Flow

```mermaid
flowchart TD
    A[Gradually-Typed DAG<br/>frontend/graph.py] --> B[Topological Sort<br/>frontend/linearize.py]
    B --> C[np.ndarray<br/>numpybackend/executor.py]
    style A fill:#f0f8ff,stroke:#333,stroke-width:1px
    style B fill:#f5fff5,stroke:#333,stroke-width:1px
    style C fill:#fffaf0,stroke:#333,stroke-width:1px
```

## frontend/graph.py: Writing a DAG

The corresponding module is [frontend/graph.py](../../civic_digital_twins/dt_model/engine/frontend/graph.py).

In principle, end-users should not need to write DAGs by hand. The
examples here are for understanding internals and testing. In production,
DAGs are generated *indirectly* by the
[dt_model](../../civic_digital_twins/dt_model) package.

The following example shows how one could write a simple DSL:

```python
# Import the `graph` module for manually writing the DAG
from civic_digital_twins.dt_model.engine.frontend import graph

# Define the inputs for the DAG (aka "placeholders").
a = graph.placeholder("a")
b = graph.placeholder("b")

# Define constants used in the DAG. Constants may also be
# specified inline without bothering to create them.
scale = graph.constant(1024)

# Compute a node named `c` using specific operations
c = graph.exp(a) + 55 / a

# Compute a node named `d` using specific operations
d = c * b + scale

# Compute a node named `e` using specific operations
e = graph.power(a, c) * 144
```

This DAG that combines input placeholders (`a` and `b`) and operations (`+`,
`-`, `*`, `/`, `graph.exp`, and `graph.power`) to produce specific outputs
(`c`, `d`, and `e`). Please, feel encouraged to create a file named
`examples/design.py` to try for yourself the examples in this tutorial. To
run the file, use `uv run python examples/design.py`.

To enable optional static type checking of DSL graphs, you
can annotate nodes with types using Python's generics syntax. This
way you will know if you're mixing "apples and oranges". For
example, you could write the following:

```python
# ...


class Apple:
    """Represent apples."""


class Orange:
    """Represent oranges."""


# Explicitly say that the placeholders are oranges
a = graph.placeholder[Orange]("a")
b = graph.placeholder[Orange]("b")

# Explicitly say that the constants are oranges
scale = graph.constant[Orange](1024)

# ...
```

This ensures that static type checkers, such as
[pyright](https://github.com/microsoft/pyright), produce
static type errors — rendered as squiggles by editors
such as VSCode — when mixing apples and oranges. For example,
the following code mixes incompatible types:

```python
# ...

# Explicitly say that the placeholders are oranges
a = graph.placeholder[Orange]("a")
b = graph.placeholder[Orange]("b")

# Oops, scale is now an apple and not an orange!
scale = graph.constant[Apple](1024)

# ...

# This line produces static typing errors because the
# operation is mixing apples and oranges.
d = c * b + scale
```

In practice, assigning distinct types to distinct nodes is
beneficial to avoid programming mistakes, especially when a
model mixes several *kinds* of quantity — population counts,
currency, probabilities, temperatures. `T` names the quantity
a node represents, so a static type checker flags an accidental
`vehicle_count + euros`. It says nothing about array shape: a
node's actual axes (time, space, ensemble, ...) are tracked
separately, at runtime, by the axis-labeling machinery described
in [`dd-cdt-model.md`](dd-cdt-model.md) — two nodes can share a
`T` while carrying entirely different axes, or carry the same
axes while representing unrelated quantities.

Regarding how `graph.py` could be implemented, a very simplified
implementation looks like this:

```python
# === Extremely simplified `graph.py` implementation (illustrative only) ===


class Node[T]:
    def __init__(self, name: str) -> None:
        self.name = name

    def __add__(self, other: Node[T]) -> Node[T]:
        return add(self, other)

    # ...


class placeholder[T](Node[T]):
    def __init__(self, name: str) -> None:
        super.__init__(name)


class constant[T](Node[T]):
    def __init__(self, value: int | float, name: str = "") -> None:
        super.__init__(name)
        self.value = value


class add[T](Node[T]):
    def __init__(self, left: Node[T], right: Node[T], name: str = "") -> None:
        super.__init__(name)
        self.left = left
        self.right = right

# ...
```

Basically:

1. We define a generic node and reimplement all the special
operations such as `__add__` so that we can write `a + b` where
`a` and `b` are nodes to obtain an `add` instance.

2. Inputs (i.e., `constant` and `placeholder`) just hold the
related name and value of the node.

3. Operations are nodes that refer to their operands.

Note that we use lowercase names for classes
(a [PEP8](https://peps.python.org/pep-0008/) violation)
because we want names compatible with NumPy (e.g., we want
`graph.add` to correspond to `np.add`).

Additionally, the `graph.function_call` node allows to create
a node that will call a user-defined function. For example:

```python
# ...

f = graph.function_call("reduce", c, d, e)
```

The programmer will need to supply at evaluation time an
implementation of reduce that looks like this:

```python
def reduce(c: np.ndarray, d: np.ndarray, e: np.ndarray) -> np.ndarray: ...
```

In the next section, we will start to play around to understand
what is the structure of this DAG that we have created.

### Conditional and Variant Nodes

`graph.py` provides operations for multi-branch conditional computation and runtime
variant dispatch.

**`multi_clause_where`**

`graph.multi_clause_where` is an N-way conditional node backed by `np.select`.  It accepts a
sequence of `(condition_node, value_node)` clause pairs and a `default_value` node; the executor
evaluates all branches eagerly and returns the first-matching value per element.
`graph.piecewise` is syntactic sugar over `multi_clause_where`.

**`exclusive_multi_clause_where` and `variant_selector`**

From the executor's point of view, `exclusive_multi_clause_where` is **identical** to 
`multi_clause_where`: it evaluates all branches eagerly via `np.select` and returns the 
first-matching value.  The difference is semantic — it declares that its branches are mutually 
exclusive (at most one condition is `True` per element).  The evaluation layer exploits this 
contract to skip branch evaluation when it already knows which branch is active; the executor 
itself remains oblivious.

`variant_selector` is a no-op node from the executor's perspective: it stores a sentinel value and
is otherwise skipped.  Its purpose is to make the split point of a conditional evaluation visible
to graph traversal — it carries the selector node, the branch output nodes, and the merge nodes as
explicit graph dependencies, so `linearize.forest` can reach the full structure.

These three nodes are used by the model layer to implement runtime `ModelVariant` dispatch.  See
[`dd-cdt-modularity.md`](dd-cdt-modularity.md#runtime-variant-selection) for the model-layer
perspective.

### Domain-Carrying Nodes

In addition to scalar `constant` and `placeholder`, `graph.py` provides
two nodes for representing array data shaped by one or more DOMAIN axes
(time, a spatial grid, or any combination):

- **`graph.array_constant(values, axes, name="")`** — stores a fixed array
  of values, one dimension per axis in `axes`.  At evaluation time the
  executor converts it to a `np.ndarray` of the corresponding shape.

- **`graph.array_placeholder(name, axes)`** — a placeholder whose value is
  an array of the declared shape, supplied at evaluation time (e.g. a
  measured time-series).

A timeseries is simply the common case of `axes=(TIME_AXIS,)`. Earlier
versions of this module had dedicated `timeseries_constant`/
`timeseries_placeholder` node types; once `array_constant`/`array_placeholder`
gained generic `axes=` support, those became redundant and were removed —
shape, including a timeseries' shape, lives entirely in `axes` rather than in
the node type.

Example:

```python
import numpy as np
from civic_digital_twins.dt_model.engine.frontend import graph
from civic_digital_twins.dt_model.axes import TIME_AXIS

# A fixed time series (e.g. 24 hourly demand values)
demand = graph.array_constant(np.arange(24, dtype=float), axes=(TIME_AXIS,), name="demand")

# A placeholder for an externally supplied time series
traffic = graph.array_placeholder("traffic", axes=(TIME_AXIS,))

# Formulas can combine domain-carrying nodes with scalar nodes
scaled = demand * graph.constant(0.5)
```

The executor evaluates domain-carrying nodes in the same way as scalar nodes;
the difference is purely in the shape of the resulting `np.ndarray`.

### Axis Management

`graph.py` provides axis reduction and reshaping operations for arrays produced by other
nodes.  These are essential when combining values that live in different
broadcast dimensions (e.g. scalar model parameters versus multi-dimensional
evaluation grids).

#### Axis Reduction Operators

All axis reduction operators reduce `node` along a semantic
[`Axis`](../../civic_digital_twins/dt_model/axes.py),
with the reduced axis *preserved* as size 1 (keepdims
semantics). There is no default; callers always pass `axis=` explicitly,
e.g. `axis=TIME_AXIS`. The axis must be one of the DOMAIN axes of the
evaluation; the NumPy backend raises `UnsupportedOperation` otherwise.

A reduction ranges over the axis's full length, including where the operand
is stored with size 1 along it (a value constant along the axis): the sum of
a constant 10 over an axis of length 4 is 40. The same holds for the
per-axis operators (`shift`, `roll`, `cumulative`, `diff`, `gradient`,
`laplacian`). Over an axis of length 0, `sum` and `count_nonzero` give 0,
`prod` 1, `any` `False`, `all` `True`; `mean`, `std`, `var` and `median`
give NaN (NumPy's behaviour); `min`, `max` and `quantile` raise
`ValueError`.

Each operator is also available as a same-named method directly on
`graph.Node` — `node.sum(axis=TIME_AXIS)` is equivalent to
`graph.project_using_sum(node, axis=TIME_AXIS)` — so a raw node produced by
combining other nodes (e.g. `a * b`) does not need to be wrapped in
anything to call it. `axis` is required either way; the engine layer never
defaults it from an axis's semantic role.

| Operation | NumPy Equivalent | Description |
| --------- | --------------- | ----------- |
| `graph.project_using_sum(node, axis=TIME_AXIS)` | `np.sum(..., keepdims=True)` | Sum reduction |
| `graph.project_using_mean(node, axis=TIME_AXIS)` | `np.mean(..., keepdims=True)` | Mean reduction |
| `graph.project_using_min(node, axis=TIME_AXIS)` | `np.min(..., keepdims=True)` | Minimum reduction |
| `graph.project_using_max(node, axis=TIME_AXIS)` | `np.max(..., keepdims=True)` | Maximum reduction |
| `graph.project_using_std(node, axis=TIME_AXIS)` | `np.std(..., keepdims=True)` | Standard deviation |
| `graph.project_using_var(node, axis=TIME_AXIS)` | `np.var(..., keepdims=True)` | Variance |
| `graph.project_using_median(node, axis=TIME_AXIS)` | `np.median(..., keepdims=True)` | Median |
| `graph.project_using_prod(node, axis=TIME_AXIS)` | `np.prod(..., keepdims=True)` | Product reduction |
| `graph.project_using_any(node, axis=TIME_AXIS)` | `np.any(..., keepdims=True)` | Logical OR reduction |
| `graph.project_using_all(node, axis=TIME_AXIS)` | `np.all(..., keepdims=True)` | Logical AND reduction |
| `graph.project_using_count_nonzero(node, axis=TIME_AXIS)` | `np.count_nonzero(..., keepdims=True)` | Count non-zero elements |
| `graph.project_using_quantile(node, axis=TIME_AXIS, q=0.5)` | `np.quantile(..., q, keepdims=True)` | Quantile (with q parameter) |

#### Index Methods (High-Level API)

`GenericIndex` provides convenience wrapper methods for all axis reduction operators:
`sum()`, `mean()`, `min()`, `max()`, `std()`, `var()`, `median()`, `prod()`,
`any()`, `all()`, `count_nonzero()`, and `quantile(q)`. These are the recommended
way to use axis reduction operations at the model layer. Unlike the
`graph.Node` methods above, `axis` is optional here: it defaults to the
index's unique DOMAIN axis, raising if there isn't exactly one (see
[`GenericIndex`](dd-cdt-model.md#genericindex)). The same distinction
applies to the per-axis operators `shift()`, `roll()`, `diff()`, and
`cumulative()`, also mirrored on `graph.Node` with `axis` required. These
follow the order of the positions along the axis, so they raise
`ValueError` on an axis typed `SetType`, whose members have no order — the
node classes (`graph.shift`, `graph.roll`, `graph.cumulative`) included.

> **Note on keepdims semantics.**
> All axis reduction operations always preserve the reduced axis as a size-1 dimension.
> Callers that previously relied on axis *collapsing* (the 0.5.0 default)
> must now use `np.squeeze` on the result.

#### Broadcasting

`node.broadcast(*axes)` returns a node considered to also carry each axis
in *axes* not already present in `node.output_axes`, its value constant
along the new ones, each over its full length — `graph.broadcast_to` under
the hood, or `node` itself unchanged if every axis is already there. It exists because a
formula's `output_axes` is *inferred*, not declared: `Index(..., axes=...)`
only *verifies* the inference (see [`Index`](dd-cdt-model.md#index)), so
there is no way to make a node carry an axis it doesn't structurally
reference except by referencing it.

`broadcast_to` is a purely structural declaration at the frontend level —
it says nothing about how a backend must evaluate it, only that the
resulting node's `output_axes` widens. What that widening is *for*, at the
frontend/model layer, holds regardless of backend: it's what `Index(...,
axes=...)` verification, `GenericIndex` default-axis resolution, and
`AxesInferenceWarning` inspect. Whether producing the actual array costs
anything is left to each backend. The numpy backend happens to need zero
work: every node's *evaluated* array is already padded to the evaluation's
full DOMAIN-axis block regardless of what that node's own `output_axes`
declares — see `numpybackend.executor.align_to_domain_block` and the
leaf-padding convention it implements (every `array_constant`/
`array_placeholder` is padded to the full domain block when read, and
ordinary numpy broadcasting preserves that padding through every
downstream computed node) — so `_eval_broadcast_to` is a pure passthrough
there, and the axis-aware operators expand an operand stored at size 1 to
the axis's length (resolved for each evaluation before it runs) as a
read-only view. A different backend without that convention would be free to
implement `broadcast_to` as an actual reshape instead; nothing in the
frontend's contract rules that out.

`GenericIndex.broadcast(*axes)` delegates to the same-named `graph.Node`
method, exactly like the axis reduction methods above.

#### Replacing axes

`node.replace_axis(old, new)` and `node.replace_axes({old: new, ...})`
return a `graph.replace_axes` node: the same value, carried by other DOMAIN
axes. Each target takes its source's place in `output_axes`, refined with
what the source declares (`axes.replaced_axis`); all pairs apply at once, so
`{a: b, b: a}` swaps two axes. The node must carry every source, and no
target that is not also a source; types must merge by refinement. A source
and its target have one length in an evaluation. The NumPy backend
evaluates the node as a transposed view of the DOMAIN block
(`kernels.replace_axes`). `GenericIndex.replace_axis`/`replace_axes`
delegate to these methods; see
[Moving a value between axes](dd-cdt-model.md#moving-a-value-between-axes).

#### Looking up along an axis

`graph.take(node, codes, axis)` (or `node.take(codes, axis)`) reads `node`
along the DOMAIN axis `axis` at the positions `codes` name, as
`numpy.take`. Its `output_axes` are the node's with `axis` replaced, in
place, by the axes of `codes`; an axis carried by both appears once. The
node must carry `axis` and `codes` must not. On an axis declaring labels,
codes are labels, otherwise integer positions (`graph.take_positions`
converts and checks them). The labels are the evaluation's: the backend
merges `axis` with the evaluation's axis of that name. Constant codes are
checked when the node is built as far as the evaluation cannot change
(`graph.check_constant_codes`). 
The NumPy backend expands the table to full extent along the axis,
then gathers with `np.take_along_axis`, broadcasting the table and the codes
along every other dimension (`kernels.take`). `GenericIndex.take` delegates
to this method; see
[Looking up a table at each entity's category](dd-cdt-model.md#looking-up-a-table-at-each-entitys-category).

#### Adding up into the members of an axis

`graph.group_sum(node, codes, axis, over=...)` (or
`node.group_sum(codes, axis, over=...)`) is the mirror of `take`: it adds up
`node` into the positions along the DOMAIN axis `axis` that `codes` name.
`over` lists the DOMAIN axes of `codes` to add up along (by default, the one
DOMAIN axis `codes` carries). Its `output_axes` are those of the node and
the codes, with the axes in `over` replaced by `axis`; its
`axis_arguments` are `axis` and the axes in `over`. Neither the node nor
the codes may carry `axis`, which may be declared generic: the length and
the labels come from the evaluation (`kernels.evaluation_axis` merges the
axis with the evaluation's and takes its resolved length). Codes are
converted and checked as for `take` (`graph.take_positions`; constant codes
at construction with `graph.check_constant_codes`). The NumPy
backend expands the node and the codes to full extent along the axes in
`over`, then adds each value into its position with `np.add.at`,
broadcasting along every other dimension (`kernels.group_sum`).
`GenericIndex.group_sum` delegates to this method; see
[Adding up entity values into the members of an axis](dd-cdt-model.md#adding-up-entity-values-into-the-members-of-an-axis).

#### Positions along an axis

`graph.positions(axis)` is a node with no operand over the DOMAIN axis
`axis`, whose value is the position of each member, 0 to n-1. Its length
is the evaluation's, as for `group_sum`. The NumPy backend builds it with
`np.arange`, with size 1 along the other DOMAIN dimensions and no
leading dimensions (`kernels.positions`). See
[Positions along an axis](dd-cdt-model.md#positions-along-an-axis).

#### Accepting Index-Like Objects: the `HasNode` Protocol

Graph-building functions (e.g. arithmetic operators, `graph.function_call`)
accept a `HasNode[T]` object anywhere a `Node[T]` is expected — a
`@runtime_checkable` `Protocol` for anything exposing a `.node` property.
Every [`GenericIndex`](dd-cdt-model.md#genericindex) subclass in `dt_model`
(the model layer's `Index`/`TimeseriesIndex`/etc. hierarchy — see
`dd-cdt-model.md`) implements it, so callers can pass an `Index`/
`TimeseriesIndex` object directly (e.g. `a + some_index`) without manually
unwrapping `some_index.node` first; the frontend's `ensure_node()` helper
already does this unwrapping at runtime, and
`HasNode` exists purely to make static type checkers accept the same
call sites.

## Printing DAG Nodes

Once we have a DAG, we can dump its internal representation by
using `print` on each node in the DAG.

For example, `print(a)` produces the following output:

```python
n1 = graph.placeholder(name="a", default_value=None)
```

As you can see, a node's string representation is valid Python
code. This is done on purpose. Nodes (and trees), when formatted
to string, produce the code they correspond to.

Let us now check more in detail the meaning of the printed code:

1. we are assigning to `n1` to indicate that the relevant
node is associated with the unique ID `1` (each node is
assigned a unique ID when it is created using the `engine/atomic`
package).

2. `graph.placeholder` is the node type constructor.

3. `name="a"` indicates that the placeholder name is `a`.

4. `default_value=None` indicates that there is no default
value associated with the placeholder.

Similarly, `print(scale)` produces the following output:

```python
n3 = graph.constant(value=1024, name="")
```

So far, we have dumped constants and placeholders, which are
simple to understand. If we `print(c)`, instead, we get:

```python
n7 = graph.add(left=n4, right=n6, name="")
```

This tells us that the node with ID `7` performs the sum of nodes
`4` and `6`. Note that `name` is empty: unlike `n1`'s `"a"` and
`c`'s Python variable name, node names are *not* auto-populated from
the assigned Python identifier — `c` only carries a `name` if one is
passed explicitly, hence `graph.exp(a) + 55 / a` gives an unnamed node.
We cannot see nodes `4` and `6` just by dumping `c`. To see what it
means to compute `c`, we need topological sorting, which is the
topic covered by the next section.

By the way, this code-like representation of a node where we have:

```
<targetNode> = <operation>(<operandNodes>)
```

is called [Static-Single-Assignment (SSA) form](https://en.wikipedia.org/wiki/Static_single-assignment_form).

## frontend/linearize.py: Topological Sorting

[Topological sorting](https://en.wikipedia.org/wiki/Topological_sorting)
means producing a linear "plan" to compute a given node.

The corresponding module is [frontend/linearize.py](../../civic_digital_twins/dt_model/engine/frontend/linearize.py).

Let us use `linearize.forest` to produce a topological sorting for `c`:

```python
# ...

# Let's import the linearize module
from civic_digital_twins.dt_model.engine.frontend import linearize

# Let's generate the plan for producing `c`
plan = linearize.forest(c)

# Let's print all the related nodes in evaluation order
for node in plan:
    print(node)
```

(The operation is called `linearize.forest` because it takes in
input multiple tree roots — e.g., `linearize.forest(a, b, c)` — thus
linearizing a forest of trees embedded into the DAG.)

This is the output that we get:

```python
n1 = graph.placeholder(name="a", default_value=None)
n4 = graph.exp(node=n1, name="")
n5 = graph.constant(value=55, name="")
n6 = graph.divide(left=n5, right=n1, name="")
n7 = graph.add(left=n4, right=n6, name="")
```

This plan basically tells us that to produce `c`, which is
`n7` (i.e., the node with ID equal to `7`):

1. we need the `n1` placeholder node.

2. we compute the `exp` of `n1` and assign to `n4`

3. we need the constant `55` as `n5`.

4. we perform `n5 / n1` and assign to `n6`.

5. we perform `n4 + n6` and assign to `n7` (our result).

Note that the above representation is just a more verbose
way of writing the original code:

```python
a = graph.placeholder("a")
c = graph.exp(a) + 55 / a
```

Also, note that when we perform a topological sorting targeting
`c`, we only see the relevant DAG nodes. This makes sense because
we are basically selecting the subgraph tree rooted in `c`.

With topological sorting, we have a powerful and sufficient way of transforming
a DAG into an actionable sequence of operations that the executor can evaluate
step by step.

`linearize.forest` also accepts an optional `boundary: set[graph.Node] | None`
keyword argument: traversal stops at any node in `boundary` instead of
recursing into its operands. This is used to linearize a partial subgraph —
e.g. for incremental/regional evaluation, where a previously evaluated
sub-tree's root nodes are passed as the boundary so they are treated as
already-computed leaves rather than being re-visited.

## numpybackend/executor.py: NumPy Evaluator Interface

The [numpybackend/executor.py](../../civic_digital_twins/dt_model/engine/numpybackend/executor.py)
module evaluates a sequence of topologically sorted graph nodes and produces numeric results.

The `executor` is associated with a *State* data structure that maps each
`graph.Node` to its `np.ndarray` result.  A barebone implementation looks like:

```python
# === Extremely simplified executor implementation (illustrative only) ===

# Define the empty state
state: dict[graph.Node, np.ndarray] = {}

# Assign the placeholder values
state[a] = np.asarray(4)
state[b] = np.asarray(2)

# Define the evaluator function
def evaluate_nodes(state: dict[graph.Node, np.ndarray], *nodes: graph.Node) -> None:
    for node in nodes:

        # compute each node at most once
        if node in state:
            continue

        # execute the proper action depending on the node type
        if isinstance(node, graph.add):
            state[node] = np.add(state[node.left], state[node.right])
            continue

        # ...
```

In terms of the *actual* usage, the following code illustrates
how you can use the executor in your code:

```python
# ...

import numpy as np

from civic_digital_twins.dt_model.engine.frontend import linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor

# create state with placeholder values
state = executor.State(
    values={
        a: np.asarray(4),
        b: np.asarray(2),
    }
)

# obtain a topological ordering covering the nodes of interest
nodes = linearize.forest(c, d, e)

# evaluate all nodes in order
executor.evaluate_nodes(state, *nodes)

# print the "d" result
print(state.get_node_value(d))
```

This code runs an implementation *conceptually* similar to the
one we described above. In compiler terms, this is an interpreter,
written in Python, using node-indexed memory locations (i.e.,
the state) to remember values and make them available to
subsequent operations. We evaluate nodes *at most once* to
avoid performing redundant work. If you need to re-evaluate
a model, you should start from an empty state. However, note
that you can prepopulate the state, if that's needed. Basically,
the current state represents the memory snapshot after the
evaluation of all the nodes evaluated so far.

## Tracing execution with `DTMODEL_ENGINE_FLAGS`

The `DTMODEL_ENGINE_FLAGS` environment variable allows to
automatically trace the execution. So, for example, if you
saved your program as `example/basic.py`, the following
`bash` commands:

```bash
export DTMODEL_ENGINE_FLAGS=trace
uv run python example/basic.py
```

Produces the following output:

```python
# n1 = graph.placeholder(name='a', default_value=None)
n1 = np.asarray(4)
# shape: ()
# dtype: int64
# value:
# 4

# n2 = graph.placeholder(name='b', default_value=None)
n2 = np.asarray(2)
# shape: ()
# dtype: int64
# value:
# 2

# n3 = graph.constant(value=1024, name='')
n3 = np.asarray(1024)
# shape: ()
# dtype: int64
# value:
# 1024

# n5 = graph.constant(value=55, name='')
n5 = np.asarray(55)
# shape: ()
# dtype: int64
# value:
# 55

# n11 = graph.constant(value=144, name='')
n11 = np.asarray(144)
# shape: ()
# dtype: int64
# value:
# 144

# n4 = graph.exp(node=n1, name='')
n4 = np.exp(n1)
# shape: ()
# dtype: float64
# value:
# 54.598150033144236

# n6 = graph.divide(left=n5, right=n1, name='')
n6 = np.divide(n5, n1)
# shape: ()
# dtype: float64
# value:
# 13.75

# n7 = graph.add(left=n4, right=n6, name='')
n7 = np.add(n4, n6)
# shape: ()
# dtype: float64
# value:
# 68.34815003314424

# n10 = graph.power(left=n1, right=n7, name='')
n10 = np.power(n1, n7)
# shape: ()
# dtype: float64
# value:
# 1.4115186353908455e+41

# n12 = graph.multiply(left=n10, right=n11, name='')
n12 = np.multiply(n10, n11)
# shape: ()
# dtype: float64
# value:
# 2.0325868349628174e+43

# n8 = graph.multiply(left=n7, right=n2, name='')
n8 = np.multiply(n7, n2)
# shape: ()
# dtype: float64
# value:
# 136.69630006628847

# n9 = graph.add(left=n8, right=n3, name='')
n9 = np.add(n8, n3)
# shape: ()
# dtype: float64
# value:
# 1160.6963000662886
```

Note that the output is valid Python code (you just need to add `import numpy as np`
at the top to make the script valid). For each node, we print:

1. a comment showing the actual node;
2. valid Python code showing the equivalent NumPy operation;
3. the shape, dtype, and value as comments.

Note that we use `np.asarray` to create constants and placeholders.

## More `DTMODEL_ENGINE_FLAGS` goodies

The `DTMODEL_ENGINE_FLAGS` allows to set compiler
flags using an environment variable. However, you can also
set flags programmatically. For example, you can take advantage
of `compileflags.BREAK` to stop the execution *after* a node has
been evaluated:

```python
# ...

# import the compileflags package to get flags values
from civic_digital_twins.dt_model.engine import compileflags

flags: int = 0
flags |= compileflags.TRACE  # print each node and its value
flags |= compileflags.BREAK  # stop after evaluating a node

# create state with placeholder values
state = executor.State(
    values={
        a: np.asarray(4),
        b: np.asarray(2),
    },
    flags=flags,
)

# ...
```

## User-Defined Functions

Use `executor.NumpyBackend.adapt` to bind an ordinary Python callable
to the numpy array convention and register a user-defined function.

The following code shows some usage examples:

```python
import numpy as np

from civic_digital_twins.dt_model.engine.frontend import graph, linearize
from civic_digital_twins.dt_model.engine.numpybackend import executor

# Define just two constants to operate on
k0 = graph.constant(100)
k1 = graph.constant(50)
k2 = graph.constant(117)
k3 = graph.constant(1000)

# Call a function that takes arguments in positional order
scaled1 = graph.function_call("scale1", k0, k1)

# Call a function that takes keyword arguments
scaled2 = graph.function_call("scale2", k0=k0, k1=k1)

# Call a function that takes a mixture of arguments
scaled3 = graph.function_call("scale3", k0, k1, k2=k2, k3=k3, scaled2=scaled2)

# Obtain a topological ordering for the nodes of interest
nodes = linearize.forest(scaled1, scaled2, scaled3)

# Initialize the evaluation state
state = executor.State(
    values={},
    functions={
        "scale1": executor.NumpyBackend.adapt(
            lambda k0, k1: np.add(k0, k1),
        ),
        "scale2": executor.NumpyBackend.adapt(
            lambda **kwargs: np.add(kwargs["k0"], kwargs["k1"]),
        ),
        "scale3": executor.NumpyBackend.adapt(
            lambda k0, k1, **kwargs: np.add(
                k0, np.add(k1, np.add(kwargs["k2"], np.add(kwargs["k3"], kwargs["scaled2"])))
            ),
        ),
    },
)

# Evaluate the nodes in order
executor.evaluate_nodes(state, *nodes)

# Print the results
print(f"#{state.get_node_value(scaled1)}")
print(f"#{state.get_node_value(scaled2)}")
print(f"#{state.get_node_value(scaled3)}")
```

Executing this code with `export DTMODEL_ENGINE_FLAGS=trace`
produces the following output:

```python
# n1 = graph.constant(value=100, name='')
n1 = np.asarray(100)
# shape: ()
# dtype: int64
# value:
# 100

# n2 = graph.constant(value=50, name='')
n2 = np.asarray(50)
# shape: ()
# dtype: int64
# value:
# 50

# n3 = graph.constant(value=117, name='')
n3 = np.asarray(117)
# shape: ()
# dtype: int64
# value:
# 117

# n4 = graph.constant(value=1000, name='')
n4 = np.asarray(1000)
# shape: ()
# dtype: int64
# value:
# 1000

# n5 = graph.function_call(name='scale1', n1, n2)
n5 = scale1(n1, n2)
# shape: ()
# dtype: int64
# value:
# 150

# n6 = graph.function_call(name='scale2', k0=n1, k1=n2)
n6 = scale2(k0=n1, k1=n2)
# shape: ()
# dtype: int64
# value:
# 150

# n7 = graph.function_call(name='scale3', n1, n2, k2=n3, k3=n4, scaled2=n6)
n7 = scale3(n1, n2, k2=n3, k3=n4, scaled2=n6)
# shape: ()
# dtype: int64
# value:
# 1417

#150
#150
#1417
```

### Node-Identity-Keyed Functions: `State.node_functions`

Besides the name-keyed `functions` dict shown above (implicit,
evaluate-time binding — a function is looked up by the string name passed
to `graph.function_call`), `State` also accepts `node_functions: dict[graph.Node, Functor]`,
which binds a functor to a specific node's *identity* instead of a name.
`node_functions` is checked first, before falling back to `functions`, so
two independently-constructed sub-models that both call
`graph.function_call("same_name", ...)` can each be wired to their own
functor without colliding — this is how the `@functions` model-layer
contract decorator (construction-time binding) coexists with the
evaluate-time `functions=` dict shown here.

### Axis Signatures: `input_axes` and `output_axes`

Without a signature, a function receives each argument as the evaluation
lays it out: the parameter and ensemble dimensions first, then one dimension
for every DOMAIN axis of the evaluation, in the evaluation's order, with
size 1 along the axes the argument does not vary on. Which position holds
which axis then depends on the other axes of the model.

`NumpyBackend.adapt(fn, input_axes=..., output_axes=...)` declares the
DOMAIN axes the function works on, in the order it addresses them:
`input_axes` holds one tuple per argument (positional arguments first,
then keyword arguments), `output_axes` the axes of the result. With a
signature:

- each argument arrives with the parameter and ensemble dimensions first,
  then its declared axes in the declared order, each at the axis's full
  length; the other DOMAIN axes are removed;
- the function returns the leading dimensions (or size 1, or none, along
  them), then its `output_axes` in the declared order, and the executor
  places the result in the evaluation's layout.

There may be zero, one or two leading dimensions, so the function
addresses its declared axes from the end: `axis=-1` is the last declared
axis, `v[..., 0]` its first position.

```python
from civic_digital_twins.dt_model.axes import TIME_AXIS, DomainAxis

ZONE = DomainAxis("zone")
inflow = graph.array_constant(np.arange(12.0).reshape(3, 4), axes=(ZONE, TIME_AXIS))

# Written for (zone, time): axis=-1 is time.
peak = executor.NumpyBackend.adapt(
    lambda v: v.max(axis=-1),
    input_axes=((ZONE, TIME_AXIS),),
    output_axes=(ZONE,),
)
peak_by_zone = graph.function_call("peak", inflow, functor=peak)

# The evaluation lays its DOMAIN axes out as (time, zone).
state = executor.State(
    {},
    functions={"peak": peak},
    domain_axes=(TIME_AXIS, ZONE),
    domain_extents=(4, 3),
)
executor.evaluate_nodes(state, *linearize.forest(peak_by_zone))
assert state.values[peak_by_zone].tolist() == [[3.0, 7.0, 11.0]]
```

Passing the functor as `functor=` to `graph.function_call` checks the
signature when the graph is built: each argument must carry exactly the
axes declared for it, in any order, and the call's `output_axes` are the
declared ones. A functor supplied only at evaluation applies its signature
too, provided its `output_axes` are among the axes the call carries; when
both declare one, the two must be equal.

A partial declaration is completed only where there is one way to do it:
`input_axes` alone, when every argument is declared over the same axes in
the same order (the result carries them, in that order); `output_axes`
alone, when no argument carries more than one axis. Otherwise
`ValueError` asks for the missing half.

Every function result is checked against the evaluation's layout:
dimensions before the DOMAIN axes that do not broadcast to the arguments',
or a size other than 1 or the axis's length, raise `InvalidFunctionResult`
(a `ValueError`) naming the function and the axis. With
`DTMODEL_ENGINE_FLAGS=trace`, the printed code lays out the arguments with
`_to_signature` and the result with `_from_signature`, as the executor
does.

## Error Handling

- The topological sorting algorithm will detect cycles
in the DAG and throw an exception in such a case.

- We assume that shapes and dtypes match. We expect static
type checking to help avoiding such mistakes. Yet, in case
of mismatches NumPy will throw at runtime.

- Evaluating a tree whose input nodes have not been evaluated
yet causes an exception to be throw by the evaluator.

## Testing Strategy

All the compiler code SHOULD have 100% coverage. It is foundational
code upon which the research code depends. We should aim to be
confident that each line is executed at least once and does not crash.
Also, we SHOULD have tests in place ensuring that a graph produces the same
numerical result of the equivalent NumPy code. (As of 2025-07-14,
this is currently the case, yay!)

## Future Work

- We lack a mechanism for profiling the evaluation of individual trees,
which could guide decisions regarding the correct partitioning as
well as on whether to use Numba.

## Conclusion

The compiler provides a complete pipeline: representing computations as a
gradually-typed DAG, linearising the DAG via topological sorting, and
evaluating the resulting sequence of nodes with a Python-based NumPy interpreter.
This design enables debuggability (via `DTMODEL_ENGINE_FLAGS=trace`),
extensibility (user-defined functions via `function_call`), and a clean
separation between the frontend DSL and the NumPy backend.  An experimental
JIT compilation path using Numba is explored on the `experimental/jit`
branch; see draft [#109](https://github.com/fbk-most/civic-digital-twins/pull/109).
There is no active work on this track at the moment.

## Appendix

### Glossary

**DAG**: [Directed-acyclic graph](https://en.wikipedia.org/wiki/Directed_acyclic_graph) of connected nodes.

**JIT**: Just in Time compilation. When `@numba.njit` functions
are invoked, the first execution generates and caches machine code
for arrays of the given shape. Machine code customized to the
shape is more efficient than generic NumPy code.

**Node**: An operation or value in the computation graph.

**Placeholder**: A symbolic node to be assigned a value at runtime.

**Root**: The root of a tree.

**State**: The runtime memory used during evaluation, mapping each
`graph.Node` to its computed value (`np.ndarray`).

**Tree**: A topologically sorted subgraph rooted at a node,
including all nodes required to compute it.

**User-Specified Function**: Function taking in input `np.ndarray`s
and returning `np.ndarray` that can be called indirectly when
building the tree as long as the function implementation is provided
when we are evaluating the DAG.
