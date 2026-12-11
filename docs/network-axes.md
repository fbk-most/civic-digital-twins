<!-- SPDX-License-Identifier: Apache-2.0 -->

# Modelling a Network: Node and Edge Axes

|              | Document data                                  |
|--------------| ---------------------------------------------- |
| Author       | [@pistore](https://github.com/pistore)         |
| Last-Updated | 2026-12-10                                     |
| Status       | Draft                                          |
| Approved-By  | N/A                                            |

This guide builds a small road network to show how a model defines its own
axes. A network has two kinds of entity, nodes and edges, so it has two
axes; the values of the model live on one, on the other, or on either
combined with a third (here the transport modes). The guide covers:

- axis types of its own for nodes and edges, and a network object that
  declares both axes at once;
- declaring the axes once, before any data is read, and naming the shapes
  built on them;
- building the axes of an actual network from its data;
- the structure of the network, fixed, and its state, which scenarios
  change;
- moving values from nodes to edges and from edges to nodes;
- a function that works along the axes: a shortest-path algorithm;
- what-if scenarios, and results read by node, edge and mode name;
- a node-by-node matrix (origins and destinations).

The guide assumes the workflow of
[Getting Started](getting-started.md); the reference for everything used
here is the
[Axes](design/dd-cdt-model.md#axes) and
[Shape classes](design/dd-cdt-model.md#shape-classes) sections of the model
layer document, and its section on
[custom axis types](design/dd-cdt-model.md#custom-axis-types).

The runnable version of every snippet is
[`examples/doc/doc_network_axes.py`](../examples/doc/doc_network_axes.py).

---

## The network

Four places and five two-way streets:

```text
suburb ─────────── centre
   │              ╱    │
   │     ────────      │
   │   ╱               │
station ┄┄┄┄┄┄┄┄┄┄┄ campus
```

The street between the station and the campus is for pedestrians only. The
hospital is in the centre; the centre and the campus form a calm zone, where
a lower speed limit may apply. People move by car or on foot.

The model computes, for each mode, the travel time of each street and the
time from each place to the hospital, and the vehicle capacity leaving each
place. Two what-if scenarios close a road and lower the limit of the calm
zone.

---

## 1 — The types and axes of a network, and their shapes

A network is two sets, nodes and edges, and a relation between them: the
node each edge leaves and the node it enters. Its nodes and its edges are
two axes; the network is declared once, and both axes come from it:

```python
import dataclasses

from civic_digital_twins.dt_model.axes import DomainAxis, SetType

@dataclasses.dataclass(frozen=True)
class Network:
    """A directed graph: its nodes, its edges, and the node each edge leaves and enters."""

    name: str
    nodes: tuple[str, ...] = dataclasses.field(repr=False)
    edges: tuple[str, ...] = dataclasses.field(repr=False)
    source: tuple[str, ...] = dataclasses.field(repr=False)
    target: tuple[str, ...] = dataclasses.field(repr=False)

    def __post_init__(self) -> None:
        if not len(self.source) == len(self.target) == len(self.edges):
            raise ValueError(f"network {self.name!r}: one source and one target per edge")
        unknown = sorted(set(self.source + self.target) - set(self.nodes))
        if unknown:
            raise ValueError(f"network {self.name!r}: edges end at unknown nodes {unknown}")

    @property
    def node(self) -> DomainAxis:
        return DomainAxis("node", type=NodeSet(labels=self.nodes, network=self))

    @property
    def edge(self) -> DomainAxis:
        return DomainAxis("edge", type=EdgeSet(labels=self.edges, network=self))


@dataclasses.dataclass(frozen=True)
class NodeSet(SetType):
    """The nodes of a network."""

    network: Network | None = None


@dataclasses.dataclass(frozen=True)
class EdgeSet(SetType):
    """The edges of a network."""

    network: Network | None = None
```

`Network` holds the structure: which nodes and edges exist, and how they
are connected. It checks itself when it is built, and gives the two axes,
`node` and `edge`, each carrying the network. Its fields are tuples: the
fields of an axis type, and so the network, are compared and hashed.

`NodeSet` and `EdgeSet` are axis types: sets of members without an order,
named by labels, as `SetType`, with one more field, the network they belong
to. An axis type is a frozen dataclass; a library defines one by
subclassing a built-in type and adding fields, `None` meaning unspecified.

The model is written before any network is read. It declares the axes with
the types, and no network:

```python
NODE = DomainAxis("node", type=NodeSet())
EDGE = DomainAxis("edge", type=EdgeSet())
MODE = DomainAxis("mode", type=SetType())
```

`NODE` is "the nodes of some network". The transport modes are a plain set:
they belong to no network.

Most values of the model are "one number per node" or "one number per
edge", some of them also per mode. A shape class gives each of these shapes
a name:

```python
from civic_digital_twins.dt_model import Index

class NodeIndex(Index, axes=(NODE,)): ...
class EdgeIndex(Index, axes=(EDGE,)): ...
class ModeIndex(Index, axes=(MODE,)): ...
class EdgeModeIndex(Index, axes=(EDGE, MODE)): ...
class NodeModeIndex(Index, axes=(NODE, MODE)): ...
```

The shape classes are the vocabulary of the model contracts: a field
annotated `EdgeIndex` accepts a value over the edge axis of any network and
rejects any other. Model classes are written against them, also before any
data is read.

---

## 2 — The data, and the axes built from it

The network itself comes from data: tables of nodes, edges and modes, here
written as dictionaries of columns.

```python
nodes = {
    "id": ["suburb", "station", "centre", "campus"],
    "has_hospital": [0.0, 0.0, 1.0, 0.0],
    "calm": [0.0, 0.0, 1.0, 1.0],
}

# One row per street: its two ends, length, lanes, speed limit, open to cars.
streets = [
    ("suburb", "station", 800.0, 1.0, 50.0, 1.0),
    ("suburb", "centre", 2500.0, 2.0, 70.0, 1.0),
    ("station", "centre", 1200.0, 1.0, 50.0, 1.0),
    ("station", "campus", 900.0, 0.0, 10.0, 0.0),
    ("centre", "campus", 1000.0, 1.0, 50.0, 1.0),
]
# One edge per direction of each street.
directed = [(a, b, *row) for a, b, *row in streets] + [(b, a, *row) for a, b, *row in streets]
edges = {
    "id": [f"{a}>{b}" for a, b, *_ in directed],
    "source": [a for a, *_ in directed],
    "target": [b for _, b, *_ in directed],
    "length_m": [row[2] for row in directed],
    "lanes": [row[3] for row in directed],
    "limit_kmh": [row[4] for row in directed],
    "allowed": [[row[5], 1.0] for row in directed],  # car, walk
}

modes = {"id": ["car", "walk"], "max_speed_kmh": [130.0, 5.0]}
```

The network is built from the tables, and the axes from the network:

```python
roads = Network(
    "roads",
    nodes=tuple(nodes["id"]),
    edges=tuple(edges["id"]),
    source=tuple(edges["source"]),
    target=tuple(edges["target"]),
)
node, edge = roads.node, roads.edge
mode = DomainAxis("mode", type=SetType(labels=modes["id"]))

length_m = EdgeIndex("length_m", np.array(edges["length_m"]), axes=(edge,))
has_hospital = NodeIndex("has_hospital", np.array(nodes["has_hospital"]), axes=(node,))
```

An axis is identified by its name and role, so `node` is the `NODE` axis,
with more declared about it: its members, one label per position, through
them its length, and its network. Where the two meet they merge, and the
result carries everything `node` declares:

- a value built from the data passes the labelled axis in `axes=`; the
  shape class checks that it is the right axis, and the array is checked
  against the labels (4 nodes, 10 edges);
- a formula combining such values carries the labelled axes, whatever class
  wraps it;
- a contract field declared with `NODE` accepts a value over `node`.

Two axes of the same name merge field by field, and two values of a field
must be equal. Combining a value of one network with a value of another
raises `ValueError`: when their labels differ, and also when only the
connections do. Here one street is rewired; the places and the street names
are the same:

```python
rewired = Network(
    "roads",
    nodes=roads.nodes,
    edges=roads.edges,
    source=roads.source,
    target=tuple("campus" if edge_id == "suburb>centre" else end for edge_id, end in zip(roads.edges, roads.target)),
)
```

A value over `rewired.node` combined with `has_hospital` raises
`ValueError` ("different network"). Labels are strings; convert numeric
identifiers with `str`.

Everything the model needs to know about the axis is on the axis: its
length, its labels and its network. Formulas and results name nodes and
edges by label (steps 5, 6 and 8), and a result carries the network it was
computed on.

---

## 3 — Structure and state

The formulas of the model read the connections as values on the edge axis:
the node each edge leaves and the node it enters. They are built from the
network:

```python
from civic_digital_twins.dt_model import ConstIndex

class ConstEdgeIndex(ConstIndex, EdgeIndex): ...

source = ConstEdgeIndex("source", np.array(roads.source), axes=(edge,))
target = ConstEdgeIndex("target", np.array(roads.target), axes=(edge,))
active = EdgeIndex("active", np.ones(len(roads.edges)), axes=(edge,))
```

`ConstEdgeIndex` is the constant variant of the shape class: a
`ConstIndex` over the edge axis, accepted where an `EdgeIndex` is expected.
`source` and `target` hold node labels, one per edge. They are passed to
the model as inputs like any other, so the model reads the connections in
its formulas (steps 5 and 6), and a function that needs them receives them
as arguments (step 7).

The streets that exist are the structure of the network, the same in every
scenario: they are declared in the axis type, and `source` and `target` are
constants, which a scenario cannot override. Which streets are open is
its state: `active` is an ordinary index, and a scenario overrides it
(step 8). The network lists every street that exists in at least one
scenario; a scenario does not add or remove members, it switches edges off.

---

## 4 — One more axis: modes

The contract of the model lists its inputs and outputs by shape:

```python
from civic_digital_twins.dt_model import DistributionIndex, Model, define, graph, inputs, outputs

@define("Network Model")
class NetworkModel(Model):
    @inputs
    class Inputs:
        # topology
        source: EdgeIndex
        target: EdgeIndex
        active: EdgeIndex
        # edges
        length_m: EdgeIndex
        lanes: EdgeIndex
        limit_kmh: EdgeIndex
        allowed: EdgeModeIndex
        # nodes
        calm: NodeIndex
        has_hospital: NodeIndex
        # modes
        max_speed_kmh: ModeIndex
        # parameters
        calm_limit_kmh: Index
        lane_capacity_vph: Index
        delay: DistributionIndex

    @outputs
    class Outputs:
        travel_time_s: EdgeModeIndex
        out_capacity_vph: NodeIndex
        time_to_hospital_s: NodeModeIndex
```

The rest of this step and steps 5 to 7 are the body of `compute()`. With
`limit`, the speed limit of each edge (step 5):

```python
        # Edge x mode: every mode on every edge.
        speed = EdgeModeIndex("speed_kmh", graph.minimum(limit, inputs.max_speed_kmh))
        usable = EdgeModeIndex("usable", inputs.active * inputs.allowed)
        travel_time = EdgeModeIndex(
            "travel_time_s",
            graph.where(usable > 0, inputs.length_m / speed * 3.6 * inputs.delay, np.inf),
        )
```

Modes are not separate networks: they are one more axis over the same
edges. `limit` is a value per edge and `max_speed_kmh` a value per mode;
their minimum is a value per edge per mode. `EdgeModeIndex` declares that
this combination is intended, and the declaration is verified against the
formula. An undeclared combination of two axes gives an
`AxesInferenceWarning`: it is also what a value on the wrong axis produces.

A mode uses an edge if the edge is open (`active`, per edge) and the mode
is allowed on it (`allowed`, per edge per mode). Where it cannot, the
travel time is infinite. `delay` is an uncertain scalar; it reaches every
value computed from the travel time.

Time, or any other axis, is added the same way: as one more axis on the
values that vary along it.

---

## 5 — From nodes to edges: `take`

```python
        # Node -> edge: an edge is calm when both its ends are.
        calm_edge = EdgeIndex(
            "calm_edge",
            inputs.calm.take(inputs.source, axis=NODE) * inputs.calm.take(inputs.target, axis=NODE),
        )
        limit = EdgeIndex(
            "effective_limit_kmh",
            graph.where(calm_edge > 0, graph.minimum(inputs.limit_kmh, inputs.calm_limit_kmh), inputs.limit_kmh),
        )
```

`calm` is a table over `node`; `source` holds one node label per edge;
`calm.take(source, axis=NODE)` is the table read at each edge's source. The
`node` axis of the table is replaced by the axis of the codes, `edge`; any
other axis of the table stays. See
[Looking up a table at each entity's category](design/dd-cdt-model.md#looking-up-a-table-at-each-entitys-category).

The zone is a property of the nodes, the limit a property of the edges. The
model relates them: which edges are in the zone is computed from `calm`,
`source` and `target`, not prepared outside the model. A scenario that
changes the zone, or the limit that applies in it, changes one input.

---

## 6 — From edges to nodes: `group_sum`

```python
        # Edge -> node: each node adds up the capacity of the edges that leave it.
        capacity = EdgeIndex("capacity_vph", inputs.lanes * inputs.lane_capacity_vph * inputs.active)
        out_capacity = NodeIndex("out_capacity_vph", capacity.group_sum(inputs.source, axis=NODE))
```

`group_sum` is the mirror of `take`: `capacity` holds a value per edge,
`source` names the node each edge belongs to, and the result holds, for
each node, the sum of the values of its edges. The `edge` axis is replaced
by `node`; any other axis of the values stays. A node no edge leaves gets
0. With `target` in place of `source`, the same line adds up the edges
entering each node. See
[Adding up entity values into the members of an axis](design/dd-cdt-model.md#adding-up-entity-values-into-the-members-of-an-axis).

Neither `capacity` nor `source` carries the node axis, and the model passes
`NODE`, which declares no network and no labels. The length of the result
and the labels the codes are read against come from the evaluation, which
merges every declaration of the axis: the per-node inputs carry `roads.node`.
The result is read by node name, as any other per-node value.

---

## 7 — A graph algorithm in a function

The time from each node to the nearest hospital is a shortest-path
computation. It has no formula; it is a function over the axes, with the
topology among its arguments:

```python
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from civic_digital_twins.dt_model import NumpyBackend

def time_to_nearest(times: np.ndarray, source: np.ndarray, target: np.ndarray, is_goal: np.ndarray) -> np.ndarray:
    """Travel time from every node to its nearest goal node, per mode.

    *times* is over (edge, mode); *source* and *target* over (edge), as node
    positions; *is_goal* over (node). The result is over (node, mode).
    """
    n_nodes, n_modes = is_goal.shape[-1], times.shape[-1]
    goals = np.flatnonzero(is_goal > 0)
    result = np.full((*times.shape[:-2], n_nodes, n_modes), np.inf)
    for sample in np.ndindex(*times.shape[:-2]):
        for m in range(n_modes):
            time = times[sample][:, m]
            usable = np.isfinite(time)
            # Reversed edges: the distance from the goals is the time to reach them.
            reverse = csr_matrix((time[usable], (target[usable], source[usable])), shape=(n_nodes, n_nodes))
            result[sample][:, m] = dijkstra(reverse, indices=goals, min_only=True)
    return result

time_to_nearest_fn = NumpyBackend.adapt(
    time_to_nearest,
    input_axes=((EDGE, MODE), (EDGE,), (EDGE,), (NODE,)),
    output_axes=(NODE, MODE),
)
```

The signature states the axes of each argument and of the result:

- each argument arrives with exactly its declared axes, in the declared
  order and at full length, whatever other axes the model has. Adding an
  axis to the model does not change the function;
- parameter and ensemble dimensions come first, so the function addresses
  its axes from the end (`times.shape[-1]` is the number of modes). An
  argument that does not vary across the samples arrives without them;
- the arguments are checked against the signature when the model is built,
  and the result when the function returns.

See [the engine document](design/dd-cdt-engine.md#user-defined-functions)
for function signatures.

The algorithm addresses nodes by position, so `compute()` gives it the
position of the two ends of each edge:

```python
        # The node positions of the two ends of each edge.
        position = graph.positions(NODE)
        source_position = EdgeIndex("source_position", position.take(inputs.source, axis=NODE))
        target_position = EdgeIndex("target_position", position.take(inputs.target, axis=NODE))

        # A graph algorithm: the topology is passed to the function.
        time_to_hospital = NodeModeIndex(
            "time_to_hospital_s",
            graph.function_call(
                "time_to_nearest",
                travel_time,
                source_position,
                target_position,
                inputs.has_hospital,
                functor=time_to_nearest_fn,
            ),
        )
```

`graph.positions(NODE)` is the position of each node along its axis, 0 to
n−1, sized by the evaluation as `group_sum` is; `position.take(source,
axis=NODE)` is the position of each edge's source: the `take` of step 5,
used to turn labels into positions. See
[Positions along an axis](design/dd-cdt-model.md#positions-along-an-axis).

The travel times depend on the uncertain `delay`, so `times` arrives with
one leading dimension, the samples; the function loops over it. The
topology and the hospitals do not vary across the samples and arrive as
plain arrays over their axis.

Everything the function reads is a value of the model: the travel times
already account for closed edges, forbidden modes and the calm zone. The
function knows about none of them, and holds no reference to a network: it
can be kept in a library of network functions.

---

## 8 — Scenarios, read by label

The model is built from the tables; every value passes the axes of step 2.

```python
from scipy import stats

model = NetworkModel(inputs=NetworkModel.Inputs(
    source=source,
    target=target,
    active=active,
    length_m=length_m,
    lanes=EdgeIndex("lanes", np.array(edges["lanes"]), axes=(edge,)),
    limit_kmh=EdgeIndex("limit_kmh", np.array(edges["limit_kmh"]), axes=(edge,)),
    allowed=EdgeModeIndex("allowed", np.array(edges["allowed"]), axes=(edge, mode)),
    calm=NodeIndex("calm", np.array(nodes["calm"]), axes=(node,)),
    has_hospital=has_hospital,
    max_speed_kmh=ModeIndex("max_speed_kmh", np.array(modes["max_speed_kmh"]), axes=(mode,)),
    calm_limit_kmh=Index("calm_limit_kmh", 50.0),
    lane_capacity_vph=Index("lane_capacity_vph", 900.0),
    delay=DistributionIndex("delay", stats.uniform, {"loc": 1.0, "scale": 0.3}),
))
```

A value over the wrong axes — a per-node value given for `lanes`, say —
raises `ValueError` here, naming the field.

A scenario overrides inputs of the model, and nothing else:

```python
from civic_digital_twins.dt_model import DistributionEnsemble, Evaluation, Scenario

FUNCTIONS = {"time_to_nearest": time_to_nearest_fn}

def evaluate(scenario: Scenario):
    # The same seed in every scenario: they differ by their overrides only.
    ensemble = DistributionEnsemble(scenario, size=50, rng=np.random.default_rng(0))
    return Evaluation(scenario).evaluate(ensemble=ensemble, functions=FUNCTIONS)

base = evaluate(Scenario(model))

# What-if 1: the direct road between the suburb and the centre is closed.
closed = {"suburb>centre", "centre>suburb"}
still_open = np.array([0.0 if edge_id in closed else 1.0 for edge_id in edges["id"]])
closure = evaluate(Scenario(model, overrides={model.inputs.active: still_open}))

# What-if 2: a 30 km/h limit in the calm zone.
calm_30 = evaluate(Scenario(model, overrides={model.inputs.calm_limit_kmh: 30.0}))
```

The closure is data on the edge axis; the new limit is one number. Neither
scenario touches the function or the structure of the model: the closed
road has an infinite travel time, and the shortest paths go around it.

```python
to_hospital = model.outputs.time_to_hospital_s
by_car = {
    name: result.expected(to_hospital).sel(node="suburb", mode="car").values
    for name, result in (("base", base), ("closure", closure), ("calm 30", calm_30))
}

out_capacity = closure.expected(model.outputs.out_capacity_vph)
suburb_capacity = out_capacity.sel(node="suburb").values

table = base.expected(to_hospital, axes=("node", "mode")).values  # rows: nodes, columns: modes
```

`expected()` averages over the samples of `delay` and returns an array that
knows its axes and their labels:

- `sel()` selects by node, edge or mode name;
- `axes=` gives the order of the dimensions when the plain array is needed,
  for a table or a plot;
- `.labels` gives the labels of each axis, to build the rows and columns of
  the table.

From the suburb, the hospital is 149 s away by car; 167 s with the road
closed, through the station; the calm zone does not change it, because the
road from the suburb is outside the zone.

---

## 9 — Origins and destinations: two more axes over the nodes

A trip matrix has one value per pair of nodes. A value carries an axis
once, so `axes=(node, node)` raises `ValueError`. The matrix has two axes
of its own:

```python
ORIGIN = DomainAxis("origin", type=SetType())
DESTINATION = DomainAxis("destination", type=SetType())
```

`replace_axis` moves a value from one axis to another. Here the trips
leaving each node are split among the destinations in proportion to their
jobs:

```python
from typing import Annotated

from civic_digital_twins.dt_model import Axes

@define("Trips Model")
class TripsModel(Model):
    @inputs
    class Inputs:
        residents: NodeIndex
        jobs: NodeIndex
        trip_rate: Index

    @outputs
    class Outputs:
        trips: Annotated[Index, Axes(ORIGIN, DESTINATION)]
        attracted: NodeIndex

    def compute(self, inputs: Inputs) -> Outputs:
        produced = inputs.residents * inputs.trip_rate
        job_share = inputs.jobs / inputs.jobs.sum(axis=NODE)
        trips = Index(
            "trips",
            produced.replace_axis(NODE, ORIGIN) * job_share.replace_axis(NODE, DESTINATION),
            axes=(ORIGIN, DESTINATION),
        )
        attracted = NodeIndex("attracted", trips.sum(axis=ORIGIN).replace_axis(DESTINATION, NODE))
        return TripsModel.Outputs(trips=trips, attracted=attracted)
```

`produced` and `job_share` are per-node values. Moved onto `origin` and
`destination`, their product is the matrix. Summing it over `origin` leaves
a value per destination, which `replace_axis` brings back to `node`, where
it can be combined with any other per-node value.

`origin` and `destination` are declared without labels. A value moved onto
them brings the labels of the axis it comes from, so the matrix is read by
node name along both, and the three axes cannot disagree:

```python
trips_model = TripsModel(inputs=TripsModel.Inputs(
    residents=NodeIndex("residents", np.array([8000.0, 1500.0, 3000.0, 500.0]), axes=(node,)),
    jobs=NodeIndex("jobs", np.array([200.0, 800.0, 6000.0, 3000.0]), axes=(node,)),
    trip_rate=Index("trip_rate", 0.15),
))
trips_result = Evaluation(Scenario(trips_model)).evaluate()

trips = trips_result.expected(trips_model.outputs.trips)
suburb_to_centre = trips.sel(origin="suburb", destination="centre").values
attracted = trips_result.expected(trips_model.outputs.attracted)
```

A shape used by a single field needs no class: `Axes` declares it on the
field, as for `trips`.

---

## Summary

| Need | How |
| ---- | --- |
| A network | a `Network` holding the structure, with node and edge axis types that carry it |
| A new kind of entity | `DomainAxis(name, type=NodeSet())`, declared once, used in shape classes and contracts |
| The members of an axis | the same axis built from the data: `roads.node`, or `DomainAxis(name, type=SetType(labels=ids))`, passed in `axes=` |
| A recurring shape | a shape class: `class EdgeIndex(Index, axes=(EDGE,)): ...` |
| A shape used once | `Annotated[Index, Axes(...)]` on the field |
| Relations between entities, for formulas | `ConstIndex` of labels: `source` and `target` over `edge` |
| A node value at each edge | `value.take(source, axis=NODE)` |
| Edge values added up per node | `value.group_sum(source, axis=NODE)` |
| An algorithm on the graph | a function with an axis signature, given the topology as arguments |
| Labels as positions, for a function | `graph.positions(NODE).take(source, axis=NODE)` |
| A what-if | an override of an input: `active`, a limit, a zone |
| A node-by-node matrix | two more axes, and `replace_axis` |
| Results by name | `result.expected(index).sel(node=..., mode=...)` |

## Limits

- **The two objects of an axis** (`NODE` for the contracts, `node` for the
  data) are one axis by name only. A value built from the data without
  `axes=` carries the axis without labels, and nothing reports it. One
  model holds one network: a second set of nodes needs an axis of another
  name.
- **The function** assumes that the topology does not vary across the
  samples of an evaluation.
- **The operators do not read the network from the axis type.** `take`
  and `group_sum` take the connections as indexes (step 3), which repeat
  what the network declares.
- **Assigning trips to routes** — which edges the trips of each
  origin–destination pair use — is a value over `(origin, destination,
  edge)`. It is not covered here.
- **`origin` and `destination`** are related to `node` by the values moved
  between them: a value moved onto them brings the type of the node axis,
  network included. Nothing declares that the three axes have the same
  members.
