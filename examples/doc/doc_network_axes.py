# SPDX-License-Identifier: Apache-2.0
"""Runnable snippets from docs/network-axes.md."""

import dataclasses
from typing import Annotated

import numpy as np
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from civic_digital_twins.dt_model import (
    Axes,
    ConstIndex,
    DistributionEnsemble,
    DistributionIndex,
    Evaluation,
    Index,
    Model,
    NumpyBackend,
    Scenario,
    define,
    graph,
    inputs,
    outputs,
)
from civic_digital_twins.dt_model.axes import DomainAxis, SetType

# ---------------------------------------------------------------------------
# 1 — The axes of a network, and their shapes
# ---------------------------------------------------------------------------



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


NODE = DomainAxis("node", type=NodeSet())
EDGE = DomainAxis("edge", type=EdgeSet())
MODE = DomainAxis("mode", type=SetType())


class NodeIndex(Index, axes=(NODE,)): ...
class EdgeIndex(Index, axes=(EDGE,)): ...
class ModeIndex(Index, axes=(MODE,)): ...
class EdgeModeIndex(Index, axes=(EDGE, MODE)): ...
class NodeModeIndex(Index, axes=(NODE, MODE)): ...


# ---------------------------------------------------------------------------
# 2 — The data, and the axes built from it
# ---------------------------------------------------------------------------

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

assert length_m.output_axes == (edge,)
assert NODE == node  # one axis: same name and role

# The same places and streets, with one street rewired, are another network.
rewired = Network(
    "roads",
    nodes=roads.nodes,
    edges=roads.edges,
    source=roads.source,
    target=tuple("campus" if edge_id == "suburb>centre" else end for edge_id, end in zip(roads.edges, roads.target)),
)
try:
    Index("mixed", has_hospital + NodeIndex("other", np.zeros(4), axes=(rewired.node,)))
except ValueError as e:
    assert "different network" in str(e)
else:
    raise AssertionError("expected conflicting networks")

try:
    Network("broken", nodes=("a",), edges=("a>b",), source=("a",), target=("b",))
except ValueError as e:
    assert "unknown nodes ['b']" in str(e)
else:
    raise AssertionError("expected an unknown node")

# ---------------------------------------------------------------------------
# 3 — Structure and state
# ---------------------------------------------------------------------------

class ConstEdgeIndex(ConstIndex, EdgeIndex): ...

source = ConstEdgeIndex("source", np.array(roads.source), axes=(edge,))
target = ConstEdgeIndex("target", np.array(roads.target), axes=(edge,))
active = EdgeIndex("active", np.ones(len(roads.edges)), axes=(edge,))

# ---------------------------------------------------------------------------
# 7 — A function that works along the axes
# ---------------------------------------------------------------------------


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

# ---------------------------------------------------------------------------
# 4-7 — The model
# ---------------------------------------------------------------------------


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

    def compute(self, inputs: Inputs) -> Outputs:
        # Node -> edge: an edge is calm when both its ends are.
        calm_edge = EdgeIndex(
            "calm_edge",
            inputs.calm.take(inputs.source, axis=NODE) * inputs.calm.take(inputs.target, axis=NODE),
        )
        limit = EdgeIndex(
            "effective_limit_kmh",
            graph.where(calm_edge > 0, graph.minimum(inputs.limit_kmh, inputs.calm_limit_kmh), inputs.limit_kmh),
        )

        # Edge x mode: every mode on every edge.
        speed = EdgeModeIndex("speed_kmh", graph.minimum(limit, inputs.max_speed_kmh))
        usable = EdgeModeIndex("usable", inputs.active * inputs.allowed)
        travel_time = EdgeModeIndex(
            "travel_time_s",
            graph.where(usable > 0, inputs.length_m / speed * 3.6 * inputs.delay, np.inf),
        )

        # Edge -> node: each node adds up the capacity of the edges that leave it.
        capacity = EdgeIndex("capacity_vph", inputs.lanes * inputs.lane_capacity_vph * inputs.active)
        out_capacity = NodeIndex("out_capacity_vph", capacity.group_sum(inputs.source, axis=NODE))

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

        return NetworkModel.Outputs(
            travel_time_s=travel_time,
            out_capacity_vph=out_capacity,
            time_to_hospital_s=time_to_hospital,
        )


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

assert model.outputs.time_to_hospital_s.output_axes == (node, mode)

# ---------------------------------------------------------------------------
# 8 — Scenarios, read by label
# ---------------------------------------------------------------------------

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

to_hospital = model.outputs.time_to_hospital_s
by_car = {
    name: result.expected(to_hospital).sel(node="suburb", mode="car").values
    for name, result in (("base", base), ("closure", closure), ("calm 30", calm_30))
}

out_capacity = closure.expected(model.outputs.out_capacity_vph)
suburb_capacity = out_capacity.sel(node="suburb").values

table = base.expected(to_hospital, axes=("node", "mode")).values  # rows: nodes, columns: modes

assert table.shape == (4, 2)
assert np.all(table[nodes["id"].index("centre")] == 0.0)  # the hospital is in the centre
assert by_car["closure"] > by_car["base"]  # the detour through the station
assert np.isclose(by_car["calm 30"], by_car["base"])  # the suburb road is outside the calm zone
campus_car = {
    name: result.expected(to_hospital).sel(node="campus", mode="car").values
    for name, result in (("base", base), ("calm 30", calm_30))
}
assert campus_car["calm 30"] > campus_car["base"]
assert base.expected(model.outputs.out_capacity_vph).sel(node="suburb").values == 2700.0
assert suburb_capacity == 900.0
# Walking from the campus goes through the pedestrian street or the centre road.
assert np.isfinite(base.expected(to_hospital).sel(node="campus", mode="walk").values)

assert out_capacity.labels == {"node": tuple(nodes["id"])}

# A result over the nodes carries the network.
(result_node,) = out_capacity.axes
assert isinstance(result_node, DomainAxis) and isinstance(result_node.type, NodeSet)
assert result_node.type.network is roads

# The structure cannot be overridden by a scenario.
try:
    Scenario(model, overrides={model.inputs.target: np.array(rewired.target)})
except TypeError:
    pass
else:
    raise AssertionError("expected the topology to be fixed")

# ---------------------------------------------------------------------------
# 9 — Origins and destinations: two more axes over the nodes
# ---------------------------------------------------------------------------

ORIGIN = DomainAxis("origin", type=SetType())
DESTINATION = DomainAxis("destination", type=SetType())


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


trips_model = TripsModel(inputs=TripsModel.Inputs(
    residents=NodeIndex("residents", np.array([8000.0, 1500.0, 3000.0, 500.0]), axes=(node,)),
    jobs=NodeIndex("jobs", np.array([200.0, 800.0, 6000.0, 3000.0]), axes=(node,)),
    trip_rate=Index("trip_rate", 0.15),
))
trips_result = Evaluation(Scenario(trips_model)).evaluate()

trips = trips_result.expected(trips_model.outputs.trips)
suburb_to_centre = trips.sel(origin="suburb", destination="centre").values
attracted = trips_result.expected(trips_model.outputs.attracted)

assert trips.labels == {"destination": tuple(nodes["id"]), "origin": tuple(nodes["id"])}
assert np.isclose(suburb_to_centre, 8000.0 * 0.15 * 0.6)
assert np.isclose(attracted.sel(node="centre").values, 13000.0 * 0.15 * 0.6)

try:
    Index("trips", np.zeros((4, 4)), axes=(node, node))
except ValueError as e:
    assert "lists axis 'node' more than once" in str(e)
else:
    raise AssertionError("expected a repeated-axis error")

if __name__ == "__main__":
    print(
        "doc_network_axes.py: all snippets OK  "
        f"(suburb→hospital by car: {', '.join(f'{k} {v:.0f} s' for k, v in by_car.items())}; "
        f"suburb→centre trips: {suburb_to_centre:.0f})"
    )
