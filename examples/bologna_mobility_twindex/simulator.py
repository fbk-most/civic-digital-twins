# SPDX-License-Identifier: Apache-2.0
"""Traffic in the area from the FTS microscopic traffic simulator.

:class:`TrafficSimulator` holds a road network and the as-is vehicle
population: one vehicle per trip, with origin node, destination node and
departure time. The vehicles are classified from an as-is simulation run:

- *starting* vehicles have their origin inside the area, and are binned by
  their departure step;
- *inflow* vehicles come from outside and enter the area, and are binned by
  the step of their first entry;
- the other vehicles never enter the area and are always simulated as-is.

:meth:`TrafficSimulator.traffic` receives the inflow and starting requested
by the model and the as-is inflow and starting of the model data. In every
5-minute step the number of vehicles of each class changes by the ratio of
requested to as-is flow:

- where the flow falls, vehicles are dropped at random; they form a pool
  of trips of that class;
- where the flow rises, the extra vehicles are drawn at random from the
  pool: they keep their origin and destination and move to a random second
  of the step (time-shifted trips). Only when the pool is exhausted are
  vehicles of the step itself cloned (new trips, as for induced demand).

Then the day is simulated. With the as-is flows the traffic of the as-is
run is returned unchanged.

Traffic is the number of vehicles on the roads of the area, averaged over
each 5-minute step. Times past midnight fold back onto the same day.

:func:`area_traffic_function` wraps one simulator per vehicle population
as the ``area_traffic`` function of the model; with several populations
the as-is traffic is their average. The input data use the file layout of
the bdt-mobility extraction pipeline: ``nodes.csv``, ``edges.csv`` and one
``platoons_seed_{k}.parquet`` per population.
"""

import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fts import Simulator

from civic_digital_twins.dt_model import NumpyBackend

DAY = 24 * 3600
STEP = 300  # seconds per model step
STEPS = DAY // STEP

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AsIs:
    """Result of the as-is run.

    *traffic* per step; *inflow* and *starting* list the vehicles of each
    kind per step; *reference* is the time of day (seconds) that places a
    vehicle in its step: first entry for inflow, departure for starting.
    """

    traffic: np.ndarray
    inflow: list[np.ndarray]
    starting: list[np.ndarray]
    reference: np.ndarray


class TrafficSimulator:
    """Road network and as-is vehicles of the area, simulated with FTS.

    *nodes* has columns ``id`` and ``is_in_zoi``; *edges* has ``u``, ``v``,
    ``length``, ``maxspeed_mps``, ``lanes`` and ``id_zone`` (``0`` outside
    the area); *vehicles* has ``from_node_id``, ``to_node_id`` and
    ``second`` (departure, seconds from midnight). The simulated day starts
    at *first_hour*; routes are refreshed every *route_refresh* seconds;
    *seed* drives the simulator's tie-breaking.
    """

    def __init__(
        self,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
        vehicles: pd.DataFrame,
        *,
        first_hour: int = 3,
        route_refresh: int = 300,
        seed: int = 42,
        refresh_workers: int | None = None,
    ) -> None:
        node_index = pd.Index(nodes["id"])
        edges = edges.drop_duplicates(subset=["u", "v"])
        self.edges = pd.DataFrame(
            {
                "from": node_index.get_indexer(edges["u"]),
                "to": node_index.get_indexer(edges["v"]),
                "length": edges["length"].to_numpy(),
                "speed": edges["maxspeed_mps"].to_numpy(),
                "lanes": edges["lanes"].to_numpy(),
            }
        )
        self.edge_in_area = edges["id_zone"].to_numpy() != 0
        self.origin = node_index.get_indexer(vehicles["from_node_id"])
        self.destination = node_index.get_indexer(vehicles["to_node_id"])
        self.departure = vehicles["second"].to_numpy().astype(np.int64)
        self.origin_in_area = nodes["is_in_zoi"].to_numpy().astype(bool)[self.origin]
        self.first_hour = first_hour
        self.route_refresh = route_refresh
        self.seed = seed
        self.refresh_workers = refresh_workers

    @classmethod
    def from_directory(cls, path: str | Path, population: int = 0, **kwargs: Any) -> "TrafficSimulator":
        """Load ``nodes.csv``, ``edges.csv`` and ``platoons_seed_{population}.parquet`` from *path*."""
        path = Path(path)
        return cls(
            pd.read_csv(path / "nodes.csv"),
            pd.read_csv(path / "edges.csv"),
            pd.read_parquet(path / f"platoons_seed_{population}.parquet"),
            **kwargs,
        )

    def simulate(self, vehicles: np.ndarray, departure: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Simulate the trips of the as-is vehicles at indices *vehicles* (repeats allowed).

        *departure* (seconds from midnight) replaces their as-is departures.
        Return the traffic in the area per step and, for each simulated
        vehicle, the time of day (seconds) of its first entry into the area,
        or ``-1`` if it never enters.
        """
        logger.info("Simulating %d vehicles", len(vehicles))
        offset = self.first_hour * 3600
        start = ((self.departure[vehicles] if departure is None else departure) - offset) % DAY
        simulator, _ = Simulator.build(
            edges=self.edges,
            vehicles=pd.DataFrame(
                {"origin": self.origin[vehicles], "destination": self.destination[vehicles], "start": start}
            ),
            fix_unreachable=True,
            random=True,
            seed=self.seed,
            refresh_workers=self.refresh_workers,
        )
        try:
            return self._run(simulator, len(vehicles), offset)
        finally:
            simulator.close()

    def _run(self, simulator: Simulator, count: int, offset: int) -> tuple[np.ndarray, np.ndarray]:
        state = simulator.vehicles
        in_area = np.zeros(count, dtype=bool)  # on a road of the area (or at a node after one)
        first_entry = np.full(count, -1, dtype=np.int64)
        occupancy = np.zeros(STEPS)
        present = 0
        second = 0
        while True:
            for _ in range(3600):
                simulator.step(second % self.route_refresh == self.route_refresh - 1)
                entered = state.entered_edge_now.nonzero()[0]
                if len(entered):
                    now_in_area = self.edge_in_area[state.edge[entered]]
                    present += int(now_in_area.sum()) - int(in_area[entered].sum())
                    in_area[entered] = now_in_area
                    first = entered[now_in_area & (first_entry[entered] < 0)]
                    first_entry[first] = (second + offset) % DAY
                arrived = state.arrived_now.nonzero()[0]
                if len(arrived):
                    present -= int(in_area[arrived].sum())
                    in_area[arrived] = False
                occupancy[((second + offset) % DAY) // STEP] += present
                second += 1
            if (state.status == Simulator.VehicleStatus.ARRIVED.value).all():
                break
        return occupancy / STEP, first_entry

    @functools.cached_property
    def as_is(self) -> AsIs:
        """Run the as-is vehicles and classify them."""
        everyone = np.arange(len(self.origin))
        traffic, first_entry = self.simulate(everyone)
        inflow = ~self.origin_in_area & (first_entry >= 0)
        reference = np.where(inflow, first_entry, self.departure % DAY)
        step = reference // STEP
        return AsIs(
            traffic=traffic,
            inflow=[everyone[inflow & (step == s)] for s in range(STEPS)],
            starting=[everyone[self.origin_in_area & (step == s)] for s in range(STEPS)],
            reference=reference,
        )

    def select(
        self, inflow_ratio: np.ndarray, starting_ratio: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select the vehicles that match the flow ratios per step.

        Return the indices of the selected as-is vehicles (a clone repeats an
        index) and their departures (seconds from midnight). A vehicle moved
        to another step, or cloned, gets a random second of its new step.
        """
        everyone = np.arange(len(self.origin))
        classified = np.concatenate([*self.as_is.inflow, *self.as_is.starting])
        kept = [np.setdiff1d(everyone, classified, assume_unique=True)]
        placed: list[np.ndarray] = [np.array([], dtype=np.int64)]
        placed_step: list[np.ndarray] = [np.array([], dtype=np.int64)]
        for by_step, ratios in ((self.as_is.inflow, inflow_ratio), (self.as_is.starting, starting_ratio)):
            k, p, ps = _match(by_step, ratios, rng)
            kept.extend(k)
            placed.extend(p)
            placed_step.extend(ps)
        kept_vehicles = np.concatenate(kept)
        moved = np.concatenate(placed).astype(np.int64)
        moved_step = np.concatenate(placed_step).astype(np.int64)
        second = moved_step * STEP + rng.integers(0, STEP, size=len(moved))
        moved_departure = self.departure[moved] - self.as_is.reference[moved] + second
        return (
            np.concatenate([kept_vehicles, moved]),
            np.concatenate([self.departure[kept_vehicles], moved_departure]),
        )

    def traffic(
        self,
        inflow: np.ndarray,
        starting: np.ndarray,
        base_inflow: np.ndarray,
        base_starting: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Traffic per step when inflow and starting change from *base_inflow* and *base_starting*."""
        if _unchanged(inflow, starting, base_inflow, base_starting):
            return self.as_is.traffic.copy()
        traffic, _ = self.simulate(*self.select(_ratio(inflow, base_inflow), _ratio(starting, base_starting), rng))
        return traffic


def _unchanged(inflow: np.ndarray, starting: np.ndarray, base_inflow: np.ndarray, base_starting: np.ndarray) -> bool:
    """Whether inflow and starting equal the base flows wherever these are not zero."""
    return all(
        np.allclose(_ratio(flow, base), 1.0, rtol=0, atol=1e-9)
        for flow, base in ((inflow, base_inflow), (starting, base_starting))
    )


def _ratio(flow: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Divide the requested by the as-is flow per step; 1 where the as-is flow is zero."""
    return np.divide(flow, base, out=np.ones_like(flow, dtype=float), where=base != 0)


def _match(
    by_step: list[np.ndarray], ratios: np.ndarray, rng: np.random.Generator
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Match the vehicles of one class to the flow ratios per step.

    Return the vehicles kept in their step, and the vehicles placed in
    another step (from the pool of dropped vehicles, or cloned) with that
    step.
    """
    counts = [_round_at_random(len(members) * float(ratio), rng) for members, ratio in zip(by_step, ratios)]
    kept: list[np.ndarray] = []
    pool: list[np.ndarray] = []
    rising: list[int] = []
    for step, (members, count) in enumerate(zip(by_step, counts)):
        if count >= len(members):
            kept.append(members)
            if count > len(members):
                rising.append(step)
        else:
            keep = rng.choice(members, size=count, replace=False)
            kept.append(keep)
            pool.append(np.setdiff1d(members, keep, assume_unique=True))
    available = rng.permutation(np.concatenate(pool)) if pool else np.array([], dtype=np.int64)
    placed: list[np.ndarray] = []
    placed_step: list[np.ndarray] = []
    taken = 0
    for step in rng.permutation(rising):
        extra = counts[step] - len(by_step[step])
        moved = available[taken : taken + extra]
        taken += len(moved)
        vehicles = np.concatenate([moved, _clone(by_step[step], extra - len(moved), rng)])
        placed.append(vehicles)
        placed_step.append(np.full(len(vehicles), step))
    return kept, placed, placed_step


def _round_at_random(target: float, rng: np.random.Generator) -> int:
    """Round *target* down or up, up with probability its fractional part."""
    count = int(np.floor(target + 1e-9))
    return count + 1 if rng.random() < target - count else count


def _clone(members: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Pick *count* clones of *members*: each the whole number of times that fits, then distinct ones."""
    if count <= 0 or len(members) == 0:
        return np.array([], dtype=np.int64)
    copies, rest = divmod(count, len(members))
    return np.concatenate([np.tile(members, copies), rng.choice(members, size=rest, replace=False)])


def area_traffic_function(
    simulators: TrafficSimulator | Sequence[TrafficSimulator], *, per_sample: bool = True, seed: int = 0
) -> Any:
    """Wrap *simulators*, one per vehicle population, as the model's ``area_traffic`` function.

    With *per_sample* every sample of the evaluation is simulated, sample
    *i* on population *i* modulo their number (with its own random
    selection, seeded by *seed* and *i*); otherwise the flows are averaged
    over the samples and simulated once, on the first population, and every
    sample receives that traffic. With the as-is flows every sample receives
    the as-is traffic averaged over the populations.
    """
    populations = [simulators] if isinstance(simulators, TrafficSimulator) else list(simulators)

    def as_is() -> np.ndarray:
        return np.mean([p.as_is.traffic for p in populations], axis=0)

    def area_traffic(
        inflow: np.ndarray, starting: np.ndarray, base_inflow: np.ndarray, base_starting: np.ndarray
    ) -> np.ndarray:
        arrays = np.broadcast_arrays(inflow, starting, base_inflow, base_starting)
        shape = arrays[0].shape
        rows = [a.reshape(-1, shape[-1]) for a in arrays]
        if not per_sample:
            mean = [r.mean(axis=0) for r in rows]
            if _unchanged(*mean):
                return np.broadcast_to(as_is(), shape).copy()
            traffic = populations[0].traffic(*mean, rng=np.random.default_rng(seed))
            return np.broadcast_to(traffic, shape).copy()
        result = np.stack(
            [
                as_is()
                if _unchanged(*(r[i] for r in rows))
                else populations[i % len(populations)].traffic(
                    *(r[i] for r in rows), rng=np.random.default_rng([seed, i])
                )
                for i in range(rows[0].shape[0])
            ]
        )
        return result.reshape(shape)

    return NumpyBackend.adapt(area_traffic)
