# SPDX-License-Identifier: Apache-2.0
"""The traffic simulator of the Bologna Mobility example, on a small synthetic network.

The area holds nodes 2 and 3 and the roads 2-3 and 3-2. Vehicles from node 1
enter the area (inflow), vehicles from node 2 start inside it, vehicles
between nodes 5 and 6 never enter it. All depart between 03:00 and 03:50,
so each simulation ends within its first hour.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bologna_mobility_twindex.simulator import (
    STEP,
    STEPS,
    TrafficSimulator,
    _clone,
    _ratio,
    _round_at_random,
    area_traffic_function,
)

_FIRST_STEP = 3 * 3600 // STEP  # 03:00
_DEPARTURES = 3 * 3600 + 60 * np.arange(50)  # one per minute from 03:00


def _network() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    nodes = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6], "is_in_zoi": [False, True, True, False, False, False]})
    edges = pd.DataFrame(
        {
            "u": [1, 2, 3, 4, 3, 5, 6],
            "v": [2, 3, 4, 1, 2, 6, 5],
            "length": 100.0,
            "maxspeed_mps": 10.0,
            "lanes": 1,
            "id_zone": [0, 7, 0, 0, 7, 0, 0],
        }
    )
    trips = [(1, 3), (2, 4), (5, 6)]  # inflow, starting, never in the area
    vehicles = pd.DataFrame(
        [(o, d, s) for o, d in trips for s in _DEPARTURES], columns=["from_node_id", "to_node_id", "second"]
    )
    return nodes, edges, vehicles


@pytest.fixture(scope="module")
def simulator() -> TrafficSimulator:
    """Build a simulator on the synthetic network and run its as-is once."""
    sim = TrafficSimulator(*_network())
    _ = sim.as_is
    return sim


_BASE = np.ones(STEPS)


def test_as_is_classifies_inflow_and_starting(simulator):
    """Vehicles from outside that enter are inflow, binned at entry; those from inside are starting."""
    inflow_by_step, starting_by_step = simulator.as_is.inflow, simulator.as_is.starting
    inflow = np.concatenate(inflow_by_step)
    starting = np.concatenate(starting_by_step)
    assert sorted(inflow) == list(range(0, 50))
    assert sorted(starting) == list(range(50, 100))
    assert all(len(starting_by_step[s]) == 5 for s in range(_FIRST_STEP, _FIRST_STEP + 10))
    assert sum(len(m) for m in inflow_by_step[_FIRST_STEP : _FIRST_STEP + 11]) == 50


def test_as_is_flows_return_the_as_is_traffic(simulator):
    """Requesting the as-is flows reproduces the as-is run."""
    traffic = simulator.traffic(_BASE, _BASE, _BASE, _BASE, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(traffic, simulator.as_is.traffic)
    assert traffic.sum() > 0
    assert traffic[:_FIRST_STEP].sum() == 0


def test_no_inflow_and_no_starting_leave_no_traffic(simulator):
    """The vehicles that never enter the area add no traffic to it."""
    traffic = simulator.traffic(0 * _BASE, 0 * _BASE, _BASE, _BASE, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(traffic, np.zeros(STEPS))


def _steps(simulator: TrafficSimulator, selected: np.ndarray, departure: np.ndarray) -> np.ndarray:
    """Step of each selected vehicle: its reference time, moved with its departure."""
    return (simulator.as_is.reference[selected] + departure - simulator.departure[selected]) // STEP


def _starting_ratio(**ratios: float) -> np.ndarray:
    ratio = _BASE.copy()
    for step, value in ratios.items():
        ratio[_FIRST_STEP + int(step[1:])] = value
    return ratio


def test_doubled_flows_clone_every_vehicle_once(simulator):
    """With twice the flows and nothing dropped, every inflow and starting vehicle is cloned once."""
    selected, departure = simulator.select(2 * _BASE, 2 * _BASE, rng=np.random.default_rng(0))
    assert len(selected) == 250
    np.testing.assert_array_equal(np.bincount(selected, minlength=150)[:100], np.full(100, 2))
    steps = _steps(simulator, selected, departure)
    np.testing.assert_array_equal(steps, _steps(simulator, selected, simulator.departure[selected]))
    traffic = simulator.traffic(2 * _BASE, 2 * _BASE, _BASE, _BASE, rng=np.random.default_rng(0))
    assert traffic.sum() == pytest.approx(2 * simulator.as_is.traffic.sum(), rel=0.1)


def test_dropped_vehicles_move_to_the_steps_that_rise(simulator):
    """Vehicles dropped where the flow falls fill the steps where it rises, each trip once."""
    ratio = _starting_ratio(s0=0, s1=0, s2=2, s3=2)
    selected, departure = simulator.select(_BASE, ratio, rng=np.random.default_rng(0))
    starting = (selected >= 50) & (selected < 100)
    assert sorted(selected[starting]) == list(range(50, 100))  # moved, not cloned
    steps = _steps(simulator, selected[starting], departure[starting]) - _FIRST_STEP
    np.testing.assert_array_equal(np.bincount(steps, minlength=10), [0, 0, 10, 10, 5, 5, 5, 5, 5, 5])
    stayed = steps >= 4
    np.testing.assert_array_equal(departure[starting][stayed], simulator.departure[selected[starting][stayed]])


def test_steps_beyond_the_pool_clone_their_own_vehicles(simulator):
    """When the dropped vehicles run out, the rising step clones its own vehicles, within the step."""
    ratio = _starting_ratio(s0=0, s2=3)
    selected, departure = simulator.select(_BASE, ratio, rng=np.random.default_rng(0))
    starting = (selected >= 50) & (selected < 100)
    assert starting.sum() == 55
    counts = np.bincount(selected[starting])
    assert (counts == 2).sum() == 5
    clones = np.isin(selected[starting], np.nonzero(counts == 2)[0])
    native = simulator.as_is.reference[selected[starting][clones]] // STEP - _FIRST_STEP
    assert set(native) == {2}
    steps = _steps(simulator, selected[starting], departure[starting]) - _FIRST_STEP
    np.testing.assert_array_equal(np.bincount(steps, minlength=10), [0, 5, 15, 5, 5, 5, 5, 5, 5, 5])
    assert len(set(departure[starting][steps == 2])) > 5


def test_round_at_random_and_clone():
    """Counts round up with the probability of the fraction; clones repeat whole members, then distinct ones."""
    rng = np.random.default_rng(1)
    counts = [_round_at_random(0.4, rng) for _ in range(2000)]
    assert set(counts) == {0, 1}
    assert np.mean(counts) == pytest.approx(0.4, abs=0.05)
    assert _round_at_random(3.0, rng) == 3
    members = np.arange(10, 14)
    clones = _clone(members, 6, rng)
    assert len(clones) == 6 and set(members) <= set(clones) and np.bincount(clones).max() == 2
    assert len(_clone(members, 0, rng)) == 0
    assert len(_clone(np.array([], dtype=np.int64), 3, rng)) == 0


def test_ratio_is_one_where_the_base_flow_is_zero():
    """A step without as-is flow keeps its (absent) vehicles."""
    np.testing.assert_array_equal(_ratio(np.array([2.0, 3.0]), np.array([1.0, 0.0])), [2.0, 1.0])


def test_area_traffic_function_per_sample_or_shared(simulator):
    """Per sample, each sample has its own traffic; shared, the mean flows are simulated once for all."""
    flows = np.stack([_BASE, 0 * _BASE])
    per_sample = area_traffic_function(simulator)(flows, flows, _BASE, _BASE)
    np.testing.assert_array_equal(per_sample, np.stack([simulator.as_is.traffic, np.zeros(STEPS)]))
    shared = area_traffic_function(simulator, per_sample=False)(flows, flows, _BASE, _BASE)
    assert shared.shape == (2, STEPS)
    np.testing.assert_array_equal(shared[0], shared[1])
    assert 0 < shared[0].sum() < simulator.as_is.traffic.sum()


def test_from_directory_reads_the_extraction_files(tmp_path: Path):
    """The simulator loads the network and the vehicles from the bdt-mobility file layout."""
    nodes, edges, vehicles = _network()
    nodes.to_csv(tmp_path / "nodes.csv", index=False)
    edges.to_csv(tmp_path / "edges.csv", index=False)
    vehicles.to_parquet(tmp_path / "platoons_seed_0.parquet")
    sim = TrafficSimulator.from_directory(tmp_path)
    assert len(sim.origin) == 150
    assert sim.edge_in_area.sum() == 2


def test_several_populations_average_the_as_is_and_share_out_the_samples(simulator, tmp_path: Path):
    """The as-is traffic is the mean over the populations; sample i runs on population i modulo their number."""
    nodes, edges, vehicles = _network()
    later = vehicles.assign(second=vehicles["second"] + 3600)  # the same trips one hour later
    nodes.to_csv(tmp_path / "nodes.csv", index=False)
    edges.to_csv(tmp_path / "edges.csv", index=False)
    later.to_parquet(tmp_path / "platoons_seed_1.parquet")
    other = TrafficSimulator.from_directory(tmp_path, population=1)
    np.testing.assert_array_equal(other.departure, later["second"])
    mean = (simulator.as_is.traffic + other.as_is.traffic) / 2

    flows = np.stack([_BASE, 0 * _BASE, 0 * _BASE])
    function = area_traffic_function([simulator, other])
    traffic = function(flows, flows, _BASE, _BASE)
    np.testing.assert_array_equal(traffic[0], mean)
    np.testing.assert_array_equal(traffic[1:], 0)

    doubled = np.stack([2 * _BASE, 2 * _BASE])
    traffic = function(doubled, doubled, _BASE, _BASE)
    assert traffic[0][: _FIRST_STEP + 12].sum() > 0 and traffic[1][: _FIRST_STEP + 12].sum() == 0

    shared = area_traffic_function([simulator, other], per_sample=False)
    np.testing.assert_array_equal(shared(flows[:1], flows[:1], _BASE, _BASE), mean[np.newaxis])
    np.testing.assert_array_equal(shared(flows, flows, _BASE, _BASE)[0], shared(flows, flows, _BASE, _BASE)[1])


def test_model_with_the_simulator(simulator):
    """The as-is model with the simulator as area_traffic yields the as-is simulated traffic."""
    pytest.importorskip("lark")
    from bologna_mobility_twindex import model as bologna

    from civic_digital_twins.dt_model import DistributionEnsemble, Evaluation, Scenario

    as_is = bologna.as_is_model(area_traffic=area_traffic_function(simulator))
    scenario = Scenario(as_is)
    result = Evaluation(scenario).evaluate(ensemble=DistributionEnsemble(scenario, 2))
    traffic = np.asarray(result[as_is.outputs.traffic]).reshape(-1, STEPS)
    np.testing.assert_array_equal(traffic, np.broadcast_to(simulator.as_is.traffic, traffic.shape))
