<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bologna Mobility in Twindex

Area charging for the Bologna city centre, written in Twindex
(`bologna_mobility.twx`). Vehicles entering or starting inside the area
during the policy window pay a fee that depends on their Euro class;
each vehicle may pay, anticipate or postpone its trip, switch to public
transport, or give it up. The model computes the resulting inflow,
traffic, NOx emissions, fees, and shifted and lost vehicles.

## One scenario per evaluation

The model evaluates **one scenario**. Comparisons combine two
evaluations:

- the **as-is** scenario: every vehicle exempted, no charge, no induced
  demand. No behavioural response occurs, so the outputs are the
  baseline flows. It is evaluated once and reused;
- a **what-if** scenario: the policy under study.

A KPI such as "inflow difference" is the what-if total inflow minus the
as-is total inflow.

## Cross-scenario input: `reference_traffic`

Induced demand (`induced_demand="elem_relief"`) responds to the traffic
relief, **as-is traffic minus what-if traffic**. The as-is traffic
belongs to another scenario, so the model receives it as the input
`reference_traffic`, taken from the result of the as-is evaluation:

```python
from civic_digital_twins.dt_model import DistributionEnsemble, Evaluation, Scenario
from bologna_mobility_twindex import model as bologna

def evaluate(m, size=20):
    scenario = Scenario(m)
    ensemble = DistributionEnsemble(scenario, size)
    return Evaluation(scenario).evaluate(ensemble=ensemble, functions=bologna.FUNCTIONS)

as_is = bologna.as_is_model()
as_is_result = evaluate(as_is)

what_if = bologna.what_if_model(
    policy={"start_time": "07:00:00", "end_time": "19:00:00"},
    induced_demand="elem_relief",
    reference_traffic=as_is_result.expected(as_is.outputs.traffic).values,
)
what_if_result = evaluate(what_if)
```

The as-is evaluation therefore runs first. With induced demand `"none"`
(the as-is itself included) `reference_traffic` is not used.

This dependency between evaluations is not visible in the model: the
code that runs the evaluations (here `scenario_analysis/run_scenarios.py`)
orders them and passes the result on. The reference enters as data: the
as-is is deterministic, so its expected traffic is the traffic of every
sample; with a stochastic reference scenario, passing its expected value
would lose the pairing between its samples and the what-if samples.

## Traffic: estimate or simulation

The model computes traffic with the function `area_traffic`, which
receives the inflow and starting vehicles of the scenario and those of the
data (the as-is). `model.py` binds it to one of two implementations:

- by default, `ts_solve` (`functions.py`): the steady-state estimate,
  each vehicle staying in the area for 20 minutes;
- `simulator.py`: the FTS microscopic traffic simulator
  (`fast-traffic-simulator`), on a road network and one or more as-is
  vehicle populations, in the file layout of the bdt-mobility extraction
  pipeline (`nodes.csv`, `edges.csv`, `platoons_seed_{k}.parquet`):

  ```python
  from bologna_mobility_twindex.simulator import TrafficSimulator, area_traffic_function

  simulators = [
      TrafficSimulator.from_directory(path_to_the_simulator_data, k, route_refresh=120, refresh_workers=8)
      for k in range(20)
  ]
  what_if = bologna.what_if_model(policy, area_traffic=area_traffic_function(simulators))
  ```

Each population is one draw of the as-is trips, with their departures
following the model's 5-minute inflow and starting series. Routes are
recomputed every `route_refresh` seconds (300 by default): with fewer
refreshes, the vehicles that depart together share the same shortest paths
for longer.

The simulator first runs the as-is vehicles of each population. Vehicles coming from outside
are inflow at the step they first enter the area; vehicles starting inside
are starting at their departure step. For a scenario, the number of
vehicles of each kind changes in each 5-minute step by the ratio of the
scenario's flow to the as-is flow:

- where the flow falls, vehicles are dropped at random into a pool;
- where it rises, the extra vehicles come from the pool: each keeps its
  origin and destination and moves to a random second of the step, as a
  time-shifted trip. Once the pool is exhausted, vehicles of the step
  itself are cloned, as new trips (induced demand).

Then the day is simulated again (about a minute and a half with
120-second route refresh). Traffic is the number of vehicles on the roads
of the area, averaged over each step. With the as-is flows the as-is
traffic is returned unchanged, averaged over the populations.

The pool does not tell time-shifted trips from mode-shifted or lost ones:
the trips moved to other steps are a random sample of the dropped ones.
`area_traffic_function` simulates every sample of an evaluation, sample
*i* on population *i* modulo their number, or, with `per_sample=False`,
the flows averaged over the samples once, on the first population.

The simulator data are not part of this repository.

## Files

| File | Content |
|------|---------|
| `bologna_mobility.twx` | the model |
| `functions.py` | numpy functions the model calls: `area_traffic` with `ts_solve` (steady-state traffic), `ts_b_choose` (competing behaviours) |
| `simulator.py` | `area_traffic` from the FTS traffic simulator |
| `data.py` | base flows (5-minute steps) and Euro-class tables |
| `model.py` | compiles the model; `as_is_model()`, `what_if_model()`, default parameters, the choice of `area_traffic` |
| `scenario_analysis/` | policy scenario analysis: 13 what-ifs against the as-is, KPIs and plots |

Compiling the `.twx` runs `ruff format`, so run the code through
`uv run` (or with the virtual environment activated).
