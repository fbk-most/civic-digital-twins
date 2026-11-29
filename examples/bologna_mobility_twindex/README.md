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

## Files

| File | Content |
|------|---------|
| `bologna_mobility.twx` | the model |
| `functions.py` | numpy functions the model calls: `ts_solve` (steady-state traffic), `ts_b_choose` (competing behaviours) |
| `data.py` | base flows (5-minute steps) and Euro-class tables |
| `model.py` | compiles the model; `as_is_model()`, `what_if_model()`, default parameters |
| `scenario_analysis/` | policy scenario analysis: 13 what-ifs against the as-is, KPIs and plots |

Compiling the `.twx` runs `ruff format`, so run the code through
`uv run` (or with the virtual environment activated).
