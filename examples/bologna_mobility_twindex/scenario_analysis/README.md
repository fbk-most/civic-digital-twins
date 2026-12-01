<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bologna Mobility Scenario Analysis

Policy scenario analysis with the single-scenario Bologna Mobility model
(`../bologna_mobility.twx`): 13 what-if scenarios (policy window, fees,
exemptions, behaviour, modal shift, induced demand), each compared with
the as-is scenario.

## How the comparison is computed

- The **as-is** scenario (every vehicle exempted, no charge) is
  evaluated once. It is deterministic, so one sample suffices.
- Each **what-if** scenario is evaluated on its own, with 20 samples of
  the cost threshold (numpy's global generator, seeded per scenario).
- Induced-demand scenarios (`I1`–`I4`) receive the as-is traffic as
  `reference_traffic`; see the parent README.
- KPIs and plots combine each what-if with the as-is: a "difference" is
  what-if minus as-is; the as-is curve is drawn dashed in black.
- The peak-traffic KPIs compare the maximum traffic (vehicles in the
  area), within the policy hours and over the whole day. The daily peak
  can rise while the daily inflow falls: trips postponed past the policy
  window form a new evening peak.

## Files

| File | Content |
|------|---------|
| `scenarios.py` | default policy, behaviour and variants; per-scenario overrides; plot groups |
| `run_scenarios.py` | runs the as-is and the what-ifs, computes KPIs, draws plots |
| `expected_global_kpis_scenarios.csv` | reference KPIs |

## Usage

From the repository root:

```bash
# KPIs to output/kpi/global_kpis_scenarios.csv
uv run python examples/bologna_mobility_twindex/scenario_analysis/run_scenarios.py

# also plots to output/img/
uv run python examples/bologna_mobility_twindex/scenario_analysis/run_scenarios.py --plot
```

With traffic from the traffic simulator (see the parent README), on the
simulator data in `DIR`:

```bash
# one simulation per evaluation, on the first population, with the flows averaged over the samples
uv run python examples/bologna_mobility_twindex/scenario_analysis/run_scenarios.py --simulator DIR

# one simulation per sample (20 per what-if, about a minute and a half each), on 20 populations
uv run python examples/bologna_mobility_twindex/scenario_analysis/run_scenarios.py --simulator DIR \
    --populations 20 --per-sample
```

The as-is traffic averages the as-is runs of the populations. Routes are
recomputed every 120 seconds (`--route-refresh SECONDS` to change it). The output then goes to `output/simulator/`, in
the same layout.

`output/` is created next to `run_scenarios.py`:

```
output/
├── kpi/global_kpis_scenarios.csv   # one column per scenario, one row per KPI
└── img/                            # with --plot
    ├── plot_<group>_<quantity>.png        # scenarios of a group, with the as-is
    └── plot_u_<scenario>_<quantity>.png   # one scenario with its uncertainty band
```

Without the simulator, the KPI table equals `expected_global_kpis_scenarios.csv`
(`tests/twindex/test_bologna_scenario_analysis.py` checks it).
