# SPDX-License-Identifier: Apache-2.0
"""Run the policy scenarios of the Bologna Mobility scenario analysis.

The as-is scenario is evaluated once; each what-if scenario is evaluated
on its own, with 20 samples of the cost threshold. KPIs and joint plots
combine each what-if with the as-is: a "difference" is what-if minus
as-is. Induced-demand scenarios receive the as-is traffic as
``reference_traffic``.

Usage, from the repository root::

    uv run python examples/bologna_mobility_twindex/scenario_analysis/run_scenarios.py [--plot]
        [--simulator DIR [--populations N] [--per-sample] [--route-refresh SECONDS]]

KPIs go to ``output/kpi/global_kpis_scenarios.csv``, plots (with
``--plot``) to ``output/img/``, both next to this file.

With ``--simulator DIR`` traffic comes from the traffic simulator, on the
road network and vehicles in *DIR* (see ``simulator.py``), and the output
goes to ``output/simulator/``. *DIR* holds ``--populations`` vehicle
populations (default 1); the as-is traffic averages their as-is runs.
Routes are refreshed every ``--route-refresh`` seconds (default 120). Each
evaluation is simulated once, on the first population, with the flows
averaged over the samples; with ``--per-sample``, every sample is
simulated, sample *i* on population *i* modulo their number (about a minute
and a half per simulation).
"""

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # must be called before any other matplotlib sub-imports

import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
from scipy import stats

if __package__ in (None, ""):  # run as a script: make the example package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bologna_mobility_twindex import model as bologna  # noqa: E402
from bologna_mobility_twindex.scenario_analysis.scenarios import (  # noqa: E402
    BEHAVIOUR,
    PLOT_GROUPS,
    SCENARIOS,
    scenario_settings,
)
from civic_digital_twins.dt_model import DistributionEnsemble, Evaluation, Functor, Scenario  # noqa: E402

AS_IS = "As-is"
SAMPLES = 20
SIMULATOR_WORKERS = 8  # processes that refresh the simulator routes
ROUTE_REFRESH = 120  # seconds between route refreshes in the simulator
OUTPUT = Path(__file__).resolve().parent / "output"
TIME_MINUTES = np.arange(0, 24 * 60, 5)  # one value per 5-minute step

logger = logging.getLogger(__name__)


class Run:
    """One evaluated scenario: the model and its per-sample results."""

    def __init__(self, model: Any, size: int) -> None:
        scenario = Scenario(model)
        ensemble = DistributionEnsemble(scenario, size)
        self.model = model
        self.result = Evaluation(scenario).evaluate(ensemble=ensemble, functions=bologna.FUNCTIONS)

    def scalar(self, name: str) -> np.ndarray:
        """Per-sample values of a scalar output, shape (samples,)."""
        return np.asarray(self.result[getattr(self.model.outputs, name)], dtype=float).reshape(-1)

    def series(self, name: str) -> np.ndarray:
        """Per-sample values of a time-varying output, shape (samples, steps)."""
        values = np.asarray(self.result[getattr(self.model.outputs, name)], dtype=float)
        return values.reshape(-1, TIME_MINUTES.size)


def evaluate_as_is(area_traffic: Functor | None = None) -> Run:
    """Evaluate the as-is scenario (deterministic: one sample suffices)."""
    return Run(bologna.as_is_model(BEHAVIOUR, area_traffic=area_traffic), size=1)


def evaluate_what_if(name: str, as_is: Run, area_traffic: Functor | None = None) -> Run:
    """Evaluate what-if scenario *name*; induced demand compares with the as-is traffic."""
    policy, behaviour, variants = scenario_settings(name)
    model = bologna.what_if_model(
        policy,
        behaviour,
        modal_shift=variants["modal_shift"],
        induced_demand=variants["induced_demand"],
        reference_traffic=np.mean(as_is.series("traffic"), axis=0),
        area_traffic=area_traffic,
    )
    return Run(model, size=SAMPLES)


def compute_global_kpis(what_if: Run, as_is: Run, name: str) -> dict[str, float]:
    """Compute the global KPIs of what-if scenario *name* against the as-is."""

    def diff(output: str) -> np.ndarray:
        return what_if.scalar(output) - as_is.scalar(output)

    def shifted(kind: str) -> float:
        return round(int((what_if.scalar(f"total_{kind}") + what_if.scalar(f"total_{kind}_inside")).mean()) / 1000, 1)

    policy, _, _ = scenario_settings(name)
    window_abs, window_rel = _traffic_within_policy_hours(what_if, as_is, policy["start_time"], policy["end_time"])
    avg_cost_mean = float(what_if.scalar("avg_cost").mean())
    return {
        "Inflow difference abs [k veh/day]": round(int(diff("total_inflow").mean()) / 1000, 1),
        "Inflow difference rel [%/day]": round(
            float((diff("total_inflow") / as_is.scalar("total_inflow")).mean()) * 100, 1
        ),
        "Policy-hours peak traffic difference abs [k veh]": round(window_abs / 1000, 1),
        "Policy-hours peak traffic difference rel [%]": round(window_rel * 100, 1),
        "Daily peak traffic difference abs [k veh]": round(int(diff("max_traffic").mean()) / 1000, 1),
        "Daily peak traffic difference rel [%]": round(
            float((diff("max_traffic") / as_is.scalar("max_traffic")).mean()) * 100, 1
        ),
        "Emissions difference abs [kg NOx/day]": round(
            int(what_if.scalar("total_emissions").mean() - as_is.scalar("total_emissions").mean()) / 1000, 1
        ),
        "Emissions difference rel [%]": round(
            float(
                (what_if.scalar("total_emissions").mean() - as_is.scalar("total_emissions").mean())
                / as_is.scalar("total_emissions").mean()
            )
            * 100,
            1,
        ),
        "Paying inflow [k veh/day]": round(int(what_if.scalar("total_paying").mean()) / 1000, 1)
        if avg_cost_mean > 0
        else 0,
        "Collected fees [€/day]": int(what_if.scalar("total_paid").mean()),
        "Time-shifted abs [k veh/day]": shifted("time_shifted"),
        "Mode-shifted abs [k veh/day]": shifted("mode_shifted"),
        "Lost abs [k veh/day]": shifted("lost"),
    }


def _traffic_within_policy_hours(what_if: Run, as_is: Run, start: str, end: str) -> tuple[float, float]:
    """Mean absolute and relative change of the peak traffic inside the policy window."""
    seconds = TIME_MINUTES * 60.0
    mask = (seconds >= bologna.seconds(start)) & (seconds < bologna.seconds(end))
    peak_as_is = as_is.series("traffic")[:, mask].max(axis=1)
    peak_what_if = what_if.series("traffic")[:, mask].max(axis=1)
    return float((peak_what_if - peak_as_is).mean()), float(((peak_what_if - peak_as_is) / peak_as_is).mean())


def plot_ts_kpis(kpi_plot: dict[str, dict[str, np.ndarray]], nameplot: str, which: list[str], path: Path) -> None:
    """Plot the mean time series of the scenarios in *which*, one figure per quantity."""
    palette = plt.get_cmap("tab10")
    for quantity, kpi_scenarios in kpi_plot.items():
        plt.figure()
        for idx, name in enumerate(which):
            mean = np.mean(kpi_scenarios[name], axis=0)
            if name != AS_IS:
                plt.plot(TIME_MINUTES, mean, label=name, color=palette(idx), linewidth=2)
            else:
                plt.plot(TIME_MINUTES, mean, label=name, color="black", linestyle="--", linewidth=2)
        plt.xlabel("Time [minutes from midnight]", fontsize=16)
        plt.ylabel(quantity, fontsize=16)
        plt.title(f"{quantity.capitalize()}", fontsize=18)
        plt.legend(fontsize=12, loc="upper left")
        plt.grid(True)
        plt.tick_params(axis="both", which="major", labelsize=14)
        plt.tight_layout()
        plt.savefig(path / f"plot_{nameplot}_{quantity}.png", dpi=300)
        plt.close()


def distribution(field: np.ndarray, size: float = 10000, num: int = 100) -> np.ndarray:
    """Mean Poisson CDF of *field* on a grid of *num* + 1 values in [0, *size*], per time step."""
    xx, _ = np.meshgrid(np.linspace(0, size, num + 1), range(field.shape[1]))
    zz = stats.poisson(mu=np.expand_dims(field, axis=2)).cdf(np.expand_dims(xx, axis=0))
    return zz.mean(axis=0)


def get_custom_cmap() -> mcolors.LinearSegmentedColormap:
    """Colormap of the uncertainty band: transparent - red - transparent."""
    field_color = [
        "rgba(255,255,255,0.0)",
        "rgba(195,95,100,0.8)",
        "rgba(165,15,21,1.0)",
        "rgba(195,95,100,0.8)",
        "rgba(255,255,255,0.0)",
    ]

    def plotly_to_mpl_color(rgba_str: str) -> tuple[float, float, float, float]:
        numbers = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", rgba_str)]
        return (numbers[0] / 255.0, numbers[1] / 255.0, numbers[2] / 255.0, numbers[3])

    return mcolors.LinearSegmentedColormap.from_list("plotly_field", [plotly_to_mpl_color(c) for c in field_color])


def plot_ts_uncertainty(kpi_plot: dict[str, dict[str, np.ndarray]], nameplot: str, path: Path) -> None:
    """Plot the mean time series of scenario *nameplot* over its uncertainty band, one figure per quantity."""
    for quantity, kpi_scenarios in kpi_plot.items():
        plt.figure()
        plt.plot(TIME_MINUTES, np.mean(kpi_scenarios[nameplot], axis=0), label=nameplot, color="black")
        y_max = plt.gca().get_ylim()[1]
        dist = distribution(kpi_scenarios[nameplot], size=y_max, num=24 * 60).T
        plt.imshow(
            np.flip(dist, axis=0),
            cmap=get_custom_cmap(),
            extent=(0, 24 * 60, 0, y_max),
            interpolation="nearest",
            aspect="auto",
        )
        plt.xlabel("Time [minutes from midnight]", fontsize=16)
        plt.ylabel(quantity, fontsize=16)
        plt.title(f"{quantity.capitalize()} - {nameplot}", fontsize=18)
        plt.grid(True)
        plt.tick_params(axis="both", which="major", labelsize=14)
        plt.tight_layout()
        plt.savefig(path / f"plot_u_{nameplot}_{quantity}.png", dpi=300)
        plt.close()


def _time_series(run: Run) -> dict[str, np.ndarray]:
    return {"Inflow": run.series("inflow"), "Traffic": run.series("traffic"), "Emissions": run.series("emissions")}


def run_all(area_traffic: Functor | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Evaluate the as-is once and every what-if; return the KPI table and the time series to plot.

    *area_traffic* replaces the model's default traffic function.
    """
    logger.info("Evaluating the as-is scenario")
    as_is = evaluate_as_is(area_traffic)
    ts_kpi_plot: dict[str, dict[str, np.ndarray]] = {q: {AS_IS: s} for q, s in _time_series(as_is).items()}
    global_kpis = {}
    for i, name in enumerate(SCENARIOS, start=1):
        logger.info("Evaluating what-if scenario %s", name)
        np.random.seed(42 * 11 - i)  # the ensemble draws from numpy's global generator
        what_if = evaluate_what_if(name, as_is, area_traffic)
        global_kpis[name] = compute_global_kpis(what_if, as_is, name)
        for quantity, series in _time_series(what_if).items():
            ts_kpi_plot[quantity][name] = series
    return pd.DataFrame(global_kpis), ts_kpi_plot


def main(
    plot: bool = False,
    simulator: Path | None = None,
    per_sample: bool = False,
    route_refresh: int = ROUTE_REFRESH,
    populations: int = 1,
) -> None:
    """Run all scenarios; save the KPIs and, if *plot*, the plots.

    With *simulator*, the directory of the simulator data, traffic comes
    from the traffic simulator, once per evaluation or, with *per_sample*,
    once per sample, on *populations* vehicle populations; its routes are
    refreshed every *route_refresh* seconds.
    """
    output = OUTPUT
    area_traffic = None
    if simulator is not None:
        from bologna_mobility_twindex.simulator import TrafficSimulator, area_traffic_function

        output = OUTPUT / "simulator"
        simulators = [
            TrafficSimulator.from_directory(
                simulator, population, route_refresh=route_refresh, refresh_workers=SIMULATOR_WORKERS
            )
            for population in range(populations)
        ]
        area_traffic = area_traffic_function(simulators, per_sample=per_sample)
    table, ts_kpi_plot = run_all(area_traffic)
    kpi_path = output / "kpi"
    kpi_path.mkdir(parents=True, exist_ok=True)
    table.to_csv(kpi_path / "global_kpis_scenarios.csv")
    logger.info("Saved global KPIs to %s", kpi_path / "global_kpis_scenarios.csv")

    if plot:
        img_path = output / "img"
        img_path.mkdir(parents=True, exist_ok=True)
        for group, which in PLOT_GROUPS.items():
            logger.info("Plotting scenarios %s: %s", group, which)
            plot_ts_kpis(ts_kpi_plot, group, which, img_path)
        for name in SCENARIOS:
            logger.info("Plotting the uncertainty of scenario %s", name)
            plot_ts_uncertainty(ts_kpi_plot, name, img_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Bologna Mobility policy scenarios.")
    parser.add_argument("--plot", action="store_true", help="also save the plots")
    parser.add_argument("--simulator", type=Path, metavar="DIR", help="simulate traffic on the data in DIR")
    parser.add_argument(
        "--populations", type=int, default=1, metavar="N", help="with --simulator, vehicle populations in DIR"
    )
    parser.add_argument("--per-sample", action="store_true", help="with --simulator, simulate every sample")
    parser.add_argument(
        "--route-refresh",
        type=int,
        default=ROUTE_REFRESH,
        metavar="SECONDS",
        help=f"with --simulator, seconds between route refreshes (default {ROUTE_REFRESH})",
    )
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    main(
        plot=args.plot,
        simulator=args.simulator,
        per_sample=args.per_sample,
        route_refresh=args.route_refresh,
        populations=args.populations,
    )
