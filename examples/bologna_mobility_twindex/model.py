# SPDX-License-Identifier: Apache-2.0
"""Build Bologna Mobility models from ``bologna_mobility.twx``.

The model evaluates one scenario. :func:`as_is_model` builds the as-is
scenario (neutral policy: every vehicle exempted, no charge, no induced
demand); :func:`what_if_model` builds a scenario with the policy under
study. With ``induced_demand="elem_relief"`` a what-if needs the as-is
traffic (``reference_traffic``), taken from the result of the as-is
evaluation; see the note at the top of ``bologna_mobility.twx``.

Traffic is computed by the model function ``area_traffic``: by default the
steady-state estimate ``ts_solve``; pass ``area_traffic=`` to use another
implementation, such as the traffic simulator of ``simulator.py``.

Compiling the ``.twx`` runs ``ruff format`` from ``PATH``, so run this
code through ``uv run`` (or with the virtual environment activated).
"""

import functools
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from civic_digital_twins.dt_model import ConstIndex, DistributionIndex, Functor, Index, NumpyBackend, TimeseriesIndex
from civic_digital_twins.twindex import compile_source

from .data import euro_class_emission, euro_class_split, vehicle_inflow, vehicle_starting
from .functions import area_traffic, ts_b_choose

MODEL_SOURCE = Path(__file__).with_name("bologna_mobility.twx")

FUNCTIONS = {"area_traffic": NumpyBackend.adapt(area_traffic), "ts_b_choose": NumpyBackend.adapt(ts_b_choose)}

EURO_CLASSES = tuple(f"euro_{e}" for e in range(7))

# Policy: window as "HH:MM:SS", one fee per Euro class, exempted share, PT modifications.
DEFAULT_POLICY: dict[str, Any] = {
    "start_time": "07:30:00",
    "end_time": "19:30:00",
    "cost": [5.00 - e * 0.25 for e in range(7)],
    "fraction_exempted": 0.15,
    "pt_capillarity_modification": 0.0,
    "pt_frequency_modification": 0.0,
    "pt_cost_modification": 0.0,
    "pt_time_modification": 0.0,
}

# The as-is: every vehicle exempted and no charge, so no behavioural response.
AS_IS_POLICY: dict[str, Any] = {**DEFAULT_POLICY, "fraction_exempted": 1.0, "cost": [0.0] * 7}

# Behaviour; p50_cost holds the parameters of a uniform distribution.
DEFAULT_BEHAVIOUR: dict[str, Any] = {
    "p50_cost": {"loc": 4.00, "scale": 7.00},
    "p50_anticipating": 0.25,
    "p50_postponing": 0.5,
    "p50_anticipation": 0.50,
    "p50_postponement": 0.50,
    "pt_capillarity": 4.5,
    "pt_frequency": -1.45,
    "pt_cost": -0.30,
    "pt_time": -0.034,
    "share_induced_demand": 0.15,
    "p50_induced_demand": 0.2,
}


@functools.cache
def model_module() -> dict[str, Any]:
    """Compile ``bologna_mobility.twx`` and return the generated module's namespace."""
    namespace: dict[str, Any] = {}
    generated = compile(compile_source(MODEL_SOURCE.read_text()), f"<generated from {MODEL_SOURCE.name}>", "exec")
    exec(generated, namespace)  # noqa: S102
    return namespace


def seconds(clock: str) -> float:
    """Convert ``"HH:MM:SS"`` to seconds from midnight."""
    hours, minutes, secs = (int(part) for part in clock.split(":"))
    return float(hours * 3600 + minutes * 60 + secs)


def as_is_model(
    behaviour: dict[str, Any] | None = None, *, modal_shift: str = "tpm", area_traffic: Functor | None = None
) -> Any:
    """Build the as-is scenario: neutral policy, no induced demand."""
    return _build(
        AS_IS_POLICY,
        behaviour,
        modal_shift=modal_shift,
        induced_demand="none",
        reference_traffic=None,
        area_traffic=area_traffic,
    )


def what_if_model(
    policy: dict[str, Any] | None = None,
    behaviour: dict[str, Any] | None = None,
    *,
    modal_shift: str = "tpm",
    induced_demand: str = "none",
    reference_traffic: np.ndarray | None = None,
    area_traffic: Functor | None = None,
) -> Any:
    """Build a what-if scenario; *policy* and *behaviour* override the defaults key by key.

    *reference_traffic* is the as-is traffic (one value per time step),
    required when *induced_demand* is ``"elem_relief"``. *area_traffic*
    replaces the default traffic function.
    """
    if induced_demand == "elem_relief" and reference_traffic is None:
        raise ValueError('induced_demand="elem_relief" needs reference_traffic: the traffic of the as-is scenario')
    return _build(
        {**DEFAULT_POLICY, **(policy or {})},
        behaviour,
        modal_shift=modal_shift,
        induced_demand=induced_demand,
        reference_traffic=reference_traffic,
        area_traffic=area_traffic,
    )


def _build(
    policy: dict[str, Any],
    behaviour: dict[str, Any] | None,
    *,
    modal_shift: str,
    induced_demand: str,
    reference_traffic: np.ndarray | None,
    area_traffic: Functor | None,
) -> Any:
    ns = model_module()
    model_class, euro = ns["BolognaMobility"], ns["EURO_AXIS"]
    b = {**DEFAULT_BEHAVIOUR, **(behaviour or {})}
    steps = len(vehicle_inflow)
    if reference_traffic is None:
        reference = TimeseriesIndex("reference traffic (unused)", np.zeros(steps))
    else:
        reference = TimeseriesIndex("reference traffic (as-is)", np.asarray(reference_traffic, dtype=float))
    inputs = model_class.Inputs(
        ts=TimeseriesIndex("time", np.arange(steps) * 300.0),
        ts_inflow=TimeseriesIndex("inflow", vehicle_inflow),
        ts_starting=TimeseriesIndex("starting", vehicle_starting),
        euro_class_split=ConstIndex(
            "euro class split", np.array([euro_class_split[c] for c in EURO_CLASSES]), axes=(euro,)
        ),
        euro_class_emission=ConstIndex(
            "euro class emission", np.array([euro_class_emission[c] for c in EURO_CLASSES]), axes=(euro,)
        ),
        reference_traffic=reference,
        i_p_start_time=Index("start time", seconds(policy["start_time"])),
        i_p_end_time=Index("end time", seconds(policy["end_time"])),
        i_p_cost=Index("cost", np.array(policy["cost"], dtype=float), axes=(euro,)),
        i_p_fraction_exempted=Index("exempted vehicles", policy["fraction_exempted"]),
        i_p_pt_capillarity_modification=Index("PT capillarity modification", policy["pt_capillarity_modification"]),
        i_p_pt_frequency_modification=Index("PT frequency modification", policy["pt_frequency_modification"]),
        i_p_pt_cost_modification=Index("PT cost modification", policy["pt_cost_modification"]),
        i_p_pt_time_modification=Index("PT time modification", policy["pt_time_modification"]),
        i_b_p50_cost=DistributionIndex("cost 50% threshold", stats.uniform, b["p50_cost"]),
        i_b_p50_anticipating=Index("anticipation 50% likelihood", b["p50_anticipating"]),
        i_b_p50_postponing=Index("postponement 50% likelihood", b["p50_postponing"]),
        i_b_p50_anticipation=Index("anticipation 50% threshold", b["p50_anticipation"]),
        i_b_p50_postponement=Index("postponement 50% threshold", b["p50_postponement"]),
        i_b_pt_capillarity=Index("importance of PT capillarity", b["pt_capillarity"]),
        i_b_pt_frequency=Index("importance of PT frequency", b["pt_frequency"]),
        i_b_pt_cost=Index("importance of PT cost", b["pt_cost"]),
        i_b_pt_time=Index("importance of PT time difference", b["pt_time"]),
        i_b_share_induced_demand=Index("maximum share of induced demand", b["share_induced_demand"]),
        i_b_p50_induced_demand=Index("induced demand 50% threshold", b["p50_induced_demand"]),
    )
    return model_class(
        inputs=inputs,
        config=model_class.Config(modal_shift=modal_shift, induced_demand=induced_demand),
        fns=model_class.Functions(**{**FUNCTIONS, **({"area_traffic": area_traffic} if area_traffic else {})}),
    )
