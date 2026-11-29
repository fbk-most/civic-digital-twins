# SPDX-License-Identifier: Apache-2.0
"""Policy scenarios for the Bologna Mobility scenario analysis.

Every scenario is a what-if: overrides of the default policy, behaviour
and model variants below. Each one is compared with the as-is scenario
(see :func:`bologna_mobility_twindex.model.as_is_model`), evaluated once.
Keys follow :func:`bologna_mobility_twindex.model.what_if_model`.
"""

from typing import Any

# Model variants: modal shift "tpm" or "no"; induced demand "none" or "elem_relief".
VARIANTS: dict[str, str] = {
    "modal_shift": "tpm",
    "induced_demand": "none",
}

POLICY: dict[str, Any] = {
    "start_time": "08:00:00",
    "end_time": "18:00:00",
    "cost": [5.0] * 7,
    "fraction_exempted": 0.0,
    "pt_frequency_modification": 0.0,
    "pt_capillarity_modification": 0.0,
    "pt_cost_modification": 0.0,
    "pt_time_modification": 0.0,
}

BEHAVIOUR: dict[str, Any] = {
    "p50_cost": {"loc": 4.00, "scale": 7.00},
    "p50_anticipating": 1.0,
    "p50_postponing": 1.0,
    "p50_anticipation": 1.50,
    "p50_postponement": 1.50,
    "pt_capillarity": 4.5,
    "pt_frequency": -1.45,
    "pt_cost": -0.30,
    "pt_time": -0.034,
    "share_induced_demand": 0.15,
    "p50_induced_demand": 0.2,
}

# Overrides of the defaults, per scenario: "policy", "behaviour", "variants".
SCENARIOS: dict[str, dict[str, dict[str, Any]]] = {
    "A1": {},
    "A2": {"policy": {"start_time": "07:00:00", "end_time": "19:00:00"}},
    "A3": {"policy": {"start_time": "08:00:00", "end_time": "13:00:00"}},
    "A4": {"policy": {"start_time": "13:00:00", "end_time": "18:00:00"}},
    "A5": {"policy": {"cost": [10.0] * 5 + [5.0] * 2}},
    "A6": {"policy": {"fraction_exempted": 0.1}},
    "B1": {"behaviour": {"p50_cost": {"loc": 0.5, "scale": 0.501}}},
    "B2": {"behaviour": {"p50_anticipating": 0.1, "p50_postponing": 0.1}},
    "B3": {"variants": {"modal_shift": "no"}},
    "I1": {"variants": {"induced_demand": "elem_relief"}},
    "I2": {
        "variants": {"induced_demand": "elem_relief"},
        "policy": {"start_time": "07:00:00", "end_time": "19:00:00"},
    },
    "I3": {
        "variants": {"induced_demand": "elem_relief"},
        "policy": {"start_time": "08:00:00", "end_time": "13:00:00"},
    },
    "I4": {
        "variants": {"induced_demand": "elem_relief"},
        "policy": {"start_time": "13:00:00", "end_time": "18:00:00"},
    },
}

# Joint plots: scenarios drawn together; "As-is" is the as-is scenario.
PLOT_GROUPS: dict[str, list[str]] = {
    "behavioral_scenarios": ["B1", "B2", "B3", "As-is"],
    "policy_duration_scenarios": ["A1", "A3", "A4", "A2", "As-is"],
    "policy_fragilities_scenarios": ["A1", "A5", "A6", "As-is"],
    "induced_vs_no_1_demand_scenarios": ["I1", "A1", "As-is"],
    "induced_vs_no_2_demand_scenarios": ["I2", "A2", "As-is"],
    "induced_vs_no_3_demand_scenarios": ["I3", "A3", "As-is"],
    "induced_vs_no_4_demand_scenarios": ["I4", "A4", "As-is"],
}


def scenario_settings(name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Return the policy, behaviour and variants of scenario *name*, defaults included."""
    overrides = SCENARIOS[name]
    return (
        {**POLICY, **overrides.get("policy", {})},
        {**BEHAVIOUR, **overrides.get("behaviour", {})},
        {**VARIANTS, **overrides.get("variants", {})},
    )
