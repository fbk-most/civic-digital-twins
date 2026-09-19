"""Tests for the `Categorical` field type.

Like `Distribution`, a `Categorical`-typed field is always abstract (a
`CategoricalIndex` is placeholder-mode regardless of whether it carries
weights), so it must be declared on `inputs:` and supplied by the caller —
Twindex has no construction syntax for it yet (see the `defaults:` block,
still to be designed).
"""

# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("lark")

from civic_digital_twins.dt_model import CategoricalIndex, Evaluation, Index, Scenario  # noqa: E402
from civic_digital_twins.twindex import compile_source  # noqa: E402


def _exec_module(source: str) -> dict:
    namespace: dict = {}
    exec(compile(source, "<twindex>", "exec"), namespace)  # noqa: S102
    return namespace


def test_categorical_input_field_is_usable_in_a_piecewise_guard():
    """A `Categorical`-typed input, supplied by the caller, drives a `piecewise` branch by name."""
    source = (
        "model M:\n"
        "    inputs:\n        mode: Categorical\n        x: Index\n"
        "    outputs:\n        picked: Index\n"
        "    compute:\n"
        '        outputs.picked = piecewise(inputs.x if inputs.mode == "bike", 0 otherwise)\n'
    )
    M = _exec_module(compile_source(source))["M"]
    mode = CategoricalIndex("mode", {"bike": 0.3, "train": 0.7})
    m = M(inputs=M.Inputs(mode=mode, x=Index("x", 1.0)))

    scenario = Scenario(m, overrides={mode: "bike"})
    result = Evaluation(scenario).evaluate()
    assert result[m.outputs.picked] == 1.0
