"""The Bologna Mobility scenario analysis reproduces the published KPI table."""

# SPDX-License-Identifier: Apache-2.0

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lark")

from bologna_mobility_twindex.scenario_analysis import run_scenarios  # noqa: E402

_EXPECTED = Path(run_scenarios.__file__).with_name("expected_global_kpis_scenarios.csv")


@pytest.fixture
def global_random_state():
    """Restore numpy's global generator, which the runner seeds."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


def test_global_kpis_match_the_expected_table(global_random_state):
    """As-is once plus 13 seeded what-ifs give exactly the KPIs of the original scenario analysis."""
    table, _ = run_scenarios.run_all()
    written = pd.read_csv(io.StringIO(table.to_csv()), index_col=0)  # as saved by the runner
    pd.testing.assert_frame_equal(written, pd.read_csv(_EXPECTED, index_col=0))
