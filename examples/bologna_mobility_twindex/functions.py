# SPDX-License-Identifier: Apache-2.0
"""Numpy functions called by the Bologna Mobility model.

Each receives raw arrays in the evaluation layout, whose DOMAIN axes are
ordered by name; with the model's axes (``euro``, ``time``) time is the
last dimension, which ``ts_solve`` relies on.
"""

from itertools import combinations

import numpy as np

P_RECORD_FREQUENCY = 12  # records per hour (5-minute steps)
P_DWELL_TIME_BM = 1 / 3  # hours a vehicle stays in the area


def ts_solve(
    ts: np.ndarray, dwell_time: float = P_DWELL_TIME_BM, max_iter: int = 100, min_diff: float = 1e-5
) -> np.ndarray:
    """Solve steady-state traffic iteratively."""
    tau = dwell_time * P_RECORD_FREQUENCY
    series = ts.copy()
    for _ in range(max_iter):
        mu = 1 + (tau - 1)
        alfa = (mu - 1) / mu
        next_series = ts + np.roll(series, 1, axis=-1) * alfa
        if np.max(np.abs(series - next_series)) < min_diff:
            break
        series = next_series
    return series


def area_traffic(
    inflow: np.ndarray, starting: np.ndarray, base_inflow: np.ndarray, base_starting: np.ndarray
) -> np.ndarray:
    """Traffic in the area: the steady-state estimate of :func:`ts_solve` (the base flows are not used)."""
    return ts_solve(inflow + starting)


def ts_b_choose(w_a: np.ndarray, *list_w_b: np.ndarray) -> np.ndarray:
    """Competitive probability allocation across behaviour fractions."""
    if np.all(w_a == 1):
        return np.ones_like(w_a)
    if len(list_w_b) == 0:
        return np.ones_like(w_a)
    for w_b in list_w_b:
        if np.all(w_b == 1):
            return np.zeros_like(w_a)
    p = np.zeros_like(w_a)
    for r in range(len(list_w_b) + 1):
        for indices in combinations(range(len(list_w_b)), r):
            p_tmp = w_a.copy()
            for i, w_b in enumerate(list_w_b):
                if i in indices:
                    p_tmp = p_tmp * w_b
                else:
                    p_tmp = p_tmp * (1 - w_b)
            if r > 0:
                denominator = w_a.copy()
                for idx in indices:
                    denominator = denominator + list_w_b[idx]
                weight = np.divide(w_a, denominator, out=np.zeros_like(denominator), where=denominator != 0)
                p_tmp = p_tmp * weight
            p = p + p_tmp
    return p
