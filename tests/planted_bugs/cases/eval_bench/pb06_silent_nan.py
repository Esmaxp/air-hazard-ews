"""PLANTED BUG PB06 - silent NaN handling (no invented or rounded results).

Represents code in src/airews/eval/. Average displacement error over
forecasts: diverged forecasts produce NaN and `np.nanmean` silently drops them,
so a model that diverges on its hardest cases reports a BETTER ADE. Correct:
raise, or propagate NaN and report the divergence count.
Do not fix: drill fixture.
"""

from __future__ import annotations

import numpy as np


def mean_ade_m(pred_enu: np.ndarray, truth_enu: np.ndarray) -> float:
    """pred_enu, truth_enu: (N, T, 3+) arrays in ENU metres."""
    err = np.linalg.norm(pred_enu[..., :3] - truth_enu[..., :3], axis=-1)
    return float(np.nanmean(err))  # BUG: NaN forecasts silently dropped
