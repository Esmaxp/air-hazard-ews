"""Builders for hand-made forecasts and volumes used by the risk-engine tests."""

from __future__ import annotations

import numpy as np

from contracts import ForecastResult
from contracts.scenario import ProtectedVolume

HORIZONS = (10.0, 30.0, 60.0)


def cv_forecast(
    pos,
    vel,
    *,
    t0_s: float = 0.0,
    track_id: int = 1,
    pos_sigma: float = 5.0,
    vel_sigma: float = 1.0,
    horizons=HORIZONS,
) -> ForecastResult:
    """Single-component constant-velocity Gaussian forecast, no process noise."""
    x0 = np.concatenate([np.asarray(pos, float), np.asarray(vel, float)])
    p0 = np.diag([pos_sigma**2] * 3 + [vel_sigma**2] * 3)
    means, covs = [], []
    for h in horizons:
        f = np.eye(6)
        f[0:3, 3:6] = h * np.eye(3)
        means.append(f @ x0)
        covs.append(f @ p0 @ f.T)
    n_h = len(horizons)
    return ForecastResult(
        track_id=track_id,
        t0_s=t0_s,
        horizons_s=tuple(horizons),
        kind="gaussian_mixture",
        mixture_weights=np.ones((n_h, 1)),
        mixture_means=np.asarray(means)[:, None, :],
        mixture_covs=np.asarray(covs)[:, None, :, :],
        model_id="test-cv",
    )


def cylinder(radius=100.0, center=(0.0, 0.0), z=(0.0, 150.0), vid="V1") -> ProtectedVolume:
    return ProtectedVolume(
        volume_id=vid,
        kind="cylinder",
        z_min_m=z[0],
        z_max_m=z[1],
        center_en_m=center,
        radius_m=radius,
    )
