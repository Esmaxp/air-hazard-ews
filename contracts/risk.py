"""Forecast and risk contracts: ForecastResult, HazardAssessment, Alert.

Forecasters and risk modules consume `Track` only, never truth (rule 7).

Assumptions:
- [A] Forecast horizons T_h in {10, 30, 60} s by default; the contract accepts
  any strictly increasing positive horizons.
- [A] A forecast is either Monte-Carlo samples or a Gaussian mixture per horizon.
- [A] Probabilities and quantiles are given per horizon as parallel tuples so
  the objects serialize cleanly to JSON.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from contracts._base import STATE_DIM, AlertLevel, Array, ContractModel, HazardType


class ForecastResult(ContractModel):
    track_id: int = Field(ge=0)
    t0_s: float
    horizons_s: tuple[float, ...] = Field(min_length=1)
    kind: Literal["samples", "gaussian_mixture"]
    samples: Array | None = None  # (H, S, 6)
    mixture_weights: Array | None = None  # (H, K)
    mixture_means: Array | None = None  # (H, K, 6)
    mixture_covs: Array | None = None  # (H, K, 6, 6)
    model_id: str
    calibration_set_id: str | None = None
    coverage_levels: tuple[float, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> ForecastResult:
        hz = np.asarray(self.horizons_s)
        if np.any(hz <= 0) or np.any(np.diff(hz) <= 0):
            raise ValueError("horizons_s must be positive and strictly increasing")
        if any(not 0 < c < 1 for c in self.coverage_levels):
            raise ValueError("coverage_levels must lie in (0, 1)")
        n_h = hz.size
        mix = (self.mixture_weights, self.mixture_means, self.mixture_covs)
        if self.kind == "samples":
            if self.samples is None or any(m is not None for m in mix):
                raise ValueError("kind=samples needs samples and no mixture fields")
            if self.samples.ndim != 3 or self.samples.shape[0] != n_h:
                raise ValueError("samples must have shape (H, S, 6)")
            if self.samples.shape[2] != STATE_DIM:
                raise ValueError("samples must have shape (H, S, 6)")
        else:
            if self.samples is not None or any(m is None for m in mix):
                raise ValueError("kind=gaussian_mixture needs all mixture fields, no samples")
            w, mu, cov = mix
            if w.ndim != 2 or w.shape[0] != n_h:
                raise ValueError("mixture_weights must have shape (H, K)")
            k = w.shape[1]
            if mu.shape != (n_h, k, STATE_DIM) or cov.shape != (n_h, k, STATE_DIM, STATE_DIM):
                raise ValueError("mixture_means (H, K, 6) / mixture_covs (H, K, 6, 6) mismatch")
            if np.any(w < 0) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-6):
                raise ValueError("mixture_weights must be non-negative and sum to 1 per horizon")
        return self


class HazardAssessment(ContractModel):
    assessment_id: str
    track_ids: tuple[int, ...] = Field(min_length=1, max_length=2)  # H2 uses a pair
    t_s: float
    hazard_type: HazardType
    horizons_s: tuple[float, ...] = Field(min_length=1)
    p_event: tuple[float, ...]  # P(event within horizon), parallel to horizons_s
    tte_quantile_levels: tuple[float, ...] = ()
    tte_quantiles_s: tuple[float, ...] = ()  # time-to-event, parallel to levels
    alert_level: AlertLevel | Literal["none"]
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> HazardAssessment:
        if len(self.p_event) != len(self.horizons_s):
            raise ValueError("p_event must be parallel to horizons_s")
        if any(not 0 <= p <= 1 for p in self.p_event):
            raise ValueError("p_event values must lie in [0, 1]")
        if any(b < a - 1e-12 for a, b in zip(self.p_event, self.p_event[1:], strict=False)):
            raise ValueError("p_event must be non-decreasing with horizon")
        if len(self.tte_quantile_levels) != len(self.tte_quantiles_s):
            raise ValueError("tte quantile levels and values must be parallel")
        if any(not 0 < q < 1 for q in self.tte_quantile_levels):
            raise ValueError("tte quantile levels must lie in (0, 1)")
        if any(t < 0 for t in self.tte_quantiles_s):
            raise ValueError("time-to-event must be non-negative")
        if self.hazard_type == "H2" and len(self.track_ids) != 2:
            raise ValueError("H2 needs a track pair")
        return self


class Alert(ContractModel):
    alert_id: str
    hazard_type: HazardType
    level: AlertLevel
    track_ids: tuple[int, ...] = Field(min_length=1, max_length=2)
    t_issue_s: float
    t_clear_s: float | None = None
    assessment_ids: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Alert:
        if self.t_clear_s is not None and self.t_clear_s < self.t_issue_s:
            raise ValueError("t_clear_s must not precede t_issue_s")
        return self
