"""Configuration for the H1 risk engine (T-3-02).

All thresholds live here so that `eval-bench` can sweep them on validation data
(ROADMAP 9.3) and freeze them before any test run. Nothing in this module is
tuned: the defaults are placeholders.

Assumptions:
- [A] Tier horizons default to ROADMAP 9.2: Advisory 60 s, Caution 30 s,
  Warning 10 s.
- [A] Default raise/clear probabilities (0.5 / 0.3), raise persistence
  (k = 2 / 2 / 1 scans), downgrade after m = 3 clean scans and a minimum hold of
  3 scans are **uncalibrated placeholders**. They have NOT been selected on
  validation data (no validation scenarios or merged forecaster exist yet,
  2026-12-01). They must be replaced by the eval-bench operating-point sweep
  (E7) and frozen before any test run.
- [A] Monte-Carlo with 512 samples and a 0.5 s membership grid is the default
  p_event estimator (see `airews.risk.hazard`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Literal

from contracts._base import AlertLevel

TIER_ORDER: tuple[AlertLevel, ...] = ("advisory", "caution", "warning")
SEVERITY: dict[str, int] = {"none": 0, "advisory": 1, "caution": 2, "warning": 3}


@dataclass(frozen=True)
class TierConfig:
    """Raise/clear rule for one alert tier.

    The tier is raised when P(event within `horizon_s`) > `p_raise` for
    `k_raise` consecutive scans. A scan is "clean" for this tier when
    P(event within `horizon_s`) < `p_clear`.
    """

    level: AlertLevel
    horizon_s: float
    p_raise: float
    p_clear: float
    k_raise: int = 1

    def __post_init__(self) -> None:
        if self.horizon_s <= 0:
            raise ValueError(f"{self.level}: horizon_s must be positive")
        if not 0.0 <= self.p_clear < self.p_raise <= 1.0:
            raise ValueError(f"{self.level}: need 0 <= p_clear < p_raise <= 1")
        if self.k_raise < 1:
            raise ValueError(f"{self.level}: k_raise must be >= 1")


def _default_tiers() -> tuple[TierConfig, ...]:
    return (
        TierConfig("advisory", horizon_s=60.0, p_raise=0.5, p_clear=0.3, k_raise=2),
        TierConfig("caution", horizon_s=30.0, p_raise=0.5, p_clear=0.3, k_raise=2),
        TierConfig("warning", horizon_s=10.0, p_raise=0.5, p_clear=0.3, k_raise=1),
    )


@dataclass(frozen=True)
class RiskConfig:
    """Full H1 risk-engine configuration.

    Attributes:
        tiers: one `TierConfig` per level, ordered advisory, caution, warning,
            with strictly decreasing horizons.
        m_clean: consecutive clean scans needed before the current tier may be
            downgraded.
        min_hold_scans: minimum number of scans a tier is held after it is
            entered before any downgrade.
        method: "monte_carlo" (default) or "mean_path" (deterministic baseline:
            the mixture-mean trajectory only, p_event in {0, 1}).
        n_samples: Monte-Carlo trajectories per assessment.
        time_step_s: membership-check grid step along each trajectory.
        tte_quantile_levels: time-to-event quantile levels to report.
        stale_tolerance_s: `t_s` may precede `forecast.t0_s` by at most this
            much (clock jitter) before `assess` rejects the call.
    """

    tiers: tuple[TierConfig, ...] = field(default_factory=_default_tiers)
    m_clean: int = 3
    min_hold_scans: int = 3
    method: Literal["monte_carlo", "mean_path"] = "monte_carlo"
    n_samples: int = 512
    time_step_s: float = 0.5
    tte_quantile_levels: tuple[float, ...] = (0.1, 0.5, 0.9)
    stale_tolerance_s: float = 1e-6

    def __post_init__(self) -> None:
        levels = tuple(t.level for t in self.tiers)
        if levels != TIER_ORDER:
            raise ValueError(f"tiers must be ordered {TIER_ORDER}, got {levels}")
        hz = [t.horizon_s for t in self.tiers]
        if not all(a > b for a, b in zip(hz, hz[1:], strict=False)):
            raise ValueError("tier horizons must strictly decrease advisory > caution > warning")
        if self.m_clean < 1 or self.min_hold_scans < 0:
            raise ValueError("m_clean must be >= 1 and min_hold_scans >= 0")
        if self.method not in ("monte_carlo", "mean_path"):
            raise ValueError(f"unknown method {self.method!r}")
        if self.n_samples < 1 or self.time_step_s <= 0:
            raise ValueError("n_samples must be >= 1 and time_step_s > 0")
        if any(not 0 < q < 1 for q in self.tte_quantile_levels):
            raise ValueError("tte_quantile_levels must lie in (0, 1)")
        if list(self.tte_quantile_levels) != sorted(set(self.tte_quantile_levels)):
            raise ValueError("tte_quantile_levels must be strictly increasing")

    def tier(self, level: str) -> TierConfig:
        for t in self.tiers:
            if t.level == level:
                return t
        raise KeyError(level)

    def to_dict(self) -> dict:
        return asdict(self)

    def config_hash(self) -> str:
        """SHA-256 (first 16 hex chars) of the canonical JSON config (SC5)."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
