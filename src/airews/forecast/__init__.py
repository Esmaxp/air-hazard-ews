"""airews.forecast (see CLAUDE.md ownership table).

This sprint (ADR-005 Section 6, T-3-01): CV forecaster only. IMM / learned
models / conformal calibration are deferred (see `docs/knowledge/forecaster.md`).
"""

from airews.forecast.cv import CVProcessNoiseConfig, forecast_cv

__all__ = ["CVProcessNoiseConfig", "forecast_cv"]
