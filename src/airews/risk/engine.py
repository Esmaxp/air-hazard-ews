"""H1 risk engine: `ForecastResult` + `ProtectedVolume` -> `HazardAssessment` / `Alert`.

Usage (once per track per volume per scan, in non-decreasing time order):

    engine = RiskEngine(RiskConfig(), rng=np.random.default_rng(seed))
    assessment, alert = engine.assess(forecast, volume, t_s)
    ...
    lost_alerts = engine.prune(live_track_ids, t_s)   # tracks the tracker dropped

Alert semantics [A]:
- One alert *episode* per (track, volume): it opens when the level leaves
  "none" and closes when it returns to "none" or the track is dropped. The
  episode keeps one `alert_id` and its `t_issue_s`.
- An `Alert` is returned only on a level transition: on issue (none -> tier),
  on a tier change inside the episode (same `alert_id`, new `level`), and on
  clear (`t_clear_s` set, `level` = the last active tier). Otherwise `None`.
- `hazard_type` is always "H1" (H2-H4 out of scope for T-3-02).
- Ids are deterministic: they use a per-engine call counter, not wall-clock
  time or random ids.

Inputs are tracker-based forecasts only; this module never reads truth.
p_event is a Monte-Carlo estimate (see `airews.risk.hazard`), uncalibrated;
tier thresholds are placeholders until the eval-bench validation sweep (E7).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from airews.risk.config import RiskConfig
from airews.risk.hazard import estimate_h1
from airews.risk.tiers import TierState, step_tier
from contracts import Alert, ForecastResult, HazardAssessment
from contracts.scenario import ProtectedVolume

_Key = tuple[int, str]  # (track_id, volume_id)


@dataclass
class _Episode:
    tier: TierState = field(default_factory=TierState)
    alert_id: str | None = None
    t_issue_s: float | None = None
    issue_assessment_id: str | None = None
    last_t_s: float | None = None
    last_assessment_id: str | None = None


class RiskEngine:
    """Stateful H1 risk engine with per-(track, volume) hysteresis.

    Args:
        config: thresholds and estimator settings (`RiskConfig`).
        rng: explicit `numpy.random.Generator` (rule 5). Required when
            `config.method == "monte_carlo"`; ignored for "mean_path".
    """

    def __init__(
        self, config: RiskConfig | None = None, rng: np.random.Generator | None = None
    ) -> None:
        self.config = config or RiskConfig()
        if self.config.method == "monte_carlo" and rng is None:
            raise ValueError("RiskEngine(method='monte_carlo') needs an explicit Generator")
        self._rng = rng
        self._state: dict[_Key, _Episode] = {}
        self._seq = 0
        self._config_hash = self.config.config_hash()

    # ------------------------------------------------------------------ public
    def assess(
        self, forecast: ForecastResult, volume: ProtectedVolume, t_s: float
    ) -> tuple[HazardAssessment, Alert | None]:
        """Assess one track against one volume at time `t_s` (s).

        Returns the `HazardAssessment` (always) and an `Alert` on a level
        transition (else None). Raises ValueError if `t_s` precedes the
        forecast origin (beyond `stale_tolerance_s`) or goes back in time for
        this (track, volume).
        """
        c = self.config
        if t_s < forecast.t0_s - c.stale_tolerance_s:
            raise ValueError(f"t_s={t_s} precedes forecast t0_s={forecast.t0_s}")
        key: _Key = (forecast.track_id, volume.volume_id)
        ep = self._state.setdefault(key, _Episode())
        if ep.last_t_s is not None and t_s < ep.last_t_s:
            raise ValueError(f"t_s={t_s} goes back in time for {key}; call reset() on replay")

        est = estimate_h1(
            forecast,
            volume,
            t_s,
            method=c.method,
            n_samples=c.n_samples,
            time_step_s=c.time_step_s,
            rng=self._rng,
        )
        p_by_level = {t.level: est.p_within(t.horizon_s) for t in c.tiers}
        prev = ep.tier.level
        decision = step_tier(ep.tier, p_by_level, c)
        new = ep.tier.level

        self._seq += 1
        aid = f"H1-{volume.volume_id}-trk{forecast.track_id}-n{self._seq}"
        q_levels, q_values = est.tte_quantiles(c.tte_quantile_levels)
        reasons = [
            decision,
            "p_event: "
            + ", ".join(f"{t.horizon_s:g}s={p_by_level[t.level]:.3f}" for t in c.tiers),
            f"estimator={est.method} n={est.n} dt={c.time_step_s:g}s (uncalibrated)",
            f"forecast={forecast.model_id} config={self._config_hash}",
        ]
        late = [h for h in forecast.horizons_s if est.truncated(h)]
        late += [t.horizon_s for t in c.tiers if est.truncated(t.horizon_s)]
        if late:
            reasons.append(
                f"forecast covers only {est.coverage_s:.1f}s from t_s; "
                f"p at {sorted(set(late))} s is a lower bound"
            )
        assessment = HazardAssessment(
            assessment_id=aid,
            track_ids=(forecast.track_id,),
            t_s=t_s,
            hazard_type="H1",
            horizons_s=forecast.horizons_s,
            p_event=est.p_event(forecast.horizons_s),
            tte_quantile_levels=q_levels,
            tte_quantiles_s=q_values,
            alert_level=new,  # type: ignore[arg-type]
            reasons=tuple(reasons),
        )

        alert: Alert | None = None
        if prev == "none" and new != "none":
            ep.alert_id = f"AL-H1-{volume.volume_id}-trk{forecast.track_id}-n{self._seq}"
            ep.t_issue_s = t_s
            ep.issue_assessment_id = aid
            alert = self._alert(ep, forecast.track_id, new, aid, t_clear_s=None)
        elif prev != "none" and new == "none":
            alert = self._alert(ep, forecast.track_id, prev, aid, t_clear_s=t_s)
            self._close(ep)
        elif prev != new:
            alert = self._alert(ep, forecast.track_id, new, aid, t_clear_s=None)

        ep.last_t_s = t_s
        ep.last_assessment_id = aid
        return assessment, alert

    def drop_track(self, track_id: int, t_s: float) -> tuple[Alert, ...]:
        """Forget a track (all volumes); return clearing Alerts for open episodes."""
        out: list[Alert] = []
        for key in [k for k in self._state if k[0] == track_id]:
            ep = self._state.pop(key)
            if ep.tier.level != "none" and ep.alert_id is not None:
                aid = ep.last_assessment_id or ep.issue_assessment_id or ep.alert_id
                t_clear = max(t_s, ep.t_issue_s if ep.t_issue_s is not None else t_s)
                out.append(self._alert(ep, track_id, ep.tier.level, aid, t_clear_s=t_clear))
        return tuple(out)

    def prune(self, live_track_ids: Iterable[int], t_s: float) -> tuple[Alert, ...]:
        """Drop every known track not in `live_track_ids`; return their clearing Alerts."""
        live = set(live_track_ids)
        out: list[Alert] = []
        for tid in sorted({k[0] for k in self._state} - live):
            out.extend(self.drop_track(tid, t_s))
        return tuple(out)

    def current_level(self, track_id: int, volume_id: str) -> str:
        ep = self._state.get((track_id, volume_id))
        return ep.tier.level if ep is not None else "none"

    def reset(self) -> None:
        """Forget all state (e.g. replay restart). The RNG stream is not rewound."""
        self._state.clear()
        self._seq = 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _alert(
        ep: _Episode, track_id: int, level: str, aid: str, t_clear_s: float | None
    ) -> Alert:
        assert ep.alert_id is not None and ep.t_issue_s is not None
        ids = (ep.issue_assessment_id,) if ep.issue_assessment_id else ()
        if aid not in ids:
            ids = (*ids, aid)
        return Alert(
            alert_id=ep.alert_id,
            hazard_type="H1",
            level=level,  # type: ignore[arg-type]
            track_ids=(track_id,),
            t_issue_s=ep.t_issue_s,
            t_clear_s=t_clear_s,
            assessment_ids=ids,
        )

    @staticmethod
    def _close(ep: _Episode) -> None:
        ep.alert_id = None
        ep.t_issue_s = None
        ep.issue_assessment_id = None
