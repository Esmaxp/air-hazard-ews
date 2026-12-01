"""Image-plane protected-zone intrusion risk for video-sourced pixel tracks.

[A] This is a deliberately simple, uncalibrated geometric heuristic -- a
stand-in so the video front end can emit `contracts.risk.HazardAssessment`
and `contracts.risk.Alert` objects end to end. It is **not** the calibrated
`risk-engine` module (`src/airews/risk/`, a different agent's territory) and
must never be presented in the report or demo as a calibrated probability.
It is scoped to this task's "image-plane mode, fixed camera only" chain
(ADR-001 Section 4, 2026-11-30 owner amendment): no pixel-to-ENU conversion
happens here, the zone and the risk stay in pixels and seconds.

Model, per confirmed/coasting `PixelTrack` and a user-drawn polygon `zone_px`
(sequence of (x, y) pixel points, image-plane convention: x right, y down):

1. If the track's current centroid is already inside the polygon, the
   time-to-event (TTE) is 0 s (already intruding).
2. Otherwise, cast a ray from the centroid along the track's current pixel
   velocity and find the nearest forward intersection with the polygon
   boundary. TTE = (pixel distance to that intersection) / (pixel speed).
   If the track is below `min_speed_px_s` or the ray never meets the
   polygon, TTE = +inf (no intrusion predicted from current motion).
3. `p_event(horizon)` is a logistic function of `(horizon - TTE)`, which is
   monotonically non-decreasing in `horizon` by construction -- required by
   `HazardAssessment`'s validator. TTE = 0 forces `p_event = 1` at every
   horizon (already happening, not merely imminent). TTE = inf forces
   `p_event = 0` everywhere.
4. Alert tiers follow ROADMAP's Advisory (60 s) / Caution (30 s) / Warning
   (10 s) thresholds on TTE, with hysteresis: a tier only clears once TTE
   exceeds `hysteresis_factor` times that tier's threshold, so a track
   hovering near the boundary does not flap between tiers every frame.

`hazard_type` is always `"H1"` (protected-volume intrusion is the closest
fit for a single camera + a single user-drawn zone; `H2` needs a track
pair, which this single-camera front end does not produce).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from airews.video.config import RiskConfig
from airews.video.tracking import PixelTrack
from contracts import Alert, HazardAssessment

_SEVERITY = {"none": 0, "advisory": 1, "caution": 2, "warning": 3}
_EPS = 1e-9


def _point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Even-odd rule point-in-polygon test."""
    x, y = point
    n = len(polygon)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            x_at_y = (xj - xi) * (y - yi) / (yj - yi + _EPS) + xi
            if x < x_at_y:
                inside = not inside
        j = i
    return inside


def _ray_polygon_distance(
    origin: tuple[float, float],
    direction: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> float | None:
    """Nearest forward distance from `origin` along unit `direction` to the
    polygon boundary, or None if the ray never meets it."""
    ox, oy = origin
    dx, dy = direction
    best: float | None = None
    n = len(polygon)
    for i in range(n):
        ax, ay = polygon[i]
        bx, by = polygon[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        rxs = dx * ey - dy * ex
        if abs(rxs) < _EPS:
            continue  # parallel to this edge
        qpx, qpy = ax - ox, ay - oy
        t = (qpx * ey - qpy * ex) / rxs
        u = (qpx * dy - qpy * dx) / rxs
        if t >= 0.0 and -_EPS <= u <= 1.0 + _EPS:
            if best is None or t < best:
                best = t
    return best


def _time_to_event_s(
    position_px: tuple[float, float],
    velocity_px_s: tuple[float, float],
    zone_px: list[tuple[float, float]],
    min_speed_px_s: float,
) -> float:
    if _point_in_polygon(position_px, zone_px):
        return 0.0
    speed = math.hypot(*velocity_px_s)
    if speed < min_speed_px_s:
        return math.inf
    direction = (velocity_px_s[0] / speed, velocity_px_s[1] / speed)
    dist = _ray_polygon_distance(position_px, direction, zone_px)
    if dist is None:
        return math.inf
    return dist / speed


def _p_event(horizons_s: tuple[float, ...], tte_s: float, decay_s: float) -> tuple[float, ...]:
    if math.isinf(tte_s):
        return tuple(0.0 for _ in horizons_s)
    if tte_s <= 0.0:
        return tuple(1.0 for _ in horizons_s)
    return tuple(float(1.0 / (1.0 + math.exp(-(h - tte_s) / decay_s))) for h in horizons_s)


def _raw_tier(tte_s: float, config: RiskConfig) -> str:
    if tte_s <= config.warning_s:
        return "warning"
    if tte_s <= config.caution_s:
        return "caution"
    if tte_s <= config.advisory_s:
        return "advisory"
    return "none"


def _hysteresis_tier(prev_level: str, tte_s: float, config: RiskConfig) -> str:
    raw = _raw_tier(tte_s, config)
    if _SEVERITY[raw] >= _SEVERITY[prev_level]:
        return raw  # same or worse: react immediately
    if prev_level == "none":
        return raw
    thresholds = {
        "warning": config.warning_s,
        "caution": config.caution_s,
        "advisory": config.advisory_s,
    }
    if tte_s > thresholds[prev_level] * config.hysteresis_factor:
        return raw  # clearly past the tier with margin: allow it to drop
    return prev_level  # stay put: hysteresis holds


@dataclass
class _TrackAlertState:
    level: str = "none"
    alert_id: str | None = None
    issue_t_s: float | None = None


class ZoneRiskEngine:
    """Stateful: remembers each track's current alert tier for hysteresis
    and alert-id continuity. Call `update(tracks, t_s, frame_idx)` once per
    frame, in increasing `t_s` order, with the same `zone_px` throughout.
    """

    def __init__(
        self, zone_px: list[tuple[float, float]], config: RiskConfig | None = None
    ) -> None:
        if len(zone_px) < 3:
            raise ValueError("protected-zone polygon needs at least 3 points")
        self._zone = list(zone_px)
        self._config = config or RiskConfig()
        self._alert_state: dict[int, _TrackAlertState] = {}

    def update(
        self, tracks: list[PixelTrack], t_s: float, frame_idx: int
    ) -> tuple[tuple[HazardAssessment, ...], tuple[Alert, ...]]:
        c = self._config
        assessments: list[HazardAssessment] = []
        alerts: list[Alert] = []

        live_ids = set()
        for tr in tracks:
            if tr.status not in ("confirmed", "coasting"):
                continue
            live_ids.add(tr.track_id)
            tte = _time_to_event_s(tr.position_px, tr.velocity_px_s, self._zone, c.min_speed_px_s)
            p_event = _p_event(c.horizons_s, tte, c.tte_decay_s)

            state = self._alert_state.setdefault(tr.track_id, _TrackAlertState())
            new_level = _hysteresis_tier(state.level, tte, c)

            assessment_id = f"H1-video-{tr.track_id}-{frame_idx}"
            quantile_levels: tuple[float, ...] = ()
            quantile_values: tuple[float, ...] = ()
            if np.isfinite(tte):
                quantile_levels = (0.5,)
                quantile_values = (float(tte),)

            assessments.append(
                HazardAssessment(
                    assessment_id=assessment_id,
                    track_ids=(tr.track_id,),
                    t_s=t_s,
                    hazard_type="H1",
                    horizons_s=c.horizons_s,
                    p_event=p_event,
                    tte_quantile_levels=quantile_levels,
                    tte_quantiles_s=quantile_values,
                    alert_level=new_level,  # type: ignore[arg-type]
                    reasons=(
                        f"image-plane TTE={tte:.1f}s"
                        if np.isfinite(tte)
                        else "no intrusion predicted",
                    ),
                )
            )

            if new_level != "none":
                if state.level == "none" or state.alert_id is None:
                    state.alert_id = f"AL-video-{tr.track_id}-{frame_idx}"
                    state.issue_t_s = t_s
                alerts.append(
                    Alert(
                        alert_id=state.alert_id,
                        hazard_type="H1",
                        level=new_level,  # type: ignore[arg-type]
                        track_ids=(tr.track_id,),
                        t_issue_s=state.issue_t_s if state.issue_t_s is not None else t_s,
                        t_clear_s=None,
                        assessment_ids=(assessment_id,),
                    )
                )
            elif state.level != "none":
                # Transition to "none" this frame: emit the clearing update once.
                alerts.append(
                    Alert(
                        alert_id=state.alert_id or f"AL-video-{tr.track_id}-{frame_idx}",
                        hazard_type="H1",
                        level=state.level,  # type: ignore[arg-type]
                        track_ids=(tr.track_id,),
                        t_issue_s=state.issue_t_s if state.issue_t_s is not None else t_s,
                        t_clear_s=t_s,
                        assessment_ids=(assessment_id,),
                    )
                )
            state.level = new_level
            if new_level == "none":
                state.alert_id = None
                state.issue_t_s = None

        # Tracks the tracker has dropped entirely (not merely coasting) that
        # still had an active alert never get a "none" update from the loop
        # above (they are no longer in `tracks`). Emit the clearing Alert for
        # them here, then drop their bookkeeping so the dict does not grow
        # unboundedly.
        for stale_id in list(self._alert_state.keys()):
            if stale_id in live_ids:
                continue
            state = self._alert_state[stale_id]
            if state.level != "none" and state.alert_id is not None:
                alerts.append(
                    Alert(
                        alert_id=state.alert_id,
                        hazard_type="H1",
                        level=state.level,  # type: ignore[arg-type]
                        track_ids=(stale_id,),
                        t_issue_s=state.issue_t_s if state.issue_t_s is not None else t_s,
                        t_clear_s=t_s,
                        assessment_ids=(f"H1-video-{stale_id}-{frame_idx}-lost",),
                    )
                )
            del self._alert_state[stale_id]

        return tuple(assessments), tuple(alerts)
