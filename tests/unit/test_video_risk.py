from __future__ import annotations

import numpy as np

from airews.video.config import RiskConfig
from airews.video.risk import ZoneRiskEngine, _p_event, _time_to_event_s
from airews.video.tracking import PixelTrack

ZONE = [(100.0, 0.0), (200.0, 0.0), (200.0, 100.0), (100.0, 100.0)]


def _track(track_id: int, x: float, y: float, vx: float, vy: float, status="confirmed"):
    return PixelTrack(
        track_id=track_id,
        state=np.array([x, y, vx, vy], dtype=np.float64),
        covariance=np.eye(4),
        status=status,
        hits=5,
        misses=0,
    )


def test_tte_zero_inside_zone_gives_p_event_one_everywhere():
    tte = _time_to_event_s((150.0, 50.0), (0.0, 0.0), ZONE, min_speed_px_s=1.0)
    assert tte == 0.0
    p = _p_event((10.0, 30.0, 60.0), tte, decay_s=15.0)
    assert p == (1.0, 1.0, 1.0)


def test_tte_inf_moving_away_gives_p_event_zero():
    tte = _time_to_event_s((50.0, 50.0), (-10.0, 0.0), ZONE, min_speed_px_s=1.0)
    assert tte == float("inf")
    p = _p_event((10.0, 30.0, 60.0), tte, decay_s=15.0)
    assert p == (0.0, 0.0, 0.0)


def test_tte_finite_moving_toward_zone_and_p_event_monotonic():
    # Start 50px to the left of the zone's near edge (x=100), moving at 10 px/s.
    tte = _time_to_event_s((50.0, 50.0), (10.0, 0.0), ZONE, min_speed_px_s=1.0)
    assert np.isclose(tte, 5.0, atol=0.5)
    horizons = (1.0, 10.0, 30.0, 60.0)
    p = _p_event(horizons, tte, decay_s=15.0)
    assert all(b >= a - 1e-12 for a, b in zip(p, p[1:], strict=False))


def test_stationary_track_far_from_zone_is_not_a_hazard():
    engine = ZoneRiskEngine(ZONE, RiskConfig())
    tr = _track(1, 0.0, 0.0, 0.0, 0.0)
    assessments, alerts = engine.update([tr], t_s=0.0, frame_idx=0)
    assert len(assessments) == 1
    assert assessments[0].alert_level == "none"
    assert alerts == ()


def test_hysteresis_holds_tier_briefly_as_tte_recovers():
    cfg = RiskConfig(warning_s=10.0, caution_s=30.0, advisory_s=60.0, hysteresis_factor=1.5)
    engine = ZoneRiskEngine(ZONE, cfg)

    # Approaching fast enough to be in "warning" (TTE <= 10s).
    tr = _track(1, 0.0, 50.0, 50.0, 0.0)  # 100px away at 50px/s -> TTE=2s
    assessments, alerts = engine.update([tr], t_s=0.0, frame_idx=0)
    assert assessments[0].alert_level == "warning"
    assert len(alerts) == 1 and alerts[0].level == "warning"

    # TTE increases a bit (slower closing speed) but not past 10 * 1.5 = 15s:
    # hysteresis should keep it at "warning" rather than instantly relaxing.
    tr2 = _track(1, 0.0, 86.0, 10.0, 0.0)  # 100 - wait, recompute below
    # Construct a track whose raw TTE is between 10 and 15s (still "warning"
    # under hysteresis even though the raw tier would be "caution").
    tr2 = _track(1, -20.0, 50.0, 10.0, 0.0)  # distance to zone edge = 120px, v=10 -> TTE=12s
    assessments2, _ = engine.update([tr2], t_s=1.0, frame_idx=1)
    assert assessments2[0].alert_level == "warning"  # held by hysteresis

    # Now clearly past the hysteresis margin (TTE > 15s): allowed to drop.
    tr3 = _track(1, -100.0, 50.0, 5.0, 0.0)  # distance 200px, v=5 -> TTE=40s
    assessments3, alerts3 = engine.update([tr3], t_s=2.0, frame_idx=2)
    assert assessments3[0].alert_level in ("advisory", "none")
