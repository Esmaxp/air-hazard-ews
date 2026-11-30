"""Tests for the H1 RiskEngine and the tier hysteresis state machine (T-3-02)."""

from __future__ import annotations

import numpy as np
import pytest
from _risk_test_helpers import cv_forecast, cylinder

from airews.risk import RiskConfig, RiskEngine, TierConfig
from airews.risk.tiers import TierState, step_tier
from contracts import Alert, HazardAssessment

SCAN_S = 0.1  # 10 Hz scan rate [A]


def _engine(seed: int = 0, **kw) -> RiskEngine:
    return RiskEngine(RiskConfig(n_samples=256, **kw), rng=np.random.default_rng(seed))


def _approach(t_s: float, x0: float = -250.0, speed: float = 20.0, track_id: int = 1):
    """Track on a straight line towards the origin cylinder, forecast issued at t_s."""
    return cv_forecast((x0 + speed * t_s, 0.0, 50.0), (speed, 0.0, 0.0), t0_s=t_s,
                       track_id=track_id)


# ------------------------------------------------------------------ end-to-end basics
def test_imminent_entry_gives_warning_and_one_issue_alert():
    eng = _engine()
    ha, alert = eng.assess(_approach(0.0), cylinder(), 0.0)  # entry at ~7.5 s
    assert isinstance(ha, HazardAssessment) and ha.hazard_type == "H1"
    assert ha.p_event[0] > 0.9 and ha.p_event == tuple(sorted(ha.p_event))
    assert ha.alert_level == "warning"
    assert 0.5 in ha.tte_quantile_levels
    tte50 = ha.tte_quantiles_s[ha.tte_quantile_levels.index(0.5)]
    assert tte50 == pytest.approx(7.5, abs=1.0)
    assert isinstance(alert, Alert)
    assert alert.level == "warning" and alert.t_issue_s == 0.0 and alert.t_clear_s is None
    assert alert.assessment_ids == (ha.assessment_id,)


def test_receding_track_gives_none_and_no_alert():
    eng = _engine()
    fc = cv_forecast((500.0, 0.0, 50.0), (20.0, 0.0, 0.0))
    ha, alert = eng.assess(fc, cylinder(), 0.0)
    assert ha.p_event == (0.0, 0.0, 0.0)
    assert ha.alert_level == "none" and alert is None
    assert ha.tte_quantiles_s == ()


def test_alert_emitted_exactly_once_while_tier_is_steady():
    eng = _engine()
    alerts = []
    levels = []
    for i in range(20):  # 2 s of a steady approach, entry stays < 10 s ahead
        t = i * SCAN_S
        ha, al = eng.assess(_approach(t), cylinder(), t)
        levels.append(ha.alert_level)
        if al is not None:
            alerts.append(al)
    assert set(levels) == {"warning"}
    assert len(alerts) == 1 and alerts[0].t_clear_s is None


def test_escalation_advisory_caution_warning_keeps_alert_id():
    # Entry at 50 s at t=0 -> advisory, then caution, then warning as it closes.
    eng = _engine()
    alerts = []
    t = 0.0
    while t <= 45.0:
        _, al = eng.assess(_approach(t, x0=-1100.0), cylinder(), t)
        if al is not None:
            alerts.append(al)
        t = round(t + 0.5, 6)
    assert [a.level for a in alerts] == ["advisory", "caution", "warning"]
    assert len({a.alert_id for a in alerts}) == 1
    assert all(a.t_issue_s == alerts[0].t_issue_s for a in alerts)
    assert all(a.t_clear_s is None for a in alerts)


def test_approach_and_abort_clears_with_t_clear():
    eng = _engine()
    vol = cylinder()
    issued = None
    for i in range(5):
        t = i * SCAN_S
        _, al = eng.assess(_approach(t), vol, t)
        issued = issued or al
    assert issued is not None and issued.level == "warning"
    # Track turns away: now heading east-to-west away from the volume.
    clear = None
    n_after = 0
    for i in range(5, 40):
        t = i * SCAN_S
        fc = cv_forecast((-242.0 - 20.0 * (t - 0.4), 0.0, 50.0), (-20.0, 0.0, 0.0), t0_s=t)
        ha, al = eng.assess(fc, vol, t)
        n_after += 1
        if al is not None:
            clear = al
            break
    assert clear is not None
    # hysteresis: not cleared before m_clean clean scans / min_hold scans
    assert n_after >= eng.config.m_clean
    assert clear.alert_id == issued.alert_id
    assert clear.t_clear_s == pytest.approx(t) and clear.t_issue_s == issued.t_issue_s
    assert clear.level == "warning"
    assert ha.alert_level == "none"


def test_dropped_track_gets_clearing_alert_and_prune_works():
    eng = _engine()
    _, issued = eng.assess(_approach(0.0, track_id=7), cylinder(), 0.0)
    eng.assess(cv_forecast((900, 0, 50), (10, 0, 0), track_id=8), cylinder(), 0.0)
    out = eng.prune(live_track_ids=[8], t_s=0.3)
    assert len(out) == 1
    assert out[0].alert_id == issued.alert_id and out[0].t_clear_s == 0.3
    assert eng.current_level(7, "V1") == "none"
    assert eng.prune([8], 0.4) == ()  # nothing left to clear
    assert eng.drop_track(8, 0.5) == ()  # track 8 had no open alert


def test_volumes_are_tracked_independently():
    eng = _engine()
    near, far = cylinder(vid="near"), cylinder(center=(5000.0, 0.0), vid="far")
    ha1, a1 = eng.assess(_approach(0.0), near, 0.0)
    ha2, a2 = eng.assess(_approach(0.0), far, 0.0)
    assert ha1.alert_level == "warning" and a1 is not None
    assert ha2.alert_level == "none" and a2 is None


def test_engine_deterministic_from_seed():
    def run(seed):
        eng = _engine(seed)
        return [eng.assess(_approach(i * SCAN_S, x0=-900.0), cylinder(), i * SCAN_S)[0]
                for i in range(10)]

    a, b = run(3), run(3)
    assert [x.model_dump_json() for x in a] == [x.model_dump_json() for x in b]


def test_time_order_and_rng_guards():
    with pytest.raises(ValueError, match="Generator"):
        RiskEngine(RiskConfig())
    eng = _engine()
    eng.assess(_approach(1.0), cylinder(), 1.0)
    with pytest.raises(ValueError, match="back in time"):
        eng.assess(_approach(0.5), cylinder(), 0.5)
    with pytest.raises(ValueError, match="precedes"):
        eng.assess(_approach(2.0), cylinder(), 1.5)


def test_mean_path_engine_needs_no_rng():
    eng = RiskEngine(RiskConfig(method="mean_path"))
    ha, al = eng.assess(_approach(0.0), cylinder(), 0.0)
    assert ha.p_event == (1.0, 1.0, 1.0) and al is not None


# ------------------------------------------------------------------ hysteresis
def _count_changes(levels):
    return sum(1 for a, b in zip(levels, levels[1:], strict=False) if a != b)


def _trace(cfg, p_seq):
    st = TierState()
    out = []
    for p in p_seq:
        step_tier(st, {t.level: p for t in cfg.tiers}, cfg)
        out.append(st.level)
    return out


def test_oscillation_near_raise_threshold_does_not_flap():
    cfg = RiskConfig()
    levels = _trace(cfg, [0.55, 0.45] * 20)
    # raised once (warning, k=1), then 0.45 stays above p_clear -> held
    assert levels[0] == "warning" and _count_changes(levels) == 0


def test_noisy_probability_trace_hysteresis_suppresses_chatter():
    rng = np.random.default_rng(42)
    p_seq = np.clip(0.5 + rng.normal(0, 0.15, size=300), 0, 1)
    cfg = RiskConfig()
    with_h = _count_changes(_trace(cfg, p_seq))
    no_h = RiskConfig(
        tiers=tuple(TierConfig(t.level, t.horizon_s, 0.5, 0.4999, 1) for t in cfg.tiers),
        m_clean=1,
        min_hold_scans=0,
    )
    without = _count_changes(_trace(no_h, p_seq))
    assert with_h * 5 <= without


def test_downgrade_waits_for_m_clean_and_hold():
    cfg = RiskConfig(m_clean=3, min_hold_scans=5)
    levels = _trace(cfg, [0.9] + [0.0] * 10)
    assert levels[:5] == ["warning"] * 5  # entry scan + 4 held scans
    assert levels[5] == "none"


def test_downgrade_lands_on_lower_tier_still_in_band():
    cfg = RiskConfig()
    st = TierState()
    step_tier(st, {"advisory": 0.9, "caution": 0.9, "warning": 0.9}, cfg)
    assert st.level == "warning"
    for _ in range(5):
        step_tier(st, {"advisory": 0.9, "caution": 0.6, "warning": 0.1}, cfg)
    assert st.level == "caution"


def test_k_raise_persistence_for_advisory():
    cfg = RiskConfig()  # advisory k=2
    st = TierState()
    p = {"advisory": 0.8, "caution": 0.0, "warning": 0.0}
    step_tier(st, p, cfg)
    assert st.level == "none"
    step_tier(st, p, cfg)
    assert st.level == "advisory"


def test_config_validation_and_hash():
    with pytest.raises(ValueError):
        TierConfig("warning", 10.0, p_raise=0.3, p_clear=0.5)
    with pytest.raises(ValueError):
        RiskConfig(tiers=tuple(reversed(RiskConfig().tiers)))
    assert RiskConfig().config_hash() == RiskConfig().config_hash()
    assert RiskConfig().config_hash() != RiskConfig(m_clean=4).config_hash()
