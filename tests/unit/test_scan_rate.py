"""The scan-rate rescaler: the 2 Hz path must be untouched, and no window may shrink.

Why this is load-bearing. `k_raise`, `RiskConfig.m_clean`, `min_hold_scans` and the tracker's
hit/miss counts are all in SCANS. They were measured at 2 Hz by `experiments/E1-radar-centre`
(its `final.json` records `config.scan_hz = 2.0`). Keeping the counts while raising the rate
would silently shorten every window, so `airews.eval.scan_rate` converts them to the same
wall-clock duration instead - a decision pre-registered in `experiments/E1-radar-5hz/` before
that run produced any number.
"""

from __future__ import annotations

import pytest

from airews.eval.scan_rate import (
    BASELINE_COUNTS,
    BASELINE_SCAN_HZ,
    rescale_scans,
    rescaled_counts,
    seconds_at_baseline,
    tracker_config,
)
from airews.risk.config import RiskConfig
from airews.track.management import TrackManagementConfig
from airews.track.tracker import TrackerConfig


def test_the_baseline_rate_is_the_identity():
    """E1 and E1-radar-centre ran at 2 Hz and must stay reproducible bit for bit."""
    for count in range(1, 30):
        assert rescale_scans(count, BASELINE_SCAN_HZ) == count


def test_the_baseline_tracker_config_is_untouched():
    assert tracker_config(BASELINE_SCAN_HZ) == TrackerConfig()


def test_no_window_is_ever_shorter_than_the_baseline():
    """`ceil`, not `round`: a shorter window would mean more false alerts than were measured,
    which is the direction that would flatter the demo."""
    for hz in (1.0, 2.5, 3.0, 5.0, 7.5, 10.0, 11.0):
        for count in range(1, 12):
            got = rescale_scans(count, hz)
            assert got / hz >= seconds_at_baseline(count) - 1e-12, (count, hz, got)


def test_the_documented_five_hertz_counts():
    """The numbers written into experiments/E1-radar-5hz/PREREGISTRATION.md."""
    assert [rescale_scans(c, 5.0) for c in (1, 2, 3, 5)] == [3, 5, 8, 13]
    got = rescaled_counts(5.0)
    assert got["k_raise_advisory"] == 5
    assert got["k_raise_caution"] == 5
    assert got["k_raise_warning"] == 3
    assert got["m_clean"] == got["min_hold_scans"] == 8
    assert got["n_hits_to_confirm"] == 8
    mgmt = tracker_config(5.0).management
    assert mgmt.n_hits_to_confirm == 8
    assert mgmt.n_consecutive_miss_tentative_drop == 3
    assert mgmt.n_consecutive_miss_to_coast == 5
    assert mgmt.n_consecutive_miss_to_drop == 13


def test_a_lower_rate_also_keeps_the_seconds():
    """1 Hz halves the counts; nothing may fall below one scan."""
    assert rescale_scans(2, 1.0) == 1  # 1.0 s -> 1 scan at 1 Hz
    assert rescale_scans(1, 1.0) == 1  # 0.5 s cannot be expressed; one scan is the floor
    assert rescale_scans(5, 1.0) == 3  # 2.5 s -> ceil -> 3 scans


def test_the_baseline_counts_table_matches_the_code_it_describes():
    """The table is documentation; if a default moves, this test makes it a failure and not a
    silently stale comment."""
    risk, mgmt = RiskConfig(), TrackManagementConfig()
    assert BASELINE_COUNTS["m_clean"] == risk.m_clean
    assert BASELINE_COUNTS["min_hold_scans"] == risk.min_hold_scans
    assert BASELINE_COUNTS["n_hits_to_confirm"] == mgmt.n_hits_to_confirm
    assert (
        BASELINE_COUNTS["n_consecutive_miss_tentative_drop"]
        == mgmt.n_consecutive_miss_tentative_drop
    )
    assert BASELINE_COUNTS["n_consecutive_miss_to_coast"] == mgmt.n_consecutive_miss_to_coast
    assert BASELINE_COUNTS["n_consecutive_miss_to_drop"] == mgmt.n_consecutive_miss_to_drop
    # k_raise lives as a literal in eval.e1._risk_config, where the tiers are built
    k = (
        BASELINE_COUNTS["k_raise_advisory"],
        BASELINE_COUNTS["k_raise_caution"],
        BASELINE_COUNTS["k_raise_warning"],
    )
    assert k == (2, 2, 1)


def test_nonsense_inputs_are_refused():
    for hz in (0.0, -1.0):
        with pytest.raises(ValueError, match="scan_hz must be > 0"):
            rescale_scans(3, hz)
    for count in (0, -2):
        with pytest.raises(ValueError, match="count_at_baseline must be >= 1"):
            rescale_scans(count, 5.0)


def test_e1_builds_its_risk_config_through_the_rescaler():
    """The pipeline must not keep a second copy of these counts."""
    from airews.eval.e1 import E1Config, _risk_config

    two = _risk_config(0.03, E1Config(scan_hz=2.0))
    assert [t.k_raise for t in two.tiers] == [2, 2, 1]
    assert two.m_clean == 3 and two.min_hold_scans == 3

    five = _risk_config(0.03, E1Config(scan_hz=5.0))
    assert [t.k_raise for t in five.tiers] == [5, 5, 3]
    assert five.m_clean == 8 and five.min_hold_scans == 8
    # ...and the thresholds themselves are untouched by the rate
    assert [t.p_raise for t in five.tiers] == [0.03] * 3
    assert [t.horizon_s for t in five.tiers] == [60.0, 30.0, 10.0]
