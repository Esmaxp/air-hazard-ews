"""Unit tests for OSPA, SIAP, lead-time and CFAR Pfa metrics (ROADMAP 10.1, A5 exam)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from airews.eval.metrics import (
    bootstrap_ci,
    cfar_empirical_pfa,
    clopper_pearson_interval,
    lead_time_s,
    ospa,
    siap_metrics,
)

# ---------------------------------------------------------------------------
# OSPA
# ---------------------------------------------------------------------------


def test_ospa_identical_sets_is_zero():
    x = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert ospa(x, x, c=5.0) == pytest.approx(0.0)


def test_ospa_both_empty_is_zero():
    assert ospa(np.zeros((0, 2)), np.zeros((0, 2)), c=5.0) == pytest.approx(0.0)


def test_ospa_one_empty_equals_cutoff():
    assert ospa(np.zeros((0, 2)), np.array([[1.0, 1.0]]), c=5.0) == pytest.approx(5.0)


def test_ospa_single_pair_below_cutoff_is_euclidean_distance():
    x = np.array([[0.0, 0.0]])
    y = np.array([[3.0, 4.0]])
    assert ospa(x, y, c=100.0, p=2.0) == pytest.approx(5.0)


def test_ospa_hand_computed_one_extra_false_target():
    # one truth matched perfectly at distance 0; one spurious target at
    # distance 5, capped by cutoff c=1: cost = 0 + c**2 * (2 - 1), /n=2.
    x = np.array([[0.0, 0.0]])
    y = np.array([[0.0, 0.0], [5.0, 0.0]])
    c = 1.0
    expected = math.sqrt((0.0 + c**2 * 1) / 2)
    assert ospa(x, y, c=c, p=2.0) == pytest.approx(expected)


def test_ospa_rejects_bad_c_and_p():
    x = np.array([[0.0, 0.0]])
    with pytest.raises(ValueError):
        ospa(x, x, c=0.0)
    with pytest.raises(ValueError):
        ospa(x, x, c=1.0, p=0.5)


# ---------------------------------------------------------------------------
# SIAP
# ---------------------------------------------------------------------------


def test_siap_perfect_tracking_is_ideal():
    truth_presence = {"T1": [0, 1, 2]}
    assignments = {0: {"A": "T1"}, 1: {"A": "T1"}, 2: {"A": "T1"}}
    result = siap_metrics(truth_presence, assignments)
    assert result.completeness == pytest.approx(1.0)
    assert result.ambiguity == pytest.approx(1.0)
    assert result.spuriousness == pytest.approx(0.0)


def test_siap_hand_computed_mixed_case():
    # T1 tracked by S1 at t=0,1; T2 tracked by S2 at t=0, then S1 switches to
    # T2 at t=2 (a track-id switch); nothing tracked at t=3.
    truth_presence = {"T1": [0, 1, 2, 3], "T2": [0, 1, 2, 3]}
    assignments = {
        0: {"S1": "T1", "S2": "T2"},
        1: {"S1": "T1"},
        2: {"S1": "T2"},
        3: {},
    }
    result = siap_metrics(truth_presence, assignments)
    # covered truth-steps: (T1,0) (T2,0) (T1,1) (T2,2) = 4 of 8 truth-steps
    assert result.completeness == pytest.approx(4 / 8)
    # T1 ever matched by {S1} (1 track); T2 ever matched by {S2, S1} (2 tracks)
    assert result.ambiguity == pytest.approx((1 + 2) / 2)
    assert result.spuriousness == pytest.approx(0.0)
    assert result.n_truth_steps == 8
    assert result.n_track_steps == 4


def test_siap_spurious_track_counts_against_spuriousness():
    truth_presence = {"T1": [0]}
    assignments = {0: {"S1": "T1", "S2": None}}
    result = siap_metrics(truth_presence, assignments)
    assert result.completeness == pytest.approx(1.0)
    assert result.spuriousness == pytest.approx(0.5)


def test_siap_empty_inputs_do_not_divide_by_zero():
    result = siap_metrics({}, {})
    assert result.completeness == pytest.approx(0.0)
    assert result.ambiguity == pytest.approx(0.0)
    assert result.spuriousness == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Lead time
# ---------------------------------------------------------------------------


def test_lead_time_simple_case():
    times = [0.0, 10.0, 20.0, 30.0]
    active = [False, False, True, True]
    assert lead_time_s(40.0, times, active) == pytest.approx(40.0 - 20.0)


def test_lead_time_ignores_earlier_flip_flop():
    times = [0.0, 10.0, 20.0, 30.0, 40.0]
    active = [False, True, False, True, True]
    # the run [10] clears at 20, so only the run starting at 30 counts
    assert lead_time_s(40.0, times, active) == pytest.approx(10.0)


def test_lead_time_none_when_missed():
    times = [0.0, 10.0, 20.0]
    active = [True, True, False]
    assert lead_time_s(20.0, times, active) is None


def test_lead_time_none_when_no_samples_before_event():
    assert lead_time_s(-1.0, [0.0, 1.0], [True, True]) is None


def test_lead_time_rejects_non_increasing_times():
    with pytest.raises(ValueError):
        lead_time_s(10.0, [0.0, 0.0], [True, True])


def test_lead_time_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        lead_time_s(10.0, [0.0, 1.0], [True])


# ---------------------------------------------------------------------------
# CFAR Pfa
# ---------------------------------------------------------------------------


def test_clopper_pearson_k_zero_matches_closed_form():
    # Beta(n, 1)'s CDF is x**n, so for k=0 the upper limit solves
    # (1 - x)**n = alpha / 2 in closed form.
    n, confidence = 10, 0.95
    alpha = 1 - confidence
    lower, upper = clopper_pearson_interval(0, n, confidence)
    assert lower == pytest.approx(0.0)
    expected_upper = 1 - (alpha / 2) ** (1 / n)
    assert upper == pytest.approx(expected_upper, rel=1e-9)


def test_clopper_pearson_k_equals_n_matches_closed_form():
    n, confidence = 10, 0.95
    alpha = 1 - confidence
    lower, upper = clopper_pearson_interval(n, n, confidence)
    assert upper == pytest.approx(1.0)
    expected_lower = (alpha / 2) ** (1 / n)
    assert lower == pytest.approx(expected_lower, rel=1e-9)


def test_clopper_pearson_rejects_bad_k_n_confidence():
    with pytest.raises(ValueError):
        clopper_pearson_interval(-1, 10)
    with pytest.raises(ValueError):
        clopper_pearson_interval(1, 0)
    with pytest.raises(ValueError):
        clopper_pearson_interval(1, 10, confidence=1.0)


def test_cfar_pfa_within_ci_for_nominal_rate():
    result = cfar_empirical_pfa(n_false_alarms=9, n_trials=1000, nominal_pfa=1e-2)
    assert result.empirical_pfa == pytest.approx(0.009)
    assert result.within_ci


def test_cfar_pfa_outside_ci_when_far_off():
    result = cfar_empirical_pfa(n_false_alarms=200, n_trials=1000, nominal_pfa=1e-2)
    assert not result.within_ci


def test_cfar_pfa_rejects_bad_nominal():
    with pytest.raises(ValueError):
        cfar_empirical_pfa(n_false_alarms=1, n_trials=10, nominal_pfa=1.5)


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------


def test_bootstrap_ci_constant_values_collapses_to_point():
    rng = np.random.default_rng(0)
    point, lo, hi = bootstrap_ci([5.0] * 20, rng, n_resamples=200)
    assert point == pytest.approx(5.0)
    assert lo == pytest.approx(5.0)
    assert hi == pytest.approx(5.0)


def test_bootstrap_ci_is_reproducible_given_same_generator_seed():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    r1 = bootstrap_ci(values, np.random.default_rng(42), n_resamples=500)
    r2 = bootstrap_ci(values, np.random.default_rng(42), n_resamples=500)
    assert r1 == r2


def test_bootstrap_ci_rejects_empty_values():
    with pytest.raises(ValueError):
        bootstrap_ci([], np.random.default_rng(0))
