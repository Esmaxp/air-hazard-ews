"""Tests for airews.risk.hazard: geometry, p_event estimation, TTE (T-3-02)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _risk_test_helpers import HORIZONS, cv_forecast, cylinder

from airews.risk.hazard import estimate_h1, volume_contains
from contracts import ForecastResult
from contracts.scenario import ProtectedVolume


def test_cylinder_membership():
    vol = cylinder(radius=10.0, center=(5.0, 5.0), z=(0.0, 20.0))
    pts = np.array([[5, 5, 10], [15, 5, 10], [15.1, 5, 10], [5, 5, 20.5], [5, 5, -1]], float)
    assert volume_contains(vol, pts).tolist() == [True, True, False, False, False]


def test_concave_polygon_prism_membership():
    # L-shape: the notch (15, 15) is outside, the arms are inside.
    poly = ((0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20))
    vol = ProtectedVolume(
        volume_id="L", kind="polygon_prism", z_min_m=0, z_max_m=50, polygon_en_m=poly
    )
    pts = np.array(
        [[5, 5, 1], [15, 5, 1], [5, 15, 1], [15, 15, 1], [-1, 5, 1], [20, 5, 1], [5, 5, 60]],
        float,
    )
    assert volume_contains(vol, pts).tolist() == [True, True, True, False, False, True, False]


def test_mean_path_time_to_entry_matches_cv_geometry():
    # 250 m from a 100 m-radius cylinder edge... start at x=-250, edge at x=-100, 20 m/s.
    fc = cv_forecast((-250.0, 0.0, 50.0), (20.0, 0.0, 0.0))
    est = estimate_h1(fc, cylinder(), 0.0, method="mean_path", time_step_s=0.5)
    assert est.n == 1
    assert est.entry_times_s[0] == pytest.approx(7.5)
    assert est.p_event(HORIZONS) == (1.0, 1.0, 1.0)
    fc2 = cv_forecast((-500.0, 0.0, 50.0), (20.0, 0.0, 0.0))  # entry at 20 s
    est2 = estimate_h1(fc2, cylinder(), 0.0, method="mean_path")
    assert est2.entry_times_s[0] == pytest.approx(20.0)
    assert est2.p_event(HORIZONS) == (0.0, 1.0, 1.0)


def test_entry_before_first_horizon_uses_cv_back_extrapolation():
    # Entry at 2.5 s, well before the first horizon (10 s), and exit before 10 s
    # through a small cylinder: must still be detected.
    fc = cv_forecast((-60.0, 0.0, 50.0), (20.0, 0.0, 0.0))
    est = estimate_h1(fc, cylinder(radius=10.0), 0.0, method="mean_path", time_step_s=0.1)
    assert est.entry_times_s[0] == pytest.approx(2.5, abs=0.11)


def test_already_inside_gives_tte_zero_and_p_one():
    fc = cv_forecast((0.0, 0.0, 50.0), (20.0, 0.0, 0.0), pos_sigma=1.0, vel_sigma=0.1)
    est = estimate_h1(fc, cylinder(), 0.0, n_samples=200, rng=np.random.default_rng(0))
    assert est.p_event(HORIZONS) == (1.0, 1.0, 1.0)
    levels, values = est.tte_quantiles((0.1, 0.5, 0.9))
    assert levels == (0.1, 0.5, 0.9) and values == (0.0, 0.0, 0.0)


def test_receding_track_gives_zero_and_no_tte():
    fc = cv_forecast((500.0, 0.0, 50.0), (20.0, 0.0, 0.0))
    est = estimate_h1(fc, cylinder(), 0.0, n_samples=300, rng=np.random.default_rng(1))
    assert est.p_event(HORIZONS) == (0.0, 0.0, 0.0)
    assert est.tte_quantiles((0.5,)) == ((), ())


def test_monte_carlo_converges_to_analytic_gaussian_case():
    # Stationary target, no velocity uncertainty: trajectories are constant, so
    # P(enter within T) = P(position in V) = Rayleigh CDF x vertical normal mass.
    sigma, r, zlo, zhi, z0, sz = 40.0, 50.0, 30.0, 90.0, 50.0, 20.0
    x0 = np.array([0, 0, z0, 0, 0, 0], float)
    cov = np.diag([sigma**2, sigma**2, sz**2, 0.0, 0.0, 0.0])
    fc = ForecastResult(
        track_id=3,
        t0_s=0.0,
        horizons_s=HORIZONS,
        kind="gaussian_mixture",
        mixture_weights=np.ones((3, 1)),
        mixture_means=np.tile(x0, (3, 1, 1)),
        mixture_covs=np.tile(cov, (3, 1, 1, 1)),
        model_id="analytic",
    )
    n = 20000
    est = estimate_h1(fc, cylinder(radius=r, z=(zlo, zhi)), 0.0, n_samples=n,
                      rng=np.random.default_rng(7))

    def phi(v):
        return 0.5 * (1 + math.erf(v / math.sqrt(2)))

    p_horizontal = 1 - math.exp(-(r**2) / (2 * sigma**2))
    p_true = p_horizontal * (phi((zhi - z0) / sz) - phi((zlo - z0) / sz))
    tol = 4 * math.sqrt(p_true * (1 - p_true) / n)
    for p in est.p_event(HORIZONS):
        assert p == pytest.approx(p_true, abs=tol)


def test_p_event_monotone_for_random_mixtures():
    rng = np.random.default_rng(11)
    vol = cylinder(radius=150.0)
    for _ in range(20):
        k = 2
        means = rng.normal(0, 400, size=(3, k, 6))
        means[..., 2] = rng.uniform(20, 100, size=(3, k))
        a = rng.normal(0, 30, size=(3, k, 6, 6))
        covs = a @ np.swapaxes(a, -1, -2)
        w = rng.dirichlet(np.ones(k), size=3)
        fc = ForecastResult(track_id=0, t0_s=0.0, horizons_s=HORIZONS, kind="gaussian_mixture",
                            mixture_weights=w, mixture_means=means, mixture_covs=covs,
                            model_id="rand")
        p = estimate_h1(fc, vol, 0.0, n_samples=128, rng=rng).p_event(HORIZONS)
        assert all(b >= a for a, b in zip(p, p[1:], strict=False))


def test_samples_kind_and_stale_forecast_shift():
    # Two identical CV trajectories given as samples (H, S, 6), entry at 7.5 s.
    x0 = np.array([-250.0, 0, 50, 20, 0, 0])
    samples = np.stack([[x0 + np.r_[x0[3:] * h, np.zeros(3)]] * 2 for h in HORIZONS])
    fc = ForecastResult(track_id=2, t0_s=100.0, horizons_s=HORIZONS, kind="samples",
                        samples=samples, model_id="s")
    est = estimate_h1(fc, cylinder(), 100.0)
    assert est.entry_times_s.tolist() == [7.5, 7.5]
    est_late = estimate_h1(fc, cylinder(), 102.0)  # assessed 2 s after forecast origin
    assert est_late.entry_times_s.tolist() == [pytest.approx(5.5)] * 2
    assert est_late.coverage_s == pytest.approx(58.0)
    assert est_late.truncated(60.0) and not est_late.truncated(30.0)


def test_monte_carlo_requires_generator():
    fc = cv_forecast((0, 0, 50), (1, 0, 0))
    with pytest.raises(ValueError, match="Generator"):
        estimate_h1(fc, cylinder(), 0.0, rng=None)


def test_estimate_is_deterministic_given_seed():
    fc = cv_forecast((-900.0, 30.0, 50.0), (20.0, 0.0, 0.0), pos_sigma=30, vel_sigma=3)
    a = estimate_h1(fc, cylinder(), 0.0, rng=np.random.default_rng(5))
    b = estimate_h1(fc, cylinder(), 0.0, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a.entry_times_s, b.entry_times_s)
