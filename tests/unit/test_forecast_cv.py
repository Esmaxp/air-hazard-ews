"""Unit tests for the CV forecaster (T-3-01).

Exam items (docs/knowledge/forecaster.md):
- CV forecast equals the analytic projection on a straight track.
- Input assertion confirms `Track` objects (never truth).
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from airews.forecast.cv import CVProcessNoiseConfig, forecast_cv
from contracts.radar import Track
from contracts.risk import ForecastResult

DEFAULT_HORIZONS = (10.0, 30.0, 60.0)  # project default, CLAUDE.md "Architecture"


def make_track(state_mean: np.ndarray, state_cov: np.ndarray, t_s: float = 5.0) -> Track:
    return Track(
        track_id=7,
        t_s=t_s,
        state_mean=state_mean,
        state_cov=state_cov,
        status="confirmed",
        hits=5,
        misses=0,
        age_scans=5,
    )


def test_straight_line_mean_matches_analytic_extrapolation():
    """A constant-velocity track's forecasted mean equals x0 + v*T exactly."""
    x0 = np.array([100.0, -50.0, 30.0, 5.0, -2.0, 0.1])
    track = make_track(x0, np.eye(6) * 1.0)
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.5)

    result = forecast_cv(track, DEFAULT_HORIZONS, cfg)

    for i, horizon_s in enumerate(DEFAULT_HORIZONS):
        expected = x0.copy()
        expected[0:3] += x0[3:6] * horizon_s
        got = result.mixture_means[i, 0, :]
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)


def test_covariance_grows_monotonically_with_horizon():
    """Longer horizon -> more uncertainty (diagonal variances non-decreasing)."""
    x0 = np.array([0.0, 0.0, 50.0, 10.0, 0.0, 0.0])
    p0 = np.diag([1.0, 1.0, 1.0, 0.1, 0.1, 0.1])  # diagonal: no pos/vel cross terms
    track = make_track(x0, p0)
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.3)

    horizons = (10.0, 30.0, 60.0)
    result = forecast_cv(track, horizons, cfg)

    diag_variances = np.array(
        [np.diag(result.mixture_covs[i, 0]) for i in range(len(horizons))]
    )
    # every state dimension's variance must be non-decreasing across horizons
    for dim in range(6):
        series = diag_variances[:, dim]
        assert np.all(np.diff(series) >= -1e-9), f"dim {dim} variance not monotonic: {series}"
    # and strictly increasing for position dims (process noise + T*velocity-variance term)
    for dim in range(3):
        series = diag_variances[:, dim]
        assert np.all(np.diff(series) > 0), f"dim {dim} variance not strictly increasing"


def test_zero_process_noise_still_propagates_velocity_uncertainty():
    """With sigma_a=0, Q=0, but F P0 F^T still grows position variance via v*T coupling."""
    x0 = np.zeros(6)
    p0 = np.eye(6)
    track = make_track(x0, p0)
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.0)

    result = forecast_cv(track, (1.0, 2.0), cfg)

    # position variance at horizon T with P0=I: Pxx + T^2 * Pvv = 1 + T^2
    for i, t in enumerate((1.0, 2.0)):
        pos_var = result.mixture_covs[i, 0, 0, 0]
        np.testing.assert_allclose(pos_var, 1.0 + t**2, rtol=0, atol=1e-10)


def test_output_validates_against_forecast_result_contract():
    x0 = np.array([0.0, 0.0, 10.0, 1.0, 1.0, 0.0])
    track = make_track(x0, np.eye(6))
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.2)

    result = forecast_cv(track, DEFAULT_HORIZONS, cfg)

    assert isinstance(result, ForecastResult)
    assert result.kind == "gaussian_mixture"
    assert result.track_id == track.track_id
    assert result.t0_s == track.t_s
    assert result.horizons_s == DEFAULT_HORIZONS
    assert result.samples is None
    assert result.mixture_weights.shape == (3, 1)
    assert result.mixture_means.shape == (3, 1, 6)
    assert result.mixture_covs.shape == (3, 1, 6, 6)
    np.testing.assert_allclose(result.mixture_weights, np.ones((3, 1)))
    assert result.calibration_set_id is None
    assert result.coverage_levels == ()
    # re-validate explicitly: round-trip through the contract's own validator
    ForecastResult(**result.model_dump())


def test_default_project_horizons_work():
    x0 = np.array([0.0, 0.0, 0.0, 3.0, -1.0, 0.0])
    track = make_track(x0, np.eye(6) * 2.0)
    cfg = CVProcessNoiseConfig(sigma_a_mps2=1.0)

    result = forecast_cv(track, DEFAULT_HORIZONS, cfg)

    assert result.horizons_s == DEFAULT_HORIZONS
    assert result.mixture_means.shape[0] == len(DEFAULT_HORIZONS)


def test_rejects_non_track_input():
    """Forecasters consume tracker output only, never truth (CLAUDE.md rule 7)."""
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.5)

    with pytest.raises(TypeError):
        forecast_cv({"state_mean": np.zeros(6)}, DEFAULT_HORIZONS, cfg)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        forecast_cv(None, DEFAULT_HORIZONS, cfg)  # type: ignore[arg-type]


def test_model_id_defaults_to_cv_and_is_overridable():
    x0 = np.zeros(6)
    track = make_track(x0, np.eye(6))
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.1)

    assert forecast_cv(track, DEFAULT_HORIZONS, cfg).model_id == "cv"
    assert forecast_cv(track, DEFAULT_HORIZONS, cfg, model_id="cv_v2").model_id == "cv_v2"


def test_process_noise_config_rejects_negative_sigma():
    with pytest.raises(ValueError):
        CVProcessNoiseConfig(sigma_a_mps2=-1.0)


def test_horizons_must_be_increasing_positive_per_contract():
    """forecast_cv delegates horizon validation to the ForecastResult contract."""
    x0 = np.zeros(6)
    track = make_track(x0, np.eye(6))
    cfg = CVProcessNoiseConfig(sigma_a_mps2=0.1)

    with pytest.raises(ValidationError):
        forecast_cv(track, (30.0, 10.0), cfg)  # not strictly increasing
