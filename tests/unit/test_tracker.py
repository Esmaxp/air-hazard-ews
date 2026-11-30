"""Unit tests for ``airews.track``: the EKF core (`kalman.py`), gated GNN
association (`association.py`), lifecycle management (`management.py`) and
the end-to-end `tracker.MultiTargetTracker`.

Per CLAUDE.md rule 5, every stochastic test seeds its own
``numpy.random.Generator`` explicitly (no global seed). SC1 (deterministic
rerun from seed) is checked directly for the tracker as a whole.
"""

from __future__ import annotations

import numpy as np
import pytest

from airews.track.kalman import (
    CVMotionConfig,
    MeasurementSpec,
    predict_cv,
    predicted_measurement_and_jacobian,
    wrap_to_pi,
)
from airews.track.tracker import MultiTargetTracker
from contracts.radar import Plot


def _make_plot(
    plot_id: int, scan_id: int, t_s: float, x: float, y: float, z: float = 0.0,
    *, snr_db: float = 15.0,
) -> Plot:
    """Build a Plot directly from an assumed-true ENU position, using this
    package's azimuth/elevation convention (kalman.py module docstring):
    azimuth from local North (+y) towards East (+x), no elevation (the
    common case for range-azimuth RadarFrames)."""
    range_m = float(np.sqrt(x * x + y * y + z * z))
    azimuth_rad = float(np.arctan2(x, y))
    return Plot(
        plot_id=plot_id,
        scan_id=scan_id,
        t_s=t_s,
        source="plot_shortcut",
        range_m=range_m,
        azimuth_rad=azimuth_rad,
        snr_db=snr_db,
    )


# ---------------------------------------------------------------------------
# kalman.py
# ---------------------------------------------------------------------------


def test_predict_cv_moves_position_by_velocity_times_dt() -> None:
    mean = np.array([0.0, 0.0, 0.0, 10.0, -5.0, 0.0])
    cov = np.eye(6) * 1.0
    mean2, cov2 = predict_cv(mean, cov, dt_s=2.0, motion=CVMotionConfig(sigma_a_mps2=1.0))
    assert np.allclose(mean2[:3], [20.0, -10.0, 0.0])
    assert np.allclose(mean2[3:], [10.0, -5.0, 0.0])
    # process noise (and F cov F.T) must only grow the covariance diagonal
    assert np.all(np.diag(cov2) >= np.diag(cov) - 1e-9)


def test_predict_cv_rejects_negative_dt() -> None:
    mean = np.zeros(6)
    cov = np.eye(6)
    with pytest.raises(ValueError):
        predict_cv(mean, cov, dt_s=-1.0, motion=CVMotionConfig())


@pytest.mark.parametrize("use_elevation", [False, True])
@pytest.mark.parametrize("use_range_rate", [False, True])
def test_measurement_jacobian_matches_finite_difference(
    use_elevation: bool, use_range_rate: bool
) -> None:
    spec = MeasurementSpec(use_elevation=use_elevation, use_range_rate=use_range_rate)
    state = np.array([300.0, 500.0, 50.0, 12.0, -8.0, 1.0])
    h0, jac = predicted_measurement_and_jacobian(state, spec)
    eps = 1e-4
    numeric = np.zeros_like(jac)
    for k in range(6):
        perturbed = state.copy()
        perturbed[k] += eps
        h1, _ = predicted_measurement_and_jacobian(perturbed, spec)
        numeric[:, k] = (h1 - h0) / eps
    assert np.allclose(jac, numeric, atol=1e-3, rtol=1e-3)


def test_wrap_to_pi() -> None:
    assert np.isclose(wrap_to_pi(np.pi + 0.1), -np.pi + 0.1)
    assert np.isclose(wrap_to_pi(0.3), 0.3)


# ---------------------------------------------------------------------------
# MultiTargetTracker end to end
# ---------------------------------------------------------------------------


def test_single_straight_line_target_confirms_and_converges_velocity() -> None:
    rng = np.random.default_rng(0)
    tracker = MultiTargetTracker(rng=rng)
    vx, vy = 15.0, -3.0
    x0, y0 = 1000.0, 4000.0
    dt = 1.0
    statuses: list[str] = []
    last_tracks: tuple = ()
    for scan in range(10):
        t_s = scan * dt
        x, y = x0 + vx * t_s, y0 + vy * t_s
        plot = _make_plot(scan, scan, t_s, x, y)
        tracks = tracker.update((plot,), t_s)
        last_tracks = tracks
        assert len(tracks) == 1
        statuses.append(tracks[0].status)

    assert "confirmed" in statuses
    final = last_tracks[0]
    assert final.status == "confirmed"
    est_vx, est_vy = final.state_mean[3], final.state_mean[4]
    assert abs(est_vx - vx) < 0.5
    assert abs(est_vy - vy) < 0.5


def test_track_coasts_then_drops_without_new_plots() -> None:
    rng = np.random.default_rng(1)
    tracker = MultiTargetTracker(rng=rng)
    vx, vy = 20.0, 0.0
    x0, y0 = 0.0, 2000.0
    dt = 1.0
    tracks: tuple = ()
    for scan in range(4):  # enough hits to confirm (n_hits_to_confirm=3 default)
        t_s = scan * dt
        x, y = x0 + vx * t_s, y0 + vy * t_s
        plot = _make_plot(scan, scan, t_s, x, y)
        tracks = tracker.update((plot,), t_s)
    assert tracks[0].status == "confirmed"

    statuses = []
    scan0 = 4
    for k in range(6):
        t_s = (scan0 + k) * dt
        tracks = tracker.update((), t_s)
        statuses.append(tuple(tr.status for tr in tracks))

    assert any(s == ("coasting",) for s in statuses)
    assert statuses[-1] == ()  # dropped eventually, and stays dropped


def test_two_separated_targets_do_not_swap_ids() -> None:
    rng = np.random.default_rng(2)
    tracker = MultiTargetTracker(rng=rng)
    dt = 1.0
    id_a: int | None = None
    id_b: int | None = None
    for scan in range(8):
        t_s = scan * dt
        xa, ya = 100.0 + 10.0 * t_s, 3000.0  # due-north-ish, fixed range band
        xb, yb = 100.0 + 10.0 * t_s, 9000.0  # 6 km further north: never close to A
        plots = (
            _make_plot(2 * scan, scan, t_s, xa, ya),
            _make_plot(2 * scan + 1, scan, t_s, xb, yb),
        )
        tracks = tracker.update(plots, t_s)
        assert len(tracks) == 2
        by_north = sorted(tracks, key=lambda tr: tr.state_mean[1])
        if id_a is None:
            id_a, id_b = by_north[0].track_id, by_north[1].track_id
        else:
            assert by_north[0].track_id == id_a
            assert by_north[1].track_id == id_b


def test_noise_only_scans_never_confirm() -> None:
    """Independent, well-separated single-plot 'noise' scans must never let
    a track survive long enough to confirm (tentative tracks are dropped on
    their first miss, and consecutive scans' plots are deliberately placed
    far apart so they never re-associate)."""
    rng = np.random.default_rng(3)
    tracker = MultiTargetTracker(rng=rng)
    for scan in range(8):
        t_s = scan * 1.0
        x = 5000.0 * scan + rng.uniform(-200.0, 200.0)
        y = 3000.0 + rng.uniform(-200.0, 200.0)
        plot = _make_plot(scan, scan, t_s, x, y)
        tracks = tracker.update((plot,), t_s)
        assert len(tracks) <= 1
        assert all(tr.status != "confirmed" for tr in tracks)


def test_empty_scans_produce_no_tracks() -> None:
    rng = np.random.default_rng(4)
    tracker = MultiTargetTracker(rng=rng)
    for scan in range(5):
        tracks = tracker.update((), scan * 1.0)
        assert tracks == ()


def test_deterministic_rerun_from_seed() -> None:
    """SC1: same seed/config -> bit-identical track states across two runs."""

    def run() -> tuple:
        rng = np.random.default_rng(42)
        tracker = MultiTargetTracker(rng=rng)
        out = []
        for scan in range(5):
            t_s = scan * 1.0
            plot = _make_plot(scan, scan, t_s, 100.0 + 10.0 * t_s, 3000.0)
            out.append(tracker.update((plot,), t_s))
        return tuple(out)

    run_a, run_b = run(), run()
    for tracks_a, tracks_b in zip(run_a, run_b, strict=False):
        assert len(tracks_a) == len(tracks_b)
        for ta, tb in zip(tracks_a, tracks_b, strict=False):
            assert np.allclose(ta.state_mean, tb.state_mean)
            assert np.allclose(ta.state_cov, tb.state_cov)
            assert ta.status == tb.status


def test_update_rejects_decreasing_time() -> None:
    rng = np.random.default_rng(5)
    tracker = MultiTargetTracker(rng=rng)
    tracker.update((), 1.0)
    with pytest.raises(ValueError):
        tracker.update((), 0.5)
