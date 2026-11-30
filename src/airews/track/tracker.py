"""``MultiTargetTracker``: ``Plot`` (per scan) -> ``Track`` (per scan).

Single-hypothesis global-nearest-neighbour (GNN) data association + a
constant-velocity EKF per track, with tentative/confirmed/coasting/dropped
lifecycle management. This is the GNN+EKF *baseline*
(docs/knowledge/tracker.md "Methods" table / CLAUDE.md rule 9): IMM, JPDA and
GM-PHD are later upgrades, each kept only if it beats this baseline on E2
(see the handoff note for status).

Usage::

    rng = np.random.default_rng(0)
    tracker = MultiTargetTracker(rng=rng)
    for t_s, plots in scans:  # plots: tuple[contracts.radar.Plot, ...]
        tracks = tracker.update(plots, t_s)  # tuple[contracts.radar.Track, ...]

``update`` is the only public entry point; it mutates the tracker's
internal state and is meant to be called exactly once per scan, in
non-decreasing ``t_s`` order (CLAUDE.md rule 5: the caller passes an
explicit ``numpy.random.Generator``; this tracker does not use global
seeds and -- by itself -- is otherwise deterministic given a config, since
the baseline association/filter/lifecycle logic has no randomness; ``rng``
is accepted and stored for forward compatibility, e.g. a randomized
tie-break or a learned-gating experiment).

Assumptions ([A]): see `kalman`, `association` and `management` module
docstrings for the motion/measurement/gating/lifecycle assumptions. This
module's own assumption:

- [A] A new track is initialised from a single unmatched plot by running
  one EKF update (`kalman.ekf_update`) starting from a flat prior: mean =
  [the plot's own direct polar->ENU position (`kalman.polar_to_enu`), zero
  velocity], large position/velocity variance (see `InitConfig`). The
  mean is seeded at the plot's position (not at the coordinate origin)
  because the measurement Jacobian is singular at the origin, which would
  make the very first update a no-op; see the comment in
  `_init_track_from_plot`. One plot carries no velocity information, so
  the velocity sub-state is left at the flat prior (mean 0, variance
  ``init_speed_sigma_mps**2``); later associated plots then let the EKF
  resolve velocity, same as any other update.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from airews.track.association import GatingConfig, associate, plot_measurement_spec
from airews.track.kalman import (
    CVMotionConfig,
    MeasurementNoiseConfig,
    ekf_update,
    measurement_noise_cov,
    measurement_vector,
    polar_to_enu,
    predict_cv,
)
from airews.track.management import (
    InternalTrack,
    TrackManagementConfig,
    register_hit,
    register_miss,
)
from contracts._base import STATE_DIM
from contracts.radar import Plot, Track


@dataclass(frozen=True)
class InitConfig:
    """[A] Flat prior used to seed a brand-new track from a single plot."""

    init_speed_sigma_mps: float = 50.0
    init_position_sigma_m: float = 1000.0  # loose; the plot's own EKF update dominates


@dataclass(frozen=True)
class TrackerConfig:
    motion: CVMotionConfig = field(default_factory=CVMotionConfig)
    measurement_noise: MeasurementNoiseConfig = field(default_factory=MeasurementNoiseConfig)
    gating: GatingConfig = field(default_factory=GatingConfig)
    management: TrackManagementConfig = field(default_factory=TrackManagementConfig)
    init: InitConfig = field(default_factory=InitConfig)


def _init_track_from_plot(
    track_id: int, plot: Plot, t_s: float, cfg: TrackerConfig
) -> InternalTrack:
    spec = plot_measurement_spec(plot)
    # [A] Linearize the flat-prior EKF update at the plot's own position (not
    # at the coordinate origin): h()'s Jacobian is singular at (0,0,0)
    # (range/azimuth are undefined there), which would silently make this
    # "update" a no-op. Seeding the mean at the plot's direct polar->ENU
    # conversion keeps the linearization point well away from that
    # singularity; the EKF update below still correctly shrinks the
    # covariance from the flat prior towards one consistent with R.
    flat_mean = np.zeros(STATE_DIM)
    flat_mean[:3] = polar_to_enu(plot.range_m, plot.azimuth_rad, plot.elevation_rad)
    pos_var = cfg.init.init_position_sigma_m**2
    vel_var = cfg.init.init_speed_sigma_mps**2
    flat_cov = np.diag([pos_var, pos_var, pos_var, vel_var, vel_var, vel_var])
    z = measurement_vector(
        plot.range_m, plot.azimuth_rad, plot.elevation_rad, plot.range_rate_mps, spec
    )
    r_cov = measurement_noise_cov(cfg.measurement_noise, spec)
    mean, cov, _, _ = ekf_update(flat_mean, flat_cov, z, r_cov, spec)
    return InternalTrack(
        track_id=track_id,
        mean=mean,
        cov=cov,
        t_s=t_s,
        status="tentative",
        hits=1,
        misses=0,
        consecutive_misses=0,
        age_scans=1,
        source_plot_ids=(plot.plot_id,),
    )


class MultiTargetTracker:
    """Plot -> Track, single-hypothesis GNN + CV-EKF, called once per scan."""

    def __init__(self, rng: np.random.Generator, config: TrackerConfig | None = None) -> None:
        self._rng = rng  # [A] reserved for future randomized tie-break/experiments; unused today
        self._cfg = config or TrackerConfig()
        self._tracks: dict[int, InternalTrack] = {}
        self._next_track_id = 0
        self._last_t_s: float | None = None

    def update(self, plots: tuple[Plot, ...], t_s: float) -> tuple[Track, ...]:
        """Process one scan's plots and return every currently-live track.

        ``plots`` is one scan's worth of ``contracts.radar.Plot`` (any
        ``scan_id``/``source``); ``t_s`` is that scan's time in seconds and
        must be non-decreasing across calls. Returns every live track
        (tentative, confirmed or coasting) as a frozen
        ``contracts.radar.Track``, in ascending ``track_id`` order.
        Dropped tracks simply stop being returned from that call on.
        """
        dt_s = 0.0 if self._last_t_s is None else t_s - self._last_t_s
        if dt_s < 0:
            raise ValueError(
                f"t_s must be non-decreasing across update() calls, got dt_s={dt_s}"
            )
        self._last_t_s = t_s

        for track in self._tracks.values():
            track.mean, track.cov = predict_cv(track.mean, track.cov, dt_s, self._cfg.motion)
            track.t_s = t_s

        track_ids = list(self._tracks.keys())
        assignment, unmatched_track_idx, unmatched_plot_idx = associate(
            track_ids,
            [self._tracks[tid].mean for tid in track_ids],
            [self._tracks[tid].cov for tid in track_ids],
            plots,
            self._cfg.measurement_noise,
            self._cfg.gating,
        )

        for i, j in assignment.items():
            tid = track_ids[i]
            track = self._tracks[tid]
            plot = plots[j]
            spec = plot_measurement_spec(plot)
            z = measurement_vector(
                plot.range_m, plot.azimuth_rad, plot.elevation_rad, plot.range_rate_mps, spec
            )
            r_cov = measurement_noise_cov(self._cfg.measurement_noise, spec)
            track.mean, track.cov, _, _ = ekf_update(track.mean, track.cov, z, r_cov, spec)
            register_hit(track, plot.plot_id, self._cfg.management)

        to_drop: list[int] = []
        for i in unmatched_track_idx:
            tid = track_ids[i]
            track = self._tracks[tid]
            if register_miss(track, self._cfg.management):
                to_drop.append(tid)
        for tid in to_drop:
            del self._tracks[tid]

        for j in unmatched_plot_idx:
            plot = plots[j]
            new_track = _init_track_from_plot(self._next_track_id, plot, t_s, self._cfg)
            self._tracks[new_track.track_id] = new_track
            self._next_track_id += 1

        return tuple(
            self._to_contract(track)
            for track in sorted(self._tracks.values(), key=lambda t: t.track_id)
        )

    @staticmethod
    def _to_contract(track: InternalTrack) -> Track:
        return Track(
            track_id=track.track_id,
            t_s=track.t_s,
            state_mean=track.mean,
            state_cov=track.cov,
            status=track.status,  # type: ignore[arg-type]
            hits=track.hits,
            misses=track.misses,
            age_scans=track.age_scans,
            class_posterior=None,
            source_plot_ids=track.source_plot_ids,
        )
