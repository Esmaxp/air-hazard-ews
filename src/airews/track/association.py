"""Gated nearest-neighbour (GNN) association between predicted track states
and a scan's ``Plot``s.

Uses Mahalanobis distance on the EKF innovation for gating and
``scipy.optimize.linear_sum_assignment`` (Hungarian algorithm) for the
one-to-one assignment, per docs/knowledge/tracker.md ("Hungarian / GNN").

Assumptions ([A]):
- [A] "Global nearest neighbour" here means: build the full gated cost
  matrix (squared Mahalanobis distance, or a large sentinel outside the
  gate) over every (track, plot) pair in the scan, then solve the
  assignment with the Hungarian algorithm -- a one-shot global optimum,
  not a greedy nearest-first match. This avoids order-dependent mismatches
  when two tracks are both near the same plot (relevant to the "two
  well-separated targets never swap ids" acceptance test, even though in
  that specific test the targets are far enough apart that greedy and
  global assignment would agree anyway).
- [A] Gating threshold is dof-adaptive: a chi-square quantile at
  `GatingConfig.gate_probability` with dof = the number of measurement
  components actually present on that plot (2, 3 or 4; see
  `kalman.MeasurementSpec.dim`), not one fixed cutoff shared across plots
  with different optional fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2

from airews.track.kalman import (
    MeasurementNoiseConfig,
    MeasurementSpec,
    StateCov,
    StateVector,
    innovation_and_cov,
    measurement_noise_cov,
    measurement_vector,
)
from contracts.radar import Plot

_GATE_SENTINEL = 1.0e9  # cost for a pair outside its gate; effectively forbidden


@dataclass(frozen=True)
class GatingConfig:
    """[A] ``gate_probability`` is the chi-square confidence level for the
    gate: the probability mass of the innovation that should fall inside
    the gate under the assumed noise model if the association is correct
    (e.g. 0.997 ~ a 3-sigma gate per degree of freedom)."""

    gate_probability: float = 0.997


def plot_measurement_spec(plot: Plot) -> MeasurementSpec:
    """Which optional measurement components this plot provides."""
    return MeasurementSpec(
        use_elevation=plot.elevation_rad is not None,
        use_range_rate=plot.range_rate_mps is not None,
    )


@lru_cache(maxsize=16)
def gate_threshold(dof: int, gate_probability: float) -> float:
    return float(chi2.ppf(gate_probability, df=dof))


def mahalanobis_sq_for_pair(
    track_mean: StateVector,
    track_cov: StateCov,
    plot: Plot,
    noise: MeasurementNoiseConfig,
) -> tuple[float, int]:
    """Squared Mahalanobis distance of ``plot`` under the track's predicted
    measurement distribution, and the dof (measurement dimension) used."""
    spec = plot_measurement_spec(plot)
    z = measurement_vector(
        plot.range_m, plot.azimuth_rad, plot.elevation_rad, plot.range_rate_mps, spec
    )
    r_cov = measurement_noise_cov(noise, spec)
    innovation, s, _ = innovation_and_cov(track_mean, track_cov, z, r_cov, spec)
    d2 = float(innovation @ np.linalg.solve(s, innovation))
    return d2, spec.dim


def associate(
    track_ids: list[int],
    track_means: list[StateVector],
    track_covs: list[StateCov],
    plots: tuple[Plot, ...],
    noise: MeasurementNoiseConfig,
    gating: GatingConfig,
) -> tuple[dict[int, int], list[int], list[int]]:
    """Gated GNN association for one scan.

    ``track_ids``/``track_means``/``track_covs`` are parallel lists (one
    entry per currently-live track, in a fixed order chosen by the caller).

    Returns ``(assignment, unmatched_track_indices, unmatched_plot_indices)``
    where ``assignment`` maps a *track index* (position in the input lists)
    to a *plot index* (position in ``plots``); the caller resolves these
    back to track/plot ids.
    """
    n_tracks = len(track_ids)
    n_plots = len(plots)
    if n_tracks == 0 or n_plots == 0:
        return {}, list(range(n_tracks)), list(range(n_plots))

    cost = np.full((n_tracks, n_plots), _GATE_SENTINEL)
    for i in range(n_tracks):
        for j, plot in enumerate(plots):
            d2, dof = mahalanobis_sq_for_pair(track_means[i], track_covs[i], plot, noise)
            if d2 <= gate_threshold(dof, gating.gate_probability):
                cost[i, j] = d2

    row_ind, col_ind = linear_sum_assignment(cost)
    assignment: dict[int, int] = {}
    matched_tracks: set[int] = set()
    matched_plots: set[int] = set()
    for i, j in zip(row_ind, col_ind, strict=False):
        if cost[i, j] < _GATE_SENTINEL:
            assignment[i] = j
            matched_tracks.add(i)
            matched_plots.add(j)

    unmatched_tracks = [i for i in range(n_tracks) if i not in matched_tracks]
    unmatched_plots = [j for j in range(n_plots) if j not in matched_plots]
    return assignment, unmatched_tracks, unmatched_plots
