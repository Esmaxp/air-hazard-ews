"""Track lifecycle (tentative -> confirmed -> coasting -> dropped) for the
GNN+EKF baseline tracker.

Holds the internal *mutable* per-track bookkeeping (`InternalTrack`); the
frozen, external `contracts.radar.Track` is built from this in
``tracker.py`` only when ``MultiTargetTracker.update`` returns.

Assumptions ([A]):
- [A] Promotion: a track starts "tentative" and is promoted to "confirmed"
  once it has accumulated ``n_hits_to_confirm`` hits in total. Combined
  with the next point (a tentative track is dropped on its first miss, by
  default), this is effectively M-of-N initiation with M=N=
  ``n_hits_to_confirm`` *consecutive* hits (docs/knowledge/tracker.md
  "M-of-N initiation").
- [A] A *tentative* (unconfirmed) track is dropped as soon as it
  accumulates ``n_consecutive_miss_tentative_drop`` consecutive misses
  (default 1). Rationale: an unconfirmed track that misses even once is,
  in a baseline single-hypothesis tracker with no clutter map, usually a
  false/noise plot; keeping it alive risks a spurious "confirmed" track
  later purely from unrelated clutter re-associating by chance. This
  directly serves the acceptance criterion that noise-only scans must
  never produce a confirmed track.
- [A] A *confirmed* track is marked "coasting" after
  ``n_consecutive_miss_to_coast`` consecutive misses, and dropped entirely
  once it reaches ``n_consecutive_miss_to_drop`` consecutive misses. A
  coasting track that is hit again returns directly to "confirmed" (it
  does not need to re-earn ``n_hits_to_confirm`` hits) and its
  consecutive-miss counter resets to 0.
- [A] ``contracts.radar.Track.status`` has no "dropped" value in contracts
  v0.2; a dropped track is simply removed from the tracker's internal
  dict and stops appearing in `MultiTargetTracker.update`'s output from
  that scan on -- it is never emitted with a "dropped" status.
- [A] ``source_plot_ids`` is capped at ``max_source_plot_ids_kept`` (most
  recent first-in-first-out) so a long-lived confirmed track's plot-id
  history does not grow without bound over a long demo run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from contracts._base import STATE_DIM


@dataclass(frozen=True)
class TrackManagementConfig:
    n_hits_to_confirm: int = 3
    n_consecutive_miss_tentative_drop: int = 1
    n_consecutive_miss_to_coast: int = 2
    n_consecutive_miss_to_drop: int = 5
    max_source_plot_ids_kept: int = 20

    def __post_init__(self) -> None:
        if self.n_consecutive_miss_to_drop < self.n_consecutive_miss_to_coast:
            raise ValueError(
                "n_consecutive_miss_to_drop must be >= n_consecutive_miss_to_coast"
            )


@dataclass
class InternalTrack:
    """Mutable per-track state the tracker keeps between ``update()`` calls."""

    track_id: int
    mean: np.ndarray  # (6,)
    cov: np.ndarray  # (6, 6)
    t_s: float
    status: str = "tentative"  # tentative | confirmed | coasting
    hits: int = 1
    misses: int = 0
    consecutive_misses: int = 0
    age_scans: int = 1
    source_plot_ids: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.mean.shape != (STATE_DIM,):
            raise ValueError(f"mean must have shape ({STATE_DIM},), got {self.mean.shape}")
        if self.cov.shape != (STATE_DIM, STATE_DIM):
            raise ValueError(
                f"cov must have shape ({STATE_DIM}, {STATE_DIM}), got {self.cov.shape}"
            )


def register_hit(track: InternalTrack, plot_id: int, cfg: TrackManagementConfig) -> None:
    """Apply a matched-plot update to the lifecycle bookkeeping (mean/cov are
    updated separately, by the EKF, before this is called)."""
    track.hits += 1
    track.consecutive_misses = 0
    track.age_scans += 1
    kept = (*track.source_plot_ids, plot_id)
    track.source_plot_ids = kept[-cfg.max_source_plot_ids_kept :]
    if track.status == "tentative" and track.hits >= cfg.n_hits_to_confirm:
        track.status = "confirmed"
    elif track.status == "coasting":
        track.status = "confirmed"


def register_miss(track: InternalTrack, cfg: TrackManagementConfig) -> bool:
    """Apply a missed-detection update to the lifecycle bookkeeping.

    Returns True if the track should now be dropped (removed by the caller).
    """
    track.misses += 1
    track.consecutive_misses += 1
    track.age_scans += 1
    if track.status == "tentative":
        return track.consecutive_misses >= cfg.n_consecutive_miss_tentative_drop
    if track.status == "confirmed" and track.consecutive_misses >= cfg.n_consecutive_miss_to_coast:
        track.status = "coasting"
    if track.status == "coasting" and track.consecutive_misses >= cfg.n_consecutive_miss_to_drop:
        return True
    return False
