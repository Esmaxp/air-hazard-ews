"""Trajectory + visual-class handoff for the radar bridge (ADR-005 Section 2).

`scenario-sim` (a different agent, `src/airews/scenario/`) is building an
adapter that wraps a video-derived trajectory into
`ScenarioSpec(family="video", ...)`, using an `[A]` real-world-size table
keyed by `VisualClass` to drive a pinhole-camera range estimate. This
module is the clean, read-only "output" side of that handoff: it does not
import or know about `contracts.scenario` / `ScenarioSpec` at all (that
would be building the adapter ourselves, which ADR-005 and the coordinator
explicitly assign to `scenario-sim`, not `signal-processing`) -- it only
turns this module's own `PixelTrack` objects into a small, stable,
dependency-free `TrackTrajectory` snapshot that any caller (`demo-web`,
`scenario-sim`, a test) can consume without reaching into `PixelTracker`
internals.

Usage (either style works):
    - Pull a snapshot any time: `build_trajectories(tracker.tracks)`.
    - Or use `run_video_front_end(..., track_sink=callback)`, which calls
      `callback(frame_idx, build_trajectories(tracker.tracks))` once per
      frame automatically (see `pipeline.py`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from airews.video.tracking import PixelTrack, TrackStatus


@dataclass(frozen=True)
class TrackTrajectory:
    """A read-only snapshot of one track's observed trajectory so far.

    - `positions_px` / `timestamps_s`: parallel sequences, one point per
      frame in which this track was actually matched to a detection (never
      includes unobserved Kalman-predicted positions).
    - `visual_class` / `visual_class_confidence`: the track's dominant
      visual class so far (majority vote across observed detections) and
      that vote's most recent confidence; `None` if the classifier has
      never run or never produced a class for this track (ADR-005 Section 3
      -- a valid, documented state, not an error).
    """

    track_id: int
    status: TrackStatus
    positions_px: tuple[tuple[float, float], ...]
    timestamps_s: tuple[float, ...]
    visual_class: str | None
    visual_class_confidence: float | None


def build_trajectories(
    tracks: Sequence[PixelTrack], *, include_tentative: bool = False
) -> tuple[TrackTrajectory, ...]:
    """Snapshot every live track into a `TrackTrajectory`.

    By default only `confirmed`/`coasting` tracks are included (tentative
    tracks are not yet reliable enough to hand to a radar-conversion
    adapter); pass `include_tentative=True` to get every live track.
    """
    statuses = ("confirmed", "coasting") if not include_tentative else (
        "tentative",
        "confirmed",
        "coasting",
    )
    out = []
    for tr in tracks:
        if tr.status not in statuses:
            continue
        out.append(
            TrackTrajectory(
                track_id=tr.track_id,
                status=tr.status,
                positions_px=tuple(tr.history_px),
                timestamps_s=tuple(tr.history_t_s),
                visual_class=tr.visual_class,
                visual_class_confidence=tr.visual_class_confidence,
            )
        )
    return tuple(out)
