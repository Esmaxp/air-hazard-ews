"""Chain 1 (ADR-005 Section 1): the video front end.

Uses the REAL `run_video_front_end` from `airews.video.pipeline` (T-5-00,
merged onto main via T-5-02). That package provides ego-motion compensation,
background subtraction + Otsu + morphology + CCL detection, an optional
visual classifier, a pixel Kalman/Hungarian tracker, and an image-plane
risk heuristic as fallback.

The session calls this chain's adapter which converts the zone from our
`ZonePolygon` to the `list[tuple[float, float]]` the real function expects,
and wraps the return type for consistent downstream handling.

Assumptions:
- [A] The real video front end is always available on this branch (all
  modules merged). No stub fallback needed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

from airews.video.errors import VideoFrontEndError
from airews.video.pipeline import run_video_front_end
from airews.video.stages import DetectionStages
from airews.video.trajectory import TrackTrajectory
from contracts.risk import Alert, HazardAssessment
from contracts.video import VideoDetection, VideoFrame

logger = logging.getLogger("airews.stream.chain1")

StageSink = Callable[[int, DetectionStages], None]
TrackSink = Callable[[int, tuple[TrackTrajectory, ...]], None]

# One video-front-end tick: (frame, detections, image-plane-fallback
# hazards, image-plane-fallback alerts).
FrontEndYield = tuple[
    VideoFrame, tuple[VideoDetection, ...], tuple[HazardAssessment, ...], tuple[Alert, ...]
]


def run_chain1(
    video_path: str,
    zone_points: list[tuple[float, float]],
    *,
    source_id: str = "video",
    config: Any = None,
    stage_sink: StageSink | None = None,
    track_sink: TrackSink | None = None,
    frame_stride: int = 1,
) -> Iterator[FrontEndYield]:
    """Run the real video front end (chain 1). Wraps `run_video_front_end`
    from `airews.video.pipeline`.

    Args:
        video_path: local path to a video file.
        zone_points: protected zone polygon, >= 3 points in pixel coords,
            or empty list for no zone.
        source_id: free-text source tag.
        config: optional `VideoFrontEndConfig`.
        stage_sink: callback `(frame_idx, DetectionStages) -> None`.
        track_sink: callback `(frame_idx, tuple[TrackTrajectory, ...]) -> None`.
        frame_stride: process every Nth source frame only.

    Yields:
        (VideoFrame, detections, hazard_assessments, alerts) per frame.

    Raises:
        VideoFrontEndError subclasses for bad video / bad zone.
    """
    yield from run_video_front_end(
        video_path,
        zone_points,
        source_id=source_id,
        config=config,
        stage_sink=stage_sink,
        track_sink=track_sink,
        frame_stride=frame_stride,
    )
