"""Public entry point of the video front end (T-5-00, revised 2026-12-01).

Chain (ADR-005 Section 1-2): `VideoFrame` -> ego-motion compensation (ORB +
RANSAC homography, automatic fixed-camera fallback) -> classical detector
(MOG2/frame-diff + Otsu + morphology + connected components) -> visual
classifier (torchvision CNN, background rejection) -> `VideoDetection` ->
pixel tracker (Kalman + Hungarian) -> trajectory + visual class -> image-
plane protected-zone risk -> `HazardAssessment` / `Alert`.

ADR-007 adds, beside the classical detector, a second appearance-based
detector (`appearance.py`, COCO-pretrained Faster R-CNN, every Nth frame) for
targets the camera follows (static in the image, invisible to background
subtraction), and downscales frames wider than
`VideoFrontEndConfig.processing_max_width_px` before any processing.

[A] Scope: this module builds and runs the *video-side* chain end to end,
including the image-plane risk heuristic (`risk.py`) as a self-contained
fallback. It does **not** build the radar-conversion chain's downstream
half (ScenarioSpec adapter, RadarFrame rendering, CA-CFAR/morphology/CCL on
that frame, GNN+EKF tracker, CV forecaster, tiered risk engine) -- ADR-005
Section 2 assigns the adapter to `scenario-sim` and the rest to
`radar-sensor-sim`/`tracker`/`forecaster`/`risk-engine`/`signal-processing`'s
own `imgproc/` CFAR work (a separate task). `trajectory.py`'s
`build_trajectories` / the `track_sink` callback below is this module's
*output* side of that handoff: a clean, dependency-free way for
`scenario-sim` (or `demo-web`) to read video-derived trajectories and
visual classes without reaching into tracker internals.

`demo-web` (T-5-01) is expected to call `run_video_front_end` directly; see
`docs/handoffs/T-5-00.md` for the exact contract of its return value.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import cv2

from airews.video.appearance import AppearanceCandidate, AppearanceDetector, merge_detections
from airews.video.classifier import ClassifierOutcome, VisualClassifier
from airews.video.config import VideoFrontEndConfig
from airews.video.detector import VideoDetector
from airews.video.ego_motion import EgoMotionCompensator
from airews.video.errors import InvalidZoneError
from airews.video.loader import iter_video_frames
from airews.video.risk import ZoneRiskEngine
from airews.video.stages import DetectionStages
from airews.video.tracking import PixelTracker
from airews.video.trajectory import TrackTrajectory, build_trajectories
from contracts import Alert, HazardAssessment, VideoDetection, VideoFrame
from contracts._base import VisualClass

VideoFrontEndStep = tuple[
    VideoFrame, tuple[VideoDetection, ...], tuple[HazardAssessment, ...], tuple[Alert, ...]
]


def _validate_zone(zone_px: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = [(float(x), float(y)) for x, y in zone_px]
    if len(pts) < 3:
        raise InvalidZoneError(f"only {len(pts)} point(s) given, need at least 3")
    # Degenerate (all-collinear) polygons have zero signed area; reject them
    # the same way, since no point is ever "inside" such a "polygon".
    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    if abs(area2) < 1e-6:
        raise InvalidZoneError("points are collinear (zero-area polygon)")
    return pts


def _with_visual_class(
    det: VideoDetection, visual_class: VisualClass | None, confidence: float | None
) -> VideoDetection:
    """Rebuild a `VideoDetection` with the classifier's output attached.

    `VideoDetection` is frozen (ADR-004/ADR-005): classification always
    produces a new object rather than mutating the detector's output.

    Both `visual_class` and `confidence` must be given together or both
    None (enforced by the `VideoDetection` contract validator). When
    `visual_class` is not None, it must be a valid `VisualClass` literal
    value -- the caller (`run_video_front_end`) only reaches this path
    after `ClassifierOutcome.status == "classified"`, which guarantees the
    classifier has already validated the class name against the contract.
    """
    return VideoDetection(
        frame_idx=det.frame_idx,
        t_s=det.t_s,
        bbox_xywh_px=det.bbox_xywh_px,
        centroid_xy_px=det.centroid_xy_px,
        area_px=det.area_px,
        confidence=det.confidence,
        method_id=det.method_id,
        visual_class=visual_class,
        visual_class_confidence=confidence,
    )


# [A] Which of our visual classes agree with each kept COCO label. COCO has
# no helicopter or drone class: helicopters are usually scored "airplane",
# small drones "kite" (or "bird").
_COCO_COMPATIBLE: dict[str, frozenset[str]] = {
    "airplane": frozenset({"airplane", "helicopter"}),
    "bird": frozenset({"bird"}),
    "kite": frozenset({"drone", "bird"}),
}
# [A] COCO label -> our class when our classifier cannot decide. "kite" has
# no safe mapping, so it stays unclassified rather than guessed as drone.
_COCO_TO_VISUAL: dict[str, str | None] = {"airplane": "airplane", "bird": "bird", "kite": None}
# [A] Above this COCO score, a contradicting classifier answer is overruled
# (our classifier is trained on small Halmstad crops, COCO on whole objects).
_COCO_TRUSTED_SCORE = 0.8


def _resolve_appearance_class(
    cand: AppearanceCandidate, outcome: ClassifierOutcome
) -> tuple[VisualClass | None, float | None]:
    """Final visual class of an appearance-detector box (ADR-007).

    Our visual classifier decides when it gives a real class that agrees with
    the COCO label, or when the COCO score is not high enough to overrule
    it. Otherwise (classifier says background/unavailable, or a confident
    COCO label contradicts it) the COCO label maps to our class with the
    COCO score as confidence. An appearance box is never dropped as
    background: the detector already scored it >= its threshold.
    """
    compatible = _COCO_COMPATIBLE.get(cand.coco_label, frozenset())
    if outcome.status == "classified" and (
        outcome.visual_class in compatible or cand.coco_score < _COCO_TRUSTED_SCORE
    ):
        return outcome.visual_class, outcome.confidence
    mapped = _COCO_TO_VISUAL.get(cand.coco_label)
    if mapped is None:
        return None, None
    return mapped, cand.coco_score  # type: ignore[return-value]


def run_video_front_end(
    video_path: str | Path,
    zone_px: list[tuple[float, float]],
    *,
    source_id: str = "video",
    config: VideoFrontEndConfig | None = None,
    stage_sink: Callable[[int, DetectionStages], None] | None = None,
    track_sink: Callable[[int, tuple[TrackTrajectory, ...]], None] | None = None,
    frame_stride: int = 1,
) -> Iterator[VideoFrontEndStep]:
    """Run the full video front end and yield one step per decoded frame.

    Args:
        video_path: path to a local video file. Never an instructor-supplied
            demo video committed to the repo (ADR-001 Section 4.4); callers
            own getting the path at run time.
        zone_px: the user-drawn protected zone, >= 3 points, image-plane
            pixel coordinates (x right, y down), in frame units (not
            normalized 0-1). An empty list means "no zone" -- the pipeline
            still runs but the image-plane risk engine is disabled (no
            HazardAssessment or Alert produced). A non-empty list with
            fewer than 3 points or a degenerate polygon raises
            `InvalidZoneError`.
        source_id: free-text tag stored on every `VideoFrame.source_id`.
        config: ego-motion/detector/classifier/tracker/risk parameters; see
            `config.py` for all `[A]` defaults.
        stage_sink: optional callback `(frame_idx, DetectionStages) -> None`,
            invoked once per frame with every intermediate image (raw gray,
            ego-motion-aligned gray, foreground mask, Otsu binary, opened,
            closed, labels) so `demo-web` can render the processing stages
            without changing the 4-tuple shape of the main stream.
        track_sink: optional callback
            `(frame_idx, tuple[TrackTrajectory, ...]) -> None`, invoked once
            per frame with a snapshot of every confirmed/coasting track's
            trajectory and dominant visual class so far -- the clean read
            side of the radar-bridge handoff (ADR-005 Section 2); see
            `trajectory.py`.
        frame_stride: process every Nth source frame only (e.g. a 60 fps
            video shown at 15 fps needs only every 4th frame). `frame_idx`
            and `t_s` keep the source numbering.

    Yields:
        `(frame, detections, hazard_assessments, alerts)` per decoded video
        frame, in frame order. `detections` may be empty (no target found
        this frame, or every candidate was rejected as background by the
        visual classifier -- both normal, not errors). `hazard_assessments`
        covers every confirmed/coasting track each frame (even when its
        `alert_level` is `"none"`), so a UI can show a continuous risk
        signal. `alerts` only contains newly active or newly cleared alerts
        for this frame (see `risk.py` for the exact issue/clear semantics).
        This is the image-plane risk heuristic's output; it is shown only
        when the (separately built) radar-derived chain is unavailable for
        the current video (ADR-005 Section 2).

    Raises:
        InvalidZoneError: `zone_px` has fewer than 3 points (but not zero)
            or is degenerate.
        VideoUnreadableError: the video file cannot be opened/decoded.
        EmptyVideoError: the video opens but has zero frames.
        No other exception should escape this function for a video file
        OpenCV can open at all -- in particular, ego-motion failures
        (`CameraMotionTooFastError`) and classifier unavailability are
        always caught internally and degrade gracefully (fixed-camera
        fallback / unclassified detections respectively), never propagate
        here. If one does escape, that is a bug, not expected behaviour.
    """
    zone = _validate_zone(zone_px) if zone_px else []
    cfg = config or VideoFrontEndConfig()

    ego_motion = EgoMotionCompensator(cfg.ego_motion)
    detector = VideoDetector(cfg.detector)
    classifier = VisualClassifier(cfg.classifier)
    appearance = AppearanceDetector(cfg.appearance)
    every_n = max(1, cfg.appearance.every_n_frames)
    # ADR-009: the confirmation gate needs a working appearance detector; without
    # one it switches itself off, otherwise no track could ever confirm and video
    # mode would go silently blank.
    gate_on = cfg.require_appearance_confirmation and appearance.available
    tracker = PixelTracker(replace(cfg.tracker, require_appearance_confirmation=gate_on))
    risk_engine = ZoneRiskEngine(zone, cfg.risk) if zone else None

    processed = 0
    for frame in iter_video_frames(
        video_path,
        source_id=source_id,
        max_width_px=cfg.processing_max_width_px,
        frame_stride=frame_stride,
    ):
        processed += 1
        raw_gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        ego_result = ego_motion.compensate(raw_gray)
        aligned_gray_for_stage = ego_result.aligned_gray if cfg.ego_motion.enabled else None

        detections, stages = detector.detect(
            frame, raw_gray=raw_gray, aligned_gray=ego_result.aligned_gray
        )
        stages = DetectionStages(
            gray=stages.gray,
            fg_mask=stages.fg_mask,
            otsu_binary=stages.otsu_binary,
            opened=stages.opened,
            closed=stages.closed,
            labels=stages.labels,
            scene_cut=stages.scene_cut,
            otsu_threshold=stages.otsu_threshold,
            aligned_gray=aligned_gray_for_stage,
            ego_motion_ok=ego_result.ok,
            ego_motion_reason=ego_result.reason,
            difference=stages.difference,
        )
        if stage_sink is not None:
            stage_sink(frame.frame_idx, stages)

        candidates: tuple[AppearanceCandidate, ...] = ()
        if appearance.available and (processed - 1) % every_n == 0:
            candidates = appearance.detect(frame)
            detections, candidates = merge_detections(detections, candidates)

        # One batched classifier pass per frame over every crop (appearance
        # boxes first, then motion blobs); far cheaper on CPU than per crop.
        boxes = [c.detection.bbox_xywh_px for c in candidates] + [
            d.bbox_xywh_px for d in detections
        ]
        outcomes = classifier.predict_batch(
            [
                VideoDetector.crop_rgb_for_classifier(
                    frame,
                    b,
                    context=cfg.classifier.crop_context,
                    min_side_px=cfg.classifier.crop_min_side_px,
                )
                for b in boxes
            ]
        )
        cand_outcomes, det_outcomes = outcomes[: len(candidates)], outcomes[len(candidates) :]

        classified: list[VideoDetection] = []
        for cand, outcome in zip(candidates, cand_outcomes, strict=True):
            vc, conf = _resolve_appearance_class(cand, outcome)
            classified.append(_with_visual_class(cand.detection, vc, conf))
        for det, outcome in zip(detections, det_outcomes, strict=True):
            if not classifier.available:
                classified.append(det)  # unclassified, still a valid detection
                continue
            if outcome.status == "background":
                continue  # second line of defense: drop, e.g. a cloud
            if outcome.status == "classified":
                classified.append(_with_visual_class(det, outcome.visual_class, outcome.confidence))
            else:  # "unavailable" for this crop specifically (e.g. degenerate crop)
                classified.append(det)
        detections = tuple(classified)

        tracks = tracker.update(detections, frame.t_s)
        if track_sink is not None:
            track_sink(frame.frame_idx, build_trajectories(tracks))

        if risk_engine is not None:
            assessments, alerts = risk_engine.update(tracks, frame.t_s, frame.frame_idx)
        else:
            assessments, alerts = (), ()

        yield frame, detections, assessments, alerts
