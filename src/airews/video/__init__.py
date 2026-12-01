"""airews.video (see CLAUDE.md ownership table).

Video front end (T-5-00, revised 2026-12-01 per ADR-005): ego-motion
compensation (ORB + RANSAC homography), classical detection (background
subtraction + Otsu + morphology + connected components), a torchvision
visual classifier (airplane/helicopter/drone/bird + background rejection),
a pixel Kalman/Hungarian tracker, trajectory + visual-class export for the
radar bridge, and an image-plane protected-zone risk estimator as the
automatic fallback when the (separately built) radar-conversion chain is
unavailable.

Public entry point: `run_video_front_end`. See `pipeline.py` for the exact
return shape and `docs/handoffs/T-5-00.md` for the interface `demo-web` and
`scenario-sim` should code against.
"""

from airews.video.classifier import (
    BACKGROUND_CLASS,
    TARGET_CLASSES,
    ClassifierOutcome,
    VisualClassifier,
    build_model,
    make_synthetic_crop_dataset,
    train_classifier,
)
from airews.video.config import (
    ClassifierConfig,
    DetectorConfig,
    EgoMotionConfig,
    RiskConfig,
    TrackerConfig,
    VideoFrontEndConfig,
)
from airews.video.detector import VideoDetector
from airews.video.ego_motion import EgoMotionCompensator, EgoMotionResult
from airews.video.errors import (
    CameraMotionTooFastError,
    EmptyVideoError,
    InvalidZoneError,
    VideoFrontEndError,
    VideoUnreadableError,
)
from airews.video.loader import iter_video_frames
from airews.video.pipeline import VideoFrontEndStep, run_video_front_end
from airews.video.risk import ZoneRiskEngine
from airews.video.stages import DetectionStages
from airews.video.tracking import PixelTrack, PixelTracker
from airews.video.trajectory import TrackTrajectory, build_trajectories

__all__ = [
    "BACKGROUND_CLASS",
    "TARGET_CLASSES",
    "CameraMotionTooFastError",
    "ClassifierConfig",
    "ClassifierOutcome",
    "DetectionStages",
    "DetectorConfig",
    "EgoMotionCompensator",
    "EgoMotionConfig",
    "EgoMotionResult",
    "EmptyVideoError",
    "InvalidZoneError",
    "PixelTrack",
    "PixelTracker",
    "RiskConfig",
    "TrackTrajectory",
    "TrackerConfig",
    "VideoDetector",
    "VideoFrontEndConfig",
    "VideoFrontEndError",
    "VideoFrontEndStep",
    "VideoUnreadableError",
    "VisualClassifier",
    "ZoneRiskEngine",
    "build_model",
    "build_trajectories",
    "iter_video_frames",
    "make_synthetic_crop_dataset",
    "run_video_front_end",
    "train_classifier",
]
