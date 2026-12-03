"""Tunable parameters for the video front end.

These are plain (non-pydantic) dataclasses: they are internal configuration,
not a cross-module contract, so they are free to change without an ADR.

All default values are [A] assumptions, chosen for a sky background with a
single small visible target filmed by a fixed or very slowly moving camera
at 720p/24-30 fps (ADR-003 Section 4). Per ADR-003 Section 3, on the licensed
video set these defaults are only ever tuned on dev videos, then frozen
before measuring accuracy once on test videos; nothing in this module reads
or depends on hand labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EgoMotionConfig:
    """ORB + RANSAC homography frame-to-frame alignment (ADR-005 Section 1).

    [A] Frame-to-previous-frame registration (not frame-to-fixed-anchor): good
    enough for a camera that pans/tilts/zooms slowly to moderately between
    consecutive frames; not a full 3D ego-motion model. Disabled by default
    per-video fallback behaviour lives in `ego_motion.py`, not here.
    """

    enabled: bool = True
    orb_features: int = 800  # [A] ORB keypoints per frame
    min_matches: int = 15  # [A] below this, the match set is too thin to trust
    ransac_reproj_threshold_px: float = 3.0  # [A] RANSAC inlier distance gate
    min_inlier_ratio: float = 0.5  # [A] below this, treat the homography as unreliable
    # [A] ORB features are found on a copy downscaled to this width; the
    # homography is then scaled back and the warp is applied at full
    # processing resolution. Cuts ORB cost ~4x at 1280 px. None = full size.
    feature_max_width_px: int | None = 640
    max_consecutive_failures: int = 10  # [A] after this many bad frames in a row,
    # permanently fall back to un-warped (fixed-camera-equivalent) frames for the
    # rest of the stream rather than retrying forever.


@dataclass(frozen=True)
class ClassifierConfig:
    """Visual (RGB) classifier over crops (ADR-005 Section 3).

    [A] `background_rejection_threshold`: a detection is dropped (never
    becomes a `VideoDetection`) if the classifier's top class is the internal
    background class, or if its confidence in any real class is below this
    threshold -- "not confident enough to call it a target" is treated the
    same as "it's background", both are a second line of defense behind the
    detector's own size/aspect/motion filtering.
    """

    enabled: bool = True
    backbone: str = "mobilenet_v2"  # [A] "mobilenet_v2" | "resnet18"
    input_size_px: int = 96  # [A] small, matches typical small-target crop size
    background_rejection_threshold: float = 0.5
    # [A] Abstain (keep the target, withhold its name) when top-1 minus top-2
    # over the full softmax is below this. Deliberately a *margin*, not a higher
    # confidence floor: it never drops a detection and never makes detection
    # stricter; it only refuses to name a target the model cannot separate from
    # its runner-up. 0.0 disables. Not tuned on any test data (owner rule: no
    # hard limits on detection).
    min_class_margin: float = 0.10
    device: str = "cpu"  # [A] "cpu" | "cuda"; caller chooses based on availability
    weights_path: str | None = None  # None = randomly initialized (smoke-test only)
    # [A] Crop geometry fed to the classifier. None = the detector's tight
    # box (T-5-00 behaviour). A number = the square window the classifier was
    # trained on (Halmstad crops: side = max(min side, 1.5 x box), centred).
    crop_context: float | None = 1.5
    crop_min_side_px: float = 32.0


@dataclass(frozen=True)
class DetectorConfig:
    """Background subtraction + Otsu + morphology + connected components.

    [A] `method="mog2"` (OpenCV `BackgroundSubtractorMOG2`) is the default;
    `method="frame_diff"` (plain |frame_t - frame_{t-1}| difference) is a
    lighter fallback for very short clips where MOG2 has no time to learn a
    background model.
    """

    method: str = "mog2"  # "mog2" | "frame_diff"
    # [A] What Otsu thresholds. "difference" (default): the graded image
    # |frame - MOG2 learned background| (0-255), so Otsu picks a real
    # threshold from its histogram. "mask": MOG2's own 0/255 mask (the T-5-00
    # behaviour), on which Otsu is a no-op (it can only return 0).
    otsu_input: str = "difference"  # "difference" | "mask"
    # [A] Floor on the Otsu threshold, in gray levels. With no target in
    # view the difference histogram is pure noise and Otsu would still split
    # it in two; below this level a difference is treated as noise.
    otsu_min_threshold: float = 25.0
    mog2_history: int = 200
    mog2_var_threshold: float = 16.0
    mog2_detect_shadows: bool = False
    open_ksize: int = 3  # morphological opening: remove speckle
    close_ksize: int = 7  # morphological closing: join a split target
    min_area_px: float = 12.0  # [A] smallest plausible target blob, ~ a few px across
    # [A] resolution-scaled minimum: effective min area is
    # max(min_area_px, min_area_frac * W * H). 12 / (640 * 512) keeps the
    # Halmstad-resolution floor at 12 px and grows it with frame size
    # (720p ~34 px, 1080p ~76 px, 4K ~304 px), so texture speckle on HD/4K
    # footage is not passed on as targets.
    min_area_frac: float = 12.0 / (640 * 512)
    max_area_px: float = 50_000.0  # [A] reject blobs this large as scene-level change
    # [A] keep at most this many candidates per frame (largest first). Textured
    # scenes (trees, grass) can otherwise yield hundreds of blobs per frame,
    # each costing a classifier forward pass (~13 ms on CPU).
    max_candidates: int = 25
    # [A] Group motion blobs that belong to one physical object (a near airliner
    # fragments into wing / fuselage / tail blobs). Two blobs are grouped when
    # the gap between their boxes is <= merge_gap_frac x the larger blob's box
    # diagonal. Applied AFTER the size/aspect filters and BEFORE the
    # max_candidates cut, so it never rejects anything new; it only turns N
    # fragments into one detection. 0.0 disables grouping.
    # OFF by default (2026-12-03): on the airliner clip the false boxes are cloud
    # blobs, not fragments of the aircraft, and grouping did not help there
    # (median confirmed tracks/frame 16 -> 14, distinct track ids 29 -> 35).
    # Switch it on only for footage where one object really does fragment.
    merge_gap_frac: float = 0.0
    min_aspect_ratio: float = 0.1  # [A] reject extreme slivers (thin cloud edges, wires)
    max_aspect_ratio: float = 10.0
    scene_cut_mean_abs_diff: float = 40.0  # [A] 0-255 scale; above this, treat as a cut
    warmup_frames: int = 5  # [A] MOG2 needs a few frames before its mask is meaningful


@dataclass(frozen=True)
class TrackerConfig:
    """Kalman (constant-velocity) pixel tracker with Hungarian association.

    State is `[x, y, vx, vy]` in pixels and pixels/second; `vy` measured
    image-down-positive per `contracts.video` pixel convention.
    """

    max_association_distance_px: float = 80.0  # [A] gating radius
    min_hits_to_confirm: int = 3  # [A] consecutive matches before "confirmed"
    # [A] A track built only from motion-chain detections must also have
    # moved this far (pixels, processing resolution) from where it was born
    # before it is confirmed: change that stays in place (an evolving cloud
    # top, flicker) is not a moving object. Tracks with any appearance-
    # detector match are exempt (a chase-camera target is static, ADR-007).
    min_displacement_to_confirm_px: float = 20.0
    max_misses_before_drop: int = 10  # [A] consecutive misses before a track is dropped
    process_noise_accel_px_s2: float = 50.0  # [A] std of unmodelled acceleration
    measurement_noise_std_px: float = 5.0  # [A] centroid measurement noise
    init_velocity_var_px_s2: float = 1.0e4  # [A] large initial velocity uncertainty
    # ADR-009: when True a track confirms ONLY after an appearance-detector
    # match; displacement alone no longer confirms it. Off here so the tracker's
    # own unit tests keep their meaning; the pipeline-level policy that turns it
    # on is `VideoFrontEndConfig.require_appearance_confirmation`.
    require_appearance_confirmation: bool = False


@dataclass(frozen=True)
class RiskConfig:
    """Image-plane protected-zone intrusion risk (H1 analogue, pixel domain).

    [A] This is a deliberately simple, uncalibrated heuristic: it is not the
    calibrated `risk-engine` module and must never be presented as such. It
    linearly extrapolates each track's current pixel velocity, estimates the
    time-to-intersection with the user-drawn polygon, and maps that
    time-to-event (TTE) through a decaying exponential to a `p_event` that is
    guaranteed non-decreasing with horizon (contract requirement).
    """

    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0)
    tte_decay_s: float = 15.0  # [A] controls how fast p_event rises as TTE -> horizon
    warning_s: float = 10.0
    caution_s: float = 30.0
    advisory_s: float = 60.0
    hysteresis_factor: float = 1.5  # [A] must clear 1.5x the tier threshold to downgrade
    min_speed_px_s: float = 1.0  # below this, treat the track as stationary (TTE = inf)


@dataclass(frozen=True)
class AppearanceConfig:
    """Second, appearance-based detector (ADR-007): a COCO-pretrained
    torchvision Faster R-CNN that finds airplanes/birds by how they look, not
    by how they move. It covers the case the motion chain cannot: a camera
    that follows the target, so the target is static in the image.

    [A] `every_n_frames`: run on every Nth processed frame only (CPU cost ~0.14 s per
    1280-px frame for the 320 variant); the pixel tracker coasts between runs.
    [A] `coco_labels`: COCO category names kept as candidates. "kite" is kept
    because COCO has no drone class and small drones are often scored as kite.
    """

    enabled: bool = True
    # or "fasterrcnn_mobilenet_v3_large_fpn": ~5x slower, finds smaller objects
    model: str = "fasterrcnn_mobilenet_v3_large_320_fpn"
    score_threshold: float = 0.5
    every_n_frames: int = 3
    coco_labels: tuple[str, ...] = ("airplane", "bird", "kite")
    device: str = "cpu"


@dataclass(frozen=True)
class VideoFrontEndConfig:
    ego_motion: EgoMotionConfig = field(default_factory=EgoMotionConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    appearance: AppearanceConfig = field(default_factory=AppearanceConfig)
    # [A] frames wider than this are downscaled before any processing (4K at
    # full size costs ~0.9 s/frame on CPU and pushes whole aircraft past
    # `max_area_px`). All front-end outputs are in this processing resolution.
    # None = process at the source resolution.
    processing_max_width_px: int | None = 1280
    # ADR-009: when True, a motion-chain track never confirms -- so never reaches
    # the UI, the alerts or the radar scene -- until the appearance detector has
    # matched it. OFF by default: measured on Halmstad validation
    # (experiments/E-appearance-gate-v1.json) the COCO detector confirms only 19%
    # of labelled drones and 1% of birds at score 0.5, so the gate would hide
    # almost every target the project exists to watch. There is no numeric
    # parameter to tune. The pipeline also switches it off by itself when the
    # appearance detector is unavailable.
    require_appearance_confirmation: bool = False
