"""Ego-motion compensation: ORB features + RANSAC homography (ADR-005 Section 1).

Reinstates what the 2026-11-30 owner amendment had cut (fixed-camera only)
and what ADR-005 now requires: the instructor's demo-day video is not
guaranteed to be filmed from a fixed camera.

[A] Design: each new frame is registered against the *previous* raw frame
(frame-to-frame, not frame-to-fixed-anchor) via ORB keypoints + a brute-force
Hamming matcher + `cv2.findHomography(..., cv2.RANSAC, ...)`. This assumes a
single dominant planar/rotational motion between consecutive frames is a
good enough model for a camera that pans/tilts/zooms slowly to moderately;
it is not a full 3D ego-motion / structure-from-motion model, and it does
not correct for parallax from a strongly non-planar scene close to the
camera (not expected for a sky-background drone/aircraft video).

Failure handling ("never crash", ADR-005 Section 1): a single frame's
homography that is degenerate or has too few inlier matches raises
`CameraMotionTooFastError` *internally*; `EgoMotionCompensator.compensate`
always catches it and falls back to the un-warped frame for that step. If
failures repeat for `max_consecutive_failures` frames in a row, the
compensator disables itself for the remainder of the stream (equivalent to
the fixed-camera assumption from then on) rather than retrying forever --
this is the "automatic fallback" ADR-005 Section 1 asks for at the
ego-motion stage specifically (distinct from the radar-chain-availability
fallback in `risk.py`'s docstring, which is a different fallback axis).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from airews.video.config import EgoMotionConfig
from airews.video.errors import CameraMotionTooFastError


@dataclass(frozen=True)
class EgoMotionResult:
    aligned_gray: np.ndarray
    ok: bool
    reason: str
    inlier_ratio: float
    num_matches: int


class EgoMotionCompensator:
    """Stateful frame-to-frame aligner. One instance per video stream."""

    def __init__(self, config: EgoMotionConfig | None = None) -> None:
        self._config = config or EgoMotionConfig()
        self._orb = cv2.ORB_create(nfeatures=self._config.orb_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._reference_gray: np.ndarray | None = None
        self._reference_kp: tuple | None = None
        self._reference_desc: np.ndarray | None = None
        self._consecutive_failures = 0
        self._disabled = False
        self._disabled_reason = ""
        self._last_features: tuple = (None, None)

    @property
    def disabled(self) -> bool:
        """True once ego-motion has given up for the rest of this stream."""
        return self._disabled

    def reset(self) -> None:
        """Drop the running reference frame and failure count (e.g. after an
        external scene-cut signal from the detector)."""
        self._reference_gray = None
        self._reference_kp = None
        self._reference_desc = None
        self._consecutive_failures = 0

    def compensate(self, gray: np.ndarray) -> EgoMotionResult:
        """Align `gray` onto the previous frame's coordinates. Never raises.

        The first call (no reference yet) and every call once `disabled` is
        True are a no-op pass-through: `ok=True` with `aligned_gray=gray` --
        "nothing to align against yet" / "ego-motion compensation is off"
        are both normal states, not failures, so they do not set `ok=False`.
        """
        c = self._config
        if not c.enabled:
            return EgoMotionResult(gray, True, "ego-motion compensation disabled", 0.0, 0)
        if self._disabled:
            return EgoMotionResult(gray, True, self._disabled_reason, 0.0, 0)

        if self._reference_gray is None:
            self._set_reference(gray)
            return EgoMotionResult(gray, True, "first frame: nothing to align against yet", 1.0, 0)

        try:
            aligned, inlier_ratio, num_matches = self._align(gray)
        except CameraMotionTooFastError as exc:
            self._consecutive_failures += 1
            reason = str(exc)
            if self._consecutive_failures >= c.max_consecutive_failures:
                self._disabled = True
                self._disabled_reason = (
                    f"ego-motion compensation disabled after "
                    f"{self._consecutive_failures} consecutive failures "
                    f"(falling back to fixed-camera assumption for the rest "
                    f"of this clip): {reason}"
                )
            # Re-lock onto the current (un-warped) frame so the next frame is
            # judged against a fresh reference instead of a stale, drifting one.
            self._set_reference(gray)
            return EgoMotionResult(gray, False, reason, 0.0, 0)

        self._consecutive_failures = 0
        # Reuse this frame's features as the next reference (computing them
        # again on the same frame doubled the ORB cost).
        self._reference_gray = gray
        self._reference_kp, self._reference_desc = self._last_features
        return EgoMotionResult(aligned, True, "", inlier_ratio, num_matches)

    def _feature_scale(self, gray: np.ndarray) -> float:
        """Factor from processing pixels to the (smaller) feature image."""
        max_w = self._config.feature_max_width_px
        w = gray.shape[1]
        return 1.0 if max_w is None or w <= max_w else max_w / w

    def _features(self, gray: np.ndarray) -> tuple:
        s = self._feature_scale(gray)
        small = gray
        if s != 1.0:
            h, w = gray.shape[:2]
            small = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        return self._orb.detectAndCompute(small, None)

    def _set_reference(self, gray: np.ndarray) -> None:
        kp, desc = self._features(gray)
        self._reference_gray = gray
        self._reference_kp = kp
        self._reference_desc = desc

    def _align(self, gray: np.ndarray) -> tuple[np.ndarray, float, int]:
        c = self._config
        kp2, desc2 = self._features(gray)
        self._last_features = (kp2, desc2)
        scale = self._feature_scale(gray)
        if (
            self._reference_desc is None
            or desc2 is None
            or len(self._reference_desc) == 0
            or len(desc2) == 0
        ):
            raise CameraMotionTooFastError(
                "not enough image texture to find ORB keypoints (scene too flat, or frame "
                "over/under-exposed)"
            )

        matches = self._matcher.match(self._reference_desc, desc2)
        if len(matches) < c.min_matches:
            raise CameraMotionTooFastError(
                f"only {len(matches)} ORB feature matches found between consecutive "
                f"frames, need at least {c.min_matches}"
            )

        src_pts = np.float32(
            [self._reference_kp[m.queryIdx].pt for m in matches]
        ).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        h_small, inlier_mask = cv2.findHomography(
            dst_pts, src_pts, cv2.RANSAC, c.ransac_reproj_threshold_px * scale
        )
        h_mat = None
        if h_small is not None:
            # Homography found on the feature image -> processing pixels:
            # H = S^-1 * H_small * S, with S = diag(scale, scale, 1).
            s_mat = np.diag([scale, scale, 1.0])
            h_mat = np.linalg.inv(s_mat) @ h_small @ s_mat
        if h_mat is None:
            raise CameraMotionTooFastError(
                "RANSAC could not fit a homography to the matched features"
            )

        inlier_ratio = float(inlier_mask.sum()) / len(matches) if len(matches) else 0.0
        if inlier_ratio < c.min_inlier_ratio:
            raise CameraMotionTooFastError(
                f"homography inlier ratio {inlier_ratio:.2f} is below the "
                f"{c.min_inlier_ratio:.2f} gate (camera motion too fast between frames, "
                "or the scene is too flat/textureless for a reliable fit)"
            )

        h, w = gray.shape[:2]
        aligned = cv2.warpPerspective(gray, h_mat, (w, h))
        return aligned, inlier_ratio, len(matches)
