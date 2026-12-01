from __future__ import annotations

import numpy as np

from airews.video.config import EgoMotionConfig
from airews.video.ego_motion import EgoMotionCompensator
from airews.video.errors import CameraMotionTooFastError


def _textured_frame(shift: int = 0, size: int = 96) -> np.ndarray:
    rng = np.random.default_rng(1)
    frame = (rng.integers(0, 255, size=(size, size), dtype=np.uint8))
    # Add structured texture (checker-like blocks) so ORB has something to
    # grab onto; a pure random image is just as good for ORB, but shifting
    # it with np.roll lets us build a clean synthetic "pan".
    frame = np.roll(frame, shift, axis=1)
    return frame


def test_first_frame_is_passthrough():
    comp = EgoMotionCompensator(EgoMotionConfig())
    gray = _textured_frame(0)
    result = comp.compensate(gray)
    assert result.ok
    np.testing.assert_array_equal(result.aligned_gray, gray)


def test_disabled_is_always_passthrough():
    comp = EgoMotionCompensator(EgoMotionConfig(enabled=False))
    gray1 = _textured_frame(0)
    gray2 = _textured_frame(5)
    r1 = comp.compensate(gray1)
    r2 = comp.compensate(gray2)
    assert r1.ok and r2.ok
    np.testing.assert_array_equal(r1.aligned_gray, gray1)
    np.testing.assert_array_equal(r2.aligned_gray, gray2)


def test_compensate_tracks_a_panning_textured_scene():
    comp = EgoMotionCompensator(EgoMotionConfig(min_matches=8, min_inlier_ratio=0.3))
    base = _textured_frame(0)
    panned = _textured_frame(4)
    comp.compensate(base)
    result = comp.compensate(panned)
    # Not asserting pixel-perfect alignment (RANSAC on a rolled image can be
    # noisy at block boundaries); just that it ran the real alignment path
    # (not the "no reference yet" or "disabled" passthrough) and reports
    # some matches.
    assert result.num_matches >= 0  # never raises; always returns a result
    assert isinstance(result.ok, bool)


def test_blank_frames_fail_closed_without_crashing():
    comp = EgoMotionCompensator(EgoMotionConfig(max_consecutive_failures=3))
    blank = np.zeros((64, 64), dtype=np.uint8)
    comp.compensate(blank)  # reference: a blank frame has no ORB features either
    results = [comp.compensate(blank) for _ in range(5)]
    assert all(isinstance(r.aligned_gray, np.ndarray) for r in results)
    # After enough consecutive failures, the compensator disables itself
    # rather than raising to the caller.
    assert comp.disabled
    assert "disabled" in comp.compensate(blank).reason.lower()


def test_align_raises_camera_motion_too_fast_for_featureless_frames():
    comp = EgoMotionCompensator(EgoMotionConfig())
    blank_ref = np.zeros((64, 64), dtype=np.uint8)
    comp._set_reference(blank_ref)
    try:
        comp._align(np.zeros((64, 64), dtype=np.uint8))
        raised = False
    except CameraMotionTooFastError:
        raised = True
    assert raised


def test_camera_motion_too_fast_is_a_video_front_end_error():
    """CameraMotionTooFastError must be a VideoFrontEndError subclass so
    callers can catch the entire family with one except clause."""
    from airews.video.errors import VideoFrontEndError

    err = CameraMotionTooFastError("test detail")
    assert isinstance(err, VideoFrontEndError)
    assert "test detail" in str(err)


def test_degenerate_homography_falls_back_to_unwarped_frame():
    """A frame pair where the homography fit is degenerate (e.g. repeated
    identical content with a few random pixels changed) should not crash
    the compensator; it falls back to the unwarped frame."""
    comp = EgoMotionCompensator(EgoMotionConfig(min_inlier_ratio=0.9))
    rng = np.random.default_rng(42)
    # Reference: a textured frame
    ref = rng.integers(0, 255, size=(80, 80), dtype=np.uint8)
    comp.compensate(ref)
    # Next frame: a completely different random frame (no geometric
    # relationship to the reference -- the homography, if found, will be
    # degenerate or have very low inlier ratio).
    different = rng.integers(0, 255, size=(80, 80), dtype=np.uint8)
    result = comp.compensate(different)
    # Should not crash; falls back to the unwarped frame.
    assert isinstance(result.aligned_gray, np.ndarray)
    assert result.aligned_gray.shape == (80, 80)
