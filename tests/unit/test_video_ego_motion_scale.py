"""ORB on a downscaled copy (EgoMotionConfig.feature_max_width_px): the
homography scaled back to processing pixels must still align full-size frames."""

from __future__ import annotations

import cv2
import numpy as np

from airews.video.config import EgoMotionConfig
from airews.video.ego_motion import EgoMotionCompensator


def _textured(rng: np.random.Generator, w: int = 1400, h: int = 800) -> np.ndarray:
    noise = rng.integers(0, 256, size=(h // 8, w // 8), dtype=np.uint8)
    img = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_downscaled_features_align_full_resolution_shift():
    rng = np.random.default_rng(0)
    big = _textured(rng)
    dx, dy = 12, -7
    ref = big[50:770, 50:1330]  # 1280 x 720
    moved = big[50 - dy : 770 - dy, 50 - dx : 1330 - dx]  # content shifted by (dx, dy)

    comp = EgoMotionCompensator(EgoMotionConfig(feature_max_width_px=640))
    comp.compensate(ref)
    res = comp.compensate(moved)
    assert res.ok, res.reason
    inner = (slice(40, -40), slice(40, -40))  # ignore the warped border
    err = np.abs(res.aligned_gray[inner].astype(int) - ref[inner].astype(int)).mean()
    assert err < 3.0, err
