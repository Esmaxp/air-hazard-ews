from __future__ import annotations

import cv2
import numpy as np

from airews.video.config import DetectorConfig
from airews.video.detector import VideoDetector
from airews.video.loader import iter_video_frames
from tests.unit._video_test_helpers import write_moving_blob_clip


def test_detector_finds_moving_blob_after_warmup(tmp_path):
    clip = tmp_path / "moving.mp4"
    write_moving_blob_clip(clip, n_frames=30, width=120, height=90, moving=True)

    detector = VideoDetector(DetectorConfig(warmup_frames=5, min_area_px=4))
    found_any = False
    for frame in iter_video_frames(clip, source_id="t"):
        detections, stages = detector.detect(frame)
        found_any = found_any or len(detections) > 0
        assert stages.gray.shape == (90, 120)
        assert stages.otsu_binary.shape == (90, 120)
        assert stages.labels.shape == (90, 120)
    assert found_any, "expected the moving blob to be detected in at least one frame"


def test_detector_static_clip_has_no_detections(tmp_path):
    clip = tmp_path / "static.mp4"
    write_moving_blob_clip(clip, n_frames=15, width=80, height=60, moving=False)

    detector = VideoDetector(DetectorConfig(warmup_frames=5))
    for frame in iter_video_frames(clip, source_id="t"):
        detections, _ = detector.detect(frame)
        assert detections == ()


def _first_frame(tmp_path, width=200, height=100):
    clip = tmp_path / "one.mp4"
    write_moving_blob_clip(clip, n_frames=2, width=width, height=height, moving=False)
    return next(iter(iter_video_frames(clip, source_id="t")))


def _blobs_mask(width, height, sizes):
    """Binary mask with one square blob per entry in `sizes` (side length, px)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    x = 2
    for side in sizes:
        mask[2 : 2 + side, x : x + side] = 255
        x += side + 3
    return mask


def _run_stats(detector, frame, mask):
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    gray = np.zeros(mask.shape, dtype=np.uint8)
    return detector._stats_to_detections(frame, gray, n, stats, centroids)


def test_candidate_cap_keeps_largest_blobs(tmp_path):
    frame = _first_frame(tmp_path)
    sizes = [3, 4, 5, 6, 7, 8]  # areas 9, 16, 25, 36, 49, 64
    mask = _blobs_mask(200, 100, sizes)
    detector = VideoDetector(DetectorConfig(min_area_px=1, min_area_frac=0.0, max_candidates=3))
    dets = _run_stats(detector, frame, mask)
    assert sorted(d.area_px for d in dets) == [36.0, 49.0, 64.0]


def test_min_area_scales_with_resolution(tmp_path):
    frame = _first_frame(tmp_path)
    mask = _blobs_mask(200, 100, [3, 6])  # areas 9 and 36
    # frac * 200 * 100 = 20 px effective minimum: the 9 px blob is dropped
    detector = VideoDetector(DetectorConfig(min_area_px=1, min_area_frac=20 / (200 * 100)))
    dets = _run_stats(detector, frame, mask)
    assert [d.area_px for d in dets] == [36.0]


def test_detection_contract_fields_are_valid(tmp_path):
    clip = tmp_path / "moving2.mp4"
    write_moving_blob_clip(clip, n_frames=25, width=120, height=90, moving=True)
    detector = VideoDetector(DetectorConfig(warmup_frames=3, min_area_px=4))
    any_det = False
    for frame in iter_video_frames(clip, source_id="t"):
        detections, _ = detector.detect(frame)
        for det in detections:
            any_det = True
            x, y, w, h = det.bbox_xywh_px
            cx, cy = det.centroid_xy_px
            assert x <= cx <= x + w
            assert y <= cy <= y + h
            assert det.area_px > 0
            assert 0.0 <= det.confidence <= 1.0
            assert det.visual_class is None
            assert det.visual_class_confidence is None
    assert any_det


def _otsu_run(tmp_path, otsu_input, **kw):
    clip = tmp_path / f"moving_{otsu_input}.mp4"
    write_moving_blob_clip(clip, n_frames=20, width=120, height=90, moving=True)
    cfg = DetectorConfig(warmup_frames=3, min_area_px=4, otsu_input=otsu_input, **kw)
    detector = VideoDetector(cfg)
    return [detector.detect(f)[1] for f in iter_video_frames(clip, source_id="t")]


def test_otsu_on_difference_image_picks_a_real_threshold(tmp_path):
    """Otsu runs on the graded |frame - background| image and selects a
    threshold from its histogram; on MOG2's 0/255 mask it can only return 0."""
    diff = _otsu_run(tmp_path, "difference", otsu_min_threshold=0.0)
    assert all(s.difference is not None and s.difference.dtype == np.uint8 for s in diff)
    assert max(s.otsu_threshold for s in diff[3:]) > 0.0

    mask = _otsu_run(tmp_path, "mask")
    assert all(s.difference is None for s in mask)
    assert all(s.otsu_threshold == 0.0 for s in mask)


def test_otsu_threshold_never_below_the_noise_floor(tmp_path):
    stages = _otsu_run(tmp_path, "difference", otsu_min_threshold=40.0)
    assert all(s.otsu_threshold >= 40.0 for s in stages)
    for s in stages:  # the binary is the difference image cut at that threshold
        assert not np.any((s.otsu_binary > 0) & (s.difference < s.otsu_threshold))
