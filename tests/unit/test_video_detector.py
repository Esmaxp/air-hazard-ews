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
    # merge_gap_frac=0.0: this test is about the candidate cap, and its blobs sit 3 px
    # apart, a gap the real pipeline's closing (close_ksize=7) already bridges.
    detector = VideoDetector(
        DetectorConfig(min_area_px=1, min_area_frac=0.0, max_candidates=3, merge_gap_frac=0.0)
    )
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


def test_context_window_matches_training_crop_geometry():
    """Inference crops must use the same geometry as the Halmstad training
    crops (airews.data.halmstad.square_crop_window)."""
    from airews.data.halmstad import Box, square_crop_window
    from airews.video.detector import square_context_window

    cases = [
        ((100.0, 50.0, 12.0, 8.0), (1280, 720)),
        ((5.0, 3.0, 40.0, 90.0), (640, 512)),
        ((1260.0, 700.0, 30.0, 30.0), (1280, 720)),
        ((300.0, 200.0, 600.0, 500.0), (1280, 720)),
    ]
    for (x, y, w, h), wh in cases:
        expected = square_crop_window(Box("bird", x, y, w, h), wh, context=1.5, min_side_px=32)
        assert square_context_window((x, y, w, h), wh, context=1.5, min_side_px=32) == expected


def test_context_crop_is_square_and_contains_the_box():
    frame_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    from contracts import VideoFrame

    frame = VideoFrame(frame_idx=0, t_s=0.0, image=frame_img, source_id="t", fps=25.0,
                       resolution_wh=(1280, 720))
    crop = VideoDetector.crop_rgb_for_classifier(frame, (100, 100, 10, 20), context=1.5)
    assert crop.shape[0] == crop.shape[1] == 32  # max(32, 1.5 * 20)
    tight = VideoDetector.crop_rgb_for_classifier(frame, (100, 100, 10, 20))
    assert tight.shape[:2] == (20, 10)


def _fragmented_airliner_mask(width=400, height=200):
    """One physical object split into three blobs: fuselage plus two wing tips."""
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[90:110, 100:220] = 255  # fuselage, 120 x 20
    mask[60:80, 140:160] = 255  # left wing tip, a 10 px gap above (separate component)
    mask[114:130, 150:170] = 255  # right wing tip, a 4 px gap below (separate component)
    return mask


def test_fragments_of_one_object_become_one_detection(tmp_path):
    frame = _first_frame(tmp_path, width=400, height=200)
    mask = _fragmented_airliner_mask()
    cfg = DetectorConfig(min_area_px=1, min_area_frac=0.0, merge_gap_frac=0.35)
    dets = _run_stats(VideoDetector(cfg), frame, mask)
    assert len(dets) == 1, "fragments of one airliner must not become separate objects"
    x, y, w, h = dets[0].bbox_xywh_px
    assert (x, y) == (100.0, 60.0)
    assert (x + w, y + h) == (220.0, 130.0)
    assert dets[0].area_px == float(np.count_nonzero(mask))


def test_grouping_can_be_switched_off(tmp_path):
    frame = _first_frame(tmp_path, width=400, height=200)
    mask = _fragmented_airliner_mask()
    off = VideoDetector(DetectorConfig(min_area_px=1, min_area_frac=0.0, merge_gap_frac=0.0))
    assert len(_run_stats(off, frame, mask)) == 3


def test_distant_blobs_are_not_grouped(tmp_path):
    frame = _first_frame(tmp_path, width=400, height=200)
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[90:110, 20:80] = 255
    mask[90:110, 300:360] = 255  # 220 px away, far beyond 0.35 x a 63 px diagonal
    cfg = DetectorConfig(min_area_px=1, min_area_frac=0.0, merge_gap_frac=0.35)
    dets = _run_stats(VideoDetector(cfg), frame, mask)
    assert len(dets) == 2


def test_grouping_never_rejects_a_blob_the_filters_kept(tmp_path):
    """Grouping only merges: total area is conserved, so nothing new is dropped."""
    frame = _first_frame(tmp_path, width=400, height=200)
    mask = _fragmented_airliner_mask()
    on = VideoDetector(DetectorConfig(min_area_px=1, min_area_frac=0.0, merge_gap_frac=0.35))
    off = VideoDetector(DetectorConfig(min_area_px=1, min_area_frac=0.0, merge_gap_frac=0.0))
    assert sum(d.area_px for d in _run_stats(on, frame, mask)) == sum(
        d.area_px for d in _run_stats(off, frame, mask)
    )
