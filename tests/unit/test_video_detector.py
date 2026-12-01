from __future__ import annotations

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
