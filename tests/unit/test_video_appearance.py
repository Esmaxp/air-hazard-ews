"""Tests for the appearance-detector path (ADR-007): frame downscale and
stride in the loader, motion/appearance merging, and final class resolution."""

from __future__ import annotations

from airews.video.appearance import (
    AppearanceCandidate,
    AppearanceDetector,
    is_appearance_detection,
    merge_detections,
)
from airews.video.classifier import ClassifierOutcome
from airews.video.config import AppearanceConfig
from airews.video.loader import iter_video_frames, processing_size
from airews.video.pipeline import _resolve_appearance_class
from contracts import VideoDetection


def _det(x, y, w, h, method="mog2"):
    return VideoDetection(
        frame_idx=0,
        t_s=0.0,
        bbox_xywh_px=(x, y, w, h),
        centroid_xy_px=(x + w / 2, y + h / 2),
        area_px=w * h,
        confidence=0.9,
        method_id=method,
    )


def _cand(label="airplane", score=0.95, box=(100, 100, 200, 50)):
    return AppearanceCandidate(
        detection=_det(*box, method="appearance-coco-test"), coco_label=label, coco_score=score
    )


def test_processing_size_downscales_wide_frames_only():
    assert processing_size(3840, 2160, 1280) == (1280, 720)
    assert processing_size(640, 480, 1280) == (640, 480)
    assert processing_size(3840, 2160, None) == (3840, 2160)


def test_loader_downscale_and_stride_keep_source_timing(make_synthetic_clip):
    path = make_synthetic_clip(width=400, height=300, fps=10.0, n_frames=7, moving=True)
    frames = list(iter_video_frames(path, source_id="t", max_width_px=200, frame_stride=3))
    assert [f.frame_idx for f in frames] == [0, 3, 6]
    assert [round(f.t_s, 6) for f in frames] == [0.0, 0.3, 0.6]
    assert all(f.resolution_wh == (200, 150) for f in frames)
    assert frames[0].image.shape == (150, 200, 3)


def test_motion_blob_inside_appearance_box_is_replaced():
    inside = _det(150, 110, 10, 10)
    outside = _det(500, 400, 10, 10)
    kept, cands = merge_detections((inside, outside), (_cand(),))
    assert kept == (outside,)
    assert len(cands) == 1
    assert is_appearance_detection(cands[0].detection)
    assert not is_appearance_detection(outside)


def test_classifier_decides_when_compatible_with_coco():
    out = ClassifierOutcome("classified", "helicopter", 0.7)
    assert _resolve_appearance_class(_cand("airplane", 0.95), out) == ("helicopter", 0.7)


def test_confident_coco_overrules_contradicting_classifier():
    out = ClassifierOutcome("classified", "drone", 0.6)
    assert _resolve_appearance_class(_cand("airplane", 0.95), out) == ("airplane", 0.95)


def test_weak_coco_does_not_overrule_classifier():
    out = ClassifierOutcome("classified", "drone", 0.6)
    assert _resolve_appearance_class(_cand("airplane", 0.6), out) == ("drone", 0.6)


def test_background_classifier_falls_back_to_coco_and_kite_stays_unclassified():
    bg = ClassifierOutcome("background", None, 0.9)
    assert _resolve_appearance_class(_cand("bird", 0.7), bg) == ("bird", 0.7)
    assert _resolve_appearance_class(_cand("kite", 0.9), bg) == (None, None)


def test_disabled_and_unknown_model_are_unavailable_not_a_crash():
    assert AppearanceDetector(AppearanceConfig(enabled=False)).unavailable_reason == "disabled"
    det = AppearanceDetector(AppearanceConfig(model="nope"))
    assert not det.available
    assert det.unavailable_reason in ("unknown model 'nope'", "torch not installed")
