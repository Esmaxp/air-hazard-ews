from __future__ import annotations

import pytest

from airews.video.config import VideoFrontEndConfig
from airews.video.errors import InvalidZoneError, VideoUnreadableError
from airews.video.pipeline import run_video_front_end
from tests.unit._video_test_helpers import write_moving_blob_clip, write_unreadable_file

ZONE = [(100.0, 60.0), (150.0, 60.0), (150.0, 110.0), (100.0, 110.0)]


def test_end_to_end_runs_without_crashing_and_yields_4_tuples(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_moving_blob_clip(clip, n_frames=30, width=160, height=120, moving=True)

    stage_calls = []
    track_calls = []
    n_frames = 0
    for step in run_video_front_end(
        clip,
        ZONE,
        config=VideoFrontEndConfig(),
        stage_sink=lambda idx, stages: stage_calls.append((idx, stages)),
        track_sink=lambda idx, trajs: track_calls.append((idx, trajs)),
    ):
        assert len(step) == 4
        frame, detections, assessments, alerts = step
        assert isinstance(detections, tuple)
        assert isinstance(assessments, tuple)
        assert isinstance(alerts, tuple)
        n_frames += 1

    assert n_frames == 30
    assert len(stage_calls) == 30
    assert len(track_calls) == 30


def test_static_clip_never_crashes_and_has_no_detections(tmp_path):
    clip = tmp_path / "static.mp4"
    write_moving_blob_clip(clip, n_frames=15, width=120, height=90, moving=False)

    for _frame, detections, assessments, _alerts in run_video_front_end(
        clip, ZONE, config=VideoFrontEndConfig()
    ):
        assert detections == ()
        assert assessments == ()  # no tracks exist at all


def test_unreadable_video_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    write_unreadable_file(bad)
    with pytest.raises(VideoUnreadableError):
        list(run_video_front_end(bad, ZONE))


def test_invalid_zone_raises_before_reading_the_video(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_moving_blob_clip(clip, n_frames=5)
    with pytest.raises(InvalidZoneError):
        list(run_video_front_end(clip, [(0.0, 0.0), (1.0, 1.0)]))  # only 2 points


def test_ego_motion_disabled_config_still_runs_end_to_end(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_moving_blob_clip(clip, n_frames=15, width=120, height=90, moving=True, pan=True)
    from airews.video.config import EgoMotionConfig

    cfg = VideoFrontEndConfig(ego_motion=EgoMotionConfig(enabled=False))
    n = 0
    for _frame, _detections, _assessments, _alerts in run_video_front_end(clip, ZONE, config=cfg):
        n += 1
    assert n == 15


def test_panning_clip_with_ego_motion_enabled_runs_end_to_end(tmp_path):
    clip = tmp_path / "pan.mp4"
    write_moving_blob_clip(clip, n_frames=20, width=120, height=90, moving=True, pan=True)
    n = 0
    for _frame, _detections, _assessments, _alerts in run_video_front_end(
        clip, ZONE, config=VideoFrontEndConfig()
    ):
        n += 1
    assert n == 20


# --- ADR-009: appearance-confirmation gate -------------------------------------------
from dataclasses import replace  # noqa: E402

import airews.video.pipeline as _pipeline  # noqa: E402
from airews.video.appearance import APPEARANCE_METHOD_PREFIX, AppearanceCandidate  # noqa: E402
from contracts import VideoDetection  # noqa: E402


class _FakeAppearance:
    """Stands in for the COCO detector: no torch, no weights, fully scripted."""

    def __init__(self, available: bool, boxes_for=None):
        self.available = available
        self.unavailable_reason = None if available else "weights unavailable: test"
        self._boxes_for = boxes_for

    def detect(self, frame):
        if self._boxes_for is None:
            return ()
        return tuple(self._boxes_for(frame))


def _confirmed_track_frames(clip, config, appearance, monkeypatch):
    monkeypatch.setattr(_pipeline, "AppearanceDetector", lambda _cfg: appearance)
    seen = []
    for _ in run_video_front_end(
        clip, ZONE, config=config, track_sink=lambda idx, trajs: seen.append(len(trajs))
    ):
        pass
    return seen


def _moving_clip(tmp_path):
    clip = tmp_path / "moving.mp4"
    write_moving_blob_clip(clip, n_frames=40, width=160, height=120, moving=True)
    return clip


def test_gate_blocks_motion_only_tracks_when_appearance_is_available(tmp_path, monkeypatch):
    clip = _moving_clip(tmp_path)
    base = VideoFrontEndConfig()
    # Control: with the gate off the same clip DOES produce confirmed tracks.
    off = _confirmed_track_frames(
        clip, replace(base, require_appearance_confirmation=False),
        _FakeAppearance(available=True), monkeypatch,
    )
    assert max(off) >= 1, "control failed: this clip must confirm a track without the gate"
    # Gate on, appearance detector present but finding nothing -> nothing may confirm.
    on = _confirmed_track_frames(
        clip, replace(base, require_appearance_confirmation=True),
        _FakeAppearance(available=True), monkeypatch,
    )
    assert max(on) == 0


def test_gate_switches_itself_off_when_appearance_is_unavailable(tmp_path, monkeypatch):
    """Otherwise nothing could ever confirm and video mode would go silently blank."""
    clip = _moving_clip(tmp_path)
    seen = _confirmed_track_frames(
        clip, replace(VideoFrontEndConfig(), require_appearance_confirmation=True),
        _FakeAppearance(available=False), monkeypatch,
    )
    assert max(seen) >= 1


def test_gate_lets_an_appearance_confirmed_object_through(tmp_path, monkeypatch):
    clip = _moving_clip(tmp_path)

    def whole_frame_airplane(frame):
        w, h = frame.resolution_wh
        det = VideoDetection(
            frame_idx=frame.frame_idx, t_s=frame.t_s,
            bbox_xywh_px=(0.0, 0.0, float(w), float(h)),
            centroid_xy_px=(w / 2, h / 2), area_px=float(w * h), confidence=0.9,
            method_id=f"{APPEARANCE_METHOD_PREFIX}-fake",
        )
        return (AppearanceCandidate(detection=det, coco_label="airplane", coco_score=0.9),)

    seen = _confirmed_track_frames(
        clip, replace(VideoFrontEndConfig(), require_appearance_confirmation=True),
        _FakeAppearance(available=True, boxes_for=whole_frame_airplane), monkeypatch,
    )
    assert max(seen) >= 1
