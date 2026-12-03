"""Tests for `airews.stream.session.FusedSession` (T-5-05): fusing chain 1
(real video front end) and chain 2 (real radar chain) into one
`StreamMessage` per tick."""

from __future__ import annotations

from pathlib import Path

from airews.stream.session import MODE_LABEL, FusedSession
from airews.stream.zone import ZonePolygon


def test_fused_message_has_both_video_and_radar_fields(make_synthetic_clip) -> None:
    path = make_synthetic_clip(width=80, height=60, fps=10.0, n_frames=5, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(path, zone, seed=0, max_fps=30, realtime=False)
    messages = list(session.run())
    assert len(messages) == 5
    message, stages = messages[0]
    assert message.mode == "video"
    assert message.video_frame is not None
    assert message.frame is not None
    assert message.truth_overlay is None
    assert message.source_labels["mode"] == MODE_LABEL
    assert "video" in stages and "radar" in stages


def test_frame_idx_and_t_s_strictly_increase(make_synthetic_clip) -> None:
    path = make_synthetic_clip(fps=10.0, n_frames=6, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(path, zone, realtime=False, max_fps=30)
    messages = [m for m, _s in session.run()]
    t_values = [m.t_s for m in messages]
    assert t_values == sorted(t_values)
    assert len(set(t_values)) == len(t_values)


def test_max_width_px_downsamples_the_wire_frame(make_synthetic_clip) -> None:
    path = make_synthetic_clip(width=400, height=300, n_frames=2, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (400.0, 0.0), (400.0, 300.0), (0.0, 300.0)))
    session = FusedSession(path, zone, realtime=False, max_fps=30, max_width_px=100)
    message, _stages = next(iter(session.run()))
    assert message.video_frame.resolution_wh[0] == 100


def test_mp4_recording_is_written_and_nonempty(make_synthetic_clip, tmp_path: Path) -> None:
    path = make_synthetic_clip(n_frames=4, moving=True)
    record_path = tmp_path / "recording.mp4"
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(
        path, zone, realtime=False, max_fps=30, record_mp4_path=record_path
    )
    list(session.run())
    assert record_path.exists()
    assert record_path.stat().st_size > 0


def test_classifier_status_reflects_real_availability(make_synthetic_clip, tmp_path) -> None:
    path = make_synthetic_clip(n_frames=2, moving=True)
    session = FusedSession(
        path, realtime=False, max_fps=30, classifier_weights=tmp_path / "missing.pth"
    )
    message, stages = next(iter(session.run()))
    assert stages["classifier"]["available"] is False
    assert stages["classifier"]["reason"] in ("weights missing", "torch not installed")
    assert message.source_labels["classifier"].startswith("not loaded (")


def test_stage_payload_has_video_and_radar_keys(make_synthetic_clip) -> None:
    path = make_synthetic_clip(n_frames=3, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(path, zone, realtime=False, max_fps=30)
    _msg, stages = next(iter(session.run()))
    assert "video" in stages
    assert "radar" in stages
    assert "status" in stages["video"]
    assert "status" in stages["radar"]


def test_stage_payload_has_tracks_and_risk_channels(make_synthetic_clip) -> None:
    path = make_synthetic_clip(n_frames=3, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(path, zone, realtime=False, max_fps=30)
    msg, stages = next(iter(session.run()))
    assert isinstance(stages["video_tracks"], list)
    assert isinstance(stages["risk"], list)
    assert "classifier" in msg.source_labels


def _det(cx: float, cy: float, t_s: float = 1.0):
    from contracts.video import VideoDetection

    return VideoDetection(
        frame_idx=1,
        t_s=t_s,
        bbox_xywh_px=(cx - 5.0, cy - 5.0, 10.0, 10.0),
        centroid_xy_px=(cx, cy),
        area_px=100.0,
        confidence=1.0,
        method_id="test",
    )


def _traj(track_id: int, pos: tuple[float, float], t_s: float, n: int = 3):
    from airews.video.trajectory import TrackTrajectory

    return TrackTrajectory(
        track_id=track_id,
        status="confirmed",
        positions_px=tuple([pos] * n),
        timestamps_s=tuple(t_s - 0.1 * (n - 1 - i) for i in range(n)),
        visual_class=None,
        visual_class_confidence=None,
    )


def test_tracks_pair_with_nearest_detection_of_this_frame() -> None:
    from airews.stream.session import _match_tracks_to_detections

    dets = (_det(10.0, 10.0), _det(100.0, 100.0))
    trajs = (_traj(1, (101.0, 99.0), 1.0), _traj(2, (12.0, 11.0), 1.0), _traj(3, (10.0, 10.0), 0.5))
    matched = _match_tracks_to_detections(trajs, dets, 1.0)
    assert matched[1] is dets[1]
    assert matched[2] is dets[0]
    assert 3 not in matched  # not updated this frame


def test_primary_track_is_longest_tracked() -> None:
    from airews.stream.session import _primary_track

    trajs = (_traj(1, (0.0, 0.0), 1.0, n=3), _traj(2, (0.0, 0.0), 1.0, n=7))
    assert _primary_track(trajs).track_id == 2
    assert _primary_track(()) is None


def test_range_unknown_when_the_tracked_class_is_not_reliable(tmp_path: Path) -> None:
    """No classifier -> class None -> no range is invented: the radar chain gets no
    observation, the label says so, and the alert is left to the image-plane zone."""
    from airews.stream.session import RANGE_OK, RANGE_UNKNOWN
    from tests.unit._video_test_helpers import write_moving_blob_clip

    path = tmp_path / "moving.mp4"
    write_moving_blob_clip(path, n_frames=40, width=160, height=120, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (160.0, 0.0), (160.0, 120.0), (0.0, 120.0)))
    session = FusedSession(
        path, zone, seed=0, max_fps=30, realtime=False, classifier_weights=None
    )
    msgs = [m for m, _ in session.run()]
    statuses = {m.source_labels["range_estimate"] for m in msgs}
    assert RANGE_UNKNOWN in statuses, "a confirmed, unclassified track must be flagged"
    for m in msgs:
        if m.source_labels["range_estimate"] == RANGE_UNKNOWN:
            assert len(m.tracks) == 0, "no radar track may exist for a range we did not estimate"
    assert RANGE_OK in statuses, "control: before any track exists the range is not 'unknown'"
