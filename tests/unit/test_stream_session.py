"""Tests for `airews.stream.session.FusedSession` (T-5-05): fusing chain 1
(real video front end) and chain 2 (real radar chain) into one
`StreamMessage` per tick."""

from __future__ import annotations

from pathlib import Path

from airews.stream.session import MODE_LABEL, FusedSession
from airews.stream.video_source import VideoSourceError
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


def test_stage_payload_has_video_and_radar_keys(make_synthetic_clip) -> None:
    path = make_synthetic_clip(n_frames=3, moving=True)
    zone = ZonePolygon(points_xy_px=((0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)))
    session = FusedSession(path, zone, realtime=False, max_fps=30)
    _msg, stages = next(iter(session.run()))
    assert "video" in stages
    assert "radar" in stages
    assert "status" in stages["video"]
    assert "status" in stages["radar"]
