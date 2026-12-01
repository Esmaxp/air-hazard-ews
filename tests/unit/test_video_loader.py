from __future__ import annotations

import pytest

from airews.video.errors import VideoFrontEndError, VideoUnreadableError
from airews.video.loader import iter_video_frames
from tests.unit._video_test_helpers import write_moving_blob_clip, write_unreadable_file


def test_iter_video_frames_shapes(tmp_path):
    clip = tmp_path / "clip.mp4"
    write_moving_blob_clip(clip, n_frames=10, width=64, height=48, fps=15.0)

    frames = list(iter_video_frames(clip, source_id="t"))
    assert len(frames) == 10
    for i, f in enumerate(frames):
        assert f.frame_idx == i
        assert f.resolution_wh == (64, 48)
        assert f.image.shape == (48, 64, 3)
        assert f.image.dtype.name == "uint8"
        assert f.source_id == "t"
        assert f.fps > 0


def test_unreadable_file_raises_clear_error(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    write_unreadable_file(bad)
    with pytest.raises(VideoUnreadableError) as exc_info:
        list(iter_video_frames(bad, source_id="t"))
    assert isinstance(exc_info.value, VideoFrontEndError)
    assert "not_a_video.mp4" in str(exc_info.value)


def test_missing_file_raises_clear_error(tmp_path):
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoUnreadableError):
        list(iter_video_frames(missing, source_id="t"))
