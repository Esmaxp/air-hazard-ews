"""Tests for `airews.stream.video_source`."""

from __future__ import annotations

import numpy as np
import pytest

from airews.stream.video_source import VideoSource, VideoSourceError, compute_display_size


def test_open_nonexistent_raises():
    with pytest.raises(VideoSourceError, match="not found"):
        VideoSource("/nonexistent/path/video.mp4")


def test_read_synthetic_clip(make_synthetic_clip):
    path = make_synthetic_clip(width=80, height=60, fps=10.0, n_frames=5)
    with VideoSource(path) as source:
        assert source.info.resolution_wh == (80, 60)
        frames = list(source.frames())
        assert len(frames) == 5
        for image, _idx, _t_s in frames:
            assert isinstance(image, np.ndarray)
            assert image.shape == (60, 80, 3)
            assert image.dtype == np.uint8


def test_compute_display_size_no_downscale():
    assert compute_display_size(640, 480, 960) == (640, 480)


def test_compute_display_size_downscale():
    w, h = compute_display_size(1920, 1080, 960)
    assert w == 960
    assert h == 540
