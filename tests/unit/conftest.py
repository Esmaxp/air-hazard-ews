"""Shared pytest fixtures for `tests/unit/`.

`demo-web`'s stream tests need a tiny local video file to exercise
`VideoSource`/`FusedSession`/the WebSocket app against. These clips are
generated at test time with `cv2.VideoWriter` -- purely synthetic, never an
instructor-supplied or otherwise real video (ADR-001 Section 4.4) -- and are
written to pytest's own `tmp_path`, so nothing is ever committed.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def make_synthetic_clip(tmp_path: Path) -> Callable[..., Path]:
    def _make(
        name: str = "clip.mp4",
        *,
        width: int = 80,
        height: int = 60,
        fps: float = 10.0,
        n_frames: int = 10,
        moving: bool = False,
    ) -> Path:
        path = tmp_path / name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        for i in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            if moving:
                x = int((i / max(n_frames - 1, 1)) * (width - 10))
                frame[:, x : x + 10] = (0, 255, 0)
            writer.write(frame)
        writer.release()
        return path

    return _make
