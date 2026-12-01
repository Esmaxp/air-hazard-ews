"""Shared test-only helpers for `airews.video` unit tests (T-5-00).

Builds tiny synthetic clips with OpenCV so tests never depend on, or
commit, a real video file (CLAUDE.md rule 8 / T-5-00 constraints). Not
production code; not imported by `src/airews`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def write_moving_blob_clip(
    path: Path,
    *,
    n_frames: int = 40,
    width: int = 160,
    height: int = 120,
    fps: float = 20.0,
    pan: bool = False,
    moving: bool = True,
) -> None:
    """Write a small synthetic clip: a bright blob on a dark background.

    `moving=True`: the blob moves diagonally frame to frame (detectable
    target). `moving=False`: a fully static scene (nothing to detect, used
    for the "no target found" case). `pan=True`: adds a few ORB-friendly
    static texture marks plus a slow horizontal shift of those marks, to
    exercise ego-motion compensation without being so textureless that ORB
    finds nothing.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    rng = np.random.default_rng(0)
    try:
        for i in range(n_frames):
            frame = np.full((height, width, 3), 60, dtype=np.uint8)
            if pan:
                shift = i % 7
                for k in range(0, width, 20):
                    x = (k + shift) % width
                    cv2.line(frame, (x, 0), (x, height), (90, 90, 90), 1)
                for k in range(0, height, 15):
                    cv2.line(frame, (0, k), (width, k), (75, 75, 75), 1)
            noise = rng.normal(0, 3, size=frame.shape)
            frame = np.clip(frame.astype(np.float64) + noise, 0, 255).astype(np.uint8)
            if moving:
                cx = 10 + int(i * 3.0) % (width - 20)
                cy = 15 + int(i * 1.2) % (height - 20)
                cv2.circle(frame, (cx, cy), 4, (220, 220, 220), -1)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def write_unreadable_file(path: Path) -> None:
    path.write_bytes(b"not a video file at all")
