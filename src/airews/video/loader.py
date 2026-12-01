"""Video file -> `VideoFrame` stream.

[A] Fixed-camera mode only (2026-11-30 owner amendment, ROADMAP 11.1/15.2):
no ego-motion compensation and no pixel-to-ENU conversion happen anywhere in
this package. If the camera pans, zooms or shakes, the background-subtraction
detector downstream will produce spurious detections; that is a documented
limitation, not a bug (see `docs/handoffs/T-5-00.md`).

[A] Frames are converted to RGB (`contracts.video.VideoFrame.image` is
(H, W, 3) uint8); OpenCV decodes BGR internally, so every frame is
`cv2.cvtColor(..., COLOR_BGR2RGB)` before it is wrapped in a `VideoFrame`.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from airews.video.errors import EmptyVideoError, VideoUnreadableError
from contracts import VideoFrame


def processing_size(width_px: int, height_px: int, max_width_px: int | None) -> tuple[int, int]:
    """Frame size after the optional downscale (aspect kept, never upscaled)."""
    if max_width_px is None or width_px <= max_width_px:
        return width_px, height_px
    scale = max_width_px / width_px
    return max_width_px, max(1, round(height_px * scale))


def iter_video_frames(
    video_path: str | Path,
    *,
    source_id: str,
    max_width_px: int | None = None,
    frame_stride: int = 1,
) -> Iterator[VideoFrame]:
    """Yield `VideoFrame`s from a video file, in order, starting at `frame_idx=0`.

    `max_width_px`: if set, wider frames are downscaled (INTER_AREA) to this
    width before being wrapped; `resolution_wh` reports the downscaled size.
    `frame_stride`: yield every Nth frame only (the others are grabbed but
    not decoded). `frame_idx` and `t_s` keep the source numbering, so
    `t_s = frame_idx / fps` stays true.

    Raises:
        VideoUnreadableError: the file cannot be opened/decoded at all.
        EmptyVideoError: the file opens but yields zero frames.

    [A] `t_s` is derived from `frame_idx / fps` using the container's reported
    fps (falls back to 25.0 fps [A] if OpenCV reports a non-positive value,
    which happens for some malformed containers).
    """
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoUnreadableError(str(path))

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0  # [A] fallback for containers with no/garbage fps metadata

    stride = max(1, int(frame_stride))
    frame_idx = 0
    yielded = 0
    try:
        while True:
            if frame_idx % stride != 0:
                if not cap.grab():  # skip without decoding
                    break
                frame_idx += 1
                continue
            ok, frame_bgr = cap.read()
            if not ok:
                break
            yielded += 1
            h0, w0 = frame_bgr.shape[:2]
            pw, ph = processing_size(w0, h0, max_width_px)
            if (pw, ph) != (w0, h0):
                frame_bgr = cv2.resize(frame_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]
            yield VideoFrame(
                frame_idx=frame_idx,
                t_s=frame_idx / fps,
                image=np.ascontiguousarray(frame_rgb),
                source_id=source_id,
                fps=float(fps),
                resolution_wh=(w, h),
            )
            frame_idx += 1
    finally:
        cap.release()

    if yielded == 0:
        raise EmptyVideoError(str(path))
