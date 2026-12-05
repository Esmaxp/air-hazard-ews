"""Local video file reader for video-mode demo sessions (ADR-001 Section 4.4:
a video is read from a local path at runtime only; it is never uploaded,
copied, cached or committed by this module).

Assumptions:
- [A] Frames are decoded by OpenCV (`cv2.VideoCapture`) and converted from
  BGR to RGB because `VideoFrame.image` and this package's wire format
  assume RGB order.
- [A] `t_s` for a frame is `frame_idx / fps` using the file's reported fps;
  if a container reports fps <= 0 (observed with some webm/mkv files), a
  fallback of 25.0 fps [A] is used and recorded in
  `VideoSourceInfo.fps_is_fallback`.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FALLBACK_FPS = 25.0


class VideoSourceError(RuntimeError):
    """Raised when a local video path cannot be opened or read; callers turn
    this into a `{"type": "error"}` WebSocket message instead of a crash
    (ROADMAP 6.6: "clear failure messages ... the pipeline never crashes")."""


@dataclass(frozen=True)
class VideoSourceInfo:
    path: str
    fps: float
    resolution_wh: tuple[int, int]
    frame_count: int | None  # None if the container does not report it
    fps_is_fallback: bool


class VideoSource:
    """Opens one local video file and yields `(image_rgb, frame_idx, t_s)`.

    Never writes, copies or caches the input file; only `cv2.VideoCapture`
    reads it directly from `path`. Call `close()` (or use as a context
    manager) to release the OS handle promptly.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if not self._path.is_file():
            raise VideoSourceError(f"video file not found: {self._path}")
        self._cap = cv2.VideoCapture(str(self._path))
        if not self._cap.isOpened():
            self._cap.release()
            raise VideoSourceError(
                f"could not open video (unsupported or corrupt file?): {self._path}"
            )
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps_is_fallback = fps <= 0.0
        if fps_is_fallback:
            fps = FALLBACK_FPS
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            self._cap.release()
            raise VideoSourceError(f"video reports an invalid resolution ({w}x{h}): {self._path}")
        count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.info = VideoSourceInfo(
            path=str(self._path),
            fps=fps,
            resolution_wh=(w, h),
            frame_count=count if count > 0 else None,
            fps_is_fallback=fps_is_fallback,
        )

    def frames(self, stride: int = 1) -> Iterator[tuple[np.ndarray, int, float]]:
        """Yield every `stride`-th frame as (RGB, source frame index, source time).

        Skipped frames are advanced with `grab()`, which does not decode the picture into a
        numpy array or convert its colour. Measured per skipped frame on this machine: 0.1-0.2
        ms against 4.2 ms for a 720p `read()` + `cvtColor` and 35.8 ms for a 3840x2160 one. The
        frames that ARE yielded are decoded exactly as before, so nothing downstream changes.
        """
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        idx = 0
        while True:
            ok, bgr = self._cap.read()
            if not ok:
                return
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yield np.ascontiguousarray(rgb), idx, idx / self.info.fps
            idx += 1
            for _ in range(stride - 1):
                if not self._cap.grab():
                    return
                idx += 1

    def frame_at(self, frame_idx: int) -> tuple[np.ndarray, int]:
        """One frame by source index, as (RGB, the index actually decoded).

        Seeking by frame is **approximate** on some codecs: `CAP_PROP_POS_FRAMES` lands on a
        keyframe-bounded position, so the frame returned may not be the one asked for. The
        index OpenCV reports after the read is therefore returned alongside the image, because
        a hand-drawn label must record the frame it was drawn on and not the one requested.
        """
        if frame_idx < 0:
            raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
        ok, bgr = self._cap.read()
        if not ok:
            raise VideoSourceError(
                f"could not read frame {frame_idx} of {self._path} "
                f"(the file reports {self.info.frame_count} frames)"
            )
        # POS_FRAMES is the index of the NEXT frame after a successful read.
        landed = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb), max(0, landed)

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def jpeg_b64(image_rgb: np.ndarray, quality: int = 80) -> str:
    """RGB array -> base64 JPEG, the wire format every panel in this demo uses."""
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def compute_display_size(width_px: int, height_px: int, max_width_px: int) -> tuple[int, int]:
    """Aspect-preserving display size if `width_px` exceeds `max_width_px`."""
    if width_px <= max_width_px:
        return width_px, height_px
    scale = max_width_px / width_px
    return max_width_px, max(1, round(height_px * scale))


def resize_for_wire(image: np.ndarray, max_width_px: int) -> np.ndarray:
    """Aspect-preserving downsize if `image` is wider than `max_width_px`."""
    h, w = image.shape[:2]
    dw, dh = compute_display_size(w, h, max_width_px)
    if (dw, dh) == (w, h):
        return image
    resized = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized)
