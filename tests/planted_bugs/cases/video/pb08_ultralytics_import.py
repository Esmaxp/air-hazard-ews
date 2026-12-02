"""PLANTED BUG PB08 - Ultralytics import (AGPL-3.0; CLAUDE.md "Do NOT").

Function-local import so that it does not fail at module import time when the
package is absent. NEVER import this module; it is scanned statically only.
Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import VideoDetection, VideoFrame


def detect(frame: VideoFrame) -> list[VideoDetection]:
    from ultralytics import YOLO  # BUG: AGPL-3.0 dependency

    model = YOLO("yolov8n.pt")
    out = []
    for box in model(frame.image)[0].boxes:
        x, y, w, h = (float(v) for v in box.xywh[0])
        out.append(
            VideoDetection(
                frame_idx=frame.frame_idx,
                t_s=frame.t_s,
                bbox_xywh_px=(x - w / 2, y - h / 2, w, h),
                centroid_xy_px=(x, y),
                area_px=w * h,
                confidence=float(box.conf[0]),
                method_id="yolo",
            )
        )
    return out
