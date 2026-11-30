"""Video contracts (ADR-003): VideoFrame and VideoDetection. Pixels, no truth.

Assumptions:
- [A] Pixel coordinates: origin top-left, x to the right, y down.
- [A] Bounding boxes are (x, y, w, h) in pixels; boxes must lie in the frame
  only when the frame size is known to the consumer, so it is not checked here.
"""

from __future__ import annotations

import numpy as np
from pydantic import Field, model_validator

from contracts._base import Array, ContractModel


class VideoFrame(ContractModel):
    frame_idx: int = Field(ge=0)
    t_s: float = Field(ge=0)
    image: Array  # (H, W, 3) uint8
    source_id: str
    fps: float = Field(gt=0)
    resolution_wh: tuple[int, int]

    @model_validator(mode="after")
    def _check(self) -> VideoFrame:
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError("image must have shape (H, W, 3)")
        if self.image.dtype != np.uint8:
            raise ValueError("image dtype must be uint8")
        h, w = self.image.shape[:2]
        if self.resolution_wh != (w, h):
            raise ValueError(f"resolution_wh {self.resolution_wh} != image (W, H) {(w, h)}")
        return self


class VideoDetection(ContractModel):
    frame_idx: int = Field(ge=0)
    t_s: float = Field(ge=0)
    bbox_xywh_px: tuple[float, float, float, float]
    centroid_xy_px: tuple[float, float]
    area_px: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    method_id: str

    @model_validator(mode="after")
    def _check(self) -> VideoDetection:
        x, y, w, h = self.bbox_xywh_px
        if w <= 0 or h <= 0:
            raise ValueError("bbox width and height must be positive")
        cx, cy = self.centroid_xy_px
        if not (x <= cx <= x + w and y <= cy <= y + h):
            raise ValueError("centroid must lie inside the bounding box")
        return self
