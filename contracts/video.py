"""Video contracts (ADR-003, ADR-005): VideoFrame and VideoDetection. Pixels, no truth.

Assumptions:
- [A] Pixel coordinates: origin top-left, x to the right, y down.
- [A] Bounding boxes are (x, y, w, h) in pixels; boxes must lie in the frame
  only when the frame size is known to the consumer, so it is not checked here.
- [A] (ADR-005) `visual_class`/`visual_class_confidence` are the video front end's
  own RGB classifier output (airplane/helicopter/drone/bird), never the KTH
  micro-Doppler classifier (ADR-003 Section 4 still forbids that on video). Both
  fields are optional together: a detection the classifier rejects (e.g. a cloud)
  is dropped by the pipeline before it ever reaches a contract object, so a
  `VideoDetection` that exists either carries no visual class (not yet
  classified / classifier disabled) or a real one with its confidence.
"""

from __future__ import annotations

from typing import final

import numpy as np
from pydantic import Field, model_validator

from contracts._base import Array, ContractModel, VisualClass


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


@final
class VideoDetection(ContractModel):
    frame_idx: int = Field(ge=0)
    t_s: float = Field(ge=0)
    bbox_xywh_px: tuple[float, float, float, float]
    centroid_xy_px: tuple[float, float]
    area_px: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    method_id: str
    visual_class: VisualClass | None = None  # ADR-005: video front end's own RGB classifier
    visual_class_confidence: float | None = Field(default=None, ge=0, le=1)

    def __init_subclass__(cls, **kwargs: object) -> None:
        # ADR-004 amendment (qa-reviewer T-0-04 F-02): see contracts/radar.py RadarFrame.
        raise TypeError(
            "VideoDetection is a truth-firewall boundary (ADR-004) and must not be subclassed"
        )

    @model_validator(mode="after")
    def _check(self) -> VideoDetection:
        x, y, w, h = self.bbox_xywh_px
        if w <= 0 or h <= 0:
            raise ValueError("bbox width and height must be positive")
        cx, cy = self.centroid_xy_px
        if not (x <= cx <= x + w and y <= cy <= y + h):
            raise ValueError("centroid must lie inside the bounding box")
        if (self.visual_class is None) != (self.visual_class_confidence is None):
            raise ValueError("visual_class and visual_class_confidence must be given together")
        return self
