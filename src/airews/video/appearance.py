"""Appearance-based detector: the second detection path of the video front end (ADR-007).

The classical chain (`detector.py`: background subtraction -> Otsu ->
morphology -> CCL) finds what *moves* in the image. It is blind to a target
the camera follows: a chase-camera airplane sits still in the frame and the
background subtractor absorbs it, while the clouds behind it are what moves.
This module finds objects by how they *look*, with a COCO-pretrained
torchvision Faster R-CNN (MobileNetV3 backbone; BSD-3 code, weights trained
on COCO. **Never Ultralytics**).

[A] Only COCO categories in `AppearanceConfig.coco_labels` are kept (default
airplane, bird, kite: COCO has no drone class and small drones often score as
kite). The COCO label is only a candidate hint; the project's own visual
classifier (`classifier.py`) still decides the final `VisualClass`, see
`pipeline.py`.

[A] torch/torchvision are imported lazily, as in `classifier.py`. If they or
the pretrained weights are unavailable, the detector reports
`unavailable_reason` and the pipeline runs on the classical chain alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from airews.video.config import AppearanceConfig
from contracts import VideoDetection, VideoFrame

APPEARANCE_METHOD_PREFIX = "appearance-coco"


@dataclass(frozen=True)
class AppearanceCandidate:
    detection: VideoDetection
    coco_label: str
    coco_score: float


class AppearanceDetector:
    def __init__(self, config: AppearanceConfig | None = None) -> None:
        self._config = config or AppearanceConfig()
        self._model = None
        self._categories: list[str] = []
        self._available = False
        self._unavailable_reason: str | None = "disabled"
        self._method_id = f"{APPEARANCE_METHOD_PREFIX}-{self._config.model}"
        if self._config.enabled:
            self._try_load()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    @property
    def method_id(self) -> str:
        return self._method_id

    def _try_load(self) -> None:
        try:
            import torchvision.models.detection as det
        except ImportError:
            self._unavailable_reason = "torch not installed"
            return
        builders = {
            "fasterrcnn_mobilenet_v3_large_320_fpn": (
                det.fasterrcnn_mobilenet_v3_large_320_fpn,
                det.FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT,
            ),
            "fasterrcnn_mobilenet_v3_large_fpn": (
                det.fasterrcnn_mobilenet_v3_large_fpn,
                det.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
            ),
        }
        if self._config.model not in builders:
            self._unavailable_reason = f"unknown model '{self._config.model}'"
            return
        build, weights = builders[self._config.model]
        try:
            # First use downloads the pretrained weights into the torch cache.
            model = build(weights=weights)
        except Exception as exc:  # noqa: BLE001 - no network / bad cache: degrade, never crash
            self._unavailable_reason = f"weights unavailable: {exc}"
            return
        model.eval()
        model.to(self._config.device)
        self._model = model
        self._categories = list(weights.meta["categories"])
        self._available = True
        self._unavailable_reason = None

    def detect(self, frame: VideoFrame) -> tuple[AppearanceCandidate, ...]:
        """Detect candidate objects in one RGB frame. Never raises."""
        if not self._available or self._model is None:
            return ()
        import torch

        image = np.array(frame.image, copy=True)  # writable copy for torch.from_numpy
        tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        try:
            with torch.no_grad():
                out = self._model([tensor.to(self._config.device)])[0]
        except Exception:  # noqa: BLE001 - one bad frame must not stop the stream
            return ()

        keep = set(self._config.coco_labels)
        h_img, w_img = image.shape[:2]
        results = []
        for box, label, score in zip(
            out["boxes"].cpu().numpy(), out["labels"].cpu().numpy(), out["scores"].cpu().numpy(),
            strict=True,
        ):
            name = self._categories[int(label)]
            if name not in keep or float(score) < self._config.score_threshold:
                continue
            x0, y0 = max(0.0, float(box[0])), max(0.0, float(box[1]))
            x1, y1 = min(float(w_img), float(box[2])), min(float(h_img), float(box[3]))
            w, h = x1 - x0, y1 - y0
            if w < 1 or h < 1:
                continue
            results.append(
                AppearanceCandidate(
                    detection=VideoDetection(
                        frame_idx=frame.frame_idx,
                        t_s=frame.t_s,
                        bbox_xywh_px=(x0, y0, w, h),
                        centroid_xy_px=(x0 + w / 2, y0 + h / 2),
                        area_px=w * h,
                        confidence=float(score),
                        method_id=self._method_id,
                    ),
                    coco_label=name,
                    coco_score=float(score),
                )
            )
        return tuple(results)


def is_appearance_detection(det: VideoDetection) -> bool:
    return det.method_id.startswith(APPEARANCE_METHOD_PREFIX)


def merge_detections(
    motion: tuple[VideoDetection, ...], appearance: tuple[AppearanceCandidate, ...]
) -> tuple[tuple[VideoDetection, ...], tuple[AppearanceCandidate, ...]]:
    """Drop motion blobs that lie inside an appearance box.

    [A] A motion blob whose centroid falls inside an appearance box is part of
    the same object (e.g. a wing edge); the appearance box covers the whole
    object and replaces it. Motion blobs elsewhere are kept: small, distant,
    moving targets are what the classical chain is best at.
    """
    if not appearance:
        return motion, appearance
    kept = []
    for det in motion:
        cx, cy = det.centroid_xy_px
        inside = False
        for cand in appearance:
            x, y, w, h = cand.detection.bbox_xywh_px
            if x <= cx <= x + w and y <= cy <= y + h:
                inside = True
                break
        if not inside:
            kept.append(det)
    return tuple(kept), appearance
