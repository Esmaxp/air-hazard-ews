"""Classical video detector: background subtraction -> Otsu -> morphology -> CCL.

Chain (ADR-003 Section 1 steps 3-7 / ADR-005 Section 1-2):

    gray frame (optionally ego-motion aligned, see `ego_motion.py`)
    -> MOG2 background subtraction (or frame differencing)
    -> Otsu threshold (binarize the foreground response)
    -> morphological opening (remove speckle)
    -> morphological closing (join a split target)
    -> connected-component labelling, size/aspect filter
    -> `VideoDetection` per surviving component

Every intermediate array is returned as a `DetectionStages` so `demo-web`
can show the stage images (mission of the signal-processing knowledge pack).

[A] Assumptions: sky (mostly static, low-texture) background; a single
small visible target per frame is the expected case, but the detector does
not assume there is exactly one -- it returns zero, one or several
`VideoDetection`s per frame; resolution and frame rate are whatever the
input video provides, there is no internal resize. Ego-motion compensation
(ADR-005) is the caller's (`pipeline.py`'s) responsibility: this detector
only knows about a plain grayscale image per frame and does not care
whether it was warped first.
"""

from __future__ import annotations

import cv2
import numpy as np

from airews.video.config import DetectorConfig
from airews.video.stages import DetectionStages
from contracts import VideoFrame


def _box_gap(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    """Euclidean gap between two (x, y, w, h, ...) boxes; 0.0 when they touch or overlap."""
    dx = max(0, max(a[0], b[0]) - min(a[0] + a[2], b[0] + b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[1] + a[3], b[1] + b[3]))
    return float(np.hypot(dx, dy))


def _group_blobs(boxes: list[tuple[int, ...]], gap_frac: float) -> list[list[int]]:
    """Union-find grouping of boxes whose gap is small relative to their own size.

    Two boxes join when `gap <= gap_frac * max(diag_a, diag_b)`: a large fuselage
    pulls in its own wing tip but not a speck two body-lengths away. Transitive
    (single linkage). `gap_frac <= 0` returns every box as its own group, i.e.
    grouping off. Returns groups as index lists, in first-member order.
    """
    n = len(boxes)
    if gap_frac <= 0.0 or n < 2:
        return [[i] for i in range(n)]
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    diag = [float(np.hypot(b[2], b[3])) for b in boxes]
    for i in range(n):
        for j in range(i + 1, n):
            if _box_gap(boxes[i], boxes[j]) <= gap_frac * max(diag[i], diag[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups)]


class VideoDetector:
    """Stateful classical detector: owns the background model between frames.

    Not thread-safe; use one instance per video stream (matches one
    `cv2.VideoCapture` per `run_video_front_end` call).
    """

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self._config = config or DetectorConfig()
        self._method_id = f"cv2-{self._config.method}+otsu+morph+ccl"
        self._prev_raw_gray: np.ndarray | None = None
        self._prev_detect_gray: np.ndarray | None = None
        self._frame_count = 0
        self._mog2 = self._new_mog2() if self._config.method == "mog2" else None

    def _new_mog2(self) -> cv2.BackgroundSubtractorMOG2:
        c = self._config
        return cv2.createBackgroundSubtractorMOG2(
            history=c.mog2_history,
            varThreshold=c.mog2_var_threshold,
            detectShadows=c.mog2_detect_shadows,
        )

    def detect(
        self,
        frame: VideoFrame,
        *,
        raw_gray: np.ndarray | None = None,
        aligned_gray: np.ndarray | None = None,
    ) -> tuple[tuple, DetectionStages]:
        """Run the chain on one `VideoFrame`.

        Args:
            frame: the frame to process (used for metadata on every
                resulting `VideoDetection`: `frame_idx`, `t_s`).
            raw_gray: pre-computed grayscale of `frame.image`, if the caller
                already has it (e.g. `pipeline.py` needs it for ego-motion
                too); computed from `frame.image` if not given.
            aligned_gray: the ego-motion-compensated grayscale image to
                actually run detection on, if ego-motion compensation is
                enabled (`ego_motion.py`); if `None`, detection runs on
                `raw_gray` directly (fixed-camera assumption).

        Returns `(detections, stages)`. `detections` is `()` during the
        MOG2 warm-up window, on a detected scene cut, or when no component
        survives the size/aspect filter -- all three are normal outcomes,
        not errors (knowledge pack: "fail clearly, never crash"; an empty
        detection tuple is the clear, non-crashing way to say "no target
        found" for this frame).
        """
        c = self._config
        if raw_gray is None:
            raw_gray = cv2.cvtColor(frame.image, cv2.COLOR_RGB2GRAY)
        detect_gray = aligned_gray if aligned_gray is not None else raw_gray

        scene_cut = False
        if self._prev_raw_gray is not None and self._prev_raw_gray.shape == raw_gray.shape:
            cur = raw_gray.astype(np.float32)
            prev = self._prev_raw_gray.astype(np.float32)
            mad = float(np.mean(np.abs(cur - prev)))
            if mad > c.scene_cut_mean_abs_diff:
                scene_cut = True
                if self._mog2 is not None:
                    self._mog2 = self._new_mog2()  # background changed; relearn from scratch

        difference: np.ndarray | None = None
        if self._mog2 is not None:
            raw_fg = self._mog2.apply(detect_gray)
            if c.mog2_detect_shadows:
                # MOG2 marks shadow pixels as 127; keep only the foreground (255) class.
                fg_mask = np.where(raw_fg >= 200, np.uint8(255), np.uint8(0))
            else:
                fg_mask = raw_fg
            if c.otsu_input == "difference":
                background = self._mog2.getBackgroundImage()
                if background is not None and background.shape == detect_gray.shape:
                    difference = cv2.absdiff(detect_gray, background)
        else:
            prev = self._prev_detect_gray if self._prev_detect_gray is not None else detect_gray
            fg_mask = cv2.absdiff(detect_gray, prev)
            difference = fg_mask  # frame differencing is already a graded image

        if difference is not None:
            # Otsu picks the threshold that best separates the difference
            # histogram into "background noise" and "changed" pixels; the
            # [A] floor keeps a target-free frame from being split as well.
            otsu_value, _ = cv2.threshold(difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            otsu_threshold = max(float(otsu_value), c.otsu_min_threshold)
            _, otsu_binary = cv2.threshold(difference, otsu_threshold, 255, cv2.THRESH_BINARY)
        else:
            value, otsu_binary = cv2.threshold(
                fg_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            otsu_threshold = float(value)

        warming_up = self._frame_count < c.warmup_frames
        skip_detection = scene_cut or warming_up

        if skip_detection:
            opened = np.zeros_like(otsu_binary)
            closed = np.zeros_like(otsu_binary)
            labels = np.zeros_like(otsu_binary, dtype=np.int32)
            detections: tuple = ()
        else:
            open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.open_ksize, c.open_ksize))
            close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.close_ksize, c.close_ksize))
            opened = cv2.morphologyEx(otsu_binary, cv2.MORPH_OPEN, open_k)
            closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_k)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                closed, connectivity=8
            )
            detections = self._stats_to_detections(frame, detect_gray, num_labels, stats, centroids)

        self._prev_raw_gray = raw_gray
        self._prev_detect_gray = detect_gray
        self._frame_count += 1
        stages = DetectionStages(
            gray=raw_gray,
            fg_mask=fg_mask,
            otsu_binary=otsu_binary,
            opened=opened,
            closed=closed,
            labels=labels,
            scene_cut=scene_cut,
            otsu_threshold=otsu_threshold,
            aligned_gray=aligned_gray,
            difference=difference,
        )
        return detections, stages

    def _stats_to_detections(self, frame, detect_gray, num_labels, stats, centroids) -> tuple:
        from contracts import VideoDetection  # local import: keep module import light

        c = self._config
        frame_h, frame_w = detect_gray.shape[:2]
        min_area = max(c.min_area_px, c.min_area_frac * frame_w * frame_h)
        # Size/aspect filter first, then keep the `max_candidates` largest blobs.
        kept = []
        for i in range(1, num_labels):  # label 0 is background
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area or area > c.max_area_px:
                continue
            aspect = w / h if h > 0 else 0.0
            if aspect < c.min_aspect_ratio or aspect > c.max_aspect_ratio:
                continue
            kept.append(i)
        # One physical object often fragments into several blobs (wing, fuselage,
        # tail of a near airliner). Group them BEFORE the candidate cut so the
        # classifier and tracker see one object, not one per fragment. Nothing is
        # rejected here: every kept blob lands in exactly one group.
        groups = _group_blobs([tuple(int(v) for v in stats[i]) for i in kept], c.merge_gap_frac)
        merged: list[tuple[float, float, float, float, float, float, float]] = []
        for members in groups:
            blobs = [(kept[m], tuple(int(v) for v in stats[kept[m]])) for m in members]
            x0 = min(b[1][0] for b in blobs)
            y0 = min(b[1][1] for b in blobs)
            x1 = max(b[1][0] + b[1][2] for b in blobs)
            y1 = max(b[1][1] + b[1][3] for b in blobs)
            total_area = float(sum(b[1][4] for b in blobs))
            # Area-weighted centroid of the member centroids.
            gx = sum(float(centroids[b[0]][0]) * b[1][4] for b in blobs) / total_area
            gy = sum(float(centroids[b[0]][1]) * b[1][4] for b in blobs) / total_area
            merged.append(
                (float(x0), float(y0), float(x1 - x0), float(y1 - y0), total_area, gx, gy)
            )
        # Keep the `max_candidates` largest objects; ties break on position so the
        # result is deterministic.
        merged.sort(key=lambda m: (-m[4], m[1], m[0]))
        merged = merged[: max(0, c.max_candidates)]
        merged.sort(key=lambda m: (m[1], m[0]))  # stable top-left order
        out = []
        for x, y, w, h, area, cx, cy in merged:
            cx = float(np.clip(cx, x, x + w))
            cy = float(np.clip(cy, y, y + h))
            # [A] confidence proxy: larger, more "target-sized" blobs score higher,
            # saturating at 1.0; not a calibrated probability.
            confidence = float(np.clip(area / (c.min_area_px * 5.0), 0.05, 1.0))
            out.append(
                VideoDetection(
                    frame_idx=frame.frame_idx,
                    t_s=frame.t_s,
                    bbox_xywh_px=(x, y, w, h),
                    centroid_xy_px=(cx, cy),
                    area_px=float(area),
                    confidence=confidence,
                    method_id=self._method_id,
                )
            )
        return tuple(out)

    @staticmethod
    def crop_rgb_for_classifier(
        frame: VideoFrame,
        bbox_xywh_px: tuple[float, float, float, float],
        *,
        context: float | None = None,
        min_side_px: float = 32.0,
    ) -> np.ndarray:
        """Extract the RGB crop (matches `VideoFrame.image`'s RGB convention)
        for a detection's bounding box, clamped to the frame bounds (used by
        `pipeline.py` to feed `classifier.py`).

        `context=None`: the tight box. Otherwise the same square window the
        visual classifier was trained on (`square_context_window`)."""
        h_img, w_img = frame.image.shape[:2]
        x, y, w, h = bbox_xywh_px
        if context is not None:
            x, y, w, h = square_context_window(
                (x, y, w, h), (w_img, h_img), context=context, min_side_px=min_side_px
            )
        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(w_img, int(x + w))
        y1 = min(h_img, int(y + h))
        if x1 <= x0 or y1 <= y0:
            return np.zeros((1, 1, 3), dtype=np.uint8)
        return frame.image[y0:y1, x0:x1]


def square_context_window(
    bbox_xywh_px: tuple[float, float, float, float],
    frame_wh: tuple[int, int],
    *,
    context: float = 1.5,
    min_side_px: float = 32.0,
) -> tuple[int, int, int, int]:
    """Square window centred on a box, side `max(min_side_px, context *
    max(w, h))`, shifted to stay inside the frame.

    Mirrors `airews.data.halmstad.square_crop_window`, the crop geometry the
    visual classifier was trained on (T-5-03/T-5-04), so inference sees the
    object with the same amount of surrounding sky and undistorted aspect.
    A unit test keeps the two in step; it is re-implemented here rather than
    imported so the video front end does not depend on the dataset loader.
    """
    fw, fh = frame_wh
    x, y, w, h = bbox_xywh_px
    side = max(float(min_side_px), context * max(w, h))
    side = min(side, float(fw), float(fh))
    cx, cy = x + w / 2.0, y + h / 2.0
    x0 = int(round(min(max(cx - side / 2.0, 0.0), fw - side)))
    y0 = int(round(min(max(cy - side / 2.0, 0.0), fh - side)))
    s_ = int(round(side))
    return x0, y0, min(s_, fw - x0), min(s_, fh - y0)
