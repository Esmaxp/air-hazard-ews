"""Halmstad drone-detection dataset (visible video): label reader and frame/crop loader.

Dataset: Svanstrom, Alonso-Fernandez, Englund, "A dataset for multi-sensor drone
detection", Data in Brief 39, 107521 (2021); GitHub
DroneDetectionThesis/Drone-detection-dataset, tag v1.0.0 (commit e7a6eaf); Zenodo
10.5281/zenodo.5500576. See `docs/data_cards/halmstad_drone.md` (task T-5-03).

Label format [V 2026-12-01, by inspection of the v1.0.0 files]: one
`<VIDEO>_LABELS.mat` per video, a MATLAB v5 MAT file holding a Computer Vision
Toolbox `groundTruth` object (MCOS, R2019b). SciPy returns it as an opaque
object; the object's properties live in the file's `__function_workspace__`
subsystem, which is itself a MAT v5 stream. In there, one struct has fields
`DataSource`, `LabelDefinitions`, `LabelData`; `LabelData` is an (n_frames, 1)
struct array with fields `Time` and one field per class (`AIRPLANE`, `BIRD`,
`DRONE`, `HELICOPTER`), each holding a (k, 4) double array of MATLAB
`[x y w h]` boxes (empty when the class is absent in that frame).

Assumptions:
- [A] Row i of `LabelData` belongs to decoded video frame i (0-based). Checked by
  count equality for all 285 visible videos in T-5-03 (see the data card); the
  per-row `Time` duration objects are not decoded.
- [A] MATLAB boxes are 1-based with (x, y) = top-left pixel; we convert to
  0-based pixel coordinates by subtracting 1 from x and y.
- [A] Reading the MCOS subsystem uses SciPy's private `scipy.io.matlab._mio5`
  reader (tested with SciPy 1.18). If SciPy changes it, `read_labels` raises
  `HalmstadFormatError` with a clear message rather than returning wrong boxes.
- [A] Crop context: a square of side `context * max(w, h)` (at least
  `min_side_px`) centred on the box, clipped to the frame. Defaults
  context=1.5, min_side_px=32.
- [A] Video decoding needs OpenCV (`opencv-python-headless`, declared by the
  video front end, T-5-00/T-5-02). It is imported lazily so label reading and
  the split manifest work without it.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

from contracts import VideoFrame
from contracts._base import VisualClass

HALMSTAD_CLASS_MAP: dict[str, VisualClass] = {
    "AIRPLANE": "airplane",
    "BIRD": "bird",
    "DRONE": "drone",
    "HELICOPTER": "helicopter",
}

DATASET_VERSION = "v1.0.0"  # GitHub tag / Zenodo version; zip md5 in the data card
ZIP_MD5 = "5d9b891a87857b3d9ee8872e8a1f0f0f"
ZIP_SHA256 = "53deda08127dc7896e96454cf35e866e8d6bee336f25d290b26e1f5324e23c81"
EXTRACTED_DIRNAME = "DroneDetectionThesis-Drone-detection-dataset-e7a6eaf"


class HalmstadFormatError(RuntimeError):
    """A label file does not have the expected groundTruth layout."""


@dataclass(frozen=True)
class Box:
    """One labelled object in one frame. Pixels, 0-based, (x, y) = top-left."""

    visual_class: VisualClass
    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class VideoLabels:
    """All boxes of one Halmstad video, indexed by frame (row of LabelData)."""

    source_path_in_file: str  # the DataSource path recorded by the labeller
    frames: tuple[tuple[Box, ...], ...]

    @property
    def n_frames(self) -> int:
        return len(self.frames)


@dataclass(frozen=True)
class LabelledFrame:
    """A decoded video frame with its boxes (real labels, not synthetic truth)."""

    frame: VideoFrame
    boxes: tuple[Box, ...]


@dataclass(frozen=True)
class VisualSample:
    """An RGB crop (H, W, 3) uint8 with its class and provenance.

    `label` is a `VisualClass` or "background" (the classifier's internal
    rejection class, ADR-005 s3; never a contract class).
    """

    image: np.ndarray
    label: str
    video_id: str
    frame_idx: int
    crop_xywh_px: tuple[int, int, int, int]


def _subsystem_cells(mat_path: Path) -> np.ndarray:
    """Return the FileWrapper__ cell array of the MCOS subsystem of a MAT file."""
    from scipy.io.matlab._mio5 import MatFile5Reader  # private API, see module [A]

    m = sio.loadmat(str(mat_path))
    if "__function_workspace__" not in m:
        raise HalmstadFormatError(f"{mat_path}: no MCOS subsystem (__function_workspace__)")
    fw = m["__function_workspace__"].tobytes()
    # The subsystem is a MAT v5 stream without the 116-byte text header: bytes 0-3 are
    # version + endian indicator, data starts at byte 8. Rebuild a full header.
    stream = io.BytesIO(b" " * 116 + b"\x00" * 8 + fw[:4] + fw[8:])
    reader = MatFile5Reader(stream, squeeze_me=False, struct_as_record=True)
    reader.initialize_read()
    stream.seek(128)
    hdr, _ = reader.read_var_header()
    top = reader.read_var_array(hdr, process=True)
    try:
        wrapper = top[0, 0]["MCOS"]
        cells = wrapper["_ObjectMetadata"][0]
    except (IndexError, KeyError, ValueError, TypeError) as exc:
        raise HalmstadFormatError(f"{mat_path}: unexpected MCOS layout ({exc})") from exc
    if not (isinstance(cells, np.ndarray) and cells.dtype == object):
        raise HalmstadFormatError(f"{mat_path}: FileWrapper__ is not a cell array")
    return cells.ravel()


def _box_array(value: object, path: Path, raw: str) -> np.ndarray:
    """Return the (k, 4) box array of one class field in one LabelData row.

    Two layouts occur [V T-5-03]: a plain double array, or (newer labeller
    versions) a struct with fields `Position` (the boxes) and `LabelUIDs`.
    """
    arr = np.asarray(value)
    names = arr.dtype.names
    if names:
        if "Position" not in names:
            raise HalmstadFormatError(f"{path}: {raw} struct without Position ({names})")
        if arr.size == 0:
            return np.zeros((0, 4))
        parts = [np.asarray(el["Position"], dtype=float).reshape(-1, 4)
                 for el in arr.ravel() if np.asarray(el["Position"]).size]
        return np.vstack(parts) if parts else np.zeros((0, 4))
    if arr.dtype == object:
        parts = [np.asarray(el, dtype=float).reshape(-1, 4) for el in arr.ravel()
                 if np.asarray(el).size]
        return np.vstack(parts) if parts else np.zeros((0, 4))
    return arr.astype(float)


def read_labels(mat_path: str | Path) -> VideoLabels:
    """Decode one `<VIDEO>_LABELS.mat` file into per-frame boxes."""
    path = Path(mat_path)
    gt = None
    for cell in _subsystem_cells(path):
        names = getattr(getattr(cell, "dtype", None), "names", None)
        if names and "LabelData" in names and "DataSource" in names:
            gt = cell[0, 0]
            break
    if gt is None:
        raise HalmstadFormatError(f"{path}: no groundTruth struct with LabelData found")

    source = ""
    try:
        source = str(np.asarray(gt["DataSource"][0, 0]["Source"]).ravel()[0])
    except (IndexError, KeyError, ValueError, TypeError):
        source = ""

    label_data = gt["LabelData"]
    if not (isinstance(label_data, np.ndarray) and label_data.dtype.names):
        raise HalmstadFormatError(f"{path}: LabelData is not a struct array")
    unknown = set(label_data.dtype.names) - {"Time", *HALMSTAD_CLASS_MAP}
    if unknown:
        raise HalmstadFormatError(f"{path}: unexpected label fields {sorted(unknown)}")

    frames: list[tuple[Box, ...]] = []
    for row in label_data.ravel():
        boxes: list[Box] = []
        for raw, cls in HALMSTAD_CLASS_MAP.items():
            if raw not in label_data.dtype.names:
                continue
            arr = _box_array(row[raw], path, raw)
            if arr.size == 0:
                continue
            if arr.ndim != 2 or arr.shape[1] != 4:
                raise HalmstadFormatError(f"{path}: {raw} box array has shape {arr.shape}")
            for x, y, w, h in arr:
                if w > 0 and h > 0:
                    boxes.append(Box(cls, float(x) - 1.0, float(y) - 1.0, float(w), float(h)))
        frames.append(tuple(boxes))
    return VideoLabels(source_path_in_file=source, frames=tuple(frames))


def square_crop_window(
    box: Box,
    frame_wh: tuple[int, int],
    *,
    context: float = 1.5,
    min_side_px: int = 32,
) -> tuple[int, int, int, int]:
    """Square crop window (x, y, w, h) around a box, clipped to the frame."""
    fw, fh = frame_wh
    side = max(float(min_side_px), context * max(box.w, box.h))
    side = min(side, float(fw), float(fh))
    cx, cy = box.x + box.w / 2.0, box.y + box.h / 2.0
    x0 = int(round(min(max(cx - side / 2.0, 0.0), fw - side)))
    y0 = int(round(min(max(cy - side / 2.0, 0.0), fh - side)))
    s = int(round(side))
    return x0, y0, min(s, fw - x0), min(s, fh - y0)


def iter_video_frames_rgb(
    video_path: str | Path, *, source_id: str, frame_step: int = 1
) -> Iterator[VideoFrame]:
    """Decode a video file into `VideoFrame`s (RGB), keeping every `frame_step`-th frame."""
    import cv2  # lazy, see module [A]

    if frame_step < 1:
        raise ValueError("frame_step must be >= 1")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"cannot open video {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0  # [A] fallback when the container reports no fps
    idx = 0
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % frame_step == 0:
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                h, w = rgb.shape[:2]
                yield VideoFrame(
                    frame_idx=idx,
                    t_s=idx / fps,
                    image=rgb,
                    source_id=source_id,
                    fps=float(fps),
                    resolution_wh=(w, h),
                )
            idx += 1
    finally:
        cap.release()


def iter_labelled_frames(
    video_path: str | Path,
    labels_path: str | Path,
    *,
    video_id: str,
    frame_step: int = 1,
    strict_length: bool = True,
) -> Iterator[LabelledFrame]:
    """Yield decoded frames with their boxes. Frame i <-> LabelData row i [A].

    With `strict_length`, a decoded frame without a label row raises
    `HalmstadFormatError` instead of being silently skipped.
    """
    labels = read_labels(labels_path)
    for vf in iter_video_frames_rgb(video_path, source_id=video_id, frame_step=frame_step):
        if vf.frame_idx >= labels.n_frames:
            if strict_length:
                raise HalmstadFormatError(
                    f"{video_id}: frame {vf.frame_idx} has no label row "
                    f"({labels.n_frames} rows)"
                )
            return
        yield LabelledFrame(frame=vf, boxes=labels.frames[vf.frame_idx])


def iter_crops(
    video_path: str | Path,
    labels_path: str | Path,
    *,
    video_id: str,
    frame_step: int = 1,
    context: float = 1.5,
    min_side_px: int = 32,
) -> Iterator[VisualSample]:
    """Yield one class-labelled crop per labelled box."""
    for lf in iter_labelled_frames(video_path, labels_path, video_id=video_id,
                                   frame_step=frame_step):
        img = lf.frame.image
        wh = lf.frame.resolution_wh
        for box in lf.boxes:
            x, y, w, h = square_crop_window(box, wh, context=context, min_side_px=min_side_px)
            if w <= 0 or h <= 0:
                continue
            yield VisualSample(
                image=np.ascontiguousarray(img[y : y + h, x : x + w]),
                label=box.visual_class,
                video_id=video_id,
                frame_idx=lf.frame.frame_idx,
                crop_xywh_px=(x, y, w, h),
            )
