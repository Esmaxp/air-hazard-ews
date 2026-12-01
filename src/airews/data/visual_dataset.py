"""Iterate labelled RGB crops for one split of the visual-classifier manifest (T-5-03).

Yields `VisualSample` (crop + label + provenance) for the classes airplane,
helicopter, drone, bird (Halmstad visible videos, crop around each labelled
box) and "background" (random crops of the `video_set` cloud clips; optionally
also random box-free crops of Halmstad frames).

Assumptions:
- [A] Data root resolution: explicit argument, else env `AIREWS_DATA_ROOT`, else
  `<repo>/data`. Data is never in git.
- [A] Background crops from cloud clips: the frame is first scaled so its short
  side is 512 px (the Halmstad frames are 640 x 512), then
  `background_crops_per_frame` squares with side uniform in [32, 160] px are
  drawn at uniform positions with the caller's `numpy.random.Generator`.
- [A] Halmstad negatives (opt-in): squares of the same size law whose window,
  grown by 8 px, does not intersect any labelled box; up to 20 draws per crop.
- [A] Default `frame_step` = 5 (6 frames/s at 30 fps): consecutive frames are
  near-duplicates. Counts in the data card are at frame_step 1 (all frames).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from airews.data.halmstad import (
    Box,
    VisualSample,
    iter_crops,
    iter_labelled_frames,
    iter_video_frames_rgb,
)
from airews.data.visual_manifest import BACKGROUND, SPLITS, ManifestEntry, load_manifest

BG_SHORT_SIDE_PX = 512
BG_SIDE_RANGE_PX = (32, 160)


def resolve_data_root(data_root: str | Path | None = None) -> Path:
    """Return the data root, raising a clear error if it does not exist."""
    if data_root is not None:
        root = Path(data_root)
    elif os.environ.get("AIREWS_DATA_ROOT"):
        root = Path(os.environ["AIREWS_DATA_ROOT"])
    else:
        root = Path(__file__).resolve().parents[3] / "data"
    if not root.is_dir():
        raise FileNotFoundError(
            f"data root {root} not found; pass data_root= or set AIREWS_DATA_ROOT "
            "(see docs/data_cards/halmstad_drone.md)"
        )
    return root


def _random_square(
    wh: tuple[int, int], rng: np.random.Generator
) -> tuple[int, int, int]:
    w, h = wh
    lo, hi = BG_SIDE_RANGE_PX
    side = int(rng.integers(lo, min(hi, w, h) + 1))
    x = int(rng.integers(0, w - side + 1))
    y = int(rng.integers(0, h - side + 1))
    return x, y, side


def iter_background_crops(
    entry: ManifestEntry,
    root: Path,
    rng: np.random.Generator,
    *,
    frame_step: int = 5,
    crops_per_frame: int = 2,
) -> Iterator[VisualSample]:
    """Random crops of one cloud clip, label "background"."""
    import cv2  # lazy, see airews.data.halmstad

    for vf in iter_video_frames_rgb(root / entry.relpath, source_id=entry.video_id,
                                    frame_step=frame_step):
        img = vf.image
        h, w = img.shape[:2]
        scale = BG_SHORT_SIDE_PX / min(h, w)
        img = cv2.resize(img, (round(w * scale), round(h * scale)),
                         interpolation=cv2.INTER_AREA)
        hh, ww = img.shape[:2]
        for _ in range(crops_per_frame):
            x, y, s = _random_square((ww, hh), rng)
            yield VisualSample(
                image=np.ascontiguousarray(img[y : y + s, x : x + s]),
                label=BACKGROUND,
                video_id=entry.video_id,
                frame_idx=vf.frame_idx,
                crop_xywh_px=(x, y, s, s),  # in the rescaled frame
            )


def _intersects(x: int, y: int, s: int, boxes: tuple[Box, ...], pad: float = 8.0) -> bool:
    for b in boxes:
        if (x - pad < b.x + b.w and b.x < x + s + pad
                and y - pad < b.y + b.h and b.y < y + s + pad):
            return True
    return False


def iter_halmstad_negatives(
    entry: ManifestEntry,
    root: Path,
    rng: np.random.Generator,
    *,
    frame_step: int = 5,
    crops_per_frame: int = 1,
) -> Iterator[VisualSample]:
    """Random box-free crops of one Halmstad video, label "background" (opt-in)."""
    assert entry.labels_relpath is not None
    for lf in iter_labelled_frames(root / entry.relpath, root / entry.labels_relpath,
                                   video_id=entry.video_id, frame_step=frame_step):
        wh = lf.frame.resolution_wh
        for _ in range(crops_per_frame):
            for _attempt in range(20):
                x, y, s = _random_square(wh, rng)
                if not _intersects(x, y, s, lf.boxes):
                    yield VisualSample(
                        image=np.ascontiguousarray(lf.frame.image[y : y + s, x : x + s]),
                        label=BACKGROUND,
                        video_id=entry.video_id,
                        frame_idx=lf.frame.frame_idx,
                        crop_xywh_px=(x, y, s, s),
                    )
                    break


def iter_split_samples(
    split: str,
    rng: np.random.Generator,
    *,
    data_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    frame_step: int = 5,
    background_crops_per_frame: int = 2,
    include_internet_sourced: bool = True,
    halmstad_negatives_per_frame: int = 0,
    context: float = 1.5,
    min_side_px: int = 32,
) -> Iterator[VisualSample]:
    """Yield all crops of one split, video by video, in manifest order.

    `rng` drives only the background crop positions/sizes; the split itself is
    fixed by the committed manifest. Pass a fresh Generator per split.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    root = resolve_data_root(data_root)
    for e in load_manifest(manifest_path):
        if e.split != split:
            continue
        if e.source == "halmstad":
            if e.internet_source and not include_internet_sourced:
                continue
            assert e.labels_relpath is not None
            yield from iter_crops(root / e.relpath, root / e.labels_relpath,
                                  video_id=e.video_id, frame_step=frame_step,
                                  context=context, min_side_px=min_side_px)
            if halmstad_negatives_per_frame > 0:
                yield from iter_halmstad_negatives(
                    e, root, rng, frame_step=frame_step,
                    crops_per_frame=halmstad_negatives_per_frame)
        elif e.label == BACKGROUND:
            yield from iter_background_crops(e, root, rng, frame_step=frame_step,
                                             crops_per_frame=background_crops_per_frame)
        else:
            raise ValueError(f"{e.video_id}: unknown source {e.source!r}")
