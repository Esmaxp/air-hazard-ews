"""Frame cache and annotation index for detector training (Halmstad, video-level splits).

Splits come ONLY from the frozen visual manifest (`load_manifest`, split unit = video,
no-overlap asserted). Frames are decoded once into JPEGs under `data/detector_cache/`
(git-ignored) with a JSON index per split. The test split is built only on request,
after configs are frozen (CLAUDE.md rule 11).

Assumptions:
- [A] `frame_step` subsamples frames: adjacent frames are near-duplicates.
- [A] JPEG quality 95; the cache is a convenience, never a source of truth.
- [A] Class ids: 0 = background, 1..4 = CLASSES in the order below.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2

from airews.data.halmstad import iter_labelled_frames
from airews.data.visual_manifest import load_manifest

CLASSES: tuple[str, ...] = ("drone", "airplane", "helicopter", "bird")
CLASS_TO_ID = {c: i + 1 for i, c in enumerate(CLASSES)}
REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    return Path(os.environ.get("AIREWS_DATA_ROOT", REPO_ROOT / "data"))


def cache_dir() -> Path:
    return data_root() / "detector_cache"


def build_split_cache(split: str, frame_step: int, *, max_videos: int | None = None) -> Path:
    """Decode `split` videos into JPEGs + `index_<split>.json`. Returns the index path."""
    root, out = data_root(), cache_dir() / split
    out.mkdir(parents=True, exist_ok=True)
    entries = [e for e in load_manifest() if e.source == "halmstad" and e.split == split]
    if max_videos is not None:
        entries = entries[:max_videos]
    records: list[dict] = []
    for e in entries:
        for lf in iter_labelled_frames(
            root / e.relpath,
            root / e.labels_relpath,
            video_id=e.video_id,
            frame_step=frame_step,
            strict_length=False,
        ):
            rel = f"{split}/{e.video_id}_{lf.frame.frame_idx:05d}.jpg"
            path = cache_dir() / rel
            if not path.exists():
                bgr = cv2.cvtColor(lf.frame.image, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            records.append(
                {
                    "path": rel,
                    "video_id": e.video_id,
                    "frame_idx": lf.frame.frame_idx,
                    "label": e.label,
                    "distance_bin": e.distance_bin,
                    "boxes": [[b.x, b.y, b.w, b.h, b.visual_class] for b in lf.boxes],
                }
            )
    index = cache_dir() / f"index_{split}.json"
    index.write_text(json.dumps({"split": split, "frame_step": frame_step, "frames": records}))
    return index


def load_index(split: str) -> list[dict]:
    return json.loads((cache_dir() / f"index_{split}.json").read_text())["frames"]
