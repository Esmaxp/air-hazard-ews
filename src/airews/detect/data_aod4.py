"""AOD-4 full-image cache for detector training (E-detector-v2).

The visual-classifier loader (`airews.data.visual_extra`) yields square CROPS. A whole-frame
detector needs whole images with all their boxes, so this module reuses that loader's index,
split manifest and leakage guards and writes JPEGs plus an index in the same schema as
`airews.detect.data` (`path`, `video_id`, `frame_idx`, `label`, `distance_bin`, `boxes`) with
an extra `source: "aod4"` key.

Guards (all inherited, none relaxed): split = frozen AOD-4 manifest by source GROUP (never by
image); Halmstad re-exports are off, and anything tracing to a Halmstad val/test video or to a
`video_set.md` clip is dropped (`visual_extra.is_excluded`).

Assumptions:
- [A] `stride` keeps every stride-th image of each group in manifest order: video frames of one
  sequence are near-duplicates, so thinning trades redundancy for run time while keeping the
  class mix and the spread over each sequence. A per-group CAP was tried and rejected: the
  drone and airplane images sit in a few very long groups, so a cap left 171 airplane boxes
  of 4,616. Deterministic, not a random draw.
- [A] AOD-4 capture-session leakage is known (docs/reports/visual-classifier-v2.md): an AOD-4
  validation number is an upper bound; the Halmstad test split is the clean one.
- [A] JPEG quality 95; the cache is a convenience, never a source of truth.
"""

from __future__ import annotations

import json
from collections import Counter

import cv2

from airews.data import visual_extra as V
from airews.detect.data import cache_dir


def select_images(entries, split_of: dict[str, str], split: str, stride: int = 1):
    """Images of one split that pass every guard, every `stride`-th per group, manifest order."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    seen: Counter = Counter()
    out = []
    for e in entries:
        if split_of[e.group] != split or V.is_excluded(e):
            continue
        keep = seen[e.group] % stride == 0
        seen[e.group] += 1
        if keep:
            out.append(e)
    return out


def _dominant_label(boxes) -> str:
    return Counter(b.visual_class for b in boxes).most_common(1)[0][0]


def _index_name(split: str, stride: int) -> str:
    """One index file per (split, stride): the JPEGs are shared, the selection differs."""
    return f"index_aod4_{split}_s{stride}.json"


def build_aod4_cache(split: str, stride: int) -> dict:
    """Decode the selected images to JPEG and write `index_aod4_<split>_s<stride>.json`."""
    entries = V.load_index()
    split_of = V.split_map(V.load_manifest())
    V.assert_no_group_overlap(split_of, entries)
    chosen = select_images(entries, split_of, split, stride)
    zf = V.open_aod4()
    out_dir = cache_dir() / f"aod4_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, idx_in_group = [], Counter()
    for e in chosen:
        boxes = [b for b in e.boxes if b.w >= 2.0 and b.h >= 2.0]  # degenerate boxes crash training
        if not boxes:
            continue
        rel = f"aod4_{split}/{e.image_id}.jpg"
        path = cache_dir() / rel
        if not path.exists():
            rgb = V._decode(zf, e.image_name)
            cv2.imwrite(
                str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]
            )
        frames.append(
            {
                "path": rel,
                "video_id": e.group,
                "frame_idx": idx_in_group[e.group],
                "label": _dominant_label(boxes),
                "distance_bin": None,
                "source": "aod4",
                "boxes": [[b.x, b.y, b.w, b.h, b.visual_class] for b in boxes],
            }
        )
        idx_in_group[e.group] += 1
    meta = {
        "split": split,
        "manifest": V.MANIFEST_VERSION,
        "stride": stride,
        "groups": len(idx_in_group),
        "frames": frames,
    }
    (cache_dir() / _index_name(split, stride)).write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k != "frames"} | {"images": len(frames)}


def load_aod4_index(split: str, stride: int = 3) -> list[dict]:
    return json.loads((cache_dir() / _index_name(split, stride)).read_text())["frames"]


def main() -> None:  # pragma: no cover - CLI
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args()
    print(build_aod4_cache(a.split, a.stride))


if __name__ == "__main__":  # pragma: no cover
    main()
