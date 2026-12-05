"""The owner's hand-labelled clips as a third detector source, derived from the label store.

`detect/data.py` (Halmstad) and `detect/data_aod4.py` (AOD-4) both write index records of
`{path, video_id, frame_idx, label, distance_bin, boxes: [[x, y, w, h, visual_class], …]}`. This
module writes the same shape from `data/labels/owner/`, so `trainer.py` needs no new code path -
it concatenates a third list exactly as it already concatenates AOD-4.

**The cache is derived; the labels are the record.** Rebuilding here can never lose a human
judgement, and a relabelled frame is picked up by re-running the build.

**The duplicate audit is a precondition, not a report.** This project has two recorded instances
of near-duplicate material crossing a split boundary - KTH recordings 104/105, and the AOD-4
capture sessions that put ~17% of drone validation support beside a near-identical training
sibling. The owner's clips are riskier still: three are named "karışık" (mixed) and could be
concatenations of material that also appears in a `test` clip. So `build_owner_cache` perceptually
hashes every emitted training frame against frames of every video-set `test` clip and **refuses
to write** when a collision is found, unless the caller explicitly accepts the finding. The audit
result is stored in the index, so a later reader can see it ran and what it found.

**The hash was chosen by measurement, and the obvious choice was wrong.** The AOD-4 audit used
a 16x16 average hash with "near-identical <= 13/256, genuinely different 63/256". That threshold
**does not transfer to sky footage** and carrying it over here would have been a mistake: on these
clips an average hash puts two genuinely different blue-sky scenes at 25/256 and two frames 40
apart in the *same* clip at 20/256 - overlapping ranges, because the mean threshold on a
low-contrast image is decided by noise. Measured on `kar_s_k2.mp4` frame 70 against realistic
duplicate transforms and against genuinely different clips (percent of bits differing):

| pair | 6x6 dHash | 8x8 dHash | 16x16 dHash |
|---|---:|---:|---:|
| the same frame | 0.0% | 0.0% | 0.0% |
| rescaled to 640 px and back | 0.0% | 1.6% | 0.0% |
| re-encoded at JPEG q40 | 5.6% | **9.4%** | 17.6% |
| cropped 3% and rescaled | 8.3% | **14.1%** | 19.9% |
| different clip, also blue sky (k4) | 22.2% | **28.1%** | 27.0% |
| different clip, landscape (k1) | 72.2% | 70.3% | 73.4% |
| a `test` clip (9239761) | 30.6% | **29.7%** | 23.0% |

So this module uses an **8x8 dHash (64 bits)** - horizontal-gradient comparisons, which survive
rescaling and compression where an average hash does not - at **<= 14/64**. Every duplicate
transform lands at or under 9/64 and the nearest genuinely different pair at 18/64, a factor of
two of margin. It remains a screen, not a proof: it catches a reused shot, not a hand-edited
re-frame, and every finding is printed for a human to judge rather than acted on silently.

Assumptions:
- [A] `test` clips are sampled every 15th frame for the audit. At 24-60 fps that is <= 0.6 s
  apart, far below the duration of any reused shot.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from airews.data.owner_labels import (
    LABEL_ROOT,
    detector_role,
    reduce_frame_labels,
)
from airews.detect.data import cache_dir, data_root
from airews.eval.video_roles import resolve_role

OWNER_DIRNAME = "owner"
DHASH_SIDE = 8  # 8x8 horizontal-gradient hash = 64 bits; see the table above
NEAR_DUPLICATE_BITS = 14  # of 64; duplicates measured <= 9, nearest different pair 18
TEST_AUDIT_STRIDE = 15


class OwnerCacheError(RuntimeError):
    """The cache cannot be written as asked - most often a duplicate audit finding."""


@dataclass(frozen=True)
class AuditFinding:
    train_clip: str
    train_frame_idx: int
    test_clip: str
    test_frame_idx: int
    distance_bits: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "train_clip": self.train_clip,
            "train_frame_idx": self.train_frame_idx,
            "test_clip": self.test_clip,
            "test_frame_idx": self.test_frame_idx,
            "distance_bits": self.distance_bits,
        }


def dhash(image_rgb: np.ndarray, side: int = DHASH_SIDE) -> np.ndarray:
    """Horizontal-gradient hash as a flat bool array of `side * side` bits.

    Each bit says whether a cell is brighter than the cell to its left. Unlike an average hash
    this does not depend on an absolute threshold, which is why it survives re-encoding and a
    brightness shift and still separates two different blue-sky scenes.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (side + 1, side), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _dominant_label(boxes: list[list[Any]]) -> str | None:
    """The clip-level label an index record carries, matching `data_aod4._dominant_label`."""
    if not boxes:
        return None
    counts: dict[str, int] = {}
    for b in boxes:
        counts[b[4]] = counts.get(b[4], 0) + 1
    return max(sorted(counts), key=lambda k: counts[k])


def _test_clip_hashes(stride: int = TEST_AUDIT_STRIDE) -> list[tuple[str, int, np.ndarray]]:
    """Hash every `stride`-th frame of every clip whose video-set role is `test`."""
    from airews.stream.video_source import VideoSource

    out: list[tuple[str, int, np.ndarray]] = []
    roots = [data_root() / "video", data_root() / "uploads", data_root() / "video_extra"]
    seen: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for f in sorted(root.rglob("*.mp4")):
            if f.name in seen or resolve_role(f).role != "test":
                continue
            seen.add(f.name)
            try:
                src = VideoSource(f)
            except Exception:  # a corrupt or unreadable clip must not stop the audit
                continue
            try:
                for rgb, idx, _t in src.frames(stride):
                    out.append((f.name, idx, dhash(rgb)))
            finally:
                src.close()
    return out


def collect_labels(root: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Clip path -> its reduced frame labels (latest line per frame)."""
    d = root or LABEL_ROOT
    out: dict[str, list[dict[str, Any]]] = {}
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.jsonl")):
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
        for frame in reduce_frame_labels(recs):
            out.setdefault(frame["clip"], []).append(frame)
    for clip in out:
        out[clip].sort(key=lambda f: f["frame_idx"])
    return out


def build_owner_cache(
    *,
    val_clips: frozenset[str] = frozenset(),
    label_root: Path | None = None,
    out_dir: Path | None = None,
    audit: bool = True,
    accept_findings: bool = False,
    include_empty: bool = True,
) -> dict[str, Any]:
    """Decode every labelled frame to JPEG and write `index_owner_<split>.json`.

    Splits are by CLIP (rule 6). A video-set `test` clip goes to `heldout`, never to training.
    Raises `OwnerCacheError` if the duplicate audit finds a collision and `accept_findings` is
    false - nothing is written in that case.
    """
    from airews.stream.video_source import VideoSource

    out_dir = out_dir or cache_dir()
    labels = collect_labels(label_root)
    if not labels:
        raise OwnerCacheError(f"no labels found under {label_root or LABEL_ROOT}")

    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "heldout": []}
    findings: list[AuditFinding] = []
    test_hashes = _test_clip_hashes() if audit else []
    jpeg_dir = out_dir / OWNER_DIRNAME
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[Path, np.ndarray]] = []  # written only after the audit passes

    for clip, frames in sorted(labels.items()):
        role = detector_role(clip, val_clips)
        bucket = "heldout" if role == "excluded" else role
        src = VideoSource(clip)
        try:
            for f in frames:
                if not f["boxes"] and not include_empty:
                    continue
                rgb, landed = src.frame_at(int(f["frame_idx"]))
                if landed != int(f["frame_idx"]):
                    raise OwnerCacheError(
                        f"{Path(clip).name}: asked for frame {f['frame_idx']} and decoded "
                        f"{landed}. The label was drawn on a frame this build cannot reproduce; "
                        "re-label that frame rather than training on a different picture."
                    )
                rel = f"{OWNER_DIRNAME}/{Path(clip).stem}_{landed:06d}.jpg"
                pending.append((out_dir / rel, rgb))
                if bucket == "train" and test_hashes:
                    h = dhash(rgb)
                    for tname, tidx, th in test_hashes:
                        d = hamming(h, th)
                        if d <= NEAR_DUPLICATE_BITS:
                            findings.append(
                                AuditFinding(Path(clip).name, landed, tname, tidx, d)
                            )
                buckets[bucket].append(
                    {
                        "path": rel,
                        "video_id": Path(clip).name,
                        "frame_idx": landed,
                        "label": _dominant_label(f["boxes"]),
                        "distance_bin": None,
                        "source": "owner",
                        "video_role": resolve_role(clip).role,
                        "boxes": [list(b) for b in f["boxes"]],
                    }
                )
        finally:
            src.close()

    if findings and not accept_findings:
        head = findings[0]
        raise OwnerCacheError(
            f"duplicate audit: {len(findings)} training frame(s) are near-identical to a "
            f"video-set `test` clip (e.g. {head.train_clip} frame {head.train_frame_idx} vs "
            f"{head.test_clip} frame {head.test_frame_idx}, "
            f"{head.distance_bits}/{DHASH_SIDE * DHASH_SIDE} bits). "
            "Nothing was written. Drop those clips, or re-run with accept_findings=True and "
            "state the leak in the experiment's report."
        )

    for path, rgb in pending:
        if not path.exists():
            cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])

    summary: dict[str, Any] = {
        "audit_ran": audit,
        "audit_test_frames_hashed": len(test_hashes),
        "audit_hash": f"dhash{DHASH_SIDE}x{DHASH_SIDE}",
        "audit_threshold_bits": NEAR_DUPLICATE_BITS,
        "audit_hash_bits": DHASH_SIDE * DHASH_SIDE,
        "audit_findings": [f.as_dict() for f in findings],
        "audit_accepted": bool(findings) and accept_findings,
        "splits": {},
    }
    for split, records in buckets.items():
        meta = {
            "split": f"owner_{split}",
            "source": "owner",
            "clips": sorted({r["video_id"] for r in records}),
            "audit": {k: v for k, v in summary.items() if k != "splits"},
            "frames": records,
        }
        (out_dir / f"index_owner_{split}.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
        summary["splits"][split] = {
            "n_frames": len(records),
            "n_boxes": sum(len(r["boxes"]) for r in records),
            "clips": meta["clips"],
        }
    return summary


def load_owner_index(split: str) -> list[dict[str, Any]]:
    """Index records for `train`, `val` or `heldout`, for `trainer.py` to concatenate."""
    p = cache_dir() / f"index_owner_{split}.json"
    if not p.is_file():
        raise OwnerCacheError(
            f"{p} does not exist; run `python -m airews.detect.data_owner` to build it"
        )
    return json.loads(p.read_text(encoding="utf-8"))["frames"]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--val-clip", action="append", default=[],
        help="basename of a clip to put in the detector VAL split (repeatable)",
    )
    ap.add_argument("--no-audit", action="store_true", help="skip the duplicate audit (unsafe)")
    ap.add_argument(
        "--accept-findings", action="store_true",
        help="write the cache even if the audit finds a near-duplicate of a test clip",
    )
    ap.add_argument("--drop-empty", action="store_true", help="omit frames labelled as empty")
    a = ap.parse_args()
    s = build_owner_cache(
        val_clips=frozenset(a.val_clip),
        audit=not a.no_audit,
        accept_findings=a.accept_findings,
        include_empty=not a.drop_empty,
    )
    for split, info in s["splits"].items():
        print(f"{split:8s} {info['n_frames']:5d} frames  {info['n_boxes']:5d} boxes  "
              f"{len(info['clips'])} clips")
    print(
        f"audit: {'ran' if s['audit_ran'] else 'SKIPPED'}, "
        f"{s['audit_test_frames_hashed']} test frames hashed, "
        f"{len(s['audit_findings'])} finding(s)"
    )


if __name__ == "__main__":
    main()
