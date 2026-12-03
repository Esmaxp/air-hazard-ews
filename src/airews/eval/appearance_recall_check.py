"""What does the ADR-009 confirmation gate cost? Appearance-detector recall on Halmstad validation.

With the gate on (`VideoFrontEndConfig.require_appearance_confirmation`), a motion
track is shown only after the COCO appearance detector matches it. So the gate's
cost on a labelled object is exactly the appearance detector's recall on it. This
module measures that on the Halmstad **validation** split (never test), per class
and per distance bin, with a bootstrap CI over **videos** (CLAUDE.md rule 6:
frames of one video are strongly correlated, so videos are the resampling unit).

The detector is run ONCE with a wide-open score gate and every figure is then
recomputed at several score thresholds by filtering its candidates. That gives the
recall-versus-false-box curve in one pass. **The module reports a curve; it chooses
no threshold.** The shipped value is `AppearanceConfig.score_threshold` (0.5).

COCO was not trained on Halmstad, so the validation split is a fair instrument.
Owned by eval-bench.

Assumptions:
- [A] Frames are downscaled to `processing_width_px` (the demo's 960) before
  detection, as the pipeline does, and ground-truth boxes are scaled with them.
- [A] A labelled box counts as FOUND when any appearance box of any kept COCO class
  (airplane / bird / kite) has its centre inside the labelled box or the labelled
  box's centre inside it. Parameter-free (no IoU threshold), and the right question
  for the gate, which needs *something* to confirm the object, not the right name.
- [A] Every `frame_step`-th labelled frame is used; adjacent frames are near-duplicates.

Run: `uv run --extra video-classifier python -m airews.eval.appearance_recall_check`
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from airews.data.halmstad import iter_labelled_frames
from airews.data.visual_manifest import load_manifest
from airews.eval.metrics import bootstrap_ci
from airews.video.appearance import AppearanceDetector
from airews.video.config import AppearanceConfig
from experiments.runner import config_hash, git_commit

EXPERIMENT_ID = "E-appearance-gate-v1"
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_THRESHOLDS = (0.5, 0.4, 0.3, 0.2, 0.1)

Box = tuple[float, float, float, float]


def _data_root() -> Path:
    return Path(os.environ.get("AIREWS_DATA_ROOT", REPO_ROOT / "data"))


def _found(gt: Box, cands: list[Box]) -> bool:
    """Parameter-free overlap test (see module docstring)."""
    gx, gy, gw, gh = gt
    gcx, gcy = gx + gw / 2, gy + gh / 2
    for cx0, cy0, cw, ch in cands:
        ccx, ccy = cx0 + cw / 2, cy0 + ch / 2
        if gx <= ccx <= gx + gw and gy <= ccy <= gy + gh:
            return True
        if cx0 <= gcx <= cx0 + cw and cy0 <= gcy <= cy0 + ch:
            return True
    return False


def _downscale(frame, width_px: int):
    w, h = frame.resolution_wh
    if w <= width_px:
        return frame, 1.0
    scale = width_px / w
    size = (width_px, max(1, round(h * scale)))
    img = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
    dh, dw = img.shape[:2]
    return frame.model_copy(update={"image": img, "resolution_wh": (dw, dh)}), scale


def _summarize(pairs: list[tuple[int, int]], rng: np.random.Generator) -> dict:
    f = np.array([p[0] for p in pairs], dtype=float)
    t = np.array([p[1] for p in pairs], dtype=float)
    pooled = float(f.sum() / t.sum()) if t.sum() else float("nan")
    lo = hi = float("nan")
    if len(pairs) >= 2 and t.sum():
        _, lo, hi = bootstrap_ci(
            np.arange(len(pairs)),
            rng,
            statistic=lambda i: f[i.astype(int)].sum() / max(t[i.astype(int)].sum(), 1.0),
        )
    return {
        "videos": len(pairs),
        "boxes_sampled": int(t.sum()),
        "found": int(f.sum()),
        "recall": pooled,
        "ci95_over_videos": [lo, hi],
    }


def run(
    frame_step: int,
    width_px: int,
    classes: tuple[str, ...],
    thresholds: tuple[float, ...],
    seed: int,
    max_videos: int | None,
) -> dict:
    shipped = AppearanceConfig()
    det = AppearanceDetector(dataclasses.replace(shipped, score_threshold=min(thresholds)))
    if not det.available:
        raise SystemExit(f"appearance detector unavailable: {det.unavailable_reason}")
    root = _data_root()
    entries = [
        e
        for e in load_manifest()
        if e.source == "halmstad" and e.split == "val" and e.label in classes
    ]
    if max_videos is not None:
        entries = entries[:max_videos]

    # (class, bin, threshold) -> per-video [found, total]
    per_video: dict[tuple[str, str, float], list[tuple[int, int]]] = defaultdict(list)
    off_target = dict.fromkeys(thresholds, 0)
    frames_run = 0
    t0 = time.time()
    for e in entries:
        found = dict.fromkeys(thresholds, 0)
        total = 0
        for lf in iter_labelled_frames(
            root / e.relpath,
            root / e.labels_relpath,
            video_id=e.video_id,
            frame_step=frame_step,
            strict_length=False,
        ):
            if not lf.boxes:
                continue
            frame, scale = _downscale(lf.frame, width_px)
            scored = [(c.coco_score, c.detection.bbox_xywh_px) for c in det.detect(frame)]
            frames_run += 1
            gts = [(b.x * scale, b.y * scale, b.w * scale, b.h * scale) for b in lf.boxes]
            total += len(gts)
            for thr in thresholds:
                cands = [bb for sc, bb in scored if sc >= thr]
                found[thr] += sum(_found(g, cands) for g in gts)
                # appearance boxes matching no labelled box: COCO false boxes on this footage
                off_target[thr] += sum(1 for c in cands if not _found(c, gts))
        for thr in thresholds:
            per_video[(e.label, e.distance_bin or "n/a", thr)].append((found[thr], total))
        print(
            f"  {e.video_id:14s} {e.label:10s} {e.distance_bin or 'n/a':8s} "
            f"found@0.5 {found.get(0.5, found[thresholds[0]])}/{total}",
            flush=True,
        )

    rng = np.random.default_rng(seed)
    by_class: dict[str, dict] = {}
    by_class_bin: dict[str, dict] = {}
    for thr in thresholds:
        key = f"{thr:g}"
        by_class[key] = {}
        by_class_bin[key] = {}
        for cls in classes:
            pairs = [p for (c, _b, t), ps in per_video.items() if c == cls and t == thr for p in ps]
            if pairs:
                by_class[key][cls] = _summarize(pairs, rng)
        for (cls, b, t), ps in sorted(per_video.items()):
            if t == thr:
                by_class_bin[key][f"{cls}|{b}"] = _summarize(ps, rng)

    config = {
        "split": "val",
        "classes": list(classes),
        "frame_step": frame_step,
        "processing_width_px": width_px,
        "thresholds_reported": list(thresholds),
        "shipped_score_threshold": shipped.score_threshold,
        "match_rule": "centre-in-box, either direction",
        "coco_labels": list(shipped.coco_labels),
        "model": shipped.model,
        "seed": seed,
        "max_videos": max_videos,
    }
    return {
        "experiment_id": EXPERIMENT_ID,
        "config": config,
        "config_hash": config_hash(config),
        "git_commit": git_commit(),
        "frames_run": frames_run,
        "off_target_appearance_boxes_per_frame": {
            f"{t:g}": off_target[t] / max(frames_run, 1) for t in thresholds
        },
        "runtime_s": round(time.time() - t0, 1),
        "recall_by_threshold_and_class": by_class,
        "recall_by_threshold_class_and_distance_bin": by_class_bin,
        "reading": (
            "recall = share of labelled boxes the appearance detector confirms = the share the "
            "ADR-009 gate lets through. 1 - recall is what the gate costs. Bootstrap unit: video. "
            "A curve, not a choice: no threshold is selected here."
        ),
    }


def main() -> None:  # pragma: no cover - CLI
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frame-step", type=int, default=12)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--classes", nargs="+", default=["drone", "airplane", "helicopter", "bird"])
    ap.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / f"{EXPERIMENT_ID}.json")
    a = ap.parse_args()
    result = run(
        a.frame_step, a.width, tuple(a.classes), tuple(a.thresholds), a.seed, a.max_videos
    )
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {a.out}\n\nrecall by score threshold:")
    for thr, per_cls in result["recall_by_threshold_and_class"].items():
        cells = "  ".join(f"{c} {v['recall']:.2f}" for c, v in per_cls.items())
        off = result["off_target_appearance_boxes_per_frame"][thr]
        print(f"  >= {thr}: {cells}   | off-target boxes/frame {off:.3f}")


if __name__ == "__main__":  # pragma: no cover
    main()
