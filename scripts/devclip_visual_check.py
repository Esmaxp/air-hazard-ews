#!/usr/bin/env python
"""Qualitative dev-clip check of the visual classifier, old model vs new (T-6-21).

**This is not an accuracy measurement.** The clips have no hand labels (SC8 is
still open), so the only thing reported is the *class distribution* the
classifier produces over the front end's own detection crops. A clip whose
only real target is a bird should mostly be called "bird"; "most of them are
helicopter" is the concrete v1 failure this task was dispatched for.

Method, chosen so the two models are compared on byte-identical input:

1. Run `airews.video.pipeline.run_video_front_end` **once per clip** with the
   visual classifier and the ADR-007 appearance detector both switched off, so
   the detection boxes depend on no model under test. Collect every detection
   crop with the production geometry
   (`VideoDetector.crop_rgb_for_classifier`, `crop_context=1.5`).
2. Classify that one crop set with each checkpoint, applying the production
   decision rule of `airews.video.classifier.VisualClassifier._decide`
   (top class, `background` or confidence < `background_rejection_threshold`
   -> rejected).

Only the three **dev** clips of `docs/data_cards/video_set.md` are allowed
(`4457089` bird, `4446375` drone, `9623271` passenger). The SC8 test clips and
instructor videos are refused by `ALLOWED_CLIP_IDS` -- those must only ever be
touched by `eval-bench` after the freeze (CLAUDE.md rule 11).

Assumptions:
- [A] Crops are stored at 128 px (the T-6-21 crop-cache side) to bound memory;
  both models then see the same resized pixels. The production pipeline
  resizes the raw crop straight to `input_size_px`, so absolute confidences
  may differ slightly from the live demo; the comparison between models is
  unaffected.
- [A] `frame_stride` defaults to 5 and `--max-frames` to 400 processed frames
  per clip, enough for a distribution and cheap on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root / "src"))
sys.path.insert(0, str(_repo_root))

from airews.classify.visual_trainer_v2 import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_checkpoint_model,
)
from airews.video.config import (  # noqa: E402
    AppearanceConfig,
    ClassifierConfig,
    VideoFrontEndConfig,
)
from airews.video.detector import VideoDetector  # noqa: E402
from airews.video.pipeline import run_video_front_end  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("devclip")

#: Dev clips only (docs/data_cards/video_set.md). Never an SC8 test clip.
ALLOWED_CLIP_IDS: dict[str, str] = {
    "4457089": "bird",
    "4446375": "drone",
    "9623271": "passenger",
}
CROP_SIDE_PX = 128
BACKGROUND_CLASS = "background"


def resolve_clip(video_dir: Path, clip_id: str) -> Path:
    if clip_id not in ALLOWED_CLIP_IDS:
        raise SystemExit(
            f"clip {clip_id} is not one of the three dev clips {sorted(ALLOWED_CLIP_IDS)}; "
            "refusing (SC8 test clips and instructor videos are eval-bench's only, "
            "CLAUDE.md rule 11)"
        )
    hits = sorted(video_dir.glob(f"{clip_id}*"))
    hits = [h for h in hits if h.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")]
    if not hits:
        raise SystemExit(f"no video file starting with {clip_id} in {video_dir}")
    return hits[0]


def collect_crops(
    path: Path, *, frame_stride: int, max_frames: int, cache_dir: Path | None = None
) -> list[np.ndarray]:
    """Every detection crop of one clip, classifier and appearance detector off.

    With `cache_dir` the crops are stored as one `.npy` per clip, so the
    expensive decode/detect pass runs once and every checkpoint added later is
    scored on exactly the same crops.
    """
    import cv2

    cache_file = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"{path.stem}_s{frame_stride}_f{max_frames}.npy"
        if cache_file.is_file():
            arr = np.load(cache_file)
            logger.info("%s: %d crops from cache", path.name, len(arr))
            return [arr[i] for i in range(len(arr))]

    cfg = VideoFrontEndConfig(
        classifier=ClassifierConfig(enabled=False),
        appearance=AppearanceConfig(enabled=False),
    )
    crops: list[np.ndarray] = []
    n_frames = 0
    for frame, dets, _assess, _alerts in run_video_front_end(
        path, [], source_id=path.stem, config=cfg, frame_stride=frame_stride
    ):
        n_frames += 1
        for d in dets:
            crop = VideoDetector.crop_rgb_for_classifier(
                frame, d.bbox_xywh_px,
                context=cfg.classifier.crop_context,
                min_side_px=cfg.classifier.crop_min_side_px,
            )
            if crop.shape[0] < 2 or crop.shape[1] < 2:
                continue
            crops.append(cv2.resize(crop, (CROP_SIDE_PX, CROP_SIDE_PX),
                                    interpolation=cv2.INTER_AREA))
        if n_frames >= max_frames:
            break
    logger.info("%s: %d processed frames, %d detection crops", path.name, n_frames, len(crops))
    if cache_file is not None:
        np.save(cache_file, np.stack(crops) if crops
                else np.zeros((0, CROP_SIDE_PX, CROP_SIDE_PX, 3), np.uint8))
    return crops


def classify_all(
    weights: Path, crops: list[np.ndarray], *, threshold: float, device: str = "cpu"
) -> dict:
    """Production decision rule over all crops of one clip; returns a histogram."""
    import cv2
    import torch

    model, meta = load_checkpoint_model(weights, device)
    size = int(meta["input_size_px"])
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    names = meta["class_names"]

    hist: Counter = Counter()
    conf_sum: dict[str, float] = {}
    batch_size = 64
    for start in range(0, len(crops), batch_size):
        chunk = crops[start:start + batch_size]
        arr = np.stack([
            (cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32)
             / 255.0 - mean) / std
            for c in chunk
        ]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            probs = torch.softmax(model(torch.from_numpy(arr)), dim=1).numpy()
        for row in probs:
            top = int(row.argmax())
            name = names[top]
            if name == BACKGROUND_CLASS or float(row[top]) < threshold:
                key = "rejected_background_or_lowconf"
            else:
                key = name
            hist[key] += 1
            conf_sum[key] = conf_sum.get(key, 0.0) + float(row[top])
    n = max(1, len(crops))
    return {
        "weights": str(weights),
        "experiment_id": meta.get("experiment_id"),
        "config_hash": meta.get("config_hash"),
        "input_size_px": size,
        "n_crops": len(crops),
        "counts": dict(sorted(hist.items())),
        "share": {k: round(v / n, 4) for k, v in sorted(hist.items())},
        "mean_confidence": {k: round(conf_sum[k] / hist[k], 4) for k in sorted(hist)},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", default="data/video")
    ap.add_argument("--clips", nargs="+", default=list(ALLOWED_CLIP_IDS))
    ap.add_argument("--weights", nargs="*", default=[],
                    help="checkpoints to compare, e.g. old new (not needed with "
                         "--collect-only)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="display name per checkpoint (default: file stem)")
    ap.add_argument("--frame-stride", type=int, default=5)
    ap.add_argument("--max-frames", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="write the JSON report here")
    ap.add_argument("--crops-cache", default=None,
                    help="directory to store/reuse the collected crops (.npy per clip)")
    ap.add_argument("--collect-only", action="store_true",
                    help="only fill the crop cache, do not classify")
    args = ap.parse_args()

    labels = args.labels or [Path(w).stem for w in args.weights]
    if len(labels) != len(args.weights):
        raise SystemExit("--labels must have one entry per --weights")
    if not args.weights and not args.collect_only:
        raise SystemExit("pass --weights, or --collect-only to just fill the crop cache")

    video_dir = Path(args.video_dir)
    report: dict = {
        "method": "detector boxes collected once per clip with the classifier and the "
                  "appearance detector off; the same crops are then classified by every "
                  "checkpoint (production decision rule)",
        "note": "qualitative only: these clips have no hand labels (SC8 open)",
        "frame_stride": args.frame_stride,
        "max_frames": args.max_frames,
        "background_rejection_threshold": args.threshold,
        "clips": {},
    }
    cache_dir = Path(args.crops_cache) if args.crops_cache else None
    for clip_id in args.clips:
        path = resolve_clip(video_dir, clip_id)
        crops = collect_crops(path, frame_stride=args.frame_stride,
                              max_frames=args.max_frames, cache_dir=cache_dir)
        if args.collect_only:
            continue
        entry = {
            "file": path.name,
            "expected_dominant_target": ALLOWED_CLIP_IDS[clip_id],
            "n_crops": len(crops),
            "models": {},
        }
        for label, w in zip(labels, args.weights, strict=True):
            entry["models"][label] = classify_all(
                Path(w), crops, threshold=args.threshold)
            logger.info("%s / %s: %s", clip_id, label, entry["models"][label]["share"])
        report["clips"][clip_id] = entry

    text = json.dumps(report, indent=1) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        logger.info("wrote %s", args.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
