"""Run the fixed-camera warning chain over target-free footage and count what it raises.

Zone = whole frame (worst case: anything classified as a drone alarms). Reports events per
level, per minute of video, with the class and confidence of each, and a camera-motion check
(phase-correlation shift of the frame against the first one) because "fixed camera" must be
measured, not assumed. No threshold is changed or chosen here: this only measures.

Run: .venv-gpu python -m airews.detect.benign_eval PATH [PATH ...] [--stride N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from airews.detect.data import REPO_ROOT
from airews.detect.runtime import FixedCameraDetector
from airews.detect.warning import WarningEngine, merge_boxes
from airews.stream.zone import ZonePolygon
from airews.video.loader import iter_video_frames


def run_one(det: FixedCameraDetector, path: Path, stride: int) -> dict:
    eng, ref, shifts, last_t, n, raw_n = None, None, [], 0.0, 0, 0
    for fr in iter_video_frames(path, source_id=path.name, frame_stride=stride):
        if eng is None:
            h, w = fr.image.shape[:2]
            eng = WarningEngine(ZonePolygon(points_xy_px=((0, 0), (w, 0), (w, h), (0, h))))
        g = cv2.resize(cv2.cvtColor(fr.image, cv2.COLOR_RGB2GRAY), (240, 240)).astype(np.float32)
        if ref is None:
            ref = g
        elif n % 10 == 0:
            (dx, dy), _ = cv2.phaseCorrelate(ref, g)
            shifts.append(float(np.hypot(dx, dy)))
        raw = det.detect(fr.image)
        raw_n += len(raw)
        eng.update(merge_boxes(raw, eng.cfg.merge_overlap), fr.t_s, fr.frame_idx)
        last_t, n = fr.t_s, n + 1
    minutes = last_t / 60
    by_level: dict[str, int] = {}
    for e in eng.events:
        by_level[e.level] = by_level.get(e.level, 0) + 1
    return {
        "video": path.name,
        "duration_s": round(last_t, 1),
        "frames_processed": n,
        "raw_detections_total": raw_n,
        "events_by_level": by_level,
        "alarms_per_min": by_level.get("ALARM", 0) / minutes if minutes else None,
        "uyari_per_min": by_level.get("UYARI", 0) / minutes if minutes else None,
        "events": [
            {
                "t_s": round(e.t_s, 1),
                "level": e.level,
                "class": e.cls,
                "confidence": round(e.confidence, 3),
                "track_id": e.track_id,
            }
            for e in eng.events
        ],
        "camera_shift_px_at_240": {
            "median": float(np.median(shifts)) if shifts else None,
            "max": float(np.max(shifts)) if shifts else None,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument(
        "--out", type=Path, default=REPO_ROOT / "experiments/E-detector-v1/benign_footage.json"
    )
    a = ap.parse_args()
    det = FixedCameraDetector.shared()
    out = {
        "model": det.experiment_id,
        "threshold": det.score_threshold,
        "stride": a.stride,
        "videos": [run_one(det, p, a.stride) for p in a.videos],
    }
    a.out.write_text(json.dumps(out, indent=2))
    for v in out["videos"]:
        print({k: v[k] for k in v if k != "events"})
        for e in v["events"][:12]:
            print("   ", e)


if __name__ == "__main__":
    main()
