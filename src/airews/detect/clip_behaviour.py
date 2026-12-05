"""Behaviour of detector weights on UNLABELLED clips (E-detector-v2, evidence item 3).

No ground truth exists for these clips, so nothing here is an accuracy: per clip it reports what
each weights file says (raw detections per class at that file's frozen threshold, frames with any
detection, the warning chain's events per level and class). The zone is the whole frame, the worst
case for a drone alarm. No threshold is changed or chosen.

Run: .venv-gpu python -m airews.detect.clip_behaviour --out <path>.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from airews.detect.data import REPO_ROOT
from airews.detect.runtime import FixedCameraDetector
from airews.detect.warning import WarningEngine, merge_boxes
from airews.stream.zone import ZonePolygon
from airews.video.loader import iter_video_frames

WEIGHTS = {
    "v1": REPO_ROOT / "models" / "detector_v1.pth",
    "v2": REPO_ROOT / "models" / "detector_v2.pth",
    "v3": REPO_ROOT / "models" / "detector_v3.pth",
}


def run_clip(det: FixedCameraDetector, path: Path, stride: int) -> dict:
    eng, n, with_det, last_t = None, 0, 0, 0.0
    raw_by_class: Counter = Counter()
    for fr in iter_video_frames(path, source_id=path.name, frame_stride=stride):
        if eng is None:
            h, w = fr.image.shape[:2]
            eng = WarningEngine(ZonePolygon(points_xy_px=((0, 0), (w, 0), (w, h), (0, h))))
        raw = det.detect(fr.image)
        raw_by_class.update(b[4] for b in raw)
        with_det += bool(raw)
        eng.update(merge_boxes(raw, eng.cfg.merge_overlap), fr.t_s, fr.frame_idx)
        last_t, n = fr.t_s, n + 1
    ev = Counter((e.level, e.cls) for e in eng.events) if eng else Counter()
    return {
        "clip": path.name,
        "frames": n,
        "duration_s": round(last_t, 1),
        "frames_with_detection": with_det,
        "raw_detections_by_class": dict(raw_by_class),
        "dominant_class": raw_by_class.most_common(1)[0][0] if raw_by_class else None,
        "events": {f"{lvl}:{cls}": c for (lvl, cls), c in sorted(ev.items())},
        "alarm_events": sum(c for (lvl, _), c in ev.items() if lvl == "ALARM"),
    }


def clip_paths() -> list[Path]:
    roots = [REPO_ROOT / "data" / "video", REPO_ROOT / "data" / "video_extra" / "zip_2026-12-04"]
    seen: dict[str, Path] = {}
    for r in roots:
        for p in sorted(r.glob("*.mp4")):
            seen.setdefault(p.name, p)
    return sorted(seen.values(), key=lambda p: p.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=list(WEIGHTS), choices=list(WEIGHTS))
    a = ap.parse_args()
    paths = clip_paths()
    out: dict = {"stride": a.stride, "clips": [p.name for p in paths], "models": {}}
    for name in a.models:
        w = WEIGHTS[name]
        det = FixedCameraDetector(w)
        out["models"][name] = {
            "experiment_id": det.experiment_id,
            "threshold": det.score_threshold,
            "clips": [run_clip(det, p, a.stride) for p in paths],
        }
        del det
        print(name, "done", flush=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(
        f"{'clip':58s} "
        + " ".join(f"{m + ' dominant':>14s} {m + ' alarms':>10s}" for m in a.models)
    )
    for k, clip in enumerate(out["clips"]):
        row = [out["models"][m]["clips"][k] for m in a.models]
        print(
            f"{clip[:58]:58s} "
            + " ".join(f"{str(c['dominant_class']):>14s} {c['alarm_events']:10d}" for c in row)
        )


if __name__ == "__main__":
    main()
