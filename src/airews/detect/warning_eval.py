"""Offline check of the fixed-camera warning chain on Halmstad VALIDATION videos.

Zone = the whole frame (worst case for false alarms: anything that is a drone alarms).
Per video: processed fps, tracks, final class per track, events, and whether an ALARM
fired. Benign = non-drone videos: any ALARM there is a false alarm; the rate is per
minute of video time. Drone videos: latency of the first ALARM.
This is validation only (rule 11); the unknown threshold and dwell are [A] defaults here.

Run: .venv-gpu python -m airews.detect.warning_eval [--stride N] [--max-videos N]
"""

from __future__ import annotations

import argparse
import json
import time

from airews.data.visual_manifest import load_manifest
from airews.detect.data import REPO_ROOT, data_root
from airews.detect.runtime import FixedCameraDetector
from airews.detect.warning import WarningEngine, merge_boxes
from airews.stream.zone import ZonePolygon
from airews.video.loader import iter_video_frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--split", default="val", choices=["val"])  # test is never run here
    a = ap.parse_args()
    det = FixedCameraDetector()
    entries = [e for e in load_manifest() if e.source == "halmstad" and e.split == a.split]
    if a.max_videos:
        entries = entries[: a.max_videos]
    rows, t_all, n_all = [], 0.0, 0
    for e in entries:
        path = data_root() / e.relpath
        eng, first_alarm, last_t, n = None, None, 0.0, 0
        t0 = time.time()
        for fr in iter_video_frames(path, source_id=e.video_id, frame_stride=a.stride):
            if eng is None:
                h, w = fr.image.shape[:2]
                zone = ZonePolygon(points_xy_px=((0, 0), (w, 0), (w, h), (0, h)))
                eng = WarningEngine(zone)
            objs = merge_boxes(det.detect(fr.image), eng.cfg.merge_overlap)
            for ev in eng.update(objs, fr.t_s, fr.frame_idx):
                if ev.level == "ALARM" and first_alarm is None:
                    first_alarm = ev.t_s
            last_t, n = fr.t_s, n + 1
        if eng is None:
            continue
        t_all, n_all = t_all + (time.time() - t0), n_all + n
        confirmed = [t for t in eng.tracks.values() if t.hits >= eng.cfg.min_hits]
        rows.append(
            {
                "video_id": e.video_id,
                "label": e.label,
                "distance_bin": e.distance_bin,
                "duration_s": round(last_t, 1),
                "frames": n,
                "alarm_events": [x.level for x in eng.events].count("ALARM"),
                "first_alarm_s": first_alarm,
                "event_classes": sorted({(x.level, x.cls) for x in eng.events}),
                "tracks_confirmed_alive": len(confirmed),
            }
        )
        print(rows[-1], flush=True)
    benign = [r for r in rows if r["label"] != "drone"]
    drones = [r for r in rows if r["label"] == "drone"]
    mins = sum(r["duration_s"] for r in benign) / 60
    fa = sum(r["alarm_events"] for r in benign)
    out = {
        "split": a.split,
        "stride": a.stride,
        "videos": len(rows),
        "processed_fps": n_all / t_all if t_all else None,
        "benign_videos": len(benign),
        "benign_minutes": mins,
        "false_alarms": fa,
        "false_alarms_per_min": fa / mins if mins else None,
        "benign_videos_with_false_alarm": sum(1 for r in benign if r["alarm_events"]),
        "drone_videos": len(drones),
        "drone_videos_alarmed": sum(1 for r in drones if r["first_alarm_s"] is not None),
        "rows": rows,
    }
    (REPO_ROOT / "experiments" / "E-detector-v1" / "warning_val.json").write_text(
        json.dumps(out, indent=2)
    )
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
