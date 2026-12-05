"""Fixed-camera session: whole-frame detector -> warning engine -> one JSON message per frame.

This replaces the motion-first fused session as the demo's default path (owner decision
2026-12-03: fixed-camera footage only, motion is not used to find objects). The legacy
`FusedSession` stays importable and is served at /legacy.html.

Assumptions:
- [A] Frames are processed at about `target_fps` (source stride = round(source_fps / target_fps)),
  the rate the warning thresholds were validated at (about 10 fps).
- [A] The zone is drawn on the preview (display width `DISPLAY_WIDTH_PX`); it is scaled to the
  processing frame, which is the original resolution (the detector was trained on full frames).
- [A] The simulated radar is not connected on this path: no radar panel feeds or raises alarms.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Iterator
from pathlib import Path

import cv2

from airews.detect.data import REPO_ROOT
from airews.detect.runtime import DEFAULT_WEIGHTS, FixedCameraDetector
from airews.detect.warning import LEVELS, WarningConfig, WarningEngine, merge_boxes
from airews.stream.marks import Mark, MarkLog, session_header
from airews.stream.video_source import VideoSource, resize_for_wire
from airews.stream.zone import ZonePolygon


def _git_commit_or_none() -> str | None:
    """The commit a mark was made at (SC5). Never raises: a mark must not be lost to git."""
    try:
        from experiments.runner import git_commit

        return git_commit()
    except Exception:  # noqa: BLE001
        return None

DISPLAY_WIDTH_PX = 960
SNAPSHOT_ROOT = REPO_ROOT / "data" / "snapshots"
LEVEL_TR = {"BILGI": "BİLGİ", "UYARI": "UYARI", "ALARM": "ALARM"}


def _jpeg_b64(rgb, quality: int = 80) -> str:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


class FixedSession:
    def __init__(
        self,
        video_path: str | Path,
        zone_display_px: ZonePolygon | None = None,
        *,
        target_fps: float = 10.0,
        realtime: bool = True,
        weights: Path = DEFAULT_WEIGHTS,
        detector: FixedCameraDetector | None = None,
        snapshot_root: Path = SNAPSHOT_ROOT,
        warning_cfg: WarningConfig | None = None,
    ) -> None:
        self._path = str(video_path)
        # fast_upload: the demo converts uint8 -> float ON the GPU, which is 118.8 -> 50.5 ms
        # per 4K detect call. It is NOT bit-identical (boxes move <= 2.4e-4 px, scores
        # <= 2.2e-6, no label changed in the measurement) so it is off everywhere else; every
        # reported detector number was produced on the default path. See `detect/runtime.py`.
        self._detector = detector or FixedCameraDetector.shared(weights, fast_upload=True)
        self._zone_display = zone_display_px or ZonePolygon()
        self._realtime = realtime
        self._target_fps = target_fps
        self._cfg = warning_cfg or WarningConfig()
        self.session_id = time.strftime("%Y%m%d-%H%M%S")
        self._snap_dir = Path(snapshot_root) / self.session_id
        self._stop = False
        self._marks: MarkLog | None = None
        self.engine: WarningEngine | None = None
        with VideoSource(self._path) as probe:
            self._src_wh = probe.info.resolution_wh
            self._fps = probe.info.fps
        self._scale = (
            DISPLAY_WIDTH_PX / self._src_wh[0] if self._src_wh[0] > DISPLAY_WIDTH_PX else 1.0
        )
        inv = 1.0 / self._scale
        self._zone = ZonePolygon(
            points_xy_px=tuple((x * inv, y * inv) for x, y in self._zone_display.points_xy_px)
        )

    @property
    def info(self) -> dict:
        return {
            "source_resolution_wh": self._src_wh,
            "fps": self._fps,
            "model": f"{self._detector.experiment_id} (config {self._detector.config_hash[:12]})",
            "score_threshold": self._detector.score_threshold,
            "zone_points": len(self._zone_display.points_xy_px),
            # The page addresses marks by session id over HTTP, so a mark still lands after the
            # clip has ended and the socket has closed (the clips are 6-30 s long).
            "session_id": self.session_id,
            "fast_upload": getattr(self._detector, "fast_upload", False),
        }

    def request_stop(self) -> None:
        self._stop = True

    @property
    def log_path(self) -> Path:
        return self._snap_dir / "events.jsonl"

    def _log(self, record: dict) -> None:
        """Append one JSON line. Append-only: a false-alarm mark is its own line, so the log
        keeps both the event as raised and the operator's later judgement of it."""
        self._snap_dir.mkdir(parents=True, exist_ok=True)
        record = {"logged_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def mark_false_alarm(self, event_id: int) -> bool:
        ok = self.engine.mark_false_alarm(event_id) if self.engine else False
        if ok:
            self._log({"record": "false_alarm", "event_id": event_id})
        return ok

    @property
    def marks(self) -> MarkLog:
        """The operator-mark log for this session, created on first use (owner decision
        2026-12-05: marks are labels only and never change a threshold live)."""
        if self._marks is None:
            self._marks = MarkLog(
                self._snap_dir,
                session_header(
                    session_id=self.session_id,
                    video=self._path,
                    model=self.info["model"],
                    score_threshold=self._detector.score_threshold,
                    warning_config=dict(self._cfg.__dict__),
                    git_commit=_git_commit_or_none(),
                ),
            )
        return self._marks

    def mark(self, mark: Mark) -> dict:
        """Record one operator judgement. A `false_alarm` mark ALSO greys the event out in the
        warning engine (the behaviour that already existed); nothing else is changed by it."""
        record = self.marks.write(mark)
        if mark.verdict == "false_alarm" and mark.event_id is not None:
            self.mark_false_alarm(int(mark.event_id))
        self._log({"record": "mark", **{k: record[k] for k in ("verdict", "event_id", "t_s")}})
        return record

    @property
    def clip_role(self) -> dict:
        """The clip's split role, for the UI to show before the first mark is made."""
        h = self.marks.header
        return {k: h.get(k) for k in ("clip_role", "usable_for_tuning", "role_why", "video")}

    def _snapshot(self, rgb, ev, box) -> str:
        self._snap_dir.mkdir(parents=True, exist_ok=True)
        x, y, w, h = (int(v) for v in box)
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), max(2, img.shape[1] // 400))
        # crop around the object (about 4x its size) so the thumbnail shows the target, not the sky
        ih, iw = img.shape[:2]
        half = max(w, h) * 2 + 24
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        x1, y1 = min(iw, int(cx + half)), min(ih, int(cy + half))
        img = img[y0:y1, x0:x1]
        scale = max(1.0, 320 / max(img.shape[1], 1))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        name = f"event_{ev.event_id:03d}.jpg"
        cv2.imwrite(str(self._snap_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return f"{self.session_id}/{name}"

    def run(self) -> Iterator[dict]:
        self.engine = WarningEngine(self._zone, self._cfg)
        eng = self.engine
        self._log(
            {
                "record": "session",
                "session_id": self.session_id,
                "video": self._path,
                "model": self.info["model"],
                "score_threshold": self._detector.score_threshold,
                "zone_display_px": [list(p) for p in self._zone_display.points_xy_px],
                "warning_config": self._cfg.__dict__,
            }
        )
        stride = max(1, round(self._fps / self._target_fps))
        t_start, n = time.time(), 0
        with VideoSource(self._path) as src:
            # `frames(stride)` advances the skipped frames with grab(), which does not decode
            # them. Measured saving per processed frame: 8.4 ms at 720p, 35.8 ms at 3840x2160.
            # The frames that arrive here are decoded exactly as before.
            for rgb, idx, t_s in src.frames(stride):
                if self._stop:
                    return
                t0 = time.time()
                raw = self._detector.detect(rgb)
                objs = merge_boxes(raw, self._cfg.merge_overlap)
                new = eng.update(
                    objs,
                    t_s,
                    idx,
                    snapshot_fn=lambda ev, box, rgb=rgb: self._snapshot(rgb, ev, box),
                )
                n += 1
                for e in new:
                    self._log({"record": "event", **self._event_wire(e)})
                s = self._scale
                tracks = []
                for tr in eng.tracks.values():
                    if tr.last_t != t_s or tr.hits < self._cfg.min_hits:
                        continue
                    cls, conf = tr.vote(self._cfg.unknown_below)
                    cx, cy = tr.centre()
                    tracks.append(
                        {
                            "track_id": tr.track_id,
                            "class": cls,
                            "confidence": round(conf, 3),
                            "box": [v * s for v in tr.box],
                            "in_zone": bool(self._zone) and self._zone.contains_point(cx, cy),
                            "level": LEVEL_TR[LEVELS[tr.top_level]] if tr.top_level >= 0 else None,
                        }
                    )
                yield {
                    "type": "frame",
                    "t_s": t_s,
                    "frame_idx": idx,
                    "image_b64": _jpeg_b64(resize_for_wire(rgb, DISPLAY_WIDTH_PX)),
                    "tracks": tracks,
                    "raw": [
                        {
                            "box": [r[0] * s, r[1] * s, r[2] * s, r[3] * s],
                            "class": r[4],
                            "score": round(r[5], 3),
                        }
                        for r in raw
                    ],
                    "events_new": [self._event_wire(e) for e in new],
                    "processed_fps": round(n / max(time.time() - t_start, 1e-6), 1),
                    "frame_ms": round((time.time() - t0) * 1000, 1),
                }
                if self._realtime:
                    spare = 1.0 / self._target_fps - (time.time() - t0)
                    if spare > 0:
                        time.sleep(spare)

    @staticmethod
    def _event_wire(e) -> dict:
        return {
            "event_id": e.event_id,
            "t_s": round(e.t_s, 2),
            "frame_idx": e.frame_idx,
            "level": LEVEL_TR[e.level],
            "class": e.cls,
            "confidence": round(e.confidence, 3),
            "track_id": e.track_id,
            "in_zone": e.in_zone,
            "snapshot": e.snapshot,
        }
