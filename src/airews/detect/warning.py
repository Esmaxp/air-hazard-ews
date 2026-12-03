"""Fixed-camera warning logic on top of the whole-frame detector (no torch needed).

Chain per frame: detector boxes -> merge parts of one object -> track -> 15-frame
confidence-weighted class vote ("bilinmeyen" when weak) -> protected-zone dwell ->
BILGI / UYARI / ALARM events, each raised once per track.

Assumptions (all [A]; the numeric ones are to be validated on validation videos, never on test):
- [A] Boxes of one frame merge when the intersection covers >= `merge_overlap` of the smaller box.
- [A] A track confirms after `min_hits` detections and is dropped after `max_age_s` unseen.
- [A] Class vote: per class, sum of detector scores over the last `vote_window` frames of the
  track; confidence = winner's sum / frames in window (a missed frame counts 0). Below
  `unknown_below` the class is "bilinmeyen" (unknown).
- [A] Levels: BILGI = a confirmed object exists and is not (a drone or unknown) in the zone;
  UYARI = drone or unknown in the zone for less than `alarm_dwell_s`; ALARM = classified
  drone in the zone continuously for >= `alarm_dwell_s` (default 1 s). Unknown never alarms.
- [A] Zone and tracks are image-plane pixels. No range is estimated, none is claimed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

UNKNOWN = "bilinmeyen"
LEVELS = ("BILGI", "UYARI", "ALARM")
_RANK = {lvl: i for i, lvl in enumerate(LEVELS)}


@dataclass(frozen=True)
class WarningConfig:
    merge_overlap: float = 0.5
    min_hits: int = 3
    max_age_s: float = 1.0
    match_iou: float = 0.1
    match_dist_diag: float = 1.5
    vote_window: int = 15
    unknown_below: float = 0.5
    alarm_dwell_s: float = 1.0


@dataclass
class Det:
    """One merged object in one frame: box (x, y, w, h) and the best score per class."""

    box: tuple[float, float, float, float]
    scores: dict[str, float]


def _inter(a, b) -> float:
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih


def _iou(a, b) -> float:
    i = _inter(a, b)
    u = a[2] * a[3] + b[2] * b[3] - i
    return i / u if u > 0 else 0.0


def merge_boxes(
    raw: list[tuple[float, float, float, float, str, float]], overlap: float
) -> list[Det]:
    """Merge detections (x, y, w, h, class, score) that overlap into one object each."""
    groups: list[Det] = []
    for x, y, w, h, cls, sc in sorted(raw, key=lambda r: -r[5]):
        for g in groups:
            small = min(w * h, g.box[2] * g.box[3])
            if small > 0 and _inter((x, y, w, h), g.box) / small >= overlap:
                x0, y0 = min(x, g.box[0]), min(y, g.box[1])
                x1 = max(x + w, g.box[0] + g.box[2])
                y1 = max(y + h, g.box[1] + g.box[3])
                g.box = (x0, y0, x1 - x0, y1 - y0)
                g.scores[cls] = max(g.scores.get(cls, 0.0), sc)
                break
        else:
            groups.append(Det((x, y, w, h), {cls: sc}))
    return groups


@dataclass
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    first_t: float
    last_t: float
    hits: int = 1
    window: deque = field(default_factory=lambda: deque(maxlen=15))
    in_zone_since: float | None = None
    top_level: int = -1

    def centre(self) -> tuple[float, float]:
        return self.box[0] + self.box[2] / 2, self.box[1] + self.box[3] / 2

    def vote(self, unknown_below: float) -> tuple[str, float]:
        n = len(self.window)
        sums: dict[str, float] = {}
        for sc in self.window:
            for c, v in sc.items():
                sums[c] = sums.get(c, 0.0) + v
        if not sums or n == 0:
            return UNKNOWN, 0.0
        best = sorted(sums.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        conf = best[1] / n
        return (best[0] if conf >= unknown_below else UNKNOWN), conf


@dataclass
class Event:
    event_id: int
    t_s: float
    frame_idx: int
    level: str
    cls: str
    confidence: float
    track_id: int
    in_zone: bool
    snapshot: str | None = None
    false_alarm: bool = False


class WarningEngine:
    def __init__(self, zone=None, cfg: WarningConfig | None = None) -> None:
        self.zone = zone
        self.cfg = cfg or WarningConfig()
        self.tracks: dict[int, Track] = {}
        self.events: list[Event] = []
        self._next_track = 1
        self._next_event = 1

    def _match(self, dets: list[Det]) -> dict[int, int]:
        pairs = []
        for ti, tr in self.tracks.items():
            diag = (tr.box[2] ** 2 + tr.box[3] ** 2) ** 0.5
            for di, d in enumerate(dets):
                cx, cy = d.box[0] + d.box[2] / 2, d.box[1] + d.box[3] / 2
                dist = ((cx - tr.centre()[0]) ** 2 + (cy - tr.centre()[1]) ** 2) ** 0.5
                iou = _iou(tr.box, d.box)
                if iou >= self.cfg.match_iou or dist <= self.cfg.match_dist_diag * max(diag, 8.0):
                    pairs.append((-iou, dist, ti, di))
        used_t: set[int] = set()
        used_d: set[int] = set()
        out: dict[int, int] = {}
        for _, _, ti, di in sorted(pairs):
            if ti not in used_t and di not in used_d:
                used_t.add(ti)
                used_d.add(di)
                out[di] = ti
        return out

    def update(self, dets: list[Det], t_s: float, frame_idx: int, snapshot_fn=None) -> list[Event]:
        """Advance one frame; return the events newly raised in it."""
        match = self._match(dets)
        for di, d in enumerate(dets):
            if di in match:
                tr = self.tracks[match[di]]
                tr.box, tr.last_t = d.box, t_s
                tr.hits += 1
                tr.window.append(d.scores)
            else:
                tr = Track(self._next_track, d.box, t_s, t_s)
                tr.window = deque([d.scores], maxlen=self.cfg.vote_window)
                self.tracks[tr.track_id] = tr
                self._next_track += 1
        # a frame without a detection on a live track is a 0 in its vote window
        seen = set(match.values()) | {t for t in self.tracks if self.tracks[t].last_t == t_s}
        for ti, tr in list(self.tracks.items()):
            if ti not in seen:
                tr.window.append({})
                if t_s - tr.last_t > self.cfg.max_age_s:
                    del self.tracks[ti]
        new: list[Event] = []
        for tr in self.tracks.values():
            if tr.last_t != t_s:
                continue
            cx, cy = tr.centre()
            in_zone = bool(self.zone) and self.zone.contains_point(cx, cy)
            # dwell counts from the first in-zone sighting, even before the track confirmed
            if not in_zone:
                tr.in_zone_since = None
            elif tr.in_zone_since is None:
                tr.in_zone_since = t_s
            if tr.hits < self.cfg.min_hits:
                continue
            cls, conf = tr.vote(self.cfg.unknown_below)
            level = "BILGI"
            if in_zone and cls in ("drone", UNKNOWN):
                dwelled = t_s - tr.in_zone_since >= self.cfg.alarm_dwell_s
                level = "ALARM" if (cls == "drone" and dwelled) else "UYARI"
            if _RANK[level] > tr.top_level:
                tr.top_level = _RANK[level]
                ev = Event(self._next_event, t_s, frame_idx, level, cls, conf, tr.track_id, in_zone)
                if snapshot_fn is not None:
                    ev.snapshot = snapshot_fn(ev, tr.box)
                self._next_event += 1
                self.events.append(ev)
                new.append(ev)
        return new

    def mark_false_alarm(self, event_id: int) -> bool:
        for e in self.events:
            if e.event_id == event_id:
                e.false_alarm = True
                return True
        return False
